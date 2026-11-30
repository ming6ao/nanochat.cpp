// The warpgroup GEMM tile against a host reference in double.
//
// The kernel is the real one: `gemm_wgmma.cu` is copied, its dynamic shared
// window is rewritten to the block's buffer, and the host compiler runs it
// through `hopper_ops.h`'s emulation arm. So the check covers the parts a rate
// cannot: the tiled copy's coordinates, both descriptor orientations, the
// pipeline's phase, the accumulator's lane map, and the epilogue's bounds.
//
// **Every form and both stores.** The three forms are the model's three passes,
// so the cases are one of each: the forward's k-contiguous pair, the input
// gradient's n-contiguous second operand, and the mn-major pair with either
// store, which is the weight gradient at fp32 and the attention backward's two
// gradients at bf16. A form the body does not state is not a case, because the
// judge refuses it.
//
// What it does not cover is stated: the emulation completes every asynchronous
// step at the point of issue, so a missing wait and a missing fence are
// invisible here. Only a GPU run can catch those.
//
// CPU only, so it carries the `sim` tag and rides the default loop.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/cuda_emu.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::Bf16;
using nanochat::ComputeType;
using nanochat::GemmParams;
using nanochat::kernels::EmuLaunchGemmWgmma;
using nanochat::kernels::EmuLaunchGemmWgmmaToFp32;

int g_failures = 0;

std::uint16_t ToBf16(float value) {
  // Round to nearest even, which is the store's own rule.
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  const std::uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  bits += rounding;
  return static_cast<std::uint16_t>(bits >> 16);
}

float FromBf16(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, 4);
  return value;
}

//: One operand fills with a pattern the reference reads back exactly: every
//: value is a bf16, so the store and the reference see the same bits.
std::vector<float> Pattern(std::size_t count, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float value =
        static_cast<float>(static_cast<int>((i * 37u + seed * 101u) % 61u) -
                           30) /
        64.0f;
    values[i] = FromBf16(ToBf16(value));
  }
  return values;
}

ComputeType AsCompute(float value) {
  Bf16 stored;
  stored.bits = ToBf16(value);
  return static_cast<ComputeType>(stored);
}

void ExpectClose(float got, float want, double relative, const char* what,
                 const char* kase) {
  const double budget = 4e-3 + relative * std::fabs(static_cast<double>(want));
  const double error = std::fabs(static_cast<double>(got) - want);
  if (error <= budget) return;
  ++g_failures;
  if (g_failures <= 8) {
    std::fprintf(stderr, "%s: %s: element reads %g, want %g (error %g > %g)\n",
                 kase, what, static_cast<double>(got),
                 static_cast<double>(want), error, budget);
  }
}

//: One case: the logical operands, the storage the form states, and the
//: comparison against the reference product in double.
struct Case {
  const char* name;
  int m;
  int n;
  int k;
  //: The pair of transpose flags, which selects the instantiation.
  bool transpose_a;
  bool transpose_b;
  //: The store type: bf16 for the forward and the input gradient, fp32 for the
  //: weight gradient.
  bool fp32_c;
  float alpha;
  float beta;
};

void RunCase(const Case& kase) {
  const std::vector<float> a =
      Pattern(static_cast<std::size_t>(kase.m) * kase.k, 1);
  const std::vector<float> b =
      Pattern(static_cast<std::size_t>(kase.k) * kase.n, 5);
  // The stored operands, in the layout the form's maps state.
  const int a_rows = kase.transpose_a ? kase.k : kase.m;
  const int a_columns = kase.transpose_a ? kase.m : kase.k;
  const int b_rows = kase.transpose_b ? kase.n : kase.k;
  const int b_columns = kase.transpose_b ? kase.k : kase.n;
  std::vector<ComputeType> stored_a(static_cast<std::size_t>(a_rows) *
                                    a_columns);
  std::vector<ComputeType> stored_b(static_cast<std::size_t>(b_rows) *
                                    b_columns);
  for (int row = 0; row < a_rows; ++row) {
    for (int column = 0; column < a_columns; ++column) {
      // Stored A holds element (m, k) at (k, m) in the transposed form.
      const int m = kase.transpose_a ? column : row;
      const int inner = kase.transpose_a ? row : column;
      stored_a[static_cast<std::size_t>(row) * a_columns + column] =
          AsCompute(a[static_cast<std::size_t>(m) * kase.k + inner]);
    }
  }
  for (int row = 0; row < b_rows; ++row) {
    for (int column = 0; column < b_columns; ++column) {
      const int inner = kase.transpose_b ? column : row;
      const int n = kase.transpose_b ? row : column;
      stored_b[static_cast<std::size_t>(row) * b_columns + column] =
          AsCompute(b[static_cast<std::size_t>(inner) * kase.n + n]);
    }
  }

  const std::size_t outputs = static_cast<std::size_t>(kase.m) * kase.n;
  const std::vector<float> initial = Pattern(outputs, 9);
  std::vector<ComputeType> got(outputs, AsCompute(0.0f));
  std::vector<float> got_fp32(outputs, 0.0f);
  const std::vector<ComputeType> initial_bf16 = [&] {
    std::vector<ComputeType> values(outputs);
    for (std::size_t i = 0; i < outputs; ++i) values[i] = AsCompute(initial[i]);
    return values;
  }();
  const std::vector<float> initial_fp32 = initial;
  // The reference starts from the output as stored, which is what beta
  // multiplies.
  std::vector<float> want = initial;
  if (kase.beta == 0.0f) {
    for (std::size_t i = 0; i < outputs; ++i) want[i] = 0.0f;
  }

  // The reference: `alpha * A * B + beta * C`, in double, from the logical
  // operands the stored ones carry.
  for (int row = 0; row < kase.m; ++row) {
    for (int column = 0; column < kase.n; ++column) {
      double sum = 0.0;
      for (int inner = 0; inner < kase.k; ++inner) {
        sum += static_cast<double>(
                   a[static_cast<std::size_t>(row) * kase.k + inner]) *
               static_cast<double>(
                   b[static_cast<std::size_t>(inner) * kase.n + column]);
      }
      const std::size_t slot = static_cast<std::size_t>(row) * kase.n + column;
      want[slot] = static_cast<float>(
          kase.alpha * sum + kase.beta * static_cast<double>(want[slot]));
    }
  }

  GemmParams params;
  params.m = kase.m;
  params.n = kase.n;
  params.k = kase.k;
  params.batch_count = 1;
  params.transpose_a = kase.transpose_a;
  params.transpose_b = kase.transpose_b;
  params.lda = a_columns;
  params.ldb = b_columns;
  params.ldc = kase.n;
  params.alpha = kase.alpha;
  params.beta = kase.beta;

  bool launched = false;
  if (kase.fp32_c) {
    got_fp32 =
        kase.beta == 0.0f ? std::vector<float>(outputs, 0.0f) : initial_fp32;
    launched = EmuLaunchGemmWgmmaToFp32(params, stored_a.data(),
                                        stored_b.data(), got_fp32.data());
  } else {
    got = kase.beta == 0.0f ? std::vector<ComputeType>(outputs, AsCompute(0.0f))
                            : initial_bf16;
    launched = EmuLaunchGemmWgmma(params, stored_a.data(), stored_b.data(),
                                  got.data());
  }
  if (!launched) {
    ++g_failures;
    std::fprintf(stderr, "%s: the tile refused the call\n", kase.name);
    return;
  }

  const int before = g_failures;
  const double relative = kase.fp32_c ? 1e-3 : 4e-3;
  for (int row = 0; row < kase.m; ++row) {
    for (int column = 0; column < kase.n; ++column) {
      const std::size_t slot = static_cast<std::size_t>(row) * kase.n + column;
      if (kase.fp32_c) {
        ExpectClose(got_fp32[slot], want[slot], relative, "C", kase.name);
      } else {
        ExpectClose(static_cast<float>(got[slot]), want[slot], relative, "C",
                    kase.name);
      }
    }
  }
  std::printf("gemm wgmma: %-32s %s\n", kase.name,
              g_failures == before ? "ok" : "WRONG");
}

}  // namespace

int main() {
  // --- The forward: `A` stored m by k and `B` stored n by k, bf16 C.
  RunCase(
      {"nt one tile 128x256x64", 128, 256, 64, false, true, false, 1.0f, 0.0f});
  // A k tail: the last slice is a quarter full, and the map zero-fills it.
  RunCase(
      {"nt k tail 128x256x80", 128, 256, 80, false, true, false, 0.5f, 0.0f});
  // The alpha and beta terms of the contract.
  RunCase(
      {"nt beta 128x256x64", 128, 256, 64, false, true, false, 1.0f, 0.25f});
  // Two tiles along m, so the grid decode and the second block are covered.
  RunCase({"nt two m tiles 256x256x64", 256, 256, 64, false, true, false, 1.0f,
           0.0f});
  // The grouped walk: three tile rows by three tile columns, so the raster's
  // group arithmetic is covered and not only its single-group case.
  RunCase(
      {"nt raster 384x768x64", 384, 768, 64, false, true, false, 1.0f, 0.0f});
  // A ragged n: the last column panel is partial and the store's map clamps it.
  RunCase(
      {"nt ragged n 128x192x64", 128, 192, 64, false, true, false, 1.0f, 0.0f});

  // --- The input gradient: `A` stored m by k and `B` stored k by n, bf16 C.
  RunCase({"nn two slices 128x256x128", 128, 256, 128, false, false, false,
           1.0f, 0.0f});
  RunCase({"nn ragged n 128x192x64", 128, 192, 64, false, false, false, 1.0f,
           0.0f});

  // --- The mn-major pair, bf16 C: the attention backward's two gradients.
  RunCase({"tn two slices 128x256x128", 128, 256, 128, true, false, false, 1.0f,
           0.0f});
  RunCase(
      {"tn ragged n 128x192x64", 128, 192, 64, true, false, false, 1.0f, 0.0f});

  // --- The weight gradient: `A` stored k by m, `B` stored k by n, fp32 C.
  RunCase({"tn two slices fp32 128x256x128", 128, 256, 128, true, false, true,
           1.0f, 0.0f});
  RunCase(
      {"tn beta fp32 128x256x64", 128, 256, 64, true, false, true, 1.0f, 0.5f});

  // The split over the contraction axis. The rule splits a call whose tiles
  // leave the GPU idle, and the emulation stands for one multiprocessor, so
  // the count comes from the variable a measurement also names. One tile over
  // two, then over four, covers the partial plane and the reduction pass.
  // A split of a grid with more than one tile: the plane index crosses tiles.
  setenv("NANOCHAT_WGMMA_SPLIT", "2", 1);
  RunCase({"nt k-split 2 two tiles", 256, 512, 256, false, true, false, 1.0f,
           0.3f});
  unsetenv("NANOCHAT_WGMMA_SPLIT");
  // A split the axis does not divide: seven slices over six blocks leaves the
  // last block one slice, which is the shape the under-filled rows take.
  setenv("NANOCHAT_WGMMA_SPLIT", "6", 1);
  RunCase({"nt k-split 6 of 6 slices", 128, 256, 384, false, true, false, 1.0f,
           0.0f});
  RunCase({"nt k-split ragged 7 slices", 128, 256, 448, false, true, false,
           1.0f, 0.0f});
  unsetenv("NANOCHAT_WGMMA_SPLIT");
  setenv("NANOCHAT_WGMMA_SPLIT", "3", 1);
  RunCase({"tn k-split 3 fp32 128x256x192", 128, 256, 192, true, false, true,
           1.0f, 0.0f});
  unsetenv("NANOCHAT_WGMMA_SPLIT");
  // A ragged column panel and a split together: the reduction pass writes one
  // element at a time past the output's last whole vector, which is the branch
  // a scalar loop never takes.
  setenv("NANOCHAT_WGMMA_SPLIT", "2", 1);
  RunCase({"nt k-split 2 ragged n 128x200x256", 128, 200, 256, false, true,
           false, 1.0f, 0.0f});
  unsetenv("NANOCHAT_WGMMA_SPLIT");
  for (const char* split : {"2", "4"}) {
    setenv("NANOCHAT_WGMMA_SPLIT", split, 1);
    const std::string name =
        std::string("nt k-split ") + split + " 128x256x256";
    RunCase({name.c_str(), 128, 256, 256, false, true, false, 1.0f, 0.0f});
    const std::string scaled = std::string("nt k-split ") + split + " beta";
    RunCase({scaled.c_str(), 128, 256, 192, false, true, false, 0.5f, 0.25f});
    unsetenv("NANOCHAT_WGMMA_SPLIT");
  }

  // Every operand of this tile arrives in a box a tiled copy registered, so no
  // read of it may resolve through the block's window. The window answers only
  // for a tile the kernel stored by hand.
  if (nanochat::emu::WindowReads() != 0) {
    std::fprintf(stderr, "gemm wgmma: %lld reads resolved through the window\n",
                 static_cast<long long>(nanochat::emu::WindowReads()));
    ++g_failures;
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "gemm wgmma: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("gemm wgmma: ok\n");
  return 0;
}
