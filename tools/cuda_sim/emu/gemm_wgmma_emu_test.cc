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

#include "gtest/gtest.h"
#include "nanochat/sandbox.h"
#include "tests/test_main.h"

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
  EXPECT_LE(error, budget) << kase << ": " << what << ": element reads " << got
                           << ", want " << want;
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
  ASSERT_TRUE(launched) << kase.name << ": the tile refused the call";

  const bool failed_before = ::testing::Test::HasFailure();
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
  std::printf(
      "gemm wgmma: %-32s %s\n", kase.name,
      (::testing::Test::HasFailure() && !failed_before) ? "WRONG" : "ok");
}

//: One batched case: the same product over several planes.
//:
//: Every operand states a plane stride with padding in it, so a map that
//: assumed a dense stack reads the wrong bytes and the comparison fails, and a
//: store that ignored the stride writes into the padding the check reads back.
//: Each plane carries its own pattern, so a plane read from the wrong offset
//: fails too.
struct BatchCase {
  const char* name;
  int m;
  int n;
  int k;
  int batch;
  //: The pair of transpose flags, which selects the instantiation.
  bool transpose_a;
  bool transpose_b;
  bool fp32_c;
  float alpha;
  float beta;
  //: The padding between two planes of the operands, in elements. A dense
  //: stack states zero.
  int pad;
  //: The split over the contraction axis, which covers the reduction pass's
  //: own share of the batch. Zero leaves the rule's count.
  int split;
};

void RunBatchCase(const BatchCase& kase) {
  const int a_rows = kase.transpose_a ? kase.k : kase.m;
  const int a_columns = kase.transpose_a ? kase.m : kase.k;
  const int b_rows = kase.transpose_b ? kase.n : kase.k;
  const int b_columns = kase.transpose_b ? kase.k : kase.n;
  const int ldc = kase.n + kase.pad;
  const std::size_t a_plane = static_cast<std::size_t>(a_rows) * a_columns;
  const std::size_t b_plane = static_cast<std::size_t>(b_rows) * b_columns;
  const std::size_t c_plane = static_cast<std::size_t>(kase.m) * ldc;
  const std::size_t a_stride = a_plane + static_cast<std::size_t>(kase.pad);
  const std::size_t b_stride = b_plane + static_cast<std::size_t>(kase.pad);
  const std::size_t planes = static_cast<std::size_t>(kase.batch);
  //: The value a padding holds before the call and must hold after it.
  const float kPadding = -1.0f;

  std::vector<ComputeType> stored_a(a_stride * planes);
  std::vector<ComputeType> stored_b(b_stride * planes);
  std::vector<float> initial(c_plane * planes);
  std::vector<float> want(c_plane * planes);
  std::vector<std::vector<float>> a_logical(planes);
  std::vector<std::vector<float>> b_logical(planes);

  for (std::size_t plane = 0; plane < planes; ++plane) {
    a_logical[plane] = Pattern(static_cast<std::size_t>(kase.m) * kase.k,
                               1 + static_cast<int>(plane));
    b_logical[plane] = Pattern(static_cast<std::size_t>(kase.k) * kase.n,
                               5 + static_cast<int>(plane));
    ComputeType* a = stored_a.data() + plane * a_stride;
    ComputeType* b = stored_b.data() + plane * b_stride;
    for (std::size_t i = 0; i < a_stride; ++i) a[i] = AsCompute(kPadding);
    for (std::size_t i = 0; i < b_stride; ++i) b[i] = AsCompute(kPadding);
    for (int row = 0; row < a_rows; ++row) {
      for (int column = 0; column < a_columns; ++column) {
        const int m = kase.transpose_a ? column : row;
        const int inner = kase.transpose_a ? row : column;
        a[static_cast<std::size_t>(row) * a_columns + column] = AsCompute(
            a_logical[plane][static_cast<std::size_t>(m) * kase.k + inner]);
      }
    }
    for (int row = 0; row < b_rows; ++row) {
      for (int column = 0; column < b_columns; ++column) {
        const int inner = kase.transpose_b ? column : row;
        const int n = kase.transpose_b ? row : column;
        b[static_cast<std::size_t>(row) * b_columns + column] = AsCompute(
            b_logical[plane][static_cast<std::size_t>(inner) * kase.n + n]);
      }
    }
    // The output's own pattern, with the row padding under the check.
    const std::vector<float> filled =
        Pattern(c_plane, 9 + static_cast<int>(plane));
    float* start = initial.data() + plane * c_plane;
    for (int row = 0; row < kase.m; ++row) {
      for (int column = 0; column < ldc; ++column) {
        const std::size_t slot = static_cast<std::size_t>(row) * ldc + column;
        start[slot] = column < kase.n ? filled[slot] : kPadding;
      }
    }
  }

  // The reference: `alpha * A * B + beta * C`, in double, plane by plane.
  for (std::size_t plane = 0; plane < planes; ++plane) {
    const float* start = initial.data() + plane * c_plane;
    float* out = want.data() + plane * c_plane;
    for (std::size_t i = 0; i < c_plane; ++i) out[i] = start[i];
    for (int row = 0; row < kase.m; ++row) {
      for (int column = 0; column < kase.n; ++column) {
        double sum = 0.0;
        for (int inner = 0; inner < kase.k; ++inner) {
          sum +=
              static_cast<double>(
                  a_logical[plane]
                           [static_cast<std::size_t>(row) * kase.k + inner]) *
              static_cast<double>(
                  b_logical[plane]
                           [static_cast<std::size_t>(inner) * kase.n + column]);
        }
        const std::size_t slot = static_cast<std::size_t>(row) * ldc + column;
        out[slot] = static_cast<float>(
            (kase.beta == 0.0f ? 0.0
                               : kase.beta * static_cast<double>(start[slot])) +
            kase.alpha * sum);
      }
    }
  }

  GemmParams params;
  params.m = kase.m;
  params.n = kase.n;
  params.k = kase.k;
  params.batch_count = kase.batch;
  params.transpose_a = kase.transpose_a;
  params.transpose_b = kase.transpose_b;
  params.lda = a_columns;
  params.ldb = b_columns;
  params.ldc = ldc;
  params.stride_a = static_cast<std::int64_t>(a_stride);
  params.stride_b = static_cast<std::int64_t>(b_stride);
  params.stride_c = static_cast<std::int64_t>(c_plane);
  params.alpha = kase.alpha;
  params.beta = kase.beta;

  if (kase.split > 0) {
    const std::string named = std::to_string(kase.split);
    setenv("NANOCHAT_WGMMA_SPLIT", named.c_str(), 1);
  }
  bool launched = false;
  std::vector<ComputeType> got;
  std::vector<float> got_fp32;
  if (kase.fp32_c) {
    got_fp32 = initial;
    launched = EmuLaunchGemmWgmmaToFp32(params, stored_a.data(),
                                        stored_b.data(), got_fp32.data());
  } else {
    got.resize(c_plane * planes);
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = AsCompute(initial[i]);
    launched = EmuLaunchGemmWgmma(params, stored_a.data(), stored_b.data(),
                                  got.data());
  }
  if (kase.split > 0) unsetenv("NANOCHAT_WGMMA_SPLIT");
  ASSERT_TRUE(launched) << kase.name << ": the tile refused the call";

  const double relative = kase.fp32_c ? 1e-3 : 4e-3;
  for (int plane = 0; plane < kase.batch; ++plane) {
    const std::size_t base = static_cast<std::size_t>(plane) * c_plane;
    for (int row = 0; row < kase.m; ++row) {
      for (int column = 0; column < ldc; ++column) {
        const std::size_t slot = base + static_cast<std::size_t>(row) * ldc +
                                 static_cast<std::size_t>(column);
        if (column >= kase.n) {
          // The row padding holds the value the call started with, so a store
          // past the output's last column is a failure and not a quiet write.
          const float held =
              kase.fp32_c ? got_fp32[slot] : static_cast<float>(got[slot]);
          EXPECT_EQ(held, kPadding)
              << kase.name << ": plane " << plane << ": the store wrote the "
              << "row padding at column " << column;
          continue;
        }
        if (kase.fp32_c) {
          ExpectClose(got_fp32[slot], want[slot], relative, "C", kase.name);
        } else {
          ExpectClose(static_cast<float>(got[slot]), want[slot], relative, "C",
                      kase.name);
        }
      }
    }
  }
  // The operand padding between two planes is the second statement of the same
  // rule: a plane read or written past its stride moves these values.
  for (int plane = 1; plane < kase.batch; ++plane) {
    const ComputeType* a =
        stored_a.data() + static_cast<std::size_t>(plane) * a_stride;
    const ComputeType* b =
        stored_b.data() + static_cast<std::size_t>(plane) * b_stride;
    for (std::size_t i = a_plane; i < a_stride; ++i) {
      EXPECT_EQ(static_cast<float>(a[i]), kPadding)
          << kase.name << ": the first operand's plane padding moved";
    }
    for (std::size_t i = b_plane; i < b_stride; ++i) {
      EXPECT_EQ(static_cast<float>(b[i]), kPadding)
          << kase.name << ": the second operand's plane padding moved";
    }
  }
  std::printf("gemm wgmma: %-32s batch %d %s\n", kase.name, kase.batch,
              ::testing::Test::HasFailure() ? "see above" : "ok");
}

}  // namespace

TEST(GemmWgmmaEmuTest, Harness) {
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

  // A row count that is not a whole number of the tile's rows. The map clamps
  // the store, so the rows past the output's last whole tile are computed and
  // dropped, and the beta read takes the row bound itself. The first case is a
  // decoding step: one row of a thousand.
  RunCase({"nt one row 1x256x64", 1, 256, 64, false, true, false, 1.0f, 0.0f});
  RunCase(
      {"nt one row beta 1x256x64", 1, 256, 64, false, true, false, 1.0f, 0.5f});
  RunCase(
      {"nt short row 8x256x64", 8, 256, 64, false, true, false, 1.0f, 0.25f});
  RunCase(
      {"nt ragged m 100x256x64", 100, 256, 64, false, true, false, 1.0f, 0.0f});
  // One row past a whole tile, so the second tile's padding is live.
  RunCase(
      {"nt ragged m 129x256x64", 129, 256, 64, false, true, false, 1.0f, 0.5f});
  RunCase(
      {"nn short row 4x192x64", 4, 192, 64, false, false, false, 1.0f, 0.0f});
  RunCase({"tn short row fp32 8x256x64", 8, 256, 64, true, false, true, 1.0f,
           0.5f});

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

  // --- The batch axis. One map holds every plane, `blockIdx.z` names the
  // plane, and the plane stride is the caller's own. A dense stack first, then
  // a padded one, so the stride is read and not assumed.
  RunBatchCase({"nt batch 3 dense", 128, 256, 64, 3, false, true, false, 1.0f,
                0.0f, 0, 0});
  RunBatchCase({"nt batch 2 padded beta", 128, 256, 64, 2, false, true, false,
                1.0f, 0.25f, 8, 0});
  RunBatchCase({"nn batch 2 padded", 128, 256, 128, 2, false, false, false,
                1.0f, 0.0f, 8, 0});
  RunBatchCase({"tn batch 2 fp32 padded", 128, 256, 128, 2, true, false, true,
                1.0f, 0.5f, 8, 0});
  // The reduction pass and the batch together: a split writes one slab of
  // partial planes a plane of the batch, and the reduction reads its own slab.
  RunBatchCase({"nt batch 2 split 2", 128, 256, 256, 2, false, true, false,
                1.0f, 0.3f, 0, 2});
  RunBatchCase({"tn batch 3 fp32 split 3", 128, 256, 192, 3, true, false, true,
                1.0f, 0.0f, 8, 3});

  // Every operand of this tile arrives in a box a tiled copy registered, so no
  // read of it may resolve through the block's window. The window answers only
  // for a tile the kernel stored by hand.
  EXPECT_EQ(nanochat::emu::WindowReads(), 0)
      << "a read resolved through the block's window";
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
