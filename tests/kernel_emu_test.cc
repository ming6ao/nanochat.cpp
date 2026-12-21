// tests/kernel_emu_test.cc -- the emulation engine's acceptance check.
//
// The test links two implementations of the same seam entry points:
//
//   * `nanochat::kernels::RmsNormForward` and friends from `//backends/cpu`,
//     the reference loops;
//   * `nanochat::kernels::EmuRmsNormForward` and friends from
//     `//tools/cuda_sim/emu:emulated_kernels`, the *real* device kernels from
//     `backends/cuda/kernels/{rms_norm,pointwise}.cu`, compiled by the host
//     compiler against the emulator's CUDA stubs.
//
// Comparing the two validates the emulator and the device code together: the
// device body is unchanged, so a mismatch is either an emulation defect or a
// genuine divergence between the device arithmetic and the reference. The
// reference accumulates in double and the device in float, so the comparison is
// tolerance-based. The atol/rtol split below is local to this test; records
// only the backend's overall tolerance, not a split.
//
// It also covers the two things the first cut missed: the warp shuffle path
// (the attention `WarpMax`/`WarpSum` pattern) and the fused-residual RmsNorm
// exports, which have no seam entry point but are part of the device family.
//
// The fused Muon path is the third comparison, and it is the one whose driver
// matters here: `muon_fused.cu` carries one phase-parameterised device function
// behind two drivers, and this engine can run only the *phase* driver, one
// launch per phase execution. The cooperative driver separates its phase
// executions with a grid barrier, and the engine runs the blocks of a grid one
// at a time, so such a barrier would wait for blocks it has not scheduled: it
// cannot be expressed here and must not be added as a case. The engine answers
// 0 for `cudaDevAttrCooperativeLaunch` for the same reason, which is what makes
// the phase loop the driver a simulated run takes; the cooperative driver is
// compared with the phase driver on a real device by
// `//backends/cuda/kernels:muon_fused_gpu_test`, which is where a case for it
// belongs.
//
// CPU only: no GPU, no driver, no toolkit. The launch geometry is chosen so
// that the block-wide reductions, the grid stride, and the multi-block path are
// all exercised.

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "backends/cuda/kernels/muon_fused.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/emu_compare.h"
#include "tools/cuda_sim/emu/cuda_emu.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::ComputeType;
using nanochat::CopyDir;
using nanochat::PointwiseOp;
using nanochat::PointwiseParams;
using nanochat::RmsNormParams;
using nanochat::cuda_kernels::EmuRmsNormBackwardFusedResidual;
using nanochat::cuda_kernels::EmuRmsNormForwardFusedResidual;
using nanochat::kernels::EmuMuonUpdate;
using nanochat::kernels::EmuPointwiseBackward;
using nanochat::kernels::EmuPointwiseForward;
using nanochat::kernels::EmuRmsNormBackward;
using nanochat::kernels::EmuRmsNormForward;
using nanochat::kernels::MuonUpdate;
using nanochat::kernels::PointwiseBackward;
using nanochat::kernels::PointwiseForward;
using nanochat::kernels::RmsNormBackward;
using nanochat::kernels::RmsNormForward;

using nanochat::test::emu::ExpectClose;
using nanochat::test::emu::Format;
using nanochat::test::emu::MakeInput;
using nanochat::test::emu::ToFloat;
using nanochat::test::emu::ToStorage;

// The families merged from `family_emu_test`.
using nanochat::AdamWParams;
using nanochat::ClassifierParams;
using nanochat::QkPrepParams;
using nanochat::kernels::SmearParams;

// For the assertions that are about the run and not about a value: which driver
// ran, how many launches it made, and whether a cooperative launch was
// recorded.
void ExpectTrue(bool condition, const std::string& what) {
  EXPECT_TRUE(condition) << what;
}

void CheckRmsNormForward(int rows, int dim) {
  const RmsNormParams params{rows, dim, 1e-5f};
  const std::size_t count = static_cast<std::size_t>(rows) * dim;
  const std::vector<ComputeType> input =
      ToStorage(MakeInput(count, 2.0f, 11 + rows * 100 + dim));

  std::vector<ComputeType> reference_out(count);
  std::vector<ComputeType> emulated_out(count);
  std::vector<float> reference_rstd(static_cast<std::size_t>(rows));
  std::vector<float> emulated_rstd(static_cast<std::size_t>(rows));
  RmsNormForward(params, input.data(), reference_out.data(),
                 reference_rstd.data());
  EmuRmsNormForward(params, input.data(), emulated_out.data(),
                    emulated_rstd.data());

  const std::string what = Format("rms_norm forward rows=%d dim=%d", rows, dim);
  ExpectClose(ToFloat(emulated_out), ToFloat(reference_out), what);
  ExpectClose(emulated_rstd, reference_rstd, what + " rstd");
}

void CheckRmsNormBackward(int rows, int dim) {
  const RmsNormParams params{rows, dim, 1e-5f};
  const std::size_t count = static_cast<std::size_t>(rows) * dim;
  const std::vector<ComputeType> x =
      ToStorage(MakeInput(count, 2.0f, 23 + rows * 100 + dim));
  const std::vector<ComputeType> dy =
      ToStorage(MakeInput(count, 0.75f, 41 + rows * 100 + dim));

  // The saved statistic is the forward's, so it is computed once by the
  // reference and handed to both backward paths.
  std::vector<float> rstd(static_cast<std::size_t>(rows));
  std::vector<ComputeType> forward_out(count);
  RmsNormForward(params, x.data(), forward_out.data(), rstd.data());

  std::vector<ComputeType> reference = dy;
  std::vector<ComputeType> emulated = dy;
  RmsNormBackward(params, x.data(), dy.data(), rstd.data(), reference.data());
  EmuRmsNormBackward(params, x.data(), dy.data(), rstd.data(), emulated.data());

  ExpectClose(ToFloat(emulated), ToFloat(reference),
              Format("rms_norm backward rows=%d dim=%d", rows, dim));
}

// The geometry a code reads, or zeros when the count carries none. `kRowScale`
// reads `row_width`, and `kRotatePair` reads `row_width` as the head width, the
// head rows through `heads`, and the table position through `seq`. The widths
// divide the count and the head rows divide the head width's rows, which is the
// family's own guard: a geometry the family would reject proves nothing.
struct Geometry {
  int row_width = 0;
  int heads = 0;
  int seq = 0;
};

Geometry GeometryFor(PointwiseOp op, int n) {
  Geometry geometry;
  if (op == PointwiseOp::kRowScale) {
    for (int width : {8, 4, 2, 1}) {
      if (n % width == 0) {
        geometry.row_width = width;
        break;
      }
    }
    return geometry;
  }
  if (op != PointwiseOp::kRotatePair) return geometry;
  for (int width : {8, 4, 2}) {
    if (n % width != 0) continue;
    const int rows = n / width;
    for (int heads = rows; heads >= 1; --heads) {
      if (rows % heads != 0) continue;
      geometry.row_width = width;
      geometry.heads = heads;
      geometry.seq = rows / heads;
      return geometry;
    }
  }
  return geometry;
}

// The operand, in the domain of the code. `kLog` and `kRsqrt` each answer a NaN
// outside their domain on the reference and on the device alike, and a NaN
// against a NaN is not a comparison, so the two stay positive.
std::vector<ComputeType> OperandValues(PointwiseOp op, int n, float scale,
                                       int seed) {
  std::vector<float> values =
      MakeInput(static_cast<std::size_t>(n), scale, seed);
  if (op == PointwiseOp::kLog || op == PointwiseOp::kRsqrt) {
    for (float& value : values) value = std::fabs(value) + 0.25f;
  }
  return ToStorage(values);
}

// The two tables the rotation reads: one value per table position and head
// element, so a wrong table index changes the result.
void FillTables(const Geometry& geometry, std::vector<float>* cos_table,
                std::vector<float>* sin_table) {
  const int half = geometry.row_width / 2;
  const int positions = geometry.seq * half;
  cos_table->assign(static_cast<std::size_t>(positions), 0.0f);
  sin_table->assign(static_cast<std::size_t>(positions), 0.0f);
  for (int position = 0; position < positions; ++position) {
    const float angle = 0.1f * static_cast<float>(position + 1);
    (*cos_table)[static_cast<std::size_t>(position)] = std::cos(angle);
    (*sin_table)[static_cast<std::size_t>(position)] = std::sin(angle);
  }
}

// The parameter block a code reads, geometry included.
PointwiseParams PointwiseParamsFor(PointwiseOp op, int n,
                                   const Geometry& geometry,
                                   const std::vector<float>& cos_table,
                                   const std::vector<float>& sin_table,
                                   float alpha, float beta) {
  PointwiseParams params;
  params.op = op;
  params.count = n;
  params.alpha = alpha;
  params.beta = beta;
  params.row_width = geometry.row_width;
  params.heads = geometry.heads;
  params.seq = geometry.seq;
  params.cos_table = cos_table.empty() ? nullptr : cos_table.data();
  params.sin_table = sin_table.empty() ? nullptr : sin_table.data();
  return params;
}

void CheckPointwiseForward(PointwiseOp op, int n) {
  const std::vector<ComputeType> a = OperandValues(op, n, 3.0f, 7);
  const std::vector<ComputeType> b = OperandValues(op, n, 1.5f, 9);
  const float alpha = 0.75f;
  const float beta = 1.25f;
  const Geometry geometry = GeometryFor(op, n);
  std::vector<float> cos_table;
  std::vector<float> sin_table;
  FillTables(geometry, &cos_table, &sin_table);

  std::vector<ComputeType> reference(static_cast<std::size_t>(n));
  std::vector<ComputeType> emulated(static_cast<std::size_t>(n));
  const PointwiseParams params =
      PointwiseParamsFor(op, n, geometry, cos_table, sin_table, alpha, beta);
  PointwiseForward(params, a.data(), b.data(), reference.data());
  EmuPointwiseForward(params, a.data(), b.data(), emulated.data());

  ExpectClose(ToFloat(emulated), ToFloat(reference),
              Format("pointwise forward op=%d n=%d width=%d heads=%d seq=%d",
                     static_cast<int>(op), n, geometry.row_width,
                     geometry.heads, geometry.seq));
}

void CheckPointwiseBackward(PointwiseOp op, int n) {
  const std::vector<ComputeType> a = OperandValues(op, n, 3.0f, 13);
  const std::vector<ComputeType> b = OperandValues(op, n, 1.5f, 17);
  const std::vector<ComputeType> dy = OperandValues(op, n, 0.5f, 19);
  const float alpha = 0.75f;
  const float beta = 1.25f;
  const Geometry geometry = GeometryFor(op, n);
  std::vector<float> cos_table;
  std::vector<float> sin_table;
  FillTables(geometry, &cos_table, &sin_table);

  // The backward entry point accepts a null gradient pointer for either operand
  // (the device kernel checks `da != nullptr` / `db != nullptr`). Assert the
  // null-output contract by comparing whichever outputs are requested in each
  // of the three configurations: both, `da` only, and `db` only.
  for (int config = 0; config < 3; ++config) {
    const bool want_da = config != 2;
    const bool want_db = config != 1;
    std::vector<ComputeType> reference_da(static_cast<std::size_t>(n));
    std::vector<ComputeType> reference_db(static_cast<std::size_t>(n));
    std::vector<ComputeType> emulated_da(static_cast<std::size_t>(n));
    std::vector<ComputeType> emulated_db(static_cast<std::size_t>(n));
    ComputeType* ref_a = want_da ? reference_da.data() : nullptr;
    ComputeType* ref_b = want_db ? reference_db.data() : nullptr;
    ComputeType* emu_a = want_da ? emulated_da.data() : nullptr;
    ComputeType* emu_b = want_db ? emulated_db.data() : nullptr;
    const PointwiseParams params =
        PointwiseParamsFor(op, n, geometry, cos_table, sin_table, alpha, beta);
    PointwiseBackward(params, a.data(), b.data(), dy.data(), ref_a, ref_b);
    EmuPointwiseBackward(params, a.data(), b.data(), dy.data(), emu_a, emu_b);
    if (want_da) {
      ExpectClose(ToFloat(emulated_da), ToFloat(reference_da),
                  Format("pointwise backward op=%d n=%d da config=%d",
                         static_cast<int>(op), n, config));
    }
    if (want_db) {
      ExpectClose(ToFloat(emulated_db), ToFloat(reference_db),
                  Format("pointwise backward op=%d n=%d db config=%d",
                         static_cast<int>(op), n, config));
    }
  }
}

// The emulator's warp shuffle, on the exact five-exchange pattern
// attention.cu's `WarpMax`/`WarpSum` use (`__shfl_xor_sync` for offsets 1, 2,
// 4, 8, 16). The second warp barrier in `Shfl` is what makes sequential
// exchanges safe: without it a released lane can overwrite its slot before a
// peer reads it.
__global__ void WarpMaxKernel(const float* in, float* out, int n) {
  const int lane = threadIdx.x;
  float value = lane < n ? in[lane] : -3.0e38f;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, value, offset);
    value = std::fmax(value, other);
  }
  out[lane] = value;
}

void CheckWarpShuffles() {
  std::vector<float> in(32);
  std::vector<float> out(32, 0.0f);
  for (int i = 0; i < 32; ++i) {
    in[static_cast<std::size_t>(i)] =
        3.0f * std::sin(static_cast<float>(i) * 0.7f) - 0.25f;
  }
  const float want = *std::max_element(in.begin(), in.end());
  nanochat::emu::LaunchEmulatedKernel(WarpMaxKernel, dim3(1), dim3(32), 0,
                                      in.data(), out.data(), 32);
  for (int lane = 0; lane < 32; ++lane) {
    ExpectClose({out[static_cast<std::size_t>(lane)]}, {want},
                Format("warp shuffle lane %d", lane));
  }
}

// The fused-residual RmsNorm exports are private to the RmsNorm family (they
// are not in the frozen seam), so an independent host reference stands in for
// the CPU kernel. Semantics: residual_out = x + residual_in; out = rmsnorm of
// that.
void CheckRmsNormFusedResidualForward(int rows, int dim) {
  const RmsNormParams params{rows, dim, 1e-5f};
  const std::size_t count = static_cast<std::size_t>(rows) * dim;
  const std::vector<ComputeType> x =
      ToStorage(MakeInput(count, 2.0f, 101 + rows * 100 + dim));
  const std::vector<ComputeType> incoming =
      ToStorage(MakeInput(count, 1.5f, 211 + rows * 100 + dim));

  std::vector<ComputeType> residual = incoming;
  std::vector<ComputeType> out(count);
  std::vector<float> rstd(static_cast<std::size_t>(rows));
  EmuRmsNormForwardFusedResidual(params, x.data(), residual.data(), out.data(),
                                 rstd.data());

  std::vector<float> want_residual(count);
  std::vector<float> want_out(count);
  std::vector<float> want_rstd(static_cast<std::size_t>(rows));
  for (int row = 0; row < rows; ++row) {
    double sum_sq = 0.0;
    for (int d = 0; d < dim; ++d) {
      const std::size_t i = static_cast<std::size_t>(row) * dim + d;
      const double v = static_cast<double>(ToFloat(x[i])) +
                       static_cast<double>(ToFloat(incoming[i]));
      want_residual[i] = static_cast<float>(v);
      sum_sq += v * v;
    }
    const double r = 1.0 / std::sqrt(sum_sq / dim + 1e-5);
    want_rstd[static_cast<std::size_t>(row)] = static_cast<float>(r);
    for (int d = 0; d < dim; ++d) {
      const std::size_t i = static_cast<std::size_t>(row) * dim + d;
      want_out[i] = static_cast<float>(want_residual[i] * r);
    }
  }
  const std::string what =
      Format("rms_norm fused residual forward rows=%d dim=%d", rows, dim);
  ExpectClose(ToFloat(residual), want_residual, what + " residual");
  ExpectClose(ToFloat(out), want_out, what + " out");
  ExpectClose(rstd, want_rstd, what + " rstd");
}

void CheckRmsNormFusedResidualBackward(int rows, int dim) {
  const RmsNormParams params{rows, dim, 1e-5f};
  const std::size_t count = static_cast<std::size_t>(rows) * dim;
  const std::vector<ComputeType> x =
      ToStorage(MakeInput(count, 2.0f, 307 + rows * 100 + dim));
  const std::vector<ComputeType> incoming =
      ToStorage(MakeInput(count, 1.5f, 401 + rows * 100 + dim));
  const std::vector<ComputeType> dy =
      ToStorage(MakeInput(count, 0.75f, 503 + rows * 100 + dim));

  std::vector<ComputeType> residual = incoming;
  std::vector<ComputeType> out(count);
  std::vector<float> rstd(static_cast<std::size_t>(rows));
  EmuRmsNormForwardFusedResidual(params, x.data(), residual.data(), out.data(),
                                 rstd.data());

  std::vector<ComputeType> dx(count);
  std::vector<ComputeType> dresidual(count);
  EmuRmsNormBackwardFusedResidual(params, residual.data(), rstd.data(),
                                  dy.data(), dx.data(), dresidual.data());

  // Both gradients receive the same value: g = r*dy - (r^3*dot(v,dy)/dim)*v.
  std::vector<float> want(count);
  for (int row = 0; row < rows; ++row) {
    double dot = 0.0;
    for (int d = 0; d < dim; ++d) {
      const std::size_t i = static_cast<std::size_t>(row) * dim + d;
      dot += static_cast<double>(ToFloat(residual[i])) *
             static_cast<double>(ToFloat(dy[i]));
    }
    const double r = rstd[static_cast<std::size_t>(row)];
    const double coeff = r * r * r * dot / dim;
    for (int d = 0; d < dim; ++d) {
      const std::size_t i = static_cast<std::size_t>(row) * dim + d;
      want[i] =
          static_cast<float>(r * static_cast<double>(ToFloat(dy[i])) -
                             coeff * static_cast<double>(ToFloat(residual[i])));
    }
  }
  const std::string what =
      Format("rms_norm fused residual backward rows=%d dim=%d", rows, dim);
  ExpectClose(ToFloat(dx), want, what + " dx");
  ExpectClose(ToFloat(dresidual), want, what + " dresidual");
}

// The emulated fp8 cast against the CPU reference. Both use the shared rounding
// header, so the bytes and the dequantization value must match exactly.
void CheckQuantizeFp8() {
  constexpr int kCount = 64;
  const std::vector<float> source =
      MakeInput(static_cast<std::size_t>(kCount), 2.0f, 7);
  std::vector<ComputeType> input(static_cast<std::size_t>(kCount));
  for (int i = 0; i < kCount; ++i) {
    input[static_cast<std::size_t>(i)] =
        nanochat::ComputeFromFloat(source[static_cast<std::size_t>(i)]);
  }
  for (nanochat::Fp8Format format :
       {nanochat::Fp8Format::kE4M3, nanochat::Fp8Format::kE5M2}) {
    std::vector<std::uint8_t> reference(static_cast<std::size_t>(kCount), 0);
    std::vector<std::uint8_t> emulated(static_cast<std::size_t>(kCount), 0);
    float reference_dequant = 0.0f;
    float emulated_dequant = 0.0f;
    nanochat::QuantizeFp8Params params;
    params.count = kCount;
    params.format = format;
    nanochat::kernels::QuantizeFp8(params, input.data(), reference.data(),
                                   &reference_dequant);
    nanochat::kernels::EmuQuantizeFp8(params, input.data(), emulated.data(),
                                      &emulated_dequant);
    ExpectClose({reference_dequant}, {emulated_dequant}, "fp8 dequantization");
    for (int i = 0; i < kCount; ++i) {
      const std::size_t index = static_cast<std::size_t>(i);
      ASSERT_EQ(emulated[index], reference[index])
          << Format("fp8 byte %d differs: emulated 0x%02X vs reference 0x%02X",
                    i, emulated[index], reference[index]);
    }
    // The shaped transposed cast lands the same bytes in the transposed
    // layout. This is the path the fp8 linear backward uses.
    std::fill(reference.begin(), reference.end(), 0);
    std::fill(emulated.begin(), emulated.end(), 0);
    nanochat::QuantizeFp8Params transposed = params;
    transposed.rows = 4;
    transposed.cols = 16;
    transposed.layout = nanochat::Fp8Layout::kTransposed;
    nanochat::kernels::QuantizeFp8(transposed, input.data(), reference.data(),
                                   &reference_dequant);
    nanochat::kernels::EmuQuantizeFp8(transposed, input.data(), emulated.data(),
                                      &emulated_dequant);
    ExpectClose({reference_dequant}, {emulated_dequant},
                "fp8 transposed dequantization");
    for (int i = 0; i < kCount; ++i) {
      const std::size_t index = static_cast<std::size_t>(i);
      ASSERT_EQ(emulated[index], reference[index])
          << Format("fp8 transposed byte %d differs", i);
    }
    // The dual-layout cast writes both layouts from one scale and one pass.
    std::vector<std::uint8_t> ref_row(static_cast<std::size_t>(kCount), 0);
    std::vector<std::uint8_t> ref_transposed(static_cast<std::size_t>(kCount),
                                             0);
    std::vector<std::uint8_t> emu_row(static_cast<std::size_t>(kCount), 0);
    std::vector<std::uint8_t> emu_transposed(static_cast<std::size_t>(kCount),
                                             0);
    nanochat::QuantizeFp8Params both = params;
    both.rows = 4;
    both.cols = 16;
    nanochat::kernels::QuantizeFp8Both(both, input.data(), ref_row.data(),
                                       ref_transposed.data(),
                                       &reference_dequant);
    nanochat::kernels::EmuQuantizeFp8Both(both, input.data(), emu_row.data(),
                                          emu_transposed.data(),
                                          &emulated_dequant);
    ExpectClose({reference_dequant}, {emulated_dequant},
                "fp8 dual dequantization");
    for (int i = 0; i < kCount; ++i) {
      const std::size_t index = static_cast<std::size_t>(i);
      ASSERT_EQ(emu_row[index], ref_row[index])
          << Format("fp8 dual row byte %d differs", i);
      ASSERT_EQ(emu_transposed[index], ref_transposed[index])
          << Format("fp8 dual transposed byte %d differs", i);
    }
  }
  // A tile-aligned shape exercises the vectorized dual-layout cast.
  constexpr int kBothRows = 64;
  constexpr int kBothCols = 64;
  constexpr int kBothCount = kBothRows * kBothCols;
  const std::vector<float> both_source =
      MakeInput(static_cast<std::size_t>(kBothCount), 2.0f, 9);
  std::vector<ComputeType> both_input(static_cast<std::size_t>(kBothCount));
  for (int i = 0; i < kBothCount; ++i) {
    both_input[static_cast<std::size_t>(i)] =
        nanochat::ComputeFromFloat(both_source[static_cast<std::size_t>(i)]);
  }
  for (nanochat::Fp8Format format :
       {nanochat::Fp8Format::kE4M3, nanochat::Fp8Format::kE5M2}) {
    std::vector<std::uint8_t> ref_row(kBothCount, 0);
    std::vector<std::uint8_t> ref_transposed(kBothCount, 0);
    std::vector<std::uint8_t> emu_row(kBothCount, 0);
    std::vector<std::uint8_t> emu_transposed(kBothCount, 0);
    float reference_dequant = 0.0f;
    float emulated_dequant = 0.0f;
    nanochat::QuantizeFp8Params both;
    both.count = kBothCount;
    both.rows = kBothRows;
    both.cols = kBothCols;
    both.format = format;
    nanochat::kernels::QuantizeFp8Both(both, both_input.data(), ref_row.data(),
                                       ref_transposed.data(),
                                       &reference_dequant);
    nanochat::kernels::EmuQuantizeFp8Both(both, both_input.data(),
                                          emu_row.data(), emu_transposed.data(),
                                          &emulated_dequant);
    ExpectClose({reference_dequant}, {emulated_dequant},
                "fp8 tiled dual dequantization");
    for (int i = 0; i < kBothCount; ++i) {
      const std::size_t index = static_cast<std::size_t>(i);
      ASSERT_EQ(emu_row[index], ref_row[index])
          << Format("fp8 tiled dual row byte %d differs", i);
      ASSERT_EQ(emu_transposed[index], ref_transposed[index])
          << Format("fp8 tiled dual transposed byte %d differs", i);
    }
  }
}

// The value gate: the emulated kernel against the CPU reference. This is the
// `extern __shared__` path the executed-source rewrite covers.
void CheckValueGate(int rows, int kv_heads, int head_dim) {
  const int hidden = 32;
  const int gate_channels = 12;
  const int value_count = rows * kv_heads * head_dim;
  const int gate_count = rows * kv_heads;
  const int h_count = rows * hidden;
  const int w_count = kv_heads * gate_channels;

  const std::vector<float> h_f = MakeInput(h_count, 1.0f, 11);
  const std::vector<float> ve_f = MakeInput(value_count, 1.0f, 13);
  const std::vector<float> w_f = MakeInput(w_count, 1.0f, 17);
  std::vector<ComputeType> h(h_count), ve(value_count), w(w_count);
  for (int i = 0; i < h_count; ++i) h[i] = nanochat::ComputeFromFloat(h_f[i]);
  for (int i = 0; i < value_count; ++i) {
    ve[i] = nanochat::ComputeFromFloat(ve_f[i]);
  }
  for (int i = 0; i < w_count; ++i) w[i] = nanochat::ComputeFromFloat(w_f[i]);

  const ComputeType zero = nanochat::ComputeFromFloat(0.0f);
  std::vector<ComputeType> v_ref(value_count, zero);
  std::vector<ComputeType> gate_ref(gate_count, zero);
  std::vector<ComputeType> v_emu(value_count, zero);
  std::vector<ComputeType> gate_emu(gate_count, zero);
  nanochat::kernels::ValueGateForward(rows, hidden, kv_heads, head_dim,
                                      h.data(), ve.data(), w.data(),
                                      v_ref.data(), gate_ref.data());
  nanochat::kernels::EmuValueGateForward(rows, hidden, kv_heads, head_dim,
                                         h.data(), ve.data(), w.data(),
                                         v_emu.data(), gate_emu.data());
  ExpectClose(ToFloat(v_ref), ToFloat(v_emu), "value gate forward v");
  ExpectClose(ToFloat(gate_ref), ToFloat(gate_emu), "value gate forward gate");

  // The backward. `gate_w_grad` and `dh` accumulate, so they start at zero.
  const std::vector<float> dv_f = MakeInput(value_count, 1.0f, 19);
  std::vector<ComputeType> dv(value_count);
  for (int i = 0; i < value_count; ++i) {
    dv[i] = nanochat::ComputeFromFloat(dv_f[i]);
  }
  std::vector<float> wgrad_ref(w_count, 0.0f);
  std::vector<float> wgrad_emu(w_count, 0.0f);
  std::vector<ComputeType> dh_ref(h_count, zero);
  std::vector<ComputeType> dh_emu(h_count, zero);
  std::vector<ComputeType> dve_ref(value_count, zero);
  std::vector<ComputeType> dve_emu(value_count, zero);
  nanochat::kernels::ValueGateBackward(
      rows, hidden, kv_heads, head_dim, h.data(), ve.data(), w.data(),
      gate_ref.data(), dv.data(), wgrad_ref.data(), dh_ref.data(),
      dve_ref.data());
  nanochat::kernels::EmuValueGateBackward(
      rows, hidden, kv_heads, head_dim, h.data(), ve.data(), w.data(),
      gate_ref.data(), dv.data(), wgrad_emu.data(), dh_emu.data(),
      dve_emu.data());
  ExpectClose(wgrad_ref, wgrad_emu, "value gate backward gate_w_grad");
  ExpectClose(ToFloat(dh_ref), ToFloat(dh_emu), "value gate backward dh");
  ExpectClose(ToFloat(dve_ref), ToFloat(dve_emu), "value gate backward dve");
}

// The fused Muon path: one device function behind two drivers
// (`backends/cuda/kernels/muon_fused.cu`to 6), compared with the CPU reference
// at tiny shapes.
//
// Only the *phase* driver can run here, and not because a feature is missing.
// The cooperative driver separates its phase executions with `grid.sync()`, and
// this engine runs the blocks of a grid one at a time: a barrier that waits for
// every block of the grid would wait for blocks the engine has not scheduled
// yet, so a cooperative launch could not be expressed and could not be reached.
// The engine answers 0 for `cudaDevAttrCooperativeLaunch` for the same reason,
// which is what sends `MuonFusedUpdate` to the phase loop, and the assertions
// below pin that: the run reports the phase driver, it is not a fallback, it
// makes one launch per phase execution, and no cooperative launch is recorded.
// A cooperative case belongs to the T1 GPU gate
// (`//backends/cuda/kernels:muon_fused_gpu_test`), which runs both drivers on
// one device body and compares them with each other; adding one here would
// deadlock the block-at-a-time engine rather than test anything.
//
// The reference is `//backends/cpu`'s `MuonUpdate`, the same arithmetic the
// frozen seam ships, so a mismatch is either an emulation defect or a genuine
// divergence between the fused device arithmetic and the reference. The fused
// schedule loads `float4` quads of `ComputeType`, so it is the fp32 schedule
// only; a bf16 build keeps the multi-launch cuBLAS path (`MuonFusedSelected`
// reports false there) and this check is skipped.
void CheckMuonFusedPhaseDriver(int num_params, int rows, int cols, int red_dim,
                               bool nesterov, int ns_steps) {
  using nanochat::MuonParams;
  using nanochat::kernels::EmuMuonFusedUpdate;
  using nanochat::kernels::MuonFusedDriver;
  using nanochat::kernels::MuonFusedExecutions;
  using nanochat::kernels::MuonFusedOptions;
  using nanochat::kernels::MuonFusedPartialDoubles;
  using nanochat::kernels::MuonFusedRun;
  using nanochat::kernels::MuonFusedScratchFloats;
  using nanochat::kernels::MuonFusedWorkspaceElements;

  const int mat = rows * cols;
  const int total = num_params * mat;
  // The per-matrix extent of the factored second moment, the rule the kernel,
  // the multi-launch path, and the reference all apply.
  const bool reduce_cols = red_dim == -1 || (red_dim != -2 && rows >= cols);
  const int red_index = reduce_cols ? rows : cols;

  MuonParams params;
  params.num_params = num_params;
  params.rows = rows;
  params.cols = cols;
  params.lr = 0.02f;
  params.momentum = 0.95f;
  params.beta2 = 0.9f;
  params.weight_decay = 0.01f;
  params.ns_steps = ns_steps;
  params.red_dim = red_dim;
  params.nesterov = nesterov;

  const int seed = 131 + 977 * num_params + 31 * rows + 17 * cols +
                   7 * (ns_steps + 1) + 3 * static_cast<int>(nesterov) +
                   (red_dim == -2 ? 1 : 0);
  const std::vector<float> grads =
      MakeInput(static_cast<std::size_t>(total), 1.0f, seed);
  const std::vector<float> start =
      MakeInput(static_cast<std::size_t>(total), 1.0f, seed + 1);

  // One copy of the optimizer state per implementation: the gradient is
  // read-only, everything else is updated in place by both.
  std::vector<float> master_ref = start;
  std::vector<ComputeType> values_ref = ToStorage(start);
  std::vector<float> buf1_ref(static_cast<std::size_t>(total), 0.0f);
  std::vector<float> buf2_ref(static_cast<std::size_t>(num_params) * red_index,
                              0.0f);
  MuonUpdate(params, grads.data(), master_ref.data(), values_ref.data(),
             buf1_ref.data(), buf2_ref.data());

  std::vector<float> master_emu = start;
  std::vector<ComputeType> values_emu = ToStorage(start);
  std::vector<float> buf1_emu(static_cast<std::size_t>(total), 0.0f);
  std::vector<float> buf2_emu(static_cast<std::size_t>(num_params) * red_index,
                              0.0f);
  // The caller-owned buffers the fused schedule works in, sized with the
  // header's own helpers: `[x | xn | a | b]` in `workspace`, `[stat | vmean |
  // scale]` in `scratch`, and the per-matrix partials in `partials`.
  std::vector<ComputeType> workspace(
      MuonFusedWorkspaceElements(num_params, rows, cols));
  std::vector<float> scratch(MuonFusedScratchFloats(num_params, rows, cols));
  std::vector<double> partials(MuonFusedPartialDoubles(num_params, rows, cols));

  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  const std::int64_t launches_before = stats.launches;
  const std::int64_t cooperative_before = stats.cooperative_launches;
  const MuonFusedRun run = EmuMuonFusedUpdate(
      params, grads.data(), master_emu.data(), values_emu.data(),
      buf1_emu.data(), buf2_emu.data(), workspace.data(), scratch.data(),
      partials.data(), MuonFusedOptions());

  const std::string what = Format(
      "muon fused phase driver params=%d rows=%d cols=%d red_dim=%d "
      "nesterov=%d ns_steps=%d",
      num_params, rows, cols, red_dim, static_cast<int>(nesterov), ns_steps);
  ExpectTrue(run.driver == MuonFusedDriver::kPhase,
             what + ": the emulator runs the phase driver");
  ExpectTrue(!run.fell_back,
             what + ": the phase driver is the chosen driver, not a fallback");
  ExpectTrue(stats.launches - launches_before == MuonFusedExecutions(ns_steps),
             what + ": one launch per phase execution");
  ExpectTrue(stats.cooperative_launches == cooperative_before,
             what + ": no cooperative launch is recorded");

  ExpectClose(master_emu, master_ref, what + " master");
  ExpectClose(ToFloat(values_emu), ToFloat(values_ref), what + " values");
  ExpectClose(buf1_emu, buf1_ref, what + " buf1");
  ExpectClose(buf2_emu, buf2_ref, what + " buf2");
}

// The seam's Muon entry: the multi-launch path, compared with the CPU
// reference.
//
// `MuonUpdate` is the one seam entry the Muon stage keeps, and `muon.cu`
// implements it: the momentum, the equilibration, three Polar Express products
// over the stack through `MuonBatchedGemm`, the renormalisation, the NorMuon
// moments, and the cautious weight decay. The fused driver is behind the same
// entry by shape (`MuonFusedSelected`), and its threshold is zero, so every
// group reaches the path this case drives. The fused driver has its own case
// above, on its own launcher.
//
// The one library call the path makes is answered by the engine's stand-in
// (`muon_gemm_emu.cc`), which forwards to the seam's `Gemm`: a cuBLAS call and
// no device code, so there is nothing else to compile.
void CheckMuonMultiLaunch(int num_params, int rows, int cols, int red_dim,
                          bool nesterov, int ns_steps) {
  using nanochat::MuonParams;

  const int mat = rows * cols;
  const int total = num_params * mat;
  const bool reduce_cols = red_dim == -1 || (red_dim != -2 && rows >= cols);
  const int red_index = reduce_cols ? rows : cols;

  MuonParams params;
  params.num_params = num_params;
  params.rows = rows;
  params.cols = cols;
  params.lr = 0.02f;
  params.momentum = 0.95f;
  params.beta2 = 0.9f;
  params.weight_decay = 0.01f;
  params.ns_steps = ns_steps;
  params.red_dim = red_dim;
  params.nesterov = nesterov;

  const int seed = 733 + 613 * num_params + 41 * rows + 23 * cols +
                   11 * (ns_steps + 1) + 5 * static_cast<int>(nesterov) +
                   (red_dim == -2 ? 1 : 0);
  const std::vector<float> grads =
      MakeInput(static_cast<std::size_t>(total), 1.0f, seed);
  const std::vector<float> start =
      MakeInput(static_cast<std::size_t>(total), 1.0f, seed + 1);

  std::vector<float> master_ref = start;
  std::vector<ComputeType> values_ref = ToStorage(start);
  std::vector<float> buf1_ref(static_cast<std::size_t>(total), 0.0f);
  std::vector<float> buf2_ref(static_cast<std::size_t>(num_params) * red_index,
                              0.0f);
  MuonUpdate(params, grads.data(), master_ref.data(), values_ref.data(),
             buf1_ref.data(), buf2_ref.data());

  std::vector<float> master_emu = start;
  std::vector<ComputeType> values_emu = ToStorage(start);
  std::vector<float> buf1_emu(static_cast<std::size_t>(total), 0.0f);
  std::vector<float> buf2_emu(static_cast<std::size_t>(num_params) * red_index,
                              0.0f);

  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  const std::int64_t launches_before = stats.launches;
  EmuMuonUpdate(params, grads.data(), master_emu.data(), values_emu.data(),
                buf1_emu.data(), buf2_emu.data());

  const std::string what = Format(
      "muon multi-launch params=%d rows=%d cols=%d red_dim=%d nesterov=%d "
      "ns_steps=%d",
      num_params, rows, cols, red_dim, static_cast<int>(nesterov), ns_steps);
  // The shape rule sends every group here, so the launch count is the
  // multi-launch path's many launches and not the fused driver's handful.
  ExpectTrue(stats.launches - launches_before > 8,
             what + ": the multi-launch path issued its launches");

  ExpectClose(master_emu, master_ref, what + " master");
  ExpectClose(ToFloat(values_emu), ToFloat(values_ref), what + " values");
  ExpectClose(buf1_emu, buf1_ref, what + " buf1");
  ExpectClose(buf2_emu, buf2_ref, what + " buf2");
}

// Attention: the emulated kernels against the CPU reference. The fused windowed
// forward uses `extern __shared__`, which the executed-source rewrite covers.
void CheckAttention(const nanochat::AttentionParams& params) {
  const int dim = params.head_dim;
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int q_count = params.batch * params.seq * params.num_heads * dim;
  const int k_count = params.batch * kv_len * params.num_kv_heads * dim;
  const int stats_count = params.batch * params.num_heads * params.seq * 2;

  const std::vector<float> q_f = MakeInput(q_count, 1.0f, 23);
  const std::vector<float> k_f = MakeInput(k_count, 1.0f, 29);
  const std::vector<float> v_f = MakeInput(k_count, 1.0f, 31);
  std::vector<ComputeType> q(q_count), k(k_count), v(k_count);
  for (int i = 0; i < q_count; ++i) q[i] = nanochat::ComputeFromFloat(q_f[i]);
  for (int i = 0; i < k_count; ++i) k[i] = nanochat::ComputeFromFloat(k_f[i]);
  for (int i = 0; i < k_count; ++i) v[i] = nanochat::ComputeFromFloat(v_f[i]);

  const ComputeType zero = nanochat::ComputeFromFloat(0.0f);
  std::vector<ComputeType> out_ref(q_count, zero);
  std::vector<ComputeType> out_emu(q_count, zero);
  std::vector<float> stats_ref(stats_count, 0.0f);
  std::vector<float> stats_emu(stats_count, 0.0f);
  nanochat::kernels::AttentionForward(params, q.data(), k.data(), v.data(),
                                      out_ref.data(), stats_ref.data());
  nanochat::kernels::EmuAttentionForward(params, q.data(), k.data(), v.data(),
                                         out_emu.data(), stats_emu.data());
  ExpectClose(ToFloat(out_ref), ToFloat(out_emu), "attention forward out");
  ExpectClose(stats_ref, stats_emu, "attention forward stats");
}

// The backward, on the same shapes and through the same reference forward. The
// reference's `stats` and `out` go to both backwards, so the comparison
// isolates the backward's own arithmetic from the forward's.
void CheckAttentionBackward(const nanochat::AttentionParams& params) {
  const int dim = params.head_dim;
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int q_count = params.batch * params.seq * params.num_heads * dim;
  const int k_count = params.batch * kv_len * params.num_kv_heads * dim;
  const int stats_count = params.batch * params.num_heads * params.seq * 2;

  const std::vector<float> q_f = MakeInput(q_count, 1.0f, 23);
  const std::vector<float> k_f = MakeInput(k_count, 1.0f, 29);
  const std::vector<float> v_f = MakeInput(k_count, 1.0f, 31);
  const std::vector<float> dout_f = MakeInput(q_count, 1.0f, 37);
  std::vector<ComputeType> q(q_count), k(k_count), v(k_count);
  std::vector<ComputeType> dout(q_count);
  for (int i = 0; i < q_count; ++i) {
    q[i] = nanochat::ComputeFromFloat(q_f[i]);
    dout[i] = nanochat::ComputeFromFloat(dout_f[i]);
  }
  for (int i = 0; i < k_count; ++i) {
    k[i] = nanochat::ComputeFromFloat(k_f[i]);
    v[i] = nanochat::ComputeFromFloat(v_f[i]);
  }

  const ComputeType zero = nanochat::ComputeFromFloat(0.0f);
  std::vector<ComputeType> out(q_count, zero);
  std::vector<float> stats(stats_count, 0.0f);
  nanochat::kernels::AttentionForward(params, q.data(), k.data(), v.data(),
                                      out.data(), stats.data());

  std::vector<ComputeType> dq_ref(q_count, zero), dk_ref(k_count, zero),
      dv_ref(k_count, zero);
  std::vector<ComputeType> dq_emu(q_count, zero), dk_emu(k_count, zero),
      dv_emu(k_count, zero);
  nanochat::kernels::AttentionBackward(
      params, q.data(), k.data(), v.data(), stats.data(), dout.data(),
      out.data(), dq_ref.data(), dk_ref.data(), dv_ref.data());
  nanochat::kernels::EmuAttentionBackward(
      params, q.data(), k.data(), v.data(), stats.data(), dout.data(),
      out.data(), dq_emu.data(), dk_emu.data(), dv_emu.data());
  ExpectClose(ToFloat(dq_ref), ToFloat(dq_emu), "attention backward dq");
  ExpectClose(ToFloat(dk_ref), ToFloat(dk_emu), "attention backward dk");
  ExpectClose(ToFloat(dv_ref), ToFloat(dv_emu), "attention backward dv");
}

// --- AdamW ------------------------------------------------------------------

void CheckAdamW(int n, int steps) {
  AdamWParams params;
  params.lr = 0.05f;
  params.beta1 = 0.9f;
  params.beta2 = 0.999f;
  params.eps = 1e-8f;
  params.weight_decay = 0.01f;

  const std::vector<float> start =
      MakeInput(static_cast<std::size_t>(n), 2.0f, 3);
  const std::vector<float> grad =
      MakeInput(static_cast<std::size_t>(n), 1.0f, 5);
  float grad_scale = 1.0f;

  std::vector<float> master_ref = start;
  std::vector<float> master_emu = start;
  std::vector<ComputeType> value_ref = ToStorage(start);
  std::vector<ComputeType> value_emu = ToStorage(start);
  std::vector<float> m_ref(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> m_emu(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> v_ref(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> v_emu(static_cast<std::size_t>(n), 0.0f);

  for (int step = 1; step <= steps; ++step) {
    params.step = step;
    params.grad_scale = nanochat::ScalarArg(grad_scale);
    nanochat::kernels::AdamWUpdate(n, params, master_ref.data(),
                                   value_ref.data(), grad.data(), m_ref.data(),
                                   v_ref.data());
    nanochat::kernels::EmuAdamWUpdate(n, params, master_emu.data(),
                                      value_emu.data(), grad.data(),
                                      m_emu.data(), v_emu.data());
    const std::string what = Format("adamw n=%d step=%d", n, step);
    ExpectClose(master_emu, master_ref, what + " master");
    ExpectClose(ToFloat(value_emu), ToFloat(value_ref), what + " value");
    ExpectClose(m_emu, m_ref, what + " first moment");
    ExpectClose(v_emu, v_ref, what + " second moment");
  }
}

// --- Embedding --------------------------------------------------------------

void CheckEmbedding(int tokens, int dim) {
  // One row is requested twice, so the scatter-add accumulates instead of
  // storing, which is the form a per-row store would pass by luck.
  std::vector<int> ids = {2, 0, 2, 1, 0, 2, 1, 0};
  ids.resize(static_cast<std::size_t>(tokens));
  const int table_rows = 3;
  std::vector<ComputeType> table = ToStorage(
      MakeInput(static_cast<std::size_t>(table_rows) * dim, 1.0f, 11));

  std::vector<ComputeType> out_ref(static_cast<std::size_t>(tokens) * dim);
  std::vector<ComputeType> out_emu(static_cast<std::size_t>(tokens) * dim);
  nanochat::kernels::EmbeddingForward(tokens, dim, ids.data(), table.data(),
                                      out_ref.data());
  nanochat::kernels::EmuEmbeddingForward(tokens, dim, ids.data(), table.data(),
                                         out_emu.data());
  ExpectClose(ToFloat(out_emu), ToFloat(out_ref),
              Format("embedding forward tokens=%d dim=%d", tokens, dim));

  const std::vector<float> dout =
      MakeInput(static_cast<std::size_t>(tokens) * dim, 1.0f, 13);
  std::vector<ComputeType> dout_c = ToStorage(dout);
  std::vector<float> dtable_ref(static_cast<std::size_t>(table_rows) * dim,
                                0.0f);
  std::vector<float> dtable_emu(static_cast<std::size_t>(table_rows) * dim,
                                0.0f);
  nanochat::kernels::EmbeddingBackward(tokens, dim, ids.data(), dout_c.data(),
                                       dtable_ref.data());
  nanochat::kernels::EmuEmbeddingBackward(tokens, dim, ids.data(),
                                          dout_c.data(), dtable_emu.data());
  ExpectClose(dtable_emu, dtable_ref,
              Format("embedding backward tokens=%d dim=%d", tokens, dim));
}

// --- Classifier -------------------------------------------------------------

void CheckClassifier(int rows, int vocab, int padded) {
  ClassifierParams params;
  params.rows = rows;
  params.vocab_size = vocab;
  params.padded_vocab_size = padded;
  params.softcap = 15.0f;
  params.ignore_index = -1;
  std::vector<float> row_scale = {1.0f, 0.5f, 1.5f, 0.0f};
  row_scale.resize(static_cast<std::size_t>(rows));
  params.row_scale = row_scale.data();

  const std::vector<ComputeType> logits =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * padded, 6.0f, 17));
  // One target is the ignored index, and one is the last real token, so both
  // the masked row and the vocabulary edge are exercised.
  std::vector<int> targets = {0, vocab - 1, -1, 2};
  targets.resize(static_cast<std::size_t>(rows));

  std::vector<float> loss_ref(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> loss_emu(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> stats_ref(static_cast<std::size_t>(rows) * 2, 0.0f);
  std::vector<float> stats_emu(static_cast<std::size_t>(rows) * 2, 0.0f);
  nanochat::kernels::ClassifierForward(params, logits.data(), targets.data(),
                                       loss_ref.data(), stats_ref.data());
  nanochat::kernels::EmuClassifierForward(params, logits.data(), targets.data(),
                                          loss_emu.data(), stats_emu.data());
  const std::string what =
      Format("classifier rows=%d vocab=%d padded=%d", rows, vocab, padded);
  ExpectClose(loss_emu, loss_ref, what + " loss");
  ExpectClose(stats_emu, stats_ref, what + " stats");

  std::vector<ComputeType> dlogits_ref(static_cast<std::size_t>(rows) * padded);
  std::vector<ComputeType> dlogits_emu(static_cast<std::size_t>(rows) * padded);
  nanochat::kernels::ClassifierBackward(params, logits.data(), targets.data(),
                                        dlogits_ref.data(), stats_ref.data(),
                                        1.0f);
  nanochat::kernels::EmuClassifierBackward(params, logits.data(),
                                           targets.data(), dlogits_emu.data(),
                                           stats_emu.data(), 1.0f);
  ExpectClose(ToFloat(dlogits_emu), ToFloat(dlogits_ref), what + " dlogits");
}

// --- Smear ------------------------------------------------------------------

void CheckSmear(int batch, int seq, int hidden, int channels) {
  SmearParams params;
  params.batch = batch;
  params.seq = seq;
  params.hidden = hidden;
  params.channels = channels;
  params.lambda = nanochat::ScalarArg(0.25f);

  const int rows = batch * seq;
  const std::vector<ComputeType> emb_norm =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 1.0f, 53));
  const std::vector<ComputeType> gate_w =
      ToStorage(MakeInput(static_cast<std::size_t>(channels), 1.0f, 59));
  const std::vector<ComputeType> x0 =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 2.0f, 61));

  std::vector<ComputeType> x0_ref = x0;
  std::vector<ComputeType> x0_emu = x0;
  std::vector<float> sig_ref(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> sig_emu(static_cast<std::size_t>(rows), 0.0f);
  nanochat::kernels::SmearForward(params, emb_norm.data(), gate_w.data(),
                                  x0_ref.data(), sig_ref.data());
  nanochat::kernels::EmuSmearForward(params, emb_norm.data(), gate_w.data(),
                                     x0_emu.data(), sig_emu.data());
  const std::string what = Format("smear batch=%d seq=%d hidden=%d channels=%d",
                                  batch, seq, hidden, channels);
  ExpectClose(ToFloat(x0_emu), ToFloat(x0_ref), what + " x0");
  ExpectClose(sig_emu, sig_ref, what + " sig");

  const std::vector<ComputeType> d_x0 =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 1.0f, 67));
  std::vector<float> gate_grad_ref(static_cast<std::size_t>(channels), 0.0f);
  std::vector<float> gate_grad_emu(static_cast<std::size_t>(channels), 0.0f);
  float lambda_ref = 0.0f;
  float lambda_emu = 0.0f;
  std::vector<ComputeType> de_ref(static_cast<std::size_t>(rows) * hidden);
  std::vector<ComputeType> de_emu(static_cast<std::size_t>(rows) * hidden);
  nanochat::kernels::SmearBackward(
      params, emb_norm.data(), gate_w.data(), sig_ref.data(), d_x0.data(),
      gate_grad_ref.data(), &lambda_ref, de_ref.data());
  nanochat::kernels::EmuSmearBackward(
      params, emb_norm.data(), gate_w.data(), sig_emu.data(), d_x0.data(),
      gate_grad_emu.data(), &lambda_emu, de_emu.data());
  ExpectClose(gate_grad_emu, gate_grad_ref, what + " gate weight gradient");
  ExpectClose({lambda_emu}, {lambda_ref}, what + " lambda gradient");
  ExpectClose(ToFloat(de_emu), ToFloat(de_ref), what + " de");
}

void CheckSmearDecode(int rows, int hidden, int channels) {
  nanochat::kernels::SmearDecodeParams params;
  params.rows = rows;
  params.hidden = hidden;
  params.channels = channels;
  params.lambda = nanochat::ScalarArg(0.25f);
  const std::vector<ComputeType> emb_norm =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 1.0f, 53));
  const std::vector<ComputeType> prev =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 2.0f, 57));
  const std::vector<ComputeType> gate_w =
      ToStorage(MakeInput(static_cast<std::size_t>(channels), 1.0f, 59));
  std::vector<ComputeType> x0_ref(static_cast<std::size_t>(rows) * hidden,
                                  0.0f);
  std::vector<ComputeType> x0_emu(static_cast<std::size_t>(rows) * hidden,
                                  0.0f);
  std::vector<ComputeType> prev_ref = prev;
  std::vector<ComputeType> prev_emu = prev;
  std::vector<float> sig_ref(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> sig_emu(static_cast<std::size_t>(rows), 0.0f);
  nanochat::kernels::SmearDecodeForward(params, emb_norm.data(), prev.data(),
                                        gate_w.data(), x0_ref.data(),
                                        prev_ref.data(), sig_ref.data());
  nanochat::kernels::EmuSmearDecodeForward(params, emb_norm.data(), prev.data(),
                                           gate_w.data(), x0_emu.data(),
                                           prev_emu.data(), sig_emu.data());
  const std::string what = Format("smear decode rows=%d hidden=%d channels=%d",
                                  rows, hidden, channels);
  ExpectClose(ToFloat(x0_emu), ToFloat(x0_ref), what + " x0");
  ExpectClose(ToFloat(prev_emu), ToFloat(prev_ref), what + " prev");
  ExpectClose(sig_emu, sig_ref, what + " sig");
}

void CheckSmearNorm(int batch, int seq, int hidden, int channels) {
  SmearParams smear;
  smear.batch = batch;
  smear.seq = seq;
  smear.hidden = hidden;
  smear.channels = channels;
  smear.lambda = nanochat::ScalarArg(0.25f);
  RmsNormParams norm;
  norm.rows = batch * seq;
  norm.dim = hidden;
  norm.eps = 1e-6f;
  nanochat::kernels::SmearNormBackwardParams params;
  params.smear = smear;
  params.norm = norm;

  const int rows = batch * seq;
  const int count = rows * hidden;
  const std::vector<ComputeType> emb_raw =
      ToStorage(MakeInput(static_cast<std::size_t>(count), 1.0f, 71));
  const std::vector<ComputeType> emb_norm =
      ToStorage(MakeInput(static_cast<std::size_t>(count), 1.0f, 73));
  const std::vector<ComputeType> gate_w =
      ToStorage(MakeInput(static_cast<std::size_t>(channels), 1.0f, 79));
  const std::vector<ComputeType> d_x0 =
      ToStorage(MakeInput(static_cast<std::size_t>(count), 2.0f, 83));
  std::vector<float> sig(static_cast<std::size_t>(rows), 0.3f);
  std::vector<float> rstd(static_cast<std::size_t>(rows), 0.8f);
  std::vector<float> wg_ref(static_cast<std::size_t>(channels), 0.1f);
  std::vector<float> wg_emu(static_cast<std::size_t>(channels), 0.1f);
  float lg_ref = 0.2f;
  float lg_emu = 0.2f;
  std::vector<ComputeType> demb_ref(static_cast<std::size_t>(count));
  std::vector<ComputeType> demb_emu(static_cast<std::size_t>(count));

  nanochat::kernels::SmearNormBackward(
      params, emb_raw.data(), emb_norm.data(), gate_w.data(), sig.data(),
      rstd.data(), d_x0.data(), wg_ref.data(), &lg_ref, demb_ref.data());
  nanochat::kernels::EmuSmearNormBackward(
      params, emb_raw.data(), emb_norm.data(), gate_w.data(), sig.data(),
      rstd.data(), d_x0.data(), wg_emu.data(), &lg_emu, demb_emu.data());
  const std::string what =
      Format("smear norm batch=%d seq=%d hidden=%d channels=%d", batch, seq,
             hidden, channels);
  ExpectClose(ToFloat(demb_emu), ToFloat(demb_ref), what + " demb");
  ExpectClose(wg_emu, wg_ref, what + " gate weight gradient");
  ExpectClose({lg_emu}, {lg_ref}, what + " lambda gradient");
}

// --- QkPrep -----------------------------------------------------------------

void CheckQkPrep(bool head_major) {
  QkPrepParams params;
  params.batch = 1;
  params.seq = 4;
  params.num_heads = 4;
  params.num_kv_heads = 2;
  params.head_dim = 4;
  params.eps = 1e-6f;
  params.scale = 0.7f;
  params.q_head_major = head_major;

  const int q_count =
      params.batch * params.seq * params.num_heads * params.head_dim;
  const int k_count =
      params.batch * params.seq * params.num_kv_heads * params.head_dim;
  const std::vector<ComputeType> q =
      ToStorage(MakeInput(static_cast<std::size_t>(q_count), 1.0f, 71));
  const std::vector<ComputeType> k =
      ToStorage(MakeInput(static_cast<std::size_t>(k_count), 1.0f, 73));
  const int half = params.head_dim / 2;
  std::vector<float> cos_table(static_cast<std::size_t>(params.seq) * half);
  std::vector<float> sin_table(cos_table.size());
  for (int t = 0; t < params.seq; ++t) {
    for (int d = 0; d < half; ++d) {
      const float angle = 0.15f * static_cast<float>(t * half + d + 1);
      cos_table[static_cast<std::size_t>(t) * half + d] = std::cos(angle);
      sin_table[static_cast<std::size_t>(t) * half + d] = std::sin(angle);
    }
  }

  std::vector<ComputeType> q_ref = q;
  std::vector<ComputeType> q_emu = q;
  std::vector<ComputeType> k_ref = k;
  std::vector<ComputeType> k_emu = k;
  std::vector<ComputeType> q_out_ref(static_cast<std::size_t>(q_count));
  std::vector<ComputeType> q_out_emu(static_cast<std::size_t>(q_count));
  QkPrepParams ref_params = params;
  QkPrepParams emu_params = params;
  ref_params.q_out = q_out_ref.data();
  emu_params.q_out = q_out_emu.data();

  nanochat::kernels::QkPrepForward(ref_params, cos_table.data(),
                                   sin_table.data(), q_ref.data(),
                                   k_ref.data());
  nanochat::kernels::EmuQkPrepForward(emu_params, cos_table.data(),
                                      sin_table.data(), q_emu.data(),
                                      k_emu.data());
  const std::string what =
      Format("qk prep head_major=%d", static_cast<int>(head_major));
  if (head_major) {
    ExpectClose(ToFloat(q_out_emu), ToFloat(q_out_ref),
                what + " q destination");
  } else {
    ExpectClose(ToFloat(q_emu), ToFloat(q_ref), what + " q");
  }
  ExpectClose(ToFloat(k_emu), ToFloat(k_ref), what + " k");

  const std::vector<ComputeType> dq =
      ToStorage(MakeInput(static_cast<std::size_t>(q_count), 1.0f, 79));
  const std::vector<ComputeType> dk =
      ToStorage(MakeInput(static_cast<std::size_t>(k_count), 1.0f, 83));
  std::vector<ComputeType> dq_ref(q_count);
  std::vector<ComputeType> dq_emu(q_count);
  std::vector<ComputeType> dk_ref(k_count);
  std::vector<ComputeType> dk_emu(k_count);
  nanochat::kernels::QkPrepBackward(params, cos_table.data(), sin_table.data(),
                                    dq.data(), dk.data(), dq_ref.data(),
                                    dk_ref.data());
  nanochat::kernels::EmuQkPrepBackward(params, cos_table.data(),
                                       sin_table.data(), dq.data(), dk.data(),
                                       dq_emu.data(), dk_emu.data());
  ExpectClose(ToFloat(dq_emu), ToFloat(dq_ref), what + " dq");
  ExpectClose(ToFloat(dk_emu), ToFloat(dk_ref), what + " dk");
}

}  // namespace

// Every case, in whichever schedule order the launcher is set to. `main` runs
// this twice, and a family that passes one order and fails the other has a
// barrier missing between its threads: ascending runs each thread up to its
// next barrier in thread order, so a reader whose index is above the writer's
// happens to read the write; descending runs it before the write and reads the
// previous phase instead.
void RunCases() {
  // One block per row, several blocks in the grid.
  CheckRmsNormForward(1, 4);
  CheckRmsNormForward(4, 16);
  CheckRmsNormForward(3, 128);
  CheckRmsNormForward(2, 256);
  CheckRmsNormBackward(1, 4);
  CheckRmsNormBackward(4, 16);
  CheckRmsNormBackward(3, 128);

  // A single block for a short vector, and a grid-strided walk for a long one.
  // Every code of the family. The three counts cover a length with no factor in
  // common with the geometry, a single block, and a grid-strided walk; the
  // rotation is not defined on seven elements, so it takes the count that
  // carries its geometry instead.
  for (PointwiseOp op :
       {PointwiseOp::kScale, PointwiseOp::kScaleAdd, PointwiseOp::kGateMul,
        PointwiseOp::kReluSquare, PointwiseOp::kSoftcap, PointwiseOp::kExp,
        PointwiseOp::kRsqrt, PointwiseOp::kLog, PointwiseOp::kAffine,
        PointwiseOp::kSigmoid, PointwiseOp::kRowScale,
        PointwiseOp::kRotatePair}) {
    const bool carries_geometry =
        op == PointwiseOp::kRowScale || op == PointwiseOp::kRotatePair;
    for (int n : {carries_geometry ? 8 : 7, 64, 1000}) {
      CheckPointwiseForward(op, n);
      CheckPointwiseBackward(op, n);
    }
  }

  // The warp shuffle path (the attention WarpMax/WarpSum pattern) and the
  // fused-residual RmsNorm exports.
  CheckWarpShuffles();
  CheckRmsNormFusedResidualForward(1, 4);
  CheckRmsNormFusedResidualForward(3, 128);
  CheckRmsNormFusedResidualBackward(2, 16);
  CheckRmsNormFusedResidualBackward(3, 128);

  // The fp8 cast: the emulated device code against the CPU reference.
  CheckQuantizeFp8();

  // The value gate, which uses `extern __shared__`.
  CheckValueGate(3, 2, 8);
  CheckValueGate(5, 4, 4);

  // Attention: the cuBLAS path, then the fused windowed path, which also uses
  // `extern __shared__`.
  {
    nanochat::AttentionParams params;
    params.batch = 2;
    params.seq = 8;
    params.num_heads = 2;
    params.num_kv_heads = 2;
    params.head_dim = 8;
    params.causal = true;
    CheckAttention(params);
    CheckAttentionBackward(params);
  }
  {
    nanochat::AttentionParams params;
    params.batch = 1;
    params.seq = 8;
    params.num_heads = 1;
    params.num_kv_heads = 1;
    params.head_dim = 128;
    params.causal = true;
    params.window_left = 4;
    CheckAttention(params);
    // The grouped-query widening and the window, at the next shape up.
    CheckAttentionBackward(params);
    params.num_heads = 2;
    params.seq = 12;
    params.window_left = 3;
    CheckAttention(params);
    CheckAttentionBackward(params);
  }

  // The grouped-query decode path: one block per key/value head combines the
  // query heads that share it, with both a full and a sliding window.
  {
    nanochat::AttentionParams params;
    params.batch = 2;
    params.seq = 1;
    params.kv_len = 16;
    params.num_heads = 4;
    params.num_kv_heads = 2;
    params.head_dim = 16;
    params.causal = true;
    params.window_left = -1;
    CheckAttention(params);
    params.window_left = 5;
    CheckAttention(params);
  }

  // The `extern __shared__` path ran: the dynamic shared buffer was sized.
  EXPECT_GT(nanochat::emu::Stats().max_dynamic_shared_bytes, 0u)
      << "the dynamic shared-memory path was exercised";

  // The fused Muon path, through the phase driver: the same update as the CPU
  // reference at tiny shapes, both orientations, both Nesterov settings, and
  // the two shortest Polar Express schedules. The default `red_dim` of -1
  // reduces along the columns, so one case names the row axis (-2) instead, and
  // the 3x5 case is not a whole number of 16-byte vector groups, which is what
  // makes it run the scalar elementwise phases as well as the vector ones.
  if (nanochat::kComputeIsBf16) {
    std::printf(
        "kernel emu: the fused Muon path is the fp32 schedule only; skipping "
        "it in this bf16 build\n");
  } else {
    for (int num_params : {1, 3}) {
      for (int ns_steps : {0, 1}) {
        for (bool nesterov : {true, false}) {
          CheckMuonFusedPhaseDriver(num_params, 6, 4, -1, nesterov, ns_steps);
          CheckMuonFusedPhaseDriver(num_params, 4, 6, -1, nesterov, ns_steps);
        }
      }
    }
    // The vector path off, and the reduction axis named explicitly.
    CheckMuonFusedPhaseDriver(1, 3, 5, -1, true, 1);
    CheckMuonFusedPhaseDriver(1, 5, 3, -2, false, 1);
  }

  // The seam's Muon entry at tiny shapes, which is the multi-launch path for
  // every group (`MuonFusedSelected` thresholds at zero elements). Four shapes
  // cover both orientations, both Nesterov settings, a group of more than one
  // matrix, and a matrix whose element count is not a whole number of 16-byte
  // vector groups.
  CheckMuonMultiLaunch(1, 6, 4, -1, true, 1);
  CheckMuonMultiLaunch(3, 4, 6, -1, false, 1);
  CheckMuonMultiLaunch(1, 3, 5, -1, true, 1);
  CheckMuonMultiLaunch(1, 5, 3, -2, false, 1);

  // The remaining families a training step calls: the optimizer by several
  // sequential steps, the embedding lookup and its scatter-add gradient, the
  // classifier and its backward, the smear and its backwards, and the query and
  // key preparation in both destinations.
  CheckAdamW(4, 3);
  CheckAdamW(17, 2);

  CheckEmbedding(8, 3);
  CheckEmbedding(8, 4);

  CheckClassifier(4, 6, 8);
  CheckClassifier(3, 5, 5);

  CheckSmear(2, 3, 4, 2);
  CheckSmear(1, 2, 8, 5);
  CheckSmearDecode(1, 8, 3);
  CheckSmearDecode(3, 12, 5);
  CheckSmearNorm(2, 3, 4, 2);
  CheckSmearNorm(1, 2, 8, 5);

  CheckQkPrep(false);
  CheckQkPrep(true);
}

int main() {
  nanochat::RequireSandboxOrDie("test");

  nanochat::test::emu::RunBothOrders(&RunCases);
  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  std::printf(
      "kernel emu: all checks passed (precision=fp32, %lld launches, "
      "max block %zu)\n",
      static_cast<long long>(stats.launches), stats.max_block_threads);
  return 0;
}
