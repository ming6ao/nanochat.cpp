// The measurement rows of the GEMM sweep.
//
// The 14 rows answer a question about a kernel and not about a model. The four
// families measure the things a production sample cannot: the work scaling, two
// aspect ratios, the three operand forms, and the widths a decoding step
// states.
//
// **Every row here is a call the warpgroup body takes and the class accepts.**
// The body's judge states eight conditions, and the performance class of
// `gemm_class.h` refuses a call whose own rate cap is far below the GPU. A row
// outside either rule would either be timed on cuBLAS alone or stop the process
// at the host, so it answers nothing about this tree. `gemm_shape_test` and
// `gemm_class_test` hold the refusal side, and the last check of
// `bench_shapes_test` states that this list holds no refused row.
//
// Only the closed list of `dispatch.cc` describes a production shape. These
// rows characterise the arms and never select one, and they are the record a
// later tuning session reads.
//
// Every derived quantity is computed here from the row's own fields, so the
// host test `bench_shapes_test.cc` checks the list against the arithmetic
// without a GPU.

#include "backends/cuda/gemm/bench_shapes.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

#include "backends/cuda/gemm/gemm_shape.h"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

namespace {

// The rows, in the order the families are read. The work column of
// `bench_shapes_test.cc` and `BenchShapeFlops` must agree, and that test states
// the agreement for every row.
constexpr BenchShape kRows[] = {
    // The scaling family: one square probe for each size the class accepts. The
    // smaller probes are absent, because the class of `gemm_class.h` refuses
    // them: a 256 or a 1024 cube is launch bound, so the shipped path stops it
    // at the host instead of timing it, and a row here that the seam refuses
    // could not be measured at all.
    {"scale:2048", 2048, 2048, 2048, 1, false, false, false, "one full wave"},
    {"scale:4096", 4096, 4096, 4096, 1, false, false, false, "four waves"},
    {"scale:8192", 8192, 8192, 8192, 1, false, false, false,
     "an operand above the second-level cache"},
    {"scale:16384", 16384, 16384, 16384, 1, false, false, false,
     "a large matrix, 512 MiB an operand"},
    {"scale:32768", 32768, 32768, 32768, 1, false, false, false,
     "the device memory ceiling"},
    // The aspect family: one extent far from the other two, at the three shapes
    // the class accepts. A thin `m`, a thin `n`, and a one-slice `k` are
    // absent:
    // the first two are launch bound and the third is refused by the pipeline
    // depth rule, so `gemm_class_test` states their verdicts instead.
    {"aspect:deep-k", 1024, 1024, 32768, 1, false, false, false,
     "a long k loop and few tiles"},
    {"aspect:tall", 16384, 256, 2048, 1, false, false, false,
     "a decoder-like shape"},
    // The form family: the three operand orientations the build instantiates,
    // each at the store type it pairs with. A batch axis, a fourth orientation,
    // a ragged extent, and an off-boundary pointer are absent: the body refuses
    // every one of them, and `gemm_shape_test` states the refusals.
    {"form:nn", 2048, 2048, 2048, 1, false, false, false,
     "the input-gradient form"},
    {"form:nt", 2048, 2048, 2048, 1, false, true, false, "the forward form"},
    {"form:fp32-c", 2048, 2048, 2048, 1, true, false, true,
     "the weight-gradient store"},
    // The short-row family. A decoding step states a handful of rows, and the
    // body serves it: a partial tile computes every row and the output's map
    // stores the ones the extent holds. The roofline bound at these shapes is
    // the call's own launch and epilogue, so the rows state what the tile's
    // width costs a shape that cannot fill it. `k` stays at the model's hidden
    // width, which keeps the pipeline-depth rule satisfied, and the form is the
    // forward's stored-weight one.
    {"short:one row", 1, 1280, 1280, 1, false, true, false,
     "a one-token step, and 127 rows the store drops"},
    {"short:eight rows", 8, 1280, 1280, 1, false, true, false,
     "one block of a decoding step"},
    {"short:sixteen rows", 16, 1280, 1280, 1, false, true, false,
     "the widest batch a small decode states"},
    {"short:one past a tile", 129, 1280, 1280, 1, false, true, false,
     "a second tile row with one live line"},
};

constexpr int kRowCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

// The rows of A and B, which a transposed operand takes from its other extent.
int RowsA(const BenchShape& shape) {
  return shape.transpose_a ? shape.k : shape.m;
}
int RowsB(const BenchShape& shape) {
  return shape.transpose_b ? shape.n : shape.k;
}

// The tight leading dimension of A, before the row's extra columns.
int TightLda(const BenchShape& shape) {
  return shape.transpose_a ? shape.m : shape.k;
}
int TightLdb(const BenchShape& shape) {
  return shape.transpose_b ? shape.k : shape.n;
}

// The width of one element of C. The operand width is
// `kBenchOperandElementBytes`, which the header states and explains.
std::size_t OutputElementBytes(bool fp32_c) { return fp32_c ? 4 : 2; }

}  // namespace

int BenchShapeCount() { return kRowCount; }

const BenchShape& BenchShapeAt(int index) {
  static const BenchShape kEmpty{"", 0, 0, 0, 0, false, false, false, ""};
  if (index < 0 || index >= kRowCount) return kEmpty;
  return kRows[index];
}

ResolvedGemm BenchShapeGemm(int index) {
  const BenchShape& shape = BenchShapeAt(index);
  GemmParams params;
  params.m = shape.m;
  params.n = shape.n;
  params.k = shape.k;
  params.batch_count = shape.batch_count;
  params.transpose_a = shape.transpose_a;
  params.transpose_b = shape.transpose_b;
  // Every leading dimension is left to `ResolveGemm`, which derives the tight
  // one. A row that stated another would be a row the body refuses.
  return ResolveGemm(params, shape.fp32_c);
}

std::string BenchShapeExtent(const BenchShape& shape) {
  std::string text = std::to_string(shape.m) + "x" + std::to_string(shape.n) +
                     "x" + std::to_string(shape.k);
  if (shape.batch_count != 1) {
    text += " batch " + std::to_string(shape.batch_count);
  }
  if (shape.transpose_a || shape.transpose_b) {
    text += shape.transpose_a ? (shape.transpose_b ? " tt" : " tn") : " nt";
  }
  if (shape.fp32_c) text += " fp32 out";
  return text;
}

double BenchShapeFlops(const BenchShape& shape) {
  return 2.0 * static_cast<double>(shape.m) * static_cast<double>(shape.n) *
         static_cast<double>(shape.k) * static_cast<double>(shape.batch_count);
}

std::size_t BenchShapeOperandABytes(const BenchShape& shape) {
  const std::size_t elements = static_cast<std::size_t>(shape.batch_count) *
                               static_cast<std::size_t>(RowsA(shape)) *
                               static_cast<std::size_t>(TightLda(shape));
  return elements * kBenchOperandElementBytes;
}

std::size_t BenchShapeOperandBBytes(const BenchShape& shape) {
  const std::size_t elements = static_cast<std::size_t>(shape.batch_count) *
                               static_cast<std::size_t>(RowsB(shape)) *
                               static_cast<std::size_t>(TightLdb(shape));
  return elements * kBenchOperandElementBytes;
}

std::size_t BenchShapeOperandBytes(const BenchShape& shape) {
  return BenchShapeOperandABytes(shape) + BenchShapeOperandBBytes(shape);
}

std::size_t BenchShapeOutputElements(const BenchShape& shape) {
  // C is row major in every row, so its leading dimension is the width of the
  // product and not the leading dimension of B.
  return static_cast<std::size_t>(shape.batch_count) *
         static_cast<std::size_t>(shape.m) * static_cast<std::size_t>(shape.n);
}

std::size_t BenchShapeOutputBytes(const BenchShape& shape) {
  return BenchShapeOutputElements(shape) * OutputElementBytes(shape.fp32_c);
}

std::size_t BenchShapeBytes(const BenchShape& shape) {
  // The operands, the result, and the reference copy the check reads.
  return BenchShapeOperandBytes(shape) + 2 * BenchShapeOutputBytes(shape);
}

long long BenchShapeTileCount(const BenchShape& shape) {
  const long long tiles_m = (shape.m + 127) / 128;
  const long long tiles_n = (shape.n + 255) / 256;
  return tiles_m * tiles_n * static_cast<long long>(shape.batch_count);
}

std::size_t BenchShapeFillElements(const BenchShape& shape) {
  const std::size_t operands =
      BenchShapeOperandBytes(shape) / kBenchOperandElementBytes;
  return operands + BenchShapeOutputElements(shape);
}

std::size_t BenchDeviceBudget(std::size_t free_bytes) {
  const double share = 1.0 - kBenchDeviceReserve;
  if (!(share > 0.0)) return 0;
  return static_cast<std::size_t>(static_cast<double>(free_bytes) * share);
}

std::string BenchSizeSkipReason(std::size_t bytes, std::size_t budget_bytes) {
  if (bytes <= budget_bytes) return std::string();
  return "needs " + std::to_string(bytes) + " B, the budget is " +
         std::to_string(budget_bytes) + " B";
}

std::string BenchShapeSkipReason(const BenchShape& shape,
                                 std::size_t budget_bytes) {
  return BenchSizeSkipReason(BenchShapeBytes(shape), budget_bytes);
}

int BenchIterationsFor(double flops, double peak_flops) {
  if (!(peak_flops > 0.0) || !(flops > 0.0)) return kBenchMinIters;
  const double ideal_seconds = flops / peak_flops;
  if (!std::isfinite(ideal_seconds) || ideal_seconds <= 0.0) {
    return kBenchMinIters;
  }
  const double count = std::ceil(kBenchRoundSeconds / ideal_seconds);
  if (count < static_cast<double>(kBenchMinIters)) return kBenchMinIters;
  if (count > static_cast<double>(kBenchMaxIters)) return kBenchMaxIters;
  return static_cast<int>(count);
}

double CandidateRelativeError(double diff_sumsq, double ref_sumsq) {
  if (!(ref_sumsq > 0.0)) {
    return diff_sumsq > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  }
  if (!(diff_sumsq > 0.0)) return 0.0;
  return std::sqrt(diff_sumsq / ref_sumsq);
}

bool CandidateMatches(double diff_sumsq, double ref_sumsq) {
  if (!(diff_sumsq >= 0.0)) return false;  // a reduction that did not run
  return CandidateRelativeError(diff_sumsq, ref_sumsq) <=
         kCandidateMaxRelativeError;
}

}  // namespace kernels
}  // namespace nanochat
