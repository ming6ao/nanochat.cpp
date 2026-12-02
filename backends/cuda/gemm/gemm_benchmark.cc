// The sweep of the GEMM arms.
//
// One binary measures two arms, and one shipped path, over two row families:
//
//   * The hand warpgroup body of `gemm_wgmma.cu`, on the rows its judge takes.
//   * The same body on the optimizer's batched products.
//   * The shipped seam, which is the path a training step takes.
//
// **Every arm is measured against the roofline.** A row states its arithmetic
// and its traffic, so the report's `gflops`, `bytes`, and `mfu` place it
// against the device's declared peak. There is no vendor column: the tree
// carries one implementation of the product and one body, and a sweep that
// reported a library's rate would state a number for code the tree does not
// ship.
//
// **There is one path.** Every row runs through the seam, so a measurement
// covers the wiring a training step takes and not only the kernel.
//
// **The protocol**, and each step answers a defect of the measurement before
// it:
//
//   1. The operands are filled on the device, so a two GiB row costs no host
//      copy and no host memory.
//   2. One workspace serves every row, sized from the largest row that runs.
//   3. A row that needs more than the GPU's budget is reported as skipped,
//      with its byte count and the reason.
//   4. The second-level cache is flushed before every timed call, so no row
//      reads what the previous iteration left warm. The classifier operands are
//      63 MB and the cache of an H100 is 50 MB.
//   5. Every arm reports the minimum and the median of the rounds.
//   6. Every measured arm is checked against the CPU backend's own product
//      before its timing is reported. An arm that is fast and wrong must not be
//      reported.
//
// **The rows.** `--rows production` measures the closed list of `dispatch.cc`,
// which is the shapes the one model issues. `--rows measurement` measures the
// families of `bench_shapes.h`, which say how a kernel scales. `--rows all`
// runs both.
//
// **The report.** One row for each measurement, named `gemm:<row>:<arm>`. The
// row states the minimum, so it compares with the committed entry of
// `docs/baselines.json`, and `--statistic median` or `--statistic both` states
// the middle window instead or beside it. A measured arm that the check rejects
// states no row at all, and the reason is on standard error.
//
// **The check.** A small row compares every element on the host. A big row
// reduces the squared norm of the difference and of the reference on the
// device, because a full copy of a four GiB result fits neither the GPU's
// budget nor the host's. Both paths answer the same predicate,
// `CandidateMatches`.
//
// **`--self-test`** proves the check itself: an identical copy must match and a
// perturbed copy must be rejected. That is the gate which states a deliberately
// wrong arm is rejected by name, and it needs no wrong kernel.
//
// A run needs a bf16 build, because the operands are bf16. The build compiles
// this source only then; an fp32 build runs the stand-in `main`.
//

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "backends/cpu/reference.h"
#include "backends/cuda/gemm/bench_shapes.h"
#include "backends/cuda/gemm/dispatch.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/bench_utils.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"

namespace {

using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::ComputeType;
using nanochat::CopyDir;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::GradientType;
using nanochat::kernels::Alloc;
using nanochat::kernels::BenchDeviceBudget;
using nanochat::kernels::BenchIterationsFor;
using nanochat::kernels::BenchShapeAt;
using nanochat::kernels::BenchShapeCount;
using nanochat::kernels::BenchShapeExtent;
using nanochat::kernels::BenchShapeFlops;
using nanochat::kernels::BenchShapeGemm;
using nanochat::kernels::BenchShapeOperandABytes;
using nanochat::kernels::BenchShapeOperandBBytes;
using nanochat::kernels::BenchSizeSkipReason;
using nanochat::kernels::CandidateMatches;
using nanochat::kernels::CandidateRelativeError;
using nanochat::kernels::CpuRefGemm;
using nanochat::kernels::CpuRefGemmWgrad;
using nanochat::kernels::Free;
using nanochat::kernels::Gemm;
using nanochat::kernels::GemmRowCount;
using nanochat::kernels::GemmRowGemm;
using nanochat::kernels::GemmRowName;
using nanochat::kernels::JudgeWgmma;
using nanochat::kernels::Memcpy;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::Synchronize;
using nanochat::kernels::WgmmaRefusal;
using nanochat::kernels::WgmmaRefusalName;

using nanochat::BenchRow;
using nanochat::dev::AddTiming;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::Flusher;
using nanochat::dev::FlushPolicy;
using nanochat::dev::FlushPolicyName;
using nanochat::dev::Gflops;
using nanochat::dev::Summarize;
using nanochat::dev::TimeFlush;
using nanochat::dev::TimeWithFlush;
using nanochat::dev::Timing;
using nanochat::dev::UseDevicePeak;
using nanochat::dev::WindowTimer;

// The sweep is a bf16 measurement: the operands are the seam's two-byte bf16,
// and the row arithmetic of `bench_shapes.h` states that width. An fp32 build
// doubles both operands, so the width is the one thing the two builds state
// differently.
static_assert(sizeof(ComputeType) == 2 || sizeof(ComputeType) == 4,
              "the GEMM sweep measures a two-byte or a four-byte operand");
static_assert(sizeof(GradientType) == 4, "the fp32 store is four bytes");

// The bytes below which the check copies both results to the host and reads
// every element. Above it the check reduces on the device.
inline constexpr std::size_t kHostCheckBytes = 32u * 1024 * 1024;

// The blocks and threads of the fill and the reduction. The fill is
// bandwidth-bound and the reduction is a short grid-stride loop, so neither
// needs a shape-dependent grid.
inline constexpr int kFillBlocks = 512;
inline constexpr int kFillThreads = 256;
inline constexpr int kReduceBlocks = 256;
inline constexpr int kReduceThreads = 256;

// The sixteen-byte boundary every buffer of the workspace shares.
inline constexpr std::size_t kWorkspaceAlign = 16;

struct Options {
  BenchOptions bench;
  // Empty runs every row of the selected families.
  std::string row;
  // "production", "measurement", or "all".
  std::string rows = "production";
  // Accepted and ignored. A run used to name the arms it measured, and there is
  // one path now, so the flag stays in the parser and the usage line because a
  // recorded command names it.
  std::string paths = "all";
  // Accepted and ignored: the iteration count follows the row's own work for
  // every row now, so there is nothing left for this switch to select. It stays
  // in the parser and the usage line because a recorded command names it.
  bool auto_iters = false;
  // Flushes the second-level cache before every timed call.
  bool flush = true;
  // Checks every measured arm against the reference.
  bool check = true;
  // Proves the check itself and exits.
  bool self_test = false;
};

// One row of either family, in the one form the harness needs.
struct SweepRow {
  std::string name;
  std::string shape;
  ResolvedGemm gemm;
  double flops = 0.0;
  std::size_t a_bytes = 0;
  std::size_t b_bytes = 0;
  // The bytes of one result buffer. Two of them exist: the result and the
  // reference the check reads.
  std::size_t out_bytes = 0;
  // True for a row of the closed list, which takes a fixed iteration count
  // unless the run states otherwise.
  bool production = false;
};

std::size_t OutputElementBytes(bool fp32_c) {
  return fp32_c ? 4 : sizeof(ComputeType);
}

//: The row arithmetic of `bench_shapes.h` states a two-byte operand, because
//: the bf16 sweep is its reader. An fp32 build doubles both operands, and the
//: workspace and the device budget have to know it.
inline constexpr std::size_t kOperandScale =
    sizeof(ComputeType) / nanochat::kernels::kBenchOperandElementBytes;

// One comma-separated list of a run, split and stripped. An empty string is no
// list.
// The rows of one family, in the order the table states them.

// The count of the elements of C, at the leading dimension of the call.
std::size_t OutputElements(const ResolvedGemm& gemm) {
  return static_cast<std::size_t>(gemm.batch_count) *
         static_cast<std::size_t>(gemm.m) * static_cast<std::size_t>(gemm.ldc);
}

std::size_t Align(std::size_t bytes) {
  return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// The workspace one row needs: both operands, the result, and the reference,
// each on the boundary. Every row states an aligned operand, because the body's
// judge refuses any other, so no row asks for slack.
std::size_t RowWorkspaceBytes(const SweepRow& row) {
  return Align(row.a_bytes) + Align(row.b_bytes) + 2 * Align(row.out_bytes);
}

std::string ExtentText(const ResolvedGemm& gemm) {
  std::string text = std::to_string(gemm.m) + "x" + std::to_string(gemm.n) +
                     "x" + std::to_string(gemm.k);
  if (gemm.batch_count != 1) {
    text += " batch " + std::to_string(gemm.batch_count);
  }
  if (gemm.transpose_a || gemm.transpose_b) {
    text += gemm.transpose_a ? (gemm.transpose_b ? " tt" : " tn") : " nt";
  }
  if (gemm.fp32_c) text += " fp32 out";
  return text;
}

SweepRow MakeProductionRow(int index) {
  SweepRow row;
  row.production = true;
  row.name = GemmRowName(index);
  row.gemm = GemmRowGemm(index);
  const ResolvedGemm& gemm = row.gemm;
  const std::size_t rows_a =
      static_cast<std::size_t>(gemm.transpose_a ? gemm.k : gemm.m);
  const std::size_t rows_b =
      static_cast<std::size_t>(gemm.transpose_b ? gemm.n : gemm.k);
  row.a_bytes = static_cast<std::size_t>(gemm.batch_count) * rows_a *
                static_cast<std::size_t>(gemm.lda) * sizeof(ComputeType);
  row.b_bytes = static_cast<std::size_t>(gemm.batch_count) * rows_b *
                static_cast<std::size_t>(gemm.ldb) * sizeof(ComputeType);
  row.out_bytes = OutputElements(gemm) * OutputElementBytes(gemm.fp32_c);
  row.flops =
      2.0 * static_cast<double>(gemm.m) * gemm.n * gemm.k * gemm.batch_count;
  row.shape = ExtentText(gemm);
  return row;
}

SweepRow MakeMeasurementRow(int index) {
  SweepRow row;
  const nanochat::kernels::BenchShape& shape = BenchShapeAt(index);
  row.name = shape.name;
  row.gemm = BenchShapeGemm(index);
  row.flops = BenchShapeFlops(shape);
  row.a_bytes = BenchShapeOperandABytes(shape) * kOperandScale;
  row.b_bytes = BenchShapeOperandBBytes(shape) * kOperandScale;
  row.out_bytes = nanochat::kernels::BenchShapeOutputBytes(shape);
  row.shape = BenchShapeExtent(shape);
  return row;
}

// --- The device fill --------------------------------------------------------
//
// The operands are filled on the device, so a row of two GiB costs no host
// buffer. The pattern is deterministic and spread over both signs, because a
// uniform operand makes every product equal and a wrong kernel can pass.

template <class Element>
__global__ void FillKernel(Element* dst, long long count, unsigned seed) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i =
           static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    unsigned bits = static_cast<unsigned>(i) * 2654435761u + seed * 2246822519u;
    bits ^= bits >> 15;
    // A value in [-0.5, 0.5), which keeps a deep sum finite in bf16.
    const float unit = static_cast<float>(bits & 0xFFFFu) / 65536.0f - 0.5f;
    dst[i] = Element(unit);
  }
}

// A deliberately wrong result, for the self test: every element is scaled, so
// the error is the scale and not one element out of a million. The check states
// a relative Frobenius error, and a single element of a large row would hide
// under that bound.
template <class Element>
__global__ void ScaleKernel(Element* dst, long long count, float factor) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i =
           static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    dst[i] = Element(static_cast<float>(dst[i]) * factor);
  }
}

// The squared norm of the difference and of the reference, in one pass. One
// block writes two partial sums, and the host adds them, so no atomic operation
// bounds the grid.
template <class Element>
__global__ void DiffSumsqKernel(const Element* got, const Element* want,
                                long long count, double* partial) {
  __shared__ double s_diff[kReduceThreads];
  __shared__ double s_norm[kReduceThreads];
  double diff = 0.0;
  double norm = 0.0;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long i =
           static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const double value = static_cast<double>(static_cast<float>(got[i]));
    const double expected = static_cast<double>(static_cast<float>(want[i]));
    const double delta = value - expected;
    diff += delta * delta;
    norm += expected * expected;
  }
  s_diff[threadIdx.x] = diff;
  s_norm[threadIdx.x] = norm;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_diff[threadIdx.x] += s_diff[threadIdx.x + offset];
      s_norm[threadIdx.x] += s_norm[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = s_diff[0];
    partial[gridDim.x + blockIdx.x] = s_norm[0];
  }
}

void CheckLaunch(const char* what) {
  const cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "gemm benchmark: %s: %s\n", what,
               cudaGetErrorString(status));
  std::exit(3);
}

template <class Element>
void FillDevice(void* buffer, std::size_t count, unsigned seed) {
  if (buffer == nullptr || count == 0) return;
  const std::size_t needed = (count + kFillThreads - 1) / kFillThreads;
  const int blocks =
      static_cast<int>(std::min<std::size_t>(needed, kFillBlocks));
  FillKernel<Element><<<blocks, kFillThreads>>>(
      static_cast<Element*>(buffer), static_cast<long long>(count), seed);
  CheckLaunch("device fill");
}

// --- The workspace and the flush --------------------------------------------

// One allocation for every row: the two operands, the result, and the
// reference. It grows to the largest row and stays, so a sweep pays one
// allocation.
class Workspace {
 public:
  ~Workspace() { Release(); }
  Workspace() = default;
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;

  bool Reserve(std::size_t bytes) {
    if (bytes <= bytes_) return true;
    if (base_ != nullptr) Free(base_);
    base_ = Alloc(bytes);
    bytes_ = base_ != nullptr ? bytes : 0;
    return base_ != nullptr;
  }

  char* base() const { return static_cast<char*>(base_); }

  void Release() {
    Free(base_);
    base_ = nullptr;
    bytes_ = 0;
  }

 private:
  void* base_ = nullptr;
  std::size_t bytes_ = 0;
};

// One buffer per row, carved from the workspace.
struct RowBuffers {
  ComputeType* a = nullptr;
  ComputeType* b = nullptr;
  void* c = nullptr;
  void* ref = nullptr;
};

RowBuffers Carve(char* base, const SweepRow& row) {
  RowBuffers buffers;
  char* cursor = base;
  buffers.a = reinterpret_cast<ComputeType*>(cursor);
  cursor += static_cast<std::ptrdiff_t>(Align(row.a_bytes));
  buffers.b = reinterpret_cast<ComputeType*>(cursor);
  cursor += static_cast<std::ptrdiff_t>(Align(row.b_bytes));
  buffers.c = cursor;
  cursor += static_cast<std::ptrdiff_t>(Align(row.out_bytes));
  buffers.ref = cursor;
  return buffers;
}

// --- The check --------------------------------------------------------------

struct CheckOutcome {
  bool ran = false;
  bool matched = false;
  double relative_error = 0.0;
  // The worst element on the host path, or npos on the device path.
  std::size_t worst_index = 0;
  bool element_wise = false;
};

inline constexpr std::size_t kNoIndex = static_cast<std::size_t>(-1);

// Every element, on the host. The row is small enough that both results fit the
// sandbox's host budget.
template <class Element>
CheckOutcome CompareOnHost(const void* got, const void* want,
                           std::size_t count) {
  CheckOutcome outcome;
  outcome.ran = true;
  outcome.element_wise = true;
  std::vector<Element> host_got(count);
  std::vector<Element> host_want(count);
  Memcpy(host_got.data(), got, count * sizeof(Element), CopyDir::kDeviceToHost);
  Memcpy(host_want.data(), want, count * sizeof(Element),
         CopyDir::kDeviceToHost);
  double diff_sumsq = 0.0;
  double ref_sumsq = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double value = static_cast<double>(static_cast<float>(host_got[i]));
    const double expected =
        static_cast<double>(static_cast<float>(host_want[i]));
    const double delta = value - expected;
    diff_sumsq += delta * delta;
    ref_sumsq += expected * expected;
    const double scaled = std::fabs(delta) / (1.0 + std::fabs(expected));
    if (scaled > worst) {
      worst = scaled;
      outcome.worst_index = i;
    }
  }
  outcome.matched = CandidateMatches(diff_sumsq, ref_sumsq);
  outcome.relative_error = CandidateRelativeError(diff_sumsq, ref_sumsq);
  return outcome;
}

// The squared norms, on the device. A four GiB result needs this path.
template <class Element>
CheckOutcome CompareOnDevice(const void* got, const void* want,
                             std::size_t count) {
  CheckOutcome outcome;
  outcome.ran = true;
  outcome.worst_index = kNoIndex;
  if (count == 0) return outcome;
  const std::size_t partials = 2 * kReduceBlocks;
  double* device_partial =
      static_cast<double*>(Alloc(partials * sizeof(double)));
  if (device_partial == nullptr) return outcome;
  DiffSumsqKernel<Element><<<kReduceBlocks, kReduceThreads>>>(
      static_cast<const Element*>(got), static_cast<const Element*>(want),
      static_cast<long long>(count), device_partial);
  CheckLaunch("device reduction");
  std::vector<double> host_partial(partials, 0.0);
  Memcpy(host_partial.data(), device_partial, partials * sizeof(double),
         CopyDir::kDeviceToHost);
  Free(device_partial);
  double diff_sumsq = 0.0;
  double ref_sumsq = 0.0;
  for (int block = 0; block < kReduceBlocks; ++block) {
    diff_sumsq += host_partial[block];
    ref_sumsq += host_partial[kReduceBlocks + block];
  }
  outcome.matched = CandidateMatches(diff_sumsq, ref_sumsq);
  outcome.relative_error = CandidateRelativeError(diff_sumsq, ref_sumsq);
  return outcome;
}

CheckOutcome CheckOutput(const SweepRow& row, const void* got, const void* want,
                         std::size_t count, bool have_reference) {
  CheckOutcome outcome;
  if (!have_reference || count == 0) return outcome;
  const std::size_t bytes = count * OutputElementBytes(row.gemm.fp32_c);
  const bool on_host = bytes <= kHostCheckBytes;
  if (row.gemm.fp32_c) {
    return on_host ? CompareOnHost<float>(got, want, count)
                   : CompareOnDevice<float>(got, want, count);
  }
  return on_host ? CompareOnHost<ComputeType>(got, want, count)
                 : CompareOnDevice<ComputeType>(got, want, count);
}

// --- The reference ----------------------------------------------------------
//
// The reference is the CPU backend's own kernel. The tree carries one
// implementation of this product outside the body, so a sweep that checked
// itself against a library would be comparing one library with another, and the
// check would leave with the library.
//
// The host computes a prefix of the output's rows, `kReferenceRows` of them and
// of the first plane. The whole output of the largest row is minutes of host
// work, and a prefix already states the operands' addressing, both transpose
// forms, the leading dimensions, the store's row stride, and the scalars. The
// plane axis is the emulated gate's subject: `gemm_wgmma_emu_test` compares
// every plane of a batch against a host reference in double.
constexpr int kReferenceRows = 32;

// The reference prefix of one row, in the output's own type on the host.
struct ReferencePrefix {
  std::vector<ComputeType> bf16;
  std::vector<float> fp32;
  std::size_t elements = 0;
  bool have = false;
};

// Builds the prefix from the row's operands and the output's initial state.
// `initial` is the device buffer an arm starts from, so a row that accumulates
// with `beta` is referenced from the values that arm reads.
ReferencePrefix BuildReference(const SweepRow& row, const RowBuffers& buffers,
                               const void* initial) {
  ReferencePrefix prefix;
  const ResolvedGemm& gemm = row.gemm;
  // A prefix of the rows is contiguous in C only when the leading dimension is
  // the column count. Every row of the closed list states that, and a row that
  // does not is reported unchecked instead of compared wrongly.
  if (gemm.ldc != gemm.n || gemm.m <= 0 || gemm.n <= 0) return prefix;
  const int rows = gemm.m < kReferenceRows ? gemm.m : kReferenceRows;
  const std::size_t elements = static_cast<std::size_t>(rows) * gemm.n;

  const std::size_t a_elements = row.a_bytes / sizeof(ComputeType);
  const std::size_t b_elements = row.b_bytes / sizeof(ComputeType);
  std::vector<ComputeType> a(a_elements);
  std::vector<ComputeType> b(b_elements);
  Memcpy(a.data(), buffers.a, row.a_bytes, CopyDir::kDeviceToHost);
  Memcpy(b.data(), buffers.b, row.b_bytes, CopyDir::kDeviceToHost);

  // One plane and a prefix of its rows: the reference is a sub-problem of the
  // call, so it states the same extents the arm's first rows do.
  GemmParams params;
  params.m = rows;
  params.n = gemm.n;
  params.k = gemm.k;
  params.batch_count = 1;
  params.transpose_a = gemm.transpose_a;
  params.transpose_b = gemm.transpose_b;
  params.lda = gemm.lda;
  params.ldb = gemm.ldb;
  params.ldc = gemm.ldc;
  params.stride_a = gemm.stride_a;
  params.stride_b = gemm.stride_b;
  params.stride_c = gemm.stride_c;
  params.alpha = gemm.alpha;
  params.beta = gemm.beta;

  if (gemm.fp32_c) {
    prefix.fp32.resize(elements);
    Memcpy(prefix.fp32.data(), initial, elements * sizeof(float),
           CopyDir::kDeviceToHost);
    CpuRefGemmWgrad(params, a.data(), b.data(), prefix.fp32.data());
  } else {
    prefix.bf16.resize(elements);
    Memcpy(prefix.bf16.data(), initial, elements * sizeof(ComputeType),
           CopyDir::kDeviceToHost);
    CpuRefGemm(GemmMode::kForward, params, a.data(), b.data(),
               prefix.bf16.data());
  }
  prefix.elements = elements;
  prefix.have = true;
  return prefix;
}

// One report row of the sweep, in full. `AddTiming` takes the row in full and
// states the two rows of one measurement from it, so the sweep names its family
// and its phase here as well as on the report. `BenchReport::Add` inherits the
// precision alone, and not the family.
BenchRow TimedRow(const std::string& name, const std::string& shape) {
  BenchRow row;
  row.name = name;
  row.shape = shape;
  row.family = "gemm";
  row.phase = "forward";
  return row;
}

void PrintMeasurement(const std::string& row, const Timing& timing,
                      const CheckOutcome& check) {
  std::fprintf(stderr,
               "gemm benchmark: %-24s min %9.4f ms  median %9.4f ms  "
               "iters %4d",
               row.c_str(), timing.min_ms, timing.median_ms, timing.iters);
  if (check.ran) {
    std::fprintf(stderr, "  rel err %.2e %s", check.relative_error,
                 check.matched ? "yes" : "NO");
  }
  std::fprintf(stderr, "\n");
}

void Usage(const char* program) {
  std::fprintf(stderr,
               "usage: %s [--shapes production|measurement,all] [--row NAME] "
               "[--auto-iters] [--no-flush] [--no-check] [--self-test]\n"
               "%s\n",
               program, nanochat::kBenchControlsUsage);
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  Options options;
  for (int i = 1; i < argc; ++i) {
    const nanochat::BenchParse parsed =
        nanochat::ConsumeBenchOption(argc, argv, &i, &options.bench);
    if (parsed == nanochat::BenchParse::kConsumed) continue;
    if (parsed != nanochat::BenchParse::kNotMine) {
      Usage(argv[0]);
      return parsed == nanochat::BenchParse::kHelp ? 1 : 2;
    }
    const std::string arg = argv[i];
    // `--rows` and `--arms` are the older spellings of `--shapes` and
    // `--paths`, kept so a recorded command runs.
    if (arg == "--row" && i + 1 < argc) {
      options.row = argv[++i];
    } else if ((arg == "--shapes" || arg == "--rows") && i + 1 < argc) {
      options.rows = argv[++i];
    } else if ((arg == "--paths" || arg == "--arms") && i + 1 < argc) {
      // Accepted and ignored: the one path is the body, so there is no arm to
      // name. It stays because a recorded command names it.
      options.paths = argv[++i];
    } else if (arg == "--auto-iters") {
      // Accepted and ignored: the count follows the work for every row.
      options.auto_iters = true;
    } else if (arg == "--no-flush") {
      options.flush = false;
    } else if (arg == "--no-check") {
      options.check = false;
    } else if (arg == "--self-test") {
      options.self_test = true;
    } else {
      Usage(argv[0]);
      return 2;
    }
  }

  // One path: there is no arm to select. A run states the rows it measures and
  // nothing else, because the body is the answer for every call its judge
  // takes.
  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  if (!caps.is_device) {
    std::fprintf(stderr, "gemm benchmark: no device\n");
    return 1;
  }
  // The body needs a compute capability 9.0 part, because the cubin is
  // `sm_90a`. A measurement on another GPU states that instead of timing
  // nothing under a row's name.
  const bool is_hopper = caps.compute_major == 9 && caps.compute_minor == 0;
  if (!is_hopper) {
    std::fprintf(stderr,
                 "gemm benchmark: the GPU is %d.%d, so there is no body to "
                 "measure; it needs 9.0\n",
                 caps.compute_major, caps.compute_minor);
    return 1;
  }

  // The rows.
  std::vector<SweepRow> rows;
  if (options.rows != "measurement") {
    const int count = GemmRowCount();
    for (int index = 0; index < count; ++index) {
      rows.push_back(MakeProductionRow(index));
    }
  }
  if (options.rows != "production") {
    const int count = BenchShapeCount();
    for (int index = 0; index < count; ++index) {
      rows.push_back(MakeMeasurementRow(index));
    }
  }
  if (!options.row.empty()) {
    std::vector<SweepRow> selected;
    for (const SweepRow& row : rows) {
      if (row.name == options.row) selected.push_back(row);
    }
    if (selected.empty()) {
      std::fprintf(stderr, "gemm benchmark: no row named %s\n",
                   options.row.c_str());
      return 2;
    }
    rows = std::move(selected);
  }

  // The budget, and the rows it drops.
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  cudaMemGetInfo(&free_bytes, &total_bytes);
  const std::size_t budget = BenchDeviceBudget(free_bytes);

  std::size_t largest = 0;
  std::vector<std::string> skip_reasons(rows.size());
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const std::size_t needed = RowWorkspaceBytes(rows[index]);
    skip_reasons[index] = BenchSizeSkipReason(needed, budget);
    if (skip_reasons[index].empty()) largest = std::max(largest, needed);
  }

  BenchReport report;
  UseDevicePeak(&report);
  report.SetRowIdentity("gemm", "forward");
  report.SetExtraInt("shape_rows", static_cast<long long>(rows.size()));
  report.SetExtraText("mode", "body");
  // The report's own `rows` key holds the measurements, so the family of the
  // rows is a separate field, and a reader of a report knows which family it
  // measured.
  report.SetExtraText("row_family", options.rows.c_str());
  report.SetExtraInt("device_budget_bytes", static_cast<long long>(budget));
  report.SetExtraInt("checked", options.check ? 1 : 0);

  Workspace workspace;
  if (largest > 0 && !workspace.Reserve(largest)) {
    std::fprintf(stderr,
                 "gemm benchmark: cannot allocate the %zu B workspace\n",
                 largest);
    return 1;
  }

  Flusher flusher;
  if (options.flush && !flusher.Init()) {
    std::fprintf(stderr,
                 "gemm benchmark: cannot allocate the flush buffer; the sweep "
                 "runs without a flush\n");
    options.flush = false;
  }
  report.SetExtraInt("flush_bytes", static_cast<long long>(flusher.bytes()));

  WindowTimer timer;
  const double flush_ms = options.flush ? TimeFlush(&timer, flusher, 5) : 0.0;
  report.SetExtra("flush_ms", flush_ms);
  if (options.flush) {
    std::fprintf(stderr, "gemm benchmark: flush %zu B, %.4f ms a call\n",
                 flusher.bytes(), flush_ms);
  }

  int measured = 0;
  int skipped = 0;
  int rejected = 0;
  // Rows whose call is cheaper than one flush, so the flush ran once before the
  // window and the row states a warm-operand time.
  int flush_once_rows = 0;
  std::string flush_once_names;

  // The self test proves the check, and no arm runs when it fails.
  if (options.self_test) {
    bool ok = true;
    for (std::size_t index = 0; index < rows.size() && ok; ++index) {
      const SweepRow& row = rows[index];
      if (!skip_reasons[index].empty()) continue;
      RowBuffers buffers = Carve(workspace.base(), row);
      const std::size_t count = OutputElements(row.gemm);
      if (row.gemm.fp32_c) {
        FillDevice<float>(buffers.ref, count, 3);
      } else {
        FillDevice<ComputeType>(buffers.ref, count, 3);
      }
      Memcpy(buffers.c, buffers.ref, row.out_bytes, CopyDir::kDeviceToDevice);
      Synchronize();
      const CheckOutcome same =
          CheckOutput(row, buffers.c, buffers.ref, count, true);
      if (!same.ran || !same.matched) {
        std::fprintf(stderr,
                     "FAIL: the check rejects an identical copy of %s\n",
                     row.name.c_str());
        ok = false;
        break;
      }
      // Every element five percent low: the check must name the row and refuse
      // it. That is the arm the sweep would otherwise call a winner.
      if (row.gemm.fp32_c) {
        ScaleKernel<float><<<kFillBlocks, kFillThreads>>>(
            static_cast<float*>(buffers.c), static_cast<long long>(count),
            0.95f);
      } else {
        ScaleKernel<ComputeType><<<kFillBlocks, kFillThreads>>>(
            static_cast<ComputeType*>(buffers.c), static_cast<long long>(count),
            0.95f);
      }
      CheckLaunch("self test perturbation");
      Synchronize();
      const CheckOutcome wrong =
          CheckOutput(row, buffers.c, buffers.ref, count, true);
      if (!wrong.ran || wrong.matched) {
        std::fprintf(stderr,
                     "FAIL: the check accepts a perturbed result of %s\n",
                     row.name.c_str());
        ok = false;
        break;
      }
      std::fprintf(stderr,
                   "gemm benchmark: self test: an identical copy of %s matches "
                   "and a five percent error reads %.2e, which is refused\n",
                   row.name.c_str(), wrong.relative_error);
    }
    workspace.Release();
    flusher.Release();
    if (!ok) return 1;
    std::fprintf(stderr, "gemm benchmark: self test passed\n");
    return 0;
  }

  for (std::size_t index = 0; index < rows.size(); ++index) {
    const SweepRow& row = rows[index];
    if (!skip_reasons[index].empty()) {
      std::fprintf(stderr, "gemm benchmark: %-24s skipped: %s\n",
                   row.name.c_str(), skip_reasons[index].c_str());
      ++skipped;
      continue;
    }
    RowBuffers buffers = Carve(workspace.base(), row);
    const std::size_t out_elements = OutputElements(row.gemm);
    const std::size_t a_elements = row.a_bytes / sizeof(ComputeType);
    const std::size_t b_elements = row.b_bytes / sizeof(ComputeType);
    FillDevice<ComputeType>(buffers.a, a_elements, 11);
    FillDevice<ComputeType>(buffers.b, b_elements, 23);

    // The result starts from a known pattern on every arm, so two arms are
    // compared from the same state.
    auto reset_c = [&] {
      if (row.gemm.fp32_c) {
        FillDevice<float>(buffers.c, out_elements, 37);
      } else {
        FillDevice<ComputeType>(buffers.c, out_elements, 37);
      }
    };

    GemmParams params;
    params.m = row.gemm.m;
    params.n = row.gemm.n;
    params.k = row.gemm.k;
    params.batch_count = row.gemm.batch_count;
    params.lda = row.gemm.lda;
    params.ldb = row.gemm.ldb;
    params.ldc = row.gemm.ldc;
    params.stride_a = row.gemm.stride_a;
    params.stride_b = row.gemm.stride_b;
    params.stride_c = row.gemm.stride_c;
    params.alpha = row.gemm.alpha;
    params.beta = row.gemm.beta;
    params.transpose_a = row.gemm.transpose_a;
    params.transpose_b = row.gemm.transpose_b;

    const ComputeType* a = buffers.a;
    const ComputeType* b = buffers.b;

    // One call of the seam, which is the one path: the body computes the
    // product for every call its judge takes.
    auto call = [&] {
      if (row.gemm.fp32_c) {
        nanochat::kernels::GemmWgrad(params, a, b,
                                     static_cast<GradientType*>(buffers.c));
      } else {
        Gemm(GemmMode::kForward, params, a, b,
             static_cast<ComputeType*>(buffers.c));
      }
    };

    // **The iteration count follows the work, for every row.** One round must
    // hold at least fifty milliseconds of ideal work, so a small row runs many
    // calls and a large row few. A fixed count of three let the pipeline fill
    // of the first call be charged to all three, which is a three percent bias
    // on the short rows.
    const int iters =
        std::max(1, BenchIterationsFor(row.flops, report.peak_flops()));

    // **The flush policy of this row.** A row whose call is cheaper than one
    // flush would otherwise report a difference of two larger numbers, so it
    // flushes once before the window and states a warm-operand time. The
    // operands of such a row fit in the second-level cache, so the flush was
    // measuring the memset and not the multiply.
    const double ideal_ms =
        report.peak_flops() > 0.0 ? row.flops / report.peak_flops() * 1e3 : 0.0;
    const FlushPolicy policy =
        (options.flush && ideal_ms > 0.0 &&
         ideal_ms * nanochat::dev::kFlushDominatesFactor < flush_ms)
            ? FlushPolicy::kOnce
            : FlushPolicy::kPerCall;
    if (policy == FlushPolicy::kOnce) {
      ++flush_once_rows;
      if (!flush_once_names.empty()) flush_once_names += ";";
      flush_once_names += row.name;
    }

    // The flush policy of the row, which is part of the reading: a row measured
    // with the flush once states a warm-operand time.
    std::fprintf(stderr, "gemm benchmark: %-24s flush %-8s iters %4d\n",
                 row.name.c_str(), FlushPolicyName(policy), iters);

    auto measure = [&] {
      return TimeWithFlush(
          &timer, [&] { call(); }, iters, std::max(1, options.bench.rounds),
          std::max(0, options.bench.warmup), options.flush ? &flusher : nullptr,
          flush_ms, policy);
    };

    // The reference of this row, and the state every arm starts from. The
    // prefix is built once, from the operands the arms read and from the state
    // `reset_c` writes, so a row that accumulates is referenced from the same
    // values its arm starts with.
    reset_c();
    Synchronize();
    const ReferencePrefix reference = BuildReference(row, buffers, buffers.c);
    const bool have_reference = reference.have;
    if (!have_reference) {
      std::fprintf(stderr,
                   "gemm benchmark: %-24s unchecked: the reference is a row "
                   "prefix and this row's leading dimension is not its column "
                   "count\n",
                   row.name.c_str());
    }
    auto take_reference = [&] {
      if (!have_reference) return;
      if (row.gemm.fp32_c) {
        Memcpy(buffers.ref, reference.fp32.data(),
               reference.elements * sizeof(float), CopyDir::kHostToDevice);
      } else {
        Memcpy(buffers.ref, reference.bf16.data(),
               reference.elements * sizeof(ComputeType),
               CopyDir::kHostToDevice);
      }
      Synchronize();
    };
    take_reference();

    // The body, on this row. Its judge decides before any GPU time is spent,
    // so a row it refuses costs a line and the sweep continues.
    const WgmmaRefusal refusal = JudgeWgmma(row.gemm, buffers.a, buffers.b,
                                            buffers.c, /*device_ok=*/true);
    if (refusal != WgmmaRefusal::kNone) {
      std::fprintf(stderr, "gemm benchmark: %-24s the body refuses it: %s\n",
                   row.name.c_str(), WgmmaRefusalName(refusal));
    } else {
      reset_c();
      const Timing timing = measure();
      // The reference is one product, so the result it is compared with must be
      // one product too. A row that states a `beta` outside {0, 1} would
      // otherwise be compared after the whole window accumulated into C: the
      // first checked sweep rejected all five weight-gradient rows for exactly
      // that, with the accumulation factor as the error.
      reset_c();
      call();
      Synchronize();
      const CheckOutcome check =
          CheckOutput(row, buffers.c, buffers.ref, reference.elements,
                      options.check && have_reference);
      if (check.ran && !check.matched) {
        std::fprintf(stderr,
                     "gemm benchmark: %-24s REJECTED by the check: "
                     "relative error %.2e\n",
                     row.name.c_str(), check.relative_error);
        ++rejected;
      } else {
        const std::string label = std::string("gemm:") + row.name;
        AddTiming(&report, TimedRow(label, row.shape), timing, row.flops);
        PrintMeasurement(row.name, timing, check);
        ++measured;
      }
    }
    Synchronize();
  }

  flusher.Release();
  workspace.Release();

  if (measured == 0 && skipped == 0) {
    std::fprintf(stderr, "gemm benchmark: no row matched\n");
    return 2;
  }
  if (skipped > 0) {
    report.SetExtraInt("skipped_rows", static_cast<long long>(skipped));
  }
  if (rejected > 0) {
    report.SetExtraInt("rejected_arms", static_cast<long long>(rejected));
  }
  // The flush policy of a row is part of its measurement: `once` states a
  // warm-operand time for a row whose call is cheaper than one flush.
  if (flush_once_rows > 0) {
    report.SetExtraInt("flush_once_rows",
                       static_cast<long long>(flush_once_rows));
    report.SetExtraText("flush_once_rows_named", flush_once_names);
  }
  // The rate gate compares each arm's fraction with the cuBLAS row of the same
  // shape, and the fractions are on standard error beside the timings.
  report.Print(options.bench);
  return rejected > 0 ? 1 : 0;
}
