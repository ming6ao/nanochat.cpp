// The rate report of the pointwise family.
//
// A pointwise pass is memory bound by construction, so the number a reader
// needs is its byte rate and its share of the GPU's memory peak, not its share
// of the arithmetic peak. This binary states both, one row per code and count,
// and it states the family's class beside them (`pointwise_class.h`), so a
// recorded row and the rule that refuses a small pass are read from one
// session.
//
// **One family, one resource.** The rows are the shapes the model issues: the
// MLP activation and the residual add at two production row counts, and one toy
// count that the class refuses. A row states `bytes`, so the report writes its
// byte rate and its share of the GPU's memory peak beside its share of the
// arithmetic peak (`nanochat/bench.h`), and the console repeats the rate and
// the class the family's rule gives it. The baseline entry quotes the report.
//
// The timing is the shared protocol: one event pair around a window of calls,
// the second-level cache flushed before every call, its cost measured and
// removed, and the minimum and median of the rounds
// (`backends/cuda/kernels/testing/bench_protocol.h`). Correctness is not
// checked here: `//backends/cuda/kernels:pointwise_gpu_test` is the GPU's
// gate, and a benchmark that re-checked would duplicate it.
//

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/pointwise_class.h"  // IWYU pragma: keep
#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"

namespace {

using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::BenchRow;
using nanochat::ComputeType;
using nanochat::PointwiseOp;
using nanochat::PointwiseParams;
using nanochat::dev::AddTiming;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::Flusher;
using nanochat::dev::FlushPolicy;
using nanochat::dev::FlushPolicyName;
using nanochat::dev::TimeFlush;
using nanochat::dev::WindowTimer;
using nanochat::kernels::Alloc;
using nanochat::kernels::Free;
using nanochat::kernels::Memset;
using nanochat::kernels::PointwiseBackward;
using nanochat::kernels::PointwiseForward;
using nanochat::kernels::Synchronize;
using nanochat::kernels::pointwise_class::Budget;
using nanochat::kernels::pointwise_class::PassBytes;
using nanochat::kernels::pointwise_class::PointwiseOpName;

// One row of the report: a code and the element count of one call.
struct Row {
  PointwiseOp op;
  long long count;
  const char* shape;
  const char* phase;
  int row_width = 0;
  int heads = 0;
  int seq = 0;
};

// The rows, in the order the report states them. The counts are the model's
// own: the MLP activation is `rows * 4 * hidden`, and the residual add is `rows
// * hidden`. The last row is the demo profile's activation, which the class
// refuses because one call would report a launch and not a rate.
constexpr long long kBigRows = 16384LL;
constexpr long long kBigHidden = 1280LL;
constexpr long long kBigMlp = 5120LL;
constexpr Row kRows[] = {
    {PointwiseOp::kReluSquare, kBigRows * kBigMlp, "relu^2 rows=16384 mlp=5120",
     "forward"},
    {PointwiseOp::kReluSquare, 4096LL * 2048, "relu^2 rows=4096 mlp=2048",
     "forward"},
    {PointwiseOp::kScaleAdd, kBigRows * kBigHidden,
     "scale-add rows=16384 hidden=1280", "forward"},
    {PointwiseOp::kScaleAdd, 4096LL * 512, "scale-add rows=4096 hidden=512",
     "forward"},
    // The big step's pointwise codes, forward and backward. The step runs
    // kScale, kRsqrt, kAffine, kRowScale, kReluSquare, kScaleAdd, kSigmoid,
    // and kRotatePair over these row counts.
    {PointwiseOp::kReluSquare, kBigRows * kBigMlp, "relu^2 rows=16384 mlp=5120",
     "backward"},
    {PointwiseOp::kScaleAdd, kBigRows * kBigHidden,
     "scale-add rows=16384 hidden=1280", "backward"},
    {PointwiseOp::kScale, kBigRows * kBigHidden, "scale rows=16384 hidden=1280",
     "forward"},
    {PointwiseOp::kScale, kBigRows * kBigHidden, "scale rows=16384 hidden=1280",
     "backward"},
    {PointwiseOp::kRsqrt, kBigRows * kBigHidden, "rsqrt rows=16384 hidden=1280",
     "forward"},
    {PointwiseOp::kRsqrt, kBigRows * kBigHidden, "rsqrt rows=16384 hidden=1280",
     "backward"},
    {PointwiseOp::kAffine, kBigRows * kBigHidden,
     "affine rows=16384 hidden=1280", "forward"},
    {PointwiseOp::kAffine, kBigRows * kBigHidden,
     "affine rows=16384 hidden=1280", "backward"},
    {PointwiseOp::kRowScale, kBigRows * kBigHidden,
     "row-scale rows=16384 hidden=1280", "forward", 1280},
    {PointwiseOp::kRowScale, kBigRows * kBigHidden,
     "row-scale rows=16384 hidden=1280", "backward", 1280},
    {PointwiseOp::kSigmoid, kBigRows * 5, "sigmoid rows=16384 kv=5", "forward"},
    {PointwiseOp::kSigmoid, kBigRows * 5, "sigmoid rows=16384 kv=5",
     "backward"},
    {PointwiseOp::kRotatePair, kBigRows * 10 * 128,
     "rotate-pair rows=16384 heads=10 dim=128", "forward", 128, 10, 1024},
    {PointwiseOp::kRotatePair, kBigRows * 10 * 128,
     "rotate-pair rows=16384 heads=10 dim=128", "backward", 128, 10, 1024},
};

constexpr int kRowCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

constexpr char kUsage[] = "usage: pointwise_benchmark";

// The elementwise work of one code, in FLOP. It is not the bound of this
// family, but the report's rate fields divide by a FLOP count, so the count is
// the code's own arithmetic and the console states the byte rate that matters.
double CodeFlops(PointwiseOp op, long long count) {
  const double n = static_cast<double>(count);
  switch (op) {
    case PointwiseOp::kScaleAdd:
      return 3.0 * n;  // two multiplies and one add
    case PointwiseOp::kReluSquare:
      return 2.0 * n;  // one clamp and one multiply
    default:
      return 1.0 * n;
  }
}

// The iteration count of one round: at least fifty milliseconds of the pass's
// own memory time, with the floor and ceiling the GEMM sweep uses.
int IterationsFor(double bytes, const Budget& budget) {
  if (!(bytes > 0.0) || !(budget.bandwidth_bytes_per_second > 0.0)) return 3;
  const double seconds = bytes / budget.bandwidth_bytes_per_second;
  const double count = std::ceil(0.050 / seconds);
  if (!(count > 0.0) || !std::isfinite(count)) return 3;
  if (count < 3.0) return 3;
  if (count > 1000.0) return 1000;
  return static_cast<int>(count);
}

// The share of the GPU's memory peak one measured call reached.
double ShareOfMemoryPeak(double bytes, double ms, const Budget& budget) {
  if (!(ms > 0.0) || !(budget.bandwidth_bytes_per_second > 0.0)) return 0.0;
  return bytes / (ms * 1e6) / budget.bandwidth_bytes_per_second;
}

// The traffic of one backward pass: the saved inputs and the incoming
// gradient are read, and the input gradients are written.
double BackwardBytes(PointwiseOp op, long long count, int row_width) {
  const int tensors = PassBytes(op, count, row_width) > 0.0
                          ? nanochat::pointwise_class::PassTensors(op)
                          : 0;
  const double reads =
      (1.0 + (tensors == 3 ? 1.0 : 0.0) + 1.0) * static_cast<double>(count);
  const double writes =
      (1.0 + (tensors == 3 || op == PointwiseOp::kRowScale ? 1.0 : 0.0)) *
      static_cast<double>(count);
  double transfers = reads + writes;
  if (row_width > 0) transfers += static_cast<double>(row_width);
  return transfers * static_cast<double>(sizeof(ComputeType));
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  // Zero here, and not the default of three, so this benchmark can tell an
  // explicit count from the default: a row derives its own count from its
  // memory time unless the caller states one.
  options.iters = 0;
  const int status = nanochat::ParseBenchOptions(argc, argv, &options, kUsage);
  if (status != 0) return status;
  // The caller's count, or zero for the one each row derives from its own
  // memory time.
  const int explicit_iters = options.iters;

  const Budget budget =
      nanochat::kernels::pointwise_class::BudgetForDevice(BenchDeviceName());
  if (!budget.Stated()) {
    std::fprintf(
        stderr,
        "pointwise benchmark: the device '%s' declares no memory rate, "
        "so the class and the byte rate cannot be stated\n",
        BenchDeviceName().c_str());
    return 2;
  }

  // One buffer per operand, sized from the largest row.
  long long largest = 0;
  for (const Row& row : kRows) largest = std::max(largest, row.count);
  const std::size_t one =
      static_cast<std::size_t>(largest) * sizeof(ComputeType);
  ComputeType* a = static_cast<ComputeType*>(Alloc(one));
  ComputeType* b = static_cast<ComputeType*>(Alloc(one));
  ComputeType* out = static_cast<ComputeType*>(Alloc(one));
  ComputeType* dy = static_cast<ComputeType*>(Alloc(one));
  ComputeType* da = static_cast<ComputeType*>(Alloc(one));
  ComputeType* db = static_cast<ComputeType*>(Alloc(one));
  if (a == nullptr || b == nullptr || out == nullptr || dy == nullptr ||
      da == nullptr || db == nullptr) {
    std::fprintf(stderr, "pointwise benchmark: cannot allocate %zu B\n",
                 6 * one);
    return 2;
  }
  // Zero is a valid input for every code this report states, and the values do
  // not affect a rate.
  Memset(a, 0, one);
  Memset(b, 0, one);
  Memset(out, 0, one);
  Memset(dy, 0, one);
  Memset(da, 0, one);
  Memset(db, 0, one);
  // The rotary tables of one sequence at head width 128.
  const int table_seq = 1024;
  const int table_width = 64;
  std::vector<float> cos_host(static_cast<std::size_t>(table_seq) * table_width,
                              0.5f);
  std::vector<float> sin_host(cos_host.size(), 0.5f);
  void* cos_dev = Alloc(cos_host.size() * sizeof(float));
  void* sin_dev = Alloc(sin_host.size() * sizeof(float));
  if (cos_dev == nullptr || sin_dev == nullptr) {
    std::fprintf(stderr, "pointwise benchmark: cannot allocate the tables\n");
    return 2;
  }
  nanochat::kernels::Memcpy(cos_dev, cos_host.data(),
                            cos_host.size() * sizeof(float),
                            nanochat::CopyDir::kHostToDevice);
  nanochat::kernels::Memcpy(sin_dev, sin_host.data(),
                            sin_host.size() * sizeof(float),
                            nanochat::CopyDir::kHostToDevice);
  Synchronize();

  BenchReport report;
  nanochat::dev::UseDevicePeak(&report);
  report.SetExtraInt("shape_rows", kRowCount);
  report.SetExtraText("row_family", "pointwise");
  report.SetExtra("memory_peak_bytes_per_second",
                  budget.bandwidth_bytes_per_second);

  WindowTimer timer;
  Flusher flusher;
  const bool flushing = flusher.Init();
  const double flush_ms = flushing ? TimeFlush(&timer, flusher, 5) : 0.0;
  report.SetExtraInt("flush_bytes", static_cast<long long>(flusher.bytes()));
  report.SetExtra("flush_ms", flush_ms);

  int measured = 0;
  for (const Row& row : kRows) {
    PointwiseParams params;
    params.op = row.op;
    params.count = static_cast<int>(row.count);
    params.alpha = 1.0f;
    params.beta = 1.0f;
    if (row.row_width > 0) params.row_width = row.row_width;
    if (row.op == PointwiseOp::kRotatePair) {
      params.row_width = row.row_width > 0 ? row.row_width : 128;
      params.heads = row.heads > 0 ? row.heads : 10;
      params.seq = row.seq > 0 ? row.seq : table_seq;
      params.cos_table = static_cast<const float*>(cos_dev);
      params.sin_table = static_cast<const float*>(sin_dev);
    }
    if (row.op == PointwiseOp::kRsqrt || row.op == PointwiseOp::kLog) {
      // The kernel is allowed any finite input for a rate; zero would take the
      // one branch of an unscaled transcendental that is not measured.
      params.alpha = 1.0f;
    }
    const bool backward = std::string(row.phase) == "backward";
    const double bytes = PassBytes(row.op, row.count, params.row_width);
    const double row_bytes =
        backward ? BackwardBytes(row.op, row.count, params.row_width) : bytes;
    const int iters =
        explicit_iters > 0 ? explicit_iters : IterationsFor(row_bytes, budget);
    const double ideal_ms = row_bytes / budget.bandwidth_bytes_per_second * 1e3;
    const FlushPolicy policy =
        nanochat::dev::RowFlushPolicy(ideal_ms, flush_ms, flushing);
    std::fprintf(stderr, "pointwise benchmark: %-34s flush %-8s iters %4d\n",
                 row.shape, FlushPolicyName(policy), iters);
    const auto call = [&] {
      if (backward) {
        PointwiseBackward(params, a, b, dy, da, db);
      } else {
        PointwiseForward(params, a, b, out);
      }
    };
    const auto timing = nanochat::dev::TimeWithFlush(
        &timer, call, iters, std::max(1, options.rounds),
        std::max(0, options.warmup), flushing ? &flusher : nullptr, flush_ms,
        policy);

    BenchRow base;
    base.name = std::string("pointwise:") + PointwiseOpName(row.op) + ":" +
                row.shape + (backward ? ":backward" : "");
    base.shape = row.shape;
    base.family = "pointwise";
    base.phase = row.phase;
    base.bytes = row_bytes;
    AddTiming(&report, base, timing, CodeFlops(row.op, row.count));
    std::fprintf(stderr,
                 "pointwise benchmark: %-34s %9.4f ms  %8.1f GB/s  %5.1f %% of "
                 "the memory peak\n",
                 row.shape, timing.min_ms, row_bytes / (timing.min_ms * 1e6),
                 ShareOfMemoryPeak(row_bytes, timing.min_ms, budget) * 100.0);
    ++measured;
  }

  Free(a);
  Free(b);
  Free(out);
  Free(dy);
  Free(da);
  Free(db);
  Free(cos_dev);
  Free(sin_dev);
  report.SetExtraInt("measured_rows", measured);
  report.Print(options);
  return 0;
}
