// The rate report of the pointwise family (docs/kernels.md Part 4 section 1).
//
// A pointwise pass is memory bound by construction, so the number a reader
// needs is its byte rate and its share of the card's memory peak, not its share
// of the arithmetic peak. This binary states both, one row per code and count,
// and it states the family's class beside them (`pointwise_class.h`), so a
// recorded row and the rule that refuses a small pass are read from one
// session.
//
// **One family, one resource.** The rows are the shapes the model issues: the
// MLP activation and the residual add at two production row counts, and one toy
// count that the class refuses. `nanochat.bench.v3` has no byte-rate field, so
// a row states `ms` and the pass's elementwise work, and the console states the
// bytes, the rate, and the share of the memory peak that the row's count
// derives. The baseline entry quotes those figures.
//
// The timing is the shared protocol: one event pair around a window of calls,
// the second-level cache flushed before every call, its cost measured and
// removed, and the minimum and median of the rounds
// (`backends/cuda/kernels/testing/bench_protocol.h`). Correctness is not
// checked here: `//backends/cuda/kernels:pointwise_gpu_test` is the card's
// gate, and a benchmark that re-checked would duplicate it.
//
// See docs/performance.md.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "backends/cuda/kernels/pointwise_class.h"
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
};

// The rows, in the order the report states them. The counts are the model's
// own: the MLP activation is `rows * 4 * hidden`, and the residual add is `rows
// * hidden`. The last row is the demo profile's activation, which the class
// refuses because one call would report a launch and not a rate.
constexpr Row kRows[] = {
    {PointwiseOp::kReluSquare, 16384LL * 5120, "relu^2 rows=16384 mlp=5120",
     "forward"},
    {PointwiseOp::kReluSquare, 4096LL * 2048, "relu^2 rows=4096 mlp=2048",
     "forward"},
    {PointwiseOp::kScaleAdd, 16384LL * 1280, "scale-add rows=16384 hidden=1280",
     "forward"},
    {PointwiseOp::kScaleAdd, 4096LL * 512, "scale-add rows=4096 hidden=512",
     "forward"},
};

constexpr int kRowCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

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

// The share of the card's memory peak one measured call reached.
double ShareOfMemoryPeak(double bytes, double ms, const Budget& budget) {
  if (!(ms > 0.0) || !(budget.bandwidth_bytes_per_second > 0.0)) return 0.0;
  return bytes / (ms * 1e6) / budget.bandwidth_bytes_per_second;
}

void Usage(const char* program) {
  std::fprintf(stderr,
               "usage: %s [--json] [--out PATH] [--rounds N] [--warmup N] "
               "[--iters N]\n",
               program);
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  // The caller's count, or zero for the one each row derives from its own
  // memory time. `BenchOptions::iters` has a default of three, so a row cannot
  // tell an explicit three from the default and the two are kept apart here.
  int explicit_iters = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      options.json = true;
    } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      options.out = argv[++i];
    } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      options.rounds = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      options.warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      options.iters = std::atoi(argv[++i]);
      explicit_iters = options.iters;
    } else {
      Usage(argv[0]);
      return 2;
    }
  }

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
  if (a == nullptr || b == nullptr || out == nullptr) {
    std::fprintf(stderr, "pointwise benchmark: cannot allocate %zu B\n",
                 3 * one);
    return 2;
  }
  // Zero is a valid input for every code this report states, and the values do
  // not affect a rate.
  Memset(a, 0, one);
  Memset(b, 0, one);
  Memset(out, 0, one);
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
    const double bytes = PassBytes(row.op, row.count, params.row_width);
    const int iters =
        explicit_iters > 0 ? explicit_iters : IterationsFor(bytes, budget);

    // The flush policy of this row: a pass cheaper than one flush is measured
    // with the flush once before the window, which is the row's own state.
    const double ideal_ms = bytes / budget.bandwidth_bytes_per_second * 1e3;
    const FlushPolicy policy =
        (flushing && ideal_ms * nanochat::dev::kFlushDominatesFactor < flush_ms)
            ? FlushPolicy::kOnce
            : FlushPolicy::kPerCall;

    std::fprintf(stderr, "pointwise benchmark: %-34s flush %-8s iters %4d\n",
                 row.shape, FlushPolicyName(policy), iters);

    const auto call = [&] { PointwiseForward(params, a, b, out); };
    const auto timing = nanochat::dev::TimeWithFlush(
        &timer, call, iters, std::max(1, options.rounds),
        std::max(0, options.warmup), flushing ? &flusher : nullptr, flush_ms,
        policy);

    BenchRow base;
    base.name =
        std::string("pointwise:") + PointwiseOpName(row.op) + ":" + row.shape;
    base.shape = row.shape;
    base.family = "pointwise";
    base.phase = row.phase;
    AddTiming(&report, base, timing, CodeFlops(row.op, row.count));
    std::fprintf(stderr,
                 "pointwise benchmark: %-34s %9.4f ms  %8.1f GB/s  %5.1f %% of "
                 "the memory peak\n",
                 row.shape, timing.min_ms, bytes / (timing.min_ms * 1e6),
                 ShareOfMemoryPeak(bytes, timing.min_ms, budget) * 100.0);
    ++measured;
  }

  Free(a);
  Free(b);
  Free(out);
  report.SetExtraInt("measured_rows", measured);
  report.Print(options);
  return 0;
}
