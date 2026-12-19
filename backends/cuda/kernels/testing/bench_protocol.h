#ifndef NANOCHAT_DEV_KERNELS_BENCH_PROTOCOL_H_
#define NANOCHAT_DEV_KERNELS_BENCH_PROTOCOL_H_

// The measurement protocol two benchmarks share: one event pair around a window
// of calls, the minimum and the median of the rounds, the second-level cache
// flush and the subtraction of its cost, and the one rate the report states.
//
// The protocol lives here because a row of one binary must be comparable with a
// row of another. Two binaries that state two statistics cannot compare a row
// with a row: `backends/cuda/gemm/gemm_benchmark.cc` timed a window of calls
// and `dev/kernels/wgmma_bench.cu` timed one launch, and the two numbers were
// the minimum of three rounds and a single sample.
//
// **The rate.** The rate is the necessary work over the elapsed time, in
// GFLOP/s. `BenchReport` turns it into the share of the GPU's declared peak,
// so `mfu` is the one share a reader compares. A benchmark therefore states a
// FLOP count and a call, and it divides by no peak by hand.
//
// **The rows.** `AddTiming` writes the two rows one measurement needs: the
// minimum under the arm's own name, and the median beside it. The primary row
// states the minimum, which is the statistic the rate gates ofread; the
// companion row states the median, which is the statistic a decision reads.
//
// This header uses the CUDA runtime and the seam, so only the host pass of a
// `cuda_binary` includes it.

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "backends/cuda/kernels/testing/bench_utils.h"
#include "nanochat/kernels.h"

namespace nanochat {
namespace dev {

// --- The timing protocol ----------------------------------------------------

// `Timing` and its summary live in `nanochat/bench.h`, so a timer that links no
// CUDA runtime states the same three numbers.
using nanochat::Summarize;
using nanochat::Timing;

// One event pair around one window of calls. A window holds the calls of one
// round, so no host gap between two calls is charged to a measurement.
class WindowTimer {
 public:
  WindowTimer() {
    cudaEventCreate(&start_);
    cudaEventCreate(&end_);
  }
  ~WindowTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(end_);
  }
  WindowTimer(const WindowTimer&) = delete;
  WindowTimer& operator=(const WindowTimer&) = delete;

  // Runs the count warmup calls, then keeps running batches until the device
  // time reaches `warmup_ms`. The flush runs before each warmup call so a row
  // never starts from a warm cache.
  template <typename Fn, typename FlushFn>
  void Warmup(Fn&& call, int count, int warmup_ms, FlushFn&& flush) {
    const int calls = std::max(0, count);
    for (int i = 0; i < calls; ++i) {
      flush();
      call();
    }
    if (warmup_ms <= 0) return;
    kernels::Synchronize();
    cudaEventRecord(start_, nullptr);
    int batches = 0;
    for (;;) {
      flush();
      const int per_batch = std::max(1, calls);
      for (int i = 0; i < per_batch; ++i) call();
      kernels::Synchronize();
      cudaEventRecord(end_, nullptr);
      cudaEventSynchronize(end_);
      float elapsed_ms = 0.0f;
      cudaEventElapsedTime(&elapsed_ms, start_, end_);
      if (elapsed_ms >= static_cast<float>(warmup_ms) || ++batches >= 100000) {
        break;
      }
    }
  }

  // One sample for each round: the device time of one call, in milliseconds.
  template <typename Fn>
  std::vector<double> Samples(Fn&& fn, int rounds, int iters) {
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(rounds));
    for (int round = 0; round < rounds; ++round) {
      cudaEventRecord(start_, nullptr);
      for (int i = 0; i < iters; ++i) fn();
      cudaEventRecord(end_, nullptr);
      cudaEventSynchronize(end_);
      float elapsed_ms = 0.0f;
      cudaEventElapsedTime(&elapsed_ms, start_, end_);
      samples.push_back(static_cast<double>(elapsed_ms) / iters);
    }
    return samples;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t end_{};
};

// A buffer larger than the second-level cache, written before every timed call.
// The write is outside the timed window, and its cost is measured separately so
// that the window can be corrected for it.
class Flusher {
 public:
  Flusher() = default;
  ~Flusher() { Release(); }
  Flusher(const Flusher&) = delete;
  Flusher& operator=(const Flusher&) = delete;

  bool Init() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    int l2_bytes = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device);
    std::size_t bytes = l2_bytes > 0 ? static_cast<std::size_t>(l2_bytes) * 2
                                     : std::size_t{32} << 20;
    buffer_ = kernels::Alloc(bytes);
    if (buffer_ == nullptr) return false;
    bytes_ = bytes;
    return true;
  }

  void Flush() const {
    if (buffer_ != nullptr) kernels::Memset(buffer_, 0, bytes_);
  }

  std::size_t bytes() const { return bytes_; }

  void Release() {
    if (buffer_ == nullptr) return;
    kernels::Free(buffer_);
    buffer_ = nullptr;
    bytes_ = 0;
  }

 private:
  void* buffer_ = nullptr;
  std::size_t bytes_ = 0;
};

// One arm over one row. The flush runs before every call, inside the window, so
// the call never reads a warm cache. Its own cost is measured once and removed,
// which leaves the call's device time.
//
// **`FlushPolicy::kOnce` is for a row whose call is cheaper than the flush.** A
// 256 cube takes five microseconds and a hundred-mebibyte flush takes thirty,
// so a per-call flush would measure the flush and subtract two large numbers to
// leave a small one. `kOnce` writes the cache once before the window: the
// events are recorded on the same stream, so the flush is ordered before the
// start event and is charged to nothing. The row then states a warm-operand
// time, which is the honest reading for a shape whose operands already fit in
// the cache.
enum class FlushPolicy {
  kPerCall,
  kOnce,
};

// `policy` as a report or a console line spells it.
inline const char* FlushPolicyName(FlushPolicy policy) {
  return policy == FlushPolicy::kOnce ? "once" : "per-call";
}

// The factor by which one flush must exceed a row's roofline time before the
// row is measured with the flush once. The flush sits inside the event pair and
// its median is removed, so a flush smaller than the call costs nothing; a
// flush four times the call means the removal's own error is a quarter of the
// answer, and the row is then better read warm. The factor is what keeps a
// shipped row cold: a call of thirty microseconds against a thirty-five
// microsecond flush is a subtraction, not a measurement of the flush.
inline constexpr double kFlushDominatesFactor = 4.0;

// The policy of one row, decided from the row's own roofline time: a call
// whose ideal time is shorter than this row's flush is measured with the flush
// once. Every benchmark takes this decision here, so one row of one binary and
// one row of another are measured under the same rule. A zero `ideal_ms` means
// the caller cannot state a roofline time, and the row keeps the cold policy.
inline FlushPolicy RowFlushPolicy(double ideal_ms, double flush_ms,
                                  bool flushing) {
  if (!flushing || !(ideal_ms > 0.0) || !(flush_ms > 0.0)) {
    return FlushPolicy::kPerCall;
  }
  return ideal_ms * kFlushDominatesFactor < flush_ms ? FlushPolicy::kOnce
                                                     : FlushPolicy::kPerCall;
}

template <typename Fn>
Timing TimeWithFlush(WindowTimer* timer, Fn&& call, int iters, int rounds,
                     int warmup, const Flusher* flusher, double flush_ms,
                     FlushPolicy policy = FlushPolicy::kPerCall,
                     int warmup_ms = 0) {
  timer->Warmup(call, warmup, warmup_ms, [flusher] {
    if (flusher != nullptr) flusher->Flush();
  });
  kernels::Synchronize();
  if (policy == FlushPolicy::kOnce) {
    if (flusher != nullptr) {
      flusher->Flush();
      kernels::Synchronize();
    }
    // No subtraction: the flush is outside the event pair.
    return Summarize(timer->Samples([&] { call(); }, rounds, iters), iters);
  }
  std::vector<double> samples = timer->Samples(
      [&] {
        if (flusher != nullptr) flusher->Flush();
        call();
      },
      rounds, iters);
  for (double& sample : samples) sample = std::max(0.0, sample - flush_ms);
  return Summarize(std::move(samples), iters);
}

// The cost of one flush, measured on its own loop so the window above can state
// a call's time and not the flush's.
inline double TimeFlush(WindowTimer* timer, const Flusher& flusher,
                        int rounds) {
  constexpr int kCalibrationIters = 8;
  for (int i = 0; i < kCalibrationIters; ++i) flusher.Flush();
  kernels::Synchronize();
  const std::vector<double> samples = timer->Samples(
      [&flusher] { flusher.Flush(); }, rounds, kCalibrationIters);
  // The **median** is returned and not the minimum: the window holds the mean
  // cost of every flush it contains, so the value removed from a window sample
  // must be a central estimate. Subtracting the minimum leaves the flush's own
  // mean-minus-minimum spread in the answer, and on a row whose call is shorter
  // than its flush that spread is the largest term in the reported time.
  return Summarize(samples, kCalibrationIters).median_ms;
}

// The rounds of the one calibration loop, which is a constant because the cost
// it measures is the same for every benchmark.
inline constexpr int kFlushCalibrationRounds = 5;

// The protocol as one object: the timer, the flush buffer, the measured cost of
// one flush, and the controls the caller set. A benchmark states its call and
// reads a `Timing` back, so no benchmark carries the six controls itself.
class Harness {
 public:
  explicit Harness(const BenchOptions& options, bool flush = true)
      : options_(options), flush_wanted_(flush) {}

  // Allocates the flush buffer and measures the cost of one flush. Returns
  // false when the caller asked for no flush or the buffer does not fit, and
  // the protocol then times a call with no flush.
  bool Init() {
    if (!flush_wanted_) return false;
    if (!flusher_.Init()) return false;
    flush_ms_ = TimeFlush(&timer_, flusher_, kFlushCalibrationRounds);
    flushing_ = true;
    return true;
  }

  // One measurement: `options_.iters` calls in each of `options_.rounds`
  // windows, after `options_.warmup` calls that are not timed. `policy` decides
  // whether the flush runs before every call or once before the window. A
  // non-zero `iters_override` is the iteration count of this row, for a
  // benchmark whose rows need different counts to reach a stable window.
  template <typename Fn>
  Timing Time(Fn&& call, FlushPolicy policy = FlushPolicy::kPerCall,
              int iters_override = 0) {
    const int iters =
        std::max(1, iters_override > 0 ? iters_override : options_.iters);
    return TimeWithFlush(&timer_, call, iters, std::max(1, options_.rounds),
                         std::max(0, options_.warmup),
                         flushing_ ? &flusher_ : nullptr, flush_ms_, policy,
                         std::max(0, options_.warmup_ms));
  }

  // True only after `Init` measured the cost of one flush, so a caller knows
  // whether its rows carry the flush's cost or not.
  bool flushing() const { return flushing_; }
  std::size_t flush_bytes() const { return flusher_.bytes(); }
  double flush_ms() const { return flush_ms_; }

 private:
  BenchOptions options_;
  bool flush_wanted_ = true;
  WindowTimer timer_;
  Flusher flusher_;
  // True only after `Init` measured the cost of one flush.
  bool flushing_ = false;
  double flush_ms_ = 0.0;
};

// --- The rate ---------------------------------------------------------------

// The rate of `flops` over `ms`, in GFLOP/s. The count is the necessary work
// and not the issued work, so two arms of one row compare directly.
inline double Gflops(double flops, double ms) {
  if (!(ms > 0.0) || !(flops > 0.0)) return 0.0;
  return 1e-9 * flops / (ms * 1e-3);
}

// One measurement as the rows the report states. The caller states the row in
// full, and that is the only form, so identity, shape, and the call's own facts
// travel with every row. The statistic the report carries decides whether the
// minimum, the median, or the pair is written, so a benchmark that states one
// number per row writes one row.
//
// `BenchReport::Add` inherits the precision and not the family, so a benchmark
// of one family states that family here.
inline void AddTiming(BenchReport* report, const BenchRow& base,
                      const Timing& timing, double flops) {
  const BenchStatistic statistic = report->statistic();
  BenchRow row = base;
  row.iterations = timing.iters;
  if (statistic == BenchStatistic::kMin || statistic == BenchStatistic::kBoth) {
    row.ms = timing.min_ms;
    row.gflops = Gflops(flops, timing.min_ms);
    report->Add(row);
  }
  if (statistic == BenchStatistic::kMedian ||
      statistic == BenchStatistic::kBoth) {
    row.ms = timing.median_ms;
    row.gflops = Gflops(flops, timing.median_ms);
    // The pair is told apart by the name, so the companion says which window it
    // states.
    if (statistic == BenchStatistic::kBoth) row.name = base.name + ":median";
    report->Add(row);
  }
}

// The flush policy of one row, from the row's own traffic and the report's
// bandwidth. A GPU the report does not hold states no bandwidth, and the
// row's traffic then decides: a call that moves less than one flush is cheaper
// than the flush, so the flush runs once before the window.
inline FlushPolicy RowPolicy(const BenchReport& report, const Harness& harness,
                             double bytes, double flops = 0.0) {
  double memory_ms = 0.0;
  if (report.peak_bandwidth() > 0.0 && bytes > 0.0) {
    memory_ms = bytes / report.peak_bandwidth() * 1e3;
  }
  double compute_ms = 0.0;
  if (report.peak_flops() > 0.0 && flops > 0.0) {
    compute_ms = flops / report.peak_flops() * 1e3;
  }
  const double ideal_ms = std::max(memory_ms, compute_ms);
  if (!(ideal_ms > 0.0) && harness.flushing() &&
      bytes < static_cast<double>(harness.flush_bytes())) {
    return FlushPolicy::kOnce;
  }
  return RowFlushPolicy(ideal_ms, harness.flush_ms(), harness.flushing());
}

// One measured call, as the two rows the report states. `row` carries the
// identity, the traffic, and the name; `flops` is the necessary count, or zero
// for a row that states no rate. A memory-bound family therefore states its
// traffic and nothing else, and this one call writes the byte rate, the share
// of the memory peak, and the two statistics of the protocol.
template <typename Fn>
void MeasureRow(BenchReport* report, Harness* harness, BenchRow row,
                double flops, int iters, Fn&& call) {
  const FlushPolicy policy = RowPolicy(*report, *harness, row.bytes, flops);
  row.flush_policy = FlushPolicyName(policy);
  const Timing timing = harness->Time(call, policy, iters);
  AddTiming(report, row, timing, flops);
}

}  // namespace dev
}  // namespace nanochat

#endif  // NANOCHAT_DEV_KERNELS_BENCH_PROTOCOL_H_
