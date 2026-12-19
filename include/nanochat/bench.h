#ifndef NANOCHAT_BENCH_H_
#define NANOCHAT_BENCH_H_

// The benchmark report: one row per measured feature, one JSON document, and
// the two denominators that turn a rate into a share of a device's peak.
//
// This header is the *only* writer of the `nanochat.bench.v3` document. A
// benchmark binary in `backends/` and the harness benchmarks in `src/` both
// reach the writer here, so one schema has one producer and cannot drift
// between two hand-formatted strings.
//
// It is also the only reader of a benchmark's shared controls. Every benchmark
// takes `--json`, `--out`, `--warmup`, `--iters`, and `--rounds` from
// `ConsumeBenchOption` or from `ParseBenchOptions`, so one control has one
// spelling and one default.
//
// It holds no vendor header and no CUDA event. The device-event timer stays in
// `backends/cuda/kernels/testing/bench_utils.h`, which includes this header and
// adds `EventTimer`; the host-only `src/harness/eval_bench_command.cc` includes
// it and times with a steady clock. A host-only target therefore reports the
// same document without linking the CUDA runtime.
//
// A row states two rates, so it can share a peak at either limit of the
// roofline: `gflops` against the declared dense FLOP/s, and `bytes` against the
// declared peak bandwidth. A compute-bound family reports the first and a
// memory-bound family the second, and both join a predicted row of the same
// identity.
//
// The row identity is what makes a measured row and a predicted row join. A row
// carries `family`, `phase`, `precision`, and `shape`:
//
//   * `family` is the operation the counter table names, with no phase and no
//  shape in it (`attention`, `gemm`, `muon_orthogonalisation`).
//   * `phase` is the phase of the optimizer step the row belongs to, spelled as
//  the roofline report spells it (`forward`, `backward`, `optimizer`,
//     `sync`). It is empty when the benchmark does not separate phases.
//   * `precision` is the precision the arithmetic ran at, spelled `fp32`,
//     `bf16`, or `fp8`. It is empty when the benchmark does not state one.
//   * `shape` is the workload, in the `B= T= H= KV= D=` spelling the attention
//     benchmarks already use.
//
// The four fields are compared as strings. A model row and a measured row of
// the same family, phase, precision, and shape describe the same work, so their
// `ms` and `work_ratio` are comparable without a conversion step.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "nanochat/device_profile.h"
#include "nanochat/tensor.h"

namespace nanochat {

// The statistic a row states. `kMin` is the fastest window, which is the number
// a rate gate reads. `kMedian` is the middle window, which is the number a
// decision reads. `kBoth` writes the pair. A measurement states one statistic
// by default, so a report that compares two settings stays short and one row of
// one setting is one number.
enum class BenchStatistic { kMin, kMedian, kBoth };

// `statistic` as a control spells it.
inline const char* BenchStatisticName(BenchStatistic statistic) {
  switch (statistic) {
    case BenchStatistic::kMedian:
      return "median";
    case BenchStatistic::kBoth:
      return "both";
    case BenchStatistic::kMin:
    default:
      return "min";
  }
}

// Benchmark controls. `iters` calls are timed per round; the reported value is
// the best (minimum) mean per call across `rounds` rounds. Warm-up calls are
// not timed. Defaults are tuned for millisecond-scale device kernels: few
// calls, because each call is expensive and event resolution is already fine.
struct BenchOptions {
  int warmup = 2;
  int warmup_ms = 0;
  int iters = 3;
  int rounds = 3;
  bool json = false;
  std::string out;  // optional path to also write the JSON report
  // The statistic every row states. One number per row is the default.
  BenchStatistic statistic = BenchStatistic::kMin;
};

// The shared controls as a usage line. A benchmark prints it under its own
// synopsis, and `ParseBenchOptions` prints it with a rejected argument, so the
// accepted set of a control has one spelling.
inline constexpr char kBenchControlsUsage[] =
    "  [--json] [--out PATH] [--warmup N] [--warmup-ms N] [--iters N] "
    "[--rounds N] [--statistic min|median|both]";

// The outcome of reading one argument as a shared control.
enum class BenchParse {
  kNotMine,   // the control belongs to the benchmark; leave `index` alone
  kConsumed,  // a shared control was read and `index` was advanced past it
  kHelp,      // `--help` or `-h` was read; print the usage and exit 1
  kBadValue,  // a shared control carried no usable value; exit 2
};

// Reads `argv[*index]` as one shared control, and advances `*index` past the
// value of a control that has one. It is the form a benchmark with flags of its
// own uses, because an argument it does not recognise is left to the caller:
//
//  for (int i = 1; i < argc; ++i) {
//  const BenchParse parsed = ConsumeBenchOption(argc, argv, &i, &options);
//  if (parsed == BenchParse::kConsumed) continue;
//  if (parsed != BenchParse::kNotMine) return BenchUsage(kUsage, parsed);
//  const std::string arg(argv[i]);
//  if (arg == "--self-test") {... } else { return BenchUsage(k, parsed); }
//   }
//
// A count of zero is accepted and the timer clamps it to one call, so a
// benchmark that derives its own count from its shape can state a zero default
// and tell an explicit count from an absent one.
inline BenchParse ConsumeBenchOption(int argc, char** argv, int* index,
                                     BenchOptions* options) {
  const std::string arg = argv[*index];
  const bool has_value = *index + 1 < argc;
  if (arg == "--json") {
    options->json = true;
    return BenchParse::kConsumed;
  }
  if (arg == "--help" || arg == "-h") return BenchParse::kHelp;
  if (arg == "--out") {
    if (!has_value) return BenchParse::kBadValue;
    options->out = argv[++*index];
    return BenchParse::kConsumed;
  }
  if (arg == "--statistic") {
    if (!has_value) return BenchParse::kBadValue;
    const std::string value = argv[++*index];
    if (value == "min") {
      options->statistic = BenchStatistic::kMin;
    } else if (value == "median") {
      options->statistic = BenchStatistic::kMedian;
    } else if (value == "both") {
      options->statistic = BenchStatistic::kBoth;
    } else {
      return BenchParse::kBadValue;
    }
    return BenchParse::kConsumed;
  }
  int* target = nullptr;
  if (arg == "--warmup") {
    target = &options->warmup;
  } else if (arg == "--warmup-ms") {
    target = &options->warmup_ms;
  } else if (arg == "--iters") {
    target = &options->iters;
  } else if (arg == "--rounds") {
    target = &options->rounds;
  }
  if (target == nullptr) return BenchParse::kNotMine;
  if (!has_value) return BenchParse::kBadValue;
  const std::string text = argv[++*index];
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || (end != nullptr && *end != '\0') || value < 0 ||
      value > 1000000) {
    return BenchParse::kBadValue;
  }
  *target = static_cast<int>(value);
  return BenchParse::kConsumed;
}

// Prints `usage` and the shared controls to stderr. It returns the status a
// benchmark answers for a rejected argument: 1 for `--help` and 2 otherwise.
// One text answers a bad control, so a benchmark does not write its own.
inline int BenchUsage(const char* usage, BenchParse parsed) {
  std::fprintf(stderr, "%s\n%s\n", usage, kBenchControlsUsage);
  return parsed == BenchParse::kHelp ? 1 : 2;
}

// Parses `argv[1..]` as shared controls only. Returns 0 on success, 1 for
// `--help`, and 2 for an argument this benchmark does not accept, after
// printing `usage` and the shared controls to stderr. It is the whole parser of
// a benchmark that has no flags of its own.
inline int ParseBenchOptions(int argc, char** argv, BenchOptions* options,
                             const char* usage) {
  for (int i = 1; i < argc; ++i) {
    const BenchParse parsed = ConsumeBenchOption(argc, argv, &i, options);
    if (parsed == BenchParse::kConsumed) continue;
    return BenchUsage(usage, parsed);
  }
  return 0;
}

// One measurement's samples: the fastest window, the middle window, and the
// mean. `iters` is the calls one window held, so a reader knows what the number
// rests on.
struct Timing {
  double min_ms = 0.0;
  double median_ms = 0.0;
  double mean_ms = 0.0;
  int iters = 0;
};

// The three statistics of one sample set. The samples are milliseconds per
// call, one per round, so this is the only place the statistic of a measurement
// is decided and every timer in the tree states the same three numbers.
inline Timing Summarize(std::vector<double> samples, int iters) {
  Timing timing;
  timing.iters = iters;
  if (samples.empty()) return timing;
  std::sort(samples.begin(), samples.end());
  timing.min_ms = samples.front();
  timing.mean_ms = 0.0;
  for (double sample : samples) timing.mean_ms += sample;
  timing.mean_ms /= static_cast<double>(samples.size());
  timing.median_ms = samples[samples.size() / 2];
  if (samples.size() % 2 == 0) {
    timing.median_ms =
        0.5 * (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]);
  }
  return timing;
}

// The short name of `precision`, as a report spells it.
inline const char* BenchPrecisionName(BuildPrecision precision) {
  switch (precision) {
    case BuildPrecision::kBf16:
      return "bf16";
    case BuildPrecision::kFp8:
      return "fp8";
    case BuildPrecision::kFp32:
    default:
      return "fp32";
  }
}

// The rate over `peak_flops` without the clamp. A value above 1.0 is a finding,
// so the report keeps it and the writer states it beside the clamped share.
inline double RawMfuOf(double gflops, double peak_flops) {
  if (!(peak_flops > 0.0) || !(gflops > 0.0)) return 0.0;
  const double mfu = gflops * 1e9 / peak_flops;
  if (!std::isfinite(mfu) || mfu < 0.0) return 0.0;
  return mfu;
}

// Achieved rate over `peak_flops`, clamped to [0, 1]. A row with no rate, or a
// report with no peak, states no share.
inline double MfuOf(double gflops, double peak_flops) {
  const double mfu = RawMfuOf(gflops, peak_flops);
  return mfu > 1.0 ? 1.0 : mfu;
}

// One row's traffic over `peak_bandwidth`, clamped to [0, 1] as `MfuOf` does.
// A row that states no traffic, or a report that states no bandwidth, states no
// share.
inline double MemoryShareOf(double bytes, double ms, double peak_bandwidth) {
  if (!(peak_bandwidth > 0.0) || !(bytes > 0.0) || !(ms > 0.0)) return 0.0;
  const double share = bytes / (ms * 1e-3) / peak_bandwidth;
  if (!std::isfinite(share) || share < 0.0) return 0.0;
  return share > 1.0 ? 1.0 : share;
}

// The byte rate of one row, in GB/s. Zero when the row states no traffic.
inline double BytesPerSecond(double bytes, double ms) {
  if (!(bytes > 0.0) || !(ms > 0.0)) return 0.0;
  const double rate = bytes / (ms * 1e-3);
  return std::isfinite(rate) ? rate : 0.0;
}

// One measured feature.
struct BenchRow {
  std::string name;
  std::string shape;
  double ms = 0.0;
  double gflops = 0.0;  // achieved GFLOP/s using the necessary operation count
  // Issued work over necessary work, when the benchmark accounts for both.
  // Zero means the benchmark does not report the ratio.
  double work_ratio = 0.0;
  // Model FLOPs utilization: the achieved rate over the peak dense rate of the
  // running GPU. Zero means the report states no peak, or that the GPU
  // declares no rate at the precision the benchmark named.
  double mfu = 0.0;
  // The unclamped rate over the peak. A value above 1.0 is a finding, so the
  // writer emits it only beside the clamped share when it exceeds one.
  double mfu_raw = 0.0;
  // The spread of one row, for a benchmark that times repeated samples. Zero
  // `repeats` means the benchmark states one number and the writer omits the
  // keys, as it does for every other optional row field.
  double ms_min = 0.0;
  double ms_median = 0.0;
  double ms_max = 0.0;
  double ms_mean = 0.0;
  int repeats = 0;
  // The algorithmic traffic of one measured call, in bytes. A memory-bound row
  // states it, and the report then gives the row its byte rate and its share of
  // the declared peak bandwidth. Zero means the benchmark does not state its
  // traffic, and both keys are omitted.
  double bytes = 0.0;
  // The minimum roofline traffic beside the measured traffic, when a benchmark
  // distinguishes them. Zero means the row states one traffic number only.
  double min_bytes = 0.0;
  // The flush policy the row used: "per-call", "once", or empty when the
  // benchmark does not state it.
  std::string flush_policy;
  // The traffic over the report's peak bandwidth, clamped to [0, 1]. Zero means
  // the row states no traffic, or the report states no bandwidth.
  double memory_share = 0.0;
  // The join identity. Empty means the row does not state that field, and the
  // row is reported but takes part in no join.
  std::string family;
  std::string phase;
  std::string precision;
  // The measured-shape facts, for a benchmark that sizes its own call. Zero
  // means the benchmark does not state that field, and the key is omitted, so a
  // row of a family that has neither reads exactly as it did before these two
  // fields existed. They are additive inside `nanochat.bench.v3`: a reader that
  // knows neither key ignores them.
  int iterations = 0;  // the iteration count the per-call time came from
  int occupancy = 0;   // the blocks per multiprocessor the arm answers
};

// Collects rows and emits a human-readable table, a JSON document, or both.
// The JSON schema is `nanochat.bench.v3`.
//
// A report that states a peak rate gives every row its share of that rate. One
// call does it, so a benchmark reports Model FLOPs Utilization without naming a
// device, a precision, or a table:
//
//   BenchReport report;
//  report.UseDevicePeak(DeviceName(), BuildPrecision::kBf16);
//  report.SetRowIdentity("attention", "forward");
//  report.Add("attention_fwd:d8_s512", "B=8 T=512 H=4 KV=4 D=128", 12.3, 45.6,
//              ratio);
//  report.Print(opt);
class BenchReport {
 public:
  // Appends one row. The identity set by `SetRowIdentity` and the report's
  // precision are inherited, so a loop over rows of one family states them
  // once.
  void Add(const std::string& name, const std::string& shape, double ms,
           double gflops = 0.0, double work_ratio = 0.0, int iterations = 0,
           int occupancy = 0, double bytes = 0.0) {
    BenchRow row;
    row.name = name;
    row.shape = shape;
    row.ms = ms;
    row.gflops = gflops;
    row.work_ratio = work_ratio;
    row.iterations = iterations;
    row.occupancy = occupancy;
    row.bytes = bytes;
    row.family = family_;
    row.phase = phase_;
    row.precision = precision_;
    row.mfu = MfuOf(row.gflops, peak_flops_);
    row.mfu_raw = RawMfuOf(row.gflops, peak_flops_);
    row.memory_share = MemoryShareOf(row.bytes, row.ms, peak_bandwidth_);
    rows_.push_back(std::move(row));
  }

  // Appends a row whose fields the caller states in full. It is the form a
  // benchmark uses when its rows belong to more than one family. A field the
  // row leaves empty is inherited from `SetRowIdentity`, exactly as the other
  // `Add` inherits it, so a row states its name and its time and no more.
  void Add(const BenchRow& row) {
    BenchRow copy = row;
    if (copy.family.empty()) copy.family = family_;
    if (copy.phase.empty()) copy.phase = phase_;
    if (copy.precision.empty()) copy.precision = precision_;
    copy.mfu = MfuOf(copy.gflops, peak_flops_);
    copy.mfu_raw = RawMfuOf(copy.gflops, peak_flops_);
    copy.memory_share = MemoryShareOf(copy.bytes, copy.ms, peak_bandwidth_);
    rows_.push_back(std::move(copy));
  }

  // The family and the phase every later `Add` inherits.
  void SetRowIdentity(const std::string& family,
                      const std::string& phase = std::string()) {
    family_ = family;
    phase_ = phase;
  }

  // The precision every later row inherits, and the one the report states. A
  // row that already carries a precision keeps it, because the row stated it.
  void SetPrecision(BuildPrecision precision) {
    precision_ = BenchPrecisionName(precision);
  }

  // The statistic `AddTiming` states. One number per row is the default; a
  // measurement that must show its spread asks for both.
  void SetStatistic(BenchStatistic statistic) { statistic_ = statistic; }
  BenchStatistic statistic() const { return statistic_; }

  // States the denominator from a named GPU: its declared rate at
  // `precision`, read through `nanochat/device_profile.h`. Returns the rate, or
  // zero when no declaration names the GPU or it declares no rate at that
  // precision. The device name the report carries is the name it was given, so
  // a reader compares it with the name the roofline report carries.
  double UseDevicePeak(const std::string& device_name,
                       BuildPrecision precision = kBuildPrecision) {
    device_ = device_name;
    precision_ = BenchPrecisionName(precision);
    peak_flops_ = PeakFlopsFor(device_name, precision);
    // The bandwidth is a property of the GPU and not of a precision, so the
    // same declaration answers both limits of the roofline. A GPU the table
    // does not hold states no bandwidth, and its rows then state no memory
    // share.
    const DeviceProfile* profile = FindDeviceProfile(device_name);
    peak_bandwidth_ =
        profile != nullptr ? profile->peak_bandwidth_bytes_per_second : 0.0;
    stated_ = true;
    FillShare();
    return peak_flops_;
  }

  // States the denominator by hand, in FLOP/s, for a GPU the table does not
  // hold or for a rate a caller fixes. Zero leaves every share out.
  void SetPeakFlops(double peak_flops) {
    peak_flops_ = peak_flops;
    stated_ = true;
    FillShare();
  }

  // States the peak bandwidth by hand, in bytes per second, so a row that
  // states its traffic also states its share of the memory peak. Zero leaves
  // every memory share out.
  void SetPeakBandwidth(double peak_bandwidth_bytes_per_second) {
    peak_bandwidth_ = peak_bandwidth_bytes_per_second;
    stated_ = true;
    FillShare();
  }

  // One extra top-level field, for a benchmark whose report carries a number
  // that is not a row (the evaluation arena's bytes, the token rate of a
  // forward, and the baseline it is compared with). The writer emits it beside
  // the rows, so such a benchmark still uses one writer for its rows.
  void SetExtra(const std::string& key, double value) {
    extras_.emplace_back(key, JsonDouble(value));
  }
  // The same field as an exact integer, for a count a reader may parse as one
  // (a byte count, a batch size).
  void SetExtraInt(const std::string& key, long long value) {
    extras_.emplace_back(key, std::to_string(value));
  }
  void SetExtraText(const std::string& key, const std::string& value) {
    extras_.emplace_back(key, JsonString(value));
  }
  void SetExtraBool(const std::string& key, bool value) {
    extras_.emplace_back(key, value ? "true" : "false");
  }

  // True when any row's unclamped rate exceeds its peak. The writer still
  // states the clamped row share, and the caller writes this flag beside it.
  bool MfuOutOfRange() const {
    for (const BenchRow& row : rows_) {
      if (row.mfu_raw > 1.0) return true;
    }
    return false;
  }

  double peak_flops() const { return peak_flops_; }
  double peak_bandwidth() const { return peak_bandwidth_; }
  const std::string& device() const { return device_; }
  const std::string& precision() const { return precision_; }
  const std::vector<BenchRow>& rows() const { return rows_; }

  // One line naming the two denominators, or the reason there is none.
  std::string PeakCaption() const {
    const char* device = device_.empty() ? "this device" : device_.c_str();
    char buffer[256];
    if (!(peak_flops_ > 0.0)) {
      std::snprintf(buffer, sizeof(buffer),
                    "no declared peak rate for %s, MFU is not reported",
                    device);
    } else {
      std::snprintf(
          buffer, sizeof(buffer), "MFU peak %.1f GFLOP/s on %s (%s)",
          peak_flops_ * 1e-9, device,
          precision_.empty() ? "build precision" : precision_.c_str());
    }
    std::string caption(buffer);
    if (peak_bandwidth_ > 0.0) {
      std::snprintf(buffer, sizeof(buffer), ", memory peak %.1f GB/s",
                    peak_bandwidth_ * 1e-9);
      caption += buffer;
    }
    return caption;
  }

  // The JSON document. The row fields come first and the extras follow, so a
  // reader that knows the schema reads the same keys in the same order.
  std::string Json() const {
    std::string text = "{\"schema\":\"nanochat.bench.v3\"";
    if (!device_.empty()) text += ",\"device\":" + JsonString(device_);
    if (!precision_.empty()) {
      text += ",\"precision\":" + JsonString(precision_);
    }
    if (peak_flops_ > 0.0) {
      text += ",\"peak_flops\":" + JsonDouble(peak_flops_);
    }
    if (peak_bandwidth_ > 0.0) {
      text += ",\"peak_bandwidth\":" + JsonDouble(peak_bandwidth_);
    }
    text += ",\"rows\":[";
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      if (i != 0) text += ",";
      const BenchRow& row = rows_[i];
      text += "{\"name\":" + JsonString(row.name);
      if (!row.family.empty()) {
        text += ",\"family\":" + JsonString(row.family);
      }
      if (!row.phase.empty()) text += ",\"phase\":" + JsonString(row.phase);
      if (!row.precision.empty()) {
        text += ",\"precision\":" + JsonString(row.precision);
      }
      text += ",\"shape\":" + JsonString(row.shape) +
              ",\"ms\":" + JsonDouble(row.ms) +
              ",\"gflops\":" + JsonDouble(row.gflops) +
              ",\"work_ratio\":" + JsonDouble(row.work_ratio) +
              ",\"mfu\":" + JsonDouble(row.mfu);
      if (row.bytes > 0.0) {
        text += ",\"bytes\":" + JsonDouble(row.bytes);
        if (row.min_bytes > 0.0) {
          text += ",\"min_bytes\":" + JsonDouble(row.min_bytes);
        }
        if (row.memory_share > 0.0) {
          text += ",\"memory_share\":" + JsonDouble(row.memory_share);
        }
      }
      if (!row.flush_policy.empty()) {
        text += ",\"flush_policy\":" + JsonString(row.flush_policy);
      }
      if (row.repeats > 0) {
        text += ",\"ms_min\":" + JsonDouble(row.ms_min) +
                ",\"ms_median\":" + JsonDouble(row.ms_median) +
                ",\"ms_max\":" + JsonDouble(row.ms_max) +
                ",\"ms_mean\":" + JsonDouble(row.ms_mean) +
                ",\"repeats\":" + std::to_string(row.repeats);
      }
      if (row.mfu_raw > 1.0) {
        text += ",\"mfu_raw\":" + JsonDouble(row.mfu_raw);
      }
      if (row.iterations > 0) {
        text += ",\"iterations\":" + std::to_string(row.iterations);
      }
      if (row.occupancy > 0) {
        text += ",\"occupancy\":" + std::to_string(row.occupancy);
      }
      text += "}";
    }
    text += "]";
    for (const auto& extra : extras_) {
      text += "," + JsonString(extra.first) + ":" + extra.second;
    }
    text += "}";
    return text;
  }

  // Print to stdout, and write the JSON report to `opt.out` when set. A report
  // whose `opt.json` is set prints only the document, so a caller can pipe it.
  void Print(const BenchOptions& opt) const {
    if (!opt.out.empty()) {
      std::FILE* file = std::fopen(opt.out.c_str(), "wb");
      if (file != nullptr) {
        const std::string text = Json();
        std::fwrite(text.data(), 1, text.size(), file);
        std::fputc('\n', file);
        std::fclose(file);
      }
    }
    if (opt.json) {
      const std::string text = Json();
      std::fwrite(text.data(), 1, text.size(), stdout);
      std::fputc('\n', stdout);
      return;
    }
    PrintTable();
  }

 private:
  // Recomputes the share of every row from its own rate and the current
  // denominators, so the order of `Add` and `UseDevicePeak` never matters.
  void FillShare() {
    for (BenchRow& row : rows_) {
      row.mfu = MfuOf(row.gflops, peak_flops_);
      row.mfu_raw = RawMfuOf(row.gflops, peak_flops_);
      row.memory_share = MemoryShareOf(row.bytes, row.ms, peak_bandwidth_);
    }
  }

  void PrintTable() const {
    std::size_t name_width = 4;
    std::size_t shape_width = 5;
    bool show_mfu = false;
    bool show_bytes = false;
    bool show_memory = false;
    for (const BenchRow& row : rows_) {
      name_width = std::max(name_width, row.name.size());
      shape_width = std::max(shape_width, row.shape.size());
      show_mfu = show_mfu || row.mfu > 0.0;
      show_bytes = show_bytes || row.bytes > 0.0;
      show_memory = show_memory || row.memory_share > 0.0;
    }
    // The denominator stands above the table it explains, and only a report
    // that states one prints it. A report that states none keeps the earlier
    // three-column shape.
    if (stated_) std::printf("# %s\n", PeakCaption().c_str());
    std::printf("%-*s  %-*s  %10s  %10s  %10s", static_cast<int>(name_width),
                "name", static_cast<int>(shape_width), "shape", "ms", "GFLOP/s",
                "issue/need");
    if (show_bytes) std::printf("  %9s", "GB/s");
    if (show_mfu) std::printf("  %6s", "MFU");
    if (show_memory) std::printf("  %6s", "mem");
    std::printf("\n");
    for (const BenchRow& row : rows_) {
      char ratio[16];
      if (row.work_ratio > 0.0) {
        std::snprintf(ratio, sizeof(ratio), "%.3f", row.work_ratio);
      } else {
        std::snprintf(ratio, sizeof(ratio), "-");
      }
      std::printf("%-*s  %-*s  %10.4f  %10.1f  %10s",
                  static_cast<int>(name_width), row.name.c_str(),
                  static_cast<int>(shape_width), row.shape.c_str(), row.ms,
                  row.gflops, ratio);
      if (show_bytes) {
        char gbs[24];
        if (row.bytes > 0.0) {
          std::snprintf(gbs, sizeof(gbs), "%.1f",
                        BytesPerSecond(row.bytes, row.ms) * 1e-9);
        } else {
          std::snprintf(gbs, sizeof(gbs), "-");
        }
        std::printf("  %9s", gbs);
      }
      if (show_mfu) {
        char mfu[16];
        if (row.mfu > 0.0) {
          std::snprintf(mfu, sizeof(mfu), "%.1f%%", row.mfu * 100.0);
        } else {
          std::snprintf(mfu, sizeof(mfu), "-");
        }
        std::printf("  %6s", mfu);
      }
      if (show_memory) {
        char memory[16];
        if (row.memory_share > 0.0) {
          std::snprintf(memory, sizeof(memory), "%.1f%%",
                        row.memory_share * 100.0);
        } else {
          std::snprintf(memory, sizeof(memory), "-");
        }
        std::printf("  %6s", memory);
      }
      std::printf("\n");
    }
  }

  static std::string JsonString(const std::string& value) {
    std::string out = "\"";
    for (char c : value) {
      if (c == '"' || c == '\\') {
        out.push_back('\\');
        out.push_back(c);
      } else if (c == '\n') {
        out += "\\n";
      } else {
        out.push_back(c);
      }
    }
    out.push_back('"');
    return out;
  }

  static std::string JsonDouble(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.6g", value);
    return std::string(buffer);
  }

  std::vector<BenchRow> rows_;
  std::vector<std::pair<std::string, std::string>> extras_;
  std::string device_;
  std::string precision_;
  std::string family_;
  std::string phase_;
  double peak_flops_ = 0.0;
  double peak_bandwidth_ = 0.0;
  BenchStatistic statistic_ = BenchStatistic::kMin;
  bool stated_ = false;
};

}  // namespace nanochat

#endif  // NANOCHAT_BENCH_H_
