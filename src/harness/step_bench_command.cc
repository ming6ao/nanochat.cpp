// `step_bench` -- one training step, phase by phase, against the roofline.
//
// The loop's step is `RunAccumulatedStep`, which is the same function the
// trainer runs: a gradient reset, a micro-batch fetch, a forward, a backward,
// an optional reduction, and the optimizer step. This command runs that
// function and nothing around it, so the number it reports is the step's own
// time and not the pipeline's: no parquet read, no log line, no checkpoint, and
// no periodic evaluation.
//
// Two measurements come out of one run, and they answer different questions.
//
//   * The step row times the whole call between two device drains. It is the
//     number a reader compares with the roofline's `step_phase` bound.
//   * The phase rows time one region each, and each needs a drain at its own
//     boundary to be attributable. The phase rows therefore do not sum to the
//     step row: the total also carries those drains, the gradient reset, and
//     the region between the backward and the optimizer. A reader quotes the
//     number he means and not their sum.
//
// The rows carry the phase totals' join key (`<phase>_phase`) and the shape
// string `tools/nanochat roofline` states, so `tools/nanochat attain` states
// the fraction of the bound the device reached for the step and for each phase
// (`docs/roofline.md`, the attainment record).
//
// Run through the entry point:
//
//   tools/nanochat build --config=hopper
//   tools/nanochat run t3-bench -- bazel-bin/src/nanochat_cli step_bench
//       --layers 20 --heads 10 --kv-heads 5 --hidden 1280 --seq 1024
//       --vocab 32768 --batch 16 --window-pattern SSL --iters 12 --json
//
// The same binary built without a device runs the reference backend, so the
// file stays backend-agnostic.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/mfu.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/harness/cli.h"
#include "src/harness/command.h"
#include "src/harness/train.h"
#include "src/harness/train_step.h"

namespace nanochat {
namespace {

constexpr char kProgram[] = "step_bench";

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double>(to - from).count() * 1e3;
}

// The middle sample, which is the statistic the loop's protocol reads.
double Median(std::vector<double> samples) {
  if (samples.empty()) return 0.0;
  const std::size_t middle = samples.size() / 2;
  std::nth_element(samples.begin(), samples.begin() + middle, samples.end());
  double value = samples[middle];
  if (samples.size() % 2 == 0) {
    std::nth_element(samples.begin(), samples.begin() + (middle - 1),
                     samples.end());
    value = 0.5 * (value + samples[middle - 1]);
  }
  return value;
}

// Deterministic xorshift64* so a run reproduces on any backend.
class Rng {
 public:
  explicit Rng(std::uint64_t seed)
      : state_(seed != 0 ? seed : 0x9e3779b97f4a7c15ull) {}
  std::uint64_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return state_;
  }
  int Token(int vocab) {
    return static_cast<int>(Next() % static_cast<std::uint64_t>(vocab));
  }

 private:
  std::uint64_t state_;
};

// One micro-batch, in host memory, handed to the step `accum` times. The tokens
// are drawn once, so the corpus contributes no variance between steps and the
// step time is the step's own.
class InMemorySource final : public MicroBatchSource {
 public:
  InMemorySource(std::vector<int> tokens, std::vector<int> targets, int batch,
                 int seq, int accum)
      : tokens_(std::move(tokens)),
        targets_(std::move(targets)),
        batch_(batch),
        seq_(seq),
        accum_(accum) {}

  bool Next(Batch* batch) override {
    if (served_ >= accum_) {
      served_ = 0;
      return false;
    }
    ++served_;
    batch->tokens = tokens_.data();
    batch->targets = targets_.data();
    batch->batch = batch_;
    batch->seq = seq_;
    return true;
  }

 private:
  std::vector<int> tokens_;
  std::vector<int> targets_;
  int batch_ = 0;
  int seq_ = 0;
  int accum_ = 1;
  int served_ = 0;
};

// The phase clock. Each region ends with a drain, because a region's time is
// only attributable once the device has finished it. That drain is the reason
// the phase rows sum above the step row.
class PhaseClock final : public StepObserver {
 public:
  void Reset() {
    data_ms_ = 0.0;
    forward_ms_ = 0.0;
    backward_ms_ = 0.0;
    optimizer_ms_ = 0.0;
  }

  void BeforeData() override {
    kernels::Synchronize();
    mark_ = Clock::now();
  }
  void AfterData() override { data_ms_ = Stamp(); }
  void AfterForward() override { forward_ms_ = Stamp(); }
  void AfterBackward() override { backward_ms_ = Stamp(); }
  void AfterOptimizer() override { optimizer_ms_ = Stamp(); }

  double data_ms() const { return data_ms_; }
  double forward_ms() const { return forward_ms_; }
  double backward_ms() const { return backward_ms_; }
  double optimizer_ms() const { return optimizer_ms_; }

 private:
  double Stamp() {
    kernels::Synchronize();
    const Clock::time_point now = Clock::now();
    const double ms = Ms(mark_, now);
    mark_ = now;
    return ms;
  }

  Clock::time_point mark_ = Clock::now();
  double data_ms_ = 0.0;
  double forward_ms_ = 0.0;
  double backward_ms_ = 0.0;
  double optimizer_ms_ = 0.0;
};

// The shape string `tools/nanochat roofline` states on its rows
// (`ShapeString` in `src/harness/performance_model.cc`), so the two documents
// join. `wl=mixed` when the layers disagree about the window.
std::string ShapeLabel(const Config& config, int batch) {
  std::string shape = "B=" + std::to_string(batch) +
                      " T=" + std::to_string(config.seq_len) +
                      " H=" + std::to_string(config.num_heads) +
                      " KV=" + std::to_string(config.num_kv_heads) +
                      " D=" + std::to_string(config.head_dim());
  const int first = config.window_left(0);
  bool uniform = true;
  for (int layer = 1; layer < config.num_layers; ++layer) {
    if (config.window_left(layer) != first) {
      uniform = false;
      break;
    }
  }
  shape += uniform ? " wl=" + std::to_string(first) : std::string(" wl=mixed");
  shape += " L=" + std::to_string(config.num_layers);
  return shape;
}

}  // namespace

int RunStepBench(int argc, char** argv) {
  TrainConfig recipe;
  int batch = 0;
  int iters = 0;
  int warmup = 0;
  std::uint64_t seed = 0;
  bool json = false;

  cli::FlagParser flags(kProgram, "step_bench");
  flags.AddInt("--batch", &batch);
  flags.AddInt("--grad-accum", &recipe.grad_accum);
  flags.AddInt("--iters", &iters);
  flags.AddInt("--warmup", &warmup);
  flags.AddU64("--seed", &seed);
  flags.AddSwitch("--json", &json);
  flags.AddModelFlags(&recipe.model);

  const int parse_status = flags.Parse(argc, argv);
  if (parse_status != -1) return parse_status;

  const int accum = recipe.grad_accum > 0 ? recipe.grad_accum : 1;
  if (batch <= 0 || iters <= 0 || warmup < 0 || recipe.model.seq_len <= 0) {
    std::fprintf(stderr, "step_bench: bad shape or iteration count\n");
    return 2;
  }

  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(recipe.model);
  if (!created.ok()) {
    std::fprintf(stderr, "step_bench: %s\n",
                 std::string(created.status().message()).c_str());
    return 1;
  }
  std::unique_ptr<Model> model = std::move(*created);
  model->InitWeights(seed);

  Scheduler scheduler(recipe.scheduler);
  std::unique_ptr<Optimizer> optimizer =
      CreateOptimizer(model.get(), recipe.optimizer, scheduler);

  const std::int64_t rows = static_cast<std::int64_t>(batch) *
                            static_cast<std::int64_t>(recipe.model.seq_len);
  std::vector<int> tokens(static_cast<std::size_t>(rows));
  std::vector<int> targets(static_cast<std::size_t>(rows));
  Rng rng(seed);
  for (std::int64_t i = 0; i < rows; ++i) {
    tokens[static_cast<std::size_t>(i)] = rng.Token(recipe.model.vocab_size);
    targets[static_cast<std::size_t>(i)] = rng.Token(recipe.model.vocab_size);
  }
  InMemorySource source(tokens, targets, batch, recipe.model.seq_len, accum);

  PhaseClock clock;
  std::vector<double> step_ms;
  std::vector<double> data_ms;
  std::vector<double> forward_ms;
  std::vector<double> backward_ms;
  std::vector<double> optimizer_ms;
  step_ms.reserve(static_cast<std::size_t>(warmup + iters));

  const float backward_scale = 1.0f / static_cast<float>(accum);
  int step = 0;
  for (int i = 0; i < warmup + iters; ++i) {
    ++step;
    clock.Reset();
    kernels::Synchronize();
    const Clock::time_point start = Clock::now();
    RunAccumulatedStep(model.get(), optimizer.get(), step, accum,
                       backward_scale, LossAccumulation::kSum, LossRead::kNever,
                       &source, /*reduce=*/{}, &clock);
    kernels::Synchronize();
    const double total = Ms(start, Clock::now());
    if (i < warmup) continue;
    step_ms.push_back(total);
    data_ms.push_back(clock.data_ms());
    forward_ms.push_back(clock.forward_ms());
    backward_ms.push_back(clock.backward_ms());
    optimizer_ms.push_back(clock.optimizer_ms());
  }

  const double step_median = Median(step_ms);
  const double tokens_per_second =
      step_median > 0.0 ? static_cast<double>(recipe.model.seq_len) * batch /
                              (step_median * 1e-3)
                        : 0.0;
  const std::string shape = ShapeLabel(recipe.model, batch);

  BenchReport report;
  // The running device names its own rate. The seam's capability answer is the
  // one source of that name above the backend, and it is cached by the graph
  // (`src/graph/ops.cc`), so the call is not on the timed path.
  const Caps caps = kernels::GetCaps();
  if (caps.device_name != nullptr && caps.device_name[0] != '\0') {
    report.UseDevicePeak(caps.device_name, kBuildPrecision);
  }
  report.SetExtraText("shape_label", shape);
  report.SetExtraText(
      "phases",
      "each phase row ends with a device drain, and the loop's "
      "own work sits outside the four phases, so the phase rows "
      "do not sum to the step row");
  report.SetExtraInt("batch", batch);
  report.SetExtraInt("grad_accum", accum);
  report.SetExtraInt("muon_ns_steps", recipe.optimizer.muon_ns_steps);
  report.SetExtra("tokens_per_second", tokens_per_second);
  report.SetExtra("step_ms", step_median);

  auto add_phase = [&](const char* phase, double ms) {
    BenchRow row;
    row.name = std::string("step_bench:") + phase;
    row.shape = shape;
    row.family = std::string(phase) + "_phase";
    row.phase = phase;
    row.ms = ms;
    row.iterations = iters;
    report.Add(row);
  };
  add_phase("data", Median(data_ms));
  add_phase("forward", Median(forward_ms));
  add_phase("backward", Median(backward_ms));
  add_phase("optimizer", Median(optimizer_ms));
  add_phase("step", step_median);

  BenchOptions options;
  options.json = json;
  report.Print(options);
  return 0;
}

}  // namespace nanochat
