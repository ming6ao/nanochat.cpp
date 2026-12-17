// tests/rl_parity_test.cc -- the reinforcement-learning parity gate.
//
// Reads the fixture produced by `tools/dump_fixtures.py rl` and drives the RL
// step over the recorded rollouts from the recorded initial parameters. The
// step is the shared `nanochat::RlStep`, so the test and the file-driven
// `rl_step` command cannot drift apart.
//
// The gate runs the same step two ways and compares them:
//
//   * in process, over the fixture's parameters and rollouts, and
//   * through `//src:nanochat_cli rl_step`, launched as a subprocess on the
//     same fixture.
//
// It compares the loss, the global gradient norm, and the L2 norm of every
// parameter after every step. It also checks the model-independent
// normalization the fixture records: the valid-target count and the divisor
// `num_valid * num_passes * examples_per_rank`. The fixture carries only the
// model-independent reference, because the host that generated it has no torch;
// the model trajectory parity is pinned by the two runs above, and the
// objective arithmetic is pinned by `//tests:numerics_trace_test`.
//
// The fixture is data, so the same source links the reference CPU backend by
// default and the CUDA backend under `--config=cuda`, and every device read
// goes through `kernels::Memcpy`.

#include <sys/wait.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/harness/rl.h"
#include "tests/oracle_fixture.h"
#include "tests/param_stage.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::CreateOptimizer;
using nanochat::Model;
using nanochat::Optimizer;
using nanochat::OptimizerConfig;
using nanochat::ParamView;
using nanochat::RlStep;
using nanochat::Scheduler;
using nanochat::SchedulerConfig;
using nanochat::oracle::Fixture;
using nanochat::oracle::Tensor;

// The two runs share the same fp32 kernels and the same inputs, so
// the difference is roundoff from separate processes. These bounds match the
// training-parity gate: they leave headroom for a device backend's atomic
// reductions without hiding a real divergence.
constexpr double kLossAtol = 1e-4;
constexpr double kLossRtol = 5e-3;
constexpr double kGradAtol = 1e-4;
constexpr double kGradRtol = 1e-2;
constexpr double kParamL2Atol = 1e-4;
constexpr double kParamL2Rtol = 5e-3;

double g_max_loss_error = 0.0;
double g_max_grad_error = 0.0;
double g_max_param_error = 0.0;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

bool Within(double got, double want, double atol, double rtol) {
  return std::fabs(got - want) <= atol + rtol * std::fabs(want);
}

std::string Getenv(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : std::string();
}

inline float AsFloat32(ComputeType value) { return value; }

// Copies a (possibly device-resident) buffer to host floats.
std::vector<float> ReadCompute(const ComputeType* src, std::int64_t count) {
  std::vector<ComputeType> host(static_cast<std::size_t>(count));
  if (count > 0) {
    nanochat::kernels::Memcpy(
        host.data(), src, static_cast<std::size_t>(count) * sizeof(ComputeType),
        CopyDir::kDeviceToHost);
  }
  std::vector<float> out(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] =
        AsFloat32(host[static_cast<std::size_t>(i)]);
  }
  return out;
}

double L2Norm(const ComputeType* data, std::int64_t count) {
  const std::vector<float> host = ReadCompute(data, count);
  double sum = 0.0;
  for (float value : host) sum += static_cast<double>(value) * value;
  return std::sqrt(sum);
}

Config ConfigFromFixture(const Fixture& fixture) {
  Config config;
  config.num_layers =
      static_cast<int>(fixture.Get("config/layers").scalar_int());
  config.num_heads = static_cast<int>(fixture.Get("config/heads").scalar_int());
  config.num_kv_heads =
      static_cast<int>(fixture.Get("config/kv_heads").scalar_int());
  config.hidden_dim = static_cast<int>(fixture.Get("config/embd").scalar_int());
  config.seq_len = static_cast<int>(fixture.Get("config/seq").scalar_int());
  config.vocab_size =
      static_cast<int>(fixture.Get("config/vocab").scalar_int());
  config.padded_vocab_size =
      static_cast<int>(fixture.Get("config/padded_vocab").scalar_int());
  config.rope_base = 100000.0f;
  const Tensor& pattern = fixture.Get("config/window_pattern");
  config.window_pattern =
      std::string(pattern.data, pattern.data + pattern.numel());
  return config;
}

OptimizerConfig OptimizerFromFixture(const Fixture& fixture) {
  OptimizerConfig opt;
  opt.unembedding_lr = fixture.Get("config/opt/unembedding_lr").scalar_f32();
  opt.embedding_lr = fixture.Get("config/opt/embedding_lr").scalar_f32();
  opt.matrix_lr = fixture.Get("config/opt/matrix_lr").scalar_f32();
  opt.scalar_lr = fixture.Get("config/opt/scalar_lr").scalar_f32();
  opt.weight_decay = fixture.Get("config/opt/weight_decay").scalar_f32();
  opt.clip = fixture.Get("config/opt/clip").scalar_f32();
  opt.adam_eps = fixture.Get("config/opt/adam_eps").scalar_f32();
  opt.muon_ns_steps =
      static_cast<int>(fixture.Get("config/opt/muon_ns_steps").scalar_int());
  opt.muon_beta2 = fixture.Get("config/opt/muon_beta2").scalar_f32();
  return opt;
}

SchedulerConfig SchedulerFromFixture(const Fixture& fixture) {
  SchedulerConfig sched;
  sched.num_iterations =
      static_cast<int>(fixture.Get("config/sched/num_iterations").scalar_int());
  sched.warmup_steps =
      static_cast<int>(fixture.Get("config/sched/warmup_steps").scalar_int());
  sched.warmdown_ratio =
      fixture.Get("config/sched/warmdown_ratio").scalar_f32();
  sched.final_lr_frac = fixture.Get("config/sched/final_lr_frac").scalar_f32();
  sched.weight_decay_base =
      fixture.Get("config/sched/weight_decay_base").scalar_f32();
  sched.muon_momentum_warmup_steps =
      fixture.Get("config/sched/muon_momentum_warmup_steps").scalar_f32();
  sched.muon_momentum_start =
      fixture.Get("config/sched/muon_momentum_start").scalar_f32();
  sched.muon_momentum_peak =
      fixture.Get("config/sched/muon_momentum_peak").scalar_f32();
  sched.muon_momentum_final =
      fixture.Get("config/sched/muon_momentum_final").scalar_f32();
  return sched;
}

// Loads `param/<name>` into every model parameter. The names match PyTorch's
// `named_parameters()` (proven by the oracle test), so the mapping is direct.
void LoadParameters(const Fixture& fixture, Model* model) {
  for (const ParamView& view : model->params()) {
    const std::string record = std::string("param/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing parameter record '" + record + "'";
    const Tensor& source = fixture.Get(record);
    ASSERT_EQ(source.numel(), view.count)
        << Format("parameter '%s' count mismatch: model %lld fixture %lld",
                  view.name, static_cast<long long>(view.count),
                  static_cast<long long>(source.numel()));
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] = source.f32()[i];
    }
    nanochat::testutil::StageParameter(view, host.data());
  }
  // The write landed in the fp32 master, so rebuild every compute copy.
  model->SyncCompute();
}

std::string LocateFixture() {
  std::vector<std::string> candidates;
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  if (!arguments.empty()) candidates.emplace_back(arguments[0]);
  const std::string src_dir = Getenv("TEST_SRCDIR");
  const std::string workspace = Getenv("TEST_WORKSPACE");
  if (!src_dir.empty()) {
    if (!workspace.empty()) {
      candidates.push_back(src_dir + "/" + workspace +
                           "/tests/data/models/nanochat-default/rl_parity.bin");
    }
    candidates.push_back(
        src_dir + "/_main/tests/data/models/nanochat-default/rl_parity.bin");
  }
  candidates.emplace_back("tests/data/models/nanochat-default/rl_parity.bin");
  candidates.emplace_back(
      "../tests/data/models/nanochat-default/rl_parity.bin");
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error(
      "RL parity fixture not found; pass "
      "tests/data/models/nanochat-default/rl_parity.bin as argv[1]");
}

// Locates the `rl_step` binary. The first choice is the path the build passes
// as `$(rootpath //src:nanochat_cli)`, which is a runfiles path and survives a
// wrapper that drops the test environment: the GPU queue runs the test through
// `--run_under`, and `TEST_SRCDIR` did not reach it, so the runfiles guesses
// below all missed. The environment override and the guesses stay for a hand
// run.
std::string LocateRlStep() {
  std::vector<std::string> candidates;
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  if (arguments.size() > 1) candidates.emplace_back(arguments[1]);
  const std::string override = Getenv("NANOCHAT_RL_STEP");
  if (!override.empty()) candidates.push_back(override);
  const std::string src_dir = Getenv("TEST_SRCDIR");
  const std::string workspace = Getenv("TEST_WORKSPACE");
  if (!src_dir.empty()) {
    if (!workspace.empty()) {
      candidates.push_back(src_dir + "/" + workspace + "/src/nanochat_cli");
    }
    candidates.push_back(src_dir + "/_main/src/nanochat_cli");
  }
  candidates.emplace_back("bazel-bin/src/nanochat_cli");
  candidates.emplace_back("../bazel-bin/src/nanochat_cli");
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error(
      "nanochat_cli not found in the runfiles tree; add //src:nanochat_cli to "
      "the test data or set NANOCHAT_RL_STEP");
}

std::string ShellQuote(const std::string& text) {
  std::string quoted = "'";
  for (char c : text) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += "'";
  return quoted;
}

std::string TempDir() {
  const std::string dir = Getenv("TEST_TMPDIR");
  return dir.empty() ? std::string("/tmp") : dir;
}

void CheckLoss(int step, double got, double want) {
  const double diff = std::fabs(got - want);
  g_max_loss_error = std::max(g_max_loss_error, diff);
  EXPECT_TRUE(Within(got, want, kLossAtol, kLossRtol)) << Format(
      "step %d loss: got %.9g want %.9g (|diff|=%.3g)", step, got, want, diff);
}

void CheckGradNorm(int step, double got, double want) {
  const double diff = std::fabs(got - want);
  g_max_grad_error = std::max(g_max_grad_error, diff);
  EXPECT_TRUE(Within(got, want, kGradAtol, kGradRtol))
      << Format("step %d grad_norm: got %.9g want %.9g (|diff|=%.3g)", step,
                got, want, diff);
}

void CheckParamL2(int step, const std::string& name, double got, double want) {
  const double diff = std::fabs(got - want);
  g_max_param_error = std::max(g_max_param_error, diff);
  EXPECT_TRUE(Within(got, want, kParamL2Atol, kParamL2Rtol))
      << Format("step %d param_l2/%s: got %.9g want %.9g (|diff|=%.3g)", step,
                name.c_str(), got, want, diff);
}

void RunParity(const std::string& fixture_path, const std::string& step_path) {
  const Fixture fixture = Fixture::Load(fixture_path);
  if (fixture.Get("config/version").scalar_int() != 1) {
    throw std::runtime_error("unsupported RL-parity fixture version");
  }
  const Config config = ConfigFromFixture(fixture);
  const int batch = static_cast<int>(fixture.Get("config/batch").scalar_int());
  const int seq = static_cast<int>(fixture.Get("config/seq").scalar_int());
  const int steps = static_cast<int>(fixture.Get("config/steps").scalar_int());
  const int num_passes =
      static_cast<int>(fixture.Get("config/num_passes").scalar_int());
  const int examples_per_rank =
      static_cast<int>(fixture.Get("config/examples_per_rank").scalar_int());
  if (batch <= 0 || seq <= 0 || steps <= 0 || num_passes <= 0 ||
      examples_per_rank <= 0) {
    throw std::runtime_error("the fixture has a nonpositive dimension");
  }
  const OptimizerConfig opt = OptimizerFromFixture(fixture);
  const SchedulerConfig sched = SchedulerFromFixture(fixture);
  const Scheduler scheduler(sched);

  // --- the expected trajectory, in process -------------------------------
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  if (model == nullptr) throw std::runtime_error("cannot create the model");
  LoadParameters(fixture, model.get());
  std::unique_ptr<Optimizer> optimizer =
      CreateOptimizer(model.get(), opt, scheduler);
  if (optimizer == nullptr) {
    throw std::runtime_error("cannot create the optimizer");
  }

  std::vector<double> expected_loss(static_cast<std::size_t>(steps) + 1, 0.0);
  std::vector<double> expected_grad(static_cast<std::size_t>(steps) + 1, 0.0);
  std::vector<std::vector<double>> expected_param(
      static_cast<std::size_t>(steps) + 1,
      std::vector<double>(model->params().size(), 0.0));
  std::vector<int> expected_valid(static_cast<std::size_t>(steps) + 1, 0);

  for (int step = 1; step <= steps; ++step) {
    const std::string prefix = "rollout/" + std::to_string(step - 1) + "/";
    const Tensor& tokens = fixture.Get(prefix + "tokens");
    const Tensor& targets = fixture.Get(prefix + "targets");
    const Tensor& advantages = fixture.Get(prefix + "advantages");
    const int* token_data = reinterpret_cast<const int*>(tokens.i32());
    const int* target_data = reinterpret_cast<const int*>(targets.i32());
    const float* advantage_data = advantages.f32();

    int valid = 0;
    for (std::int64_t i = 0; i < targets.numel(); ++i) {
      if (target_data[i] != -1) ++valid;
    }
    expected_valid[static_cast<std::size_t>(step)] = valid;

    const float loss =
        RlStep(model.get(), optimizer.get(), token_data, target_data,
               advantage_data, batch, seq, num_passes, examples_per_rank, step);
    expected_loss[static_cast<std::size_t>(step)] = loss;
    expected_grad[static_cast<std::size_t>(step)] = optimizer->GradNorm();
    const std::vector<ParamView> params = model->params();
    for (std::size_t index = 0; index < params.size(); ++index) {
      expected_param[static_cast<std::size_t>(step)][index] =
          L2Norm(params[index].value, params[index].count);
    }
  }

  // --- the same trajectory, through the file-driven binary ---------------
  const std::string out_path = TempDir() + "/rl_parity_result.bin";
  const std::string binary = step_path;
  // One binary runs every stage, so the subcommand names this one.
  const std::string command = ShellQuote(binary) + " rl_step --fixture " +
                              ShellQuote(fixture_path) + " --out " +
                              ShellQuote(out_path);
  const int status = std::system(command.c_str());
  ASSERT_FALSE(status == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      << "nanochat_cli rl_step did not run successfully (exit " +
             std::to_string(status) + ")";
  const Fixture actual = Fixture::Load(out_path);
  ASSERT_EQ(actual.Get("result/version").scalar_int(), 1)
      << "nanochat_cli rl_step wrote an unsupported result version";
  ASSERT_FALSE(actual.Get("result/batch").scalar_int() != batch ||
               actual.Get("result/seq").scalar_int() != seq ||
               actual.Get("result/steps").scalar_int() != steps)
      << "nanochat_cli rl_step wrote the wrong result shape";

  for (int step = 1; step <= steps; ++step) {
    const std::string prefix = "result/step/" + std::to_string(step);
    CheckLoss(step, actual.Get(prefix + "/loss").scalar_f32(),
              expected_loss[static_cast<std::size_t>(step)]);
    CheckGradNorm(step, actual.Get(prefix + "/grad_norm").scalar_f32(),
                  expected_grad[static_cast<std::size_t>(step)]);
    EXPECT_FALSE(
        static_cast<int>(actual.Get(prefix + "/valid_targets").scalar_int()) !=
        expected_valid[static_cast<std::size_t>(step)])
        << Format("step %d valid_targets: got %d want %d", step,
                  static_cast<int>(
                      actual.Get(prefix + "/valid_targets").scalar_int()),
                  expected_valid[static_cast<std::size_t>(step)]);
    const std::vector<ParamView> params = model->params();
    for (std::size_t index = 0; index < params.size(); ++index) {
      const std::string record = prefix + "/param_l2/" + params[index].name;
      CheckParamL2(step, params[index].name, actual.Get(record).scalar_f32(),
                   expected_param[static_cast<std::size_t>(step)][index]);
    }
  }

  // --- the model-independent normalization reference ---------------------
  for (int step = 0; step < steps; ++step) {
    const std::string prefix = "ref/" + std::to_string(step) + "/";
    const int want_valid =
        static_cast<int>(fixture.Get(prefix + "valid_targets").scalar_int());
    const std::int64_t want_divisor =
        fixture.Get(prefix + "divisor").scalar_int();
    const std::int64_t expected_divisor =
        static_cast<std::int64_t>(want_valid) * num_passes * examples_per_rank;
    EXPECT_EQ(want_valid, expected_valid[static_cast<std::size_t>(step + 1)])
        << Format("ref/%d/valid_targets: got %d want %d", step, want_valid,
                  expected_valid[static_cast<std::size_t>(step + 1)]);
    EXPECT_EQ(want_divisor, expected_divisor)
        << Format("ref/%d/divisor: got %lld want %lld", step,
                  static_cast<long long>(want_divisor),
                  static_cast<long long>(expected_divisor));
  }
}

}  // namespace

// The fixture pins the shifted-target rule: the first sampled token is the
// target at prompt_len - 1, prompt positions stay ignored, and the last
// position has no target. Both the in-process step and `rl_step` read this
// layout, so an unshifted generator cannot enter the tree silently.
TEST(RlParityTest, FixtureUsesShiftedSampledTargets) {
  const Fixture fixture = Fixture::Load(LocateFixture());
  const int batch = static_cast<int>(fixture.Get("config/batch").scalar_int());
  const int seq = static_cast<int>(fixture.Get("config/seq").scalar_int());
  const int steps = static_cast<int>(fixture.Get("config/steps").scalar_int());
  const int prompt_len =
      static_cast<int>(fixture.Get("config/prompt_len").scalar_int());
  ASSERT_GT(prompt_len, 0);
  ASSERT_LT(prompt_len, seq);
  const int expected_valid = batch * (seq - prompt_len);
  for (int step = 0; step < steps; ++step) {
    const std::string prefix = "rollout/" + std::to_string(step) + "/";
    const Tensor& tokens = fixture.Get(prefix + "tokens");
    const Tensor& targets = fixture.Get(prefix + "targets");
    const Tensor& advantages = fixture.Get(prefix + "advantages");
    const int* token_data = reinterpret_cast<const int*>(tokens.i32());
    const int* target_data = reinterpret_cast<const int*>(targets.i32());
    const float* advantage_data = advantages.f32();
    int valid = 0;
    for (int row = 0; row < batch; ++row) {
      const float row_advantage = advantage_data[row * seq + prompt_len - 1];
      for (int p = 0; p < seq; ++p) {
        const int index = row * seq + p;
        if (p + 1 < seq && p + 1 >= prompt_len) {
          EXPECT_EQ(target_data[index], token_data[index + 1])
              << prefix << "target at " << row << "x" << p;
          EXPECT_FLOAT_EQ(advantage_data[index], row_advantage)
              << prefix << "weight at " << row << "x" << p;
          ++valid;
        } else {
          EXPECT_EQ(target_data[index], -1)
              << prefix << "ignored target at " << row << "x" << p;
          EXPECT_FLOAT_EQ(advantage_data[index], 0.0f)
              << prefix << "zero weight at " << row << "x" << p;
        }
      }
    }
    EXPECT_EQ(valid, expected_valid) << prefix << "fixture valid-target count";
    const int recorded = static_cast<int>(
        fixture.Get("ref/" + std::to_string(step) + "/valid_targets")
            .scalar_int());
    EXPECT_EQ(recorded, expected_valid) << prefix << "normalization reference";
  }
}

TEST(RlParityTest, Harness) {
  const absl::Status gate1 = nanochat::RunCatching(
      [&] { RunParity(LocateFixture(), LocateRlStep()); });
  ASSERT_THAT(gate1, IsOk());
  std::printf(
      "rl_parity: max errors (loss %.3g, grad_norm %.3g, param_l2 %.3g)%s\n",
      g_max_loss_error, g_max_grad_error, g_max_param_error, "");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
