// `rl_step` -- the file-driven reinforcement-learning step.
//
// It is the RL analog of the training-parity harness (docs/post-training.md
// section 4, docs/distributed.md Part 1, section 6.4,
// docs/post-training.md section 5.1). It reads a fixture that holds the model
// configuration, the optimizer and schedule configuration, the initial
// parameters, and, per step, a recorded rollout (tokens and targets with `-1`
// at every ignored position) and the per-position advantage weights. It runs
// the *shared* RL step
// (`nanochat::RlStep`, the same code the C ABI and the persistent worker call),
// and reports the loss, the global gradient norm, and the L2 norm of every
// parameter after every step. It writes those as a result fixture and prints a
// summary.
//
// The step is shared, not copied: the divisor `num_valid * num_passes *
// examples_per_rank` is computed in C++ by `RlStep` (docs/distributed.md
// section 5.7), so this binary never computes it.
//
// The fixture wire format is the little-endian `NANOORC1` container of
// `src/container.h`; the fixture is produced by
// `tools/dump_fixtures.py rl`. The result file carries only `result/`
// records, so a reader can parse it on its own.
//
//   tools/nanochat run t0-cpu -- <rl_step> --fixture in.bin --out out.bin

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/cli.h"
#include "src/command.h"
#include "src/rl.h"
#include "src/rl_fixture.h"

namespace nanochat {
namespace {

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::Model;
using nanochat::Optimizer;
using nanochat::OptimizerConfig;
using nanochat::ParamView;
using nanochat::Scheduler;
using nanochat::SchedulerConfig;
using nanochat::rl_fixture::FindRecord;
using nanochat::rl_fixture::FloatAt;
using nanochat::rl_fixture::IntAt;
using nanochat::rl_fixture::kFp32;
using nanochat::rl_fixture::kFp64;
using nanochat::rl_fixture::kInt32;
using nanochat::rl_fixture::kInt64;
using nanochat::rl_fixture::kUInt8;
using nanochat::rl_fixture::kVersion;
using nanochat::rl_fixture::LoadRecords;
using nanochat::rl_fixture::MakeFloat32;
using nanochat::rl_fixture::MakeInt32;
using nanochat::rl_fixture::ReadFloat32Vector;
using nanochat::rl_fixture::ReadInt32Vector;
using nanochat::rl_fixture::Record;
using nanochat::rl_fixture::SaveRecords;
using nanochat::rl_fixture::ScalarFloat;
using nanochat::rl_fixture::ScalarInt;

inline float AsFloat32(ComputeType value) { return value; }

inline void StoreFloat(ComputeType* dst, float value) { *dst = value; }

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

absl::StatusOr<Config> ConfigFromFixture(const std::vector<Record>& records) {
  Config config;
  std::int32_t value = 0;
  const std::pair<const char*, int*> fields[] = {
      {"config/layers", &config.num_layers},
      {"config/heads", &config.num_heads},
      {"config/kv_heads", &config.num_kv_heads},
      {"config/embd", &config.hidden_dim},
      {"config/seq", &config.seq_len},
      {"config/vocab", &config.vocab_size},
      {"config/padded_vocab", &config.padded_vocab_size},
  };
  for (const std::pair<const char*, int*>& field : fields) {
    const absl::Status status = ScalarInt(records, field.first, &value);
    if (!status.ok()) return status;
    *field.second = static_cast<int>(value);
  }
  config.rope_base = 100000.0f;
  const Record* pattern = FindRecord(records, "config/window_pattern");
  if (pattern != nullptr) {
    config.window_pattern =
        std::string(pattern->data.begin(), pattern->data.end());
  }
  return config;
}

absl::StatusOr<OptimizerConfig> OptimizerFromFixture(
    const std::vector<Record>& records) {
  OptimizerConfig opt;
  const std::pair<const char*, float*> fields[] = {
      {"config/opt/unembedding_lr", &opt.unembedding_lr},
      {"config/opt/embedding_lr", &opt.embedding_lr},
      {"config/opt/matrix_lr", &opt.matrix_lr},
      {"config/opt/scalar_lr", &opt.scalar_lr},
      {"config/opt/weight_decay", &opt.weight_decay},
      {"config/opt/clip", &opt.clip},
      {"config/opt/adam_eps", &opt.adam_eps},
      {"config/opt/muon_beta2", &opt.muon_beta2},
  };
  for (const std::pair<const char*, float*>& field : fields) {
    const absl::Status status = ScalarFloat(records, field.first, field.second);
    if (!status.ok()) return status;
  }
  std::int32_t ns_steps = 0;
  const absl::Status status =
      ScalarInt(records, "config/opt/muon_ns_steps", &ns_steps);
  if (!status.ok()) return status;
  opt.muon_ns_steps = static_cast<int>(ns_steps);
  return opt;
}

absl::StatusOr<SchedulerConfig> SchedulerFromFixture(
    const std::vector<Record>& records) {
  SchedulerConfig sched;
  std::int32_t int_value = 0;
  absl::Status status =
      ScalarInt(records, "config/sched/num_iterations", &int_value);
  if (!status.ok()) return status;
  sched.num_iterations = static_cast<int>(int_value);
  status = ScalarInt(records, "config/sched/warmup_steps", &int_value);
  if (!status.ok()) return status;
  sched.warmup_steps = static_cast<int>(int_value);
  const std::pair<const char*, float*> fields[] = {
      {"config/sched/warmdown_ratio", &sched.warmdown_ratio},
      {"config/sched/final_lr_frac", &sched.final_lr_frac},
      {"config/sched/weight_decay_base", &sched.weight_decay_base},
      {"config/sched/muon_momentum_warmup_steps",
       &sched.muon_momentum_warmup_steps},
      {"config/sched/muon_momentum_start", &sched.muon_momentum_start},
      {"config/sched/muon_momentum_peak", &sched.muon_momentum_peak},
      {"config/sched/muon_momentum_final", &sched.muon_momentum_final},
  };
  for (const std::pair<const char*, float*>& field : fields) {
    status = ScalarFloat(records, field.first, field.second);
    if (!status.ok()) return status;
  }
  return sched;
}

// Loads `param/<name>` into every model parameter. The names match PyTorch's
// `named_parameters()` (proven by the oracle test), so the mapping is direct.
absl::Status LoadParameters(const std::vector<Record>& records, Model* model) {
  for (const ParamView& view : model->params()) {
    const std::string name = std::string("param/") + view.name;
    const Record* source = FindRecord(records, name);
    if (source == nullptr || source->dtype != kFp32 ||
        source->numel() != view.count) {
      return absl::InvalidArgumentError(
          "missing or malformed parameter record '" + name + "'");
    }
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] =
          FloatAt(*source, static_cast<std::size_t>(i));
    }
    // The canonical persistent weight is the fp32 master; the compute copy is
    // rebuilt from it (docs/precision.md section 5).
    nanochat::kernels::Memcpy(
        view.master, host.data(),
        static_cast<std::size_t>(view.count) * sizeof(float),
        CopyDir::kHostToDevice);
  }
  model->SyncCompute();
  return absl::Status();
}

constexpr char kUsage[] =
    "usage: nanochat_cli rl_step [options]   (alias: rl_step [options])\n"
    "  --fixture PATH   input RL fixture with parameters and "
    "rollouts\n"
    "  --out PATH       output fixture with the reported trajectory\n";

}  // namespace

constexpr char kProgram[] = "rl_step";

int RunRlStep(int argc, char** argv) {
  std::string fixture_path;
  std::string out_path;

  cli::FlagParser flags(kProgram);
  flags.SetUsage(kUsage);
  flags.AddString("--fixture", &fixture_path);
  flags.AddAlias("--in", "--fixture");
  flags.AddAlias("--input", "--fixture");
  flags.AddString("--out", &out_path);
  flags.AddAlias("--output", "--out");

  const int parse_status = flags.Parse(argc, argv);
  if (parse_status != -1) return parse_status;

  if (fixture_path.empty() || out_path.empty()) {
    std::fprintf(stderr, "rl_step: --fixture and --out are required\n");
    std::fputs(kUsage, stderr);
    return 2;
  }

  std::vector<Record> records;
  std::string error;
  if (const absl::Status status = LoadRecords(fixture_path, &records);
      !status.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(status.message()).c_str());
    return 1;
  }

  std::int32_t version = 0;
  const absl::Status version_status =
      ScalarInt(records, "config/version", &version);
  if (!version_status.ok() || version != 1) {
    std::fprintf(stderr, "rl_step: unsupported fixture version\n");
    return 1;
  }

  const absl::StatusOr<Config> parsed_config = ConfigFromFixture(records);
  if (!parsed_config.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(parsed_config.status().message()).c_str());
    return 1;
  }
  const Config config = *parsed_config;
  const absl::StatusOr<OptimizerConfig> parsed_optimizer =
      OptimizerFromFixture(records);
  if (!parsed_optimizer.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(parsed_optimizer.status().message()).c_str());
    return 1;
  }
  const OptimizerConfig opt = *parsed_optimizer;
  const absl::StatusOr<SchedulerConfig> parsed_scheduler =
      SchedulerFromFixture(records);
  if (!parsed_scheduler.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(parsed_scheduler.status().message()).c_str());
    return 1;
  }
  const SchedulerConfig sched = *parsed_scheduler;
  const Scheduler scheduler(sched);

  std::int32_t batch = 0;
  std::int32_t seq = 0;
  std::int32_t steps = 0;
  std::int32_t num_passes = 0;
  std::int32_t examples_per_rank = 0;
  const std::pair<const char*, std::int32_t*> shape_fields[] = {
      {"config/batch", &batch},
      {"config/seq", &seq},
      {"config/steps", &steps},
      {"config/num_passes", &num_passes},
      {"config/examples_per_rank", &examples_per_rank},
  };
  for (const std::pair<const char*, std::int32_t*>& field : shape_fields) {
    const absl::Status status = ScalarInt(records, field.first, field.second);
    if (!status.ok()) {
      std::fprintf(stderr, "rl_step: %s\n",
                   std::string(status.message()).c_str());
      return 1;
    }
  }
  if (batch <= 0 || seq <= 0 || steps <= 0 || num_passes <= 0 ||
      examples_per_rank <= 0) {
    std::fprintf(stderr, "rl_step: the fixture has a nonpositive dimension\n");
    return 1;
  }

  std::unique_ptr<Model> model = Model::Create(config);
  if (model == nullptr) {
    std::fprintf(stderr, "rl_step: cannot create the model\n");
    return 1;
  }
  const absl::Status loaded = LoadParameters(records, model.get());
  if (!loaded.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(loaded.message()).c_str());
    return 1;
  }
  std::unique_ptr<Optimizer> optimizer =
      nanochat::CreateOptimizer(model.get(), opt, scheduler);
  if (optimizer == nullptr) {
    std::fprintf(stderr, "rl_step: cannot create the optimizer\n");
    return 1;
  }

  const std::int64_t rows =
      static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(seq);
  std::vector<Record> output;
  output.push_back(
      MakeInt32("result/version", {1}, {static_cast<std::int32_t>(kVersion)}));
  output.push_back(MakeInt32("result/batch", {1}, {batch}));
  output.push_back(MakeInt32("result/seq", {1}, {seq}));
  output.push_back(MakeInt32("result/steps", {1}, {steps}));

  for (int step = 1; step <= steps; ++step) {
    const std::string prefix = "rollout/" + std::to_string(step - 1) + "/";
    std::vector<std::int32_t> tokens_i32;
    std::vector<std::int32_t> targets_i32;
    std::vector<float> advantages;
    const absl::Status tokens_status =
        ReadInt32Vector(records, prefix + "tokens", rows, &tokens_i32);
    if (!tokens_status.ok()) {
      std::fprintf(stderr, "rl_step: %s\n",
                   std::string(tokens_status.message()).c_str());
      return 1;
    }
    const absl::Status targets_status =
        ReadInt32Vector(records, prefix + "targets", rows, &targets_i32);
    if (!targets_status.ok()) {
      std::fprintf(stderr, "rl_step: %s\n",
                   std::string(targets_status.message()).c_str());
      return 1;
    }
    const absl::Status advantages_status =
        ReadFloat32Vector(records, prefix + "advantages", rows, &advantages);
    if (!advantages_status.ok()) {
      std::fprintf(stderr, "rl_step: %s\n",
                   std::string(advantages_status.message()).c_str());
      return 1;
    }
    const std::vector<int> tokens(tokens_i32.begin(), tokens_i32.end());
    const std::vector<int> targets(targets_i32.begin(), targets_i32.end());

    const float loss = nanochat::RlStep(
        model.get(), optimizer.get(), tokens.data(), targets.data(),
        advantages.data(), batch, seq, num_passes, examples_per_rank, step);

    std::int32_t valid = 0;
    for (int index = 0; index < static_cast<int>(rows); ++index) {
      if (targets[static_cast<std::size_t>(index)] != -1) ++valid;
    }
    const std::string step_prefix = "result/step/" + std::to_string(step);
    output.push_back(MakeFloat32(step_prefix + "/loss", {1}, {loss}));
    output.push_back(
        MakeFloat32(step_prefix + "/grad_norm", {1}, {optimizer->GradNorm()}));
    output.push_back(MakeInt32(step_prefix + "/valid_targets", {1}, {valid}));
    for (const ParamView& view : model->params()) {
      const double l2 = L2Norm(view.value, view.count);
      output.push_back(MakeFloat32(step_prefix + "/param_l2/" + view.name, {1},
                                   {static_cast<float>(l2)}));
    }
    std::printf("rl_step: step %d loss %.6g grad_norm %.6g valid %d\n", step,
                static_cast<double>(loss),
                static_cast<double>(optimizer->GradNorm()), valid);
  }

  if (const absl::Status status = SaveRecords(out_path, output); !status.ok()) {
    std::fprintf(stderr, "rl_step: %s\n",
                 std::string(status.message()).c_str());
    return 1;
  }
  std::printf("rl_step: ran %d step(s) over %d x %d, wrote %s\n", steps, batch,
              seq, out_path.c_str());
  return 0;
}
}  // namespace nanochat
