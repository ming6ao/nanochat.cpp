// `rl_worker` -- the persistent reinforcement-learning worker
// (docs/post-training.md Part 1, section 4, docs/distributed.md Part 1,
// section 6.4).
//
// The process holds the model and the optimizer across steps and speaks the
// pipe protocol documented in `src/rl_worker.h`. On a workstation the facade
// launches it through `tools/nanochat train -- <worker>`; on Kaggle the facade
// starts it directly under `NANOCHAT_SANDBOX_BACKEND=none`
// (docs/post-training.md Part 1, section 6).
//
// It also offers a fixture-driven smoke mode so the worker can be gated
// without the Python bridge:
//
//   tools/nanochat verify -- ./bazel-bin/src/rl_worker
//       --fixture tests/data/rl_parity.bin --steps 2
//
// The smoke run replays the recorded rollouts through the same shared
// `nanochat::RlStep` the bridge would reach, so a passing run proves the worker
// end to end without generation.
//
// Every run must go through `tools/nanochat`; the entry point refuses to start
// outside the sandbox (`RequireSandboxOrDie`).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/cli.h"
#include "src/command.h"
#include "src/rl_fixture.h"
#include "src/rl_worker.h"
#include "src/train.h"

namespace nanochat {
namespace {

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::Model;
using nanochat::OptimizerConfig;
using nanochat::ParamView;
using nanochat::RlWorker;
using nanochat::SchedulerConfig;
namespace rf = nanochat::rl_fixture;

inline float AsFloat32(ComputeType value) { return value; }

inline void StoreFloat(ComputeType* dst, float value) { *dst = value; }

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

absl::StatusOr<Config> ConfigFromFixture(
    const std::vector<rf::Record>& records) {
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
    const absl::Status status = rf::ScalarInt(records, field.first, &value);
    if (!status.ok()) return status;
    *field.second = static_cast<int>(value);
  }
  config.rope_base = 100000.0f;
  const rf::Record* pattern = rf::FindRecord(records, "config/window_pattern");
  if (pattern != nullptr) {
    config.window_pattern =
        std::string(pattern->data.begin(), pattern->data.end());
  }
  return config;
}

absl::StatusOr<OptimizerConfig> OptimizerFromFixture(
    const std::vector<rf::Record>& records) {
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
    const absl::Status status =
        rf::ScalarFloat(records, field.first, field.second);
    if (!status.ok()) return status;
  }
  std::int32_t ns_steps = 0;
  const absl::Status status =
      rf::ScalarInt(records, "config/opt/muon_ns_steps", &ns_steps);
  if (!status.ok()) return status;
  opt.muon_ns_steps = static_cast<int>(ns_steps);
  return opt;
}

absl::StatusOr<SchedulerConfig> SchedulerFromFixture(
    const std::vector<rf::Record>& records) {
  SchedulerConfig sched;
  std::int32_t int_value = 0;
  absl::Status status =
      rf::ScalarInt(records, "config/sched/num_iterations", &int_value);
  if (!status.ok()) return status;
  sched.num_iterations = static_cast<int>(int_value);
  status = rf::ScalarInt(records, "config/sched/warmup_steps", &int_value);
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
    status = rf::ScalarFloat(records, field.first, field.second);
    if (!status.ok()) return status;
  }
  return sched;
}

// Loads `param/<name>` into every model parameter. The names match PyTorch's
// `named_parameters()` (proven by the oracle test).
absl::Status LoadParameters(const std::vector<rf::Record>& records,
                            Model* model) {
  for (const ParamView& view : model->params()) {
    const std::string name = std::string("param/") + view.name;
    const rf::Record* source = rf::FindRecord(records, name);
    if (source == nullptr || source->dtype != rf::kFp32 ||
        source->numel() != view.count) {
      return absl::InvalidArgumentError(
          "missing or malformed parameter record '" + name + "'");
    }
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] =
          rf::FloatAt(*source, static_cast<std::size_t>(i));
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
    "usage: nanochat_cli rl_worker [options]   (alias: rl_worker [options])\n"
    "  --fixture PATH        load config, optimizer, schedule, and initial\n"
    "                        parameters from an NANOORC1 RL fixture\n"
    "  --checkpoint PATH     load parameters and optimizer state from a\n"
    "                        checkpoint container\n"
    "  --steps N             fixture smoke mode: replay N recorded rollouts\n"
    "                        and exit (requires --fixture)\n"
    "  --out PATH            smoke mode: write the result fixture here\n"
    "  --save PATH           write a checkpoint on exit\n"
    "  [model flags: --layers --heads --kv-heads --hidden --seq\n"
    "   --vocab --padded-vocab --window-pattern --rope-base\n"
    "   --value-embedding <0|1>]\n"
    "  [optimizer flags: --embedding-lr --unembedding-lr --matrix-lr\n"
    "   --scalar-lr --weight-decay --clip --adam-eps --muon-ns-steps\n"
    "   --muon-beta2]\n"
    "  [schedule flags: --num-iterations --warmup-steps --warmdown-ratio\n"
    "   --final-lr-frac --weight-decay-base --muon-momentum-warmup-steps\n"
    "   --muon-momentum-start --muon-momentum-peak --muon-momentum-final]\n"
    "\n"
    "Without --steps the worker serves the pipe protocol on stdin/stdout\n"
    "(src/rl_worker.h).\n";

// Runs the recorded rollouts of `records` through the shared step.
int SmokeRun(RlWorker* worker, const std::vector<rf::Record>& records,
             int batch, int seq, int num_passes, int examples_per_rank,
             int requested_steps, const std::string& out_path) {
  const std::int64_t rows =
      static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(seq);
  std::vector<rf::Record> output;
  if (!out_path.empty()) {
    output.push_back(rf::MakeInt32("result/version", {1},
                                   {static_cast<std::int32_t>(rf::kVersion)}));
    output.push_back(rf::MakeInt32("result/batch", {1}, {batch}));
    output.push_back(rf::MakeInt32("result/seq", {1}, {seq}));
    output.push_back(rf::MakeInt32("result/steps", {1}, {requested_steps}));
  }

  std::string error;
  for (int step = 1; step <= requested_steps; ++step) {
    const std::string prefix = "rollout/" + std::to_string(step - 1) + "/";
    std::vector<std::int32_t> tokens_i32;
    std::vector<std::int32_t> targets_i32;
    std::vector<float> advantages;
    const absl::Status tokens_status =
        rf::ReadInt32Vector(records, prefix + "tokens", rows, &tokens_i32);
    if (!tokens_status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(tokens_status.message()).c_str());
      return 1;
    }
    const absl::Status targets_status =
        rf::ReadInt32Vector(records, prefix + "targets", rows, &targets_i32);
    if (!targets_status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(targets_status.message()).c_str());
      return 1;
    }
    const absl::Status advantages_status = rf::ReadFloat32Vector(
        records, prefix + "advantages", rows, &advantages);
    if (!advantages_status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(advantages_status.message()).c_str());
      return 1;
    }
    const std::vector<int> tokens(tokens_i32.begin(), tokens_i32.end());
    const std::vector<int> targets(targets_i32.begin(), targets_i32.end());

    const nanochat::RlWorkerResult result =
        worker->Step(tokens.data(), targets.data(), advantages.data(), batch,
                     seq, num_passes, examples_per_rank);

    if (!out_path.empty()) {
      const std::string step_prefix = "result/step/" + std::to_string(step);
      output.push_back(
          rf::MakeFloat32(step_prefix + "/loss", {1}, {result.loss}));
      output.push_back(
          rf::MakeFloat32(step_prefix + "/grad_norm", {1}, {result.grad_norm}));
      output.push_back(rf::MakeInt32(step_prefix + "/valid_targets", {1},
                                     {result.valid_targets}));
      for (const ParamView& view : worker->model()->params()) {
        const double l2 = L2Norm(view.value, view.count);
        output.push_back(rf::MakeFloat32(step_prefix + "/param_l2/" + view.name,
                                         {1}, {static_cast<float>(l2)}));
      }
    }
    std::printf("rl_worker: step %d loss %.6g grad_norm %.6g valid %d\n", step,
                static_cast<double>(result.loss),
                static_cast<double>(result.grad_norm), result.valid_targets);
  }

  if (!out_path.empty()) {
    const absl::Status saved = rf::SaveRecords(out_path, output);
    if (!saved.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(saved.message()).c_str());
      return 1;
    }
  }
  return 0;
}

}  // namespace

constexpr char kProgram[] = "rl_worker";

int RunRlWorker(int argc, char** argv) {
  Config model_config;
  OptimizerConfig optimizer_config;
  SchedulerConfig scheduler_config;
  std::string fixture_path;
  std::string checkpoint_path;
  std::string save_path;
  std::string out_path;
  int requested_steps = 0;
  bool have_steps = false;

  cli::FlagParser flags(kProgram);
  flags.SetUsage(kUsage);
  flags.AddString("--fixture", &fixture_path);
  flags.AddString("--checkpoint", &checkpoint_path);
  flags.AddString("--save", &save_path);
  flags.AddString("--out", &out_path);
  // `--steps` must be positive, so it is checked here and not by `AddInt`.
  flags.AddValue(
      "--steps", [&requested_steps, &have_steps](std::string_view value) {
        if (!cli::ParseInt(value, &requested_steps) || requested_steps <= 0) {
          return false;
        }
        have_steps = true;
        return true;
      });
  flags.AddFloat("--embedding-lr", &optimizer_config.embedding_lr);
  flags.AddFloat("--unembedding-lr", &optimizer_config.unembedding_lr);
  flags.AddFloat("--matrix-lr", &optimizer_config.matrix_lr);
  flags.AddFloat("--scalar-lr", &optimizer_config.scalar_lr);
  flags.AddFloat("--weight-decay", &optimizer_config.weight_decay);
  flags.AddFloat("--clip", &optimizer_config.clip);
  flags.AddFloat("--adam-eps", &optimizer_config.adam_eps);
  flags.AddInt("--muon-ns-steps", &optimizer_config.muon_ns_steps);
  flags.AddFloat("--muon-beta2", &optimizer_config.muon_beta2);
  flags.AddInt("--num-iterations", &scheduler_config.num_iterations);
  flags.AddInt("--warmup-steps", &scheduler_config.warmup_steps);
  flags.AddFloat("--warmdown-ratio", &scheduler_config.warmdown_ratio);
  flags.AddFloat("--final-lr-frac", &scheduler_config.final_lr_frac);
  flags.AddFloat("--weight-decay-base", &scheduler_config.weight_decay_base);
  flags.AddFloat("--muon-momentum-warmup-steps",
                 &scheduler_config.muon_momentum_warmup_steps);
  flags.AddFloat("--muon-momentum-start",
                 &scheduler_config.muon_momentum_start);
  flags.AddFloat("--muon-momentum-peak", &scheduler_config.muon_momentum_peak);
  flags.AddFloat("--muon-momentum-final",
                 &scheduler_config.muon_momentum_final);
  flags.AddModelFlags(&model_config);

  const int parse_status = flags.Parse(argc, argv);
  if (parse_status != -1) return parse_status;

  // --- load the fixture configuration and parameters ---------------------
  std::vector<rf::Record> records;
  int batch = 1;
  int seq = 0;
  int fixture_steps = 0;
  int num_passes = 1;
  int examples_per_rank = 1;
  if (!fixture_path.empty()) {
    std::string error;
    if (const absl::Status status = rf::LoadRecords(fixture_path, &records);
        !status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(status.message()).c_str());
      return 1;
    }
    std::int32_t version = 0;
    const absl::Status version_status =
        rf::ScalarInt(records, "config/version", &version);
    if (!version_status.ok() || version != 1) {
      std::fprintf(stderr, "rl_worker: unsupported fixture version\n");
      return 1;
    }
    const absl::StatusOr<Config> parsed_config = ConfigFromFixture(records);
    if (!parsed_config.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(parsed_config.status().message()).c_str());
      return 1;
    }
    model_config = *parsed_config;
    const absl::StatusOr<OptimizerConfig> parsed_optimizer =
        OptimizerFromFixture(records);
    if (!parsed_optimizer.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(parsed_optimizer.status().message()).c_str());
      return 1;
    }
    optimizer_config = *parsed_optimizer;
    const absl::StatusOr<SchedulerConfig> parsed_scheduler =
        SchedulerFromFixture(records);
    if (!parsed_scheduler.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(parsed_scheduler.status().message()).c_str());
      return 1;
    }
    scheduler_config = *parsed_scheduler;
    std::int32_t value = 0;
    if (const absl::Status status =
            rf::ScalarInt(records, "config/batch", &value);
        !status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(status.message()).c_str());
      return 1;
    }
    batch = static_cast<int>(value);
    if (const absl::Status status =
            rf::ScalarInt(records, "config/seq", &value);
        !status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(status.message()).c_str());
      return 1;
    }
    seq = static_cast<int>(value);
    if (const absl::Status status =
            rf::ScalarInt(records, "config/steps", &value);
        !status.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(status.message()).c_str());
      return 1;
    }
    fixture_steps = static_cast<int>(value);
    const absl::Status passes_status =
        rf::ScalarInt(records, "config/num_passes", &value);
    if (!passes_status.ok() || value <= 0) {
      std::fprintf(stderr, "rl_worker: bad config/num_passes\n");
      return 1;
    }
    num_passes = static_cast<int>(value);
    const absl::Status ranks_status =
        rf::ScalarInt(records, "config/examples_per_rank", &value);
    if (!ranks_status.ok() || value <= 0) {
      std::fprintf(stderr, "rl_worker: bad config/examples_per_rank\n");
      return 1;
    }
    examples_per_rank = static_cast<int>(value);
  }

  if (have_steps && fixture_path.empty()) {
    std::fprintf(stderr, "rl_worker: --steps needs --fixture\n");
    return 2;
  }

  RlWorker worker(model_config, optimizer_config, scheduler_config);
  if (worker.model() == nullptr || worker.optimizer() == nullptr) {
    std::fprintf(stderr, "rl_worker: cannot create the model or optimizer\n");
    return 1;
  }

  if (!fixture_path.empty()) {
    std::string error;
    const absl::Status loaded = LoadParameters(records, worker.model());
    if (!loaded.ok()) {
      std::fprintf(stderr, "rl_worker: %s\n",
                   std::string(loaded.message()).c_str());
      return 1;
    }
  }
  if (!checkpoint_path.empty()) {
    int step = 0;
    if (!nanochat::Checkpointer::LoadModel(worker.model(), worker.optimizer(),
                                           &step, checkpoint_path)) {
      std::fprintf(stderr, "rl_worker: cannot load checkpoint %s\n",
                   checkpoint_path.c_str());
      return 1;
    }
    worker.set_step(step);
  }

  int status = 0;
  if (have_steps) {
    if (requested_steps > fixture_steps) {
      std::fprintf(stderr,
                   "rl_worker: --steps %d exceeds the fixture's %d steps\n",
                   requested_steps, fixture_steps);
      return 2;
    }
    status = SmokeRun(&worker, records, batch, seq, num_passes,
                      examples_per_rank, requested_steps, out_path);
  } else {
    std::fprintf(stderr, "rl_worker: ready (step %d)\n", worker.step());
    status = worker.Serve(std::cin, std::cout);
  }

  if (status == 0 && !save_path.empty()) {
    std::string error;
    if (!worker.SaveCheckpoint(save_path, &error)) {
      std::fprintf(stderr, "rl_worker: %s\n", error.c_str());
      return 1;
    }
  }
  return status;
}
}  // namespace nanochat
