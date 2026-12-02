// `nanochat_cli train` -- the training command. The actual loop lives in
// `src/harness/train.cc`.
//
//   tools/nanochat train -- <nanochat_cli> train --train-parquet
//   'data/*.parquet'
//       --tokenizer tokenizer.nctoken ...
//
// Every run must go through `tools/nanochat`;. The dispatcher applies the
// sandbox guard before it calls `RunTrain`.

#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

#include "src/harness/cli.h"
#include "src/harness/command.h"
#include "src/harness/train.h"

namespace nanochat {
namespace {

// The prefix of every diagnostic. It stays `train_main` because a reader and a
// log pattern already match that word (`tools/dump_fixtures.py`).
constexpr char kProgram[] = "train_main";

}  // namespace

int RunTrain(int argc, char** argv) {
  TrainConfig config;
  cli::FlagParser flags(kProgram, "train");
  // A preset rewrites the model, the optimizer, and the schedule, so it runs at
  // its position on the command line: a later flag still overrides it.
  flags.AddValue("--preset", [&config](std::string_view value) {
    if (value != "track3") {
      std::fprintf(stderr, "train_main: unknown preset %.*s\n",
                   static_cast<int>(value.size()), value.data());
      return false;
    }
    TrainConfig preset = TrackThreeBaseline();
    config.model = preset.model;
    config.optimizer = preset.optimizer;
    config.scheduler = preset.scheduler;
    return true;
  });
  // Both parquet lists accumulate, so a glob can be repeated or comma-joined.
  flags.AddValue("--train-parquet", [&config](std::string_view value) {
    cli::AppendCsv(value, &config.train_parquet);
    return true;
  });
  flags.AddValue("--val-parquet", [&config](std::string_view value) {
    cli::AppendCsv(value, &config.val_parquet);
    return true;
  });
  flags.AddString("--tokenizer", &config.tokenizer_path);
  flags.AddString("--text-column", &config.text_column);
  flags.AddInt("--tokenizer-threads", &config.tokenizer_threads);
  flags.AddInt("--buffer-docs", &config.document_buffer);
  flags.AddInt("--batch", &config.batch);
  flags.AddInt("--grad-accum", &config.grad_accum);
  flags.AddInt("--num-iterations", &config.num_iterations);
  flags.AddInt("--log-every", &config.log_every);
  flags.AddInt("--eval-every", &config.eval_every);
  flags.AddInt("--save-every", &config.save_every);
  flags.AddInt("--eval-steps", &config.eval_steps);
  flags.AddU64("--seed", &config.seed);
  flags.AddString("--checkpoint", &config.checkpoint_path);
  flags.AddString("--resume", &config.resume_path);
  flags.AddString("--log", &config.log_path);
  flags.AddString("--device", &config.device_name);
  auto parse_hw_check = [&config](std::string_view value) {
    return ParseHwCheck(value, &config.hw_check);
  };
  flags.AddValue("--hw-check", parse_hw_check, parse_hw_check);
  flags.AddInt("--rank", &config.rank);
  flags.AddInt("--world-size", &config.world_size);
  flags.AddString("--master", &config.master);
  flags.AddInt("--port", &config.port);
  flags.AddFloat("--embedding-lr", &config.optimizer.embedding_lr);
  flags.AddFloat("--unembedding-lr", &config.optimizer.unembedding_lr);
  flags.AddFloat("--matrix-lr", &config.optimizer.matrix_lr);
  flags.AddFloat("--scalar-lr", &config.optimizer.scalar_lr);
  flags.AddFloat("--weight-decay", &config.optimizer.weight_decay);
  auto parse_muon_ns_steps = [&config](std::string_view value) {
    return cli::ParseInt(value, &config.optimizer.muon_ns_steps);
  };
  flags.AddValue("--muon-ns-steps", parse_muon_ns_steps, parse_muon_ns_steps);
  flags.AddFloat("--muon-beta2", &config.optimizer.muon_beta2);
  flags.AddFloat("--adam-eps", &config.optimizer.adam_eps);
  flags.AddFloat("--clip", &config.optimizer.clip);
  flags.AddInt("--warmup-steps", &config.scheduler.warmup_steps);
  flags.AddFloat("--warmdown-ratio", &config.scheduler.warmdown_ratio);
  flags.AddFloat("--final-lr-frac", &config.scheduler.final_lr_frac);
  flags.AddFloat("--weight-decay-base", &config.scheduler.weight_decay_base);
  flags.AddFloat("--muon-momentum-warmup-steps",
                 &config.scheduler.muon_momentum_warmup_steps);
  flags.AddFloat("--muon-momentum-start",
                 &config.scheduler.muon_momentum_start);
  flags.AddFloat("--muon-momentum-peak", &config.scheduler.muon_momentum_peak);
  flags.AddFloat("--muon-momentum-final",
                 &config.scheduler.muon_momentum_final);
  flags.AddModelFlags(&config.model);

  const int parse_status = flags.Parse(argc, argv);
  if (parse_status != -1) return parse_status;

  // An explicit flag takes precedence over the launcher environment.
  if (!flags.Saw("--rank")) {
    config.rank = cli::EnvInt("NANOCHAT_RANK", config.rank);
  }
  if (!flags.Saw("--world-size")) {
    config.world_size = cli::EnvInt("NANOCHAT_WORLD_SIZE", config.world_size);
  }
  if (!flags.Saw("--master")) {
    config.master = cli::EnvString("NANOCHAT_MASTER_ADDR", config.master);
  }
  if (!flags.Saw("--port")) {
    config.port = cli::EnvInt("NANOCHAT_MASTER_PORT", config.port);
  }

  if (config.train_parquet.empty()) {
    std::fprintf(stderr, "train_main: --train-parquet is required\n");
    return 2;
  }
  if (config.tokenizer_path.empty()) {
    std::fprintf(stderr, "train_main: --tokenizer is required\n");
    return 2;
  }
  if (config.num_iterations <= 0 || config.batch <= 0 ||
      config.grad_accum <= 0) {
    std::fprintf(stderr,
                 "train_main: --num-iterations, --batch, and --grad-accum "
                 "must be > 0\n");
    return 2;
  }
  if (config.world_size < 1 || config.rank < 0 ||
      config.rank >= config.world_size) {
    std::fprintf(stderr, "train_main: --rank must be in [0, --world-size)\n");
    return 2;
  }
  if (config.port <= 0 || config.port > 65535) {
    std::fprintf(stderr, "train_main: --port must be in [1, 65535]\n");
    return 2;
  }

  TrainLoop loop(std::move(config));
  const float loss = loop.Run();
  std::printf("train_main: final loss %.6f at step %d\n",
              static_cast<double>(loss), loop.last_step());
  return 0;
}

}  // namespace nanochat
