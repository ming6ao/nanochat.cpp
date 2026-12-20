#ifndef NANOCHAT_SRC_RL_WORKER_H_
#define NANOCHAT_SRC_RL_WORKER_H_

// The persistent reinforcement-learning worker.
//
// One long-lived process holds the `Model` and the `Optimizer` across steps, so
// the optimizer moments and the step counter stay alive and no step crosses the
// C ABI. It speaks a line protocol with the Python bridge (see below) and
// reuses the one shared step `nanochat::RlStep`, so it cannot drift from the
// file-driven `rl_step` binary.
//
// ---------------------------------------------------------------------------
// The pipe protocol
// ---------------------------------------------------------------------------
//
// Every message is one line of ASCII text terminated by `\n`. The first token
// is the message type; the remaining tokens are `key=value` fields separated by
// single spaces. A list value is comma-separated with no spaces. Unknown fields
// are ignored, so the protocol can grow additively. Floats use `%.9g`, which
// round-trips through a Python `float`.
//
// The bridge -> worker messages:
//
//   `rollout prompt_len=<int> num_prompts=<int> prompts=<ids>
//            [num_samples=<int>] max_tokens=<int> [temperature=<float>]
//            [top_k=<int>] [seed=<uint64>] [stop_id=<int>] [bos_id=<int>]
//            [stop_ids=<ids>]`
//  `prompts` is `num_prompts * prompt_len` row-major prompt ids (so every
//     prompt is the same length and the caller pads). The worker generates
//     `num_samples` rows per prompt in one `GenerateMultiPrompt` call, so a
//     rollout does not cross the ABI once per prompt
//  (Part 1phase 5).
//
//   `stream_begin prompt_len=<int> num_prompts=<int> num_samples=<int>
//                 max_tokens=<int> prompts=<ids> [temperature=<float>]
//                 [top_k=<int>] [seed=<uint64>] [stop_id=<int>]
//                 [bos_id=<int>] [stop_ids=<ids>]`
//     Starts a streaming rollout for the Python tool-forcing driver. The worker
//     keeps one KV cache per row and emits one column per `stream_step`.
//
//   `stream_step [forced=<ids>]`
//     Advances one column. `forced[r] >= 0` overrides the sampled candidate for
//     row `r` with a forced id and is written with mask 0; a missing or
//     negative entry samples normally with mask 1. The worker discards the
//     sampled candidate for a forced row, feeds the forced id on the next step,
//     and drops a terminal token without emitting it (the terminal id is not
//     appended, as in `GenerateBatch`).
//
//   `stream_end` -- drops the active streaming session.
//
//   `advantage batch=<int> seq=<int> num_passes=<int>
//              examples_per_rank=<int> tokens=<ids> targets=<ids>
//              advantages=<floats>`
//     Each list holds `batch * seq` entries. `targets` carries `-1` at every
//     ignored position: the one mask channel. The bridge owns the chat
//     template and the loss mask, so it sends
//     the prompt positions as `-1` and the sampled positions as the token id.
//
//   `save path=<path>`   -- write a checkpoint container of the live model,
//                           optimizer moments, and step counter.
//   `ping`               -- liveness probe.
//   `quit`               -- flush and close.
//
// The worker -> bridge messages:
//
//   `rollout ok=1 num_prompts=<> num_samples=<> rows=<int>
//            lengths=<ids> masks=<ids> tokens=<ids>`
//     `rows` is `num_prompts * num_samples`. `lengths[r]` is the effective
//     length of row `r`; `tokens` is the rows concatenated in order, and
//     `masks` is aligned with `tokens` and holds 1 for a sampled id and 0 for a
//  prompt (or prepended) id.
//
//   `stream_begin ok=1 rows=<int>`
//   `stream_step ok=1 active=<int> tokens=<ids> masks=<ids>`
//   `stream_end ok=1`
//   `advantage ok=1 step=<> loss=<> grad_norm=<> valid_targets=<>`
//   `pong ok=1`
//   `save ok=1`
//   `quit ok=1`
//   `<type> ok=0 error=<message>`  -- `message` has its whitespace replaced by
//                                     `_` so the line stays one frame.
//
// A failing request leaves the worker alive and does not advance the step
// counter.

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "nanochat/config.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/sampler.h"
#include "src/graph/generate.h"

namespace nanochat {

// The result of one `advantage` message.
struct RlWorkerResult {
  float loss = 0.0f;
  float grad_norm = 0.0f;
  int valid_targets = 0;
  int step = 0;
};

class RlWorker {
 public:
  RlWorker(const Config& model_config, const OptimizerConfig& optimizer_config,
           const SchedulerConfig& scheduler_config);
  ~RlWorker();
  RlWorker(const RlWorker&) = delete;
  RlWorker& operator=(const RlWorker&) = delete;

  Model* model() { return model_.get(); }
  Optimizer* optimizer() { return optimizer_.get(); }

  // The next 1-based optimizer step. Restored from a checkpoint or reset by
  // the fixture smoke run.
  int step() const { return step_; }
  void set_step(int step) { step_ = step; }

  // Runs one RL step over a full token/target/advantage batch through the
  // shared `RlStep`, advances the step counter, and reports the loss, the
  // gradient norm, and the valid-target count. `tokens`, `targets`, and
  // `advantages` each hold `batch * seq` entries.
  RlWorkerResult Step(const int* tokens, const int* targets,
                      const float* advantages, int batch, int seq,
                      int num_passes, int examples_per_rank);

  // Generates `params.num_samples` rows for each of the `num_prompts` prompts.
  // `prompts` holds `num_prompts * prompt_len` row-major ids. `out` is resized
  // to `num_prompts * params.num_samples` rows in prompt-major order.
  void Generate(const std::vector<int>& prompts, int num_prompts,
                int prompt_len, const GenerateParams& params,
                std::vector<GeneratedSequence>* out);

  // --- Streaming rollout for the Python tool-forcing driver --------------
  // The bridge decodes the emitted column, evaluates the calculator, and sends
  // the next forced id per row. The worker keeps one KV cache per row and
  // advances one column per `StreamStep`, so a forced token is fed through the
  // cache exactly like a sampled token (the P1 protocol of post-training.md).
  absl::Status StreamBegin(const std::vector<int>& prompts, int num_prompts,
                           int prompt_len, int num_samples, int max_tokens,
                           float temperature, int top_k, std::uint64_t seed,
                           int stop_id, int bos_id,
                           const std::vector<int>& stop_ids);
  absl::Status StreamStep(const std::vector<int>& forced,
                          std::vector<int>* tokens, std::vector<int>* masks,
                          int* active);
  void StreamEnd();

  // Writes the live model, the optimizer moments, and the step counter as a
  // checkpoint container. The status names the reason a write was refused.
  [[nodiscard]] absl::Status SaveCheckpoint(const std::string& path);

  // Serves the pipe protocol on `in`/`out` until end of input or a `quit`.
  // Returns 0 on a clean shutdown and a nonzero process code on an I/O error.
  int Serve(std::istream& in, std::ostream& out);

 private:
  struct StreamRow {
    int next = 0;
    int emitted = 0;
    bool active = false;
    int stop = -1;
  };

  struct StreamState {
    bool active = false;
    int num_prompts = 0;
    int num_samples = 0;
    int max_tokens = 0;
    float temperature = 1.0f;
    int top_k = 0;
    std::uint64_t seed = 42;
    int step = 0;
    std::vector<StreamRow> rows;
    // Slot `s` of `cache` holds the row `active_rows[s]`, so the active rows
    // stay compact at slots `0 .. active_rows.size()-1`.
    std::unique_ptr<BatchedKvCache> cache;
    std::vector<int> active_rows;
    // Scratch reused across token columns: the input ids, the per-row
    // quantiles, and the sampled candidates.
    std::vector<int> input_tokens;
    std::vector<float> quantiles;
    std::vector<int> candidates;
  };

  // The model configuration the worker was built with; kept so the model can
  // be recreated and so a checkpoint can be described by its architecture.
  Config config_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<Optimizer> optimizer_;
  int step_ = 0;
  StreamState stream_;
};

}  // namespace nanochat

#endif  // NANOCHAT_SRC_RL_WORKER_H_
