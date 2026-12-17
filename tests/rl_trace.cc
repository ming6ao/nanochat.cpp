// tests/rl_trace.cc -- the compact RL numeric trace.

#include "tests/rl_trace.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/harness/rl.h"

namespace nanochat {
namespace rltrace {
namespace {

using numerics::BytesRecord;
using numerics::Fp32Record;
using numerics::Int32Record;
using numerics::Int32VectorRecord;
using numerics::Int64Record;
using numerics::Record;

template <typename T>
std::vector<float> ReadFloats(const T* src, std::int64_t count) {
  std::vector<T> host(static_cast<std::size_t>(count));
  if (count > 0) {
    kernels::Memcpy(host.data(), src,
                    static_cast<std::size_t>(count) * sizeof(T),
                    CopyDir::kDeviceToHost);
  }
  std::vector<float> out(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] =
        static_cast<float>(host[static_cast<std::size_t>(i)]);
  }
  return out;
}

double L2Norm(const ComputeType* data, std::int64_t count) {
  const std::vector<float> host = ReadFloats(data, count);
  double sum = 0.0;
  for (float value : host) sum += static_cast<double>(value) * value;
  return std::sqrt(sum);
}

OptimizerConfig TraceOptimizerConfig() {
  OptimizerConfig opt;
  opt.unembedding_lr = 0.004f;
  opt.embedding_lr = 0.2f;
  opt.matrix_lr = 0.02f;
  opt.scalar_lr = 0.5f;
  opt.weight_decay = 0.0f;
  opt.muon_ns_steps = 5;
  opt.muon_beta2 = 0.9f;
  opt.clip = 0.0f;
  opt.adam_eps = 1e-4f;
  return opt;
}

SchedulerConfig TraceSchedulerConfig() {
  SchedulerConfig sched;
  sched.num_iterations = kSteps;
  sched.warmup_steps = 0;
  sched.warmdown_ratio = 0.0f;
  sched.final_lr_frac = 1.0f;
  sched.weight_decay_base = 0.0f;
  sched.muon_momentum_warmup_steps = 0.0f;
  sched.muon_momentum_start = 0.9f;
  sched.muon_momentum_peak = 0.9f;
  sched.muon_momentum_final = 0.9f;
  return sched;
}

// A deterministic prompt stream, one independent source per prompt so the
// prompts do not share an arithmetic prefix.
std::vector<int> PromptTokens(std::uint64_t seed, int prompt, int length,
                              int vocab) {
  std::uint64_t state =
      seed ^ (0x9e3779b97f4a7c15ULL * static_cast<std::uint64_t>(prompt + 1));
  std::vector<int> tokens(static_cast<std::size_t>(length));
  for (int i = 0; i < length; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    tokens[static_cast<std::size_t>(i)] =
        static_cast<int>((state >> 33) % static_cast<std::uint64_t>(vocab));
  }
  return tokens;
}

void ApplyShiftedRule(const std::vector<int>& tokens, int prompt_len,
                      const std::vector<float>& advantages, int batch, int seq,
                      std::vector<int>* targets, std::vector<float>* weights,
                      int* valid) {
  targets->assign(static_cast<std::size_t>(batch) * seq, -1);
  weights->assign(static_cast<std::size_t>(batch) * seq, 0.0f);
  int count = 0;
  for (int row = 0; row < batch; ++row) {
    for (int p = 0; p < seq; ++p) {
      const int index = row * seq + p;
      if (p + 1 < seq && p + 1 >= prompt_len) {
        (*targets)[static_cast<std::size_t>(index)] =
            tokens[static_cast<std::size_t>(row * seq + p + 1)];
        (*weights)[static_cast<std::size_t>(index)] =
            advantages[static_cast<std::size_t>(row)];
        ++count;
      }
    }
  }
  *valid = count;
}

}  // namespace

Config TraceConfig() {
  Config config;
  config.num_layers = 2;
  config.num_heads = 1;
  config.num_kv_heads = 1;
  config.hidden_dim = 128;
  config.seq_len = 32;
  config.vocab_size = 487;
  config.padded_vocab_size = 512;
  config.rope_base = 100000.0f;
  config.window_pattern = "L";
  config.value_embedding = true;
  return config;
}

std::vector<Record> RunRlTrace(const Config& config, Stats* stats) {
  const OptimizerConfig opt = TraceOptimizerConfig();
  const SchedulerConfig sched = TraceSchedulerConfig();
  const Scheduler scheduler(sched);
  const int batch = kNumPrompts;
  const int seq = kRowLen;
  const int vocab = config.vocab_size;
  const int vocab_padded = config.padded_vocab_size;

  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(config);
  if (!created.ok()) {
    throw std::runtime_error("cannot create the RL-trace model: " +
                             std::string(created.status().message()));
  }
  std::unique_ptr<Model> model = std::move(*created);
  model->InitWeights(kTraceSeed);
  std::unique_ptr<Optimizer> optimizer =
      CreateOptimizer(model.get(), opt, scheduler);
  if (optimizer == nullptr) {
    throw std::runtime_error("cannot create the RL-trace optimizer");
  }

  std::vector<Record> records;
  records.push_back(Int32Record("config/layers", config.num_layers));
  records.push_back(Int32Record("config/heads", config.num_heads));
  records.push_back(Int32Record("config/kv_heads", config.num_kv_heads));
  records.push_back(Int32Record("config/hidden", config.hidden_dim));
  records.push_back(Int32Record("config/seq", config.seq_len));
  records.push_back(Int32Record("config/vocab", vocab));
  records.push_back(Int32Record("config/padded_vocab", vocab_padded));
  records.push_back(
      Int64Record("config/seed", static_cast<std::int64_t>(kTraceSeed)));
  records.push_back(Int32Record("rl/num_prompts", kNumPrompts));
  records.push_back(Int32Record("rl/prompt_len", kPromptLen));
  records.push_back(Int32Record("rl/max_tokens", kMaxTokens));
  records.push_back(Int32Record("rl/steps", kSteps));
  records.push_back(Int32Record("rl/num_passes", kNumPasses));
  records.push_back(Int32Record("rl/examples_per_rank", kExamplesPerRank));

  std::vector<std::vector<int>> prompts(static_cast<std::size_t>(kNumPrompts));
  std::vector<int> flat_prompts;
  flat_prompts.reserve(static_cast<std::size_t>(kNumPrompts) * kPromptLen);
  for (int p = 0; p < kNumPrompts; ++p) {
    prompts[static_cast<std::size_t>(p)] =
        PromptTokens(kTraceSeed, p, kPromptLen, vocab);
    records.push_back(Int32VectorRecord(
        "rl/prompt/" + std::to_string(p),
        prompts[static_cast<std::size_t>(p)].data(), kPromptLen));
    flat_prompts.insert(flat_prompts.end(),
                        prompts[static_cast<std::size_t>(p)].begin(),
                        prompts[static_cast<std::size_t>(p)].end());
  }

  Stats local;
  Stats* out = stats != nullptr ? stats : &local;

  // --- SFT arithmetic phase ----------------------------------------------
  // A fresh model at the same seed runs one masked weighted SFT step. The
  // supervised span is the second half of each row; the first half targets
  // stay -1 and carry weight 0. Targets use the same next-token shift as RL.
  {
    absl::StatusOr<std::unique_ptr<Model>> sft_created = Model::Create(config);
    if (!sft_created.ok()) {
      throw std::runtime_error("cannot create the SFT-trace model: " +
                               std::string(sft_created.status().message()));
    }
    std::unique_ptr<Model> sft_model = std::move(*sft_created);
    sft_model->InitWeights(kTraceSeed);
    std::unique_ptr<Optimizer> sft_optimizer =
        CreateOptimizer(sft_model.get(), opt, scheduler);
    if (sft_optimizer == nullptr) {
      throw std::runtime_error("cannot create the SFT-trace optimizer");
    }
    std::vector<int> sft_tokens(static_cast<std::size_t>(batch) * seq);
    for (int i = 0; i < batch * seq; ++i) {
      sft_tokens[static_cast<std::size_t>(i)] = (i * 7 + 3) % vocab;
    }
    std::vector<int> sft_targets(static_cast<std::size_t>(batch) * seq, -1);
    std::vector<float> sft_weights(static_cast<std::size_t>(batch) * seq, 0.0f);
    int sft_valid = 0;
    for (int row = 0; row < batch; ++row) {
      for (int p = 0; p < seq - 1; ++p) {
        // The supervised token span is positions [seq/2, seq): target token
        // sits at p + 1, so valid targets are at p in [seq/2 - 1, seq - 2].
        if (p + 1 >= seq / 2) {
          const int index = row * seq + p;
          sft_targets[static_cast<std::size_t>(index)] =
              sft_tokens[static_cast<std::size_t>(row * seq + p + 1)];
          sft_weights[static_cast<std::size_t>(index)] = 1.0f;
          ++sft_valid;
        }
      }
    }
    records.push_back(
        Int32VectorRecord("sft/tokens", sft_tokens.data(),
                          static_cast<std::int64_t>(sft_tokens.size())));
    records.push_back(
        Int32VectorRecord("sft/targets", sft_targets.data(),
                          static_cast<std::int64_t>(sft_targets.size())));
    records.push_back(numerics::Fp32VectorRecord(
        "sft/weights", sft_weights.data(),
        static_cast<std::int64_t>(sft_weights.size())));
    records.push_back(Int32Record("sft/valid_targets", sft_valid));
    sft_model->ZeroGrad();
    const float sft_loss = sft_model->ForwardLoss(
        sft_tokens.data(), sft_targets.data(), batch, seq);
    sft_model->BackwardWeighted(sft_weights.data(), 1.0f);
    sft_optimizer->Step(1);
    records.push_back(Fp32Record("sft/loss", sft_loss));
    records.push_back(Fp32Record("sft/grad_norm", sft_optimizer->GradNorm()));
    for (const ParamView& view : sft_model->params()) {
      const double norm = L2Norm(view.value, view.count);
      records.push_back(Fp32Record(std::string("sft/param_l2/") + view.name,
                                   static_cast<float>(norm)));
    }
  }

  for (int step = 1; step <= kSteps; ++step) {
    GenerateParams params;
    params.num_samples = 1;
    params.max_tokens = kMaxTokens;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.seed = kTraceSeed + static_cast<std::uint64_t>(step - 1);
    params.stop_id = -1;
    params.bos_id = -1;
    params.stop_ids = nullptr;
    std::vector<GeneratedSequence> rows;
    GenerateMultiPrompt(model.get(), flat_prompts.data(), kNumPrompts,
                        kPromptLen, params, nullptr, &rows);
    if (static_cast<int>(rows.size()) != kNumPrompts) {
      throw std::runtime_error("the RL trace rollout returned the wrong rows");
    }

    std::vector<std::vector<int>> row_tokens;
    std::vector<int> flat_tokens;
    std::vector<float> rewards(static_cast<std::size_t>(kNumPrompts), 0.0f);
    const double weight_sum = 0.5 * static_cast<double>(kMaxTokens) *
                              static_cast<double>(kMaxTokens + 1);
    for (int r = 0; r < kNumPrompts; ++r) {
      const GeneratedSequence& row = rows[static_cast<std::size_t>(r)];
      if (static_cast<int>(row.tokens.size()) != seq) {
        throw std::runtime_error("the RL trace rollout returned a short row");
      }
      row_tokens.push_back(row.tokens);
      flat_tokens.insert(flat_tokens.end(), row.tokens.begin(),
                         row.tokens.end());
      records.push_back(Int32VectorRecord(
          "rl/step/" + std::to_string(step) + "/ids/" + std::to_string(r),
          row.tokens.data() + kPromptLen, kMaxTokens));
      double weighted = 0.0;
      for (int i = 0; i < kMaxTokens; ++i) {
        weighted += static_cast<double>(i + 1) *
                    static_cast<double>(
                        row.tokens[static_cast<std::size_t>(kPromptLen + i)]);
      }
      rewards[static_cast<std::size_t>(r)] = static_cast<float>(
          weighted / (weight_sum * static_cast<double>(vocab - 1)));
    }
    double reward_sum = 0.0;
    for (float reward : rewards) reward_sum += reward;
    const double mean_reward = reward_sum / kNumPrompts;
    std::vector<float> advantages(static_cast<std::size_t>(kNumPrompts), 0.0f);
    for (int r = 0; r < kNumPrompts; ++r) {
      advantages[static_cast<std::size_t>(r)] = static_cast<float>(
          static_cast<double>(rewards[static_cast<std::size_t>(r)]) -
          mean_reward);
    }
    records.push_back(numerics::Fp32VectorRecord(
        "rl/step/" + std::to_string(step) + "/advantages", advantages.data(),
        kNumPrompts));

    std::vector<int> targets;
    std::vector<float> weights;
    int valid = 0;
    ApplyShiftedRule(flat_tokens, kPromptLen, advantages, batch, seq, &targets,
                     &weights, &valid);
    records.push_back(Int32VectorRecord(
        "rl/step/" + std::to_string(step) + "/tokens", flat_tokens.data(),
        static_cast<std::int64_t>(flat_tokens.size())));
    records.push_back(Int32VectorRecord(
        "rl/step/" + std::to_string(step) + "/targets", targets.data(),
        static_cast<std::int64_t>(targets.size())));
    records.push_back(numerics::Fp32VectorRecord(
        "rl/step/" + std::to_string(step) + "/weights", weights.data(),
        static_cast<std::int64_t>(weights.size())));
    records.push_back(Int32Record(
        "rl/step/" + std::to_string(step) + "/valid_targets", valid));
    records.push_back(Int64Record(
        "rl/step/" + std::to_string(step) + "/divisor",
        static_cast<std::int64_t>(valid) * kNumPasses * kExamplesPerRank));
    if (valid != kValidTargets) {
      throw std::runtime_error(
          "the RL trace built the wrong valid-target count");
    }

    const float loss =
        RlStep(model.get(), optimizer.get(), flat_tokens.data(), targets.data(),
               weights.data(), batch, seq, kNumPasses, kExamplesPerRank, step);
    const float grad_norm = optimizer->GradNorm();
    out->loss = loss;
    out->grad_norm = grad_norm;
    records.push_back(
        Fp32Record("rl/step/" + std::to_string(step) + "/loss", loss));
    records.push_back(Fp32Record(
        "rl/step/" + std::to_string(step) + "/grad_norm", grad_norm));
    for (const ParamView& view : model->params()) {
      const double norm = L2Norm(view.value, view.count);
      records.push_back(Fp32Record(
          "rl/step/" + std::to_string(step) + "/param_l2/" + view.name,
          static_cast<float>(norm)));
    }
    (void)vocab_padded;
  }
  out->records = static_cast<int>(records.size());
  return records;
}

}  // namespace rltrace
}  // namespace nanochat
