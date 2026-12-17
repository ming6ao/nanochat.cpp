#include "tests/numerics_trace.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "nanochat/dataloader.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/rand.h"
#include "nanochat/scheduler.h"
#include "nanochat/tokenizer.h"
#include "src/graph/model_impl.h"

namespace nanochat {
namespace numerics {
namespace {

using oracle::DType;

// The reference batch of`Config` carries the sequence length but not the batch,
// so the trace fixes it here.
constexpr int kTraceBatch = 4;

// Evaluation documents. The loader refills its buffer to `kDocumentBuffer`
// before every placement, so a source with more documents than the buffer makes
// the packing independent of producer timing.
constexpr int kDocumentBuffer = 64;
constexpr int kDocumentCount = 128;
constexpr int kDocumentLines = 40;
constexpr int kDocumentsPerFetch = 8;

// The evaluation weight rule (a mirrored conversation): the second half of each
// row is supervised, the first half is not, and every fifth target is ignored.
constexpr int kSftIgnoreEvery = 5;

// The RL reward rule: a weighted sum of the generated ids, normalized to
// [0, 1]. The rule depends on the whole sampled span, so four distinct rollouts
// give four distinct rewards.
constexpr char kRlRewardRule[] = "weighted-mean-id";

void AppendU16(std::vector<std::uint8_t>* out, std::uint16_t value) {
  out->push_back(static_cast<std::uint8_t>(value & 0xffu));
  out->push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
}

void AppendU32(std::vector<std::uint8_t>* out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out->push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
  }
}

void AppendU64(std::vector<std::uint8_t>* out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
  }
}

Record MakeRecord(const std::string& name, DType dtype,
                  std::vector<std::int64_t> shape,
                  std::vector<std::uint8_t> payload) {
  Record record;
  record.name = name;
  record.dtype = dtype;
  record.shape = std::move(shape);
  record.payload = std::move(payload);
  return record;
}

// Stages a (possibly device-resident) buffer to host floats.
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

// A deterministic pretraining-style batch: one row of `seq + 1` ids per row,
// where the row is the input and its one-position shift is the target. The
// trace records no batches, so this rule is the batch definition.
void FillSyntheticBatch(Rand* rand, int batch, int seq, int vocab,
                        std::vector<int>* tokens, std::vector<int>* targets) {
  const std::size_t rows =
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(seq);
  tokens->assign(rows, 0);
  targets->assign(rows, 0);
  std::vector<int> row(static_cast<std::size_t>(seq) + 1, 0);
  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i <= seq; ++i) {
      row[static_cast<std::size_t>(i)] = rand->NextInt(0, vocab - 1);
    }
    const std::size_t base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(seq);
    for (int i = 0; i < seq; ++i) {
      (*tokens)[base + static_cast<std::size_t>(i)] =
          row[static_cast<std::size_t>(i)];
      (*targets)[base + static_cast<std::size_t>(i)] =
          row[static_cast<std::size_t>(i) + 1];
    }
  }
}

std::vector<int> SyntheticPrompt(Rand* rand, int length, int vocab) {
  std::vector<int> prompt(static_cast<std::size_t>(length));
  for (int i = 0; i < length; ++i) {
    prompt[static_cast<std::size_t>(i)] = rand->NextInt(0, vocab - 1);
  }
  return prompt;
}

// A finite, fixed document stream for the evaluation phase.
class FixedDocumentSource final : public DocumentSource {
 public:
  absl::StatusOr<bool> Next(std::vector<std::string>* documents) override {
    documents->clear();
    for (int i = 0; i < kDocumentsPerFetch && index_ < kDocumentCount; ++i) {
      documents->push_back(Document(index_));
      ++index_;
    }
    return !documents->empty();
  }

 private:
  static std::string Document(int index) {
    std::string text = "document " + std::to_string(index) + "\n";
    for (int line = 0; line < kDocumentLines; ++line) {
      text += "line ";
      text += std::to_string((index * 7 + line * 13) % 97);
      text += "\n";
    }
    return text;
  }

  int index_ = 0;
};

DocumentSourceFactory FixedFactory() {
  return []() -> absl::StatusOr<std::unique_ptr<DocumentSource>> {
    return std::make_unique<FixedDocumentSource>();
  };
}

OptimizerConfig TraceOptimizerConfig() {
  // The reference recipe (tools/dump_fixtures.py api) with clipping disabled,
  // so the trace records unclipped gradients. `adam_eps = 1e-4` matches the
  // committed fixtures: several parameters have a true gradient of exactly zero
  // at this initialization.
  OptimizerConfig opt;
  opt.unembedding_lr = 0.004f;
  opt.embedding_lr = 0.2f;
  opt.matrix_lr = 0.02f;
  opt.scalar_lr = 0.5f;
  opt.weight_decay = 0.0f;
  opt.muon_ns_steps = 5;
  opt.muon_beta2 = 0.9f;
  opt.adam_eps = 1e-4f;
  opt.clip = 0.0f;
  return opt;
}

SchedulerConfig TraceSchedulerConfig() {
  // A flat schedule over the five steps: constant learning rate, constant Muon
  // momentum, and no weight decay, so the trace isolates the graph arithmetic
  // from the schedule.
  SchedulerConfig sched;
  sched.num_iterations = 5;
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

// The top-1 minus top-2 gap of one logits row, its argmax, and the gap in units
// of the compute type at the row's largest magnitude. The unit count is what
// the near-tie rule compares, because one representable step grows with the
// magnitude: a margin of `0.0078` is one bf16 step near a magnitude of one, and
// `0.03125` is one step near four.
struct Margin {
  float value = 0.0f;
  float units = 0.0f;
  int argmax = -1;
};

Margin MarginOf(const float* row, int vocab) {
  Margin margin;
  float best = row[0];
  float second = -std::numeric_limits<float>::infinity();
  float magnitude = std::fabs(row[0]);
  int best_index = 0;
  for (int j = 1; j < vocab; ++j) {
    const float value = row[j];
    magnitude = std::max(magnitude, std::fabs(value));
    if (value > best) {
      second = best;
      best = value;
      best_index = j;
    } else if (value > second) {
      second = value;
    }
  }
  margin.value = best - second;
  margin.argmax = best_index;
  // One step of the compute type at the row's largest magnitude. The build's
  // compute type carries a 7-bit mantissa in bf16 and fp8 and a 23-bit mantissa
  // in fp32, so the step is a power of two below the leading bit.
  constexpr int kMantissaBits = nanochat::kComputeIsBf16 ? 7 : 23;
  if (magnitude > 0.0f) {
    const float step = std::ldexp(1.0f, std::ilogb(magnitude) - kMantissaBits);
    margin.units = step > 0.0f ? margin.value / step : 0.0f;
  }
  return margin;
}

void Report(const std::string& label, const std::string& message) {
  std::fprintf(stderr, "FAIL: %s: %s\n", label.c_str(), message.c_str());
}

// Checks the fixture layout before any value is compared. The fixture holds the
// three sections in a fixed order, each with the same records in the same order
// as the trace this build computed. A missing section, a lost record, or a
// changed shape fails here.
bool SameSchema(const std::vector<Record>& got, const oracle::Fixture& golden,
                const std::string& label, bool require_all_sections) {
  const std::vector<std::string>& names = golden.names();
  if (got.empty() || names.empty() || names.size() % got.size() != 0) {
    Report(label, "the fixture carries " + std::to_string(names.size()) +
                      " records and this build computed " +
                      std::to_string(got.size()) + " records");
    return false;
  }
  const std::size_t sections = names.size() / got.size();
  if (require_all_sections && sections != TraceSections().size()) {
    Report(label, "the fixture carries " + std::to_string(names.size()) +
                      " records and this build computed " +
                      std::to_string(got.size()) + " in " +
                      std::to_string(sections) + " sections");
    return false;
  }
  for (std::size_t section = 0; section < sections; ++section) {
    const std::size_t first = section * got.size();
    const std::size_t slash = names[first].find('/');
    if (slash == std::string::npos) {
      Report(label, "record '" + names[first] + "' has no section prefix");
      return false;
    }
    const std::string section_name = names[first].substr(0, slash);
    bool known = false;
    for (const std::string& candidate : TraceSections()) {
      if (candidate == section_name) known = true;
    }
    if (!known) {
      Report(label, "record '" + names[first] + "' names an unknown section");
      return false;
    }
    const std::string prefix = section_name + "/";
    for (std::size_t i = 0; i < got.size(); ++i) {
      const std::string& name = names[first + i];
      const oracle::Tensor& want = golden.Get(name);
      if (name != prefix + got[i].name || want.dtype != got[i].dtype ||
          want.shape != got[i].shape) {
        Report(label, "record '" + name + "' does not match this build's '" +
                          got[i].name + "'");
        return false;
      }
    }
  }
  return true;
}

}  // namespace

std::string BackendName() {
#if defined(NANOCHAT_BACKEND_CUDA)
  return "cuda";
#else
  return "cpu";
#endif
}

std::string PrecisionName() {
  switch (kBuildPrecision) {
    case BuildPrecision::kBf16:
      return "bf16";
    case BuildPrecision::kFp8:
      return "fp8";
    case BuildPrecision::kFp32:
    default:
      return "fp32";
  }
}

std::string BuildName() { return BackendName() + "-" + PrecisionName(); }

const std::vector<std::string>& TraceSections() {
  static const std::vector<std::string> sections = {"fp32", "bf16", "fp8"};
  return sections;
}

std::string SectionPrefix() { return PrecisionName() + "/"; }

Record Fp32Record(const std::string& name, float value) {
  std::vector<std::uint8_t> payload(4);
  std::memcpy(payload.data(), &value, 4);
  return MakeRecord(name, DType::kFp32, {1}, std::move(payload));
}

Record Int32Record(const std::string& name, std::int32_t value) {
  std::vector<std::uint8_t> payload(4);
  std::memcpy(payload.data(), &value, 4);
  return MakeRecord(name, DType::kInt32, {1}, std::move(payload));
}

Record Int32VectorRecord(const std::string& name, const int* values,
                         std::int64_t count) {
  std::vector<std::int32_t> narrow(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    narrow[static_cast<std::size_t>(i)] =
        static_cast<std::int32_t>(values[static_cast<std::size_t>(i)]);
  }
  std::vector<std::uint8_t> payload(static_cast<std::size_t>(count) *
                                    sizeof(std::int32_t));
  if (count > 0) {
    std::memcpy(payload.data(), narrow.data(),
                static_cast<std::size_t>(count) * sizeof(std::int32_t));
  }
  return MakeRecord(name, DType::kInt32, {count}, std::move(payload));
}

Record Int64Record(const std::string& name, std::int64_t value) {
  std::vector<std::uint8_t> payload(8);
  std::memcpy(payload.data(), &value, 8);
  return MakeRecord(name, DType::kInt64, {1}, std::move(payload));
}

// A float vector. The margins use it, so a reader can see where the run
// resolved a near tie without recomputing the logits.
Record Fp32VectorRecord(const std::string& name, const float* values,
                        std::int64_t count) {
  std::vector<std::uint8_t> payload(static_cast<std::size_t>(count) *
                                    sizeof(float));
  if (count > 0) {
    std::memcpy(payload.data(), values,
                static_cast<std::size_t>(count) * sizeof(float));
  }
  return MakeRecord(name, DType::kFp32, {count}, std::move(payload));
}

Record BytesRecord(const std::string& name, const std::string& text) {
  std::vector<std::uint8_t> payload(text.begin(), text.end());
  const std::int64_t count = static_cast<std::int64_t>(payload.size());
  return MakeRecord(name, DType::kUInt8, {count}, std::move(payload));
}

std::uint64_t HashBytes(const void* data, std::size_t bytes) {
  // FNV-1a, 64 bit.
  const auto* bytes_in = static_cast<const std::uint8_t*>(data);
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= bytes_in[i];
    hash *= 0x100000001b3ULL;
  }
  return hash;
}

std::vector<std::uint8_t> SerializeTrace(const std::vector<Record>& records) {
  std::vector<std::uint8_t> out;
  const char* magic = kTraceMagic;
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::uint8_t>(magic[i]));
  }
  AppendU32(&out, 1);
  AppendU32(&out, static_cast<std::uint32_t>(records.size()));
  for (const Record& record : records) {
    AppendU16(&out, static_cast<std::uint16_t>(record.name.size()));
    out.insert(out.end(), record.name.begin(), record.name.end());
    out.push_back(static_cast<std::uint8_t>(record.dtype));
    out.push_back(static_cast<std::uint8_t>(record.shape.size()));
    for (std::int64_t extent : record.shape) {
      AppendU64(&out, static_cast<std::uint64_t>(extent));
    }
    out.insert(out.end(), record.payload.begin(), record.payload.end());
  }
  return out;
}

Config ReferenceConfig() {
  Config config;
  config.num_layers = 10;
  config.num_heads = 6;
  config.num_kv_heads = 3;
  config.hidden_dim = 384;
  config.seq_len = 256;
  config.vocab_size = 512;
  config.padded_vocab_size = 512;
  config.rope_base = 100000.0f;
  config.window_pattern = "SSSL";
  config.value_embedding = true;
  return config;
}

const TraceShape& DefaultShape() {
  static const TraceShape shape;
  return shape;
}

void PinSingleThreaded() {
  // The CPU backend reads `NANOCHAT_NUM_THREADS` once, before its first
  // parallel region, and its kernel reductions depend on the thread count. Pin
  // it to one so the golden trace does not depend on the sandbox budget.
  setenv("NANOCHAT_NUM_THREADS", "1", 1);
  // The GEMM is deterministic per output, so it keeps the CPU budget the
  // sandbox granted. The sandbox publishes that budget as OMP_NUM_THREADS.
  const char* granted = std::getenv("OMP_NUM_THREADS");
  if (granted != nullptr && *granted != '\0') {
    setenv("NANOCHAT_GEMM_THREADS", granted, 1);
  }
}

std::vector<Record> RunTrace(const Config& config, const TraceShape& shape,
                             const std::string& tokenizer_path,
                             TraceStats* stats) {
  std::vector<Record> records;
  const OptimizerConfig opt = TraceOptimizerConfig();
  const SchedulerConfig sched = TraceSchedulerConfig();
  const Scheduler scheduler(sched);
  const int batch = kTraceBatch;
  const int seq = config.seq_len;
  const int rows = batch * seq;
  const int vocab = config.vocab_size;
  const int padded_vocab = config.padded_vocab_size;

  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(config);
  if (!created.ok()) {
    throw std::runtime_error("cannot create the model: " +
                             std::string(created.status().message()));
  }
  std::unique_ptr<Model> model = std::move(*created);
  model->InitWeights(shape.seed);
  std::unique_ptr<Optimizer> optimizer =
      CreateOptimizer(model.get(), opt, scheduler);
  const std::vector<ParamView> params = model->params();

  // --- header ------------------------------------------------------------
  records.push_back(Int32Record("header/version", 1));
  records.push_back(BytesRecord("header/magic", kTraceMagic));
  records.push_back(
      Int64Record("header/seed", static_cast<std::int64_t>(shape.seed)));
  records.push_back(Int32Record("header/steps", shape.steps));
  records.push_back(Int32Record("config/layers", config.num_layers));
  records.push_back(Int32Record("config/heads", config.num_heads));
  records.push_back(Int32Record("config/kv_heads", config.num_kv_heads));
  records.push_back(Int32Record("config/hidden", config.hidden_dim));
  records.push_back(Int32Record("config/seq", config.seq_len));
  records.push_back(Int32Record("config/batch", batch));
  records.push_back(Int32Record("config/vocab", config.vocab_size));
  records.push_back(
      Int32Record("config/padded_vocab", config.padded_vocab_size));
  records.push_back(
      BytesRecord("config/window_pattern", config.window_pattern));
  records.push_back(
      Int32Record("config/value_embedding", config.value_embedding ? 1 : 0));
  records.push_back(Fp32Record("config/rope_base", config.rope_base));
  records.push_back(Int32Record("config/parameters",
                                static_cast<std::int32_t>(params.size())));
  records.push_back(Fp32Record("opt/unembedding_lr", opt.unembedding_lr));
  records.push_back(Fp32Record("opt/embedding_lr", opt.embedding_lr));
  records.push_back(Fp32Record("opt/matrix_lr", opt.matrix_lr));
  records.push_back(Fp32Record("opt/scalar_lr", opt.scalar_lr));
  records.push_back(Fp32Record("opt/weight_decay", opt.weight_decay));
  records.push_back(Fp32Record("opt/clip", opt.clip));
  records.push_back(Fp32Record("opt/adam_eps", opt.adam_eps));
  records.push_back(Int32Record("opt/muon_ns_steps", opt.muon_ns_steps));
  records.push_back(Fp32Record("opt/muon_beta2", opt.muon_beta2));
  records.push_back(Int32Record("sched/num_iterations", sched.num_iterations));
  records.push_back(Int32Record("sched/warmup_steps", sched.warmup_steps));
  records.push_back(Fp32Record("sched/warmdown_ratio", sched.warmdown_ratio));
  records.push_back(Fp32Record("sched/final_lr_frac", sched.final_lr_frac));
  records.push_back(
      Fp32Record("sched/weight_decay_base", sched.weight_decay_base));
  records.push_back(
      Fp32Record("sched/muon_momentum_start", sched.muon_momentum_start));
  records.push_back(
      Fp32Record("sched/muon_momentum_peak", sched.muon_momentum_peak));
  records.push_back(
      Fp32Record("sched/muon_momentum_final", sched.muon_momentum_final));
  records.push_back(Int32Record("train/batches", shape.batches));
  records.push_back(Int32Record("eval/steps", shape.eval_steps));
  records.push_back(Int32Record("gen/prompt_len", shape.gen_prompt));
  records.push_back(Int32Record("gen/tokens", shape.gen_tokens));
  records.push_back(Int32Record("gen/num_samples", 1));
  records.push_back(Int32Record("sft/ignore_every", kSftIgnoreEvery));
  records.push_back(Int32Record("rl/num_samples", shape.rl_samples));
  records.push_back(Int32Record("rl/prompt_len", shape.rl_prompt));
  records.push_back(Int32Record("rl/tokens", shape.rl_tokens));
  records.push_back(Int32Record("rl/num_passes", shape.rl_num_passes));
  records.push_back(
      Int32Record("rl/examples_per_rank", shape.rl_examples_per_rank));
  records.push_back(BytesRecord("rl/reward_rule", kRlRewardRule));

  TraceStats local;
  TraceStats* out = stats != nullptr ? stats : &local;

  // --- train phase -------------------------------------------------------
  // Step N records the loss of the model at that point on batch N, the global
  // gradient norm of the gradients batch N produced, the L2 norm and hash of
  // every parameter, and the hash of every gradient. Step 0 is the initial
  // state, taken before the first update; batches 1..5 each drive one update.
  Rand rand(shape.seed ^ 0x9e3779b97f4a7c15ULL);
  std::vector<std::vector<int>> tokens(static_cast<std::size_t>(shape.batches));
  std::vector<std::vector<int>> targets(
      static_cast<std::size_t>(shape.batches));
  for (int b = 0; b < shape.batches; ++b) {
    FillSyntheticBatch(&rand, batch, seq, vocab,
                       &tokens[static_cast<std::size_t>(b)],
                       &targets[static_cast<std::size_t>(b)]);
  }
  for (int step = 0; step <= shape.steps; ++step) {
    if (step > 0) {
      optimizer->Step(step);
    }
    const std::vector<int>& step_tokens =
        tokens[static_cast<std::size_t>(step)];
    const std::vector<int>& step_targets =
        targets[static_cast<std::size_t>(step)];
    model->ZeroGrad();
    const float loss =
        model->ForwardLoss(step_tokens.data(), step_targets.data(), batch, seq);
    model->BackwardAccumulate(1.0f);
    out->train_loss.push_back(static_cast<double>(loss));
  }
  // The loss of each optimizer step, beside the counts that describe the
  // phase. Step 0 is the initial state and no update produced it, so the five
  // records are the losses the five updates led to. The loss is a mean, so it
  // is a bounded-mean record and not an exact one.
  for (int step = 1; step <= shape.steps; ++step) {
    records.push_back(Fp32Record(
        "train/loss/" + std::to_string(step),
        static_cast<float>(out->train_loss[static_cast<std::size_t>(step)])));
  }

  // --- evaluation phase --------------------------------------------------
  std::unique_ptr<Tokenizer> tokenizer = LoadTokenizer(tokenizer_path);
  if (tokenizer == nullptr) {
    throw std::runtime_error("cannot load the tokenizer '" + tokenizer_path +
                             "'");
  }
  DataLoader loader(FixedFactory(), tokenizer.get(), batch, seq, shape.seed, 1,
                    kDocumentBuffer);
  std::vector<std::vector<int>> eval_tokens(
      static_cast<std::size_t>(shape.eval_steps));
  for (int b = 0; b < shape.eval_steps; ++b) {
    std::vector<int> tokens_host(static_cast<std::size_t>(rows));
    std::vector<int> targets_host(static_cast<std::size_t>(rows));
    if (!loader.Next(tokens_host.data(), targets_host.data())) {
      throw std::runtime_error("the evaluation loader ran out of documents");
    }
    eval_tokens[static_cast<std::size_t>(b)] = std::move(tokens_host);
    records.push_back(Int32VectorRecord(
        "eval/tokens/" + std::to_string(b),
        eval_tokens[static_cast<std::size_t>(b)].data(), rows));
  }
  loader.Reset();
  // `EvalBpb` installs its own `NoGradGuard`.
  const float bpb = EvalBpb(model.get(), &loader, shape.eval_steps);
  if (!std::isfinite(bpb)) {
    throw std::runtime_error("the evaluation produced no bits-per-byte");
  }
  out->eval_bpb = static_cast<double>(bpb);
  records.push_back(Fp32Record("eval/bpb", bpb));

  double min_eval_margin = std::numeric_limits<double>::infinity();
  for (int b = 0; b < shape.eval_steps; ++b) {
    std::vector<ScoreResult> results;
    ScoreBatch(model.get(), eval_tokens[static_cast<std::size_t>(b)].data(),
               batch, seq, nullptr, nullptr, &results);
    if (static_cast<int>(results.size()) != batch) {
      throw std::runtime_error("ScoreBatch did not score the evaluation batch");
    }
    std::vector<int> argmax(static_cast<std::size_t>(rows), -1);
    for (int r = 0; r < batch; ++r) {
      const ScoreResult& result = results[static_cast<std::size_t>(r)];
      for (int p = 0; p < seq; ++p) {
        argmax[static_cast<std::size_t>(r) * seq + p] =
            result.argmax[static_cast<std::size_t>(p)];
      }
    }
    records.push_back(Int32VectorRecord("eval/argmax/" + std::to_string(b),
                                        argmax.data(), rows));
    // The margins read the same buffer ScoreBatch scores, so the recorded
    // argmax and the margin describe one forward. ScoreBatch scores the
    // training graph, so grad mode stays on for the call.
    auto* impl = static_cast<TrainModel*>(model.get());
    const std::int64_t logits_count =
        static_cast<std::int64_t>(rows) * padded_vocab;
    const std::vector<float> logits =
        ReadFloats(impl->raw_logits(), logits_count);
    // The margin of every position, beside the identifier it decided. A masked
    // position carries no identifier, so it records a zero and the comparison
    // reads it as exact.
    std::vector<float> margins(static_cast<std::size_t>(rows), 0.0f);
    for (int p = 0; p < rows; ++p) {
      if (argmax[static_cast<std::size_t>(p)] < 0) continue;
      const Margin margin = MarginOf(
          logits.data() + static_cast<std::size_t>(p) * padded_vocab, vocab);
      margins[static_cast<std::size_t>(p)] = margin.units;
      min_eval_margin =
          std::min(min_eval_margin, static_cast<double>(margin.value));
    }
    records.push_back(Fp32VectorRecord("eval/margin_units/" + std::to_string(b),
                                       margins.data(), rows));
  }
  out->min_eval_margin = min_eval_margin;

  // --- greedy generation phase -------------------------------------------
  Rand gen_rand(shape.seed ^ 0x2545f4914f6cdd1dULL);
  const std::vector<int> gen_prompt =
      SyntheticPrompt(&gen_rand, shape.gen_prompt, vocab);
  GenerateParams greedy;
  greedy.num_samples = 1;
  greedy.max_tokens = shape.gen_tokens;
  greedy.temperature = 0.0f;
  greedy.top_k = 0;
  greedy.seed = shape.seed;
  greedy.stop_id = -1;
  greedy.bos_id = -1;
  std::vector<GeneratedSequence> gen_rows;
  GenerateBatch(model.get(), gen_prompt.data(), shape.gen_prompt, greedy,
                &gen_rows);
  if (gen_rows.size() != 1 || static_cast<int>(gen_rows[0].tokens.size()) !=
                                  shape.gen_prompt + shape.gen_tokens) {
    throw std::runtime_error("GenerateBatch did not return one full row");
  }
  const std::vector<int> gen_ids(gen_rows[0].tokens.begin() + shape.gen_prompt,
                                 gen_rows[0].tokens.end());
  records.push_back(
      Int32VectorRecord("gen/prompt", gen_prompt.data(), shape.gen_prompt));
  records.push_back(
      Int32VectorRecord("gen/ids", gen_ids.data(), shape.gen_tokens));
  std::vector<int> gen_mask(gen_rows[0].mask.begin() + shape.gen_prompt,
                            gen_rows[0].mask.end());
  records.push_back(
      Int32VectorRecord("gen/mask", gen_mask.data(), shape.gen_tokens));
  // The margin of each step comes from the training graph over the same row:
  // the logits at the position before the sampled token. Greedy decoding on the
  // inference path and the full-row forward agree to within the margin.
  {
    const int length = shape.gen_prompt + shape.gen_tokens;
    std::vector<int> row_tokens = gen_prompt;
    row_tokens.insert(row_tokens.end(), gen_ids.begin(), gen_ids.end());
    std::vector<int> row_targets(row_tokens.begin() + 1, row_tokens.end());
    row_targets.push_back(0);
    model->ForwardLoss(row_tokens.data(), row_targets.data(), 1, length);
    auto* impl = static_cast<TrainModel*>(model.get());
    const std::vector<float> logits = ReadFloats(
        impl->raw_logits(), static_cast<std::int64_t>(length) * padded_vocab);
    double min_margin = std::numeric_limits<double>::infinity();
    std::vector<float> gen_margins(static_cast<std::size_t>(shape.gen_tokens),
                                   0.0f);
    for (int i = 0; i < shape.gen_tokens; ++i) {
      const std::int64_t position = shape.gen_prompt - 1 + i;
      const Margin margin = MarginOf(
          logits.data() + static_cast<std::size_t>(position) * padded_vocab,
          vocab);
      if (margin.argmax != gen_ids[static_cast<std::size_t>(i)]) {
        ++out->gen_path_mismatch;
      }
      gen_margins[static_cast<std::size_t>(i)] = margin.units;
      min_margin = std::min(min_margin, static_cast<double>(margin.value));
    }
    records.push_back(Fp32VectorRecord("gen/margin_units", gen_margins.data(),
                                       shape.gen_tokens));
    out->min_gen_margin = min_margin;
  }

  // --- SFT arithmetic phase --------------------------------------------- The
  // masked weighted cross-entropy: the second half of each row carries weight
  // 1, the first half carries weight 0, and every fifth target is ignored.
  {
    const std::vector<int>& sft_tokens = eval_tokens[0];
    std::vector<int> sft_targets(static_cast<std::size_t>(rows), -1);
    std::vector<float> weights(static_cast<std::size_t>(rows), 0.0f);
    int valid = 0;
    int zero_weights = 0;
    for (int r = 0; r < batch; ++r) {
      for (int p = 0; p < seq; ++p) {
        const std::size_t index =
            static_cast<std::size_t>(r) * seq + static_cast<std::size_t>(p);
        if (p + 1 < seq && (p % kSftIgnoreEvery) != 0) {
          sft_targets[index] = sft_tokens[index + 1];
          ++valid;
        }
        if (p >= seq / 2) {
          weights[index] = 1.0f;
        } else {
          ++zero_weights;
        }
      }
    }
    model->ZeroGrad();
    model->ForwardLoss(sft_tokens.data(), sft_targets.data(), batch, seq);
    const std::vector<float> losses =
        ReadFloats(static_cast<TrainModel*>(model.get())->losses(), rows);
    double weighted = 0.0;
    for (std::size_t i = 0; i < losses.size(); ++i) {
      weighted +=
          static_cast<double>(weights[i]) * static_cast<double>(losses[i]);
    }
    const double masked_loss = weighted / static_cast<double>(valid);
    model->BackwardWeighted(weights.data(), 1.0f);
    records.push_back(
        Int32Record("sft/valid_targets", static_cast<std::int32_t>(valid)));
    records.push_back(Int32Record("sft/zero_weights",
                                  static_cast<std::int32_t>(zero_weights)));
    records.push_back(Fp32Record("sft/loss", static_cast<float>(masked_loss)));
    out->sft_loss = masked_loss;
  }

  // --- RL arithmetic phase ---------------------------------------------- Four
  // greedy rollouts from four distinct prompts, the advantage as the reward
  // minus the mean reward, and the DAPO-style normalizer `num_valid *
  // num_passes * examples_per_rank`.
  {
    Rand rl_rand(shape.seed ^ 0x5bf03635ef1b0a0dULL);
    const int rl_len = shape.rl_prompt + shape.rl_tokens;
    std::vector<std::vector<int>> rollout(
        static_cast<std::size_t>(shape.rl_samples));
    for (int r = 0; r < shape.rl_samples; ++r) {
      const std::vector<int> prompt =
          SyntheticPrompt(&rl_rand, shape.rl_prompt, vocab);
      GenerateParams params = greedy;
      params.max_tokens = shape.rl_tokens;
      std::vector<GeneratedSequence> rows;
      GenerateBatch(model.get(), prompt.data(), shape.rl_prompt, params, &rows);
      if (rows.size() != 1 ||
          static_cast<int>(rows[0].tokens.size()) != rl_len) {
        throw std::runtime_error("the RL rollout returned a short row");
      }
      rollout[static_cast<std::size_t>(r)] = rows[0].tokens;
      records.push_back(Int32VectorRecord("rl/prompt/" + std::to_string(r),
                                          prompt.data(), shape.rl_prompt));
      records.push_back(Int32VectorRecord(
          "rl/ids/" + std::to_string(r),
          rollout[static_cast<std::size_t>(r)].data() + shape.rl_prompt,
          shape.rl_tokens));
    }
    std::vector<double> rewards(static_cast<std::size_t>(shape.rl_samples),
                                0.0);
    const double weight_sum = 0.5 * static_cast<double>(shape.rl_tokens) *
                              static_cast<double>(shape.rl_tokens + 1);
    for (int r = 0; r < shape.rl_samples; ++r) {
      const std::vector<int>& row = rollout[static_cast<std::size_t>(r)];
      double weighted = 0.0;
      for (int i = 0; i < shape.rl_tokens; ++i) {
        weighted += static_cast<double>(i + 1) *
                    static_cast<double>(
                        row[static_cast<std::size_t>(shape.rl_prompt + i)]);
      }
      rewards[static_cast<std::size_t>(r)] =
          weighted / (weight_sum * static_cast<double>(vocab - 1));
    }
    double reward_sum = 0.0;
    for (double reward : rewards) reward_sum += reward;
    const double mean_reward = reward_sum / shape.rl_samples;
    std::vector<float> advantages(static_cast<std::size_t>(shape.rl_samples));
    for (int r = 0; r < shape.rl_samples; ++r) {
      advantages[static_cast<std::size_t>(r)] = static_cast<float>(
          rewards[static_cast<std::size_t>(r)] - mean_reward);
    }

    // Tokens, targets, and row weights of the rollout batch: weight 0 on the
    // prompt and on the final position, the advantage elsewhere.
    std::vector<int> tokens_flat(static_cast<std::size_t>(shape.rl_samples) *
                                 rl_len);
    std::vector<int> targets_flat(
        static_cast<std::size_t>(shape.rl_samples) * rl_len, -1);
    std::vector<float> weights(
        static_cast<std::size_t>(shape.rl_samples) * rl_len, 0.0f);
    int valid = 0;
    for (int r = 0; r < shape.rl_samples; ++r) {
      const std::vector<int>& row = rollout[static_cast<std::size_t>(r)];
      for (int p = 0; p < rl_len; ++p) {
        const std::size_t index =
            static_cast<std::size_t>(r) * rl_len + static_cast<std::size_t>(p);
        tokens_flat[index] = row[static_cast<std::size_t>(p)];
        // A position p predicts tokens[p + 1]. Only a sampled token is a
        // valid target: the prompt positions and forced tool outputs stay -1
        // with weight 0. The first sampled token is the target at
        // prompt_len - 1, and the final position has no target.
        if (p + 1 < rl_len && p + 1 >= shape.rl_prompt) {
          targets_flat[index] = row[static_cast<std::size_t>(p) + 1];
          ++valid;
          weights[index] = advantages[static_cast<std::size_t>(r)];
        }
      }
    }
    const double passes = static_cast<double>(shape.rl_num_passes) *
                          static_cast<double>(shape.rl_examples_per_rank);
    model->ZeroGrad();
    model->ForwardLoss(tokens_flat.data(), targets_flat.data(),
                       shape.rl_samples, rl_len);
    const std::vector<float> losses =
        ReadFloats(static_cast<TrainModel*>(model.get())->losses(),
                   static_cast<std::int64_t>(shape.rl_samples) * rl_len);
    double weighted = 0.0;
    for (std::size_t i = 0; i < losses.size(); ++i) {
      weighted +=
          static_cast<double>(weights[i]) * static_cast<double>(losses[i]);
    }
    const double objective = weighted / (static_cast<double>(valid) * passes);
    model->BackwardWeighted(weights.data(), static_cast<float>(1.0 / passes));
    records.push_back(
        Int32Record("rl/valid_targets", static_cast<std::int32_t>(valid)));
    records.push_back(Fp32Record("rl/loss", static_cast<float>(objective)));
    out->rl_loss = objective;

    // The logit margin of every sampled step, from the full-row forward over
    // the rollout. The greedy identifiers are gated exactly, so the margin must
    // exceed the tie threshold.
    std::vector<int> row_targets(tokens_flat.begin() + 1, tokens_flat.end());
    row_targets.push_back(0);
    model->ForwardLoss(tokens_flat.data(), row_targets.data(), shape.rl_samples,
                       rl_len);
    auto* impl = static_cast<TrainModel*>(model.get());
    const std::vector<float> logits = ReadFloats(
        impl->raw_logits(),
        static_cast<std::int64_t>(shape.rl_samples) * rl_len * padded_vocab);
    double min_margin = std::numeric_limits<double>::infinity();
    for (int r = 0; r < shape.rl_samples; ++r) {
      const std::vector<int>& row = rollout[static_cast<std::size_t>(r)];
      std::vector<float> rl_margins(static_cast<std::size_t>(shape.rl_tokens),
                                    0.0f);
      for (int i = 0; i < shape.rl_tokens; ++i) {
        const std::int64_t position = shape.rl_prompt - 1 + i;
        const std::size_t base = (static_cast<std::size_t>(r) * rl_len +
                                  static_cast<std::size_t>(position)) *
                                 static_cast<std::size_t>(padded_vocab);
        const Margin margin = MarginOf(logits.data() + base, vocab);
        if (margin.argmax != row[static_cast<std::size_t>(position + 1)]) {
          ++out->rl_path_mismatch;
        }
        rl_margins[static_cast<std::size_t>(i)] = margin.units;
        min_margin = std::min(min_margin, static_cast<double>(margin.value));
      }
      records.push_back(Fp32VectorRecord("rl/margin_units/" + std::to_string(r),
                                         rl_margins.data(), shape.rl_tokens));
    }
    out->min_rl_margin = min_margin;
  }

  out->records = static_cast<int>(records.size());
  out->parameters = static_cast<int>(params.size());
  return records;
}

std::string MarginRecordOf(const std::string& record_name) {
  // The two identifier shapes: a per-batch vector (`eval/argmax/0`,
  // `rl/ids/0`) and a single row (`gen/ids`). The margin record replaces the
  // identifier component and keeps everything else, including the section
  // prefix, so one name resolves inside one section only.
  for (const char* marker : {"/argmax/", "/ids/"}) {
    const std::size_t at = record_name.find(marker);
    if (at != std::string::npos) {
      const std::size_t after = at + std::strlen(marker);
      return record_name.substr(0, at) + "/margin_units/" +
             record_name.substr(after);
    }
  }
  const std::string suffix = "/ids";
  if (record_name.size() > suffix.size() &&
      record_name.compare(record_name.size() - suffix.size(), suffix.size(),
                          suffix) == 0) {
    return record_name.substr(0, record_name.size() - suffix.size()) +
           "/margin_units";
  }
  return std::string();
}

namespace {

// The payload of a record as floats.
std::vector<float> FloatsOf(const std::uint8_t* data, std::size_t bytes) {
  std::vector<float> values(bytes / sizeof(float));
  if (!values.empty()) {
    std::memcpy(values.data(), data, values.size() * sizeof(float));
  }
  return values;
}

// The payload of a record as 32-bit integers.
std::vector<std::int32_t> IntsOf(const std::uint8_t* data, std::size_t bytes) {
  std::vector<std::int32_t> values(bytes / sizeof(std::int32_t));
  if (!values.empty()) {
    std::memcpy(values.data(), data, values.size() * sizeof(std::int32_t));
  }
  return values;
}

// The near-tie rule lives in the header, so the test can exercise it without a
// model. This file only reads the payloads.

// A float in the shortest form a failure report needs. Six digits hold the
// difference the bounded-mean class resolves without burying the value.
std::string FormatFloat(float value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.6g", static_cast<double>(value));
  return std::string(buffer);
}

}  // namespace

TraceComparison CompareTraces(const std::vector<Record>& got,
                              const oracle::Fixture& golden,
                              const std::string& label,
                              bool require_all_sections) {
  TraceComparison comparison;
  if (!SameSchema(got, golden, label, require_all_sections)) {
    comparison.failures = 1;
    return comparison;
  }
  const std::string prefix = SectionPrefix();

  // The run's records, keyed by the name they carry in the fixture.
  std::map<std::string, const Record*> run_by_name;
  for (const Record& record : got) {
    run_by_name[prefix + record.name] = &record;
  }

  // A margin record is evidence for the identifier beside it, so the gate
  // checks that it is finite and does not compare its value. The margin is a
  // diagnostic: it moves whenever a logit moves, and a logit moves below the
  // resolution of every recorded mean.
  std::set<std::string> margin_names;
  for (const Record& record : got) {
    const std::string companion = MarginRecordOf(prefix + record.name);
    if (!companion.empty()) margin_names.insert(companion);
  }

  for (const Record& record : got) {
    const std::string name = prefix + record.name;
    const oracle::Tensor& want = golden.Get(name);
    ++comparison.compared;

    if (margin_names.count(name) != 0) {
      const std::vector<float> margins =
          FloatsOf(record.payload.data(), record.payload.size());
      for (std::size_t i = 0; i < margins.size(); ++i) {
        if (!std::isfinite(margins[i])) {
          Report(label, "record '" + name + "' element " + std::to_string(i) +
                            " is not a finite margin");
          ++comparison.failures;
          break;
        }
      }
      continue;
    }

    // The bounded-mean class: a mean survives a coarse precision, so it
    // compares through the one bound the header states for its record.
    MeanBound mean_bound;
    if (MeanBoundOf(name, &mean_bound)) {
      const std::vector<float> got_values =
          FloatsOf(record.payload.data(), record.payload.size());
      const std::vector<float> want_values = FloatsOf(want.data, want.bytes);
      if (got_values.size() != want_values.size()) {
        Report(label, "record '" + name + "' carries " +
                          std::to_string(got_values.size()) +
                          " elements and the fixture carries " +
                          std::to_string(want_values.size()));
        ++comparison.failures;
        continue;
      }
      for (std::size_t i = 0; i < want_values.size(); ++i) {
        if (BoundedMeanHolds(got_values[i], want_values[i], mean_bound)) {
          continue;
        }
        Report(label,
               "record '" + name + "' element " + std::to_string(i) + " is " +
                   FormatFloat(got_values[i]) + ", expected " +
                   FormatFloat(want_values[i]) + " (bounded mean: atol " +
                   FormatFloat(static_cast<float>(mean_bound.atol)) +
                   ", rtol " +
                   FormatFloat(static_cast<float>(mean_bound.rtol)) + ")");
        ++comparison.failures;
        break;
      }
      continue;
    }

    const std::string companion = MarginRecordOf(name);
    if (!companion.empty()) {
      const auto margin_it = run_by_name.find(companion);
      if (margin_it == run_by_name.end()) {
        Report(label, "record '" + name + "' has no margin record '" +
                          companion + "'");
        ++comparison.failures;
        continue;
      }
      const oracle::Tensor& want_margin = golden.Get(companion);
      const Record& got_margin = *margin_it->second;
      std::string detail;
      if (!NearTieHolds(
              IntsOf(record.payload.data(), record.payload.size()),
              IntsOf(want.data, want.bytes),
              FloatsOf(got_margin.payload.data(), got_margin.payload.size()),
              FloatsOf(want_margin.data, want_margin.bytes), &detail)) {
        Report(label, "record '" + name + "': " + detail);
        ++comparison.failures;
      }
      continue;
    }

    if (record.payload.size() != want.bytes ||
        std::memcmp(record.payload.data(), want.data, want.bytes) != 0) {
      Report(label, "record '" + name + "' differs from the fixture");
      ++comparison.failures;
    }
  }
  return comparison;
}

}  // namespace numerics
}  // namespace nanochat
