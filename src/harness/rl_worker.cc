// The persistent reinforcement-learning worker. It holds the model and the
// optimizer across steps and speaks the pipe protocol documented in
// `src/harness/rl_worker.h`. The RL step is the shared `nanochat::RlStep`, so
// the worker and the file-driven `rl_step` binary cannot drift apart.

#include "src/harness/rl_worker.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "nanochat/rand.h"
#include "nanochat/sampler.h"
#include "nanochat/scheduler.h"
#include "src/harness/cli.h"
#include "src/harness/rl.h"
#include "src/harness/train.h"

namespace nanochat {

namespace {

// --- Message parsing -------------------------------------------------------

struct Message {
  std::string type;
  std::map<std::string, std::string> fields;
};

bool ParseMessage(const std::string& line, Message* message) {
  std::istringstream stream(line);
  if (!(stream >> message->type)) return false;
  std::string token;
  while (stream >> token) {
    const std::size_t equals = token.find('=');
    if (equals == std::string::npos) {
      message->fields.emplace(token, std::string());
    } else {
      message->fields.emplace(token.substr(0, equals),
                              token.substr(equals + 1));
    }
  }
  return true;
}

const std::string* Field(const Message& message, const char* key) {
  const auto it = message.fields.find(key);
  return it == message.fields.end() ? nullptr : &it->second;
}

bool GetInt(const Message& message, const char* key, int* out) {
  const std::string* value = Field(message, key);
  return value != nullptr && cli::ParseInt(value->c_str(), out);
}

bool GetIntDefault(const Message& message, const char* key, int fallback,
                   int* out) {
  if (Field(message, key) == nullptr) {
    *out = fallback;
    return true;
  }
  return GetInt(message, key, out);
}

bool GetFloatDefault(const Message& message, const char* key, float fallback,
                     float* out) {
  const std::string* value = Field(message, key);
  if (value == nullptr) {
    *out = fallback;
    return true;
  }
  return cli::ParseFloat(value->c_str(), out);
}

bool GetU64Default(const Message& message, const char* key,
                   std::uint64_t fallback, std::uint64_t* out) {
  const std::string* value = Field(message, key);
  if (value == nullptr) {
    *out = fallback;
    return true;
  }
  return cli::ParseU64(value->c_str(), out);
}

bool GetIntList(const Message& message, const char* key,
                std::vector<int>* out) {
  const std::string* value = Field(message, key);
  if (value == nullptr) return false;
  out->clear();
  for (const std::string& part : cli::SplitCsv(*value)) {
    int parsed = 0;
    if (!cli::ParseInt(part.c_str(), &parsed)) return false;
    out->push_back(parsed);
  }
  return true;
}

bool GetFloatList(const Message& message, const char* key,
                  std::vector<float>* out) {
  const std::string* value = Field(message, key);
  if (value == nullptr) return false;
  out->clear();
  for (const std::string& part : cli::SplitCsv(*value)) {
    float parsed = 0.0f;
    if (!cli::ParseFloat(part.c_str(), &parsed)) return false;
    out->push_back(parsed);
  }
  return true;
}

bool GetString(const Message& message, const char* key, std::string* out) {
  const std::string* value = Field(message, key);
  if (value == nullptr || value->empty()) return false;
  *out = *value;
  return true;
}

// --- Message serialization -------------------------------------------------

std::string FormatFloat(float value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
  return std::string(buffer);
}

std::string JoinInts(const std::vector<int>& values) {
  std::string out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out.push_back(',');
    out += std::to_string(values[i]);
  }
  return out;
}

std::string JoinBytes(const std::vector<std::uint8_t>& values) {
  std::string out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) out.push_back(',');
    out += std::to_string(static_cast<unsigned>(values[i]));
  }
  return out;
}

// Keeps an error message to a single frame: the protocol is one line per
// message, so any whitespace becomes an underscore.
std::string SanitizeError(const std::string& text) {
  std::string out;
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      out.push_back('_');
    } else {
      out.push_back(c);
    }
  }
  return out.empty() ? std::string("unknown") : out;
}

std::string Error(const std::string& type, const std::string& text) {
  return type + " ok=0 error=" + SanitizeError(text);
}

void Emit(std::ostream& out, const std::string& line) {
  out << line << '\n';
  out.flush();
}

// The per-row, per-step seed mix of `src/graph/generate.cc`. Keeping the same
// formula lets a streaming rollout agree with a batched rollout at one seed.
std::uint64_t StreamMixSeed(std::uint64_t seed, std::uint64_t index,
                            std::uint64_t step) {
  const std::uint64_t lanes[2] = {index, step};
  std::uint64_t mixed = seed;
  for (const std::uint64_t lane : lanes) {
    mixed += lane * 0x9e3779b97f4a7c15ULL;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    mixed ^= mixed >> 31;
  }
  return mixed;
}

// --- Request handlers ------------------------------------------------------

std::string HandleRollout(RlWorker* worker, const Message& message) {
  const std::string type = "rollout";
  int prompt_len = 0;
  int num_prompts = 0;
  int num_samples = 0;
  int max_tokens = 0;
  int top_k = 0;
  int stop_id = 0;
  int bos_id = 0;
  if (!GetInt(message, "prompt_len", &prompt_len) || prompt_len <= 0) {
    return Error(type, "prompt_len_must_be_positive");
  }
  if (!GetInt(message, "num_prompts", &num_prompts) || num_prompts <= 0) {
    return Error(type, "num_prompts_must_be_positive");
  }
  if (!GetIntDefault(message, "num_samples", 1, &num_samples) ||
      num_samples <= 0) {
    return Error(type, "num_samples_must_be_positive");
  }
  if (!GetInt(message, "max_tokens", &max_tokens) || max_tokens <= 0) {
    return Error(type, "max_tokens_must_be_positive");
  }
  if (!GetIntDefault(message, "top_k", 0, &top_k) || top_k < 0) {
    return Error(type, "top_k_must_be_nonnegative");
  }
  if (!GetIntDefault(message, "stop_id", -1, &stop_id)) {
    return Error(type, "bad_stop_id");
  }
  if (!GetIntDefault(message, "bos_id", -1, &bos_id)) {
    return Error(type, "bad_bos_id");
  }
  float temperature = 1.0f;
  std::uint64_t seed = 42;
  if (!GetFloatDefault(message, "temperature", 1.0f, &temperature)) {
    return Error(type, "bad_temperature");
  }
  if (!GetU64Default(message, "seed", 42, &seed)) {
    return Error(type, "bad_seed");
  }

  std::vector<int> prompts;
  if (!GetIntList(message, "prompts", &prompts)) {
    return Error(type, "missing_prompts");
  }
  const std::int64_t expected =
      static_cast<std::int64_t>(num_prompts) * prompt_len;
  if (static_cast<std::int64_t>(prompts.size()) != expected) {
    return Error(type, "prompts_size_mismatch");
  }

  GenerateParams params;
  params.num_samples = num_samples;
  params.max_tokens = max_tokens;
  params.temperature = temperature;
  params.top_k = top_k;
  params.seed = seed;
  params.stop_id = stop_id;
  params.bos_id = bos_id;

  std::vector<int> stop_ids;
  if (Field(message, "stop_ids") != nullptr) {
    if (!GetIntList(message, "stop_ids", &stop_ids) ||
        static_cast<int>(stop_ids.size()) != num_samples) {
      return Error(type, "stop_ids_size_mismatch");
    }
    params.stop_ids = stop_ids.data();
  }

  std::vector<GeneratedSequence> rows;
  worker->Generate(prompts, num_prompts, prompt_len, params, &rows);

  std::vector<int> lengths;
  std::vector<std::uint8_t> masks;
  std::vector<int> tokens;
  lengths.reserve(rows.size());
  for (const GeneratedSequence& row : rows) {
    lengths.push_back(static_cast<int>(row.tokens.size()));
    tokens.insert(tokens.end(), row.tokens.begin(), row.tokens.end());
    masks.insert(masks.end(), row.mask.begin(), row.mask.end());
  }

  std::string response = type;
  response += " ok=1 num_prompts=" + std::to_string(num_prompts);
  response += " num_samples=" + std::to_string(num_samples);
  response += " rows=" + std::to_string(rows.size());
  response += " lengths=" + JoinInts(lengths);
  response += " masks=" + JoinBytes(masks);
  response += " tokens=" + JoinInts(tokens);
  return response;
}

std::string HandleStreamBegin(RlWorker* worker, const Message& message) {
  const std::string type = "stream_begin";
  int prompt_len = 0;
  int num_prompts = 0;
  int num_samples = 0;
  int max_tokens = 0;
  int top_k = 0;
  int stop_id = -1;
  int bos_id = -1;
  if (!GetInt(message, "prompt_len", &prompt_len) || prompt_len <= 0) {
    return Error(type, "prompt_len_must_be_positive");
  }
  if (!GetInt(message, "num_prompts", &num_prompts) || num_prompts <= 0) {
    return Error(type, "num_prompts_must_be_positive");
  }
  if (!GetInt(message, "num_samples", &num_samples) || num_samples <= 0) {
    return Error(type, "num_samples_must_be_positive");
  }
  if (!GetInt(message, "max_tokens", &max_tokens) || max_tokens <= 0) {
    return Error(type, "max_tokens_must_be_positive");
  }
  if (!GetIntDefault(message, "top_k", 0, &top_k) || top_k < 0) {
    return Error(type, "top_k_must_be_nonnegative");
  }
  if (!GetIntDefault(message, "stop_id", -1, &stop_id)) {
    return Error(type, "bad_stop_id");
  }
  if (!GetIntDefault(message, "bos_id", -1, &bos_id)) {
    return Error(type, "bad_bos_id");
  }
  float temperature = 1.0f;
  std::uint64_t seed = 42;
  if (!GetFloatDefault(message, "temperature", 1.0f, &temperature)) {
    return Error(type, "bad_temperature");
  }
  if (!GetU64Default(message, "seed", 42, &seed)) {
    return Error(type, "bad_seed");
  }
  std::vector<int> prompts;
  if (!GetIntList(message, "prompts", &prompts)) {
    return Error(type, "missing_prompts");
  }
  if (static_cast<std::int64_t>(prompts.size()) !=
      static_cast<std::int64_t>(num_prompts) * prompt_len) {
    return Error(type, "prompts_size_mismatch");
  }
  std::vector<int> stop_ids;
  if (Field(message, "stop_ids") != nullptr) {
    if (!GetIntList(message, "stop_ids", &stop_ids) ||
        static_cast<int>(stop_ids.size()) != num_samples) {
      return Error(type, "stop_ids_size_mismatch");
    }
  }
  const absl::Status status = worker->StreamBegin(
      prompts, num_prompts, prompt_len, num_samples, max_tokens, temperature,
      top_k, seed, stop_id, bos_id, stop_ids);
  if (!status.ok()) {
    return Error(type, std::string(status.message()));
  }
  std::string response = type;
  response += " ok=1 rows=" + std::to_string(num_prompts * num_samples);
  return response;
}

std::string HandleStreamStep(RlWorker* worker, const Message& message) {
  const std::string type = "stream_step";
  std::vector<int> forced;
  if (Field(message, "forced") != nullptr &&
      !GetIntList(message, "forced", &forced)) {
    return Error(type, "bad_forced");
  }
  std::vector<int> tokens;
  std::vector<int> masks;
  int active = 0;
  const absl::Status status =
      worker->StreamStep(forced, &tokens, &masks, &active);
  if (!status.ok()) {
    return Error(type, std::string(status.message()));
  }
  std::string response = type;
  response += " ok=1 active=" + std::to_string(active);
  response += " tokens=" + JoinInts(tokens);
  response += " masks=" + JoinInts(masks);
  return response;
}

std::string HandleStreamEnd(RlWorker* worker, const Message& message) {
  (void)message;
  worker->StreamEnd();
  return "stream_end ok=1";
}

std::string HandleAdvantage(RlWorker* worker, const Message& message) {
  const std::string type = "advantage";
  int batch = 0;
  int seq = 0;
  int num_passes = 0;
  int examples_per_rank = 0;
  if (!GetInt(message, "batch", &batch) || batch <= 0) {
    return Error(type, "batch_must_be_positive");
  }
  if (!GetInt(message, "seq", &seq) || seq <= 0) {
    return Error(type, "seq_must_be_positive");
  }
  if (!GetInt(message, "num_passes", &num_passes) || num_passes <= 0) {
    return Error(type, "num_passes_must_be_positive");
  }
  if (!GetInt(message, "examples_per_rank", &examples_per_rank) ||
      examples_per_rank <= 0) {
    return Error(type, "examples_per_rank_must_be_positive");
  }

  std::vector<int> tokens;
  std::vector<int> targets;
  std::vector<float> advantages;
  if (!GetIntList(message, "tokens", &tokens)) {
    return Error(type, "missing_tokens");
  }
  if (!GetIntList(message, "targets", &targets)) {
    return Error(type, "missing_targets");
  }
  if (!GetFloatList(message, "advantages", &advantages)) {
    return Error(type, "missing_advantages");
  }
  const std::int64_t expected =
      static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(seq);
  if (static_cast<std::int64_t>(tokens.size()) != expected ||
      static_cast<std::int64_t>(targets.size()) != expected ||
      static_cast<std::int64_t>(advantages.size()) != expected) {
    return Error(type, "batch_seq_size_mismatch");
  }

  const RlWorkerResult result =
      worker->Step(tokens.data(), targets.data(), advantages.data(), batch, seq,
                   num_passes, examples_per_rank);

  std::string response = type;
  response += " ok=1 step=" + std::to_string(result.step);
  response += " loss=" + FormatFloat(result.loss);
  response += " grad_norm=" + FormatFloat(result.grad_norm);
  response += " valid_targets=" + std::to_string(result.valid_targets);
  return response;
}

std::string HandleSave(RlWorker* worker, const Message& message) {
  const std::string type = "save";
  std::string path;
  if (!GetString(message, "path", &path)) {
    return Error(type, "missing_path");
  }
  const absl::Status saved = worker->SaveCheckpoint(path);
  if (!saved.ok()) {
    return Error(type, std::string(saved.message()));
  }
  return type + " ok=1";
}

}  // namespace

// --- RlWorker --------------------------------------------------------------

RlWorker::RlWorker(const Config& model_config,
                   const OptimizerConfig& optimizer_config,
                   const SchedulerConfig& scheduler_config)
    : config_(model_config) {
  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(config_);
  if (!created.ok()) return;
  model_ = std::move(*created);
  const Scheduler scheduler(scheduler_config);
  optimizer_ = CreateOptimizer(model_.get(), optimizer_config, scheduler);
}

RlWorker::~RlWorker() = default;

RlWorkerResult RlWorker::Step(const int* tokens, const int* targets,
                              const float* advantages, int batch, int seq,
                              int num_passes, int examples_per_rank) {
  const std::int64_t rows =
      static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(seq);
  int valid = 0;
  for (std::int64_t i = 0; i < rows; ++i) {
    if (targets[i] != -1) ++valid;
  }

  const int next_step = step_ + 1;
  const float loss =
      RlStep(model_.get(), optimizer_.get(), tokens, targets, advantages, batch,
             seq, num_passes, examples_per_rank, next_step);
  step_ = next_step;

  RlWorkerResult result;
  result.loss = loss;
  result.grad_norm = optimizer_->GradNorm();
  result.valid_targets = valid;
  result.step = step_;
  return result;
}

void RlWorker::Generate(const std::vector<int>& prompts, int num_prompts,
                        int prompt_len, const GenerateParams& params,
                        std::vector<GeneratedSequence>* out) {
  // The multi-prompt rollout is one call: the same `num_samples` rows per
  // prompt, with `params` (including any per-sample `stop_ids`) reused for
  // every prompt. It shares the generation compute with the file-driven binary
  // and the C ABI (Part 1phase 5).
  GenerateMultiPrompt(model_.get(), prompts.data(), num_prompts, prompt_len,
                      params, nullptr, out);
}

absl::Status RlWorker::StreamBegin(const std::vector<int>& prompts,
                                   int num_prompts, int prompt_len,
                                   int num_samples, int max_tokens,
                                   float temperature, int top_k,
                                   std::uint64_t seed, int stop_id, int bos_id,
                                   const std::vector<int>& stop_ids) {
  StreamEnd();
  if (model_ == nullptr) return absl::FailedPreconditionError("no_model");
  stream_ = StreamState{};
  stream_.active = true;
  stream_.num_prompts = num_prompts;
  stream_.num_samples = num_samples;
  stream_.max_tokens = max_tokens;
  stream_.temperature = temperature;
  stream_.top_k = top_k;
  stream_.seed = seed;
  const int num_rows = num_prompts * num_samples;
  const int capacity = prompt_len + (bos_id >= 0 ? 1 : 0) + max_tokens + 1;
  stream_.rows.resize(static_cast<std::size_t>(num_rows));
  stream_.active_rows.reserve(static_cast<std::size_t>(num_rows));
  stream_.input_tokens.resize(static_cast<std::size_t>(num_rows));
  stream_.quantiles.resize(static_cast<std::size_t>(num_rows));
  stream_.candidates.resize(static_cast<std::size_t>(num_rows));
  stream_.cache = BatchedKvCache::Create(config_, capacity, num_rows);
  if (stream_.cache == nullptr) {
    return absl::InternalError("cannot_create_cache");
  }
  for (int p = 0; p < num_prompts; ++p) {
    std::vector<int> effective;
    if (bos_id >= 0) effective.push_back(bos_id);
    effective.insert(
        effective.end(),
        prompts.begin() + static_cast<std::ptrdiff_t>(p * prompt_len),
        prompts.begin() + static_cast<std::ptrdiff_t>((p + 1) * prompt_len));
    if (effective.empty()) {
      return absl::InvalidArgumentError("empty_prompt");
    }
    const int row_capacity =
        static_cast<int>(effective.size()) + max_tokens + 1;
    std::unique_ptr<KvCache> base = CreateKvCache(config_, row_capacity);
    if (base == nullptr) {
      return absl::InternalError("cannot_create_cache");
    }
    const int prefill_len = static_cast<int>(effective.size()) - 1;
    if (prefill_len > 0) {
      Prefill(model_.get(), effective.data(), prefill_len, base.get());
    }
    for (int s = 0; s < num_samples; ++s) {
      const int r = p * num_samples + s;
      StreamRow& row = stream_.rows[static_cast<std::size_t>(r)];
      stream_.cache->AppendSlot(r, *base);
      row.next = effective.back();
      row.active = true;
      if (!stop_ids.empty()) {
        row.stop =
            s < static_cast<int>(stop_ids.size()) ? stop_ids[s] : stop_id;
      } else {
        row.stop = stop_id;
      }
      stream_.active_rows.push_back(r);
    }
  }
  return absl::OkStatus();
}

absl::Status RlWorker::StreamStep(const std::vector<int>& forced,
                                  std::vector<int>* tokens,
                                  std::vector<int>* masks, int* active) {
  if (!stream_.active) return absl::FailedPreconditionError("no_stream");
  const int rows = static_cast<int>(stream_.rows.size());
  if (!forced.empty() && static_cast<int>(forced.size()) != rows) {
    return absl::InvalidArgumentError("forced_size_mismatch");
  }
  tokens->assign(static_cast<std::size_t>(rows), -1);
  masks->assign(static_cast<std::size_t>(rows), 0);
  int alive = 0;
  const int active_count = static_cast<int>(stream_.active_rows.size());
  stream_.input_tokens.resize(static_cast<std::size_t>(active_count));
  for (int j = 0; j < active_count; ++j) {
    const int r = stream_.active_rows[static_cast<std::size_t>(j)];
    stream_.input_tokens[static_cast<std::size_t>(j)] =
        stream_.rows[static_cast<std::size_t>(r)].next;
  }
  SampleTokensParams sample;
  sample.rows = active_count;
  sample.vocab_size = config_.vocab_size;
  sample.padded_vocab_size = config_.padded_vocab_size;
  sample.softcap = kDefaultLogitSoftcap;
  sample.temperature = stream_.temperature;
  sample.top_k = stream_.top_k;
  stream_.quantiles.resize(static_cast<std::size_t>(active_count));
  stream_.candidates.resize(static_cast<std::size_t>(active_count));
  for (int j = 0; j < active_count; ++j) {
    const int r = stream_.active_rows[static_cast<std::size_t>(j)];
    const int prompt = r / stream_.num_samples;
    const int sample_index = r % stream_.num_samples;
    const std::uint64_t seed = StreamMixSeed(
        StreamMixSeed(stream_.seed, prompt, 0), sample_index, stream_.step);
    stream_.quantiles[static_cast<std::size_t>(j)] = Rand(seed).NextFloat();
  }
  if (active_count > 0) {
    DecodeBatchSample(model_.get(), stream_.cache.get(),
                      stream_.input_tokens.data(), active_count, sample,
                      stream_.quantiles.data(), stream_.candidates.data());
  }
  for (int j = 0; j < active_count; ++j) {
    const int r = stream_.active_rows[static_cast<std::size_t>(j)];
    StreamRow& row = stream_.rows[static_cast<std::size_t>(r)];
    const int candidate = stream_.candidates[static_cast<std::size_t>(j)];
    if (candidate < 0) {
      row.active = false;
      continue;
    }
    int token = candidate;
    int mask = 1;
    if (!forced.empty() && forced[static_cast<std::size_t>(r)] >= 0) {
      token = forced[static_cast<std::size_t>(r)];
      mask = 0;
    }
    if (row.stop >= 0 && token == row.stop) {
      row.active = false;
      continue;
    }
    (*tokens)[static_cast<std::size_t>(r)] = token;
    (*masks)[static_cast<std::size_t>(r)] = mask;
    row.next = token;
    ++row.emitted;
    if (row.emitted >= stream_.max_tokens) {
      row.active = false;
    }
    if (row.active) ++alive;
  }
  int slot = 0;
  while (slot < static_cast<int>(stream_.active_rows.size())) {
    const int r = stream_.active_rows[static_cast<std::size_t>(slot)];
    if (stream_.rows[static_cast<std::size_t>(r)].active) {
      ++slot;
      continue;
    }
    const int last = static_cast<int>(stream_.active_rows.size()) - 1;
    if (slot != last) {
      stream_.cache->MoveSlot(slot, last);
      stream_.active_rows[static_cast<std::size_t>(slot)] =
          stream_.active_rows[static_cast<std::size_t>(last)];
    }
    stream_.active_rows.pop_back();
  }
  ++stream_.step;
  if (active != nullptr) *active = alive;
  return absl::OkStatus();
}

void RlWorker::StreamEnd() {
  stream_.active = false;
  stream_.rows.clear();
  stream_.active_rows.clear();
  stream_.cache.reset();
  stream_.step = 0;
}

absl::Status RlWorker::SaveCheckpoint(const std::string& path) {
  // The worker records the stage and the step it knows, so an RL checkpoint
  // says what produced it and a resumed run continues the schedule
  // (open decision O3).
  CheckpointSaveOptions options;
  options.stage = Stage::kRl;
  options.step = step_ > 0 ? static_cast<std::uint64_t>(step_) : 0;
  const absl::Status saved =
      Checkpointer::SaveModel(*model_, optimizer_.get(), options, path);
  if (saved.ok()) return absl::Status();
  const std::string reason(saved.message());
  return absl::InvalidArgumentError(
      reason.empty() ? "cannot write checkpoint " + path : reason);
}

int RlWorker::Serve(std::istream& in, std::ostream& out) {
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    Message message;
    if (!ParseMessage(line, &message)) {
      Emit(out, Error("error", "bad_message"));
      continue;
    }
    if (message.type == "quit") {
      Emit(out, "quit ok=1");
      break;
    }
    std::string response;
    try {
      if (message.type == "rollout") {
        response = HandleRollout(this, message);
      } else if (message.type == "stream_begin") {
        response = HandleStreamBegin(this, message);
      } else if (message.type == "stream_step") {
        response = HandleStreamStep(this, message);
      } else if (message.type == "stream_end") {
        response = HandleStreamEnd(this, message);
      } else if (message.type == "advantage") {
        response = HandleAdvantage(this, message);
      } else if (message.type == "save") {
        response = HandleSave(this, message);
      } else if (message.type == "ping") {
        response = "pong ok=1";
      } else {
        response = Error(message.type, "unknown_message");
      }
    } catch (const std::exception& error) {
      response = Error(message.type, error.what());
    }
    Emit(out, response);
  }
  return in.bad() ? 1 : 0;
}

}  // namespace nanochat
