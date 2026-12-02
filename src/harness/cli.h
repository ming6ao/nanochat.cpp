#ifndef NANOCHAT_SRC_CLI_H_
#define NANOCHAT_SRC_CLI_H_

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nanochat/config.h"

// Tiny, dependency-free help for the CLI entry points. It owns the shared
// `Config` flags, the comma-separated lists, and the one flag parser every
// subcommand of `nanochat_cli` registers its options with. A subcommand binds
// its flags in one place, beside the feature they configure, so the parsing
// rules cannot drift between commands.
//
// Text is `std::string_view` throughout, because every name and value here is
// read-only for the length of one call. A parameter that owns nothing does not
// own a `std::string`, and a reference parameter would build a temporary at
// every string-literal call site. The three exceptions are a `char**` argument
// list, which `main` fixes, and `EnvInt` and `EnvString`, which pass their name
// to `std::getenv` and so need a NUL-terminated C string.

namespace nanochat {
namespace cli {

// Parses a whole token, so trailing text is an error. `std::from_chars` needs
// no NUL terminator, reports overflow instead of clamping, and ignores the
// locale, which `std::strtof` does not.
inline bool ParseInt(std::string_view text, int* out) {
  if (text.empty()) return false;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

inline bool ParseFloat(std::string_view text, float* out) {
  if (text.empty()) return false;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

inline bool ParseU64(std::string_view text, std::uint64_t* out) {
  if (text.empty()) return false;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

inline std::vector<std::string> SplitCsv(std::string_view text) {
  std::vector<std::string> parts;
  std::string current;
  for (char c : text) {
    if (c == ',') {
      if (!current.empty()) parts.push_back(current);
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  if (!current.empty()) parts.push_back(current);
  return parts;
}

inline void AppendCsv(std::string_view text, std::vector<std::string>* out) {
  for (std::string& part : SplitCsv(text)) out->push_back(std::move(part));
}

// Reads an integer environment variable, returning `fallback` when it is unset
// or unparseable. The launcher sets the `NANOCHAT_*` variables in the style of
// `torchrun`.
//
// `name` stays a `const char*` because `std::getenv` takes a C string.
inline int EnvInt(const char* name, int fallback) {
  const char* value = std::getenv(name);
  int parsed = 0;
  if (value == nullptr || !ParseInt(value, &parsed)) return fallback;
  return parsed;
}

// Reads a string environment variable, returning `fallback` when it is unset.
// `name` stays a `const char*` for the same reason as in `EnvInt`.
inline std::string EnvString(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr) return fallback;
  return std::string(value);
}

// True when `flag` configures the shared model `Config`.
inline bool IsModelFlag(std::string_view flag);

// Applies one model flag. Returns false when the flag or its value is invalid.
inline bool ApplyModelFlag(std::string_view flag, std::string_view value,
                           Config* config) {
  if (config == nullptr) return false;
  if (flag == "--layers") return ParseInt(value, &config->num_layers);
  if (flag == "--heads") return ParseInt(value, &config->num_heads);
  if (flag == "--kv-heads") return ParseInt(value, &config->num_kv_heads);
  if (flag == "--hidden") return ParseInt(value, &config->hidden_dim);
  if (flag == "--seq") return ParseInt(value, &config->seq_len);
  if (flag == "--vocab") return ParseInt(value, &config->vocab_size);
  if (flag == "--padded-vocab") {
    return ParseInt(value, &config->padded_vocab_size);
  }
  if (flag == "--window-pattern") {
    config->window_pattern.assign(value);
    return true;
  }
  if (flag == "--rope-base") return ParseFloat(value, &config->rope_base);
  if (flag == "--value-embedding") {
    // A boolean field takes exactly `0` or `1`; any other word is an error, so
    // a stage cannot half-apply the field (B2).
    if (value == "1") {
      config->value_embedding = true;
      return true;
    }
    if (value == "0") {
      config->value_embedding = false;
      return true;
    }
    return false;
  }
  return false;
}

enum class FlagKind {
  kString,
  kInt,
  kFloat,
  kDouble,
  kU64,
  kSwitch,
  kSwitchOff,
  kModel,
  kValue,
  kAlias,
};

struct FlagSpec {
  std::string_view name;
  FlagKind kind;
  std::string_view value_name;
  std::string_view default_value;
  bool has_default;
  std::string_view help;
  std::string_view commands;
  std::string_view command_defaults;
  std::string_view alias_of;
};

#define NANOCHAT_FLAG(name, kind, value_name, default_value, has_default, \
                      help, commands, command_defaults)                   \
  {                                                                       \
    name, FlagKind::kind, value_name, default_value, has_default, help,   \
        commands, command_defaults, {}                                    \
  }
#define NANOCHAT_ALIAS(name, canonical, help, commands) \
  {name, FlagKind::kAlias, {}, {}, false, help, commands, {}, canonical}

// One row owns each flag's kind, default, help, and accepted commands. A
// command-specific default appears only when the existing commands differ.
inline constexpr FlagSpec kFlagSpecs[] = {
    NANOCHAT_FLAG("--preset", kValue, "NAME", {}, false,
                  "config preset (track3)", "train", {}),
    NANOCHAT_FLAG("--train-parquet", kValue, "GLOB", {}, false,
                  "training parquet files; repeatable and comma-separated",
                  "train eval", {}),
    NANOCHAT_FLAG("--val-parquet", kValue, "GLOB", {}, false,
                  "validation parquet files; repeatable and comma-separated",
                  "train eval", {}),
    NANOCHAT_FLAG("--tokenizer", kString, "PATH", {}, false,
                  "NCTOKEN1 tokenizer artifact", "train eval generate", {}),
    NANOCHAT_FLAG("--text-column", kString, "NAME", "text", true,
                  "parquet text column", "train eval", {}),
    NANOCHAT_FLAG("--tokenizer-threads", kInt, "N", "4", true,
                  "tokenizer worker count", "train eval", {}),
    NANOCHAT_FLAG("--buffer-docs", kInt, "N", "1000", true,
                  "encoded documents held in memory", "train eval", {}),
    // `--batch` describes different existing workloads in these commands.
    NANOCHAT_FLAG("--batch", kInt, "N", "8", true, "batch size",
                  "train eval sft eval_bench step_bench roofline",
                  "eval_bench=32,roofline=16"),
    NANOCHAT_FLAG("--grad-accum", kInt, "N", "1", true,
                  "micro-batches per optimizer step",
                  "train sft roofline step_bench", "sft=-1"),
    // The worker takes its iteration count from its fixture by default.
    NANOCHAT_FLAG("--num-iterations", kInt, "N", "100", true, "optimizer steps",
                  "train sft rl_worker", "rl_worker=0"),
    NANOCHAT_FLAG("--log-every", kInt, "N", "1", true, "log cadence", "train",
                  {}),
    NANOCHAT_FLAG("--eval-every", kInt, "N", "0", true,
                  "evaluation cadence; 0 disables evaluation", "train sft",
                  "sft=200"),
    NANOCHAT_FLAG("--save-every", kInt, "N", "0", true,
                  "checkpoint cadence; 0 disables periodic saves", "train", {}),
    NANOCHAT_FLAG("--eval-steps", kInt, "N", "8", true,
                  "validation batches per evaluation", "train", {}),
    NANOCHAT_FLAG("--seed", kU64, "N", "42", true, "random seed",
                  "train eval generate score sft eval_bench step_bench", {}),
    NANOCHAT_FLAG("--checkpoint", kString, "PATH", {}, false, "checkpoint path",
                  "train sft rl_worker", {}),
    NANOCHAT_FLAG("--resume", kString, "PATH", {}, false,
                  "checkpoint to resume", "train sft", {}),
    NANOCHAT_FLAG("--log", kString, "PATH", {}, false, "run log path", "train",
                  {}),
    // The roofline command names the reference device; run commands leave the
    // device name empty unless the operator supplies it.
    NANOCHAT_FLAG("--device", kString, "NAME", {}, true,
                  "device name for the report", "train sft roofline",
                  "roofline=h100"),
    NANOCHAT_FLAG("--hw-check", kValue, "MODE", "auto", true,
                  "startup correctness gate: auto, on, or off", "train", {}),
    NANOCHAT_FLAG("--rank", kInt, "N", "0", true, "data-parallel rank", "train",
                  {}),
    NANOCHAT_FLAG("--world-size", kInt, "N", "1", true,
                  "data-parallel group size", "train", {}),
    NANOCHAT_FLAG("--master", kString, "HOST", "127.0.0.1", true,
                  "rank zero host for gradient sync", "train", {}),
    NANOCHAT_FLAG("--port", kInt, "N", "29500", true,
                  "rank zero port for gradient sync", "train", {}),
    NANOCHAT_FLAG("--embedding-lr", kFloat, "F", "0.2", true,
                  "embedding learning rate", "train rl_worker", {}),
    NANOCHAT_FLAG("--unembedding-lr", kFloat, "F", "0.004", true,
                  "unembedding learning rate", "train rl_worker", {}),
    NANOCHAT_FLAG("--matrix-lr", kFloat, "F", "0.02", true,
                  "matrix learning rate", "train rl_worker", {}),
    NANOCHAT_FLAG("--scalar-lr", kFloat, "F", "0.5", true,
                  "scalar learning rate", "train rl_worker", {}),
    NANOCHAT_FLAG("--weight-decay", kFloat, "F", "0", true,
                  "optimizer weight decay", "train rl_worker", {}),
    NANOCHAT_FLAG("--muon-ns-steps", kValue, "N", "5", true,
                  "Muon Newton-Schulz iteration count",
                  "train rl_worker roofline", {}),
    NANOCHAT_FLAG("--muon-beta2", kFloat, "F", "0.9", true,
                  "Muon second-moment coefficient", "train rl_worker", {}),
    NANOCHAT_FLAG("--adam-eps", kFloat, "F", "1e-10", true, "AdamW epsilon",
                  "train rl_worker", {}),
    NANOCHAT_FLAG("--clip", kFloat, "F", "1", true,
                  "global gradient norm clip; 0 disables", "train rl_worker",
                  {}),
    NANOCHAT_FLAG("--warmup-steps", kInt, "N", "0", true,
                  "learning-rate warmup steps", "train rl_worker", {}),
    NANOCHAT_FLAG("--warmdown-ratio", kFloat, "F", "0.65", true,
                  "fraction of the run spent warming down", "train rl_worker",
                  {}),
    NANOCHAT_FLAG("--final-lr-frac", kFloat, "F", "0", true,
                  "learning-rate fraction at the end", "train rl_worker", {}),
    NANOCHAT_FLAG("--weight-decay-base", kFloat, "F", "0", true,
                  "base weight-decay value", "train rl_worker", {}),
    NANOCHAT_FLAG("--muon-momentum-warmup-steps", kFloat, "N", "400", true,
                  "Muon momentum warmup steps", "train rl_worker", {}),
    NANOCHAT_FLAG("--muon-momentum-start", kFloat, "F", "0.85", true,
                  "starting Muon momentum", "train rl_worker", {}),
    NANOCHAT_FLAG("--muon-momentum-peak", kFloat, "F", "0.97", true,
                  "peak Muon momentum", "train rl_worker", {}),
    NANOCHAT_FLAG("--muon-momentum-final", kFloat, "F", "0.9", true,
                  "final Muon momentum", "train rl_worker", {}),
    NANOCHAT_FLAG("--steps", kValue, "N", "8", true, "batches to evaluate",
                  "eval rl_worker", "rl_worker=0"),
    NANOCHAT_FLAG("--split-tokens", kInt, "N", "-1", true,
                  "tokens per split; overrides steps", "eval", {}),
    NANOCHAT_FLAG("--model", kString, "PATH", {}, false, "checkpoint to load",
                  "eval generate score", {}),
    NANOCHAT_FLAG("--prompt", kValue, "TEXT", {}, false,
                  "text prompt; requires a tokenizer", "generate", {}),
    NANOCHAT_FLAG("--text-file", kString, "PATH", {}, false,
                  "read the text prompt from a file", "generate", {}),
    NANOCHAT_FLAG("--tokens", kValue, "VALUE", {}, true,
                  "token count or prompt token ids", "generate roofline",
                  "roofline=5840000000"),
    NANOCHAT_FLAG("--prompt-file", kString, "PATH", {}, false,
                  "read prompt token ids from a file", "generate", {}),
    NANOCHAT_FLAG("--max-tokens", kInt, "N", "16", true,
                  "number of tokens to generate", "generate", {}),
    NANOCHAT_FLAG("--num-samples", kInt, "N", "1", true,
                  "number of rows to sample", "generate", {}),
    NANOCHAT_FLAG("--stop-id", kInt, "N", "-1", true,
                  "terminal token id; -1 selects the tokenizer default",
                  "generate", {}),
    NANOCHAT_FLAG("--bos-id", kInt, "N", "-1", true,
                  "beginning token id; -1 selects the tokenizer default",
                  "generate", {}),
    NANOCHAT_FLAG("--top-k", kInt, "N", "0", true, "top-k filter; 0 disables",
                  "generate", {}),
    NANOCHAT_FLAG("--temperature", kFloat, "F", "1", true,
                  "sampling temperature; 0 selects greedy sampling", "generate",
                  {}),
    NANOCHAT_FLAG("--out", kString, "PATH", {}, false, "output path",
                  "generate score rl_step rl_worker", {}),
    NANOCHAT_FLAG("--save", kString, "PATH", {}, false,
                  "checkpoint path on worker exit", "rl_worker", {}),
    NANOCHAT_FLAG("--fixture", kString, "PATH", {}, false, "input fixture path",
                  "score rl_step rl_worker", {}),
    NANOCHAT_ALIAS("--in", "--fixture", "alias for --fixture", "score rl_step"),
    NANOCHAT_ALIAS("--input", "--fixture", "alias for --fixture",
                   "score rl_step"),
    NANOCHAT_ALIAS("--output", "--out", "alias for --out", "score rl_step"),
    NANOCHAT_FLAG("--rows", kString, "PATH", {}, false, "packed SFT rows",
                  "sft", {}),
    NANOCHAT_FLAG("--warm-start", kString, "PATH", {}, false,
                  "base checkpoint for a fresh SFT run", "sft", {}),
    NANOCHAT_FLAG("--val-rows", kString, "PATH", {}, false,
                  "packed validation rows", "sft", {}),
    NANOCHAT_FLAG("--token-bytes", kString, "PATH", {}, false,
                  "little-endian int32 token byte lengths", "sft", {}),
    NANOCHAT_FLAG("--eval-tokens", kInt, "N", "20971520", true,
                  "token budget for one validation pass", "sft", {}),
    NANOCHAT_FLAG("--chatcore-every", kInt, "N", "200", true,
                  "ChatCORE report cadence; 0 disables", "sft", {}),
    NANOCHAT_FLAG("--list-devices", kSwitch, {}, "false", true,
                  "print declared device names and exit", "roofline", {}),
    NANOCHAT_FLAG("--json", kSwitch, {}, "false", true, "write a JSON report",
                  "roofline eval_bench step_bench", {}),
    NANOCHAT_FLAG("--reference-copies", kSwitchOff, {}, "true", true,
                  "model reference per-step weight copies", "roofline", {}),
    NANOCHAT_FLAG("--precision", kString, "P", "auto", true,
                  "fp32, bf16, fp8, or auto", "roofline", {}),
    NANOCHAT_FLAG("--devices", kInt, "N", "1", true, "data-parallel world size",
                  "roofline", {}),
    NANOCHAT_FLAG("--link-gbps", kValue, "N", "0", true,
                  "per-rank link bandwidth in gigabits per second", "roofline",
                  {}),
    NANOCHAT_FLAG("--latency-us", kValue, "N", "0", true,
                  "link latency in microseconds", "roofline", {}),
    NANOCHAT_FLAG("--overlap", kDouble, "F", "0", true,
                  "fraction of sync hidden by backward", "roofline", {}),
    NANOCHAT_FLAG("--iters", kInt, "N", "10", true, "timed forwards",
                  "eval_bench step_bench", {}),
    NANOCHAT_FLAG("--warmup", kInt, "N", "3", true, "warm-up forwards",
                  "eval_bench step_bench", {}),
    // These overrides preserve roofline's measured throughput shape.
    NANOCHAT_FLAG("--layers", kModel, "N", "12", true, "model layer count",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=20"),
    NANOCHAT_FLAG("--heads", kModel, "N", "6", true, "query head count",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=10"),
    NANOCHAT_FLAG("--kv-heads", kModel, "N", "6", true, "key/value head count",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=5"),
    NANOCHAT_FLAG("--hidden", kModel, "N", "768", true, "hidden width",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=1280"),
    NANOCHAT_FLAG("--seq", kModel, "N", "2048", true, "sequence length",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=1024"),
    NANOCHAT_FLAG("--vocab", kModel, "N", "32768", true, "vocabulary size",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  {}),
    NANOCHAT_FLAG("--padded-vocab", kModel, "N", "32768", true,
                  "padded vocabulary size",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  {}),
    NANOCHAT_FLAG("--window-pattern", kModel, "VALUE", "SSSL", true,
                  "attention window pattern",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  "roofline=SSL"),
    NANOCHAT_FLAG("--rope-base", kModel, "F", "100000", true,
                  "rotary position base",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  {}),
    NANOCHAT_FLAG("--value-embedding", kModel, "0|1", "1", true,
                  "enable value embeddings",
                  "train eval generate score sft rl_worker roofline eval_bench "
                  "step_bench",
                  {}),
};
#undef NANOCHAT_ALIAS
#undef NANOCHAT_FLAG

inline bool IsModelFlag(std::string_view flag) {
  for (const FlagSpec& spec : kFlagSpecs) {
    if (spec.name == flag) return spec.kind == FlagKind::kModel;
  }
  return false;
}

// The one declaration for every flag name, including aliases.
const FlagSpec* FlagSpecs(std::size_t* count);
std::string_view DefaultFor(const FlagSpec& spec, std::string_view command);
bool HasCommand(const FlagSpec& spec, std::string_view command);
std::string RenderUsage(std::string_view command);

// Parses a subcommand's options into the fields the caller binds.
//
// One `nanochat_cli` binary runs many subcommands, so the parse rules live here
// once instead of in one loop per command. A command binds its targets with
// `Add*`; `Parse` builds the entries from the shared flag table. Both
// `--flag value` and `--flag=value` are accepted.
//
// A flag that cannot be parsed is an error. A bad value stops the run.
class FlagParser {
 public:
  // `program` prefixes diagnostics. `command` selects rows from the flag table.
  explicit FlagParser(std::string_view program);
  FlagParser(std::string_view program, std::string_view command);
  FlagParser(const FlagParser&) = delete;
  FlagParser& operator=(const FlagParser&) = delete;

  void AddString(std::string_view name, std::string* target);
  void AddInt(std::string_view name, int* target);
  void AddFloat(std::string_view name, float* target);
  void AddDouble(std::string_view name, double* target);
  void AddU64(std::string_view name, std::uint64_t* target);
  // A bare switch that sets the target to `true`.
  void AddSwitch(std::string_view name, bool* target);
  // A bare switch that sets the target to `false`.
  void AddSwitchOff(std::string_view name, bool* target);
  // A second spelling of a flag that is already registered. Register the
  // canonical flag first: the alias copies the kind, the target, and the
  // handler that the canonical flag bound.
  void AddAlias(std::string_view name, std::string_view canonical);
  // The ten model flags `ApplyModelFlag` handles, bound to `config`.
  void AddModelFlags(Config* config);
  // A flag that needs its own logic, such as a preset or an enumerated word.
  // It runs at the flag's position in the argument list, so later flags still
  // override an earlier one and the order on the command line is what wins.
  // Returns false when a command-line value is invalid. The optional default
  // handler applies the table default without weakening per-value validation.
  void AddValue(
      std::string_view name,
      std::function<bool(std::string_view value)> handler,
      std::function<bool(std::string_view value)> default_handler = {});

  // Applies `argv[1..argc)`.
  //
  // Returns -1 when every flag was applied, so the caller continues. Otherwise
  // returns the process exit status: 0 after `-h`, and 2 after a bad flag.
  int Parse(int argc, char** argv);

  // True when `name` was applied, so a command can react to one flag after the
  // parse. `name` is the canonical spelling.
  bool Saw(std::string_view name) const;

 private:
  // One bound flag. The parser holds no ownership of any target. The two names
  // are owned strings, because `entries_` reallocates and a view into a short
  // string would dangle when the small-string buffer moves.
  struct Entry {
    std::string name;       // the spelling on the command line
    std::string canonical;  // the spelling `Saw` and `ApplyModelFlag` use
    FlagKind kind = FlagKind::kString;
    void* target = nullptr;
    std::function<bool(std::string_view value)> handler;  // for `kValue`
    std::function<bool(std::string_view value)> default_handler;
  };

  const Entry* Find(std::string_view name) const;
  void Bind(std::string_view name, FlagKind kind, void* target);
  bool BuildEntries();
  bool Initialize(const Entry& entry, const FlagSpec& spec);
  bool Apply(const Entry& entry, std::string_view value);
  bool NeedsValue(FlagKind kind) const;

  std::string program_;
  std::string command_;
  std::vector<Entry> bindings_;
  std::vector<Entry> entries_;
  // Owned, for the same reallocation reason as `Entry::name`.
  std::vector<std::string> seen_;
};

}  // namespace cli
}  // namespace nanochat

#endif  // NANOCHAT_SRC_CLI_H_
