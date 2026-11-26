// The flag parser of `nanochat_cli` (src/cli.h).
//
// One binary runs every stage command, so this parser is on the path of every
// command line the launcher builds. The test pins the rules the nine old flag
// loops implemented separately: both spellings of a flag, the aliases, the
// shared model flags, the bare switches, and the exit status of every failure.

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli.h"

namespace {

int g_failures = 0;

void Fail(const std::string& message) {
  std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  ++g_failures;
}

void ExpectTrue(bool value, const char* what) {
  if (!value) Fail(std::string("expected true: ") + what);
}

void ExpectInt(int actual, int expected, const char* what) {
  if (actual != expected) {
    Fail(std::string(what) + ": expected " + std::to_string(expected) +
         ", got " + std::to_string(actual));
  }
}

void ExpectStatus(int actual, int expected, const char* what) {
  if (actual != expected) {
    Fail(std::string(what) + ": expected status " + std::to_string(expected) +
         ", got " + std::to_string(actual));
  }
}

// Builds the argument vector the parser reads. `argv[0]` is the program name.
std::vector<std::string> g_storage;

std::vector<char*> Args(std::initializer_list<const char*> tokens) {
  g_storage.clear();
  g_storage.emplace_back("nanochat_cli");
  for (const char* token : tokens) g_storage.emplace_back(token);
  std::vector<char*> argv;
  for (std::string& token : g_storage) argv.push_back(token.data());
  return argv;
}

int Parse(nanochat::cli::FlagParser* flags,
          std::initializer_list<const char*> tokens) {
  std::vector<char*> argv = Args(tokens);
  return flags->Parse(static_cast<int>(argv.size()), argv.data());
}

// The space-separated spelling takes the next argument.
void TestSpaceSpelling() {
  int batch = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddInt("--batch", &batch);
  ExpectStatus(Parse(&flags, {"--batch", "7"}), -1, "space spelling");
  ExpectInt(batch, 7, "space spelling value");
}

// The planner uses the `--flag=value` spelling, so the parser takes both.
void TestEqualsSpelling() {
  int seq = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddInt("--seq", &seq);
  ExpectStatus(Parse(&flags, {"--seq=32"}), -1, "equals spelling");
  ExpectInt(seq, 32, "equals spelling value");
}

// A negative number is a value, not the next flag.
void TestNegativeValue() {
  int rank = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddInt("--rank", &rank);
  ExpectStatus(Parse(&flags, {"--rank", "-1"}), -1, "negative value");
  ExpectInt(rank, -1, "negative value");
}

void TestStringAndU64() {
  std::string path;
  std::uint64_t seed = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddString("--log", &path);
  flags.AddU64("--seed", &seed);
  ExpectStatus(Parse(&flags, {"--log", "run.log", "--seed", "42"}), -1,
               "string and u64");
  ExpectTrue(path == "run.log", "string value");
  ExpectTrue(seed == 42, "u64 value");
}

// `--input` is a second spelling of `--in`, which two commands accept.
void TestAlias() {
  std::string input;
  nanochat::cli::FlagParser flags("test");
  flags.AddString("--in", &input);
  flags.AddAlias("--input", "--in");
  ExpectStatus(Parse(&flags, {"--input", "fixture.bin"}), -1, "alias");
  ExpectTrue(input == "fixture.bin", "alias value");
  ExpectTrue(flags.Saw("--in"), "alias records the canonical name");
}

// The ten model flags come from `ApplyModelFlag`, so they bind the same way in
// every command that declares them.
void TestModelFlags() {
  nanochat::Config config;
  nanochat::cli::FlagParser flags("test");
  flags.AddModelFlags(&config);
  ExpectStatus(
      Parse(&flags, {"--layers", "4", "--hidden", "64", "--window-pattern",
                     "SSL", "--value-embedding", "1"}),
      -1, "model flags");
  ExpectInt(config.num_layers, 4, "model flag --layers");
  ExpectInt(config.hidden_dim, 64, "model flag --hidden");
  ExpectTrue(config.window_pattern == "SSL", "model flag --window-pattern");
  ExpectTrue(config.value_embedding, "model flag --value-embedding");
  ExpectTrue(flags.Saw("--layers"), "model flag is recorded as seen");
}

// A bare switch takes no value, and `--reference-copies` clears a flag.
void TestSwitches() {
  bool json = false;
  bool transposed = true;
  nanochat::cli::FlagParser flags("test");
  flags.AddSwitch("--json", &json);
  flags.AddSwitchOff("--reference-copies", &transposed);
  ExpectStatus(Parse(&flags, {"--json", "--reference-copies"}), -1, "switches");
  ExpectTrue(json, "--json sets the flag");
  ExpectTrue(!transposed, "--reference-copies clears the flag");
}

// A switch rejects an attached value instead of ignoring it.
void TestSwitchRejectsValue() {
  bool json = false;
  nanochat::cli::FlagParser flags("test");
  flags.AddSwitch("--json", &json);
  ExpectStatus(Parse(&flags, {"--json=1"}), 2, "switch with a value");
}

// A custom handler runs at its position, so the command line order wins.
void TestOrderedHandler() {
  int value = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddInt("--value", &value);
  flags.AddValue("--reset", [&value](std::string_view text) {
    value = nanochat::cli::ParseInt(text, &value) ? value : -1;
    return true;
  });
  // The reset comes last, so it wins.
  ExpectStatus(Parse(&flags, {"--value", "5", "--reset", "100"}), -1,
               "ordered");
  ExpectInt(value, 100, "later flag wins");
  // The reset comes first, so the later bind wins.
  ExpectStatus(Parse(&flags, {"--reset", "100", "--value", "5"}), -1,
               "ordered");
  ExpectInt(value, 5, "later bind wins");
}

// A handler that rejects its value stops the parse.
void TestHandlerRejects() {
  nanochat::cli::FlagParser flags("test");
  flags.AddValue("--hw-check", [](std::string_view value) {
    return std::string(value) == "auto" || std::string(value) == "off";
  });
  ExpectStatus(Parse(&flags, {"--hw-check", "off"}), -1, "accepted handler");
  ExpectStatus(Parse(&flags, {"--hw-check", "maybe"}), 2, "rejected handler");
}

// Every failure returns the process status the caller passes to `return`.
void TestFailures() {
  int batch = 0;
  nanochat::cli::FlagParser flags("test");
  flags.AddInt("--batch", &batch);
  ExpectStatus(Parse(&flags, {}), -1, "no arguments parses");
  ExpectStatus(Parse(&flags, {"--batch", "notanumber"}), 2, "bad value");
  ExpectStatus(Parse(&flags, {"--batch"}), 2, "missing value");
  ExpectStatus(Parse(&flags, {"--unknown", "1"}), 2, "unknown flag");
  // A bad value must not write a partial result into the target.
  batch = 9;
  Parse(&flags, {"--batch", "notanumber"});
  ExpectInt(batch, 9, "a failed parse leaves the target unchanged");
}

// `-h` and `--help` stop the parse and return 0.
void TestHelp() {
  nanochat::cli::FlagParser flags("test");
  ExpectStatus(Parse(&flags, {"-h"}), 0, "-h");
  ExpectStatus(Parse(&flags, {"--help"}), 0, "--help");
  ExpectStatus(Parse(&flags, {"--help", "--bad"}), 0, "help stops the parse");
}

struct TestBinding {
  nanochat::cli::FlagKind kind;
  void* target;
  std::string* custom_value;
};

struct TestTargets {
  std::deque<std::unique_ptr<std::string>> strings;
  std::deque<std::unique_ptr<int>> ints;
  std::deque<std::unique_ptr<float>> floats;
  std::deque<std::unique_ptr<double>> doubles;
  std::deque<std::unique_ptr<std::uint64_t>> u64s;
  std::deque<std::unique_ptr<bool>> switches;
  std::deque<std::unique_ptr<std::string>> custom_values;
  nanochat::Config model_config;
  std::vector<std::pair<std::string_view, TestBinding>> bindings;
};

std::vector<char*> ArgsFrom(std::vector<std::string>* storage) {
  std::vector<char*> argv;
  for (std::string& token : *storage) argv.push_back(token.data());
  return argv;
}

TestBinding* FindBinding(TestTargets* targets, std::string_view name) {
  for (auto& binding : targets->bindings) {
    if (binding.first == name) return &binding.second;
  }
  return nullptr;
}

void BindFlagTableForTest(
    std::string_view command, nanochat::cli::FlagParser* flags,
    TestTargets* targets, std::string_view override_value_flag = {},
    std::function<bool(std::string_view)> override_handler = {},
    std::function<bool(std::string_view)> override_default_handler = {}) {
  using nanochat::cli::FlagKind;
  std::size_t count = 0;
  const nanochat::cli::FlagSpec* specs = nanochat::cli::FlagSpecs(&count);
  bool model_flags_added = false;
  for (std::size_t i = 0; i < count; ++i) {
    const nanochat::cli::FlagSpec& spec = specs[i];
    if (!nanochat::cli::HasCommand(spec, command) ||
        spec.kind == FlagKind::kAlias) {
      continue;
    }
    TestBinding binding{spec.kind, nullptr, nullptr};
    switch (spec.kind) {
      case FlagKind::kString:
        targets->strings.push_back(std::make_unique<std::string>());
        binding.target = targets->strings.back().get();
        flags->AddString(spec.name, static_cast<std::string*>(binding.target));
        break;
      case FlagKind::kInt:
        targets->ints.push_back(std::make_unique<int>());
        binding.target = targets->ints.back().get();
        flags->AddInt(spec.name, static_cast<int*>(binding.target));
        break;
      case FlagKind::kFloat:
        targets->floats.push_back(std::make_unique<float>());
        binding.target = targets->floats.back().get();
        flags->AddFloat(spec.name, static_cast<float*>(binding.target));
        break;
      case FlagKind::kDouble:
        targets->doubles.push_back(std::make_unique<double>());
        binding.target = targets->doubles.back().get();
        flags->AddDouble(spec.name, static_cast<double*>(binding.target));
        break;
      case FlagKind::kU64:
        targets->u64s.push_back(std::make_unique<std::uint64_t>());
        binding.target = targets->u64s.back().get();
        flags->AddU64(spec.name, static_cast<std::uint64_t*>(binding.target));
        break;
      case FlagKind::kSwitch:
      case FlagKind::kSwitchOff:
        targets->switches.push_back(std::make_unique<bool>());
        binding.target = targets->switches.back().get();
        if (spec.kind == FlagKind::kSwitch) {
          flags->AddSwitch(spec.name, static_cast<bool*>(binding.target));
        } else {
          flags->AddSwitchOff(spec.name, static_cast<bool*>(binding.target));
        }
        break;
      case FlagKind::kModel:
        if (!model_flags_added) {
          flags->AddModelFlags(&targets->model_config);
          model_flags_added = true;
        }
        binding.target = &targets->model_config;
        break;
      case FlagKind::kValue: {
        targets->custom_values.push_back(std::make_unique<std::string>());
        binding.custom_value = targets->custom_values.back().get();
        std::function<bool(std::string_view)> handler =
            [value = binding.custom_value](std::string_view text) {
              value->assign(text);
              return true;
            };
        std::function<bool(std::string_view)> default_handler = handler;
        if (spec.name == override_value_flag) {
          if (override_handler) handler = override_handler;
          if (override_default_handler) {
            default_handler = override_default_handler;
          } else {
            default_handler = handler;
          }
        }
        flags->AddValue(spec.name, std::move(handler),
                        std::move(default_handler));
        break;
      }
      case FlagKind::kAlias:
        break;
    }
    targets->bindings.emplace_back(spec.name, binding);
  }
}

void CheckFlagDefault(const nanochat::cli::FlagSpec& spec,
                      std::string_view command, const TestBinding& binding) {
  using nanochat::cli::FlagKind;
  const std::string_view value =
      spec.has_default ? nanochat::cli::DefaultFor(spec, command) : "";
  switch (spec.kind) {
    case FlagKind::kString:
      ExpectTrue(*static_cast<std::string*>(binding.target) == value,
                 std::string(spec.name).c_str());
      return;
    case FlagKind::kInt: {
      int expected = 0;
      if (spec.has_default) nanochat::cli::ParseInt(value, &expected);
      ExpectInt(*static_cast<int*>(binding.target), expected,
                std::string(spec.name).c_str());
      return;
    }
    case FlagKind::kFloat: {
      float expected = 0.0f;
      if (spec.has_default) nanochat::cli::ParseFloat(value, &expected);
      ExpectTrue(*static_cast<float*>(binding.target) == expected,
                 std::string(spec.name).c_str());
      return;
    }
    case FlagKind::kDouble: {
      double expected = 0.0;
      if (spec.has_default) {
        const auto parsed = std::from_chars(
            value.data(), value.data() + value.size(), expected);
        ExpectTrue(parsed.ec == std::errc(), spec.name.data());
      }
      ExpectTrue(*static_cast<double*>(binding.target) == expected,
                 std::string(spec.name).c_str());
      return;
    }
    case FlagKind::kU64: {
      std::uint64_t expected = 0;
      if (spec.has_default) nanochat::cli::ParseU64(value, &expected);
      ExpectTrue(*static_cast<std::uint64_t*>(binding.target) == expected,
                 std::string(spec.name).c_str());
      return;
    }
    case FlagKind::kSwitch:
    case FlagKind::kSwitchOff: {
      const bool expected = spec.has_default && value == "true";
      ExpectTrue(*static_cast<bool*>(binding.target) == expected,
                 std::string(spec.name).c_str());
      return;
    }
    case FlagKind::kModel:
    case FlagKind::kAlias:
      return;
    case FlagKind::kValue:
      if (spec.has_default) {
        ExpectTrue(*binding.custom_value == value,
                   std::string(spec.name).c_str());
      }
      return;
  }
}

struct ExpectedDefault {
  std::string_view flag;
  std::string_view command;
  std::string_view value;
  bool has_default;
};

#define DEFAULT(flag, value) {flag, {}, value, true}
#define NO_DEFAULT(flag) {flag, {}, {}, false}
#define COMMAND_DEFAULT(flag, command, value) {flag, command, value, true}
constexpr ExpectedDefault kExpectedDefaults[] = {
    NO_DEFAULT("--preset"),
    NO_DEFAULT("--train-parquet"),
    NO_DEFAULT("--val-parquet"),
    NO_DEFAULT("--tokenizer"),
    DEFAULT("--text-column", "text"),
    DEFAULT("--tokenizer-threads", "4"),
    DEFAULT("--buffer-docs", "1000"),
    DEFAULT("--batch", "8"),
    COMMAND_DEFAULT("--batch", "eval_bench", "32"),
    COMMAND_DEFAULT("--batch", "roofline", "16"),
    DEFAULT("--grad-accum", "1"),
    COMMAND_DEFAULT("--grad-accum", "sft", "-1"),
    DEFAULT("--num-iterations", "100"),
    COMMAND_DEFAULT("--num-iterations", "rl_worker", "0"),
    DEFAULT("--log-every", "1"),
    DEFAULT("--eval-every", "0"),
    COMMAND_DEFAULT("--eval-every", "sft", "200"),
    DEFAULT("--save-every", "0"),
    DEFAULT("--eval-steps", "8"),
    DEFAULT("--seed", "42"),
    NO_DEFAULT("--checkpoint"),
    NO_DEFAULT("--resume"),
    NO_DEFAULT("--log"),
    DEFAULT("--device", ""),
    COMMAND_DEFAULT("--device", "roofline", "h100"),
    DEFAULT("--hw-check", "auto"),
    DEFAULT("--rank", "0"),
    DEFAULT("--world-size", "1"),
    DEFAULT("--master", "127.0.0.1"),
    DEFAULT("--port", "29500"),
    DEFAULT("--embedding-lr", "0.2"),
    DEFAULT("--unembedding-lr", "0.004"),
    DEFAULT("--matrix-lr", "0.02"),
    DEFAULT("--scalar-lr", "0.5"),
    DEFAULT("--weight-decay", "0"),
    DEFAULT("--muon-ns-steps", "5"),
    DEFAULT("--muon-beta2", "0.9"),
    DEFAULT("--adam-eps", "1e-10"),
    DEFAULT("--clip", "1"),
    DEFAULT("--warmup-steps", "0"),
    DEFAULT("--warmdown-ratio", "0.65"),
    DEFAULT("--final-lr-frac", "0"),
    DEFAULT("--weight-decay-base", "0"),
    DEFAULT("--muon-momentum-warmup-steps", "400"),
    DEFAULT("--muon-momentum-start", "0.85"),
    DEFAULT("--muon-momentum-peak", "0.97"),
    DEFAULT("--muon-momentum-final", "0.9"),
    DEFAULT("--steps", "8"),
    COMMAND_DEFAULT("--steps", "rl_worker", "0"),
    DEFAULT("--split-tokens", "-1"),
    NO_DEFAULT("--model"),
    NO_DEFAULT("--prompt"),
    NO_DEFAULT("--text-file"),
    DEFAULT("--tokens", ""),
    COMMAND_DEFAULT("--tokens", "roofline", "5840000000"),
    NO_DEFAULT("--prompt-file"),
    DEFAULT("--max-tokens", "16"),
    DEFAULT("--num-samples", "1"),
    DEFAULT("--stop-id", "-1"),
    DEFAULT("--bos-id", "-1"),
    DEFAULT("--top-k", "0"),
    DEFAULT("--temperature", "1"),
    NO_DEFAULT("--out"),
    NO_DEFAULT("--save"),
    NO_DEFAULT("--fixture"),
    NO_DEFAULT("--in"),
    NO_DEFAULT("--input"),
    NO_DEFAULT("--output"),
    NO_DEFAULT("--rows"),
    NO_DEFAULT("--warm-start"),
    NO_DEFAULT("--val-rows"),
    NO_DEFAULT("--token-bytes"),
    DEFAULT("--eval-tokens", "20971520"),
    DEFAULT("--chatcore-every", "200"),
    DEFAULT("--list-devices", "false"),
    DEFAULT("--json", "false"),
    DEFAULT("--reference-copies", "true"),
    DEFAULT("--precision", "auto"),
    DEFAULT("--devices", "1"),
    DEFAULT("--link-gbps", "0"),
    DEFAULT("--latency-us", "0"),
    DEFAULT("--overlap", "0"),
    DEFAULT("--iters", "10"),
    DEFAULT("--warmup", "3"),
    DEFAULT("--layers", "12"),
    COMMAND_DEFAULT("--layers", "roofline", "20"),
    DEFAULT("--heads", "6"),
    COMMAND_DEFAULT("--heads", "roofline", "10"),
    DEFAULT("--kv-heads", "6"),
    COMMAND_DEFAULT("--kv-heads", "roofline", "5"),
    DEFAULT("--hidden", "768"),
    COMMAND_DEFAULT("--hidden", "roofline", "1280"),
    DEFAULT("--seq", "2048"),
    COMMAND_DEFAULT("--seq", "roofline", "1024"),
    DEFAULT("--vocab", "32768"),
    DEFAULT("--padded-vocab", "32768"),
    DEFAULT("--window-pattern", "SSSL"),
    COMMAND_DEFAULT("--window-pattern", "roofline", "SSL"),
    DEFAULT("--rope-base", "100000"),
    DEFAULT("--value-embedding", "1"),
};
#undef COMMAND_DEFAULT
#undef NO_DEFAULT
#undef DEFAULT

const ExpectedDefault* FindExpectedDefault(std::string_view flag,
                                           std::string_view command) {
  const ExpectedDefault* shared = nullptr;
  for (const ExpectedDefault& expected : kExpectedDefaults) {
    if (expected.flag != flag) continue;
    if (expected.command == command) return &expected;
    if (expected.command.empty()) shared = &expected;
  }
  return shared;
}

std::string DescribeDefault(bool has_default, std::string_view value) {
  if (!has_default) return "none";
  if (value.empty()) return "<empty>";
  return std::string(value);
}

void CheckExpectedDefault(const nanochat::cli::FlagSpec& spec,
                          std::string_view command) {
  const ExpectedDefault* expected = FindExpectedDefault(spec.name, command);
  if (expected == nullptr) {
    Fail(std::string(command) + " has no literal default expectation for " +
         std::string(spec.name));
    return;
  }
  const std::string_view actual_value =
      spec.has_default ? nanochat::cli::DefaultFor(spec, command)
                       : std::string_view{};
  if (spec.has_default != expected->has_default ||
      actual_value != expected->value) {
    Fail("default for " + std::string(command) + " " + std::string(spec.name) +
         " is " + DescribeDefault(spec.has_default, actual_value) +
         ", expected " +
         DescribeDefault(expected->has_default, expected->value));
  }
}

struct ExpectedModelDefaults {
  std::string_view command;
  int layers;
  int heads;
  int kv_heads;
  int hidden;
  int seq;
  int vocab;
  int padded_vocab;
  float rope_base;
  std::string_view window_pattern;
  bool value_embedding;
};

constexpr ExpectedModelDefaults kExpectedModelDefaults[] = {
    {"train", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"eval", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"generate", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"score", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"sft", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"rl_worker", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
    {"roofline", 20, 10, 5, 1280, 1024, 32768, 32768, 100000.0f, "SSL", true},
    {"eval_bench", 12, 6, 6, 768, 2048, 32768, 32768, 100000.0f, "SSSL", true},
};

const ExpectedModelDefaults* FindExpectedModelDefaults(
    std::string_view command) {
  for (const ExpectedModelDefaults& expected : kExpectedModelDefaults) {
    if (expected.command == command) return &expected;
  }
  return nullptr;
}

void CheckModelDefaults(const nanochat::Config& actual,
                        std::string_view command) {
  const ExpectedModelDefaults* expected = FindExpectedModelDefaults(command);
  if (expected == nullptr) {
    Fail(std::string(command) + " has model flags but no literal expectations");
    return;
  }
  ExpectInt(actual.num_layers, expected->layers,
            (std::string(command) + " --layers default").c_str());
  ExpectInt(actual.num_heads, expected->heads,
            (std::string(command) + " --heads default").c_str());
  ExpectInt(actual.num_kv_heads, expected->kv_heads,
            (std::string(command) + " --kv-heads default").c_str());
  ExpectInt(actual.hidden_dim, expected->hidden,
            (std::string(command) + " --hidden default").c_str());
  ExpectInt(actual.seq_len, expected->seq,
            (std::string(command) + " --seq default").c_str());
  ExpectInt(actual.vocab_size, expected->vocab,
            (std::string(command) + " --vocab default").c_str());
  ExpectInt(actual.padded_vocab_size, expected->padded_vocab,
            (std::string(command) + " --padded-vocab default").c_str());
  ExpectTrue(actual.rope_base == expected->rope_base,
             (std::string(command) + " --rope-base default").c_str());
  ExpectTrue(actual.window_pattern == expected->window_pattern,
             (std::string(command) + " --window-pattern default").c_str());
  ExpectTrue(actual.value_embedding == expected->value_embedding,
             (std::string(command) + " --value-embedding default").c_str());
}

std::uint64_t Hash(std::string_view text) {
  std::uint64_t hash = 14695981039346656037ull;
  for (unsigned char byte : text) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  return hash;
}

void TestCommandFlagTables() {
  static constexpr std::string_view kCommands[] = {
      "train",     "eval",    "generate", "score",      "sft",
      "rl_worker", "rl_step", "roofline", "eval_bench",
  };
  static constexpr std::uint64_t kUsageHashes[] = {
      1428794619450443026ull,  17383354137442495435ull, 11438954315047959183ull,
      17185576763650967339ull, 16911841860027348450ull, 7939533332711551520ull,
      986640032233036969ull,   17690360951184927200ull, 17648083701988709640ull,
  };
  std::size_t count = 0;
  const nanochat::cli::FlagSpec* specs = nanochat::cli::FlagSpecs(&count);
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      ExpectTrue(specs[i].name != specs[j].name,
                 "the flag table has one row per name");
    }
  }

  for (std::size_t command_index = 0; command_index < std::size(kCommands);
       ++command_index) {
    const std::string_view command = kCommands[command_index];
    const std::string usage = nanochat::cli::RenderUsage(command);
    const std::uint64_t usage_hash = Hash(usage);
    if (kUsageHashes[command_index] == 0) {
      std::printf("usage hash %.*s %llu\n", static_cast<int>(command.size()),
                  command.data(), static_cast<unsigned long long>(usage_hash));
    } else if (usage_hash != kUsageHashes[command_index]) {
      std::fprintf(stderr, "usage hash %.*s %llu\n",
                   static_cast<int>(command.size()), command.data(),
                   static_cast<unsigned long long>(usage_hash));
      ExpectTrue(
          false,
          (std::string("usage text for ") + std::string(command)).c_str());
    }

    nanochat::cli::FlagParser flags(command, command);
    TestTargets targets;
    BindFlagTableForTest(command, &flags, &targets);
    std::vector<std::string> no_args = {"nanochat_cli"};
    std::vector<char*> no_argv = ArgsFrom(&no_args);
    ExpectStatus(flags.Parse(static_cast<int>(no_argv.size()), no_argv.data()),
                 -1, "table defaults");

    std::vector<std::string> help_args = {"nanochat_cli", "--help"};
    std::vector<char*> help_argv = ArgsFrom(&help_args);
    ExpectStatus(
        flags.Parse(static_cast<int>(help_argv.size()), help_argv.data()), 0,
        "generated help returns zero");

    for (std::size_t i = 0; i < count; ++i) {
      const nanochat::cli::FlagSpec& spec = specs[i];
      if (!nanochat::cli::HasCommand(spec, command)) continue;
      CheckExpectedDefault(spec, command);
      if (spec.kind == nanochat::cli::FlagKind::kAlias) continue;
      TestBinding* binding = FindBinding(&targets, spec.name);
      if (binding == nullptr) {
        Fail(std::string(command) + " has no test binding for " +
             std::string(spec.name));
        continue;
      }
      CheckFlagDefault(spec, command, *binding);
    }
    if (FindExpectedModelDefaults(command) != nullptr) {
      CheckModelDefaults(targets.model_config, command);
    }

    std::vector<std::string> all_flags = {"nanochat_cli"};
    for (std::size_t i = 0; i < count; ++i) {
      const nanochat::cli::FlagSpec& spec = specs[i];
      if (!nanochat::cli::HasCommand(spec, command)) continue;
      const bool takes_value = spec.kind != nanochat::cli::FlagKind::kSwitch &&
                               spec.kind != nanochat::cli::FlagKind::kSwitchOff;
      if (!takes_value) {
        all_flags.emplace_back(spec.name);
        continue;
      }
      std::string sample;
      if (spec.kind == nanochat::cli::FlagKind::kAlias) {
        for (std::size_t j = 0; j < count; ++j) {
          if (specs[j].name == spec.alias_of) {
            sample =
                specs[j].has_default
                    ? std::string(nanochat::cli::DefaultFor(specs[j], command))
                    : "sample";
            break;
          }
        }
      } else if (spec.has_default) {
        sample = nanochat::cli::DefaultFor(spec, command);
      }
      if (sample.empty()) sample = "sample";
      if (spec.name == "--preset") sample = "track3";
      all_flags.emplace_back(std::string(spec.name) + "=" + sample);
    }
    std::vector<char*> all_argv = ArgsFrom(&all_flags);
    ExpectStatus(
        flags.Parse(static_cast<int>(all_argv.size()), all_argv.data()), -1,
        (std::string(command) + " parses every declared flag").c_str());
  }
}

void TestFlagTableAliases() {
  struct ExpectedAlias {
    std::string_view name;
    std::string_view canonical;
    std::string_view command;
  };
  static constexpr ExpectedAlias kExpectedAliases[] = {
      {"--in", "--fixture", "score"},    {"--in", "--fixture", "rl_step"},
      {"--input", "--fixture", "score"}, {"--input", "--fixture", "rl_step"},
      {"--output", "--out", "score"},    {"--output", "--out", "rl_step"},
  };
  static constexpr std::string_view kCommands[] = {
      "train",     "eval",    "generate", "score",      "sft",
      "rl_worker", "rl_step", "roofline", "eval_bench",
  };
  std::size_t count = 0;
  const nanochat::cli::FlagSpec* specs = nanochat::cli::FlagSpecs(&count);
  for (const ExpectedAlias& expected : kExpectedAliases) {
    const nanochat::cli::FlagSpec* alias = nullptr;
    const nanochat::cli::FlagSpec* canonical = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
      if (specs[i].name == expected.name &&
          specs[i].kind == nanochat::cli::FlagKind::kAlias &&
          specs[i].alias_of == expected.canonical &&
          nanochat::cli::HasCommand(specs[i], expected.command)) {
        alias = &specs[i];
      }
      if (specs[i].name == expected.canonical) canonical = &specs[i];
    }
    const std::string context = std::string(expected.command) + " " +
                                std::string(expected.name) + " -> " +
                                std::string(expected.canonical);
    ExpectTrue(alias != nullptr,
               (context + " has its declared alias row").c_str());
    ExpectTrue(canonical != nullptr &&
                   nanochat::cli::HasCommand(*canonical, expected.command),
               (context + " resolves to a row for the same command").c_str());
    if (alias == nullptr || canonical == nullptr ||
        !nanochat::cli::HasCommand(*canonical, expected.command)) {
      continue;
    }

    nanochat::cli::FlagParser flags(expected.command, expected.command);
    TestTargets targets;
    BindFlagTableForTest(expected.command, &flags, &targets);
    const std::string alias_argument =
        std::string(expected.name) + "=alias-probe";
    std::vector<std::string> arguments = {"nanochat_cli", alias_argument};
    std::vector<char*> argv = ArgsFrom(&arguments);
    ExpectStatus(flags.Parse(static_cast<int>(argv.size()), argv.data()), -1,
                 (context + " parses").c_str());
    TestBinding* target = FindBinding(&targets, canonical->name);
    if (target == nullptr || target->kind != nanochat::cli::FlagKind::kString) {
      Fail(context + " has no string target for the canonical flag");
      continue;
    }
    ExpectTrue(*static_cast<std::string*>(target->target) == "alias-probe",
               (context + " writes the canonical target").c_str());
    ExpectTrue(flags.Saw(expected.canonical),
               (context + " records the canonical name").c_str());
  }

  for (std::size_t i = 0; i < count; ++i) {
    const nanochat::cli::FlagSpec& alias = specs[i];
    if (alias.kind != nanochat::cli::FlagKind::kAlias) continue;
    for (std::string_view command : kCommands) {
      if (!nanochat::cli::HasCommand(alias, command)) continue;
      bool expected = false;
      for (const ExpectedAlias& row : kExpectedAliases) {
        expected |= row.name == alias.name && row.canonical == alias.alias_of &&
                    row.command == command;
      }
      ExpectTrue(expected,
                 (std::string(command) + " has no literal test for alias " +
                  std::string(alias.name))
                     .c_str());
    }
  }
}

void TestStrictFlagOccurrences() {
  auto run_case = [](std::string_view command, std::string_view flag,
                     std::string_view invalid,
                     std::function<bool(std::string_view)> handler,
                     std::function<bool(std::string_view)> default_handler) {
    const std::string context = std::string(command) + " " + std::string(flag);
    nanochat::cli::FlagParser invalid_flags(command, command);
    TestTargets invalid_targets;
    BindFlagTableForTest(command, &invalid_flags, &invalid_targets, flag,
                         handler, default_handler);
    std::vector<std::string> invalid_arguments = {
        "nanochat_cli", std::string(flag), std::string(invalid),
        std::string(flag), "4"};
    std::vector<char*> invalid_argv = ArgsFrom(&invalid_arguments);
    ExpectStatus(invalid_flags.Parse(static_cast<int>(invalid_argv.size()),
                                     invalid_argv.data()),
                 2,
                 (context + " rejects an earlier invalid occurrence").c_str());

    nanochat::cli::FlagParser valid_flags(command, command);
    TestTargets valid_targets;
    BindFlagTableForTest(command, &valid_flags, &valid_targets, flag, handler,
                         default_handler);
    std::vector<std::string> valid_arguments = {"nanochat_cli",
                                                std::string(flag), "4"};
    std::vector<char*> valid_argv = ArgsFrom(&valid_arguments);
    ExpectStatus(valid_flags.Parse(static_cast<int>(valid_argv.size()),
                                   valid_argv.data()),
                 -1, (context + " accepts a valid occurrence").c_str());
    ExpectTrue(valid_flags.Saw(flag),
               (context + " records a valid occurrence").c_str());
  };
  auto parse_positive_int = [](std::string_view value) {
    int parsed = 0;
    return nanochat::cli::ParseInt(value, &parsed) && parsed > 0;
  };
  auto parse_nonnegative_int = [](std::string_view value) {
    int parsed = 0;
    return nanochat::cli::ParseInt(value, &parsed) && parsed >= 0;
  };
  auto parse_int_default = [](std::string_view value) {
    int parsed = 0;
    return nanochat::cli::ParseInt(value, &parsed);
  };
  auto parse_nonnegative_double = [](std::string_view value) {
    double parsed = 0.0;
    const auto result =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    return result.ec == std::errc() &&
           result.ptr == value.data() + value.size() && parsed >= 0.0;
  };
  run_case("rl_worker", "--steps", "0", parse_positive_int, parse_int_default);
  run_case("roofline", "--tokens", "-1", parse_nonnegative_double,
           parse_nonnegative_double);
  run_case("roofline", "--link-gbps", "-1", parse_nonnegative_double,
           parse_nonnegative_double);
  run_case("roofline", "--latency-us", "-1", parse_nonnegative_double,
           parse_nonnegative_double);
  run_case("roofline", "--muon-ns-steps", "-1", parse_nonnegative_int,
           parse_nonnegative_int);
}

}  // namespace

int main() {
  TestSpaceSpelling();
  TestEqualsSpelling();
  TestNegativeValue();
  TestStringAndU64();
  TestAlias();
  TestModelFlags();
  TestSwitches();
  TestSwitchRejectsValue();
  TestOrderedHandler();
  TestHandlerRejects();
  TestFailures();
  TestHelp();
  TestCommandFlagTables();
  TestFlagTableAliases();
  TestStrictFlagOccurrences();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("cli_test: the flag parser passes every group\n");
  return 0;
}
