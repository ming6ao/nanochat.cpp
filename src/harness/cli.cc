// The one flag parser of `nanochat_cli`.
//
// A subcommand binds its values here, and the flag table supplies the parser
// entries, defaults, and usage text.

#include "src/harness/cli.h"

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

namespace nanochat {
namespace cli {
namespace {

constexpr int kContinue = -1;
constexpr int kHelp = 0;
constexpr int kBadFlag = 2;

std::string_view NameOf(std::string_view token, bool* value_after_equals) {
  const std::size_t equals = token.find('=');
  if (equals == std::string_view::npos) {
    *value_after_equals = false;
    return token;
  }
  *value_after_equals = true;
  return token.substr(0, equals);
}

const FlagSpec* FindSpec(std::string_view name) {
  for (const FlagSpec& spec : kFlagSpecs) {
    if (spec.name == name) return &spec;
  }
  return nullptr;
}

bool ParseBool(std::string_view text, bool* out) {
  if (text == "true" || text == "1") {
    *out = true;
    return true;
  }
  if (text == "false" || text == "0") {
    *out = false;
    return true;
  }
  return false;
}

bool ParseDoubleValue(std::string_view text, double* out) {
  if (text.empty()) return false;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

}  // namespace

const FlagSpec* FlagSpecs(std::size_t* count) {
  if (count != nullptr) *count = sizeof(kFlagSpecs) / sizeof(kFlagSpecs[0]);
  return kFlagSpecs;
}

std::string_view DefaultFor(const FlagSpec& spec, std::string_view command) {
  std::size_t start = 0;
  while (start < spec.command_defaults.size()) {
    const std::size_t end = spec.command_defaults.find(',', start);
    const std::string_view item = spec.command_defaults.substr(
        start, end == std::string_view::npos ? end : end - start);
    const std::size_t equals = item.find('=');
    if (equals != std::string_view::npos && item.substr(0, equals) == command) {
      return item.substr(equals + 1);
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  return spec.default_value;
}

bool HasCommand(const FlagSpec& spec, std::string_view command) {
  std::size_t start = 0;
  while (start < spec.commands.size()) {
    const std::size_t end = spec.commands.find(' ', start);
    const std::string_view item = spec.commands.substr(
        start, end == std::string_view::npos ? end : end - start);
    if (item == command) return true;
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  return false;
}

std::string RenderUsage(std::string_view command) {
  std::string usage = "usage: nanochat_cli ";
  usage.append(command);
  usage.append(" [options]\n");
  for (const FlagSpec& spec : kFlagSpecs) {
    if (!HasCommand(spec, command) || spec.kind == FlagKind::kAlias) continue;
    usage.append("  ");
    usage.append(spec.name);
    if (!spec.value_name.empty()) {
      usage.append(" <");
      usage.append(spec.value_name);
      usage.push_back('>');
    }
    usage.append("  ");
    usage.append(spec.help);
    if (spec.has_default) {
      usage.append(" (default: ");
      const std::string_view default_value = DefaultFor(spec, command);
      usage.append(default_value.empty() ? "none" : default_value);
      usage.push_back(')');
    }
    usage.push_back('\n');
  }
  return usage;
}

FlagParser::FlagParser(std::string_view program) : program_(program) {}

FlagParser::FlagParser(std::string_view program, std::string_view command)
    : program_(program), command_(command) {}

void FlagParser::Bind(std::string_view name, FlagKind kind, void* target) {
  Entry entry;
  entry.name = name;
  entry.canonical = name;
  entry.kind = kind;
  entry.target = target;
  if (command_.empty()) {
    entries_.push_back(std::move(entry));
  } else {
    bindings_.push_back(std::move(entry));
  }
}

void FlagParser::AddString(std::string_view name, std::string* target) {
  Bind(name, FlagKind::kString, target);
}

void FlagParser::AddInt(std::string_view name, int* target) {
  Bind(name, FlagKind::kInt, target);
}

void FlagParser::AddFloat(std::string_view name, float* target) {
  Bind(name, FlagKind::kFloat, target);
}

void FlagParser::AddDouble(std::string_view name, double* target) {
  Bind(name, FlagKind::kDouble, target);
}

void FlagParser::AddU64(std::string_view name, std::uint64_t* target) {
  Bind(name, FlagKind::kU64, target);
}

void FlagParser::AddSwitch(std::string_view name, bool* target) {
  Bind(name, FlagKind::kSwitch, target);
}

void FlagParser::AddSwitchOff(std::string_view name, bool* target) {
  Bind(name, FlagKind::kSwitchOff, target);
}

void FlagParser::AddAlias(std::string_view name, std::string_view canonical) {
  if (!command_.empty()) return;
  for (const Entry& entry : entries_) {
    if (entry.name != canonical) continue;
    Entry alias = entry;
    alias.name = name;
    alias.canonical = canonical;
    entries_.push_back(std::move(alias));
    return;
  }
}

void FlagParser::AddModelFlags(Config* config) {
  std::size_t count = 0;
  const FlagSpec* specs = FlagSpecs(&count);
  for (std::size_t i = 0; i < count; ++i) {
    const FlagSpec& spec = specs[i];
    if (spec.kind != FlagKind::kModel ||
        (!command_.empty() && !HasCommand(spec, command_))) {
      continue;
    }
    Bind(spec.name, FlagKind::kModel, config);
  }
}

void FlagParser::AddValue(
    std::string_view name, std::function<bool(std::string_view value)> handler,
    std::function<bool(std::string_view value)> default_handler) {
  Entry entry;
  entry.name = name;
  entry.canonical = name;
  entry.kind = FlagKind::kValue;
  entry.handler = std::move(handler);
  entry.default_handler = std::move(default_handler);
  if (command_.empty()) {
    entries_.push_back(std::move(entry));
  } else {
    bindings_.push_back(std::move(entry));
  }
}

const FlagParser::Entry* FlagParser::Find(std::string_view name) const {
  for (const Entry& entry : entries_) {
    if (entry.name == name) return &entry;
  }
  return nullptr;
}

bool FlagParser::Initialize(const Entry& entry, const FlagSpec& spec) {
  if (!spec.has_default) {
    if (spec.kind == FlagKind::kString) {
      static_cast<std::string*>(entry.target)->clear();
    }
    return true;
  }
  const std::string_view value = DefaultFor(spec, command_);
  switch (entry.kind) {
    case FlagKind::kString:
      static_cast<std::string*>(entry.target)->assign(value);
      return true;
    case FlagKind::kInt:
      return ParseInt(value, static_cast<int*>(entry.target));
    case FlagKind::kFloat:
      return ParseFloat(value, static_cast<float*>(entry.target));
    case FlagKind::kDouble:
      return ParseDoubleValue(value, static_cast<double*>(entry.target));
    case FlagKind::kU64:
      return ParseU64(value, static_cast<std::uint64_t*>(entry.target));
    case FlagKind::kSwitch:
    case FlagKind::kSwitchOff:
      return ParseBool(value, static_cast<bool*>(entry.target));
    case FlagKind::kModel:
      return ApplyModelFlag(entry.name, value,
                            static_cast<Config*>(entry.target));
    case FlagKind::kValue:
      return entry.default_handler == nullptr || entry.default_handler(value);
    case FlagKind::kAlias:
      return false;
  }
  return false;
}

bool FlagParser::BuildEntries() {
  entries_.clear();
  std::size_t count = 0;
  const FlagSpec* specs = FlagSpecs(&count);
  for (std::size_t i = 0; i < count; ++i) {
    const FlagSpec& spec = specs[i];
    if (!HasCommand(spec, command_)) continue;
    if (spec.kind == FlagKind::kAlias) {
      const Entry* canonical = Find(spec.alias_of);
      if (canonical == nullptr) return false;
      Entry alias = *canonical;
      alias.name = spec.name;
      alias.canonical = spec.alias_of;
      entries_.push_back(std::move(alias));
      continue;
    }
    const Entry* binding = nullptr;
    for (const Entry& candidate : bindings_) {
      if (candidate.name == spec.name) {
        binding = &candidate;
        break;
      }
    }
    if (binding == nullptr || binding->kind != spec.kind) return false;
    Entry entry = *binding;
    entry.canonical = spec.name;
    entries_.push_back(std::move(entry));
    if (!Initialize(entries_.back(), spec)) return false;
  }
  for (const Entry& binding : bindings_) {
    const FlagSpec* spec = FindSpec(binding.name);
    if (spec == nullptr || !HasCommand(*spec, command_) ||
        spec->kind == FlagKind::kAlias) {
      return false;
    }
  }
  return true;
}

bool FlagParser::NeedsValue(FlagKind kind) const {
  return kind != FlagKind::kSwitch && kind != FlagKind::kSwitchOff;
}

bool FlagParser::Apply(const Entry& entry, std::string_view value) {
  switch (entry.kind) {
    case FlagKind::kSwitch:
      *static_cast<bool*>(entry.target) = true;
      return true;
    case FlagKind::kSwitchOff:
      *static_cast<bool*>(entry.target) = false;
      return true;
    case FlagKind::kString:
      static_cast<std::string*>(entry.target)->assign(value);
      return true;
    case FlagKind::kInt:
      return ParseInt(value, static_cast<int*>(entry.target));
    case FlagKind::kFloat:
      return ParseFloat(value, static_cast<float*>(entry.target));
    case FlagKind::kDouble:
      return ParseDoubleValue(value, static_cast<double*>(entry.target));
    case FlagKind::kU64:
      return ParseU64(value, static_cast<std::uint64_t*>(entry.target));
    case FlagKind::kModel:
      return ApplyModelFlag(entry.canonical, value,
                            static_cast<Config*>(entry.target));
    case FlagKind::kValue:
      return entry.handler != nullptr && entry.handler(value);
    case FlagKind::kAlias:
      return false;
  }
  return false;
}

bool FlagParser::Saw(std::string_view name) const {
  for (const std::string& seen : seen_) {
    if (seen == name) return true;
  }
  return false;
}

int FlagParser::Parse(int argc, char** argv) {
  if (!command_.empty() && !BuildEntries()) {
    std::fprintf(stderr, "%s: flag table binding failed\n", program_.c_str());
    return kBadFlag;
  }
  const std::string usage =
      command_.empty() ? std::string() : RenderUsage(command_);
  for (int i = 1; i < argc; ++i) {
    const std::string_view token = argv[i] == nullptr ? "" : argv[i];
    if (token == "-h" || token == "--help") {
      if (!usage.empty()) std::fwrite(usage.data(), 1, usage.size(), stderr);
      return kHelp;
    }

    bool has_inline_value = false;
    const std::string_view name = NameOf(token, &has_inline_value);
    const Entry* entry = Find(name);
    if (entry == nullptr) {
      std::fprintf(stderr, "%.*s: unknown flag %.*s\n",
                   static_cast<int>(program_.size()), program_.data(),
                   static_cast<int>(name.size()), name.data());
      if (!usage.empty()) std::fwrite(usage.data(), 1, usage.size(), stderr);
      return kBadFlag;
    }

    std::string_view value;
    if (NeedsValue(entry->kind)) {
      if (has_inline_value) {
        value = token.substr(token.find('=') + 1);
      } else {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "%.*s: %.*s needs a value\n",
                       static_cast<int>(program_.size()), program_.data(),
                       static_cast<int>(name.size()), name.data());
          return kBadFlag;
        }
        value = argv[++i];
      }
    } else if (has_inline_value) {
      std::fprintf(stderr, "%.*s: %.*s takes no value\n",
                   static_cast<int>(program_.size()), program_.data(),
                   static_cast<int>(name.size()), name.data());
      return kBadFlag;
    }

    if (!Apply(*entry, value)) {
      std::fprintf(stderr, "%.*s: bad value for %.*s\n",
                   static_cast<int>(program_.size()), program_.data(),
                   static_cast<int>(name.size()), name.data());
      return kBadFlag;
    }
    seen_.push_back(entry->canonical);
  }
  return kContinue;
}

}  // namespace cli
}  // namespace nanochat
