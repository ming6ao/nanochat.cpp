// tests/model_isolation_test.cc -- the cross-package non-interference gate in
// code.
//
// The gate answers two questions: *do a model's committed fixtures still say
// what the model declares about them?* and *did building this model change
// another model's golden bytes?* All the steps run on the CPU, with no GPU, no
// broker, and no torch.
//
//   1. **Re-derive.** Every committed fixture under
//      `tests/data/models/nanochat-default/` is re-read from its bytes, and the
//      metadata the model declares about it - magic, format version, record
//      count, record names and their order, size, and `fnv1a64` - must be
//      exactly what those bytes say. The manifest is the derivation, not a
//      second opinion.
//   2. **Prove there is one copy.** The payload lives in one place: the model's
//      directory under `tests/data/models/`, and the model package carries no
//      `fixtures/` directory. A second copy of a fixture, under `models/` or
//      flat in `tests/data/`, fails here. The byte-level regeneration diff is
//      `tools/isolation_gate.py`, which needs the reference environment; this
//      gate stays hermetic and torch-free.
//   3. **Prove isolation.** A *second* fabricated model spec is built in a
//      temporary directory. Section 2 keeps the second model out of scope, so
//      it is not committed: the spec is written to the test's scratch
//      directory, parsed back through the real reader, derived into its own
//      `Config`, and its fixture set is proved unreachable. The default
//      model's fixture bytes are then re-read and compared with the digests
//      taken before the second model existed. Step 3 is the isolation proof,
//      and it needs no GPU.
//
// Two things this gate refuses to do. It never rewrites a committed fixture
// byte: a changed byte is a different fixture and belongs to a model, not to a
// test run. And it never hand-maintains what the generator derives: the record
// list and the `fnv1a64` digests are re-derived here, so a manifest edited to
// match a mutated file is a failure in step 1 rather than a pass.
//
// A fixture is keyed by its model (`FixtureSet`): its records are reached as
// `(model, file, record)` and never by shape alone, because two models may
// share every shape and mean different arithmetic (`docs/contract.md`, a
// meaning change needs a new name). The payload lives under
// `tests/data/models/<name>/` and the definition and the tolerance contract
// stay in `models/<name>/`, so `FindModelPackageDirectory` and
// `FindModelFixturesDirectory` answer two different questions.
//
// Run with `tools/nanochat test //tests:model_isolation_test`.

#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/model_spec.h"
#include "src/spec/json.h"
#include "tests/oracle_fixture.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::json::Value;
using nanochat::oracle::DType;
using nanochat::oracle::Fixture;
using nanochat::oracle::FixtureOrigin;
using nanochat::oracle::FixtureSet;
using nanochat::oracle::Tensor;

//: The model whose definition and numeric contract this gate owns. Every path
//: below starts here.
constexpr const char* kModel = "nanochat-default";

//: The fixture directory of the flagship, repository-relative. The payload
//: lives beside the harness data, keyed by the model name, because the Oracle
//: owns the generator and the bytes.
constexpr const char* kModelFixtures = "tests/data/models/nanochat-default";

//: The fabricated second model. It is a *name*, not a package: section 2 keeps
//: the second model out of scope, so no `models/isolation-probe` exists and
//: step 3 asserts that it does not.
constexpr const char* kProbeModel = "isolation-probe";

//: The context length the fabricated spec declares. It differs from the
//: flagship's 2048 so the two models derive different `Config`s, which is what
//: makes "a second model" a fact rather than a rename.
constexpr int kProbeSeqLen = 1024;

std::string Format(const char* fmt, ...) {
  char buffer[1024];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

bool Contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

// ---------------------------------------------------------------------------
// Small file and JSON helpers
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> ReadBytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
}

bool FileExists(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return in.good();
}

// FNV-1a 64, the digest the model's `manifest.json` pins beside the sha256. It
// is cheap enough to re-derive in a test and it is order sensitive, so a
// mutated byte always moves it.
std::string Fnv1a64(const std::vector<std::uint8_t>& bytes) {
  std::uint64_t value = 0xCBF29CE484222325ULL;
  for (std::uint8_t byte : bytes) {
    value ^= byte;
    value *= 0x100000001B3ULL;
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "0x%016llx",
                static_cast<unsigned long long>(value));
  return std::string(buffer);
}

std::uint32_t ReadU32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

const Value* Member(const Value& object, const char* key,
                    const std::string& where) {
  const Value* value = object.Find(key);
  EXPECT_NE(value, nullptr) << where + ": no \"" + key + "\"";
  return value;
}

// The three `Want` readers answer their value and report a miss through the
// framework, so a call site stays one expression and the miss still prints. The
// fallback keeps the comparison that follows readable.
std::string WantString(const Value& object, const char* key,
                       const std::string& where) {
  const Value* value = Member(object, key, where);
  const bool ok = value != nullptr && value->is_string();
  EXPECT_TRUE(ok) << where << ": \"" << key
                  << "\" is missing or is not a string";
  return ok ? value->string() : std::string();
}

int WantInt(const Value& object, const char* key, const std::string& where,
            int fallback = 0) {
  const Value* value = Member(object, key, where);
  int out = fallback;
  const bool ok = value != nullptr && value->Integer(&out);
  EXPECT_TRUE(ok) << where << ": \"" << key
                  << "\" is missing or is not an integer";
  return ok ? out : fallback;
}

const std::vector<Value>& WantArray(const Value& object, const char* key,
                                    const std::string& where) {
  static const std::vector<Value> kEmpty;
  const Value* value = Member(object, key, where);
  const bool ok = value != nullptr && value->is_array();
  EXPECT_TRUE(ok) << where << ": \"" << key
                  << "\" is missing or is not an array";
  return ok ? value->array() : kEmpty;
}

Value ParseJsonFile(const std::string& path) {
  Value value;
  const absl::Status status = nanochat::json::ParseFile(path, &value);
  if (!status.ok()) {
    throw std::runtime_error(path + ": " + std::string(status.message()));
  }
  return value;
}

// ---------------------------------------------------------------------------
// Record-name selectors (`tolerances.json`)
// ---------------------------------------------------------------------------

// The selector glob: `*` matches any run of characters and `?` one character.
// The vocabulary is deliberately small - `fnmatch`'s character classes would
// let a selector mean something a reader cannot see - and every selector the
// model package carries is expressible in it.
bool GlobMatch(const std::string& pattern, const std::string& name) {
  std::size_t p = 0;
  std::size_t n = 0;
  std::size_t star = std::string::npos;
  std::size_t star_name = 0;
  while (n < name.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) {
      ++p;
      ++n;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      star_name = n;
    } else if (star != std::string::npos) {
      p = star + 1;
      n = ++star_name;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') ++p;
  return p == pattern.size();
}

// The first record-name selector of `entry` that matches `name`, or null. The
// first match wins, which is the rule the model package states in its
// `coverage` field.
const Value* SelectBound(const Value& entry, const std::string& name) {
  for (const Value& selector : WantArray(entry, "records", "tolerances")) {
    const std::string match = WantString(selector, "match", "selector");
    if (GlobMatch(match, name)) return &selector;
  }
  return nullptr;
}

std::string SelectorPattern(const Value& selector) {
  return WantString(selector, "match", "selector");
}

// Declared here because Step 2 reads a sibling directory and Step 3 defines it.
std::string ParentDirectory(const std::string& path);

// ---------------------------------------------------------------------------
// Step 1: re-derive each fixture's metadata from its own bytes
// ---------------------------------------------------------------------------

void CheckFixtureIsSelfDescribing(const std::string& fixtures_dir,
                                  const Value& manifest_entry,
                                  const Value& tolerance_entry,
                                  const FixtureOrigin& origin) {
  const std::string file = WantString(manifest_entry, "file", "manifest");
  const std::string where = kModel + std::string("/") + file;
  const std::string path = fixtures_dir + "/" + file;
  EXPECT_TRUE(FileExists(path)) << where + ": the committed fixture exists";
  if (!FileExists(path)) return;

  const std::vector<std::uint8_t> bytes = ReadBytes(path);
  const int size = WantInt(manifest_entry, "size_bytes", where,
                           static_cast<int>(bytes.size()));
  EXPECT_TRUE(static_cast<std::size_t>(size) == bytes.size())
      << Format("%s: size %zu matches the manifest's %d", where.c_str(),
                bytes.size(), size);
  EXPECT_TRUE(Fnv1a64(bytes) == WantString(manifest_entry, "fnv1a64", where))
      << where + ": fnv1a64 re-derives from the bytes";
  EXPECT_TRUE(WantInt(manifest_entry, "record_count", where) ==
              WantInt(tolerance_entry, "record_count", where))
      << where + ": the manifest and tolerances.json agree on the record count";
  EXPECT_TRUE(WantString(manifest_entry, "sha256", where) ==
              WantString(tolerance_entry, "sha256", where))
      << where + ": the manifest and tolerances.json pin the same sha256";
  EXPECT_TRUE(!WantString(tolerance_entry, "precision", where).empty())
      << where +
             ": the tolerance contract names the precision it was recorded "
             "at";

  // The container's own words: magic and version. A fixture whose version is
  // not in the reader's acceptance set throws here rather than comparing.
  const std::string magic = WantString(manifest_entry, "magic", where);
  EXPECT_TRUE(bytes.size() >= 12 &&
              std::string(reinterpret_cast<const char*>(bytes.data()), 8) ==
                  magic)
      << where + ": the bytes carry the manifest's magic (" + magic + ")";
  const int declared_version = WantInt(manifest_entry, "format_version", where);
  EXPECT_TRUE(bytes.size() >= 12 &&
              static_cast<int>(ReadU32(bytes.data() + 8)) == declared_version)
      << where + ": the bytes carry the manifest's format version";
  EXPECT_TRUE(nanochat::oracle::AcceptFixtureVersion(
                  static_cast<std::uint32_t>(declared_version))
                  .ok())
      << where +
             ": the declared format version is in the reader's acceptance "
             "set";

  const Fixture fixture = Fixture::Load(origin, path);
  EXPECT_TRUE(fixture.magic() == magic)
      << where + ": the reader reports the magic";
  EXPECT_TRUE(static_cast<int>(fixture.format_version()) == declared_version)
      << where + ": the reader reports the format version";
  EXPECT_TRUE(static_cast<int>(fixture.size()) ==
              WantInt(tolerance_entry, "record_count", where))
      << where + ": the reader counts the records the model declares";

  // Record names and their order are part of the fixture: a reordered file is
  // a different fixture.
  const std::vector<Value>& names =
      WantArray(manifest_entry, "record_names", where);
  EXPECT_TRUE(names.size() == fixture.size())
      << where + ": the manifest lists one name per record";
  for (std::size_t i = 0; i < names.size() && i < fixture.names().size(); ++i) {
    EXPECT_TRUE(names[i].is_string() && names[i].string() == fixture.names()[i])
        << Format(
               "%s: record %zu is \"%s\" in the bytes but \"%s\" in the "
               "manifest",
               where.c_str(), i, fixture.names()[i].c_str(),
               names[i].is_string() ? names[i].string().c_str() : "?");
  }

  // The selectors must cover the record set, and every selector must name at
  // least one record: a dead selector is a tolerance nobody reads.
  std::vector<bool> used(WantArray(tolerance_entry, "records", where).size(),
                         false);
  const std::vector<Value>& selectors =
      WantArray(tolerance_entry, "records", where);
  for (const std::string& name : fixture.names()) {
    ASSERT_NE(SelectBound(tolerance_entry, name), nullptr)
        << where + ": record \"" + name +
               "\" has no tolerance selector in tolerances.json";
    for (std::size_t i = 0; i < selectors.size(); ++i) {
      if (GlobMatch(SelectorPattern(selectors[i]), name)) used[i] = true;
    }
  }
  for (std::size_t i = 0; i < selectors.size(); ++i) {
    EXPECT_TRUE(used[i])
        << where + ": selector \"" + SelectorPattern(selectors[i]) +
               "\" matches no record; the coverage claim in tolerances.json is "
               "false";
  }

  // The one copy. The payload lives in this model's directory and nowhere else:
  // the declared source is this file, and a second copy under `models/` or flat
  // in `tests/data/` is a failure. Step 2 checks the whole directory, so this
  // comparison warns early and names the file.
  const std::string source = WantString(tolerance_entry, "source", where);
  EXPECT_TRUE(source == WantString(manifest_entry, "source", where))
      << where + ": the manifest and tolerances.json name the same source";
  EXPECT_TRUE(source == std::string(kModelFixtures) + "/" + file)
      << where + ": the declared source is this file, " + kModelFixtures + "/" +
             file + ", not " + source;
}

// ---------------------------------------------------------------------------
// Step 2: the payload has exactly one copy
// ---------------------------------------------------------------------------

// A fixture that exists twice is two answers to one question. The payload moved
// into the model's directory under `tests/data/models/`, so the model package
// must carry no `fixtures/` directory and the flat `tests/data/` directory must
// carry no second copy of any of these files.
void CheckOneCopyOfEachFixture(const std::string& package_dir,
                               const std::string& fixtures_dir,
                               const Value& manifest) {
  EXPECT_TRUE(!FileExists(package_dir + "/fixtures"))
      << package_dir + "/fixtures still exists; the payload lives in " +
             kModelFixtures + " only";

  // The directory that holds the model fixture directories.
  std::string models_root = fixtures_dir;
  const std::size_t slash = models_root.find_last_of('/');
  if (slash != std::string::npos) models_root = models_root.substr(0, slash);
  const std::string harness_dir = ParentDirectory(models_root);

  for (const Value& entry : WantArray(manifest, "fixtures", "manifest")) {
    const std::string file = WantString(entry, "file", "manifest");
    const std::string where = std::string(kModel) + "/" + file;
    const std::string committed = fixtures_dir + "/" + file;
    if (!FileExists(committed)) continue;
    const std::vector<std::uint8_t> bytes = ReadBytes(committed);

    const std::string flat = harness_dir + "/" + file;
    EXPECT_TRUE(!FileExists(flat))
        << where + ": a second copy is flat in tests/data: " + flat +
               ". The model directory is the one home for a fixture";
    if (FileExists(flat)) {
      EXPECT_TRUE(ReadBytes(flat) != bytes)
          << where + ": the duplicate " + flat +
                 " carries the same bytes, so one of the two is dead weight";
    }
  }
}

// ---------------------------------------------------------------------------
// Step 3: the isolation proof
// ---------------------------------------------------------------------------

// The fabricated second model's spec, as the reader reads it: the flagship's
// field set with a different name, a shorter context, and a smaller vocabulary,
// so the two models derive different `Config`s. It is written into the test's
// scratch directory and never into `models/`.
std::string ProbeSpecJson() {
  const char* kBlock =
      R"({"norm": "rms_norm", "attention": "%s", "attention_variant": "mha", )"
      R"("position": "rope", "mlp": "relu_square", "residual": "blend", )"
      R"("dtype": "build_default"})";
  std::string blocks;
  // The flagship's `SSSL` tiling, shortened to two blocks: one windowed block
  // and one full-context block, which is the smallest block list that declares
  // both attention kinds.
  for (const char* kind : {"sliding_window", "causal"}) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), kBlock, kind);
    if (!blocks.empty()) blocks += ",\n    ";
    blocks += buffer;
  }
  return std::string(R"({
  "spec_version": 1,
  "name": ")") +
         kProbeModel + R"(",
  "requires": ["rope", "sliding_window", "value_gate", "primitive_tier_complete"],
  "dimensions": {
    "num_heads": 6,
    "num_kv_heads": 6,
    "hidden_dim": 768,
    "seq_len": )" +
         std::to_string(kProbeSeqLen) + R"(,
    "rope_base": 100000.0
  },
  "blocks": [
    )" + blocks +
         R"(
  ],
  "embeddings": {
    "vocab_size": 4096,
    "padded_vocab_size": 4096,
    "value_embedding": true
  },
  "head": {"kind": "untied_linear", "logit_softcap": 15.0},
  "loss": {"kind": "softcap_cross_entropy", "ignore_index": -1},
  "policy": {
    "dtype": "build_default",
    "allow_fused_overrides": true,
    "require_primitive_tier": true
  }
}
)";
}

// A scratch directory of this test's own. `TEST_TMPDIR` is Bazel's per-test
// scratch tree; `/tmp` keeps a direct run off the repository.
std::string CreateScratchDirectory() {
  const char* base = std::getenv("TEST_TMPDIR");
  const std::string root = (base != nullptr && *base != '\0') ? base : "/tmp";
  std::string pattern = root + "/nanochat-isolation-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  if (mkdtemp(buffer.data()) == nullptr) {
    throw std::runtime_error("cannot create a scratch directory under " + root);
  }
  return std::string(buffer.data());
}

void WriteFile(const std::string& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string ParentDirectory(const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// Every model package under `models/`: a directory counts only when it carries
// a `spec.json`, the package's identity.
std::vector<std::string> ModelPackages(const std::string& models_dir) {
  std::vector<std::string> packages;
  DIR* dir = opendir(models_dir.c_str());
  if (dir == nullptr) return packages;
  while (const dirent* entry = readdir(dir)) {
    const std::string name = entry->d_name;
    if (name == "." || name == "..") continue;
    if (FileExists(models_dir + "/" + name + "/spec.json")) {
      packages.push_back(name);
    }
  }
  closedir(dir);
  std::sort(packages.begin(), packages.end());
  return packages;
}

void CheckSecondModelIsIsolated(const std::string& package_dir,
                                const std::string& fixtures_dir,
                                const Value& manifest) {
  // The digest of every committed fixture, taken *before* the second model
  // exists. Step 3 compares against this snapshot, so "unchanged" is a
  // measurement rather than a claim.
  std::map<std::string, std::string> before;
  std::map<std::string, std::size_t> before_size;
  for (const Value& entry : WantArray(manifest, "fixtures", "manifest")) {
    const std::string file = WantString(entry, "file", "manifest");
    const std::string path = fixtures_dir + "/" + file;
    if (!FileExists(path)) continue;
    const std::vector<std::uint8_t> bytes = ReadBytes(path);
    before[file] = Fnv1a64(bytes);
    before_size[file] = bytes.size();
  }
  EXPECT_TRUE(!before.empty())
      << "the flagship package has committed fixtures to protect";

  // Build the second model, in a scratch directory that is not the repository.
  const std::string scratch = CreateScratchDirectory();
  const std::string probe_path = scratch + "/spec.json";
  WriteFile(probe_path, ProbeSpecJson());
  EXPECT_TRUE(Contains(scratch, "nanochat-isolation-") &&
              !Contains(probe_path, package_dir))
      << "the fabricated spec is written into the test's scratch directory, "
         "not "
         "into a model package: the second model is not committed (section 2)";

  const absl::StatusOr<nanochat::ModelSpec> parsed =
      nanochat::ParseModelSpec(probe_path);
  EXPECT_TRUE(parsed.ok())
      << "the fabricated spec parses through the real reader: " +
             std::string(parsed.status().message());
  if (!parsed.ok()) return;
  const nanochat::ModelSpec& probe = *parsed;
  EXPECT_TRUE(probe.name == kProbeModel)
      << "the fabricated spec names its own model: " + probe.name;
  const absl::Status probe_valid = nanochat::ValidateModelSpec(probe);
  EXPECT_TRUE(probe_valid.ok())
      << "the fabricated spec passes the closed-field-set validation: " +
             std::string(probe_valid.message());

  // The two models are different models: same mechanisms, different derived
  // dimensions. A rename would prove nothing.
  const nanochat::ModelSpec& flagship = nanochat::DefaultModelSpec();
  EXPECT_TRUE(probe.requires_features == flagship.requires_features)
      << "the fabricated model requires the same mechanisms as the flagship";
  const absl::StatusOr<nanochat::Config> probe_derived =
      nanochat::ModelSpecToConfig(probe);
  const absl::StatusOr<nanochat::Config> flagship_derived =
      nanochat::ModelSpecToConfig(flagship);
  EXPECT_TRUE(probe_derived.ok())
      << "the fabricated spec derives a Config: " +
             std::string(probe_derived.status().message());
  EXPECT_TRUE(flagship_derived.ok())
      << "the flagship spec derives a Config: " +
             std::string(flagship_derived.status().message());
  if (!probe_derived.ok() || !flagship_derived.ok()) return;
  const nanochat::Config& probe_config = *probe_derived;
  const nanochat::Config& flagship_config = *flagship_derived;
  EXPECT_TRUE(probe_config.seq_len == kProbeSeqLen) << Format(
      "the fabricated model keeps its own context (%d)", probe_config.seq_len);
  EXPECT_TRUE(flagship_config.seq_len == 2048) << Format(
      "the flagship model keeps its own context (%d)", flagship_config.seq_len);
  EXPECT_TRUE(probe_config.seq_len != flagship_config.seq_len)
      << "the two models derive different contexts";
  EXPECT_TRUE(probe.blocks.size() != flagship.blocks.size())
      << "the fabricated model's block list is its own";

  // Nothing about the second model is committed, and its fixtures are
  // unreachable: a fixture is resolved from a model package, so a model with no
  // package can never hand back another model's bytes.
  const std::string probe_models = ParentDirectory(package_dir);
  const std::vector<std::string> packages = ModelPackages(probe_models);
  EXPECT_TRUE(packages.size() == 1 && packages[0] == kModel)
      << "the tree holds exactly one model package, the flagship";
  EXPECT_TRUE(nanochat::oracle::FindModelPackageDirectory(kProbeModel).empty())
      << "no models/isolation-probe/spec.json was committed";
  EXPECT_TRUE(nanochat::oracle::FindModelFixturesDirectory(kProbeModel).empty())
      << "no tests/data/models/isolation-probe directory was committed";
  bool threw = false;
  try {
    FixtureSet::ForModel(kProbeModel);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw)
      << "FixtureSet::ForModel refuses a model with no package instead of "
         "resolving a fixture by shape";

  // The default model's fixtures are unchanged, byte for byte.
  for (const std::pair<const std::string, std::string>& entry : before) {
    const std::string path = fixtures_dir + "/" + entry.first;
    EXPECT_TRUE(FileExists(path))
        << entry.first + ": the committed fixture is still there";
    if (!FileExists(path)) continue;
    const std::vector<std::uint8_t> bytes = ReadBytes(path);
    EXPECT_TRUE(bytes.size() == before_size[entry.first])
        << Format("%s: size %zu is unchanged after the second model was built",
                  entry.first.c_str(), bytes.size());
    EXPECT_TRUE(Fnv1a64(bytes) == entry.second)
        << entry.first +
               ": fnv1a64 is unchanged after the second model was "
               "built";
  }

  // And the flagship's own spec still parses as the flagship: building a second
  // model rewrote nothing on the first model's axis.
  const absl::StatusOr<nanochat::ModelSpec> reread =
      nanochat::ParseModelSpec(package_dir + "/spec.json");
  EXPECT_TRUE(reread.ok())
      << "models/nanochat-default/spec.json still parses: " +
             std::string(reread.status().message());
  EXPECT_TRUE(reread.ok() && reread->name == kModel)
      << "models/nanochat-default/spec.json still names the flagship";
  EXPECT_TRUE(reread.ok() &&
              reread->dimensions.seq_len == flagship_config.seq_len)
      << "the flagship spec's dimensions are unchanged";
}

// The fixture set of the flagship resolves through the model package and
// The fixture set of the flagship resolves from its model name and carries the
// model in every fixture's origin, which is what makes a fixture keyed by its
// model rather than by its shape.
void CheckFixtureSetIsKeyedByModel(const std::string& fixtures_dir) {
  FixtureSet set = FixtureSet::ForModel(kModel);
  EXPECT_TRUE(set.model() == kModel)
      << "the fixture set names the model it was built for";
  EXPECT_TRUE(set.directory() == fixtures_dir ||
              Contains(set.directory(), kModel))
      << "the fixture set resolved " + std::string(kModelFixtures) + ": " +
             set.directory();
  EXPECT_TRUE(set.Has("debug_state.bin"))
      << "the fixture set finds the oracle fixture";
  const Fixture& fixture = set.Load("debug_state.bin");
  EXPECT_TRUE(fixture.origin().model == kModel)
      << "a fixture loaded through the set carries its model";
  EXPECT_TRUE(fixture.origin().file == "debug_state.bin")
      << "a fixture loaded through the set carries its file";
  EXPECT_TRUE(set.Record("debug_state.bin", "config/layers").scalar_int() > 0)
      << "a record is reached as (model, file, record)";
  bool threw = false;
  try {
    set.Path("../debug_state.bin");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw) << "a fixture path may not escape its model directory";
}

}  // namespace

TEST(ModelIsolationTest, Harness) {
  const absl::Status gate = nanochat::RunCatching([&] {
    const std::string package_dir =
        nanochat::oracle::FindModelPackageDirectory(kModel);
    ASSERT_FALSE(package_dir.empty())
        << "models/" << kModel
        << " is not in the runfiles; the gate cannot read a model package";
    const std::string fixtures_dir =
        nanochat::oracle::FindModelFixturesDirectory(kModel);
    ASSERT_FALSE(fixtures_dir.empty())
        << kModelFixtures
        << " is not in the runfiles; the gate cannot read a model's fixtures";
    const Value manifest = ParseJsonFile(fixtures_dir + "/manifest.json");
    const Value tolerances = ParseJsonFile(package_dir + "/tolerances.json");
    EXPECT_TRUE(WantString(manifest, "model", "manifest") == kModel)
        << "the manifest names the model it belongs to";
    EXPECT_TRUE(WantString(tolerances, "model", "tolerances") == kModel)
        << "tolerances.json names the model it belongs to";

    // The two files describe the same fixture set. A fixture in one and not the
    // other is a gate that cannot decide.
    std::map<std::string, const Value*> manifest_by_file;
    for (const Value& entry : WantArray(manifest, "fixtures", "manifest")) {
      const std::string file = WantString(entry, "file", "manifest");
      EXPECT_EQ(manifest_by_file.count(file), 0u)
          << file + ": the manifest lists the fixture twice";
      manifest_by_file[file] = &entry;
    }
    std::size_t tolerance_entries = 0;
    for (const Value& entry : WantArray(tolerances, "fixtures", "tolerances")) {
      ++tolerance_entries;
      const std::string file = WantString(entry, "file", "tolerances");
      const auto found = manifest_by_file.find(file);
      EXPECT_TRUE(found != manifest_by_file.end())
          << file + ": tolerances.json names a fixture the manifest does not";
      if (found == manifest_by_file.end()) continue;
      const FixtureOrigin origin{kModel, file};
      CheckFixtureIsSelfDescribing(fixtures_dir, *found->second, entry, origin);
    }
    EXPECT_TRUE(tolerance_entries == manifest_by_file.size())
        << Format("every committed fixture has a tolerance entry (%zu of %zu)",
                  tolerance_entries, manifest_by_file.size());

    CheckOneCopyOfEachFixture(package_dir, fixtures_dir, manifest);
    CheckFixtureSetIsKeyedByModel(fixtures_dir);
    CheckSecondModelIsIsolated(package_dir, fixtures_dir, manifest);
  });
  ASSERT_THAT(gate, IsOk());
  std::printf("model_isolation_test: %s is isolated\n", kModel);
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
