// backends/cpu/caps_test.cc -- the self-check of the reference declaration.
//
// `caps.json` is data, so nothing in it can be a compile error and nothing in
// it can be caught by the compiler. This test is the gate instead: every bit it
// declares is a name from `docs/contract.md`, the bits table, **and** resolves
// to a `kFeature*` constant in the frozen `include/nanochat/tensor.h` through
// `caps_names.h`. The declaration carries no fused-override bit, and it does
// not duplicate the utility or primitive symbol lists that the linker requires.
//
// The file is a flat object of scalars and arrays, so a scan is enough to read
// it and the backend gains no JSON dependency (dependency invariants: a backend
// depends on the seam and nothing above it).
//
// Run with `tools/nanochat test //backends/cpu:caps_test`.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "backends/cpu/caps_names.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "tests/test_main.h"

namespace {

// The declaration's path, from the Bazel runfiles first and from the source
// tree second, so the test runs both under `tools/nanochat test` and by hand.
std::string LocateCaps() {
  std::vector<std::string> candidates;
  if (const char* src_dir = std::getenv("TEST_SRCDIR")) {
    if (const char* workspace = std::getenv("TEST_WORKSPACE")) {
      candidates.emplace_back(std::string(src_dir) + "/" + workspace +
                              "/backends/cpu/caps.json");
    }
    candidates.emplace_back(std::string(src_dir) +
                            "/_main/backends/cpu/caps.json");
  }
  candidates.emplace_back("backends/cpu/caps.json");
  candidates.emplace_back("../backends/cpu/caps.json");
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate);
    if (in.good()) return candidate;
  }
  return std::string();
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

// The strings of the JSON array that follows `"key"`. An absent key yields an
// empty list, which every check below treats as a failure.
std::vector<std::string> Strings(const std::string& text,
                                 const std::string& key) {
  std::vector<std::string> out;
  const std::string quoted = "\"" + key + "\"";
  std::size_t pos = text.find(quoted);
  if (pos == std::string::npos) return out;
  pos = text.find('[', pos + quoted.size());
  if (pos == std::string::npos) return out;
  for (std::size_t i = pos + 1; i < text.size(); ++i) {
    if (text[i] == ']') break;
    if (text[i] != '"') continue;
    const std::size_t end = text.find('"', i + 1);
    if (end == std::string::npos) break;
    out.push_back(text.substr(i + 1, end - i - 1));
    i = end;
  }
  return out;
}

bool Contains(const std::vector<std::string>& list, const std::string& name) {
  for (const std::string& entry : list) {
    if (entry == name) return true;
  }
  return false;
}

// The vocabulary of `docs/contract.md`, the bits table, in declaration order.
// The test carries the list because `docs/` is prose and the backend may not
// reach into it.
// BEGIN GENERATED (tools/contract_vocabulary.py --write)
// clang-format off
const char* const kVocabulary[] = {
    "gqa",
    "rope",
    "sliding_window",
    "value_gate",
    "fp32",
    "bf16",
    "fp8_storage",
    "fp8_gemm",
    "primitive_tier_complete",
    "stateful_adamw",
    "stateful_muon",
    "override_rms_norm",
    "override_qk_prep",
    "override_classifier",
    "override_value_gate",
};
// clang-format on
// END GENERATED (tools/contract_vocabulary.py --write)

// The feature set the reference declaration states: every mechanism of the
// vocabulary except the four fused overrides and the fp8 pair. A device that
// declares an override offers a single-kernel replacement; the reference
// deliberately offers none, so every composition is served by the composition
// path here. The fp8 pair is absent because this backend has no tensor-core fp8
// path: its fp8 emulation is the oracle a GPU's fp8 bits are measured
// against, not a mechanism this device claims to run.
// BEGIN GENERATED (tools/contract_vocabulary.py --write)
// clang-format off
const char* const kReferenceFeatures[] = {
    "gqa",
    "rope",
    "sliding_window",
    "value_gate",
    "fp32",
    "bf16",
    "primitive_tier_complete",
    "stateful_adamw",
    "stateful_muon",
};
// clang-format on
// END GENERATED (tools/contract_vocabulary.py --write)

// The twelve op codes of `docs/contract.md`, the codes table.
// BEGIN GENERATED (tools/contract_vocabulary.py --write)
// clang-format off
const char* const kPointwiseCodes[] = {
    "kScale",
    "kScaleAdd",
    "kGateMul",
    "kReluSquare",
    "kSoftcap",
    "kExp",
    "kRsqrt",
    "kLog",
    "kRowScale",
    "kAffine",
    "kSigmoid",
    "kRotatePair",
};
// clang-format on
// END GENERATED (tools/contract_vocabulary.py --write)

// The four combine ops of `ReduceOp` (`include/nanochat/kernels.h`).
// BEGIN GENERATED (tools/contract_vocabulary.py --write)
// clang-format off
const char* const kReduceOps[] = {"kSumSq", "kSum", "kMax", "kLogSumExp"};
// clang-format on
// END GENERATED (tools/contract_vocabulary.py --write)

void CheckBits(const std::vector<std::string>& features) {
  EXPECT_TRUE(!features.empty()) << "caps.json declares a features array";
  for (const std::string& feature : features) {
    bool known = false;
    for (const char* name : kVocabulary) {
      if (feature == name) known = true;
    }
    EXPECT_TRUE(known) << "feature is a vocabulary name: " + feature;
    // The name has to reach a `kFeature*` constant in the frozen header. A
    // string with no constant is the silent lie `docs/contract.md`, the naming
    // rule, forbids: the planner would never see the bit.
    const std::uint64_t bit =
        nanochat::cpu_backend::CapabilityBitForName(feature.c_str());
    EXPECT_TRUE(bit != 0)
        << "feature maps to a kFeature constant in include/nanochat/tensor.h "
           "through backends/cpu/caps_names.h: " +
               feature;
    EXPECT_TRUE(feature.compare(0, 9, "override_") != 0)
        << "the reference declaration offers no fused override: " + feature;
  }
  // Set equality in both directions, so a typo, an addition, or a removal is a
  // failure rather than a silently different claim.
  for (const char* name : kReferenceFeatures) {
    EXPECT_TRUE(Contains(features, name))
        << std::string("declared feature: ") + name;
  }
  EXPECT_TRUE(features.size() ==
              sizeof(kReferenceFeatures) / sizeof(kReferenceFeatures[0]))
      << "caps.json declares exactly the reference feature set";
}

// The mapping table itself: one row per spellable bit, no duplicate name, no
// duplicate bit, and every row's constant is one the frozen header defines
// (which the initializer guarantees at compile time).
TEST(CapsTest, NameTable) {
  using nanochat::cpu_backend::kCapabilityNameCount;
  using nanochat::cpu_backend::kCapabilityNames;
  EXPECT_TRUE(kCapabilityNameCount == 15)
      << "caps_names.h spells every one of the fifteen vocabulary bits";
  for (std::size_t i = 0; i < kCapabilityNameCount; ++i) {
    EXPECT_TRUE(kCapabilityNames[i].bit != 0)
        << std::string("caps_names.h row has a bit: ") +
               kCapabilityNames[i].name;
    for (std::size_t j = i + 1; j < kCapabilityNameCount; ++j) {
      EXPECT_TRUE(std::string(kCapabilityNames[i].name) !=
                  kCapabilityNames[j].name)
          << std::string("caps_names.h row is unique: ") +
                 kCapabilityNames[i].name;
      EXPECT_TRUE(kCapabilityNames[i].bit != kCapabilityNames[j].bit)
          << std::string("caps_names.h bit is unique: ") +
                 kCapabilityNames[i].name;
    }
  }
  EXPECT_TRUE(nanochat::cpu_backend::CapabilityBitForName("not_a_bit") == 0)
      << "an unknown name maps to no bit";
  EXPECT_TRUE(nanochat::cpu_backend::CapabilityBitForName("stateful_adamw") ==
              nanochat::kFeatureAdamW)
      << "stateful_adamw maps to the header's kFeatureAdamW";
  EXPECT_TRUE(nanochat::cpu_backend::CapabilityBitForName("stateful_muon") ==
              nanochat::kFeatureMuon)
      << "stateful_muon maps to the header's kFeatureMuon";
}

void CheckNames(const std::string& text) {
  const std::vector<std::string> codes = Strings(text, "pointwise_codes");
  for (const char* name : kPointwiseCodes) {
    EXPECT_TRUE(Contains(codes, name))
        << std::string("declared op code: ") + name;
  }
  EXPECT_TRUE(codes.size() ==
              sizeof(kPointwiseCodes) / sizeof(kPointwiseCodes[0]))
      << "caps.json declares all twelve op codes";
  const std::vector<std::string> reduces = Strings(text, "reduce_ops");
  for (const char* name : kReduceOps) {
    EXPECT_TRUE(Contains(reduces, name))
        << std::string("declared combine op: ") + name;
  }
  EXPECT_TRUE(reduces.size() == sizeof(kReduceOps) / sizeof(kReduceOps[0]))
      << "caps.json declares all four combine ops";
}

}  // namespace

TEST(CapsTest, Harness) {
  nanochat::RequireSandboxOrDie("test");
  const std::string path = LocateCaps();
  ASSERT_FALSE(path.empty()) << "backends/cpu/caps.json is reachable";
  const std::string text = ReadFile(path);

  // The declaration's own identity and the two contract versions it belongs to
  // (docs/contract.md, current versions): capability vocabulary 3, and whatever
  // seam version the header states. The seam number is read from the header and
  // not written here, because a copy of it is a second place to bump; the pin
  // is the fact this test checks, not the number. The file format is shared
  // with every other backend's `caps.json`, so one derivation reads all of
  // them.
  EXPECT_TRUE(text.find("\"format\": \"nanochat.caps/1\"") != std::string::npos)
      << "caps.json declares the shared nanochat.caps/1 format";
  EXPECT_TRUE(text.find("\"capability_vocabulary\": 3") != std::string::npos)
      << "caps.json declares capability vocabulary 3";
  EXPECT_TRUE(text.find("\"backend\": \"cpu\"") != std::string::npos)
      << "caps.json names the cpu backend";
  const std::string seam_pin =
      "\"seam\": " + std::to_string(nanochat::kKernelSeamVersion);
  EXPECT_TRUE(text.find(seam_pin) != std::string::npos)
      << "caps.json pins the kernel seam version";
  EXPECT_TRUE(text.find("\"devices\"") != std::string::npos)
      << "caps.json declares a devices array";
  EXPECT_TRUE(text.find("\"supports_bf16\"") == std::string::npos &&
              text.find("\"supports_fp8\"") == std::string::npos)
      << "caps.json has no copied precision keys";
  CheckBits(Strings(text, "features"));
  CheckNames(text);
  EXPECT_TRUE(text.find("\"utilities\"") == std::string::npos)
      << "caps.json has no duplicate utilities array";
  EXPECT_TRUE(text.find("\"primitives\"") == std::string::npos)
      << "caps.json has no duplicate primitives array";

  // The stateful array duplicated the two build-owned feature bits.
  EXPECT_TRUE(text.find("\"stateful\"") == std::string::npos)
      << "caps.json has no duplicate stateful array";

  // Both attention variants at one tile size (`docs/contract.md`, bit 3 in
  // the bits table): the variants differ only in the mask, so a device that
  // runs one at a tile runs the other at the same tile.
  const std::vector<std::string> variants = Strings(text, "variants");
  EXPECT_TRUE(Contains(variants, "full")) << "declared attention variant: full";
  EXPECT_TRUE(Contains(variants, "sliding"))
      << "declared attention variant: sliding";
  EXPECT_TRUE(variants.size() == 2)
      << "caps.json declares exactly the two variants";
  EXPECT_TRUE(text.find("\"tile_rows\"") != std::string::npos)
      << "caps.json declares the attention tile the variants run at";
  std::printf("cpu caps: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
