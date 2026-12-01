// The capability declaration gate: `backends/cuda/caps.json` against the mask
// `GetCaps()` actually reports, and against the registrations the planner
// reads.
//
// This is the test that makes `caps.json` the single source instead of a
// second, decorative list (section 6; docs/contract.md, the four places a bit
// name appears). It holds three things together:
//
//   1. Every bit string in the file names a capability the header defines. A
//      name with no constant is a failure by name, never a silent drop.
//   2. Every bit `GetCaps()` reports for this device is a bit the file declares
//      for it. The mask may therefore not grow a bit the declaration does not
//      carry, which is what "no second hand-written capability list" means once
//      it is checkable.
//   3. Every capability bit declared for this device is either reported or is a
//      precision bit the silicon cannot honour. The reverse direction needs the
//      caps.json-derived profile entry to carry a mask, so it reports the
//      pending derivation rather than passing silently when the entry is empty.
//
// It also cross-checks the parts of the mask that promise an implementation: an
// `override_*` bit in the mask must correspond to an entry in
// `RegisteredFusedOverrides`, because a device that claims a fused override the
// backend does not register sends the planner looking for a family that is not
// there.
//
// The file is read through the runfiles path in argv[1] (`data` + `$(rootpath)`
// in BUILD.bazel), the same way the sequence oracle test reads its fixture.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "backends/cuda/caps_names.h"
#include "backends/cuda/device.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/device_profile.h"
#include "nanochat/kernels.h"
#include "nanochat/plan.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"

// The project's tests are plain `main` binaries with a failure counter, so the
// helpers are local rather than a framework.
namespace {

using ::absl_testing::IsOk;

using nanochat::Caps;
using nanochat::FusedOverride;

std::string BitNames(std::uint64_t mask) {
  std::string names;
  for (int i = 0; i < 64; ++i) {
    const std::uint64_t bit = std::uint64_t{1} << i;
    if ((mask & bit) == 0) continue;
    const char* name = nanochat::cuda_backend::CapabilityNameForBit(bit);
    if (!names.empty()) names += ", ";
    if (name != nullptr) {
      names += name;
    } else {
      names += "bit " + std::to_string(i) + " (no vocabulary name)";
    }
  }
  return names.empty() ? "(none)" : names;
}

absl::StatusOr<std::string> ReadFile(const char* path) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) {
    return absl::NotFoundError(std::string("cannot open ") + path);
  }
  std::string text;
  char buffer[4096];
  std::size_t read = 0;
  while ((read = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    text.append(buffer, read);
  }
  std::fclose(file);
  return text;
}

// The next double-quoted string at or after `pos`, with `pos` advanced past it.
bool NextQuoted(const std::string& text, std::size_t* pos, std::string* out) {
  const std::size_t open = text.find('"', *pos);
  if (open == std::string::npos) return false;
  const std::size_t close = text.find('"', open + 1);
  if (close == std::string::npos) return false;
  *out = text.substr(open + 1, close - open - 1);
  *pos = close + 1;
  return true;
}

// One `devices[]` entry: the join key and the bit names it declares.
struct DeviceEntry {
  std::string name;
  std::vector<std::string> features;
};

// A deliberately small reader: the file is ours, and the only structure this
// test needs is `"name": "<device>"` followed by `"features": [ "<bit>", ... ]`
// inside each device object. A real JSON parser would hide which bytes the test
// relies on, and this test is about the bytes.
absl::StatusOr<std::vector<DeviceEntry>> ParseDevices(const std::string& text) {
  std::vector<DeviceEntry> devices;
  std::size_t pos = 0;
  while (true) {
    const std::size_t name_key = text.find("\"name\":", pos);
    if (name_key == std::string::npos) break;
    std::size_t cursor = name_key + std::strlen("\"name\":");
    DeviceEntry entry;
    if (!NextQuoted(text, &cursor, &entry.name)) {
      return absl::InvalidArgumentError("a \"name\" key has no string value");
    }
    const std::size_t features_key = text.find("\"features\":", cursor);
    if (features_key == std::string::npos) {
      return absl::InvalidArgumentError("the device \"" + entry.name +
                                        "\" declares no \"features\" list");
    }
    const std::size_t open_bracket = text.find('[', features_key);
    const std::size_t close_bracket = open_bracket == std::string::npos
                                          ? std::string::npos
                                          : text.find(']', open_bracket);
    if (open_bracket == std::string::npos ||
        close_bracket == std::string::npos) {
      return absl::InvalidArgumentError("the \"features\" list of \"" +
                                        entry.name + "\" is not an array");
    }
    const std::size_t inner_begin = open_bracket + 1;
    const std::string inner =
        text.substr(inner_begin, close_bracket - inner_begin);
    std::size_t cursor_inner = 0;
    std::string feature;
    while (NextQuoted(inner, &cursor_inner, &feature)) {
      entry.features.push_back(feature);
    }
    pos = close_bracket + 1;
    devices.push_back(std::move(entry));
  }
  return devices;
}

std::uint64_t BitsForNames(const std::vector<std::string>& names,
                           const std::string& device) {
  std::uint64_t mask = 0;
  for (const std::string& name : names) {
    std::uint64_t bit = 0;
    const bool known =
        nanochat::cuda_backend::ParseCapabilityName(name.c_str(), &bit);
    EXPECT_TRUE(known) << "the device \"" + device +
                              "\" declares the capability name \"" + name +
                              "\", which the bits table of docs/contract.md, "
                              "version 1, does not define (or "
                              "which has no constant in "
                              "include/nanochat/tensor.h). A name with "
                              "no mapping is an error, never a dropped row.";
    if (!known) continue;
    EXPECT_EQ((mask & bit), 0u)
        << "the device \"" + device + "\" declares \"" + name +
               "\" twice; a caps file lists each bit once";
    mask |= bit;
  }
  return mask;
}

}  // namespace

TEST(CapsTest, Harness) {
  nanochat::RequireSandboxOrDie("test");
  std::printf("caps declaration test\n");
  ASSERT_GE(nanochat::TestArguments().size(), 1u)
      << "the target names 1 fixture(s)";

  const absl::StatusOr<std::string> read =
      ReadFile(nanochat::TestArguments()[0].c_str());
  ASSERT_THAT(read, IsOk());
  ASSERT_FALSE(read->empty());
  const std::string& text = *read;

  // --- the declaration's own shape -----------------------------------------
  // //
  EXPECT_NE(text.find("\"capability_vocabulary\": 3"), std::string::npos)
      << "caps.json does not declare capability vocabulary 3 "
         "(docs/contract.md, current versions: a backend declares the "
         "vocabulary it speaks)";
  EXPECT_NE(text.find("\"backend\": \"cuda\""), std::string::npos)
      << "caps.json does not name the cuda backend";

  const absl::StatusOr<std::vector<DeviceEntry>> parsed = ParseDevices(text);
  ASSERT_THAT(parsed, IsOk());
  ASSERT_FALSE(parsed->empty()) << "caps.json declares no device entry";
  const std::vector<DeviceEntry>& devices = *parsed;

  // --- every name in the file maps to a constant ---------------------------
  // //
  std::vector<std::pair<std::string, std::uint64_t>> declared;
  declared.reserve(devices.size());
  for (const DeviceEntry& entry : devices) {
    EXPECT_FALSE(entry.features.empty())
        << "the device \"" + entry.name +
               "\" declares no capability at all; "
               "a device with no primitive tier is non-conformant, so it does "
               "not "
               "belong in the file";
    declared.emplace_back(entry.name, BitsForNames(entry.features, entry.name));
  }
  std::printf("  %zu device declaration(s) read\n", devices.size());

  // --- the mask GetCaps() reports ----------------------------------------- //
  const Caps caps = nanochat::kernels::GetCaps();
  std::printf("  device \"%s\", compute %d.%d, mask: %s\n", caps.device_name,
              caps.compute_major, caps.compute_minor,
              BitNames(caps.feature_mask).c_str());

  // Dtype support reads its precision bit from the mask. fp8 dtype tags read
  // storage support; the scaled GEMM gate remains a separate bit.
  auto expect_dtype = [&](nanochat::DType dtype, std::uint64_t bit,
                          const char* what) {
    const bool from_mask = (caps.feature_mask & bit) != 0;
    EXPECT_EQ(caps.Supports(dtype), from_mask)
        << std::string("Caps::Supports(") + what + ") disagrees with " +
               "feature_mask";
  };
  expect_dtype(nanochat::DType::kFp32, nanochat::kFeatureFp32, "kFp32");
  expect_dtype(nanochat::DType::kBf16, nanochat::kFeatureBf16, "kBf16");
  expect_dtype(nanochat::DType::kFp8E4M3, nanochat::kFeatureFp8Storage,
               "kFp8E4M3");
  expect_dtype(nanochat::DType::kFp8E5M2, nanochat::kFeatureFp8Storage,
               "kFp8E5M2");

  // --- the mask's precision bits are the silicon's -------------------------
  // // A declaration may not grant a precision bit the GPU lacks
  // (docs/contract.md, precision is declared like anything else): the four
  // precision bits are a fact the runtime answers, and the test recomputes them
  // from the reported compute capability rather than from the file.
  const std::uint64_t precision_bits =
      nanochat::kFeatureFp32 | nanochat::kFeatureBf16 |
      nanochat::kFeatureFp8Storage | nanochat::kFeatureFp8Gemm;
  const std::uint64_t silicon = nanochat::cuda_backend::PrecisionFeatureBits(
      caps.compute_major, caps.compute_minor);
  EXPECT_EQ((caps.feature_mask & precision_bits), silicon)
      << "the precision bits in feature_mask (" +
             BitNames(caps.feature_mask & precision_bits) +
             ") are not what compute capability " +
             std::to_string(caps.compute_major) + "." +
             std::to_string(caps.compute_minor) + " reports (" +
             BitNames(silicon) + ")";

  // --- the declaration this device's mask must agree with ------------------
  // //
  const nanochat::DeviceProfile* profile =
      nanochat::FindDeviceProfile(caps.device_name);
  const std::string join_key = profile != nullptr ? profile->name : "";
  if (profile == nullptr) {
    std::printf(
        "  NOTE: \"%s\" is not in the derived profile table, so there is no "
        "caps.json entry to compare against; the mask holds only what the "
        "silicon reports\n",
        caps.device_name);
  }
  std::uint64_t declared_json = 0;
  bool found = false;
  for (const std::pair<std::string, std::uint64_t>& entry : declared) {
    if (entry.first == join_key) {
      declared_json = entry.second;
      found = true;
    }
  }

  EXPECT_FALSE(profile != nullptr && !found)
      << "the derived profile table has the entry \"" + join_key +
             "\" and caps.json does not declare it; the table may not hold a "
             "device the declaration file does not describe";

  if (found) {
    // Direction 1, always checked: no bit in the mask that the file does not
    // declare for this device. This is the "single source" property.
    const std::uint64_t undeclared = caps.feature_mask & ~declared_json;
    EXPECT_EQ(undeclared, 0u)
        << "GetCaps() reports bit(s) caps.json does not declare for \"" +
               join_key + "\": " + BitNames(undeclared) +
               ". The mask combines device claims, build-owned features, and "
               "the "
               "silicon's precision bits, so an undeclared bit means a second "
               "capability list grew somewhere.";
    // Direction 2, checked when the derivation has run: the bits the file
    // declares are the bits the mask carries, minus the precision the silicon
    // withholds.
    const std::uint64_t withheld = precision_bits & ~silicon;
    const std::uint64_t missing =
        declared_json & ~caps.feature_mask & ~withheld;
    const std::uint64_t from_profile =
        nanochat::cuda_backend::DeclaredFeatureMask(caps.device_name);
    if ((from_profile & ~precision_bits) == 0) {
      std::printf(
          "  NOTE: the derived profile entry for \"%s\" carries no device "
          "mask, so the caps.json derivation (src/spec/device_profile.cc) has "
          "not "
          "run yet; direction 2 is reported instead of asserted: %s\n",
          join_key.c_str(), BitNames(missing).c_str());
    } else
      EXPECT_EQ(missing, 0u)
          << "caps.json declares for \"" + join_key + "\" the bit(s) " +
                 BitNames(missing) +
                 " that GetCaps() does not report; the profile entry and the "
                 "declaration file disagree";
  }

  // --- a claimed override must be a registered override ------------------- //
  // A device that claims an `override_*` bit while the backend registers no
  // family behind it sends the planner looking for an implementation that is
  // not there, which is the dead-code asymmetry `docs/contract.md`, what is
  // not a bit, describes from the other side.
  int registration_count = 0;
  const FusedOverride* registrations =
      nanochat::RegisteredFusedOverrides(&registration_count);
  const nanochat::FusedOverride* registrations_checked = registrations;
  std::uint64_t registered_bits = 0;
  for (int i = 0; i < registration_count && registrations_checked != nullptr;
       ++i) {
    registered_bits |= registrations_checked[i].capability;
    // The diagnostic names both spellings, so a reviewer can compare the caps
    // file against the header without opening two files.
    std::printf("  registration %d: %s <- %s, gated on %s (%s)\n", i,
                registrations_checked[i].family,
                registrations_checked[i].composition,
                nanochat::cuda_backend::CapabilityNameForBit(
                    registrations_checked[i].capability) != nullptr
                    ? nanochat::cuda_backend::CapabilityNameForBit(
                          registrations_checked[i].capability)
                    : "(unnamed)",
                nanochat::cuda_backend::CapabilityConstantForBit(
                    registrations_checked[i].capability) != nullptr
                    ? nanochat::cuda_backend::CapabilityConstantForBit(
                          registrations_checked[i].capability)
                    : "(no header constant)");
    EXPECT_NE(nanochat::cuda_backend::CapabilityNameForBit(
                  registrations_checked[i].capability),
              nullptr)
        << std::string("the registration for \"") +
               registrations_checked[i].family +
               "\" is gated on a capability bit with no vocabulary name";
  }
  const std::uint64_t override_bits = nanochat::kFeatureOverrideRmsNorm |
                                      nanochat::kFeatureOverrideQkPrep |
                                      nanochat::kFeatureOverrideClassifier;
  const std::uint64_t claimed_unregistered =
      caps.feature_mask & override_bits & ~registered_bits;
  EXPECT_EQ(claimed_unregistered, 0u)
      << "the mask claims the override bit(s) " +
             BitNames(claimed_unregistered) +
             " with no entry in RegisteredFusedOverrides";
  std::printf("  %d fused override registration(s)\n", registration_count);
  std::printf("caps: ok\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
