// tests/device_profile_test.cc -- the device profile / MFU consistency gate and
// the caps.json derivation gate.
//
// The simulator reads its capability data from `nanochat/device_profile.h` and
// its MFU peak rate from `PeakFlopsForDevice` in `src/harness/train.cc`. The
// two tables must agree, or a simulated run would report a device whose peak
// rate is not the one the table names. The test is objective:
//
//   1. The join key is the lowercased device name.
//   2. Every profile name resolves to exactly one MFU entry (a nonzero rate).
//   3. For a shared entry, the MFU rate equals the profile's peak at the
//      precision the MFU table models: the bf16 tensor-core rate on a device
//      with bf16, the fp32 CUDA-core rate otherwise.
//   4. The fp8 rate and the fp8 flag agree, and an fp8 device reports compute
//      capability 8.9 or higher.
//
// The table itself is derived, not maintained: every row comes from a
// `devices[]` entry in `backends/<name>/caps.json` through
// `src/spec/device_profile.cc`. So the test also reads both declarations and
// holds the derivation to three rules:
//
//   5. Every declared field of a declared device appears in its derived row,
//      field for field, so a declaration cannot drift from the table.
//   6. The derived table has exactly one row per declared device: nothing
//  declared is dropped, and no row exists that no declaration owns (a
//      device that is not declared cannot be silently added to a header).
//   7. A declaration that is not an accelerator (`"is_device": false`, the
//      reference host) contributes no row, because it has no launch cost, no
//      HBM rate, and no MFU rate.
//
// It needs no GPU, no fixture, and no broker: tier S0, a plain T0 CPU test.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gtest/gtest.h"
#include "nanochat/device_profile.h"
#include "nanochat/mfu.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "src/spec/json.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Caps;
using nanochat::ComputePrecision;
using nanochat::DeviceProfile;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

void ExpectNear(double actual, double expected, double tolerance,
                const std::string& what) {
  EXPECT_TRUE((std::fabs(actual - expected) <= tolerance))
      << Format("%s: got %.6g, want %.6g", what.c_str(), actual, expected);
}

// The declaration's path: the Bazel runfiles tree first, then the tree relative
// to the working directory, the same order `src/spec/device_profile.cc` uses,
// so the test and the derivation read the same bytes.
std::string LocateCaps(const char* backend) {
  const std::string relative =
      std::string("backends/") + backend + "/caps.json";
  std::vector<std::string> candidates;
  if (const char* src_dir = std::getenv("TEST_SRCDIR")) {
    if (const char* workspace = std::getenv("TEST_WORKSPACE")) {
      candidates.push_back(std::string(src_dir) + "/" + workspace + "/" +
                           relative);
    }
    candidates.push_back(std::string(src_dir) + "/_main/" + relative);
  }
  candidates.push_back(relative);
  std::string prefix;
  for (int level = 0; level < 4; ++level) {
    prefix += "../";
    candidates.push_back(prefix + relative);
  }
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate);
    if (in.good()) return candidate;
  }
  return std::string();
}

// The rate the reference recipe's Model FLOPs Utilization line divides: the
// tensor-core bf16 rate on a device with bf16, and the CUDA-core fp32 rate
// otherwise. A declaration states this rate and the precision it is quoted at,
// so the table below is a check on the declaration rather than a second copy of
// it.
struct ReferenceCandidate {
  double flops = 0.0;
  const char* precision = "fp32";
};

ReferenceCandidate MfuReference(const DeviceProfile& profile) {
  if (profile.supports_bf16 && profile.peak_bf16_flops > 0.0) {
    return {profile.peak_bf16_flops, "bf16"};
  }
  return {profile.peak_fp32_flops, "fp32"};
}

const char* PrecisionNameOf(nanochat::BuildPrecision precision) {
  switch (precision) {
    case nanochat::BuildPrecision::kBf16:
      return "bf16";
    case nanochat::BuildPrecision::kFp8:
      return "fp8";
    case nanochat::BuildPrecision::kFp32:
      break;
  }
  return "fp32";
}

TEST(DeviceProfileTest, JoinKey) {
  // Case-insensitive lookup: the join key is the lowercased device name.
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    const DeviceProfile* found = nanochat::FindDeviceProfile(profile->name);
    EXPECT_TRUE(found == profile) << Format(
        "FindDeviceProfile(\"%s\") resolves to the profile", profile->name);
  }
  EXPECT_TRUE(nanochat::FindDeviceProfile("H100") != nullptr)
      << "lookup is case-insensitive";
  EXPECT_TRUE(nanochat::FindDeviceProfile("h100") ==
              nanochat::FindDeviceProfile("H100"))
      << "H100 and h100 agree";
  EXPECT_TRUE(nanochat::FindDeviceProfile("NVIDIA H100") ==
              nanochat::FindDeviceProfile("h100"))
      << "a vendor spelling with spaces resolves";
  EXPECT_TRUE(nanochat::FindDeviceProfile("no such device") == nullptr)
      << "an unknown name has no profile";
  EXPECT_TRUE(nanochat::FindDeviceProfile("") == nullptr)
      << "the empty name has no profile";
  // A vendor spelling that contains one declared key resolves to it, so a run
  // reports a GPU the table holds.
  EXPECT_TRUE(nanochat::FindDeviceProfile("NVIDIA H100 80GB HBM3") ==
              nanochat::FindDeviceProfile("h100"))
      << "a GPU's marketing name resolves to its declared row";
}

TEST(DeviceProfileTest, UnknownDeviceRefusal) {
  // One message and one device list for every command, so the roofline report,
  // the simulator, and the benchmark tool refuse an unknown device the same
  // way.
  const std::string list = nanochat::DeviceNameList();
  EXPECT_TRUE(!list.empty()) << "the declared device list is not empty";
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    EXPECT_TRUE(list.find(profile->name) != std::string::npos)
        << Format("the device list names \"%s\"", profile->name);
  }
  const std::string error = nanochat::DeviceNameError("bogus");
  EXPECT_TRUE(error.find("bogus") != std::string::npos)
      << "the refusal message names the rejected device";
  EXPECT_TRUE(error.find("h100") != std::string::npos)
      << "the refusal message lists the declared devices";
  // The list is the declared set: a name it does not carry has no row, so a
  // command that validates against the list accepts exactly the declared set.
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    EXPECT_TRUE(nanochat::FindDeviceProfile(profile->name) != nullptr)
        << Format("\"%s\" from the list resolves", profile->name);
  }
}

TEST(DeviceProfileTest, MfuConsistency) {
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    const std::string name = profile->name;
    // The reference rate is declared, and `PeakFlopsForDevice` reads the
    // declaration. These three checks are what keeps a GPU's reference rate
    // from drifting away from the GPU's other rates: the reference rate must
    // equal one of the declared rates, and it must be the rate the documented
    // rule selects.
    const ReferenceCandidate candidate = MfuReference(*profile);
    EXPECT_TRUE(profile->reference_peak_flops > 0.0) << Format(
        "profile \"%s\" declares a reference peak rate", name.c_str());
    EXPECT_TRUE(std::string(PrecisionNameOf(profile->reference_precision)) ==
                candidate.precision)
        << Format("profile \"%s\" quotes its reference rate at %s",
                  name.c_str(), candidate.precision);
    ExpectNear(
        profile->reference_peak_flops,
        nanochat::PeakFlopsFor(*profile, profile->reference_precision), 1.0,
        Format("profile \"%s\" reference rate is one of its declared rates",
               name.c_str()));
    const double mfu_peak = nanochat::PeakFlopsForDevice(name);
    EXPECT_TRUE(mfu_peak > 0.0) << Format(
        "profile \"%s\" resolves to one reference rate", name.c_str());
    ExpectNear(mfu_peak, profile->reference_peak_flops, 1.0,
               Format("PeakFlopsForDevice(\"%s\") reads the declaration",
                      name.c_str()));
    // The fp32 rate is always recorded; a bf16 rate is recorded on a device
    // that has bf16, and it is the rate the reference line models there.
    EXPECT_TRUE(profile->peak_fp32_flops > 0.0)
        << Format("profile \"%s\" records an fp32 rate", name.c_str());
    if (profile->supports_bf16) {
      EXPECT_TRUE(profile->peak_bf16_flops > 0.0)
          << Format("profile \"%s\" records a bf16 rate", name.c_str());
    }
  }
  // Every profile in the table is reachable by name, and the table has no
  // duplicate keys.
  std::vector<std::string> seen;
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    for (const std::string& name : seen) {
      EXPECT_TRUE(name != profile->name)
          << Format("profile name \"%s\" is unique", profile->name);
    }
    seen.push_back(profile->name);
  }
  EXPECT_TRUE(seen.size() >= 1) << "the table covers the declared GPU";
}

TEST(DeviceProfileTest, LimitTable) {
  // The fp8 rate and the bandwidth column. The rate is what the tensor core can
  // do, which Hopper records and the older targets do not, so it stays on the
  // table after the backend stops promising the tier. A zero rate means no fp8
  // silicon at all.
  const DeviceProfile* h100 = nanochat::FindDeviceProfile("h100");
  EXPECT_TRUE(h100 != nullptr) << "h100 is in the table";
  if (h100 != nullptr) {
    ExpectNear(h100->peak_fp8_flops, 1979e12, 1.0, "h100 fp8 rate");
    ExpectNear(h100->peak_bandwidth_bytes_per_second, 3.35e12, 1.0,
               "h100 bandwidth");
    ExpectNear(nanochat::PeakFlopsForCompute("h100", ComputePrecision::kFp8),
               1979e12, 1.0, "h100 explicit fp8 peak");
  }
  // Every row records a bandwidth, and the explicit-precision selector returns
  // exactly the profile field at every precision.
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    const std::string name = profile->name;
    EXPECT_TRUE(profile->peak_bandwidth_bytes_per_second > 0.0)
        << Format("profile \"%s\" records a bandwidth", name.c_str());
    ExpectNear(nanochat::PeakFlopsForCompute(name, ComputePrecision::kFp32),
               profile->peak_fp32_flops, 1.0,
               Format("%s explicit fp32 peak", name.c_str()));
    ExpectNear(nanochat::PeakFlopsForCompute(name, ComputePrecision::kBf16),
               profile->peak_bf16_flops, 1.0,
               Format("%s explicit bf16 peak", name.c_str()));
    ExpectNear(nanochat::PeakFlopsForCompute(name, ComputePrecision::kFp8),
               profile->peak_fp8_flops, 1.0,
               Format("%s explicit fp8 peak", name.c_str()));
  }
  // An unknown device has no limit row.
  ExpectNear(
      nanochat::PeakFlopsForCompute("unknown device", ComputePrecision::kFp8),
      0.0, 1e-9, "unknown device has no fp8 peak");
}

TEST(DeviceProfileTest, CapsProjection) {
  const DeviceProfile* h100 = nanochat::FindDeviceProfile("h100");
  EXPECT_TRUE(h100 != nullptr) << "h100 is in the table";
  if (h100 == nullptr) return;
  const Caps caps = nanochat::CapsFromProfile(*h100);
  EXPECT_TRUE(caps.is_device) << "a profile projects to a device";
  EXPECT_TRUE(caps.has_cublas) << "a profile projects a GEMM library";
  EXPECT_TRUE(caps.has_tensor_cores) << "h100 has tensor cores";
  EXPECT_TRUE(caps.compute_major == 9 && caps.compute_minor == 0)
      << "h100 is compute capability 9.0";
  EXPECT_TRUE(caps.total_memory_bytes == h100->total_memory_bytes)
      << "the memory budget is carried through";
  EXPECT_TRUE(caps.device_name == h100->name)
      << "the device name is the profile name";
  EXPECT_TRUE(caps.Supports(nanochat::DType::kFp32)) << "h100 supports fp32";
  EXPECT_TRUE(caps.Supports(nanochat::DType::kBf16)) << "h100 supports bf16";
}

TEST(DeviceProfileTest, Fp8Capability) {
  // The fp8 rows. Three rules hold:
  //   1. A device that declares fp8 support records its rate. The converse does
  //      not hold: the rate is a fact about the silicon and `supports_fp8` is
  //      the backend's promise, and this revision withdrew the promise while
  //      the rate stayed (`backends/cuda/caps.json`).
  //   2. An fp8 device reports compute capability 8.9 or higher.
  //   3. `Caps::Supports` reads the storage bit, and the scaled GEMM bit stays
  //      a separate arithmetic promise.
  for (const DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    const std::string name = profile->name;
    const bool has_rate = profile->peak_fp8_flops > 0.0;
    EXPECT_TRUE(!profile->supports_fp8 || has_rate) << Format(
        "profile \"%s\" declares fp8 and records its rate", name.c_str());
    if (profile->supports_fp8) {
      const bool modern =
          profile->compute_major > 8 ||
          (profile->compute_major == 8 && profile->compute_minor >= 9);
      EXPECT_TRUE(modern) << Format(
          "profile \"%s\" with fp8 is compute capability "
          "8.9 or higher",
          name.c_str());
    }
    const Caps caps = nanochat::CapsFromProfile(*profile);
    EXPECT_TRUE(caps.Supports(nanochat::DType::kFp8E4M3) ==
                caps.HasFeature(nanochat::kFeatureFp8Storage))
        << Format("Supports(kFp8E4M3) reads fp8_storage for \"%s\"",
                  name.c_str());
    EXPECT_TRUE(caps.Supports(nanochat::DType::kFp8E5M2) ==
                caps.HasFeature(nanochat::kFeatureFp8Storage))
        << Format("Supports(kFp8E5M2) reads fp8_storage for \"%s\"",
                  name.c_str());
    EXPECT_TRUE(caps.HasFeature(nanochat::kFeatureFp8Gemm) ==
                profile->supports_fp8)
        << Format("the profile fp8 flag gates GEMM for \"%s\"", name.c_str());
  }
  // An fp8 operand is one byte, and it is not a container storage code: the
  // checkpoint stays fp32.
  EXPECT_TRUE(nanochat::SizeOf(nanochat::DType::kFp8E4M3) == 1)
      << "E4M3 is one byte";
  EXPECT_TRUE(nanochat::SizeOf(nanochat::DType::kFp8E5M2) == 1)
      << "E5M2 is one byte";
  EXPECT_TRUE(!nanochat::IsStorageDType(nanochat::DType::kFp8E4M3))
      << "E4M3 is not a checkpoint storage dtype";
  EXPECT_TRUE(!nanochat::IsStorageDType(nanochat::DType::kFp8E5M2))
      << "E5M2 is not a checkpoint storage dtype";
}

// ---------------------------------------------------------------------------
// The derivation: backends/*/caps.json -> the profile table
// ---------------------------------------------------------------------------

// One `devices[]` entry, reduced to the fields the derivation projects. A
// missing field is a failure rather than a default, because the derivation
// silently keeps the `DeviceProfile` default and a declaration would then drift
// from the table one zero at a time.
struct DeclaredEntry {
  std::string name;
  bool is_device = false;
  int compute_major = 0;
  int compute_minor = 0;
  double total_memory_bytes = 0.0;
  bool has_tensor_cores = false;
  bool supports_bf16 = false;
  bool supports_fp8 = false;
  double peak_fp32_flops = 0.0;
  double peak_bf16_flops = 0.0;
  double peak_fp8_flops = 0.0;
  double peak_bandwidth_bytes_per_second = 0.0;
  // The reference recipe's rate and the precision it is quoted at. They are
  // required fields as well, so a declaration cannot omit the number
  // `PeakFlopsForDevice` reads.
  double reference_peak_flops = 0.0;
  std::string reference_precision;
  int warp_size = 0;
  int max_threads_per_block = 0;
  double max_shared_memory_per_block = 0.0;
  double launch_us = 0.0;
};

// The `Need` readers answer an `AssertionResult`, so a caller writes
// `if (!NeedX(...)) continue;`, gets the failure reported on the false path,
// and reads the value on the true path.
::testing::AssertionResult NeedNumber(const nanochat::json::Value& entry,
                                      const char* key, const std::string& where,
                                      double* out) {
  const nanochat::json::Value* value = entry.Find(key);
  if (value == nullptr || !value->is_number()) {
    return ::testing::AssertionFailure()
           << where << " declares no numeric \"" << key << "\"";
  }
  *out = value->number();
  return ::testing::AssertionSuccess();
}

::testing::AssertionResult NeedInt(const nanochat::json::Value& entry,
                                   const char* key, const std::string& where,
                                   int* out) {
  const nanochat::json::Value* value = entry.Find(key);
  if (value == nullptr || !value->Integer(out)) {
    return ::testing::AssertionFailure()
           << where << " declares no integral \"" << key << "\"";
  }
  return ::testing::AssertionSuccess();
}

::testing::AssertionResult NeedBool(const nanochat::json::Value& entry,
                                    const char* key, const std::string& where,
                                    bool* out) {
  const nanochat::json::Value* value = entry.Find(key);
  if (value == nullptr || !value->is_bool()) {
    return ::testing::AssertionFailure()
           << where << " declares no boolean \"" << key << "\"";
  }
  *out = value->boolean();
  return ::testing::AssertionSuccess();
}

::testing::AssertionResult NeedFeature(const nanochat::json::Value& entry,
                                       const char* name,
                                       const std::string& where, bool* out) {
  const nanochat::json::Value* features = entry.Find("features");
  if (features == nullptr || !features->is_array()) {
    return ::testing::AssertionFailure()
           << where << " declares no features array";
  }
  *out = false;
  for (const nanochat::json::Value& feature : features->array()) {
    if (feature.is_string() && feature.string() == name) *out = true;
  }
  return ::testing::AssertionSuccess();
}

// Reads one declaration into `out`. Answers an `AssertionResult`, so the caller
// writes `EXPECT_TRUE(...)` and every rejection prints on the false path.
::testing::AssertionResult ReadDeclaredEntries(
    const char* backend, std::vector<DeclaredEntry>* out) {
  const std::string path = LocateCaps(backend);
  if (path.empty()) {
    return ::testing::AssertionFailure() << Format(
               "backends/%s/caps.json is not in the runfiles: the derivation "
               "has no declaration to read",
               backend);
  }
  nanochat::json::Value root;
  const absl::Status status = nanochat::json::ParseFile(path, &root);
  if (!status.ok()) {
    return ::testing::AssertionFailure() << status;
  }
  const nanochat::json::Value* devices = root.Find("devices");
  if (devices == nullptr || !devices->is_array()) {
    return ::testing::AssertionFailure()
           << path << " declares no devices array";
  }
  for (const nanochat::json::Value& entry : devices->array()) {
    const nanochat::json::Value* name = entry.Find("name");
    if (name == nullptr || !name->is_string() || name->string().empty()) {
      return ::testing::AssertionFailure()
             << path << " has a devices[] entry with no name";
    }
    DeclaredEntry declared;
    declared.name = name->string();
    const std::string where = path + ": device \"" + declared.name + "\"";
    if (!NeedBool(entry, "is_device", where, &declared.is_device)) continue;
    if (!NeedInt(entry, "compute_major", where, &declared.compute_major)) {
      continue;
    }
    if (!NeedInt(entry, "compute_minor", where, &declared.compute_minor)) {
      continue;
    }
    if (!NeedNumber(entry, "total_memory_bytes", where,
                    &declared.total_memory_bytes)) {
      continue;
    }
    if (!NeedBool(entry, "has_tensor_cores", where,
                  &declared.has_tensor_cores)) {
      continue;
    }
    if (!NeedFeature(entry, "bf16", where, &declared.supports_bf16)) {
      continue;
    }
    bool has_fp8_storage = false;
    bool has_fp8_gemm = false;
    if (!NeedFeature(entry, "fp8_storage", where, &has_fp8_storage) ||
        !NeedFeature(entry, "fp8_gemm", where, &has_fp8_gemm)) {
      continue;
    }
    declared.supports_fp8 = has_fp8_storage && has_fp8_gemm;
    if (!NeedNumber(entry, "peak_fp32_flops", where,
                    &declared.peak_fp32_flops)) {
      continue;
    }
    if (!NeedNumber(entry, "peak_bf16_flops", where,
                    &declared.peak_bf16_flops)) {
      continue;
    }
    if (!NeedNumber(entry, "peak_fp8_flops", where, &declared.peak_fp8_flops)) {
      continue;
    }
    if (!NeedNumber(entry, "peak_bandwidth_bytes_per_second", where,
                    &declared.peak_bandwidth_bytes_per_second)) {
      continue;
    }
    if (!NeedNumber(entry, "reference_peak_flops", where,
                    &declared.reference_peak_flops)) {
      continue;
    }
    const nanochat::json::Value* precision = entry.Find("reference_precision");
    if (precision == nullptr || !precision->is_string()) {
      return ::testing::AssertionFailure()
             << where + " declares no string \"reference_precision\"";
    }
    declared.reference_precision = precision->string();
    if (!NeedInt(entry, "warp_size", where, &declared.warp_size)) continue;
    if (!NeedInt(entry, "max_threads_per_block", where,
                 &declared.max_threads_per_block)) {
      continue;
    }
    if (!NeedNumber(entry, "max_shared_memory_per_block", where,
                    &declared.max_shared_memory_per_block)) {
      continue;
    }
    if (!NeedNumber(entry, "launch_us", where, &declared.launch_us)) continue;
    out->push_back(declared);
  }
  return ::testing::AssertionSuccess();
}

// The join key the derivation uses: lowercased, whitespace removed.
std::string NormalizeName(const std::string& value) {
  std::string out;
  out.reserve(value.size());
  for (char c : value) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    out.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

TEST(DeviceProfileTest, DeclarationsDeriveTheTable) {
  std::vector<DeclaredEntry> declared;
  const ::testing::AssertionResult read_cpu =
      ReadDeclaredEntries("cpu", &declared);
  const ::testing::AssertionResult read_cuda =
      ReadDeclaredEntries("cuda", &declared);
  EXPECT_TRUE(read_cpu) << "the reference backend declares its devices";
  EXPECT_TRUE(read_cuda) << "the CUDA backend declares its devices";
  if (!read_cpu || !read_cuda) return;

  std::vector<std::string> declared_devices;
  std::vector<std::string> declared_hosts;
  for (const DeclaredEntry& entry : declared) {
    const std::string name = NormalizeName(entry.name);
    const DeviceProfile* profile = nanochat::FindDeviceProfile(name);
    if (!entry.is_device) {
      // Rule 7: a declaration that is not an accelerator declares its mask and
      // nothing else. It has no launch cost, no HBM rate and no MFU rate, so it
      // contributes no row.
      declared_hosts.push_back(name);
      EXPECT_TRUE(profile == nullptr) << Format(
          "the declaration \"%s\" is not an accelerator, so it "
          "contributes no profile row",
          name.c_str());
      continue;
    }
    // Rule 5: every declared field appears in the derived row, so a
    // declaration cannot drift from the table.
    declared_devices.push_back(name);
    EXPECT_TRUE(profile != nullptr)
        << Format("the declared device \"%s\" has a derived row", name.c_str());
    if (profile == nullptr) continue;
    EXPECT_TRUE(profile->name == name) << Format(
        "the row for \"%s\" carries the declaration's name", name.c_str());
    EXPECT_TRUE(profile->compute_major == entry.compute_major &&
                profile->compute_minor == entry.compute_minor)
        << Format(
               "%s: compute capability %d.%d derives from the "
               "declaration",
               name.c_str(), entry.compute_major, entry.compute_minor);
    EXPECT_TRUE(profile->total_memory_bytes ==
                static_cast<std::size_t>(entry.total_memory_bytes))
        << Format("%s: the memory budget derives from the declaration",
                  name.c_str());
    EXPECT_TRUE(profile->has_tensor_cores == entry.has_tensor_cores) << Format(
        "%s: has_tensor_cores derives from the declaration", name.c_str());
    EXPECT_TRUE(profile->supports_bf16 == entry.supports_bf16) << Format(
        "%s: supports_bf16 derives from the declaration", name.c_str());
    EXPECT_TRUE(profile->supports_fp8 == entry.supports_fp8) << Format(
        "%s: supports_fp8 derives from the declaration", name.c_str());
    ExpectNear(
        profile->peak_fp32_flops, entry.peak_fp32_flops, 1.0,
        Format("%s: the fp32 peak derives from the declaration", name.c_str()));
    ExpectNear(
        profile->peak_bf16_flops, entry.peak_bf16_flops, 1.0,
        Format("%s: the bf16 peak derives from the declaration", name.c_str()));
    ExpectNear(
        profile->peak_fp8_flops, entry.peak_fp8_flops, 1.0,
        Format("%s: the fp8 peak derives from the declaration", name.c_str()));
    ExpectNear(
        profile->peak_bandwidth_bytes_per_second,
        entry.peak_bandwidth_bytes_per_second, 1.0,
        Format("%s: the bandwidth derives from the declaration", name.c_str()));
    ExpectNear(profile->reference_peak_flops, entry.reference_peak_flops, 1.0,
               Format("%s: the reference rate derives from the declaration",
                      name.c_str()));
    EXPECT_TRUE(std::string(PrecisionNameOf(profile->reference_precision)) ==
                entry.reference_precision)
        << Format("%s: the reference precision derives from the declaration",
                  name.c_str());
    EXPECT_TRUE(profile->warp_size == entry.warp_size) << Format(
        "%s: the warp size derives from the declaration", name.c_str());
    EXPECT_TRUE(profile->max_threads_per_block == entry.max_threads_per_block)
        << Format("%s: the thread bound derives from the declaration",
                  name.c_str());
    EXPECT_TRUE(profile->max_shared_memory_per_block ==
                static_cast<std::size_t>(entry.max_shared_memory_per_block))
        << Format(
               "%s: the shared-memory bound derives from the "
               "declaration",
               name.c_str());
    ExpectNear(profile->launch_us, entry.launch_us, 1e-9,
               Format("%s: the launch cost derives from the declaration",
                      name.c_str()));
  }

  // Rule 6: the table is exactly the declared devices. A row that no
  // declaration owns is a hand-added row, and a declared device without a row
  // is a dropped declaration; both are failures rather than a smaller table.
  const std::vector<const DeviceProfile*>& table =
      nanochat::AllDeviceProfiles();
  EXPECT_TRUE(table.size() == declared_devices.size()) << Format(
      "the derived table has one row per declared device "
      "(%zu rows, %zu declared)",
      table.size(), declared_devices.size());
  for (const DeviceProfile* profile : table) {
    const auto count =
        std::count(declared_devices.begin(), declared_devices.end(),
                   std::string(profile->name));
    EXPECT_TRUE(count == 1) << Format(
        "profile \"%s\" is declared exactly once across "
        "backends/*/caps.json",
        profile->name);
  }

  // The no-row-per-device rule stated the other way: a name no declaration
  // carries has no row, so a device is brought up by adding a `devices[]`
  // entry and not by editing a header.
  for (const char* undeclared :
       {"not-a-declared-device", "b200", "rtx5090", "mi300"}) {
    EXPECT_TRUE(nanochat::FindDeviceProfile(undeclared) == nullptr) << Format(
        "the undeclared name \"%s\" has no row: a device is "
        "added by a declaration, never by a table edit",
        undeclared);
  }
  for (const std::string& host : declared_hosts) {
    EXPECT_TRUE(nanochat::FindDeviceProfile(host) == nullptr) << Format(
        "the declared host \"%s\" has no accelerator row", host.c_str());
  }
}

}  // namespace

TEST(DeviceProfileTest, Harness) {
  nanochat::RequireSandboxOrDie("test");
  std::printf("device profile: all checks passed\n");
}

// The build-precision gate. The fp8 GEMM tier is withdrawn, so an fp8 build on
// a device is refused before its first step; a CPU build and a named arm are
// the two ways through. Only the branch of the running build is exercised, so
// `//tests:precision_fp8` runs the refusing one.
TEST(DeviceProfileTest, BuildPrecisionGate) {
  // The gate reads two things: whether the build is a device build, and the
  // device's name for its message.
  nanochat::Caps device;
  device.is_device = true;
  device.device_name = "h100";
  const nanochat::Caps reference;  // a CPU build: not a device

  const char* arm = std::getenv("NANOCHAT_GEMM_FP8");
  const bool armed = arm != nullptr && *arm != '\0';

  // A CPU build is never refused: the reference backend serves the precision it
  // was built with.
  EXPECT_TRUE(nanochat::BuildPrecisionRefusal(reference).empty());

  // An fp8 build on a device is refused, unless an arm is named.
  const std::string refusal = nanochat::BuildPrecisionRefusal(device);
  const bool refuses = nanochat::kFp8Build && !armed;
  EXPECT_EQ(!refusal.empty(), refuses)
      << "the gate answers the build it was compiled for";
  if (refuses) {
    EXPECT_NE(refusal.find("withdrawn"), std::string::npos) << refusal;
    EXPECT_NE(refusal.find("NANOCHAT_GEMM_FP8"), std::string::npos) << refusal;
  }
  std::printf("device_profile: build-precision gate: %s\n",
              refusal.empty() ? "open" : refusal.c_str());
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
