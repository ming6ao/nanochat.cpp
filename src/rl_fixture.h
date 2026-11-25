#ifndef NANOCHAT_SRC_RL_FIXTURE_H_
#define NANOCHAT_SRC_RL_FIXTURE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "src/record_file.h"

// The RL fixture is the typed-record file under the `NANOORC1`
// magic. It holds the model configuration, the optimizer and schedule
// configuration, the initial parameters, and, per step, one recorded rollout
// (docs/post-training.md Part 1, section 4, docs/distributed.md Part 1,
// section 6.4).
//
// The layout lives in `src/record_file.{h,cc}`, so the file-driven `rl_step`
// binary, the persistent worker, and the oracle tests share one reader. This
// header keeps the RL names as thin wrappers.

namespace nanochat {
namespace rl_fixture {

using Dtype = RecordDType;
using Record = nanochat::Record;

constexpr std::uint32_t kVersion = kRecordFileVersion;
constexpr Dtype kFp32 = RecordDType::kFp32;
constexpr Dtype kInt32 = RecordDType::kInt32;
constexpr Dtype kFp64 = RecordDType::kFp64;
constexpr Dtype kInt64 = RecordDType::kInt64;
constexpr Dtype kUInt8 = RecordDType::kUInt8;

// The 8-byte magic of the RL fixture.
inline constexpr const char* kMagic = "NANOORC1";

// Reads every record of `path`. A missing file, a bad magic, or a malformed
// record is an invalid-argument status, and a read that cannot complete is a
// failure status.
[[nodiscard]] inline absl::Status LoadRecords(const std::string& path,
                                              std::vector<Record>* records) {
  return LoadRecordFile(path, {kMagic}, records);
}

// Writes `records` as one record file; used by the worker's optional smoke
// result file.
[[nodiscard]] inline absl::Status SaveRecords(
    const std::string& path, const std::vector<Record>& records) {
  return SaveRecordFile(path, kMagic, records);
}

using nanochat::FindRecord;

// Typed accessors. The caller has already checked the dtype and the count.
inline std::int32_t IntAt(const Record& record, std::size_t index) {
  return RecordIntAt(record, index);
}

inline float FloatAt(const Record& record, std::size_t index) {
  return RecordFloatAt(record, index);
}

// Builders for the result file.
inline Record MakeInt32(const std::string& name,
                        std::vector<std::uint64_t> shape,
                        std::vector<std::int32_t> values) {
  return MakeInt32Record(name, std::move(shape), std::move(values));
}

inline Record MakeFloat32(const std::string& name,
                          std::vector<std::uint64_t> shape,
                          const std::vector<float>& values) {
  return MakeFloat32Record(name, std::move(shape), values);
}

// Scalar and vector readers that validate the dtype and the extent.
[[nodiscard]] inline absl::Status ScalarInt(const std::vector<Record>& records,
                                            const std::string& name,
                                            std::int32_t* out) {
  return ReadRecordInt(records, name, out);
}

[[nodiscard]] inline absl::Status ScalarFloat(
    const std::vector<Record>& records, const std::string& name, float* out) {
  return ReadRecordFloat(records, name, out);
}

[[nodiscard]] inline absl::Status ReadInt32Vector(
    const std::vector<Record>& records, const std::string& name,
    std::int64_t expected, std::vector<std::int32_t>* out) {
  return ReadRecordInt32Vector(records, name, expected, out);
}

[[nodiscard]] inline absl::Status ReadFloat32Vector(
    const std::vector<Record>& records, const std::string& name,
    std::int64_t expected, std::vector<float>* out) {
  return ReadRecordFloat32Vector(records, name, expected, out);
}

}  // namespace rl_fixture
}  // namespace nanochat

#endif  // NANOCHAT_SRC_RL_FIXTURE_H_
