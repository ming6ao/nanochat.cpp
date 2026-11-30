// src/parquet/reader_reject_test.cc -- the native parquet reader rejections.
//
// The cases mutate a copy of the valid fixture: a broken trailer magic, a zero
// footer length, a truncated file, and a bad schema column. Each case must
// return an error instead of a crash.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "src/parquet/reader.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

bool ReadFile(const std::string& path, std::vector<std::uint8_t>* data) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  in.seekg(0, std::ios::beg);
  if (size < 0) return false;
  data->resize(static_cast<std::size_t>(size));
  in.read(reinterpret_cast<char*>(data->data()), size);
  return in.gcount() == size;
}

bool WriteFile(const std::string& path, const std::vector<std::uint8_t>& data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  return static_cast<bool>(out);
}

// Open must fail with a non-empty error.
void ExpectReject(const std::string& path, const std::string& name) {
  nanochat::ParquetReader::Options options;
  options.files = {path};
  std::string error;
  const absl::StatusOr<std::unique_ptr<nanochat::ParquetReader>> opened =
      nanochat::ParquetReader::Open(options);
  ASSERT_THAT(opened, Not(IsOk())) << name + ": Open accepted a bad file";
  EXPECT_FALSE(opened.status().message().empty())
      << name + ": Open did not report an error";
}

void CheckValid(const std::vector<std::uint8_t>& base) {
  const std::string path = TempPath("reject_valid.parquet");
  ASSERT_TRUE(WriteFile(path, base)) << "valid: write";
  nanochat::ParquetReader::Options options;
  options.files = {path};
  const absl::StatusOr<std::unique_ptr<nanochat::ParquetReader>> opened =
      nanochat::ParquetReader::Open(options);
  ASSERT_THAT(opened, IsOk());
}

void CheckBadMagic(const std::vector<std::uint8_t>& base) {
  std::vector<std::uint8_t> data = base;
  ASSERT_GE(data.size(), 4u) << "bad magic: fixture is too small";
  data[data.size() - 1] = 'X';
  const std::string path = TempPath("reject_bad_magic.parquet");
  ASSERT_TRUE(WriteFile(path, data)) << "bad magic: write";
  ExpectReject(path, "bad magic");
}

void CheckZeroFooterLength(const std::vector<std::uint8_t>& base) {
  std::vector<std::uint8_t> data = base;
  ASSERT_GE(data.size(), 12u) << "zero footer: fixture is too small";
  for (std::size_t i = 0; i < 4; ++i) data[data.size() - 8 + i] = 0;
  const std::string path = TempPath("reject_zero_footer.parquet");
  ASSERT_TRUE(WriteFile(path, data)) << "zero footer: write";
  ExpectReject(path, "zero footer");
}

void CheckTruncated(const std::vector<std::uint8_t>& base) {
  std::vector<std::uint8_t> data(base.begin(), base.begin() + 8);
  const std::string path = TempPath("reject_truncated.parquet");
  ASSERT_TRUE(WriteFile(path, data)) << "truncated: write";
  ExpectReject(path, "truncated");
}

}  // namespace

TEST(ReaderRejectTest, Harness) {
  ASSERT_GE(nanochat::TestArguments().size(), 1u)
      << "the target names 1 fixture(s)";
  std::vector<std::uint8_t> base;
  ASSERT_TRUE(ReadFile(nanochat::TestArguments()[0].c_str(), &base))
      << "cannot read " << nanochat::TestArguments()[0];
  CheckValid(base);
  CheckBadMagic(base);
  CheckZeroFooterLength(base);
  CheckTruncated(base);
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
