// src/parquet/reader_test.cc -- the native parquet reader, happy path.
//
// Reads the committed fixture (five row groups of two documents) and checks
// the document order, the batch sizes, the glob expansion, and the
// missing-column error.

#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "src/parquet/reader.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

const std::vector<std::string>& Expected() {
  static const std::vector<std::string> kDocuments = {
      "alpha",
      "beta",
      "gamma",
      "delta",
      "epsilon",
      "",
      "a longer document with spaces",
      "unicode: caf\xc3\xa9 \xe2\x98\x95",
      "line one\nline two",
      "tab\tseparated value"};
  return kDocuments;
}

// Reads the whole dataset and returns every document, in order.
[[nodiscard]] absl::Status ReadAll(const std::string& path,
                                   std::size_t batch_size,
                                   std::vector<std::string>* documents) {
  nanochat::ParquetReader::Options options;
  options.files = {path};
  options.batch_size = batch_size;
  absl::StatusOr<std::unique_ptr<nanochat::ParquetReader>> opened =
      nanochat::ParquetReader::Open(options);
  if (!opened.ok()) return opened.status();
  std::unique_ptr<nanochat::ParquetReader> reader = std::move(opened).value();
  // The reader is a `DocumentSource`, so the loader can consume it directly.
  nanochat::DocumentSource* source = reader.get();
  std::vector<std::string> batch;
  while (true) {
    const absl::StatusOr<bool> filled = source->Next(&batch);
    if (!filled.ok()) return filled.status();
    if (!*filled) return absl::Status();
    for (const std::string& document : batch) documents->push_back(document);
  }
}

void CheckBatching(const std::string& path, std::size_t batch_size) {
  std::vector<std::string> documents;
  const absl::Status read = ReadAll(path, batch_size, &documents);
  ASSERT_THAT(read, IsOk());
  EXPECT_EQ(documents, Expected()) << "batching: document list mismatch";
}

void CheckGlob(const std::string& path) {
  const std::size_t slash = path.find_last_of('/');
  ASSERT_NE(slash, std::string::npos)
      << "glob: no directory in the fixture path";
  const std::string pattern = path.substr(0, slash + 1) + "*.parquet";
  std::vector<std::string> documents;
  if (const absl::Status read = ReadAll(pattern, 4, &documents); !read.ok()) {
    ADD_FAILURE() << "glob: " + std::string(read.message());
  }
  EXPECT_EQ(documents, Expected()) << "glob: document list mismatch";
}

void CheckMissingColumn(const std::string& path) {
  nanochat::ParquetReader::Options options;
  options.files = {path};
  options.text_column = "missing_column";
  std::string error;
  const absl::StatusOr<std::unique_ptr<nanochat::ParquetReader>> opened =
      nanochat::ParquetReader::Open(options);
  if (opened.ok()) {
    ADD_FAILURE() << "missing column: Open accepted the wrong column";
  } else
    EXPECT_FALSE(opened.status().message().empty())
        << "missing column: Open did not report an error";
}

// The three batch shapes over the committed fixture, then the glob expansion
// and the missing-column rejection.
TEST(ReaderTest, Fixture) {
  ASSERT_FALSE(nanochat::TestArguments().empty())
      << "the target names no parquet fixture";
  const std::string& path = nanochat::TestArguments()[0];
  CheckBatching(path, 3);
  CheckBatching(path, 1);
  CheckBatching(path, 256);
  CheckGlob(path);
  CheckMissingColumn(path);
}

// The three batch shapes over the committed fixture, then the glob expansion
// and the missing-column rejection.
TEST(ReaderTest, MissingFile) {
  nanochat::ParquetReader::Options options;
  options.files = {"/nonexistent/nanochat/missing.parquet"};
  std::string error;
  const absl::StatusOr<std::unique_ptr<nanochat::ParquetReader>> opened =
      nanochat::ParquetReader::Open(options);
  ASSERT_THAT(opened, Not(IsOk()))
      << "missing file: Open accepted a missing file";
  EXPECT_FALSE(opened.status().message().empty())
      << "missing file: Open did not report an error";
}

}  // namespace

TEST(ReaderTest, Harness) {
  ASSERT_GE(nanochat::TestArguments().size(), 1u)
      << "the target names 1 fixture(s)";
  const std::string path = nanochat::TestArguments()[0];
  CheckBatching(path, 3);
  CheckBatching(path, 1);
  CheckBatching(path, 256);
  CheckGlob(path);
  CheckMissingColumn(path);
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
