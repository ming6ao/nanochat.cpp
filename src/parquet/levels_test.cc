// src/parquet/levels_test.cc -- the RLE and bit-packed hybrid decoder.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "src/parquet/levels.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

// Answers an `AssertionResult`, so the caller states the expectation.
::testing::AssertionResult ValuesAre(const std::vector<std::uint32_t>& got,
                                     const std::vector<std::uint32_t>& want,
                                     const std::string& name) {
  if (got == want) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << name + ": value mismatch";
}

TEST(LevelsTest, RepeatedRun) {
  // One RLE run: five copies of 1. Header (5 << 1) = 0x0A, value 0x01.
  const std::uint8_t bytes[] = {0x0a, 0x01};
  std::vector<std::uint32_t> out;
  const absl::Status decoded1 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 5, &out);
  ASSERT_THAT(decoded1, IsOk());
  EXPECT_TRUE(ValuesAre(out, {1, 1, 1, 1, 1}, "repeated run"));
}

TEST(LevelsTest, BitPackedRun) {
  // One bit-packed group: values 1,0,1,0,1,0,1,0 -> 0x55.
  const std::uint8_t bytes[] = {0x03, 0x55};
  std::vector<std::uint32_t> out;
  const absl::Status decoded2 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 8, &out);
  ASSERT_THAT(decoded2, IsOk());
  EXPECT_TRUE(ValuesAre(out, {1, 0, 1, 0, 1, 0, 1, 0}, "bit-packed run"));
}

TEST(LevelsTest, MixedRuns) {
  // Two RLE copies of 0, then one bit-packed group of 0x55.
  const std::uint8_t bytes[] = {0x04, 0x00, 0x03, 0x55};
  std::vector<std::uint32_t> out;
  const absl::Status decoded3 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 10, &out);
  ASSERT_THAT(decoded3, IsOk());
  EXPECT_TRUE(ValuesAre(out, {0, 0, 1, 0, 1, 0, 1, 0, 1, 0}, "mixed runs"));
}

TEST(LevelsTest, TwoBitWidth) {
  // One bit-packed group of values 0,1,2,3,0,1,2,3 at two bits each.
  const std::uint8_t bytes[] = {0x03, 0xe4, 0xe4};
  std::vector<std::uint32_t> out;
  const absl::Status decoded4 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 2, 8, &out);
  ASSERT_THAT(decoded4, IsOk());
  EXPECT_TRUE(ValuesAre(out, {0, 1, 2, 3, 0, 1, 2, 3}, "two-bit width"));
}

TEST(LevelsTest, ZeroBitWidth) {
  std::vector<std::uint32_t> out;
  const absl::Status decoded5 =
      nanochat::parquet::DecodeRleBitPacked(nullptr, 0, 0, 4, &out);
  ASSERT_THAT(decoded5, IsOk());
  EXPECT_TRUE(ValuesAre(out, {0, 0, 0, 0}, "zero-bit width"));
}

TEST(LevelsTest, Truncation) {
  // One bit-packed group needs one payload byte; the buffer stops early.
  const std::uint8_t bytes[] = {0x03};
  std::vector<std::uint32_t> out;
  const absl::Status decoded6 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 8, &out);
  ASSERT_THAT(decoded6, Not(IsOk()))
      << "truncation: decoder accepted a short buffer";
  EXPECT_FALSE(decoded6.message().empty()) << "truncation: no error message";
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
