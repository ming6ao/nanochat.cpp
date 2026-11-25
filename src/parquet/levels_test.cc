// src/parquet/levels_test.cc -- the RLE and bit-packed hybrid decoder.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "src/parquet/levels.h"

namespace {

int g_failures = 0;

void Fail(const std::string& message) {
  std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  ++g_failures;
}

bool Expect(const std::vector<std::uint32_t>& got,
            const std::vector<std::uint32_t>& want, const std::string& name) {
  if (got == want) return true;
  Fail(name + ": value mismatch");
  return false;
}

void CheckRepeatedRun() {
  // One RLE run: five copies of 1. Header (5 << 1) = 0x0A, value 0x01.
  const std::uint8_t bytes[] = {0x0a, 0x01};
  std::vector<std::uint32_t> out;
  const absl::Status decoded1 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 5, &out);
  if (!decoded1.ok()) {
    Fail("repeated run: " + std::string(decoded1.message()));
    return;
  }
  Expect(out, {1, 1, 1, 1, 1}, "repeated run");
}

void CheckBitPackedRun() {
  // One bit-packed group: values 1,0,1,0,1,0,1,0 -> 0x55.
  const std::uint8_t bytes[] = {0x03, 0x55};
  std::vector<std::uint32_t> out;
  const absl::Status decoded2 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 8, &out);
  if (!decoded2.ok()) {
    Fail("bit-packed run: " + std::string(decoded2.message()));
    return;
  }
  Expect(out, {1, 0, 1, 0, 1, 0, 1, 0}, "bit-packed run");
}

void CheckMixedRuns() {
  // Two RLE copies of 0, then one bit-packed group of 0x55.
  const std::uint8_t bytes[] = {0x04, 0x00, 0x03, 0x55};
  std::vector<std::uint32_t> out;
  const absl::Status decoded3 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 10, &out);
  if (!decoded3.ok()) {
    Fail("mixed runs: " + std::string(decoded3.message()));
    return;
  }
  Expect(out, {0, 0, 1, 0, 1, 0, 1, 0, 1, 0}, "mixed runs");
}

void CheckTwoBitWidth() {
  // One bit-packed group of values 0,1,2,3,0,1,2,3 at two bits each.
  const std::uint8_t bytes[] = {0x03, 0xe4, 0xe4};
  std::vector<std::uint32_t> out;
  const absl::Status decoded4 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 2, 8, &out);
  if (!decoded4.ok()) {
    Fail("two-bit width: " + std::string(decoded4.message()));
    return;
  }
  Expect(out, {0, 1, 2, 3, 0, 1, 2, 3}, "two-bit width");
}

void CheckZeroBitWidth() {
  std::vector<std::uint32_t> out;
  const absl::Status decoded5 =
      nanochat::parquet::DecodeRleBitPacked(nullptr, 0, 0, 4, &out);
  if (!decoded5.ok()) {
    Fail("zero-bit width: " + std::string(decoded5.message()));
    return;
  }
  Expect(out, {0, 0, 0, 0}, "zero-bit width");
}

void CheckTruncation() {
  // One bit-packed group needs one payload byte; the buffer stops early.
  const std::uint8_t bytes[] = {0x03};
  std::vector<std::uint32_t> out;
  const absl::Status decoded6 =
      nanochat::parquet::DecodeRleBitPacked(bytes, sizeof(bytes), 1, 8, &out);
  if (decoded6.ok()) {
    Fail("truncation: decoder accepted a short buffer");
  } else if (decoded6.message().empty()) {
    Fail("truncation: no error message");
  }
}

}  // namespace

int main() {
  CheckRepeatedRun();
  CheckBitPackedRun();
  CheckMixedRuns();
  CheckTwoBitWidth();
  CheckZeroBitWidth();
  CheckTruncation();
  if (g_failures != 0) {
    std::fprintf(stderr, "levels_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("levels_test: ok\n");
  return 0;
}
