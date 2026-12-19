// The benchmark report's optional row keys (include/nanochat/bench.h).
//
// Three facts travel with a measured row. They are the iteration count the
// per-call time came, the occupancy the arm answers, and the traffic of one
// call. An older row states none of them, and the schema had no place for any
// of them. A reader of a `nanochat.bench.v3` document must be able to tell a
// row that states them from a row that does not. The writer therefore omits
// each key rather than writing a zero.
//
// The test drives the writer and reads its document back as text. It asserts no
// formatting beyond the keys, because the schema's field order belongs to
// `bench.h` and not to this test. It also drives the shared control reader, so
// every benchmark takes `--iters` and `--json` from one place.

#include <cstdio>
#include <string>

#include "gtest/gtest.h"
#include "nanochat/bench.h"
#include "tests/test_main.h"

namespace {

// True when `text` holds `key` as a JSON object member.
bool HasKey(const std::string& text, const std::string& key) {
  return text.find("\"" + key + "\":") != std::string::npos;
}

TEST(BenchTest, KeysAreOptional) {
  nanochat::BenchReport report;
  report.Add("gemm:muon:1280x5120:prod:wgmma", "M=1280 N=5120 K=1280", 0.5,
             2000.0);

  const std::string text = report.Json();
  EXPECT_TRUE(!HasKey(text, "iterations"))
      << "an unstated iteration count writes no key";
  EXPECT_TRUE(!HasKey(text, "occupancy"))
      << "an unstated occupancy writes no key";
}

TEST(BenchTest, KeysAreWritten) {
  nanochat::BenchReport report;
  report.Add("gemm:muon:1280x5120:prod:wgmma", "M=1280 N=5120 K=1280", 0.5,
             2000.0, /*work_ratio=*/0.0, /*iterations=*/7,
             /*occupancy=*/2);

  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "iterations"))
      << "a stated iteration count writes its key";
  EXPECT_TRUE(HasKey(text, "occupancy")) << "a stated occupancy writes its key";
  EXPECT_TRUE(text.find("\"iterations\":7") != std::string::npos)
      << "the iteration count is written as an integer";
  EXPECT_TRUE(text.find("\"occupancy\":2") != std::string::npos)
      << "the occupancy is written as an integer";
  EXPECT_TRUE(text.find("\"schema\":\"nanochat.bench.v3\"") !=
              std::string::npos)
      << "the schema name is unchanged";
}

// The median row of one measurement carries the same two facts. A reader joins
// the pair, and it would otherwise compare a shape against nothing.
TEST(BenchTest, MedianRowCarriesThem) {
  nanochat::BenchReport report;
  report.Add("seam", "M=1280 N=5120 K=1280", 0.5, 2000.0, 0.0, 3, 2);
  const std::string text = report.Json();
  const std::size_t rows = text.find("\"rows\":[");
  EXPECT_TRUE(rows != std::string::npos) << "the document has a row array";
  EXPECT_TRUE(text.find("\"iterations\":3", rows) != std::string::npos)
      << "the row states its iteration count";
}

// A row that states its traffic states a byte rate and a share of the memory
// peak. Both keys are additive inside `nanochat.bench.v3`.
// A row that states no identity inherits the report's, exactly as the form that
// states a name and a time does. Without it a row of a family benchmark loses
// the keys a join reads.
TEST(BenchTest, IdentityIsInherited) {
  nanochat::BenchReport report;
  report.SetRowIdentity("muon_orthogonalisation", "optimizer");
  nanochat::BenchRow row;
  row.name = "muon:step";
  row.shape = "5 groups";
  row.ms = 1.0;
  report.Add(row);
  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "family")) << "the family is inherited";
  EXPECT_TRUE(HasKey(text, "phase")) << "the phase is inherited";
  EXPECT_TRUE(text.find("\"family\":\"muon_orthogonalisation\"") !=
              std::string::npos)
      << "the inherited family is the identity's";
  EXPECT_TRUE(text.find("\"phase\":\"optimizer\"") != std::string::npos)
      << "the inherited phase is the identity's";
}

TEST(BenchTest, TrafficKeysAreOptional) {
  nanochat::BenchReport report;
  report.Add("rmsnorm:r=4096:d=768", "R=4096 D=768", 0.25, 0.0);
  const std::string text = report.Json();
  EXPECT_TRUE(!HasKey(text, "bytes")) << "an unstated traffic writes no key";
  EXPECT_TRUE(!HasKey(text, "memory_share"))
      << "an unstated traffic writes no memory share";
  EXPECT_TRUE(!HasKey(text, "peak_bandwidth"))
      << "a report that states no bandwidth writes no key";
}

TEST(BenchTest, TrafficKeysAreWritten) {
  nanochat::BenchReport report;
  report.SetPeakBandwidth(1e12);
  report.Add("rmsnorm:r=4096:d=768", "R=4096 D=768", 0.25, 0.0, 0.0, 0, 0,
             /*bytes=*/1.0e8);
  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "bytes")) << "a stated traffic writes its key";
  EXPECT_TRUE(HasKey(text, "memory_share"))
      << "a stated traffic writes a share";
  EXPECT_TRUE(HasKey(text, "peak_bandwidth"))
      << "a stated bandwidth writes its key";
  // 1e8 bytes in 0.25 ms is 400 GB/s, which is 40 percent of 1e12 B/s.
  EXPECT_TRUE(text.find("\"memory_share\":0.4") != std::string::npos)
      << "the share is the traffic over the bandwidth";
  EXPECT_TRUE(report.rows()[0].memory_share > 0.39 &&
              report.rows()[0].memory_share < 0.41)
      << "the row carries the share it states";
}

// A row that states its traffic states the traffic even when the report names
// no bandwidth: the byte rate is a measurement and the share is a comparison.
TEST(BenchTest, TrafficWithoutABandwidth) {
  nanochat::BenchReport report;
  report.Add("pointwise:scale_add:n=4096", "N=4096", 0.25, 0.0, 0.0, 0, 0,
             1.0e8);
  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "bytes")) << "the traffic is written";
  EXPECT_TRUE(!HasKey(text, "memory_share")) << "no bandwidth means no share";
}

// A row that states repeated samples states the spread beside the median. An
// older row states one number and writes no spread key.
TEST(BenchTest, SpreadKeysAreOptional) {
  nanochat::BenchReport report;
  report.Add("step", "B=16", 1.0, 0.0);
  const std::string text = report.Json();
  EXPECT_TRUE(!HasKey(text, "repeats")) << "one sample writes no spread";
  EXPECT_TRUE(!HasKey(text, "ms_min")) << "one sample writes no range";
}

TEST(BenchTest, SpreadKeysAreWritten) {
  nanochat::BenchReport report;
  nanochat::BenchRow row;
  row.name = "step";
  row.shape = "B=16";
  row.ms = 2.0;
  row.ms_min = 1.5;
  row.ms_median = 2.0;
  row.ms_max = 2.5;
  row.ms_mean = 2.0;
  row.repeats = 5;
  report.Add(row);
  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "repeats")) << "repeated samples write the count";
  EXPECT_TRUE(HasKey(text, "ms_min")) << "the range is written";
  EXPECT_TRUE(HasKey(text, "ms_median")) << "the median is written";
  EXPECT_TRUE(HasKey(text, "ms_max")) << "the range is written";
  EXPECT_TRUE(text.find("\"repeats\":5") != std::string::npos)
      << "the repeat count is an integer";
}

// An unclamped share above 1.0 is a finding. The row writes its raw value
// beside the clamped share, and the report answers the flag.
TEST(BenchTest, MfuOutOfRangeIsStated) {
  nanochat::BenchReport report;
  report.SetPeakFlops(1.0e12);
  report.Add("row", "shape", 1.0, /*gflops=*/2000.0);
  const std::string text = report.Json();
  EXPECT_TRUE(report.MfuOutOfRange()) << "the report flags the row";
  EXPECT_TRUE(HasKey(text, "mfu_raw")) << "the raw share is written";
  EXPECT_TRUE(text.find("\"mfu_raw\":2") != std::string::npos)
      << "the raw share is above one";
  EXPECT_TRUE(report.rows()[0].mfu == 1.0)
      << "the clamped share stays in range";
}

// The shared controls. A benchmark's own flag is left to the benchmark.
TEST(BenchTest, ControlReader) {
  char program[] = "bench";
  char json[] = "--json";
  char iters[] = "--iters";
  char value[] = "7";
  char own[] = "--self-test";
  char* argv[] = {program, json, iters, value, own};
  int argc = 5;
  nanochat::BenchOptions options;
  int index = 1;
  EXPECT_TRUE(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
              nanochat::BenchParse::kConsumed)
      << "the switch is consumed";
  EXPECT_TRUE(options.json) << "the switch is read";
  ++index;
  EXPECT_TRUE(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
              nanochat::BenchParse::kConsumed)
      << "the integer control is consumed";
  EXPECT_TRUE(options.iters == 7) << "the integer control is read";
  EXPECT_TRUE(index == 3) << "the reader advanced past the value";
  ++index;
  EXPECT_TRUE(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
              nanochat::BenchParse::kNotMine)
      << "a benchmark's own flag is left to the benchmark";
  EXPECT_TRUE(index == 4) << "the reader does not advance on another flag";
}

TEST(BenchTest, ControlReaderRejectsAValue) {
  char program[] = "bench";
  char iters[] = "--iters";
  char* argv[] = {program, iters};
  int argc = 2;
  nanochat::BenchOptions options;
  int index = 1;
  EXPECT_TRUE(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
              nanochat::BenchParse::kBadValue)
      << "a control with no value is rejected";
}

// The protocol controls record the warmup floor, the flush policy, and the
// minimum roofline traffic beside the measured traffic.
TEST(BenchTest, ProtocolKeysAreWritten) {
  nanochat::BenchRow row;
  row.name = "fp8:linear:pair:fc";
  row.shape = "16384x5120x1280";
  row.ms = 1.0;
  row.bytes = 1000.0;
  row.min_bytes = 600.0;
  row.flush_policy = "per-call";
  nanochat::BenchReport report;
  report.SetPeakBandwidth(1.0e12);
  report.Add(row);
  const std::string text = report.Json();
  EXPECT_TRUE(HasKey(text, "min_bytes")) << "the minimum traffic is written";
  EXPECT_TRUE(HasKey(text, "flush_policy")) << "the flush policy is written";
  EXPECT_TRUE(text.find("\"flush_policy\":\"per-call\"") != std::string::npos)
      << "the policy is the one the row used";
}

TEST(BenchTest, ControlReaderReadsWarmupMs) {
  char program[] = "bench";
  char warmup_ms[] = "--warmup-ms";
  char value[] = "50";
  char* argv[] = {program, warmup_ms, value};
  int argc = 3;
  nanochat::BenchOptions options;
  int index = 1;
  EXPECT_TRUE(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
              nanochat::BenchParse::kConsumed)
      << "the warmup floor is consumed";
  EXPECT_TRUE(options.warmup_ms == 50) << "the warmup floor is read";
}

TEST(BenchTest, StrictParser) {
  char program[] = "bench";
  char json[] = "--json";
  char rounds[] = "--rounds";
  char value[] = "5";
  char* argv[] = {program, json, rounds, value};
  int argc = 4;
  nanochat::BenchOptions options;
  EXPECT_TRUE(
      nanochat::ParseBenchOptions(argc, argv, &options, "usage: bench") == 0)
      << "the shared controls parse";
  EXPECT_TRUE(options.json) << "the strict parser reads the switch";
  EXPECT_TRUE(options.rounds == 5) << "the strict parser reads the round count";

  char own[] = "--self-test";
  char* rejected[] = {program, own};
  nanochat::BenchOptions other;
  EXPECT_TRUE(
      nanochat::ParseBenchOptions(2, rejected, &other, "usage: bench") == 2)
      << "the strict parser rejects another flag";
}

}  // namespace

TEST(BenchTest, Harness) { std::printf("bench: all checks passed\n"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
