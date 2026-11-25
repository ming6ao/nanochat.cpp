// The benchmark report's optional row keys (include/nanochat/bench.h).
//
// Three facts travel with a measured row. They are the iteration count the
// per-call time came from, the occupancy the arm answers, and the traffic of
// one call. An older row states none of them, and the schema had no place for
// any of them. A reader of a `nanochat.bench.v3` document must be able to tell
// a row that states them from a row that does not. The writer therefore omits
// each key rather than writing a zero (docs/kernels.md Part 3 section 5.7).
//
// The test drives the writer and reads its document back as text. It asserts no
// formatting beyond the keys, because the schema's field order belongs to
// `bench.h` and not to this test. It also drives the shared control reader, so
// every benchmark takes `--iters` and `--json` from one place.

#include <cstdio>
#include <string>

#include "nanochat/bench.h"

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}

// True when `text` holds `key` as a JSON object member.
bool HasKey(const std::string& text, const std::string& key) {
  return text.find("\"" + key + "\":") != std::string::npos;
}

void TestKeysAreOptional() {
  nanochat::BenchReport report;
  report.Add("gemm:muon:1280x5120:prod:wgmma", "M=1280 N=5120 K=1280", 0.5,
             2000.0);

  const std::string text = report.Json();
  Check(!HasKey(text, "iterations"),
        "an unstated iteration count writes no key");
  Check(!HasKey(text, "occupancy"), "an unstated occupancy writes no key");
}

void TestKeysAreWritten() {
  nanochat::BenchReport report;
  report.Add("gemm:muon:1280x5120:prod:wgmma", "M=1280 N=5120 K=1280", 0.5,
             2000.0, /*work_ratio=*/0.0, /*iterations=*/7,
             /*occupancy=*/2);

  const std::string text = report.Json();
  Check(HasKey(text, "iterations"), "a stated iteration count writes its key");
  Check(HasKey(text, "occupancy"), "a stated occupancy writes its key");
  Check(text.find("\"iterations\":7") != std::string::npos,
        "the iteration count is written as an integer");
  Check(text.find("\"occupancy\":2") != std::string::npos,
        "the occupancy is written as an integer");
  Check(text.find("\"schema\":\"nanochat.bench.v3\"") != std::string::npos,
        "the schema name is unchanged");
}

// The median row of one measurement carries the same two facts. A reader joins
// the pair, and it would otherwise compare a shape against nothing.
void TestMedianRowCarriesThem() {
  nanochat::BenchReport report;
  report.Add("seam", "M=1280 N=5120 K=1280", 0.5, 2000.0, 0.0, 3, 2);
  const std::string text = report.Json();
  const std::size_t rows = text.find("\"rows\":[");
  Check(rows != std::string::npos, "the document has a row array");
  Check(text.find("\"iterations\":3", rows) != std::string::npos,
        "the row states its iteration count");
}

// A row that states its traffic states a byte rate and a share of the memory
// peak. Both keys are additive inside `nanochat.bench.v3`.
// A row that states no identity inherits the report's, exactly as the form that
// states a name and a time does. Without it a row of a family benchmark loses
// the keys a join reads.
void TestIdentityIsInherited() {
  nanochat::BenchReport report;
  report.SetRowIdentity("muon_orthogonalisation", "optimizer");
  nanochat::BenchRow row;
  row.name = "muon:step";
  row.shape = "5 groups";
  row.ms = 1.0;
  report.Add(row);
  const std::string text = report.Json();
  Check(HasKey(text, "family"), "the family is inherited");
  Check(HasKey(text, "phase"), "the phase is inherited");
  Check(text.find("\"family\":\"muon_orthogonalisation\"") != std::string::npos,
        "the inherited family is the identity's");
  Check(text.find("\"phase\":\"optimizer\"") != std::string::npos,
        "the inherited phase is the identity's");
}

void TestTrafficKeysAreOptional() {
  nanochat::BenchReport report;
  report.Add("rmsnorm:r=4096:d=768", "R=4096 D=768", 0.25, 0.0);
  const std::string text = report.Json();
  Check(!HasKey(text, "bytes"), "an unstated traffic writes no key");
  Check(!HasKey(text, "memory_share"),
        "an unstated traffic writes no memory share");
  Check(!HasKey(text, "peak_bandwidth"),
        "a report that states no bandwidth writes no key");
}

void TestTrafficKeysAreWritten() {
  nanochat::BenchReport report;
  report.SetPeakBandwidth(1e12);
  report.Add("rmsnorm:r=4096:d=768", "R=4096 D=768", 0.25, 0.0, 0.0, 0, 0,
             /*bytes=*/1.0e8);
  const std::string text = report.Json();
  Check(HasKey(text, "bytes"), "a stated traffic writes its key");
  Check(HasKey(text, "memory_share"), "a stated traffic writes a share");
  Check(HasKey(text, "peak_bandwidth"), "a stated bandwidth writes its key");
  // 1e8 bytes in 0.25 ms is 400 GB/s, which is 40 percent of 1e12 B/s.
  Check(text.find("\"memory_share\":0.4") != std::string::npos,
        "the share is the traffic over the bandwidth");
  Check(report.rows()[0].memory_share > 0.39 &&
            report.rows()[0].memory_share < 0.41,
        "the row carries the share it states");
}

// A row that states its traffic states the traffic even when the report names
// no bandwidth: the byte rate is a measurement and the share is a comparison.
void TestTrafficWithoutABandwidth() {
  nanochat::BenchReport report;
  report.Add("pointwise:scale_add:n=4096", "N=4096", 0.25, 0.0, 0.0, 0, 0,
             1.0e8);
  const std::string text = report.Json();
  Check(HasKey(text, "bytes"), "the traffic is written");
  Check(!HasKey(text, "memory_share"), "no bandwidth means no share");
}

// The shared controls. A benchmark's own flag is left to the benchmark.
void TestControlReader() {
  char program[] = "bench";
  char json[] = "--json";
  char iters[] = "--iters";
  char value[] = "7";
  char own[] = "--self-test";
  char* argv[] = {program, json, iters, value, own};
  int argc = 5;
  nanochat::BenchOptions options;
  int index = 1;
  Check(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
            nanochat::BenchParse::kConsumed,
        "the switch is consumed");
  Check(options.json, "the switch is read");
  ++index;
  Check(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
            nanochat::BenchParse::kConsumed,
        "the integer control is consumed");
  Check(options.iters == 7, "the integer control is read");
  Check(index == 3, "the reader advanced past the value");
  ++index;
  Check(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
            nanochat::BenchParse::kNotMine,
        "a benchmark's own flag is left to the benchmark");
  Check(index == 4, "the reader does not advance on another flag");
}

void TestControlReaderRejectsAValue() {
  char program[] = "bench";
  char iters[] = "--iters";
  char* argv[] = {program, iters};
  int argc = 2;
  nanochat::BenchOptions options;
  int index = 1;
  Check(nanochat::ConsumeBenchOption(argc, argv, &index, &options) ==
            nanochat::BenchParse::kBadValue,
        "a control with no value is rejected");
}

void TestStrictParser() {
  char program[] = "bench";
  char json[] = "--json";
  char rounds[] = "--rounds";
  char value[] = "5";
  char* argv[] = {program, json, rounds, value};
  int argc = 4;
  nanochat::BenchOptions options;
  Check(nanochat::ParseBenchOptions(argc, argv, &options, "usage: bench") == 0,
        "the shared controls parse");
  Check(options.json, "the strict parser reads the switch");
  Check(options.rounds == 5, "the strict parser reads the round count");

  char own[] = "--self-test";
  char* rejected[] = {program, own};
  nanochat::BenchOptions other;
  Check(nanochat::ParseBenchOptions(2, rejected, &other, "usage: bench") == 2,
        "the strict parser rejects another flag");
}

}  // namespace

int main() {
  TestKeysAreOptional();
  TestKeysAreWritten();
  TestMedianRowCarriesThem();
  TestIdentityIsInherited();
  TestTrafficKeysAreOptional();
  TestTrafficKeysAreWritten();
  TestTrafficWithoutABandwidth();
  TestControlReader();
  TestControlReaderRejectsAValue();
  TestStrictParser();
  if (g_failures != 0) {
    std::printf("bench: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("bench: all checks passed\n");
  return 0;
}
