// tests/numerics_emulator_test.cc -- the compact numeric trace on the selected
// backend, compared against the committed CPU fp32 reference.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "tests/numerics_emulator_common.h"
#include "tests/numerics_trace.h"
#include "tests/oracle_fixture.h"
#include "tests/test_main.h"

namespace {

using nanochat::numerics::CompareTraces;
using nanochat::numerics::EmulatorConfig;
using nanochat::numerics::EmulatorShape;
using nanochat::numerics::PinSingleThreaded;
using nanochat::numerics::Record;
using nanochat::numerics::RunTrace;
using nanochat::numerics::TraceComparison;
using nanochat::numerics::TraceStats;
using nanochat::oracle::Fixture;

std::string Locate(int index, const char* relative) {
  const std::vector<std::string>& args = nanochat::TestArguments();
  if (static_cast<int>(args.size()) >= index) {
    return args[static_cast<std::size_t>(index - 1)];
  }
  const char* src = std::getenv("TEST_SRCDIR");
  const char* workspace = std::getenv("TEST_WORKSPACE");
  if (src != nullptr) {
    std::vector<std::string> candidates;
    if (workspace != nullptr) {
      candidates.push_back(std::string(src) + "/" + workspace + "/" + relative);
    }
    candidates.push_back(std::string(src) + "/_main/" + relative);
    for (const std::string& candidate : candidates) {
      std::ifstream in(candidate, std::ios::binary);
      if (in.good()) return candidate;
    }
  }
  throw std::runtime_error(std::string("cannot find ") + relative);
}

TEST(NumericsEmulatorTest, MatchesCompactGolden) {
  PinSingleThreaded();
  const Fixture golden = Fixture::Load(Locate(1, "data/numerics_emulator.bin"));
  const std::string tokenizer = Locate(2, "data/loader_tokenizer.nctoken");
  TraceStats stats;
  std::vector<Record> records =
      RunTrace(EmulatorConfig(), EmulatorShape(), tokenizer, &stats);
  const TraceComparison comparison = CompareTraces(
      records, golden, "numerics_emulator", /*require_all_sections=*/false);
  EXPECT_EQ(comparison.failures, 0) << "the compact trace disagrees";
  std::printf("numerics_emulator: compared %d records, rl loss %.6g bpb %.6g\n",
              comparison.compared, static_cast<double>(stats.rl_loss),
              static_cast<double>(stats.eval_bpb));
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
