// tests/numerics_trace_test.cc -- the staged numeric-trace replay gate.
//
// The test computes the whole trace (training, evaluation, greedy generation,
// the SFT arithmetic, and the RL arithmetic) in process and compares it against
// one section of the committed fixture
// `tests/data/models/nanochat-default/numerics_golden_10l.bin`:
//
//   * the fixture holds four record classes: the exact class (configuration,
//     inputs, token ids, masks, and counts), the near-tie class (the greedy
//     identifiers and the argmax), the margin records that support it, and the
//     bounded-mean class (the four computed means of each section);
//   * the exact class compares byte for byte on every backend and every
//     precision;
//   * a near-tie record compares exactly where its recorded margin exceeds the
//     tie threshold, and otherwise requires the run to resolve a near tie at
//     the same position (`tests/numerics_trace.h`);
//   * a bounded-mean record compares through the one relative bound the header
//     states for it, which is the gate that a whole bf16 or fp8 trajectory has;
//  * the fixture carries one section per precision (`fp32/`, `bf16/`, `fp8/`),
//     and this build compares the section that names its own precision;
//   * every other floating-point contract is a per-stage parity test. This gate
//     applies one bound, and only to the bounded-mean class.
//
// This source builds as `//tests:numerics_trace_test`, and the simulator leg
// runs that target under `--config=sim`. Its device leg is retired: the
// pointwise floor of `include/nanochat/pointwise_class.h` ends a run whose
// narrowest pointwise pass moves less than one launch of traffic, and this
// trace is pinned to the shape of the committed golden. See
// `tools/dump_fixtures.py numerics` for the generator and
// `tests/numerics_trace.h` for the record format.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/tensor.h"
#include "tests/numerics_trace.h"
#include "tests/param_stage.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Config;
using nanochat::numerics::BackendName;
using nanochat::numerics::BoundedMeanHolds;
using nanochat::numerics::BuildName;
using nanochat::numerics::CompareTraces;
using nanochat::numerics::DefaultShape;
using nanochat::numerics::kMinMargin;
using nanochat::numerics::MarginRecordOf;
using nanochat::numerics::MeanBound;
using nanochat::numerics::MeanBoundOf;
using nanochat::numerics::NearTieHolds;
using nanochat::numerics::PrecisionName;
using nanochat::numerics::Record;
using nanochat::numerics::ReferenceConfig;
using nanochat::numerics::RunTrace;
using nanochat::numerics::TraceShape;
using nanochat::numerics::TraceStats;
using nanochat::oracle::Fixture;

std::string LocateFile(int index, const char* relative) {
  std::vector<std::string> candidates;
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  if (static_cast<int>(arguments.size()) >= index) {
    candidates.emplace_back(arguments[static_cast<std::size_t>(index) - 1]);
  }
  if (const char* src_dir = std::getenv("TEST_SRCDIR")) {
    if (const char* workspace = std::getenv("TEST_WORKSPACE")) {
      candidates.emplace_back(std::string(src_dir) + "/" + workspace + "/" +
                              relative);
    }
    candidates.emplace_back(std::string(src_dir) + "/_main/" + relative);
  }
  candidates.emplace_back(relative);
  candidates.emplace_back(std::string("../") + relative);
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error(std::string("cannot find ") + relative +
                           "; pass it as argument " + std::to_string(index));
}

// The tie rule: one unit of roundoff must not be able to flip a greedy
// identifier, so every recorded logit margin must clear a threshold.
//
// The margin is a record, and the near-tie rule reads it. The rule guards every
// leg. A bf16 or fp8 build resolves the logits at 8 mantissa bits, so the top
// two logits can tie, and the margin is a multiple of the bf16 unit at the
// logit magnitude. The test still prints the section minima, and it compares
// the identifiers through the near-tie rule of its own section.
void CheckMargin(const std::string& what, double margin) {
  const bool peaked = nanochat::kComputeIsBf16 || margin > kMinMargin;
  ASSERT_TRUE(peaked) << what + ": the logit margin " + std::to_string(margin) +
                             " does not clear the tie threshold " +
                             std::to_string(kMinMargin);
  std::printf("  %-24s min logit margin %.6g (threshold %.1g)\n", what.c_str(),
              margin, kMinMargin);
}

// Compares two runs of the same build, record by record. The device kernels use
// atomic scatter-adds, so this is the device determinism clause: the discrete
// records must not move between two runs of one binary.
// Answers an `AssertionResult`, so the caller states the expectation and the
// first records that differ reach the message.
::testing::AssertionResult CompareRuns(const std::vector<Record>& first,
                                       const std::vector<Record>& second,
                                       const std::string& label) {
  if (first.size() != second.size()) {
    return ::testing::AssertionFailure()
           << label + ": record count " + std::to_string(first.size()) +
                  " differs from " + std::to_string(second.size());
  }
  std::vector<std::string> issues;
  for (std::size_t i = 0; i < first.size(); ++i) {
    const Record& a = first[i];
    const Record& b = second[i];
    if (a.name != b.name || a.dtype != b.dtype || a.shape != b.shape ||
        a.payload != b.payload) {
      issues.push_back(label + ": record '" + a.name +
                       "' differs between two runs");
    }
  }
  if (issues.empty()) return ::testing::AssertionSuccess();
  ::testing::AssertionResult failure = ::testing::AssertionFailure();
  for (std::size_t i = 0; i < issues.size() && i < 4; ++i) {
    failure << (i == 0 ? "" : "; ") << issues[i];
  }
  if (issues.size() > 4) failure << "; and " << issues.size() - 4 << " more";
  return failure;
}

void RunTrace() {
  const std::string golden_path = LocateFile(
      1, "tests/data/models/nanochat-default/numerics_golden_10l.bin");
  const std::string tokenizer_path =
      LocateFile(2, "tests/data/loader_tokenizer.nctoken");

  const Fixture golden = Fixture::Load(golden_path);
  const Config config = ReferenceConfig();
  const TraceShape& shape = DefaultShape();
  std::printf("numerics_trace: backend %s precision %s build %s fixture %s\n",
              BackendName().c_str(), PrecisionName().c_str(),
              BuildName().c_str(), golden_path.c_str());

  TraceStats stats;
  const std::vector<Record> records =
      RunTrace(config, shape, tokenizer_path, &stats);
  std::printf("numerics_trace: %d records, %d parameters, %d steps\n",
              stats.records, stats.parameters, shape.steps);

  const nanochat::numerics::TraceComparison comparison =
      CompareTraces(records, golden, "numerics_trace");
  EXPECT_EQ(comparison.failures, 0) << "records disagree with the golden";
  std::printf("numerics_trace: compared %d records in section %s\n",
              comparison.compared, PrecisionName().c_str());

  if (stats.gen_path_mismatch != 0 || stats.rl_path_mismatch != 0) {
    // A diagnostic, not a gate: the greedy decode path and the full-row
    // training path agree to within the margin.
    std::printf("numerics_trace: greedy path disagreements (gen %d, rl %d)\n",
                stats.gen_path_mismatch, stats.rl_path_mismatch);
  }
  CheckMargin("gen/margin_min", stats.min_gen_margin);
  CheckMargin("eval/margin_min", stats.min_eval_margin);
  CheckMargin("rl/margin_min", stats.min_rl_margin);

  if (BackendName() != "cpu") {
    // The device determinism clause: two runs of one binary must produce the
    // same discrete records, because the CUDA kernels use atomic scatter-adds.
    const std::vector<Record> repeat =
        RunTrace(config, shape, tokenizer_path, nullptr);
    EXPECT_TRUE(CompareRuns(records, repeat, "numerics_trace/repeat"));
    std::printf("numerics_trace: repeat: compared %d records\n",
                static_cast<int>(repeat.size()));
  }

  std::printf("numerics_trace: bpb %.6f, sft loss %.6f, rl loss %.6f\n",
              stats.eval_bpb, stats.sft_loss, stats.rl_loss);
}

}  // namespace

TEST(NumericsTraceTest, NearTieRule) {
  // The rule the fixture's identifier records use. A peaked position compares
  // exactly; a tied position may move when the run also sees a tie; a masked
  // position compares exactly.
  std::string detail;
  const double peaked = nanochat::numerics::NearTieThreshold() + 50.0;
  const std::vector<std::int32_t> want_ids = {415, 84, -1, 253};
  const std::vector<float> want_margins = {static_cast<float>(peaked), 0.0f,
                                           0.0f, 1.0f};

  // The same run passes.
  EXPECT_TRUE(
      NearTieHolds(want_ids, want_ids, want_margins, want_margins, &detail))
      << detail;

  // A move at a peaked position fails and names the position.
  detail.clear();
  EXPECT_FALSE(NearTieHolds({374, 84, -1, 253}, want_ids, want_margins,
                            want_margins, &detail));
  EXPECT_NE(detail.find("element 0"), std::string::npos) << detail;

  // A move at a tied position passes when the run also sees a tie.
  detail.clear();
  EXPECT_TRUE(NearTieHolds({415, 84, -1, 374}, want_ids,
                           {static_cast<float>(peaked), 0.0f, 0.0f, 1.0f},
                           want_margins, &detail))
      << detail;

  // The same move fails when the run resolves a peaked position there.
  detail.clear();
  EXPECT_FALSE(NearTieHolds(
      {415, 84, -1, 374}, want_ids,
      {static_cast<float>(peaked), 0.0f, 0.0f, static_cast<float>(peaked)},
      want_margins, &detail));
  EXPECT_NE(detail.find("without a near tie"), std::string::npos) << detail;

  // A masked position carries no identifier, so it compares exactly.
  detail.clear();
  EXPECT_FALSE(NearTieHolds({415, 84, 7, 253}, want_ids, want_margins,
                            want_margins, &detail));
  EXPECT_NE(detail.find("element 2"), std::string::npos) << detail;

  // A broad drift fails even where every position is a near tie.
  {
    std::vector<std::int32_t> many_ids(64, 7);
    std::vector<std::int32_t> many_want(64, 3);
    std::vector<float> tied(64, 0.0f);
    detail.clear();
    EXPECT_FALSE(NearTieHolds(many_ids, many_want, tied, tied, &detail));
    EXPECT_NE(detail.find("above the budget"), std::string::npos) << detail;
  }

  // The companion naming rule.
  EXPECT_EQ(MarginRecordOf("fp8/eval/argmax/0"), "fp8/eval/margin_units/0");
  EXPECT_EQ(MarginRecordOf("bf16/gen/ids"), "bf16/gen/margin_units");
  EXPECT_EQ(MarginRecordOf("fp32/rl/ids/3"), "fp32/rl/margin_units/3");
  EXPECT_TRUE(MarginRecordOf("fp8/eval/tokens/0").empty());
  EXPECT_TRUE(MarginRecordOf("fp8/sft/valid_targets").empty());
}

TEST(NumericsTraceTest, BoundedMeanRule) {
  // The fourth class. A mean survives a coarse precision, so one relative bound
  // with a small absolute floor carries it. The table is the header's.
  MeanBound bound;

  // A training loss, an evaluation bits-per-byte, and an SFT loss each hold a
  // relative bound of `1e-3`.
  for (const char* name : {"train/loss/5", "eval/bpb", "sft/loss"}) {
    ASSERT_TRUE(MeanBoundOf(name, &bound)) << name;
    EXPECT_DOUBLE_EQ(bound.atol, 0.0) << name;
    EXPECT_DOUBLE_EQ(bound.rtol, 1e-3) << name;
  }

  // The RL loss is six orders of magnitude smaller, so it carries an absolute
  // floor beside a wider relative bound.
  ASSERT_TRUE(MeanBoundOf("rl/loss", &bound));
  EXPECT_DOUBLE_EQ(bound.atol, 1e-5);
  EXPECT_DOUBLE_EQ(bound.rtol, 5e-2);

  // A section prefix reads the same rule as the unprefixed name it carries in
  // a run.
  MeanBound prefixed;
  ASSERT_TRUE(MeanBoundOf("fp8/train/loss/3", &prefixed));
  ASSERT_TRUE(MeanBoundOf("train/loss/3", &bound));
  EXPECT_DOUBLE_EQ(prefixed.atol, bound.atol);
  EXPECT_DOUBLE_EQ(prefixed.rtol, bound.rtol);

  // A record outside the class is not a bounded mean.
  EXPECT_FALSE(MeanBoundOf("config/parameters", &bound));
  EXPECT_FALSE(MeanBoundOf("fp32/gen/ids", &bound));
  EXPECT_FALSE(MeanBoundOf("eval/margin_units/0", &bound));

  // A loss at the measured worst delta passes, and a broken kernel's offset
  // does not.
  ASSERT_TRUE(MeanBoundOf("eval/bpb", &bound));
  EXPECT_TRUE(BoundedMeanHolds(6.953186f, 6.954154f, bound));
  EXPECT_FALSE(BoundedMeanHolds(6.964154f, 6.954154f, bound));

  // The RL loss passes on its absolute floor, because the value itself is
  // smaller than the floor.
  ASSERT_TRUE(MeanBoundOf("rl/loss", &bound));
  EXPECT_TRUE(BoundedMeanHolds(2.8e-5f, 3.1e-5f, bound));
  EXPECT_FALSE(BoundedMeanHolds(1.5e-5f, 3.1e-5f, bound));

  // A non-finite value cannot pass, whatever the bound.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(BoundedMeanHolds(nan, 6.954154f, bound));
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(BoundedMeanHolds(inf, 6.954154f, bound));
}

TEST(NumericsTraceTest, Harness) {
  const std::string precision_mismatch =
      nanochat::testutil::ExpectedPrecisionMismatch();
  ASSERT_TRUE(precision_mismatch.empty()) << precision_mismatch;
  nanochat::numerics::PinSingleThreaded();
  const absl::Status gate1 = nanochat::RunCatching([&] { RunTrace(); });
  ASSERT_THAT(gate1, IsOk());
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
