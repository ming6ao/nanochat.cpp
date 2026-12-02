// The gate of the GEMM performance class (gemm_class.hsection 6).
//
// Every rule is arithmetic over a call's extents and three rates, so the whole
// class is checkable with no GPU. The budget below is the H100 entry of
// `backends/cuda/caps.json`, which is the device the GEMM baseline was measured
// on: 989 TFLOP/s of dense bf16, 3.35 TB/s of memory, and a 3 us launch.
//
// **Three sets, and each states a decision.**
//
// 1. The measurement probes of `bench_shapes.h`: the rows this class exists to
//    refuse, and the rows it must keep.
// 2. The closed list of `dispatch.h`: every row must be accepted, because each
//    one is a shipped call with a measured fraction of cuBLAS.
// 3. The repository's own model profiles: the small ones are refused, and that
//    is recorded here on purpose. The guard stops a *closed-list* call and a
//    one-slice call; for any other configuration it reports. A profile below
//    the bar must raise its batch before a run enables the stop, and this file
//    is where the numbers for that decision live.
//
// CPU only: no device, no driver, no toolkit.

#include <cstdio>
#include <string>

#include "backends/cuda/gemm/bench_shapes.h"
#include "backends/cuda/gemm/dispatch.h"
#include "backends/cuda/gemm/gemm_class.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "gtest/gtest.h"
#include "nanochat/config.h"
#include "nanochat/kernels.h"
#include "tests/test_main.h"

namespace {

using nanochat::Config;
using nanochat::GemmParams;
using nanochat::kernels::BenchShapeAt;
using nanochat::kernels::BenchShapeCount;
using nanochat::kernels::BenchShapeGemm;
using nanochat::kernels::CheckClosedListGemmClass;
using nanochat::kernels::CheckConfigGemmClass;
using nanochat::kernels::GemmClassBudget;
using nanochat::kernels::GemmClassRefusal;
using nanochat::kernels::GemmClassRefusalName;
using nanochat::kernels::GemmClassReport;
using nanochat::kernels::GemmClassVerdict;
using nanochat::kernels::GemmFlops;
using nanochat::kernels::GemmRowCount;
using nanochat::kernels::GemmRowGemm;
using nanochat::kernels::GemmRowName;
using nanochat::kernels::IsClosedListShape;
using nanochat::kernels::JudgeGemmClass;
using nanochat::kernels::kIntensityShare;
using nanochat::kernels::kLaunchMultiple;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;

void Expect(bool condition, const std::string& what, const char* case_name) {
  EXPECT_TRUE(condition) << what << " (" << case_name << ")";
}

void ExpectNear(double got, double want, double tolerance,
                const std::string& what, const char* case_name) {
  const double delta = got > want ? got - want : want - got;
  if (delta <= tolerance) return;
  char message[256];
  std::snprintf(message, sizeof(message), "%s: got %.6f, want %.6f",
                what.c_str(), got, want);
  Expect(false, message, case_name);
}

// The H100 budget, which is the device every GEMM baseline names.
GemmClassBudget H100() {
  GemmClassBudget budget;
  budget.peak_flops = 989e12;
  budget.bandwidth_bytes_per_second = 3.35e12;
  budget.launch_us = 3.0;
  return budget;
}

// The two thresholds the rules compare against, so a case can state them.
double IntensityThreshold(const GemmClassBudget& budget) {
  return kIntensityShare * budget.peak_flops /
         budget.bandwidth_bytes_per_second;
}

double LaunchThresholdUs(const GemmClassBudget& budget) {
  return kLaunchMultiple * budget.launch_us;
}

// --- 1. The measurement probes ----------------------------------------------

// The shapes this class refuses, built here and not read from a list. A refused
// shape stops the process at the host, so it cannot be a row of the sweep; each
// case below is therefore the shape its name states, and it names the rule that
// shape breaks first.
TEST(GemmClassTest, TheRefusedShapes) {
  const char* kCase = "a shape the class refuses";
  const GemmClassBudget budget = H100();
  struct Case {
    const char* name;
    int m;
    int n;
    int k;
    GemmClassRefusal want;
  };
  const Case cases[] = {
      {"scale:256", 256, 256, 256, GemmClassRefusal::kLaunchBound},
      {"scale:1024", 1024, 1024, 1024, GemmClassRefusal::kLaunchBound},
      {"aspect:thin-m", 128, 4096, 4096, GemmClassRefusal::kLaunchBound},
      {"aspect:thin-n", 4096, 128, 4096, GemmClassRefusal::kLaunchBound},
      {"aspect:thin-k", 4096, 4096, 64, GemmClassRefusal::kPipelineDepth},
      {"batch:1", 512, 512, 512, GemmClassRefusal::kLaunchBound},
  };
  for (const Case& item : cases) {
    GemmParams params;
    params.m = item.m;
    params.n = item.n;
    params.k = item.k;
    const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
    const GemmClassVerdict verdict = JudgeGemmClass(gemm, budget);
    Expect(verdict.refusal == item.want,
           std::string(item.name) + " reads " +
               GemmClassRefusalName(verdict.refusal) + ", want " +
               GemmClassRefusalName(item.want),
           kCase);
  }
}

// **No measurement row is stopped by the structural rule, and no row is a
// shipped shape.** The pipeline-depth rule stops any call of the body's class,
// so a row that tripped it would end a benchmark run instead of failing a
// check. A rate refusal is a different thing and it is allowed here: the seam
// stops a rated row only when it is a closed-list shape, and the short family
// exists to report that the rule reads a decoding step as launch bound. That
// report is the row's finding, and a run that measured it states a number
// instead of a stop.
TEST(GemmClassTest, EveryMeasurementRowIsMeasurable) {
  const char* kCase = "no measurement row is stopped";
  const GemmClassBudget budget = H100();
  Expect(BenchShapeCount() > 0, "the list holds rows", kCase);
  for (int index = 0; index < BenchShapeCount(); ++index) {
    const ResolvedGemm gemm = BenchShapeGemm(index);
    const GemmClassVerdict verdict = JudgeGemmClass(gemm, budget);
    Expect(verdict.refusal != GemmClassRefusal::kPipelineDepth,
           std::string(BenchShapeAt(index).name) +
               " holds the pipeline-depth rule, reads " +
               GemmClassRefusalName(verdict.refusal),
           kCase);
    Expect(!IsClosedListShape(gemm),
           std::string(BenchShapeAt(index).name) +
               " is not also a shipped shape, so a rate refusal cannot stop it",
           kCase);
  }
}

// --- 2. The closed list -----------------------------------------------------

// Every shipped row passes, which is the property that lets the seam stop on
// one of them: a stop that fires on a shipped row would end a training run.
TEST(GemmClassTest, EveryShippedRowPasses) {
  const char* kCase = "every shipped row passes";
  const GemmClassBudget budget = H100();
  const GemmClassReport report = CheckClosedListGemmClass(budget);
  Expect(report.ok, "the closed list clears the class", kCase);
  Expect(report.judged == GemmRowCount(), "every row is judged", kCase);
  Expect(report.refused.empty(), "no row is refused", kCase);
}

// The margin, stated as a case: the tightest shipped row against both bounds.
// A rule tightened past these numbers would refuse a shipped call.
TEST(GemmClassTest, TheShippedMargin) {
  const char* kCase = "the shipped margin";
  const GemmClassBudget budget = H100();
  const double min_intensity = IntensityThreshold(budget);
  const double min_ideal_us = LaunchThresholdUs(budget);

  double worst_intensity = 1e300;
  double worst_ideal_us = 1e300;
  std::string worst_intensity_row;
  std::string worst_ideal_row;
  for (int index = 0; index < GemmRowCount(); ++index) {
    // The Muon rows are batched, so the class states nothing about them.
    if (GemmRowGemm(index).batch_count != 1) continue;
    const GemmClassVerdict verdict = JudgeGemmClass(GemmRowGemm(index), budget);
    if (verdict.intensity < worst_intensity) {
      worst_intensity = verdict.intensity;
      worst_intensity_row = GemmRowName(index);
    }
    if (verdict.ideal_us < worst_ideal_us) {
      worst_ideal_us = verdict.ideal_us;
      worst_ideal_row = GemmRowName(index);
    }
  }

  // The table states the two numbers the class rests on: the smallest intensity
  // of a shipped row is 405 FLOP for each byte, and the smallest call is 27 us.
  ExpectNear(worst_intensity, 405.5, 1.0,
             "the smallest shipped intensity (" + worst_intensity_row + ")",
             kCase);
  ExpectNear(worst_ideal_us, 27.14, 0.05,
             "the smallest shipped call (" + worst_ideal_row + ")", kCase);
  Expect(worst_intensity > 2.5 * min_intensity,
         "the intensity bound leaves 2.5 times the margin", kCase);
  Expect(worst_ideal_us > 1.5 * min_ideal_us,
         "the launch bound leaves 1.5 times the margin", kCase);
}

// --- 3. The pre-flight, and the profiles it refuses -------------------------

// The demo and standard profiles are two layers of hidden 64, and eight of
// hidden 512 at a 64-token sequence. Neither fills the GPU, so the pre-flight
// refuses them by name. That is a *report*: the seam stops a closed-list call
// and a one-slice call, and nothing else.
TEST(GemmClassTest, TheSmallProfilesAreReported) {
  const char* kCase = "a small profile is reported";
  const GemmClassBudget budget = H100();

  Config demo;
  demo.num_layers = 2;
  demo.num_heads = 4;
  demo.num_kv_heads = 2;
  demo.hidden_dim = 64;
  demo.seq_len = 64;
  demo.vocab_size = 487;
  demo.padded_vocab_size = 512;
  const GemmClassReport demo_report =
      CheckConfigGemmClass(demo, /*rows=*/1 * 64, budget);
  Expect(!demo_report.ok, "the demo profile is reported", kCase);
  Expect(demo_report.judged == 18, "six layers and three passes", kCase);
  Expect(!demo_report.refused.empty(), "the demo profile names a row", kCase);

  // The `h100` leg: eight layers of hidden 512 at a 256-token sequence. At one
  // row it is launch bound on every pass.
  Config h100;
  h100.num_layers = 8;
  h100.num_heads = 8;
  h100.num_kv_heads = 4;
  h100.hidden_dim = 512;
  h100.seq_len = 256;
  h100.vocab_size = 32768;
  h100.padded_vocab_size = 32768;
  const GemmClassReport one_row =
      CheckConfigGemmClass(h100, /*rows=*/1 * 256, budget);
  Expect(!one_row.ok, "the h100 leg at one row is reported", kCase);
  const GemmClassReport sixteen_rows =
      CheckConfigGemmClass(h100, /*rows=*/16 * 256, budget);
  Expect(sixteen_rows.refused.size() < one_row.refused.size(),
         "sixteen rows clears more of the h100 leg", kCase);

  // The `big` profile of the closed list: sixteen rows of 1024 tokens against
  // twenty layers of hidden 1280. Every call passes, which is what makes the
  // closed list the set the guard may stop on.
  Config big;
  big.num_layers = 20;
  big.num_heads = 10;
  big.num_kv_heads = 10;
  big.hidden_dim = 1280;
  big.seq_len = 1024;
  big.vocab_size = 32768;
  big.padded_vocab_size = 32768;
  const GemmClassReport big_report =
      CheckConfigGemmClass(big, /*rows=*/16 * 1024, budget);
  Expect(big_report.ok, "the big profile passes every rule", kCase);
}

// --- 4. The rule's own arithmetic -------------------------------------------

// One shape, at one budget, states a bound, and the bound moves with the budget
// and not with the measurement.
TEST(GemmClassTest, TheBoundsMoveWithTheDevice) {
  const char* kCase = "the bound is a device property";
  GemmParams params;
  params.m = 4096;
  params.n = 4096;
  params.k = 4096;
  params.transpose_b = true;
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);

  const GemmClassVerdict h100 = JudgeGemmClass(gemm, H100());
  Expect(h100.Accepted(), "the H100 serves a 4096 cube", kCase);

  // A GPU with the same arithmetic and a tenth of the memory is store bound on
  // the same call: the ratio moved and the shape did not.
  GemmClassBudget slow = H100();
  slow.bandwidth_bytes_per_second = 0.3e12;
  const GemmClassVerdict weak = JudgeGemmClass(gemm, slow);
  Expect(weak.refusal == GemmClassRefusal::kStoreExposed,
         "a memory-starved GPU refuses the same call", kCase);

  // A budget with no rate states nothing, and the rule then refuses nothing
  // beyond the structural one.
  const GemmClassVerdict unstated = JudgeGemmClass(gemm, GemmClassBudget{});
  Expect(unstated.Accepted(), "an unstated budget accepts", kCase);
}

// The two bounds are the numbers the messages quote, so they are checked
// against the constants directly.
TEST(GemmClassTest, TheThresholds) {
  const char* kCase = "the thresholds";
  const GemmClassBudget budget = H100();
  ExpectNear(IntensityThreshold(budget), 147.61, 0.01,
             "half the H100's FLOP for each byte", kCase);
  ExpectNear(LaunchThresholdUs(budget), 15.0, 1e-9, "five H100 launches",
             kCase);

  GemmParams params;
  params.m = 1280;
  params.n = 1280;
  params.k = 1280;
  ExpectNear(GemmFlops(ResolveGemm(params, /*fp32_c=*/false)),
             2.0 * 1280 * 1280 * 1280, 1.0, "two operations an element", kCase);
}

// A one-slice call is refused with no rate at all, which is what makes the rule
// a property of the schedule and not of a measurement.
TEST(GemmClassTest, TheDepthRuleIsStructural) {
  const char* kCase = "the depth rule needs no rate";
  GemmParams params;
  params.m = 4096;
  params.n = 4096;
  params.k = 64;  // one slice of the default schedule
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
  Expect(JudgeGemmClass(gemm, GemmClassBudget{}).refusal ==
             GemmClassRefusal::kPipelineDepth,
         "one slice is refused with an empty budget", kCase);

  params.k = 128;  // two slices
  const ResolvedGemm two_slices = ResolveGemm(params, /*fp32_c=*/false);
  Expect(JudgeGemmClass(two_slices, GemmClassBudget{}).Accepted(),
         "two slices clear the depth rule", kCase);
}

// The lever a message states is a number a caller can act on.
TEST(GemmClassTest, TheLeverIsANumber) {
  const char* kCase = "the lever is a number";
  const GemmClassBudget budget = H100();

  // A one-slice call cannot be fixed by rows, so the message names k.
  GemmParams thin_k;
  thin_k.m = 4096;
  thin_k.n = 4096;
  thin_k.k = 64;
  const GemmClassVerdict depth =
      JudgeGemmClass(ResolveGemm(thin_k, /*fp32_c=*/false), budget);
  Expect(depth.refusal == GemmClassRefusal::kPipelineDepth,
         "the one-slice call is refused", kCase);

  // A small square is launch bound, and its lever is the row count: the bound
  // is a whole-work bound, so the answer is rounded up to a whole tile row.
  GemmParams small;
  small.m = 512;
  small.n = 512;
  small.k = 512;
  small.transpose_b = true;
  const GemmClassVerdict launch =
      JudgeGemmClass(ResolveGemm(small, /*fp32_c=*/false), budget);
  Expect(launch.refusal == GemmClassRefusal::kLaunchBound,
         "the 512 cube is launch bound", kCase);
  Expect(launch.min_rows > 512, "the row lever asks for more rows", kCase);
  Expect(launch.min_rows % 128 == 0, "the row lever is a whole tile row",
         kCase);

  // A thin n keeps the intensity below the bound at every k, because the limit
  // as k grows is 2n/s and 128 is under the bound. The message must then offer
  // the width and not the depth as the lever.
  GemmParams thin_n;
  thin_n.m = 4096;
  thin_n.n = 128;
  thin_n.k = 4096;
  const GemmClassVerdict store =
      JudgeGemmClass(ResolveGemm(thin_n, /*fp32_c=*/false), budget);
  Expect(store.refusal != GemmClassRefusal::kNone, "a thin n is refused",
         kCase);
  Expect(store.min_k == 0,
         "a thin n has no k lever, so the message names the width", kCase);
}

// The seam stops a rate refusal only on a closed-list shape, so the set must be
// answerable, and it must answer no for a probe.
TEST(GemmClassTest, TheClosedListSetIsAnswerable) {
  const char* kCase = "the closed list is a set";
  Expect(IsClosedListShape(GemmRowGemm(0)), "a row is in its own set", kCase);
  Expect(GemmRowCount() == 15 + 13, "thirteen Muon and fifteen Linear rows",
         kCase);

  GemmParams probe;
  probe.m = 4096;
  probe.n = 4096;
  probe.k = 64;
  Expect(!IsClosedListShape(ResolveGemm(probe, false)),
         "a probe is not a shipped shape", kCase);
}

// --- 5. The boundary with a fused epilogue ----------------------------------

// **The class must never become the fusion switch.** An epilogue that folds an
// activation into the store adds `ops * m * n` FLOP to a call that already
// moves its operands, so the intensity rises and the verdict cannot change. The
// quantity a fusion wins is the bytes it removes from the *step*, which this
// call's own numbers cannot see: a pass over the `big` MLP moves 335 MB, and
// the epilogue that replaces it moves none. So the fused and the unfused form
// answer the same, and the choice between them is the plan's.
TEST(GemmClassTest, AFusedEpilogueKeepsTheVerdict) {
  const char* kCase = "a fused epilogue keeps the verdict";
  const GemmClassBudget budget = H100();

  // The `linear:fwd:fc` row: the call an MLP activation follows.
  for (int index = 0; index < GemmRowCount(); ++index) {
    const std::string name = GemmRowName(index);
    if (name != "linear:fwd:fc" && name != "linear:fwd:cls") continue;
    const ResolvedGemm gemm = GemmRowGemm(index);
    const double flops = GemmFlops(gemm);
    const double bytes = GemmBytes(gemm);
    // Four codes folded into one epilogue: bias, activation, and two scalings.
    const double epilogue = 4.0 * static_cast<double>(gemm.m) * gemm.n;
    const double plain_intensity = flops / bytes;
    const double fused_intensity = (flops + epilogue) / bytes;
    Expect(fused_intensity > plain_intensity,
           name + " reads higher with an epilogue", kCase);
    const GemmClassVerdict plain = JudgeGemmClass(gemm, budget);
    Expect(plain.Accepted(), name + " is accepted without the epilogue", kCase);
    // The epilogue is a rounding error against the operands, which is why the
    // rule cannot reward a fusion from this call's numbers alone.
    Expect(fused_intensity / plain_intensity < 1.01,
           name + " moves by under one percent: the fusion is invisible here",
           kCase);
  }

  // A pointwise pass judged as a GEMM is refused by three orders, so no single
  // threshold can serve both families. The pass reads two FLOP for each byte it
  // moves, and the class asks for 148.
  const double pass_intensity = 2.0 / (2.0 * 2.0);  // bf16: in and out
  const double gemm_bound = IntensityThreshold(budget);
  Expect(gemm_bound / pass_intensity > 140.0,
         "the GEMM bound is two orders above a pointwise pass", kCase);
}

}  // namespace

TEST(GemmClassTest, Harness) { std::printf("the GEMM performance class\n"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
