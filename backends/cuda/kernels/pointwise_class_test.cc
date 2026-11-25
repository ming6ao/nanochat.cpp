// The gate of the pointwise class (pointwise_class.h, docs/kernels.md Part 4
// section 1).
//
// The rule is arithmetic over a pass's count and two rates, so it is checkable
// with no card. The budget below is the H100 entry of
// `backends/cuda/caps.json`: 3.35 TB/s of memory and a 3 us launch, so one
// launch moves 10.05 MB.
//
// Two sets decide the design. The passes the model actually issues must clear
// the floor at a real shape and fail it at a toy one, and the family must be
// shown to be far from the GEMM's resource: a pointwise pass reads about half a
// FLOP for each byte against the 148 the GEMM class asks for, which is why the
// two families cannot share one threshold.
//
// CPU only: no device, no driver, no toolkit.

#include <cstdio>
#include <string>

#include "backends/cuda/kernels/pointwise_class.h"  // IWYU pragma: keep
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace {

using nanochat::ComputeType;
using nanochat::PointwiseOp;
using nanochat::PointwiseParams;
using nanochat::kernels::pointwise_class::Budget;
using nanochat::kernels::pointwise_class::Judge;
using nanochat::kernels::pointwise_class::kMemoryShare;
using nanochat::kernels::pointwise_class::kTrafficMultiple;
using nanochat::kernels::pointwise_class::Message;
using nanochat::kernels::pointwise_class::PassBytes;
using nanochat::kernels::pointwise_class::PassTensors;
using nanochat::kernels::pointwise_class::Refusal;
using nanochat::kernels::pointwise_class::RefusalName;
using nanochat::kernels::pointwise_class::Verdict;

int g_failures = 0;

void Expect(bool condition, const std::string& what, const char* case_name) {
  if (condition) return;
  std::fprintf(stderr, "FAIL: %s (%s)\n", what.c_str(), case_name);
  ++g_failures;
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

// The H100 rates, which is the device the GEMM baseline names.
Budget H100() {
  Budget budget;
  budget.bandwidth_bytes_per_second = 3.35e12;
  budget.launch_us = 3.0;
  return budget;
}

// One pass of `count` elements of the code the MLP issues.
PointwiseParams ReluSquare(long long count) {
  PointwiseParams params;
  params.op = PointwiseOp::kReluSquare;
  params.count = static_cast<int>(count);
  params.row_width = 0;
  return params;
}

// The bytes one element moves in this build, which the counts below derive
// from.
double ElementBytes() { return static_cast<double>(sizeof(ComputeType)); }

// --- 1. The traffic floor
// -----------------------------------------------------

// One launch moves `launch_us * bandwidth`, and a pass below that floor reports
// the dispatch and not the memory rate.
void CheckTheFloorIsOne() {
  const char* kCase = "the traffic floor is one launch";
  const Budget budget = H100();
  const double one_launch_mb =
      budget.launch_us * 1e-6 * budget.bandwidth_bytes_per_second / 1e6;
  ExpectNear(one_launch_mb, 10.05, 0.01, "one H100 launch moves 10.05 MB",
             kCase);
  ExpectNear(kTrafficMultiple, 1.0, 1e-12, "the floor is one launch", kCase);
  ExpectNear(kMemoryShare, 0.8, 1e-12, "the rate target is 0.8", kCase);
}

// A pass moves each element once for each tensor it touches: one input and one
// output for a single-input code, and two inputs and one output for `kScaleAdd`
// or `kGateMul`.
void CheckTheBytes() {
  const char* kCase = "the bytes a pass moves";
  ExpectNear(PassBytes(PointwiseOp::kReluSquare, 1000, 0),
             2000.0 * ElementBytes(), 1e-9, "one read and one write an element",
             kCase);
  ExpectNear(PassBytes(PointwiseOp::kScaleAdd, 1000, 0),
             3000.0 * ElementBytes(), 1e-9,
             "a two-input code moves three tensors", kCase);
  ExpectNear(PassBytes(PointwiseOp::kScale, 0, 0), 0.0, 1e-12,
             "an empty pass moves nothing", kCase);
  // A shaped code reads its table once, which is `row_width` elements.
  ExpectNear(PassBytes(PointwiseOp::kRowScale, 1000, 64),
             2064.0 * ElementBytes(), 1e-9, "a shaped code adds its table",
             kCase);
  Expect(PassTensors(PointwiseOp::kGateMul) == 3, "gate-mul moves three",
         kCase);
  Expect(PassTensors(PointwiseOp::kReluSquare) == 2, "relu^2 moves two", kCase);
}

// --- 2. The shapes the model issues ------------------------------------------

// The launches of traffic one pass carries, at the build's own element width. A
// bf16 build moves two bytes an element and the fp32 reference build four, so
// the same count is two launches apart; the rule reads the bytes either way.
double LaunchesOf(const PointwiseParams& params, const Budget& budget) {
  const double seconds = PassBytes(params.op, params.count, params.row_width) /
                         budget.bandwidth_bytes_per_second;
  return seconds * 1e6 / budget.launch_us;
}

// The `big` MLP activation: 16,384 rows by a 5,120-wide expansion. It clears
// the floor by more than thirty times at bf16, which is what a shape worth
// fusing into looks like.
void CheckTheBigActivationClears() {
  const char* kCase = "the big activation clears";
  const Budget budget = H100();
  const long long count = 16384LL * 5120;
  const Verdict verdict = Judge(ReluSquare(count), budget);
  Expect(verdict.Accepted(), "the big relu^2 clears the floor", kCase);
  Expect(verdict.elements == count, "83.9 million elements", kCase);
  ExpectNear(verdict.launches, LaunchesOf(ReluSquare(count), budget), 0.01,
             "the traffic is the pass's own bytes over one launch", kCase);
  Expect(verdict.min_elements > 0, "the floor states an element count", kCase);
}

// The `h100` leg's activation: 4,096 rows by a 2,048-wide expansion. It clears
// the floor by about three times at bf16, so the leg's passes are legal.
void CheckTheH100ActivationClears() {
  const char* kCase = "the h100 activation clears";
  const Budget budget = H100();
  const long long count = 4096LL * 2048;
  const Verdict verdict = Judge(ReluSquare(count), budget);
  Expect(verdict.Accepted(), "the h100 relu^2 clears the floor", kCase);
  ExpectNear(verdict.launches, LaunchesOf(ReluSquare(count), budget), 0.01,
             "the traffic is the pass's own bytes over one launch", kCase);
}

// A toy shape: 64 rows by a 2,048-wide expansion, which is the `standard`
// profile's activation. It is refused, because the pass would report one launch
// and not the memory rate.
void CheckTheToyActivationIsRefused() {
  const char* kCase = "a toy activation is refused";
  const Budget budget = H100();
  const Verdict trial = Judge(ReluSquare(64LL * 2048), budget);
  Expect(trial.refusal == Refusal::kTrafficFloor, "the toy relu^2 is refused",
         kCase);
  Expect(trial.launches < 1.0, "its traffic is under one launch", kCase);

  const Verdict tiny = Judge(ReluSquare(64), budget);
  Expect(tiny.refusal == Refusal::kTrafficFloor, "a 64-element pass is refused",
         kCase);
}

// The element count the floor asks for, at this build's width.
void CheckTheFloorStatesACount() {
  const char* kCase = "the floor states a count";
  const Budget budget = H100();
  const Verdict verdict = Judge(ReluSquare(1024), budget);
  Expect(verdict.refusal == Refusal::kTrafficFloor, "a small pass is refused",
         kCase);
  // One element of the floor is two elements moved at this width, so the count
  // is the floor's bytes over twice the width.
  const double expected = 10.05e6 / (2.0 * ElementBytes());
  ExpectNear(static_cast<double>(verdict.min_elements), expected,
             1.0 + expected * 1e-6, "the count the floor asks for", kCase);
}

// --- 3. The family boundary
// ---------------------------------------------------

// A pointwise pass reads about half a FLOP for each byte, and the GEMM class
// asks for 148. The two are three orders apart, which is why one threshold
// cannot serve both families: a pass that clears its own memory floor would
// fail a reuse measure by a factor of about 300.
void CheckTheFamiliesAreFarApart() {
  const char* kCase = "the two families are far apart";
  const Budget budget = H100();
  const Verdict verdict = Judge(ReluSquare(16384LL * 5120), budget);
  Expect(verdict.Accepted(), "the big pass is supported", kCase);
  const double pass_intensity = 2.0 / (2.0 * ElementBytes());
  const double gemm_threshold = 147.61;
  Expect(pass_intensity < 1.0, "a pointwise pass reads under one FLOP a byte",
         kCase);
  Expect(gemm_threshold / pass_intensity > 140.0,
         "the GEMM bound is two orders above a pass", kCase);
}

// --- 4. The verdict's own edges ----------------------------------------------

// A budget with no rate has no floor, and then nothing is refused.
void CheckAnUnstatedBudgetAccepts() {
  const char* kCase = "an unstated budget accepts";
  const Verdict verdict = Judge(ReluSquare(64), Budget{});
  Expect(verdict.Accepted(), "no rate refuses nothing", kCase);
  Expect(verdict.min_elements == 0, "no rate states no count", kCase);
}

// The message states the numbers and offers fusion as the lever, which is the
// change that clears the rule without moving a byte.
void CheckTheMessageNamesTheLever() {
  const char* kCase = "the message names the lever";
  const Budget budget = H100();
  const PointwiseParams params = ReluSquare(64);
  const Verdict verdict = Judge(params, budget);
  const std::string message = Message(params.op, params, verdict, budget);
  Expect(message.find("traffic-floor") != std::string::npos,
         "the message names the rule", kCase);
  Expect(message.find("relu-square") != std::string::npos,
         "the message names the code", kCase);
  Expect(message.find("fuse this pass into the GEMM") != std::string::npos,
         "the message offers fusion as the lever", kCase);
  Expect(std::string(RefusalName(Refusal::kTrafficFloor)) == "traffic-floor",
         "the rule names itself", kCase);
}

}  // namespace

int main() {
  CheckTheFloorIsOne();
  CheckTheBytes();
  CheckTheBigActivationClears();
  CheckTheH100ActivationClears();
  CheckTheToyActivationIsRefused();
  CheckTheFloorStatesACount();
  CheckTheFamiliesAreFarApart();
  CheckAnUnstatedBudgetAccepts();
  CheckTheMessageNamesTheLever();

  if (g_failures == 0) {
    std::fprintf(stdout, "PASS: the pointwise performance class\n");
    return 0;
  }
  std::fprintf(stderr, "%d failure(s)\n", g_failures);
  return 1;
}
