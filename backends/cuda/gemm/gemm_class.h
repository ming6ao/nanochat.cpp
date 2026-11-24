#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_CLASS_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_CLASS_H_

// The performance class of a GEMM call, and the rule that refuses a call whose
// shape cannot use the card (docs/kernels.md Part 3 section 6).
//
// `JudgeWgmma` answers "can the body take this call". This header answers the
// second question the seam must answer before it dispatches: "is this call
// worth the card at all". A call of the body's structural class whose shape
// caps its own rate far below the card is unsupported, and it stops at the host
// with the one change that clears it. That is the same discipline `JudgeWgmma`
// already applies: a call the tree cannot serve well is not quietly served
// slowly.
//
// **Three rules, and one of them is structural.**
//
// 1. `kPipelineDepth`: the contraction axis is shallower than two staged
//    slices. One slice fills a pipeline and drains it, so there is no steady k
//    loop to overlap the fill with. This is a property of the schedule and not
//    a measurement, so it holds on every card.
// 2. `kLaunchBound`: the call's whole arithmetic, at the declared peak, costs
//    less than `kLaunchMultiple` launches. The dispatch then dominates and the
//    reported rate would be a launch measurement.
// 3. `kStoreExposed`: the call's roofline bound is below `kIntensityShare` of
//    the card, because it stores far more bytes than it reuses operands. The
//    bound is `min(peak, intensity * bandwidth)`, where the intensity is the
//    necessary work over the bytes the call must move once.
//
// Rules 2 and 3 read a rate, so a *verdict* from them is not a measurement. The
// seam therefore stops on them only for a shape the class has measured: a row
// of the closed list (`dispatch.h`), whose fraction of cuBLAS is a baseline
// entry. Any other call keeps the path it had. That boundary is deliberate: a
// rate claim needs a baseline entry, and `docs/baselines.json` holds one for
// the closed list and for nothing else. `CheckConfigGemmClass` reports the
// verdicts for a whole `Config`, so an operator sees a small-config call that
// sits below the bar before a run starts, without the guard stopping a shape
// the tree has never measured.
//
// Precision free and device free: the budget is three numbers a caller passes
// in, so a host test checks every rule with no card and no driver.

#include <cstddef>
#include <string>
#include <vector>

#include "backends/cuda/gemm/gemm_shape.h"
#include "nanochat/config.h"

namespace nanochat {
namespace kernels {

// `kLaunchMultiple`: a call must cost at least this many launches of work at
// the declared peak. Five keeps a decoder-like call (16384 by 256 by 2048, 17.4
// us ideal on an H100) and refuses the decade probes below it.
inline constexpr double kLaunchMultiple = 5.0;

// `kIntensityShare`: a call's roofline bound must be at least this share of the
// declared peak. One half refuses a call that moves three bytes for every two
// it reuses (a k of 64 at bf16) and passes every row of the closed list, whose
// smallest intensity is 405 FLOP for each byte against a threshold of 148.
inline constexpr double kIntensityShare = 0.5;

// The rates one verdict reads. A caller fills it from `DeviceProfile`, so this
// header needs no device table and no driver.
struct GemmClassBudget {
  // The dense rate of the compute type the call runs, in FLOP/s.
  double peak_flops = 0.0;
  // The peak memory rate, in bytes per second.
  double bandwidth_bytes_per_second = 0.0;
  // The nominal cost of one launch, in microseconds.
  double launch_us = 0.0;

  // True when the budget can state a verdict at all. A zero rate states no
  // denominator, and the rule then refuses nothing.
  bool Stated() const {
    return peak_flops > 0.0 && bandwidth_bytes_per_second > 0.0;
  }
};

// The class rules, in the order the judge tests them.
enum class GemmClassRefusal {
  kNone = 0,
  // The contraction axis is shallower than two staged slices.
  kPipelineDepth,
  // The whole call is cheaper than `kLaunchMultiple` launches.
  kLaunchBound,
  // The roofline bound is below `kIntensityShare` of the declared peak.
  kStoreExposed,
};

// `refusal` as a stop, a report, or a benchmark column spells it.
const char* GemmClassRefusalName(GemmClassRefusal refusal);

// One verdict, with every number it rests on, so a caller can state the
// arithmetic and not only the answer.
struct GemmClassVerdict {
  GemmClassRefusal refusal = GemmClassRefusal::kNone;
  // The necessary work of the call, in FLOP.
  double flops = 0.0;
  // The bytes the call moves once: both operands and C.
  double bytes = 0.0;
  // `flops` over `bytes`, in FLOP for each byte.
  double intensity = 0.0;
  // `flops` at the declared peak, in microseconds.
  double ideal_us = 0.0;
  // The two bounds the rules compare against, so a message states them.
  double min_ideal_us = 0.0;
  double min_intensity = 0.0;
  // The smallest row count that clears both rate rules at this `n`, `k`, and
  // store type, rounded up to a whole tile row. Zero when no row count clears
  // them, which is the case that needs a wider `k` instead.
  long long min_rows = 0;
  // The smallest `k` that clears the store bound at this `m` and `n`, rounded
  // up to a whole k slice. Zero when no `k` clears it.
  long long min_k = 0;

  bool Accepted() const { return refusal == GemmClassRefusal::kNone; }
};

// The necessary work of one call: two operations for each element of the
// product, over every batch slice.
double GemmFlops(const ResolvedGemm& gemm);

// The bytes the call moves once: both operands, which are bf16 in both store
// forms, and C at its own store type.
double GemmBytes(const ResolvedGemm& gemm);

// The verdict for one call. A budget that states no rate accepts every call,
// because a rule with no denominator has nothing to compare.
GemmClassVerdict JudgeGemmClass(const ResolvedGemm& gemm,
                                const GemmClassBudget& budget);

// The stop text of a refused call: the name, the shape, both numbers, the
// device, and the one change that clears the rule. One string, so the seam, the
// pre-flight, and a log line state the same words.
std::string GemmClassMessage(const char* row_name, const ResolvedGemm& gemm,
                             const GemmClassVerdict& verdict,
                             const GemmClassBudget& budget);

// --- The pre-flight ---------------------------------------------------------

// One call of a configuration, with its verdict.
struct GemmClassRow {
  std::string name;  // the `linear:<pass>:<layer>` spelling of `dispatch.h`
  ResolvedGemm gemm;
  GemmClassVerdict verdict;
};

// Every call of one configuration that a class rule refuses, and the count of
// calls the pre-flight judged.
struct GemmClassReport {
  bool ok = true;
  int judged = 0;
  std::vector<GemmClassRow> refused;
};

// The verdicts of one configuration: the six Linear layers of `Config` at
// `rows` token positions, in the three passes `src/ops.cc` issues, which is the
// same derivation the closed list of `dispatch.h` uses. `rows` is the product a
// caller states, `batch * seq`, because `Config` holds no batch. Pure, so a
// training command can print the answer before its first step, and a test can
// check it with no card.
GemmClassReport CheckConfigGemmClass(const Config& model, int rows,
                                     const GemmClassBudget& budget);

// The verdicts of the closed list (`dispatch.h`), which is the set of shapes
// the class has measured. `dispatch_test` states that every row is accepted.
GemmClassReport CheckClosedListGemmClass(const GemmClassBudget& budget);

// True when this call is a row of the closed list. The seam reads it to decide
// whether a rate refusal is a stop or a report.
bool IsClosedListShape(const ResolvedGemm& gemm);

// The budget of the running device, from the profile table. A device with no
// profile row, or one that declares no rate, states an empty budget, and the
// judge then accepts every call.
GemmClassBudget GemmClassBudgetForDevice(const std::string& device_name);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_CLASS_H_
