#ifndef NANOCHAT_POINTWISE_CLASS_H_
#define NANOCHAT_POINTWISE_CLASS_H_

// The performance class of one pointwise pass, and the rule that refuses a pass
// too small to pay for its own dispatch (docs/kernels.md Part 4 section 1).
//
// **This header sits above the seam, because two layers read it.** The graph
// refuses a step whose passes are under the floor (`src/ops.cc`), and the
// benchmark states the rate of a pass that clears it. So the rule lives here
// and not in a backend: `backends/cuda/kernels/pointwise_class.h` is one alias
// of this file, and there is one threshold in the tree.
//
// **This is the pointwise family's rule and not the GEMM's.** A pointwise pass
// reuses no operand, so its arithmetic intensity is one or two FLOP for each
// byte by construction. Judged by the GEMM class of
// `backends/cuda/gemm/gemm_class.h`, which asks for 148 FLOP for each byte,
// every pass in the tree would be refused: `relu^2` over the `big` MLP reads
// 0.5 against a GEMM's 961, which is 1,900 times below. A rule that fails a
// well-formed memory-bound pass measures the wrong resource.
//
// **What binds a pointwise pass is the memory rate, and what breaks it is the
// dispatch.** The seam states one contiguous run and no strides
// (`PointwiseParams` holds a count and a row width), so a pass cannot lose the
// vector unit to a layout. It can only be too small: below one launch's worth
// of traffic, the launch is the cost and the pass reports a fraction of the
// memory rate that says nothing about the kernel.
//
// 1. **`kTrafficMultiple` is a shape rule, so it stops.** A pass must move at
//    least this many launches of traffic: `launch_us * bandwidth`, which is
//    10.05 MB on an H100. The verdict is predictable from the count alone, and
//    `src/ops.cc` ends the process on it.
// 2. **`kMemoryShare` is a rate rule, so it gates.** A pass that clears the
//    floor should reach this share of the memory peak. The achieved share is a
//    measurement, so only the `pointwise_bf16` entry of `docs/baselines.json`
//    may compare against it.
//
// Precision free and device free: the budget is two numbers, so a host test
// checks the rule with no card and no driver.

#include <cmath>
#include <cstdio>
#include <string>

#include "nanochat/device_profile.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace pointwise_class {

// The share of the memory peak a pass that clears the traffic floor is expected
// to reach. It is the rate gate's value and not a per-shape rule.
inline constexpr double kMemoryShare = 0.8;

// The traffic floor, in launches of bandwidth. One launch must be hideable
// behind the traffic for the pass to report the memory rate rather than the
// dispatch cost.
inline constexpr double kTrafficMultiple = 1.0;

// The rates one verdict reads, from `DeviceProfile`.
struct Budget {
  double bandwidth_bytes_per_second = 0.0;
  double launch_us = 0.0;

  // True when the budget can state a verdict: a zero rate states no floor.
  bool Stated() const {
    return bandwidth_bytes_per_second > 0.0 && launch_us > 0.0;
  }
};

// The rule, and the closed list of names a stop or a report prints.
enum class Refusal {
  kNone = 0,
  // The pass moves less than `kTrafficMultiple` launches of traffic.
  kTrafficFloor,
};

// One verdict with every number it rests on.
struct Verdict {
  Refusal refusal = Refusal::kNone;
  // The elements of one pass, and the bytes it moves: one read and one write of
  // each element at the compute type's width.
  long long elements = 0;
  double bytes = 0.0;
  // `bytes / bandwidth`, in microseconds, and the floor it is compared with.
  double memory_us = 0.0;
  double min_bytes = 0.0;
  // The traffic in launches: `memory_us / launch_us`.
  double launches = 0.0;
  // The smallest element count that clears the floor, at this build's operand
  // width. Zero when the budget is not stated.
  long long min_elements = 0;

  bool Accepted() const { return refusal == Refusal::kNone; }
};

namespace {

// The bytes of one `ComputeType` element: two in a bf16 or fp8 build, four in
// the fp32 reference build.
inline double ElementBytes() {
  return static_cast<double>(sizeof(ComputeType));
}

}  // namespace

// The bytes one pass moves: every full operand is read once and the output is
// written once, at the width `ComputeType` states in this build. A two-input
// code (`kScaleAdd`, `kGateMul`) therefore moves three tensors and not two, and
// a shaped code reads its table once, which is `row_width` elements.
double PassBytes(PointwiseOp op, long long elements, int row_width);

// The count of full-size tensors one pass moves: the inputs plus the output.
int PassTensors(PointwiseOp op);

// The stop or report text: the op, the count, both numbers, and the one change
// that clears the rule.
std::string Message(PointwiseOp op, const PointwiseParams& params,
                    const Verdict& verdict, const Budget& budget);

inline const char* RefusalName(Refusal refusal) {
  switch (refusal) {
    case Refusal::kNone:
      return "none";
    case Refusal::kTrafficFloor:
      return "traffic-floor";
  }
  return "none";
}

inline const char* PointwiseOpName(PointwiseOp op) {
  switch (op) {
    case PointwiseOp::kScale:
      return "scale";
    case PointwiseOp::kScaleAdd:
      return "scale-add";
    case PointwiseOp::kGateMul:
      return "gate-mul";
    case PointwiseOp::kReluSquare:
      return "relu-square";
    case PointwiseOp::kSoftcap:
      return "softcap";
    case PointwiseOp::kExp:
      return "exp";
    case PointwiseOp::kRsqrt:
      return "rsqrt";
    case PointwiseOp::kLog:
      return "log";
    case PointwiseOp::kRowScale:
      return "row-scale";
    case PointwiseOp::kAffine:
      return "affine";
    case PointwiseOp::kSigmoid:
      return "sigmoid";
    case PointwiseOp::kRotatePair:
      return "rotate-pair";
  }
  return "pointwise";
}

inline double PassBytes(PointwiseOp op, long long elements, int row_width) {
  if (elements <= 0) return 0.0;
  // The full tensors, plus a shaped code's table read once.
  double transfers =
      static_cast<double>(elements) * static_cast<double>(PassTensors(op));
  if (row_width > 0) transfers += static_cast<double>(row_width);
  return transfers * ElementBytes();
}

inline int PassTensors(PointwiseOp op) {
  switch (op) {
    // Two inputs and one output.
    case PointwiseOp::kScaleAdd:
    case PointwiseOp::kGateMul:
      return 3;
    // One input and one output. `kRowScale` reads its second operand as a table
    // of `row_width` elements, which `PassBytes` adds.
    case PointwiseOp::kRowScale:
    case PointwiseOp::kScale:
    case PointwiseOp::kReluSquare:
    case PointwiseOp::kSoftcap:
    case PointwiseOp::kExp:
    case PointwiseOp::kRsqrt:
    case PointwiseOp::kLog:
    case PointwiseOp::kAffine:
    case PointwiseOp::kSigmoid:
    case PointwiseOp::kRotatePair:
      return 2;
  }
  return 2;
}

inline Verdict Judge(const PointwiseParams& params, const Budget& budget) {
  Verdict verdict;
  verdict.elements = params.count > 0 ? params.count : 0;
  verdict.bytes = PassBytes(params.op, verdict.elements, params.row_width);
  if (!budget.Stated()) return verdict;

  verdict.min_bytes = kTrafficMultiple * budget.launch_us * 1e-6 *
                      budget.bandwidth_bytes_per_second;
  verdict.memory_us = verdict.bytes / budget.bandwidth_bytes_per_second * 1e6;
  if (budget.launch_us > 0.0)
    verdict.launches = verdict.memory_us / budget.launch_us;
  // The per-element traffic of this code, so the count the floor asks for is of
  // the same code and not of a generic one.
  const double per_element =
      static_cast<double>(PassTensors(params.op)) * ElementBytes();
  if (per_element > 0.0) {
    const double table =
        params.row_width > 0 ? params.row_width * ElementBytes() : 0.0;
    const double needed = verdict.min_bytes - table;
    verdict.min_elements =
        needed > 0.0 ? static_cast<long long>(std::ceil(needed / per_element))
                     : 0;
  }
  if (verdict.bytes < verdict.min_bytes) {
    verdict.refusal = Refusal::kTrafficFloor;
  }
  return verdict;
}

inline std::string Message(PointwiseOp op, const PointwiseParams& params,
                           const Verdict& verdict, const Budget& budget) {
  char head[512];
  std::snprintf(head, sizeof(head),
                "unsupported pointwise pass: %s over %lld elements is %s.\n"
                "  the pass moves %.2f MB and one launch of this card moves "
                "%.2f MB.\n"
                "  at %.2f TB/s it costs %.3f us, which is %.2f launches of "
                "traffic.\n",
                PointwiseOpName(op), verdict.elements,
                RefusalName(verdict.refusal), verdict.bytes / 1e6,
                verdict.min_bytes / 1e6,
                budget.bandwidth_bytes_per_second / 1e12, verdict.memory_us,
                verdict.launches);
  std::string out(head);
  if (params.row_width > 0) {
    char shaped[128];
    std::snprintf(shaped, sizeof(shaped),
                  "  the code reads a row width of %d, so its index wraps %d "
                  "times.\n",
                  params.row_width,
                  params.row_width > 0 ? params.count / params.row_width : 0);
    out += shaped;
  }
  out += "  change: ";
  if (verdict.refusal == Refusal::kTrafficFloor) {
    if (verdict.min_elements > 0) {
      char fix[256];
      std::snprintf(fix, sizeof(fix),
                    "fuse this pass into the GEMM that produces its operand, "
                    "or raise the\n"
                    "  elements of one call to at least %lld, so the traffic "
                    "hides the launch.\n"
                    "  a fused epilogue moves no extra bytes and passes this "
                    "rule by construction.",
                    verdict.min_elements);
      out += fix;
    } else {
      out +=
          "fuse this pass into the GEMM that produces its operand.\n"
          "  no element count clears the floor on this card.";
    }
  } else {
    out += "the pass is supported.";
  }
  return out;
}

// The budget of the running device, from the profile table. A device with no
// profile row, or one that declares no rate, states an empty budget, and the
// judge then accepts every pass.
inline Budget BudgetForDevice(const std::string& device_name) {
  Budget budget;
  const DeviceProfile* profile = FindDeviceProfile(device_name);
  if (profile == nullptr) return budget;
  budget.bandwidth_bytes_per_second = profile->peak_bandwidth_bytes_per_second;
  budget.launch_us = profile->launch_us;
  return budget;
}

}  // namespace pointwise_class
}  // namespace nanochat

#endif  // NANOCHAT_POINTWISE_CLASS_H_
