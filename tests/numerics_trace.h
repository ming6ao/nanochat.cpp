#ifndef NANOCHAT_TESTS_NUMERICS_TRACE_H_
#define NANOCHAT_TESTS_NUMERICS_TRACE_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "nanochat/config.h"
#include "nanochat/tensor.h"
#include "tests/oracle_fixture.h"

// The staged numeric trace: one 10-layer model, four phases (training,
// evaluation, greedy generation, and the SFT and RL arithmetic), recorded as a
// flat list of named records, so one committed fixture can be replayed on the
// CPU reference backend, under `--config=sim`, and on a supported CUDA device.
//
// The fixture holds four record classes. The **exact class** is the
// configuration, the inputs, the token ids, the masks, and the valid-target
// counts. The **near-tie class** is the greedy identifiers and the argmax: a
// maximum over the logits, which a one-unit change in a logit can move. The
// **margin records** carry the evidence the near-tie rule reads. The
// **bounded-mean class** is the four computed means of each section: a mean
// averages the independent rounding errors of its terms, so it survives a
// coarse precision where a maximum does not.
//
// The exact class compares byte for byte on every backend and every precision.
// A near-tie record compares exactly where its recorded margin clears the
// tie threshold, and otherwise requires the run to resolve a near tie at the
// same position. A bounded-mean record compares through the one bound that
// `BoundedMeanHolds` states. Every other floating-point result is still not a
// record: its contract is the per-stage parity tests, which own a bound each.
//
// Container. The trace reuses the little-endian record layout that
// `src/data/record_file.h` owns, under its own 8-byte magic `NANONUM1`:
// `[magic][u32 version][u32 count]`, then one
// `[u16 name_len][name][u8 dtype][u8 ndim][u64 shape...][payload]` per record.
// The strings travel as `kUInt8` byte payloads.
//
// Record names. The header and the run parameters start with `header/`,
// `config/`, `opt/`, or `sched/`. The phases add `eval/`, `gen/`, `sft/`, and
// `rl/`. In the committed fixture every name carries a precision prefix, so one
// file holds all three sections: `fp32/gen/ids`, `bf16/gen/ids`, and
// `fp8/gen/ids`. A build compares its own section.
//
// Determinism. Every value comes from the model, the seed, and the committed
// tokenizer; nothing reads the clock or an entropy source. The trace pins the
// host thread count to one (`PinSingleThreaded`), so the fixture does not
// depend on the sandbox thread budget.
namespace nanochat {
namespace numerics {

// The fixture magic of the numeric trace container.
inline constexpr char kTraceMagic[] = "NANONUM1";

// The tie rule: every logit margin the run reports must exceed this value, or a
// one-unit roundoff difference can flip a greedy identifier. The fp32 section
// must clear it, and a bf16 or fp8 section prints the margin and does not fail
// on it.
inline constexpr double kMinMargin = 1e-5;

// The near-tie threshold, in compute-type units. A token identifier is a
// maximum over the logits, so a one-unit change in a logit can move it. A loss
// is a mean, so the same change disappears in it. That asymmetry is why a
// coarse-precision section cannot compare an identifier byte for byte.
//
// An absolute threshold cannot express this, because one representable step
// grows with the logit magnitude: a margin of `0.0078` is one bf16 step at a
// magnitude near one, and `0.03125` is one step near four. The trace therefore
// records the margin in units of the compute type at the row's largest
// magnitude, and the rule compares that count.
//
// The threshold is per precision, because the noise floor is:
//
//   fp32  1 unit   the accumulator itself; only exact ties are exempt
//   bf16  2 units  the stored logit is the only rounding
//   fp8   8 units  the classifier operands are E4M3, three mantissa bits
//
// Measured on the committed fixture: the ten known fp8 moves sit at 0, 1, 1, 1,
// 1, 1, 1, 4, and 5 units. The fp32 section relaxes 8 of 2048 positions and the
// fp8 section relaxes 703, so the budget below is what keeps the gate strong.
//
// The trace records `margin_units` beside the identifier it decided, and the
// comparison uses this rule:
//
//   1. a masked position compares exactly;
//   2. a position whose fixture margin exceeds the threshold compares exactly;
//   3. any other position may move, but only when the run also resolves a near
//      tie there;
//   4. the number of positions that move in one record must not exceed the
//      budget, so a broad drift fails even where every position is a near tie.
//
// `tools/isolation_gate.py` applies the same rule, and the tolerance entry
// states the threshold and the budget.
inline constexpr double kNearTieUnits = 8.0;

// The most positions one identifier record may move. The committed fp8 section
// moves 4 in one record and 6 in the other, so the budget is well above the
// measured value and far below a broad drift.
inline constexpr int kNearTieBudget = 24;

// The margin record that supports a token-identifier record, or an empty string
// when the record carries no identifier. `eval/argmax/0` becomes
// `eval/margin_units/0`, `gen/ids` becomes `gen/margin_units`, and `rl/ids/0`
// becomes `rl/margin_units/0`.
std::string MarginRecordOf(const std::string& record_name);

// The near-tie threshold of this build, in compute-type units. It is the
// precision's noise floor, and `kNearTieUnits` is the fp8 value that the
// tolerance file states for the fp8 section.
inline double NearTieThreshold() {
  if (nanochat::kBuildPrecision == nanochat::BuildPrecision::kFp8) {
    return kNearTieUnits;
  }
  return nanochat::kComputeIsBf16 ? 2.0 : 1.0;
}

// The near-tie rule. A masked position compares exactly, and so does a position
// whose fixture margin exceeds `NearTieThreshold()`. Any other position may
// move, but only when the run resolves a near tie there too. `detail` names the
// first violation, so a report is enough to diagnose it.
inline bool NearTieHolds(const std::vector<std::int32_t>& got_ids,
                         const std::vector<std::int32_t>& want_ids,
                         const std::vector<float>& got_margins,
                         const std::vector<float>& want_margins,
                         std::string* detail) {
  if (got_ids.size() != want_ids.size() ||
      got_margins.size() != want_ids.size() ||
      want_margins.size() != want_ids.size()) {
    *detail = "the identifier and margin records disagree on length";
    return false;
  }
  const double threshold = NearTieThreshold();
  int moved = 0;
  for (std::size_t i = 0; i < want_ids.size(); ++i) {
    if (got_ids[i] != want_ids[i]) ++moved;
    if (want_ids[i] < 0 || want_margins[i] > threshold) {
      if (got_ids[i] != want_ids[i]) {
        *detail = "element " + std::to_string(i) + " is " +
                  std::to_string(got_ids[i]) + ", expected " +
                  std::to_string(want_ids[i]) + " (fixture margin " +
                  std::to_string(want_margins[i]) +
                  " units clears the tie threshold)";
        return false;
      }
      continue;
    }
    if (got_margins[i] > threshold) {
      *detail = "element " + std::to_string(i) + " moved from " +
                std::to_string(want_ids[i]) + " to " +
                std::to_string(got_ids[i]) +
                " without a near tie (fixture margin " +
                std::to_string(want_margins[i]) + " units, run margin " +
                std::to_string(got_margins[i]) + " units)";
      return false;
    }
  }
  if (moved > kNearTieBudget) {
    *detail = std::to_string(moved) + " positions moved, above the budget of " +
              std::to_string(kNearTieBudget);
    return false;
  }
  return true;
}

// One record of the trace, in the container's encoding.
struct Record {
  std::string name;
  oracle::DType dtype = oracle::DType::kFp32;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> payload;
};

Record Fp32Record(const std::string& name, float value);
Record Fp32VectorRecord(const std::string& name, const float* values,
                        std::int64_t count);
Record Int32Record(const std::string& name, std::int32_t value);
Record Int32VectorRecord(const std::string& name, const int* values,
                         std::int64_t count);
Record Int64Record(const std::string& name, std::int64_t value);
Record BytesRecord(const std::string& name, const std::string& text);

// FNV-1a over the raw bytes, 64 bit. The emitter uses it to print a checksum of
// the container it writes.
std::uint64_t HashBytes(const void* data, std::size_t bytes);

// The compile-time identity of the running build. `BackendName` is "cpu" for
// the reference backend -- including the simulator leg, which shares the code
// path -- and "cuda" for the device backend. `PrecisionName` is the selected
// storage precision, and `BuildName` joins the two.
std::string BackendName();
std::string PrecisionName();
std::string BuildName();

// Serializes records into the little-endian container that `Fixture::Parse`
// reads. The order is the vector order.
std::vector<std::uint8_t> SerializeTrace(const std::vector<Record>& records);

// The reference configuration of
Config ReferenceConfig();

// The fixed shape of the trace. The defaults are the reference values; a caller
// changes them only to build a smaller trace.
struct TraceShape {
  std::uint64_t seed = 42;
  int steps = 5;        // optimizer steps in the train phase
  int batches = 6;      // synthetic pretraining batches (one per trace step)
  int eval_steps = 2;   // evaluation batches
  int gen_prompt = 16;  // prompt tokens of the generation phase
  int gen_tokens = 16;  // greedy tokens of the generation phase
  int rl_samples = 4;   // rollout rows of the RL phase
  int rl_prompt = 16;   // prompt tokens of the RL rollout
  int rl_tokens = 32;   // greedy tokens of the RL rollout
  int rl_num_passes = 2;
  int rl_examples_per_rank = 4;
};

const TraceShape& DefaultShape();

// Observed quantities of one trace run, for the report.
struct TraceStats {
  int records = 0;
  int parameters = 0;
  double min_gen_margin = 0.0;
  double min_eval_margin = 0.0;
  double min_rl_margin = 0.0;
  double eval_bpb = 0.0;
  double sft_loss = 0.0;
  double rl_loss = 0.0;
  int gen_path_mismatch = 0;
  int rl_path_mismatch = 0;
  std::vector<double> train_loss;
};

// Runs every phase once and returns the records in a fixed order. The tokenizer
// path supplies the document loader of the evaluation phase, so it must name a
// readable `NCTOKEN1` artifact. `stats` may be null.
std::vector<Record> RunTrace(const Config& config, const TraceShape& shape,
                             const std::string& tokenizer_path,
                             TraceStats* stats);

// The verdict of one comparison.
struct TraceComparison {
  int failures = 0;
  int compared = 0;
};

// The three sections a committed fixture carries, in file order.
const std::vector<std::string>& TraceSections();

// The prefix a record name carries in the fixture: "<precision>/".
std::string SectionPrefix();

// --- the bounded-mean class ------------------------------------------------
//
// The fourth record class. A mean averages the independent rounding errors of
// its terms, so it survives a coarse precision where a maximum does not, and a
// trajectory multiplies it only slowly. The trace records four means in every
// section:
//
//   train/loss/<step>  the loss the model computes at that optimizer step
//   eval/bpb           the evaluation bits per byte
//   sft/loss           the masked weighted mean of the SFT arithmetic
//   rl/loss            the weighted objective of the RL arithmetic
//
// The bound is relative with a small absolute floor, per record, because the
// values span six orders of magnitude. The measured worst deltas are the
// distances between the fp32 section of the committed fixture and its bf16 and
// fp8 sections, which is what a coarse precision costs the recorded mean:
//
//   record           measured worst delta   bound
//   train/loss/<k>   1.1e-4 (value 6.29)    rtol 1e-3
//   eval/bpb         9.7e-4 (value 6.95)    rtol 1e-3
//   sft/loss         1.4e-3 (value 3.22)    rtol 1e-3
//   rl/loss          5.1e-6 (value 3.1e-5)  rtol 5e-2, atol 1e-5
//
// Each bound keeps a factor of at least two on its measured value: 56 times on
// the training loss, 7 times on the bits per byte, 2.3 times on the SFT loss,
// and 2.2 times on the RL loss. The SFT loss is therefore the tightest record,
// and a broken kernel moves a loss by `O(1)`, so the gate keeps two orders of
// magnitude on the other side.
//
// The table lives here and nowhere else. `CompareTraces` applies it to a run,
// and `models/<name>/tolerances.json` cites it through one selector per record
// pattern, as the near-tie rule already does.
inline constexpr double kMeanTrainLossRtol = 1e-3;
inline constexpr double kMeanEvalBpbRtol = 1e-3;
inline constexpr double kMeanSftLossRtol = 1e-3;
inline constexpr double kMeanRlLossRtol = 5e-2;
inline constexpr double kMeanRlLossAtol = 1e-5;

// The bound of one record.
struct MeanBound {
  double atol = 0.0;
  double rtol = 0.0;
};

// The bound of one record, or `false` when the record is not a bounded mean. A
// section prefix (`fp32/`, `bf16/`, `fp8/`) is accepted and ignored, so this
// rule reads a run's record and a fixture record alike.
inline bool MeanBoundOf(const std::string& record_name, MeanBound* bound) {
  std::string name = record_name;
  for (const std::string& section : TraceSections()) {
    const std::string prefix = section + "/";
    if (name.compare(0, prefix.size(), prefix) == 0) {
      name = name.substr(prefix.size());
      break;
    }
  }
  if (name.rfind("train/loss/", 0) == 0) {
    bound->atol = 0.0;
    bound->rtol = kMeanTrainLossRtol;
    return true;
  }
  if (name == "eval/bpb") {
    bound->atol = 0.0;
    bound->rtol = kMeanEvalBpbRtol;
    return true;
  }
  if (name == "sft/loss") {
    bound->atol = 0.0;
    bound->rtol = kMeanSftLossRtol;
    return true;
  }
  if (name == "rl/loss") {
    bound->atol = kMeanRlLossAtol;
    bound->rtol = kMeanRlLossRtol;
    return true;
  }
  return false;
}

// The bounded-mean comparison of one element, `|got - want| <= atol + rtol *
// |want|`. A non-finite value fails, so a kernel that produces a NaN or an
// infinity cannot pass through the relative term.
inline bool BoundedMeanHolds(float got, float want, const MeanBound& bound) {
  if (!std::isfinite(got)) return false;
  const double difference =
      std::fabs(static_cast<double>(got) - static_cast<double>(want));
  return difference <=
         bound.atol + bound.rtol * std::fabs(static_cast<double>(want));
}

// Compares `got` (unprefixed names) against the section of the golden that
// belongs to the running build. The exact class compares byte for byte, the
// near-tie class compares through `NearTieHolds`, and the bounded-mean class
// compares through `MeanBoundOf` and `BoundedMeanHolds`; there is no other
// tolerance mode. The schema check requires all three sections to exist and to
// carry the same record names in the same order, so a section cannot silently
// lose a record.
TraceComparison CompareTraces(const std::vector<Record>& got,
                              const oracle::Fixture& golden,
                              const std::string& label,
                              bool require_all_sections = true);

// Pins the host thread count to one before the first kernel call, so the CPU
// trace does not depend on the sandbox thread budget. Call it first in main().
void PinSingleThreaded();

}  // namespace numerics
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_NUMERICS_TRACE_H_
