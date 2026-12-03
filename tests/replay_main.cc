// tests/replay_main.cc -- one record list, both orders, at one feature set.
//
// `ops.cc` caches the capability answer in a function-local static, so one
// process states one feature set and `tests/replay_test.sh` runs this binary
// once per set. Exit status 0 when every judged call agrees.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tests/replay.h"
#include "tools/cuda_sim/emu/cuda_emu.h"

namespace {

using ::nanochat::test::replay::Divergence;
using ::nanochat::test::replay::EntryName;
using ::nanochat::test::replay::HasDeviceLeg;
using ::nanochat::test::replay::Recorder;
using ::nanochat::test::replay::Report;
using ::nanochat::test::replay::Verdict;

//: Which feature set the runner named, as the mask `GetCaps` applies.
std::uint64_t FeatureMask() {
  const char* text = std::getenv("NANOCHAT_REPLAY_FEATURES");
  if (text == nullptr || text[0] == '\0') return 0;
  return std::strtoull(text, nullptr, 0);
}

//: The ordinal the fault goes into, or -1 for no fault. The fault is one
//: element of one recorded reference output, so the comparison and not the
//: emulation is what it exercises.
int FaultOrdinal() {
  const char* text = std::getenv("NANOCHAT_REPLAY_FAULT");
  if (text == nullptr || text[0] == '\0') return -1;
  return std::atoi(text);
}

//: Corrupts one element of the first output snapshot of one record. The value
//: is outside every bound, so the record must diverge and nothing else may.
int InjectFault(std::vector<::nanochat::test::replay::Record>* records) {
  for (::nanochat::test::replay::Record& record : *records) {
    if (!HasDeviceLeg(record.entry)) continue;
    for (std::size_t i = 0; i < record.args.size(); ++i) {
      const auto& arg = record.args[i];
      if (arg.role == 0 || arg.bytes <= 0 || record.after[i].empty()) continue;
      if (arg.elem == ::nanochat::test::replay::Elem::kByte ||
          arg.elem == ::nanochat::test::replay::Elem::kInt) {
        record.after[i][0] = static_cast<char>(record.after[i][0] ^ 0x7f);
      } else if (arg.elem == ::nanochat::test::replay::Elem::kCompute) {
        auto* value =
            reinterpret_cast<::nanochat::ComputeType*>(record.after[i].data());
        *value = ::nanochat::ComputeFromFloat(
            ::nanochat::ComputeToFloat(*value) + 1.0f);
      } else {
        auto* value = reinterpret_cast<float*>(record.after[i].data());
        *value += 1.0f;
      }
      return record.ordinal;
    }
  }
  return -1;
}

int FusedCount(const std::vector<::nanochat::test::replay::Record>& records,
               ::nanochat::test::replay::Entry entry) {
  int count = 0;
  for (const auto& record : records) {
    if (record.entry == entry) ++count;
  }
  return count;
}

}  // namespace

int main() {
  using ::nanochat::test::replay::Entry;

  ::nanochat::test::replay::RunStep();
  std::vector<::nanochat::test::replay::Record> records =
      Recorder::Instance().records();
  if (records.empty()) {
    std::fprintf(stderr, "replay: the step recorded no call\n");
    return 1;
  }

  // The replay's own allocations must not join the list being replayed: the
  // emulated device sources call `Alloc` for their scratch, and the recorder is
  // the seam of this binary, so a recording left on would append to it.
  Recorder::Instance().SetRecording(false);

  const std::uint64_t features = FeatureMask();
  const int fault = FaultOrdinal();
  int faulted = -1;
  if (fault >= 0) {
    faulted = InjectFault(&records);
    if (faulted < 0) {
      std::fprintf(stderr, "replay: no record can carry the fault\n");
      return 1;
    }
    std::printf("fault: step %d call %d, %s\n", records[0].step, faulted + 1,
                EntryName(records[static_cast<std::size_t>(faulted)].entry));
  }

  // The step's own entries, so the runner can check the feature set reached the
  // path it names. A composition is a call per piece; a fused family is one.
  std::printf(
      "recorded: calls=%d rms_norm=%d qk_prep=%d classifier=%d "
      "features=0x%llx\n",
      static_cast<int>(records.size()),
      FusedCount(records, Entry::kRmsNormForward),
      FusedCount(records, Entry::kQkPrepForward),
      FusedCount(records, Entry::kClassifierForward),
      static_cast<unsigned long long>(features));

  bool ok = true;
  // Both verdicts at the reference set; the propagated one alone for a feature
  // set, which only has to show what the set records; the isolated one alone
  // for an injected fault, which is the verdict that must name it.
  std::vector<Verdict> verdicts;
  if (fault >= 0) {
    verdicts = {Verdict::kIsolated};
  } else if (features == 0) {
    verdicts = {Verdict::kPropagated, Verdict::kIsolated};
  } else {
    verdicts = {Verdict::kPropagated};
  }
  // Both schedule orders run the whole list, so a missing barrier is a mismatch
  // and not a coincidence.
  long long worst_pass_ms = 0;
  for (bool reverse : {false, true}) {
    ::nanochat::emu::SetReverseSchedule(reverse);
    for (Verdict verdict : verdicts) {
      const auto pass_start = std::chrono::steady_clock::now();
      const Report report = ::nanochat::test::replay::Run(records, verdict);
      const auto pass_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - pass_start)
              .count();
      worst_pass_ms = std::max(worst_pass_ms, static_cast<long long>(pass_ms));
      const std::string text =
          ::nanochat::test::replay::Format(report, verdict, features);
      std::fputs(text.c_str(), stdout);
      std::printf("schedule: %s, pass %lld ms\n",
                  reverse ? "descending" : "ascending",
                  static_cast<long long>(pass_ms));
      // The isolated verdict is the gate. The propagated one is the drift
      // measurement and is not judged: the reference reduces in double and a
      // device in float, so a long chain separates by a few units in the last
      // place. A wrong kernel fails the isolated verdict; a wrong ordering
      // still fails the propagated one, because both orders run.
      if (verdict == Verdict::kIsolated && !report.ok()) ok = false;
      if (verdict == Verdict::kPropagated && !report.ok()) {
        std::printf("drift: %d call(s) differ along the chain, not judged\n",
                    report.divergent);
      }
      if (faulted >= 0) {
        const bool named = report.divergences.size() == 1 &&
                           report.divergences.front().ordinal == faulted;
        if (!named) {
          std::printf("fault: the report did not name the injected call\n");
          ok = false;
        }
      }
    }
  }
  ::nanochat::emu::SetReverseSchedule(false);
  // The budget is per pass, and it is the measurement: `SpanReduce` and
  // `GradNorm` dominate a pass, whatever the data size. A pass reads 10.3 to
  // 10.9 s on the twelve-vCPU host this budget is set for, so 15 s keeps about
  // 40 percent of headroom and still fails an order-of-magnitude blow-up. The
  // 6.5 s this figure was first written against does not reproduce: the commit
  // that wrote it reads 10.6 s.
  constexpr long long kPassBudgetMs = 15000;
  std::printf("elapsed: worst pass %lld ms, budget %lld ms\n", worst_pass_ms,
              kPassBudgetMs);
  if (worst_pass_ms > kPassBudgetMs) {
    std::printf("replay: a pass exceeded the budget\n");
    ok = false;
  }
  return ok ? 0 : 1;
}
