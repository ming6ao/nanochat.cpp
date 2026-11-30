#ifndef NANOCHAT_BACKENDS_CUDA_COLLECTIVE_RING_SCHEDULE_JUDGE_H_
#define NANOCHAT_BACKENDS_CUDA_COLLECTIVE_RING_SCHEDULE_JUDGE_H_

#include "absl/status/status.h"
#include "backends/cuda/collective/ring_schedule.h"

// The trace judge for the native collective. It is host work, and only a host
// test calls it, so it sits in its own header: `ring_schedule.h` is a header a
// device source parses, and that header names no Abseil type
// (`docs/dependency-admission.md`, rule 2).

namespace nanochat {
namespace cuda_backend {

// Checks the trace against the four rules of section 10:
//   1. every slot is used by one operation at a time;
//   2. the step order is monotonic (the dependency graph has no cycle);
//   3. every receive has a matching send of the same chunk;
//   4. no event names an invalid slot.
[[nodiscard]] absl::Status JudgeScheduleTrace(const ScheduleTrace& trace);

}  // namespace cuda_backend
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_COLLECTIVE_RING_SCHEDULE_JUDGE_H_
