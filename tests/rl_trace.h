#ifndef NANOCHAT_TESTS_RL_TRACE_H_
#define NANOCHAT_TESTS_RL_TRACE_H_

// The compact RL numeric trace of the emulation tier.
//
// One committed fixture holds the CPU reference of a small RL stage: four
// greedy rollouts, the reward and advantage row, the shifted sampled targets,
// and one optimizer step (two steps in the reference). The trace runs through
// the selected backend, so the same source compares the CPU reference and the
// emulated device sources. See docs/emulation-engine.md and docs/testing.md.

#include <cstdint>
#include <vector>

#include "nanochat/config.h"
#include "tests/numerics_trace.h"

namespace nanochat {
namespace rltrace {

//: The small shape the trace runs: two layers, one head, hidden 128, sequence
//: 32, vocabulary 487 padded to 512, and value embeddings on.
Config TraceConfig();

//: The fixed seed for the model and the prompts.
inline constexpr std::uint64_t kTraceSeed = 20241207;

//: The rollout shape: four prompts, one greedy sample each, eight prompt
//: tokens, and four generated tokens (twelve tokens per row).
inline constexpr int kNumPrompts = 4;
inline constexpr int kPromptLen = 8;
inline constexpr int kMaxTokens = 4;
inline constexpr int kRowLen = kPromptLen + kMaxTokens;
inline constexpr int kSteps = 2;
inline constexpr int kNumPasses = 2;
inline constexpr int kExamplesPerRank = 2;

//: The valid target count: one per sampled token across all rows.
inline constexpr int kValidTargets = kNumPrompts * kMaxTokens;

//: The RL divisor: valid targets times passes times examples per rank.
inline constexpr std::int64_t kDivisor =
    static_cast<std::int64_t>(kValidTargets) * kNumPasses * kExamplesPerRank;

struct Stats {
  int records = 0;
  float loss = 0.0f;
  float grad_norm = 0.0f;
};

//: Runs the trace on the selected backend and returns its flat record list.
std::vector<numerics::Record> RunRlTrace(const Config& config,
                                         Stats* stats = nullptr);

}  // namespace rltrace
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_RL_TRACE_H_
