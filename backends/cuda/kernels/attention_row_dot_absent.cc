// The stand-in for the row dot product of the attention backward.
//
// The pass is a bf16 or fp8 device source, and `attention.cu` states it
// unconditionally before it launches the Hopper backward: the shape answer of
// `UseHopperAttentionBackward` is what decides whether that branch runs, and
// the branch is a cheap predicate in every build. So a build that compiles
// neither the pass nor the Hopper tile links this file, and the two symbols
// resolve without a call ever reaching them.
//
// `decltype`-free on purpose: the buffered scratch of the device pass is a
// cache, and a build with no pass has no cache to state.

#include <cstddef>

#include "backends/cuda/kernels/attention_row_dot.h"

namespace nanochat {
namespace kernels {

float* AttentionRowDotScratch(const AttentionParams&) { return nullptr; }

void LaunchAttentionRowDot(const AttentionParams&, const ComputeType*,
                           const ComputeType*, float*) {}

}  // namespace kernels
}  // namespace nanochat
