#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_

// The per-row dot product of the attention backward, `sum over the head width
// of dO * O`, from the forward output the seam carries. `docs/attention.md`
// Part 7 section 4.1 states the identity, and Part 8 sections 9.6 and 10.5
// state what the two backward geometries read it for.
//
// One pass states the value, so a query gradient needs one pass over its key
// tiles and not two. The family of Part 7 reads it when
// `NANOCHAT_ATTENTION_BWD=rowdot`, and the warpgroup backward of section 10
// reads it in every case, because that geometry has no second pass to fall back
// on.
//
// The device source is `attention_row_dot.cu`, which only a bf16 or fp8 build
// compiles. No other build references these two symbols, because every caller
// lives in a source that build selects as well.

#include <cstddef>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// The scratch the pass writes: `batch * num_heads * seq` floats, one cached
// allocation per device thread, indexed by `AttentionStatsSlot`.
float* AttentionRowDotScratch(const AttentionParams& params);

// Runs the pass. `out` and `dout` are the saved forward output and its
// gradient, both `[batch, seq, heads, dim]`, and `row_dot` is the buffer the
// scratch accessor returned.
void LaunchAttentionRowDot(const AttentionParams& params,
                           const ComputeType* out, const ComputeType* dout,
                           float* row_dot);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_
