#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_

// The per-row dot product of the attention backward, `sum over the head width
// of dO * O`, from the forward output the seam carries. Part 8 section 10.5
// states what the warpgroup backward reads it for.
//
// One pass states the value, so a query gradient needs one pass over its key
// tiles and not two. The two kernels of `attention_hopper_bwd.cu` read it in
// every case, because that geometry has no second pass to fall back on. The
// batched backward of `attention.cu` states the same value inside its own pass,
// where the score matrix is already in memory.
//
// The device source is `attention_row_dot.cu`, which only a bf16 or fp8 build
// compiles. A build that compiles neither it nor the tile links
// `attention_row_dot_absent.cc`, which answers the two calls the shape answer
// guards.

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
