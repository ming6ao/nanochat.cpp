#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_

// The scratch the Hopper attention backward uses for its per-row dot product
// and prepared statistics. The forward output and its gradient are joined in
// the query-gradient kernel, so the scratch is the only state this header
// exposes to the caller.

#include <cstddef>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// One cached allocation per device thread, sized for the row-dot plane and the
// prepared statistics triples, indexed by `AttentionStatsSlot`.
float* AttentionRowDotScratch(const AttentionParams& params);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_ROW_DOT_H_
