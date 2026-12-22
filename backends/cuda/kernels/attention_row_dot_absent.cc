// The stand-in for the Hopper backward's row-dot scratch in a build with no
// bf16 or fp8 device source. The shape answer guards every call.

#include <cstddef>

#include "backends/cuda/kernels/attention_row_dot.h"

namespace nanochat {
namespace kernels {

float* AttentionRowDotScratch(const AttentionParams&) { return nullptr; }

}  // namespace kernels
}  // namespace nanochat
