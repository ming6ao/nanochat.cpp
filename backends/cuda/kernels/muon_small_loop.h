#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_LOOP_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_LOOP_H_

// The Polar Express loop of a small Muon group, one block per matrix.
//
// A small group fits one block's shared memory. The five Polar Express
// iterations then run in one launch, with a block barrier between products,
// instead of three batched products and two elementwise passes per iteration.
// The kernel keeps the arithmetic of `MuonSmallProduct` and the scalar
// elementwise passes: a double sum over the contraction, the cast to float,
// the `cb` and `cc` combination in float, and the store through `ComputeType`.

#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

// True when one matrix of the group fits the fixed shared window.
bool MuonSmallLoopSelected(int rows, int cols);

// Runs the `ns_steps` Polar Express iterations over the stacked matrices.
// `x` is `[num_params, rows, cols]` in the workspace. The caller runs the
// momentum, equilibration, and divisor scaling before this call.
void MuonSmallLoopUpdate(const MuonParams& params, ComputeType* x);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_LOOP_H_
