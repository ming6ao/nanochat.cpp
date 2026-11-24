#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_

// The batched product the Muon step issues, in the family's own file
// (docs/kernels.md Part 3 section 4, and section The Muon step of
// docs/model.md).
//
// **Why it is here and not in the seam.** A Muon group is forty small matrices
// and the step issues three products over them, so every Muon call is batched.
// The GEMM seam's body computes one problem and refuses a batch, and the seam's
// design is that a call it cannot serve stops on the host. Those two facts
// cannot both hold while the Muon step reaches the seam, so the step reaches
// this entry instead.
//
// The products are the shapes `muon_gemm_shape.h` states, and they are the ones
// the seam served before this file existed: bf16 operands with an fp32
// accumulator, `alpha` of one and `beta` of zero, and a batch stride in
// elements. Nothing about the arithmetic changed with the move, so the Muon
// step's rate and its numerics are the ones it had.

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// `c = alpha * op(a) * op(b) + beta * c`, over `params.batch_count` matrices,
// with `op` the transpose flags of `params` and the batch strides its own.
// The operands and the result are the build's compute type.
void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_
