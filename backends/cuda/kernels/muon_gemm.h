#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_

// The batched product the Muon step issues, in the family's own file.
//
// **The seam owns the answer.** A Muon group is forty small matrices and the
// step issues three products over them, so every Muon call is batched. The
// body serves a batch now, so the decision moved to the seam and this entry
// states the call. A product whose layout the body refuses goes to the
// small-matrix product in `muon_small_gemm.cu`; no vendor library is named.
//
// The products are the shapes `muon_gemm_shape.h` states: bf16 operands with an
// fp32 accumulator, `alpha` of one and `beta` of zero, and a batch stride in
// elements.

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
