#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_H_

// The batched product the Muon step issues, in the family's own file.
//
// **The seam owns the answer.** A Muon group is forty small matrices and the
// step issues three products over them, so every Muon call is batched. The
// body refused a batch while this file was written, and the seam stops a call
// it cannot serve, so the family called the library itself. The body serves a
// batch now, so the decision moved to the seam and this entry states the call.
// The library is the seam's fallback and not a second path, and a shape leaves
// it one measurement at a time.
//
// The products are the shapes `muon_gemm_shape.h` states: bf16 operands with an
// fp32 accumulator, `alpha` of one and `beta` of zero, and a batch stride in
// elements. Nothing about the arithmetic changed with the move, and the seam
// keeps the plain strided library call for these shapes, so the fallback is the
// call this file issued itself.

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
