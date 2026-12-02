// The batched product of the Muon step.
//
// The step's three products are batched over a group of matrices: `A = X^T X`,
// `X X^T`, `A * A`, and `prod = X B` or `B X`. A group is forty small matrices,
// so the products are one batched call each and not a tile: forty matrices of
// 1280 square is 168 GFLOP, which a batched call serves at the rate the
// library reaches, and a tile of 128 by 256 would leave the GPU idle on the
// five by twelve group.
//
// **The seam owns the answer, and this file states only the call.** The
// products go to `kernels::Gemm`, which serves the hand warpgroup body when the
// body takes the call and the vendor library otherwise. The vendor is therefore
// the fallback and not a second path, and a shape leaves the vendor one rule at
// a time: the shipped mode keeps a batch on the library, and the
// `wgmma-batched` arm is what measures the body on those rows.
//
// **Why the seam and not a library call here.** The family used to call the
// library itself, because the seam's body refused a batch and the seam stops a
// call it cannot serve. The body serves a batch now, so the decision belongs in
// one place and not in two.
//
// The fallback keeps the plain strided call. `backends/cuda/gemm.cu` skips its
// tuned plan for these shapes, so the library call is the same one this file
// issued before the move: bf16 or fp32 operands at the build's compute type,
// an fp32 accumulator, and the caller's own plane strides.

#include "backends/cuda/kernels/muon_gemm.h"

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if (params.m <= 0 || params.n <= 0 || params.k <= 0) return;
  if (params.batch_count <= 0) return;
  Gemm(GemmMode::kForward, params, a, b, c);
}

}  // namespace kernels
}  // namespace nanochat
