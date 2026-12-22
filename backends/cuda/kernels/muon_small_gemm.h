#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_GEMM_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_GEMM_H_

// The small-matrix batched product of the Muon step.
//
// The warpgroup body states its layout conditions in `JudgeWgmma`
// (`backends/cuda/gemm/gemm_shape.h`): whole sixteen-element contraction atoms,
// and sixteen-byte leading dimensions and plane strides. One Muon group is
// degenerate: the value gate is `[kv_heads, 12]`, so its three products have a
// `k` of 12 or 5 and leading dimensions that fail those conditions.
//
// This entry serves such a call with plain loops and a `double` accumulator, so
// no padding, no atom, and no vendor library is involved. `muon_gemm.cu` calls
// it only after `JudgeWgmma` refuses the call for a layout (`tile`, `stride`,
// or `pointer`); a refusal of the form or of the device still stops.

#include "backends/cuda/gemm/gemm_shape.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// `c = alpha * op(a) * op(b) + beta * c`, over `gemm.batch_count` matrices,
// with the resolved leading dimensions, plane strides, transpose flags, and
// scalars. The operands and the result are the build's compute type.
void MuonSmallProduct(const ResolvedGemm& gemm, const ComputeType* a,
                      const ComputeType* b, ComputeType* c);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_SMALL_GEMM_H_
