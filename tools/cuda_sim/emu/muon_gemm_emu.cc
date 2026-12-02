// The Muon step's batched product, for the emulated build.
//
// `backends/cuda/kernels/muon_gemm.cu` forwards the call to the seam's `Gemm`
// and holds no device code: the hand body serves the products, and the library
// is the seam's fallback. The emulated build cannot link the device file's
// translation unit, so this file answers the same symbol, and it answers it the
// same way: the seam's `Gemm`, which is the reference loops in this build.
//
// The seam's `Gemm` already runs the same product. It takes the batch count,
// the two transpose flags, the leading dimensions, and the batch strides, and
// it accumulates in fp32 whatever the compute type is, which is the arithmetic
// `muon_gemm.cu` states. So this forward is the whole mapping, and the two
// paths now name one route and not two.
//
// The column-major swap of the device file does not appear here: it exists
// because cuBLAS is column-major. The reference reads row-major operands, which
// is the layout the caller holds.

#include "backends/cuda/kernels/muon_gemm.h"

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  Gemm(GemmMode::kForward, params, a, b, c);
}

}  // namespace kernels
}  // namespace nanochat
