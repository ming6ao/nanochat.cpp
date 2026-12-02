// The Muon step's batched product, for the emulated build.
//
// `backends/cuda/kernels/muon_gemm.cu` asks the judge, runs the hand body for a
// call it can state, and sends a layout it refuses to the vendor library. The
// emulated build cannot link that translation unit, so this file answers the
// same symbol, and it answers it the way the reference does: the seam's `Gemm`,
// which is the reference loops in this build, computes every shape.
//
// One difference follows from that and it is not a value. The device file sends
// a refused layout to the library; here the reference loops compute it. Both
// accumulate in fp32 over the same operands, so the emulated build proves the
// arithmetic of a degenerate group against the reference and proves nothing
// about the library call.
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
