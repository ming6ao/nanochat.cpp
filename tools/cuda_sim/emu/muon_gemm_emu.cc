// The Muon step's batched product, for the emulated build.
//
// `backends/cuda/kernels/muon_gemm.cu` asks the judge, runs the hand body for a
// call it can state, and sends a layout it refuses to the small-matrix product.
// The emulated build cannot compile the device seam's `Gemm` body, so this file
// answers the same symbol and routes it the same way: a layout refusal goes to
// `MuonSmallProduct` (the emulated device source beside this file), and a call
// the judge accepts goes to the emulated seam's `Gemm`, which is the reference
// loops in the fp32 build and the emulated body in the bf16 build.
//
// The one difference is the device answer the judge receives. A device source
// asks `GemmWgmmaAvailable`; the emulated build has no device floor to ask, so
// it states the device is available, which is the answer the emulator stands
// for. The arithmetic the two paths compute is the same: both accumulate in
// double over the same operands, and the small product keeps the reference's
// element order.

#include "backends/cuda/kernels/muon_gemm.h"

#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/kernels/muon_small_gemm.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if (params.m <= 0 || params.n <= 0 || params.k <= 0) return;
  if (params.batch_count <= 0) return;
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
  if (!IsCallableGemm(gemm)) return;
  const WgmmaRefusal refusal = JudgeWgmma(gemm, a, b, c, /*device_ok=*/true);
  if (refusal == WgmmaRefusal::kTile || refusal == WgmmaRefusal::kStride ||
      refusal == WgmmaRefusal::kPointer) {
    MuonSmallProduct(gemm, a, b, c);
    return;
  }
  Gemm(GemmMode::kForward, params, a, b, c);
}

}  // namespace kernels
}  // namespace nanochat
