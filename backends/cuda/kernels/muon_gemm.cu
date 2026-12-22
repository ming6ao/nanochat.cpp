// The batched product of the Muon step.
//
// The step's three products are batched over a group of matrices: `A = X^T X`,
// `X X^T`, `A * A`, and `prod = X B` or `B X`. A group is forty small matrices,
// so the products are one batched call each and not a tile: forty matrices of
// 1280 square is 168 GFLOP, which a batched call serves at the rate the body
// reaches, and a tile of 128 by 256 would leave the GPU idle on the five by
// twelve group.
//
// **Two servers, and the seam owns the first.** A product the hand warpgroup
// body can state goes to `kernels::Gemm`, which is the seam and the body. A
// product whose layout the body refuses goes to `MuonSmallProduct`
// (`muon_small_gemm.cu`), which serves a degenerate group with plain loops.
// No vendor library is named here. The body keeps every call it can take.
//
// **Why the small product exists.** The body's rules are the staging layout of
// the `wgmma` instruction and not the arithmetic: it consumes whole
// sixteen-element contraction atoms and stages C through a copy engine that
// states sixteen-byte cells. The value gate is a `[kv_heads, kVeGateChannels] =
// [5, 12]` matrix, so its group states `k = 12`, `lda = 12`, `ldc = 5`, and a
// plane stride of sixty elements: three of the body's six conditions fail, and
// the gate is a Muon parameter by the reference's grouping (`docs/python.md`,
// the category table). A refusal of the form or of the device keeps its stop,
// because the small product is a stand-in for a layout and not a claim about a
// form the build does not instantiate.

#include "backends/cuda/kernels/muon_gemm.h"

#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/gemm_wgmma_launch.h"
#include "backends/cuda/kernels/muon_small_gemm.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

// True when a refusal is about the call's layout alone. A refusal of the
// operand form or of the device keeps its stop: the small product is a
// stand-in for a layout, not a claim about a form the build does not
// instantiate.
bool LayoutRefused(WgmmaRefusal refusal) {
  switch (refusal) {
    case WgmmaRefusal::kTile:
    case WgmmaRefusal::kStride:
    case WgmmaRefusal::kPointer:
      return true;
    case WgmmaRefusal::kNone:
    case WgmmaRefusal::kForm:
    case WgmmaRefusal::kDevice:
      return false;
  }
  return false;
}

}  // namespace

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if (params.m <= 0 || params.n <= 0 || params.k <= 0) return;
  if (params.batch_count <= 0) return;
  if constexpr (!kComputeIsBf16) {
    // The body is a bf16 tile and this build has none, so the seam states that
    // and stops. The small product is not a way around a precision the tree
    // does not compute on a device.
    Gemm(GemmMode::kForward, params, a, b, c);
    return;
  } else {
    const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
    if (!IsCallableGemm(gemm)) return;
    const WgmmaRefusal refusal =
        JudgeWgmma(gemm, a, b, c, GemmWgmmaAvailable());
    if (LayoutRefused(refusal)) {
      MuonSmallProduct(gemm, a, b, c);
      return;
    }
    Gemm(GemmMode::kForward, params, a, b, c);
  }
}

}  // namespace kernels
}  // namespace nanochat
