// The batched product of the Muon step.
//
// The step's three products are batched over a group of matrices: `A = X^T X`,
// `X X^T`, `A * A`, and `prod = X B` or `B X`. A group is forty small matrices,
// so the products are one batched call each and not a tile: forty matrices of
// 1280 square is 168 GFLOP, which a batched call serves at the rate the
// library reaches, and a tile of 128 by 256 would leave the GPU idle on the
// five by twelve group.
//
// **Two servers, and the seam owns the first.** A product the hand warpgroup
// body can state goes to `kernels::Gemm`, which is the seam and the body. A
// product whose *layout* the body refuses, and whose arithmetic is plain, goes
// to the vendor library from here. No third path exists, and the body keeps
// every call it can take.
//
// **Why the library is back, and why it is temporary.** The body's rules are
// the staging layout of the `wgmma` instruction and not the arithmetic: it
// consumes whole sixteen-element contraction atoms and stages C through a copy
// engine that states sixteen-byte cells. The value gate is a `[kv_heads,
// kVeGateChannels] = [5, 12]` matrix, so its group states `k = 12`, `lda = 12`,
// `ldc = 5`, and a plane stride of sixty elements: three of the body's six
// conditions fail, and the gate is a Muon parameter by the reference's grouping
// (`docs/python.md`, the category table). Before `a8c6311` the library served
// these products; that commit made the body the only path and deleted the
// vendor call, so the value gate's group stopped the process at its first step.
//
// The library is the stopgap and not the design. It costs a dispatch per
// product on shapes that are far below any tensor-core rate, and it keeps a
// second server alive in the one family the tree had closed. The two ways out
// are stated in `docs/kernels.md`, the section on the batched product, and each
// one deletes this file's need for the library: stage the operand into the
// atom's layout, or write a small-matrix product for a degenerate group. A pad
// must stay inside the product calls, because NorMuon reduces over the row and
// column counts and a padded group would change its scale.
//
// **What the library is asked for.** The seam states row-major operands: `A` is
// `m` by `k` when `transpose_a` is false, `C` is `m` by `n` with the row pitch
// `ldc`, and a plane stride counts elements. The library is column-major, so
// the call is the transposed product with the two operands swapped:
//
//   C_row^T = op(B)^T * op(A)^T
//
// and that is `m_cb = n`, `n_cb = m`, `k_cb = k`, operand `b` with `ldb` and
// the transpose flag of `b`, operand `a` with `lda` and the transpose flag of
// `a`, and the two plane strides swapped with them. A batch is the library's
// own third extent.
//
// No row count is refused: the library takes any extent.

#include "backends/cuda/kernels/muon_gemm.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include <cublas_v2.h>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/gemm_wgmma_launch.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

// The library handle of this process, created on the first call that needs it.
// One handle for the whole tree: the products of every group of every step use
// it, and creating one costs more than the small shapes it serves.
cublasHandle_t Library() {
  static cublasHandle_t handle = [] {
    cublasHandle_t made = nullptr;
    if (cublasCreate(&made) != CUBLAS_STATUS_SUCCESS || made == nullptr) {
      std::fputs(
          "fatal: the batched Muon product could not create its library "
          "handle.\n",
          stderr);
      std::exit(1);
    }
    return made;
  }();
  return handle;
}

// Binds the handle to the stream of the lane the caller is filling. The handle
// is created without a stream and bound here on every call, because two lanes
// issue products at the same time: a handle bound once to one of them would
// order the other lane's product behind it, which is the overlap this stage
// exists for. The setter is a field write in the library and costs far less
// than the product it precedes.
void BindLaneStream() {
  if (cublasSetStream(Library(), cuda_backend::Stream()) !=
      CUBLAS_STATUS_SUCCESS) {
    std::fputs(
        "fatal: the batched Muon product could not join the lane's stream.\n",
        stderr);
    std::exit(1);
  }
}

// The store type of one operand, which the build's compute type states.
constexpr cudaDataType OperandType() {
  if constexpr (std::is_same_v<ComputeType, float>) {
    return CUDA_R_32F;
  } else {
    return CUDA_R_16BF;
  }
}

// True when a refusal is about the call's layout alone. A refusal of the
// operand form or of the device keeps its stop: the library is a stand-in for a
// layout, not a claim about a form the build does not instantiate.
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

// The line a stand-in is allowed: one per distinct product, and never one per
// call. A step issues fifteen of these products for one group, so a line a call
// would print fifteen lines a step and three thousand in a run of two hundred,
// and it would print them from the timed path. The table holds the shapes that
// have been reported, so the first call of each shape reports it once and every
// later call of the same shape is silent. It is bounded, so a tree that grew
// many refused shapes cannot flood a log either.
//
// The cost is one lock and a scan of at most eight keys per refused call, which
// is tens of nanoseconds against a product this size, and it is paid only by a
// call that already takes the slow path.
void LogStandIn(const ResolvedGemm& gemm, WgmmaRefusal refusal) {
  struct Key {
    int m;
    int n;
    int k;
    int batch;
  };
  constexpr std::size_t kKeys = 8;
  static std::mutex mutex;
  static Key keys[kKeys] = {};
  static std::size_t reported = 0;
  const Key key{gemm.m, gemm.n, gemm.k, gemm.batch_count};
  const std::lock_guard<std::mutex> lock(mutex);
  for (std::size_t i = 0; i < reported; ++i) {
    if (keys[i].m == key.m && keys[i].n == key.n && keys[i].k == key.k &&
        keys[i].batch == key.batch) {
      return;
    }
  }
  if (reported == kKeys) return;
  keys[reported++] = key;
  std::fprintf(stderr,
               "muon product: the body refused m=%d n=%d k=%d batch=%d (%s); "
               "the vendor library serves it (docs/kernels.md, the library "
               "stand-in, states why this is temporary)\n",
               gemm.m, gemm.n, gemm.k, gemm.batch_count,
               WgmmaRefusalName(refusal));
}

// One batched product from the library, on the default stream.
void LibraryProduct(const ResolvedGemm& gemm, const ComputeType* a,
                    const ComputeType* b, ComputeType* c) {
  BindLaneStream();
  const cublasOperation_t trans_a =
      gemm.transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t trans_b =
      gemm.transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasStatus_t status = cublasGemmStridedBatchedEx(
      Library(), trans_a, trans_b, gemm.n, gemm.m, gemm.k, &gemm.alpha, b,
      OperandType(), gemm.ldb, gemm.stride_b, a, OperandType(), gemm.lda,
      gemm.stride_a, &gemm.beta, c, OperandType(), gemm.ldc, gemm.stride_c,
      gemm.batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr,
                 "fatal: the batched Muon product failed in the library "
                 "(m=%d n=%d k=%d batch=%d, status %d).\n",
                 gemm.m, gemm.n, gemm.k, gemm.batch_count,
                 static_cast<int>(status));
    std::exit(1);
  }
}

}  // namespace

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if (params.m <= 0 || params.n <= 0 || params.k <= 0) return;
  if (params.batch_count <= 0) return;
  if constexpr (!kComputeIsBf16) {
    // The body is a bf16 tile and this build has none, so the seam states that
    // and stops. The stand-in is not a way around a precision the tree does not
    // compute on a device.
    Gemm(GemmMode::kForward, params, a, b, c);
    return;
  } else {
    const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
    if (!IsCallableGemm(gemm)) return;
    const WgmmaRefusal refusal =
        JudgeWgmma(gemm, a, b, c, GemmWgmmaAvailable());
    if (LayoutRefused(refusal)) {
      LogStandIn(gemm, refusal);
      LibraryProduct(gemm, a, b, c);
      return;
    }
    Gemm(GemmMode::kForward, params, a, b, c);
  }
}

}  // namespace kernels
}  // namespace nanochat
