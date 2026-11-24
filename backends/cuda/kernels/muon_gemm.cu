// The batched product of the Muon step (docs/kernels.md Part 3 section 4).
//
// The step's three products are batched over a group of matrices: `A = X^T X`,
// `X X^T`, `A * A`, and `prod = X B` or `B X`. A group is forty small matrices,
// so the products are one library call each and not a tile: forty matrices of
// 1280 square is 168 GFLOP, which a batched call serves at the rate the library
// reaches, and a tile of 128 by 256 would leave the card idle on the five by
// twelve group.
//
// **The column-major swap** is the trick the seam states and this file keeps: a
// cuBLAS call computes column-major, so the row-major operands are handed over
// swapped and the product comes out transposed, which is the layout the caller
// wants. A row-major `[r, c]` operand is a column-major `[c, r]` matrix with
// leading dimension `c`.
//
// The handle is one per process and the stream is the backend's, so a launch
// here is ordered with the kernels around it.

#include "backends/cuda/kernels/muon_gemm.h"

#include <cstdio>
#include <cstdlib>

#include <cublas_v2.h>

#include "backends/cuda/device.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

//: The operand type of the build's compute type.
constexpr cudaDataType_t kDataType = kComputeIsBf16 ? CUDA_R_16BF : CUDA_R_32F;

//: The result type of the products: the compute type, because the Muon step
//: keeps its running matrix in the build's own type.
constexpr cudaDataType_t kResultType = kDataType;

void CheckCublas(cublasStatus_t status, const char* what) {
  if (status == CUBLAS_STATUS_SUCCESS) return;
  std::fprintf(stderr, "fatal: %s failed with status %d\n", what,
               static_cast<int>(status));
  std::exit(1);
}

//: The handle this file's calls share, created on the backend's stream.
cublasHandle_t Handle() {
  static cublasHandle_t handle = [] {
    cublasHandle_t created = nullptr;
    CheckCublas(cublasCreate(&created), "cublasCreate");
    CheckCublas(cublasSetStream(created, cuda_backend::Stream()),
                "cublasSetStream");
    return created;
  }();
  return handle;
}

}  // namespace

void MuonBatchedGemm(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if (params.m <= 0 || params.n <= 0 || params.k <= 0) return;
  if (params.batch_count <= 0) return;

  const bool ta = params.transpose_a;
  const bool tb = params.transpose_b;
  const int lda = params.lda > 0 ? params.lda : (ta ? params.m : params.k);
  const int ldb = params.ldb > 0 ? params.ldb : (tb ? params.k : params.n);
  const int ldc = params.ldc > 0 ? params.ldc : params.n;
  const std::int64_t stride_a =
      params.stride_a != 0
          ? params.stride_a
          : static_cast<std::int64_t>(ta ? params.k : params.m) * lda;
  const std::int64_t stride_b =
      params.stride_b != 0
          ? params.stride_b
          : static_cast<std::int64_t>(tb ? params.n : params.k) * ldb;
  const std::int64_t stride_c = params.stride_c != 0
                                    ? params.stride_c
                                    : static_cast<std::int64_t>(params.m) * ldc;

  // The swap stated above: the stored B is the column-major A, and the stored A
  // is the column-major B.
  const cublasOperation_t transa = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t transb = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
  const void* blas_a = reinterpret_cast<const void*>(b);
  const void* blas_b = reinterpret_cast<const void*>(a);
  const float alpha = params.alpha;
  const float beta = params.beta;

  CheckCublas(
      cublasGemmStridedBatchedEx(
          Handle(), transa, transb, params.n, params.m, params.k, &alpha,
          blas_a, kDataType, ldb, stride_b, blas_b, kDataType, lda, stride_a,
          &beta, static_cast<void*>(c), kResultType, ldc, stride_c,
          params.batch_count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
      "cublasGemmStridedBatchedEx (MuonBatchedGemm)");
}

}  // namespace kernels
}  // namespace nanochat
