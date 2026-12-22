// The small-matrix batched product of the Muon step.
//
// The warpgroup body states no atom below sixteen contraction elements and no
// leading dimension or plane stride off a sixteen-byte boundary. One Muon group
// is below that floor: the value gate is `[kv_heads, kVeGateChannels]` and the
// channel count is 12, so its products state `k` of 12 or 5 and pitches that
// fail the body's layout conditions (`docs/kernels.md`, the small-matrix
// product).
//
// This family walks the output with plain loops and one thread per element, so
// it serves every shape the body refuses for a layout, at either build
// precision. It keeps the reference's arithmetic: a `double` sum over the
// contraction in increasing index order, the partial cast to `float`, then
// `alpha * partial + beta * old` in `float` and the cast to the compute type
// (`GemmImpl` and `GemmStore` in `backends/cpu/kernels.cc`).

#include "backends/cuda/kernels/muon_small_gemm.h"

#include <cstdint>

#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/device_utils.cuh"

namespace nanochat {
namespace kernels {
namespace {

using cuda_kernels::AsFloatDev;
using cuda_kernels::ToComputeDev;

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

// The output of one element, with the same expression as the CPU reference. A
// zero `beta` never reads the previous value, which matches the seam's
// contract.
__device__ __forceinline__ ComputeType StoreGemm(ComputeType* dst,
                                                 float partial, float alpha,
                                                 float beta) {
  if (beta != 0.0f) {
    return ToComputeDev(alpha * partial + beta * AsFloatDev(*dst));
  }
  return ToComputeDev(alpha * partial);
}

__global__ void MuonSmallProductKernel(ResolvedGemm gemm, const ComputeType* a,
                                       const ComputeType* b, ComputeType* c) {
  const long long per_plane = static_cast<long long>(gemm.m) * gemm.n;
  const long long total = per_plane * gemm.batch_count;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long index =
           static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += stride) {
    const long long plane = index / per_plane;
    const long long local = index - plane * per_plane;
    const int i = static_cast<int>(local / gemm.n);
    const int j = static_cast<int>(local - static_cast<long long>(i) * gemm.n);
    const ComputeType* a_plane = a + plane * gemm.stride_a;
    const ComputeType* b_plane = b + plane * gemm.stride_b;
    double sum = 0.0;
    for (int t = 0; t < gemm.k; ++t) {
      const ComputeType av =
          gemm.transpose_a ? a_plane[static_cast<long long>(t) * gemm.lda + i]
                           : a_plane[static_cast<long long>(i) * gemm.lda + t];
      const ComputeType bv =
          gemm.transpose_b ? b_plane[static_cast<long long>(j) * gemm.ldb + t]
                           : b_plane[static_cast<long long>(t) * gemm.ldb + j];
      sum += static_cast<double>(AsFloatDev(av)) *
             static_cast<double>(AsFloatDev(bv));
    }
    ComputeType* dst =
        c + plane * gemm.stride_c + static_cast<long long>(i) * gemm.ldc + j;
    *dst = StoreGemm(dst, static_cast<float>(sum), gemm.alpha, gemm.beta);
  }
}

}  // namespace

void MuonSmallProduct(const ResolvedGemm& gemm, const ComputeType* a,
                      const ComputeType* b, ComputeType* c) {
  if (gemm.m <= 0 || gemm.n <= 0 || gemm.k <= 0 || gemm.batch_count <= 0) {
    return;
  }
  const long long total =
      static_cast<long long>(gemm.m) * gemm.n * gemm.batch_count;
  const long long blocks = (total + kThreads - 1) / kThreads;
  const int grid = static_cast<int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
  cuda_backend::Launch(MuonSmallProductKernel, dim3(grid), dim3(kThreads), 0,
                       gemm, a, b, c);
}

}  // namespace kernels
}  // namespace nanochat
