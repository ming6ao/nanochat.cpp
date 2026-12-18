// backends/cuda/kernels/fp8.cu -- the fp8 quantization kernel.
//
// Three parallel passes, with no host read of the amax. The first pass writes
// one partial maximum per block. The second reduces the partials to one device
// scalar and derives the dequantization value. The third reads that scalar and
// casts the tensor to fp8. Every pass is coalesced and no atomic touches the
// scalar.

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/device_utils.cuh"
#include "nanochat/fp8.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

constexpr int kFp8Block = 256;
constexpr int kFp8MaxBlocks = 2048;

__device__ unsigned int OrderedMagnitude(float value) {
  return __float_as_uint(fabsf(value)) | 0x80000000u;
}

// One coalesced pass over a strided slice of the tensor. Each block writes its
// own partial maximum; there is no contention on a shared scalar. The vector
// path moves one aligned sixteen-byte group per request.
__global__ void AmaxPartialKernel(const ComputeType* __restrict__ src,
                                  int count,
                                  unsigned int* __restrict__ partials) {
  unsigned int local = 0;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  const bool vector_ready =
      count % cuda_kernels::kVectorElems == 0 &&
      reinterpret_cast<std::uintptr_t>(src) % cuda_kernels::kVectorBytes == 0;
  if (vector_ready) {
    const auto* vectors =
        reinterpret_cast<const cuda_kernels::ComputeVector*>(src);
    const int vector_count = count / cuda_kernels::kVectorElems;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < vector_count; i += stride) {
      const cuda_kernels::ComputeVector v = vectors[i];
#pragma unroll
      for (int k = 0; k < cuda_kernels::kVectorElems; ++k) {
        const unsigned int bits =
            OrderedMagnitude(cuda_kernels::AsFloatDev(v.e[k]));
        local = bits > local ? bits : local;
      }
    }
  } else {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < count; i += stride) {
      const unsigned int bits =
          OrderedMagnitude(cuda_kernels::AsFloatDev(src[i]));
      local = bits > local ? bits : local;
    }
  }
  __shared__ unsigned int shared[kFp8Block];
  shared[threadIdx.x] = local;
  __syncthreads();
  for (int s = kFp8Block / 2; s > 0; s >>= 1) {
    if (static_cast<int>(threadIdx.x) < s) {
      shared[threadIdx.x] = shared[threadIdx.x + s] > shared[threadIdx.x]
                                ? shared[threadIdx.x + s]
                                : shared[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) partials[blockIdx.x] = shared[0];
}

// One block reduces the block partials, derives the dequantization value, and
// writes it. The reduction is a fixed tree over at most kFp8MaxBlocks entries.
__global__ void AmaxFinalizeKernel(const unsigned int* __restrict__ partials,
                                   int count, float amax_floor, float fp8_max,
                                   float* __restrict__ dequant) {
  unsigned int local = 0;
  for (int i = static_cast<int>(threadIdx.x); i < count;
       i += static_cast<int>(blockDim.x)) {
    local = partials[i] > local ? partials[i] : local;
  }
  __shared__ unsigned int shared[kFp8Block];
  shared[threadIdx.x] = local;
  __syncthreads();
  for (int s = kFp8Block / 2; s > 0; s >>= 1) {
    if (static_cast<int>(threadIdx.x) < s) {
      shared[threadIdx.x] = shared[threadIdx.x + s] > shared[threadIdx.x]
                                ? shared[threadIdx.x + s]
                                : shared[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float amax = __uint_as_float(shared[0] & 0x7FFFFFFFu);
    const float magnitude = amax > amax_floor ? amax : amax_floor;
    dequant[0] = magnitude / fp8_max;
  }
}

__global__ void CastKernel(const ComputeType* __restrict__ src,
                           std::uint8_t* __restrict__ dst, int count,
                           const float* __restrict__ dequant, int e4m3) {
  const float scale = dequant != nullptr ? 1.0f / dequant[0] : 1.0f;
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  const bool vector_ready =
      count % cuda_kernels::kVectorElems == 0 &&
      reinterpret_cast<std::uintptr_t>(src) % cuda_kernels::kVectorBytes == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % cuda_kernels::kVectorElems == 0;
  if (vector_ready) {
    const auto* vectors =
        reinterpret_cast<const cuda_kernels::ComputeVector*>(src);
    const int vector_count = count / cuda_kernels::kVectorElems;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < vector_count; i += stride) {
      const cuda_kernels::ComputeVector v = vectors[i];
      if constexpr (cuda_kernels::kVectorElems == 8) {
        std::uint64_t packed = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float scaled = cuda_kernels::AsFloatDev(v.e[k]) * scale;
          const __nv_fp8_storage_t bits =
              e4m3 ? __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3)
                   : __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E5M2);
          packed |= static_cast<std::uint64_t>(bits) << (8 * k);
        }
        reinterpret_cast<std::uint64_t*>(dst)[i] = packed;
      } else {
        std::uint32_t packed = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float scaled = cuda_kernels::AsFloatDev(v.e[k]) * scale;
          const __nv_fp8_storage_t bits =
              e4m3 ? __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3)
                   : __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E5M2);
          packed |= static_cast<std::uint32_t>(bits) << (8 * k);
        }
        reinterpret_cast<std::uint32_t*>(dst)[i] = packed;
      }
    }
  } else {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < count; i += stride) {
      const float scaled = cuda_kernels::AsFloatDev(src[i]) * scale;
      const __nv_fp8_storage_t bits =
          e4m3 ? __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3)
               : __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E5M2);
      dst[i] = static_cast<std::uint8_t>(bits);
    }
  }
}

// A 32-by-32 byte tile casts the source and writes it transposed, so the
// fp8 GEMM operand lands in the k-major layout without a second pass over the
// quantized bytes. Every source read and every destination write is coalesced.
constexpr int kFp8TransposeTile = 32;
__global__ void CastTransposeKernel(const ComputeType* __restrict__ src,
                                    std::uint8_t* __restrict__ dst, int rows,
                                    int cols, const float* __restrict__ dequant,
                                    int e4m3) {
  __shared__ std::uint8_t tile[kFp8TransposeTile][kFp8TransposeTile + 1];
  const int r0 = static_cast<int>(blockIdx.y) * kFp8TransposeTile;
  const int c0 = static_cast<int>(blockIdx.x) * kFp8TransposeTile;
  const int tx = static_cast<int>(threadIdx.x);  // 0..31
  const int ty = static_cast<int>(threadIdx.y);  // 0..7
  const float scale = dequant != nullptr ? 1.0f / dequant[0] : 1.0f;
  for (int lr = ty; lr < kFp8TransposeTile; lr += 8) {
    const int r = r0 + lr;
    if (r >= rows) continue;
    const int c = c0 + tx;
    if (c >= cols) continue;
    const float scaled =
        cuda_kernels::AsFloatDev(src[static_cast<long long>(r) * cols + c]) *
        scale;
    const __nv_fp8_storage_t bits =
        e4m3 ? __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3)
             : __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E5M2);
    tile[lr][tx] = static_cast<std::uint8_t>(bits);
  }
  __syncthreads();
  for (int lc = ty; lc < kFp8TransposeTile; lc += 8) {
    const int c = c0 + lc;
    if (c >= cols) continue;
    const int r = r0 + tx;
    if (r >= rows) continue;
    dst[static_cast<long long>(c) * rows + r] = tile[tx][lc];
  }
}

__global__ void SetOneKernel(float* value) { value[0] = 1.0f; }

}  // namespace

void QuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                 std::uint8_t* dst, float* dequant) {
  const int count = params.count;
  if (count <= 0 || src == nullptr || dst == nullptr) {
    if (dequant != nullptr) {
      cuda_backend::Launch(SetOneKernel, dim3(1), dim3(1), 0, dequant);
    }
    return;
  }
  const bool e4m3 = params.format == Fp8Format::kE4M3;
  const float fp8_max = e4m3 ? kFp8E4M3Max : kFp8E5M2Max;

  static unsigned int* partials = nullptr;
  if (partials == nullptr) {
    partials =
        static_cast<unsigned int*>(Alloc(sizeof(unsigned int) * kFp8MaxBlocks));
  }
  if (dequant != nullptr && partials != nullptr) {
    const int blocks = (count + kFp8Block - 1) / kFp8Block;
    const int amax_grid = blocks < kFp8MaxBlocks ? blocks : kFp8MaxBlocks;
    cuda_backend::Launch(AmaxPartialKernel, dim3(amax_grid), dim3(kFp8Block), 0,
                         src, count, partials);
    cuda_backend::Launch(AmaxFinalizeKernel, dim3(1), dim3(kFp8Block), 0,
                         partials, amax_grid, params.amax_floor, fp8_max,
                         dequant);
  }

  const bool transposed = params.layout == Fp8Layout::kTransposed &&
                          params.rows > 0 && params.cols > 0 &&
                          static_cast<long long>(params.rows) * params.cols ==
                              static_cast<long long>(count);
  if (transposed) {
    const int blocks_x =
        (params.cols + kFp8TransposeTile - 1) / kFp8TransposeTile;
    const int blocks_y =
        (params.rows + kFp8TransposeTile - 1) / kFp8TransposeTile;
    cuda_backend::Launch(CastTransposeKernel, dim3(blocks_x, blocks_y),
                         dim3(kFp8TransposeTile, 8), 0, src, dst, params.rows,
                         params.cols, dequant, e4m3 ? 1 : 0);
    return;
  }
  const int blocks = (count + kFp8Block - 1) / kFp8Block;
  const int grid = blocks < kFp8MaxBlocks ? blocks : kFp8MaxBlocks;
  cuda_backend::Launch(CastKernel, dim3(grid), dim3(kFp8Block), 0, src, dst,
                       count, dequant, e4m3 ? 1 : 0);
}

}  // namespace kernels
}  // namespace nanochat
