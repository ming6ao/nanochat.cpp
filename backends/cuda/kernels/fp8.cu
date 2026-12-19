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
//: The amax pass runs with at least twenty vectors a thread at a production
//: shape, so the block reduction is amortized. The cast pass keeps the wider
//: cap because it has no shared reduction.
constexpr int kFp8AmaxBlocks = 1024;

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
  // One warp shuffle reduction, one shared handoff, and one lane's reduction
  // over the eight warp maxima. The previous tree took nine block barriers per
  // block, which cost more than the small read when the grid covered the
  // tensor with shallow blocks.
  static_assert((kFp8Block & (kFp8Block - 1)) == 0,
                "the amax block is a power of two");
  constexpr int kWarps = kFp8Block / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int sent =
        __shfl_xor_sync(0xffffffffu, static_cast<int>(local), offset);
    const unsigned int other = static_cast<unsigned int>(sent);
    local = other > local ? other : local;
  }
  __shared__ unsigned int warp_max[kWarps];
  if ((threadIdx.x & 31) == 0) {
    warp_max[threadIdx.x >> 5] = local;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned int value = warp_max[0];
#pragma unroll
    for (int warp = 1; warp < kWarps; ++warp) {
      value = warp_max[warp] > value ? warp_max[warp] : value;
    }
    partials[blockIdx.x] = value;
  }
}

// One block reduces the block partials, derives the dequantization value, and
// writes it. The reduction scans at most kFp8AmaxBlocks entries.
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

// One cast pass writes both the row-major operand and its transposed k-major
// twin. This fallback handles any shape and alignment with scalar accesses.
constexpr int kFp8BothFallbackTile = 32;
__global__ void CastBothFallbackKernel(
    const ComputeType* __restrict__ src, std::uint8_t* __restrict__ dst_row,
    std::uint8_t* __restrict__ dst_transposed, int rows, int cols,
    const float* __restrict__ dequant, int e4m3) {
  __shared__ std::uint8_t tile[kFp8BothFallbackTile][kFp8BothFallbackTile + 1];
  const int r0 = static_cast<int>(blockIdx.y) * kFp8BothFallbackTile;
  const int c0 = static_cast<int>(blockIdx.x) * kFp8BothFallbackTile;
  const int tx = static_cast<int>(threadIdx.x);  // 0..31
  const int ty = static_cast<int>(threadIdx.y);  // 0..7
  const float scale = dequant != nullptr ? 1.0f / dequant[0] : 1.0f;
  for (int lr = ty; lr < kFp8BothFallbackTile; lr += 8) {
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
    const std::uint8_t byte = static_cast<std::uint8_t>(bits);
    dst_row[static_cast<long long>(r) * cols + c] = byte;
    tile[lr][tx] = byte;
  }
  __syncthreads();
  for (int lc = ty; lc < kFp8BothFallbackTile; lc += 8) {
    const int c = c0 + lc;
    if (c >= cols) continue;
    const int r = r0 + tx;
    if (r >= rows) continue;
    dst_transposed[static_cast<long long>(c) * rows + r] = tile[tx][lc];
  }
}

// The vectorized dual-layout cast. A block owns a 64 by 64 byte tile and 256
// threads. Each thread reads two aligned sixteen-byte source vectors, converts
// the sixteen values once, writes a sixteen-byte row-major vector, and stages
// the same bytes in the shared tile. The transposed phase reads the tile by
// columns and writes sixteen-byte vectors into the transposed destination.
// The shared row stride is padded to 68 bytes so the column reads spread over
// the banks.
constexpr int kFp8BothTile = 64;
constexpr int kFp8BothStride = 68;
struct alignas(16) Fp8Byte16 {
  std::uint32_t word[4];
};

__global__ void CastBothKernel(const ComputeType* __restrict__ src,
                               std::uint8_t* __restrict__ dst_row,
                               std::uint8_t* __restrict__ dst_transposed,
                               int rows, int cols,
                               const float* __restrict__ dequant, int e4m3) {
  if constexpr (cuda_kernels::kVectorElems == 8) {
    __shared__ std::uint8_t tile[kFp8BothTile][kFp8BothStride];
    const int t = static_cast<int>(threadIdx.x);  // 0..255
    const int r0 = static_cast<int>(blockIdx.y) * kFp8BothTile;
    const int c0 = static_cast<int>(blockIdx.x) * kFp8BothTile;
    const float scale = dequant != nullptr ? 1.0f / dequant[0] : 1.0f;

    // Load and convert: each thread owns sixteen contiguous source columns of
    // one row.
    const int row_local = t / 4;  // 0..63
    const int group = t % 4;      // 0..3
    const int col_local = group * 16;
    const long long row = static_cast<long long>(r0 + row_local);
    const cuda_kernels::ComputeVector* vectors =
        reinterpret_cast<const cuda_kernels::ComputeVector*>(src + row * cols +
                                                             (c0 + col_local));
    const cuda_kernels::ComputeVector v0 = vectors[0];
    const cuda_kernels::ComputeVector v1 = vectors[1];
    std::uint32_t words[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const ComputeType raw = i < 8 ? v0.e[i] : v1.e[i - 8];
      const float scaled = cuda_kernels::AsFloatDev(raw) * scale;
      const __nv_fp8_storage_t bits =
          e4m3 ? __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3)
               : __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E5M2);
      words[i / 4] |= static_cast<std::uint32_t>(bits) << (8 * (i % 4));
    }
    Fp8Byte16 out;
    out.word[0] = words[0];
    out.word[1] = words[1];
    out.word[2] = words[2];
    out.word[3] = words[3];
    *reinterpret_cast<Fp8Byte16*>(dst_row + row * cols + (c0 + col_local)) =
        out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<std::uint32_t*>(&tile[row_local][col_local + 4 * i]) =
          words[i];
    }
    __syncthreads();

    // Transpose: each thread owns sixteen contiguous original rows of one
    // column in the transposed destination.
    const int col_dst = t / 4;  // 0..63
    const int quarter = t % 4;  // 0..3
    const int rstart = quarter * 16;
    std::uint32_t transposed_words[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rl = rstart + i * 4 + k;
        transposed_words[i] |= static_cast<std::uint32_t>(tile[rl][col_dst])
                               << (8 * k);
      }
    }
    Fp8Byte16 transposed_out;
    transposed_out.word[0] = transposed_words[0];
    transposed_out.word[1] = transposed_words[1];
    transposed_out.word[2] = transposed_words[2];
    transposed_out.word[3] = transposed_words[3];
    *reinterpret_cast<Fp8Byte16*>(dst_transposed +
                                  static_cast<long long>(c0 + col_dst) * rows +
                                  (r0 + rstart)) = transposed_out;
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
    const int amax_grid = blocks < kFp8AmaxBlocks ? blocks : kFp8AmaxBlocks;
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

void QuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                     std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                     float* dequant) {
  const int count = params.count;
  const bool shaped = params.rows > 0 && params.cols > 0 &&
                      static_cast<long long>(params.rows) * params.cols ==
                          static_cast<long long>(count);
  if (count <= 0 || src == nullptr || dst_row == nullptr ||
      dst_transposed == nullptr || !shaped) {
    if (dequant != nullptr) {
      cuda_backend::Launch(SetOneKernel, dim3(1), dim3(1), 0, dequant);
    }
    if (count > 0 && src != nullptr && dst_row != nullptr &&
        dst_transposed != nullptr) {
      QuantizeFp8Params flat = params;
      flat.rows = 0;
      flat.cols = 0;
      flat.layout = Fp8Layout::kRowMajor;
      QuantizeFp8(flat, src, dst_row, dequant);
      const int blocks = (count + kFp8Block - 1) / kFp8Block;
      const int grid = blocks < kFp8MaxBlocks ? blocks : kFp8MaxBlocks;
      cuda_backend::Launch(CastKernel, dim3(grid), dim3(kFp8Block), 0, src,
                           dst_transposed, count, dequant,
                           params.format == Fp8Format::kE4M3 ? 1 : 0);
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
    const int amax_grid = blocks < kFp8AmaxBlocks ? blocks : kFp8AmaxBlocks;
    cuda_backend::Launch(AmaxPartialKernel, dim3(amax_grid), dim3(kFp8Block), 0,
                         src, count, partials);
    cuda_backend::Launch(AmaxFinalizeKernel, dim3(1), dim3(kFp8Block), 0,
                         partials, amax_grid, params.amax_floor, fp8_max,
                         dequant);
  }
  const bool fast =
      sizeof(ComputeType) == 2 && cuda_kernels::kVectorElems == 8 &&
      params.rows % kFp8BothTile == 0 && params.cols % kFp8BothTile == 0 &&
      reinterpret_cast<std::uintptr_t>(src) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(dst_row) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(dst_transposed) % 16 == 0;
  if (fast) {
    const int blocks_x = params.cols / kFp8BothTile;
    const int blocks_y = params.rows / kFp8BothTile;
    cuda_backend::Launch(CastBothKernel, dim3(blocks_x, blocks_y), dim3(256), 0,
                         src, dst_row, dst_transposed, params.rows, params.cols,
                         dequant, e4m3 ? 1 : 0);
    return;
  }
  const int blocks_x =
      (params.cols + kFp8BothFallbackTile - 1) / kFp8BothFallbackTile;
  const int blocks_y =
      (params.rows + kFp8BothFallbackTile - 1) / kFp8BothFallbackTile;
  cuda_backend::Launch(CastBothFallbackKernel, dim3(blocks_x, blocks_y),
                       dim3(kFp8BothFallbackTile, 8), 0, src, dst_row,
                       dst_transposed, params.rows, params.cols, dequant,
                       e4m3 ? 1 : 0);
}

}  // namespace kernels
}  // namespace nanochat
