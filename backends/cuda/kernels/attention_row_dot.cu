// The row dot product of the attention backward, `sum over the head width of dO
// * O`.section 4.1 states the identity and Part 8 section 10.5 states what
// reads it.
//
// One warp owns one query row and states the value with sixteen-byte accesses.
// The row it writes is the slot the query and key gradient kernels read, so no
// host round trip and no second buffer are needed. Part 8 section 9.9 states
// why a staging path of this family moves sixteen bytes an access, and this
// pass is one.
//
// Only a bf16 or fp8 build compiles this source, so `ComputeType` is two bytes
// and eight values fill one access. The four-byte branch below keeps the file
// honest for a reader and for a build that selects it at another precision.

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attention_row_dot.h"
#include "backends/cuda/kernels/device_utils.cuh"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

namespace {

//: Query rows one block owns, one per warp.
constexpr int kRowDotWarps = 8;
constexpr int kRowDotThreads = kRowDotWarps * 32;

// The dot product of the two sixteen-byte groups one lane reads: eight two-byte
// elements in a bf16 or fp8 build, four four-byte ones in an fp32 build.
__device__ __forceinline__ float Bf16WordDot(std::uint32_t a, std::uint32_t b) {
  const float al = __bfloat162float(
      __ushort_as_bfloat16(static_cast<unsigned short>(a & 0xffffu)));
  const float ah = __bfloat162float(
      __ushort_as_bfloat16(static_cast<unsigned short>(a >> 16)));
  const float bl = __bfloat162float(
      __ushort_as_bfloat16(static_cast<unsigned short>(b & 0xffffu)));
  const float bh = __bfloat162float(
      __ushort_as_bfloat16(static_cast<unsigned short>(b >> 16)));
  return al * bl + ah * bh;
}

__device__ __forceinline__ float DotSixteenBytes(const ComputeType* a,
                                                 const ComputeType* b) {
  const uint4 av = *reinterpret_cast<const uint4*>(a);
  const uint4 bv = *reinterpret_cast<const uint4*>(b);
  if constexpr (kComputeIsBf16) {
    return Bf16WordDot(av.x, bv.x) + Bf16WordDot(av.y, bv.y) +
           Bf16WordDot(av.z, bv.z) + Bf16WordDot(av.w, bv.w);
  } else {
    return __uint_as_float(av.x) * __uint_as_float(bv.x) +
           __uint_as_float(av.y) * __uint_as_float(bv.y) +
           __uint_as_float(av.z) * __uint_as_float(bv.z) +
           __uint_as_float(av.w) * __uint_as_float(bv.w);
  }
}

// One warp owns one query row and writes `row_dot[row] = dO . O`, which is the
// per-row dot product the score gradient subtracts. The sum over the keys of
// `P * dP` states the same value, and this pass states it without a second walk
// over the key tiles.
__global__ void __launch_bounds__(kRowDotThreads)
    AttentionRowDotKernel(const AttentionParams params,
                          const ComputeType* __restrict__ out,
                          const ComputeType* __restrict__ dout,
                          float* __restrict__ row_dot) {
#if defined(NANOCHAT_HOPPER_EMU_ARM) || \
    (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
  constexpr int kPerLoad = 16 / static_cast<int>(sizeof(ComputeType));
  const int dim = params.head_dim;
  const int seq = params.seq;
  const int stats_stride =
      params.stats_row_stride > 0 ? params.stats_row_stride : seq;
  const int rows = params.batch * params.num_heads * seq;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kRowDotWarps + (threadIdx.x >> 5);
  if (row >= rows) return;

  const ComputeType* o = out + static_cast<std::size_t>(row) * dim;
  const ComputeType* d = dout + static_cast<std::size_t>(row) * dim;
  float acc = 0.0f;
  for (int i = lane * kPerLoad; i + kPerLoad <= dim; i += 32 * kPerLoad) {
    acc += DotSixteenBytes(o + i, d + i);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, offset);
  }
  if (lane != 0) return;
  // `out` and `dout` are `[batch, seq, heads, dim]`, so the flat row counts
  // batch, then sequence, then head. The buffers this pass serves are
  // `[batch, heads, seq]`, so the row decodes again in their order.
  const int heads = params.num_heads;
  const int h = row % heads;
  const int batch_seq = row / heads;
  const int tq = batch_seq % seq;
  const int b = batch_seq / seq;
  row_dot[cuda_kernels::AttentionStatsSlot(params, stats_stride, b, h, tq)] =
      acc;
#endif
}

// One cached allocation per device thread, so a step allocates once and reuses
// it.
float* CachedRowDot(std::size_t count) {
  static thread_local float* buffer = nullptr;
  static thread_local std::size_t capacity = 0;
  if (count > capacity) {
    if (buffer != nullptr) Free(buffer);
    buffer = static_cast<float*>(Alloc(count * sizeof(float)));
    capacity = count;
  }
  return buffer;
}

}  // namespace

float* AttentionRowDotScratch(const AttentionParams& params) {
  const std::size_t count =
      static_cast<std::size_t>(params.batch) * params.num_heads * params.seq;
  return CachedRowDot(count);
}

void LaunchAttentionRowDot(const AttentionParams& params,
                           const ComputeType* out, const ComputeType* dout,
                           float* row_dot) {
  const int rows = params.batch * params.num_heads * params.seq;
  if (rows <= 0 || row_dot == nullptr) return;
  const dim3 grid((rows + kRowDotWarps - 1) / kRowDotWarps);
  const dim3 block(kRowDotThreads);
  cuda_backend::Launch(AttentionRowDotKernel, grid, block, 0, params, out, dout,
                       row_dot);
}

}  // namespace kernels
}  // namespace nanochat
