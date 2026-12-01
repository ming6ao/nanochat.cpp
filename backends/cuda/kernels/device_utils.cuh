#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_DEVICE_UTILS_CUH_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_DEVICE_UTILS_CUH_

// Shared device-side helpers for the row/elementwise families (RmsNorm,
// QkPrep, Pointwise, GradNorm) and the sequence families (Attention,
// Classifier, Embedding). They remove duplication *without* merging kernel
// boundaries: each .cu still owns its own entry points, and the helpers below
// are header-only so they inline into every caller.
//
// The arithmetic mirrors backends/cpu/kernels.cc exactly: storage is
// ComputeType (float), and the working type is float. The reduction runs in
// float too, which is well inside the fp32 oracle tolerance, with one
// deliberate exception: `BlockReduceSum` is a template, and the QkPrep backward
// instantiates it for `double` because the composition it must match
// (`RopeNormBackwardHost` in src/ops.cc) accumulates that row's two statistics
// in double. A caller asks for the wider sum by choosing the argument type; no
// second reduction path exists.
//
// md.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace cuda_kernels {

// Largest block the block-wide reduction below supports. A block declares a
// shared array of this size, so every launch must stay at or below it.
constexpr int kMaxBlockThreads = 1024;

// One aligned 16-byte group of `ComputeType` values, and the four-float group
// that lines up with it. A warp that moves one group per thread transfers 512
// bytes per instruction instead of 64, which is what the element-wise families
// needed: as one value per thread they moved a quarter of the bandwidth the
// GPU's own memset reaches. `kFloatPerVector` is how many fp32 groups cover
// one parameter vector, so a kernel that mixes an fp32 state with a
// `ComputeType` copy walks both streams with one index.
constexpr int kVectorBytes = 16;
constexpr int kVectorElems =
    kVectorBytes / static_cast<int>(sizeof(ComputeType));
constexpr int kFloatPerVector = kVectorElems / 4;

struct alignas(16) ComputeVector {
  ComputeType e[kVectorElems];
};

struct alignas(16) FloatVector {
  float e[4];
};

// True when `count` is a whole number of vectors and every listed pointer is
// either null or 16-byte aligned. A count that is not, or a pointer that is
// not, takes the family's scalar kernel, so a buffer the caller does not own
// can never be read past its end.
inline bool VectorReady(long long count,
                        std::initializer_list<const void*> pointers) {
  if (kVectorElems <= 1 || count <= 0 || count % kVectorElems != 0) {
    return false;
  }
  for (const void* pointer : pointers) {
    if (pointer == nullptr) continue;
    if (reinterpret_cast<std::uintptr_t>(pointer) % kVectorBytes != 0) {
      return false;
    }
  }
  return true;
}

// The blocks one vector kernel launches: one per `threads` vectors, capped so a
// small tensor does not ask for a grid the GPU cannot fill.
inline int VectorGrid(long long vectors, int threads) {
  const long long blocks = (vectors + threads - 1) / threads;
  constexpr long long kMaxBlocks = 4096;
  return static_cast<int>(blocks < kMaxBlocks ? blocks : kMaxBlocks);
}

// Storage <-> float at the device boundary. fp32 is the only compute type
// today, so both conversions are the identity.
__device__ __forceinline__ float AsFloatDev(ComputeType v) { return v; }

__device__ __forceinline__ ComputeType ToComputeDev(float v) { return v; }

// Atomic add into fp32 parameter-gradient storage.
__device__ __forceinline__ void AtomicAddDev(float* addr, float value) {
  atomicAdd(addr, value);
}

// Bfloat16 has no native atomic add on the supported CUDA versions. Update one
// packed 16-bit value with a compare-and-swap loop on the aligned 32-bit word
// that contains it; the half of the word that does not hold the target element
// is preserved. `Alloc` rounds every device allocation up to four bytes, so the
// word stays inside the allocation even when the element is the last one of an
// odd-length buffer (backends/cuda/device.cu).
__device__ __forceinline__ void AtomicAddDev(Bf16* addr, float value) {
  const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(addr);
  auto* word = reinterpret_cast<unsigned int*>(address & ~std::uintptr_t{3});
  const unsigned int shift = static_cast<unsigned int>(address & 2u) * 8u;
  const unsigned int mask = 0xffffu << shift;
  unsigned int old = *word;
  unsigned int assumed = 0;
  do {
    assumed = old;
    const std::uint16_t bits =
        static_cast<std::uint16_t>((assumed & mask) >> shift);
    const std::uint16_t sum = FloatToBf16Bits(Bf16BitsToFloat(bits) + value);
    const unsigned int replacement =
        (assumed & ~mask) | (static_cast<unsigned int>(sum) << shift);
    old = atomicCAS(word, assumed, replacement);
  } while (old != assumed);
}

// The scratch memory of the two block reductions below. It is one declaration
// with two arms, and the arm is a compiler fact -- `__CUDACC__` -- which is the
// one `#if` form `docs/precision.md` allows a source to branch on.
//
//   * **The device arm** is the declaration these reductions have always had:
//     a function-local `__shared__` array inside the template. nvcc allocates
//     one array per instantiation, in each kernel that calls the reduction, so
//     a double reduction costs 8 KiB of static shared memory and a float one
//     costs 4. Nothing about this arm changes.
//   * **The emulation arm** declares the same arrays in a plain accessor of
//     internal linkage. It is what the host pass needs: a *template's*
//     function-local static has vague linkage, and GCC 12 gives such an object
//     a `.bss.<mangled>` section of its own and drops the section the
//     emulation engine's poison pass walks
//     (`tools/cuda_sim/emu/cuda_emu.h`), which would take the scratch out of
//     the fill without failing anything. An object of internal linkage keeps
//     the section on every compiler in the tree's set.
//     `//tools/cuda_sim/emu:mma_emu_test` asserts the fill covers it, so a
//     compiler change is a failure and not a silence.
#if !defined(__CUDACC__)
namespace {

//: The shared scratch `BlockReduceSum` reduces in, one array per width.
__device__ __forceinline__ float* ReduceSumScratchFloat() {
  __shared__ float scratch[kMaxBlockThreads];
  return scratch;
}

__device__ __forceinline__ double* ReduceSumScratchDouble() {
  __shared__ double scratch[kMaxBlockThreads];
  return scratch;
}

//: The shared scratch `BlockReduceMax` reduces in, one array per width.
__device__ __forceinline__ float* ReduceMaxScratchFloat() {
  __shared__ float scratch[kMaxBlockThreads];
  return scratch;
}

__device__ __forceinline__ double* ReduceMaxScratchDouble() {
  __shared__ double scratch[kMaxBlockThreads];
  return scratch;
}

}  // namespace

//: The scratch of one reduction at one accumulator width. A caller that names
//: another type is a compile error, not a silent null.
template <typename T>
__device__ __forceinline__ T* ReduceSumScratch() {
  static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value,
                "a block reduction carries a float or a double accumulator");
  if constexpr (std::is_same<T, float>::value) {
    return ReduceSumScratchFloat();
  } else {
    return ReduceSumScratchDouble();
  }
}

template <typename T>
__device__ __forceinline__ T* ReduceMaxScratch() {
  static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value,
                "a block reduction carries a float or a double accumulator");
  if constexpr (std::is_same<T, float>::value) {
    return ReduceMaxScratchFloat();
  } else {
    return ReduceMaxScratchDouble();
  }
}

#endif  // !defined(__CUDACC__)

// Block-wide sum over `val`. Every thread in the block must call it, and the
// result is broadcast back to every thread through shared memory. `blockDim.x`
// must be a power of two and at most kMaxBlockThreads. `T` is the accumulator
// type: `float` by default, `double` for a caller that has to reproduce a
// double-accumulating reference (the QkPrep backward). The scratch is typed
// `T`, so a double reduction takes kMaxBlockThreads * sizeof(double) = 8 KiB of
// static shared memory, which stays inside the 48 KiB budget a block has.
template <typename T>
__device__ __forceinline__ T BlockReduceSum(T val) {
#if defined(__CUDACC__)
  __shared__ T shared[kMaxBlockThreads];
#else
  T* shared = ReduceSumScratch<T>();
#endif
  const int tid = threadIdx.x;
  // The array is reused by every call in the kernel. Barrier before writing so
  // a second reduction cannot overwrite `shared[0]` before every thread has
  // consumed the previous result (a real, nondeterministic race observed in
  // QkPrep backward, which reduces `sum_sq` and then `dot`). Both of those
  // calls now take the `double` instantiation, and they still share this one
  // array.
  __syncthreads();
  shared[tid] = val;
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) shared[tid] += shared[tid + offset];
    __syncthreads();
  }
  return shared[0];
}

// Block-wide maximum, mirroring BlockReduceSum. `blockDim.x` must be a power
// of two and at most kMaxBlockThreads. Used by the attention and classifier
// row reductions (the softmax stabilizer).
template <typename T>
__device__ __forceinline__ T BlockReduceMax(T val) {
#if defined(__CUDACC__)
  __shared__ T shared[kMaxBlockThreads];
#else
  T* shared = ReduceMaxScratch<T>();
#endif
  const int tid = threadIdx.x;
  // See BlockReduceSum: guard the reuse of the shared array across calls.
  __syncthreads();
  shared[tid] = val;
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) shared[tid] = fmaxf(shared[tid], shared[tid + offset]);
    __syncthreads();
  }
  return shared[0];
}

// Sum of squares of one row, reduced across the calling block. Used by
// RmsNorm and QkPrep to recover the normalization statistic.
__device__ __forceinline__ float RowReduceSumSq(const ComputeType* row,
                                                int dim) {
  float sum = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = AsFloatDev(row[d]);
    sum += v * v;
  }
  return BlockReduceSum(sum);
}

// Dot product of two rows, reduced across the calling block. Used by the
// RmsNorm and QkPrep backward passes.
__device__ __forceinline__ float RowReduceDot(const ComputeType* x,
                                              const ComputeType* y, int dim) {
  float dot = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    dot += AsFloatDev(x[d]) * AsFloatDev(y[d]);
  }
  return BlockReduceSum(dot);
}

// The slot of one query row in a buffer laid out `[batch, num_heads, stride]`.
// The saved statistics of the forward use it at a stride of two per row, and
// the row-dot buffer of the backward at a stride of one, so both backward
// geometries address a row with one expression.
__device__ __forceinline__ std::size_t AttentionStatsSlot(
    const AttentionParams& params, int stats_stride, int b, int h, int tq) {
  return (static_cast<std::size_t>(b) * params.num_heads + h) * stats_stride +
         tq;
}

// 1 / sqrt(mean(square) + eps), the RMSNorm scale for one row.
__device__ __forceinline__ float RsqrtScale(float sum_sq, int dim, float eps) {
  return rsqrtf(sum_sq / static_cast<float>(dim) + eps);
}

// In-place RoPE rotation of one (x1, x2) pair. The sign convention matches the
// CPU reference: (x1*c + x2*s, -x1*s + x2*c).
__device__ __forceinline__ void RotatePairInPlace(float& x1, float& x2, float c,
                                                  float s) {
  const float t1 = x1 * c + x2 * s;
  const float t2 = -x1 * s + x2 * c;
  x1 = t1;
  x2 = t2;
}

// ---------------------------------------------------------------------------
// Attention (shared by the forward and backward tiles)
// ---------------------------------------------------------------------------

// The base-two exponential of one value, as the 1 instruction the pipe holds.
// The library form is 4 instructions at these compiler flags: a range test
// against -126, a halving, the instruction, and a squaring. The halving and the
// squaring exist to return a denormal result, and every caller of this helper
// rounds its result to the compute type 1 step later, where a value below
// 2^-126 is not representable. So the repair computes a number that the
// rounding discards, and the flush form states the same probability in 1
// instruction. Over the range -20 to 0 the two forms differ by at most 8.2e-07
// relative, and 117 of 4,000,000 samples round to a different `bf16` operand.
//
// No C++ form states that instruction. `exp2f` is the 4 above, `__expf` adds a
// multiply by log2(e) and keeps the repair, and CUDA 12.0 declares no
// `__exp2f`. Only the translation-unit-wide `-use_fast_math` gives 1
// instruction, and it also changes every divide, square root, and denormal rule
// in every kernel of the build, so a row measured before it and after it is not
// the same row.
//
// The emulation arm is the one exception, and it is the same exception
// `hopper_ops.cuh` states: a host compiler cannot compile the instruction, so a
// translation unit that defines `NANOCHAT_HOPPER_EMU_ARM` takes the library
// form instead. The two differ by at most 8.2e-07 relative over the range the
// softmax uses, which is a hundredth of the smallest bound any comparison of
// this family states. The macro is defined by the emulation engine's prelude
// and nowhere else, so a device build compiles the instruction and one row of
// the engine's limits table states the divergence.
__device__ __forceinline__ float FastExp2(float x) {
#ifdef NANOCHAT_HOPPER_EMU_ARM
  return std::exp2(x);
#else
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
#endif
}

// Contiguous-grouping GQA head mapping, matching the CPU reference: each
// key/value head serves `num_heads / num_kv_heads` consecutive query heads.
// Host-visible so the host GEMM wrappers can share the exact mapping.
__host__ __device__ __forceinline__ int KvHeadDev(int h, int num_heads,
                                                  int num_kv_heads) {
  if (num_kv_heads <= 0 || num_kv_heads >= num_heads) return h;
  const int group = num_heads / num_kv_heads;
  const int kv = h / (group > 0 ? group : 1);
  return kv < num_kv_heads ? kv : num_kv_heads - 1;
}

// Effective key/value head count: `num_kv_heads == 0` means multi-head (no
// grouping), the same default the CPU reference uses.
__host__ __device__ __forceinline__ int KvHeadCountDev(
    const AttentionParams& p) {
  return p.num_kv_heads > 0 ? p.num_kv_heads : p.num_heads;
}

// Whether query row at absolute position `qpos` may attend to key `j`. Mirrors
// the CPU reference's KeyAllowed: causal mask plus the sliding window.
__device__ __forceinline__ bool KeyAllowedDev(const AttentionParams& p,
                                              long long qpos, long long j) {
  if (p.causal && j > qpos) return false;
  if (p.window_left >= 0 && qpos - j > p.window_left) return false;
  if (p.window_right >= 0 && j - qpos > p.window_right) return false;
  return true;
}

// Dot product of a query row and one key row.
__device__ __forceinline__ float AttentionDot(const ComputeType* q_row,
                                              const ComputeType* k_row,
                                              int dim) {
  float dot = 0.0f;
  for (int d = 0; d < dim; ++d) {
    dot += AsFloatDev(q_row[d]) * AsFloatDev(k_row[d]);
  }
  return dot;
}

// Online softmax tile: the forward pass for one query row, cooperatively
// computed by the calling block. `k`/`v` point at the batch's key/value base.
// The row max and sum_exp are reduced across the block and written to
// `stats_row`; each thread owns output dimensions `tid, tid + blockDim, ...`.
//
// The scaled query-key score is computed once per key and cached in the
// caller-provided `scratch` buffer (at least `kv_len` floats of dynamic shared
// memory), then its exponential is cached back into the same buffer. This
// removes the former `O(head_dim)` redundancy where pass 3 recomputed the full
// dot product for every owned output dimension. The arithmetic and the
// per-thread accumulation order are unchanged from the recompute form.
__device__ __forceinline__ void OnlineSoftmaxTile(
    const AttentionParams& p, const ComputeType* q_row, const ComputeType* k,
    const ComputeType* v, int kv_len, int kvh, long long qpos, float scale,
    ComputeType* out_row, float* stats_row, float* scratch) {
  const int dim = p.head_dim;
  const int kv_heads = KvHeadCountDev(p);
  const int tid = threadIdx.x;

  // Pass 1: compute the score once per key, cache it, and reduce the maximum.
  float local_max = -CUDART_INF_F;
  for (int j = tid; j < kv_len; j += blockDim.x) {
    if (!KeyAllowedDev(p, qpos, j)) continue;
    const ComputeType* k_row =
        k + (static_cast<long long>(j) * kv_heads + kvh) * dim;
    const float score = scale * AttentionDot(q_row, k_row, dim);
    scratch[j] = score;
    local_max = fmaxf(local_max, score);
  }
  const float row_max = BlockReduceMax(local_max);
  if (row_max == -CUDART_INF_F) {
    // No visible key (an empty sliding window); the CPU writes zeros and a
    // zeroed statistic pair.
    for (int d = tid; d < dim; d += blockDim.x) {
      out_row[d] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stats_row[0] = 0.0f;
      stats_row[1] = 0.0f;
    }
    return;
  }

  // Pass 2: exponentiate the cached scores in place and sum them.
  float local_sum = 0.0f;
  for (int j = tid; j < kv_len; j += blockDim.x) {
    if (!KeyAllowedDev(p, qpos, j)) continue;
    const float weight = expf(scratch[j] - row_max);
    scratch[j] = weight;
    local_sum += weight;
  }
  const float sum_exp = BlockReduceSum(local_sum);
  const float inv = 1.0f / sum_exp;

  // Pass 3: the unnormalised output, per owned dimension, reading the cached
  // exponentials. No dot product is recomputed.
  for (int d = tid; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < kv_len; ++j) {
      if (!KeyAllowedDev(p, qpos, j)) continue;
      const ComputeType* v_row =
          v + (static_cast<long long>(j) * kv_heads + kvh) * dim;
      acc += scratch[j] * AsFloatDev(v_row[d]);
    }
    out_row[d] = ToComputeDev(acc * inv);
  }
  if (tid == 0) {
    stats_row[0] = row_max;
    stats_row[1] = sum_exp;
  }
}

// Softmax gradient tile: the backward pass for one query row. It forms the
// probabilities from the saved statistics and applies the
// `p * (dp - sum(p * dp))` softmax Jacobian, matching the CPU reference.
//
// The probability `p_j` and the value-weighted `dp_j = dout . v_j` are
// computed once per key and cached in the caller-provided `scratch` buffer (at
// least `2 * kv_len` floats of dynamic shared memory, laid out as `kv_len`
// probabilities followed by `kv_len` dp values). Pass 2 reads them instead of
// recomputing the dot product and `dout . v` for every owned dimension, which
// removes the former `O(head_dim)` redundancy. The arithmetic and the
// per-thread accumulation order are unchanged from the recompute form.
//
// The key/value gradients are atomic because grouped-query attention shares
// them across query heads; `dk`/`dv` point at the batch's base (already zeroed
// by the entry point).
__device__ __forceinline__ void SoftmaxGradTile(
    const AttentionParams& p, const ComputeType* q_row, const ComputeType* k,
    const ComputeType* v, int kv_len, int kvh, long long qpos, float scale,
    float row_max, float sum_exp, const ComputeType* dout_row,
    ComputeType* dq_row, ComputeType* dk, ComputeType* dv, float* scratch) {
  const int dim = p.head_dim;
  const int kv_heads = KvHeadCountDev(p);
  const int tid = threadIdx.x;
  if (sum_exp <= 0.0f) return;  // no visible key; dq/dk/dv stay zero
  const float inv = 1.0f / sum_exp;
  float* p_scratch = scratch;
  float* dp_scratch = scratch + kv_len;

  // Pass 1: compute `p_j` and `dp_j` once per key, cache both, and accumulate
  // the probability-weighted `dp`.
  float local_wdp = 0.0f;
  for (int j = tid; j < kv_len; j += blockDim.x) {
    if (!KeyAllowedDev(p, qpos, j)) continue;
    const ComputeType* k_row =
        k + (static_cast<long long>(j) * kv_heads + kvh) * dim;
    const ComputeType* v_row =
        v + (static_cast<long long>(j) * kv_heads + kvh) * dim;
    const float pj =
        expf(scale * AttentionDot(q_row, k_row, dim) - row_max) * inv;
    float dp = 0.0f;
    for (int d = 0; d < dim; ++d) {
      dp += AsFloatDev(dout_row[d]) * AsFloatDev(v_row[d]);
    }
    p_scratch[j] = pj;
    dp_scratch[j] = dp;
    local_wdp += pj * dp;
  }
  const float weighted_dp = BlockReduceSum(local_wdp);

  // Pass 2: accumulate the query, key, and value gradients from the cached
  // values. Each thread owns dimensions `tid, tid + blockDim, ...` and scans
  // every key, so `dq_row[d]` is private to its owning thread while the
  // key/value gradients use atomics (the grouped-query group shares them
  // across blocks).
  for (int d = tid; d < dim; d += blockDim.x) {
    float dq_acc = 0.0f;
    for (int j = 0; j < kv_len; ++j) {
      if (!KeyAllowedDev(p, qpos, j)) continue;
      const ComputeType* k_row =
          k + (static_cast<long long>(j) * kv_heads + kvh) * dim;
      const float pj = p_scratch[j];
      const float dp = dp_scratch[j];
      const float dscale = pj * (dp - weighted_dp) * scale;
      ComputeType* dk_row =
          dk + (static_cast<long long>(j) * kv_heads + kvh) * dim;
      ComputeType* dv_row =
          dv + (static_cast<long long>(j) * kv_heads + kvh) * dim;
      dq_acc += dscale * AsFloatDev(k_row[d]);
      AtomicAddDev(&dk_row[d], dscale * AsFloatDev(q_row[d]));
      AtomicAddDev(&dv_row[d], pj * AsFloatDev(dout_row[d]));
    }
    dq_row[d] = ToComputeDev(AsFloatDev(dq_row[d]) + dq_acc);
  }
}

// ---------------------------------------------------------------------------
// Classifier
// ---------------------------------------------------------------------------

// Row maximum and sum of exponentials of the softcapped logits, reduced across
// the calling block. Only the first `n` columns are read; the padded tail is
// never touched. The two outputs are broadcast to every thread.
__device__ __forceinline__ void RowLogSumExp(const ComputeType* row, int n,
                                             float cap, float* out_max,
                                             float* out_sum) {
  float local_max = -CUDART_INF_F;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    local_max = fmaxf(local_max, cap * tanhf(AsFloatDev(row[j]) / cap));
  }
  const float row_max = BlockReduceMax(local_max);
  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    local_sum += expf(cap * tanhf(AsFloatDev(row[j]) / cap) - row_max);
  }
  *out_max = row_max;
  *out_sum = BlockReduceSum(local_sum);
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

// row[d] += value[d] for the dimensions this thread owns. Used by the
// embedding scatter-add; the row must already have been zeroed.
__device__ __forceinline__ void ScatterAddRow(ComputeType* row, int dim,
                                              const ComputeType* value) {
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    AtomicAddDev(&row[d], AsFloatDev(value[d]));
  }
}

// Host-side power-of-two block size for a row of `dim` elements. Rows shorter
// than a warp still get a full warp so BlockReduceSum stays valid; long rows
// cap the block and stride.
inline int BlockSizeForDim(int dim) {
  int block = 32;
  while (block < dim && block < 256) block <<= 1;
  return block;
}

// ---------------------------------------------------------------------------
// Host-side index staging
// ---------------------------------------------------------------------------

// One reusable device copy of a host-side index array. The frozen seam takes
// the ids as a host pointer, so the embedding and classifier entries must stage
// them. One training step calls those entries twelve times with the same array,
// and a fresh allocation, copy, and free per call cost more than the kernels
// they feed: `cudaFree` also synchronizes the device. One buffer is therefore
// allocated per device thread and grown on demand. It belongs to the thread and
// lives until the process ends.
//
// The copy stays synchronous, so the launch that follows reads the values just
// written, and two families that share one buffer cannot race a third launch.
inline int* StageIndices(const int* host, int count) {
  thread_local int* buffer = nullptr;
  thread_local std::size_t capacity = 0;
  if (count <= 0 || host == nullptr) return nullptr;
  const std::size_t wanted = static_cast<std::size_t>(count);
  if (wanted > capacity) {
    if (buffer != nullptr) kernels::Free(buffer);
    buffer = static_cast<int*>(kernels::Alloc(wanted * sizeof(int)));
    capacity = wanted;
  }
  kernels::Memcpy(buffer, host, wanted * sizeof(int), CopyDir::kHostToDevice);
  return buffer;
}

}  // namespace cuda_kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_DEVICE_UTILS_CUH_
