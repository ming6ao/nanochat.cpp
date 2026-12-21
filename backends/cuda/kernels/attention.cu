// CUDA Attention family: causal / sliding-window / grouped-query attention,
// forward and backward, plus the saved softmax statistics
// `[batch, num_heads, seq, 2] = (max, sum_exp)`.
//
// The query-key scores, the probability-value product, and every backward
// product are batched GEMMs through the cuBLAS seam; only the softmax and its
// gradient run as custom row kernels. This is the same decomposition the
// PyTorch math backend uses.
//
// The model's q/k/v layout is `[batch, seq, heads, head_dim]`, whose per-head
// stride is not constant across `(b, h)`, so a single strided-batched call
// cannot read it. For multi-head attention (the training and decode path) the
// operands are transposed into a contiguous `[batch, heads, seq, head_dim]`
// scratch, which lets one batched GEMM cover every head. The batching matters:
// a per-head GEMM of `512 x 128` occupies a fraction of the device, and the
// same work batched over the heads reaches a much larger fraction of the
// declared rate. Grouped-query attention takes the same batched path
// after its key and value heads are widened to the query head count, which is
// one transpose kernel each and no second pass over the scores. Its backward
// computes one key and value gradient per query head and folds the heads that
// share a key/value head into it once, because a batched call writes one output
// per batch item and cannot accumulate into a shared one.
//
// The softmax kernels mirror `backends/cpu/kernels.cc` and
// `backends/cuda/kernels/testing/sequence_ref.h` exactly: the row maximum over
// the *visible* keys, the causal plus sliding-window mask, the `(0, 0)`
// statistics for an empty window, and the `p * (dp - sum(p * dp))` softmax
// Jacobian.
//
// A windowed forward at `head_dim` 128 takes a fused tiled kernel instead of
// the cuBLAS decomposition. The kernel keeps the online-softmax state and the
// output accumulator in registers and skips fully masked key tiles, which is
// what turns the sliding window into saved work. The cuBLAS forward stays for
// full-causal attention and for every other shape. The cuBLAS backward stays
// for every shape.
//
// Two fused forwards exist in a bf16 build: the Hopper tile of Part 8, which is
// the one a shipped run takes, and the fp32 tile above, which wins only where
// the matmuls have no tensor cores to lose to. The bf16 `wmma` tile of Part 6
// and the flash forward of Part 7 left the tree with the tile's promotion.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attention_dispatch.h"
#include "backends/cuda/kernels/attention_hopper.h"
#include "backends/cuda/kernels/attention_row_dot.h"
#include "backends/cuda/kernels/device_utils.cuh"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

namespace {

using cuda_kernels::AsFloatDev;
using cuda_kernels::BlockReduceMax;
using cuda_kernels::BlockReduceSum;
using cuda_kernels::ComputeVector;
using cuda_kernels::KeyAllowedDev;
using cuda_kernels::kVectorBytes;
using cuda_kernels::kVectorElems;
using cuda_kernels::KvHeadCountDev;
using cuda_kernels::KvHeadDev;
using cuda_kernels::ToComputeDev;

constexpr int kSoftmaxThreads = 128;

//: The number of row elements one thread holds in registers in the fused
//: softmax pair. One block of `kSoftmaxThreads` covers a row of 1024, which is
//: the dense row at the training shape and twice the banded block's row. A
//: longer row keeps the pass-per-row kernels, which need no registers.
constexpr int kSoftmaxRowRegisters = 8;

//: True when the fused softmax pair can hold one row in registers.
__host__ __device__ __forceinline__ bool FitsSoftmaxRegisters(int kv_len) {
  return kv_len > 0 && kv_len <= kSoftmaxThreads * kSoftmaxRowRegisters;
}
constexpr int kTransposeThreads = 256;

// The context length, and the layout strides of the key/value rows and the
// score scratch. 0 states the contiguous layout: positions step by one row,
// batches by `kv_len` rows, and a score row is `kv_len` elements wide.
__host__ __device__ inline int KvLenOf(const AttentionParams& p) {
  return p.kv_len > 0 ? p.kv_len : p.seq;
}

__host__ __device__ inline std::int64_t KvPosStride(const AttentionParams& p) {
  return p.kv_pos_stride > 0 ? p.kv_pos_stride : 1;
}

__host__ __device__ inline std::int64_t KvBatchStride(
    const AttentionParams& p) {
  return p.kv_batch_stride > 0 ? p.kv_batch_stride : KvLenOf(p);
}

__host__ __device__ inline int ScoreStrideOf(const AttentionParams& p) {
  return p.score_stride > 0 ? p.score_stride : KvLenOf(p);
}

// Base of head `h` in the `[batch, heads, seq, score_stride]` score scratch.
__host__ __device__ inline std::int64_t ScoreBase(const AttentionParams& p,
                                                  int b, int h) {
  return (static_cast<std::int64_t>(b) * p.num_heads + h) * p.seq *
         ScoreStrideOf(p);
}

// One batched `C = alpha * op(A) * op(B) + beta * C` over contiguous
// `[batch, rows, cols]` head buffers. The seam infers the leading dimensions
// and per-batch strides from the logical shape, so only the shape and the
// transpose flags are needed. `GemmMode` is descriptive only (the seam reduces
// every mode to this product), so all callers pass kForward.
void BatchedGemm(int m, int n, int k, int batch_count, float alpha, float beta,
                 bool transpose_a, bool transpose_b, const ComputeType* a,
                 const ComputeType* b, ComputeType* c) {
  GemmParams gp;
  gp.m = m;
  gp.n = n;
  gp.k = k;
  gp.batch_count = batch_count;
  gp.alpha = alpha;
  gp.beta = beta;
  gp.transpose_a = transpose_a;
  gp.transpose_b = transpose_b;
  Gemm(GemmMode::kForward, gp, a, b, c);
}

// The same batched product with explicit leading dimensions and per-batch
// strides. The windowed backward passes a query/key sub-block of the transposed
// `[batch, heads, seq, dim]` head buffer, whose per-batch stride is the full
// `seq * dim`, not the sub-block size the seam would infer.
void BatchedGemmStrided(int m, int n, int k, int batch_count, float alpha,
                        float beta, bool transpose_a, bool transpose_b,
                        const ComputeType* a, const ComputeType* b,
                        ComputeType* c, int lda, std::int64_t stride_a, int ldb,
                        std::int64_t stride_b, int ldc, std::int64_t stride_c) {
  GemmParams gp;
  gp.m = m;
  gp.n = n;
  gp.k = k;
  gp.batch_count = batch_count;
  gp.alpha = alpha;
  gp.beta = beta;
  gp.transpose_a = transpose_a;
  gp.transpose_b = transpose_b;
  gp.lda = lda;
  gp.stride_a = stride_a;
  gp.ldb = ldb;
  gp.stride_b = stride_b;
  gp.ldc = ldc;
  gp.stride_c = stride_c;
  Gemm(GemmMode::kForward, gp, a, b, c);
}

// Cached device scratch, keyed by slot: 0 is the `[batch, heads, seq, kv_len]`
// score/probability matrices, 1 is the transposed head buffers. Attention runs
// once per layer, so a cudaMalloc/free per call would dominate. The training
// graph is single-threaded, so no locking is needed.
ComputeType* CachedBuffer(int slot, std::size_t count) {
  // Per device thread: the scratch belongs to the current device.
  thread_local ComputeType* buffers[2] = {nullptr, nullptr};
  thread_local std::size_t capacities[2] = {0, 0};
  if (count > capacities[slot]) {
    if (buffers[slot] != nullptr) Free(buffers[slot]);
    buffers[slot] =
        static_cast<ComputeType*>(Alloc(count * sizeof(ComputeType)));
    capacities[slot] = count;
  }
  return buffers[slot];
}

// A cursor over the head-layout scratch. `Take` returns the next slot and
// advances, so a slot's offset is stated once and a caller that supplies its
// own buffer (the head-major query) leaves no hole in the arithmetic.
class HeadCursor {
 public:
  explicit HeadCursor(ComputeType* head) : next_(head) {}

  ComputeType* Take(std::size_t count) {
    ComputeType* slot = next_;
    next_ += count;
    return slot;
  }

 private:
  ComputeType* next_;
};

// --- Softmax kernels -------------------------------------------------------

// One block per `(b, h, t)` query row. Computes the visible-key maximum, the
// shifted exponentials, the sum, and the normalized probabilities, and writes
// the `(max, sum_exp)` statistics. Mirrors the reference: an empty window
// yields a zero row and zero statistics.
__global__ void AttentionSoftmaxForwardKernel(
    const AttentionParams params, const ComputeType* __restrict__ scores,
    ComputeType* __restrict__ probs, float* __restrict__ stats) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int row = blockIdx.x;
  const int t = row % params.seq;
  const int h = (row / params.seq) % params.num_heads;
  const int b = row / (params.seq * params.num_heads);
  const long long qpos = static_cast<long long>(kv_len) - params.seq + t;
  const std::int64_t base =
      ScoreBase(params, b, h) +
      static_cast<std::int64_t>(t) * ScoreStrideOf(params);
  const ComputeType* srow = scores + base;
  ComputeType* prow = probs + base;
  float* stat =
      stats +
      (static_cast<std::int64_t>(b) * params.num_heads + h) * params.seq * 2 +
      t * 2;
  const int tid = threadIdx.x;
  const int score_stride = ScoreStrideOf(params);

  float local_max = -CUDART_INF_F;
  for (int j = tid; j < kv_len; j += blockDim.x) {
    if (!KeyAllowedDev(params, qpos, j)) continue;
    local_max = fmaxf(local_max, AsFloatDev(srow[j]));
  }
  const float row_max = BlockReduceMax(local_max);
  if (row_max == -CUDART_INF_F) {
    for (int j = tid; j < score_stride; j += blockDim.x) {
      prow[j] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stat[0] = 0.0f;
      stat[1] = 0.0f;
    }
    return;
  }

  float local_sum = 0.0f;
  for (int j = tid; j < score_stride; j += blockDim.x) {
    float weight = 0.0f;
    if (j < kv_len && KeyAllowedDev(params, qpos, j)) {
      weight = expf(AsFloatDev(srow[j]) - row_max);
    }
    prow[j] = ToComputeDev(weight);
    local_sum += weight;
  }
  const float sum_exp = BlockReduceSum(local_sum);
  const float inv = 1.0f / sum_exp;
  for (int j = tid; j < score_stride; j += blockDim.x) {
    prow[j] = ToComputeDev(AsFloatDev(prow[j]) * inv);
  }
  if (tid == 0) {
    stat[0] = row_max;
    stat[1] = sum_exp;
  }
}

// One block per `(b, h, t)` query row. Rebuilds the probabilities from the
// scores and the saved statistics, reduces `sum(p * dp)`, and turns `dP` into
// `dS = p * (dp - sum(p * dp))` in place. Masked positions become zero.
// The fused forward: one read of the row and one write, instead of the five
// tensor passes of the kernel above. A thread loads the elements it owns into
// registers, so the row is read once for the maximum and exponentiated from the
// registers, and the normalised weight is rounded once instead of twice.
// `-inf` marks a key the window excludes, which makes its weight zero without a
// per-element branch in the exponential.
__global__ void AttentionSoftmaxForwardFusedKernel(
    const AttentionParams params, const ComputeType* __restrict__ scores,
    ComputeType* __restrict__ probs, float* __restrict__ stats) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int row = blockIdx.x;
  const int t = row % params.seq;
  const int h = (row / params.seq) % params.num_heads;
  const int b = row / (params.seq * params.num_heads);
  const long long qpos = static_cast<long long>(kv_len) - params.seq + t;
  const std::int64_t base =
      ScoreBase(params, b, h) +
      static_cast<std::int64_t>(t) * ScoreStrideOf(params);
  const ComputeType* srow = scores + base;
  ComputeType* prow = probs + base;
  float* stat =
      stats +
      (static_cast<std::int64_t>(b) * params.num_heads + h) *
          (params.stats_row_stride > 0 ? params.stats_row_stride : params.seq) *
          2 +
      t * 2;
  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  const int score_stride = ScoreStrideOf(params);

  float values[kSoftmaxRowRegisters];
  float local_max = -CUDART_INF_F;
#pragma unroll
  for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
    const int j = tid + k * stride;
    float value = -CUDART_INF_F;
    if (j < score_stride) {
      if (j < kv_len && KeyAllowedDev(params, qpos, j)) {
        value = AsFloatDev(srow[j]);
        local_max = fmaxf(local_max, value);
      }
    }
    values[k] = value;
  }
  const float row_max = BlockReduceMax(local_max);
  if (row_max == -CUDART_INF_F) {
#pragma unroll
    for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
      const int j = tid + k * stride;
      if (j < score_stride) prow[j] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stat[0] = 0.0f;
      stat[1] = 0.0f;
    }
    return;
  }

  float weights[kSoftmaxRowRegisters];
  float local_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
    const float weight = expf(values[k] - row_max);
    weights[k] = weight;
    local_sum += weight;
  }
  const float sum_exp = BlockReduceSum(local_sum);
  const float inv = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
#pragma unroll
  for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
    const int j = tid + k * stride;
    if (j < score_stride) prow[j] = ToComputeDev(weights[k] * inv);
  }
  if (tid == 0) {
    stat[0] = row_max;
    stat[1] = sum_exp;
  }
}

__global__ void AttentionSoftmaxBackwardKernel(
    const AttentionParams params, const ComputeType* __restrict__ scores,
    const float* __restrict__ stats, ComputeType* __restrict__ probs,
    ComputeType* __restrict__ dprobs) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int row = blockIdx.x;
  const int t = row % params.seq;
  const int h = (row / params.seq) % params.num_heads;
  const int b = row / (params.seq * params.num_heads);
  const long long qpos = static_cast<long long>(kv_len) - params.seq + t;
  const std::int64_t base =
      ScoreBase(params, b, h) +
      static_cast<std::int64_t>(t) * ScoreStrideOf(params);
  const ComputeType* srow = scores + base;
  ComputeType* prow = probs + base;
  ComputeType* drow = dprobs + base;
  const float* stat =
      stats +
      (static_cast<std::int64_t>(b) * params.num_heads + h) *
          (params.stats_row_stride > 0 ? params.stats_row_stride : params.seq) *
          2 +
      t * 2;
  const int tid = threadIdx.x;

  const float row_max = stat[0];
  const float sum_exp = stat[1];
  if (sum_exp <= 0.0f) {
    for (int j = tid; j < kv_len; j += blockDim.x) {
      prow[j] = ToComputeDev(0.0f);
      drow[j] = ToComputeDev(0.0f);
    }
    return;
  }
  const float inv = 1.0f / sum_exp;

  float local_wdp = 0.0f;
  for (int j = tid; j < kv_len; j += blockDim.x) {
    float pj = 0.0f;
    if (KeyAllowedDev(params, qpos, j)) {
      pj = expf(AsFloatDev(srow[j]) - row_max) * inv;
    }
    prow[j] = ToComputeDev(pj);
    local_wdp += pj * AsFloatDev(drow[j]);
  }
  const float weighted_dp = BlockReduceSum(local_wdp);
  for (int j = tid; j < kv_len; j += blockDim.x) {
    const float ds =
        KeyAllowedDev(params, qpos, j)
            ? AsFloatDev(prow[j]) * (AsFloatDev(drow[j]) - weighted_dp)
            : 0.0f;
    drow[j] = ToComputeDev(ds);
  }
}

// The fused backward: the row is read once for the scores and once for the
// incoming gradient, and both outputs are written from registers, instead of
// the same row being read back twice after it is written. The normalised weight
// is rounded once for storage, and the score gradient uses the unrounded
// weight, which is the more accurate of the two orders.
__global__ void AttentionSoftmaxBackwardFusedKernel(
    const AttentionParams params, const ComputeType* __restrict__ scores,
    const float* __restrict__ stats, ComputeType* __restrict__ probs,
    ComputeType* __restrict__ dprobs) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int row = blockIdx.x;
  const int t = row % params.seq;
  const int h = (row / params.seq) % params.num_heads;
  const int b = row / (params.seq * params.num_heads);
  const long long qpos = static_cast<long long>(kv_len) - params.seq + t;
  const std::int64_t base =
      ScoreBase(params, b, h) +
      static_cast<std::int64_t>(t) * ScoreStrideOf(params);
  const ComputeType* srow = scores + base;
  ComputeType* prow = probs + base;
  ComputeType* drow = dprobs + base;
  const float* stat =
      stats +
      (static_cast<std::int64_t>(b) * params.num_heads + h) *
          (params.stats_row_stride > 0 ? params.stats_row_stride : params.seq) *
          2 +
      t * 2;
  const int tid = threadIdx.x;
  const int stride = blockDim.x;

  const float row_max = stat[0];
  const float sum_exp = stat[1];
  if (sum_exp <= 0.0f) {
#pragma unroll
    for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
      const int j = tid + k * stride;
      if (j < kv_len) {
        prow[j] = ToComputeDev(0.0f);
        drow[j] = ToComputeDev(0.0f);
      }
    }
    return;
  }
  const float inv = 1.0f / sum_exp;

  float weights[kSoftmaxRowRegisters];
  float incoming[kSoftmaxRowRegisters];
  float local_weighted = 0.0f;
#pragma unroll
  for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
    const int j = tid + k * stride;
    float weight = 0.0f;
    float gradient = 0.0f;
    if (j < kv_len) {
      gradient = AsFloatDev(drow[j]);
      if (KeyAllowedDev(params, qpos, j)) {
        weight = expf(AsFloatDev(srow[j]) - row_max) * inv;
      }
    }
    weights[k] = weight;
    incoming[k] = gradient;
    local_weighted += weight * gradient;
  }
  const float weighted_dp = BlockReduceSum(local_weighted);
#pragma unroll
  for (int k = 0; k < kSoftmaxRowRegisters; ++k) {
    const int j = tid + k * stride;
    if (j < kv_len) {
      prow[j] = ToComputeDev(weights[k]);
      drow[j] = ToComputeDev(weights[k] * (incoming[k] - weighted_dp));
    }
  }
}

// The row is read once and written once when it fits in registers, so the fused
// pair takes the shape the training step runs; a longer row keeps the kernels
// that walk the row once per pass.
void LaunchSoftmaxForward(const AttentionParams& params,
                          const ComputeType* scores, ComputeType* probs,
                          float* stats, int rows) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int score_stride =
      params.score_stride > 0 ? params.score_stride : kv_len;
  if (FitsSoftmaxRegisters(score_stride)) {
    cuda_backend::Launch(AttentionSoftmaxForwardFusedKernel, dim3(rows),
                         dim3(kSoftmaxThreads), 0, params, scores, probs,
                         stats);
    return;
  }
  cuda_backend::Launch(AttentionSoftmaxForwardKernel, dim3(rows),
                       dim3(kSoftmaxThreads), 0, params, scores, probs, stats);
}

void LaunchSoftmaxBackward(const AttentionParams& params,
                           const ComputeType* scores, const float* stats,
                           ComputeType* probs, ComputeType* dprobs, int rows) {
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  if (FitsSoftmaxRegisters(kv_len)) {
    cuda_backend::Launch(AttentionSoftmaxBackwardFusedKernel, dim3(rows),
                         dim3(kSoftmaxThreads), 0, params, scores, stats, probs,
                         dprobs);
    return;
  }
  cuda_backend::Launch(AttentionSoftmaxBackwardKernel, dim3(rows),
                       dim3(kSoftmaxThreads), 0, params, scores, stats, probs,
                       dprobs);
}

// --- Head-layout transposes ------------------------------------------------

// `[batch, rows, kv_heads, dim]` -> `[batch, heads, rows, dim]`. Query head `h`
// reads the key/value head it shares, `KvHeadDev(h)`, so one call widens a
// grouped-query key or value buffer to the query head count, and the same call
// is the plain transpose when the two counts match. The widening is what lets a
// batched GEMM cover every head: the seam infers one per-batch stride for the
// whole call, and shared heads do not step at that stride.
__global__ void TransposeToHeadsKernel(long long total, int rows, int out_rows,
                                       int heads, int kv_heads, int dim,
                                       long long batch_stride_rows,
                                       long long pos_stride_rows,
                                       const ComputeType* __restrict__ in,
                                       ComputeType* __restrict__ out) {
  const long long i =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int d = i % dim;
  const int r = (i / dim) % out_rows;
  const int h = (i / (dim * out_rows)) % heads;
  const int b =
      static_cast<int>(i / (static_cast<long long>(dim) * out_rows * heads));
  if (r >= rows) {
    out[i] = ToComputeDev(0.0f);
    return;
  }
  const int kvh = KvHeadDev(h, heads, kv_heads);
  const long long source_row = static_cast<long long>(b) * batch_stride_rows +
                               static_cast<long long>(r) * pos_stride_rows;
  out[i] = in[(source_row * kv_heads + kvh) * dim + d];
}

// One 16-byte group of `ComputeType` values: four 32-bit words, aligned so the
// copy is one wide access. It is a plain aggregate rather than `uint4`, because
// the simulator compiles this same source as host C++ and its compatibility
// header carries no vector types.
// The two transposes move one 16-byte vector per thread instead of one element.
// Both sides of the copy are contiguous along `dim`, which is 64 or 128 on
// every shape that reaches the batched path, so a vector stays inside one row.
// A shape whose `dim` is not a multiple of the vector width, or a pointer that
// is not 16-byte aligned, takes the scalar kernel below; `kernels::Alloc`
// returns an aligned pointer, so the second condition costs one test.

// One block per `kTransposeThreads` entries, rounded up.
int Grid(long long entries) {
  return static_cast<int>((entries + kTransposeThreads - 1) /
                          kTransposeThreads);
}

bool VectorTranspose(int dim, const ComputeType* in, const ComputeType* out) {
  if (kVectorElems <= 1 || dim % kVectorElems != 0) return false;
  const std::uintptr_t bits = reinterpret_cast<std::uintptr_t>(in) |
                              reinterpret_cast<std::uintptr_t>(out);
  return bits % kVectorBytes == 0;
}

// One 16-byte group of `ComputeType` values, read from a vector and unpacked by
// a byte copy. A union of the vector and the elements would be the direct
// spelling, but `ComputeType` carries a defaulted constructor, so a union of
// the two has a deleted default constructor on a recent nvcc.

// `[batch, rows, kv_heads, dim]` -> `[batch, heads, rows, dim]`, one vector at
// a time. The output nests as head outside row, so the flat vector index
// decodes to `(b, h, r, vector)` in that order.
__global__ void TransposeToHeadsVectorKernel(
    long long vectors_per_row, long long total_vectors, int rows, int out_rows,
    int heads, int kv_heads, long long batch_stride_rows,
    long long pos_stride_rows, const ComputeVector* __restrict__ in,
    ComputeVector* __restrict__ out) {
  const long long v =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= total_vectors) return;
  const int vd = static_cast<int>(v % vectors_per_row);
  const long long row = v / vectors_per_row;
  const int r = static_cast<int>(row % out_rows);
  const long long bh = row / out_rows;
  const int h = static_cast<int>(bh % heads);
  const long long b = bh / heads;
  if (r >= rows) {
    out[v] = ComputeVector{};
    return;
  }
  const int kvh = KvHeadDev(h, heads, kv_heads);
  const long long source_row =
      b * batch_stride_rows + static_cast<long long>(r) * pos_stride_rows;
  const long long src = (source_row * kv_heads + kvh) * vectors_per_row + vd;
  out[v] = in[src];
}

// The fold of `TransposeFromHeadsKernel`, one vector at a time. The heads of a
// key/value group are summed in ascending order in fp32 and rounded once, which
// is the order the scalar kernel keeps.
__global__ void TransposeFromHeadsVectorKernel(
    long long vectors_per_row, long long total_vectors, int rows, int heads,
    int kv_heads, const ComputeVector* __restrict__ in,
    ComputeVector* __restrict__ out) {
  const long long v =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= total_vectors) return;
  const int vd = static_cast<int>(v % vectors_per_row);
  const long long row_head = v / vectors_per_row;
  const int kvh = static_cast<int>(row_head % kv_heads);
  const long long br = row_head / kv_heads;
  const int r = static_cast<int>(br % rows);
  const long long b = br / rows;
  const int group = heads / kv_heads > 0 ? heads / kv_heads : 1;
  const int first = kvh * group;
  const int last = kvh == kv_heads - 1 ? heads : (kvh + 1) * group;
  const long long base = (b * heads * rows + r) * vectors_per_row + vd;
  const long long stride = static_cast<long long>(rows) * vectors_per_row;
  float acc[kVectorElems];
  for (int j = 0; j < kVectorElems; ++j) acc[j] = 0.0f;
  for (int h = first; h < last; ++h) {
    ComputeType values[kVectorElems];
    std::memcpy(values, in + base + static_cast<long long>(h) * stride,
                kVectorBytes);
    for (int j = 0; j < kVectorElems; ++j) acc[j] += AsFloatDev(values[j]);
  }
  ComputeType folded[kVectorElems];
  for (int j = 0; j < kVectorElems; ++j) folded[j] = ToComputeDev(acc[j]);
  std::memcpy(out + v, folded, kVectorBytes);
}

void TransposeToHeads(int batch, int rows, int heads, int kv_heads, int dim,
                      const ComputeType* in, ComputeType* out,
                      long long batch_stride_rows = 0,
                      long long pos_stride_rows = 0, long long out_rows = 0) {
  const int out_row_count = out_rows > 0 ? static_cast<int>(out_rows) : rows;
  const long long total =
      static_cast<long long>(batch) * heads * out_row_count * dim;
  if (total <= 0) return;
  const long long batch_stride =
      batch_stride_rows > 0 ? batch_stride_rows : rows;
  const long long pos_stride = pos_stride_rows > 0 ? pos_stride_rows : 1;
  if (VectorTranspose(dim, in, out)) {
    const long long per_row = dim / kVectorElems;
    const long long vectors = total / kVectorElems;
    cuda_backend::Launch(TransposeToHeadsVectorKernel, dim3(Grid(vectors)),
                         dim3(kTransposeThreads), 0, per_row, vectors, rows,
                         out_row_count, heads, kv_heads, batch_stride,
                         pos_stride, reinterpret_cast<const ComputeVector*>(in),
                         reinterpret_cast<ComputeVector*>(out));
    return;
  }
  cuda_backend::Launch(TransposeToHeadsKernel, dim3(Grid(total)),
                       dim3(kTransposeThreads), 0, total, rows, out_row_count,
                       heads, kv_heads, dim, batch_stride, pos_stride, in, out);
}

// `[batch, heads, rows, dim]` -> `[batch, rows, kv_heads, dim]`, summing in
// float the query heads that share a key/value head. The backward computes one
// key and value gradient per query head, because that is what one batched call
// can write, and folds them here. `KvHeadDev` is the map the softmax kernels
// read, so the last key/value head also takes the heads that the map clamps
// onto it. With one head per key and value this is the plain transpose back.
__global__ void TransposeFromHeadsKernel(long long total, int rows, int heads,
                                         int kv_heads, int dim,
                                         const ComputeType* __restrict__ in,
                                         ComputeType* __restrict__ out) {
  const long long i =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int d = i % dim;
  const int r = (i / dim) % rows;
  const int kvh = (i / (dim * rows)) % kv_heads;
  const int b =
      static_cast<int>(i / (static_cast<long long>(dim) * rows * kv_heads));
  const int group = heads / kv_heads > 0 ? heads / kv_heads : 1;
  const int first = kvh * group;
  const int last = kvh == kv_heads - 1 ? heads : (kvh + 1) * group;
  const std::int64_t base = static_cast<std::int64_t>(b) * heads * rows * dim +
                            static_cast<std::int64_t>(r) * dim + d;
  const std::int64_t stride = static_cast<std::int64_t>(rows) * dim;
  float acc = 0.0f;
  for (int h = first; h < last; ++h) {
    acc += AsFloatDev(in[base + static_cast<std::int64_t>(h) * stride]);
  }
  // The model's buffer keeps the head innermost, so the write is not the read
  // order.
  const long long out_index =
      (static_cast<long long>(b) * rows + r) * kv_heads * dim +
      static_cast<long long>(kvh) * dim + d;
  out[out_index] = ToComputeDev(acc);
}

void TransposeFromHeads(int batch, int rows, int heads, int kv_heads, int dim,
                        const ComputeType* in, ComputeType* out) {
  const long long total = static_cast<long long>(batch) * kv_heads * rows * dim;
  if (total <= 0 || heads <= 0 || kv_heads <= 0) return;
  if (VectorTranspose(dim, in, out)) {
    const long long per_row = dim / kVectorElems;
    const long long vectors = total / kVectorElems;
    cuda_backend::Launch(TransposeFromHeadsVectorKernel, dim3(Grid(vectors)),
                         dim3(kTransposeThreads), 0, per_row, vectors, rows,
                         heads, kv_heads,
                         reinterpret_cast<const ComputeVector*>(in),
                         reinterpret_cast<ComputeVector*>(out));
    return;
  }
  cuda_backend::Launch(TransposeFromHeadsKernel, dim3(Grid(total)),
                       dim3(kTransposeThreads), 0, total, rows, heads, kv_heads,
                       dim, in, out);
}

// --- Fused tiled forward (windowed shapes) ---------------------------------

// The validated Phase 1 tile: `Br=32` query rows, `Bc=32` key/value rows staged
// per tile, 256 threads, two resident blocks per streaming multiprocessor. At
// `head_dim` 128 the key/value stage and the probability tile use 37,120 bytes,
// below the 48 KB dynamic shared-memory cap a launch has without a device
// attribute. section 6 and `backends/cuda/kernels/README.md`.
constexpr int kFusedThreads = 256;
constexpr int kFusedBr = 32;
constexpr int kFusedBc = 32;
constexpr int kFusedMinBlocks = 2;

// Owned output dimensions per lane. Together with the 32 warp lanes this caps
// `head_dim` at 128, the only shape the fused forward covers.
constexpr int kFusedDimsPerLane = 4;

// Warp-wide maximum over the 32 lanes. Every lane in the warp must reach the
// call; the result is broadcast back to every lane.
__device__ __forceinline__ float WarpMax(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  }
  return value;
}

// Warp-wide sum over the 32 lanes, mirroring WarpMax.
__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

// One key/value cache row for `(b, j, kvh)`.
__device__ __forceinline__ const ComputeType* DecodeKvRow(
    const AttentionParams& p, const ComputeType* base, int b, int j, int kvh,
    int kv_heads, int dim) {
  const std::int64_t pos_stride = KvPosStride(p);
  const std::int64_t batch_stride = KvBatchStride(p);
  return base + ((static_cast<std::int64_t>(b) * batch_stride +
                  static_cast<std::int64_t>(j) * pos_stride) *
                     kv_heads +
                 kvh) *
                    dim;
}

// --- Single-query cache decode forward ------------------------------------

// One block owns one `(batch, head)` pair for a decode step. The query row is
// one token, and the key/value history is read in place through the cache
// strides, so no full-history transpose or grouped-query widening runs. The
// score row and the partial output live in dynamic shared memory. All warps
// compute the key dot products, and the visible key range is split across
// groups of threads for the value product, which keeps the block resident and
// hides the long serial key loop.
__global__ void AttentionDecodeForwardKernel(const AttentionParams params,
                                             const ComputeType* __restrict__ q,
                                             const ComputeType* __restrict__ k,
                                             const ComputeType* __restrict__ v,
                                             ComputeType* __restrict__ out,
                                             float* __restrict__ stats) {
  extern __shared__ float shared[];
  float* scores = shared;
  const int row_index = blockIdx.x;
  const int heads = params.num_heads;
  const int b = row_index / heads;
  const int h = row_index % heads;
  const int kv_heads = KvHeadCountDev(params);
  const int kvh = KvHeadDev(h, heads, kv_heads);
  const int dim = params.head_dim;
  const int kv_len = KvLenOf(params);
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int dim_threads = DecodeDimThreads(dim);
  const int groups = blockDim.x / dim_threads;
  const std::int64_t qbase = (static_cast<std::int64_t>(b) * heads + h) * dim;
  const ComputeType* qrow = q + qbase;
  int j_begin = 0;
  int j_end = 0;
  DecodeWindowRange(params, kv_len, &j_begin, &j_end);

  for (int j = j_begin + warp; j < j_end; j += warps) {
    const ComputeType* krow = DecodeKvRow(params, k, b, j, kvh, kv_heads, dim);
    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      dot += AsFloatDev(qrow[d]) * AsFloatDev(krow[d]);
    }
    dot = WarpSum(dot);
    if (lane == 0) scores[j] = scale * dot;
  }
  __syncthreads();

  float local_max = -CUDART_INF_F;
  for (int j = j_begin + tid; j < j_end; j += blockDim.x) {
    local_max = fmaxf(local_max, scores[j]);
  }
  const float row_max = BlockReduceMax(local_max);
  const std::int64_t stat = static_cast<std::int64_t>(row_index) * 2;
  if (row_max == -CUDART_INF_F) {
    for (int d = tid; d < dim; d += blockDim.x) {
      out[qbase + d] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stats[stat] = 0.0f;
      stats[stat + 1] = 0.0f;
    }
    return;
  }

  float local_sum = 0.0f;
  for (int j = j_begin + tid; j < j_end; j += blockDim.x) {
    const float weight = expf(scores[j] - row_max);
    scores[j] = weight;
    local_sum += weight;
  }
  const float sum_exp = BlockReduceSum(local_sum);
  const float inv = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
  if (tid == 0) {
    stats[stat] = row_max;
    stats[stat + 1] = sum_exp;
  }

  float* partial = scores + kv_len;
  const int group = tid / dim_threads;
  const int owned = tid - group * dim_threads;
  if (owned < dim && group < groups) {
    const int visible = j_end - j_begin;
    const int chunk = (visible + groups - 1) / groups;
    const int start = j_begin + group * chunk;
    const int stop = start + chunk < j_end ? start + chunk : j_end;
    float acc = 0.0f;
    for (int j = start; j < stop; ++j) {
      const ComputeType* vrow =
          DecodeKvRow(params, v, b, j, kvh, kv_heads, dim);
      acc += scores[j] * AsFloatDev(vrow[owned]);
    }
    partial[group * dim + owned] = acc;
  }
  __syncthreads();
  if (tid < dim) {
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) acc += partial[g * dim + tid];
    out[qbase + tid] = ToComputeDev(acc * inv);
  }
}

void LaunchDecodeAttention(const AttentionParams& params, const ComputeType* q,
                           const ComputeType* k, const ComputeType* v,
                           ComputeType* out, float* stats) {
  const int kv_len = KvLenOf(params);
  const int dim = params.head_dim;
  const int dim_threads = DecodeDimThreads(dim);
  const int groups = DecodeThreadGroups(dim);
  const int threads = dim_threads * groups;
  const std::size_t shared =
      (static_cast<std::size_t>(kv_len) +
       static_cast<std::size_t>(groups) * static_cast<std::size_t>(dim)) *
      sizeof(float);
  const dim3 grid(static_cast<unsigned int>(params.batch * params.num_heads));
  cuda_backend::Launch(AttentionDecodeForwardKernel, grid, dim3(threads),
                       shared, params, q, k, v, out, stats);
}

// One block owns one `(batch, kv_head)` pair and all query heads in its group.
// Each key and value row is read once for the group. The score rows and value
// partials share one dynamic window.
template <int kMaxGroup>
__global__ void AttentionDecodeGroupedKernel(const AttentionParams params,
                                             const ComputeType* __restrict__ q,
                                             const ComputeType* __restrict__ k,
                                             const ComputeType* __restrict__ v,
                                             ComputeType* __restrict__ out,
                                             float* __restrict__ stats) {
  extern __shared__ float shared[];
  const int block = static_cast<int>(blockIdx.x);
  const int heads = params.num_heads;
  const int kv_heads = KvHeadCountDev(params);
  const int b = block / kv_heads;
  const int kvh = block % kv_heads;
  const int group = heads / kv_heads;
  const int first_h = kvh * group;
  const int dim = params.head_dim;
  const int kv_len = KvLenOf(params);
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int dim_threads = DecodeDimThreads(dim);
  const int thread_groups = static_cast<int>(blockDim.x) / dim_threads;
  int j_begin = 0;
  int j_end = 0;
  DecodeWindowRange(params, kv_len, &j_begin, &j_end);
  const int visible = j_end > j_begin ? j_end - j_begin : 0;
  float* scores = shared;
  float* partial = scores + group * visible;

  // Key phase: one key row feeds every query head in the group.
  for (int j = j_begin + warp; j < j_end; j += warps) {
    const ComputeType* krow = DecodeKvRow(params, k, b, j, kvh, kv_heads, dim);
    float dot[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) dot[g] = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      const float kv = AsFloatDev(krow[d]);
#pragma unroll
      for (int g = 0; g < kMaxGroup; ++g) {
        if (g < group) {
          const std::int64_t qbase =
              (static_cast<std::int64_t>(b) * heads + first_h + g) * dim;
          dot[g] += AsFloatDev(q[qbase + d]) * kv;
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        const float sum = WarpSum(dot[g]);
        if (lane == 0) scores[g * visible + (j - j_begin)] = scale * sum;
      }
    }
  }
  __syncthreads();

  // Softmax phase: one visible row per query head.
  float inv[kMaxGroup];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) inv[g] = 0.0f;
  for (int g = 0; g < group; ++g) {
    float* srow = scores + g * visible;
    float local_max = -CUDART_INF_F;
    for (int idx = tid; idx < visible; idx += blockDim.x) {
      local_max = fmaxf(local_max, srow[idx]);
    }
    const float row_max = BlockReduceMax(local_max);
    const int h = first_h + g;
    const std::int64_t stat = (static_cast<std::int64_t>(b) * heads + h) * 2;
    const std::int64_t qbase = (static_cast<std::int64_t>(b) * heads + h) * dim;
    if (row_max == -CUDART_INF_F) {
      for (int idx = tid; idx < visible; idx += blockDim.x) srow[idx] = 0.0f;
      for (int d = tid; d < dim; d += blockDim.x) {
        out[qbase + d] = ToComputeDev(0.0f);
      }
      if (tid == 0) {
        stats[stat] = 0.0f;
        stats[stat + 1] = 0.0f;
      }
      continue;
    }
    float local_sum = 0.0f;
    for (int idx = tid; idx < visible; idx += blockDim.x) {
      const float weight = expf(srow[idx] - row_max);
      srow[idx] = weight;
      local_sum += weight;
    }
    const float sum_exp = BlockReduceSum(local_sum);
    inv[g] = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
    if (tid == 0) {
      stats[stat] = row_max;
      stats[stat + 1] = sum_exp;
    }
  }
  __syncthreads();

  // Value phase: one value row feeds every query head in the group.
  const int vgroup = tid / dim_threads;
  const int owned = tid - vgroup * dim_threads;
  if (owned < dim && vgroup < thread_groups) {
    const int chunk = (visible + thread_groups - 1) / thread_groups;
    const int start = j_begin + vgroup * chunk;
    const int stop = start + chunk < j_end ? start + chunk : j_end;
    float acc[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) acc[g] = 0.0f;
    for (int j = start; j < stop; ++j) {
      const ComputeType* vrow =
          DecodeKvRow(params, v, b, j, kvh, kv_heads, dim);
      const float vv = AsFloatDev(vrow[owned]);
#pragma unroll
      for (int g = 0; g < kMaxGroup; ++g) {
        if (g < group) {
          acc[g] += scores[g * visible + (j - j_begin)] * vv;
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        partial[g * thread_groups * dim + vgroup * dim + owned] = acc[g];
      }
    }
  }
  __syncthreads();
  if (tid < dim) {
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g >= group) continue;
      float acc = 0.0f;
      for (int grp = 0; grp < thread_groups; ++grp) {
        acc += partial[g * thread_groups * dim + grp * dim + tid];
      }
      const int h = first_h + g;
      const std::int64_t qbase =
          (static_cast<std::int64_t>(b) * heads + h) * dim;
      out[qbase + tid] = ToComputeDev(acc * inv[g]);
    }
  }
}

float* DecodeScratchBuffer(std::size_t floats) {
  thread_local float* buffer = nullptr;
  thread_local std::size_t capacity = 0;
  if (floats > capacity) {
    if (buffer != nullptr) Free(buffer);
    buffer = static_cast<float*>(Alloc(floats * sizeof(float)));
    capacity = floats;
  }
  return buffer;
}

// One block owns one key range for one `(batch, kv_head)` pair. It writes the
// local softmax state and unnormalized value sum; the combine kernel joins the
// ranges.
template <int kMaxGroup>
__global__ void AttentionDecodeGroupedSplitKernel(
    const AttentionParams params, int splits, const ComputeType* __restrict__ q,
    const ComputeType* __restrict__ k, const ComputeType* __restrict__ v,
    float* __restrict__ partial_stats, float* __restrict__ partial_out) {
  extern __shared__ float shared[];
  const int block = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int heads = params.num_heads;
  const int kv_heads = KvHeadCountDev(params);
  const int b = block / kv_heads;
  const int kvh = block % kv_heads;
  const int group = heads / kv_heads;
  const int first_h = kvh * group;
  const int dim = params.head_dim;
  const int kv_len = KvLenOf(params);
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int dim_threads = DecodeDimThreads(dim);
  const int thread_groups = static_cast<int>(blockDim.x) / dim_threads;
  int j_begin = 0;
  int j_end = 0;
  DecodeWindowRange(params, kv_len, &j_begin, &j_end);
  const int visible = j_end > j_begin ? j_end - j_begin : 0;
  const int span = (visible + splits - 1) / splits;
  const int rel_begin = split * span;
  int rel_end = rel_begin + span;
  if (rel_end > visible) rel_end = visible;
  const int block_visible = rel_end > rel_begin ? rel_end - rel_begin : 0;
  const int seg_begin = j_begin + rel_begin;
  const int seg_end = j_begin + rel_end;
  const int slot_base = (block * splits + split) * group;
  if (block_visible <= 0) {
    if (tid < group) {
      partial_stats[(slot_base + tid) * 2] = -CUDART_INF_F;
      partial_stats[(slot_base + tid) * 2 + 1] = 0.0f;
    }
    for (int idx = tid; idx < group * dim; idx += blockDim.x) {
      partial_out[slot_base * dim + idx] = 0.0f;
    }
    return;
  }
  float* scores = shared;
  float* partial = scores + group * block_visible;

  for (int j = seg_begin + warp; j < seg_end; j += warps) {
    const ComputeType* krow = DecodeKvRow(params, k, b, j, kvh, kv_heads, dim);
    float dot[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) dot[g] = 0.0f;
    for (int d = lane; d < dim; d += 32) {
      const float kv = AsFloatDev(krow[d]);
#pragma unroll
      for (int g = 0; g < kMaxGroup; ++g) {
        if (g < group) {
          const std::int64_t qbase =
              (static_cast<std::int64_t>(b) * heads + first_h + g) * dim;
          dot[g] += AsFloatDev(q[qbase + d]) * kv;
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        const float sum = WarpSum(dot[g]);
        if (lane == 0) {
          scores[g * block_visible + (j - seg_begin)] = scale * sum;
        }
      }
    }
  }
  __syncthreads();

  for (int g = 0; g < group; ++g) {
    float* srow = scores + g * block_visible;
    float local_max = -CUDART_INF_F;
    for (int idx = tid; idx < block_visible; idx += blockDim.x) {
      local_max = fmaxf(local_max, srow[idx]);
    }
    const float row_max = BlockReduceMax(local_max);
    if (row_max == -CUDART_INF_F) {
      for (int idx = tid; idx < block_visible; idx += blockDim.x) {
        srow[idx] = 0.0f;
      }
      if (tid == 0) {
        partial_stats[(slot_base + g) * 2] = -CUDART_INF_F;
        partial_stats[(slot_base + g) * 2 + 1] = 0.0f;
      }
      continue;
    }
    float local_sum = 0.0f;
    for (int idx = tid; idx < block_visible; idx += blockDim.x) {
      const float weight = expf(srow[idx] - row_max);
      srow[idx] = weight;
      local_sum += weight;
    }
    const float sum_exp = BlockReduceSum(local_sum);
    if (tid == 0) {
      partial_stats[(slot_base + g) * 2] = row_max;
      partial_stats[(slot_base + g) * 2 + 1] = sum_exp;
    }
  }
  __syncthreads();

  const int vgroup = tid / dim_threads;
  const int owned = tid - vgroup * dim_threads;
  if (owned < dim && vgroup < thread_groups) {
    const int chunk = (block_visible + thread_groups - 1) / thread_groups;
    const int start = seg_begin + vgroup * chunk;
    const int stop = start + chunk < seg_end ? start + chunk : seg_end;
    float acc[kMaxGroup];
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) acc[g] = 0.0f;
    for (int j = start; j < stop; ++j) {
      const ComputeType* vrow =
          DecodeKvRow(params, v, b, j, kvh, kv_heads, dim);
      const float vv = AsFloatDev(vrow[owned]);
#pragma unroll
      for (int g = 0; g < kMaxGroup; ++g) {
        if (g < group) {
          acc[g] += scores[g * block_visible + (j - seg_begin)] * vv;
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        partial[g * thread_groups * dim + vgroup * dim + owned] = acc[g];
      }
    }
  }
  __syncthreads();
  if (tid < dim) {
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g >= group) continue;
      float acc = 0.0f;
      for (int grp = 0; grp < thread_groups; ++grp) {
        acc += partial[g * thread_groups * dim + grp * dim + tid];
      }
      partial_out[(slot_base + g) * dim + tid] = acc;
    }
  }
}

__global__ void AttentionDecodeGroupedCombineKernel(
    const AttentionParams params, int splits,
    const float* __restrict__ partial_stats,
    const float* __restrict__ partial_out, ComputeType* __restrict__ out,
    float* __restrict__ stats) {
  const int row = static_cast<int>(blockIdx.x);
  const int heads = params.num_heads;
  const int kv_heads = KvHeadCountDev(params);
  const int group = heads / kv_heads;
  const int b = row / heads;
  const int h = row % heads;
  const int kvh = h / group;
  const int g = h - kvh * group;
  const int dim = params.head_dim;
  const int block_flat = b * kv_heads + kvh;
  const int tid = static_cast<int>(threadIdx.x);
  const std::int64_t stat = static_cast<std::int64_t>(row) * 2;
  const std::int64_t qbase = static_cast<std::int64_t>(row) * dim;
  float global_max = -CUDART_INF_F;
  for (int s = 0; s < splits; ++s) {
    const int slot = (block_flat * splits + s) * group + g;
    global_max = fmaxf(global_max, partial_stats[slot * 2]);
  }
  if (global_max == -CUDART_INF_F) {
    for (int d = tid; d < dim; d += blockDim.x) {
      out[qbase + d] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stats[stat] = 0.0f;
      stats[stat + 1] = 0.0f;
    }
    return;
  }
  float global_sum = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const int slot = (block_flat * splits + s) * group + g;
    const float local_max = partial_stats[slot * 2];
    const float local_sum = partial_stats[slot * 2 + 1];
    if (local_sum > 0.0f && local_max != -CUDART_INF_F) {
      global_sum += local_sum * expf(local_max - global_max);
    }
  }
  if (global_sum <= 0.0f) {
    for (int d = tid; d < dim; d += blockDim.x) {
      out[qbase + d] = ToComputeDev(0.0f);
    }
    if (tid == 0) {
      stats[stat] = 0.0f;
      stats[stat + 1] = 0.0f;
    }
    return;
  }
  if (tid == 0) {
    stats[stat] = global_max;
    stats[stat + 1] = global_sum;
  }
  const float inv = 1.0f / global_sum;
  for (int d = tid; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const int slot = (block_flat * splits + s) * group + g;
      const float local_max = partial_stats[slot * 2];
      if (local_max == -CUDART_INF_F) continue;
      acc += partial_out[slot * dim + d] * expf(local_max - global_max);
    }
    out[qbase + d] = ToComputeDev(acc * inv);
  }
}

template <int kMaxGroup>
void LaunchDecodeGroupedTyped(const AttentionParams& params, int splits,
                              const ComputeType* q, const ComputeType* k,
                              const ComputeType* v, ComputeType* out,
                              float* stats, int grid_blocks, int threads,
                              std::size_t shared, float* partial_stats,
                              float* partial_out) {
  if (splits <= 1) {
    cuda_backend::Launch(AttentionDecodeGroupedKernel<kMaxGroup>,
                         dim3(static_cast<unsigned int>(grid_blocks)),
                         dim3(threads), shared, params, q, k, v, out, stats);
    return;
  }
  cuda_backend::Launch(AttentionDecodeGroupedSplitKernel<kMaxGroup>,
                       dim3(static_cast<unsigned int>(grid_blocks),
                            static_cast<unsigned int>(splits)),
                       dim3(threads), shared, params, splits, q, k, v,
                       partial_stats, partial_out);
  cuda_backend::Launch(
      AttentionDecodeGroupedCombineKernel,
      dim3(static_cast<unsigned int>(params.batch * params.num_heads)),
      dim3(DecodeDimThreads(params.head_dim)), 0, params, splits, partial_stats,
      partial_out, out, stats);
}

void LaunchDecodeAttentionGrouped(const AttentionParams& params,
                                  const ComputeType* q, const ComputeType* k,
                                  const ComputeType* v, ComputeType* out,
                                  float* stats, int group, int splits) {
  const int kv_len = KvLenOf(params);
  const int kv_heads = KvHeadCountDev(params);
  const int dim = params.head_dim;
  const int dim_threads = DecodeDimThreads(dim);
  const int thread_groups = DecodeThreadGroups(dim);
  const int threads = dim_threads * thread_groups;
  const int visible = DecodeVisibleSpan(params, kv_len);
  const int span = (visible + splits - 1) / splits;
  const std::size_t shared =
      (static_cast<std::size_t>(group) * static_cast<std::size_t>(span) +
       static_cast<std::size_t>(group) *
           static_cast<std::size_t>(thread_groups) *
           static_cast<std::size_t>(dim)) *
      sizeof(float);
  const int grid_blocks = params.batch * kv_heads;
  float* partial_stats = nullptr;
  float* partial_out = nullptr;
  if (splits > 1) {
    const std::size_t total_blocks = static_cast<std::size_t>(grid_blocks) *
                                     static_cast<std::size_t>(splits);
    const std::size_t stats_count =
        total_blocks * static_cast<std::size_t>(group) * 2;
    const std::size_t out_count = total_blocks *
                                  static_cast<std::size_t>(group) *
                                  static_cast<std::size_t>(dim);
    float* scratch = DecodeScratchBuffer(stats_count + out_count);
    partial_stats = scratch;
    partial_out = scratch + stats_count;
  }
  if (group <= 2) {
    LaunchDecodeGroupedTyped<2>(params, splits, q, k, v, out, stats,
                                grid_blocks, threads, shared, partial_stats,
                                partial_out);
  } else if (group <= 4) {
    LaunchDecodeGroupedTyped<4>(params, splits, q, k, v, out, stats,
                                grid_blocks, threads, shared, partial_stats,
                                partial_out);
  } else {
    LaunchDecodeGroupedTyped<8>(params, splits, q, k, v, out, stats,
                                grid_blocks, threads, shared, partial_stats,
                                partial_out);
  }
}

// One thread block owns `kFusedBr` query rows for one `(batch, head)` pair. The
// warp `w` owns rows `t0 + w * kRowsPerWarp ..`; within a warp, lane `l` scores
// the key `j0 + sub*32 + l` for each 32-key sub-tile `sub` and owns output
// dimensions `l, l + 32, ...`.
//
// The running row maximum, the running denominator, and the output accumulator
// live in registers, so a fully masked key tile is skipped without touching
// them. The exponentials use `expf` to match the CPU reference.
__global__ void __launch_bounds__(kFusedThreads, kFusedMinBlocks)
    FusedAttentionForwardKernel(const AttentionParams params,
                                const ComputeType* __restrict__ q,
                                const ComputeType* __restrict__ k,
                                const ComputeType* __restrict__ v,
                                ComputeType* __restrict__ out,
                                float* __restrict__ stats) {
  constexpr int kWarps = kFusedThreads / 32;       // warps per block
  constexpr int kRowsPerWarp = kFusedBr / kWarps;  // query rows per warp
  constexpr int kSubTiles = kFusedBc / 32;         // 32-key sub-tiles per tile

  const int dim = params.head_dim;
  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_len = params.kv_len > 0 ? params.kv_len : seq;
  const int kv_heads = KvHeadCountDev(params);
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));

  const int t0 = blockIdx.x * kFusedBr;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int kvh = KvHeadDev(h, heads, params.num_kv_heads);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Shared memory: the key tile, the value tile, and the probability tile for
  // the current key tile. The key/value rows are padded by one element so the
  // strided per-lane reads hit distinct banks. The raw buffer is typed double
  // so it is 8-byte aligned.
  extern __shared__ double shared_raw[];
  ComputeType* ks = reinterpret_cast<ComputeType*>(shared_raw);
  const int kv_stride = dim + 1;
  ComputeType* vs = ks + kFusedBc * kv_stride;
  float* ps = reinterpret_cast<float*>(vs + kFusedBc * kv_stride);

  // Per-lane online-softmax state for the rows this warp owns.
  float row_max[kRowsPerWarp];
  float row_sum[kRowsPerWarp];
  float o_acc[kRowsPerWarp][kFusedDimsPerLane];
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    row_max[i] = -CUDART_INF_F;
    row_sum[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < kFusedDimsPerLane; ++c) o_acc[i][c] = 0.0f;
  }

  const int qpos_min = kv_len - seq + t0;
  const int qpos_max = qpos_min + kFusedBr - 1;
  const int num_key_tiles = (kv_len + kFusedBc - 1) / kFusedBc;

  for (int tile = 0; tile < num_key_tiles; ++tile) {
    const int j0 = tile * kFusedBc;

    // Skip a key tile that is entirely masked for every query row in the
    // block. This turns the sliding window into saved work rather than a mask
    // applied after a dense product. The conditions are conservative: they
    // only skip a tile that is provably invisible to all rows.
    if (params.causal && j0 > qpos_max) continue;
    if (params.window_left >= 0 &&
        j0 + kFusedBc - 1 < qpos_min - params.window_left) {
      continue;
    }
    if (params.window_right >= 0 && j0 > qpos_max + params.window_right) {
      continue;
    }

    // Stage the key and value tile. The global read follows the row-major
    // layout and coalesces; the padded shared write keeps the banks balanced.
    for (int idx = tid; idx < kFusedBc * dim; idx += kFusedThreads) {
      const int jr = idx / dim;
      const int d = idx - jr * dim;
      const int j = j0 + jr;
      float key_value = 0.0f;
      float value_value = 0.0f;
      if (j < kv_len) {
        const std::size_t offset =
            (static_cast<std::size_t>(b) * kv_len + j) *
                (static_cast<std::size_t>(kv_heads) * dim) +
            static_cast<std::size_t>(kvh) * dim + d;
        key_value = AsFloatDev(k[offset]);
        value_value = AsFloatDev(v[offset]);
      }
      ks[jr * kv_stride + d] = ToComputeDev(key_value);
      vs[jr * kv_stride + d] = ToComputeDev(value_value);
    }
    __syncthreads();

    // Process the tile one 32-key sub-tile at a time so the online-softmax
    // state and the register block stay fixed for every `kBc`.
#pragma unroll
    for (int sub = 0; sub < kSubTiles; ++sub) {
      const int jsub = j0 + sub * 32;

      // QK^T and the causal/window mask. Each lane scores its own key for the
      // rows the warp owns; the head-dimension dot product stays inside the
      // lane and needs no cross-lane reduction. The key element is loaded once
      // and reused across the rows.
      float s_reg[kRowsPerWarp];
      float tile_max[kRowsPerWarp];
      {
        const ComputeType* qrows[kRowsPerWarp];
        bool valid[kRowsPerWarp];
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) {
          const int r = warp * kRowsPerWarp + i;
          const int tq = t0 + r;
          valid[i] = tq < seq;
          // An invalid row points at the base so the dot stays in bounds; its
          // score is discarded below.
          qrows[i] =
              valid[i]
                  ? q + ((static_cast<std::size_t>(b) * seq + tq) * heads + h) *
                            dim
                  : q;
        }
        float dot[kRowsPerWarp];
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) dot[i] = 0.0f;
        const long long jabs = jsub + lane;
        if (jabs < kv_len) {
          const ComputeType* krow = ks + (sub * 32 + lane) * kv_stride;
#pragma unroll 4
          for (int d = 0; d < dim; ++d) {
            const float key_value = AsFloatDev(krow[d]);
#pragma unroll
            for (int i = 0; i < kRowsPerWarp; ++i) {
              dot[i] += AsFloatDev(qrows[i][d]) * key_value;
            }
          }
        }
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) {
          const int tq = t0 + warp * kRowsPerWarp + i;
          const long long qpos = static_cast<long long>(kv_len) - seq + tq;
          float score = -CUDART_INF_F;
          if (valid[i] && jabs < kv_len && KeyAllowedDev(params, qpos, jabs)) {
            score = scale * dot[i];
          }
          s_reg[i] = score;
          tile_max[i] = WarpMax(score);
        }
      }

      // Online-softmax update. `alpha` rescales the running denominator and
      // the output accumulator onto the new maximum. A row with no visible key
      // in this sub-tile keeps its state: alpha is one and the new sum is zero.
      float alpha[kRowsPerWarp];
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; ++i) {
        const float previous = row_max[i];
        const float tile = tile_max[i];
        if (tile == -CUDART_INF_F) {
          alpha[i] = 1.0f;
        } else {
          const float updated = fmaxf(previous, tile);
          row_max[i] = updated;
          alpha[i] =
              (previous == -CUDART_INF_F) ? 0.0f : expf(previous - updated);
        }
      }

      // P = exp(S - row_max). The warp sum over the lanes is the sub-tile sum,
      // which the running denominator absorbs with the same rescale.
      float p_reg[kRowsPerWarp];
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; ++i) {
        float p = 0.0f;
        if (tile_max[i] != -CUDART_INF_F) {
          p = expf(s_reg[i] - row_max[i]);
        }
        p_reg[i] = p;
        row_sum[i] = alpha[i] * row_sum[i] + WarpSum(p);
      }

      // Publish P and rescale the output accumulator.
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; ++i) {
#pragma unroll
        for (int c = 0; c < kFusedDimsPerLane; ++c) o_acc[i][c] *= alpha[i];
        ps[(warp * kRowsPerWarp + i) * kFusedBc + sub * 32 + lane] = p_reg[i];
      }
      __syncthreads();

      // O += P V for this sub-tile. Every lane reads every key through the
      // shared probability tile, so each owned output dimension is a private
      // accumulation and needs no cross-lane reduction. The value element is
      // loaded once and reused across the rows.
#pragma unroll 4
      for (int jr = sub * 32; jr < sub * 32 + 32; ++jr) {
        const ComputeType* vrow = vs + jr * kv_stride;
        float value_value[kFusedDimsPerLane];
#pragma unroll
        for (int c = 0; c < kFusedDimsPerLane; ++c) {
          const int d = lane + 32 * c;
          value_value[c] = (d < dim) ? AsFloatDev(vrow[d]) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) {
          const float p = ps[(warp * kRowsPerWarp + i) * kFusedBc + jr];
#pragma unroll
          for (int c = 0; c < kFusedDimsPerLane; ++c) {
            o_acc[i][c] += p * value_value[c];
          }
        }
      }
      __syncthreads();
    }
  }

  // Normalize the online accumulator, then write the output and the saved
  // softmax statistics. A row with an empty window (zero denominator) writes a
  // zero row and the (0, 0) statistic pair, matching the reference contract.
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int r = warp * kRowsPerWarp + i;
    const int tq = t0 + r;
    if (tq >= seq) continue;
    const std::size_t out_base =
        ((static_cast<std::size_t>(b) * seq + tq) * heads + h) * dim;
    const std::size_t stat_base =
        ((static_cast<std::size_t>(b) * heads + h) * seq + tq) * 2;
    if (row_sum[i] <= 0.0f) {
#pragma unroll
      for (int c = 0; c < kFusedDimsPerLane; ++c) {
        const int d = lane + 32 * c;
        if (d < dim) out[out_base + d] = ToComputeDev(0.0f);
      }
      if (lane == 0) {
        stats[stat_base] = 0.0f;
        stats[stat_base + 1] = 0.0f;
      }
    } else {
      const float inverse = 1.0f / row_sum[i];
#pragma unroll
      for (int c = 0; c < kFusedDimsPerLane; ++c) {
        const int d = lane + 32 * c;
        if (d < dim) out[out_base + d] = ToComputeDev(o_acc[i][c] * inverse);
      }
      if (lane == 0) {
        stats[stat_base] = row_max[i];
        stats[stat_base + 1] = row_sum[i];
      }
    }
  }
}

// Launches the fused forward. The dispatch predicate already bounds the shape
// to `head_dim` 128, where the shared-memory tile fits.
void LaunchFusedAttention(const AttentionParams& params, const ComputeType* q,
                          const ComputeType* k, const ComputeType* v,
                          ComputeType* out, float* stats) {
  const std::size_t kv_stride = static_cast<std::size_t>(params.head_dim) + 1;
  const std::size_t shared_bytes =
      (2 * kFusedBc * kv_stride) * sizeof(ComputeType) +
      (kFusedBr * kFusedBc) * sizeof(float);
  const int query_tiles = (params.seq + kFusedBr - 1) / kFusedBr;
  const dim3 grid(query_tiles, params.num_heads, params.batch);
  const dim3 block(kFusedThreads);
  cuda_backend::Launch(FusedAttentionForwardKernel, grid, block, shared_bytes,
                       params, q, k, v, out, stats);
}

}  // namespace

void AttentionBenchSoftmaxForward(const AttentionParams& params,
                                  const ComputeType* scores, ComputeType* probs,
                                  float* stats) {
  const int rows = params.batch * params.num_heads * params.seq;
  if (rows <= 0) return;
  LaunchSoftmaxForward(params, scores, probs, stats, rows);
}

void AttentionBenchSoftmaxBackward(const AttentionParams& params,
                                   const ComputeType* scores,
                                   const float* stats, ComputeType* probs,
                                   ComputeType* dprobs) {
  const int rows = params.batch * params.num_heads * params.seq;
  if (rows <= 0) return;
  LaunchSoftmaxBackward(params, scores, stats, probs, dprobs, rows);
}

void AttentionBenchTransposeToHeads(int batch, int rows, int heads,
                                    int kv_heads, int dim,
                                    const ComputeType* in, ComputeType* out) {
  TransposeToHeads(batch, rows, heads, kv_heads, dim, in, out);
}

void AttentionBenchTransposeFromHeads(int batch, int rows, int heads,
                                      int kv_heads, int dim,
                                      const ComputeType* in, ComputeType* out) {
  TransposeFromHeads(batch, rows, heads, kv_heads, dim, in, out);
}

void AttentionForward(const AttentionParams& params, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats) {
  if (params.batch <= 0 || params.seq <= 0 || params.num_heads <= 0 ||
      params.head_dim <= 0) {
    return;
  }
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  if (kv_len <= 0) return;
  // The forward arm. A shipped run takes the Hopper tile where the GPU and the
  // shape take it and the batched decomposition everywhere else, so one GPU's
  // forward is one fused tile and one fallback. `kCublas` names the baseline,
  // which is that same decomposition.
  const AttentionArm arm = NamedAttentionArm();
  if (UseHopperAttention(params)) {
    LaunchHopperAttention(params, q, k, v, out, stats);
    return;
  }
  if (arm != AttentionArm::kCublas && DecodeAttentionCovers(params, kv_len)) {
    const int splits = DecodeGroupedAttentionSplits(
        params, kv_len, cuda_backend::MultiprocessorCount());
    if (splits > 0) {
      const int kv_heads = KvHeadCountDev(params);
      LaunchDecodeAttentionGrouped(params, q, k, v, out, stats,
                                   params.num_heads / kv_heads, splits);
    } else {
      LaunchDecodeAttention(params, q, k, v, out, stats);
    }
    return;
  }
  if (arm == AttentionArm::kAuto && FusedAttentionFp32Covers(params)) {
    LaunchFusedAttention(params, q, k, v, out, stats);
    return;
  }
  const int heads = params.num_heads;
  const int dim = params.head_dim;
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));
  // The score row is padded to a multiple of sixteen elements: the warpgroup
  // GEMM's contraction atom requires `k` a multiple of sixteen and its
  // leading dimension a multiple of eight, so a decode step at any context
  // length uses the one device GEMM path. The padded columns hold zero
  // probabilities and zero key/value rows.
  const int score_stride =
      params.score_stride > 0 ? params.score_stride : ((kv_len + 15) / 16) * 16;
  const std::size_t matrix = static_cast<std::size_t>(params.batch) * heads *
                             params.seq * score_stride;
  ComputeType* scores = CachedBuffer(0, 3 * matrix);
  ComputeType* probs = scores + matrix;
  const int rows = params.batch * heads * params.seq;
  const long long kv_pos_stride = KvPosStride(params);
  const long long kv_batch_stride = KvBatchStride(params);
  AttentionParams score_params = params;
  score_params.score_stride = score_stride;

  // One batched call per GEMM, at every head count. Grouped-query attention
  // widens its key and value heads to the query head count first, so the
  // per-batch stride is uniform across the batch and one call still owns the
  // whole output: no two batches write the same element.
  const int kv_heads = KvHeadCountDev(params);
  const std::size_t q_elems =
      static_cast<std::size_t>(params.batch) * heads * params.seq * dim;
  const std::size_t k_elems =
      static_cast<std::size_t>(params.batch) * heads * score_stride * dim;
  // The query takes no scratch when the caller passes it head-major: the
  // batched products read that layout already.
  const bool q_heads = params.q_head_major;
  ComputeType* head =
      CachedBuffer(1, (q_heads ? 0 : q_elems) + 2 * k_elems + q_elems);
  HeadCursor cursor(head);
  const ComputeType* qT = q_heads ? q : cursor.Take(q_elems);
  ComputeType* kT = cursor.Take(k_elems);
  ComputeType* vT = cursor.Take(k_elems);
  ComputeType* outT = cursor.Take(q_elems);
  if (!q_heads) {
    TransposeToHeads(params.batch, params.seq, heads, heads, dim, q, head);
  }
  TransposeToHeads(params.batch, kv_len, heads, kv_heads, dim, k, kT,
                   kv_batch_stride, kv_pos_stride, score_stride);
  TransposeToHeads(params.batch, kv_len, heads, kv_heads, dim, v, vT,
                   kv_batch_stride, kv_pos_stride, score_stride);

  const int batch_heads = params.batch * heads;
  BatchedGemmStrided(params.seq, kv_len, dim, batch_heads, scale, 0.0f,
                     /*transpose_a=*/false, /*transpose_b=*/true, qT, kT,
                     scores, /*lda=*/dim,
                     static_cast<std::int64_t>(params.seq) * dim,
                     /*ldb=*/dim, static_cast<std::int64_t>(score_stride) * dim,
                     /*ldc=*/score_stride,
                     static_cast<std::int64_t>(params.seq) * score_stride);
  LaunchSoftmaxForward(score_params, scores, probs, stats, rows);
  BatchedGemmStrided(params.seq, dim, score_stride, batch_heads, 1.0f, 0.0f,
                     /*transpose_a=*/false, /*transpose_b=*/false, probs, vT,
                     outT, /*lda=*/score_stride,
                     static_cast<std::int64_t>(params.seq) * score_stride,
                     /*ldb=*/dim, static_cast<std::int64_t>(score_stride) * dim,
                     /*ldc=*/dim, static_cast<std::int64_t>(params.seq) * dim);
  TransposeFromHeads(params.batch, params.seq, heads, heads, dim, outT, out);
}

// True when the backward can run the banded query-block schedule. The fused
// windowed forward already skips masked tiles; this is its backward partner.
// It covers both multi-head and grouped-query attention.
bool UseWindowedBackward(const AttentionParams& p) {
  if (!p.causal || p.window_left <= 0 || p.window_right != 0) return false;
  if (p.kv_len > 0 && p.kv_len != p.seq) return false;
  // A window that spans the whole sequence is the dense case.
  return p.seq > p.window_left;
}

// The windowed backward: a banded loop over query blocks. Each block scores
// `Bq` queries against the `Bq + window` keys that any query in the block can,
// so the dense `seq x seq` score matrix is never built. Adjacent blocks share
// keys, so `dK`/`dV` accumulate over the zeroed buffers. The saved forward
// statistics are shared through `stats_row_stride` and the query offset.
//
// Every product is one batched call over `batch * heads`, which needs the
// operands in head-major order and, for grouped-query attention, needs the key
// and value heads widened to the query head count first. The fold at the end
// then sums the heads that share a key or value head, the same way the dense
// backward does.
void AttentionBackwardWindowed(const AttentionParams& params,
                               const ComputeType* q, const ComputeType* k,
                               const ComputeType* v, const float* stats,
                               const ComputeType* dout, ComputeType* dq,
                               ComputeType* dk, ComputeType* dv) {
  const int batch = params.batch;
  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_heads = KvHeadCountDev(params);
  const int dim = params.head_dim;
  const int window = params.window_left;
  const int Bq = window;
  const int batch_heads = batch * heads;
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));

  const std::size_t q_elems =
      static_cast<std::size_t>(batch) * heads * seq * dim;
  // Seven transposed head buffers: q, k, v, dout, dq, dk, dv. The query and
  // its gradient take the caller's buffers when they are head-major, so five
  // remain here.
  const bool q_heads = params.q_head_major;
  ComputeType* head = CachedBuffer(1, (q_heads ? 5 : 7) * q_elems);
  HeadCursor cursor(head);
  const ComputeType* qT = q_heads ? q : cursor.Take(q_elems);
  ComputeType* kT = cursor.Take(q_elems);
  ComputeType* vT = cursor.Take(q_elems);
  ComputeType* doutT = cursor.Take(q_elems);
  ComputeType* dqT = q_heads ? dq : cursor.Take(q_elems);
  ComputeType* dkT = cursor.Take(q_elems);
  ComputeType* dvT = cursor.Take(q_elems);
  if (!q_heads) {
    TransposeToHeads(batch, seq, heads, heads, dim, q, head);
  }
  TransposeToHeads(batch, seq, heads, kv_heads, dim, k, kT);
  TransposeToHeads(batch, seq, heads, kv_heads, dim, v, vT);
  TransposeToHeads(batch, seq, heads, heads, dim, dout, doutT);
  Memset(dqT, 0, q_elems * sizeof(ComputeType));
  Memset(dkT, 0, q_elems * sizeof(ComputeType));
  Memset(dvT, 0, q_elems * sizeof(ComputeType));

  // One block's score scratch: `[batch*heads, Bq, key_max]`, indexed through
  // `ScoreBase` as `[batch*heads, q_len, k_len]`.
  const int key_max = window + Bq;
  const std::size_t block_matrix =
      static_cast<std::size_t>(batch_heads) * Bq * key_max;
  ComputeType* scores = CachedBuffer(0, 3 * block_matrix);
  ComputeType* probs = scores + block_matrix;
  ComputeType* dprobs = probs + block_matrix;

  const std::int64_t head_stride =
      static_cast<std::int64_t>(seq) * dim;  // per (b, h) head buffer stride

  for (int q0 = 0; q0 < seq; q0 += Bq) {
    const int q_len = std::min(Bq, seq - q0);
    const int k0 = std::max(0, q0 - window);
    const int k_len = std::min(seq, q0 + q_len) - k0;
    const std::int64_t block_stride = static_cast<std::int64_t>(q_len) * k_len;

    // scores = Q K^T * scale; dP = dOut V^T.
    BatchedGemmStrided(q_len, k_len, dim, batch_heads, scale, 0.0f,
                       /*transpose_a=*/false, /*transpose_b=*/true,
                       qT + static_cast<std::int64_t>(q0) * dim,
                       kT + static_cast<std::int64_t>(k0) * dim, scores,
                       /*lda=*/dim, head_stride, /*ldb=*/dim, head_stride,
                       /*ldc=*/k_len, block_stride);
    BatchedGemmStrided(q_len, k_len, dim, batch_heads, 1.0f, 0.0f,
                       /*transpose_a=*/false, /*transpose_b=*/true,
                       doutT + static_cast<std::int64_t>(q0) * dim,
                       vT + static_cast<std::int64_t>(k0) * dim, dprobs,
                       /*lda=*/dim, head_stride, /*ldb=*/dim, head_stride,
                       /*ldc=*/k_len, block_stride);

    AttentionParams sub = params;
    sub.seq = q_len;
    sub.kv_len = k_len;
    sub.stats_row_stride = seq;
    LaunchSoftmaxBackward(sub, scores,
                          stats + static_cast<std::int64_t>(q0) * 2, probs,
                          dprobs, batch_heads * q_len);
    // dQ = dS K * scale. Each query block owns a disjoint query slice, so it
    // overwrites (beta = 0).
    BatchedGemmStrided(q_len, dim, k_len, batch_heads, scale, 0.0f,
                       /*transpose_a=*/false, /*transpose_b=*/false, dprobs,
                       kT + static_cast<std::int64_t>(k0) * dim,
                       dqT + static_cast<std::int64_t>(q0) * dim,
                       /*lda=*/k_len, block_stride, /*ldb=*/dim, head_stride,
                       /*ldc=*/dim, head_stride);
    // dK += dS^T Q * scale; dV += P^T dOut. Adjacent query blocks share keys,
    // so these accumulate (beta = 1) over the zeroed buffers.
    BatchedGemmStrided(k_len, dim, q_len, batch_heads, scale, 1.0f,
                       /*transpose_a=*/true, /*transpose_b=*/false, dprobs,
                       qT + static_cast<std::int64_t>(q0) * dim,
                       dkT + static_cast<std::int64_t>(k0) * dim,
                       /*lda=*/k_len, block_stride, /*ldb=*/dim, head_stride,
                       /*ldc=*/dim, head_stride);
    BatchedGemmStrided(k_len, dim, q_len, batch_heads, 1.0f, 1.0f,
                       /*transpose_a=*/true, /*transpose_b=*/false, probs,
                       doutT + static_cast<std::int64_t>(q0) * dim,
                       dvT + static_cast<std::int64_t>(k0) * dim,
                       /*lda=*/k_len, block_stride, /*ldb=*/dim, head_stride,
                       /*ldc=*/dim, head_stride);
  }

  if (!q_heads) {
    TransposeFromHeads(batch, seq, heads, heads, dim, dqT, dq);
  }
  TransposeFromHeads(batch, seq, heads, kv_heads, dim, dkT, dk);
  TransposeFromHeads(batch, seq, heads, kv_heads, dim, dvT, dv);
}

// The seam carries the forward output for the row dot of decision H6. The two
// warpgroup kernels read it with the preprocess pass of `attention_row_dot.cu`.
// The two batched paths recover `sum(dO * O)` from `dout`, the probabilities,
// and the saved statistics inside their own pass.
void AttentionBackward(const AttentionParams& params, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* out, ComputeType* dq, ComputeType* dk,
                       ComputeType* dv) {
  if (params.batch <= 0 || params.seq <= 0 || params.num_heads <= 0 ||
      params.head_dim <= 0) {
    return;
  }
  const int dim = params.head_dim;
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  if (kv_len <= 0) return;
  const int heads = params.num_heads;
  const int kv_heads =
      params.num_kv_heads > 0 ? params.num_kv_heads : params.num_heads;
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / sqrtf(static_cast<float>(dim));

  // The banded backward never builds the dense `seq x seq` score matrix, so it
  // dispatches before that scratch is requested. The Hopper backward comes
  // first: it is the warpgroup partner of the Hopper forward, and the only
  // fused backward in the tree.
  //
  // The two kernels read the per-row dot product of decision H6 instead of
  // walking their key ring twice, so the caller states it with one pass over
  // the forward output and its gradient. A caller that states no output takes
  // a batched path, which recovers the same value inside its own pass.
  if (UseHopperAttentionBackward(params, out != nullptr)) {
    float* row_dot = AttentionRowDotScratch(params);
    LaunchAttentionRowDot(params, out, dout, row_dot);
    LaunchHopperAttentionBackward(params, q, k, v, stats, dout, row_dot, dq, dk,
                                  dv);
    return;
  }
  if (UseWindowedBackward(params)) {
    AttentionBackwardWindowed(params, q, k, v, stats, dout, dq, dk, dv);
    return;
  }

  const std::size_t matrix =
      static_cast<std::size_t>(params.batch) * heads * params.seq * kv_len;
  ComputeType* scores = CachedBuffer(0, 3 * matrix);
  ComputeType* probs = scores + matrix;
  ComputeType* dprobs = probs + matrix;
  const int rows = params.batch * heads * params.seq;

  // One batched call per GEMM, at every head count. Grouped-query attention
  // widens its key and value heads to the query head count first, so the
  // per-batch stride is uniform, and it folds the query heads that share a
  // key/value head into that head once at the end instead of accumulating into
  // it once per launch.
  const std::size_t q_elems =
      static_cast<std::size_t>(params.batch) * heads * params.seq * dim;
  const std::size_t k_elems =
      static_cast<std::size_t>(params.batch) * heads * kv_len * dim;
  ComputeType* head = CachedBuffer(
      1, (params.q_head_major ? q_elems : 3 * q_elems) + 4 * k_elems);
  const bool q_heads = params.q_head_major;
  HeadCursor cursor(head);
  const ComputeType* qT = q_heads ? q : cursor.Take(q_elems);
  ComputeType* kT = cursor.Take(k_elems);
  ComputeType* vT = cursor.Take(k_elems);
  ComputeType* doutT = cursor.Take(q_elems);
  ComputeType* dqT = q_heads ? dq : cursor.Take(q_elems);
  ComputeType* dkT = cursor.Take(k_elems);
  ComputeType* dvT = cursor.Take(k_elems);
  if (!q_heads) {
    TransposeToHeads(params.batch, params.seq, heads, heads, dim, q, head);
  }
  TransposeToHeads(params.batch, kv_len, heads, kv_heads, dim, k, kT);
  TransposeToHeads(params.batch, kv_len, heads, kv_heads, dim, v, vT);
  TransposeToHeads(params.batch, params.seq, heads, heads, dim, dout, doutT);

  const int batch_heads = params.batch * heads;
  // scores = Q @ K^T * scale; dP = dOut @ V^T.
  BatchedGemm(params.seq, kv_len, dim, batch_heads, scale, 0.0f,
              /*transpose_a=*/false, /*transpose_b=*/true, qT, kT, scores);
  BatchedGemm(params.seq, kv_len, dim, batch_heads, 1.0f, 0.0f,
              /*transpose_a=*/false, /*transpose_b=*/true, doutT, vT, dprobs);
  LaunchSoftmaxBackward(params, scores, stats, probs, dprobs, rows);

  // dQ = dS @ K * scale; dK = dS^T @ Q * scale; dV = P^T @ dOut.
  BatchedGemm(params.seq, dim, kv_len, batch_heads, scale, 0.0f,
              /*transpose_a=*/false, /*transpose_b=*/false, dprobs, kT, dqT);
  BatchedGemm(kv_len, dim, params.seq, batch_heads, scale, 0.0f,
              /*transpose_a=*/true, /*transpose_b=*/false, dprobs, qT, dkT);
  BatchedGemm(kv_len, dim, params.seq, batch_heads, 1.0f, 0.0f,
              /*transpose_a=*/true, /*transpose_b=*/false, probs, doutT, dvT);

  if (!q_heads) {
    TransposeFromHeads(params.batch, params.seq, heads, heads, dim, dqT, dq);
  }
  TransposeFromHeads(params.batch, kv_len, heads, kv_heads, dim, dkT, dk);
  TransposeFromHeads(params.batch, kv_len, heads, kv_heads, dim, dvT, dv);
}

}  // namespace kernels
}  // namespace nanochat
