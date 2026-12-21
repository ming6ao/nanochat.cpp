#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_

// The dispatch predicates of the Attention forward, in one host-only header so
// that `attention.cu` and `attention_test.cc` answer the same question from the
// same code. `attention.cu` owns the kernels and the branch order; this header
// owns only the shape conditions.
//
// Three paths exist, and one of them is the baseline:
//   1. the Hopper forward tile, the warpgroup product with both operand rings
//  filled by the copy engine, on a GPU of compute capability 9.0;
//   2. the fp32 fused tile, on a build whose matmuls have no tensor cores to
//  lose to;
//   3. the cuBLAS decomposition, for every other shape, and the baseline every
//      measurement of the tile compares against.
//
// The forward of the flash family, the bf16 `wmma` tile, and then the family's
// two backward kernels left the tree. The Hopper tile replaced the first two on
// the shapes either of them covered, and the warpgroup backward of
// `attention_hopper_bwd.cu` replaced the third. A shape no fused path takes is
// cheaper batched, and that is the answer now: the banded backward, or the
// dense decomposition, and not a third fused arm.
//
// The fp32 tile reads the query in the model stream, so a head-major query
// keeps the batched path. The Hopper tile reads either layout.

#include <cstddef>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// Whether the fp32 tile covers this shape. A bf16 build never takes it: the
// scalar FMA tile loses to the tensor-core cuBLAS path there.
inline bool FusedAttentionFp32Covers(const AttentionParams& p) {
  return !kComputeIsBf16 && !p.q_head_major && p.window_left >= 0 &&
         p.head_dim == 128 && p.kv_pos_stride == 0 && p.kv_batch_stride == 0;
}

// Whether the single-query cache path covers this shape. A decode step has
// one query row and a key/value history longer than that row, so a tile that
// reads the key and value cache in place avoids the full-history head
// transpose the batched decomposition runs on every token. The score row is
// held in dynamic shared memory, so the history stays inside the 48 KiB cap a
// launch takes without an opt-in attribute.
inline bool DecodeAttentionCovers(const AttentionParams& p, int kv_len) {
  return p.seq == 1 && kv_len > 1 && p.head_dim > 0 && p.head_dim <= 256 &&
         kv_len <= 8192;
}

#if defined(__CUDACC__)
#define NANOCHAT_DECODE_HD __host__ __device__
#else
#define NANOCHAT_DECODE_HD
#endif

// The threads that cover one output dimension range.
NANOCHAT_DECODE_HD inline int DecodeDimThreads(int dim) {
  int threads = 32;
  while (threads < dim && threads < 256) threads <<= 1;
  return threads;
}

inline int DecodeThreadGroups(int dim) {
  int groups = 512 / DecodeDimThreads(dim);
  if (groups > 8) groups = 8;
  if (groups < 1) groups = 1;
  return groups;
}

// The visible cache range `[j_begin, j_end)` of one decode step.
NANOCHAT_DECODE_HD inline void DecodeWindowRange(const AttentionParams& p,
                                                 int kv_len, int* j_begin,
                                                 int* j_end) {
  const long long qpos = static_cast<long long>(kv_len) - 1;
  int begin = 0;
  if (p.window_left >= 0) {
    const long long first = qpos - static_cast<long long>(p.window_left);
    if (first > begin) begin = static_cast<int>(first);
  }
  int end = kv_len;
  if (p.causal && qpos + 1 < end) end = static_cast<int>(qpos + 1);
  if (p.window_right >= 0) {
    const long long last = qpos + static_cast<long long>(p.window_right) + 1;
    if (last < end) end = static_cast<int>(last);
  }
  *j_begin = begin;
  *j_end = end;
}

inline constexpr int kDecodeGroupMax = 8;
inline constexpr int kDecodeGroupMaxSplits = 8;
inline constexpr std::size_t kDecodeDynamicSharedLimit = 40 * 1024;

// The number of visible cache positions for a single-query decode step.
inline int DecodeVisibleSpan(const AttentionParams& p, int kv_len) {
  int begin = 0;
  int end = 0;
  DecodeWindowRange(p, kv_len, &begin, &end);
  return end > begin ? end - begin : 0;
}

// The number of key-range blocks one grouped decode call uses, or zero when
// the grouped path does not cover the shape. The count buys enough blocks to
// fill the device and keeps the per-block score window below the shared-memory
// cap; the combine pass joins the blocks' partial softmax states.
inline int DecodeGroupedAttentionSplits(const AttentionParams& p, int kv_len,
                                        int resident_blocks) {
  if (!DecodeAttentionCovers(p, kv_len)) return 0;
  const int kv_heads = p.num_kv_heads > 0 ? p.num_kv_heads : p.num_heads;
  if (kv_heads <= 0 || kv_heads >= p.num_heads || p.num_heads % kv_heads != 0) {
    return 0;
  }
  const int group = p.num_heads / kv_heads;
  if (group < 2 || group > kDecodeGroupMax) return 0;
  const int visible = DecodeVisibleSpan(p, kv_len);
  if (visible <= 0) return 0;
  const int dim = p.head_dim;
  const int dim_threads = DecodeDimThreads(dim);
  const int groups = DecodeThreadGroups(dim);
  if (dim > dim_threads || dim_threads <= 0) return 0;
  const int base_blocks = p.batch * kv_heads;
  int splits = 1;
  if (resident_blocks > 1 && base_blocks < resident_blocks) {
    splits = (resident_blocks + base_blocks - 1) / base_blocks;
  }
  const auto shared_for = [&](int count) {
    const int span = (visible + count - 1) / count;
    return (static_cast<std::size_t>(group) * static_cast<std::size_t>(span) +
            static_cast<std::size_t>(group) * static_cast<std::size_t>(groups) *
                static_cast<std::size_t>(dim)) *
           sizeof(float);
  };
  while (splits <= kDecodeGroupMaxSplits &&
         shared_for(splits) > kDecodeDynamicSharedLimit) {
    ++splits;
  }
  if (splits > kDecodeGroupMaxSplits) return 0;
  if (splits > visible) return 0;
  if (resident_blocks > 1 && base_blocks * splits < resident_blocks) return 0;
  return splits;
}

// The grouped decode path combines the query heads that share one key/value
// head in one block.
inline bool DecodeGroupedAttentionCovers(const AttentionParams& p, int kv_len,
                                         int resident_blocks) {
  return DecodeGroupedAttentionSplits(p, kv_len, resident_blocks) > 0;
}

#undef NANOCHAT_DECODE_HD

// Whether the Hopper tile covers this shape, for the forward and for the
// backward. It holds for a bf16 build on a device with tensor cores. It reads
// the head-major query the fused `qk_prep` writes and the model stream beside
// it, it keeps the window in the mask so a full-causal layer takes it too, and
// the tile's key width is the instruction's, so the head width is 128 and no
// other. A decode step keeps the batched path, because `kv_len > seq` needs the
// cache path and a different tile split.
//
// A shape this predicate refuses has no fused backward at all: it runs the
// banded backward or the dense decomposition of `attention.cu`.
inline bool FusedAttentionHopperCovers(const AttentionParams& p,
                                       bool tensor_cores) {
  return kComputeIsBf16 && tensor_cores && p.head_dim == 128 &&
         p.window_right == 0 && p.kv_len <= p.seq && p.kv_pos_stride == 0 &&
         p.kv_batch_stride == 0;
}

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_
