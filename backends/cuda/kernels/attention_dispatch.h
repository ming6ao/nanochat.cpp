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
