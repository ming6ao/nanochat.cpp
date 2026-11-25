#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_

// The dispatch predicates of the Attention forward, in one host-only header so
// that `attention.cu` and `attention_test.cc` answer the same question from the
// same code. `attention.cu` owns the kernels and the branch order; this header
// owns only the shape conditions. See `docs/attention.md` Part 4, Part 6, and
// Part 7, section 5.
//
// Three paths exist, and one of them is the baseline:
//   1. the Hopper forward tile, the warpgroup product with both operand rings
//      filled by the copy engine, on a card of compute capability 9.0 (Part 8);
//   2. the fp32 fused tile, on a build whose matmuls have no tensor cores to
//      lose to (Part 4);
//   3. the cuBLAS decomposition, for every other shape, and the baseline every
//      measurement of the tile compares against.
//
// The forward of the flash family (Part 7) and the bf16 `wmma` tile (Part 6)
// left the tree when the Hopper tile was promoted: the tile replaces both on
// the shapes either of them covered, and a shape neither takes is cheaper
// batched. The family's **backward** stays, and `FusedAttentionFlashCovers` now
// gates it.
//
// The fp32 tile reads the query in the model stream, so a head-major query
// keeps the batched path. The Hopper tile reads either layout, and its
// predicate is a subset of the flash one, so the tile can only take a shape the
// family's backward would have taken.

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// Whether the fp32 tile covers this shape. A bf16 build never takes it: the
// scalar FMA tile loses to the tensor-core cuBLAS path there.
inline bool FusedAttentionFp32Covers(const AttentionParams& p) {
  return !kComputeIsBf16 && !p.q_head_major && p.window_left >= 0 &&
         p.head_dim == 128;
}

// Whether the flash family covers this shape (`docs/attention.md` Part 7,
// section 5). It gates the family's two backward kernels, and it is the base of
// the Hopper tile's predicate. It holds for a bf16 build on a device with
// tensor cores: it reads the head-major query the fused `qk_prep` writes, it
// keeps the window in the mask so a full-causal layer takes it too, and it
// covers the two head widths the tree runs. A decode step keeps cuBLAS, because
// `kv_len > seq` needs the cache path and a different tile split.
inline bool FusedAttentionFlashCovers(const AttentionParams& p,
                                      bool tensor_cores) {
  const int width = p.head_dim;
  return kComputeIsBf16 && tensor_cores && (width == 64 || width == 128) &&
         p.window_right == 0 && p.kv_len <= p.seq;
}

// Whether the Hopper forward tile covers this shape (`docs/attention.md` Part
// 8, section 7). It is a strict subset of the flash predicate: the tile's key
// width is the instruction's, so the head width is 128 and no other, and the
// rest of the family's conditions hold unchanged. A shape it refuses keeps the
// family, which is why this predicate can only narrow the answer.
inline bool FusedAttentionHopperCovers(const AttentionParams& p,
                                       bool tensor_cores) {
  return FusedAttentionFlashCovers(p, tensor_cores) && p.head_dim == 128;
}

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_DISPATCH_H_
