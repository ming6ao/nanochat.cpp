#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_

// The constants and helpers the Hopper attention forward and backward share:
// the swizzled panel atom, the base-two softmax constants, the mask scalars,
// the packed-register buffer, and the streaming store hint.
//
// The two device sources are `attention_hopper.cu` (the forward) and
// `attention_hopper_bwd.cu` (the two backward kernels). The key width, the ring
// depth, and the register budget stay in each source because those values
// differ between the forward and the backward.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>

#include "backends/cuda/kernels/hopper_ops.cuh"

namespace nanochat {
namespace kernels {
namespace hopper_tile {

using CudaBf16 = __nv_bfloat16;

//: One core matrix is eight rows of eight elements. A 128-byte swizzled panel
//: holds sixty-four columns, so four sixteen-element atoms fill one panel.
constexpr int kElementsPerGroup = 8;
constexpr int kSwizzledAtomUnits = 2;
constexpr int kSwizzledLeadingBytes = 16;
constexpr int kSwizzledStrideBytes = 1024;

//: The head width of every tile in this package.
constexpr int kHeadWidth = 128;

//: A sixteen-byte global store with the streaming cache hint, so a finished
//: attention output does not evict the query, key, and value tiles the next
//: block reads.
__device__ __forceinline__ void StoreUint4Streaming(void* address,
                                                    const uint4& value) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(address),
               "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(address) = value;
#endif
}

//: One register buffer seen as floats and as packed bf16 word pairs. The
//: packing loop writes each pair into the lower half of the same buffer, so a
//: probability or score-gradient tile needs no second register array.
template <int Count>
union FloatWords {
  float f[Count];
  std::uint32_t u[Count];
};

//: The base-two form of the exponential. `exp2` is one instruction where `exp`
//: is a range reduction around it, so the softmax scale carries `log2(e)` and
//: every row maximum this tile states is in base-two units.
constexpr float kLog2e = 1.4426950408889634f;
//: The natural-unit scale the family saves beside the running maximum.
constexpr float kLn2 = 0.6931471805599453f;
//: The identity of a row maximum and the sentinel of the running one. It is a
//: finite value, so the first rescale of a row underflows to zero instead of
//: forming an infinity.
constexpr float kNegInf = -3.402823466e38f;

//: The four numbers the mask of a step reads. They are scalars of the block and
//: not the whole `AttentionParams`, because the mask reads them once a slot of
//: a tile and the parameter block is larger than the register file wants to
//: hold across a step.
struct MaskBounds {
  int kv_len;
  int causal;
  int window_left;
  int window_right;
};

}  // namespace hopper_tile
}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_
