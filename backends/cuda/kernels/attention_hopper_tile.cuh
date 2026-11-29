#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_

// The parts of the Hopper attention tile that the forward and the backward
// state once: the interleaved staging form, its descriptor arithmetic, the
// staging pass of a resident query or output-gradient tile, and the mask.
//
// The two device sources are `attention_hopper.cu` (the forward) and
// `attention_hopper_bwd.cu` (the two backward kernels). Both reach the same
// staged form and the same mask rule, so a change to either is one edit and not
// three. Everything here is `__host__ __device__` or `__device__` and holds no
// state, so the emulation arm compiles it too.
//
// The key width, the ring depth, and the register budget are *not* here: the
// forward and the backward state different values for each, and a shared
// constant would hide that.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>

#include "backends/cuda/kernels/hopper_ops.cuh"

namespace nanochat {
namespace kernels {
namespace hopper_tile {

using CudaBf16 = __nv_bfloat16;

// --- The interleaved staging form -------------------------------------------

//: The interleaved core-matrix form: one core matrix is eight rows of eight
//: elements, sixteen bytes to a row, so the two halves of the `k` axis of one
//: row group are one leading offset apart and the next row group follows at one
//: stride offset.
//: One core matrix group is eight rows of eight elements, and one product atom
//: is sixteen elements deep on the contraction axis.
constexpr int kElementsPerGroup = 8;
constexpr int kAtomDepth = 16;
constexpr int kLboBytes = 128;
constexpr int kSboBytes = 2 * kLboBytes;

//: The descriptor of a swizzled panel tile, in sixteen-byte units: one core
//: matrix group is eight rows of a hundred and twenty-eight bytes, so the atom
//: step is two units and the panel is a kilobyte of them.
constexpr int kSwizzledAtomUnits = 2;
//: The descriptor's two offsets, in bytes: the leading offset is the sixteen
//: bytes of one half of a core matrix, and the stride offset is the one
//: kilobyte of one atom of eight rows.
constexpr int kSwizzledLeadingBytes = 16;
constexpr int kSwizzledStrideBytes = 1024;

//: One `k` step of a descriptor, in sixteen-byte units, for a tile of `rows`.
__host__ __device__ constexpr int AtomStep(int rows) {
  return (rows / 8) * kSboBytes / 16;
}

//: The head width of every tile in this package. The instruction's key width
//: is the head width of the score product, so a head of another width keeps the
//: family.
constexpr int kHeadWidth = 128;

//: The interleaved offset of one element of a row-major source tile.
__device__ __forceinline__ int InterleavedOffset(int row, int k, int rows) {
  const int block = k / kAtomDepth;
  const int half = (k % kAtomDepth) / kElementsPerGroup;
  const int element = k % kElementsPerGroup;
  const int group = row / 8;
  return block * AtomStep(rows) * 16 + group * kSboBytes + half * kLboBytes +
         (row % 8) * 16 + element * 2;
}

// --- The numbers the softmax and the mask read ------------------------------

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
  long long kv_len;
  int causal;
  int window_left;
  int window_right;
};

//: Whether one query position may read one key position, which is the rule of
//: `cuda_kernels::KeyAllowedDev` over the scalars above.
__device__ __forceinline__ bool MaskAllows(const MaskBounds& mask,
                                           long long qpos, long long key_pos) {
  // A key past the sequence is hidden whatever the mask says, because the copy
  // of the last tile reads a box wider than the rows that exist. The engine
  // fills the part of the box past the tensor with zeros, and the rows between
  // the sequence and the next head are hidden here.
  if (key_pos >= mask.kv_len) return false;
  if (mask.causal != 0 && key_pos > qpos) return false;
  if (mask.window_left >= 0 && qpos - key_pos > mask.window_left) return false;
  if (mask.window_right >= 0 && key_pos - qpos > mask.window_right) {
    return false;
  }
  return true;
}

//: Whether every key of a tile is visible to one query row, which is the same
//: question the family asks of its own tile.
__device__ __forceinline__ bool TileFullyVisible(const AttentionParams& params,
                                                 long long qpos, int j_lo,
                                                 int j_hi, int kv_len) {
  if (j_lo < 0 || j_hi >= kv_len) return false;
  if (params.causal && j_hi > qpos) return false;
  if (params.window_left >= 0 && qpos - j_lo > params.window_left) return false;
  if (params.window_right >= 0 && j_hi - qpos > params.window_right) {
    return false;
  }
  return true;
}

// --- The resident tile staging pass -----------------------------------------

//: Stages `rows` query rows of one consumer warpgroup in the interleaved form
//: the product reads, one sixteen-byte group of a row a thread.
//:
//: Sixteen bytes is the unit the interleaved form keeps contiguous, so the pass
//: is one vector load and one vector store an iteration. A pass that moves
//: sixteen bits an access pays a memory latency an element instead, and that is
//: the whole floor of a block.
//:
//: A row past the sequence is zeroed, and the epilogue skips it, so a partial
//: last block reads no memory it does not own.
template <int kRows>
__device__ __forceinline__ void StageResidentTile(char* stage,
                                                  const CudaBf16* source,
                                                  int row_stride,
                                                  int valid_rows, int thread) {
  constexpr int kGroups = kHeadWidth / kElementsPerGroup;
  constexpr int kUnits = kRows * kGroups;
  for (int unit = thread; unit < kUnits;
       unit += cuda_kernels::hopper::kWarpgroupThreads) {
    const int row = unit / kGroups;
    const int k = (unit - row * kGroups) * kElementsPerGroup;
    const uint4 value =
        row < valid_rows
            ? *reinterpret_cast<const uint4*>(
                  source + static_cast<std::size_t>(row) * row_stride + k)
            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(stage + InterleavedOffset(row, k, kRows)) = value;
  }
}

}  // namespace hopper_tile
}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_TILE_CUH_
