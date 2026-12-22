// The Hopper attention backward: two kernels on the warpgroup product, one per
// gradient direction, so no element is written twice and no atomic is needed.
//
// **The orientation that removes the transposition.** The forward computes
// `O = P V`, whose contraction axis is the key index; its staged value panel
// keeps the head width contiguous, so that operand is mn-major and the forward
// pays a transposition pass to make it k-major. The backward's
// output-gradient product computes `dP = dO V^T`, whose contraction axis *is*
// the head width. The natural staged panel is therefore already k-major for it,
// and the same panel serves the score product and the output-gradient product
// with one descriptor form. So this file stages two rings in one form, its
// producer issues copies only, and no transposition pass exists on either
// kernel's path.
//
// **The two kernels.**
//
//   1. `HopperQueryGradKernel` owns `kGradBr` query rows of one `(batch, head)`
//      pair. Per step it computes `S = Q K^T`, the probability from the saved
//      statistics, `dP = dO V^T`, `dS = P (dP - row_dot)` in the score
//      accumulator, and `dQ += dS K` with `dS` in registers.
//   2. `HopperKeyValueGradKernel` owns `kKvBr` key rows of one `(batch,
//      key/value head)` pair and walks every query block whose window meets
//      them. It computes the score transposed, `S^T = K Q^T`, exactly as the
//      flash kernel's second kernel does, so `P^T` and `dS^T` sit in the
//      accumulator with keys as rows and both of them are the *first* operand
//      of their product. It accumulates `dV += P^T dO` and `dK += dS^T Q` over
//      the walk and writes each once.
//
// **The one form that is new.** Three products read their second operand
// mn-major: `dQ = dS K`, `dV = P^T dO`, and `dK = dS^T Q`. Their contraction
// axis is the key index or the query index, so the staged panel, which keeps
// the head width contiguous, is mn-major for them. The emulation supports
// exactly one mn-major form, the 128-byte swizzle, and that is the form the
// copy engine fills. The warpgroup GEMM of `backends/cuda/gemm/gemm_wgmma.cu`
// runs the same form, so the instruction is proven; what is new here is its use
// on an attention ring.
//
// **The row dot.** `row_dot = sum over the head width of dO * O` is the
// per-row error correction the score gradient subtracts. When the seam gives
// the forward output, the query-gradient kernel computes the dot while it
// stages the output gradient and writes the prepared statistics for the
// key-and-value kernel. A caller that states no output hands in a row-dot
// buffer and both kernels read its row-dot plane; an emulated run states the
// same value from a double-precision reference.
//
// **The numerics.** `dS` is exact in fp32 and rounds to bf16 as an operand, and
// `P^T` rounds the same way for the value-gradient product. The device oracle
// `//backends/cuda/kernels:attention_hopper_test` is the judge.
//
// The tile is architecture conditional: the target states `archs = ["sm_90a"]`,
// and the tripwire below refuses a device build that names another
// architecture. Every build that does not compile this file links
// `attention_hopper_absent.cc`, which answers the same two questions with false
// and nothing.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attention_dispatch.h"
#include "backends/cuda/kernels/attention_hopper.h"
#include "backends/cuda/kernels/attention_hopper_tile.cuh"
#include "backends/cuda/kernels/device_utils.cuh"
#include "backends/cuda/kernels/hopper_ops.cuh"
#include "nanochat/kernels.h"

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error \
    "attention_hopper_bwd.cu needs sm_90a; its target states archs = [\"sm_90a\"]"
#endif

namespace nanochat {
namespace kernels {
namespace {

using hopper_tile::FloatWords;
using hopper_tile::kElementsPerGroup;
using hopper_tile::kHeadWidth;
using hopper_tile::kLn2;
using hopper_tile::kLog2e;
using hopper_tile::kNegInf;
using hopper_tile::kSwizzledAtomUnits;
using hopper_tile::kSwizzledLeadingBytes;
using hopper_tile::kSwizzledStrideBytes;
using hopper_tile::MaskBounds;
using hopper_tile::StoreUint4Streaming;
using CudaBf16 = __nv_bfloat16;
namespace hop = cuda_kernels::hopper;

// --- The geometry both kernels share ---------------------------------------

//: The head width, which is the `k` extent of the score product and the `n`
//: extent of the gradient products. The tile covers no other width.
constexpr int kDim = kHeadWidth;
//: Query or key rows of one accumulator tile, which is the `m` extent of the
//: instruction, and the `k` extent of one atom.
constexpr int kAtomM = 64;
constexpr int kAtomK = 16;
//: The consumer warpgroups of a block, and the one producer warpgroup beside
//: them.
constexpr int kConsumers = 2;
constexpr int kThreads = (1 + kConsumers) * hop::kWarpgroupThreads;
//: The atoms of one product over the head width.
constexpr int kDimAtoms = kDim / kAtomK;
//: The accumulator slots of one 64-by-128 product tile.
constexpr int kTileSlots = kAtomM * kDim / hop::kWarpgroupThreads;
//: The named barrier the two consumer warpgroups state before an epilogue
//: stages into a ring, and the one a walk step states around its per-query
//: staging.
constexpr int kEpilogueBarrier = 6;
constexpr int kStatBarrier = 4;
//: The named barrier one consumer warpgroup states between the two halves of an
//: epilogue store, and the one its walk step states around the per-query
//: staging.
constexpr int kStoreBarrier = 2;
//: The shared tile the epilogue stages: one row of the head width plus eight
//: elements, so the four lanes that hold one row do not all address one bank.
constexpr int kEpilogueStride = kDim + 8;
constexpr int kEpilogueBytes = kAtomM * kEpilogueStride * sizeof(CudaBf16);
//: The register budget of the two roles. The consumers hold two 64-by-128
//: accumulators, one or two 64-by-64 ones, and the operand words; the producer
//: holds addresses and loop counters. 128 by 24 and 256 by 232 is 62,464 of the
//: 65,536 registers of one multiprocessor.
constexpr int kProducerRegisters = 24;
constexpr int kConsumerRegisters = 232;
constexpr int kKvConsumerRegisters = 240;
//: The largest dynamic shared-memory request the GPU accepts.
constexpr int kSmemCeiling = 227 * 1024;

// --- The query-gradient kernel ---------------------------------------------

//: Keys of one ring stage, keys of one score step, the ring depth, and the
//: query rows of one block. One ring stage carries two score steps so the copy
//: and barrier cost is paid once for the two halves.
constexpr int kGradKeys = 64;
constexpr int kGradTileKeys = 128;
constexpr int kGradStages = 2;
constexpr int kGradBr = kConsumers * kAtomM;
//: The score accumulator of one step, which is 64 rows by `kGradKeys`.
constexpr int kScoreSlots = kAtomM * kGradKeys / hop::kWarpgroupThreads;
//: The score atom count over the key width, which is also the atom count of the
//: `dS K` product.
constexpr int kKeyAtoms = kGradKeys / kAtomK;
//: One staged panel of a ring tile: sixty-four head-width values of
//: `kGradTileKeys` rows, which is the box a tiled copy fills and the atom group
//: the k-major descriptor's panel step walks.
constexpr int kPanelBytes = kGradTileKeys * 64 * sizeof(CudaBf16);
constexpr int kPanelStepUnits = kPanelBytes / 16;
//: One staged ring tile: `kGradTileKeys` rows of the head width.
constexpr int kRingBytes = kGradTileKeys * kDim * sizeof(CudaBf16);
//: One resident tile of a consumer warpgroup: `kAtomM` rows of the head width.
constexpr int kResidentBytes = kAtomM * kDim * sizeof(CudaBf16);
constexpr int kResidentPanelBytes = kAtomM * 64 * sizeof(CudaBf16);
constexpr int kResidentPanelStepUnits = kResidentPanelBytes / 16;
constexpr int kGradSharedBytes = kConsumers * (3 * kResidentBytes) +
                                 kGradStages * (2 * kRingBytes) +
                                 kConsumers * kAtomM * sizeof(float);
static_assert(kGradSharedBytes <= kSmemCeiling,
              "one block of the query-gradient kernel must fit the window");
static_assert(2 * kResidentPanelBytes == kResidentBytes,
              "the two staged query panels must fill the resident tile");
static_assert(kConsumers * kEpilogueBytes <= kGradStages * kRingBytes,
              "the epilogue stages into the key ring, which the last step "
              "frees");

//: The bytes one stage of both rings states to its barrier: four boxes, two
//: panels of the key tile and two of the value tile.
constexpr int kGradStageBytes = 4 * kPanelBytes;

// --- The key-and-value-gradient kernel -------------------------------------

//: Query rows of one score step, which is the `n` extent of the transposed
//: score product and the `k` extent of the two gradient products, and the query
//: rows of one staged ring tile. One ring tile carries two score steps so the
//: copy and stats barriers are paid once for the pair.
constexpr int kKvStage = 64;
constexpr int kKvTileStage = 128;
constexpr int kKvStages = 2;
//: Key rows of one block, which is `kAtomM` a consumer warpgroup.
constexpr int kKvBr = kConsumers * kAtomM;
//: The transposed score accumulator of one step, keys by queries.
constexpr int kKvScoreSlots = kAtomM * kKvStage / hop::kWarpgroupThreads;
//: The query atoms of the gradient products, which contract over the query
//: index.
constexpr int kKvQueryAtoms = kKvStage / kAtomK;
//: The resident key or value tile of a block, and one panel of it.
constexpr int kKvResidentBytes = kKvBr * kDim * sizeof(CudaBf16);
constexpr int kKvResidentPanelBytes = kKvBr * 64 * sizeof(CudaBf16);
constexpr int kKvResidentPanelUnits = kKvResidentPanelBytes / 16;
//: One query or output-gradient ring tile, and one panel of it.
constexpr int kKvRingBytes = kKvTileStage * kDim * sizeof(CudaBf16);
constexpr int kKvRingPanelBytes = kKvTileStage * 64 * sizeof(CudaBf16);
constexpr int kKvRingPanelUnits = kKvRingPanelBytes / 16;
//: The per-query values one ring tile reads, in two step-sized groups: the
//: saved row maximum, the inverse row sum, and the row dot.
constexpr int kKvStatStepFloats = 3 * kKvStage;
constexpr int kKvStatFloats = 2 * kKvStatStepFloats;
constexpr int kKvSharedBytes = 2 * kKvResidentBytes +
                               kKvStages * 2 * kKvRingBytes +
                               kConsumers * kKvStatFloats * sizeof(float);
static_assert(kKvSharedBytes <= kSmemCeiling,
              "one block of the key and value gradient kernel must fit the "
              "window");
static_assert(kConsumers * 2 * kEpilogueBytes <= kKvStages * 2 * kKvRingBytes,
              "the two gradient epilogues stage into the two rings, which the "
              "last step frees");
//: The bytes one ring stage states to its barrier: four boxes, two panels of
//: the query tile and two of the output-gradient tile.
constexpr int kKvStageBytes = 4 * kKvRingPanelBytes;
//: The bytes the resident pair states to its barrier: two panels of the key
//: tile and two of the value tile.
constexpr int kKvResidentBytesTotal = 4 * kKvResidentPanelBytes;

// --- The shared step helpers ------------------------------------------------

//: The k-major descriptor of a staged panel tile: the head width is the
//: contraction axis, so one atom of sixteen values is thirty-two bytes of a
//: hundred-and-twenty-eight byte row and four atoms fill one panel.
__device__ __forceinline__ hop::MatrixDescriptor PanelDescriptor(
    const void* base) {
  return hop::MakeMatrixDescriptor(base, kSwizzledLeadingBytes,
                                   kSwizzledStrideBytes,
                                   hop::OperandLayout::kSwizzled128);
}

//: The mn-major descriptor of the same staged panel tile, read with the output
//: axis contiguous. `rows` is the number of staged rows, which is the count the
//: contraction axis spans, so the panel of sixty-four output values is
//: `rows` rows of a hundred and twenty-eight bytes and the group the stride
//: walks is eight of them.
__host__ __device__ constexpr int MnLeadingBytes(int rows) {
  return rows * 128;
}
//: One atom of an mn-major product is sixteen rows of the contraction axis,
//: which is two groups of eight bytes-strided rows, so the descriptor steps two
//: groups. A descriptor's address field is in sixteen-byte units, so the step
//: is stated in those units and not in bytes.
constexpr int kMnAtomUnits = 2 * 8 * 128 / 16;

//: The reciprocal of a positive row sum. One approximate reciprocal is far
//: inside the bf16 tolerance and replaces the IEEE division sequence.
__device__ __forceinline__ float FastReciprocal(float x) {
#ifdef NANOCHAT_HOPPER_EMU_ARM
  return 1.0f / x;
#else
  float result;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
#endif
}

//: The bf16 dot of one sixteen-byte word pair, for the fused row-dot pass.
__device__ __forceinline__ float FusedBf16WordDot(std::uint32_t a,
                                                  std::uint32_t b) {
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

__device__ __forceinline__ float FusedBf16Uint4Dot(const uint4& a,
                                                   const uint4& b) {
  return FusedBf16WordDot(a.x, b.x) + FusedBf16WordDot(a.y, b.y) +
         FusedBf16WordDot(a.z, b.z) + FusedBf16WordDot(a.w, b.w);
}

//: The per-row values a consumer lane holds for its two accumulator rows: the
//: saved row maximum in base-two units, the inverse row sum, and the row dot.
struct RowState {
  float max_log2[2];
  float inverse[2];
  float dot[2];
};

//: Reads the three per-row values of one consumer lane, which owns the
//: accumulator rows `base` and `base + 8` of its warpgroup. A row past the
//: sequence, or a row the softmax left empty, states a zero sum, so its
//: probability is zero and its score gradient is zero.
__device__ __forceinline__ RowState LoadRowState(const AttentionParams& params,
                                                 const float* stats,
                                                 const float* row_dot,
                                                 int stats_stride, int b, int h,
                                                 int row_base, int seq) {
  RowState state{};
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    const int tq = row_base + 8 * slot;
    if (tq >= seq) continue;
    const std::size_t index =
        cuda_kernels::AttentionStatsSlot(params, stats_stride, b, h, tq);
    const float maximum = stats[index * 2];
    const float sum = stats[index * 2 + 1];
    state.max_log2[slot] = maximum * kLog2e;
    state.inverse[slot] = sum > 0.0f ? FastReciprocal(sum) : 0.0f;
    state.dot[slot] = row_dot != nullptr ? row_dot[index] : 0.0f;
  }
  return state;
}

//: The epilogue of one 64-by-128 accumulator: scale each slot, stage the tile
//: through shared memory, and write one sixteen-byte copy a group, because the
//: accumulator map scatters a row over four lanes and eight columns.
//:
//: `row_first` is the row the lane's first slot holds, and the caller states
//: the destination of any row it owns, so a tail row and a row of another
//: head are the caller's business.
__device__ __forceinline__ void StoreTile(float (&accumulator)[kTileSlots],
                                          float scale0, float scale1, int lane,
                                          int barrier, char* scratch,
                                          ComputeType* destination, int stride,
                                          int rows_valid) {
  hop::FenceAccumulator<kTileSlots>(accumulator);
  CudaBf16* staged = reinterpret_cast<CudaBf16*>(scratch);
  const int row_first = hop::SlotRow(lane, 0);
  const int quad_column = 2 * (lane % 4);
#pragma unroll
  for (int group = 0; group < kTileSlots / 4; ++group) {
    const int offset = 8 * group + quad_column;
#pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      const float scale = slot == 0 ? scale0 : scale1;
      const __nv_bfloat162 pair =
          __floats2bfloat162_rn(accumulator[4 * group + 2 * slot] * scale,
                                accumulator[4 * group + 2 * slot + 1] * scale);
      *reinterpret_cast<__nv_bfloat162*>(
          &staged[(row_first + 8 * slot) * kEpilogueStride + offset]) = pair;
    }
  }
  // The staging write of one lane is another lane's readback row, so the
  // warpgroup states a barrier between the two halves. The forward states the
  // same one at the same point.
  hop::NamedBarrier<hop::kWarpgroupThreads>(barrier);
  constexpr int kGroups = kDim / kElementsPerGroup;
  constexpr int kUnits = kAtomM * kGroups;
#pragma unroll
  for (int unit = lane; unit < kUnits; unit += hop::kWarpgroupThreads) {
    const int row = unit / kGroups;
    const int column = (unit - row * kGroups) * kElementsPerGroup;
    if (row >= rows_valid) continue;
    ComputeType* to =
        destination + static_cast<std::size_t>(row) * stride + column;
    StoreUint4Streaming(to, *reinterpret_cast<const uint4*>(
                                staged + row * kEpilogueStride + column));
  }
}

// --- The query-gradient step ------------------------------------------------

//: One step of the query-gradient kernel: the score product, the mask, the
//: probability from the saved statistics, the output-gradient product, the
//: score gradient, and the query-gradient product.
//:
//: `kMask` states a tile that is not fully visible for every row of the
//: warpgroup, and it compiles the branch, the compare, and the select out of
//: the common case of a dense band.
template <bool kMask>
__device__ __forceinline__ void QueryGradStep(
    hop::MatrixDescriptor query, hop::MatrixDescriptor dout_tile,
    hop::MatrixDescriptor key_k, hop::MatrixDescriptor value_k,
    hop::MatrixDescriptor key_mn, float log2_scale, int lane, int qpos_base,
    int key_base, const MaskBounds& mask, const RowState& state,
    float (&dq)[kTileSlots]) {
  // The two staged panels of a ring tile are two halves of the head width, so
  // four atoms sit in one panel and the fifth jumps a panel.
  constexpr int kPanelStep = kPanelStepUnits;
  FloatWords<kScoreSlots> score;
  FloatWords<kScoreSlots> dop;
  hop::Fence();
  hop::ScoreAtomFirst<kGradKeys>(query, key_k, score.f);
  hop::ScoreAtomFirst<kGradKeys>(dout_tile, value_k, dop.f);
#pragma unroll
  for (int atom = 1; atom < kDimAtoms; ++atom) {
    const int units = (atom / 4) * kPanelStep + (atom % 4) * kSwizzledAtomUnits;
    const int resident_units =
        (atom / 4) * kResidentPanelStepUnits + (atom % 4) * kSwizzledAtomUnits;
    const hop::MatrixDescriptor query_atom{query.bits + resident_units};
    const hop::MatrixDescriptor key_atom{key_k.bits + units};
    const hop::MatrixDescriptor dout_atom{dout_tile.bits + resident_units};
    const hop::MatrixDescriptor value_atom{value_k.bits + units};
    hop::ScoreAtom<kGradKeys>(query_atom, key_atom, score.f, true);
    hop::ScoreAtom<kGradKeys>(dout_atom, value_atom, dop.f, true);
  }
  hop::Commit();
  hop::Wait<0>();
  hop::FenceAccumulator<kScoreSlots>(score.f);
  hop::FenceAccumulator<kScoreSlots>(dop.f);

  // The mask, the probability, and the score gradient. The saved statistics
  // give the row maximum and the row sum, so no reduction across the lanes is
  // needed and one pass is exact.
  int row_lo[2] = {0, 0};
  int row_len[2] = {0, 0};
  if constexpr (kMask) {
    const int row_base = hop::SlotRow(lane, 0);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int qpos = qpos_base + row_base + 8 * s;
      const int hi_limit =
          mask.window_right >= 0 ? qpos + mask.window_right : mask.kv_len - 1;
      const int row_hi =
          hi_limit < mask.kv_len - 1 ? hi_limit : mask.kv_len - 1;
      row_lo[s] = mask.window_left >= 0 && qpos - mask.window_left > 0
                      ? qpos - mask.window_left
                      : 0;
      row_len[s] = row_hi >= row_lo[s] ? row_hi - row_lo[s] + 1 : 0;
    }
  }
#pragma unroll
  for (int i = 0; i < kScoreSlots; ++i) {
    const int slot = (i / 2) % 2;
    if constexpr (kMask) {
      const int key_pos = key_base + hop::SlotColumn(lane, i);
      if (static_cast<unsigned>(key_pos - row_lo[slot]) >=
          static_cast<unsigned>(row_len[slot])) {
        score.f[i] = kNegInf;
      }
    }
    // The inverse row sum is a query-row factor, so it stays out of the
    // score-gradient product and is applied once to the finished dQ row in
    // the epilogue. Every element here is unnormalised.
    const float probability = cuda_kernels::FastExp2(
        fmaf(score.f[i], log2_scale, -state.max_log2[slot]));
    score.f[i] = probability;
    dop.f[i] = probability * (dop.f[i] - state.dot[slot]);
  }

  // The score gradient as the register operand of the query product: two keys
  // a register, low half first, from the accumulator slots of this same lane.
  // The map is a bijection, so no element leaves the lane that holds it.
  // Pack the score gradient into the lower half of its own register buffer.
#pragma unroll
  for (int word = 0; word < kScoreSlots / 2; ++word) {
    const __nv_bfloat162 pair =
        __floats2bfloat162_rn(dop.f[2 * word], dop.f[2 * word + 1]);
    std::memcpy(&dop.u[word], &pair, sizeof(std::uint32_t));
  }
  auto& di = *reinterpret_cast<std::uint32_t (*)[kKeyAtoms][4]>(dop.u);
  hop::FencePacked<kKeyAtoms * 4>(&di[0][0]);
  hop::Fence();
#pragma unroll
  for (int atom = 0; atom < kKeyAtoms; ++atom) {
    hop::ValueAtom<hop::Major::kMN>(
        di[atom], hop::MatrixDescriptor{key_mn.bits + atom * kMnAtomUnits}, dq);
  }
  hop::Commit();
  hop::Wait<0>();
}

// --- The key and value gradient step ---------------------------------------

//: One walk step of the key-and-value-gradient kernel. The score is transposed,
//: so its rows are keys and its columns are queries, and both `P^T` and `dS^T`
//: are the first operand of their product.
template <bool kMask>
__device__ __forceinline__ void KvGradStep(
    hop::MatrixDescriptor key_a, hop::MatrixDescriptor value_a,
    hop::MatrixDescriptor query_k, hop::MatrixDescriptor query_mn,
    hop::MatrixDescriptor dout_k, hop::MatrixDescriptor dout_mn,
    const float* stat_stage, float log2_scale, int lane, int key_base,
    int tq_base, int offset, int seq, const MaskBounds& mask,
    float (&dk)[kTileSlots], float (&dv)[kTileSlots]) {
  FloatWords<kKvScoreSlots> score;
  FloatWords<kKvScoreSlots> dop;
  hop::Fence();
  hop::ScoreAtomFirst<kKvStage>(key_a, query_k, score.f);
  hop::ScoreAtomFirst<kKvStage>(value_a, dout_k, dop.f);
#pragma unroll
  for (int atom = 1; atom < kDimAtoms; ++atom) {
    const int units =
        (atom / 4) * kKvResidentPanelUnits + (atom % 4) * kSwizzledAtomUnits;
    const int query_units =
        (atom / 4) * kKvRingPanelUnits + (atom % 4) * kSwizzledAtomUnits;
    hop::ScoreAtom<kKvStage>(hop::MatrixDescriptor{key_a.bits + units},
                             hop::MatrixDescriptor{query_k.bits + query_units},
                             score.f, true);
    hop::ScoreAtom<kKvStage>(hop::MatrixDescriptor{value_a.bits + units},
                             hop::MatrixDescriptor{dout_k.bits + query_units},
                             dop.f, true);
  }
  hop::Commit();
  hop::Wait<0>();
  hop::FenceAccumulator<kKvScoreSlots>(score.f);
  hop::FenceAccumulator<kKvScoreSlots>(dop.f);

  const float* maximum = stat_stage;
  const float* inverse = stat_stage + kKvStage;
  const float* dot = stat_stage + 2 * kKvStage;
  int query_lo[2] = {0, 0};
  int query_len[2] = {0, 0};
  if constexpr (kMask) {
    const int row_base = hop::SlotRow(lane, 0);
    const int qpos_max = offset + seq - 1;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int key_pos = key_base + row_base + 8 * s;
      int query_hi =
          mask.window_left >= 0 ? key_pos + mask.window_left : mask.kv_len - 1;
      if (query_hi > qpos_max) query_hi = qpos_max;
      query_lo[s] =
          mask.causal
              ? key_pos
              : (mask.window_right >= 0 ? key_pos - mask.window_right : 0);
      query_len[s] = key_pos < mask.kv_len && query_hi >= query_lo[s]
                         ? query_hi - query_lo[s] + 1
                         : 0;
    }
  }
#pragma unroll
  for (int i = 0; i < kKvScoreSlots; ++i) {
    const int column = hop::SlotColumn(lane, i);
    if constexpr (kMask) {
      const int s = (i / 2) % 2;
      const int qpos = offset + tq_base + column;
      if (static_cast<unsigned>(qpos - query_lo[s]) >=
          static_cast<unsigned>(query_len[s])) {
        score.f[i] = kNegInf;
      }
    }
    const float probability =
        cuda_kernels::FastExp2(fmaf(score.f[i], log2_scale, -maximum[column])) *
        inverse[column];
    score.f[i] = probability;
    dop.f[i] = probability * (dop.f[i] - dot[column]);
  }

  // `P^T` and `dS^T` as the register operands of the two gradient products: the
  // contraction axis of those products is the query index, so one atom is
  // sixteen queries.
  // Each operand overwrites the lower half of its own register buffer.
#pragma unroll
  for (int word = 0; word < kKvScoreSlots / 2; ++word) {
    const __nv_bfloat162 p_pair =
        __floats2bfloat162_rn(score.f[2 * word], score.f[2 * word + 1]);
    const __nv_bfloat162 d_pair =
        __floats2bfloat162_rn(dop.f[2 * word], dop.f[2 * word + 1]);
    std::memcpy(&score.u[word], &p_pair, sizeof(std::uint32_t));
    std::memcpy(&dop.u[word], &d_pair, sizeof(std::uint32_t));
  }
  auto& pt = *reinterpret_cast<std::uint32_t (*)[kKvQueryAtoms][4]>(score.u);
  auto& dst = *reinterpret_cast<std::uint32_t (*)[kKvQueryAtoms][4]>(dop.u);
  hop::FencePacked<kKvQueryAtoms * 4>(&pt[0][0]);
  hop::FencePacked<kKvQueryAtoms * 4>(&dst[0][0]);
  hop::Fence();
#pragma unroll
  for (int atom = 0; atom < kKvQueryAtoms; ++atom) {
    hop::ValueAtom<hop::Major::kMN>(
        pt[atom], hop::MatrixDescriptor{dout_mn.bits + atom * kMnAtomUnits},
        dv);
    hop::ValueAtom<hop::Major::kMN>(
        dst[atom], hop::MatrixDescriptor{query_mn.bits + atom * kMnAtomUnits},
        dk);
  }
  hop::Commit();
  hop::Wait<0>();
}

}  // namespace

// --- The query-gradient tile ------------------------------------------------

namespace {

// One block of `kGradBr` query rows of one `(batch, head)` pair. The producer
// warpgroup issues four tiled copies a stage and no product; the two consumer
// warpgroups each own `kAtomM` query rows, stage one step of their own tiles,
// and run one step a staged key tile.
__global__ __launch_bounds__(kThreads) void HopperQueryGradKernel(
    const AttentionParams params, const __grid_constant__ CUtensorMap query_low,
    const __grid_constant__ CUtensorMap query_high,
    const __grid_constant__ CUtensorMap dout_low,
    const __grid_constant__ CUtensorMap dout_high,
    const __grid_constant__ CUtensorMap out_low,
    const __grid_constant__ CUtensorMap out_high,
    const __grid_constant__ CUtensorMap key_low,
    const __grid_constant__ CUtensorMap key_high,
    const __grid_constant__ CUtensorMap value_low,
    const __grid_constant__ CUtensorMap value_high,
    const float* __restrict__ stats, float* __restrict__ row_dot,
    ComputeType* __restrict__ dq, const int fuse_dot) {
  extern __shared__ __align__(1024) char smem[];
  char* query = smem;
  char* douts = query + kConsumers * kResidentBytes;
  char* outs = douts + kConsumers * kResidentBytes;
  char* keys = outs + kConsumers * kResidentBytes;
  char* values = keys + kGradStages * kRingBytes;
  float* dot_stage =
      reinterpret_cast<float*>(values + kGradStages * kRingBytes);

  __shared__ __align__(8) std::uint64_t resident_filled;
  __shared__ __align__(8) std::uint64_t filled[kGradStages];
  __shared__ __align__(8) std::uint64_t released[kGradStages];

  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_heads = cuda_kernels::KvHeadCountDev(params);
  const int kv_len = params.kv_len > 0 ? params.kv_len : seq;
  const int stats_stride =
      params.stats_row_stride > 0 ? params.stats_row_stride : seq;
  // When a key/value head serves an even group of query heads, one block pairs
  // two of them at the same sixty-four query rows. Their key range is the one
  // of sixty-four rows and not of a hundred and twenty-eight, so the boundary
  // tiles are not paid twice and the key/value ring is shared by both heads.
  const int group =
      params.num_kv_heads > 0 && kv_heads > 0 ? heads / kv_heads : 1;
  const bool paired = params.num_kv_heads > 0 && kv_heads > 0 &&
                      heads % kv_heads == 0 && group % 2 == 0;
  const int block_rows = paired ? kAtomM : kGradBr;
  // Schedule the long query blocks first within each group, so the group's
  // key/value data stays hot in L2 and the last block of a group is short.
  const int qblock =
      static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
  const int t0 = qblock * block_rows;
  const int h_base =
      paired ? 2 * static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int kvh = cuda_kernels::KvHeadDev(h_base, heads, params.num_kv_heads);
  const int warpgroup = static_cast<int>(threadIdx.x) / hop::kWarpgroupThreads;
  const int lane = static_cast<int>(threadIdx.x) % hop::kWarpgroupThreads;

  // The visible keys of the block are one contiguous range, exactly as the
  // forward states them over the same tile.
  const int qpos_min = kv_len - seq + t0;
  const int qpos_max = qpos_min + block_rows - 1;
  int first_key = 0;
  if (params.window_left >= 0) first_key = qpos_min - params.window_left;
  const int first_tile = first_key > 0 ? first_key / kGradTileKeys : 0;
  int last_key = kv_len - 1;
  if (params.causal && qpos_max < last_key) last_key = qpos_max;
  if (params.window_right >= 0 && qpos_max + params.window_right < last_key) {
    last_key = qpos_max + params.window_right;
  }
  const int key_tiles = (kv_len + kGradTileKeys - 1) / kGradTileKeys;
  int last_tile = last_key < 0 ? -1 : last_key / kGradTileKeys;
  if (last_tile > key_tiles - 1) last_tile = key_tiles - 1;
  const int visible_tiles = last_tile - first_tile + 1;

  if (threadIdx.x == 0) {
    hop::BarrierInit(&resident_filled, 1);
    for (int stage = 0; stage < kGradStages; ++stage) {
      hop::BarrierInit(&filled[stage], 1);
      hop::BarrierInit(&released[stage], kConsumers * hop::kWarpgroupThreads);
    }
  }
  __syncthreads();

  if (warpgroup == 0) {
    // The producer: every copy, no product, and no staging pass. The query and
    // output-gradient resident tiles are filled by the copy engine in the same
    // swizzled panel form as the key and value rings.
    hop::RegistersGive<kProducerRegisters>();
    if (threadIdx.x == 0) {
      hop::BarrierExpectTx(
          &resident_filled,
          kConsumers * (fuse_dot != 0 ? 3 : 2) * kResidentBytes);
      for (int tile = 0; tile < kConsumers; ++tile) {
        const int stage_head = paired ? h_base + tile : h_base;
        const int first_row = paired ? t0 : t0 + tile * kAtomM;
        const int q_coordinates[4] = {
            0, params.q_head_major ? first_row : stage_head,
            params.q_head_major ? stage_head : first_row, b};
        const int d_coordinates[4] = {0, stage_head, first_row, b};
        char* q_stage = query + tile * kResidentBytes;
        char* d_stage = douts + tile * kResidentBytes;
        hop::TmaLoad<4>(q_stage, query_low, q_coordinates, &resident_filled);
        hop::TmaLoad<4>(q_stage + kResidentPanelBytes, query_high,
                        q_coordinates, &resident_filled);
        hop::TmaLoad<4>(d_stage, dout_low, d_coordinates, &resident_filled);
        hop::TmaLoad<4>(d_stage + kResidentPanelBytes, dout_high, d_coordinates,
                        &resident_filled);
        if (fuse_dot != 0) {
          char* o_stage = outs + tile * kResidentBytes;
          hop::TmaLoad<4>(o_stage, out_low, d_coordinates, &resident_filled);
          hop::TmaLoad<4>(o_stage + kResidentPanelBytes, out_high,
                          d_coordinates, &resident_filled);
        }
      }
      for (int tile = 0; tile < visible_tiles; ++tile) {
        const int stage = tile % kGradStages;
        const unsigned phase = static_cast<unsigned>((tile / kGradStages) & 1);
        if (tile >= kGradStages) {
          hop::BarrierWait(&released[stage], static_cast<int>(phase ^ 1u));
        }
        hop::BarrierExpectTx(&filled[stage], kGradStageBytes);
        const int coordinates[4] = {0, kvh, (first_tile + tile) * kGradTileKeys,
                                    b};
        char* key_stage = keys + stage * kRingBytes;
        char* value_stage = values + stage * kRingBytes;
        hop::TmaLoad<4>(key_stage, key_low, coordinates, &filled[stage]);
        hop::TmaLoad<4>(key_stage + kPanelBytes, key_high, coordinates,
                        &filled[stage]);
        hop::TmaLoad<4>(value_stage, value_low, coordinates, &filled[stage]);
        hop::TmaLoad<4>(value_stage + kPanelBytes, value_high, coordinates,
                        &filled[stage]);
      }
    }
    return;
  }

  // A consumer: every product and no copy.
  const int consumer = warpgroup - 1;
  hop::RegistersTake<kConsumerRegisters>();
  const float scale =
      params.scale > 0.0f ? params.scale : rsqrtf(static_cast<float>(kDim));
  const float log2_scale = scale * kLog2e;
  const int h = paired ? h_base + consumer : h_base;
  const int query_offset = paired ? 0 : consumer * kAtomM;
  const int qpos_base = qpos_min + query_offset;
  const MaskBounds mask{kv_len, params.causal ? 1 : 0, params.window_left,
                        params.window_right};
  const int t_first = t0 + query_offset;
  const int lane_row = 16 * (lane / 32) + (lane % 32) / 4;

  const hop::MatrixDescriptor query_tile = hop::MakeMatrixDescriptor(
      query + consumer * kResidentBytes, kSwizzledLeadingBytes,
      kSwizzledStrideBytes, hop::OperandLayout::kSwizzled128);
  const hop::MatrixDescriptor dout_tile = hop::MakeMatrixDescriptor(
      douts + consumer * kResidentBytes, kSwizzledLeadingBytes,
      kSwizzledStrideBytes, hop::OperandLayout::kSwizzled128);
  hop::DeclareSharedOperand(query + consumer * kResidentBytes, kResidentBytes);
  hop::DeclareSharedOperand(douts + consumer * kResidentBytes, kResidentBytes);
  hop::BarrierWait(&resident_filled, 0);
  hop::FenceAsyncShared();

  if (fuse_dot != 0) {
    const int dot_row = lane / 2;
    const int dot_part = lane & 1;
    const int dot_tq = t_first + dot_row;
    float acc = 0.0f;
    if (dot_tq < seq) {
      const char* out_base =
          outs + consumer * kResidentBytes + dot_part * kResidentPanelBytes;
      const char* grad_base =
          douts + consumer * kResidentBytes + dot_part * kResidentPanelBytes;
      const int row_offset = dot_row * 128;
      const int swizzle = dot_row & 7;
#pragma unroll
      for (int chunk = 0; chunk < 8; ++chunk) {
        const int offset = row_offset + ((chunk ^ swizzle) * 16);
        const uint4 o_value =
            *reinterpret_cast<const uint4*>(out_base + offset);
        const uint4 d_value =
            *reinterpret_cast<const uint4*>(grad_base + offset);
        acc += FusedBf16Uint4Dot(o_value, d_value);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (dot_part == 0) {
      dot_stage[consumer * kAtomM + dot_row] = acc;
      if (dot_tq < seq) {
        const std::size_t index = cuda_kernels::AttentionStatsSlot(
            params, stats_stride, b, h, dot_tq);
        row_dot[index] = acc;
      }
    }
    hop::NamedBarrier<hop::kWarpgroupThreads>(kStatBarrier + consumer);
  }
  // The four lanes of a quad hold the same two query rows, so one of them
  // loads the statistics and broadcasts them.
  RowState state{};
  const int row_lane = (lane & 31) & ~3;
  if ((lane & 3) == 0) {
    state = LoadRowState(params, stats, fuse_dot != 0 ? nullptr : row_dot,
                         stats_stride, b, h, t_first + lane_row, seq);
    if (fuse_dot != 0) {
      state.dot[0] = dot_stage[consumer * kAtomM + lane_row];
      state.dot[1] = dot_stage[consumer * kAtomM + lane_row + 8];
    }
  }
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    state.max_log2[s] = __shfl_sync(0xffffffffu, state.max_log2[s], row_lane);
    state.inverse[s] = __shfl_sync(0xffffffffu, state.inverse[s], row_lane);
    state.dot[s] = __shfl_sync(0xffffffffu, state.dot[s], row_lane);
  }
  if (fuse_dot != 0 && (lane & 3) == 0) {
    const int stride =
        params.stats_row_stride > 0 ? params.stats_row_stride : seq;
    const std::size_t rows =
        static_cast<std::size_t>(params.batch) * params.num_heads * stride;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int tq = t_first + lane_row + 8 * s;
      if (tq >= seq) continue;
      const std::size_t index =
          cuda_kernels::AttentionStatsSlot(params, stats_stride, b, h, tq);
      float* saved = row_dot + rows + index * 3;
      saved[0] = state.max_log2[s];
      saved[1] = state.inverse[s];
      saved[2] = state.dot[s];
    }
  }

  float dqacc[kTileSlots];
#pragma unroll
  for (int i = 0; i < kTileSlots; ++i) dqacc[i] = 0.0f;
  hop::FenceAccumulator<kTileSlots>(dqacc);

  for (int tile = 0; tile < visible_tiles; ++tile) {
    const int stage = tile % kGradStages;
    hop::BarrierWait(&filled[stage], (tile / kGradStages) & 1);
    hop::FenceAsyncShared();
    hop::DeclareSharedOperand(keys + stage * kRingBytes, kRingBytes);
    hop::DeclareSharedOperand(values + stage * kRingBytes, kRingBytes);
    // One staged tile holds two score steps. Each half addresses its sixty-four
    // key rows inside the panel, so the score and output-gradient operands
    // stay in the sixty-four-key form the accumulator and register map state.
    constexpr int kHalfPanelOffset =
        kGradKeys * 64 * static_cast<int>(sizeof(CudaBf16));
    for (int half = 0; half < 2; ++half) {
      const int key_base =
          (first_tile + tile) * kGradTileKeys + half * kGradKeys;
      if (key_base >= kv_len) continue;
      if (key_base + kGradKeys - 1 < first_key || key_base > last_key) {
        continue;
      }
      const char* key_ring =
          keys + stage * kRingBytes + half * kHalfPanelOffset;
      const char* value_ring =
          values + stage * kRingBytes + half * kHalfPanelOffset;
      const hop::MatrixDescriptor key_k = PanelDescriptor(key_ring);
      const hop::MatrixDescriptor value_k = PanelDescriptor(value_ring);
      const hop::MatrixDescriptor key_mn = hop::MakeMatrixDescriptor(
          key_ring, MnLeadingBytes(kGradTileKeys), kSwizzledStrideBytes,
          hop::OperandLayout::kSwizzled128, 0, hop::Major::kMN);
      const int key_end = key_base + kGradKeys - 1;
      bool full = key_end < kv_len;
      if (params.causal || params.window_right >= 0) {
        const int right = params.causal ? 0 : params.window_right;
        full = full && key_end - qpos_base <= right;
      }
      if (params.window_left >= 0) {
        full = full && qpos_base + kAtomM - 1 - key_base <= params.window_left;
      }
      if (full) {
        QueryGradStep<false>(query_tile, dout_tile, key_k, value_k, key_mn,
                             log2_scale, lane, qpos_base, key_base, mask, state,
                             dqacc);
      } else {
        QueryGradStep<true>(query_tile, dout_tile, key_k, value_k, key_mn,
                            log2_scale, lane, qpos_base, key_base, mask, state,
                            dqacc);
      }
    }
    hop::BarrierArrive(&released[stage]);
  }

  // The epilogue: the query gradient scaled by the softmax scale, staged
  // through the key ring, which the last step drained. Both consumer
  // warpgroups states the barrier first, because the ring tile one of them is
  // still reading is inside the region the other stages into.
  hop::NamedBarrier<kConsumers * hop::kWarpgroupThreads>(kEpilogueBarrier);
  const int first_row = t0 + query_offset;
  const int valid_rows =
      first_row < seq ? (seq - first_row < kAtomM ? seq - first_row : kAtomM)
                      : 0;
  hop::NamedBarrier<hop::kWarpgroupThreads>(2 + consumer);
  ComputeType* destination =
      params.q_head_major
          ? dq + ((static_cast<std::size_t>(b) * heads + h) * seq + first_row) *
                     kDim
          : dq + ((static_cast<std::size_t>(b) * seq + first_row) * heads + h) *
                     kDim;
  const int stride = params.q_head_major ? kDim : heads * kDim;
  StoreTile(dqacc, scale * state.inverse[0], scale * state.inverse[1], lane,
            kStoreBarrier + consumer, keys + consumer * kEpilogueBytes,
            destination, stride, valid_rows);
}

}  // namespace

// --- The key-and-value-gradient tile ---------------------------------------

namespace {

// One block of `kKvBr` key rows of one `(batch, key/value head)` pair. It walks
// every query block whose window meets its rows and every query head of the
// group, and it keeps both gradient accumulators in registers across the walk.
__global__ __launch_bounds__(kThreads) void HopperKeyValueGradKernel(
    const AttentionParams params, const __grid_constant__ CUtensorMap q_low,
    const __grid_constant__ CUtensorMap q_high,
    const __grid_constant__ CUtensorMap dout_low,
    const __grid_constant__ CUtensorMap dout_high,
    const __grid_constant__ CUtensorMap key_low,
    const __grid_constant__ CUtensorMap key_high,
    const __grid_constant__ CUtensorMap value_low,
    const __grid_constant__ CUtensorMap value_high,
    const float* __restrict__ stats, const float* __restrict__ row_dot,
    ComputeType* __restrict__ dk, ComputeType* __restrict__ dv,
    const int prepared_stats) {
  extern __shared__ __align__(1024) char smem[];
  char* keys = smem;
  char* values = keys + kKvResidentBytes;
  char* queries = values + kKvResidentBytes;
  char* douts = queries + kKvStages * kKvRingBytes;
  float* stat_stage =
      reinterpret_cast<float*>(douts + kKvStages * kKvRingBytes);

  __shared__ __align__(8) std::uint64_t resident;
  __shared__ __align__(8) std::uint64_t filled[kKvStages];
  __shared__ __align__(8) std::uint64_t released[kKvStages];

  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_heads = cuda_kernels::KvHeadCountDev(params);
  const int kv_len = params.kv_len > 0 ? params.kv_len : seq;
  const int stats_stride =
      params.stats_row_stride > 0 ? params.stats_row_stride : seq;
  const int k_lo = static_cast<int>(blockIdx.x) * kKvBr;
  const int kvh = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int warpgroup = static_cast<int>(threadIdx.x) / hop::kWarpgroupThreads;
  const int lane = static_cast<int>(threadIdx.x) % hop::kWarpgroupThreads;

  // The query rows whose window meets this key block, which is the family's own
  // derivation: causality bounds them from below through the first key, the
  // left window from above, and the right window from below again.
  const int k_hi = k_lo + kKvBr - 1;
  int qpos_lo = k_lo;
  if (!params.causal && params.window_right >= 0) {
    qpos_lo = k_lo - params.window_right;
  }
  long long qpos_hi = params.window_left >= 0
                          ? static_cast<long long>(k_hi) + params.window_left
                          : kv_len - 1;
  if (qpos_hi > kv_len - 1) qpos_hi = kv_len - 1;
  const int offset = kv_len - seq;
  int row_lo = qpos_lo - offset;
  int row_hi = static_cast<int>(qpos_hi) - offset;
  if (row_lo < 0) row_lo = 0;
  if (row_hi > seq - 1) row_hi = seq - 1;
  if (row_hi < row_lo) row_hi = row_lo - 1;
  const int first_block = (row_lo / kKvTileStage) * kKvTileStage;
  const int blocks =
      row_hi < row_lo ? 0 : (row_hi - first_block) / kKvTileStage + 1;

  const int group = heads / kv_heads > 0 ? heads / kv_heads : 1;
  const int head_first = kvh * group;
  const int head_last = kvh == kv_heads - 1 ? heads : (kvh + 1) * group;
  const int heads_in_group = head_last - head_first;
  const int steps = blocks * heads_in_group;

  if (threadIdx.x == 0) {
    hop::BarrierInit(&resident, 1);
    for (int stage = 0; stage < kKvStages; ++stage) {
      hop::BarrierInit(&filled[stage], 1);
      hop::BarrierInit(&released[stage], kConsumers * hop::kWarpgroupThreads);
    }
  }
  __syncthreads();

  if (warpgroup == 0) {
    // The producer: the resident pair once, then four copies a step.
    hop::RegistersGive<kProducerRegisters>();
    if (threadIdx.x == 0) {
      hop::BarrierExpectTx(&resident, kKvResidentBytesTotal);
      const int coordinates[4] = {0, kvh, k_lo, b};
      hop::TmaLoad<4>(keys, key_low, coordinates, &resident);
      hop::TmaLoad<4>(keys + kKvResidentPanelBytes, key_high, coordinates,
                      &resident);
      hop::TmaLoad<4>(values, value_low, coordinates, &resident);
      hop::TmaLoad<4>(values + kKvResidentPanelBytes, value_high, coordinates,
                      &resident);
      for (int step = 0; step < steps; ++step) {
        const int tq0 = first_block + (step / heads_in_group) * kKvTileStage;
        const int h = head_first + step % heads_in_group;
        const int stage = step % kKvStages;
        const unsigned phase = static_cast<unsigned>((step / kKvStages) & 1);
        if (step >= kKvStages) {
          hop::BarrierWait(&released[stage], static_cast<int>(phase ^ 1u));
        }
        hop::BarrierExpectTx(&filled[stage], kKvStageBytes);
        // The query's map states the axes of the layout it was built for: the
        // head-major form is `[batch, heads, seq, dim]` and the model stream is
        // `[batch, seq, heads, dim]`, so the box's two middle coordinates swap.
        // The output gradient keeps the model stream in both cases.
        const int query_coordinates[4] = {0, params.q_head_major ? tq0 : h,
                                          params.q_head_major ? h : tq0, b};
        const int dout_coordinates[4] = {0, h, tq0, b};
        char* query_stage = queries + stage * kKvRingBytes;
        char* dout_stage = douts + stage * kKvRingBytes;
        hop::TmaLoad<4>(query_stage, q_low, query_coordinates, &filled[stage]);
        hop::TmaLoad<4>(query_stage + kKvRingPanelBytes, q_high,
                        query_coordinates, &filled[stage]);
        hop::TmaLoad<4>(dout_stage, dout_low, dout_coordinates, &filled[stage]);
        hop::TmaLoad<4>(dout_stage + kKvRingPanelBytes, dout_high,
                        dout_coordinates, &filled[stage]);
      }
    }
    return;
  }

  const int consumer = warpgroup - 1;
  hop::RegistersTake<kKvConsumerRegisters>();
  const float scale =
      params.scale > 0.0f ? params.scale : rsqrtf(static_cast<float>(kDim));
  const float log2_scale = scale * kLog2e;
  const MaskBounds mask{kv_len, params.causal ? 1 : 0, params.window_left,
                        params.window_right};
  const int key_base = k_lo + consumer * kAtomM;

  const hop::MatrixDescriptor key_a =
      PanelDescriptor(keys + consumer * (kAtomM / 8) * kSwizzledStrideBytes);
  const hop::MatrixDescriptor value_a =
      PanelDescriptor(values + consumer * (kAtomM / 8) * kSwizzledStrideBytes);
  hop::DeclareSharedOperand(keys, kKvResidentBytes);
  hop::DeclareSharedOperand(values, kKvResidentBytes);

  float dkacc[kTileSlots];
  float dvacc[kTileSlots];
#pragma unroll
  for (int i = 0; i < kTileSlots; ++i) dkacc[i] = 0.0f;
#pragma unroll
  for (int i = 0; i < kTileSlots; ++i) dvacc[i] = 0.0f;
  hop::FenceAccumulator<kTileSlots>(dkacc);
  hop::FenceAccumulator<kTileSlots>(dvacc);

  hop::BarrierWait(&resident, 0);
  hop::FenceAsyncShared();
  float* own_stats = stat_stage + consumer * kKvStatFloats;
  // One warpgroup barrier before and after the per-step staging of the three
  // per-query values, which the accumulator columns read.
  // The smallest and largest stream positions a query can occupy and still
  // see any key of this consumer's sixty-four-key tile. A step outside that
  // range is entirely hidden and skips its products.
  const int consumer_key_lo = k_lo + consumer * kAtomM;
  const int consumer_key_hi = consumer_key_lo + kAtomM - 1 < kv_len - 1
                                  ? consumer_key_lo + kAtomM - 1
                                  : kv_len - 1;
  int query_lo_visible = consumer_key_lo;
  if (!params.causal && params.window_right >= 0) {
    query_lo_visible = consumer_key_lo - params.window_right;
  } else if (!params.causal) {
    query_lo_visible = 0;
  }
  int query_hi_visible = kv_len - 1;
  if (params.window_left >= 0) {
    query_hi_visible = consumer_key_hi + params.window_left;
    if (query_hi_visible > kv_len - 1) query_hi_visible = kv_len - 1;
  }
  if (params.window_right >= 0 && params.causal) {
    // Causal already bounds the high end for a key, and the right window
    // bounds the low end when there is one.
    if (query_lo_visible < consumer_key_lo - params.window_right) {
      query_lo_visible = consumer_key_lo - params.window_right;
    }
  }

  for (int step = 0; step < steps; ++step) {
    const int tq0_tile = first_block + (step / heads_in_group) * kKvTileStage;
    const int h = head_first + step % heads_in_group;
    const int stage = step % kKvStages;
    // Stage the statistics before waiting for the ring, so the global loads
    // overlap the copy engine's transfer of the query and output gradient.
    hop::NamedBarrier<hop::kWarpgroupThreads>(kStatBarrier + consumer);
    const int stat_stride_plane =
        params.stats_row_stride > 0 ? params.stats_row_stride : seq;
    const std::size_t stat_rows = static_cast<std::size_t>(params.batch) *
                                  params.num_heads * stat_stride_plane;
    for (int idx = lane; idx < kKvTileStage; idx += hop::kWarpgroupThreads) {
      const int tq = tq0_tile + idx;
      float maximum = 0.0f;
      float inverse = 0.0f;
      float dot = 0.0f;
      if (tq < seq) {
        const std::size_t index =
            cuda_kernels::AttentionStatsSlot(params, stats_stride, b, h, tq);
        if (prepared_stats != 0) {
          const float* saved = row_dot + stat_rows + index * 3;
          maximum = saved[0];
          inverse = saved[1];
          dot = saved[2];
        } else {
          const float saved_value = stats[index * 2];
          const float sum = stats[index * 2 + 1];
          maximum = saved_value * kLog2e;
          inverse = sum > 0.0f ? FastReciprocal(sum) : 0.0f;
          dot = row_dot != nullptr ? row_dot[index] : 0.0f;
        }
      }
      const int half = idx / kKvStage;
      const int offset_in_half = idx - half * kKvStage;
      float* half_stats = own_stats + half * kKvStatStepFloats;
      half_stats[offset_in_half] = maximum;
      half_stats[kKvStage + offset_in_half] = inverse;
      half_stats[2 * kKvStage + offset_in_half] = dot;
    }
    hop::NamedBarrier<hop::kWarpgroupThreads>(kStatBarrier + consumer);
    hop::BarrierWait(&filled[stage], (step / kKvStages) & 1);
    hop::FenceAsyncShared();

    const char* query_stage = queries + stage * kKvRingBytes;
    const char* dout_stage = douts + stage * kKvRingBytes;
    constexpr int kHalfRingOffset =
        kKvStage * 64 * static_cast<int>(sizeof(CudaBf16));
    for (int half = 0; half < 2; ++half) {
      const int tq0 = tq0_tile + half * kKvStage;
      if (tq0 >= seq) continue;
      const int q_first = offset + tq0;
      const int q_last = q_first + kKvStage - 1;
      if (q_last < query_lo_visible || q_first > query_hi_visible) continue;
      const char* query_half = query_stage + half * kHalfRingOffset;
      const char* dout_half = dout_stage + half * kHalfRingOffset;
      const hop::MatrixDescriptor query_k = PanelDescriptor(query_half);
      const hop::MatrixDescriptor dout_k = PanelDescriptor(dout_half);
      hop::DeclareSharedOperand(query_stage, kKvRingBytes);
      hop::DeclareSharedOperand(dout_stage, kKvRingBytes);
      const hop::MatrixDescriptor query_mn = hop::MakeMatrixDescriptor(
          query_half, MnLeadingBytes(kKvTileStage), kSwizzledStrideBytes,
          hop::OperandLayout::kSwizzled128, 0, hop::Major::kMN);
      const hop::MatrixDescriptor dout_mn = hop::MakeMatrixDescriptor(
          dout_half, MnLeadingBytes(kKvTileStage), kSwizzledStrideBytes,
          hop::OperandLayout::kSwizzled128, 0, hop::Major::kMN);

      const float* half_stats = own_stats + half * kKvStatStepFloats;
      const int query_first = offset + tq0;
      const int query_last = query_first + kKvStage - 1;
      const int key_end = key_base + kAtomM - 1;
      bool full = tq0 + kKvStage <= seq && key_end < kv_len;
      if (params.causal || params.window_right >= 0) {
        const int right = params.causal ? 0 : params.window_right;
        full = full && key_end - query_first <= right;
      }
      if (params.window_left >= 0) {
        full = full && query_last - key_base <= params.window_left;
      }
      if (full) {
        KvGradStep<false>(key_a, value_a, query_k, query_mn, dout_k, dout_mn,
                          half_stats, log2_scale, lane, key_base, tq0, offset,
                          seq, mask, dkacc, dvacc);
      } else {
        KvGradStep<true>(key_a, value_a, query_k, query_mn, dout_k, dout_mn,
                         half_stats, log2_scale, lane, key_base, tq0, offset,
                         seq, mask, dkacc, dvacc);
      }
    }
    hop::BarrierArrive(&released[stage]);
  }

  // The two gradient epilogues, staged into the two rings the last step freed.
  const int valid_rows = k_lo + consumer * kAtomM < kv_len
                             ? (kv_len - (k_lo + consumer * kAtomM) < kAtomM
                                    ? kv_len - (k_lo + consumer * kAtomM)
                                    : kAtomM)
                             : 0;
  const std::size_t base =
      (static_cast<std::size_t>(b) * kv_len + k_lo + consumer * kAtomM) *
          kv_heads * kDim +
      static_cast<std::size_t>(kvh) * kDim;
  hop::NamedBarrier<kConsumers * hop::kWarpgroupThreads>(kEpilogueBarrier);
  StoreTile(dkacc, scale, scale, lane, kStoreBarrier + consumer,
            queries + consumer * kEpilogueBytes, dk + base, kv_heads * kDim,
            valid_rows);
  StoreTile(dvacc, 1.0f, 1.0f, lane, kStoreBarrier + consumer,
            douts + consumer * kEpilogueBytes, dv + base, kv_heads * kDim,
            valid_rows);
}

}  // namespace

// --- The host side ----------------------------------------------------------

namespace {

using EncodeTiledFunction =
    CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                 const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFunction EncodeTiled() {
  static EncodeTiledFunction function = nullptr;
  if (function == nullptr) {
    void* pointer = nullptr;
    const cudaError_t status = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &pointer, cudaEnableDefault);
    if (status != cudaSuccess || pointer == nullptr) {
      std::fprintf(stderr, "fatal: no cuTensorMapEncodeTiled: %s\n",
                   cudaGetErrorString(status));
      std::exit(1);
    }
    function = reinterpret_cast<EncodeTiledFunction>(pointer);
  }
  return function;
}

//: One panel map of a rank-four tensor whose innermost axis is the head width.
//: The axes are the tensor's own, innermost first, and the encoder requires a
//: stride to rise from one axis to the next. `rows` is the staged row count,
//: which is the box height, and `panel` names the two halves of the head width.
bool MakeStagedMap(CUtensorMap* map, const void* source, int panel,
                   const cuuint32_t (&box)[4], const cuuint64_t* dims,
                   const cuuint64_t* strides) {
  const void* base =
      static_cast<const char*>(source) + static_cast<std::size_t>(panel) * 128;
  const cuuint32_t element[4] = {1, 1, 1, 1};
  const CUresult status = EncodeTiled()(
      map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(base), dims,
      strides, box, element, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "fatal: a backward tensor map was refused (%d)\n",
                 static_cast<int>(status));
    std::exit(1);
  }
  return true;
}

//: Both panels of a key, value, output, or gradient tensor laid out
//: `[batch, rows, heads, dim]`.
void MakeRowMaps(CUtensorMap* low, CUtensorMap* high, const void* source,
                 int rows, int heads, int batch, int staged_rows) {
  const cuuint64_t dims[4] = {64, static_cast<cuuint64_t>(heads),
                              static_cast<cuuint64_t>(rows),
                              static_cast<cuuint64_t>(batch)};
  const cuuint64_t strides[3] = {
      static_cast<cuuint64_t>(kDim) * sizeof(CudaBf16),
      static_cast<cuuint64_t>(heads) * kDim * sizeof(CudaBf16),
      static_cast<cuuint64_t>(rows) * heads * kDim * sizeof(CudaBf16)};
  const cuuint32_t box[4] = {64, 1, static_cast<cuuint32_t>(staged_rows), 1};
  MakeStagedMap(low, source, /*panel=*/0, box, dims, strides);
  MakeStagedMap(high, source, /*panel=*/1, box, dims, strides);
}

//: Both panels of the query, which is `[batch, heads, seq, dim]` when
//: `q_head_major` holds and `[batch, seq, heads, dim]` otherwise, and of the
//: output gradient, which keeps the model stream.
//:
//: The box states the staged rows on the axis that holds them, so the two
//: layouts differ in the box and not only in the strides: the head-major form
//: puts the sequence axis second.
void MakeQueryMaps(CUtensorMap* low, CUtensorMap* high, const void* source,
                   int seq, int heads, int batch, int staged_rows,
                   bool head_major) {
  const cuuint64_t dims[4] = {64,
                              static_cast<cuuint64_t>(head_major ? seq : heads),
                              static_cast<cuuint64_t>(head_major ? heads : seq),
                              static_cast<cuuint64_t>(batch)};
  const cuuint64_t strides[3] = {
      static_cast<cuuint64_t>(kDim) * sizeof(CudaBf16),
      static_cast<cuuint64_t>(head_major ? seq : heads) * kDim *
          sizeof(CudaBf16),
      static_cast<cuuint64_t>(seq) * heads * kDim * sizeof(CudaBf16)};
  const cuuint32_t box[4] = {
      64, static_cast<cuuint32_t>(head_major ? staged_rows : 1),
      static_cast<cuuint32_t>(head_major ? 1 : staged_rows), 1};
  MakeStagedMap(low, source, /*panel=*/0, box, dims, strides);
  MakeStagedMap(high, source, /*panel=*/1, box, dims, strides);
}

// Requests the opt-in shared-memory budget of both kernels once.
void ConfigureBackwardSharedMemory() {
  static const bool configured = [] {
    cudaFuncSetAttribute(reinterpret_cast<const void*>(HopperQueryGradKernel),
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kGradSharedBytes);
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(HopperKeyValueGradKernel),
        cudaFuncAttributeMaxDynamicSharedMemorySize, kKvSharedBytes);
    return true;
  }();
  (void)configured;
}

}  // namespace

bool UseHopperAttentionBackward(const AttentionParams& p, bool have_out) {
  // The tile takes the backward on the forward's conditions and one of its own:
  // the row dot reads the forward output, so a caller that states none keeps
  // the family.
  if (!have_out) return false;
  if (p.head_dim != kDim) return false;
  return UseHopperAttention(p);
}

void LaunchHopperAttentionBackward(const AttentionParams& params,
                                   const ComputeType* q, const ComputeType* k,
                                   const ComputeType* v, const float* stats,
                                   const ComputeType* dout,
                                   const float* row_dot, ComputeType* dq,
                                   ComputeType* dk, ComputeType* dv,
                                   const ComputeType* out) {
  ConfigureBackwardSharedMemory();
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int kv_heads = cuda_kernels::KvHeadCountDev(params);
  const CudaBf16* key = reinterpret_cast<const CudaBf16*>(k);
  const CudaBf16* value = reinterpret_cast<const CudaBf16*>(v);
  const CudaBf16* query = reinterpret_cast<const CudaBf16*>(q);
  const CudaBf16* doutput = reinterpret_cast<const CudaBf16*>(dout);

  // The query-gradient kernel reads the two rings the forward stages, at the
  // key tile of its own step.
  CUtensorMap q_res_low{};
  CUtensorMap q_res_high{};
  CUtensorMap dout_res_low{};
  CUtensorMap dout_res_high{};
  MakeQueryMaps(&q_res_low, &q_res_high, query, params.seq, params.num_heads,
                params.batch, kAtomM, params.q_head_major);
  MakeQueryMaps(&dout_res_low, &dout_res_high, doutput, params.seq,
                params.num_heads, params.batch, kAtomM, /*head_major=*/false);
  CUtensorMap out_res_low{};
  CUtensorMap out_res_high{};
  const int fuse_dot = out != nullptr ? 1 : 0;
  if (fuse_dot != 0) {
    MakeQueryMaps(&out_res_low, &out_res_high, out, params.seq,
                  params.num_heads, params.batch, kAtomM,
                  /*head_major=*/false);
  }
  CUtensorMap key_low{};
  CUtensorMap key_high{};
  CUtensorMap value_low{};
  CUtensorMap value_high{};
  MakeRowMaps(&key_low, &key_high, key, kv_len, kv_heads, params.batch,
              kGradTileKeys);
  MakeRowMaps(&value_low, &value_high, value, kv_len, kv_heads, params.batch,
              kGradTileKeys);

  const int kv_heads_for_grid = cuda_kernels::KvHeadCountDev(params);
  const int group_for_grid = params.num_kv_heads > 0 && kv_heads_for_grid > 0
                                 ? params.num_heads / kv_heads_for_grid
                                 : 1;
  const bool paired_grid = params.num_kv_heads > 0 && kv_heads_for_grid > 0 &&
                           params.num_heads % kv_heads_for_grid == 0 &&
                           group_for_grid % 2 == 0;
  const int rows_per_query_block = paired_grid ? kAtomM : kGradBr;
  const int query_y = paired_grid ? params.num_heads / 2 : params.num_heads;
  const dim3 query_grid(
      (params.seq + rows_per_query_block - 1) / rows_per_query_block, query_y,
      params.batch);
  cuda_backend::Launch(HopperQueryGradKernel, query_grid, dim3(kThreads),
                       kGradSharedBytes, params, q_res_low, q_res_high,
                       dout_res_low, dout_res_high, out_res_low, out_res_high,
                       key_low, key_high, value_low, value_high, stats,
                       const_cast<float*>(row_dot), dq, fuse_dot);

  // The key and value gradient kernel stages the resident pair at the block's
  // own width and the query and output-gradient rings at the step's.
  CUtensorMap kv_key_low{};
  CUtensorMap kv_key_high{};
  CUtensorMap kv_value_low{};
  CUtensorMap kv_value_high{};
  MakeRowMaps(&kv_key_low, &kv_key_high, key, kv_len, kv_heads, params.batch,
              kKvBr);
  MakeRowMaps(&kv_value_low, &kv_value_high, value, kv_len, kv_heads,
              params.batch, kKvBr);
  CUtensorMap q_low{};
  CUtensorMap q_high{};
  CUtensorMap dout_low{};
  CUtensorMap dout_high{};
  MakeQueryMaps(&q_low, &q_high, query, params.seq, params.num_heads,
                params.batch, kKvTileStage, params.q_head_major);
  MakeQueryMaps(&dout_low, &dout_high, doutput, params.seq, params.num_heads,
                params.batch, kKvTileStage, /*head_major=*/false);

  const dim3 key_grid((kv_len + kKvBr - 1) / kKvBr, kv_heads, params.batch);
  cuda_backend::Launch(HopperKeyValueGradKernel, key_grid, dim3(kThreads),
                       kKvSharedBytes, params, q_low, q_high, dout_low,
                       dout_high, kv_key_low, kv_key_high, kv_value_low,
                       kv_value_high, stats, row_dot, dk, dv, fuse_dot);
}

}  // namespace kernels
}  // namespace nanochat
