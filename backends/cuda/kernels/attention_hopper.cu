// The Hopper attention forward tile: the query tile in registers, both key and
// value rings filled by the copy engine, one producer warpgroup, and two
// consumer warpgroups that issue every product and wait on no global load.
//
// **The geometry.** One block owns `kBr` query rows of one `(batch, head)`
// pair: two consumer warpgroups of `kAtomM` rows each, so both of them share
// the one staged key tile of a step and the arithmetic of one staged byte is
// doubled by the second warpgroup. The key tile is `kAtomN` keys, which is the
// `n` extent of `wgmma.mma_async.m64n128k16`, and the head width is the `k`
// extent. Three stages of both rings are what the shared window holds beside
// the two query tiles: 224 of the 227 KiB a block may ask for.
//
// **The two rings.** The key ring and the value ring are staged in the
// swizzled panel form the copy engine fills. The score product reads the key
// ring as a k-major operand and the value product reads the value ring as an
// mn-major operand, so both rings feed a product directly and no transposition
// pass exists.
//
// **The roles.** A producer that issues the copies and no product and
// consumers that issue every product and no copy hand a stage over through two
// `mbarrier` objects, so neither side waits for the other beyond the tile in
// flight. `setmaxnreg` moves the register file between them: the producer gives
// back what it does not need and the consumers take it.
//
// **The measured rate.** The probe of `dev/kernels/wgmma_bench.cu` states this
// geometry as an upper bound. This file removes the value transposition from
// the producer's path and stages the query, key, and value rings with the copy
// engine.
//
// **What this file does not do.** It covers the forward of `head_dim` 128
// only, because the tile's key width is the instruction's and the head width is
// its pass depth. It writes the output and both statistics of the family
// unchanged, so the backward of `docs/attention.md` [The flash kernel] reads
// them as it does today.
//
// The tile is architecture conditional: the target states `archs = ["sm_90a"]`,
// which replaces the command line for that target alone, so no build command
// carries an arch flag and the default build stays at the tree's architecture.
// The tripwire below refuses a device build that names another architecture,
// and every build that does not compile this file links
// `attention_hopper_absent.cc` instead.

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
    "attention_hopper.cu needs sm_90a; its target states archs = [\"sm_90a\"]"
#endif

namespace nanochat {
namespace kernels {
namespace {

using hopper_tile::FloatWords;
using hopper_tile::kElementsPerGroup;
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

// --- The geometry -----------------------------------------------------------

//: The head width, which is the `k` extent of both products and the `n` extent
//: of the value product. The forward of any other width keeps the family.
constexpr int kDim = 128;

//: Query rows of one consumer warpgroup, keys of one staged tile, and the `k`
//: extent of one atom. The first is the `m` extent of the instruction.
constexpr int kAtomM = 64;
constexpr int kAtomN = 128;
constexpr int kAtomK = 16;

//: The atoms of one product: over the head width for the score, over the key
//: width for the value.
constexpr int kAtoms = kDim / kAtomK;
constexpr int kKeyAtoms = kAtomN / kAtomK;

//: The consumer warpgroups of a block and the query rows it owns, the ring
//: depth, and the threads of the block: one producer warpgroup beside the
//: consumers.
constexpr int kConsumers = 2;
constexpr int kBr = kConsumers * kAtomM;
constexpr int kStages = 3;
constexpr int kThreads = (1 + kConsumers) * hop::kWarpgroupThreads;

//: The accumulator slots of one thread. The score tile is `kAtomM` rows by
//: `kAtomN` keys and the output tile is the same rows by the head width, so one
//: column loop reads both.
constexpr int kScoreSlots = kAtomM * kAtomN / hop::kWarpgroupThreads;
constexpr int kOutputSlots = kAtomM * kDim / hop::kWarpgroupThreads;
static_assert(kScoreSlots == kOutputSlots,
              "one slot loop must cover the score and the output tile");

//: The shared footprint of one tile of each ring, and of the whole block: the
//: query tile of every consumer, the key ring, and the value ring. The value
//: ring keeps the swizzled panel form the copy engine fills and the value
//: product reads it as an mn-major operand, so no transposition pass and no
//: raw ring exist.
constexpr int kQueryBytes = kAtomM * kDim * sizeof(CudaBf16);
constexpr int kKeyBytes = kAtomN * kDim * sizeof(CudaBf16);
constexpr int kValueBytes = kAtomN * kDim * sizeof(CudaBf16);
constexpr int kPanelBytes = kAtomN * 64 * sizeof(CudaBf16);
constexpr int kSharedBytes =
    kConsumers * kQueryBytes + kStages * (kKeyBytes + kValueBytes);

//: The largest dynamic shared-memory request the GPU accepts, which this block
//: must stay under. One block per multiprocessor is the schedule.
constexpr int kSmemCeiling = 227 * 1024;
static_assert(kSharedBytes <= kSmemCeiling,
              "one block of this tile must fit the shared window");

//: The bytes one stage of both rings states to its barrier: four boxes, two
//: panels of the key tile and two of the value tile.
constexpr int kStageBytes = 4 * kPanelBytes;

//: The shared tile the epilogue stages: one row of the head width plus eight
//: elements, so the four lanes that hold one row do not all address one bank.
//: The last step drains the key ring, so the epilogue reuses it and asks for no
//: shared memory of its own.
constexpr int kEpilogueStride = kDim + 8;
constexpr int kEpilogueBytes = kAtomM * kEpilogueStride * sizeof(CudaBf16);
static_assert(kConsumers * kEpilogueBytes <= kStages * kKeyBytes,
              "the epilogue stages into the key ring, which the last step "
              "frees");

//: The register budget of the two roles. The producer holds addresses, loop
//: counters, and a staging slice; the consumers hold two accumulators, the
//: probability tile, and the online-softmax state. The total over a block of
//: 384 threads stays inside the 65,536 registers of one multiprocessor:
//: 128 by 32 and 256 by 224 is 61,440.
constexpr int kProducerRegisters = 24;
constexpr int kConsumerRegisters = 240;

//: The panel step of a staged copy box, in sixteen-byte units: four atoms fill
//: one panel of sixty-four columns.
constexpr int kPanelStepUnits = 1024;
//: The mn-major value operand names the head width as its output axis, so the
//: stride between the two staged panels is the bytes of one row of keys. Each
//: sixteen-key atom advances sixteen hundred-and-twenty-eight-byte rows.
constexpr int MnLeadingBytes(int rows) { return rows * 64 * sizeof(CudaBf16); }
constexpr int kMnAtomUnits = kAtomK * 64 * sizeof(CudaBf16) / 16;
//: One query tile is two swizzled panels of sixty-four head-width values and
//: sixty-four query rows, the form the copy engine fills and the score product
//: reads as its k-major first operand.
constexpr int kQueryPanelBytes = kAtomM * 64 * sizeof(CudaBf16);
constexpr int kQueryPanelStepUnits = kQueryPanelBytes / 16;

// --- The staging ------------------------------------------------------------

static_assert(2 * kQueryPanelBytes == kQueryBytes,
              "the two staged query panels must fill the query tile");
static_assert(2 * MnLeadingBytes(kAtomN) == kValueBytes,
              "the two staged panels must fill the value ring");
static_assert(kKeyAtoms * kMnAtomUnits * 16 == kPanelBytes,
              "the value atoms must span one staged panel");

// --- One step of the tile ---------------------------------------------------

// One step: the score product over the whole head width, the mask, the row
// maximum, the exponentials and the row sum, the rescale of the output
// accumulator, the rounding of the probability tile, and the value product
// with that tile as its first operand in registers.
//
// `kMask` states a tile that is not fully visible for every row of the
// warpgroup: the causal boundary, the window boundary, or a last key tile that
// runs past the sequence. A row whose whole tile is hidden keeps the step out
// of its running state, so the two sentinels never meet in a subtraction. A
// fully visible tile compiles without the branch, the compare, and the select,
// and `kMask` false is the common case of a dense band.
//
// `qpos_base` is the stream position of the first query row of the calling
// warpgroup and `key_base` the position of the first key of the tile, because
// the mask is stated in model positions and not in tile offsets.
template <bool kMask>
__device__ __forceinline__ void FlashStep(
    hop::MatrixDescriptor query, hop::MatrixDescriptor key,
    hop::MatrixDescriptor value, float log2_scale, int lane, int qpos_base,
    int key_base, const MaskBounds& mask, float (&running_max)[2],
    float (&running_sum)[2], float (&output)[kOutputSlots]) {
  // The score product. The first atom overwrites, so the accumulator carries no
  // score of the step before it.
  FloatWords<kScoreSlots> score;
#pragma unroll
  for (int i = 0; i < kScoreSlots; ++i) score.f[i] = 0.0f;
  hop::FenceAccumulator<kScoreSlots>(score.f);
  hop::Fence();
#pragma unroll
  for (int atom = 0; atom < kAtoms; ++atom) {
    // Both operands are swizzled panels of sixty-four columns: four atoms sit
    // in one panel and the fifth jumps a panel. The query panel is sixty-four
    // rows and the key panel is `kAtomN` rows, so their panel steps differ.
    const int query_units =
        (atom / 4) * kQueryPanelStepUnits + (atom % 4) * kSwizzledAtomUnits;
    const int key_units =
        (atom / 4) * kPanelStepUnits + (atom % 4) * kSwizzledAtomUnits;
    hop::ScoreAtom<kAtomN>(hop::MatrixDescriptor{query.bits + query_units},
                           hop::MatrixDescriptor{key.bits + key_units}, score.f,
                           atom != 0);
  }
  hop::Commit();
  hop::Wait<0>();
  hop::FenceAccumulator<kScoreSlots>(score.f);

  // The mask, and the row maximum in base-two units. The maximum is monotone
  // under a positive scale, so the raw score is reduced and the one reduced
  // value is scaled.
  float tile_max[2] = {kNegInf, kNegInf};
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
      // One unsigned compare answers "outside [row_lo, row_lo + row_len)".
      // A key past the sequence or an empty row gives a length of zero, and
      // every key is then outside.
      if (static_cast<unsigned>(key_pos - row_lo[slot]) >=
          static_cast<unsigned>(row_len[slot])) {
        score.f[i] = kNegInf;
      }
    }
    tile_max[slot] = fmaxf(tile_max[slot], score.f[i]);
  }

  float new_max[2] = {running_max[0], running_max[1]};
  float rescale[2] = {1.0f, 1.0f};
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    tile_max[slot] =
        fmaxf(tile_max[slot], __shfl_xor_sync(0xFFFFFFFFu, tile_max[slot], 1));
    tile_max[slot] =
        fmaxf(tile_max[slot], __shfl_xor_sync(0xFFFFFFFFu, tile_max[slot], 2));
    tile_max[slot] *= log2_scale;
    new_max[slot] = fmaxf(running_max[slot], tile_max[slot]);
    // A row maximum that did not move gives a factor of exactly 1, which is
    // the state of a hidden tile and of a row that has seen no key yet.
    rescale[slot] = cuda_kernels::FastExp2(running_max[slot] - new_max[slot]);
  }

  // The exponentials and the row sum, in the same two reductions. A hidden row
  // contributes nothing, so its sentinel never reaches the exponential pipe.
  float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < kScoreSlots; ++i) {
    const int slot = (i / 2) % 2;
    const float probability =
        cuda_kernels::FastExp2(fmaf(score.f[i], log2_scale, -new_max[slot]));
    score.f[i] = probability;
    tile_sum[slot] += probability;
  }
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    tile_sum[slot] += __shfl_xor_sync(0xFFFFFFFFu, tile_sum[slot], 1);
    tile_sum[slot] += __shfl_xor_sync(0xFFFFFFFFu, tile_sum[slot], 2);
    running_sum[slot] = running_sum[slot] * rescale[slot] + tile_sum[slot];
    running_max[slot] = new_max[slot];
  }

  // The output accumulator holds the earlier steps under the earlier maximum,
  // so every slot is rescaled before this step's value product adds to it.
#pragma unroll
  for (int i = 0; i < kOutputSlots; ++i) {
    output[i] *= rescale[(i / 2) % 2];
  }

  // The probability operand: two keys a register, from the score slots of this
  // same lane, low half of the register first. One conversion a pair, which is
  // half what two scalar forms and an or cost. The map is a bijection, so no
  // probability leaves the lane that holds its score.
  // The packed probabilities overwrite the lower half of the score register
  // buffer, so the operand costs no second register array.
#pragma unroll
  for (int word = 0; word < kScoreSlots / 2; ++word) {
    const __nv_bfloat162 pair =
        __floats2bfloat162_rn(score.f[2 * word], score.f[2 * word + 1]);
    std::memcpy(&score.u[word], &pair, sizeof(std::uint32_t));
  }
  auto& probability =
      *reinterpret_cast<std::uint32_t (*)[kKeyAtoms][4]>(score.u);
  hop::FencePacked<kKeyAtoms * 4>(&probability[0][0]);
  hop::Fence();
#pragma unroll
  for (int atom = 0; atom < kKeyAtoms; ++atom) {
    // The value tile keeps the swizzled panel form the copy engine fills: the
    // head width is contiguous, so it is an mn-major operand and one atom
    // advances sixteen key rows of that panel.
    hop::ValueAtom<hop::Major::kMN>(
        probability[atom],
        hop::MatrixDescriptor{value.bits + atom * kMnAtomUnits}, output);
  }
  // The value product stays in flight across the step boundary. The next
  // step's score product commits behind it and the wait there drains both, so
  // the tensor pipe stays fed while the stage handoff runs.
  hop::Commit();
}

// --- The tile ---------------------------------------------------------------

// One block of `kBr` query rows of one `(batch, head)` pair. The producer
// warpgroup issues four tiled copies a stage into the swizzled panel form; the
// two consumer warpgroups each own `kAtomM` query rows and run one step a
// staged key tile. The value product reads its panel as an mn-major operand,
// so no transposition pass stands between the copy and the product.
//
// The four maps are the two panels of the key tensor and the two of the value
// tensor, each a rank-four map over `(head width, key, kv head, batch)` in the
// swizzled form. They are built per call, as the warpgroup GEMM builds its own,
// so a pointer that moves between layers needs no cache.
__global__ __launch_bounds__(kThreads) void HopperForwardKernel(
    const AttentionParams params, const __grid_constant__ CUtensorMap query_low,
    const __grid_constant__ CUtensorMap query_high,
    const __grid_constant__ CUtensorMap key_low,
    const __grid_constant__ CUtensorMap key_high,
    const __grid_constant__ CUtensorMap value_low,
    const __grid_constant__ CUtensorMap value_high,
    ComputeType* __restrict__ out, float* __restrict__ stats) {
  extern __shared__ __align__(1024) char smem[];
  char* query = smem;
  char* keys = query + kConsumers * kQueryBytes;
  char* values = keys + kStages * kKeyBytes;

  __shared__ __align__(8) std::uint64_t query_filled;
  __shared__ __align__(8) std::uint64_t filled[kStages];
  __shared__ __align__(8) std::uint64_t released[kStages];

  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_len = params.kv_len > 0 ? params.kv_len : seq;
  // Schedule the long query blocks first within each group, so the group's
  // key/value data stays hot in L2 and the last block of a group is short.
  const int qblock =
      static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
  const int t0 = qblock * kBr;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int kvh = cuda_kernels::KvHeadDev(h, heads, params.num_kv_heads);
  const int warpgroup = static_cast<int>(threadIdx.x) / hop::kWarpgroupThreads;
  const int lane = static_cast<int>(threadIdx.x) % hop::kWarpgroupThreads;

  // The visible keys of the block are one contiguous range: the left window
  // bounds it from below, and causality or the right window bounds it from
  // above. The block skips a run of leading tiles and a run of trailing tiles
  // and tests nothing inside the range.
  const int qpos_min = kv_len - seq + t0;
  const int qpos_max = qpos_min + kBr - 1;
  int first_key = 0;
  if (params.window_left >= 0) first_key = qpos_min - params.window_left;
  const int first_tile = first_key > 0 ? first_key / kAtomN : 0;
  int last_key = kv_len - 1;
  if (params.causal && qpos_max < last_key) last_key = qpos_max;
  if (params.window_right >= 0 && qpos_max + params.window_right < last_key) {
    last_key = qpos_max + params.window_right;
  }
  const int key_tiles = (kv_len + kAtomN - 1) / kAtomN;
  int last_tile = last_key < 0 ? -1 : last_key / kAtomN;
  if (last_tile > key_tiles - 1) last_tile = key_tiles - 1;
  const int visible_tiles = last_tile - first_tile + 1;

  if (threadIdx.x == 0) {
    hop::BarrierInit(&query_filled, 1);
    for (int stage = 0; stage < kStages; ++stage) {
      // One arrival the transaction bytes complete, and one for every consumer
      // thread when it releases the stage.
      hop::BarrierInit(&filled[stage], 1);
      hop::BarrierInit(&released[stage], kConsumers * hop::kWarpgroupThreads);
    }
  }

  __syncthreads();

  if (warpgroup == 0) {
    // The producer: every copy, no product, and no transposition. The copies
    // fill the value ring directly in the swizzled panel form the mn-major
    // value operand reads, so one thread issues the stages without waiting for
    // their bytes; the consumer waits the stage's filled barrier itself.
    hop::RegistersGive<kProducerRegisters>();
    if (threadIdx.x == 0) {
      // The copy engine fills the query tile of both consumer warpgroups in
      // the swizzled panel form the score product reads. Its bytes overlap
      // the first key and value copies.
      hop::BarrierExpectTx(&query_filled, kConsumers * kQueryBytes);
      for (int tile = 0; tile < kConsumers; ++tile) {
        const int first_row = t0 + tile * kAtomM;
        const int q_coordinates[4] = {0, params.q_head_major ? first_row : h,
                                      params.q_head_major ? h : first_row, b};
        char* q_stage = query + tile * kQueryBytes;
        hop::TmaLoad<4>(q_stage, query_low, q_coordinates, &query_filled);
        hop::TmaLoad<4>(q_stage + kQueryPanelBytes, query_high, q_coordinates,
                        &query_filled);
      }
      for (int tile = 0; tile < visible_tiles; ++tile) {
        const int stage = tile % kStages;
        const unsigned phase = static_cast<unsigned>((tile / kStages) & 1);
        if (tile >= kStages) {
          hop::BarrierWait(&released[stage], static_cast<int>(phase ^ 1u));
        }
        hop::BarrierExpectTx(&filled[stage], kStageBytes);
        const int coordinates[4] = {0, kvh, (first_tile + tile) * kAtomN, b};
        char* key_stage = keys + stage * kKeyBytes;
        char* value_stage = values + stage * kValueBytes;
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

  // A consumer: every product, no copy.
  const int consumer = warpgroup - 1;
  hop::RegistersTake<kConsumerRegisters>();
  const float scale =
      params.scale > 0.0f ? params.scale : rsqrtf(static_cast<float>(kDim));
  const float log2_scale = scale * kLog2e;
  const int qpos_base = qpos_min + consumer * kAtomM;
  const long long stats_stride = seq;
  const MaskBounds mask{kv_len, params.causal ? 1 : 0, params.window_left,
                        params.window_right};

  float running_max[2] = {kNegInf, kNegInf};
  float running_sum[2] = {0.0f, 0.0f};
  float output[kOutputSlots];
#pragma unroll
  for (int i = 0; i < kOutputSlots; ++i) output[i] = 0.0f;
  hop::FenceAccumulator<kOutputSlots>(output);

  const hop::MatrixDescriptor query_tile = hop::MakeMatrixDescriptor(
      query + consumer * kQueryBytes, kSwizzledLeadingBytes,
      kSwizzledStrideBytes, hop::OperandLayout::kSwizzled128);
  hop::DeclareSharedOperand(query + consumer * kQueryBytes, kQueryBytes);
  hop::BarrierWait(&query_filled, 0);
  hop::FenceAsyncShared();

  int pending_stage = -1;
  for (int tile = 0; tile < visible_tiles; ++tile) {
    const int stage = tile % kStages;
    const int key_base = (first_tile + tile) * kAtomN;
    hop::BarrierWait(&filled[stage], (tile / kStages) & 1);
    hop::FenceAsyncShared();
    // The swizzled key tile is the copy engine's form and the descriptor states
    // it with a leading offset of sixteen bytes and a stride of one kilobyte.
    const hop::MatrixDescriptor key_tile = hop::MakeMatrixDescriptor(
        keys + stage * kKeyBytes, kSwizzledLeadingBytes, kSwizzledStrideBytes,
        hop::OperandLayout::kSwizzled128);
    const hop::MatrixDescriptor value_tile = hop::MakeMatrixDescriptor(
        values + stage * kValueBytes, MnLeadingBytes(kAtomN),
        kSwizzledStrideBytes, hop::OperandLayout::kSwizzled128, 0,
        hop::Major::kMN);
    const int key_end = key_base + kAtomN - 1;
    bool full = key_end < kv_len;
    if (params.causal || params.window_right >= 0) {
      const int right = params.causal ? 0 : params.window_right;
      full = full && key_end - qpos_base <= right;
    }
    if (params.window_left >= 0) {
      full = full && qpos_base + kAtomM - 1 - key_base <= params.window_left;
    }
    if (full) {
      FlashStep<false>(query_tile, key_tile, value_tile, log2_scale, lane,
                       qpos_base, key_base, mask, running_max, running_sum,
                       output);
    } else {
      FlashStep<true>(query_tile, key_tile, value_tile, log2_scale, lane,
                      qpos_base, key_base, mask, running_max, running_sum,
                      output);
    }
    // The score wait inside this step drained the previous step's value
    // product, so its ring stage is free now. The current stage stays held
    // until the next step's score wait drains this step's value product.
    if (pending_stage >= 0) {
      hop::BarrierArrive(&released[pending_stage]);
    }
    pending_stage = stage;
  }
  hop::Wait<0>();
  if (pending_stage >= 0) {
    hop::BarrierArrive(&released[pending_stage]);
  }

  // The epilogue: an output row is scaled by `1 / row_sum`, and the lane that
  // owns its first column publishes the two statistics of the family.
  //
  // The store stages the tile through shared memory and leaves as one
  // sixteen-byte copy a group, because the accumulator map scatters a row over
  // four lanes and eight columns. A pass that moves sixteen bits an access pays
  // a memory latency an element, which is the floor of a block. The key ring is
  // free here, because the last step drained it.
  hop::FenceAccumulator<kOutputSlots>(output);
  CudaBf16* staged =
      reinterpret_cast<CudaBf16*>(keys + consumer * kEpilogueBytes);
  const int row_first = hop::SlotRow(lane, 0);
  const int quad_column = 2 * (lane % 4);
  const long long tq_base = t0 + consumer * kAtomM + row_first;
  float inverse[2];
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
#ifdef NANOCHAT_HOPPER_EMU_ARM
    inverse[slot] = running_sum[slot] > 0.0f ? 1.0f / running_sum[slot] : 0.0f;
#else
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(running_sum[slot]));
    inverse[slot] = running_sum[slot] > 0.0f ? inv : 0.0f;
#endif
  }
#pragma unroll
  for (int group = 0; group < kOutputSlots / 4; ++group) {
    const int offset = 8 * group + quad_column;
#pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(
          output[4 * group + 2 * slot] * inverse[slot],
          output[4 * group + 2 * slot + 1] * inverse[slot]);
      *reinterpret_cast<__nv_bfloat162*>(
          &staged[(row_first + 8 * slot) * kEpilogueStride + offset]) = pair;
    }
  }
  // One consumer warpgroup at a time, on its own numbered barrier.
  hop::NamedBarrier<hop::kWarpgroupThreads>(2 + consumer);
  constexpr int kEpilogueGroups = kDim / kElementsPerGroup;
  constexpr int kEpilogueUnits = kAtomM * kEpilogueGroups;
  for (int unit = lane; unit < kEpilogueUnits; unit += hop::kWarpgroupThreads) {
    const int row = unit / kEpilogueGroups;
    const int column = (unit - row * kEpilogueGroups) * kElementsPerGroup;
    const long long tq = t0 + consumer * kAtomM + row;
    if (tq >= seq) continue;
    ComputeType* destination =
        out + (static_cast<std::size_t>(b) * seq + tq) * heads * kDim +
        static_cast<std::size_t>(h) * kDim + column;
    *reinterpret_cast<uint4*>(destination) = *reinterpret_cast<const uint4*>(
        staged + row * kEpilogueStride + column);
  }
  // The first column of a row belongs to one lane of its quad, which is the
  // lane that states the two statistics. The running maximum is base two and
  // the saved statistic is natural units; an empty row saves the pair (0, 0).
  if (quad_column != 0) return;
#pragma unroll
  for (int slot = 0; slot < 2; ++slot) {
    const long long tq = tq_base + 8 * slot;
    if (tq >= seq) continue;
    const bool empty = running_sum[slot] <= 0.0f;
    const std::size_t base =
        (static_cast<std::size_t>(b) * heads + h) * stats_stride + tq;
    stats[base * 2] = empty ? 0.0f : running_max[slot] * kLn2;
    stats[base * 2 + 1] = empty ? 0.0f : running_sum[slot];
  }
}

// --- The host side ----------------------------------------------------------

//: The one driver entry this file takes. Nothing else of the driver interface
//: is needed, so this translation unit links no driver library and asks the
//: runtime for the symbol instead.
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

// Reports a refused descriptor. A map that cannot be built is a programming
// error and not a shape the dispatch can hand to another path, because
// `UseHopperAttention` has already answered yes, so this stops the run rather
// than writing an output no step computed.
bool MakePanelMap(CUtensorMap* map, const void* source, int panel, int kv_len,
                  int kv_heads, int batch) {
  //: The `dim` axis is the map's innermost one, so a panel of sixty-four
  //: elements is the hundred and twenty-eight bytes the 128-byte swizzle
  //: spans, and the second panel is the same map over a base one panel on.
  const void* base =
      static_cast<const char*>(source) + static_cast<std::size_t>(panel) * 128;
  //: The axes are the tensor's own, innermost first, and the encoder requires
  //: a stride to rise from one axis to the next: the head is the innermost
  //: axis, then the key-value head, then the key, then the batch. A key tile is
  //: a box of one key-value head and one batch, so two of the four axes state
  //: one and the coordinate of each is the block's own.
  const cuuint64_t dims[4] = {64, static_cast<cuuint64_t>(kv_heads),
                              static_cast<cuuint64_t>(kv_len),
                              static_cast<cuuint64_t>(batch)};
  const cuuint64_t strides[3] = {
      static_cast<cuuint64_t>(kDim) * sizeof(CudaBf16),
      static_cast<cuuint64_t>(kv_heads) * kDim * sizeof(CudaBf16),
      static_cast<cuuint64_t>(kv_len) * kv_heads * kDim * sizeof(CudaBf16)};
  const cuuint32_t box[4] = {64, 1, kAtomN, 1};
  const cuuint32_t element[4] = {1, 1, 1, 1};
  const CUresult status = EncodeTiled()(
      map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(base), dims,
      strides, box, element, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr,
                 "fatal: the attention value or key map was refused (%d)\n",
                 static_cast<int>(status));
    std::exit(1);
  }
  return true;
}

//: Whether a shipped run lets the tile take a shape the family would have
//: taken. **A measurement promotes it and not a build.**
//:
//: The rule is the family's own: an arm takes a shape when a run of its report
//: beats the family on every production row, at one protocol and one revision.
//: The tile's floor is what decides that, and `docs/attention.md` [The
//: geometry] states it: a block of two key tiles is a latency and not a rate,
//: so every staging and store path of this file moves sixteen bytes an access.
//:
//: The runs of one session, at one protocol and one revision, read the tile at
//: 0.0215 ms against the family's 0.0426 on `d8_s512`, 0.0190 against 0.0297 on
//: the quarter-context window, 0.0210 against 0.0416 on the grouped-query
//: shape, and 0.1138 against 0.2003 at `b4_s2048_h8_win512`. The tile is
//: therefore ahead on every production row by 1.56 to 1.98 times, and
//: `kPromoted` is what that measurement sets. The absolute gate of the phase,
//: 200 TFLOP/s on the forward row, is still unmet by both paths and is not what
//: this turns on.
constexpr bool kPromoted = true;

//: The measured arms. `kAuto` is what a shipped run leaves unset, so a build
//: never changes which tile a step takes; the other two are what a measurement
//: names.
AttentionArm ArmFromEnv() {
  static const AttentionArm arm = [] {
    const char* setting = std::getenv("NANOCHAT_ATTENTION_LIB");
    if (setting == nullptr) return AttentionArm::kAuto;
    if (std::strcmp(setting, "hopper") == 0) return AttentionArm::kTile;
    if (std::strcmp(setting, "cublas") == 0) return AttentionArm::kCublas;
    return AttentionArm::kAuto;
  }();
  return arm;
}

// The arm a measurement named, and `kAuto` until one does. A benchmark sets it
// per part of a run, because one process states the tile and the baseline of
// one shape.
AttentionArm g_named_arm = AttentionArm::kAuto;

}  // namespace

AttentionArm NamedAttentionArm() {
  if (g_named_arm != AttentionArm::kAuto) return g_named_arm;
  return ArmFromEnv();
}

void SelectAttentionArm(AttentionArm arm) { g_named_arm = arm; }

namespace {

//: Both panels of one query tensor, in either the model stream layout
//: `[batch, seq, heads, dim]` or the head-major layout
//: `[batch, heads, seq, dim]`. The box holds sixty-four query rows.
void MakeQueryMaps(CUtensorMap* low, CUtensorMap* high, const void* source,
                   int seq, int heads, int batch, bool head_major) {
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
      64, static_cast<cuuint32_t>(head_major ? kAtomM : 1),
      static_cast<cuuint32_t>(head_major ? 1 : kAtomM), 1};
  const cuuint32_t element[4] = {1, 1, 1, 1};
  const auto encode = [&](CUtensorMap* map, int panel) {
    const void* base = static_cast<const char*>(source) +
                       static_cast<std::size_t>(panel) * 128;
    const CUresult status = EncodeTiled()(
        map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(base), dims,
        strides, box, element, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
      std::fprintf(stderr, "fatal: a query tensor map was refused (%d)\n",
                   static_cast<int>(status));
      std::exit(1);
    }
  };
  encode(low, /*panel=*/0);
  encode(high, /*panel=*/1);
}

// Requests the opt-in shared-memory budget of the tile once, then launches it.
void ConfigureHopperSharedMemory() {
  static const bool configured = [] {
    cudaFuncSetAttribute(reinterpret_cast<const void*>(HopperForwardKernel),
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         kSharedBytes);
    return true;
  }();
  (void)configured;
}

}  // namespace

bool UseHopperAttention(const AttentionParams& p) {
  static const bool ready = [] {
    const Caps caps = GetCaps();
    if (!caps.has_tensor_cores) return false;
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               caps.device_index) != cudaSuccess) {
      return false;
    }
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               caps.device_index) != cudaSuccess) {
      return false;
    }
    // The target compiles `sm_90a` and no other architecture, so a GPU of
    // another generation keeps the batched decomposition: the cubin of this
    // build would not load there, and that path is the answer that cannot fail.
    if (major != 9 || minor != 0) return false;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               caps.device_index) != cudaSuccess) {
      return false;
    }
    return static_cast<std::size_t>(optin) >=
           static_cast<std::size_t>(kSharedBytes);
  }();
  const AttentionArm arm = NamedAttentionArm();
  if (arm == AttentionArm::kCublas) return false;
  if (arm == AttentionArm::kAuto && !kPromoted) return false;
  return ready && FusedAttentionHopperCovers(p, /*tensor_cores=*/true);
}

void LaunchHopperAttention(const AttentionParams& params, const ComputeType* q,
                           const ComputeType* k, const ComputeType* v,
                           ComputeType* out, float* stats) {
  ConfigureHopperSharedMemory();
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int kv_heads = cuda_kernels::KvHeadCountDev(params);
  const CudaBf16* key = reinterpret_cast<const CudaBf16*>(k);
  const CudaBf16* value = reinterpret_cast<const CudaBf16*>(v);

  CUtensorMap query_low{};
  CUtensorMap query_high{};
  CUtensorMap key_low{};
  CUtensorMap key_high{};
  CUtensorMap value_low{};
  CUtensorMap value_high{};
  MakeQueryMaps(&query_low, &query_high, q, params.seq, params.num_heads,
                params.batch, params.q_head_major);
  MakePanelMap(&key_low, key, /*panel=*/0, kv_len, kv_heads, params.batch);
  MakePanelMap(&key_high, key, /*panel=*/1, kv_len, kv_heads, params.batch);
  MakePanelMap(&value_low, value, /*panel=*/0, kv_len, kv_heads, params.batch);
  MakePanelMap(&value_high, value, /*panel=*/1, kv_len, kv_heads, params.batch);

  const dim3 grid((params.seq + kBr - 1) / kBr, params.num_heads, params.batch);
  cuda_backend::Launch(HopperForwardKernel, grid, dim3(kThreads), kSharedBytes,
                       params, query_low, query_high, key_low, key_high,
                       value_low, value_high, out, stats);
}

}  // namespace kernels
}  // namespace nanochat
