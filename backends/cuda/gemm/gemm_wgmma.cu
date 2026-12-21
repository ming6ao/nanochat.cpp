// The hand warpgroup GEMM tile.
//
// This is the hand-written mainloop the tree states in one body: one schedule,
// three instantiations, and no vendor header. It answers the mechanisms of
// section 4 that the `mma.sync` tile did not have.
//
//   1. **The operand path.** `wgmma.mma_async.sync.aligned.m64n256k16` takes a
//      sixty-four-bit shared descriptor for each operand, so no operand byte
//      passes the register file.
//   2. **The copy engine.** The Tensor Memory Accelerator stages each slice
//      with one instruction a box, and stores the accumulator with one more.
//   3. **The shared atom.** The staged tile is the hundred-and-twenty-eight
//      byte swizzle, so the descriptor states a conflict-free read and no pad
//      spends shared memory.
//   4. **The pipeline.** Three stages of the window, each with its own handoff
//      barrier, so the copy of one slice overlaps the products of another.
//   5. **The producer warpgroup.** One warpgroup issues every copy and every
//      store and no product, and two consumer warpgroups issue every product
//      and no copy. `setmaxnreg` moves the register file between them.
//   6. **The bulk store.** The accumulator leaves through the shared store
//      buffer beside the window, one tiled store a panel, so a lane writes no
//      scattered sixteen-bit element.
//   7. **The walk.** A block owns several tiles and loops over them, so the
//      pipeline is filled once a call instead of once a tile, and a tile's last
//      store drains under the next tile's products.
//
// **One body, three instantiations.** A form states which axis of each operand
// is the contiguous one. The forward takes a k-contiguous pair, the input
// gradient takes a k-contiguous first operand and an n-contiguous second, and
// the weight gradient takes m-contiguous and n-contiguous operands and stores
// fp32. The k loop, the pipeline, the epilogue, and the store are shared.
//
// **What this file does not do.** A cluster, a multicast copy, a stream-K tail,
// and a batch axis are absent. A call that needs one is refused by the judge of
// `gemm_shape.h` before a map is built, and the seam stops on the host instead
// of issuing a wrong answer.
//
// The primitives are `backends/cuda/kernels/hopper_ops.cuh`, which is one
// interface over three arms: the device instructions, the emulation that gives
// them a host meaning, and an empty arm for a host pass. That is what makes an
// off-device check of this kernel possible, which the vendor mainloop cannot
// have.
//
// The whole file is one translation unit, so it compiles in seconds: no
// template stack, and no vendor header.

#include "backends/cuda/gemm/gemm_wgmma_launch.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/wgmma_tile.h"
#include "backends/cuda/kernels/device_utils.cuh"
#include "backends/cuda/kernels/hopper_ops.cuh"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

namespace hop = ::nanochat::cuda_kernels::hopper;
namespace wt = ::nanochat::kernels::wgmma_tile;

using wt::kAtomK;
using wt::kAtomM;
using wt::kAtomN;
using wt::kDefault;
using wt::kDescriptorLeadingBytes;
using wt::kDescriptorStrideBytes;
using wt::kSwizzleBytes;
using wt::kSwizzleColumns;
using wt::kWarpgroupThreads;

// --- The small-batch decode kernel -----------------------------------------

// A small decode call has few rows, so the warpgroup tile wastes its row
// extent and its contraction split adds a reduction pass. This kernel computes
// eight output columns per block with three asynchronous copy stages and no
// partial plane or second launch.
constexpr int kDecodeStages = 3;
constexpr int kDecodeCols = 8;
constexpr int kDecodeWarpsPerCol = 2;
constexpr int kDecodeThreads = kDecodeCols * kDecodeWarpsPerCol * 32;

__device__ __forceinline__ float DecodeWarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ void DecodeCopyAsync(void* dst, const void* src,
                                                int bytes) {
  if (bytes == 16) {
    __pipeline_memcpy_async(dst, src, 16);
  } else {
    __pipeline_memcpy_async(dst, src, 16, 16 - static_cast<std::size_t>(bytes));
  }
}

struct alignas(2 * sizeof(ComputeType)) DecodePair {
  ComputeType first;
  ComputeType second;
};

template <int kMaxRows>
__global__ void GemmDecodeKernel(int m, int n, int k, float alpha, float beta,
                                 int lda, int ldb, int ldc,
                                 const ComputeType* __restrict__ a,
                                 const ComputeType* __restrict__ b,
                                 ComputeType* __restrict__ c) {
  constexpr int kChunk = kMaxRows > 16 ? 128 : 256;
  __shared__ __align__(16) ComputeType x_tile[kDecodeStages][kMaxRows][kChunk];
  __shared__ __align__(16)
      ComputeType w_tile[kDecodeStages][kDecodeCols][kChunk];
  __shared__ float partial[kMaxRows][kDecodeCols][kDecodeWarpsPerCol];
  constexpr int kPairsPerWarp = (kChunk / 2) / (32 * kDecodeWarpsPerCol);
  constexpr int kVector = 16 / sizeof(ComputeType);
  constexpr int kRowChunks = kChunk / kVector;
  constexpr int kXChunks = kMaxRows * kRowChunks;
  constexpr int kWChunks = kDecodeCols * kRowChunks;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int col = warp / kDecodeWarpsPerCol;
  const int kpart = warp - col * kDecodeWarpsPerCol;
  const int ncol = static_cast<int>(blockIdx.x) * kDecodeCols + col;
  const bool live = ncol < n;
  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  auto stage_chunk = [&](int k_start, int stage) {
    for (int idx = tid; idx < kXChunks; idx += kDecodeThreads) {
      const int r = idx / kRowChunks;
      const int chunk = idx - r * kRowChunks;
      const int kk = chunk * kVector;
      const int k_index = k_start + kk;
      const int remaining = k - k_index;
      const int valid =
          remaining <= 0 ? 0 : (remaining < kVector ? remaining : kVector);
      const int bytes =
          r < m ? static_cast<int>(sizeof(ComputeType)) * valid : 0;
      const ComputeType* src =
          bytes > 0 ? a + static_cast<std::int64_t>(r) * lda + k_index : a;
      DecodeCopyAsync(&x_tile[stage][r][kk], src, bytes);
    }
    for (int idx = tid; idx < kWChunks; idx += kDecodeThreads) {
      const int c = idx / kRowChunks;
      const int chunk = idx - c * kRowChunks;
      const int kk = chunk * kVector;
      const int k_index = k_start + kk;
      const int remaining = k - k_index;
      const int valid =
          remaining <= 0 ? 0 : (remaining < kVector ? remaining : kVector);
      const int col_index = static_cast<int>(blockIdx.x) * kDecodeCols + c;
      const int bytes =
          col_index < n ? static_cast<int>(sizeof(ComputeType)) * valid : 0;
      const ComputeType* src =
          bytes > 0 ? b + static_cast<std::int64_t>(col_index) * ldb + k_index
                    : b;
      DecodeCopyAsync(&w_tile[stage][c][kk], src, bytes);
    }
    __pipeline_commit();
  };

  int next_k = 0;
  int pending = 0;
  for (int s = 0; s < kDecodeStages && next_k < k; ++s) {
    stage_chunk(next_k, s);
    next_k += kChunk;
    ++pending;
  }
  int stage = 0;
  for (int k0 = 0; k0 < k; k0 += kChunk, stage = (stage + 1) % kDecodeStages) {
    __pipeline_wait_prior(pending > 0 ? pending - 1 : 0);
    __syncthreads();
    if (live) {
#pragma unroll
      for (int j = 0; j < kPairsPerWarp; ++j) {
        const int kk = 2 * (lane + 32 * (kpart * kPairsPerWarp + j));
        const DecodePair weight =
            *reinterpret_cast<const DecodePair*>(&w_tile[stage][col][kk]);
        const float w0 = cuda_kernels::AsFloatDev(weight.first);
        const float w1 = cuda_kernels::AsFloatDev(weight.second);
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          const DecodePair values =
              *reinterpret_cast<const DecodePair*>(&x_tile[stage][r][kk]);
          acc[r] += cuda_kernels::AsFloatDev(values.first) * w0 +
                    cuda_kernels::AsFloatDev(values.second) * w1;
        }
      }
    }
    __syncthreads();
    if (pending > 0) --pending;
    if (next_k < k) {
      stage_chunk(next_k, stage);
      next_k += kChunk;
      ++pending;
    }
  }
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (r >= m) continue;
    const float sum = DecodeWarpSum(acc[r]);
    if (lane == 0) partial[r][col][kpart] = sum;
  }
  __syncthreads();
  if (tid < m * kDecodeCols) {
    const int out_col = tid / m;
    const int r = tid - out_col * m;
    const int out_index_col =
        static_cast<int>(blockIdx.x) * kDecodeCols + out_col;
    if (out_index_col < n) {
      float total = 0.0f;
#pragma unroll
      for (int part = 0; part < kDecodeWarpsPerCol; ++part) {
        total += partial[r][out_col][part];
      }
      const std::int64_t out_index =
          static_cast<std::int64_t>(r) * ldc + out_index_col;
      float value = alpha * total;
      if (beta != 0.0f) {
        value += beta * cuda_kernels::AsFloatDev(c[out_index]);
      }
      c[out_index] = cuda_kernels::ToComputeDev(value);
    }
  }
}

template <int kMaxRows>
void LaunchDecodeTyped(const ResolvedGemm& gemm, const ComputeType* a,
                       const ComputeType* b, ComputeType* c) {
  const int grid = (gemm.n + kDecodeCols - 1) / kDecodeCols;
  cuda_backend::Launch(GemmDecodeKernel<kMaxRows>, dim3(grid),
                       dim3(kDecodeThreads), 0, gemm.m, gemm.n, gemm.k,
                       gemm.alpha, gemm.beta, gemm.lda, gemm.ldb, gemm.ldc, a,
                       b, c);
}

void LaunchSmallDecodeGemmImpl(const ResolvedGemm& gemm, const ComputeType* a,
                               const ComputeType* b, ComputeType* c) {
  if (gemm.m <= 8) {
    LaunchDecodeTyped<8>(gemm, a, b, c);
  } else if (gemm.m <= 16) {
    LaunchDecodeTyped<16>(gemm, a, b, c);
  } else {
    LaunchDecodeTyped<32>(gemm, a, b, c);
  }
}

// --- The schedule -----------------------------------------------------------

constexpr int kThreads = wt::Threads(kDefault);
constexpr int kConsumers = wt::Warpgroups(kDefault);
constexpr int kAccumulators = wt::kAccumulatorSlots;
constexpr int kStoreRegionBytes = wt::kStoreRegionBytes;
constexpr int kSlicesAtoms = kDefault.k_slice / kAtomK;

//: The element count one staged row holds for an operand element width. A bf16
//: row is 64 elements and an fp8 row is 128 elements; both fill one 128-byte
//: swizzle span, so every byte count below stays the same.
template <typename Element>
constexpr int SliceElements() {
  return kSwizzleBytes / static_cast<int>(sizeof(Element));
}
//: The schedule of one instantiation. A split call owns one tile a block, so it
//: spends its shared memory on a fourth stage and not on a larger store.
template <bool kSplit>
constexpr wt::Schedule ScheduleFor() {
  return kSplit ? wt::kSplit : wt::kDefault;
}

template <bool kSplit>
constexpr int StagesFor() {
  return ScheduleFor<kSplit>().stages;
}

template <bool kSplit>
constexpr int WindowBytesFor() {
  return wt::WindowBytes(ScheduleFor<kSplit>());
}

//: The dynamic shared memory one launch asks for, alignment included.
template <bool kSplit>
constexpr int RequestBytesFor() {
  return wt::TotalSharedBytes(ScheduleFor<kSplit>(), kSplit) + wt::kWindowAlign;
}

//: The largest request of the two, which is what the opt-in limit states once
//: for each kernel: the walk's window plus its own store buffer.
constexpr int kWalkRequestBytes = RequestBytesFor<false>();
constexpr int kSplitRequestBytes = RequestBytesFor<true>();
constexpr int kMaxRequestBytes = kWalkRequestBytes > kSplitRequestBytes
                                     ? kWalkRequestBytes
                                     : kSplitRequestBytes;

constexpr int kABytes = wt::ABytes(kDefault);
constexpr int kBBytes = wt::BBytes(kDefault);
constexpr int kStageBytes = wt::StageBytes(kDefault);

//: The kernels one build states: the forward, the input gradient, and the
//: weight gradient, each in its walk form and its split form.
constexpr int kInstantiations = 64;

//: The boundary the copy engine writes on, and the boundary every staged atom
//: is read from.
constexpr int kWindowAlign = wt::kWindowAlign;

//: One consumer warpgroup's half of A. It is the block's rows over the
//: warpgroups, and it is the same count in both orientations: two swizzled rows
//: of A per block row, or one mn-major block of sixty-four output rows.
constexpr int kAPanelBytes = kABytes / kConsumers;

//: One mn-major panel: sixty-four output values of the contraction axis, each a
//: hundred and twenty-eight bytes, so one slice of sixty-four is one panel.
constexpr int kMnPanelBytes = 64 * kSwizzleBytes;

//: Eight contraction values of one mn-major panel, which is the group the
//: descriptor's stride offset walks.
constexpr int kMnGroupBytes = 8 * kSwizzleBytes;

//: The step a descriptor takes from one k atom to the next. A k-major panel
//: keeps the contraction axis contiguous, so an atom is thirty-two bytes of the
//: staged row. An mn-major panel holds eight contraction values of a
//: hundred-and-twenty-eight bytes, so an atom is two of those groups.
constexpr int kAtomStepK = kAtomK * wt::kElementBytes;
constexpr int kAtomStepMn = 2 * 8 * kSwizzleBytes;

//: The elements of one output tile, which is the unit a split's partial holds
//: and the unit the reduction pass sums.
constexpr int kTileElements = kDefault.tile_m * kDefault.tile_n;

//: The blocks one tile's reduction takes. A pass with one block a tile has the
//: same problem the split answers: a grid of twenty-five blocks leaves the GPU
//: idle. Sixteen blocks a tile turn a hundred and twenty-eight rows into
//: sixteen ranges of eight.
//:
//: **The count is a measurement.** Four blocks a tile left six warps on a
//: multiprocessor, and the pass read 593 GB/s, which is 0.18 of the memory peak
//: The Nsight Systems trace of the two
//: split rows put that pass at 41 and 25 percent of the call, so the pass was
//: latency bound and not byte bound, and the count and the width of one request
//: are the fix.
constexpr int kReduceBlocks = 16;

//: The columns one reduction thread reads at once. Four floats are one
//: sixteen-byte request, which is the widest a lane issues.
constexpr int kReduceVector = 4;

static_assert(kDefault.tile_m % kReduceBlocks == 0,
              "the reduction blocks divide the tile's rows");
static_assert(kDefault.tile_n % kReduceVector == 0,
              "the tile's columns divide the reduction vector");

//: The consumer threads of one block, which is the width of the barrier that
//: orders the two consumer warpgroups.
constexpr int kConsumerThreads = kConsumers * kWarpgroupThreads;

//: The named barrier each consumer warpgroup states around its own store, and
//: the one that spans both. A split's store lies over the window, so its two
//: consumers must both be past their last product before either writes there. A
//: walk's two regions are distinct and need no such barrier.
constexpr int kStoreBarrierBase = 1;
constexpr int kStoreSyncBarrier = kStoreBarrierBase + kConsumers;

//: The panels of one mn-major operand: the block's output values over
//: sixty-four.
constexpr int kAPanels = kDefault.tile_m / 64;
constexpr int kBPanels = kDefault.tile_n / 64;

static_assert(kDefault.k_slice == kSwizzleColumns,
              "a staged row is exactly one swizzle span");
static_assert(kSlicesAtoms * kAtomStepK == kSwizzleBytes,
              "the atoms of a slice fill the swizzle span");
static_assert(kSlicesAtoms * kAtomStepMn == kMnPanelBytes,
              "the atoms of a slice fill one mn-major panel");
static_assert(kAPanelBytes == kMnPanelBytes,
              "one consumer's half of A is one mn-major panel");
static_assert(kAPanels * kMnPanelBytes == kABytes,
              "the mn-major panels fill the stage of A");
static_assert(kBPanels * kMnPanelBytes == kBBytes,
              "the mn-major panels fill the stage of B");

// --- The forms, and the stores -----------------------------------------------

//: Which axis of each operand is the contiguous one. The three forms are the
//: model's three passes, and `kForm` is the judge's refusal of any other pair
//: of transpose flags. The mn-major pair serves two stores: the weight gradient
//: writes fp32, and the attention backward's two gradients write bf16.
enum class OperandForm {
  //: `A` stored m by k and `B` stored n by k. The forward's pair.
  kNt = 0,
  //: `A` stored m by k and `B` stored k by n. The input gradient's pair.
  kNn = 1,
  //: `A` stored k by m and `B` stored k by n. The weight gradient's pair.
  kTn = 2,
};

//: `kForm` as a report or a log line spells it.
[[maybe_unused]] const char* FormName(OperandForm form) {
  switch (form) {
    case OperandForm::kNt:
      return "nt";
    case OperandForm::kNn:
      return "nn";
    case OperandForm::kTn:
      return "tn";
  }
  return "none";
}

constexpr bool AMnMajor(OperandForm form) { return form == OperandForm::kTn; }
constexpr bool BMnMajor(OperandForm form) { return form != OperandForm::kNt; }

//: The form this call states, or false when the pair of transpose flags is not
//: one of the three the build instantiates.
bool FormOf(const ResolvedGemm& gemm, OperandForm* out) {
  if (!gemm.transpose_a && gemm.transpose_b) {
    *out = OperandForm::kNt;
    return true;
  }
  if (!gemm.transpose_a && !gemm.transpose_b) {
    *out = OperandForm::kNn;
    return true;
  }
  if (gemm.transpose_a && !gemm.transpose_b) {
    *out = OperandForm::kTn;
    return true;
  }
  return false;
}

// --- The staged window ------------------------------------------------------

//: The window's first byte, on the boundary the copy engine writes on and the
//: 128-byte swizzle repeats on. The dynamic window is aligned to sixteen bytes
//: and not to a kilobyte, so the shift is stated here and every operand and
//: barrier is placed from it.
__device__ __forceinline__ char* WindowBase(char* raw) {
  const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(raw);
  const std::uintptr_t shift =
      (static_cast<std::uintptr_t>(kWindowAlign) - (address % kWindowAlign)) %
      static_cast<std::uintptr_t>(kWindowAlign);
  return raw + shift;
}

//: The descriptor of one staged panel. A k-major panel states the swizzled
//: layout with a sixteen-byte leading offset and a kilobyte stride. An mn-major
//: panel states the same layout type with the two roles swapped: the leading
//: offset walks the output axis, one sixty-four-value block at a time, and the
//: stride walks the contraction axis, eight values at a time.
__device__ __forceinline__ hop::MatrixDescriptor PanelDescriptor(
    const char* base, bool mn_major) {
  if (mn_major) {
    // One mn-major block is sixty-four output values wide and sixty-four
    // contraction values deep, so the leading offset walks the blocks and the
    // stride walks the groups of eight contraction values.
    return hop::MakeMatrixDescriptor(base, kMnPanelBytes, kMnGroupBytes,
                                     hop::OperandLayout::kSwizzled128, 0,
                                     hop::Major::kMN);
  }
  return hop::MakeMatrixDescriptor(base, kDescriptorLeadingBytes,
                                   kDescriptorStrideBytes,
                                   hop::OperandLayout::kSwizzled128);
}

// --- The store buffer -------------------------------------------------------

//: The columns of one store panel: the hundred-and-twenty-eight bytes the
//: swizzle spans, in elements of the output.
template <typename COut>
constexpr int StoreColumns() {
  return kSwizzleBytes / static_cast<int>(sizeof(COut));
}

//: The panels of the block's output at this element width.
template <typename COut>
constexpr int StorePanels() {
  return kAtomN / StoreColumns<COut>();
}

//: The rows one pass stages: one consumer warpgroup's region, over the panels.
template <typename COut>
constexpr int StoreRows() {
  return kStoreRegionBytes / (StorePanels<COut>() * kSwizzleBytes);
}

//: The passes the epilogue takes. A bf16 tile leaves in one and an fp32 tile in
//: two, because the whole of a consumer's tile at four bytes a value is twice
//: its region.
template <typename COut>
constexpr int StorePasses() {
  return kAtomM / StoreRows<COut>();
}

//: The byte offset of one element of the store buffer, in the swizzled panel
//: form the store's map states. The swizzle permutes the sixteen-byte chunks of
//: a row with the row's own index, which is the pattern the copy engine writes
//: and the one the descriptor reads.
template <typename COut>
__device__ __forceinline__ int StoreOffset(int row, int column) {
  constexpr int kColumns = StoreColumns<COut>();
  constexpr int kChunkBytes = 16;
  constexpr int kElementsPerChunk = kChunkBytes / sizeof(COut);
  constexpr int kPanelBytes = StoreRows<COut>() * kSwizzleBytes;
  const int panel = column / kColumns;
  const int chunk = (column % kColumns) / kElementsPerChunk;
  const int element = column % kElementsPerChunk;
  return panel * kPanelBytes + (row / 8) * 8 * kSwizzleBytes +
         (row % 8) * kSwizzleBytes + (chunk ^ (row % 8)) * kChunkBytes +
         element * static_cast<int>(sizeof(COut));
}

static_assert(StoreRows<float>() == 32, "an fp32 pass stages thirty-two rows");
static_assert(StoreRows<Bf16>() == 64, "a bf16 pass stages sixty-four rows");
static_assert(StorePasses<float>() == 2, "an fp32 tile leaves in two passes");
static_assert(StorePasses<Bf16>() == 1, "a bf16 tile leaves in one pass");
static_assert(StorePanels<float>() == 8, "an fp32 panel is thirty-two columns");
static_assert(StorePanels<Bf16>() == 4, "a bf16 panel is sixty-four columns");

//: One pair of adjacent output columns, which is what one accumulator slot pair
//: holds and what one store instruction of a lane writes.
struct alignas(8) ColumnPair {
  float low = 0.0f;
  float high = 0.0f;
};

// --- The raster -------------------------------------------------------------

//: The tile one block owns, in a grouped order.
//:
//: A row-major walk hands each block its own A panel and its own B panel, and
//: the resident blocks then share nothing: the steady state is the memory
//: system and not the tensor cores, which is what the GPU read
//: So the walk groups the grid into panels
//: of `group_m` rows by `group_n` columns of tiles and walks the columns of
//: groups first. A group is about one wave of blocks, so its panels are read
//: from the second-level cache and not from memory, and a whole column of
//: groups keeps its B panels resident.
//:
//: The grid is padded to whole groups on both axes, so the index arithmetic is
//: one divide and no search. A padded block computes nothing and returns before
//: it asks for a barrier, so the waste is a launch and not a tile.
__device__ __forceinline__ void RasterTile(int index, int grid_m, int grid_n,
                                           int group_m, int group_n,
                                           int* m_tile, int* n_tile) {
  (void)grid_n;
  const int groups_m = (grid_m + group_m - 1) / group_m;
  const int padded_m = groups_m * group_m;
  // One group-column holds every group-row of one column of groups, so the walk
  // visits a column of groups before it moves to the next column.
  const int per_column = padded_m * group_n;
  const int per_group = group_m * group_n;
  const int group_column = index / per_column;
  const int rest = index - group_column * per_column;
  const int group_row = rest / per_group;
  const int within = rest - group_row * per_group;
  *m_tile = group_row * group_m + within % group_m;
  *n_tile = group_column * group_n + within / group_m;
}

// --- The kernel -------------------------------------------------------------

//: The tile one position of a block's walk owns, and whether the padded grid
//: holds it.
struct WalkTile {
  int m_tile;
  int n_tile;
  bool live;
};

//: The tile at one position of the walk. The grouped order pads its grid, so a
//: position can land on the padding and hold no tile.
__device__ __forceinline__ WalkTile WalkAt(int index, int grid_m, int grid_n,
                                           int group_m, int group_n) {
  WalkTile tile{0, 0, false};
  RasterTile(index, grid_m, grid_n, group_m, group_n, &tile.m_tile,
             &tile.n_tile);
  tile.live = tile.m_tile < grid_m && tile.n_tile < grid_n;
  return tile;
}

//: One block: `kDefault.tile_m` rows by `kDefault.tile_n` columns of C, and the
//: tiles the launch hands it. The producer warpgroup stages every slice and the
//: two consumer warpgroups issue every product; the epilogue stages the
//: accumulator through the store buffer and leaves with one tiled store a
//: panel.
//:
//: **The walk is a loop, and the store buffer is beside the window.** A block
//: that owns several tiles keeps its pipeline across a tile boundary: the
//: producer refills the stages the epilogue's products freed, so the next
//: tile's first product waits for no copy. The pipeline fill is then paid once
//: a call and not once a tile, which is what a row of ten or twenty slices
//: needed.
template <typename Element, OperandForm kForm, typename COut, bool kPartial,
          Fp8Format kFormatA = Fp8Format::kE4M3,
          Fp8Format kFormatB = Fp8Format::kE4M3>
__global__ void __launch_bounds__(kThreads, 1)
    GemmWgmmaKernel(const __grid_constant__ CUtensorMap map_a,
                    const __grid_constant__ CUtensorMap map_b,
                    const __grid_constant__ CUtensorMap map_c,
                    COut* __restrict__ c, int m, int n, int k, int grid_n,
                    int group_m, int group_n, int slices_per_split, float alpha,
                    float beta, int ldc, long long stride_c,
                    const float* scale_a, const float* scale_b) {
  //: This instantiation's schedule: a split call walks one tile a block, so it
  //: takes the fourth stage and lays its store over the window.
  constexpr int kStages = StagesFor<kPartial>();
  extern __shared__ char raw[];
  char* window = WindowBase(raw);
  char* stage_a = window;
  char* stage_b = window + kStages * kABytes;
  std::uint64_t* ready =
      reinterpret_cast<std::uint64_t*>(window + WindowBytesFor<kPartial>());
  std::uint64_t* free = ready + kStages;
  // A split call's producer has issued every slice before the epilogue starts,
  // so the store lies over the window. A walk call's producer refills a stage
  // during the epilogue, so the store is its own bytes, beside the window.
  char* store = window + (kPartial ? 0 : wt::SharedBytes(wt::kDefault));

  constexpr bool kAMn = AMnMajor(kForm);
  constexpr bool kBMn = BMnMajor(kForm);
  //: The width the epilogue stores. A split writes fp32 partial planes whatever
  //: the output's own width, because the reduction pass sums them in fp32, so
  //: the store path follows the target and not the call's type.
  using StoreType = std::conditional_t<kPartial, float, COut>;
  //: The instruction's own statement of each orientation, which is its last two
  //: immediates. CUTLASS passes `Major` there, and a body that states the
  //: descriptor without it reads the wrong bytes.
  constexpr hop::Major kAMajor = kAMn ? hop::Major::kMN : hop::Major::kK;
  constexpr hop::Major kBMajor = kBMn ? hop::Major::kMN : hop::Major::kK;

  const int thread = static_cast<int>(threadIdx.x);
  const int warpgroup = thread / kWarpgroupThreads;
  const int lane = thread % kWarpgroupThreads;

  //: The plane of the batch this block serves. The launch states one plane on
  //: the third axis, so the walk, the raster, and the split above are one
  //: matrix's and this index only offsets through a map's third axis. The
  //: accumulator path reads C with a plain pointer, so it adds the same stride
  //: itself.
  const int batch = static_cast<int>(blockIdx.z);
  (void)c;
  (void)n;
  (void)ldc;
  (void)stride_c;

  // The walk: every position of the padded grid this block owns, in the grouped
  // order the launch states.
  const int grid_m = (m + kDefault.tile_m - 1) / kDefault.tile_m;
  const int padded_m = (grid_m + group_m - 1) / group_m * group_m;
  const int walk_end = padded_m * grid_n;
  const int walk_step = static_cast<int>(gridDim.x);
  constexpr int kSliceElements = SliceElements<Element>();
  const int slices = (k + kSliceElements - 1) / kSliceElements;

  // The block's range of the contraction axis. A split of one holds all of it,
  // and a greater split holds one range of `slices_per_split` slices.
  const int first_slice = static_cast<int>(blockIdx.y) * slices_per_split;
  int end_slice = first_slice + slices_per_split;
  if (end_slice > slices) end_slice = slices;
  const int local_slices = end_slice - first_slice;

  // The handoff. One arrival completes a stage's transfer count, and one
  // arrival from each consumer warpgroup completes the consumer side.
  if (thread == 0) {
    for (int stage = 0; stage < kStages; ++stage) {
      hop::BarrierInit(&ready[stage], 1);
      hop::BarrierInit(&free[stage], kConsumers);
    }
    if constexpr (!kPartial) {
      std::uint64_t* barriers = reinterpret_cast<std::uint64_t*>(
          window + wt::TotalSharedBytes(ScheduleFor<kPartial>(), kPartial));
      for (int which = 0; which < kConsumers; ++which) {
        hop::BarrierInit(&barriers[which], 1);
      }
    }
  }
  __syncthreads();

  // --- The producer ---------------------------------------------------------
  //
  // Every copy and nothing else. One lane issues the five boxes of a stage and
  // the whole warpgroup gives back the registers it does not need, so the
  // consumers hold the accumulator.
  if (warpgroup == kConsumers) {
    hop::RegistersGive<wt::kProducerRegisters>();
    if (thread == kConsumers * kWarpgroupThreads) {
      // One counter over the whole walk, so a stage's phase runs across the
      // tile boundary instead of restarting at it.
      int slice = 0;
      for (int index = static_cast<int>(blockIdx.x); index < walk_end;
           index += walk_step) {
        const WalkTile tile = WalkAt(index, grid_m, grid_n, group_m, group_n);
        if (!tile.live) continue;
        const int m0 = tile.m_tile * kDefault.tile_m;
        const int n0 = tile.n_tile * kDefault.tile_n;
        for (int local = 0; local < local_slices; ++local) {
          const int stage = slice % kStages;
          const int phase = (slice / kStages) & 1;
          if (slice >= kStages) {
            hop::BarrierWait(&free[stage], phase ^ 1);
          }
          const int k0 = (first_slice + local) * kSliceElements;
          char* a = stage_a + stage * kABytes;
          char* b = stage_b + stage * kBBytes;
          hop::BarrierExpectTx(&ready[stage], kStageBytes);
          if constexpr (kAMn) {
            // The mn-major form stages the block's rows in panels of
            // sixty-four, one box a panel, so the map's axes are the output
            // axis and then the contraction axis.
            for (int panel = 0; panel < kAPanels; ++panel) {
              const int coordinates[3] = {m0 + panel * 64, k0, batch};
              hop::TmaLoad<3>(a + panel * kMnPanelBytes, map_a, coordinates,
                              &ready[stage]);
            }
          } else {
            // The k-major form stages the block's rows as one box: the whole
            // tile is contiguous because the map's inner axis is the
            // contraction axis.
            const int coordinates[3] = {k0, m0, batch};
            hop::TmaLoad<3>(a, map_a, coordinates, &ready[stage]);
          }
          if constexpr (kBMn) {
            for (int panel = 0; panel < kBPanels; ++panel) {
              const int coordinates[3] = {n0 + panel * 64, k0, batch};
              hop::TmaLoad<3>(b + panel * kMnPanelBytes, map_b, coordinates,
                              &ready[stage]);
            }
          } else {
            const int coordinates[3] = {k0, n0, batch};
            hop::TmaLoad<3>(b, map_b, coordinates, &ready[stage]);
          }
          ++slice;
        }
      }
    }
    return;
  }

  // --- The consumers --------------------------------------------------------
  const int consumer = warpgroup;
  hop::RegistersTake<wt::kConsumerRegisters>();

  float acc[kAccumulators];
#pragma unroll
  for (int i = 0; i < kAccumulators; ++i) acc[i] = 0.0f;

  constexpr int kRows = StoreRows<StoreType>();
  constexpr int kPanels = StorePanels<StoreType>();
  constexpr int kPasses = StorePasses<StoreType>();
  constexpr int kColumns = StoreColumns<StoreType>();
  char* region = store + consumer * kStoreRegionBytes;
  //: True while the copy engine may still be reading this region. The wait for
  //: a tile's last store is deferred to the next tile's epilogue, so the k loop
  //: of that tile covers it: the drain is a store's visibility latency and it
  //: does not belong on the critical path of a block that owns several tiles.
  bool store_pending = false;
  //: The parity of the next barrier wait the output-gradient load uses.
  int beta_phase = 0;

  // The slice counter runs over the whole walk, because a stage's phase must
  // continue across a tile boundary. `pending` is the one slice whose products
  // have committed and whose stage is not yet free: exactly one arrival frees a
  // stage, and the count is the same whether a tile holds one slice or twenty.
  int slice = 0;
  int pending = -1;
  for (int index = static_cast<int>(blockIdx.x); index < walk_end;
       index += walk_step) {
    const WalkTile tile = WalkAt(index, grid_m, grid_n, group_m, group_n);
    if (!tile.live) continue;
    const int m0 = tile.m_tile * kDefault.tile_m;
    const int n0 = tile.n_tile * kDefault.tile_n;

    for (int local = 0; local < local_slices; ++local) {
      const int stage = slice % kStages;
      hop::BarrierWait(&ready[stage], (slice / kStages) & 1);

      const char* a_panel = stage_a + stage * kABytes + consumer * kAPanelBytes;
      const char* b_panel = stage_b + stage * kBBytes;
#pragma unroll
      for (int atom = 0; atom < kSlicesAtoms; ++atom) {
        const char* a = a_panel + atom * (kAMn ? kAtomStepMn : kAtomStepK);
        const char* b = b_panel + atom * (kBMn ? kAtomStepMn : kAtomStepK);
        if constexpr (sizeof(Element) == 1) {
          hop::ScoreAtomFp8<kFormatA, kFormatB>(PanelDescriptor(a, kAMn),
                                                PanelDescriptor(b, kBMn), acc,
                                                local > 0 || atom > 0);
        } else {
          hop::ScoreAtom<kAtomN, kAMajor, kBMajor>(PanelDescriptor(a, kAMn),
                                                   PanelDescriptor(b, kBMn),
                                                   acc, local > 0 || atom > 0);
        }
      }
      hop::Commit();
      // One product group stays in flight, so the instruction of one slice
      // overlaps the handoff of the one before it. A stage is free once its
      // products have completed, and the producer refills it kStages later.
      if (pending >= 0) {
        hop::Wait<1>();
        if (lane == 0) hop::BarrierArrive(&free[pending % kStages]);
      }
      pending = slice;
      ++slice;
    }
    // The tile's own accumulator is complete, and its last stage is free, so
    // the producer fills every stage while the epilogue runs.
    hop::Wait<0>();
    if (pending >= 0 && lane == 0) hop::BarrierArrive(&free[pending % kStages]);
    pending = -1;

    // --- The epilogue -------------------------------------------------------
    //
    // A lane's accumulator states sixty-four slots of `m64n256`, and two slots
    // that neighbour each other along n are four bytes at bf16 and eight at
    // fp32, so a store taken straight from the lane map asks for a transaction
    // a pair. The store buffer puts the run of columns back together in the
    // swizzled panel form, and one copy engine store then moves a panel.
    //
    // A split stores its partial tile to the workspace, one plane for each
    // split, and the reduction pass applies `alpha` and `beta` there. So the
    // store's coordinates are the tile's own and its rows start at the tile's
    // plane.
    const int tile_index = tile.n_tile * grid_m + tile.m_tile;
    const int store_column_base = kPartial ? 0 : n0;
    const int store_row_base = kPartial
                                   ? (tile_index * static_cast<int>(gridDim.y) +
                                      static_cast<int>(blockIdx.y)) *
                                         kDefault.tile_m
                                   : m0;
    const int region_row = store_row_base + consumer * kAtomM;

    // A split's store lies over the window, so every consumer must be past its
    // last product before this one writes there.
    if constexpr (kPartial) {
      hop::NamedBarrier<kConsumerThreads>(kStoreSyncBarrier);
    }
    // The region is about to be filled, so the previous tile's last store must
    // have read it.
    if (store_pending) {
      if (lane == 0) hop::TmaStoreWait<0>();
      hop::NamedBarrier<kWarpgroupThreads>(kStoreBarrierBase + consumer);
      store_pending = false;
    }

    //: The lane map is read with a compile-time slot index, because a register
    //: array indexed by a loop variable leaves the register file.
    float effective_alpha = alpha;
    if (scale_a != nullptr) effective_alpha *= *scale_a;
    if (scale_b != nullptr) effective_alpha *= *scale_b;
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
      const int pass_row = pass * kRows;
      // The beta term reads the output tile through a TMA load into the store
      // region, once a pass, and adds it in shared memory. The direct pointer
      // read of the previous form serialized a load per lane per pair and
      // cost several times the GEMM's own store traffic.
      // The guard is a runtime test on the template constant rather than
      // `if constexpr`: nvcc keeps the `if constexpr` branch in the split
      // instantiation's register plan and ptxas then serializes its wgmma
      // pipeline. The constant test folds to the same branch.
      if (!kPartial && beta != 0.0f) {
        std::uint64_t* barriers = reinterpret_cast<std::uint64_t*>(
            window + wt::TotalSharedBytes(ScheduleFor<kPartial>(), kPartial));
        if (lane == 0) {
          hop::BarrierExpectTx(&barriers[consumer], kStoreRegionBytes);
          for (int panel = 0; panel < kPanels; ++panel) {
            const int coordinates[3] = {store_column_base + panel * kColumns,
                                        region_row + pass_row, batch};
            hop::TmaLoad<3>(region + panel * kRows * kSwizzleBytes, map_c,
                            coordinates, &barriers[consumer]);
          }
        }
        hop::BarrierWait(&barriers[consumer], beta_phase);
        beta_phase ^= 1;
      }
#pragma unroll
      for (int slot = 0; slot < kAccumulators; slot += 2) {
        const int row = hop::SlotRow(lane, slot);
        const int within = row - pass_row;
        if (within < 0 || within >= kRows) continue;
        const int column = hop::SlotColumn(lane, slot);
        const float scale = kPartial ? 1.0f : effective_alpha;
        float low = scale * acc[slot];
        float high = scale * acc[slot + 1];
        if constexpr (!kPartial) {
          if (beta != 0.0f) {
            char* prior_target =
                region + StoreOffset<StoreType>(within, column);
            if constexpr (sizeof(StoreType) == 4) {
              const ColumnPair prior =
                  *reinterpret_cast<const ColumnPair*>(prior_target);
              low += beta * prior.low;
              high += beta * prior.high;
            } else {
              const std::uint32_t packed =
                  *reinterpret_cast<const std::uint32_t*>(prior_target);
              low += beta * Bf16BitsToFloat(static_cast<std::uint16_t>(packed));
              high += beta *
                      Bf16BitsToFloat(static_cast<std::uint16_t>(packed >> 16));
            }
          }
        }
        char* target = region + StoreOffset<StoreType>(within, column);
        if constexpr (sizeof(StoreType) == 2) {
          const std::uint32_t packed =
              static_cast<std::uint32_t>(FloatToBf16Bits(low)) |
              (static_cast<std::uint32_t>(FloatToBf16Bits(high)) << 16);
          *reinterpret_cast<std::uint32_t*>(target) = packed;
        } else {
          ColumnPair value;
          value.low = low;
          value.high = high;
          *reinterpret_cast<ColumnPair*>(target) = value;
        }
      }

      // The whole warpgroup staged this pass, so one lane issues its stores and
      // waits for the read of the shared region before the next pass fills it.
      hop::NamedBarrier<kWarpgroupThreads>(kStoreBarrierBase + consumer);
      if (lane == 0) {
        hop::FenceAsyncShared();
        for (int panel = 0; panel < kPanels; ++panel) {
          const int coordinates[3] = {store_column_base + panel * kColumns,
                                      region_row + pass_row, batch};
          hop::TmaStore<3>(map_c, coordinates,
                           region + panel * kRows * kSwizzleBytes);
        }
        hop::TmaStoreCommit();
        // Every pass but the last refills the region, so it waits. The last
        // pass of a tile leaves its wait to the next tile's epilogue.
        if (pass + 1 < kPasses) hop::TmaStoreWait<0>();
      }
      hop::NamedBarrier<kWarpgroupThreads>(kStoreBarrierBase + consumer);
    }
    store_pending = true;

    // The next tile of the walk sums into a zeroed accumulator, while the
    // stages it needs are already being filled.
#pragma unroll
    for (int i = 0; i < kAccumulators; ++i) acc[i] = 0.0f;
  }
  // The walk is done, so the last tile's store must have read the region
  // before this warpgroup's shared memory goes away.
  if (lane == 0 && store_pending) hop::TmaStoreWait<0>();
}

// --- The stop ---------------------------------------------------------------

//: The one answer a shape outside the judge gets, modelled on
//: `nanochat::RequireSandboxOrDie`: one line, and a stop.
//:
//: The body computes the product or nothing does. The seam returns void, so
//: there is no status to return. The line states the shape, the condition that
//: failed, and the correction, which is what a reader needs to add the shape.
//: The seam prints the same line, because it is the same refusal.
[[noreturn]] void StopOnWgmmaRefusal(const ResolvedGemm& gemm,
                                     WgmmaRefusal refusal, bool fp32_c) {
  const std::string message =
      WgmmaRefusalMessage(gemm, refusal, fp32_c, wgmma_tile::kAtomK);
  std::fputs(message.c_str(), stderr);
  std::exit(1);
}

//: The map the driver refused, which is a fact of the call and not of the
//: device: the judge has accepted the shape, so the encoder's refusal names a
//: shape whose map this body does not state.
[[noreturn]] void StopOnMapRefusal(const ResolvedGemm& gemm,
                                   const char* which) {
  std::fprintf(stderr,
               "fatal: the tensor-map encoder refused the %s map of "
               "m=%d n=%d k=%d lda=%d ldb=%d ldc=%d%s%s%s.\n"
               "  the judge accepted the shape, so this is a map the body does "
               "not state.\n",
               which, gemm.m, gemm.n, gemm.k, gemm.lda, gemm.ldb, gemm.ldc,
               gemm.transpose_a ? " transpose_a" : "",
               gemm.transpose_b ? " transpose_b" : "",
               gemm.fp32_c ? " fp32_c" : "");
  std::exit(1);
}

//: One served call returns, and one refused call stops.
void RequireWgmma(const ResolvedGemm& gemm, const void* a, const void* b,
                  const void* c, bool fp32_c, bool device_ok) {
  const WgmmaRefusal refusal = JudgeWgmma(gemm, a, b, c, device_ok);
  if (refusal == WgmmaRefusal::kNone) return;
  StopOnWgmmaRefusal(gemm, refusal, fp32_c);
}

// --- The reduction pass -----------------------------------------------------
//
// One block for each range of a tile's rows sums the partials a split wrote and
// applies the scalars: `C = alpha * sum + beta * C`. The sum is in the order
// the splits are numbered, so a split call is as repeatable as one block call.

//: One lane's four values, which is one request on a plane and one store of the
//: output. A plane always holds a whole tile, so the read is never clipped and
//: only the output's own end clips a store.
struct alignas(16) ReduceVector {
  float element[kReduceVector];
};

//: The same four values at the sixteen-bit output's width.
struct alignas(8) ReducePacked {
  std::uint32_t low;
  std::uint32_t high;
};

static_assert(kReduceVector == 4,
              "the sixteen-bit store packs one whole vector");

//: One lane's four values, as one request. The row base and the tile's column
//: base are on the vector's boundary for both element widths.
//:
//: The forms are the tree's own and not `float4` and `uint2`, because the
//: emulation arm compiles this file with the host compiler.
template <typename COut>
__device__ __forceinline__ void StoreReduceVector(COut* base, std::size_t slot,
                                                  const ReduceVector& value) {
  if constexpr (sizeof(COut) == 4) {
    *reinterpret_cast<ReduceVector*>(base + slot) = value;
  } else {
    ReducePacked packed;
    packed.low =
        static_cast<std::uint32_t>(FloatToBf16Bits(value.element[0])) |
        (static_cast<std::uint32_t>(FloatToBf16Bits(value.element[1])) << 16);
    packed.high =
        static_cast<std::uint32_t>(FloatToBf16Bits(value.element[2])) |
        (static_cast<std::uint32_t>(FloatToBf16Bits(value.element[3])) << 16);
    *reinterpret_cast<ReducePacked*>(base + slot) = packed;
  }
}

template <typename COut>
__global__ void WgmmaReduceKernel(const float* __restrict__ partials,
                                  COut* __restrict__ c, int grid_m, int split,
                                  int m, int n, float alpha, float beta,
                                  int ldc, long long stride_c,
                                  const float* scale_a, const float* scale_b) {
  const int tile = static_cast<int>(blockIdx.x);
  const int m_tile = tile % grid_m;
  const int n_tile = tile / grid_m;
  const int m0 = m_tile * kDefault.tile_m;
  const int n0 = n_tile * kDefault.tile_n;
  //: The plane this block serves. A batch's partials start one whole slab past
  //: the one before it, and its output starts one plane stride past.
  const int batch = static_cast<int>(blockIdx.z);
  const std::size_t slab = static_cast<std::size_t>(batch) *
                           static_cast<std::size_t>(gridDim.x) *
                           static_cast<std::size_t>(split);
  c += static_cast<std::size_t>(batch) * static_cast<std::size_t>(stride_c);
  const float* source =
      partials + (slab + static_cast<std::size_t>(tile) *
                             static_cast<std::size_t>(split)) *
                     kTileElements;
  float effective_alpha = alpha;
  if (scale_a != nullptr) effective_alpha *= *scale_a;
  if (scale_b != nullptr) effective_alpha *= *scale_b;
  constexpr int kRowsPerBlock = kDefault.tile_m / kReduceBlocks;
  constexpr int kElementsPerBlock = kRowsPerBlock * kDefault.tile_n;
  const int first = static_cast<int>(blockIdx.y) * kElementsPerBlock;
  const int last = first + kElementsPerBlock;
  const int step = static_cast<int>(blockDim.x) * kReduceVector;
  for (int index = first + static_cast<int>(threadIdx.x) * kReduceVector;
       index < last; index += step) {
    const int row = index / kDefault.tile_n;
    const int out_row = m0 + row;
    if (out_row >= m) continue;
    const int out_column = n0 + index - row * kDefault.tile_n;
    ReduceVector sum{};
    for (int part = 0; part < split; ++part) {
      const ReduceVector chunk = *reinterpret_cast<const ReduceVector*>(
          source + static_cast<std::size_t>(part) * kTileElements + index);
      for (int one = 0; one < kReduceVector; ++one) {
        sum.element[one] += chunk.element[one];
      }
    }
    const std::size_t slot =
        static_cast<std::size_t>(out_row) * static_cast<std::size_t>(ldc) +
        static_cast<std::size_t>(out_column);
    ReduceVector value;
    for (int one = 0; one < kReduceVector; ++one) {
      value.element[one] = effective_alpha * sum.element[one];
      if (beta != 0.0f && out_column + one < n) {
        value.element[one] += beta * static_cast<float>(c[slot + one]);
      }
    }
    // A whole vector is one store. The ragged last panel of a tile writes the
    // columns the output holds, one element at a time.
    if (out_column + kReduceVector <= n) {
      StoreReduceVector<COut>(c, slot, value);
      continue;
    }
    for (int one = 0; one < kReduceVector && out_column + one < n; ++one) {
      c[slot + one] = static_cast<COut>(value.element[one]);
    }
  }
}

// --- The host side ----------------------------------------------------------

//: The one driver entry this file takes.
//: The runtime is asked for the symbol, so this translation unit links no
//: driver library.
using EncodeTiledFunction =
    CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                 const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

#if defined(NANOCHAT_HOPPER_EMU_ARM)

//: The emulation states the encoder directly, because its runtime header holds
//: the driver's own symbol and no entry-point lookup.
//: Every map this body states is rank three: the two axes of the product and
//: the plane of the batch. A batch of one states a third extent of one, so one
//: code path serves both, and the kernel reads the plane from `blockIdx.z`.
CUresult Encode(CUtensorMap* map, CUtensorMapDataType type, void* base,
                const cuuint64_t* dims, const cuuint64_t* strides,
                const cuuint32_t* box) {
  const cuuint32_t element[3] = {1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, type, 3, base, dims, strides, box, element,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

#else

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

CUresult Encode(CUtensorMap* map, CUtensorMapDataType type, void* base,
                const cuuint64_t* dims, const cuuint64_t* strides,
                const cuuint32_t* box) {
  const cuuint32_t element[3] = {1, 1, 1};
  return EncodeTiled()(
      map, type, 3, base, dims, strides, box, element,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

#endif  // the encoder's two arms

//: One k-major operand's map: the contraction axis is the inner one, the box
//: spans the whole swizzle width, and the second box extent is the panel's
//: rows. The third axis is the batch, and `plane_stride` is the distance
//: between two planes of it in elements.
template <typename Element>
bool MakeKMap(CUtensorMap* map, const void* base, int k, int rows,
              int stride_elements, int box_rows, int batch_count,
              std::int64_t plane_stride) {
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(k),
                              static_cast<cuuint64_t>(rows),
                              static_cast<cuuint64_t>(batch_count)};
  const cuuint64_t strides[2] = {
      static_cast<cuuint64_t>(stride_elements) * sizeof(Element),
      static_cast<cuuint64_t>(plane_stride) * sizeof(Element)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(SliceElements<Element>()),
                             static_cast<cuuint32_t>(box_rows), 1};
  const CUtensorMapDataType type = sizeof(Element) == 1
                                       ? CU_TENSOR_MAP_DATA_TYPE_UINT8
                                       : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  return Encode(map, type, const_cast<void*>(base), dims, strides, box) ==
         CUDA_SUCCESS;
}

//: One mn-major operand's map: the output axis is the inner one, so the inner
//: box extent is one swizzle span of output values and the second is the
//: contraction axis of one slice. The third axis is the batch, as `MakeKMap`
//: states it.
template <typename Element>
bool MakeMnMap(CUtensorMap* map, const void* base, int rows, int k,
               int stride_elements, int batch_count,
               std::int64_t plane_stride) {
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(rows),
                              static_cast<cuuint64_t>(k),
                              static_cast<cuuint64_t>(batch_count)};
  const cuuint64_t strides[2] = {
      static_cast<cuuint64_t>(stride_elements) * sizeof(Element),
      static_cast<cuuint64_t>(plane_stride) * sizeof(Element)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(SliceElements<Element>()),
                             static_cast<cuuint32_t>(SliceElements<Element>()),
                             1};
  const CUtensorMapDataType type = sizeof(Element) == 1
                                       ? CU_TENSOR_MAP_DATA_TYPE_UINT8
                                       : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  return Encode(map, type, const_cast<void*>(base), dims, strides, box) ==
         CUDA_SUCCESS;
}

//: The partials' map: the same swizzled form as the output's, one plane a tile,
//: so a split's epilogue writes its own plane with no change to its store path.
//: The third axis is the batch, and a batch's partials start one whole slab
//: past the one before it.
bool MakePartialMap(CUtensorMap* map, const float* base, int planes, int tile_m,
                    int tile_n, int batch_count) {
  const cuuint64_t dims[3] = {
      static_cast<cuuint64_t>(tile_n),
      static_cast<cuuint64_t>(planes) * static_cast<cuuint64_t>(tile_m),
      static_cast<cuuint64_t>(batch_count)};
  const cuuint64_t strides[2] = {
      static_cast<cuuint64_t>(tile_n) * sizeof(float),
      static_cast<cuuint64_t>(planes) * static_cast<cuuint64_t>(tile_m) *
          static_cast<cuuint64_t>(tile_n) * sizeof(float)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(StoreColumns<float>()),
                             static_cast<cuuint32_t>(StoreRows<float>()), 1};
  return Encode(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                const_cast<void*>(static_cast<const void*>(base)), dims,
                strides, box) == CUDA_SUCCESS;
}

//: The output's map. A panel of the store buffer is one swizzle span wide, so
//: the map states the same swizzled form the staging does, and every write past
//: the last column or row is clamped by the map's own extent. The third axis is
//: the batch, and `plane_stride` is the distance between two planes in
//: elements.
template <typename COut>
bool MakeCMap(CUtensorMap* map, COut* base, int n, int m, int ldc,
              int batch_count, std::int64_t plane_stride) {
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(n),
                              static_cast<cuuint64_t>(m),
                              static_cast<cuuint64_t>(batch_count)};
  const cuuint64_t strides[2] = {
      static_cast<cuuint64_t>(ldc) * sizeof(COut),
      static_cast<cuuint64_t>(plane_stride) * sizeof(COut)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(StoreColumns<COut>()),
                             static_cast<cuuint32_t>(StoreRows<COut>()), 1};
  const CUtensorMapDataType type = sizeof(COut) == 2
                                       ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
                                       : CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
  return Encode(map, type, const_cast<void*>(static_cast<const void*>(base)),
                dims, strides, box) == CUDA_SUCCESS;
}

//: The opt-in shared-memory limit, asked once for each kernel.
//:
//: The limit is a fact of the kernel and not of the call, so the three
//: instantiations are remembered by name and no launch repeats the call. The
//: list is keyed on the kernel and not on its type, because the two bf16
//: instantiations are one pointer type: a static keyed on the type would set
//: the limit on whichever kernel ran first, and the other one's launch would
//: fail with `invalid argument`.
template <typename Kernel>
bool Configured(Kernel kernel) {
  static Kernel seen[kInstantiations] = {};
  static int count = 0;
  for (int i = 0; i < count; ++i) {
    if (seen[i] == kernel) return true;
  }
  // The limit is the larger of the two schedules, because it is one ceiling for
  // every call the kernel serves, and a launch asks for what it needs.
  if (cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           kMaxRequestBytes) != cudaSuccess) {
    return false;
  }
  if (count < kInstantiations) seen[count++] = kernel;
  return true;
}

//: The partials a split writes, one process-wide buffer that grows as a shape
//: asks for more. A call that allocates its own would pay a driver allocation
//: for every launch, and the shapes that split are the small ones where that
//: cost is the whole gain.
float* PartialBuffer(std::size_t bytes) {
  static float* buffer = nullptr;
  static std::size_t holding = 0;
  if (bytes <= holding) return buffer;
  if (buffer != nullptr) Free(buffer);
  buffer = static_cast<float*>(Alloc(bytes));
  holding = buffer != nullptr ? bytes : 0;
  return buffer;
}

//: The tile count the split weighs, capped so a large batch cannot overflow the
//: count the rule takes. The cap is far above any grid this body launches, and
//: a count at or above the resident block count answers one split either way.
constexpr int kMaxWeighedTiles = 1 << 24;

//: The split this call takes: the rule's answer, or the count
//: `NANOCHAT_WGMMA_SPLIT` names for a measurement or a test.
int SplitCount(int tiles, int resident, int slices) {
  const char* setting = std::getenv("NANOCHAT_WGMMA_SPLIT");
  int split = wt::SplitFor(tiles, resident, slices);
  if (setting != nullptr && setting[0] != '\0') {
    const int named = std::atoi(setting);
    if (named > 0) split = named;
  }
  if (split < 1) split = 1;
  if (split > slices) split = slices;
  return split;
}

//: The one refusal that keeps this body an answer and not a wrong one: a shape
//: the kernel is not built for. The judge of `gemm_shape.h` states the eight
//: conditions, and this file takes every one of them.
//: The widest column count of one raster group, which is the panel count a
//: wave can hold. It is a divisor of the grid's column count, so the padding is
//: one axis and not two.
constexpr int kRasterColumns = 16;

//: The blocks one group aims for: the multiprocessors of the part, because one
//: block holds one of them at this window.
int ResidentBlocks() {
  static const int count = [] {
    const int multiprocessors = cuda_backend::MultiprocessorCount();
    return multiprocessors > 0 ? multiprocessors : 1;
  }();
  return count;
}

int GroupColumns(int grid_n) {
  const int limit = grid_n < kRasterColumns ? grid_n : kRasterColumns;
  for (int columns = limit; columns > 1; --columns) {
    if (grid_n % columns == 0) return columns;
  }
  return 1;
}

template <typename Element, Fp8Format kFormatA = Fp8Format::kE4M3,
          Fp8Format kFormatB = Fp8Format::kE4M3>
bool LaunchTyped(OperandForm form, const ResolvedGemm& gemm, const void* a,
                 const void* b, void* c, bool fp32_c,
                 const float* scale_a = nullptr,
                 const float* scale_b = nullptr) {
  CUtensorMap map_a{};
  CUtensorMap map_b{};
  CUtensorMap map_c{};
  const bool made_a =
      AMnMajor(form)
          ? MakeMnMap<Element>(&map_a, a, gemm.m, gemm.k, gemm.lda,
                               gemm.batch_count, gemm.stride_a)
          : MakeKMap<Element>(&map_a, a, gemm.k, gemm.m, gemm.lda,
                              kDefault.tile_m, gemm.batch_count, gemm.stride_a);
  if (!made_a) StopOnMapRefusal(gemm, "first operand");
  const bool made_b =
      BMnMajor(form)
          ? MakeMnMap<Element>(&map_b, b, gemm.n, gemm.k, gemm.ldb,
                               gemm.batch_count, gemm.stride_b)
          : MakeKMap<Element>(&map_b, b, gemm.k, gemm.n, gemm.ldb,
                              kDefault.tile_n, gemm.batch_count, gemm.stride_b);
  if (!made_b) StopOnMapRefusal(gemm, "second operand");
  const bool made_c =
      fp32_c ? MakeCMap(&map_c, static_cast<float*>(c), gemm.n, gemm.m,
                        gemm.ldc, gemm.batch_count, gemm.stride_c)
             : MakeCMap(&map_c, static_cast<ComputeType*>(c), gemm.n, gemm.m,
                        gemm.ldc, gemm.batch_count, gemm.stride_c);
  if (!made_c) StopOnMapRefusal(gemm, "output");

  const int grid_m = (gemm.m + kDefault.tile_m - 1) / kDefault.tile_m;
  const int grid_n = (gemm.n + kDefault.tile_n - 1) / kDefault.tile_n;
  if (grid_m <= 0 || grid_n <= 0) return false;

  // The raster's two counts. A group is about one wave of blocks, so its panels
  // stay in the second-level cache. The column count is a divisor of the tile
  // column count, so only the row count is padded.
  const int group_n = GroupColumns(grid_n);
  int group_m = ResidentBlocks() / group_n;
  if (group_m < 1) group_m = 1;
  if (group_m > grid_m) group_m = grid_m;
  const int padded_m = (grid_m + group_m - 1) / group_m * group_m;
  const int grid = padded_m * grid_n;

  // The split over the contraction axis. A call whose tiles fill the GPU takes
  // one block a tile and writes C. A call that leaves the GPU partly idle
  // takes several blocks a tile, each over a range of the contraction axis, and
  // writes a partial plane that the reduction pass sums.
  constexpr int kSliceElements = SliceElements<Element>();
  const int slices = (gemm.k + kSliceElements - 1) / kSliceElements;
  const int tiles = grid_m * grid_n;
  // The split answers one question: does this call fill the GPU? A batch fills
  // it with the tiles of every plane, so the count it weighs is the batch's and
  // a batched call therefore takes one block a tile and no partial pass.
  const long long batch_tiles =
      static_cast<long long>(tiles) * static_cast<long long>(gemm.batch_count);
  const int weighed_tiles = batch_tiles > kMaxWeighedTiles
                                ? kMaxWeighedTiles
                                : static_cast<int>(batch_tiles);
  const bool small_decode = IsSmallDecodeGemm(gemm) && form == OperandForm::kNt;
  int split =
      small_decode ? 1 : SplitCount(weighed_tiles, ResidentBlocks(), slices);
  int slices_per_split = (slices + split - 1) / split;
  split = slices_per_split > 0
              ? (slices + slices_per_split - 1) / slices_per_split
              : 1;
  const bool partial = split > 1;
  const std::size_t partial_elements = static_cast<std::size_t>(tiles) * split *
                                       kTileElements * gemm.batch_count;
  float* partials = nullptr;
  if (partial) {
    partials = PartialBuffer(partial_elements * sizeof(float));
    if (partials == nullptr) return false;
    // The partials take the output's map shape, one plane a split, in fp32.
    if (!MakePartialMap(&map_c, partials, tiles * split, kDefault.tile_m,
                        kDefault.tile_n, gemm.batch_count)) {
      StopOnMapRefusal(gemm, "partial");
    }
  }

  // The blocks of one split. A call that walks takes one block a
  // multiprocessor and each block visits several tiles, which keeps its
  // pipeline across the tile boundary and removes the fill from a row of ten or
  // twenty slices. A split call owns one tile a block: that is the invariant
  // the fourth stage is bought with, so it launches its tiles and no fewer.
  const int resident = ResidentBlocks() > 0 ? ResidentBlocks() : 1;
  const int per_split = partial ? grid : resident;
  const int blocks = grid < per_split ? grid : per_split;

  auto run = [&](auto direct_kernel, auto partial_kernel, auto reduce_kernel,
                 auto* out) {
    auto* kernel = partial ? partial_kernel : direct_kernel;
    if (!Configured(kernel)) return false;
    cuda_backend::Launch(
        kernel, dim3(blocks, split, gemm.batch_count), dim3(kThreads),
        partial ? kSplitRequestBytes : kWalkRequestBytes, map_a, map_b, map_c,
        out, gemm.m, gemm.n, gemm.k, grid_n, group_m, group_n, slices_per_split,
        gemm.alpha, gemm.beta, gemm.ldc, gemm.stride_c, scale_a, scale_b);
    if (partial) {
      // The reduction pass: sixteen blocks a tile, over the planes the split
      // wrote, one plane of the batch at a time.
      cuda_backend::Launch(
          reduce_kernel, dim3(tiles, kReduceBlocks, gemm.batch_count),
          dim3(256), 0, partials, out, grid_m, split, gemm.m, gemm.n,
          gemm.alpha, gemm.beta, gemm.ldc, gemm.stride_c, scale_a, scale_b);
    }
    return true;
  };

  if (form == OperandForm::kTn) {
    // The mn-major pair serves both stores. The weight gradient accumulates in
    // fp32; the attention backward's `dK` and `dV` state one product per
    // `(batch, head)` in the dense path, so one rounding is the whole of their
    // error and the bf16 store halves the epilogue.
    if (fp32_c) {
      return run(GemmWgmmaKernel<Element, OperandForm::kTn, float, false,
                                 kFormatA, kFormatB>,
                 GemmWgmmaKernel<Element, OperandForm::kTn, float, true,
                                 kFormatA, kFormatB>,
                 WgmmaReduceKernel<float>, static_cast<float*>(c));
    }
    return run(GemmWgmmaKernel<Element, OperandForm::kTn, ComputeType, false,
                               kFormatA, kFormatB>,
               GemmWgmmaKernel<Element, OperandForm::kTn, ComputeType, true,
                               kFormatA, kFormatB>,
               WgmmaReduceKernel<ComputeType>, static_cast<ComputeType*>(c));
  }
  if (fp32_c) {
    if constexpr (sizeof(Element) == 1) {
      // The transposed fp8 weight gradient reaches the same nt body with an
      // fp32 store. The bf16 body refuses that pair because it has no case.
      if (form == OperandForm::kNt) {
        return run(GemmWgmmaKernel<Element, OperandForm::kNt, float, false,
                                   kFormatA, kFormatB>,
                   GemmWgmmaKernel<Element, OperandForm::kNt, float, true,
                                   kFormatA, kFormatB>,
                   WgmmaReduceKernel<float>, static_cast<float*>(c));
      }
    }
    return false;
  }
  if (form == OperandForm::kNt) {
    return run(GemmWgmmaKernel<Element, OperandForm::kNt, ComputeType, false,
                               kFormatA, kFormatB>,
               GemmWgmmaKernel<Element, OperandForm::kNt, ComputeType, true,
                               kFormatA, kFormatB>,
               WgmmaReduceKernel<ComputeType>, static_cast<ComputeType*>(c));
  }
  return run(GemmWgmmaKernel<Element, OperandForm::kNn, ComputeType, false,
                             kFormatA, kFormatB>,
             GemmWgmmaKernel<Element, OperandForm::kNn, ComputeType, true,
                             kFormatA, kFormatB>,
             WgmmaReduceKernel<ComputeType>, static_cast<ComputeType*>(c));
}

//: True when this process runs on the instruction's floor.
//:
//: **Read once.** `GetCaps` asks the driver for the device's properties, and
//: that question costs milliseconds: a launcher that asks it on every call pays
//: a fixed cost larger than most of the products it serves. The first GPU run
//: of the sweep read 3.46 ms a call for that reason, which is why this is a
//: static and not a call.
bool DeviceCanRun() {
  static const bool ready = [] {
    const Caps caps = GetCaps();
    return caps.is_device && caps.compute_major == 9 && caps.compute_minor == 0;
  }();
  return ready;
}

}  // namespace

bool LaunchSmallDecodeGemm(const ResolvedGemm& gemm, const ComputeType* a,
                           const ComputeType* b, ComputeType* c) {
  if constexpr (!kComputeIsBf16) return false;
  if (!IsSmallDecodeGemm(gemm)) return false;
  LaunchSmallDecodeGemmImpl(gemm, a, b, c);
  return true;
}

int GemmWgmmaSharedBytes() { return kMaxRequestBytes; }

bool GemmWgmmaAvailable() {
  if constexpr (!kComputeIsBf16) return false;
  return DeviceCanRun();
}

bool LaunchGemmWgmma(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c) {
  if constexpr (!kComputeIsBf16) return false;
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
  if (IsSmallDecodeGemm(gemm)) {
    LaunchSmallDecodeGemmImpl(gemm, a, b, c);
    return true;
  }
  // The judge runs before a map is built and before any launch, so a shape the
  // body cannot take costs no GPU time. The refusal is the stop: no other path
  // computes the product, and the seam has no status to return.
  RequireWgmma(gemm, a, b, c, /*fp32_c=*/false, DeviceCanRun());
  OperandForm form = OperandForm::kNt;
  if (!FormOf(gemm, &form)) return false;
  return LaunchTyped<ComputeType>(form, gemm, a, b, c, /*fp32_c=*/false);
}

bool LaunchGemmWgmmaToFp32(const GemmParams& params, const ComputeType* a,
                           const ComputeType* b, float* c) {
  if constexpr (!kComputeIsBf16) return false;
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/true);
  RequireWgmma(gemm, a, b, c, /*fp32_c=*/true, DeviceCanRun());
  OperandForm form = OperandForm::kNt;
  if (!FormOf(gemm, &form)) return false;
  return LaunchTyped<ComputeType>(form, gemm, a, b, c, /*fp32_c=*/true);
}

#if defined(NANOCHAT_HOPPER_EMU_ARM)

bool LaunchGemmWgmmaFp8(const ScaledGemmParams& params, const std::uint8_t* a,
                        const std::uint8_t* b, void* c, bool fp32_c) {
  (void)params;
  (void)a;
  (void)b;
  (void)c;
  (void)fp32_c;
  return false;
}

#else

//: The scaled fp8 call, resolved to the same shapes the bf16 body uses. The
//: seam's scaled block states dense leading dimensions, so the shared resolver
//: derives them from the transpose flags exactly as `GemmParams` does.
ResolvedGemm ResolveScaledGemm(const ScaledGemmParams& params, bool fp32_c) {
  GemmParams plain;
  plain.m = params.m;
  plain.n = params.n;
  plain.k = params.k;
  plain.batch_count = params.batch_count;
  plain.alpha = params.alpha;
  plain.beta = params.beta;
  plain.transpose_a = params.transpose_a;
  plain.transpose_b = params.transpose_b;
  return ResolveGemm(plain, fp32_c);
}

//: The fp8 aligned-stride rule: an operand element is one byte and the output
//: element is two or four bytes. Every leading dimension and plane stride must
//: still sit on the sixteen-byte boundary the TMA map states.
bool JudgeFp8(const ResolvedGemm& gemm, const void* a, const void* b,
              const void* c, bool fp32_c, bool device_ok) {
  if (!IsCallableGemm(gemm)) return false;
  // The three fp8 forms follow LaunchTyped's table: an fp32 store is served
  // by the nt and tn bodies, while the nn body stores the compute type.
  OperandForm form = OperandForm::kNt;
  if (!FormOf(gemm, &form)) return false;
  if (fp32_c && form == OperandForm::kNn) return false;
  if (gemm.k % 32 != 0) return false;
  if (!AlignedStride(gemm.lda, 1) || !AlignedStride(gemm.ldb, 1) ||
      !AlignedC(gemm.ldc, fp32_c)) {
    return false;
  }
  if (gemm.batch_count > 1 &&
      (!AlignedStride(gemm.stride_a, 1) || !AlignedStride(gemm.stride_b, 1) ||
       !AlignedStride(gemm.stride_c, fp32_c ? 4 : 2))) {
    return false;
  }
  if (!AlignedPointer(a) || !AlignedPointer(b) || !AlignedPointer(c)) {
    return false;
  }
  return device_ok;
}

//: One 32-by-32 byte transpose tile, shared by the dgrad and wgrad operands.
//: The fp8 warpgroup instruction has no transpose immediate, so an operand
//: whose contraction axis is not the contiguous one is moved into the k-major
//: form before the body runs.
constexpr int kFp8TransposeTile = 64;
__global__ void TransposeFp8Kernel(const std::uint8_t* __restrict__ src,
                                   std::uint8_t* __restrict__ dst, int rows,
                                   int cols, int planes, long long src_stride,
                                   long long dst_stride) {
  __shared__ std::uint8_t tile[kFp8TransposeTile][kFp8TransposeTile + 1];
  const int plane = static_cast<int>(blockIdx.z);
  const int r0 = static_cast<int>(blockIdx.y) * kFp8TransposeTile;
  const int c0 = static_cast<int>(blockIdx.x) * kFp8TransposeTile;
  const std::uint8_t* from = src + static_cast<long long>(plane) * src_stride;
  std::uint8_t* to = dst + static_cast<long long>(plane) * dst_stride;
  const int x = static_cast<int>(threadIdx.x);  // 0..31
  const int y = static_cast<int>(threadIdx.y);  // 0..7
  for (int ly = y; ly < kFp8TransposeTile; ly += 8) {
    if (r0 + ly >= rows) continue;
    const std::uint8_t* row =
        from + static_cast<long long>(r0 + ly) * cols + c0;
    for (int lx = x; lx < kFp8TransposeTile; lx += 32) {
      if (c0 + lx < cols) tile[ly][lx] = row[lx];
    }
  }
  __syncthreads();
  for (int ly = y; ly < kFp8TransposeTile; ly += 8) {
    if (c0 + ly >= cols) continue;
    std::uint8_t* row = to + static_cast<long long>(c0 + ly) * rows + r0;
    for (int lx = x; lx < kFp8TransposeTile; lx += 32) {
      if (r0 + lx < rows) row[lx] = tile[lx][ly];
    }
  }
}

std::uint8_t* Fp8TransposeBuffer(std::size_t bytes) {
  static std::uint8_t* buffer = nullptr;
  static std::size_t holding = 0;
  if (bytes <= holding) return buffer;
  if (buffer != nullptr) Free(buffer);
  buffer = static_cast<std::uint8_t*>(Alloc(bytes));
  holding = buffer != nullptr ? bytes : 0;
  return buffer;
}

void LaunchTranspose(const std::uint8_t* src, std::uint8_t* dst, int rows,
                     int cols, int planes, long long src_stride,
                     long long dst_stride) {
  const int blocks_x = (cols + kFp8TransposeTile - 1) / kFp8TransposeTile;
  const int blocks_y = (rows + kFp8TransposeTile - 1) / kFp8TransposeTile;
  cuda_backend::Launch(TransposeFp8Kernel, dim3(blocks_x, blocks_y, planes),
                       dim3(32, 8), 0, src, dst, rows, cols, planes, src_stride,
                       dst_stride);
}

template <Fp8Format kFormatA, Fp8Format kFormatB>
bool LaunchFp8WithFormats(const ScaledGemmParams& params,
                          const ResolvedGemm& gemm, const std::uint8_t* a,
                          const std::uint8_t* b, void* c, bool fp32_c,
                          OperandForm form) {
  const int planes = gemm.batch_count > 0 ? gemm.batch_count : 1;
  const std::uint8_t* a_k = a;
  const std::uint8_t* b_k = b;
  // The transposed operands are dense row-major [m, k] and [n, k] after the
  // move, so one workspace holds both planes when the weight gradient needs
  // them.
  const std::size_t a_plane =
      static_cast<std::size_t>(gemm.m) * static_cast<std::size_t>(gemm.k);
  const std::size_t b_plane =
      static_cast<std::size_t>(gemm.n) * static_cast<std::size_t>(gemm.k);
  std::uint8_t* workspace = nullptr;
  if (form != OperandForm::kNt) {
    const std::size_t want =
        (form == OperandForm::kTn ? a_plane + b_plane : b_plane) * planes;
    workspace = Fp8TransposeBuffer(want);
    if (workspace == nullptr) return false;
  }
  if (form == OperandForm::kTn) {
    std::uint8_t* a_t = workspace;
    std::uint8_t* b_t = workspace + a_plane * planes;
    // A is stored [k, m] with m contiguous; transpose it to [m, k].
    LaunchTranspose(a, a_t, gemm.k, gemm.m, planes, gemm.stride_a,
                    static_cast<long long>(a_plane));
    // B is stored [k, n] with n contiguous; transpose it to [n, k].
    LaunchTranspose(b, b_t, gemm.k, gemm.n, planes, gemm.stride_b,
                    static_cast<long long>(b_plane));
    a_k = a_t;
    b_k = b_t;
  } else if (form == OperandForm::kNn) {
    std::uint8_t* b_t = workspace;
    LaunchTranspose(b, b_t, gemm.k, gemm.n, planes, gemm.stride_b,
                    static_cast<long long>(b_plane));
    b_k = b_t;
  }
  ResolvedGemm dense;
  dense.m = gemm.m;
  dense.n = gemm.n;
  dense.k = gemm.k;
  dense.batch_count = planes;
  dense.transpose_a = false;
  dense.transpose_b = true;
  dense.alpha = gemm.alpha;
  dense.beta = gemm.beta;
  dense.fp32_c = fp32_c;
  dense.lda = gemm.k;
  dense.ldb = gemm.k;
  dense.ldc = gemm.n;
  dense.stride_a = static_cast<long long>(a_plane);
  dense.stride_b = static_cast<long long>(b_plane);
  dense.stride_c = static_cast<long long>(gemm.m) * gemm.ldc;
  return LaunchTyped<std::uint8_t, kFormatA, kFormatB>(
      OperandForm::kNt, dense, a_k, b_k, c, fp32_c, params.scale_a,
      params.scale_b);
}

bool LaunchGemmWgmmaFp8(const ScaledGemmParams& params, const std::uint8_t* a,
                        const std::uint8_t* b, void* c, bool fp32_c) {
  if constexpr (!kComputeIsBf16) return false;
  const ResolvedGemm gemm = ResolveScaledGemm(params, fp32_c);
  if (!JudgeFp8(gemm, a, b, c, fp32_c, DeviceCanRun())) {
    std::fprintf(stderr,
                 "fatal: the warpgroup fp8 GEMM cannot take "
                 "m=%d n=%d k=%d batch=%d lda=%d ldb=%d ldc=%d%s%s%s "
                 "formats=%d,%d.\n"
                 "  it takes dense fp8 operands, k a multiple of 32, every "
                 "leading dimension and pointer on 16 bytes, one of the three "
                 "operand forms, and the E4M3/E4M3 or E5M2/E4M3 pair.\n",
                 gemm.m, gemm.n, gemm.k, gemm.batch_count, gemm.lda, gemm.ldb,
                 gemm.ldc, gemm.transpose_a ? " transpose_a" : "",
                 gemm.transpose_b ? " transpose_b" : "",
                 fp32_c ? " fp32_c" : "", static_cast<int>(params.format_a),
                 static_cast<int>(params.format_b));
    std::exit(1);
  }
  OperandForm form = OperandForm::kNt;
  if (!FormOf(gemm, &form)) {
    std::fprintf(stderr, "fatal: the fp8 GEMM form is not instantiated.\n");
    std::exit(1);
  }
  if (params.format_a == Fp8Format::kE4M3 &&
      params.format_b == Fp8Format::kE4M3) {
    return LaunchFp8WithFormats<Fp8Format::kE4M3, Fp8Format::kE4M3>(
        params, gemm, a, b, c, fp32_c, form);
  }
  if (params.format_a == Fp8Format::kE5M2 &&
      params.format_b == Fp8Format::kE4M3) {
    return LaunchFp8WithFormats<Fp8Format::kE5M2, Fp8Format::kE4M3>(
        params, gemm, a, b, c, fp32_c, form);
  }
  std::fprintf(stderr,
               "fatal: the fp8 GEMM format pair %d,%d is not instantiated; "
               "use E4M3/E4M3 or E5M2/E4M3.\n",
               static_cast<int>(params.format_a),
               static_cast<int>(params.format_b));
  std::exit(1);
}

#endif  // NANOCHAT_HOPPER_EMU_ARM

}  // namespace kernels
}  // namespace nanochat
