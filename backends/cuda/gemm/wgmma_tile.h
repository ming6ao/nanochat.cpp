#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_WGMMA_TILE_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_WGMMA_TILE_H_

// The schedule of the warpgroup GEMM tile (docs/kernels.md Part 3 section 4).
//
// The tile is the whole design in one struct. It states the block's output
// box, the depth of one k slice, and the depth of the copy pipeline, and every
// other count below is derived, so a schedule that asks for a window the card
// cannot hold fails this header's host test and not a card run.
//
// **One warpgroup owns sixty-four rows and the whole two hundred and fifty-six
// columns.** The product is `wgmma.mma_async.sync.aligned.m64n256k16`, so one
// instruction covers a warpgroup's whole tile and the columns are its own
// width. Two consumer warpgroups make the block's hundred and twenty-eight
// rows, and one producer warpgroup issues every copy.
//
// **The two operand forms.** A staged operand is either k-major, which is the
// form a copy of a k-contiguous panel fills, or mn-major, which is the form a
// copy of an n-contiguous or m-contiguous panel fills. `hopper_ops.cuh` states
// the descriptor each form takes; this header states only the counts both
// forms share.
//
// **The inner axis of a staged row is sixty-four elements**, which is the
// hundred and twenty-eight bytes the shared swizzle spans. The Tensor Memory
// Accelerator writes the box in the map's axis order and the descriptor states
// the same layout, so the two cannot disagree about a byte.
//
// Precision free: ints only, so `dispatch_test` and the benchmark read a
// schedule with no device and no CUDA type.

#include <cstddef>

namespace nanochat {
namespace kernels {
namespace wgmma_tile {

// One schedule.
struct Schedule {
  // Rows of C one block owns. Two consumer warpgroups, sixty-four rows each.
  int tile_m;
  // Columns of C one block owns, which is the instruction's own width.
  int tile_n;
  // The k extent of one staged slice. Four atoms of sixteen.
  int k_slice;
  // The depth of the copy pipeline.
  int stages;
};

//: The schedule of a call whose blocks walk several tiles. The store buffer is
//: full size, so the part holds three stages beside it.
inline constexpr Schedule kDefault{128, 256, 64, 3};

//: The schedule of a call that splits: one block a tile, so nothing is walked
//: and a deeper pipeline is all that is left to spend on. Its store lies over
//: the window, which is what the fourth stage costs (docs/kernels.md Part 3
//: section 6.3).
inline constexpr Schedule kSplit{128, 256, 64, 4};

//: The instruction's own extents.
inline constexpr int kAtomM = 64;
inline constexpr int kAtomN = 256;
inline constexpr int kAtomK = 16;

//: Threads of one warpgroup, which is the width the instruction spans.
inline constexpr int kWarpgroupThreads = 128;

//: The warpgroups of a block that issue no product: the one producer of every
//: copy and every store.
inline constexpr int kProducerWarpgroups = 1;

//: Elements of one bf16 operand.
inline constexpr int kElementBytes = 2;

//: The bytes the shared swizzle spans, which is also the staged inner axis.
inline constexpr int kSwizzleBytes = 128;
inline constexpr int kSwizzleColumns = kSwizzleBytes / kElementBytes;

//: The K-major descriptor: an atom's two halves are one leading offset apart,
//: and eight staged rows are one strided group.
inline constexpr int kDescriptorLeadingBytes = 16;
inline constexpr int kDescriptorStrideBytes = 8 * kSwizzleBytes;

//: Where the window starts, on the boundary the copy engine writes on and the
//: boundary the 128-byte swizzle repeats on. The descriptor states a base
//: offset of zero, so the window's first byte and every stage after it sit on
//: this boundary.
inline constexpr int kWindowAlign = 1024;

//: The most shared memory one block of an Hopper part can ask for, which is the
//: opt-in limit and not the 48 KiB static one.
inline constexpr int kMaxSharedBytes = 227 * 1024;

// --- The derived counts -----------------------------------------------------

//: The consumer warpgroups of one block: one for each sixty-four rows.
template <class ScheduleT>
constexpr int Warpgroups(ScheduleT s) {
  return s.tile_m / kAtomM;
}

template <class ScheduleT>
constexpr int ConsumerThreads(ScheduleT s) {
  return Warpgroups(s) * kWarpgroupThreads;
}

template <class ScheduleT>
constexpr int Threads(ScheduleT s) {
  return ConsumerThreads(s) + kProducerWarpgroups * kWarpgroupThreads;
}

//: Elements of A one stage holds: the block's rows by the k slice.
template <class ScheduleT>
constexpr int AElements(ScheduleT s) {
  return s.tile_m * s.k_slice;
}

//: Elements of B one stage holds: the block's columns by the k slice.
template <class ScheduleT>
constexpr int BElements(ScheduleT s) {
  return s.tile_n * s.k_slice;
}

template <class ScheduleT>
constexpr int ABytes(ScheduleT s) {
  return AElements(s) * kElementBytes;
}

template <class ScheduleT>
constexpr int BBytes(ScheduleT s) {
  return BElements(s) * kElementBytes;
}

template <class ScheduleT>
constexpr int StageBytes(ScheduleT s) {
  return ABytes(s) + BBytes(s);
}

//: The staged slices and nothing else.
template <class ScheduleT>
constexpr int WindowBytes(ScheduleT s) {
  return s.stages * StageBytes(s);
}

//: The handoff objects: one ready barrier and one free barrier for each stage.
template <class ScheduleT>
constexpr int BarrierBytes(ScheduleT s) {
  return s.stages * 2 * 8;
}

//: The window and its barriers, on the boundary the swizzle repeats on.
template <class ScheduleT>
constexpr int SharedBytes(ScheduleT s) {
  const int raw = WindowBytes(s) + BarrierBytes(s);
  return (raw + kWindowAlign - 1) / kWindowAlign * kWindowAlign;
}

//: The store buffer: the whole of C at bf16, or half of it at fp32. One
//: consumer warpgroup owns one half, so both store at once, and the pass counts
//: are one at bf16 and two at fp32. **Where its bytes come from is the one
//: thing a split and a walk state differently.**
inline constexpr int kStoreBytes = 2 * 32768;

//: The region one consumer warpgroup stages before its bulk store.
inline constexpr int kStoreRegionBytes = kStoreBytes / 2;

//: The window, its barriers, and the store buffer of one call.
//:
//: A split call owns one tile a block, and its producer has issued every slice
//: before the epilogue starts, so the store lies **over** the window as the
//: fourth stage always did: the two consumers only have to agree, with one
//: barrier, that both are past their last product. A walk call's producer
//: refills stages during the epilogue, so the store must be its own bytes, and
//: the window gives up a stage to pay for them.
template <class ScheduleT>
constexpr int TotalSharedBytes(ScheduleT s, bool split) {
  return split ? SharedBytes(s) : SharedBytes(s) + kStoreBytes;
}

//: The most blocks one output tile is split over. A split buys blocks and pays
//: a reduction, so a shape that fills the card is never split.
inline constexpr int kMaxSplit = 8;

//: Accumulator slots a thread holds: the instruction's rows and columns over
//: the warpgroup's threads, which is a hundred and twenty-eight floats.
inline constexpr int kAccumulatorSlots = (kAtomM * kAtomN) / kWarpgroupThreads;

//: The register budget of the two roles. A block of three hundred and
//: eighty-four threads sits inside the 65,536 registers of one
//: multiprocessor: 256 by 224 and 128 by 32 is 61,440, and `setmaxnreg` moves
//: the difference from the producer to the consumers.
inline constexpr int kConsumerRegisters = 224;
inline constexpr int kProducerRegisters = 32;

// --- The split over the contraction axis ------------------------------------
//
// A block owns one output tile and the whole contraction axis, so the grid is
// the tile count and nothing else. A tile holds 128 by 256 of C, which fills
// one multiprocessor, so a call with fewer tiles than the card has
// multiprocessors leaves part of the card idle. `linear:wgrad:kv` is 25 tiles
// on a card of 132 blocks and reads 0.136 of the peak, and the ceiling for that
// schedule is 25/132.
//
// The answer is the split: blocks of one tile take a range of the contraction
// axis each, and one reduction pass sums their partial tiles. The count keeps
// the whole grid inside one wave, and it never exceeds what the axis holds.

//: The blocks of one tile a call takes. `tiles` is the tile count, `resident`
//: the blocks the card holds, and `slices` the contraction axis over the staged
//: slice width, so one split holds at least one slice.
//:
//: **The count divides, and it does not round up.** A count that rounds up
//: leaves `tiles * split - resident` blocks with no multiprocessor, and those
//: blocks run after the first wave has drained, so the call pays two waves of a
//: short k range instead of one wave of a long one. `linear:wgrad:kv` is 25
//: tiles on 132 blocks: six splits give 150 blocks and a tail of eighteen,
//: while five give 125 blocks in one wave with a fifth of the contraction axis
//: apiece. `linear:wgrad:q+proj` is 50 tiles: three splits give 150 blocks and
//: a tail of eighteen, and two give 100 blocks in one wave. The partial planes
//: a split writes also fall with the count, so the traffic falls with it.
constexpr int SplitFor(int tiles, int resident, int slices) {
  if (tiles <= 0 || resident <= 0 || slices <= 0) return 1;
  if (tiles >= resident) return 1;
  int split = resident / tiles;
  if (split > kMaxSplit) split = kMaxSplit;
  if (split > slices) split = slices;
  return split < 2 ? 1 : split;
}

static_assert(SplitFor(640, 132, 20) == 1,
              "a shape that fills the card is not split");
static_assert(SplitFor(25, 132, 256) == 5,
              "twenty-five tiles split five ways, which is one wave of "
              "a hundred and twenty-five blocks");
static_assert(25 * SplitFor(25, 132, 256) <= 132,
              "a split keeps its grid inside one wave");
static_assert(SplitFor(50, 132, 256) == 2,
              "fifty tiles split two ways, which is one wave of a hundred");
static_assert(50 * SplitFor(50, 132, 256) <= 132,
              "a split keeps its grid inside one wave");
static_assert(SplitFor(1, 132, 2) == 2,
              "a single tile splits no deeper than its axis");
static_assert(SplitFor(4, 132, 256) == 8, "a split stops at its own ceiling");
static_assert(SplitFor(0, 132, 256) == 1, "no tile is no split");

static_assert(kDefault.tile_m % kAtomM == 0,
              "a block is a whole number of warpgroups");
static_assert(kDefault.tile_n == kAtomN, "the columns are the instruction's");
static_assert(kDefault.k_slice % kAtomK == 0,
              "a k slice is a whole number of atoms");
static_assert(kDefault.k_slice == kSwizzleColumns,
              "a staged row is one swizzle span");
static_assert(kAccumulatorSlots == kAtomM * kAtomN / kWarpgroupThreads,
              "the accumulator is the instruction's tile over a warpgroup");
static_assert(kAccumulatorSlots < kConsumerRegisters,
              "the accumulator leaves the consumer registers for its operands");
static_assert(TotalSharedBytes(kDefault, false) <= kMaxSharedBytes,
              "the walk's window and its store buffer fit the part");
static_assert(TotalSharedBytes(kSplit, true) <= kMaxSharedBytes,
              "the split's window fits the part with the store over it");
static_assert(TotalSharedBytes(kDefault, false) >
                  TotalSharedBytes(kSplit, true),
              "the walk's request is the larger one, and it is the size the "
              "opt-in limit states for the kernel");
static_assert(TotalSharedBytes(kDefault, false) + kWindowAlign <=
                  kMaxSharedBytes,
              "the walk's launch request, alignment included, is inside the "
              "opt-in limit");
static_assert(kStoreRegionBytes ==
                  (kDefault.tile_m / 2) * kDefault.tile_n * kElementBytes,
              "one region is a consumer's whole tile at bf16");
static_assert(kStoreRegionBytes == (kDefault.tile_m / 4) * kDefault.tile_n * 4,
              "one region is half a consumer's tile at fp32");
static_assert(kStoreBytes % kWindowAlign == 0,
              "the store buffer ends on the window's boundary");
static_assert(WindowBytes(kSplit) >= kStoreBytes,
              "the split's store lies over its window");

}  // namespace wgmma_tile
}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_WGMMA_TILE_H_
