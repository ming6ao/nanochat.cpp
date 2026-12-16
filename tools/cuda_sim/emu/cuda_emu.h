#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_CUDA_EMU_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_CUDA_EMU_H_

// Device-code emulation: the CUDA subset the kernel families use, mapped onto
// the host.
//
// The engine compiles the *real* `backends/cuda/kernels/*.cu` sources with the
// host compiler. This header supplies the device-language vocabulary they need
// -- `__global__`, `threadIdx`, `__syncthreads`, `__shared__`, `atomicAdd`, and
// the shuffles -- and a launcher that walks the grid, the block, and the
// threads of the block. The kernel bodies are unchanged: only the launch
// mechanism differs.
//
// Execution model. A CUDA block is a set of threads that cooperate through
// shared memory and `__syncthreads`, so the threads must be *concurrently
// live*, but they never need to run in parallel: every ordering the device
// allows is an ordering of a barrier-synchronized program, and a
// barrier-synchronized program is correctly executed by running its threads to
// the next barrier one at a time. The emulator therefore runs the block as a
// set of cooperative fibers on the launching host thread (`ucontext`), one per
// CUDA thread:
//
//   * The scheduler runs the runnable fibers in thread order until each either
//     finishes or blocks at a barrier.
//   * A barrier is released when every live fiber has arrived. A cooperative
//     pass that releases nothing while fibers remain blocked is a deadlock, and
//     the emulator aborts with a diagnostic rather than spinning. The abort
//     only covers a block whose fibers yield; a kernel that spins on another
//     thread's flag without yielding never returns to the scheduler and hangs
//  (see the divergence note below).
//  * Blocks run one at a time, in `(z, y, x)` order.
//   * `__shared__` maps to a function-static array, which is exactly the
//   block's
//     window because one block is live at a time. The launcher fills it with a
//     poison byte before each block; `kSharedPoisonByte` states why.
//   * `atomicAdd`/`atomicCAS` are host atomics. Running the block
//     cooperatively serialises them, which is one of the orderings the device
//     permits.
//
// Running the block on the launching thread -- rather than one host thread per
// CUDA thread -- is also what lets the engine run inside the test sandbox: the
// `t0-cpu` profile caps the process at 128 tasks, and a 256-thread Pointwise
// block would exceed it. A cooperative block needs exactly one.
//
// Known divergences from a device, stated plainly: the relative order of the
// threads inside a barrier phase is fixed (thread order) instead of
// unspecified; there is no memory-model ordering beyond the barriers; and a
// kernel that spins on a flag written by another thread without a barrier
// would hang, because such a spin never reaches the scheduler that detects a
// deadlock. No family in the tree does that.
//
// `extern __shared__` needs one rewrite and not a mapping: the build rule of an
// emulated source turns `extern __shared__ T name[];` into a pointer to the
// block's dynamic buffer. Texture and surface objects and `__constant__` arrays
// are not covered.
//
// This header is emulator-only: it is reachable from `tools/cuda_sim/emu/**`
// and from the emulated-kernel build, never from a production target.

#include <ucontext.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "tools/cuda_sim/emu/emu_profile.h"

// ---------------------------------------------------------------------------
// Types the kernel sources and `backends/cuda/device.h` name
// ---------------------------------------------------------------------------

// The launch geometry. Same shape and converting constructor as the CUDA type,
// so `dim3(rows)`, `dim3(block)`, and the default-constructed value all work.
struct dim3 {
  unsigned int x = 1;
  unsigned int y = 1;
  unsigned int z = 1;
  constexpr dim3() = default;
  constexpr dim3(unsigned int x_, unsigned int y_ = 1, unsigned int z_ = 1)
      : x(x_), y(y_), z(z_) {}
};

// The one vector type the device sources name, at the alignment the vendor
// header states: a tile is staged and read back sixteen bytes at a time.
struct alignas(16) uint4 {
  unsigned int x, y, z, w;
};

inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z,
                        unsigned int w) {
  return uint4{x, y, z, w};
}

// The runtime types `backends/cuda/device.h` references. Only the declarations
// matter: the emulator never reaches the real runtime.
using cudaError_t = int;
using cudaStream_t = void*;
enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
};
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;

// The two function attributes a tile asks: the opt-in limit a launch above 48
// KiB needs, and the L1/shared split that keeps two such blocks resident. The
// emulation has no budget to raise and no split to choose, so both calls are
// accepted and have no effect, which keeps a device source that sets them
// compilable here. The values are the vendor ABI's.
enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
  cudaFuncAttributePreferredSharedMemoryCarveout = 9,
};
constexpr int cudaSharedmemCarveoutMaxShared = 100;
inline cudaError_t cudaFuncSetAttribute(const void* /*func*/, int /*attribute*/,
                                        int /*value*/) {
  return cudaSuccess;
}

//: The flag argument of `cudaGetDriverEntryPoint`. The emulator has one answer
//: for every flag, so only the name matters.
enum cudaDriverEntryPointQueryResult { cudaEnableDefault = 0 };

//: The one driver entry point a device source looks up by name. The tile
//: encodes its tensor maps through the driver's `cuTensorMapEncodeTiled`, which
//: the emulated driver states in `cuda.h`, so the lookup answers that function
//: instead of resolving a symbol in a loaded library. The definition is beside
//: the encoder it answers with.
cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** pointer,
                                    unsigned long long flags);

inline const char* cudaGetErrorString(cudaError_t status) {
  return status == cudaSuccess ? "no error" : "emulated error";
}

// The attribute codes the fused Muon driver asks about, and the one error a
// refused cooperative launch reports. The values are the vendor ABI's, so the
// emulated build asks the same question a device would and reads the same
// answer back.
enum cudaDeviceAttr {
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrCooperativeLaunch = 95,
};
constexpr cudaError_t cudaErrorCooperativeLaunchTooLarge = 720;

// ---------------------------------------------------------------------------
// The three runtime entry points a fused build asks for
// ---------------------------------------------------------------------------
//
// `backends/cuda/device.cu` reaches all three as soon as the fused Muon path is
// linked, even when the launch it finally makes is the phase driver's: the
// cooperative attribute is a query, and the occupancy query sizes the
// persistent grid. Declared here because this header is the only
// `<cuda_runtime.h>` an emulated translation unit can see; defined in
// `emu_runtime.cc`, so the emulated device code links and the answers are the
// emulator's (0 for the cooperative attribute, 1 for the occupancy query, and
// therefore the phase loop).
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute,
                                   int device);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int* num_blocks, const void* kernel, int block_threads,
    std::size_t dynamic_shared_bytes);
cudaError_t cudaLaunchCooperativeKernel(const void* func, dim3 grid, dim3 block,
                                        void** args, std::size_t shared,
                                        cudaStream_t stream);

// ---------------------------------------------------------------------------
// Execution geometry, read by the kernel bodies
// ---------------------------------------------------------------------------
//
// The scheduler writes these before resuming a fiber and the fiber reads them
// while it runs, so one set of variables serves every logical thread. The
// kernel sources spell them exactly as they do on a device.

namespace nanochat {
namespace emu {

extern thread_local dim3 t_thread_idx;
extern thread_local dim3 t_block_idx;
extern thread_local dim3 t_block_dim;
extern thread_local dim3 t_grid_dim;

}  // namespace emu
}  // namespace nanochat

// `__byte_perm`: four result bytes, each selected by one nibble of the selector
// from the eight bytes of `x` and `y`, low byte first. A nibble of eight or
// more asks the device to replicate a sign bit, which no source in this tree
// does, so the emulator refuses it instead of inventing the answer.
inline unsigned int __byte_perm(unsigned int x, unsigned int y,
                                unsigned int selector) {
  const unsigned int bytes[8] = {
      x & 0xffu, (x >> 8) & 0xffu, (x >> 16) & 0xffu, (x >> 24) & 0xffu,
      y & 0xffu, (y >> 8) & 0xffu, (y >> 16) & 0xffu, (y >> 24) & 0xffu};
  unsigned int result = 0;
  for (int i = 0; i < 4; ++i) {
    const unsigned int nibble = (selector >> (4 * i)) & 0xfu;
    if (nibble >= 8) {
      std::fprintf(stderr,
                   "emu: __byte_perm nibble %u asks for the sign-replicating "
                   "form, which is not mapped\n",
                   nibble);
      std::abort();
    }
    result |= bytes[nibble] << (8 * i);
  }
  return result;
}

#define threadIdx (::nanochat::emu::t_thread_idx)
#define blockIdx (::nanochat::emu::t_block_idx)
#define blockDim (::nanochat::emu::t_block_dim)
#define gridDim (::nanochat::emu::t_grid_dim)

// The device math builtins that the C library also has (`expf`, `tanhf`,
// `fmaxf`, ...) come from `<cmath>`. `rsqrtf` has no C counterpart, so it is
// defined here with the same meaning.
inline float rsqrtf(float value) { return 1.0f / std::sqrt(value); }

// ---------------------------------------------------------------------------
// Function qualifiers
// ---------------------------------------------------------------------------

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__
#define __managed__
#define __launch_bounds__(...)

// `__shared__` maps to a function-static array; see the execution model above.
// `extern __shared__` is a separate form: the executed-source rewrite of
// `tools/cuda_sim/emu/BUILD.bazel` turns its declaration into a pointer at the
// block's dynamic buffer.
//
// The C++ rules zero a function-static object once, and a device gives a block
// uninitialized shared memory instead. A kernel that reads a location it never
// wrote would therefore pass here and be undefined on a device. Every mapped
// object sits in one named section so the launcher can fill it before each
// block (`PoisonSharedStatics`, below), and the fill is a huge finite float, so
// a stale read fails a comparison instead of agreeing with zero.
// The section is what the launcher fills before each block; see
// `kSharedPoisonByte`. The attribute is legal on a namespace-scope or
// block-scope static only, so a device source that stated `__shared__` on a
// class member would stop compiling here.
#define __shared__ static __attribute__((section("nanochat_emu_shared")))

// The qualifiers a Hopper kernel states on a parameter and on a shared array.
// The emulation passes a kernel parameter by value and has no constant bank for
// a `__grid_constant__` object, so the qualifier is empty here. `__align__`
// follows a storage class in the device form (`__shared__ __align__(1024)`),
// where C++ attributes cannot go, and the alignment it asks for is a device
// property of the shared window and not a value a host array needs, so it is
// empty too.
#define __grid_constant__
#define __align__(n)
#define __restrict__

// Bit reinterpretation, used by the fp8 cast and by the tiled copy's read-back.
// These four are device intrinsics on a real device.
inline float __int_as_float(int bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline int __float_as_int(float value) {
  int bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline unsigned int __float_as_uint(float value) {
  unsigned int bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float __uint_as_float(unsigned int bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// ---------------------------------------------------------------------------
// The block runtime
// ---------------------------------------------------------------------------

namespace nanochat {
namespace emu {

// The largest block the emulator runs, matching the device's block limit.
constexpr int kMaxBlockThreads = 1024;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = kMaxBlockThreads / kWarpSize;

// The device's own thread numbering. `x` is the innermost axis, so a warp is 32
// consecutive threads of `x + blockDim.x * (y + blockDim.y * z)`. Every
// warp-wide form reads the numbering through these three functions, so a block
// with more than one row of threads takes the lanes a device takes. Reading
// `threadIdx.x` alone, as an earlier cut did, takes the wrong warp in such a
// block.
inline int LinearThreadIdOf(const dim3& thread, const dim3& block) {
  const unsigned int bx = block.x > 0 ? block.x : 1;
  const unsigned int by = block.y > 0 ? block.y : 1;
  return static_cast<int>(thread.x + bx * (thread.y + by * thread.z));
}

inline int LinearThreadId() {
  return LinearThreadIdOf(t_thread_idx, t_block_dim);
}

inline int WarpIndexOf(const dim3& thread, const dim3& block) {
  return LinearThreadIdOf(thread, block) / kWarpSize;
}

inline int LaneIndexOf(const dim3& thread, const dim3& block) {
  return LinearThreadIdOf(thread, block) % kWarpSize;
}

// The fill of the mapped `__shared__` section. Two properties are load bearing.
//
// It is loud: `0x6f6f6f6f` is a finite float near 7.4e28, so a stale read fails
// a comparison instead of agreeing with zero, and no value overflows to an
// infinity a kernel might mask. A `bool` holding this byte is *not* a legal
// `bool`, so a kernel that reads one before writing it is undefined here
// exactly as it is on a device; the fill makes the defect visible instead of
// hiding it behind zero.
//
// It is inert as a control object: an `mbarrier` keeps its phase in bit 44, and
// bit 44 is bit 4 of the byte in position 5, which `0x6f` leaves clear. An
// unarmed barrier therefore reads as *incomplete*, so a consumer blocks until a
// producer arms it. `0x7f` sets that bit, and a poisoned barrier then reads as
// complete: every wait passes at once and the block runs on a stage that never
// landed. A change to this byte must keep bit 44 clear.
constexpr unsigned char kSharedPoisonByte = 0x6f;

//: Fills every mapped `__shared__` object with `kSharedPoisonByte`.
//: `emu_runtime.cc` holds the definition, where the section bounds are.
void PoisonSharedStatics();

//: How many bytes the last poison pass filled, or zero when the linked image
//: maps no `__shared__` object.
//:
//: It is the coverage of the guarantee, and it is not decoration. The fill
//: walks one named section, and a compiler is free to give a function-local
//: static of vague linkage a section of its own -- GCC 12 does exactly that for
//: a template's static -- which takes the object out of the fill without
//: failing anything. `//tools/cuda_sim/emu:mma_emu_test` asserts that the
//: reduction scratch is inside the filled range, so the loss is a failure and
//: not a silence.
std::size_t PoisonedSharedBytes();

//: Whether the last poison pass covered `[bytes, bytes + size)`.
bool PoisonCovers(const void* bytes, std::size_t size);

//: The magic a fiber's stack carries at its low end. A fiber that overflows its
//: stack writes there, and the check in `FiberEntry` names the thread instead
//: of corrupting a neighbour in silence.
constexpr unsigned char kStackGuardByte = 0xa5;
constexpr std::size_t kStackGuardBytes = 64;

//: The order the scheduler runs the threads of a block in. Ascending is the
//: device's own thread-id order. Descending is the second pass a comparison
//: runs: a missing barrier then produces a different value instead of a
//: coincidence, because the reader runs before the writer it should have waited
//: for.
bool ReverseSchedule();
void SetReverseSchedule(bool reverse);
// The bytes one lane owns in the shuffle window. It covers every type the
// families shuffle (float and double).
constexpr int kShuffleLaneBytes = 8;
// One fiber per CUDA thread. The kernel bodies use small stacks (the
// reductions keep their arrays in `__shared__`), so this is generous without
// being wasteful: a full block of a thousand and twenty-four threads needs
// sixty-four mebibytes, and the `t0-cpu` profile allows two gibibytes.
constexpr std::size_t kFiberStackBytes = 64 * 1024;

// What a blocked fiber is waiting on.
enum class WaitKind {
  kNone = 0,
  kBlock,
  kWarp,
  // A `mbarrier` phase, a named barrier, or a transaction barrier: the fiber is
  // released when the object it names says so, and not when a count of
  // arrivals is reached over the whole block.
  kMbarrier,
  kNamedBarrier,
};

//: The named barriers one block may hold. The device allows sixteen.
constexpr int kNamedBarrierCount = 16;

struct Fiber {
  ucontext_t context;                  // resume point while blocked
  char* stack;                         // cut from the launch's pool
  const std::function<void()>* entry;  // the kernel call, one per launch
  dim3 index;                          // this logical thread's id
  WaitKind waiting = WaitKind::kNone;
  int warp = 0;
  // The object and the phase a `kMbarrier` fiber waits on, and the id a
  // `kNamedBarrier` fiber arrives at.
  const void* barrier = nullptr;
  int phase = 0;
  int named = 0;
  bool runnable = false;
  bool finished = false;
};

// Everything one running block needs.
struct BlockRuntime {
  std::vector<Fiber>* fibers = nullptr;  // the launch's pool, one per thread
  ucontext_t scheduler;
  char* shuffle = nullptr;
  // The block's dynamic shared memory, for an `extern __shared__` declaration.
  // The executed-source rewrite turns the declaration into a pointer to this
  // buffer.
  char* dynamic_shared = nullptr;
  // The launch geometry, so a warp index reads the device's own numbering.
  dim3 block_dim;
  bool reverse = false;  // the second pass of a two-order comparison
  int current = -1;      // the fiber that is running, or -1
  int cursor = 0;        // the scheduler's place in the thread list
  int finished = 0;
  int block_waiting = 0;
  int warp_waiting[kMaxWarps] = {};
  // The arrivals at each named barrier, and the count the arrived fibers named.
  // A named barrier releases when its count is reached, so the two arrays keep
  // the state a `bar.sync id, count` needs and a block barrier does not.
  int named_arrivals[kNamedBarrierCount] = {};
  int named_count[kNamedBarrierCount] = {};
};

extern thread_local BlockRuntime* g_block;

// The base of the running block's dynamic shared memory. An emulated kernel
// that used `extern __shared__ T name[];` calls this instead, through the
// rewrite in the BUILD file.
inline void* DynamicShared() {
  return g_block != nullptr ? g_block->dynamic_shared : nullptr;
}

// Resumes `g_block->scheduler`; the scheduler resumes this fiber later.
void YieldToScheduler();

// `__syncthreads()`: blocks the calling fiber until every live fiber of the
// block has arrived at a block barrier.
inline void Syncthreads() {
  if (g_block == nullptr) return;
  Fiber* fiber =
      &(*g_block->fibers)[static_cast<std::size_t>(g_block->current)];
  fiber->waiting = WaitKind::kBlock;
  ++g_block->block_waiting;
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
}

// `__syncwarp()`: blocks the calling fiber until every live fiber of its warp
// has arrived at a warp barrier. The release loop of `ReleaseBarriers` already
// counts arrivals per warp, because a shuffle needs the same count, so a warp
// barrier is one arrival and one yield and no new state.
inline void Syncwarp() {
  if (g_block == nullptr) return;
  Fiber* fiber =
      &(*g_block->fibers)[static_cast<std::size_t>(g_block->current)];
  fiber->waiting = WaitKind::kWarp;
  fiber->warp = WarpIndexOf(fiber->index, g_block->block_dim);
  ++g_block->warp_waiting[fiber->warp];
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
}

// The lane's slot base in the running block's shuffle window.
template <typename T>
inline T* WarpSlots() {
  const int warp = WarpIndexOf(t_thread_idx, t_block_dim);
  char* base = g_block->shuffle +
               static_cast<std::size_t>(warp) * kWarpSize * kShuffleLaneBytes;
  return reinterpret_cast<T*>(base);
}

// ---------------------------------------------------------------------------
// The `mbarrier` object
// ---------------------------------------------------------------------------
//
// A device `mbarrier` is eight bytes of shared memory, and this mapping keeps
// the same eight bytes: an arrival count, the count the arm stated, the pending
// transaction bytes a tiled copy will land, and the phase bit. The packing is
// the emulator's own, because the object never crosses to a device; what a
// kernel observes is the device's behaviour, which is
//
//   * `init` arms the object with a count and phase zero;
//   * `arrive` removes one arrival;
//   * `arrive.expect_tx` adds its bytes to the pending count;
//   * a copy that completes removes those bytes;
//   * a phase completes when the arrivals reach zero and no bytes are pending,
//     which flips the phase bit and restores the arm count;
//   * `try_wait.parity` succeeds when the object's phase differs from the one
//     the waiter names, which is the wait the probe and the tile both use.
//
// One divergence follows the engine's rule for every asynchronous form: a copy
// completes at the point it is issued, so `expect_tx` followed by a copy leaves
// the object complete and the wait passes at once. A tile that forgets to wait
// is therefore still right here, exactly like `__pipeline_wait_prior`.

constexpr int kMbarrierArrivalsBits = 12;
constexpr int kMbarrierExpectedShift = 12;
constexpr int kMbarrierBytesShift = 24;
constexpr int kMbarrierBytesBits = 20;
constexpr int kMbarrierPhaseShift = 44;

inline std::uint64_t& MbarrierBits(const void* barrier) {
  return *static_cast<std::uint64_t*>(const_cast<void*>(barrier));
}

inline void MbarrierInit(const void* barrier, int arrivals) {
  if (arrivals <= 0 || arrivals >= (1 << kMbarrierArrivalsBits)) {
    std::fprintf(stderr, "emu: mbarrier arm of %d arrivals refused\n",
                 arrivals);
    std::abort();
  }
  const std::uint64_t expected = static_cast<std::uint64_t>(arrivals);
  MbarrierBits(barrier) = expected | (expected << kMbarrierExpectedShift);
}

inline int MbarrierPhase(const void* barrier) {
  return static_cast<int>((MbarrierBits(barrier) >> kMbarrierPhaseShift) & 1u);
}

// Flips the phase and restores the arm count when the barrier is complete: no
// arrival is outstanding and no bytes are pending. One function, so every
// arrival and every completed copy states the same rule.
inline void MbarrierSettle(const void* barrier) {
  std::uint64_t bits = MbarrierBits(barrier);
  const std::uint64_t arrivals = bits & ((1u << kMbarrierArrivalsBits) - 1u);
  const std::uint64_t pending =
      (bits >> kMbarrierBytesShift) & ((1ull << kMbarrierBytesBits) - 1ull);
  if (arrivals != 0 || pending != 0) return;
  const std::uint64_t expected =
      (bits >> kMbarrierExpectedShift) & ((1u << kMbarrierArrivalsBits) - 1u);
  bits &= ~((1ull << kMbarrierArrivalsBits) - 1ull);
  bits |= expected;
  bits ^= (1ull << kMbarrierPhaseShift);
  MbarrierBits(barrier) = bits;
}

//: The pending transaction bytes a phase may carry. The field is twenty bits,
//: and an object that would overflow it is refused: the count would otherwise
//: carry into the phase bit and silence a wait that should have run.
constexpr std::uint64_t kMbarrierMaxPendingBytes =
    (1ull << kMbarrierBytesBits) - 1ull;

inline std::uint64_t MbarrierPendingBytes(const void* barrier) {
  return (MbarrierBits(barrier) >> kMbarrierBytesShift) &
         kMbarrierMaxPendingBytes;
}

inline void MbarrierExpectBytes(const void* barrier, int bytes) {
  if (bytes <= 0) return;
  const std::uint64_t pending = MbarrierPendingBytes(barrier);
  if (pending + static_cast<std::uint64_t>(bytes) > kMbarrierMaxPendingBytes) {
    std::fprintf(stderr,
                 "emu: mbarrier expect_tx of %d bytes overflows %llu pending\n",
                 bytes, static_cast<unsigned long long>(pending));
    std::abort();
  }
  MbarrierBits(barrier) += static_cast<std::uint64_t>(bytes)
                           << kMbarrierBytesShift;
}

// A copy that landed `bytes` removes them from the pending count. A copy larger
// than the pending count is a kernel defect, and it would borrow from the
// arrival field, so it stops the run and names both counts.
inline void MbarrierCopiedBytes(const void* barrier, int bytes) {
  if (bytes <= 0) return;
  const std::uint64_t pending = MbarrierPendingBytes(barrier);
  if (static_cast<std::uint64_t>(bytes) > pending) {
    std::fprintf(stderr,
                 "emu: mbarrier copy of %d bytes completed with %llu pending\n",
                 bytes, static_cast<unsigned long long>(pending));
    std::abort();
  }
  const std::uint64_t removed = static_cast<std::uint64_t>(bytes)
                                << kMbarrierBytesShift;
  MbarrierBits(barrier) -= removed;
  MbarrierSettle(barrier);
}

inline void MbarrierArriveAt(const void* barrier) {
  std::uint64_t bits = MbarrierBits(barrier);
  const std::uint64_t arrivals = bits & ((1u << kMbarrierArrivalsBits) - 1u);
  if (arrivals == 0) {
    std::fprintf(stderr, "emu: mbarrier arrived past its arm count\n");
    std::abort();
  }
  MbarrierBits(barrier) = bits - 1;
  MbarrierSettle(barrier);
}

// `mbarrier.try_wait.parity`: true when the phase the waiter names is complete.
inline bool MbarrierTryWaitParity(const void* barrier, int phase) {
  return MbarrierPhase(barrier) != (phase & 1);
}

// The wait itself: the fiber blocks, and the scheduler re-tests the object on
// every pass. A spin would never reach the scheduler that detects a deadlock,
// which the execution model above names as a divergence; this is not a spin.
inline void MbarrierWaitParity(const void* barrier, int phase) {
  if (g_block == nullptr) return;
  if (MbarrierTryWaitParity(barrier, phase)) return;
  Fiber* fiber =
      &(*g_block->fibers)[static_cast<std::size_t>(g_block->current)];
  fiber->waiting = WaitKind::kMbarrier;
  fiber->barrier = barrier;
  fiber->phase = phase;
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
  fiber->barrier = nullptr;
}

// `bar.sync id, count`: a barrier over `count` threads of the block. A warp
// specialization uses one a role, so a name is released by its own count and
// not by the block's.
inline void NamedBarrierSync(int id, int count) {
  if (g_block == nullptr) return;
  if (id < 0 || id >= kNamedBarrierCount) {
    std::fprintf(stderr, "emu: named barrier %d does not exist\n", id);
    std::abort();
  }
  Fiber* fiber =
      &(*g_block->fibers)[static_cast<std::size_t>(g_block->current)];
  g_block->named_count[id] = count;
  fiber->waiting = WaitKind::kNamedBarrier;
  fiber->named = id;
  ++g_block->named_arrivals[id];
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
  fiber->named = 0;
}

// ---------------------------------------------------------------------------
// The shared-memory address space
// ---------------------------------------------------------------------------
//
// A descriptor names its operand by a shared address in sixteen-byte units, so
// the emulator needs a shared address space: a byte address that maps to host
// memory. Every region a kernel stages an operand into is registered here, and
// the registry assigns it a base token and a length. Two consequences follow.
//
//   * A descriptor built from a registered region resolves, and one built from
//     a bare generic pointer resolves to a one-byte region, so the operand read
//     that follows it is out of range and fails loudly instead of reading
//     another object.
//   * Every read a mapped instruction makes is bounds-checked against the
//     region its descriptor named. The three defects the WGMMA probe found were
//     all addressing, and the first of them walked four times past the end of
//     its operand; this check fails that read on the CPU, before a GPU run.
//
// **The block's window is derived, not registered.** A block's shared address
// space *is* its window. A kernel that writes a tile by hand names it to no
// device call, so nothing registers it. Its first byte is one constant token,
// and a pointer inside the window converts to its offset from that byte.
// Registration stays for the operands a call does name. A region inside the
// window takes the window's address and the bound the declaration states. A
// declared operand may leave one declared region for another, and it may not
// leave every one of them: that read stops.

struct SharedRegion {
  std::uint32_t token = 0;     // the region's first byte in the shared space
  const void* base = nullptr;  // its first byte in host memory
  std::size_t bytes = 0;
  // A region the address conversion registered for a host buffer no
  // declaration names. It holds one byte, and a declaration that covers it
  // absorbs it.
  bool placeholder = false;
};

//: The registered regions of the running block. One block runs at a time, so
//: one list serves it, and the launcher clears it between blocks.
inline std::vector<SharedRegion>& SharedRegions() {
  static thread_local std::vector<SharedRegion>* regions =
      new std::vector<SharedRegion>();
  return *regions;
}

//: The next free byte of the shared space. It starts at one kilobyte, so no
//: region begins at zero and a zero descriptor is visibly wrong.
inline std::uint32_t& SharedTop() {
  static thread_local std::uint32_t* top = new std::uint32_t(1024);
  return *top;
}

//: The first byte of the running block's window in the shared address space.
//:
//: Three properties fix this number. It is a kilobyte, so the low ten bits of a
//: window token are the low ten bits of the offset. Those are the bits
//: `Swizzle128` permutes. It is not zero, so a descriptor that a kernel never
//: stated stays visibly wrong. And it leaves the whole space under the
//: descriptor's address field, which is fourteen bits of sixteen-byte units.
//: The attention tile's value ring sits ninety-six kilobytes into its window,
//: and its product steps sixteen kilobytes further. The window therefore takes
//: the head of the space.
constexpr std::uint32_t kWindowTokenBase = 1024;

//: The alignment a window's first byte takes, in bytes. It is the frame the
//: 128-byte swizzle permutes inside, and the alignment a device gives the
//: shared window a tile stages into.
constexpr std::size_t kWindowAlignBytes = 1024;

//: The host bounds of the running block's window. They are empty for a launch
//: that stated no dynamic shared memory and for every call outside a block.
struct SharedWindow {
  const char* base = nullptr;
  std::size_t bytes = 0;
};

inline SharedWindow& Window() {
  static thread_local SharedWindow* window = new SharedWindow();
  return *window;
}

//: The element reads the window answered: the reads a descriptor made against
//: the block's own window because no declaration bounded the operand. A family
//: that declares its panels reports none. A family that stores a tile by hand
//: reports one for every element it reads back.
inline std::int64_t& WindowReads() {
  static thread_local std::int64_t* reads = new std::int64_t(0);
  return *reads;
}

//: The window as a region, for `SharedRegionOf`. One block runs at a time, so
//: one object serves it, and it is refilled by the call that answers with it.
inline SharedRegion& WindowRegion() {
  static thread_local SharedRegion* region = new SharedRegion();
  return *region;
}

inline bool InWindow(const void* pointer) {
  const SharedWindow& window = Window();
  if (window.base == nullptr) return false;
  const char* address = static_cast<const char*>(pointer);
  return address >= window.base && address < window.base + window.bytes;
}

inline bool WindowContainsToken(std::uint32_t token) {
  const SharedWindow& window = Window();
  return window.base != nullptr && token >= kWindowTokenBase &&
         token - kWindowTokenBase < window.bytes;
}

inline std::uint32_t WindowToken(const void* pointer) {
  return kWindowTokenBase +
         static_cast<std::uint32_t>(static_cast<const char*>(pointer) -
                                    Window().base);
}

//: States the block's window, which the launcher does after
//: `ResetSharedRegions()` because a window belongs to one block. The
//: placeholder allocator then starts above the window. A token it hands out
//: never falls inside the window, so a window address resolves to the window
//: and not to a buffer a test staged itself.
inline void SetSharedWindow(const char* base, std::size_t bytes) {
  Window().base = bytes > 0 ? base : nullptr;
  Window().bytes = bytes > 0 ? bytes : 0;
  WindowRegion() = SharedRegion();
  if (Window().base == nullptr) return;
  SharedTop() = kWindowTokenBase + static_cast<std::uint32_t>(bytes);
}

inline void ResetSharedRegions() {
  SharedRegions().clear();
  SharedTop() = kWindowTokenBase;
  Window().base = nullptr;
  Window().bytes = 0;
  WindowRegion() = SharedRegion();
}

// Registers one region and answers its token. A region already registered is
// answered again with the same token, so a loop may declare its window once a
// step. The token is aligned to one kilobyte, because that is the frame the
// 128-byte swizzle permutes inside: the device states the same requirement on a
// staged panel with `__align__(1024)`.
//
// A region inside the block's window takes the window's own address, so the
// descriptor that names it fits the fourteen-bit address field. It keeps its
// own bound, which is the point. An operand inside the window is checked
// against the panel the call staged, and not against the whole window.
//
// A self-registered placeholder grows into the window a later declaration
// states and keeps its token. `__cvta_generic_to_shared` sees a bare pointer,
// so it can state one byte; a descriptor built before the declaration names
// that byte. A device's descriptor is pure address arithmetic and does not care
// when the declaration arrives, so the placeholder becomes the window. That is
// only sound while the placeholder is the topmost region: growing anything else
// could cover a region declared after it.
inline std::uint32_t RegisterSharedRegion(const void* base, std::size_t bytes) {
  // A declaration of no bytes still occupies one, or the next region would take
  // its token and either could later grow into the other.
  if (bytes == 0) bytes = 1;
  if (InWindow(base)) {
    const std::uint32_t token = WindowToken(base);
    for (SharedRegion& region : SharedRegions()) {
      if (region.token != token) continue;
      if (region.bytes < bytes) region.bytes = bytes;
      return token;
    }
    SharedRegion region;
    region.token = token;
    region.base = base;
    region.bytes = bytes;
    SharedRegions().push_back(region);
    return token;
  }
  for (SharedRegion& region : SharedRegions()) {
    if (region.base != base) continue;
    if (region.bytes >= bytes) return region.token;
    const bool topmost =
        region.token + static_cast<std::uint32_t>(region.bytes) == SharedTop();
    if (!topmost) return region.token;
    // Grow the topmost region.
    region.bytes = bytes;
    SharedTop() = region.token + static_cast<std::uint32_t>(bytes);
    return region.token;
  }
  const char* declared = static_cast<const char*>(base);
  for (SharedRegion& region : SharedRegions()) {
    if (!region.placeholder) continue;
    if (region.token + 1 != SharedTop()) continue;
    const char* placeholder = static_cast<const char*>(region.base);
    if (placeholder < declared || placeholder >= declared + bytes) continue;
    // Absorb the covered placeholder, keeping its token, and drop any other
    // placeholder the window now covers: its address must resolve to this
    // region and not to the byte it registered.
    region.base = base;
    region.bytes = bytes;
    region.placeholder = false;
    SharedTop() = region.token + static_cast<std::uint32_t>(bytes);
    std::vector<SharedRegion>& regions = SharedRegions();
    for (std::size_t i = regions.size(); i-- > 0;) {
      const char* other = static_cast<const char*>(regions[i].base);
      if (!regions[i].placeholder) continue;
      if (other >= declared && other < declared + bytes) {
        regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(i));
      }
    }
    return region.token;
  }
  SharedRegion region;
  region.token = (SharedTop() + 1023u) & ~1023u;
  region.base = base;
  region.bytes = bytes;
  SharedTop() = region.token + static_cast<std::uint32_t>(bytes);
  SharedRegions().push_back(region);
  return region.token;
}

// The region a declaration or a copy registered, or null. A token in the last
// byte of a region belongs to that region. This is the lookup an operand read
// states its bound with, and it never answers for the window. A tile the kernel
// stored by hand has no declaration. A declared operand that leaves every
// declared region is an overrun, and not a window read.
inline const SharedRegion* DeclaredRegionOf(std::uint32_t token) {
  for (const SharedRegion& region : SharedRegions()) {
    if (token >= region.token && token < region.token + region.bytes) {
      return &region;
    }
  }
  return nullptr;
}

// The window's bounds for a token inside it, or null, and one more read the
// window answered.
inline const SharedRegion* WindowRegionOf(std::uint32_t token) {
  if (!WindowContainsToken(token)) return nullptr;
  ++WindowReads();
  SharedRegion& window = WindowRegion();
  window.token = kWindowTokenBase;
  window.base = Window().base;
  window.bytes = Window().bytes;
  return &window;
}

// The region a shared address falls in, or null: a declaration answers before
// the window, and a token no declaration covers is the window's. `declared`
// states which of the two answered, and only the window's answer counts as a
// read the window served.
inline const SharedRegion* SharedRegionOf(std::uint32_t token,
                                          bool* declared = nullptr) {
  const SharedRegion* region = DeclaredRegionOf(token);
  if (region != nullptr) {
    if (declared != nullptr) *declared = true;
    return region;
  }
  if (declared != nullptr) *declared = false;
  return WindowRegionOf(token);
}

}  // namespace emu
}  // namespace nanochat

// `__cvta_generic_to_shared` is the device intrinsic that turns a generic
// pointer into a shared address, and the probe and every descriptor call it. It
// resolves in three steps, and the first that contains the pointer answers: a
// region a declaration or a copy registered, then the block's window, then a
// one-byte placeholder. A region it has not seen is registered as one byte,
// which makes the descriptor that follows it out of range rather than silently
// valid.
inline std::uint32_t __cvta_generic_to_shared(const void* pointer) {
  namespace emu = ::nanochat::emu;
  for (const emu::SharedRegion& region : emu::SharedRegions()) {
    const char* base = static_cast<const char*>(region.base);
    const char* address = static_cast<const char*>(pointer);
    if (address >= base &&
        address < base + static_cast<std::ptrdiff_t>(region.bytes)) {
      return region.token + static_cast<std::uint32_t>(address - base);
    }
  }
  if (emu::InWindow(pointer)) return emu::WindowToken(pointer);
  const std::uint32_t token = emu::RegisterSharedRegion(pointer, 1);
  for (emu::SharedRegion& region : emu::SharedRegions()) {
    if (region.token == token) region.placeholder = true;
  }
  return token;
}

#define __syncthreads() (::nanochat::emu::Syncthreads())
#define __syncwarp() (::nanochat::emu::Syncwarp())

// The fence forms. The engine defers nothing, so a commit, a staged copy, and a
// barrier wait have no later finish, and a fence between them orders nothing
// that could be reordered. A fence is therefore accepted and empty.
inline void __threadfence() {}
inline void __threadfence_block() {}
inline void __threadfence_system() {}

namespace nanochat {
namespace emu {

// Device atomics are host atomics. A cooperative block serialises them anyway;
// the lock keeps the operation correct if a host ever launches from several
// threads at once.
inline std::mutex& AtomicMutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}

inline float AtomicAdd(float* address, float value) {
  std::lock_guard<std::mutex> lock(AtomicMutex());
  const float previous = *address;
  *address = previous + value;
  return previous;
}

inline unsigned int AtomicCas(unsigned int* address, unsigned int compare,
                              unsigned int value) {
  unsigned int expected = compare;
  __atomic_compare_exchange_n(address, &expected, value, false,
                              __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return expected;
}

}  // namespace emu
}  // namespace nanochat

inline float atomicAdd(float* address, float value) {
  return ::nanochat::emu::AtomicAdd(address, value);
}

// The `double` form, which the reduction families use to accumulate one block
// partial into a module global. The device serves it with a compare-and-swap
// loop, so every addition is exact; the host serialises the same additions, in
// one of the orders the device permits.
inline double atomicAdd(double* address, double value) {
  std::lock_guard<std::mutex> lock(::nanochat::emu::AtomicMutex());
  const double previous = *address;
  *address = previous + value;
  return previous;
}

inline unsigned int atomicAdd(unsigned int* address, unsigned int value) {
  std::lock_guard<std::mutex> lock(::nanochat::emu::AtomicMutex());
  const unsigned int previous = *address;
  *address = previous + value;
  return previous;
}

inline unsigned int atomicCAS(unsigned int* address, unsigned int compare,
                              unsigned int value) {
  return ::nanochat::emu::AtomicCas(address, compare, value);
}

// ---------------------------------------------------------------------------
// Warp shuffles
// ---------------------------------------------------------------------------

namespace nanochat {
namespace emu {

// Reads the lane `lane_of` names. The write, the warp barrier, and the read
// make up one warp-wide exchange; a full mask behaves exactly as on a device.
// A second barrier follows the read: without it a released lane could overwrite
// its slot for the *next* exchange before a slower peer has read this one.
// `WarpMax`/`WarpSum` in attention.cu run five sequential `__shfl_xor_sync`
// calls and hit exactly that read-ahead hazard.
template <typename T, typename LaneFn>
inline T Shfl(unsigned int /*mask*/, T value, LaneFn lane_of) {
  Fiber* fiber =
      &(*g_block->fibers)[static_cast<std::size_t>(g_block->current)];
  T* slots = WarpSlots<T>();
  const int self = LaneIndexOf(t_thread_idx, t_block_dim);
  slots[self] = value;
  const int warp = WarpIndexOf(t_thread_idx, t_block_dim);
  fiber->waiting = WaitKind::kWarp;
  fiber->warp = warp;
  ++g_block->warp_waiting[warp];
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
  T result = value;
  const int from = lane_of(self);
  if (from >= 0 && from < kWarpSize)
    result = slots[static_cast<std::size_t>(from)];
  // The read-ahead barrier: every lane has now consumed this exchange, so the
  // next exchange may safely write the slots again.
  fiber->waiting = WaitKind::kWarp;
  fiber->warp = warp;
  ++g_block->warp_waiting[warp];
  YieldToScheduler();
  fiber->waiting = WaitKind::kNone;
  return result;
}

}  // namespace emu
}  // namespace nanochat

// XOR, down, and broadcast shuffles. The lane each device form names.
#define NANOCHAT_EMU_SHUFFLE_OVERLOADS(NAME, LANE_OF)                    \
  inline float NAME(unsigned int mask, float value, int lane) {          \
    return ::nanochat::emu::Shfl<float>(mask, value, [lane](int self) {  \
      (void)self;                                                        \
      return LANE_OF;                                                    \
    });                                                                  \
  }                                                                      \
  inline double NAME(unsigned int mask, double value, int lane) {        \
    return ::nanochat::emu::Shfl<double>(mask, value, [lane](int self) { \
      (void)self;                                                        \
      return LANE_OF;                                                    \
    });                                                                  \
  }                                                                      \
  inline int NAME(unsigned int mask, int value, int lane) {              \
    return ::nanochat::emu::Shfl<int>(mask, value, [lane](int self) {    \
      (void)self;                                                        \
      return LANE_OF;                                                    \
    });                                                                  \
  }

NANOCHAT_EMU_SHUFFLE_OVERLOADS(__shfl_xor_sync, self ^ lane)
NANOCHAT_EMU_SHUFFLE_OVERLOADS(__shfl_down_sync, self + lane)
NANOCHAT_EMU_SHUFFLE_OVERLOADS(__shfl_sync, lane)

#undef NANOCHAT_EMU_SHUFFLE_OVERLOADS

// ---------------------------------------------------------------------------
// The round-to-nearest float intrinsics
// ---------------------------------------------------------------------------
//
// `__fmul_rn`, `__fadd_rn` and `__fsub_rn` are `device_functions.h` forms that
// forbid the compiler from contracting a multiply and an add into one FMA. The
// kernel sources pin the arithmetic a composition defines with them, because
// nvcc contracts `x1 * c + x2 * s` by default and leaves one product unrounded
// (`backends/cuda/kernels/pointwise.cu`, `qk_prep.cu`).
//
// On the host each is the plain operation: gcc and clang round both the product
// and the sum to nearest at the default settings, and an explicitly separate
// multiply is exactly what the intrinsic asks the device for. Nothing here
// relaxes rounding, so the emulated kernel computes the arithmetic the spec
// states.
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }

// ---------------------------------------------------------------------------
// The launcher
// ---------------------------------------------------------------------------
//
// The device `.cu` files launch through `cuda_backend::Launch` in
// `backends/cuda/device.h`, whose `<<<...>>>` form only nvcc parses. The
// emulator's prelude (`emu_prelude.h`) installs the template below before that
// header is seen, so a kernel launch in an emulated translation unit becomes a
// host call. Nothing in the kernel body changes.

namespace nanochat {
namespace emu {

// One launch record, so a run can report what it dispatched. Counters only: the
// emulation engine checks values, the interposer checks the API.
struct LaunchStats {
  std::int64_t launches = 0;
  std::int64_t threads = 0;
  std::size_t max_block_threads = 0;
  std::size_t max_dynamic_shared_bytes = 0;

  // The queries a fused build asks before it launches, and the one launch it
  // may make instead of the phase loop. They are recorded beside the launch
  // counters for the same reason a launch is: the engine reports what it was
  // told, not only what it dispatched. `cooperative_launches` counts the
  // cooperative launch records, which are already included in `launches`.
  std::int64_t device_attribute_queries = 0;
  std::int64_t occupancy_queries = 0;
  std::int64_t cooperative_launches = 0;
  // The answers the driver was given, so a run can state them: 0 for
  // `cudaDevAttrCooperativeLaunch`, 1 block per multiprocessor, 1
  // multiprocessor.
  int cooperative_launch_attribute = 0;
  int active_blocks_per_multiprocessor = 0;
  int multiprocessors = 0;
};

LaunchStats& Stats();

// Records one launch's shape in `Stats()` and returns the threads per block it
// asked for. The launcher and the cooperative launch stub share it, so a
// cooperative launch is a launch record in this engine and not a silent no-op.
std::size_t RecordLaunchStats(const dim3& grid, const dim3& block,
                              std::size_t shared_bytes);

namespace detail {

// The entry point `makecontext` calls. It reads the fiber to start from the
// runtime's `current`, so its signature is the no-argument one `makecontext`
// wants and no function-pointer cast is needed.
void FiberEntry();

// Releases every barrier whose arrivals are complete. Returns true when at
// least one fiber became runnable again.
bool ReleaseBarriers(BlockRuntime& runtime);

}  // namespace detail

// Runs one block: builds one fiber per CUDA thread and schedules them until all
// of them finish, or aborts when the block deadlocks.
template <typename Kernel, typename... Args>
void RunBlock(Kernel kernel, const dim3& block_idx, const dim3& block_dim,
              const dim3& grid_dim, char* shuffle, char* dynamic_shared,
              std::size_t dynamic_shared_bytes, char* stacks,
              std::vector<Fiber>* pool, int threads, Args... args) {
  BlockRuntime runtime;
  runtime.shuffle = shuffle;
  runtime.dynamic_shared = dynamic_shared;
  runtime.block_dim = block_dim;
  runtime.reverse = ReverseSchedule();
  runtime.fibers = pool;
  // One callable for the whole launch: every thread of every block runs the
  // same kernel with the same arguments, so the captured call is built once
  // instead of once per fiber. A kernel with a wide argument list does not fit
  // the small-buffer form of `std::function`, so a per-fiber copy would be one
  // heap allocation per thread.
  const std::function<void()> entry = [kernel, args...] { kernel(args...); };
  const unsigned int bx = block_dim.x > 0 ? block_dim.x : 1;
  const unsigned int by = block_dim.y > 0 ? block_dim.y : 1;
  // `makecontext` is a `setjmp` to the compiler, so the loop index lives in
  // `runtime` for the same reason the scheduler's does; see below.
  for (runtime.cursor = 0; runtime.cursor < threads; ++runtime.cursor) {
    const unsigned int index = static_cast<unsigned int>(runtime.cursor);
    Fiber* fiber = &(*pool)[static_cast<std::size_t>(runtime.cursor)];
    *fiber = Fiber();
    fiber->stack =
        stacks + static_cast<std::size_t>(runtime.cursor) * kFiberStackBytes;
    std::memset(fiber->stack, kStackGuardByte, kStackGuardBytes);
    fiber->index = dim3(index % bx, (index / bx) % by, index / (bx * by));
    fiber->entry = &entry;
    fiber->runnable = true;
    getcontext(&fiber->context);
    fiber->context.uc_stack.ss_sp = fiber->stack;
    fiber->context.uc_stack.ss_size = kFiberStackBytes;
    fiber->context.uc_link = nullptr;
    makecontext(&fiber->context, &detail::FiberEntry, 0);
  }

  // The shared address space is the block's, so a region a block registered
  // does not outlive it. The window is the block's too, and its length is the
  // one the launch stated. The mapped `__shared__` objects are the block's
  // window as well, and a device hands a block uninitialized memory, so they
  // take the poison fill before the first fiber runs.
  ResetSharedRegions();
  SetSharedWindow(dynamic_shared, dynamic_shared_bytes);
  PoisonSharedStatics();
  g_block = &runtime;
  // The loop position lives in `runtime` rather than in a local: `swapcontext`
  // is a `setjmp`, and a local modified across it can be indeterminate when a
  // fiber yields (GCC's `-Wclobbered`). `runtime` is address-taken, so it stays
  // in memory.
  while (runtime.finished < threads) {
    for (int step = 0; step < threads; ++step) {
      runtime.cursor = runtime.reverse ? threads - 1 - step : step;
      Fiber* fiber =
          &(*runtime.fibers)[static_cast<std::size_t>(runtime.cursor)];
      if (!fiber->runnable) continue;
      fiber->runnable = false;
      runtime.current = runtime.cursor;
      t_thread_idx = fiber->index;
      t_block_idx = block_idx;
      t_block_dim = block_dim;
      t_grid_dim = grid_dim;
      swapcontext(&runtime.scheduler, &fiber->context);
      runtime.current = -1;
    }
    if (runtime.finished == threads) break;
    if (!detail::ReleaseBarriers(runtime)) {
      std::fprintf(stderr,
                   "emu: block of %d threads deadlocked (block %u,%u,%u)\n",
                   threads, block_idx.x, block_idx.y, block_idx.z);
      std::abort();
    }
  }
  g_block = nullptr;
}

// The emulator's replacement for `cuda_backend::Launch`. It records the shape,
// then dispatches block by block over the same function the device would call.
template <typename Kernel, typename... Args>
void LaunchEmulatedKernel(Kernel kernel, dim3 grid, dim3 block,
                          std::size_t shared_bytes, Args... args) {
  const int profile_threads = ActiveMaxThreadsPerBlock();
  if (profile_threads <= 0 || profile_threads > kMaxBlockThreads) {
    std::fprintf(stderr,
                 "emu: the active profile allows %d block threads, and the "
                 "engine supports at most %d\n",
                 profile_threads, kMaxBlockThreads);
    std::abort();
  }
  if (ActiveWarpSize() != kWarpSize) {
    std::fprintf(stderr,
                 "emu: the active profile declares warp size %d; the engine "
                 "maps warp size %d\n",
                 ActiveWarpSize(), kWarpSize);
    std::abort();
  }
  const std::size_t threads = RecordLaunchStats(grid, block, shared_bytes);
  if (threads == 0 || threads > static_cast<std::size_t>(profile_threads)) {
    std::fprintf(
        stderr,
        "emu: launch geometry invalid (block of %zu threads, profile max %d)\n",
        static_cast<std::size_t>(threads), profile_threads);
    std::abort();
  }
  const std::size_t profile_shared = ActiveMaxSharedMemoryBytes();
  if (shared_bytes > profile_shared) {
    std::fprintf(stderr,
                 "emu: a launch asked for %zu dynamic shared bytes, above the "
                 "%zu the active profile offers\n",
                 shared_bytes, profile_shared);
    std::abort();
  }

  std::vector<char> shuffle(static_cast<std::size_t>(kMaxWarps) * kWarpSize *
                            kShuffleLaneBytes);
  // The stacks and the fiber array are one pool per launch: blocks run one at a
  // time, so a block's share is free when the next block starts. The stacks are
  // deliberately not value-initialised, which would clear tens of megabytes on
  // every launch; an unwritten local therefore reads the previous block's
  // stack, the mirror of the defect the shared poison exists to expose.
  std::unique_ptr<char[]> stacks(new char[threads * kFiberStackBytes]);
  std::vector<Fiber> pool(threads);
  // The dynamic buffer is one kilobyte aligned, which is the alignment a device
  // gives a block's shared window and the frame the 128-byte swizzle permutes
  // inside. A tile that aligns its own window inside the buffer then computes a
  // shift of zero, and a window token's low ten bits stay the low ten bits of
  // the offset the tile stated.
  const std::size_t dynamic_bytes = shared_bytes > 0 ? shared_bytes : 1;
  std::vector<char> dynamic_storage(dynamic_bytes + kWindowAlignBytes - 1);
  char* dynamic_shared = dynamic_storage.data();
  const std::size_t misalignment =
      reinterpret_cast<std::uintptr_t>(dynamic_shared) % kWindowAlignBytes;
  if (misalignment != 0) dynamic_shared += kWindowAlignBytes - misalignment;
  for (unsigned int bz = 0; bz < grid.z; ++bz) {
    for (unsigned int by_ = 0; by_ < grid.y; ++by_) {
      for (unsigned int bx_ = 0; bx_ < grid.x; ++bx_) {
        RunBlock(kernel, dim3(bx_, by_, bz), block, grid, shuffle.data(),
                 dynamic_shared, shared_bytes, stacks.get(), &pool,
                 static_cast<int>(threads), args...);
      }
    }
  }
  // The window is the launch's and its bytes are `dynamic_storage`, which this
  // call frees on return. A registration made after the launch must not
  // resolve against the address a later allocation reuses, so the shared state
  // goes with the buffer. `WindowReads()` stays: it counts one launch, and the
  // caller reads it after the launch.
  ResetSharedRegions();
}

}  // namespace emu
}  // namespace nanochat

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_CUDA_EMU_H_
