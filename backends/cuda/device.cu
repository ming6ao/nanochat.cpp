// CUDA device runtime: allocation, copies, memset, synchronization, the
// capability report, and the launch surface a fused kernel is sized from
// (cooperative-launch support, the resident-block count, and the typed outcome
// of a cooperative launch). This is the L0 backend layer (layers): it
// implements the device/memory half of nanochat/kernels.h and knows nothing
// about the model. md.

#include "backends/cuda/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/caps_names.h"
#include "nanochat/device_profile.h"
#include "nanochat/kernels.h"
#include "nanochat/mesh.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace cuda_backend {

namespace {

// The lane the calling thread fills, and the one overlap lane this thread
// creates at most once. Both are thread-local: the stream and its two events
// belong to the thread that made them, so two host threads running two models
// cannot interleave their work on one stream.
thread_local int g_lane = 0;

struct OverlapLane {
  bool tried = false;      // the creation was attempted, once per thread
  bool available = false;  // the stream and both events exist
  cudaStream_t stream = nullptr;
  cudaEvent_t to_lane = nullptr;    // recorded on the current stream
  cudaEvent_t from_lane = nullptr;  // recorded on the overlap stream
};

thread_local OverlapLane g_overlap;

// Creates the overlap lane on first use. A failure is not fatal: the caller
// keeps the sequential schedule, and the seam's answer is unchanged, so this
// reports nothing and leaves `available` false. The settings are the ones the
// lane needs and not the default ones: `cudaStreamNonBlocking` keeps the lane
// from ordering itself against the legacy default stream, and
// `cudaEventDisableTiming` makes the two joins the cheapest events the runtime
// offers, because no one measures the interval between them.
void EnsureOverlapLane() {
  if (g_overlap.tried) return;
  g_overlap.tried = true;
  if (cudaStreamCreateWithFlags(&g_overlap.stream, cudaStreamNonBlocking) !=
      cudaSuccess) {
    g_overlap.stream = nullptr;
    cudaGetLastError();
    return;
  }
  if (cudaEventCreateWithFlags(&g_overlap.to_lane, cudaEventDisableTiming) !=
          cudaSuccess ||
      cudaEventCreateWithFlags(&g_overlap.from_lane, cudaEventDisableTiming) !=
          cudaSuccess) {
    cudaGetLastError();
    if (g_overlap.to_lane != nullptr) cudaEventDestroy(g_overlap.to_lane);
    if (g_overlap.from_lane != nullptr) cudaEventDestroy(g_overlap.from_lane);
    cudaStreamDestroy(g_overlap.stream);
    g_overlap.to_lane = nullptr;
    g_overlap.from_lane = nullptr;
    g_overlap.stream = nullptr;
    cudaGetLastError();
    return;
  }
  g_overlap.available = true;
}

}  // namespace

cudaStream_t Stream() { return g_lane == 0 ? nullptr : g_overlap.stream; }

int CurrentLane() { return g_lane; }

bool LaneUsable(int lane) {
  if (lane == 0 || lane >= kLaneCount) return false;
  EnsureOverlapLane();
  return g_overlap.available;
}

void LaneWaitForCurrent(int lane) {
  if (!LaneUsable(lane)) return;
  // Recorded on the calling thread's stream and waited by the lane: the lane's
  // first launch then sees every buffer the current stream has finished
  // writing, which is the gradients and the clip scale of the step.
  CheckCuda(cudaEventRecord(g_overlap.to_lane, Stream()),
            "cudaEventRecord (lane join)");
  CheckCuda(cudaStreamWaitEvent(g_overlap.stream, g_overlap.to_lane, 0),
            "cudaStreamWaitEvent (lane join)");
}

void CurrentWaitForLane(int lane) {
  if (!LaneUsable(lane)) return;
  CheckCuda(cudaEventRecord(g_overlap.from_lane, g_overlap.stream),
            "cudaEventRecord (lane release)");
  CheckCuda(cudaStreamWaitEvent(Stream(), g_overlap.from_lane, 0),
            "cudaStreamWaitEvent (lane release)");
}

LaneScope::LaneScope(int lane) : previous_(g_lane) {
  // A lane the backend cannot fill, and a lane outside the count, are the
  // current lane: a caller that asks for overlap on a device without it keeps
  // the ordered schedule rather than failing.
  g_lane = LaneUsable(lane) ? lane : previous_;
}

LaneScope::~LaneScope() { g_lane = previous_; }

namespace {

// The one line both reports below print. `CheckCuda` labels it fatal and stops
// the process; `ReportCudaError` labels it an error and returns, for a failure
// whose caller may take another path.
void PrintCudaError(const char* label, cudaError_t status, const char* what) {
  std::fprintf(stderr, "%s: CUDA error in %s: %s\n", label, what,
               cudaGetErrorString(status));
}

}  // namespace

void ReportCudaError(cudaError_t status, const char* what) {
  PrintCudaError("error", status, what);
}

void CheckCuda(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  PrintCudaError("fatal", status, what);
  std::exit(1);
}

void CheckLastError(const char* what) { CheckCuda(cudaGetLastError(), what); }

namespace {

// The fp8 path this backend ships: `QuantizeFp8` (kernels/fp8.cu) is compiled
// into every CUDA build, unconditionally, and `GemmScaledFp8` states the
// withdrawal of the tier it served. Precision is declared like anything else
// (`docs/contract.md`): a device that offers no fp8 path declares neither fp8
// bit, so the pair below can only be offered when this is true. It is a build
// fact and not a device fact, which is why it lives here and not in
// `cudaDeviceProp`.
constexpr bool kFp8PathBuilt = true;

// The four precision bits. They are the only bits whose truth the silicon
// decides, so they are the only ones `GetCaps()` computes rather than copies
// from the declaration; the set is named once so the mask arithmetic below
// cannot forget one of them.
constexpr std::uint64_t kPrecisionBits =
    kFeatureFp32 | kFeatureBf16 | kFeatureFp8Storage | kFeatureFp8Gemm;

}  // namespace

std::uint64_t DeclaredFeatureMask(const char* device_name) {
  if (device_name == nullptr || *device_name == '\0') return 0;
  // The lookup normalizes case and whitespace, so the vendor spelling a driver
  // reports ("NVIDIA T4") and the profile's join key ("t4") resolve to one
  // entry. The projection is the same one the simulator uses, so the two tiers
  // cannot disagree about a profile.
  const DeviceProfile* profile = FindDeviceProfile(device_name);
  if (profile == nullptr) return 0;
  return CapsFromProfile(*profile).feature_mask;
}

std::uint64_t PrecisionFeatureBits(int major, int minor) {
  std::uint64_t bits = kFeatureFp32;
  // bf16 arithmetic needs Ampere's bf16 units.
  if (major >= 8) bits |= kFeatureBf16;
  // The fp8 E4M3/E5M2 tensor core arrives with Ada (sm_89); Hopper reports 9.0.
  // `fp8_gemm` implies `fp8_storage`, so the pair is offered together or not at
  // all.
  if ((major > 8 || (major == 8 && minor >= 9)) && kFp8PathBuilt) {
    bits |= kFeatureFp8Storage | kFeatureFp8Gemm;
  }
  return bits;
}

const char* CooperativeLaunchOutcomeName(CooperativeLaunchOutcome outcome) {
  switch (outcome) {
    case CooperativeLaunchOutcome::kLaunched:
      return "launched";
    case CooperativeLaunchOutcome::kTooLarge:
      return "cooperative-launch-too-large";
    case CooperativeLaunchOutcome::kFailed:
      return "failed";
  }
  return "unknown";
}

CooperativeLaunchOutcome ClassifyCooperativeLaunch(cudaError_t status) {
  if (status == cudaSuccess) return CooperativeLaunchOutcome::kLaunched;
  // The one refusal a driver acts on rather than reports: the grid did not fit
  // on the device, so the phase driver is the answer (section 5, phase 4).
  if (status == cudaErrorCooperativeLaunchTooLarge) {
    return CooperativeLaunchOutcome::kTooLarge;
  }
  return CooperativeLaunchOutcome::kFailed;
}

bool CooperativeLaunchSupported(int cooperative_launch_attribute) {
  // Zero is the only "no" the attribute has; a positive answer of any value is
  // a yes, so a driver that reports more than a boolean is not misread.
  return cooperative_launch_attribute != 0;
}

namespace {

// The device this thread selected. Every query below is about that device,
// because it is the one this backend's kernels run on and the one a launch is
// sized for.
int CurrentDevice() {
  int device = 0;
  CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
  return device;
}

int DeviceAttribute(cudaDeviceAttr attribute, const char* what) {
  int value = 0;
  CheckCuda(cudaDeviceGetAttribute(&value, attribute, CurrentDevice()), what);
  return value;
}

}  // namespace

bool SupportsCooperativeLaunch() {
  return CooperativeLaunchSupported(
      DeviceAttribute(cudaDevAttrCooperativeLaunch,
                      "cudaDeviceGetAttribute(cudaDevAttrCooperativeLaunch)"));
}

int MultiprocessorCount() {
  return DeviceAttribute(
      cudaDevAttrMultiProcessorCount,
      "cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)");
}

int ActiveBlocksPerMultiprocessor(const void* kernel, int block_threads,
                                  std::size_t dynamic_shared_bytes) {
  int blocks = 0;
  CheckCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, kernel, block_threads, dynamic_shared_bytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
  // A configuration the device cannot run at all answers 0. It is reported as
  // it is rather than rounded up to one block, because the caller sizes a grid
  // from the answer and a grid the device refuses is worse than no grid.
  return blocks < 0 ? 0 : blocks;
}

int ResidentBlocks(const void* kernel, int block_threads,
                   std::size_t dynamic_shared_bytes) {
  const int per_multiprocessor = ActiveBlocksPerMultiprocessor(
      kernel, block_threads, dynamic_shared_bytes);
  return per_multiprocessor * MultiprocessorCount();
}

}  // namespace cuda_backend

namespace kernels {

void* Alloc(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  // Round the request up to a four-byte boundary. `AtomicAddDev` on a bf16
  // target updates the aligned 32-bit word that contains the element, because
  // there is no 16-bit atomic compare-and-swap. That word can extend two bytes
  // past the last element of a buffer with an odd element count, so the
  // allocation must cover it. The rounding changes no kernel's indexing and
  // costs at most three bytes.
  const std::size_t rounded = (bytes + 3u) & ~static_cast<std::size_t>(3u);
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, rounded);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "fatal: cudaMalloc(%zu bytes) failed: %s\n", bytes,
                 cudaGetErrorString(status));
    std::exit(1);
  }
  return ptr;
}

void Free(void* ptr) {
  if (ptr == nullptr) return;
  cuda_backend::CheckCuda(cudaFree(ptr), "cudaFree");
}

void Memcpy(void* dst, const void* src, std::size_t bytes, CopyDir dir) {
  if (bytes == 0) return;
  cudaMemcpyKind kind = cudaMemcpyHostToDevice;
  switch (dir) {
    case CopyDir::kHostToDevice:
      kind = cudaMemcpyHostToDevice;
      break;
    case CopyDir::kDeviceToHost:
      kind = cudaMemcpyDeviceToHost;
      break;
    case CopyDir::kDeviceToDevice:
      kind = cudaMemcpyDeviceToDevice;
      break;
    case CopyDir::kHostToHost:
      kind = cudaMemcpyHostToHost;
      break;
  }
  // Synchronous on purpose: the seam exposes no events, so a host read after a
  // device-to-host copy must already see the data.
  cuda_backend::CheckCuda(cudaMemcpy(dst, src, bytes, kind), "cudaMemcpy");
}

namespace {

__global__ void CopyRowsKernel(char* __restrict__ dst,
                               const char* __restrict__ src, int rows,
                               std::size_t row_bytes,
                               std::int64_t dst_stride_bytes,
                               std::int64_t src_stride_bytes) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  char* d = dst + static_cast<std::int64_t>(r) * dst_stride_bytes;
  const char* s = src + static_cast<std::int64_t>(r) * src_stride_bytes;
  for (std::size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
    d[i] = s[i];
  }
}

}  // namespace

void CopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
              std::int64_t dst_stride_bytes, std::int64_t src_stride_bytes) {
  if (rows <= 0 || row_bytes == 0) return;
  cuda_backend::Launch(CopyRowsKernel, dim3(rows), dim3(256), 0,
                       static_cast<char*>(dst), static_cast<const char*>(src),
                       rows, row_bytes, dst_stride_bytes, src_stride_bytes);
}

void Memset(void* ptr, int value, std::size_t bytes) {
  if (bytes == 0) return;
  cuda_backend::CheckCuda(cudaMemset(ptr, value, bytes), "cudaMemset");
}

void Synchronize() {
  cuda_backend::CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

Caps GetCaps() {
  Caps caps;
  caps.is_device = true;
  caps.device_name = "cuda (no device)";

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return caps;

  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, device) != cudaSuccess) return caps;

  caps.device_index = device;
  caps.compute_major = props.major;
  caps.compute_minor = props.minor;
  caps.total_memory_bytes = static_cast<std::size_t>(props.totalGlobalMem);
  // A fact about the part, not a promise the backend makes: tensor cores
  // arrive with Volta (sm_70) and the flag stays a boolean
  // (docs/contract.md, what is not a bit: "a boolean that is a fact stays a
  // boolean").
  caps.has_tensor_cores = props.major >= 7;

  // Per device thread, so two device threads do not overwrite one name buffer.
  // The spelling is the driver's and is kept verbatim: it is the join key
  // `FindDeviceProfile` normalizes.
  thread_local char device_name[256];
  std::snprintf(device_name, sizeof(device_name), "%s", props.name);
  caps.device_name = device_name;

  // ---- the capability mask ------------------------------------------------
  //
  // Two inputs, and no third one. The declaration supplies the architecture,
  // tier, stateful, and override bits (`backends/cuda/caps.json`, through the
  // derived profile entry), and the silicon supplies the four precision bits.
  //
  // The two are combined as `(declared without its precision bits) | (what the
  // silicon reports)` rather than as a union of everything, because the two
  // sides have different authority. A declaration may not *grant* a precision
  // bit: a profile written for the fastest member of a family must not make a
  // GPU without bf16 units claim bf16 (docs/contract.md, precision is declared
  // like anything else). And a declaration may not *withhold* one either,
  // because this backend's correctness does not depend on the caps.json
  // derivation having run: the silicon's precision is a fact `cudaDeviceProp`
  // answers on its own.
  const std::uint64_t declared =
      cuda_backend::DeclaredFeatureMask(caps.device_name);
  const std::uint64_t silicon =
      cuda_backend::PrecisionFeatureBits(props.major, props.minor);
  const std::uint64_t mask =
      (declared & ~cuda_backend::kPrecisionBits) | silicon;

  // Fail loudly at the first capability report when a bit arrives that no
  // vocabulary name maps to. A silent unknown bit is the run-time lie
  // docs/contract.md, the naming rule, warns about: the planner would read a
  // promise nobody can look up, and the user would be told the wrong
  // implementation ran.
  cuda_backend::RequireNamedBits(mask, "caps.json / the device profile");
  caps.feature_mask = mask;

  return caps;
}

}  // namespace kernels

std::vector<DeviceInfo> EnumerateDevices() {
  // The CUDA runtime enumerates the local devices. `props.name` is a local
  // buffer, so the names are copied into a static list that keeps the pointers
  // valid for the life of the process (as `Caps::device_name` requires).
  std::vector<DeviceInfo> devices;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return devices;

  static std::vector<std::string> names;
  if (names.empty()) {
    names.reserve(static_cast<std::size_t>(count));
  }
  devices.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, i) != cudaSuccess) continue;
    if (names.size() <= static_cast<std::size_t>(i)) {
      names.emplace_back(props.name);
    }
    DeviceInfo info;
    info.ordinal = i;
    info.index = i;
    info.name = names[static_cast<std::size_t>(i)].c_str();
    info.total_memory_bytes = static_cast<std::size_t>(props.totalGlobalMem);
    info.compute_major = props.major;
    info.compute_minor = props.minor;
    info.is_device = true;
    info.has_tensor_cores = props.major >= 7;
    devices.push_back(info);
  }
  return devices;
}

void SelectDevice(int index) {
  cuda_backend::CheckCuda(cudaSetDevice(index), "cudaSetDevice");
}

}  // namespace nanochat
