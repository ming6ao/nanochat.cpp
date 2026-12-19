// tests/cuda_sim_test.cc -- the API interposer's semantic invariants, as an
// in-process *mock unit test*.
//
// The test links `//tools/cuda_sim:cuda_sim_interposer_impl` and drives the
// mock's own entry points, so every check is hermetic: no GPU, no driver, no
// toolkit, and no committed log to compare against. It asserts the named
// invariants, never byte equality:
//
//   7. The binding canary is the first record and it names the simulated
//      profile; a canary for any other profile is not accepted.
//   8. The log holds at least one `cudaMalloc`, one kernel launch, and one
//      cuBLAS call; every *accepted* `cublasGemmStridedBatchedEx` under a
//      tensor-core profile has `compute_type == CUBLAS_COMPUTE_32F`; no launch
//      above 48 KB lacks a preceding `cudaFuncSetAttribute`; and no pointer
//      value appears anywhere in the log.
//   9. A synthetic 64 KB launch with no attribute is rejected, and the same
//      launch after the attribute is accepted.
//
// Plus the two load-bearing handle contracts: `cublasCreate_v2` writes a
// non-null handle, and `__cudaRegisterFatBinary` returns a non-null token.
//
// And the three runtime names the fused Muon build asks:
// `cudaDevAttrCooperativeLaunch` answers 0 and the occupancy query answers 1,
// so a driver on the simulator takes the phase loop rather than a grid barrier
// the mock cannot honour, and the cooperative-kernel stub records the grid,
// block, and shared size it was given instead of doing nothing -- including the
// refusal a grid above the mock's residency earns, which is the one launch
// failure the fused driver answers with its phase fallback.
//
// And the overlap lane's runtime surface: the flags stream and event
// constructors and the stream wait are exported and recorded.
//
// This is not a binding test: nothing here links the CUDA backend or exercises
// `LD_PRELOAD`. That path is `//tests:cuda_sim_preload_test`, which
// `//tests:sim_api` runs, and it is what derives the tensor-core compute-type
// invariant from the real `gemm.cu` decision.

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/sandbox.h"
#include "tests/test_main.h"
#include "tools/cuda_sim/cuda_sim_abi.h"

namespace {

std::vector<std::string> Lines(const std::string& log) {
  std::vector<std::string> lines;
  std::string current;
  for (char c : log) {
    if (c == '\n') {
      if (!current.empty()) lines.push_back(current);
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  if (!current.empty()) lines.push_back(current);
  return lines;
}

// A stable address the interposer can key its attribute table on.
void DummyKernel() {}

// The first log line that is a `call` record for `name` and carries every one
// of `tokens`. Empty when no record matches, which is what an assertion about a
// specific record then reports.
std::string FindRecord(const std::string& log, const char* name,
                       const std::vector<std::string>& tokens) {
  const std::string call = std::string("\"call\":\"") + name + "\"";
  for (const std::string& line : Lines(log)) {
    if (line.find(call) == std::string::npos) continue;
    bool matches = true;
    for (const std::string& token : tokens) {
      if (line.find(token) == std::string::npos) {
        matches = false;
        break;
      }
    }
    if (matches) return line;
  }
  return std::string();
}

// The canary is a per-run binding proof: the first record must name the profile
// the run simulates. A canary for any other profile is rejected.
bool CanaryNamesProfile(const std::string& log, const std::string& profile) {
  const std::vector<std::string> lines = Lines(log);
  if (lines.empty()) return false;
  if (lines.front().find("\"kind\":\"canary\"") == std::string::npos) {
    return false;
  }
  return lines.front().find("\"profile\":\"" + profile + "\"") !=
         std::string::npos;
}

TEST(CudaSimTest, Canary) {
  const std::vector<std::string> lines = Lines(nanochat_sim_log());
  EXPECT_TRUE(!lines.empty()) << "the log holds a record";
  if (lines.empty()) return;
  EXPECT_TRUE(lines.front().find("\"kind\":\"canary\"") != std::string::npos)
      << "the first record is the binding canary";
  EXPECT_TRUE(CanaryNamesProfile(nanochat_sim_log(), "h100"))
      << "the canary names NANOCHAT_PROFILE";
  // The negative case: a canary for a different profile must not be accepted.
  EXPECT_TRUE(!CanaryNamesProfile(nanochat_sim_log(), "t4"))
      << "a canary for another profile is not accepted";
  EXPECT_TRUE(std::string(nanochat_sim_profile()) == "h100")
      << "the interposer reports the profile";
}

TEST(CudaSimTest, FamilyCoverage) {
  const std::string log = nanochat_sim_log();
  EXPECT_TRUE(log.find("\"call\":\"cudaMalloc\"") != std::string::npos)
      << "the log holds a cudaMalloc";
  EXPECT_TRUE(log.find("\"call\":\"cudaLaunchKernel\"") != std::string::npos)
      << "the log holds a kernel launch";
  EXPECT_TRUE(log.find("\"call\":\"cublasGemmStridedBatchedEx\"") !=
              std::string::npos)
      << "the log holds a batched cuBLAS call";
  EXPECT_TRUE(log.find("\"call\":\"cublasGemmEx\"") != std::string::npos)
      << "the log holds a single-batch cuBLAS call";
}

TEST(CudaSimTest, NoPointerValues) {
  const std::string log = nanochat_sim_log();
  // A pointer value would print as a `0x`-prefixed hexadecimal run. The log
  // must stay comparable across runs, so no address may appear.
  EXPECT_TRUE(log.find("0x") == std::string::npos)
      << "no pointer value appears in the log";
}

TEST(CudaSimTest, TensorCoreComputeType) {
  const std::vector<std::string> lines = Lines(nanochat_sim_log());
  bool checked = false;
  bool single_batch_checked = false;
  for (const std::string& line : lines) {
    const bool batched =
        line.find("cublasGemmStridedBatchedEx") != std::string::npos;
    const bool single = line.find("cublasGemmEx") != std::string::npos;
    if (!batched && !single) continue;
    if (line.find("\"tensor_cores\":true") == std::string::npos) continue;
    // Only accepted calls carry the invariant; a rejected call is a negative
    // test exercising the rule. An accepted verdict may carry the legacy-enum
    // note appended, so match the `ok` prefix rather than the exact token.
    if (line.find("\"verdict\":\"ok") == std::string::npos) continue;
    if (batched) checked = true;
    if (single) {
      single_batch_checked = true;
      // `cublasGemmEx` is the one-batch form, so the recorded batch count is
      // fixed.
      EXPECT_TRUE(line.find("\"batch_count\":1") != std::string::npos)
          << "cublasGemmEx records a single batch";
    }
    EXPECT_TRUE(line.find("\"compute_type\":68") != std::string::npos)
        << "a tensor-core GEMM accumulates with CUBLAS_COMPUTE_32F";
  }
  EXPECT_TRUE(checked) << "at least one tensor-core GEMM was recorded";
  EXPECT_TRUE(single_batch_checked)
      << "at least one tensor-core single-batch GEMM was recorded";
}

// Invariant 8: no launch above the 48 KB default is accepted unless a
// cudaFuncSetAttribute for that function came first.

TEST(CudaSimTest, HandleContracts) {
  EXPECT_TRUE(std::string(cublasGetStatusString(kCublasStatusSuccess)) ==
              "CUBLAS_STATUS_SUCCESS")
      << "cublasGetStatusString resolves";

  // The fat-binary token is non-null, which is what the registration hooks
  // pass back.
  int marker = 0;
  void** token = __cudaRegisterFatBinary(&marker);
  EXPECT_TRUE(token != nullptr) << "__cudaRegisterFatBinary returns a token";
  EXPECT_TRUE(*token != nullptr) << "the token is non-null";
  __cudaRegisterFunction(token, reinterpret_cast<const void*>(&DummyKernel),
                         nullptr, "dummy_kernel", 0, nullptr, nullptr, nullptr,
                         nullptr, nullptr);
  __cudaRegisterFatBinaryEnd(token);
}

// The synthetic case of section 12.2 (invariant 9): a launch above the 48 KB
// default must fail until the matching attribute is set.
TEST(CudaSimTest, SharedMemoryOrdering) {
  const void* func = reinterpret_cast<const void*>(&DummyKernel);
  const dim3 grid(1);
  const dim3 block(64);
  const cudaError_t before =
      cudaLaunchKernel(func, grid, block, nullptr, 65536, nullptr);
  EXPECT_TRUE(before != kCudaSuccess)
      << "a 64 KB launch without the attribute is rejected";
  EXPECT_TRUE(cudaFuncSetAttribute(func,
                                   kCudaFuncAttributeMaxDynamicSharedMemorySize,
                                   65536) == kCudaSuccess)
      << "the attribute is accepted within the profile limit";
  const cudaError_t after =
      cudaLaunchKernel(func, grid, block, nullptr, 65536, nullptr);
  EXPECT_TRUE(after == kCudaSuccess)
      << "the same launch is accepted once the attribute is set";

  // The profile's own limit still bounds the attribute.
  EXPECT_TRUE(cudaFuncSetAttribute(func,
                                   kCudaFuncAttributeMaxDynamicSharedMemorySize,
                                   1 << 30) != kCudaSuccess)
      << "an attribute above the profile limit is rejected";
}

TEST(CudaSimTest, SharedMemoryRule) {
  const std::vector<std::string> lines = Lines(nanochat_sim_log());
  bool attribute_seen = false;
  int rejected = 0;
  int accepted = 0;
  for (const std::string& line : lines) {
    if (line.find("\"call\":\"cudaFuncSetAttribute\"") != std::string::npos) {
      attribute_seen = true;
    }
    if (line.find("\"call\":\"cudaLaunchKernel\"") == std::string::npos) {
      continue;
    }
    if (line.find("\"shared_bytes\":65536") == std::string::npos) continue;
    if (line.find("\"verdict\":\"ok\"") != std::string::npos) {
      ++accepted;
      EXPECT_TRUE(attribute_seen)
          << "an above-48 KB launch follows cudaFuncSetAttribute";
    } else {
      ++rejected;
    }
  }
  EXPECT_TRUE(rejected >= 1)
      << "the 64 KB launch without the attribute is rejected";
  EXPECT_TRUE(accepted >= 1)
      << "the 64 KB launch after the attribute is accepted";
}

TEST(CudaSimTest, BlockLimit) {
  const void* func = reinterpret_cast<const void*>(&DummyKernel);
  const dim3 grid(1);
  // h100 allows 1024 threads per block; 2048 must be refused.
  EXPECT_TRUE(cudaLaunchKernel(func, grid, dim3(2048), nullptr, 0, nullptr) !=
              kCudaSuccess)
      << "a block above the profile limit is rejected";
  EXPECT_TRUE(cudaLaunchKernel(func, grid, dim3(0), nullptr, 0, nullptr) !=
              kCudaSuccess)
      << "a zero-sized block is rejected";
}

// The fused Muon driver's three runtime entry points. A fused build asks all
// three even when the launch it finally makes is the phase driver's, so the
// mock has to answer them and record what it was told: a missing export is a
// symbol gate failure, and a silent stub would hide the launch the driver did
// make.
TEST(CudaSimTest, FusedRuntimeNames) {
  // `cudaDevAttrCooperativeLaunch` is the answer that decides the driver. Zero
  // is "no", so a run on the simulator takes the phase loop.
  int cooperative = -1;
  EXPECT_TRUE(cudaDeviceGetAttribute(&cooperative,
                                     kCudaDevAttrCooperativeLaunch,
                                     0) == kCudaSuccess)
      << "cudaDeviceGetAttribute(cudaDevAttrCooperativeLaunch) succeeds";
  EXPECT_TRUE(cooperative == 0)
      << "cudaDevAttrCooperativeLaunch answers 0 on the simulator";
  EXPECT_TRUE(cudaDeviceGetAttribute(nullptr, kCudaDevAttrCooperativeLaunch,
                                     0) != kCudaSuccess)
      << "a null attribute pointer is rejected";
  EXPECT_TRUE(cudaDeviceGetAttribute(&cooperative,
                                     kCudaDevAttrCooperativeLaunch,
                                     1) != kCudaSuccess)
      << "an attribute query about a device the simulator lacks is "
         "rejected";

  // The occupancy query sizes the persistent grid. One block per
  // multiprocessor over one multiprocessor is a one-block grid, so nothing
  // sizes a cooperative grid off the mock and no barrier is ever asked for.
  const void* func = reinterpret_cast<const void*>(&DummyKernel);
  int blocks = -1;
  EXPECT_TRUE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func, 256,
                                                            0) == kCudaSuccess)
      << "the occupancy query succeeds";
  EXPECT_TRUE(blocks == 1) << "the occupancy query answers one block per SM";
  // The documented "cannot run that configuration" answer, reported as it is
  // rather than rounded up to one block.
  int unrunnable = -1;
  EXPECT_TRUE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &unrunnable, func, 0, 0) == kCudaSuccess)
      << "the occupancy query answers a zero-thread block";
  EXPECT_TRUE(unrunnable == 0)
      << "a configuration the profile cannot run answers 0 blocks";
  EXPECT_TRUE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(nullptr, func, 256,
                                                            0) != kCudaSuccess)
      << "a null block-count pointer is rejected";

  // A cooperative launch is recorded like every other launch: the record is
  // what a simulator run reports, so it carries the geometry the driver gave.
  const std::size_t shared_bytes = 2048;
  EXPECT_TRUE(cudaLaunchCooperativeKernel(func, dim3(1), dim3(256), nullptr,
                                          shared_bytes,
                                          nullptr) == kCudaSuccess)
      << "a cooperative launch within the mock's residency is accepted";
  const std::string accepted =
      FindRecord(nanochat_sim_log(), "cudaLaunchCooperativeKernel",
                 {"\"verdict\":\"ok\""});
  EXPECT_TRUE(!accepted.empty()) << "the cooperative launch is recorded";
  EXPECT_TRUE(accepted.find("\"grid_x\":1") != std::string::npos)
      << "the record carries the grid the driver asked for";
  EXPECT_TRUE(accepted.find("\"block_threads\":256") != std::string::npos)
      << "the record carries the block size the driver asked for";
  EXPECT_TRUE(accepted.find("\"shared_bytes\":" +
                            std::to_string(shared_bytes)) != std::string::npos)
      << "the record carries the shared-memory request";
  EXPECT_TRUE(accepted.find("\"cooperative\":true") != std::string::npos)
      << "the record marks the launch cooperative";

  // A grid above what the mock keeps resident is the refusal that sends the
  // fused driver to its phase fallback, and it is recorded as such.
  EXPECT_TRUE(cudaLaunchCooperativeKernel(func, dim3(2), dim3(256), nullptr, 0,
                                          nullptr) ==
              kCudaErrorCooperativeLaunchTooLarge)
      << "a grid above the resident capacity reports "
         "cudaErrorCooperativeLaunchTooLarge";
  const std::string refused =
      FindRecord(nanochat_sim_log(), "cudaLaunchCooperativeKernel",
                 {"\"grid_blocks\":2", "\"resident_blocks\":1"});
  EXPECT_TRUE(!refused.empty())
      << "the refusal is recorded with both block counts";
  EXPECT_TRUE(refused.find("\"verdict\":\"ok\"") == std::string::npos)
      << "the refusal is not recorded as an accepted launch";
}

TEST(CudaSimTest, LaneRuntimeSurface) {
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;
  EXPECT_TRUE(cudaStreamCreateWithFlags(&stream, kCudaStreamNonBlocking) ==
              kCudaSuccess)
      << "cudaStreamCreateWithFlags succeeds";
  EXPECT_TRUE(stream != nullptr) << "the stream handle is non-null";
  EXPECT_TRUE(cudaEventCreateWithFlags(&event, kCudaEventDisableTiming) ==
              kCudaSuccess)
      << "cudaEventCreateWithFlags succeeds";
  EXPECT_TRUE(event != nullptr) << "the event handle is non-null";
  EXPECT_TRUE(cudaStreamWaitEvent(stream, event, 0) == kCudaSuccess)
      << "cudaStreamWaitEvent succeeds";
  const std::string stream_line = FindRecord(
      nanochat_sim_log(), "cudaStreamCreateWithFlags", {"\"flags\":1"});
  EXPECT_TRUE(!stream_line.empty()) << "the stream creation records its flags";
  const std::string event_line = FindRecord(
      nanochat_sim_log(), "cudaEventCreateWithFlags", {"\"flags\":2"});
  EXPECT_TRUE(!event_line.empty()) << "the event creation records its flags";
  const std::string wait_line = FindRecord(
      nanochat_sim_log(), "cudaStreamWaitEvent", {"\"verdict\":\"ok\""});
  EXPECT_TRUE(!wait_line.empty()) << "the stream wait is recorded";
  EXPECT_TRUE(cudaStreamCreateWithFlags(nullptr, 0) != kCudaSuccess)
      << "a null stream out-pointer is rejected";
  EXPECT_TRUE(cudaEventCreateWithFlags(nullptr, 0) != kCudaSuccess)
      << "a null event out-pointer is rejected";
  EXPECT_TRUE(cudaEventDestroy(event) == kCudaSuccess);
  EXPECT_TRUE(cudaStreamDestroy(stream) == kCudaSuccess);
}

TEST(CudaSimTest, AllocationBounds) {
  // Freeing an untracked pointer is an error, not a crash.
  int on_the_stack = 0;
  EXPECT_TRUE(cudaFree(&on_the_stack) != kCudaSuccess)
      << "freeing an untracked pointer is rejected";

  // A memset outside a live allocation is rejected, not silently applied. The
  // stack range is not tracked.
  int host_buffer[8] = {};
  EXPECT_TRUE(cudaMemset(host_buffer, 0, sizeof(host_buffer)) != kCudaSuccess)
      << "a memset outside a live allocation is rejected";
}

TEST(CudaSimTest, HandleOrder) {
  // A cuBLAS call before any create is rejected (the mock only accepts a live
  // handle), and a destroyed handle is not reused: `gemm.cu` creates the handle
  // lazily, so the null-handle case is its first call.
  float alpha = 1.0f;
  float beta = 0.0f;
  float a = 0.0f;
  float b = 0.0f;
  float c = 0.0f;
  const int before = nanochat_sim_record_count();
  EXPECT_TRUE(cublasGemmStridedBatchedEx(
                  nullptr, kCublasOpN, kCublasOpN, 1, 1, 1, &alpha, &a,
                  kCudaR32F, 4, 0, &b, kCudaR32F, 4, 0, &beta, &c, kCudaR32F, 4,
                  0, 1, kCublasCompute32F,
                  kCublasGemmDefaultTensorOp) != kCublasStatusSuccess)
      << "a cuBLAS call before cublasCreate_v2 is rejected";
  EXPECT_TRUE(cublasGemmEx(nullptr, kCublasOpN, kCublasOpN, 1, 1, 1, &alpha, &a,
                           kCudaR32F, 4, &b, kCudaR32F, 4, &beta, &c, kCudaR32F,
                           4, kCublasCompute32F,
                           kCublasGemmDefault) != kCublasStatusSuccess)
      << "a single-batch cuBLAS call before cublasCreate_v2 is rejected";
  EXPECT_TRUE(nanochat_sim_record_count() > before)
      << "the rejection is recorded";

  cublasHandle_t handle = nullptr;
  EXPECT_TRUE(cublasCreate_v2(&handle) == kCublasStatusSuccess)
      << "cublasCreate_v2 succeeds";
  EXPECT_TRUE(handle != nullptr) << "cublasCreate_v2 writes a non-null handle";
  EXPECT_TRUE(cublasDestroy(handle) == kCublasStatusSuccess)
      << "cublasDestroy succeeds";
  EXPECT_TRUE(cublasGemmStridedBatchedEx(
                  handle, kCublasOpN, kCublasOpN, 1, 1, 1, &alpha, &a,
                  kCudaR32F, 4, 0, &b, kCudaR32F, 4, 0, &beta, &c, kCudaR32F, 4,
                  0, 1, kCublasCompute32F,
                  kCublasGemmDefaultTensorOp) != kCublasStatusSuccess)
      << "a destroyed handle is not reused";
  EXPECT_TRUE(cublasGemmEx(handle, kCublasOpN, kCublasOpN, 1, 1, 1, &alpha, &a,
                           kCudaR32F, 4, &b, kCudaR32F, 4, &beta, &c, kCudaR32F,
                           4, kCublasCompute32F,
                           kCublasGemmDefault) != kCublasStatusSuccess)
      << "a destroyed handle is not reused by cublasGemmEx";
}

// The tensor-core compute-type rule: a GEMM on a tensor-core profile must
// accumulate in fp32, so `CUBLAS_COMPUTE_16F` -- the pre-tensor-core compute
// type -- is rejected.
TEST(CudaSimTest, TensorCoreComputeTypeRule) {
  cublasHandle_t handle = nullptr;
  EXPECT_TRUE(cublasCreate_v2(&handle) == kCublasStatusSuccess)
      << "cublasCreate_v2 succeeds";
  const float alpha = 1.0f;
  const float beta = 0.0f;
  float a = 0.0f;
  float b = 0.0f;
  float c = 0.0f;
  const int before = nanochat_sim_record_count();
  EXPECT_TRUE(cublasGemmStridedBatchedEx(
                  handle, kCublasOpN, kCublasOpN, 8, 8, 8, &alpha, &a,
                  kCudaR32F, 8, 64, &b, kCudaR32F, 8, 64, &beta, &c, kCudaR32F,
                  8, 64, 2, kCublasCompute16F,
                  kCublasGemmDefault) != kCublasStatusSuccess)
      << "CUBLAS_COMPUTE_16F is rejected on a tensor-core profile";
  EXPECT_TRUE(nanochat_sim_record_count() > before)
      << "the rejection is recorded";
  const int after_batched = nanochat_sim_record_count();
  EXPECT_TRUE(cublasGemmEx(handle, kCublasOpN, kCublasOpN, 8, 8, 8, &alpha, &a,
                           kCudaR32F, 8, &b, kCudaR32F, 8, &beta, &c, kCudaR32F,
                           8, kCublasCompute16F,
                           kCublasGemmDefault) != kCublasStatusSuccess)
      << "CUBLAS_COMPUTE_16F is rejected by cublasGemmEx too";
  EXPECT_TRUE(nanochat_sim_record_count() > after_batched)
      << "the single-batch rejection is recorded";
  EXPECT_TRUE(cublasDestroy(handle) == kCublasStatusSuccess)
      << "cublasDestroy succeeds";
}

// A representative sequence: an allocation, a launch, and a GEMM under the
// simulated profile, all of which the invariant checks above then read.
void DriveTheBackend() {
  void* device_buffer = nullptr;
  EXPECT_TRUE(cudaMalloc(&device_buffer, 4096) == kCudaSuccess)
      << "cudaMalloc succeeds";
  EXPECT_TRUE(device_buffer != nullptr) << "cudaMalloc returns memory";
  const std::vector<float> host(16, 1.5f);
  EXPECT_TRUE(cudaMemcpy(device_buffer, host.data(), 16 * sizeof(float),
                         kCudaMemcpyHostToDevice) == kCudaSuccess)
      << "the host-to-device copy succeeds";
  EXPECT_TRUE(cudaMemset(device_buffer, 0, 16 * sizeof(float)) == kCudaSuccess)
      << "cudaMemset succeeds";

  cudaDevicePropPrefix prop;
  EXPECT_TRUE(cudaGetDeviceProperties_v2(&prop, 0) == kCudaSuccess)
      << "cudaGetDeviceProperties_v2 succeeds";
  EXPECT_TRUE(std::string(prop.name) == "h100")
      << "the fabricated property names the profile";
  EXPECT_TRUE(prop.major == 9 && prop.minor == 0)
      << "the fabricated property reports compute capability 9.0";
  int device = -1;
  EXPECT_TRUE(cudaGetDevice(&device) == kCudaSuccess && device == 0)
      << "cudaGetDevice reports device 0";

  const void* func = reinterpret_cast<const void*>(&DummyKernel);
  EXPECT_TRUE(cudaLaunchKernel(func, dim3(4), dim3(64), nullptr, 0, nullptr) ==
              kCudaSuccess)
      << "an in-limits launch succeeds";

  cublasHandle_t handle = nullptr;
  EXPECT_TRUE(cublasCreate_v2(&handle) == kCublasStatusSuccess)
      << "cublasCreate_v2 succeeds";
  const float alpha = 1.0f;
  const float beta = 0.0f;
  EXPECT_TRUE(cublasGemmStridedBatchedEx(
                  handle, kCublasOpN, kCublasOpN, 8, 8, 8, &alpha,
                  device_buffer, kCudaR32F, 8, 64, device_buffer, kCudaR32F, 8,
                  64, &beta, device_buffer, kCudaR32F, 8, 64, 2,
                  kCublasCompute32F,
                  kCublasGemmDefaultTensorOp) == kCublasStatusSuccess)
      << "the tensor-core GEMM is accepted";
  // The single-batch form the bf16 mixed path uses (`gemm.cu` routes a
  // one-batch GEMM whose operands are not all fp32 here), so invariant 8 covers
  // both entry points.
  EXPECT_TRUE(cublasGemmEx(handle, kCublasOpN, kCublasOpN, 8, 8, 8, &alpha,
                           device_buffer, kCudaR16F, 8, device_buffer,
                           kCudaR16F, 8, &beta, device_buffer, kCudaR32F, 8,
                           kCublasCompute32F,
                           kCublasGemmDefault) == kCublasStatusSuccess)
      << "the single-batch mixed GEMM is accepted";
  EXPECT_TRUE(cublasDestroy(handle) == kCublasStatusSuccess)
      << "cublasDestroy succeeds";

  EXPECT_TRUE(cudaFree(device_buffer) == kCudaSuccess) << "cudaFree succeeds";
  EXPECT_TRUE(cudaDeviceSynchronize() == kCudaSuccess)
      << "cudaDeviceSynchronize succeeds";
  EXPECT_TRUE(cudaGetLastError() == kCudaSuccess)
      << "cudaGetLastError is clear";
}

}  // namespace

// A run that simulates a different profile must produce a canary naming that
// profile. This exercises the negative canary case: the log-scan checks accept
// only the profile named by `NANOCHAT_PROFILE`. It resets the log, so it
// runs last.
// The leading-dimension rule, as a negative case: `op(A)` is `m x k`, so a
// stored operand whose `lda` is below its row count is a transposed read that
// no value can reveal. The mock records the refusal and answers a failure,
// which is what a driver sees.
TEST(CudaSimTest, LeadingDimensionRule) {
  cublasHandle_t handle = nullptr;
  ASSERT_TRUE(cublasCreate_v2(&handle) == kCublasStatusSuccess)
      << "cublasCreate_v2 succeeds";
  const float alpha = 1.0f;
  const float beta = 0.0f;
  float a[16] = {};
  float b[16] = {};
  float c[16] = {};
  const int before = nanochat_sim_record_count();
  const cublasStatus_t status = cublasGemmEx(
      handle, kCublasOpN, kCublasOpN, 4, 4, 4, &alpha, a, kCudaR32F,
      2 /* below the four rows of op(A) */, b, kCudaR32F, 4, &beta, c,
      kCudaR32F, 4, kCublasCompute32F, kCublasGemmDefault);
  EXPECT_TRUE(status != kCublasStatusSuccess)
      << "a leading dimension below the operand row is refused";
  EXPECT_TRUE(nanochat_sim_record_count() > before)
      << "the refusal is recorded";
  const std::string line =
      FindRecord(nanochat_sim_log(), "cublasGemmEx",
                 {"leading dimension below the operand row"});
  EXPECT_TRUE(!line.empty()) << line;
  EXPECT_TRUE(cublasDestroy(handle) == kCublasStatusSuccess);
}

// The fp8 operand rules on a device that declares fp8. A valid call is
// accepted, and each rule rejects one malformed call. The old capability
// refusal is its own test below.
TEST(CudaSimTest, Fp8MatmulRules) {
  cublasLtHandle_t light_handle = nullptr;
  ASSERT_TRUE(cublasLtCreate(&light_handle) == kCublasStatusSuccess)
      << "cublasLtCreate succeeds";
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatrixLayout_t c16_desc = nullptr;
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&a_desc, kCudaR8FE4M3, 16, 64, 64) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&b_desc, kCudaR8FE4M3, 64, 32, 32) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&c_desc, kCudaR32F, 16, 32, 32) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&c16_desc, kCudaR16F, 16, 32, 32) ==
              kCublasStatusSuccess);
  std::vector<std::uint8_t> a_bytes(16 * 64, 0);
  std::vector<std::uint8_t> b_bytes(64 * 32, 0);
  std::vector<float> c_values(16 * 32, 0.0f);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const float scale = 448.0f;
  const float* a_scale = &scale;
  const float* b_scale = &scale;

  cublasLtMatmulDesc_t desc = nullptr;
  ASSERT_TRUE(cublasLtMatmulDescCreate(&desc, kCublasCompute32F, kCudaR32F) ==
              kCublasStatusSuccess)
      << "the fp32 accumulate and scale type is accepted";
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc, kCublasLtDescAScalePointer,
                                             &a_scale, sizeof(a_scale)) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc, kCublasLtDescBScalePointer,
                                             &b_scale, sizeof(b_scale)) ==
              kCublasStatusSuccess);

  const int before = nanochat_sim_record_count();
  EXPECT_TRUE(cublasLtMatmul(light_handle, desc, &alpha, a_bytes.data(), a_desc,
                             b_bytes.data(), b_desc, &beta, c_values.data(),
                             c_desc, c_values.data(), c_desc, nullptr, nullptr,
                             0, nullptr) == kCublasStatusSuccess)
      << "a valid fp8 call is accepted on an fp8 device";
  EXPECT_TRUE(nanochat_sim_record_count() > before);
  std::string line = FindRecord(nanochat_sim_log(), "cublasLtMatmul",
                                {"\"fp8\":true", "\"verdict\":\"ok\""});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  // A non-fp32 compute type.
  cublasLtMatmulDesc_t desc16 = nullptr;
  ASSERT_TRUE(cublasLtMatmulDescCreate(&desc16, kCublasCompute16F, kCudaR32F) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc16, kCublasLtDescAScalePointer,
                                             &a_scale, sizeof(a_scale)) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc16, kCublasLtDescBScalePointer,
                                             &b_scale, sizeof(b_scale)) ==
              kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmul(light_handle, desc16, &alpha, a_bytes.data(),
                             a_desc, b_bytes.data(), b_desc, &beta,
                             c_values.data(), c_desc, c_values.data(), c_desc,
                             nullptr, nullptr, 0,
                             nullptr) != kCublasStatusSuccess)
      << "an fp8 call must accumulate in fp32";
  line = FindRecord(
      nanochat_sim_log(), "cublasLtMatmul",
      {"\"fp8\":true", "fp8 call must accumulate with CUBLAS_COMPUTE_32F"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  // A non-fp32 output layout.
  EXPECT_TRUE(cublasLtMatmul(light_handle, desc, &alpha, a_bytes.data(), a_desc,
                             b_bytes.data(), b_desc, &beta, c_values.data(),
                             c16_desc, c_values.data(), c16_desc, nullptr,
                             nullptr, 0, nullptr) != kCublasStatusSuccess)
      << "an fp8 call must write an fp32 accumulator";
  line =
      FindRecord(nanochat_sim_log(), "cublasLtMatmul",
                 {"\"fp8\":true", "fp8 call must write an fp32 accumulator"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  // Missing scale pointers.
  cublasLtMatmulDesc_t desc_missing = nullptr;
  ASSERT_TRUE(cublasLtMatmulDescCreate(&desc_missing, kCublasCompute32F,
                                       kCudaR32F) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmul(light_handle, desc_missing, &alpha, a_bytes.data(),
                             a_desc, b_bytes.data(), b_desc, &beta,
                             c_values.data(), c_desc, c_values.data(), c_desc,
                             nullptr, nullptr, 0,
                             nullptr) != kCublasStatusSuccess)
      << "an fp8 call needs both scale pointers";
  line = FindRecord(nanochat_sim_log(), "cublasLtMatmul",
                    {"\"fp8\":true", "fp8 call is missing a scale pointer"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  // A non-positive scale.
  const float zero_scale = 0.0f;
  const float* zero_scale_ptr = &zero_scale;
  cublasLtMatmulDesc_t desc_bad_scale = nullptr;
  ASSERT_TRUE(cublasLtMatmulDescCreate(&desc_bad_scale, kCublasCompute32F,
                                       kCudaR32F) == kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(
                  desc_bad_scale, kCublasLtDescAScalePointer, &zero_scale_ptr,
                  sizeof(zero_scale_ptr)) == kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(
                  desc_bad_scale, kCublasLtDescBScalePointer, &b_scale,
                  sizeof(b_scale)) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmul(light_handle, desc_bad_scale, &alpha,
                             a_bytes.data(), a_desc, b_bytes.data(), b_desc,
                             &beta, c_values.data(), c_desc, c_values.data(),
                             c_desc, nullptr, nullptr, 0,
                             nullptr) != kCublasStatusSuccess)
      << "an fp8 scale must be finite and positive";
  line = FindRecord(nanochat_sim_log(), "cublasLtMatmul",
                    {"\"fp8\":true", "fp8 scale is not finite and positive"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  // The scale pointer attribute stores a pointer value, not a float value.
  EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, kCublasLtDescAScalePointer,
                                             &scale, sizeof(scale)) !=
              kCublasStatusSuccess)
      << "a float-sized scale attribute is rejected";
  line = FindRecord(nanochat_sim_log(), "cublasLtMatmulDescSetAttribute",
                    {"fp8 scale pointer attribute needs pointer size"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();

  EXPECT_TRUE(cublasLtMatmulDescDestroy(desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmulDescDestroy(desc16) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmulDescDestroy(desc_missing) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatmulDescDestroy(desc_bad_scale) ==
              kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(a_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(b_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(c_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(c16_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtDestroy(light_handle) == kCublasStatusSuccess);
}

// The fp8 capability rule, as a negative case: a profile that declares no fp8
// path refuses the call and records the refusal. `cpu` is the declared device
// without the fp8 bits.
TEST(CudaSimTest, Fp8CallIsRefusedOnProfileWithoutFp8) {
  cublasLtHandle_t light_handle = nullptr;
  ASSERT_TRUE(cublasLtCreate(&light_handle) == kCublasStatusSuccess)
      << "cublasLtCreate succeeds";
  cublasLtMatmulDesc_t desc = nullptr;
  ASSERT_TRUE(cublasLtMatmulDescCreate(&desc, kCublasCompute32F, kCudaR32F) ==
              kCublasStatusSuccess);
  const float scale = 448.0f;
  const float* a_scale = &scale;
  const float* b_scale = &scale;
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc, kCublasLtDescAScalePointer,
                                             &a_scale, sizeof(a_scale)) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatmulDescSetAttribute(desc, kCublasLtDescBScalePointer,
                                             &b_scale, sizeof(b_scale)) ==
              kCublasStatusSuccess);
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&a_desc, kCudaR8FE4M3, 16, 64, 64) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&b_desc, kCudaR8FE4M3, 64, 32, 32) ==
              kCublasStatusSuccess);
  ASSERT_TRUE(cublasLtMatrixLayoutCreate(&c_desc, kCudaR32F, 16, 32, 32) ==
              kCublasStatusSuccess);
  std::vector<std::uint8_t> a_bytes(16 * 64, 0);
  std::vector<std::uint8_t> b_bytes(64 * 32, 0);
  std::vector<float> c_values(16 * 32, 0.0f);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  setenv("NANOCHAT_PROFILE", "cpu", 1);
  const cublasStatus_t status =
      cublasLtMatmul(light_handle, desc, &alpha, a_bytes.data(), a_desc,
                     b_bytes.data(), b_desc, &beta, c_values.data(), c_desc,
                     c_values.data(), c_desc, nullptr, nullptr, 0, nullptr);
  setenv("NANOCHAT_PROFILE", "h100", 1);
  EXPECT_TRUE(status != kCublasStatusSuccess)
      << "an fp8 call on a device that declares no fp8 path is refused";
  const std::string line =
      FindRecord(nanochat_sim_log(), "cublasLtMatmul",
                 {"\"fp8\":true", "fp8 call on a profile without fp8 support"});
  EXPECT_TRUE(!line.empty()) << nanochat_sim_log();
  EXPECT_TRUE(cublasLtMatmulDescDestroy(desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(a_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(b_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtMatrixLayoutDestroy(c_desc) == kCublasStatusSuccess);
  EXPECT_TRUE(cublasLtDestroy(light_handle) == kCublasStatusSuccess);
}

TEST(CudaSimTest, CanaryNegative) {
  setenv("NANOCHAT_PROFILE", "t4", 1);
  nanochat_sim_reset();
  void* pointer = nullptr;
  EXPECT_TRUE(cudaMalloc(&pointer, 64) == kCudaSuccess)
      << "cudaMalloc under the t4 profile";
  EXPECT_TRUE(CanaryNamesProfile(nanochat_sim_log(), "t4"))
      << "the canary names the profile in effect for this run";
  EXPECT_TRUE(!CanaryNamesProfile(nanochat_sim_log(), "h100"))
      << "a canary for h100 is not accepted under t4";
  cudaFree(pointer);
  setenv("NANOCHAT_PROFILE", "h100", 1);
  nanochat_sim_reset();
}

// The profile and the reset must reach every case, so they run once before the
// first one: a global environment runs `SetUp` before any test body. The
// backend pass writes the log every case reads, so it runs first too.
class SimEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    setenv("NANOCHAT_PROFILE", "h100", 1);
    nanochat_sim_reset();
    DriveTheBackend();
    std::printf("cuda sim interposer: %d records\n",
                nanochat_sim_record_count());
  }
};

::testing::Environment* const kSimEnvironment =
    ::testing::AddGlobalTestEnvironment(new SimEnvironment);

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
