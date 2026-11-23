#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PRELUDE_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PRELUDE_H_

// The force-include every emulated translation unit compiles with
// (docs/simulator.md section 9.1). Two things happen here, and nothing else:
//
//   1. The CUDA runtime stub is installed before the source's own includes, so
//      `backends/cuda/device.h`'s `<cuda_runtime.h>` resolves to the emulation.
//   2. `cuda_backend::Launch` -- the one place a `.cu` file writes the
//      `<<<...>>>` launch syntax, which only nvcc parses -- is replaced by the
//      emulator's launcher. The real `device.h` guards its own definition on
//      `__CUDACC__`, which is not defined for a host compile, so there is no
//      redefinition.
//
// The seam entry points are renamed with an `Emu` prefix. The emulated library
// and the CPU reference therefore define different symbols for the same
// interface, which is what lets `//tests:kernel_emu_test` link both and compare
// the device code against the reference. A `#define` is used rather than a
// namespace rename because the kernel sources name `nanochat::kernels`
// themselves; renaming the namespace would also rename the types in
// `nanochat/tensor.h`, and the two sides would no longer be comparable.

#include "tools/cuda_sim/emu/cuda_emu.h"

// The Hopper interface (`backends/cuda/kernels/hopper_ops.cuh`) selects its arm
// on this symbol, exactly as it selects the device arm on `__CUDA_ARCH__`. An
// emulated translation unit is the only one that defines it, so a kernel body
// reaches the host arm here and the instruction there.
#define NANOCHAT_HOPPER_EMU_ARM 1

#define RmsNormForward EmuRmsNormForward
#define RmsNormBackward EmuRmsNormBackward
#define RmsNormForwardFusedResidual EmuRmsNormForwardFusedResidual
#define RmsNormBackwardFusedResidual EmuRmsNormBackwardFusedResidual
#define PointwiseForward EmuPointwiseForward
#define PointwiseBackward EmuPointwiseBackward
#define QuantizeFp8 EmuQuantizeFp8
#define ValueGateForward EmuValueGateForward
#define ValueGateBackward EmuValueGateBackward
#define AttentionForward EmuAttentionForward
#define AttentionBackward EmuAttentionBackward
// The fused Muon path (`backends/cuda/kernels/muon_fused.cu`). Its entry is the
// one the seam keeps, so it is renamed like the seam entries above: a
// simulator suite can call `EmuMuonFusedUpdate` and compare it with the CPU
// backend's `MuonUpdate` in the same binary. The sizing helpers that entry is
// called with (`MuonFusedWorkspaceElements`, `MuonFusedScratchFloats`,
// `MuonFusedPartialDoubles`) keep their names: no other backend defines them.
#define MuonFusedUpdate EmuMuonFusedUpdate
// The hand GEMM's launcher (`backends/cuda/gemm/gemm_bf16.cu`). The seam keeps
// its one `Gemm` entry point, and this launcher is backend-internal, so it is
// renamed like the seam entries: a simulator test calls `EmuLaunchGemmTile` and
// compares it with a host reference in the same binary
// (docs/tensor-core-gemm-plan.md section A.3).
#define LaunchGemmTile EmuLaunchGemmTile
#define LaunchGemmTileToFp32 EmuLaunchGemmTileToFp32
// The warpgroup GEMM tile's launcher (`backends/cuda/gemm/gemm_wgmma.cu`). The
// seam keeps its one `Gemm` entry point and this launcher is backend-internal,
// so it is renamed like the seam entries: a simulator test calls
// `EmuLaunchGemmWgmma` and compares it with a host reference in one binary.
#define LaunchGemmWgmma EmuLaunchGemmWgmma
#define LaunchGemmWgmmaToFp32 EmuLaunchGemmWgmmaToFp32
// The fp32 shared-memory tile's launcher (`backends/cuda/gemm/gemm_fp32.cu`,
// docs/kernels.md Part 3 section 6 phase 3). It exists only in an fp32 build,
// and the emulator compiles that source at fp32 by construction, so a simulator
// test calls it beside a host reference in one binary.
#define LaunchGemmFp32 EmuLaunchGemmFp32

namespace nanochat {
namespace cuda_backend {

// `backends/cuda/device.h` declares these too. The declarations must match
// exactly; the definitions live in `emu_runtime.cc`.
cudaStream_t Stream();
void CheckCuda(cudaError_t status, const char* what);
void CheckLastError(const char* what);

// The replacement for the real `cuda_backend::Launch`.
template <typename Kernel, typename... Args>
void Launch(Kernel kernel, dim3 grid, dim3 block, std::size_t shared,
            Args... args) {
  ::nanochat::emu::LaunchEmulatedKernel(kernel, grid, block, shared, args...);
}

}  // namespace cuda_backend
}  // namespace nanochat

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PRELUDE_H_
