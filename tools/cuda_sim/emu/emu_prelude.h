#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PRELUDE_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PRELUDE_H_

// The force-include every emulated translation unit compiles with. Two things
// happen here, and nothing else:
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
#define QuantizeFp8Both EmuQuantizeFp8Both
#define ValueGateForward EmuValueGateForward
#define ValueGateBackward EmuValueGateBackward
#define AttentionForward EmuAttentionForward
#define AttentionBackward EmuAttentionBackward
#define QkPrepForward EmuQkPrepForward
#define QkPrepBackward EmuQkPrepBackward
#define ClassifierForward EmuClassifierForward
#define ClassifierBackward EmuClassifierBackward
#define SampleTokens EmuSampleTokens
#define EmbeddingForward EmuEmbeddingForward
#define EmbeddingBackward EmuEmbeddingBackward
#define AdamWUpdate EmuAdamWUpdate
#define RowReduce EmuRowReduce
#define SpanReduce EmuSpanReduce
#define GradNorm EmuGradNorm
#define ScalarDot EmuScalarDot
#define SumFp32 EmuSumFp32
#define SmearForward EmuSmearForward
#define SmearDecodeForward EmuSmearDecodeForward
#define SmearBackward EmuSmearBackward
#define SmearNormBackward EmuSmearNormBackward
// The fused Muon path (`backends/cuda/kernels/muon_fused.cu`). Its entry is the
// one the seam keeps, so it is renamed like the seam entries above: a
// simulator suite can call `EmuMuonFusedUpdate` and compare it with the CPU
// backend's `MuonUpdate` in the same binary. The sizing helpers that entry is
// called with (`MuonFusedWorkspaceElements`, `MuonFusedScratchFloats`,
// `MuonFusedPartialDoubles`) keep their names: no other backend defines them.
#define MuonFusedUpdate EmuMuonFusedUpdate
// The seam's own Muon entry (`backends/cuda/kernels/muon.cu`), which dispatches
// between the multi-launch path and the fused one. Renamed like the seam
// entries, so the emulated backend serves `MuonUpdate` from the device source
// and a simulator suite can compare it with the reference in one binary.
#define MuonUpdate EmuMuonUpdate
// The optimizer stage of one step, which states the AdamW half and the Muon
// half in one call (`backends/cuda/kernels/optimizer_stage.cu`). Renamed
// like the two entries it stands for, so the emulated backend serves it from
// the device source.
#define OptimizerStage EmuOptimizerStage
// The warpgroup GEMM tile's launcher (`backends/cuda/gemm/gemm_wgmma.cu`). The
// seam keeps its one `Gemm` entry point and this launcher is backend-internal,
// so it is renamed like the seam entries: a simulator test calls
// `EmuLaunchGemmWgmma` and compares it with a host reference in one binary.
#define LaunchGemmWgmma EmuLaunchGemmWgmma
#define LaunchGemmWgmmaToFp32 EmuLaunchGemmWgmmaToFp32
#define LaunchSmallDecodeGemm EmuLaunchSmallDecodeGemm
// The Hopper attention forward tile's launcher (`attention_hopper.cu`). The
// seam keeps its one `AttentionForward` entry point, and the dispatch calls
// this backend-internal launcher. So it is renamed like the GEMM tile's pair: a
// simulator test calls `EmuLaunchHopperAttention` and compares the tile with a
// host reference in one binary. An emulated `attention.cu` reaches the tile's
// stand-in by this name as well, so `:emulated_attention_hopper_absent`
// compiles that stand-in with this prelude and the call still resolves.
#define LaunchHopperAttention EmuLaunchHopperAttention
// The Hopper attention backward's launcher (`attention_hopper_bwd.cu`), on the
// same terms: the seam keeps its one `AttentionBackward` entry point, and this
// backend-internal launcher is renamed so a simulator test can call the two
// kernels beside the host reference in one binary.
#define LaunchHopperAttentionBackward EmuLaunchHopperAttentionBackward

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
