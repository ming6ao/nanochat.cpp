#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_KERNELS_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_KERNELS_H_

// The emulated kernel entry points (docs/simulator.md section 9).
//
// `emu_prelude.h` prefixes the seam symbols with `Emu` when it compiles a real
// `backends/cuda/kernels/*.cu` source, so this header is the adapter: it names
// what the emulated translation units export, and it lets a test link the
// emulated device code and the CPU reference side by side and compare them.
//
// The signatures are exactly the seam's. Only the symbol name differs.

#include "backends/cuda/gemm/gemm_plan.h"
#include "backends/cuda/kernels/muon_fused.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// The hand GEMM's launcher (docs/tensor-core-gemm-plan.md section A.3). It
// exists only in a bf16 or fp8 build, because the tile's operands are bf16 and
// an fp32 build keeps cuBLAS. The declaration is unconditional and names no
// vendor type, so this header reads in every build.
bool EmuLaunchGemmTile(
    const GemmParams& params, const ComputeType* a, const ComputeType* b,
    ComputeType* c,
    int schedule = nanochat::kernels::gemm_tile::kDefaultSchedule);
bool EmuLaunchGemmTileToFp32(
    const GemmParams& params, const ComputeType* a, const ComputeType* b,
    float* c, int schedule = nanochat::kernels::gemm_tile::kDefaultSchedule);

// The warpgroup GEMM tile's launcher (docs/kernels.md Part 3 section 4). Its
// operands are bf16 and its instruction is `sm_90a`, so the emulated unit
// states bf16 for itself and the host arm of `hopper_ops.h` gives the
// instruction a meaning.
bool EmuLaunchGemmWgmma(const GemmParams& params, const ComputeType* a,
                        const ComputeType* b, ComputeType* c);
bool EmuLaunchGemmWgmmaToFp32(const GemmParams& params, const ComputeType* a,
                              const ComputeType* b, float* c);

// The fp32 shared-memory tile's launcher (docs/kernels.md Part 3 section 6
// phase 3). It exists only in an fp32 build, where the seam's operand is a
// float, so the signature states `float` and not `ComputeType`. The schedule
// has no default here: this header stays free of the tile's plan, which is one
// dependency fewer for every test that reads it.
bool EmuLaunchGemmFp32(const GemmParams& params, const float* a, const float* b,
                       float* c, int schedule);

void EmuRmsNormForward(const RmsNormParams& params, const ComputeType* x,
                       ComputeType* out, float* rstd);

void EmuRmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                        const ComputeType* dy, const float* rstd,
                        ComputeType* dx);

void EmuPointwiseForward(const PointwiseParams& params, const ComputeType* a,
                         const ComputeType* b, ComputeType* out);

void EmuPointwiseBackward(const PointwiseParams& params, const ComputeType* a,
                          const ComputeType* b, const ComputeType* dy,
                          ComputeType* da, ComputeType* db);

void EmuQuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                    std::uint8_t* dst, float* dequant);

void EmuValueGateForward(int rows, int hidden, int num_kv_heads, int head_dim,
                         const ComputeType* h, const ComputeType* ve,
                         const ComputeType* gate_w, ComputeType* v,
                         ComputeType* gate_out);

void EmuValueGateBackward(int rows, int hidden, int num_kv_heads, int head_dim,
                          const ComputeType* h, const ComputeType* ve,
                          const ComputeType* gate_w, const ComputeType* gate,
                          const ComputeType* dv, float* gate_w_grad,
                          ComputeType* dh, ComputeType* dve);

void EmuAttentionForward(const AttentionParams& params, const ComputeType* q,
                         const ComputeType* k, const ComputeType* v,
                         ComputeType* out, float* stats);

void EmuAttentionBackward(const AttentionParams& params, const ComputeType* q,
                          const ComputeType* k, const ComputeType* v,
                          const float* stats, const ComputeType* dout,
                          const ComputeType* out, ComputeType* dq,
                          ComputeType* dk, ComputeType* dv);

// The fused Muon path: the one phase-parameterised device function behind both
// drivers, so the harness that compares it with the CPU reference can reach the
// path `MuonUpdate` selects. The header it comes from is not part of the frozen
// seam, and this declaration is the adapter's own spelling of it, exactly as
// for the families above.
//
// `options.driver` picks the driver. The emulated build answers 0 for
// `cudaDevAttrCooperativeLaunch`, so `kAuto` and `kCooperative` both end up in
// the phase driver here -- one launch per phase execution, which is the only
// driver the block-at-a-time engine can run (docs/kernels.md section
// 8). The workspace, scratch, and partials are the caller's, sized with the
// helpers in the same header (`MuonFusedWorkspaceElements`,
// `MuonFusedScratchFloats`, `MuonFusedPartialDoubles`); only the entry point
// itself is renamed, so both backends can be linked into one binary.
MuonFusedRun EmuMuonFusedUpdate(
    const MuonParams& params, const float* stacked_grads, float* stacked_master,
    ComputeType* stacked_values, float* buf1, float* buf2,
    ComputeType* workspace, float* scratch, double* partials,
    const MuonFusedOptions& options = MuonFusedOptions());

}  // namespace kernels

namespace cuda_kernels {

void EmuRmsNormForwardFusedResidual(const RmsNormParams& params,
                                    const ComputeType* x, ComputeType* residual,
                                    ComputeType* out, float* rstd);

void EmuRmsNormBackwardFusedResidual(const RmsNormParams& params,
                                     const ComputeType* residual,
                                     const float* rstd, const ComputeType* dy,
                                     ComputeType* dx, ComputeType* dresidual);

}  // namespace cuda_kernels
}  // namespace nanochat

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_KERNELS_H_
