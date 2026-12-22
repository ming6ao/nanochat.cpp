#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_KERNELS_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_KERNELS_H_

// The emulated kernel entry points.
//
// `emu_prelude.h` prefixes the seam symbols with `Emu` when it compiles a real
// `backends/cuda/kernels/*.cu` source, so this header is the adapter: it names
// what the emulated translation units export, and it lets a test link the
// emulated device code and the CPU reference side by side and compare them.
//
// The signatures are exactly the seam's. Only the symbol name differs.

#include "backends/cuda/kernels/muon_fused.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// The warpgroup GEMM tile's launcher. Its operands are bf16 and its instruction
// is `sm_90a`, so the emulated unit states bf16 for itself and the host arm of
// `hopper_ops.h` gives the instruction a meaning.
bool EmuLaunchGemmWgmma(const GemmParams& params, const ComputeType* a,
                        const ComputeType* b, ComputeType* c);
bool EmuLaunchGemmWgmmaToFp32(const GemmParams& params, const ComputeType* a,
                              const ComputeType* b, float* c);

// The seam's two GEMM entries, compiled from `backends/cuda/gemm.cu` at bf16.
// The emulated backend routes a device-valid call here; the CPU reference stays
// the comparison oracle and the explicit small-shape harness.
void EmuGemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
             const ComputeType* b, ComputeType* c);
void EmuGemmWgrad(const GemmParams& params, const ComputeType* a,
                  const ComputeType* b, float* c);

// The Hopper attention forward tile's launcher. Its operands are bf16 and its
// instructions are Hopper's, so the emulated unit states bf16 for itself. The
// host arm of `hopper_ops.cuh` gives the tiled copy, the warpgroup product, and
// the handoff a meaning.
void EmuLaunchHopperAttention(const AttentionParams& params,
                              const ComputeType* q, const ComputeType* k,
                              const ComputeType* v, ComputeType* out,
                              float* stats);

// The Hopper attention backward's launcher. `row_dot` is the per-row dot
// product of the forward output and its gradient, which the caller states: the
// emulated unit takes it and never computes it, so a test can hand it the value
// of a double-precision reference.
void EmuLaunchHopperAttentionBackward(
    const AttentionParams& params, const ComputeType* q, const ComputeType* k,
    const ComputeType* v, const float* stats, const ComputeType* dout,
    const float* row_dot, ComputeType* dq, ComputeType* dk, ComputeType* dv,
    const ComputeType* out = nullptr);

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

void EmuQuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                        std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                        float* dequant);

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

void EmuQkPrepForward(const QkPrepParams& params, const float* cos,
                      const float* sin, ComputeType* q, ComputeType* k);

void EmuQkPrepBackward(const QkPrepParams& params, const float* cos,
                       const float* sin, const ComputeType* dq,
                       const ComputeType* dk, ComputeType* q, ComputeType* k);

void EmuClassifierForward(const ClassifierParams& params,
                          const ComputeType* logits, const int* targets,
                          float* losses, float* stats = nullptr);

void EmuClassifierBackward(const ClassifierParams& params,
                           const ComputeType* logits, const int* targets,
                           ComputeType* dlogits, const float* stats = nullptr,
                           float dlogit_scale = 1.0f);

void EmuSampleTokens(const SampleTokensParams& params,
                     const ComputeType* logits, const float* quantiles,
                     int* token_ids);

void EmuEmbeddingForward(int tokens, int dim, const int* ids,
                         const ComputeType* table, ComputeType* out);

void EmuEmbeddingBackward(int tokens, int dim, const int* ids,
                          const ComputeType* dout, float* dtable);

void EmuAdamWUpdate(int n, const AdamWParams& params, float* master,
                    ComputeType* value, const float* g, float* m, float* v);

// The seam's Muon entry (`backends/cuda/kernels/muon.cu`): the momentum, the
// equilibration, the Polar Express products through the batched product, the
// renormalisation, and the NorMuon moments, with the fused path behind the same
// entry by shape. Its one library call, `MuonBatchedGemm`, is the engine's own
// stand-in in `muon_gemm_emu.cc`, which forwards to the seam's `Gemm`.
void EmuMuonUpdate(const MuonParams& params, const float* stacked_grads,
                   float* stacked_master, ComputeType* stacked_values,
                   float* buf1, float* buf2);

// The optimizer stage: both halves of a step in one call. The engine has one
// lane and no schedule to choose, so it runs the AdamW records and then the
// Muon groups, which is the order the caller stated.
void EmuOptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                       const MuonGroupArgs* muon, int muon_count);

void EmuRowReduce(const RowReduceParams& params, const ComputeType* a,
                  float* out);

void EmuSpanReduce(const SpanReduceParams& params,
                   const ComputeType* const* spans,
                   const ComputeType* const* other, float* out);

void EmuGradNorm(const float* const* grads, const int* counts, int num_spans,
                 float clip, float* out_norm, float* out_scale);

void EmuScalarDot(const ComputeType* a, const ComputeType* b, int n, float* out,
                  float scale, bool accumulate);

void EmuSumFp32(const float* src, int n, float* out, double scale,
                bool accumulate);

void EmuSmearForward(const SmearParams& params, const ComputeType* emb_norm,
                     const ComputeType* gate_w, ComputeType* x0, float* sig);

void EmuSmearDecodeForward(const SmearDecodeParams& params,
                           const ComputeType* emb_norm, const ComputeType* prev,
                           const ComputeType* gate_w, ComputeType* x0,
                           ComputeType* prev_out, float* sig);

void EmuSmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                      const ComputeType* gate_w, const float* sig,
                      const ComputeType* d_x0, float* gate_w_grad,
                      float* lambda_grad, ComputeType* de);

void EmuSmearNormBackward(const SmearNormBackwardParams& params,
                          const ComputeType* emb_raw,
                          const ComputeType* emb_norm,
                          const ComputeType* gate_w, const float* sig,
                          const float* rstd, const ComputeType* d_x0,
                          float* gate_w_grad, float* lambda_grad,
                          ComputeType* demb);

// The fused Muon path: the one phase-parameterised device function behind both
// drivers, so the harness that compares it with the CPU reference can reach the
// path `MuonUpdate` selects. The header it comes from is not part of the frozen
// seam, and this declaration is the adapter's own spelling of it, exactly as
// for the families above.
//
// `options.driver` picks the driver. The emulated build answers 0 for
// `cudaDevAttrCooperativeLaunch`, so `kAuto` and `kCooperative` both end up in
// the phase driver here -- one launch per phase execution, which is the only
// driver the block-at-a-time engine can run. The workspace, scratch, and
// partials are the caller's, sized with the helpers in the same header
// (`MuonFusedWorkspaceElements`, `MuonFusedScratchFloats`,
// `MuonFusedPartialDoubles`); only the entry point itself is renamed, so both
// backends can be linked into one binary.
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
