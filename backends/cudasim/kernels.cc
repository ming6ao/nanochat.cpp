// The emulated backend: the seam, served from the device sources.
//
// Every entry point is one forward. Three entries hand a matrix multiply to the
// reference, because the emulated library declares no General Matrix Multiply,
// and five memory entries come from the engine's host runtime, which
// `//tools/cuda_sim/emu:emu_runtime` supplies. The rest reach an emulated
// device source: the same `.cu` file the CUDA backend compiles, built by the
// host compiler with `emu_prelude.h` in front of it, and renamed to an `Emu`
// symbol so both definitions can live in one binary.
//
// This file is deliberately a table and not a design. `coverage.json` states
// one row per entry point, `//tools/cuda_sim:coverage_test` binds the ledger to
// the seam and to the emulated exports, and `//backends/cudasim:seam_test` runs
// the reference's own analytic identities against what this file serves.
// `docs/emulation-engine.md` states the design and the delegation rule.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cpu/reference.h"
#include "nanochat/kernels.h"
#include "nanochat/mesh.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace nanochat {
namespace kernels {

// --- Device and memory -----------------------------------------------------
//
// `Alloc`, `Free`, `Memcpy`, `Memset`, and `Synchronize` are the engine's own
// weak definitions in `tools/cuda_sim/emu/emu_runtime.cc`. The memory is the
// host's and the pointers are ordinary host addresses, so the backend serves
// them there and declares nothing here. `GetCaps` is the emulated answer in
// `tools/cuda_sim/emu/emu_caps.cc`: the declaration row that `NANOCHAT_PROFILE`
// names, with device index 0 and no vendor library.

// --- Device and memory copies ---------------------------------------------

void CopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
              std::int64_t dst_stride_bytes, std::int64_t src_stride_bytes) {
  CpuRefCopyRows(dst, src, rows, row_bytes, dst_stride_bytes, src_stride_bytes);
}

// --- Library-backed GEMM ---------------------------------------------------

#ifdef NANOCHAT_CUDASIM_REFERENCE_GEMM
// The explicit reference harness for small-shape tests.
void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c) {
  CpuRefGemm(mode, params, a, b, c);
}

void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c) {
  CpuRefGemmWgrad(params, a, b, c);
}
#else
void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c) {
  if constexpr (kComputeIsBf16) {
    EmuGemm(mode, params, a, b, c);
  } else {
    CpuRefGemm(mode, params, a, b, c);
  }
}

void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c) {
  if constexpr (kComputeIsBf16) {
    EmuGemmWgrad(params, a, b, c);
  } else {
    CpuRefGemmWgrad(params, a, b, c);
  }
}
#endif

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, void* c) {
  CpuRefGemmScaledFp8(mode, params, a, b, c);
}

// --- Scaled fp8 quantization ----------------------------------------------

void QuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                 std::uint8_t* dst, float* dequant) {
  EmuQuantizeFp8(params, src, dst, dequant);
}

void QuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                     std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                     float* dequant) {
  EmuQuantizeFp8Both(params, src, dst_row, dst_transposed, dequant);
}

// --- Norms -----------------------------------------------------------------

void RmsNormForward(const RmsNormParams& params, const ComputeType* x,
                    ComputeType* out, float* rstd) {
  EmuRmsNormForward(params, x, out, rstd);
}

void RmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                     const ComputeType* dy, const float* rstd,
                     ComputeType* dx) {
  EmuRmsNormBackward(params, x, dy, rstd, dx);
}

// --- Query and key preparation --------------------------------------------

void QkPrepForward(const QkPrepParams& params, const float* cos,
                   const float* sin, ComputeType* q, ComputeType* k) {
  EmuQkPrepForward(params, cos, sin, q, k);
}

void QkPrepBackward(const QkPrepParams& params, const float* cos,
                    const float* sin, const ComputeType* dq,
                    const ComputeType* dk, ComputeType* q, ComputeType* k) {
  EmuQkPrepBackward(params, cos, sin, dq, dk, q, k);
}

// --- Attention -------------------------------------------------------------

void AttentionForward(const AttentionParams& params, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats) {
  EmuAttentionForward(params, q, k, v, out, stats);
}

void AttentionBackward(const AttentionParams& params, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* out, ComputeType* dq, ComputeType* dk,
                       ComputeType* dv) {
  EmuAttentionBackward(params, q, k, v, stats, dout, out, dq, dk, dv);
}

// --- Pointwise -------------------------------------------------------------

void PointwiseForward(const PointwiseParams& params, const ComputeType* a,
                      const ComputeType* b, ComputeType* out) {
  EmuPointwiseForward(params, a, b, out);
}

void PointwiseBackward(const PointwiseParams& params, const ComputeType* a,
                       const ComputeType* b, const ComputeType* dy,
                       ComputeType* da, ComputeType* db) {
  EmuPointwiseBackward(params, a, b, dy, da, db);
}

// --- Classifier ------------------------------------------------------------

void ClassifierForward(const ClassifierParams& params,
                       const ComputeType* logits, const int* targets,
                       float* losses, float* stats) {
  EmuClassifierForward(params, logits, targets, losses, stats);
}

void ClassifierBackward(const ClassifierParams& params,
                        const ComputeType* logits, const int* targets,
                        ComputeType* dlogits, const float* stats,
                        float dlogit_scale) {
  EmuClassifierBackward(params, logits, targets, dlogits, stats, dlogit_scale);
}

// --- Embedding -------------------------------------------------------------

void SampleTokens(const SampleTokensParams& params, const ComputeType* logits,
                  const float* quantiles, int* token_ids) {
  EmuSampleTokens(params, logits, quantiles, token_ids);
}

void EmbeddingForward(int tokens, int dim, const int* ids,
                      const ComputeType* table, ComputeType* out) {
  EmuEmbeddingForward(tokens, dim, ids, table, out);
}

void EmbeddingBackward(int tokens, int dim, const int* ids,
                       const ComputeType* dout, float* dtable) {
  EmuEmbeddingBackward(tokens, dim, ids, dout, dtable);
}

// --- Optimizers ------------------------------------------------------------

void AdamWUpdate(int n, const AdamWParams& params, float* master,
                 ComputeType* value, const float* g, float* m, float* v) {
  EmuAdamWUpdate(n, params, master, value, g, m, v);
}

void MuonUpdate(const MuonParams& params, const float* stacked_grads,
                float* stacked_master, ComputeType* stacked_values, float* buf1,
                float* buf2) {
  EmuMuonUpdate(params, stacked_grads, stacked_master, stacked_values, buf1,
                buf2);
}

void OptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                    const MuonGroupArgs* muon, int muon_count) {
  // The device source serves this entry too: one lane, so the two halves run in
  // the order the caller stated them, and the same call on a device overlaps
  // them.
  EmuOptimizerStage(adamw, adamw_count, muon, muon_count);
}

// --- Reductions ------------------------------------------------------------

void RowReduce(const RowReduceParams& params, const ComputeType* a,
               float* out) {
  EmuRowReduce(params, a, out);
}

void SpanReduce(const SpanReduceParams& params, const ComputeType* const* spans,
                const ComputeType* const* other, float* out) {
  EmuSpanReduce(params, spans, other, out);
}

void GradNorm(const float* const* grads, const int* counts, int num_spans,
              float clip, float* out_norm, float* out_scale) {
  EmuGradNorm(grads, counts, num_spans, clip, out_norm, out_scale);
}

void ScalarDot(const ComputeType* a, const ComputeType* b, int n, float* out,
               float scale, bool accumulate) {
  EmuScalarDot(a, b, n, out, scale, accumulate);
}

void SumFp32(const float* src, int n, float* out, double scale,
             bool accumulate) {
  EmuSumFp32(src, n, out, scale, accumulate);
}

// --- Value gate ------------------------------------------------------------

void ValueGateForward(int rows, int hidden, int num_kv_heads, int head_dim,
                      const ComputeType* h, const ComputeType* ve,
                      const ComputeType* gate_w, ComputeType* v,
                      ComputeType* gate_out) {
  EmuValueGateForward(rows, hidden, num_kv_heads, head_dim, h, ve, gate_w, v,
                      gate_out);
}

void ValueGateBackward(int rows, int hidden, int num_kv_heads, int head_dim,
                       const ComputeType* h, const ComputeType* ve,
                       const ComputeType* gate_w, const ComputeType* gate,
                       const ComputeType* dv, float* gate_w_grad,
                       ComputeType* dh, ComputeType* dve) {
  EmuValueGateBackward(rows, hidden, num_kv_heads, head_dim, h, ve, gate_w,
                       gate, dv, gate_w_grad, dh, dve);
}

// --- Smear -----------------------------------------------------------------

void SmearForward(const SmearParams& params, const ComputeType* emb_norm,
                  const ComputeType* gate_w, ComputeType* x0, float* sig) {
  EmuSmearForward(params, emb_norm, gate_w, x0, sig);
}

void SmearDecodeForward(const SmearDecodeParams& params,
                        const ComputeType* emb_norm, const ComputeType* prev,
                        const ComputeType* gate_w, ComputeType* x0,
                        ComputeType* prev_out, float* sig) {
  EmuSmearDecodeForward(params, emb_norm, prev, gate_w, x0, prev_out, sig);
}

void SmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                   const ComputeType* gate_w, const float* sig,
                   const ComputeType* d_x0, float* gate_w_grad,
                   float* lambda_grad, ComputeType* de) {
  EmuSmearBackward(params, emb_norm, gate_w, sig, d_x0, gate_w_grad,
                   lambda_grad, de);
}

void SmearNormBackward(const SmearNormBackwardParams& params,
                       const ComputeType* emb_raw, const ComputeType* emb_norm,
                       const ComputeType* gate_w, const float* sig,
                       const float* rstd, const ComputeType* d_x0,
                       float* gate_w_grad, float* lambda_grad,
                       ComputeType* demb) {
  EmuSmearNormBackward(params, emb_raw, emb_norm, gate_w, sig, rstd, d_x0,
                       gate_w_grad, lambda_grad, demb);
}

}  // namespace kernels

// --- The device mesh -------------------------------------------------------
//
// `src/dist`'s select names this backend as the provider of the two device
// entries (`include/nanochat/mesh.h`). The emulated answer is the reference's:
// one device, index 0, which is what `emu_caps.cc` reports.

std::vector<DeviceInfo> EnumerateDevices() { return CpuRefEnumerateDevices(); }

void SelectDevice(int index) { CpuRefSelectDevice(index); }

}  // namespace nanochat
