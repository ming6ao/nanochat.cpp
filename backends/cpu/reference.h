#ifndef NANOCHAT_BACKENDS_CPU_REFERENCE_H_
#define NANOCHAT_BACKENDS_CPU_REFERENCE_H_

// The reference entry points a second backend calls while it serves the seam.
//
// `backends/cpu/BUILD.bazel` compiles `kernels.cc` twice: once as `:cpu`, which
// defines the seam's names, and once as `:reference`, which compiles the same
// source through `reference_prelude.h` and defines the `CpuRef` names beside
// it. This header is the declaration half of that pair and declares every entry
// point, because the consumer picks: a delegating backend calls the three
// matrix multiplies, and `tests/replay_recorder.cc` forwards the whole seam.
//
// A signature here and the prelude's name must both match the seam. An entry
// this header misses is a link error, and a name the prelude misses is a
// duplicate definition, so the two fail loudly rather than drifting.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/mesh.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// --- Device / memory -------------------------------------------------------

void* CpuRefAlloc(std::size_t bytes);
void CpuRefFree(void* ptr);
void CpuRefMemcpy(void* dst, const void* src, std::size_t bytes, CopyDir dir);
void CpuRefCopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
                    std::int64_t dst_stride_bytes,
                    std::int64_t src_stride_bytes);
void CpuRefMemset(void* ptr, int value, std::size_t bytes);
void CpuRefSynchronize();
Caps CpuRefGetCaps();

// --- Library-backed GEMM ---------------------------------------------------

void CpuRefGemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
                const ComputeType* b, ComputeType* c);

void CpuRefGemmWgrad(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, float* c);

// --- Scaled fp8 ------------------------------------------------------------

void CpuRefQuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                       std::uint8_t* dst, float* dequant);

void CpuRefQuantizeFp8Both(const QuantizeFp8Params& params,
                           const ComputeType* src, std::uint8_t* dst_row,
                           std::uint8_t* dst_transposed, float* dequant);

void CpuRefGemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                         const std::uint8_t* a, const std::uint8_t* b, void* c);

// --- Compute (fwd / bwd) ---------------------------------------------------

void CpuRefRmsNormForward(const RmsNormParams& params, const ComputeType* x,
                          ComputeType* out, float* rstd);

void CpuRefRmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                           const ComputeType* dy, const float* rstd,
                           ComputeType* dx);

void CpuRefQkPrepForward(const QkPrepParams& params, const float* cos,
                         const float* sin, ComputeType* q, ComputeType* k);

void CpuRefQkPrepBackward(const QkPrepParams& params, const float* cos,
                          const float* sin, const ComputeType* dq,
                          const ComputeType* dk, ComputeType* q,
                          ComputeType* k);

void CpuRefAttentionForward(const AttentionParams& params, const ComputeType* q,
                            const ComputeType* k, const ComputeType* v,
                            ComputeType* out, float* stats);

void CpuRefAttentionBackward(const AttentionParams& params,
                             const ComputeType* q, const ComputeType* k,
                             const ComputeType* v, const float* stats,
                             const ComputeType* dout, const ComputeType* out,
                             ComputeType* dq, ComputeType* dk, ComputeType* dv);

void CpuRefPointwiseForward(const PointwiseParams& params, const ComputeType* a,
                            const ComputeType* b, ComputeType* out);

void CpuRefPointwiseBackward(const PointwiseParams& params,
                             const ComputeType* a, const ComputeType* b,
                             const ComputeType* dy, ComputeType* da,
                             ComputeType* db);

void CpuRefClassifierForward(const ClassifierParams& params,
                             const ComputeType* logits, const int* targets,
                             float* losses, float* stats = nullptr);

void CpuRefClassifierBackward(const ClassifierParams& params,
                              const ComputeType* logits, const int* targets,
                              ComputeType* dlogits,
                              const float* stats = nullptr,
                              float dlogit_scale = 1.0f);

void CpuRefSampleTokens(const SampleTokensParams& params,
                        const ComputeType* logits, const float* quantiles,
                        int* token_ids);

void CpuRefEmbeddingForward(int tokens, int dim, const int* ids,
                            const ComputeType* table, ComputeType* out);

void CpuRefEmbeddingBackward(int tokens, int dim, const int* ids,
                             const ComputeType* dout, float* dtable);

void CpuRefAdamWUpdate(int n, const AdamWParams& params, float* master,
                       ComputeType* value, const float* g, float* m, float* v);

void CpuRefMuonUpdate(const MuonParams& params, const float* stacked_grads,
                      float* stacked_master, ComputeType* stacked_values,
                      float* buf1, float* buf2);

void CpuRefOptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                          const MuonGroupArgs* muon, int muon_count);

// --- Reductions ------------------------------------------------------------

void CpuRefRowReduce(const RowReduceParams& params, const ComputeType* a,
                     float* out);

void CpuRefSpanReduce(const SpanReduceParams& params,
                      const ComputeType* const* spans,
                      const ComputeType* const* other, float* out);

void CpuRefGradNorm(const float* const* grads, const int* counts, int num_spans,
                    float clip, float* out_norm, float* out_scale);

void CpuRefScalarDot(const ComputeType* a, const ComputeType* b, int n,
                     float* out, float scale, bool accumulate);

void CpuRefSumFp32(const float* src, int n, float* out, double scale,
                   bool accumulate);

// --- Value gate and smear ---------------------------------------------------

void CpuRefValueGateForward(int rows, int hidden, int num_kv_heads,
                            int head_dim, const ComputeType* h,
                            const ComputeType* ve, const ComputeType* gate_w,
                            ComputeType* v, ComputeType* gate_out);

void CpuRefValueGateBackward(int rows, int hidden, int num_kv_heads,
                             int head_dim, const ComputeType* h,
                             const ComputeType* ve, const ComputeType* gate_w,
                             const ComputeType* gate, const ComputeType* dv,
                             float* gate_w_grad, ComputeType* dh,
                             ComputeType* dve);

void CpuRefSmearForward(const SmearParams& params, const ComputeType* emb_norm,
                        const ComputeType* gate_w, ComputeType* x0, float* sig);

void CpuRefSmearDecodeForward(const SmearDecodeParams& params,
                              const ComputeType* emb_norm,
                              const ComputeType* prev,
                              const ComputeType* gate_w, ComputeType* x0,
                              ComputeType* prev_out, float* sig);

void CpuRefSmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                         const ComputeType* gate_w, const float* sig,
                         const ComputeType* d_x0, float* gate_w_grad,
                         float* lambda_grad, ComputeType* de);

void CpuRefSmearNormBackward(const SmearNormBackwardParams& params,
                             const ComputeType* emb_raw,
                             const ComputeType* emb_norm,
                             const ComputeType* gate_w, const float* sig,
                             const float* rstd, const ComputeType* d_x0,
                             float* gate_w_grad, float* lambda_grad,
                             ComputeType* demb);

}  // namespace kernels

// --- The device mesh -------------------------------------------------------
//
// `include/nanochat/mesh.h` declares these two in `nanochat`, and the backend
// provides them. A delegating backend answers with the reference's: one host
// device, index 0.

std::vector<DeviceInfo> CpuRefEnumerateDevices();
void CpuRefSelectDevice(int index);

}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CPU_REFERENCE_H_
