#ifndef NANOCHAT_SRC_OPS_H_
#define NANOCHAT_SRC_OPS_H_

#include <cmath>
#include <cstdint>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "src/graph/fp8_policy.h"

// Reusable, backend-agnostic graph pieces shared by the training graph
// (`model.cc`) and the inference graphs (`generate.cc`). Every function here is
// a thin, named composition of the frozen kernel seam (`nanochat/kernels.h`);
// none of them knows whether it is running on the CPU reference backend or the
// CUDA backend.
//
// The ops are deliberately value-oriented: they take raw `ComputeType*`
// pointers and plain scalar shapes so the same code drives the train forward,
// the hand-written backward, prefill, and single-token decode. The topology
// (which op runs in which order) lives in `model.cc` and `generate.cc`; this
// header only holds the pieces. md.

namespace nanochat {

// Numeric constants shared by every graph. `kRmsEps` matches
// `torch.finfo(torch.float32).eps`, the default of PyTorch's `F.rms_norm`,
// which is what the oracle fixture was produced with.
constexpr float kRmsEps = 1.1920928955078125e-07f;
constexpr float kLogitSoftcap = 15.0f;
constexpr float kQkScale = 1.2f;
constexpr int kVeGateChannels = 12;
constexpr int kSmearChannels = 24;

// The storage <-> float boundary for the compute type. fp32 is the only
// compute type today, so both directions are the identity.
inline float AsF(ComputeType value) { return value; }

inline ComputeType ToC(float value) { return value; }

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

namespace ops {

// The device form of one scalar argument, for a caller that keeps the value in
// device memory. A plain float converts implicitly, so a caller that holds the
// value passes it unchanged.
inline ScalarArg DevScalar(const float* p) {
  ScalarArg arg;
  arg.dev = p;
  return arg;
}

// ---------------------------------------------------------------------------
// Linear: y = x @ w^T (PyTorch's `nn.Linear` weight layout).
// ---------------------------------------------------------------------------

void LinearForward(const ComputeType* x, const ComputeType* w, ComputeType* y,
                   std::int64_t rows, std::int64_t in, std::int64_t out,
                   bool accumulate = false, const Fp8Scratch* fp8 = nullptr);

void LinearWgrad(const ComputeType* x, const ComputeType* dy, float* dw,
                 std::int64_t rows, std::int64_t in, std::int64_t out,
                 const Fp8Scratch* fp8 = nullptr, bool accumulate = true);

void LinearDgrad(const ComputeType* dy, const ComputeType* w, ComputeType* dx,
                 std::int64_t rows, std::int64_t in, std::int64_t out,
                 bool accumulate = false, const Fp8Scratch* fp8 = nullptr);

// ---------------------------------------------------------------------------
// RMSNorm (no learnable scale).
// ---------------------------------------------------------------------------

void RmsNormForward(std::int64_t rows, std::int64_t dim, float eps,
                    const ComputeType* x, ComputeType* out, float* rstd);

void RmsNormBackward(std::int64_t rows, std::int64_t dim, float eps,
                     const ComputeType* x, const ComputeType* dy,
                     const float* rstd, ComputeType* dx);

// ---------------------------------------------------------------------------
// The training loss, reduced on the device.
// ---------------------------------------------------------------------------

// Adds `sum(losses) / divisor` to `*out`. The per-row losses are fp32 in every
// build, and `kernels::SumFp32` is the fp32 entry, so a bf16 build sums them
// without staging them. `accumulate` is false for the first micro-batch of a
// step, which replaces the previous total.
void LossSumForward(const float* losses, std::int64_t rows,
                    std::int64_t divisor, bool accumulate, float* out);

// ---------------------------------------------------------------------------
// QK-norm + RoPE + scale, in place on the query/key projections. `cos`/`sin`
// are device tables; they point at the first rotary row for this call (the
// decode path offsets them by the KV-cache position).
// ---------------------------------------------------------------------------

void QkPrepForward(int batch, int seq, int num_heads, int num_kv_heads,
                   int head_dim, float eps, float scale, const float* cos,
                   const float* sin, ComputeType* q, ComputeType* k,
                   ComputeType* q_out = nullptr, bool q_head_major = false);

void QkPrepBackward(int batch, int seq, int num_heads, int num_kv_heads,
                    int head_dim, float eps, float scale, const float* cos,
                    const float* sin, const ComputeType* dq,
                    const ComputeType* dk, ComputeType* q, ComputeType* k,
                    bool q_head_major = false);

// ---------------------------------------------------------------------------
// Causal / sliding-window group-query attention. `kv_len == 0` means
// self-attention over `seq`; otherwise the key/value rows may live in a
// KV cache of `kv_len` positions (the decode path).
// ---------------------------------------------------------------------------

struct AttentionShape {
  int batch = 0;
  int seq = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  bool causal = true;
  int window_left = -1;
  int window_right = 0;
  int kv_len = 0;
  float scale = 0.0f;
  // q and dq are `[batch, heads, seq, head_dim]`; the caller sets this only
  // when its QkPrep pass wrote that layout.
  bool q_head_major = false;
  // The key/value layout strides in key/value rows; 0 keeps the contiguous
  // `[batch, kv_len, kv_heads, head_dim]` layout.
  int kv_pos_stride = 0;
  int kv_batch_stride = 0;
};

void AttentionForward(const AttentionShape& shape, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats);

// `out` is the forward output for the same shape and statistics, which the
// query gradient ofreads for `sum(dO * O)`.
void AttentionBackward(const AttentionShape& shape, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* out, ComputeType* dq, ComputeType* dk,
                       ComputeType* dv);

// ---------------------------------------------------------------------------
// ResFormer value residual, expressed as a composition (docs/model-and-device-
// bringup.md section 7.4): a GEMM for the gate dot, the pointwise family for
// the sigmoid (`kGateMul` with a unit operand), the gate factor (`kScale`) and
// the per-head broadcast (`kRowScale`), and the caller's accumulating
// projection for the addition.
//
// `ValueGateForward` computes and saves the gate only: `gate_out[row, kvh] =
// m * sigmoid(dot(h[row,:kVeGateChannels], gate_w[kvh,:]))`. `ValueGateApply`
// writes `v = gate * ve` into the value rows, and the caller accumulates the
// value projection on top of it, so the addition costs no second full-size
// buffer. The gate is a saved slot: the backward reads it rather than
// recomputing it (`docs/contract.md`, the kinds table), so a fused override
// that saves a differently-rounded gate fails the same fixture.
//
// The `value_gate` fused family is the seam's own `kernels::ValueGateForward`
// and `kernels::ValueGateBackward`, which do both operations in one kernel. The
// block forward zeroes the value rows and calls it, so the gate lands there
// before the projection accumulates. One rounding separates the two paths: the
// fused kernel multiplies by the float gate, the composition by the saved one.
// The composition's two gate passes are below the traffic floor of
// `nanochat/pointwise_class.h`, so a device runs this composition only through
// the family.
// ---------------------------------------------------------------------------

void ValueGateForward(std::int64_t rows, int hidden, int num_kv_heads,
                      const ComputeType* h, const ComputeType* gate_w,
                      ComputeType* gate_out);

void ValueGateApply(std::int64_t rows, int num_kv_heads, int head_dim,
                    const ComputeType* gate, const ComputeType* ve,
                    ComputeType* v);

void ValueGateBackward(std::int64_t rows, int hidden, int num_kv_heads,
                       int head_dim, const ComputeType* h,
                       const ComputeType* ve, const ComputeType* gate_w,
                       const ComputeType* gate, const ComputeType* dv,
                       float* gate_w_grad, ComputeType* dh, ComputeType* dve);

// ---------------------------------------------------------------------------
// relu^2 MLP: `out = x_mid + c_proj(relu^2(c_fc(h)))`. `scratch` receives the
// c_proj output before the residual is added.
// ---------------------------------------------------------------------------

void MlpForward(const ComputeType* h, const ComputeType* c_fc,
                const ComputeType* c_proj, std::int64_t rows,
                std::int64_t hidden, std::int64_t mlp_dim, ComputeType* pre_act,
                ComputeType* act, ComputeType* scratch,
                const ComputeType* x_mid, ComputeType* out,
                const Fp8Scratch* fp8_fc = nullptr,
                const Fp8Scratch* fp8_cproj = nullptr);

void MlpBackward(const ComputeType* h, const ComputeType* c_fc,
                 const ComputeType* c_proj, const ComputeType* pre_act,
                 const ComputeType* act, const ComputeType* dout,
                 std::int64_t rows, std::int64_t hidden, std::int64_t mlp_dim,
                 float* c_fc_grad, float* c_proj_grad, ComputeType* dh,
                 ComputeType* dact, ComputeType* dpre,
                 const Fp8Scratch* fp8_fc = nullptr,
                 const Fp8Scratch* fp8_cproj = nullptr, bool accumulate = true);

// ---------------------------------------------------------------------------
// Smear: mix the previous token's normalized embedding into the current one
// with a scalar-gated bigram term. Position 0 has no previous token.
// ---------------------------------------------------------------------------

// `lambda` is a `ScalarArg` so a caller that keeps the coefficient in device
// memory hands the kernel a pointer to it (`ops::DevScalar`). A caller that
// holds a plain float passes it unchanged; the conversion is implicit.
void SmearForward(std::int64_t batch, std::int64_t seq, std::int64_t hidden,
                  const ComputeType* emb_norm, const ComputeType* gate_w,
                  ScalarArg lambda, ComputeType* x0, float* sig);

// Decode smear: `rows` slots each read a cached previous embedding in `prev`,
// write `x0` and `sig`, and store the current embedding into `prev_out`.
void SmearDecodeForward(std::int64_t rows, std::int64_t hidden,
                        const ComputeType* emb_norm, const ComputeType* prev,
                        const ComputeType* gate_w, ScalarArg lambda,
                        ComputeType* x0, ComputeType* prev_out, float* sig);

void SmearBackward(std::int64_t batch, std::int64_t seq, std::int64_t hidden,
                   const ComputeType* emb_norm, const ComputeType* gate_w,
                   const float* sig, ScalarArg lambda, const ComputeType* d_x0,
                   float* gate_w_grad, float* lambda_grad, ComputeType* de);

void SmearNormBackward(std::int64_t batch, std::int64_t seq,
                       std::int64_t hidden, float eps,
                       const ComputeType* emb_raw, const ComputeType* emb_norm,
                       const ComputeType* gate_w, const float* sig,
                       const float* rstd, ScalarArg lambda,
                       const ComputeType* d_x0, float* gate_w_grad,
                       float* lambda_grad, ComputeType* demb);

// ---------------------------------------------------------------------------
// Backout: subtract a scaled mid-layer residual before the final norm.
// ---------------------------------------------------------------------------

// `neg_lambda` is `-backout_lambda`, not the coefficient itself. Both legs
// multiply by the negated value: `x_final_pre = x + neg_lambda * x_backout` and
// `dbackout = neg_lambda * d_pre`. The pointwise family has no negation code,
// so a caller that holds the coefficient in device memory keeps the negated
// copy beside it; a caller that holds a plain float passes `-lambda`.
void BackoutForward(const ComputeType* x, const ComputeType* x_backout,
                    ScalarArg neg_lambda, ComputeType* out, std::int64_t n);

void BackoutBackward(const ComputeType* d_pre, const ComputeType* x_backout,
                     ScalarArg neg_lambda, ComputeType* dbackout,
                     float* lambda_grad, std::int64_t n);

// ---------------------------------------------------------------------------
// Classifier: the loss composition. Logit softcap, cross-entropy over the
// unpadded vocabulary, the ignore index, and the optional per-row weight, all
// built from `Pointwise` (kSoftcap, kExp, kScale, kRowScale), `RowReduce`
// (kMax, kSum, kLogSumExp) and `Embedding` (the per-row target gather).
//
// The per-row weight has two forms, one per implementation. `row_scale` is the
// *host* array of `rows` entries, and it is what the composition reads: the
// composition multiplies row `r` by `row_scale[r]` in host code, so it needs no
// device buffer. `row_scale_dev` is the same array on the device, and it is
// what the fused family reads. The fused backward loads one entry per row in
// device code, so a host pointer there is an illegal memory access.
//
// The composition is the definition; the fused `ClassifierForward` /
// `ClassifierBackward` families remain an override behind their capability bit,
// and `ops.cc` calls the fused family on a device that advertises it. A call
// that carries the host array alone therefore stays on the composition.
// ---------------------------------------------------------------------------

struct ClassifierShape {
  int rows = 0;
  int vocab_size = 0;
  int padded_vocab_size = 0;
  float softcap = kLogitSoftcap;
  int ignore_index = -1;
  const float* row_scale = nullptr;  // host array of `rows` weights, or null
  const float* row_scale_dev =
      nullptr;  // the same array on the device, or null
  // Optional per-row softmax statistics of the same logits: `2 * rows` floats,
  // written by the forward and read by the backward, so the fused family reads
  // the logits once in the backward instead of three times. A null pointer
  // rebuilds them, which is the composition's path and the evaluation path.
  float* stats = nullptr;
  // The loss normalization the fused backward folds into its write. One asks
  // for no fold, so the caller scales the buffer itself.
  float dlogit_scale = 1.0f;
};

void ClassifierForward(const ClassifierShape& shape, const ComputeType* logits,
                       const int* targets, float* losses);

// Returns true when the call folded `dlogit_scale` into the gradient write, so
// the caller must not scale `dlogits` again. It returns false on the
// composition path, which has no place to fold the constant. A requested
// `stats` does not change the result: the composition ignores it, and the fused
// family is the only reader.
bool ClassifierBackward(const ClassifierShape& shape, const ComputeType* logits,
                        const int* targets, ComputeType* dlogits);

// ---------------------------------------------------------------------------
// The global gradient norm: the sum of squares of every gradient span, the
// norm, and the clip scale, all on the device through `kernels::GradNorm`. That
// entry is fp32 by contract and the persistent gradients are fp32 in every
// build, so one call serves both precisions and no gradient span leaves the
// device.
//
// `docs/contract.md`, what is not a bit, records that `grad_norm` has no
// override bit, so this call is the implementation and no fused family stands
// behind it.
//
// `grads` and `counts` are device arrays of `num_spans` entries.
// ---------------------------------------------------------------------------

void GradNormForward(const float* const* grads, const int* counts,
                     int num_spans, float clip, float* out_norm,
                     float* out_scale);

// ---------------------------------------------------------------------------
// A full transformer block (residual blend -> attention -> MLP). `BlockForward`
// is the only place the block topology is written down; both the training
// forward and the inference graphs call it.
// ---------------------------------------------------------------------------

struct BlockShape {
  int batch = 0;
  int seq = 0;
  int hidden = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float rms_eps = kRmsEps;
  float qk_scale = kQkScale;
  int window_left = -1;
  int window_right = 0;
  int kv_len = 0;           // 0 => self-attention over `seq`
  float attn_scale = 0.0f;  // <= 0 => 1/sqrt(head_dim)
  bool causal = true;
  // The attention key/value strides, carried to `AttentionShape`.
  int attn_kv_pos_stride = 0;
  int attn_kv_batch_stride = 0;
};

// Parameter views for one block.
struct BlockWeights {
  const ComputeType* c_q = nullptr;
  const ComputeType* c_k = nullptr;
  const ComputeType* c_v = nullptr;
  const ComputeType* c_proj_attn = nullptr;
  const ComputeType* ve_gate = nullptr;       // nullable
  const ComputeType* value_embeds = nullptr;  // nullable
  const ComputeType* c_fc = nullptr;
  const ComputeType* c_proj_mlp = nullptr;
  bool has_ve = false;
};

// Activation slots for one block. Forward-only callers may leave `q_pre`,
// `k_pre`, and the `*_grad` views null.
struct BlockActivations {
  ComputeType* xr = nullptr;
  ComputeType* h = nullptr;
  float* rstd1 = nullptr;
  ComputeType* q_pre = nullptr;  // saved pre-QkPrep query (backward only)
  ComputeType* k_pre = nullptr;  // saved pre-QkPrep key (backward only)
  ComputeType* q_final = nullptr;
  ComputeType* k_final = nullptr;
  ComputeType* ve_values = nullptr;
  ComputeType* ve_gate = nullptr;
  ComputeType* v_final = nullptr;
  float* attn_stats = nullptr;
  ComputeType* attn_out = nullptr;
  ComputeType* x_mid = nullptr;
  ComputeType* h2 = nullptr;
  float* rstd2 = nullptr;
  ComputeType* pre_act = nullptr;
  ComputeType* act = nullptr;
  ComputeType* x_out = nullptr;
  ComputeType* scratch_a = nullptr;
  ComputeType* scratch_b = nullptr;
  // The fp8 operands for the eligible matmuls. Empty in a dense build or on
  // the evaluation path, so the same block forward serves both.
  mutable Fp8Block fp8;
  // When set, attention reads these key/value rows instead of `k_final`/
  // `v_final` (the inference graphs read the KV cache).
  const ComputeType* attn_k = nullptr;
  const ComputeType* attn_v = nullptr;
  // When set, the freshly computed key/value rows are appended to the cache at
  // `cache_offset` before attention runs. This is how prefill/decode fill the
  // cache while reusing the same block forward.
  ComputeType* cache_k = nullptr;
  ComputeType* cache_v = nullptr;
  int cache_offset = 0;
};

// Parameter gradient views for one block.
struct BlockGrads {
  float* c_q_grad = nullptr;
  float* c_k_grad = nullptr;
  float* c_v_grad = nullptr;
  float* c_proj_attn_grad = nullptr;
  float* ve_gate_grad = nullptr;       // nullable
  float* value_embeds_grad = nullptr;  // nullable
  float* c_fc_grad = nullptr;
  float* c_proj_mlp_grad = nullptr;
};

// Backward-only scratch for one block.
struct BlockScratch {
  ComputeType* dq = nullptr;
  ComputeType* dk = nullptr;
  ComputeType* dv = nullptr;
  ComputeType* dh = nullptr;
  ComputeType* dxr = nullptr;
  ComputeType* dx_mid = nullptr;
  ComputeType* dh2 = nullptr;
  ComputeType* dy_attn = nullptr;
  ComputeType* dact = nullptr;
  ComputeType* dpre = nullptr;
  ComputeType* dve = nullptr;
};

// Runs one block forward: `x` and `x0` are the current residual stream and the
// smeared embedding. The `resid`/`x0_lambda` scalars blend them.
void BlockForward(const BlockShape& shape, const BlockWeights& weights,
                  const BlockActivations& acts, const int* tokens,
                  const float* cos, const float* sin, const ComputeType* x,
                  const ComputeType* x0, ScalarArg resid, ScalarArg x0_lambda);

// Runs one block backward and accumulates into `x0_acc`. `dout` is the
// upstream gradient; `dx_in` receives the gradient w.r.t. the block input.
void BlockBackward(const BlockShape& shape, const BlockWeights& weights,
                   const BlockActivations& acts, const BlockGrads& grads,
                   const BlockScratch& scratch, const int* tokens,
                   const float* cos, const float* sin, ScalarArg resid,
                   ScalarArg x0_lambda, const ComputeType* x_in,
                   const ComputeType* x0, const ComputeType* dout,
                   ComputeType* dx_in, ComputeType* x0_acc, float* resid_grad,
                   float* x0_lambda_grad, bool accumulate = true);

// Single-token decode runs one token through the inference graph. Its
// pointwise passes cannot grow to the traffic floor because the decode shape
// is one row, and refusing them would stop every generated token on a device.
// The exemption applies only to that decode step (`num_tokens == 1`); a
// training or prefill pass above the floor still enforces the rule.
class PointwiseFloorExemption {
 public:
  explicit PointwiseFloorExemption(bool active);
  ~PointwiseFloorExemption();
  PointwiseFloorExemption(const PointwiseFloorExemption&) = delete;
  PointwiseFloorExemption& operator=(const PointwiseFloorExemption&) = delete;

 private:
  bool active_;
};

}  // namespace ops
}  // namespace nanochat

#endif  // NANOCHAT_SRC_OPS_H_
