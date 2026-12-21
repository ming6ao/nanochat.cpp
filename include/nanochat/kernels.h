#ifndef NANOCHAT_KERNELS_H_
#define NANOCHAT_KERNELS_H_

#include <cstddef>
#include <cstdint>

#include "nanochat/tensor.h"

// The backend seam (L1, layers). A backend is complete when every symbol below
// resolves and passes the oracle. This header is closed and vendor-free: it
// never includes a CUDA/HIP header, pointers are always `ComputeType*`, and
// device streams are opaque.
//
// Seam version: 10. The version lives in this header comment rather than in one
// symbol, because a backend
// implements the header as one contract: it is bumped once per change set,
// under the evolution rules in section 18 of the same document, and a bring-up
// pins the number it implements.
//   1  the seam as it stood: the GEMM entry, the scaled fp8 GEMM, the compute
//  families (RmsNorm, QkPrep, Attention, Classifier, Embedding, ValueGate),
//  the two stateful training entries (AdamW, Muon), GradNorm, ScalarDot,
//      and the pointwise pair with a scalar argument list.
//   2  adds `RowReduce` and `SpanReduce`, and replaces the pointwise scalar
//      argument list with `PointwiseParams` plus the kExp, kRsqrt, kLog and
//      kRowScale codes. The reductions are new symbols; the pointwise pair
//      keeps its name and its arithmetic, and the runtime updates those call
//      sites in the same change set.
//   3  adds the kAffine, kSigmoid and kRotatePair pointwise codes and the
//      `cos_table`, `sin_table`, `heads` and `seq` fields of
//      `PointwiseParams`. No entry point
//      moves and no pointer changes type. The three codes exist so the
//      `qk_prep` composition can rotate on the device and so a composition can
//      add a scalar without uploading a constant vector; both were the last
//      host staging in `src/graph/ops.cc`.
//   4  adds `SumFp32` and turns `SmearParams::lambda` into a `ScalarArg`. Both
//      close the last blocking host traffic of a training step: the per-row
//      losses sum on the device, and the smear reads its coefficient where the
//      optimizer writes it. No pointer changes type, no entry point moves, and
//      no composition's arithmetic changes.
//   5  adds `OptimizerStage` and the `AdamWGroupArgs` block it takes, which
//      states both halves of an optimizer step in one call: every AdamW
//      parameter and every Muon group. The two halves share no buffer, so a
//      backend may run them at the same time, and the arithmetic of each half
//      stays `AdamWUpdate`'s and `MuonUpdate`'s. A caller with only a Muon half
//      states no AdamW records, and one with only an AdamW half states no Muon
//      group.
//   6  adds `CopyRows`, the row-strided device copy a batched decode cache
//      compacts with, and the `kv_pos_stride`, `kv_batch_stride`, and
//      `score_stride` fields of `AttentionParams`. The two KV strides let a
//      cache that stores positions and rows in its own order feed attention
//      without a repack, and `score_stride` aligns the score scratch row for
//      the warpgroup GEMM at every context length. No existing entry moves and
//      no pointer changes type.
//   7  adds `SmearNormBackward`, the fused backward of the embedding smear and
//      the following RMSNorm. It reads the saved embedding input, the
//      normalized embedding, the saved gate sigmoid, and the RMSNorm statistic,
//      and writes the embedding gradient directly. The two old entries stay.
//   8  adds the optional layout fields of `QuantizeFp8Params`: `rows`, `cols`,
//      and `layout`. A transposed cast writes the k-major operand the fp8
//      weight gradient and input gradient need, so no staging transpose pass
//      follows the cast. A call that leaves the fields at zero keeps the flat
//      row-major behavior of seam 7.
//   9  adds `QuantizeFp8Both`, which derives one scale and writes the row-major
//      and transposed k-major operands in one cast pass. The old `QuantizeFp8`
//      stays, so one-layout callers keep their behavior.
//   10 adds `SampleTokens`, which applies the logit softcap and samples one
//      token per row from device logits, so the batched decode path does not
//      copy a full vocabulary row to the host for every token column. The
//      caller states one host uniform quantile per row; greedy rows ignore it.
//   11 adds `SmearDecodeForward`, the cached-previous-embedding form of the
//      smear. One launch reads the current and cached rows, writes the mixed
//      embedding and the saved sigmoid, and updates the cached row, so a
//      decode column stages no activation through the host.
// One bump covers one change set, however many symbols that set adds. A worker
// who later wants a second header edit reports it instead of making it.
//
// Layout conventions:
//   * Every tensor is dense row-major unless a parameter says otherwise.
//   * One parameter says otherwise: `QkPrepParams::q_head_major` makes the
//  prepared query (and `AttentionParams::q_head_major` the query gradient)
//     `[batch, heads, seq, dim]`, the layout the batched attention products
//     read. The key, the value, the output, and every saved row stay row-major.
//  * Token ids and targets are `int` (one per row) and live on the host.
//  * Norm statistics (`rstd`), optimizer moments, and master weights are
//     `float` on every device.

namespace nanochat {

// The seam version this header declares. One number covers the whole header;
// backends do not pin versions per family. See the preamble for what each
// version covers.
inline constexpr int kKernelSeamVersion = 11;

enum class CopyDir {
  kHostToDevice = 0,
  kDeviceToHost = 1,
  kDeviceToDevice = 2,
  kHostToHost = 3,
};

// GEMM operand modes. Forward computes C = op(A) * op(B); the backward modes
// reuse the same entry point with the operands the host graph supplies.
enum class GemmMode {
  kForward = 0,  // C = A * B
  kDgrad = 1,    // gradient with respect to A
  kWgrad = 2,    // gradient with respect to B
};

// Pointwise op codes: the five arithmetic codes (four plain, one with a row
// broadcast), the softcap, the three transcendental codes, and the three codes
// of seam 3 (a scalar affine, a bare sigmoid, and the pair rotation). The same
// code drives forward and backward so the pair cannot drift apart (no autograd
// engine).
//
// The enum is closed. One build links the runtime and every backend, so a
// backend's switch covers every code with no `default` arm: a missing code is a
// compile error, never a silent run-time fallthrough. The per-code arithmetic
// and the meaning of alpha and beta are in `PointwiseParams` below.
enum class PointwiseOp {
  kScale = 0,        // out = alpha * a
  kScaleAdd = 1,     // out = alpha * a + beta * b
  kGateMul = 2,      // out = sigmoid(a) * b
  kReluSquare = 3,   // out = relu(a)^2
  kSoftcap = 4,      // out = cap * tanh(a / cap), with cap read from alpha
  kExp = 5,          // out = exp(a)
  kRsqrt = 6,        // out = 1 / sqrt(a)
  kLog = 7,          // out = log(a)
  kRowScale = 8,     // out[i] = a[i / row_width] * b[i]
  kAffine = 9,       // out = alpha * (a - beta), with beta a scalar argument
  kSigmoid = 10,     // out = sigmoid(a)
  kRotatePair = 11,  // the half-split pair rotation, about two float tables
};

// The combine op of a reduction. Closed for the same reason as `PointwiseOp`:
// a backend's switch names every code and has no `default` arm.
enum class ReduceOp {
  kSumSq = 0,      // sum of squares: the unitless mean-square argument
  kSum = 1,        // plain sum
  kMax = 2,        // segment maximum, the stable log-sum-exp seed
  kLogSumExp = 3,  // log(sum(exp(x))): nats, computed max-stable
};

// ---------------------------------------------------------------------------
// Parameter blocks
// ---------------------------------------------------------------------------

inline constexpr float kDefaultRmsNormEps = 1e-6f;
inline constexpr float kDefaultLogitSoftcap = 15.0f;
inline constexpr float kDefaultQkScale = 1.2f;

struct GemmParams {
  int m = 0;  // rows of C
  int n = 0;  // columns of C
  int k = 0;  // reduction extent
  int batch_count = 1;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool transpose_a = false;
  bool transpose_b = false;
  // Leading dimensions / per-batch strides. Zero means "infer a dense,
  // row-major layout from the logical shape".
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  std::int64_t stride_a = 0;
  std::int64_t stride_b = 0;
  std::int64_t stride_c = 0;
};

// One fp8 operand format. The forward pass uses E4M3 and the backward pass uses
// E5M2.
enum class Fp8Format {
  kE4M3 = 0,  // forward operands
  kE5M2 = 1,  // backward operands
};

// The source layout of a shaped fp8 cast and the layout it writes. A flat call
// leaves `rows` and `cols` at zero and uses `kRowMajor`.
enum class Fp8Layout {
  kRowMajor = 0,    // dst[r * cols + c] = quantize(src[r * cols + c])
  kTransposed = 1,  // dst[c * rows + r] = quantize(src[r * cols + c])
};

struct QuantizeFp8Params {
  int count = 0;  // elements in `src`
  Fp8Format format = Fp8Format::kE4M3;
  // The amax floor. An all-zero tensor has an amax of zero, so the scale would
  // be infinite without it.
  float amax_floor = 1e-12f;
  // The shaped layout of `src` and `dst`. When both are zero, `src` and `dst`
  // are flat row-major arrays of `count` elements. Otherwise `count` equals
  // `rows * cols`, and `layout` states whether `dst` is row-major or
  // transposed.
  int rows = 0;
  int cols = 0;
  Fp8Layout layout = Fp8Layout::kRowMajor;
};

// A scaled fp8 matrix multiply: `C = alpha * op(A) * op(B) + beta * C`, with
// fp8 operands and an fp32 accumulator. The output type follows the mode: the
// forward and the input gradient produce an activation, so `c` is
// `ComputeType*`; the weight gradient produces a parameter gradient, so `c` is
// `float*`.
//
// `scale_a` and `scale_b` are the dequantization values from `QuantizeFp8`, and
// a null pointer means 1.0. The two formats are separate, because the input and
// weight gradients mix E5M2 and E4M3 in one call.
struct ScaledGemmParams {
  int m = 0;  // rows of C
  int n = 0;  // columns of C
  int k = 0;  // reduction extent
  int batch_count = 1;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool transpose_a = false;
  bool transpose_b = false;
  bool fast_accum = false;  // reduced-precision reduction; forward only
  Fp8Format format_a = Fp8Format::kE4M3;
  Fp8Format format_b = Fp8Format::kE4M3;
  const float* scale_a = nullptr;  // dequantization value for A
  const float* scale_b = nullptr;  // dequantization value for B
};

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
//
// Two reduction entries, plus the existing `ScalarDot`, and not one descriptor
// with three modes. A single descriptor carrying "per-segment", "ragged list"
// and "scalar dot" modes would merge three different algorithms, three
// different correctness risks, and three different units into one parameter
// block:
//
//   * Algorithm. `RowReduce` is a per-segment reduction whose shape is known at
//     launch, so one segment can reduce inside one CTA. `SpanReduce` reduces a
//     list the host never reads, so the segment boundaries are visible only to
//     the kernel and a span may exceed one CTA. `ScalarDot` is one contiguous
//     dot with a fixed launch. No single launch covers all three, so no single
//     descriptor should pretend to.
//  * Correctness risk. `RowReduce`'s result feeds a divisor (RmsNorm, QkPrep)
//  and a log-sum-exp (Classifier), so a wrong index or a wrong combine is a
//     silently wrong loss and the gate has to be near-exact. `SpanReduce` is an
//     accumulation whose order across spans is already unspecified, so its gate
//     is a tolerance. Sharing one code would put the tolerance gate on the path
//     that needs the strict one.
//  * Units. `RowReduce` returns a unitless mean-square argument (RmsNorm,
//  QkPrep), nats (the Classifier's log-sum-exp), or a raw sum. `SpanReduce`
//     returns a sum of products. Different units mean different reference
//     formulas, which is what the oracle compares against.
//
// `RowReduce` is the highest-risk line in the seam: one reduction must serve
// RmsNorm, QkPrep and Classifier, with different combine ops and different
// offsets. Neither of the other two is a row reduction: `SpanReduce` reduces a
// ragged device-resident list, and `ScalarDot` reduces one contiguous buffer.
//
// The field sets below are closed, exactly as section 7.2 states them. A field
// is not added here because one consumer wants one: if the CPU RmsNorm
// comparison (the open question recorded in section 17) finds a missing field,
// that is a reported follow-up, not a silent second edit to this header.

// One reduction per equally shaped segment: `n_out` scalars from `n_out`
// segments of `count` elements each. Element `j` of segment `s` is
// `a[offset + s * count * stride + j * stride]`, so the same call covers a
// contiguous row (`count` = row width, `stride` = 1, `n_out` = rows) and a
// head_dim slice inside a wider row (`offset` at the head, `count` = head_dim,
// `stride` = 1, `n_out` = 1, or `n_out` = rows * heads when the heads are
// densely packed).
//
// This is the highest-risk line: RmsNorm reads it as a sum of squares per row,
// QkPrep as a sum of squares per head slice, and Classifier as a max-stable
// log-sum-exp per row. One indexing mistake or one wrong combine reaches all
// three operators at once, so each consumer keeps its own oracle gate.
struct RowReduceParams {
  int n_out = 0;            // segments, one output scalar each
  int count = 0;            // elements per segment
  std::int64_t stride = 1;  // element stride inside a segment
  std::int64_t offset = 0;  // element offset of the first segment
  ReduceOp op = ReduceOp::kSumSq;
};

// A ragged reduction to one scalar: `num_spans` segments whose lengths differ.
// The segment pointers and the lengths live in *device* memory, so the caller
// builds the list without a host round trip (`GradNorm`'s `grads` and `counts`
// follow the same rule). `other` is a second list of the same ragged shape:
// when it is not null the reduction is the per-segment dot product of the two,
// so one entry point serves a plain sum and a dot. `scale` multiplies the
// result, and `accumulate` adds to `*out` instead of writing it.
struct SpanReduceParams {
  int num_spans = 0;
  const int* counts = nullptr;  // device array: elements per span, in order
  float scale = 1.0f;
  bool accumulate = false;
};

struct RmsNormParams {
  int rows = 0;  // rows to reduce over
  int dim = 0;   // row width
  float eps = kDefaultRmsNormEps;
};

struct QkPrepParams {
  int batch = 0;
  int seq = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float eps = kDefaultRmsNormEps;
  float scale = kDefaultQkScale;  // applied to both q and k after RoPE
  // Additive fields (API freeze): the head-major query. When `q_head_major` is
  // set, `QkPrepForward` reads the saved pre-norm query rows from `q` and
  // writes the prepared rows to `q_out` in `[batch, heads, seq, head_dim]`,
  // which is the layout the batched attention products read. `QkPrepBackward`
  // reads the upstream query gradient `dq` in that layout. The key tensor, the
  // saved query rows, and every input gradient keep
  // `[batch, seq, heads, head_dim]`. `q_out` is the forward's destination and
  // the backward ignores it. A backend whose `qk_prep` override is registered
  // honors this field; the primitive composition refuses it, because no
  // primitive writes a permutation.
  bool q_head_major = false;
  ComputeType* q_out = nullptr;
  // Additive field (API freeze): when `k_out` is set, `QkPrepForward` reads
  // the saved key rows from `k` and writes the prepared rows to `k_out` in
  // `[batch, heads, seq, head_dim]`, repeating each key/value head across the
  // query heads it serves. The batched attention products then read the key
  // without a transpose. The saved key rows keep
  // `[batch, seq, kv_heads, head_dim]`, and the backward is unchanged: its key
  // gradient stays a model-stream buffer. Like `q_out`, a backend whose
  // `qk_prep` override is registered honors it; the composition writes the
  // key in place.
  ComputeType* k_out = nullptr;
};

struct AttentionParams {
  int batch = 0;
  int seq = 0;  // query rows
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  bool causal = true;
  int window_left = -1;  // -1 = full context
  int window_right = 0;  // 0 for causal decoding
  // Additive fields (API freeze): key/value rows, which differ from `seq` when
  // decoding against a KV cache; and the softmax scale, where <= 0 means
  // `1 / sqrt(head_dim)`.
  int kv_len = 0;  // 0 => seq (self-attention)
  float scale = 0.0f;
  // Additive field (API freeze): the row stride of the saved softmax statistics
  // when the backward processes a query sub-block. 0 means the statistics are
  // contiguous with `seq` rows per head. The windowed backward passes the full
  // sequence length so the block kernel can index the shared statistics buffer
  // at its query offset.
  int stats_row_stride = 0;
  // Additive field (API freeze): q and the query gradient `dq` are
  // `[batch, heads, seq, head_dim]`, which is the layout the batched products
  // read, so the query transpose leaves the path. k, v, out, dk and dv keep
  // `[batch, seq, heads, head_dim]`.
  bool q_head_major = false;
  // Additive fields (API freeze): the key/value layout strides in key/value
  // rows (one row is `num_kv_heads * head_dim` elements), and the row stride
  // of the score scratch when a backend pads it for the GEMM. 0 means the
  // contiguous layout: position stride 1, batch stride `kv_len`, score stride
  // `kv_len`. A cache that stores `[layer][position][row]` passes
  // `kv_pos_stride = max_rows` and `kv_batch_stride = 1`; the forward reads
  // them, and backward callers keep the contiguous layout.
  int kv_pos_stride = 0;
  int kv_batch_stride = 0;
  int score_stride = 0;
};

// The pointwise block. It replaces the former scalar argument list
// `(op, n, a, b, alpha, beta)` so that a broadcast and the transcendental codes
// could be added without another positional argument.
//
// Per-code arithmetic and the meaning of alpha and beta:
//  kScale out = alpha * a (beta unused)
//   kScaleAdd    out = alpha * a + beta * b
//  kGateMul out = sigmoid(a) * b (alpha, beta unused)
//  kReluSquare out = relu(a)^2 (alpha, beta unused)
//  kSoftcap out = alpha * tanh(a / alpha) (the cap is alpha; beta unused)
//  kExp out = exp(a) (alpha, beta unused)
//  kRsqrt out = 1 / sqrt(a) (alpha, beta unused)
//  kLog out = log(a) (alpha, beta unused)
//  kRowScale out[i] = a[i / row_width] * b[i] (alpha, beta unused)
//  kAffine out = alpha * (a - beta)
//  kSigmoid out = sigmoid(a) (alpha, beta unused)
//   kRotatePair  the half-split pair rotation of `a` about `cos_table` and
//                `sin_table`
// An unused value is ignored, not asserted: a stale alpha or beta cannot change
// a result the code does not read.
//
// `row_width` is the width of one row of the dense operand: `a` holds the
// `count / row_width` row scalars and `b`/`out` hold `count` values. A zero
// width, one greater than `count`, or one that does not divide `count` is a
// declared error, and the call writes nothing. The backward writes the row sums
// to `da` and the elementwise products to `db`. `kRotatePair` reads `row_width`
// as the head width instead, and its backward leaves `db` alone.
//
// `kAffine` reads `beta` as a scalar and as nothing else, which is what removes
// the unit and epsilon vectors a composition used to upload. A caller that
// keeps the scalar on the device sets `beta.dev`, and no host read occurs.
//
// `kRotatePair` is the only code with table operands, and both are `float` on
// every device: the rotary tables are a constant of the graph in the same
// family as `rstd` and the master weights, so a bf16 build does not narrow
// them. `cos_table` and `sin_table` are each `[seq, row_width / 2]`, which is
// already the layout of a model's tables. `heads` is the number of head rows
// that share one table position, so head row `r` reads position
// `t = (r / heads) % seq`. The code runs one thread per pair, which is what
// keeps `out` allowed to alias `a`. The `kRotatePair` row of
// `docs/contract.md` states the arithmetic and the rejected calls.
//
// Accuracy. The arithmetic codes (kScale, kScaleAdd, kGateMul, kReluSquare,
// kRowScale) are bit-exact across devices and the pointwise gate compares them
// bit for bit. The transcendental codes (kSoftcap, kExp, kRsqrt, kLog) are not
// bit-exact across devices and cannot be: exp, tanh and rsqrt differ in the
// last bit between a libm, a device intrinsic, and a hand-written polynomial.
// Their accuracy obligation is therefore a declared bound per code, and it
// lives in docs/contract.md, which is the authority for the bounds; this
// header is the authority for the code list. A code with no declared bound
// there does not ship. One scalar argument to a kernel family.
//
// `value` is a host copy. When `dev` is not null the kernel loads the value
// there instead, once, before its loop, and ignores `value`. A null pointer,
// the default, keeps the host value, so a call site that passes a float is
// unchanged and bit-identical.
//
// Use it for a scalar the optimizer owns: a parameter lives in device memory
// and the host never needs it. A constant or a schedule value stays a plain
// `float` in its parameter struct, because there is nothing to read.
struct ScalarArg {
  ScalarArg() = default;
  // Implicit on purpose: `params.alpha = 2.0f` and an aggregate initialiser of
  // the owning struct both keep working.
  ScalarArg(float host) : value(host) {}  // NOLINT(google-explicit-constructor)

  float value = 0.0f;
  const float* dev = nullptr;

  // The value to use. A device kernel calls this once in its prologue and keeps
  // the result in a register, so the load happens once and not per element.
  // The attribute is spelled here because `tensor.h` undefines its macro.
#if defined(__CUDACC__)
  __host__ __device__
#endif
      float host() const {
    return dev != nullptr ? *dev : value;
  }
};

struct PointwiseParams {
  PointwiseOp op = PointwiseOp::kScale;
  int count = 0;      // elements in `a`, in `out`, and in `dy` on the backward
  int row_width = 0;  // width of the row a shaped code reads; 0 => count
  ScalarArg alpha{1.0f};
  ScalarArg beta{0.0f};
  // Additive at seam 3. Read only by `kRotatePair`, which is why they default
  // to values every other code ignores. The two tables are `float` on every
  // device and are not `ComputeType`: a bf16 build does not narrow a constant
  // of the graph.
  const float* cos_table = nullptr;  // [seq, row_width / 2]
  const float* sin_table = nullptr;  // the same shape
  int heads = 0;                     // head rows that share one table position
  int seq = 0;                       // table positions before the repeat
};

// Logit softcap + cross-entropy + unpadded-vocab slice. `logits` is `rows x
// padded_vocab_size`; only the first `vocab_size` columns are read, and the
// backward zeroes the padded tail.
struct ClassifierParams {
  int rows = 0;
  int vocab_size = 0;
  int padded_vocab_size = 0;
  float softcap = kDefaultLogitSoftcap;
  int ignore_index = -1;
  // Optional per-row weights of length `rows` for the backward. A null pointer
  // keeps the current behavior. When the pointer is not null, the backward
  // multiplies row `r` by `row_scale[r]` after the softcap chain rule. The
  // backward still zeroes every ignored row and the padded vocabulary tail.
  const float* row_scale = nullptr;
};

// Token sampling from device logits. `logits` is `rows x padded_vocab_size`
// in the build compute type; only the first `vocab_size` columns are read. One
// block owns one row. `temperature <= 0` selects the argmax and ignores the
// quantile. A positive temperature applies the softcap, the optional top-k
// filter, the temperature, and a softmax, then draws one token from the
// quantile. `quantiles` is a host array of `rows` uniform values in [0, 1).
// `token_ids` is a host output array of `rows` ints. The host device wrapper
// stages the small arrays; the per-row arithmetic is deterministic for a fixed
// quantile.
struct SampleTokensParams {
  int rows = 0;
  int vocab_size = 0;
  int padded_vocab_size = 0;  // 0 => vocab_size
  float softcap = kDefaultLogitSoftcap;
  float temperature = 1.0f;
  int top_k = 0;  // 0 disables the filter
};

struct AdamWParams {
  float lr = 0.0f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-10f;
  float weight_decay = 0.0f;
  int step = 1;  // 1-based, for bias correction
  // The gradient clip scale, folded into the gradient read. One when the clip
  // is disabled or inactive, so an unscaled read is bit-identical. A caller
  // that keeps the norm on the device sets `dev` and never reads it back.
  ScalarArg grad_scale{1.0f};
};

struct MuonParams {
  int num_params = 1;  // matrices stacked along axis 0
  int rows = 0;        // trailing row extent of each matrix
  int cols = 0;        // trailing column extent of each matrix
  float lr = 0.0f;
  float momentum = 0.95f;
  float beta2 = 0.9f;
  float weight_decay = 0.0f;
  int ns_steps = 5;
  int red_dim = -1;  // variance reduction axis: -1 (columns) or -2 (rows)
  bool nesterov = true;
  // The gradient clip scale, folded into the gradient read (see AdamWParams).
  ScalarArg grad_scale{1.0f};
};

// One AdamW parameter of one step: the count, the scalars, and the five buffers
// `AdamWUpdate` reads and writes, so a caller can state the whole set in one
// call.
struct AdamWGroupArgs {
  int n = 0;
  AdamWParams params;
  float* master = nullptr;
  ComputeType* value = nullptr;
  const float* grads = nullptr;
  float* m = nullptr;
  float* v = nullptr;
};

// One Muon group of one step: the parameters and the five buffers `MuonUpdate`
// reads and writes, so a caller can state a whole set of groups in one call.
struct MuonGroupArgs {
  MuonParams params;
  const float* stacked_grads = nullptr;
  float* stacked_master = nullptr;
  ComputeType* stacked_values = nullptr;
  float* buf1 = nullptr;
  float* buf2 = nullptr;
};

// Softmax statistics saved by attention forward and consumed by its backward.
// Layout is `[batch, num_heads, seq, 2]` with (max, sum_exp) per query row.
inline int AttentionStatsCount(const AttentionParams& params) {
  return params.batch * params.num_heads * params.seq * 2;
}

// ---------------------------------------------------------------------------
// Kernel entry points
// ---------------------------------------------------------------------------

namespace kernels {

// --- Device / memory (backend-owned) --------------------------------------

void* Alloc(std::size_t bytes);
void Free(void* ptr);
void Memcpy(void* dst, const void* src, std::size_t bytes, CopyDir dir);
// Copies `rows` rows of `row_bytes` bytes from `src` to `dst` on the current
// stream. Row r starts at `src + r * src_stride_bytes` and
// `dst + r * dst_stride_bytes`; a stride may exceed `row_bytes`. The copy is
// ordered against the seam calls after it and is device-to-device in meaning;
// the CPU and emulated backends execute it immediately.
void CopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
              std::int64_t dst_stride_bytes, std::int64_t src_stride_bytes);
void Memset(void* ptr, int value, std::size_t bytes);
void Synchronize();
Caps GetCaps();

// --- Library-backed GEMM ---------------------------------------------------

void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c);

// Weight-gradient GEMM. The operands use the build compute type; the result
// accumulates into fp32 parameter-gradient storage.
void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c);

// --- Scaled fp8 GEMM ---------------

// Quantizes `src` to one byte per element with one tensorwise scale, and writes
// the dequantization value (`1 / scale`) to `*dequant`. The rounding is shared
// with the simulator through `nanochat/fp8.h`, so the device and the CPU
// reference agree. The optional shaped fields of `QuantizeFp8Params` write the
// transposed k-major layout directly, so the caller does not run a separate
// transpose pass over the quantized bytes.
void QuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                 std::uint8_t* dst, float* dequant);

// Quantizes `src` once into both the row-major `[rows, cols]` destination and
// the transposed `[cols, rows]` destination. The two layouts share one amax
// pass, one scale, and one cast pass. `params.rows` and `params.cols` must be
// positive and their product must equal `params.count`; `params.layout` is
// ignored because both layouts are written.
void QuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                     std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                     float* dequant);

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, void* c);

// --- Compute (fwd / bwd) ---------------------------------------------------

void RmsNormForward(const RmsNormParams& params, const ComputeType* x,
                    ComputeType* out, float* rstd);

void RmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                     const ComputeType* dy, const float* rstd, ComputeType* dx);

// Fused RMSNorm(q/k) -> RoPE -> scale, in place on the projection outputs.
// `cos` and `sin` are fp32 rotary tables of shape `[seq, head_dim / 2]`.
// The backward reads the saved forward outputs (q, k) to recover the
// normalization statistics and overwrites them with the input gradients, so
// `q` and `k` are both saved activations and gradient outputs.
void QkPrepForward(const QkPrepParams& params, const float* cos,
                   const float* sin, ComputeType* q, ComputeType* k);

void QkPrepBackward(const QkPrepParams& params, const float* cos,
                    const float* sin, const ComputeType* dq,
                    const ComputeType* dk, ComputeType* q, ComputeType* k);

void AttentionForward(const AttentionParams& params, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats);

// `out` is what `AttentionForward` wrote for the same operands and `stats`. The
// query gradient ofreads it for its row dot, `sum(dO * O)`, and the paths that
// recover that term another way ignore it.
void AttentionBackward(const AttentionParams& params, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* out, ComputeType* dq, ComputeType* dk,
                       ComputeType* dv);

// `b` is read by kScaleAdd and kGateMul and is the dense operand of kRowScale;
// the codes that do not read it accept null, and `kRotatePair` reads its tables
// from the parameter block.
void PointwiseForward(const PointwiseParams& params, const ComputeType* a,
                      const ComputeType* b, ComputeType* out);

// Backward of the matching forward. `da` is always written. `db` is read by
// kScaleAdd (scaled by beta) and written by kRowScale; a null `db` is allowed
// for the codes whose backward does not touch it.
void PointwiseBackward(const PointwiseParams& params, const ComputeType* a,
                       const ComputeType* b, const ComputeType* dy,
                       ComputeType* da, ComputeType* db);

// Cross-entropy over the real vocabulary slice. `losses` is `rows` fp32 values.
// A non-null `stats` is `2 * rows` floats: the forward writes `stats[2 * r] =
// row_max` and `stats[2 * r + 1] = sum_exp` for every row it computes, and the
// backward of the same rows reads the pair instead of rebuilding it, so the
// logits are read once instead of three times. The caller owns the buffer, and
// evaluation passes null.
void ClassifierForward(const ClassifierParams& params,
                       const ComputeType* logits, const int* targets,
                       float* losses, float* stats = nullptr);

// A null `stats` rebuilds the row statistics. `dlogit_scale` is folded into the
// last multiply of the write, so a caller that states the loss normalization
// here needs no scale pass over the gradient.
void ClassifierBackward(const ClassifierParams& params,
                        const ComputeType* logits, const int* targets,
                        ComputeType* dlogits, const float* stats = nullptr,
                        float dlogit_scale = 1.0f);

// Applies the logit softcap and samples one token per row from device logits.
// `quantiles` and `token_ids` are host arrays of `params.rows` entries. A
// temperature of zero or less selects the argmax and draws no quantile.
void SampleTokens(const SampleTokensParams& params, const ComputeType* logits,
                  const float* quantiles, int* token_ids);

void EmbeddingForward(int tokens, int dim, const int* ids,
                      const ComputeType* table, ComputeType* out);

// `dtable` is a dense gradient buffer; the backend zeroes only the touched
// rows.
void EmbeddingBackward(int tokens, int dim, const int* ids,
                       const ComputeType* dout, float* dtable);

// The optimizer updates the fp32 master weight and writes the compute copy
// (`ComputeType`) beside it. The fp32 build passes one buffer for `master` and
// `value`, so the pointer aliases the parameter.
void AdamWUpdate(int n, const AdamWParams& params, float* master,
                 ComputeType* value, const float* g, float* m, float* v);

// `stacked_grads` and `stacked_values` are `[num_params, rows, cols]`;
// `stacked_master` is the fp32 master of the same shape. `buf1` is the
// momentum buffer of the same shape and `buf2` is the factored second moment
// of shape `[num_params, rows, 1]` or `[num_params, 1, cols]`.
void MuonUpdate(const MuonParams& params, const float* stacked_grads,
                float* stacked_master, ComputeType* stacked_values, float* buf1,
                float* buf2);

// The optimizer stage of one training step: every AdamW parameter and every
// Muon group, in one call. The two halves are independent by construction,
// because no buffer of an AdamW parameter is read or written by a Muon group
// and the two parameter sets are disjoint. A backend may therefore run them at
// the same time, and the point of stating them together is that it can: the
// AdamW half streams and the Muon half computes, and a step that runs them one
// after the other leaves the memory system idle under the products.
//
// The contract is the two entries this one stands for. Every AdamW update is
// `AdamWUpdate` over that record's buffers, and every Muon group is what
// `MuonUpdate` gives it. The order inside each half is the caller's, and the
// order between the halves is the backend's, so a backend with one stream
// conforms by running the AdamW set and then the Muon set.
//
// The overlap is inside the call. When it returns, both halves are ordered
// against the seam's next entry, so a caller that reads a written buffer after
// this call reads a finished one.
void OptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                    const MuonGroupArgs* muon, int muon_count);

// --- Reductions ------------------------------------------------------------

// Writes one scalar per segment to `out`, a device buffer of
// `RowReduceParams::n_out` floats. `out` is written, never accumulated, and the
// three consumers (RmsNorm, QkPrep, Classifier) read it back as `rstd` input,
// per-head scale input, or row statistics.
void RowReduce(const RowReduceParams& params, const ComputeType* a, float* out);

// Reduces a ragged, device-resident span list to the single scalar `*out`: the
// sum of the spans, or the dot product of `spans` and `other` when `other` is
// not null, scaled by `params.scale` and written to or added to `*out`. The
// order across spans is unspecified, so this entry is not the one a bit-exact
// gate rides on; `RowReduce` is.
void SpanReduce(const SpanReduceParams& params, const ComputeType* const* spans,
                const ComputeType* const* other, float* out);

// Accumulates the sum of squares of `num_spans` gradient buffers in double,
// writes the pre-clip L2 norm to `out_norm`, and writes the clip scale to
// `out_scale`. The scale is one when `clip <= 0` or when the norm does not
// exceed `clip`; otherwise it is `clip / norm`. No gradient buffer is modified:
// the caller folds `*out_scale` into the `grad_scale` of every update, which is
// what keeps the weight decay unscaled. Both outputs are single-element device
// buffers, and either may be null.
//
// `grads` and `counts` are device arrays of `num_spans` entries: the kernel
// reads them, so they cannot live on the host (`EmbeddingForward`'s `ids`
// follow the same rule).
void GradNorm(const float* const* grads, const int* counts, int num_spans,
              float clip, float* out_norm, float* out_scale);

// Reduces `dot(a, b)` over `n` elements into the single-element buffer `out`:
// `out = scale * dot(a, b)`, or `out += scale * dot(a, b)` when `accumulate`.
// This is the device-side replacement for the host round trip that the scalar
// parameter gradients (resid, x0_lambda, backout_lambda) used to need.
void ScalarDot(const ComputeType* a, const ComputeType* b, int n, float* out,
               float scale, bool accumulate);

// Reduces the sum of the fp32 buffer `src[0..n)` into the single-element buffer
// `out`: `out = scale * sum`, or `out += scale * sum` when `accumulate`. The
// accumulation runs in double, and the operand is `float` in every build, which
// is why this exists beside `ScalarDot` and `SpanReduce` rather than using
// them: the per-row training losses are fp32 in a bf16 build too.
void SumFp32(const float* src, int n, float* out, double scale,
             bool accumulate);

// ResFormer value gate. For each row and key/value head,
//  gate = 3 * sigmoid(dot(h[row,:12], gate_w[kvh,:]))
//   v[row, kvh, :] += gate * ve[row, kvh, :]
// `gate_out` is `[rows, num_kv_heads]` and saves the gate for the backward.
// `hidden` is the row width of `h`; only the first 12 channels feed the gate.
void ValueGateForward(int rows, int hidden, int num_kv_heads, int head_dim,
                      const ComputeType* h, const ComputeType* ve,
                      const ComputeType* gate_w, ComputeType* v,
                      ComputeType* gate_out);

// Backward of ValueGateForward. `gate_w_grad` and `dh` accumulate; `dve` is
// written. `dv` is the incoming gradient w.r.t. the gated value.
void ValueGateBackward(int rows, int hidden, int num_kv_heads, int head_dim,
                       const ComputeType* h, const ComputeType* ve,
                       const ComputeType* gate_w, const ComputeType* gate,
                       const ComputeType* dv, float* gate_w_grad,
                       ComputeType* dh, ComputeType* dve);

// Smear: the learned bigram residual on the token embedding. For each row `r`
// of a `[batch, seq, hidden]` activation, with `t = r % seq`,
//  gate[r] = lambda * sigmoid(dot(emb_norm[r,:channels], gate_w))
//   x0[r]   = emb_norm[r] + gate[r] * emb_norm[r - 1]
// Position 0 of a sequence has no previous token, so its gate is zero and its
// row of `x0` is a copy of `emb_norm`. Only the leading `channels` feed the
// gate; the whole row moves. `sig` is a device buffer of `rows` floats and
// holds the sigmoid, so the backward reads one scalar per row instead of
// rebuilding the gate.
//
// The backward writes `de`, accumulates `gate_w_grad` and `lambda_grad`, and
// reduces nothing else. Every row owns one output row and one halo row of the
// input, so a device may run the whole family without a cross-row barrier.
struct SmearParams {
  int batch = 0;
  int seq = 0;
  int hidden = 0;
  int channels = 0;  // leading channels of a row that feed the gate
  // A host value and a device view, the pair `PointwiseParams` carries. A
  // training step passes `dev`, so the update kernel and the smear read the
  // same memory and no device-to-host copy stands between them.
  ScalarArg lambda{0.0f};
  int rows() const { return batch * seq; }
};

void SmearForward(const SmearParams& params, const ComputeType* emb_norm,
                  const ComputeType* gate_w, ComputeType* x0, float* sig);

// The decode form of the smear. Every row has a cached previous embedding in
// `prev` instead of an in-batch previous row. The call reads `emb_norm` and
// `prev`, writes `x0` and the saved sigmoid, and copies `emb_norm` into
// `prev_out` for the next token. `prev_out` may alias `prev`.
struct SmearDecodeParams {
  int rows = 0;
  int hidden = 0;
  int channels = 0;
  ScalarArg lambda{0.0f};
};

void SmearDecodeForward(const SmearDecodeParams& params,
                        const ComputeType* emb_norm, const ComputeType* prev,
                        const ComputeType* gate_w, ComputeType* x0,
                        ComputeType* prev_out, float* sig);

// `d_x0` is the gradient w.r.t. `x0` and `de` the gradient w.r.t. `emb_norm`.
// `sig` is what SmearForward saved. `gate_w_grad` (`channels`) and
// `lambda_grad` (one) accumulate, because the chain reduces them out of order
// across rows.
void SmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                   const ComputeType* gate_w, const float* sig,
                   const ComputeType* d_x0, float* gate_w_grad,
                   float* lambda_grad, ComputeType* de);

// The two parameter blocks of the fused backward, in one block so the replay
// recorder and the seam keep one parameter record per entry.
struct SmearNormBackwardParams {
  SmearParams smear;
  RmsNormParams norm;
};

// Fused backward of the embedding smear and the following RMSNorm. It computes
// the same gradient as `SmearBackward` followed by `RmsNormBackward`, and it
// writes the embedding gradient `demb` directly, so no intermediate `de` buffer
// is materialized. `params.norm.rows` equals `params.smear.rows()`,
// `params.norm.dim` equals `params.smear.hidden`, and `rstd` and `emb_raw` are
// the saved forward statistic and input of the RMSNorm. `gate_w_grad` and
// `lambda_grad` accumulate.
void SmearNormBackward(const SmearNormBackwardParams& params,
                       const ComputeType* emb_raw, const ComputeType* emb_norm,
                       const ComputeType* gate_w, const float* sig,
                       const float* rstd, const ComputeType* d_x0,
                       float* gate_w_grad, float* lambda_grad,
                       ComputeType* demb);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_KERNELS_H_
