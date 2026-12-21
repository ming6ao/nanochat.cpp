// tests/replay_step.cc -- one step, at the smallest shape that reaches the
// seam.
//
// Batch two, sequence eight, hidden sixty-four, four heads, two key/value
// heads, head width sixteen, value gate on, causal. One block forward and one
// block backward reach every entry a training step calls; the rest follow them.
//
// Every buffer comes from `kernels::Alloc`, which is the recorder, so the
// replay resolves a pointer through an allocation identifier and never through
// an address of this process.

#include "src/graph/ops.h"

#include <cmath>
#include <cstdint>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "tests/replay.h"

namespace nanochat {
namespace test {
namespace replay {
namespace {

//: The shape: hidden sixty-four keeps four heads of width sixteen and two
//: key/value heads.
constexpr int kBatch = 2;
constexpr int kSeq = 8;
constexpr int kHidden = 64;
constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 16;
constexpr int kMlpDim = 4 * kHidden;
constexpr int kVocab = 32;
constexpr int kChannels = 12;

constexpr int kRows = kBatch * kSeq;
constexpr int kQueryDim = kHeads * kHeadDim;
constexpr int kKvDim = kKvHeads * kHeadDim;
constexpr int kHalf = kHeadDim / 2;

//: A deterministic, well-conditioned tile. The magnitudes stay well inside the
//: operand envelopes of `docs/contract.md`, so the per-code pointwise bounds
//: apply to the comparison.
void Units(int count, int seed, float* out) {
  std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u + 1u;
  for (int i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    // Well inside the pointwise operand envelopes of `docs/contract.md`: the
    // propagated verdict carries one call's last bits into the next, and a tile
    // whose activations stay near one keeps that drift inside the absolute
    // per-code bounds.
    out[i] = static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f;
  }
}

void Fill(ComputeType* dst, int count, int seed) {
  std::vector<float> unit(static_cast<std::size_t>(count));
  Units(count, seed, unit.data());
  for (int i = 0; i < count; ++i) dst[i] = ComputeFromFloat(unit[i]);
}

//: A weight tile, scaled so a block's activations stay near one: a residual
//: stream that grows into the hundreds spends its last bits outside every
//: absolute bound, and the propagated verdict then reports drift instead of a
//: wrong call.
void FillWeight(ComputeType* dst, int count, int seed) {
  std::vector<float> unit(static_cast<std::size_t>(count));
  Units(count, seed, unit.data());
  for (int i = 0; i < count; ++i) dst[i] = ComputeFromFloat(unit[i] / 8.0f);
}

void FillF(float* dst, int count, int seed) { Units(count, seed, dst); }

template <typename T>
T* AllocOf(int count) {
  void* raw = kernels::Alloc(static_cast<std::size_t>(count) * sizeof(T));
  return static_cast<T*>(raw);
}

}  // namespace

void RunStep() {
  Recorder& recorder = Recorder::Instance();
  recorder.Reset();
  recorder.SetStep(1);

  // --- The weights ---------------------------------------------------------

  ComputeType* c_q = AllocOf<ComputeType>(kHidden * kQueryDim);
  ComputeType* c_k = AllocOf<ComputeType>(kHidden * kKvDim);
  ComputeType* c_v = AllocOf<ComputeType>(kHidden * kKvDim);
  ComputeType* c_proj_attn = AllocOf<ComputeType>(kHidden * kHidden);
  ComputeType* ve_gate = AllocOf<ComputeType>(kKvHeads * kChannels);
  ComputeType* value_embeds = AllocOf<ComputeType>(kVocab * kKvDim);
  ComputeType* c_fc = AllocOf<ComputeType>(kHidden * kMlpDim);
  ComputeType* c_proj_mlp = AllocOf<ComputeType>(kMlpDim * kHidden);
  FillWeight(c_q, kHidden * kQueryDim, 1);
  FillWeight(c_k, kHidden * kKvDim, 2);
  FillWeight(c_v, kHidden * kKvDim, 3);
  FillWeight(c_proj_attn, kHidden * kHidden, 4);
  FillWeight(ve_gate, kKvHeads * kChannels, 5);
  FillWeight(value_embeds, kVocab * kKvDim, 6);
  FillWeight(c_fc, kHidden * kMlpDim, 7);
  FillWeight(c_proj_mlp, kMlpDim * kHidden, 8);

  ops::BlockWeights weights;
  weights.c_q = c_q;
  weights.c_k = c_k;
  weights.c_v = c_v;
  weights.c_proj_attn = c_proj_attn;
  weights.ve_gate = ve_gate;
  weights.value_embeds = value_embeds;
  weights.c_fc = c_fc;
  weights.c_proj_mlp = c_proj_mlp;
  weights.has_ve = true;

  // --- The activations -----------------------------------------------------

  ops::BlockActivations acts;
  acts.xr = AllocOf<ComputeType>(kRows * kHidden);
  acts.h = AllocOf<ComputeType>(kRows * kHidden);
  acts.rstd1 = AllocOf<float>(kRows);
  acts.q_pre = AllocOf<ComputeType>(kRows * kQueryDim);
  acts.k_pre = AllocOf<ComputeType>(kRows * kKvDim);
  acts.q_final = AllocOf<ComputeType>(kRows * kQueryDim);
  acts.k_final = AllocOf<ComputeType>(kRows * kKvDim);
  acts.ve_values = AllocOf<ComputeType>(kRows * kKvDim);
  acts.ve_gate = AllocOf<ComputeType>(kRows * kKvHeads);
  acts.v_final = AllocOf<ComputeType>(kRows * kKvDim);
  acts.attn_stats = AllocOf<float>(kBatch * kHeads * kSeq * 2);
  acts.attn_out = AllocOf<ComputeType>(kRows * kHidden);
  acts.x_mid = AllocOf<ComputeType>(kRows * kHidden);
  acts.h2 = AllocOf<ComputeType>(kRows * kHidden);
  acts.rstd2 = AllocOf<float>(kRows);
  acts.pre_act = AllocOf<ComputeType>(kRows * kMlpDim);
  acts.act = AllocOf<ComputeType>(kRows * kMlpDim);
  acts.x_out = AllocOf<ComputeType>(kRows * kHidden);
  acts.scratch_a = AllocOf<ComputeType>(kRows * kHidden);
  acts.scratch_b = AllocOf<ComputeType>(kRows * kHidden);

  ComputeType* x = AllocOf<ComputeType>(kRows * kHidden);
  ComputeType* x0 = AllocOf<ComputeType>(kRows * kHidden);
  Fill(x, kRows * kHidden, 11);
  Fill(x0, kRows * kHidden, 12);
  int* tokens = AllocOf<int>(kRows);
  for (int i = 0; i < kRows; ++i) tokens[i] = i % kVocab;

  float* cos_table = AllocOf<float>(kSeq * kHalf);
  float* sin_table = AllocOf<float>(kSeq * kHalf);
  for (int t = 0; t < kSeq; ++t) {
    for (int d = 0; d < kHalf; ++d) {
      const float exponent = static_cast<float>(2 * d) / kHeadDim;
      const float inv = 1.0f / std::pow(10000.0f, exponent);
      cos_table[t * kHalf + d] = std::cos(static_cast<float>(t) * inv);
      sin_table[t * kHalf + d] = std::sin(static_cast<float>(t) * inv);
    }
  }

  ops::BlockShape shape;
  shape.batch = kBatch;
  shape.seq = kSeq;
  shape.hidden = kHidden;
  shape.num_heads = kHeads;
  shape.num_kv_heads = kKvHeads;
  shape.head_dim = kHeadDim;
  shape.causal = true;

  ops::BlockForward(shape, weights, acts, tokens, cos_table, sin_table, x, x0,
                    ScalarArg(1.0f), ScalarArg(0.5f));

  // --- The backward --------------------------------------------------------

  ops::BlockGrads grads;
  grads.c_q_grad = AllocOf<float>(kHidden * kQueryDim);
  grads.c_k_grad = AllocOf<float>(kHidden * kKvDim);
  grads.c_v_grad = AllocOf<float>(kHidden * kKvDim);
  grads.c_proj_attn_grad = AllocOf<float>(kHidden * kHidden);
  grads.ve_gate_grad = AllocOf<float>(kKvHeads * kChannels);
  grads.value_embeds_grad = AllocOf<float>(kVocab * kKvDim);
  grads.c_fc_grad = AllocOf<float>(kHidden * kMlpDim);
  grads.c_proj_mlp_grad = AllocOf<float>(kMlpDim * kHidden);
  // Zeroed, because every one of these accumulates.
  for (int i = 0; i < kHidden * kQueryDim; ++i) grads.c_q_grad[i] = 0.0f;

  ops::BlockScratch scratch;
  scratch.dq = AllocOf<ComputeType>(kRows * kQueryDim);
  scratch.dk = AllocOf<ComputeType>(kRows * kKvDim);
  scratch.dv = AllocOf<ComputeType>(kRows * kKvDim);
  scratch.dh = AllocOf<ComputeType>(kRows * kHidden);
  scratch.dxr = AllocOf<ComputeType>(kRows * kHidden);
  scratch.dx_mid = AllocOf<ComputeType>(kRows * kHidden);
  scratch.dh2 = AllocOf<ComputeType>(kRows * kHidden);
  scratch.dy_attn = AllocOf<ComputeType>(kRows * kHidden);
  scratch.dact = AllocOf<ComputeType>(kRows * kMlpDim);
  scratch.dpre = AllocOf<ComputeType>(kRows * kMlpDim);
  scratch.dve = AllocOf<ComputeType>(kRows * kKvDim);

  ComputeType* dout = AllocOf<ComputeType>(kRows * kHidden);
  ComputeType* dx_in = AllocOf<ComputeType>(kRows * kHidden);
  ComputeType* x0_acc = AllocOf<ComputeType>(kRows * kHidden);
  float* resid_grad = AllocOf<float>(1);
  float* x0_lambda_grad = AllocOf<float>(1);
  Fill(dout, kRows * kHidden, 21);
  *resid_grad = 0.0f;
  *x0_lambda_grad = 0.0f;

  ops::BlockBackward(shape, weights, acts, grads, scratch, tokens, cos_table,
                     sin_table, ScalarArg(1.0f), ScalarArg(0.5f), x, x0, dout,
                     dx_in, x0_acc, resid_grad, x0_lambda_grad);

  // --- The entries a block does not reach ----------------------------------

  ComputeType* emb_norm = AllocOf<ComputeType>(kRows * kHidden);
  // The smear family reads `kSmearChannels` leading channels, which is its own
  // constant and not the value gate's twelve (`src/graph/ops.h`).
  ComputeType* smear_gate = AllocOf<ComputeType>(kSmearChannels);
  ComputeType* smear_x0 = AllocOf<ComputeType>(kRows * kHidden);
  float* smear_sig = AllocOf<float>(kRows);
  Fill(emb_norm, kRows * kHidden, 31);
  Fill(smear_gate, kSmearChannels, 32);
  ops::SmearForward(kBatch, kSeq, kHidden, emb_norm, smear_gate,
                    ScalarArg(0.25f), smear_x0, smear_sig);

  // The decode smear: rows are independent slots with a cached previous
  // embedding, and the same call refreshes that cached row.
  ComputeType* smear_prev = AllocOf<ComputeType>(kRows * kHidden);
  ComputeType* smear_decode_x0 = AllocOf<ComputeType>(kRows * kHidden);
  float* smear_decode_sig = AllocOf<float>(kRows);
  Fill(smear_prev, kRows * kHidden, 35);
  ops::SmearDecodeForward(kRows, kHidden, emb_norm, smear_prev, smear_gate,
                          ScalarArg(0.25f), smear_decode_x0, smear_prev,
                          smear_decode_sig);

  float* smear_gate_grad = AllocOf<float>(kSmearChannels);
  float* smear_lambda_grad = AllocOf<float>(1);
  ComputeType* de = AllocOf<ComputeType>(kRows * kHidden);
  for (int i = 0; i < kSmearChannels; ++i) smear_gate_grad[i] = 0.0f;
  *smear_lambda_grad = 0.0f;
  ops::SmearBackward(kBatch, kSeq, kHidden, emb_norm, smear_gate, smear_sig,
                     ScalarArg(0.25f), x0, smear_gate_grad, smear_lambda_grad,
                     de);

  // The fused smear and RMSNorm backward entry, which the model calls in its
  // embedding backward and the block does not reach.
  ComputeType* emb_raw = AllocOf<ComputeType>(kRows * kHidden);
  ComputeType* emb_norm_fused = AllocOf<ComputeType>(kRows * kHidden);
  float* emb_rstd = AllocOf<float>(kRows);
  Fill(emb_raw, kRows * kHidden, 33);
  ops::RmsNormForward(kRows, kHidden, 1e-6f, emb_raw, emb_norm_fused, emb_rstd);
  ComputeType* fused_x0 = AllocOf<ComputeType>(kRows * kHidden);
  float* fused_sig = AllocOf<float>(kRows);
  ops::SmearForward(kBatch, kSeq, kHidden, emb_norm_fused, smear_gate,
                    ScalarArg(0.25f), fused_x0, fused_sig);
  float* fused_gate_grad = AllocOf<float>(kSmearChannels);
  float* fused_lambda_grad = AllocOf<float>(1);
  ComputeType* fused_demb = AllocOf<ComputeType>(kRows * kHidden);
  for (int i = 0; i < kSmearChannels; ++i) fused_gate_grad[i] = 0.0f;
  *fused_lambda_grad = 0.0f;
  ops::SmearNormBackward(kBatch, kSeq, kHidden, 1e-6f, emb_raw, emb_norm_fused,
                         smear_gate, fused_sig, emb_rstd, ScalarArg(0.25f), x0,
                         fused_gate_grad, fused_lambda_grad, fused_demb);

  // The classifier: the composition, or the fused family when the runner names
  // its override bit.
  ComputeType* logits = AllocOf<ComputeType>(kRows * kVocab);
  int* targets = AllocOf<int>(kRows);
  float* losses = AllocOf<float>(kRows);
  float* classifier_stats = AllocOf<float>(2 * kRows);
  float* row_scale_dev = AllocOf<float>(kRows);
  ComputeType* dlogits = AllocOf<ComputeType>(kRows * kVocab);
  Fill(logits, kRows * kVocab, 41);
  for (int i = 0; i < kRows; ++i) {
    targets[i] = (i * 7) % kVocab;
    row_scale_dev[i] = 1.0f;
  }
  for (int i = 0; i < 2 * kRows; ++i) classifier_stats[i] = 0.0f;

  ops::ClassifierShape classifier;
  classifier.rows = kRows;
  classifier.vocab_size = kVocab;
  classifier.padded_vocab_size = kVocab;
  classifier.row_scale_dev = row_scale_dev;
  classifier.stats = classifier_stats;
  classifier.dlogit_scale = 1.0f / kRows;
  ops::ClassifierForward(classifier, logits, targets, losses);
  ops::ClassifierBackward(classifier, logits, targets, dlogits);

  // --- The RL weighted classifier path ------------------------------------
  // The RL step differs from a pretraining classifier call in two arguments:
  // a shifted sampled target set with -1 at every ignored position, and a
  // non-uniform per-row `row_scale` carrying the advantages. Record one such
  // call through the same seam so the replay exercises the ignored rows and
  // the weighted backward, not only the uniform classifier path.
  std::vector<int> rl_targets(static_cast<std::size_t>(kRows), -1);
  for (int r = 0; r < kRows; ++r) {
    const int position = r % kSeq;
    if (position < kSeq - 1) {
      rl_targets[static_cast<std::size_t>(r)] =
          (r / kSeq * 3 + (r % kSeq) * 5 + 7) % kVocab;
    }
  }
  for (int r = 0; r < kRows; ++r) {
    row_scale_dev[r] = (r % 3 == 0) ? 0.75f : ((r % 3 == 1) ? -0.25f : 0.5f);
    classifier_stats[r] = 0.0f;
    classifier_stats[kRows + r] = 0.0f;
  }
  ops::ClassifierForward(classifier, logits, rl_targets.data(), losses);
  ops::ClassifierBackward(classifier, logits, rl_targets.data(), dlogits);

  // The device-side sum of the per-row losses.
  float* loss_sum = AllocOf<float>(1);
  *loss_sum = 0.0f;
  ops::LossSumForward(losses, kRows, kRows, false, loss_sum);

  // The global gradient norm: three spans, a clip, and the two scalars.
  const int spans = 3;
  const float* const grad_list[spans] = {grads.c_q_grad, grads.c_fc_grad,
                                         grads.c_proj_mlp_grad};
  // Three spans of the smallest size that still exercises the launch: the
  // emulated entry dispatches a block budget per span, and the whole gradient
  // would spend the replay's wall-clock budget on one reduction.
  const int grad_counts[spans] = {kMlpDim, kMlpDim, kMlpDim};
  const float** grads_dev = AllocOf<const float*>(spans);
  int* counts_dev = AllocOf<int>(spans);
  for (int i = 0; i < spans; ++i) {
    grads_dev[i] = grad_list[i];
    counts_dev[i] = grad_counts[i];
  }
  float* norm_out = AllocOf<float>(1);
  float* scale_out = AllocOf<float>(1);
  ops::GradNormForward(grads_dev, counts_dev, spans, 1.0f, norm_out, scale_out);

  // `ScalarDot`, which the block reaches through no other entry at this shape.
  float* dot_out = AllocOf<float>(1);
  *dot_out = 0.0f;
  kernels::ScalarDot(emb_norm, x, kRows * kHidden, dot_out, 0.5f, false);

  // One optimizer update of each kind. The fp32 build passes one buffer for the
  // AdamW master and its compute copy, which is the aliasing the seam states.
  const int n = kHidden * kQueryDim;
  float* master = AllocOf<float>(n);
  float* moment1 = AllocOf<float>(n);
  float* moment2 = AllocOf<float>(n);
  FillF(master, n, 51);
  for (int i = 0; i < n; ++i) {
    moment1[i] = 0.0f;
    moment2[i] = 0.0f;
  }
  AdamWParams adam;
  adam.lr = 0.01f;
  adam.weight_decay = 0.1f;
  adam.step = 1;
  kernels::AdamWUpdate(n, adam, master, master, grads.c_q_grad, moment1,
                       moment2);

  // One small square parameter matrix for the Muon step.
  constexpr int kMuonDim = 16;
  const int muon_count = kMuonDim * kMuonDim;
  float* stacked_grads = AllocOf<float>(muon_count);
  float* stacked_master = AllocOf<float>(muon_count);
  float* muon_buf1 = AllocOf<float>(muon_count);
  float* muon_buf2 = AllocOf<float>(kMuonDim);
  FillF(stacked_grads, muon_count, 61);
  FillF(stacked_master, muon_count, 62);
  for (int i = 0; i < muon_count; ++i) muon_buf1[i] = 0.0f;
  for (int i = 0; i < kMuonDim; ++i) muon_buf2[i] = 0.0f;
  MuonParams muon;
  muon.num_params = 1;
  muon.rows = kMuonDim;
  muon.cols = kMuonDim;
  muon.lr = 0.01f;
  muon.ns_steps = 3;
  kernels::MuonUpdate(muon, stacked_grads, stacked_master,
                      reinterpret_cast<ComputeType*>(stacked_master), muon_buf1,
                      muon_buf2);

  // The fp8 quantizer keeps a leg even though the scaled GEMM is delegated.
  constexpr int kFp8Count = 32;
  ComputeType* fp8_src = AllocOf<ComputeType>(kFp8Count);
  std::uint8_t* fp8_dst = AllocOf<std::uint8_t>(kFp8Count);
  float* fp8_dequant = AllocOf<float>(1);
  Fill(fp8_src, kFp8Count, 71);
  QuantizeFp8Params quantize;
  quantize.count = kFp8Count;
  kernels::QuantizeFp8(quantize, fp8_src, fp8_dst, fp8_dequant);

  kernels::Synchronize();
}

}  // namespace replay
}  // namespace test
}  // namespace nanochat
