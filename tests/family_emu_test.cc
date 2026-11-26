// tests/family_emu_test.cc -- the emulation engine's second acceptance check.
//
// `kernel_emu_test` compares the families the first cut of the engine carried.
// This one compares the rest of the arithmetic the training step calls, so that
// every entry point with device code has an off-GPU value check. The four
// reduction entry points sit in `reduction_emu_test`, because a grid of a few
// hundred blocks of a few hundred threads costs a context switch per thread per
// barrier, and that budget does not belong in the inner loop.
//
//   * AdamW, by several sequential steps, so bias correction and the decoupled
//     weight decay both move;
//   * the embedding lookup and its scatter-add gradient, with a repeated token
//     and a repeated row, which is what makes the accumulating form a check;
//   * the classifier's cross-entropy forward with the logit softcap, the
//     log-sum-exp statistics, and the padded vocabulary, and its backward;
//   * the smear's gate forward and its backwards, including the last-block
//     combine that fixes the summation order across rows;
//   * the query and key preparation, in place and into the head-major
//     destination, with the grouped-query widening.
//
// The reference is `//backends/cpu`: the same seam, the same arithmetic, and
// the same tolerance rule. The device code under test is the real source, which
// the host compiler compiles through `tools/cuda_sim/emu/cuda_emu.h`.
//
// CPU only: no GPU, no driver, no toolkit.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/emu_compare.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::AdamWParams;
using nanochat::ClassifierParams;
using nanochat::ComputeType;
using nanochat::QkPrepParams;
using nanochat::kernels::SmearParams;
using nanochat::test::emu::ExpectClose;
using nanochat::test::emu::Failures;
using nanochat::test::emu::Format;
using nanochat::test::emu::MakeInput;
using nanochat::test::emu::ToFloat;
using nanochat::test::emu::ToStorage;

// --- AdamW ------------------------------------------------------------------

void CheckAdamW(int n, int steps) {
  AdamWParams params;
  params.lr = 0.05f;
  params.beta1 = 0.9f;
  params.beta2 = 0.999f;
  params.eps = 1e-8f;
  params.weight_decay = 0.01f;

  const std::vector<float> start =
      MakeInput(static_cast<std::size_t>(n), 2.0f, 3);
  const std::vector<float> grad =
      MakeInput(static_cast<std::size_t>(n), 1.0f, 5);
  float grad_scale = 1.0f;

  std::vector<float> master_ref = start;
  std::vector<float> master_emu = start;
  std::vector<ComputeType> value_ref = ToStorage(start);
  std::vector<ComputeType> value_emu = ToStorage(start);
  std::vector<float> m_ref(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> m_emu(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> v_ref(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> v_emu(static_cast<std::size_t>(n), 0.0f);

  for (int step = 1; step <= steps; ++step) {
    params.step = step;
    params.grad_scale = nanochat::ScalarArg(grad_scale);
    nanochat::kernels::AdamWUpdate(n, params, master_ref.data(),
                                   value_ref.data(), grad.data(), m_ref.data(),
                                   v_ref.data());
    nanochat::kernels::EmuAdamWUpdate(n, params, master_emu.data(),
                                      value_emu.data(), grad.data(),
                                      m_emu.data(), v_emu.data());
    const std::string what = Format("adamw n=%d step=%d", n, step);
    ExpectClose(master_emu, master_ref, what + " master");
    ExpectClose(ToFloat(value_emu), ToFloat(value_ref), what + " value");
    ExpectClose(m_emu, m_ref, what + " first moment");
    ExpectClose(v_emu, v_ref, what + " second moment");
  }
}

// --- Embedding --------------------------------------------------------------

void CheckEmbedding(int tokens, int dim) {
  // One row is requested twice, so the scatter-add accumulates instead of
  // storing, which is the form a per-row store would pass by luck.
  std::vector<int> ids = {2, 0, 2, 1, 0, 2, 1, 0};
  ids.resize(static_cast<std::size_t>(tokens));
  const int table_rows = 3;
  std::vector<ComputeType> table = ToStorage(
      MakeInput(static_cast<std::size_t>(table_rows) * dim, 1.0f, 11));

  std::vector<ComputeType> out_ref(static_cast<std::size_t>(tokens) * dim);
  std::vector<ComputeType> out_emu(static_cast<std::size_t>(tokens) * dim);
  nanochat::kernels::EmbeddingForward(tokens, dim, ids.data(), table.data(),
                                      out_ref.data());
  nanochat::kernels::EmuEmbeddingForward(tokens, dim, ids.data(), table.data(),
                                         out_emu.data());
  ExpectClose(ToFloat(out_emu), ToFloat(out_ref),
              Format("embedding forward tokens=%d dim=%d", tokens, dim));

  const std::vector<float> dout =
      MakeInput(static_cast<std::size_t>(tokens) * dim, 1.0f, 13);
  std::vector<ComputeType> dout_c = ToStorage(dout);
  std::vector<float> dtable_ref(static_cast<std::size_t>(table_rows) * dim,
                                0.0f);
  std::vector<float> dtable_emu(static_cast<std::size_t>(table_rows) * dim,
                                0.0f);
  nanochat::kernels::EmbeddingBackward(tokens, dim, ids.data(), dout_c.data(),
                                       dtable_ref.data());
  nanochat::kernels::EmuEmbeddingBackward(tokens, dim, ids.data(),
                                          dout_c.data(), dtable_emu.data());
  ExpectClose(dtable_emu, dtable_ref,
              Format("embedding backward tokens=%d dim=%d", tokens, dim));
}

// --- Classifier -------------------------------------------------------------

void CheckClassifier(int rows, int vocab, int padded) {
  ClassifierParams params;
  params.rows = rows;
  params.vocab_size = vocab;
  params.padded_vocab_size = padded;
  params.softcap = 15.0f;
  params.ignore_index = -1;
  std::vector<float> row_scale = {1.0f, 0.5f, 1.5f, 0.0f};
  row_scale.resize(static_cast<std::size_t>(rows));
  params.row_scale = row_scale.data();

  const std::vector<ComputeType> logits =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * padded, 6.0f, 17));
  // One target is the ignored index, and one is the last real token, so both
  // the masked row and the vocabulary edge are exercised.
  std::vector<int> targets = {0, vocab - 1, -1, 2};
  targets.resize(static_cast<std::size_t>(rows));

  std::vector<float> loss_ref(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> loss_emu(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> stats_ref(static_cast<std::size_t>(rows) * 2, 0.0f);
  std::vector<float> stats_emu(static_cast<std::size_t>(rows) * 2, 0.0f);
  nanochat::kernels::ClassifierForward(params, logits.data(), targets.data(),
                                       loss_ref.data(), stats_ref.data());
  nanochat::kernels::EmuClassifierForward(params, logits.data(), targets.data(),
                                          loss_emu.data(), stats_emu.data());
  const std::string what =
      Format("classifier rows=%d vocab=%d padded=%d", rows, vocab, padded);
  ExpectClose(loss_emu, loss_ref, what + " loss");
  ExpectClose(stats_emu, stats_ref, what + " stats");

  std::vector<ComputeType> dlogits_ref(static_cast<std::size_t>(rows) * padded);
  std::vector<ComputeType> dlogits_emu(static_cast<std::size_t>(rows) * padded);
  nanochat::kernels::ClassifierBackward(params, logits.data(), targets.data(),
                                        dlogits_ref.data(), stats_ref.data(),
                                        1.0f);
  nanochat::kernels::EmuClassifierBackward(params, logits.data(),
                                           targets.data(), dlogits_emu.data(),
                                           stats_emu.data(), 1.0f);
  ExpectClose(ToFloat(dlogits_emu), ToFloat(dlogits_ref), what + " dlogits");
}

// --- Smear ------------------------------------------------------------------

void CheckSmear(int batch, int seq, int hidden, int channels) {
  SmearParams params;
  params.batch = batch;
  params.seq = seq;
  params.hidden = hidden;
  params.channels = channels;
  params.lambda = nanochat::ScalarArg(0.25f);

  const int rows = batch * seq;
  const std::vector<ComputeType> emb_norm =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 1.0f, 53));
  const std::vector<ComputeType> gate_w =
      ToStorage(MakeInput(static_cast<std::size_t>(channels), 1.0f, 59));
  const std::vector<ComputeType> x0 =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 2.0f, 61));

  std::vector<ComputeType> x0_ref = x0;
  std::vector<ComputeType> x0_emu = x0;
  std::vector<float> sig_ref(static_cast<std::size_t>(rows), 0.0f);
  std::vector<float> sig_emu(static_cast<std::size_t>(rows), 0.0f);
  nanochat::kernels::SmearForward(params, emb_norm.data(), gate_w.data(),
                                  x0_ref.data(), sig_ref.data());
  nanochat::kernels::EmuSmearForward(params, emb_norm.data(), gate_w.data(),
                                     x0_emu.data(), sig_emu.data());
  const std::string what = Format("smear batch=%d seq=%d hidden=%d channels=%d",
                                  batch, seq, hidden, channels);
  ExpectClose(ToFloat(x0_emu), ToFloat(x0_ref), what + " x0");
  ExpectClose(sig_emu, sig_ref, what + " sig");

  const std::vector<ComputeType> d_x0 =
      ToStorage(MakeInput(static_cast<std::size_t>(rows) * hidden, 1.0f, 67));
  std::vector<float> gate_grad_ref(static_cast<std::size_t>(channels), 0.0f);
  std::vector<float> gate_grad_emu(static_cast<std::size_t>(channels), 0.0f);
  float lambda_ref = 0.0f;
  float lambda_emu = 0.0f;
  std::vector<ComputeType> de_ref(static_cast<std::size_t>(rows) * hidden);
  std::vector<ComputeType> de_emu(static_cast<std::size_t>(rows) * hidden);
  nanochat::kernels::SmearBackward(
      params, emb_norm.data(), gate_w.data(), sig_ref.data(), d_x0.data(),
      gate_grad_ref.data(), &lambda_ref, de_ref.data());
  nanochat::kernels::EmuSmearBackward(
      params, emb_norm.data(), gate_w.data(), sig_emu.data(), d_x0.data(),
      gate_grad_emu.data(), &lambda_emu, de_emu.data());
  ExpectClose(gate_grad_emu, gate_grad_ref, what + " gate weight gradient");
  ExpectClose({lambda_emu}, {lambda_ref}, what + " lambda gradient");
  ExpectClose(ToFloat(de_emu), ToFloat(de_ref), what + " de");
}

// --- QkPrep -----------------------------------------------------------------

void CheckQkPrep(bool head_major) {
  QkPrepParams params;
  params.batch = 1;
  params.seq = 4;
  params.num_heads = 4;
  params.num_kv_heads = 2;
  params.head_dim = 4;
  params.eps = 1e-6f;
  params.scale = 0.7f;
  params.q_head_major = head_major;

  const int q_count =
      params.batch * params.seq * params.num_heads * params.head_dim;
  const int k_count =
      params.batch * params.seq * params.num_kv_heads * params.head_dim;
  const std::vector<ComputeType> q =
      ToStorage(MakeInput(static_cast<std::size_t>(q_count), 1.0f, 71));
  const std::vector<ComputeType> k =
      ToStorage(MakeInput(static_cast<std::size_t>(k_count), 1.0f, 73));
  const int half = params.head_dim / 2;
  std::vector<float> cos_table(static_cast<std::size_t>(params.seq) * half);
  std::vector<float> sin_table(cos_table.size());
  for (int t = 0; t < params.seq; ++t) {
    for (int d = 0; d < half; ++d) {
      const float angle = 0.15f * static_cast<float>(t * half + d + 1);
      cos_table[static_cast<std::size_t>(t) * half + d] = std::cos(angle);
      sin_table[static_cast<std::size_t>(t) * half + d] = std::sin(angle);
    }
  }

  std::vector<ComputeType> q_ref = q;
  std::vector<ComputeType> q_emu = q;
  std::vector<ComputeType> k_ref = k;
  std::vector<ComputeType> k_emu = k;
  std::vector<ComputeType> q_out_ref(static_cast<std::size_t>(q_count));
  std::vector<ComputeType> q_out_emu(static_cast<std::size_t>(q_count));
  QkPrepParams ref_params = params;
  QkPrepParams emu_params = params;
  ref_params.q_out = q_out_ref.data();
  emu_params.q_out = q_out_emu.data();

  nanochat::kernels::QkPrepForward(ref_params, cos_table.data(),
                                   sin_table.data(), q_ref.data(),
                                   k_ref.data());
  nanochat::kernels::EmuQkPrepForward(emu_params, cos_table.data(),
                                      sin_table.data(), q_emu.data(),
                                      k_emu.data());
  const std::string what =
      Format("qk prep head_major=%d", static_cast<int>(head_major));
  if (head_major) {
    ExpectClose(ToFloat(q_out_emu), ToFloat(q_out_ref),
                what + " q destination");
  } else {
    ExpectClose(ToFloat(q_emu), ToFloat(q_ref), what + " q");
  }
  ExpectClose(ToFloat(k_emu), ToFloat(k_ref), what + " k");

  const std::vector<ComputeType> dq =
      ToStorage(MakeInput(static_cast<std::size_t>(q_count), 1.0f, 79));
  const std::vector<ComputeType> dk =
      ToStorage(MakeInput(static_cast<std::size_t>(k_count), 1.0f, 83));
  std::vector<ComputeType> dq_ref(q_count);
  std::vector<ComputeType> dq_emu(q_count);
  std::vector<ComputeType> dk_ref(k_count);
  std::vector<ComputeType> dk_emu(k_count);
  nanochat::kernels::QkPrepBackward(params, cos_table.data(), sin_table.data(),
                                    dq.data(), dk.data(), dq_ref.data(),
                                    dk_ref.data());
  nanochat::kernels::EmuQkPrepBackward(params, cos_table.data(),
                                       sin_table.data(), dq.data(), dk.data(),
                                       dq_emu.data(), dk_emu.data());
  ExpectClose(ToFloat(dq_emu), ToFloat(dq_ref), what + " dq");
  ExpectClose(ToFloat(dk_emu), ToFloat(dk_ref), what + " dk");
}

// Every case. `main` runs this in both schedule orders.
void RunCases() {
  CheckAdamW(4, 3);
  CheckAdamW(17, 2);

  CheckEmbedding(8, 3);
  CheckEmbedding(8, 4);

  CheckClassifier(4, 6, 8);
  CheckClassifier(3, 5, 5);

  CheckSmear(2, 3, 4, 2);
  CheckSmear(1, 2, 8, 5);

  CheckQkPrep(false);
  CheckQkPrep(true);
}

}  // namespace

int main() {
  nanochat::RequireSandboxOrDie("test");

  if (nanochat::test::emu::RunBothOrders(&RunCases) != 0) {
    std::printf("%d check(s) failed\n", Failures());
    return 1;
  }
  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  std::printf("family emu: all checks passed (%lld launches, max block %zu)\n",
              static_cast<long long>(stats.launches), stats.max_block_threads);
  return 0;
}
