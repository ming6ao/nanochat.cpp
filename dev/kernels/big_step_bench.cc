// The big training step's pass families that no per-family benchmark covers:
// classifier, embedding, value gate, smear, and AdamW. Each row states the
// family, phase, precision, traffic, and the big shape, so a trace family
// budget can compare with a measured row.
//
// The benchmark is a shared prototype under `dev/kernels/`, beside
// `qk_prep_bench`. The production kernels are the seam entries of
// `backends/cuda/kernels/`. The timing is the shared protocol of
// `backends/cuda/kernels/testing/bench_protocol.h`.
//
//   tools/nanochat bench big_step_bench -- --profile big --json

#include <cstdio>
#include <string>
#include <vector>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::AdamWParams;
using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::BenchRow;
using nanochat::ClassifierParams;
using nanochat::ComputeType;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::DevBuf;
using nanochat::dev::Harness;
using nanochat::dev::MeasureRow;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;
using nanochat::kernels::AdamWUpdate;
using nanochat::kernels::ClassifierBackward;
using nanochat::kernels::ClassifierForward;
using nanochat::kernels::EmbeddingBackward;
using nanochat::kernels::EmbeddingForward;
using nanochat::kernels::Memset;
using nanochat::kernels::SmearBackward;
using nanochat::kernels::SmearForward;
using nanochat::kernels::SmearParams;
using nanochat::kernels::ValueGateBackward;
using nanochat::kernels::ValueGateForward;

constexpr char kUsage[] = "usage: big_step_bench [--profile big] [options]";
constexpr char kShape[] = "B=16 T=1024 H=10 KV=5 D=128 wl=mixed L=20";

constexpr int kRows = 16384;  // big rows = batch 16 * sequence 1024
constexpr int kHidden = 1280;
constexpr int kKvHeads = 5;
constexpr int kHeadDim = 128;
constexpr int kVocab = 32768;
constexpr int kSmearChannels = 24;

void Zero(void* ptr, std::size_t bytes) { Memset(ptr, 0, bytes); }

// One row with the common big-shape identity.
template <typename Fn>
void Measure(BenchReport* report, Harness* harness, const char* name,
             const char* family, const char* phase, double bytes, int iters,
             Fn&& call) {
  BenchRow row;
  row.name = name;
  row.shape = kShape;
  row.family = family;
  row.phase = phase;
  row.bytes = bytes;
  MeasureRow(report, harness, row, /*flops=*/0.0, iters, call);
}

void RunClassifier(BenchReport* report, Harness* harness, Rng* rng) {
  const std::size_t logits =
      static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kVocab);
  DevBuf<ComputeType> values(logits);
  DevBuf<ComputeType> dlogits(logits);
  std::vector<int> targets(static_cast<std::size_t>(kRows), 0);
  DevBuf<float> losses(kRows);
  DevBuf<float> stats(2 * kRows);
  Zero(values.ptr, logits * sizeof(ComputeType));
  Zero(dlogits.ptr, logits * sizeof(ComputeType));
  ClassifierParams params;
  params.rows = kRows;
  params.vocab_size = kVocab;
  params.padded_vocab_size = kVocab;
  params.softcap = 15.0f;
  params.ignore_index = -1;
  // The mean cross-entropy loss is a forward cost. The logits are read once,
  // the losses and the row statistics are written.
  const double forward_bytes =
      static_cast<double>(logits) * sizeof(ComputeType) + 2.0 * kRows * 4.0;
  Measure(report, harness, "classifier:big:fwd", "classifier", "forward",
          forward_bytes, 5, [&] {
            ClassifierForward(params, values.ptr, targets.data(), losses.ptr,
                              stats.ptr);
          });
  const double backward_bytes =
      2.0 * static_cast<double>(logits) * sizeof(ComputeType) +
      2.0 * kRows * 4.0;
  Measure(report, harness, "classifier:big:bwd", "classifier", "backward",
          backward_bytes, 5, [&] {
            ClassifierBackward(params, values.ptr, targets.data(), dlogits.ptr,
                               stats.ptr, 1.0f);
          });
  (void)rng;
}

void RunEmbedding(BenchReport* report, Harness* harness) {
  const int tokens = kRows;
  const int dim = kHidden;
  std::vector<int> ids(static_cast<std::size_t>(tokens), 0);
  const std::size_t table =
      static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(dim);
  DevBuf<ComputeType> weights(table);
  DevBuf<ComputeType> out(static_cast<int>(table));
  DevBuf<ComputeType> dout(static_cast<int>(table));
  DevBuf<float> dtable(static_cast<int>(table));
  Zero(weights.ptr, table * sizeof(ComputeType));
  Zero(out.ptr, table * sizeof(ComputeType));
  Zero(dout.ptr, table * sizeof(ComputeType));
  Zero(dtable.ptr, table * sizeof(float));
  const double forward_bytes =
      static_cast<double>(kRows) * kHidden * 2.0 * sizeof(ComputeType);
  Measure(report, harness, "embedding:big:fwd", "embedding", "forward",
          forward_bytes, 20, [&] {
            EmbeddingForward(tokens, dim, ids.data(), weights.ptr, out.ptr);
          });
  const double backward_bytes =
      static_cast<double>(kRows) * kHidden *
      (static_cast<double>(sizeof(ComputeType)) + 2.0 * sizeof(float));
  Measure(report, harness, "embedding:big:bwd", "embedding", "backward",
          backward_bytes, 20, [&] {
            EmbeddingBackward(tokens, dim, ids.data(), dout.ptr, dtable.ptr);
          });
}

void RunValueGate(BenchReport* report, Harness* harness) {
  const int tokens = kRows;
  const int kv_dim = kKvHeads * kHeadDim;
  DevBuf<ComputeType> h(tokens * kHidden);
  DevBuf<ComputeType> ve(tokens * kv_dim);
  DevBuf<ComputeType> v(tokens * kv_dim);
  DevBuf<ComputeType> gate(tokens * kKvHeads);
  DevBuf<ComputeType> gate_w(kKvHeads * 12);
  DevBuf<ComputeType> dv(tokens * kv_dim);
  DevBuf<ComputeType> dh(tokens * kHidden);
  DevBuf<ComputeType> dve(tokens * kv_dim);
  DevBuf<float> gate_w_grad(kKvHeads * 12);
  Zero(h.ptr, static_cast<std::size_t>(tokens) * kHidden * sizeof(ComputeType));
  Zero(ve.ptr, static_cast<std::size_t>(tokens) * kv_dim * sizeof(ComputeType));
  Zero(v.ptr, static_cast<std::size_t>(tokens) * kv_dim * sizeof(ComputeType));
  Zero(gate.ptr,
       static_cast<std::size_t>(tokens) * kKvHeads * sizeof(ComputeType));
  Zero(gate_w.ptr,
       static_cast<std::size_t>(kKvHeads) * 12 * sizeof(ComputeType));
  Zero(dv.ptr, static_cast<std::size_t>(tokens) * kv_dim * sizeof(ComputeType));
  Zero(dh.ptr,
       static_cast<std::size_t>(tokens) * kHidden * sizeof(ComputeType));
  Zero(dve.ptr,
       static_cast<std::size_t>(tokens) * kv_dim * sizeof(ComputeType));
  Zero(gate_w_grad.ptr,
       static_cast<std::size_t>(kKvHeads) * 12 * sizeof(float));
  const double forward_bytes = (static_cast<double>(tokens) * 12.0 +
                                3.0 * static_cast<double>(tokens) * kv_dim) *
                               sizeof(ComputeType);
  Measure(report, harness, "value_gate:big:fwd", "value_gate", "forward",
          forward_bytes, 20, [&] {
            ValueGateForward(tokens, kHidden, kKvHeads, kHeadDim, h.ptr, ve.ptr,
                             gate_w.ptr, v.ptr, gate.ptr);
          });
  const double backward_bytes =
      (3.0 * static_cast<double>(tokens) * kv_dim +
       2.0 * static_cast<double>(tokens) * 12.0) *
          sizeof(ComputeType) +
      static_cast<double>(tokens) * kKvHeads * sizeof(ComputeType);
  Measure(report, harness, "value_gate:big:bwd", "value_gate", "backward",
          backward_bytes, 20, [&] {
            ValueGateBackward(tokens, kHidden, kKvHeads, kHeadDim, h.ptr,
                              ve.ptr, gate_w.ptr, gate.ptr, dv.ptr,
                              gate_w_grad.ptr, dh.ptr, dve.ptr);
          });
}

void RunSmear(BenchReport* report, Harness* harness) {
  const int batch = 16;
  const int seq = 1024;
  const int rows = batch * seq;
  DevBuf<ComputeType> emb(rows * kHidden);
  DevBuf<ComputeType> x0(rows * kHidden);
  DevBuf<ComputeType> d_x0(rows * kHidden);
  DevBuf<ComputeType> de(rows * kHidden);
  DevBuf<ComputeType> gate_w(kSmearChannels);
  DevBuf<float> sig(rows);
  DevBuf<float> gate_w_grad(kSmearChannels);
  DevBuf<float> lambda_grad(1);
  Zero(emb.ptr, static_cast<std::size_t>(rows) * kHidden * sizeof(ComputeType));
  Zero(x0.ptr, static_cast<std::size_t>(rows) * kHidden * sizeof(ComputeType));
  Zero(d_x0.ptr,
       static_cast<std::size_t>(rows) * kHidden * sizeof(ComputeType));
  Zero(de.ptr, static_cast<std::size_t>(rows) * kHidden * sizeof(ComputeType));
  Zero(gate_w.ptr,
       static_cast<std::size_t>(kSmearChannels) * sizeof(ComputeType));
  Zero(gate_w_grad.ptr,
       static_cast<std::size_t>(kSmearChannels) * sizeof(float));
  Zero(lambda_grad.ptr, sizeof(float));
  SmearParams params;
  params.batch = batch;
  params.seq = seq;
  params.hidden = kHidden;
  params.channels = kSmearChannels;
  params.lambda = nanochat::ScalarArg(0.5f);
  const double forward_bytes =
      2.0 * static_cast<double>(rows) * kHidden * sizeof(ComputeType);
  Measure(report, harness, "smear:big:fwd", "smear", "forward", forward_bytes,
          20,
          [&] { SmearForward(params, emb.ptr, gate_w.ptr, x0.ptr, sig.ptr); });
  const double backward_bytes =
      3.0 * static_cast<double>(rows) * kHidden * sizeof(ComputeType);
  Measure(report, harness, "smear:big:bwd", "smear", "backward", backward_bytes,
          10, [&] {
            SmearBackward(params, emb.ptr, gate_w.ptr, sig.ptr, d_x0.ptr,
                          gate_w_grad.ptr, lambda_grad.ptr, de.ptr);
          });
}

void RunAdamW(BenchReport* report, Harness* harness) {
  // The big profile's AdamW parameter count: 293.6M elements.
  const int n = 293600000;
  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
  DevBuf<float> master(n);
  DevBuf<ComputeType> value(n);
  DevBuf<float> grad(n);
  DevBuf<float> m(n);
  DevBuf<float> v(n);
  Zero(master.ptr, bytes);
  Zero(value.ptr, static_cast<std::size_t>(n) * sizeof(ComputeType));
  Zero(grad.ptr, bytes);
  Zero(m.ptr, bytes);
  Zero(v.ptr, bytes);
  AdamWParams params;
  params.lr = 0.01f;
  params.beta1 = 0.8f;
  params.beta2 = 0.95f;
  params.eps = 1e-10f;
  params.weight_decay = 0.0f;
  params.step = 1;
  params.grad_scale = nanochat::ScalarArg(1.0f);
  // The update reads the gradient, the two moments, and the master, and
  // writes the master and the compute copy.
  const double traffic =
      static_cast<double>(n) *
      (3.0 * sizeof(float) + sizeof(float) + sizeof(ComputeType));
  Measure(report, harness, "optimizer:adamw:big", "optimizer", "optimizer",
          traffic, 5, [&] {
            AdamWUpdate(n, params, master.ptr, value.ptr, grad.ptr, m.ptr,
                        v.ptr);
          });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  for (int i = 1; i < argc; ++i) {
    const nanochat::BenchParse parsed =
        nanochat::ConsumeBenchOption(argc, argv, &i, &options);
    if (parsed == nanochat::BenchParse::kConsumed) continue;
    if (parsed != nanochat::BenchParse::kNotMine) {
      return nanochat::BenchUsage(kUsage, parsed);
    }
    const std::string arg(argv[i]);
    if (arg == "--profile" && i + 1 < argc) {
      const std::string value(argv[++i]);
      if (value != "big") {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
    } else {
      return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
    }
  }

  BenchReport report;
  report.UseDevicePeak(BenchDeviceName());
  report.SetStatistic(options.statistic);
  Harness harness(options);
  harness.Init();
  Rng rng;

  RunClassifier(&report, &harness, &rng);
  RunEmbedding(&report, &harness);
  RunValueGate(&report, &harness);
  RunSmear(&report, &harness);
  RunAdamW(&report, &harness);

  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  report.Print(options);
  return 0;
}
