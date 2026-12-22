// The rate report of the attention family, on the one architecture that carries
// a fused forward tile.
//
// **One binary, two arms, one build.** The forward is measured on the Hopper
// tile and on the batched cuBLAS decomposition, which is the baseline and the
// fallback. `--paths` names them, `--shapes` names the workloads, and one run
// states one document. The backward is measured once, because the family of
// Part 7 is the shipped backward and the tile has no backward of its own.
//
// **The build.** The tile states `archs = ["sm_90a"]` on its own target and
// compiles only in a bf16 or fp8 build, so this target states the same
// architecture and a build of another precision stops at the assertion below.
// The target carries `manual`, so the default loop of `//...` never tries it at
// the tree's own architecture.
//
//   tools/nanochat bench attention_bench
//   tools/nanochat bench attention_bench -- --shapes production,ladder --json
//
// **The necessary work.** A row's rate divides by the query-key pairs the mask
// leaves visible, so `work_ratio` states the dense pairs over the necessary
// ones and a tile that recomputes shows it.
//
// See backends/cuda/kernels/README.md and.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/attention_bench.h"
#include "backends/cuda/kernels/attention_hopper.h"
#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::AttentionParams;
using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::BenchRow;
using nanochat::ComputeType;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::DevBuf;
using nanochat::dev::Harness;
using nanochat::dev::MeasureRow;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;
using nanochat::kernels::AttentionArm;
using nanochat::kernels::NamedAttentionArm;
using nanochat::kernels::SelectAttentionArm;
using nanochat::kernels::UseHopperAttention;
using nanochat::kernels::UseHopperAttentionBackward;

constexpr char kUsage[] =
    "usage: attention_benchmark "
    "[--shapes production|ladder|medium|all] "
    "[--paths tile|cublas|bwd|softmax|transpose|all]";
constexpr char kMediumShape[] = "B=27 T=2048 H=10 KV=5 D=128 wl=mixed L=20";
constexpr int kMediumLayers = 20;
constexpr int kMediumShortLayers = 13;
constexpr int kMediumFullLayers = 7;
// The model's short window for a sequence of 2048 tokens: a quarter of the
// context rounded up to a 128-token tile, which is `Config::short_window()`.
constexpr int kMediumShortWindow = 512;

// The tile's source is selected on the build's precision, so a build that names
// none of the two can reach neither the tile nor this report of it.
static_assert(nanochat::kComputeIsBf16,
              "attention_benchmark needs a bf16 or fp8 build: the Hopper tile "
              "compiles only in one, so an fp32 build has no arm to measure");

// The visible query-key pairs summed over the query rows of one head: the
// necessary work of a row, with the causal and window masks applied.
long long VisiblePairs(const AttentionParams& p) {
  const long long kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  long long pairs = 0;
  for (long long t = 0; t < p.seq; ++t) {
    const long long qpos = kv_len - p.seq + t;
    for (long long j = 0; j < kv_len; ++j) {
      if (p.causal && j > qpos) continue;
      if (p.window_left >= 0 && qpos - j > p.window_left) continue;
      if (p.window_right >= 0 && j - qpos > p.window_right) continue;
      ++pairs;
    }
  }
  return pairs;
}

// The shape string every arm of one shape states, so a tile row and its
// baseline row join on one identity.
std::string ShapeOf(const AttentionParams& p) {
  const int kv_heads = p.num_kv_heads > 0 ? p.num_kv_heads : p.num_heads;
  char shape[128];
  std::snprintf(shape, sizeof(shape), "B=%d T=%d H=%d KV=%d D=%d wl=%d",
                p.batch, p.seq, p.num_heads, kv_heads, p.head_dim,
                p.window_left);
  return shape;
}

// The element counts of one shape: the query rows, and the key and value rows.
int QueryCount(const AttentionParams& p) {
  return p.batch * p.seq * p.num_heads * p.head_dim;
}

int KeyValueCount(const AttentionParams& p) {
  const int kv_heads = p.num_kv_heads > 0 ? p.num_kv_heads : p.num_heads;
  const int kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  return p.batch * kv_len * kv_heads * p.head_dim;
}

// The query in the layout the run asked for. The permutation runs on the host
// before the measurement, so a head-major row states the kernel's time.
std::vector<float> QueryHost(const AttentionParams& p, Rng* rng) {
  const int dim = p.head_dim;
  const int heads = p.num_heads;
  const int count = QueryCount(p);
  std::vector<float> host = RandomVec(count, rng);
  if (!p.q_head_major) return host;
  std::vector<float> permuted(host.size());
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.seq; ++t) {
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < dim; ++d) {
          const std::size_t stream =
              ((static_cast<std::size_t>(b) * p.seq + t) * heads + h) * dim + d;
          const std::size_t head_major =
              ((static_cast<std::size_t>(b) * heads + h) * p.seq + t) * dim + d;
          permuted[head_major] = host[stream];
        }
      }
    }
  }
  return permuted;
}

// The operands of one shape. Every arm of the shape reads the same buffers, so
// the arms of one run are one measurement of one workload.
struct Operands {
  DevBuf<ComputeType> q;
  DevBuf<ComputeType> k;
  DevBuf<ComputeType> v;
  DevBuf<ComputeType> out;
  DevBuf<ComputeType> dout;
  DevBuf<ComputeType> dq;
  DevBuf<ComputeType> dk;
  DevBuf<ComputeType> dv;
  DevBuf<float> stats;
  // The traffic of one forward call: the query and the output, and the key and
  // the value cache the call reads.
  double forward_bytes = 0.0;

  Operands(const AttentionParams& p, Rng* rng)
      : q(ToStorage(QueryHost(p, rng))),
        k(ToStorage(RandomVec(KeyValueCount(p), rng))),
        v(ToStorage(RandomVec(KeyValueCount(p), rng))),
        out(QueryCount(p)),
        dout(ToStorage(RandomVec(QueryCount(p), rng))),
        dq(QueryCount(p)),
        dk(KeyValueCount(p)),
        dv(KeyValueCount(p)),
        stats(nanochat::AttentionStatsCount(p)) {
    forward_bytes =
        (2.0 * QueryCount(p) + 2.0 * KeyValueCount(p)) * sizeof(ComputeType) +
        stats.count * sizeof(float);
  }
};

// The paths a run names: the tile and the batched decomposition for the
// forward, and the shipped backward for the gradients. The backward has one
// arm, because the tree has one fused backward; a shape it refuses takes the
// banded or the dense path inside `AttentionBackward`, and a row states that
// answer rather than an arm this binary does not hold.
struct Paths {
  bool tile = true;
  bool cublas = true;
  bool bwd = true;
  bool softmax = false;
  bool transpose = false;
};

// Reads a comma list of path names. Returns false on a name this benchmark does
// not state.
bool ParsePaths(const std::string& value, Paths* paths) {
  Paths named;
  named.tile = false;
  named.cublas = false;
  named.bwd = false;
  named.softmax = false;
  named.transpose = false;
  std::string current;
  const auto take = [&]() {
    if (current.empty()) return true;
    if (current == "tile") {
      named.tile = true;
    } else if (current == "cublas") {
      named.cublas = true;
    } else if (current == "bwd") {
      named.bwd = true;
    } else if (current == "softmax") {
      named.softmax = true;
    } else if (current == "transpose") {
      named.transpose = true;
    } else if (current == "all") {
      named.tile = true;
      named.cublas = true;
      named.bwd = true;
      named.softmax = true;
      named.transpose = true;
    } else {
      return false;
    }
    current.clear();
    return true;
  };
  for (char c : value) {
    if (c == ',') {
      if (!take()) return false;
    } else if (c != ' ') {
      current.push_back(c);
    }
  }
  if (!take()) return false;
  *paths = named;
  return true;
}

// The work accounting of one shape, in the necessary and the issued pairs.
struct Work {
  double necessary = 0.0;
  double issued = 0.0;
};

Work WorkOf(const AttentionParams& p) {
  const int heads = p.num_heads;
  const int kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  Work work;
  work.necessary = static_cast<double>(p.batch) * heads *
                   static_cast<double>(VisiblePairs(p));
  work.issued = static_cast<double>(p.batch) * heads *
                static_cast<double>(p.seq) * static_cast<double>(kv_len);
  return work;
}

Work MixedWork(const AttentionParams& short_layer,
               const AttentionParams& full_layer) {
  const Work short_work = WorkOf(short_layer);
  const Work full_work = WorkOf(full_layer);
  return {kMediumShortLayers * short_work.necessary +
              kMediumFullLayers * full_work.necessary,
          kMediumShortLayers * short_work.issued +
              kMediumFullLayers * full_work.issued};
}

bool IsFullMediumLayer(int layer) {
  return layer % 3 == 2 || layer == kMediumLayers - 1;
}

template <typename Fn>
void ForEachMediumLayer(const AttentionParams& short_layer,
                        const AttentionParams& full_layer,
                        const Operands& short_ops, const Operands& full_ops,
                        Fn&& fn) {
  for (int layer = 0; layer < kMediumLayers; ++layer) {
    const bool full = IsFullMediumLayer(layer);
    fn(full ? full_layer : short_layer, full ? full_ops : short_ops);
  }
}

// One forward call of one arm, as one row. `flops` is the necessary count: one
// dot product and one value accumulation per visible pair, each two operations
// of the head width.
void MeasureForward(BenchReport* report, Harness* harness,
                    const AttentionParams& p, const Operands& operands,
                    const char* label, AttentionArm arm) {
  const char* path = arm == AttentionArm::kCublas ? "cublas" : "tile";
  SelectAttentionArm(arm);
  if (arm != AttentionArm::kCublas && !UseHopperAttention(p)) {
    // A row of the stand-in would be a launch that did nothing, so the run
    // refuses instead of stating a rate for it.
    std::fprintf(stderr,
                 "attention_benchmark: %s does not take the tile at %s, so the "
                 "run stops instead of stating a stand-in rate\n",
                 label, ShapeOf(p).c_str());
    std::exit(3);
  }

  const Work work = WorkOf(p);
  const double flops = 4.0 * work.necessary * p.head_dim;
  BenchRow row;
  row.name = std::string("attention:") + label + ":" + path;
  row.shape = ShapeOf(p);
  row.family = "attention";
  row.phase = "forward";
  row.bytes = operands.forward_bytes;
  row.work_ratio = work.necessary > 0.0 ? work.issued / work.necessary : 0.0;
  // An iteration count of zero takes the run's own, so `--iters` states
  // every row of the report.
  MeasureRow(report, harness, row, flops, /*iters=*/0, [&] {
    nanochat::kernels::AttentionForward(p, operands.q.ptr, operands.k.ptr,
                                        operands.v.ptr, operands.out.ptr,
                                        operands.stats.ptr);
  });
  // The arm is per call and not per run, so a row hands the shipped answer back
  // to the rows beside it. Without this the backward row would state the arm of
  // the last forward row, which is the baseline.
  SelectAttentionArm(AttentionArm::kAuto);
}

// One backward call, as one row. The tree has one fused backward, so one arm
// states it, and a shape it refuses states the row of the path the seam takes
// instead.
void MeasureBackward(BenchReport* report, Harness* harness,
                     const AttentionParams& p, const Operands& operands,
                     const char* label) {
  // The seam is asked, and not a copy of its rule: a shape the tile refuses
  // reports the row of the path `AttentionBackward` takes for it. The arm is
  // the shipped `kAuto`, so the row states one path and not the answer of a
  // selector a forward row left behind.
  SelectAttentionArm(AttentionArm::kAuto);
  const Work work = WorkOf(p);
  const double flops = 8.0 * work.necessary * p.head_dim;
  BenchRow row;
  row.name = std::string("attention:") + label + ":bwd";
  row.shape = ShapeOf(p);
  row.family = "attention";
  row.phase = "backward";
  row.work_ratio = work.necessary > 0.0 ? work.issued / work.necessary : 0.0;
  // The gradient buffers are read once and written once, and the stats, the
  // forward output, and the cache are read.
  row.bytes = 2.0 *
                  (operands.dq.count + operands.dk.count + operands.dv.count) *
                  sizeof(ComputeType) +
              operands.stats.count * sizeof(float);
  // An iteration count of zero takes the run's own, so `--iters` states
  // every row of the report.
  MeasureRow(report, harness, row, flops, /*iters=*/0, [&] {
    nanochat::kernels::AttentionBackward(
        p, operands.q.ptr, operands.k.ptr, operands.v.ptr, operands.stats.ptr,
        operands.dout.ptr, operands.out.ptr, operands.dq.ptr, operands.dk.ptr,
        operands.dv.ptr);
  });
}

// One shape: the arms the run named, then the backward.
void BenchShape(BenchReport* report, Harness* harness, Rng* rng,
                const AttentionParams& p, const char* label, const Paths& paths,
                bool backward) {
  Operands operands(p, rng);
  if (paths.tile)
    MeasureForward(report, harness, p, operands, label, AttentionArm::kTile);
  if (paths.cublas)
    MeasureForward(report, harness, p, operands, label, AttentionArm::kCublas);
  if (backward && paths.bwd) {
    MeasureBackward(report, harness, p, operands, label);
  }
}

// The base shape of the model: eight layers, batch 8, sequence 512, four query
// heads, full context, head width 128.
AttentionParams BaseShape() {
  AttentionParams p;
  p.batch = 8;
  p.seq = 512;
  p.num_heads = 4;
  p.num_kv_heads = 4;
  p.head_dim = 128;
  p.causal = true;
  p.window_left = -1;
  p.window_right = 0;
  p.kv_len = 0;
  return p;
}

// The shapes the model issues, and the baseline beside each one.
void RunProduction(BenchReport* report, Harness* harness, Rng* rng,
                   const Paths& paths) {
  const AttentionParams base = BaseShape();
  BenchShape(report, harness, rng, base, "d8_s512", paths, /*backward=*/true);

  // The sliding window over a quarter of the context.
  AttentionParams windowed = base;
  windowed.window_left = 128;
  BenchShape(report, harness, rng, windowed, "d8_s512_win128", paths,
             /*backward=*/true);

  // The layout the fused `qk_prep` writes, which is the layout the model runs.
  AttentionParams head_major = windowed;
  head_major.q_head_major = true;
  BenchShape(report, harness, rng, head_major, "d8_s512_win128_head_major",
             paths, /*backward=*/false);

  // Grouped-query attention: eight query heads over two key/value heads.
  AttentionParams gqa = base;
  gqa.batch = 2;
  gqa.num_heads = 8;
  gqa.num_kv_heads = 2;
  BenchShape(report, harness, rng, gqa, "gqa_b2_t512_h8_kv2", paths,
             /*backward=*/true);

  // The long shape the tile is argued at.
  AttentionParams long_shape = base;
  long_shape.batch = 4;
  long_shape.seq = 2048;
  long_shape.num_heads = 8;
  long_shape.num_kv_heads = 8;
  long_shape.window_left = 512;
  BenchShape(report, harness, rng, long_shape, "b4_s2048_h8_win512", paths,
             /*backward=*/true);
}

// The medium anchor shape: twenty layers, hidden 1280, ten
// query heads over five key/value heads, sequence 2048, SSL window. The short
// layers have the model's 512-token window and the full layers have no left
// bound. The window pattern tiled across twenty layers gives 13 short and 7
// full layers.
AttentionParams MediumShape() {
  AttentionParams p;
  p.batch = 27;
  p.seq = 2048;
  p.num_heads = 10;
  p.num_kv_heads = 5;
  p.head_dim = 128;
  p.causal = true;
  p.window_left = -1;
  p.window_right = 0;
  p.kv_len = 0;
  p.q_head_major = true;
  return p;
}

// One mixed composition over the 13 short and 7 full layers of the medium
// shape. The row states the step's own shape string, so a reader compares it
// with a trace or a roofline row without a conversion.
void MeasureMixedForward(BenchReport* report, Harness* harness,
                         const AttentionParams& short_layer,
                         const AttentionParams& full_layer,
                         const Operands& short_ops, const Operands& full_ops,
                         AttentionArm arm) {
  const char* path = arm == AttentionArm::kCublas ? "cublas" : "tile";
  SelectAttentionArm(arm);
  if (arm != AttentionArm::kCublas &&
      (!UseHopperAttention(short_layer) || !UseHopperAttention(full_layer))) {
    std::fprintf(
        stderr,
        "attention_benchmark: the tile does not take the medium shape; "
        "run --paths cublas for the baseline\n");
    std::exit(3);
  }
  const Work mixed = MixedWork(short_layer, full_layer);
  BenchRow row;
  row.name = std::string("attention:medium_ssl_mixed:") + path;
  row.shape = kMediumShape;
  row.family = "attention";
  row.phase = "forward";
  row.bytes = kMediumShortLayers * short_ops.forward_bytes +
              kMediumFullLayers * full_ops.forward_bytes;
  row.work_ratio = mixed.necessary > 0.0 ? mixed.issued / mixed.necessary : 0.0;
  const double flops = 4.0 * mixed.necessary * short_layer.head_dim;
  MeasureRow(report, harness, row, flops, /*iters=*/0, [&] {
    ForEachMediumLayer(short_layer, full_layer, short_ops, full_ops,
                       [](const AttentionParams& p, const Operands& o) {
                         nanochat::kernels::AttentionForward(
                             p, o.q.ptr, o.k.ptr, o.v.ptr, o.out.ptr,
                             o.stats.ptr);
                       });
  });
  SelectAttentionArm(AttentionArm::kAuto);
}

void MeasureMixedBackward(BenchReport* report, Harness* harness,
                          const AttentionParams& short_layer,
                          const AttentionParams& full_layer,
                          const Operands& short_ops, const Operands& full_ops) {
  SelectAttentionArm(AttentionArm::kAuto);
  const Work mixed = MixedWork(short_layer, full_layer);
  const auto grad_bytes = [](const Operands& o) {
    return 2.0 * (o.dq.count + o.dk.count + o.dv.count) * sizeof(ComputeType) +
           o.stats.count * sizeof(float);
  };
  BenchRow row;
  row.name = "attention:medium_ssl_mixed:bwd";
  row.shape = kMediumShape;
  row.family = "attention";
  row.phase = "backward";
  row.bytes = kMediumShortLayers * grad_bytes(short_ops) +
              kMediumFullLayers * grad_bytes(full_ops);
  row.work_ratio = mixed.necessary > 0.0 ? mixed.issued / mixed.necessary : 0.0;
  const double flops = 8.0 * mixed.necessary * short_layer.head_dim;
  MeasureRow(report, harness, row, flops, /*iters=*/0, [&] {
    ForEachMediumLayer(short_layer, full_layer, short_ops, full_ops,
                       [](const AttentionParams& p, const Operands& o) {
                         nanochat::kernels::AttentionBackward(
                             p, o.q.ptr, o.k.ptr, o.v.ptr, o.stats.ptr,
                             o.dout.ptr, o.out.ptr, o.dq.ptr, o.dk.ptr,
                             o.dv.ptr);
                       });
  });
}

// The softmax kernels are internal to the attention family. These rows measure
// them directly at the medium shape, so a trace that names the softmax pass can
// compare with a kernel row.
void MeasureSoftmax(BenchReport* report, Harness* harness, Rng* rng,
                    const AttentionParams& p, const char* label) {
  const int kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  const int count = p.batch * p.num_heads * p.seq * kv_len;
  DevBuf<ComputeType> scores(ToStorage(RandomVec(count, rng)));
  DevBuf<ComputeType> probs(count);
  DevBuf<ComputeType> dprobs(ToStorage(RandomVec(count, rng)));
  DevBuf<float> stats(nanochat::AttentionStatsCount(p));
  // Fill the statistics once; the backward reads them on every timed call.
  nanochat::kernels::AttentionBenchSoftmaxForward(p, scores.ptr, probs.ptr,
                                                  stats.ptr);
  const double tensor_bytes = static_cast<double>(count) * sizeof(ComputeType);
  const double stats_bytes = static_cast<double>(stats.count) * sizeof(float);
  const auto measure = [&](const char* suffix, const char* phase, double bytes,
                           auto&& call) {
    BenchRow row;
    row.name = std::string("attention_softmax:") + label + suffix;
    row.shape = ShapeOf(p);
    row.family = "attention_softmax";
    row.phase = phase;
    row.bytes = bytes;
    MeasureRow(report, harness, row, /*flops=*/0.0, /*iters=*/0, call);
  };
  measure(":fwd", "forward", 2.0 * tensor_bytes + stats_bytes, [&] {
    nanochat::kernels::AttentionBenchSoftmaxForward(p, scores.ptr, probs.ptr,
                                                    stats.ptr);
  });
  measure(":bwd", "backward", 4.0 * tensor_bytes + stats_bytes, [&] {
    nanochat::kernels::AttentionBenchSoftmaxBackward(p, scores.ptr, stats.ptr,
                                                     probs.ptr, dprobs.ptr);
  });
}

// The head-layout copies at the medium shape. `to_heads` widens the five
// key/value heads to the ten query heads; `from_heads` folds the query-head
// gradient back to the key/value heads.
void MeasureTranspose(BenchReport* report, Harness* harness, Rng* rng,
                      const AttentionParams& p) {
  const int kv_heads = p.num_kv_heads;
  const int heads = p.num_heads;
  const int dim = p.head_dim;
  const int rows = p.seq;
  const int small = p.batch * rows * kv_heads * dim;
  const int large = p.batch * heads * rows * dim;
  DevBuf<ComputeType> input(ToStorage(RandomVec(large, rng)));
  DevBuf<ComputeType> output(large);
  const double bytes = static_cast<double>(small + large) * sizeof(ComputeType);
  const auto measure = [&](const char* name, auto&& call) {
    BenchRow row;
    row.name = name;
    row.shape = kMediumShape;
    row.family = "attention_transpose";
    row.phase = "forward";
    row.bytes = bytes;
    MeasureRow(report, harness, row, /*flops=*/0.0, /*iters=*/0, call);
  };
  measure("attention_transpose:to_heads:medium", [&] {
    nanochat::kernels::AttentionBenchTransposeToHeads(
        p.batch, rows, heads, kv_heads, dim, input.ptr, output.ptr);
  });
  measure("attention_transpose:from_heads:medium", [&] {
    nanochat::kernels::AttentionBenchTransposeFromHeads(
        p.batch, rows, heads, kv_heads, dim, input.ptr, output.ptr);
  });
}

void RunMedium(BenchReport* report, Harness* harness, Rng* rng,
               const Paths& paths) {
  AttentionParams short_layer = MediumShape();
  short_layer.window_left = kMediumShortWindow;
  AttentionParams full_layer = MediumShape();
  full_layer.window_left = -1;
  BenchShape(report, harness, rng, short_layer, "medium_ssl_s_window", paths,
             /*backward=*/true);
  BenchShape(report, harness, rng, full_layer, "medium_ssl_l_full", paths,
             /*backward=*/true);
  if (paths.tile || paths.cublas || paths.bwd) {
    Operands short_ops(short_layer, rng);
    Operands full_ops(full_layer, rng);
    if (paths.tile) {
      MeasureMixedForward(report, harness, short_layer, full_layer, short_ops,
                          full_ops, AttentionArm::kTile);
    }
    if (paths.cublas) {
      MeasureMixedForward(report, harness, short_layer, full_layer, short_ops,
                          full_ops, AttentionArm::kCublas);
    }
    if (paths.bwd) {
      SelectAttentionArm(AttentionArm::kAuto);
      nanochat::kernels::AttentionForward(
          short_layer, short_ops.q.ptr, short_ops.k.ptr, short_ops.v.ptr,
          short_ops.out.ptr, short_ops.stats.ptr);
      nanochat::kernels::AttentionForward(full_layer, full_ops.q.ptr,
                                          full_ops.k.ptr, full_ops.v.ptr,
                                          full_ops.out.ptr, full_ops.stats.ptr);
      nanochat::kernels::Synchronize();
      MeasureMixedBackward(report, harness, short_layer, full_layer, short_ops,
                           full_ops);
    }
  }
  if (paths.softmax) {
    MeasureSoftmax(report, harness, rng, short_layer, "medium_ssl_s_window");
    MeasureSoftmax(report, harness, rng, full_layer, "medium_ssl_l_full");
  }
  if (paths.transpose) {
    MeasureTranspose(report, harness, rng, MediumShape());
  }
}

// The floor diagnostics of the tile. They state whether a row's time is the
// products or the launch, which a production shape cannot: the key count, the
// block count, and the key tiles a block walks each rise alone.
void RunLadder(BenchReport* report, Harness* harness, Rng* rng,
               const Paths& paths) {
  const AttentionParams base = BaseShape();
  if (!paths.tile) return;

  // The key-count ladder at one grid size: each row holds 128 blocks, which is
  // one wave on the GPU, and the keys of a block rise from 512 to 2048, so the
  // key tiles a block walks rise from four to sixteen.
  AttentionParams ladder = base;
  ladder.batch = 8;
  ladder.seq = 512;
  ladder.kv_len = ladder.seq;
  BenchShape(report, harness, rng, ladder, "ladder_t512_4tiles", paths, false);
  ladder.batch = 4;
  ladder.seq = 1024;
  ladder.kv_len = ladder.seq;
  BenchShape(report, harness, rng, ladder, "ladder_t1024_8tiles", paths, false);
  ladder.batch = 2;
  ladder.seq = 2048;
  ladder.kv_len = ladder.seq;
  BenchShape(report, harness, rng, ladder, "ladder_t2048_16tiles", paths,
             false);

  // The floor ladder at one wave: 128 blocks whose longest block walks one,
  // two, or four key tiles. A row that reads the same at one tile as at four
  // states a floor of the block and not of the products.
  AttentionParams floor = base;
  floor.batch = 32;
  floor.seq = 128;
  floor.kv_len = floor.seq;
  BenchShape(report, harness, rng, floor, "floor_1tile", paths, false);
  floor.batch = 16;
  floor.seq = 256;
  floor.kv_len = floor.seq;
  BenchShape(report, harness, rng, floor, "floor_2tile_causal", paths, false);
  floor.window_left = 128;
  BenchShape(report, harness, rng, floor, "floor_2tile_window", paths, false);

  // The grid ladder: one shape and one longest block, and a block count that
  // rises from one wave to four. A time that rises with the waves is a cost of
  // a block, and a time that does not is a cost of the launch.
  AttentionParams grid = base;
  grid.seq = 512;
  grid.kv_len = grid.seq;
  grid.batch = 8;
  BenchShape(report, harness, rng, grid, "grid_1wave", paths, false);
  grid.batch = 16;
  BenchShape(report, harness, rng, grid, "grid_2waves", paths, false);
  grid.batch = 32;
  BenchShape(report, harness, rng, grid, "grid_4waves", paths, false);
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  Paths paths;
  bool production = true;
  bool ladder = false;
  bool medium = false;

  for (int i = 1; i < argc; ++i) {
    const nanochat::BenchParse parsed =
        nanochat::ConsumeBenchOption(argc, argv, &i, &options);
    if (parsed == nanochat::BenchParse::kConsumed) continue;
    if (parsed != nanochat::BenchParse::kNotMine) {
      return nanochat::BenchUsage(kUsage, parsed);
    }
    const std::string arg(argv[i]);
    if ((arg == "--paths" || arg == "--arms") && i + 1 < argc) {
      if (!ParsePaths(argv[++i], &paths)) {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
    } else if ((arg == "--shapes" || arg == "--rows") && i + 1 < argc) {
      // `--arms` and `--rows` are the older spellings, kept so a recorded
      // command still runs.
      const std::string value(argv[++i]);
      if (value == "production") {
        production = true;
        ladder = false;
        medium = false;
      } else if (value == "ladder") {
        production = false;
        ladder = true;
        medium = false;
      } else if (value == "medium") {
        production = false;
        ladder = false;
        medium = true;
      } else if (value == "all") {
        production = true;
        ladder = true;
        medium = true;
      } else {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
    } else {
      return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
    }
  }

  if (paths.tile) {
    // A build or a GPU that takes no tile states no tile row, and the run says
    // so before it measures anything.
    const AttentionParams base = BaseShape();
    SelectAttentionArm(AttentionArm::kTile);
    const bool tile_ok = UseHopperAttention(base);
    SelectAttentionArm(AttentionArm::kAuto);
    if (paths.tile && !tile_ok) {
      std::fprintf(
          stderr,
          "attention_benchmark: this build or this GPU does not take "
          "the tile, so no tile row exists; run --paths cublas for the "
          "baseline\n");
      return 3;
    }
  }

  Rng rng;
  BenchReport report;
  report.UseDevicePeak(BenchDeviceName());
  report.SetStatistic(options.statistic);

  Harness harness(options);
  harness.Init();

  if (production) RunProduction(&report, &harness, &rng, paths);
  if (ladder) RunLadder(&report, &harness, &rng, paths);
  if (medium) RunMedium(&report, &harness, &rng, paths);

  SelectAttentionArm(AttentionArm::kAuto);
  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  std::string named;
  const auto add = [&named](bool on, const char* name) {
    if (!on) return;
    if (!named.empty()) named += ",";
    named += name;
  };
  add(paths.tile, "tile");
  add(paths.cublas, "cublas");
  add(paths.bwd, "bwd");
  add(paths.softmax, "softmax");
  add(paths.transpose, "transpose");
  report.SetExtraText("paths", named);
  report.Print(options);
  return 0;
}
