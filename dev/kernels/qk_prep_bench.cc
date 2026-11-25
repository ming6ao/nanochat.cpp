// Micro-benchmark for the QkPrep fusion boundary: the decomposed path
// (RmsNormForward + standalone RoPE/scale) against the seam fused kernel and
// the prototype combined fused kernel. Tiny and medium shapes, one row per arm,
// so the three arms of one shape are compared as rows of one report and a
// reader takes the ratio from the rows.
//
// The timing is the shared protocol
// (`backends/cuda/kernels/testing/bench_protocol.h`) and the report is the
// shared writer (`nanochat/bench.h`). Correctness is not checked here:
// `//dev/kernels:qk_prep_fused_gpu_test` is the gate.
//
//   tools/nanochat bench -- <qk_prep_bench binary> [--json]
//
// See dev/kernels/README.md and docs/kernels.md, fusion boundary rule.

#include <cstdio>
#include <string>
#include <vector>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "dev/kernels/qk_prep_fused.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::ComputeType;
using nanochat::QkPrepParams;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::DevBuf;
using nanochat::dev::Harness;
using nanochat::dev::MeasureRow;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;

constexpr char kUsage[] = "usage: qk_prep_bench [options]";

// The traffic of one forward call: `q` and `k` are read and written in place,
// and both rope tables are read.
double ForwardBytes(const QkPrepParams& p) {
  const int half = p.head_dim / 2;
  const double q_count =
      static_cast<double>(p.batch) * p.seq * p.num_heads * p.head_dim;
  const double k_count =
      static_cast<double>(p.batch) * p.seq * p.num_kv_heads * p.head_dim;
  return 4.0 * (q_count + k_count) * sizeof(ComputeType) +
         4.0 * p.seq * half * sizeof(float);
}

// The traffic of one backward call: the two gradients are read, `q` and `k` are
// read and overwritten with their gradients, and both tables are read.
double BackwardBytes(const QkPrepParams& p) {
  const int half = p.head_dim / 2;
  const double q_count =
      static_cast<double>(p.batch) * p.seq * p.num_heads * p.head_dim;
  const double k_count =
      static_cast<double>(p.batch) * p.seq * p.num_kv_heads * p.head_dim;
  return 6.0 * (q_count + k_count) * sizeof(ComputeType) +
         4.0 * p.seq * half * sizeof(float);
}

// One arm of one shape, as one row of the report.
template <typename Fn>
void Measure(BenchReport* report, Harness* harness, const char* phase,
             const std::string& name, const char* shape, double bytes,
             int iters, Fn&& call) {
  nanochat::BenchRow row;
  row.name = name;
  row.shape = shape;
  row.family = "qk_prep";
  row.phase = phase;
  row.bytes = bytes;
  nanochat::dev::MeasureRow(report, harness, row, /*flops=*/0.0, iters, call);
}

void BenchShape(BenchReport* report, Harness* harness, const QkPrepParams& p,
                int iters) {
  const int q_count = p.batch * p.seq * p.num_heads * p.head_dim;
  const int k_count = p.batch * p.seq * p.num_kv_heads * p.head_dim;
  const int q_rows = p.batch * p.seq * p.num_heads;
  const int k_rows = p.batch * p.seq * p.num_kv_heads;
  const int half = p.head_dim / 2;

  Rng rng;
  std::vector<float> cos(static_cast<std::size_t>(p.seq) * half, 0.5f);
  std::vector<float> sin(static_cast<std::size_t>(p.seq) * half, 0.5f);
  DevBuf<float> dcos(cos);
  DevBuf<float> dsin(sin);
  DevBuf<ComputeType> q(ToStorage(RandomVec(q_count, &rng)));
  DevBuf<ComputeType> k(ToStorage(RandomVec(k_count, &rng)));

  char fields[80];
  std::snprintf(fields, sizeof(fields), "b=%d:t=%d:h=%d:kv=%d:d=%d", p.batch,
                p.seq, p.num_heads, p.num_kv_heads, p.head_dim);
  const std::string name(fields);
  char shape[80];
  std::snprintf(shape, sizeof(shape), "B=%d T=%d H=%d KV=%d D=%d", p.batch,
                p.seq, p.num_heads, p.num_kv_heads, p.head_dim);

  // Forward: decomposed, seam fused, and prototype combined fused.
  DevBuf<ComputeType> q_normed(q_count);
  DevBuf<ComputeType> k_normed(k_count);
  DevBuf<ComputeType> q_out(q_count);
  DevBuf<ComputeType> k_out(k_count);
  DevBuf<float> q_rstd(q_rows);
  DevBuf<float> k_rstd(k_rows);
  const double fwd_bytes = ForwardBytes(p);
  Measure(report, harness, "forward", "qk_prep:decomposed:" + name, shape,
          fwd_bytes, iters, [&] {
            nanochat::dev::QkPrepDecomposedForward(
                p, dcos.ptr, dsin.ptr, q.ptr, k.ptr, q_normed.ptr, k_normed.ptr,
                q_out.ptr, k_out.ptr, q_rstd.ptr, k_rstd.ptr);
          });
  Measure(report, harness, "forward", "qk_prep:seam:" + name, shape, fwd_bytes,
          iters, [&] {
            nanochat::kernels::QkPrepForward(p, dcos.ptr, dsin.ptr, q.ptr,
                                             k.ptr);
          });
  Measure(report, harness, "forward", "qk_prep:fused:" + name, shape, fwd_bytes,
          iters, [&] {
            nanochat::dev::QkPrepFusedForward(p, dcos.ptr, dsin.ptr, q.ptr,
                                              k.ptr);
          });

  // Backward: the same three arms.
  DevBuf<ComputeType> dq(ToStorage(RandomVec(q_count, &rng)));
  DevBuf<ComputeType> dk(ToStorage(RandomVec(k_count, &rng)));
  DevBuf<ComputeType> q_pre(ToStorage(RandomVec(q_count, &rng)));
  DevBuf<ComputeType> k_pre(ToStorage(RandomVec(k_count, &rng)));
  DevBuf<ComputeType> scratch_q(q_count);
  DevBuf<ComputeType> scratch_k(k_count);
  DevBuf<ComputeType> grad_q(q_count);
  DevBuf<ComputeType> grad_k(k_count);
  const double bwd_bytes = BackwardBytes(p);
  Measure(report, harness, "backward", "qk_prep:decomposed:" + name, shape,
          bwd_bytes, iters, [&] {
            nanochat::dev::QkPrepDecomposedBackward(
                p, dcos.ptr, dsin.ptr, dq.ptr, dk.ptr, q_pre.ptr, k_pre.ptr,
                q_rstd.ptr, k_rstd.ptr, scratch_q.ptr, scratch_k.ptr,
                grad_q.ptr, grad_k.ptr);
          });
  Measure(report, harness, "backward", "qk_prep:seam:" + name, shape, bwd_bytes,
          iters, [&] {
            nanochat::kernels::QkPrepBackward(p, dcos.ptr, dsin.ptr, dq.ptr,
                                              dk.ptr, q_pre.ptr, k_pre.ptr);
          });
  Measure(report, harness, "backward", "qk_prep:fused:" + name, shape,
          bwd_bytes, iters, [&] {
            nanochat::dev::QkPrepFusedBackward(p, dcos.ptr, dsin.ptr, dq.ptr,
                                               dk.ptr, q_pre.ptr, k_pre.ptr);
          });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  const int status = nanochat::ParseBenchOptions(argc, argv, &options, kUsage);
  if (status != 0) return status;

  BenchReport report;
  // The rows state their byte rate, so the report states the memory peak of the
  // card it runs on. The one call also states the arithmetic peak, which this
  // family does not reach.
  report.UseDevicePeak(BenchDeviceName());

  Harness harness(options);
  harness.Init();

  QkPrepParams tiny;
  tiny.batch = 2;
  tiny.seq = 8;
  tiny.num_heads = 2;
  tiny.num_kv_heads = 2;
  tiny.head_dim = 4;
  tiny.eps = 1e-6f;
  tiny.scale = 1.2f;
  BenchShape(&report, &harness, tiny, 200);

  QkPrepParams medium;
  medium.batch = 8;
  medium.seq = 512;
  medium.num_heads = 8;
  medium.num_kv_heads = 8;
  medium.head_dim = 64;
  medium.eps = 1e-6f;
  medium.scale = 1.2f;
  BenchShape(&report, &harness, medium, 100);

  // The model shapes. `head_dim` 128 takes the warp schedule, and the grouped
  // head count is the one the model issues, so the rows a reader compares with
  // a training step are stated here and not in a second benchmark.
  QkPrepParams model;
  model.batch = 2;
  model.seq = 64;
  model.num_heads = 2;
  model.num_kv_heads = 1;
  model.head_dim = 128;
  model.eps = 1e-6f;
  model.scale = 1.2f;
  BenchShape(&report, &harness, model, 200);

  QkPrepParams step;
  step.batch = 16;
  step.seq = 1024;
  step.num_heads = 10;
  step.num_kv_heads = 5;
  step.head_dim = 128;
  step.eps = 1e-6f;
  step.scale = 1.2f;
  BenchShape(&report, &harness, step, 20);

  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  report.Print(options);
  return 0;
}
