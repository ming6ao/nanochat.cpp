// Micro-benchmark for the global gradient-norm clip: one GradNorm call per row
// of the report, over one span of a parameter group.
//
// The call reduces a span of gradients to one norm and one clip scale, so it is
// a global reduction and not a row reduction like the normalisation family. Its
// traffic is the span, and the report writes that traffic's byte rate and its
// share of the GPU's memory peak. One span in this file is smaller than one
// launch of traffic, and the byte rate beside its time is what says so.
//
// The timing is the shared protocol and the report is the shared writer
// (`backends/cuda/kernels/testing/bench_protocol.h`). Correctness is not
// checked here: `//backends/cuda/kernels:grad_norm_gpu_test` is the GPU's
// gate.
//
//   tools/nanochat bench -- <grad_norm_benchmark binary> [--json]
//
// See backends/cuda/kernels/README.md and.

#include <cstdio>
#include <string>
#include <vector>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::BenchRow;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::DevBuf;
using nanochat::dev::Harness;
using nanochat::dev::MeasureRow;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;

constexpr char kUsage[] = "usage: grad_norm_benchmark";

// One measured span, as one row's worth of the report. The span is one group of
// parameters, so the row states one span of `n` floats and not the whole
// parameter set of a model.
void BenchSpan(BenchReport* report, Harness* harness, Rng* rng, int n,
               int iters) {
  DevBuf<float> g(RandomVec(n, rng));
  DevBuf<float> norm(1);
  DevBuf<float> scale(1);
  DevBuf<const float*> span(std::vector<const float*>{g.ptr});
  DevBuf<int> span_count(std::vector<int>{n});
  // The span is read once, and the two scalars are written.
  const double bytes = 4.0 * n + 2.0 * sizeof(float);

  char fields[64];
  std::snprintf(fields, sizeof(fields), "n=%d", n);
  BenchRow row;
  row.name = std::string("grad_norm:") + fields;
  // The model states no clip row; its optimizer row is the state pass.
  row.family = "grad_norm";
  row.phase = "optimizer";
  row.bytes = bytes;
  char shape[64];
  std::snprintf(shape, sizeof(shape), "N=%d", n);
  row.shape = shape;

  MeasureRow(report, harness, row, /*flops=*/0.0, iters, [&] {
    nanochat::kernels::GradNorm(span.ptr, span_count.ptr, 1, 1e-3f, norm.ptr,
                                scale.ptr);
  });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  const int status = nanochat::ParseBenchOptions(argc, argv, &options, kUsage);
  if (status != 0) return status;

  BenchReport report;
  // The row is memory bound, so the share a reader needs is the one against the
  // GPU's memory peak.
  report.UseDevicePeak(BenchDeviceName());

  Harness harness(options);
  harness.Init();

  Rng rng;
  // Two spans of a parameter group. A span under one launch of traffic reports
  // the dispatch and not a rate, and the floor on an H100 is about 10 MB, so
  // the counts below are the smallest that state a rate at all.
  BenchSpan(&report, &harness, &rng, 1 << 22, 100);
  BenchSpan(&report, &harness, &rng, 1 << 24, 50);
  // The reference anchor profile's parameter count: 654,049,946 elements. The row states
  // the same span as the model's gradient reduction, so the optimizer phase
  // budget names one measured clip rather than a generic size.
  BenchSpan(&report, &harness, &rng, 654049946, 10);

  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  report.Print(options);
  return 0;
}
