// Micro-benchmark for the row normalisation family: one RmsNormForward call per
// row of the report, at a tiny attention shape and at a medium training shape.
//
// The family is memory bound, so a row states the traffic of one call and the
// report writes its byte rate and its share of the GPU's memory peak. A row
// whose traffic is small against one launch reports the dispatch cost and not a
// rate, and the byte rate that sits beside it is what says so.
//
// The timing is the shared protocol and the report is the shared writer
// (`backends/cuda/kernels/testing/bench_protocol.h`). Correctness is not
// checked here: `//backends/cuda/kernels:rms_norm_gpu_test` is the GPU's gate.
//
//   tools/nanochat bench -- <rms_norm_benchmark binary> [--json]
//
// See backends/cuda/kernels/README.md and.

#include <cstdio>
#include <string>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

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

constexpr char kUsage[] = "usage: rms_norm_benchmark";

// One measured call, as one row's worth of the report.
void BenchShape(BenchReport* report, Harness* harness, Rng* rng, int rows,
                int dim, int iters) {
  nanochat::RmsNormParams p;
  p.rows = rows;
  p.dim = dim;
  p.eps = 1e-6f;
  DevBuf<ComputeType> x(ToStorage(RandomVec(rows * dim, rng)));
  DevBuf<ComputeType> out(rows * dim);
  DevBuf<float> rstd(rows);
  // The input is read, the output is written, and one reciprocal standard
  // deviation is written per row.
  const double bytes =
      2.0 * rows * dim * sizeof(ComputeType) + rows * sizeof(float);

  char fields[64];
  std::snprintf(fields, sizeof(fields), "r=%d:d=%d", rows, dim);
  BenchRow row;
  row.name = std::string("rms_norm:") + fields;
  // The kernel's family: the model prices the norm in its aggregate row.
  row.family = "rms_norm";
  row.phase = "forward";
  row.bytes = bytes;
  char shape[64];
  std::snprintf(shape, sizeof(shape), "R=%d D=%d", rows, dim);
  row.shape = shape;

  MeasureRow(report, harness, row, /*flops=*/0.0, iters, [&] {
    nanochat::kernels::RmsNormForward(p, x.ptr, out.ptr, rstd.ptr);
  });
}

// One backward call at the big shape: the saved input, the incoming gradient,
// and the reciprocal standard deviation are read; the input gradient is
// written.
void BenchBackward(BenchReport* report, Harness* harness, Rng* rng, int rows,
                   int dim, int iters) {
  nanochat::RmsNormParams p;
  p.rows = rows;
  p.dim = dim;
  p.eps = 1e-6f;
  DevBuf<ComputeType> x(ToStorage(RandomVec(rows * dim, rng)));
  DevBuf<ComputeType> dy(ToStorage(RandomVec(rows * dim, rng)));
  DevBuf<ComputeType> dx(rows * dim);
  DevBuf<float> rstd(rows);
  nanochat::kernels::RmsNormForward(p, x.ptr, dx.ptr, rstd.ptr);
  nanochat::kernels::Synchronize();
  const double bytes =
      3.0 * rows * dim * sizeof(ComputeType) + rows * sizeof(float);
  char fields[64];
  std::snprintf(fields, sizeof(fields), "r=%d:d=%d", rows, dim);
  BenchRow row;
  row.name = std::string("rms_norm:") + fields + ":backward";
  row.family = "rms_norm";
  row.phase = "backward";
  row.bytes = bytes;
  char shape[64];
  std::snprintf(shape, sizeof(shape), "R=%d D=%d", rows, dim);
  row.shape = shape;
  MeasureRow(report, harness, row, /*flops=*/0.0, iters, [&] {
    nanochat::kernels::RmsNormBackward(p, x.ptr, dy.ptr, rstd.ptr, dx.ptr);
  });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions options;
  const int status = nanochat::ParseBenchOptions(argc, argv, &options, kUsage);
  if (status != 0) return status;

  BenchReport report;
  // The rows are memory bound, so the share a reader needs is the one against
  // the GPU's memory peak. One call states both denominators.
  report.UseDevicePeak(BenchDeviceName());

  Harness harness(options);
  harness.Init();

  Rng rng;
  // The residual stream of the two profiles the tree measures. A shape under
  // one launch of traffic reports the dispatch and not a rate, so the rows are
  // the two widths a step actually feeds: `h100`'s 4096 rows of 768, and
  // `big`'s 16384 rows of 1280.
  BenchShape(&report, &harness, &rng, 4096, 768, 50);
  BenchShape(&report, &harness, &rng, 16384, 1280, 20);
  BenchBackward(&report, &harness, &rng, 16384, 1280, 20);

  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  report.Print(options);
  return 0;
}
