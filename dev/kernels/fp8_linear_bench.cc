// The fp8 linear operand and GEMM benchmark.
//
// It measures the production Linear layers of the `big` model shape at the
// micro-batch token count of the GEMM sweep: q+proj, kv, fc, cproj, and the
// classifier. For each shape it reports the quantization and cast time, the
// three direct fp8 GEMM forms, and the three graph operations with an
// `Fp8Scratch`:
//
//   * `fp8:cast:row:*` and `fp8:cast:transpose:*` are the activation cast in
//     the flat and transposed layouts.
//   * `fp8:cast:w_row:*` and `fp8:cast:w_transpose:*` are the weight cast in
//     the flat and transposed layouts.
//   * `fp8:gemm:fwd`, `fp8:gemm:dgrad`, and `fp8:gemm:wgrad` time
//     `GemmScaledFp8` on pre-quantized operands, so the row is the kernel rate
//     and not the cast cost.
//   * `fp8:linear:fwd` and `fp8:linear:dgrad` time the graph operations with
//     the cast and the GEMM together.
//   * `fp8:linear:wgrad` times the current device policy for the weight
//     gradient. That policy still takes the dense body on a device, so the row
//     states no fp8 FLOP rate.
//
// The timing uses the shared protocol of
// `backends/cuda/kernels/testing/bench_protocol.h`.
//
//   tools/nanochat bench fp8_bench -- --json

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "src/graph/ops.h"

namespace {

using nanochat::BenchOptions;
using nanochat::BenchReport;
using nanochat::BenchRow;
using nanochat::ComputeType;
using nanochat::Fp8Format;
using nanochat::Fp8Layout;
using nanochat::Fp8Scratch;
using nanochat::GemmMode;
using nanochat::QuantizeFp8Params;
using nanochat::ScaledGemmParams;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::DevBuf;
using nanochat::dev::Harness;
using nanochat::dev::MeasureRow;
using nanochat::kernels::GemmScaledFp8;
using nanochat::kernels::Memset;
using nanochat::kernels::QuantizeFp8;

constexpr char kUsage[] = "usage: fp8_linear_bench [options]";
constexpr int kRows = 16 * 1024;  // The GEMM sweep's production token count.

struct Shape {
  const char* name;
  int in;
  int out;
};

constexpr Shape kShapes[] = {
    {"q+proj", 1280, 1280}, {"kv", 1280, 640},    {"fc", 1280, 5120},
    {"cproj", 5120, 1280},  {"cls", 1280, 32768},
};

template <typename T>
void Zero(DevBuf<T>& buffer) {
  Memset(buffer.ptr, 0, static_cast<std::size_t>(buffer.count) * sizeof(T));
}

std::string GemmShapeText(int m, int n, int k, bool fp32_c) {
  std::string text = std::to_string(m) + "x" + std::to_string(n) + "x" +
                     std::to_string(k) + " batch 1";
  if (fp32_c) text += " fp32 out";
  return text;
}

std::string CastShapeText(int rows, int cols) {
  return std::to_string(rows) + "x" + std::to_string(cols);
}

template <typename Fn>
void Measure(BenchReport* report, Harness* harness, const char* name,
             const char* family, const char* phase, const std::string& shape,
             double flops, double bytes, int iters, Fn&& call) {
  BenchRow row;
  row.name = name;
  row.shape = shape;
  row.family = family;
  row.phase = phase;
  row.bytes = bytes;
  MeasureRow(report, harness, row, flops, iters, call);
}

void Quantize(QuantizeFp8Params* params, const ComputeType* src,
              std::uint8_t* dst, float* scale) {
  QuantizeFp8(*params, src, dst, scale);
}

void RunShape(BenchReport* report, Harness* harness, const Shape& shape) {
  const int rows = kRows;
  const int in = shape.in;
  const int out = shape.out;
  const std::int64_t a_count = static_cast<std::int64_t>(rows) * in;
  const std::int64_t b_count = static_cast<std::int64_t>(out) * in;
  const std::int64_t dy_count = static_cast<std::int64_t>(rows) * out;
  const double flops =
      2.0 * static_cast<double>(rows) * in * static_cast<double>(out);
  const double output_bytes =
      static_cast<double>(rows) * out * sizeof(ComputeType);

  // The source tensors and the outputs. The source values are zero; every
  // measured kernel reads the same bytes and runs the same instructions.
  DevBuf<ComputeType> x(static_cast<int>(a_count));
  DevBuf<ComputeType> w(static_cast<int>(b_count));
  DevBuf<ComputeType> dy(static_cast<int>(dy_count));
  DevBuf<ComputeType> y(static_cast<int>(dy_count));
  DevBuf<ComputeType> dx(static_cast<int>(a_count));
  DevBuf<float> dw(static_cast<int>(b_count));
  Zero(x);
  Zero(w);
  Zero(dy);
  Zero(y);
  Zero(dx);
  Zero(dw);

  DevBuf<std::uint8_t> qx(static_cast<int>(a_count));
  DevBuf<std::uint8_t> qxt(static_cast<int>(a_count));
  DevBuf<std::uint8_t> qw(static_cast<int>(b_count));
  DevBuf<std::uint8_t> qwt(static_cast<int>(b_count));
  DevBuf<std::uint8_t> qdy(static_cast<int>(dy_count));
  DevBuf<std::uint8_t> qdyt(static_cast<int>(dy_count));
  DevBuf<float> sx(1);
  DevBuf<float> sw(1);
  DevBuf<float> sdy(1);
  QuantizeFp8Params cast;
  cast.rows = rows;
  cast.cols = in;
  cast.count = static_cast<int>(a_count);
  cast.format = Fp8Format::kE4M3;
  cast.layout = Fp8Layout::kRowMajor;
  const auto shape_name = shape.name;
  const std::string prefix = std::string("fp8:");
  const std::string layer = std::string(":") + shape_name;

  // The casts. A row-major cast writes one byte per source value; a
  // transposed cast writes the k-major operand the backward GEMM reads.
  const double cast_bytes = 3.0 * static_cast<double>(a_count) + 4.0;
  Quantize(&cast, x.ptr, qx.ptr, sx.ptr);
  const std::string cast_row = prefix + "cast:row" + layer;
  Measure(report, harness, cast_row.c_str(), "fp8_cast", "forward",
          CastShapeText(rows, in), 0.0, cast_bytes, 10,
          [&] { Quantize(&cast, x.ptr, qx.ptr, sx.ptr); });
  cast.layout = Fp8Layout::kTransposed;
  Quantize(&cast, x.ptr, qxt.ptr, sx.ptr);
  const std::string cast_transpose = prefix + "cast:transpose" + layer;
  Measure(report, harness, cast_transpose.c_str(), "fp8_cast", "backward",
          CastShapeText(rows, in), 0.0, cast_bytes, 10,
          [&] { Quantize(&cast, x.ptr, qxt.ptr, sx.ptr); });

  cast.rows = out;
  cast.cols = in;
  cast.count = static_cast<int>(b_count);
  cast.layout = Fp8Layout::kRowMajor;
  const double w_cast_bytes = 3.0 * static_cast<double>(b_count) + 4.0;
  Quantize(&cast, w.ptr, qw.ptr, sw.ptr);
  const std::string w_row = prefix + "cast:w_row" + layer;
  Measure(report, harness, w_row.c_str(), "fp8_cast", "forward",
          CastShapeText(out, in), 0.0, w_cast_bytes, 10,
          [&] { Quantize(&cast, w.ptr, qw.ptr, sw.ptr); });
  cast.layout = Fp8Layout::kTransposed;
  Quantize(&cast, w.ptr, qwt.ptr, sw.ptr);
  const std::string w_transpose = prefix + "cast:w_transpose" + layer;
  Measure(report, harness, w_transpose.c_str(), "fp8_cast", "backward",
          CastShapeText(out, in), 0.0, w_cast_bytes, 10,
          [&] { Quantize(&cast, w.ptr, qwt.ptr, sw.ptr); });

  // The output gradient cast, needed by the direct dgrad and wgrad rows.
  cast.rows = rows;
  cast.cols = out;
  cast.count = static_cast<int>(dy_count);
  cast.format = Fp8Format::kE5M2;
  cast.layout = Fp8Layout::kRowMajor;
  Quantize(&cast, dy.ptr, qdy.ptr, sdy.ptr);
  cast.layout = Fp8Layout::kTransposed;
  Quantize(&cast, dy.ptr, qdyt.ptr, sdy.ptr);

  ScaledGemmParams gemm;
  gemm.alpha = 1.0f;
  gemm.beta = 0.0f;
  gemm.fast_accum = false;

  gemm.m = rows;
  gemm.n = out;
  gemm.k = in;
  gemm.transpose_a = false;
  gemm.transpose_b = true;
  gemm.format_a = Fp8Format::kE4M3;
  gemm.format_b = Fp8Format::kE4M3;
  gemm.scale_a = sx.ptr;
  gemm.scale_b = sw.ptr;
  const double fwd_bytes = static_cast<double>(a_count) +
                           static_cast<double>(b_count) + output_bytes;
  const std::string gemm_fwd = prefix + "gemm:fwd" + layer;
  Measure(report, harness, gemm_fwd.c_str(), "gemm", "forward",
          GemmShapeText(rows, out, in, false), flops, fwd_bytes, 10, [&] {
            GemmScaledFp8(GemmMode::kForward, gemm, qx.ptr, qw.ptr, y.ptr);
          });

  gemm.m = rows;
  gemm.n = in;
  gemm.k = out;
  gemm.transpose_a = false;
  gemm.transpose_b = true;
  gemm.format_a = Fp8Format::kE5M2;
  gemm.format_b = Fp8Format::kE4M3;
  gemm.scale_a = sdy.ptr;
  gemm.scale_b = sw.ptr;
  const double dgrad_bytes = static_cast<double>(dy_count) +
                             static_cast<double>(b_count) +
                             static_cast<double>(a_count) * sizeof(ComputeType);
  const std::string gemm_dgrad = prefix + "gemm:dgrad" + layer;
  Measure(report, harness, gemm_dgrad.c_str(), "gemm", "backward",
          GemmShapeText(rows, in, out, false), flops, dgrad_bytes, 10, [&] {
            GemmScaledFp8(GemmMode::kDgrad, gemm, qdy.ptr, qwt.ptr, dx.ptr);
          });

  gemm.m = out;
  gemm.n = in;
  gemm.k = rows;
  gemm.transpose_a = false;
  gemm.transpose_b = true;
  gemm.format_a = Fp8Format::kE5M2;
  gemm.format_b = Fp8Format::kE4M3;
  gemm.scale_a = sdy.ptr;
  gemm.scale_b = sx.ptr;
  const double wgrad_bytes = static_cast<double>(dy_count) +
                             static_cast<double>(a_count) +
                             static_cast<double>(b_count) * sizeof(float);
  const std::string gemm_wgrad = prefix + "gemm:wgrad" + layer;
  Measure(report, harness, gemm_wgrad.c_str(), "gemm", "backward",
          GemmShapeText(out, in, rows, true), flops, wgrad_bytes, 5, [&] {
            GemmScaledFp8(GemmMode::kWgrad, gemm, qdyt.ptr, qxt.ptr, dw.ptr);
          });

  // The graph operations, with a fresh cache each call so every row includes
  // the cast it pays in a step.
  Fp8Scratch fp8;
  fp8.a_bytes = qx.ptr;
  fp8.b_bytes = qw.ptr;
  fp8.a_scale = sx.ptr;
  fp8.b_scale = sw.ptr;
  const double linear_fwd_bytes =
      3.0 * static_cast<double>(a_count + b_count) + output_bytes + 8.0;
  const std::string linear_fwd = prefix + "linear:fwd" + layer;
  Measure(report, harness, linear_fwd.c_str(), "gemm", "forward",
          GemmShapeText(rows, out, in, false), flops, linear_fwd_bytes, 5, [&] {
            fp8.ResetCache();
            nanochat::ops::LinearForward(x.ptr, w.ptr, y.ptr, rows, in, out,
                                         false, &fp8);
          });

  fp8.a_bytes = qdy.ptr;
  fp8.b_bytes = qwt.ptr;
  fp8.a_scale = sdy.ptr;
  fp8.b_scale = sw.ptr;
  const double linear_dgrad_bytes =
      3.0 * static_cast<double>(dy_count + b_count) +
      static_cast<double>(a_count) * sizeof(ComputeType) + 8.0;
  const std::string linear_dgrad = prefix + "linear:dgrad" + layer;
  Measure(report, harness, linear_dgrad.c_str(), "gemm", "backward",
          GemmShapeText(rows, in, out, false), flops, linear_dgrad_bytes, 5,
          [&] {
            fp8.ResetCache();
            nanochat::ops::LinearDgrad(dy.ptr, w.ptr, dx.ptr, rows, in, out,
                                       false, &fp8);
          });

  // The device policy still takes the dense weight-gradient body. The row
  // measures that policy and states no fp8 FLOP rate.
  fp8.a_bytes = qdyt.ptr;
  fp8.b_bytes = qxt.ptr;
  fp8.a_scale = sdy.ptr;
  fp8.b_scale = sx.ptr;
  const double linear_wgrad_bytes =
      static_cast<double>(dy_count + a_count) * sizeof(ComputeType) +
      static_cast<double>(b_count) * sizeof(float);
  const std::string linear_wgrad = prefix + "linear:wgrad" + layer;
  Measure(report, harness, linear_wgrad.c_str(), "gemm", "backward",
          GemmShapeText(out, in, rows, true), 0.0, linear_wgrad_bytes, 5, [&] {
            fp8.ResetCache();
            nanochat::ops::LinearWgrad(x.ptr, dy.ptr, dw.ptr, rows, in, out,
                                       &fp8);
          });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");
  if constexpr (!nanochat::kFp8Build) {
    std::fprintf(stderr,
                 "fp8_linear_bench: requires an fp8 build (--config=fp8).\n");
    return 2;
  } else {
    BenchOptions options;
    for (int i = 1; i < argc; ++i) {
      const nanochat::BenchParse parsed =
          nanochat::ConsumeBenchOption(argc, argv, &i, &options);
      if (parsed == nanochat::BenchParse::kConsumed) continue;
      if (parsed != nanochat::BenchParse::kNotMine) {
        return nanochat::BenchUsage(kUsage, parsed);
      }
      return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
    }

    BenchReport report;
    report.UseDevicePeak(BenchDeviceName());
    report.SetStatistic(options.statistic);
    report.SetExtraText("wgrad_policy", "dense fallback on a device");
    Harness harness(options);
    harness.Init();

    for (const Shape& shape : kShapes) RunShape(&report, &harness, shape);

    report.SetExtraInt("flush_bytes",
                       static_cast<long long>(harness.flush_bytes()));
    report.SetExtra("flush_ms", harness.flush_ms());
    report.Print(options);
    return 0;
  }
}
