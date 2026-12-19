// The fp8 linear operand and GEMM benchmark.
//
// It measures the production Linear layers at the micro-batch token count of
// the GEMM sweep: q+proj, kv, fc, cproj, and the classifier. For each shape it
// reports the single-layout and dual-layout casts, the three direct fp8 GEMM
// forms, the graph operations with saved operands, and a forward-backward pair
// that reuses both layouts across the three GEMMs.
//
// The timing uses the shared protocol of
// `backends/cuda/kernels/testing/bench_protocol.h`.
//
//   tools/nanochat bench fp8_bench -- --json

#include <algorithm>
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
using nanochat::Fp8Operand;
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
using nanochat::kernels::QuantizeFp8Both;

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

// A deterministic non-zero pattern. The first byte is a bf16 exponent/mantissa
// byte, so repeating it keeps every value finite, moderate, and away from the
// saturation edge. The cast and GEMM instruction streams do not branch on it.
template <typename T>
void FillPattern(DevBuf<T>& buffer, int byte) {
  Memset(buffer.ptr, byte, static_cast<std::size_t>(buffer.count) * sizeof(T));
}

std::string GemmShapeText(int m, int n, int k, bool fp32_c) {
  std::string text = std::to_string(m) + "x" + std::to_string(n) + "x" +
                     std::to_string(k) + " batch 1";
  if (fp32_c) text += " fp32 out";
  return text;
}

std::string RowName(const Shape& shape, const char* suffix) {
  return std::string("fp8:") + suffix + ":" + shape.name;
}

template <typename Fn>
void Measure(BenchReport* report, Harness* harness, const std::string& name,
             const char* family, const char* phase, const std::string& shape,
             double flops, double bytes, double min_bytes, int iters,
             Fn&& call) {
  BenchRow row;
  row.name = name;
  row.shape = shape;
  row.family = family;
  row.phase = phase;
  row.bytes = bytes;
  row.min_bytes = min_bytes;
  MeasureRow(report, harness, row, flops, iters, call);
}

void MeasureCast(BenchReport* report, Harness* harness, const Shape& shape,
                 const char* suffix, const char* phase, int rows, int cols,
                 const ComputeType* src, std::uint8_t* dst, float* scale,
                 QuantizeFp8Params params, int iters) {
  // One pass reads the source for the amax, then reads it again and writes the
  // destination. The minimum roofline traffic is one read and one write.
  const double bytes = 5.0 * static_cast<double>(params.count) + 4.0;
  const double min_bytes = 3.0 * static_cast<double>(params.count) + 4.0;
  Measure(report, harness, RowName(shape, suffix), "fp8_cast", phase,
          std::to_string(rows) + "x" + std::to_string(cols), 0.0, bytes,
          min_bytes, iters, [=] { QuantizeFp8(params, src, dst, scale); });
}

void MeasureCastBoth(BenchReport* report, Harness* harness, const Shape& shape,
                     const char* suffix, const char* phase, int rows, int cols,
                     const ComputeType* src, std::uint8_t* row_dst,
                     std::uint8_t* transposed_dst, float* scale,
                     QuantizeFp8Params params, int iters) {
  // One amax read, one cast read, and two layout writes.
  const double bytes = 6.0 * static_cast<double>(params.count) + 4.0;
  const double min_bytes = 4.0 * static_cast<double>(params.count) + 4.0;
  Measure(report, harness, RowName(shape, suffix), "fp8_cast", phase,
          std::to_string(rows) + "x" + std::to_string(cols), 0.0, bytes,
          min_bytes, iters, [=] {
            QuantizeFp8Both(params, src, row_dst, transposed_dst, scale);
          });
}

void MeasureGemm(BenchReport* report, Harness* harness, const Shape& shape,
                 const char* suffix, const char* phase, GemmMode mode, int m,
                 int n, int k, bool fp32_c, Fp8Format format_a,
                 Fp8Format format_b, const std::uint8_t* a,
                 const std::uint8_t* b, void* c, const float* scale_a,
                 const float* scale_b, float beta, double flops, double bytes,
                 int iters) {
  ScaledGemmParams gemm;
  gemm.m = m;
  gemm.n = n;
  gemm.k = k;
  gemm.transpose_b = true;
  gemm.beta = beta;
  gemm.format_a = format_a;
  gemm.format_b = format_b;
  gemm.scale_a = scale_a;
  gemm.scale_b = scale_b;
  Measure(report, harness, RowName(shape, suffix), "gemm", phase,
          GemmShapeText(m, n, k, fp32_c), flops, bytes, bytes, iters,
          [=] { GemmScaledFp8(mode, gemm, a, b, c); });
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

  DevBuf<ComputeType> x(static_cast<int>(a_count));
  DevBuf<ComputeType> w(static_cast<int>(b_count));
  DevBuf<ComputeType> dy(static_cast<int>(dy_count));
  DevBuf<ComputeType> y(static_cast<int>(dy_count));
  DevBuf<ComputeType> dx(static_cast<int>(a_count));
  DevBuf<float> dw(static_cast<int>(b_count));
  DevBuf<std::uint8_t> qx(static_cast<int>(a_count));
  DevBuf<std::uint8_t> qxt(static_cast<int>(a_count));
  DevBuf<std::uint8_t> qw(static_cast<int>(b_count));
  DevBuf<std::uint8_t> qwt(static_cast<int>(b_count));
  DevBuf<std::uint8_t> qdy(static_cast<int>(dy_count));
  DevBuf<std::uint8_t> qdyt(static_cast<int>(dy_count));
  DevBuf<float> sx(1);
  DevBuf<float> sw(1);
  DevBuf<float> sdy(1);
  FillPattern(x, 0x3f);
  FillPattern(w, 0x3e);
  FillPattern(dy, 0x3d);
  FillPattern(y, 0x00);
  FillPattern(dx, 0x00);
  FillPattern(dw, 0x3e);
  FillPattern(qx, 0x00);
  FillPattern(qxt, 0x00);
  FillPattern(qw, 0x00);
  FillPattern(qwt, 0x00);
  FillPattern(qdy, 0x00);
  FillPattern(qdyt, 0x00);

  QuantizeFp8Params cast;
  cast.rows = rows;
  cast.cols = in;
  cast.count = static_cast<int>(a_count);
  cast.format = Fp8Format::kE4M3;
  cast.layout = Fp8Layout::kRowMajor;
  MeasureCast(report, harness, shape, "cast:row", "forward", rows, in, x.ptr,
              qx.ptr, sx.ptr, cast, 10);
  cast.layout = Fp8Layout::kTransposed;
  MeasureCast(report, harness, shape, "cast:transpose", "backward", rows, in,
              x.ptr, qxt.ptr, sx.ptr, cast, 10);
  cast.layout = Fp8Layout::kRowMajor;
  MeasureCastBoth(report, harness, shape, "cast:both:act", "forward", rows, in,
                  x.ptr, qx.ptr, qxt.ptr, sx.ptr, cast, 10);

  cast.rows = out;
  cast.cols = in;
  cast.count = static_cast<int>(b_count);
  cast.layout = Fp8Layout::kRowMajor;
  MeasureCast(report, harness, shape, "cast:w_row", "forward", out, in, w.ptr,
              qw.ptr, sw.ptr, cast, 10);
  cast.layout = Fp8Layout::kTransposed;
  MeasureCast(report, harness, shape, "cast:w_transpose", "backward", out, in,
              w.ptr, qwt.ptr, sw.ptr, cast, 10);
  cast.layout = Fp8Layout::kRowMajor;
  MeasureCastBoth(report, harness, shape, "cast:both:weight", "backward", out,
                  in, w.ptr, qw.ptr, qwt.ptr, sw.ptr, cast, 10);

  // The single-layout output gradient, needed by the direct dgrad and wgrad
  // rows. The graph rows use the dual cast through their operand caches.
  cast.rows = rows;
  cast.cols = out;
  cast.count = static_cast<int>(dy_count);
  cast.format = Fp8Format::kE5M2;
  cast.layout = Fp8Layout::kRowMajor;
  MeasureCastBoth(report, harness, shape, "cast:both:dy", "backward", rows, out,
                  dy.ptr, qdy.ptr, qdyt.ptr, sdy.ptr, cast, 10);
  QuantizeFp8(cast, dy.ptr, qdy.ptr, sdy.ptr);
  cast.layout = Fp8Layout::kTransposed;
  QuantizeFp8(cast, dy.ptr, qdyt.ptr, sdy.ptr);

  const double fwd_bytes = static_cast<double>(a_count) +
                           static_cast<double>(b_count) + output_bytes;
  MeasureGemm(report, harness, shape, "gemm:fwd", "forward", GemmMode::kForward,
              rows, out, in, false, Fp8Format::kE4M3, Fp8Format::kE4M3, qx.ptr,
              qw.ptr, y.ptr, sx.ptr, sw.ptr, 0.0f, flops, fwd_bytes, 10);

  const double dgrad_bytes = static_cast<double>(dy_count) +
                             static_cast<double>(b_count) +
                             static_cast<double>(a_count) * sizeof(ComputeType);
  MeasureGemm(report, harness, shape, "gemm:dgrad", "backward",
              GemmMode::kDgrad, rows, in, out, false, Fp8Format::kE5M2,
              Fp8Format::kE4M3, qdy.ptr, qwt.ptr, dx.ptr, sdy.ptr, sw.ptr, 0.0f,
              flops, dgrad_bytes, 10);

  const double wgrad_bytes = static_cast<double>(dy_count) +
                             static_cast<double>(a_count) +
                             static_cast<double>(b_count) * sizeof(float);
  MeasureGemm(report, harness, shape, "gemm:wgrad", "backward",
              GemmMode::kWgrad, out, in, rows, true, Fp8Format::kE5M2,
              Fp8Format::kE4M3, qdyt.ptr, qxt.ptr, dw.ptr, sdy.ptr, sx.ptr,
              0.0f, flops, wgrad_bytes, 5);
  MeasureGemm(report, harness, shape, "gemm:wgrad:accumulate", "backward",
              GemmMode::kWgrad, out, in, rows, true, Fp8Format::kE5M2,
              Fp8Format::kE4M3, qdyt.ptr, qxt.ptr, dw.ptr, sdy.ptr, sx.ptr,
              1.0f, flops, wgrad_bytes, 5);

  Fp8Operand act;
  act.row = qx.ptr;
  act.transposed = qxt.ptr;
  act.scale = sx.ptr;
  Fp8Operand weight;
  weight.row = qw.ptr;
  weight.transposed = qwt.ptr;
  weight.scale = sw.ptr;
  Fp8Operand grad;
  grad.row = qdy.ptr;
  grad.transposed = qdyt.ptr;
  grad.scale = sdy.ptr;
  Fp8Scratch fp8;
  fp8.a = &act;
  fp8.b = &weight;
  fp8.dy = &grad;

  const double cast_act = nanochat::Fp8WgradEnabled(in, out) ? 6.0 : 5.0;
  const double linear_fwd_actual =
      (cast_act + 1.0) * static_cast<double>(a_count) +
      7.0 * static_cast<double>(b_count) + output_bytes;
  const double linear_fwd_min =
      ((nanochat::Fp8WgradEnabled(in, out) ? 4.0 : 3.0) + 1.0) *
          static_cast<double>(a_count) +
      5.0 * static_cast<double>(b_count) + output_bytes + 8.0;
  Measure(report, harness, RowName(shape, "linear:fwd"), "gemm", "forward",
          GemmShapeText(rows, out, in, false), flops, linear_fwd_actual,
          linear_fwd_min, 5, [&] {
            fp8.ResetCache();
            nanochat::ops::LinearForward(x.ptr, w.ptr, y.ptr, rows, in, out,
                                         false, &fp8);
          });

  const double linear_dgrad_actual =
      6.0 * static_cast<double>(dy_count + b_count) +
      static_cast<double>(a_count) * sizeof(ComputeType);
  const double linear_dgrad_min =
      4.0 * static_cast<double>(dy_count + b_count) +
      static_cast<double>(a_count) * sizeof(ComputeType) + 8.0;
  Measure(report, harness, RowName(shape, "linear:dgrad"), "gemm", "backward",
          GemmShapeText(rows, in, out, false), flops, linear_dgrad_actual,
          linear_dgrad_min, 5, [&] {
            fp8.ResetCache();
            nanochat::ops::LinearDgrad(dy.ptr, w.ptr, dx.ptr, rows, in, out,
                                       false, &fp8);
          });

  // The weight-gradient row reuses the activation that the forward cast saved.
  // Prime that activation once, then time the output-gradient dual cast and the
  // weight-gradient GEMM together.
  QuantizeFp8Params act_cast;
  act_cast.count = static_cast<int>(a_count);
  act_cast.rows = rows;
  act_cast.cols = in;
  act_cast.format = Fp8Format::kE4M3;
  QuantizeFp8Both(act_cast, x.ptr, qx.ptr, qxt.ptr, sx.ptr);
  act.ResetCache();
  act.Remember(x.ptr, rows, in, static_cast<int>(Fp8Format::kE4M3), 2);
  weight.ResetCache();
  weight.Remember(w.ptr, out, in, static_cast<int>(Fp8Format::kE4M3), 2);
  const bool fp8_wgrad = nanochat::Fp8WgradEnabled(in, out);
  const double linear_wgrad_actual =
      fp8_wgrad ? (7.0 * static_cast<double>(dy_count) +
                   static_cast<double>(a_count) +
                   static_cast<double>(b_count) * sizeof(float))
                : (2.0 * static_cast<double>(a_count) +
                   2.0 * static_cast<double>(dy_count) +
                   static_cast<double>(b_count) * sizeof(float));
  const double linear_wgrad_min =
      fp8_wgrad ? (4.0 * static_cast<double>(dy_count) +
                   static_cast<double>(a_count) +
                   static_cast<double>(b_count) * sizeof(float))
                : linear_wgrad_actual;
  Measure(report, harness, RowName(shape, "linear:wgrad"), "gemm", "backward",
          GemmShapeText(out, in, rows, true), fp8_wgrad ? flops : 0.0,
          linear_wgrad_actual, linear_wgrad_min, 5, [&] {
            grad.ResetCache();
            nanochat::ops::LinearWgrad(x.ptr, dy.ptr, dw.ptr, rows, in, out,
                                       &fp8);
          });

  // The warm pair phases. Each row runs with the caches the pair leaves warm:
  // the forward keeps the weight cache, the weight gradient resets and casts
  // the output gradient, and the input gradient reuses both when the weight
  // gradient is fp8. A dense weight-gradient shape casts its output gradient
  // in the input-gradient row because no fp8 weight-gradient cast precedes it.
  const double a = static_cast<double>(a_count);
  const double b = static_cast<double>(b_count);
  const double d = static_cast<double>(dy_count);
  const double fwd_phase_bytes = (cast_act + 1.0) * a + b + 2.0 * d;
  const double fwd_phase_min = (fp8_wgrad ? 4.0 : 3.0) * a + a + b + 2.0 * d;
  Measure(report, harness, RowName(shape, "linear:pair:fwd"), "gemm", "forward",
          GemmShapeText(rows, out, in, false), flops, fwd_phase_bytes,
          fwd_phase_min, 3, [&] {
            act.ResetCache();
            nanochat::ops::LinearForward(x.ptr, w.ptr, y.ptr, rows, in, out,
                                         false, &fp8);
          });

  const double wgrad_phase_bytes =
      fp8_wgrad ? (a + 7.0 * d + 4.0 * b) : (2.0 * a + 2.0 * d + 4.0 * b);
  const double wgrad_phase_min =
      fp8_wgrad ? (a + 5.0 * d + 4.0 * b) : wgrad_phase_bytes;
  Measure(report, harness, RowName(shape, "linear:pair:wgrad"), "gemm",
          "backward", GemmShapeText(out, in, rows, true),
          fp8_wgrad ? flops : 0.0, wgrad_phase_bytes, wgrad_phase_min, 3, [&] {
            if (fp8_wgrad) grad.ResetCache();
            nanochat::ops::LinearWgrad(x.ptr, dy.ptr, dw.ptr, rows, in, out,
                                       &fp8);
          });

  const double dgrad_phase_bytes =
      fp8_wgrad ? (2.0 * a + b + d) : (2.0 * a + b + 6.0 * d);
  const double dgrad_phase_min =
      fp8_wgrad ? dgrad_phase_bytes : (2.0 * a + b + 4.0 * d);
  if (fp8_wgrad) {
    // The weight gradient cast the output gradient in the pair; prime that
    // cache state so this row measures the input-gradient phase alone.
    QuantizeFp8Both(cast, dy.ptr, qdy.ptr, qdyt.ptr, sdy.ptr);
    grad.ResetCache();
    grad.Remember(dy.ptr, rows, out, static_cast<int>(Fp8Format::kE5M2), 2);
  }
  Measure(report, harness, RowName(shape, "linear:pair:dgrad"), "gemm",
          "backward", GemmShapeText(rows, in, out, false), flops,
          dgrad_phase_bytes, dgrad_phase_min, 3, [&] {
            if (!fp8_wgrad) grad.ResetCache();
            nanochat::ops::LinearDgrad(dy.ptr, w.ptr, dx.ptr, rows, in, out,
                                       false, &fp8);
          });

  // The complete forward and backward pair. The forward writes both operand
  // layouts; the backward reuses the activation and weight and casts the output
  // gradient once for both gradient GEMMs.
  const double pair_bytes = 10.0 * static_cast<double>(a_count) +
                            12.0 * static_cast<double>(b_count) +
                            10.0 * static_cast<double>(dy_count) + 24.0;
  const double pair_min_bytes =
      4.0 * static_cast<double>(a_count) + 4.0 * static_cast<double>(b_count) +
      4.0 * static_cast<double>(dy_count) + output_bytes +
      static_cast<double>(a_count) * sizeof(ComputeType) +
      static_cast<double>(b_count) * sizeof(float);
  const double pair_flops = 3.0 * flops;
  Measure(report, harness, RowName(shape, "linear:pair"), "gemm", "backward",
          GemmShapeText(rows, out, in, false) + " fwd+dgrad+wgrad", pair_flops,
          pair_bytes, pair_min_bytes, 3, [&] {
            fp8.ResetCache();
            nanochat::ops::LinearForward(x.ptr, w.ptr, y.ptr, rows, in, out,
                                         false, &fp8);
            grad.ResetCache();
            nanochat::ops::LinearWgrad(x.ptr, dy.ptr, dw.ptr, rows, in, out,
                                       &fp8);
            nanochat::ops::LinearDgrad(dy.ptr, w.ptr, dx.ptr, rows, in, out,
                                       false, &fp8);
          });

  // The same pair on a second micro-batch: the weights are unchanged, so only
  // the activation and output-gradient casts run again.
  const double warm_pair_bytes =
      pair_bytes - 6.0 * static_cast<double>(b_count);
  Measure(report, harness, RowName(shape, "linear:pair:warm"), "gemm",
          "backward", GemmShapeText(rows, out, in, false) + " warm weights",
          pair_flops, warm_pair_bytes, pair_min_bytes, 3, [&] {
            act.ResetCache();
            grad.ResetCache();
            nanochat::ops::LinearForward(x.ptr, w.ptr, y.ptr, rows, in, out,
                                         false, &fp8);
            grad.ResetCache();
            nanochat::ops::LinearWgrad(x.ptr, dy.ptr, dw.ptr, rows, in, out,
                                       &fp8);
            nanochat::ops::LinearDgrad(dy.ptr, w.ptr, dx.ptr, rows, in, out,
                                       false, &fp8);
          });
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");
  if constexpr (!nanochat::kFp8Build) {
    std::fprintf(stderr,
                 "fp8_linear_bench: requires an fp8 build (--config=fp8).\n");
    return 2;
  }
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
  report.SetExtraText("wgrad_policy", "fp8 with saved transposed operands");
  report.SetExtraText("data", "deterministic nonzero pattern");
  Harness harness(options);
  harness.Init();

  for (const Shape& shape : kShapes) RunShape(&report, &harness, shape);

  report.SetExtraInt("flush_bytes",
                     static_cast<long long>(harness.flush_bytes()));
  report.SetExtra("flush_ms", harness.flush_ms());
  report.SetExtraInt("warmup", options.warmup);
  report.SetExtraInt("warmup_ms", options.warmup_ms);
  report.SetExtraInt("rounds", options.rounds);
  report.SetExtraText("statistic",
                      nanochat::BenchStatisticName(options.statistic));
  report.Print(options);
  return 0;
}
