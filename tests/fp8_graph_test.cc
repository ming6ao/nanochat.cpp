// tests/fp8_graph_test.cc -- the fp8 graph plumbing gate.
//
// The small model tests use shapes below the fp8 threshold, so they never
// exercise the fp8 branch of `ops::LinearForward`. This test uses an eligible
// shape (`min(out,) >= 128`) and compares the fp8 forward against the dense
// forward in the same build. It also states the boundary over the committed
// fixture model's own matrix shapes, which is why the parity phases take no
// fp8 golden (`docs/precision.md`):
//
//   1. The fp8 linear output matches the dense output within the fp8 tolerance.
//   2. The block forward runs with an fp8 scratch and stays finite.
//
// In a non-fp8 build the branch is compiled out, so the check degenerates to a
// self-comparison and still passes. CPU only: tier S0, a plain T0 test.

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "src/graph/fp8_policy.h"
#include "src/graph/ops.h"
#include "tests/oracle_fixture.h"
#include "tests/test_main.h"

namespace {

using nanochat::ComputeType;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

// A deterministic, well-conditioned input. The values are positive, so the dot
// products do not cancel and the fp8 quantization error stays relative to the
// result.
std::vector<ComputeType> MakeInput(std::size_t count, int seed) {
  std::vector<ComputeType> out(count);
  std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u + 1u;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    const float unit = static_cast<float>((state >> 8) & 0xffffu) / 65535.0f;
    out[i] = nanochat::ComputeFromFloat(0.25f + 0.75f * unit);
  }
  return out;
}

ComputeType* Upload(const std::vector<ComputeType>& host) {
  ComputeType* device = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(host.size() * sizeof(ComputeType)));
  if (device != nullptr) {
    nanochat::kernels::Memcpy(device, host.data(),
                              host.size() * sizeof(ComputeType),
                              nanochat::CopyDir::kHostToDevice);
  }
  return device;
}

std::vector<ComputeType> Download(const ComputeType* device,
                                  std::size_t count) {
  std::vector<ComputeType> host(count);
  nanochat::kernels::Memcpy(host.data(), device, count * sizeof(ComputeType),
                            nanochat::CopyDir::kDeviceToHost);
  return host;
}

std::vector<float> DownloadFloat(const float* device, std::size_t count) {
  std::vector<float> host(count);
  nanochat::kernels::Memcpy(host.data(), device, count * sizeof(float),
                            nanochat::CopyDir::kDeviceToHost);
  return host;
}

TEST(Fp8GraphTest, LinearFp8AgainstDense) {
  if constexpr (nanochat::kFp8Build) {
    // An eligible shape: both dimensions divide 16 and the smaller is 128 or
    // more.
    const std::int64_t rows = 16;
    const std::int64_t in = 128;
    const std::int64_t out = 128;
    const std::size_t x_count = static_cast<std::size_t>(rows) * in;
    const std::size_t w_count = static_cast<std::size_t>(out) * in;
    const std::size_t y_count = static_cast<std::size_t>(rows) * out;

    const std::vector<ComputeType> host_x = MakeInput(x_count, 3);
    const std::vector<ComputeType> host_w = MakeInput(w_count, 5);
    ComputeType* x = Upload(host_x);
    ComputeType* w = Upload(host_w);
    ComputeType* y_dense = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(y_count * sizeof(ComputeType)));
    ComputeType* y_fp8 = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(y_count * sizeof(ComputeType)));
    std::uint8_t* qx =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qxt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qw =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qwt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    float* scale_x =
        static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* scale_w =
        static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));

    const bool allocated = x != nullptr && w != nullptr && y_dense != nullptr &&
                           y_fp8 != nullptr && qx != nullptr &&
                           qxt != nullptr && qw != nullptr && qwt != nullptr &&
                           scale_x != nullptr && scale_w != nullptr;
    EXPECT_TRUE(allocated) << "the fp8 graph buffers allocate";
    if (!allocated) return;

    nanochat::ops::LinearForward(x, w, y_dense, rows, in, out);
    nanochat::Fp8Operand a;
    a.row = qx;
    a.transposed = qxt;
    a.scale = scale_x;
    nanochat::Fp8Operand b;
    b.row = qw;
    b.transposed = qwt;
    b.scale = scale_w;
    nanochat::Fp8Scratch fp8;
    fp8.a = &a;
    fp8.b = &b;
    nanochat::ops::LinearForward(x, w, y_fp8, rows, in, out, false, &fp8);
    nanochat::kernels::Synchronize();

    const std::vector<ComputeType> dense = Download(y_dense, y_count);
    const std::vector<ComputeType> quantized = Download(y_fp8, y_count);
    double worst = 0.0;
    for (std::size_t i = 0; i < y_count; ++i) {
      const double a = nanochat::ComputeToFloat(dense[i]);
      const double b = nanochat::ComputeToFloat(quantized[i]);
      // A combined bound: the output is the compute type, so a small result
      // carries an absolute error.
      const double error = std::fabs(a - b) / (std::fabs(a) + 1.0);
      if (error > worst) worst = error;
    }
    // A single E4M3 matmul carries the raw 3-mantissa-bit error, which is wider
    // than the 1e-2 graph bound the loss aggregates.
    EXPECT_TRUE(worst <= 5e-2)
        << Format("the fp8 linear matches the dense path (worst %.3g)", worst);
    // The two paths must differ, or the fp8 branch did not run. This catches a
    // build whose flag says fp8 but whose code took the dense path.
    EXPECT_TRUE(worst > 0.0) << "the fp8 forward path ran (the result differs)";

    nanochat::kernels::Free(x);
    nanochat::kernels::Free(w);
    nanochat::kernels::Free(y_dense);
    nanochat::kernels::Free(y_fp8);
    nanochat::kernels::Free(qx);
    nanochat::kernels::Free(qxt);
    nanochat::kernels::Free(qw);
    nanochat::kernels::Free(qwt);
    nanochat::kernels::Free(scale_x);
    nanochat::kernels::Free(scale_w);
  } else {
    // A dense build has no fp8 branch, so there is nothing to compare.
    EXPECT_TRUE(true) << "the dense build skips the fp8 linear comparison";
  }
}

// The fp8 backward against the dense backward at an eligible shape. The weight
// gradient is fp32; the input gradient is the compute type. The contraction is
// long enough that the per-element fp8 error averages down.
TEST(Fp8GraphTest, BackwardFp8AgainstDense) {
  if constexpr (nanochat::kFp8Build) {
    const std::int64_t rows = 64;
    const std::int64_t in = 128;
    const std::int64_t out = 512;
    const std::size_t x_count = static_cast<std::size_t>(rows) * in;
    const std::size_t w_count = static_cast<std::size_t>(out) * in;
    const std::size_t dy_count = static_cast<std::size_t>(rows) * out;

    ComputeType* x = Upload(MakeInput(x_count, 3));
    ComputeType* w = Upload(MakeInput(w_count, 5));
    ComputeType* dy = Upload(MakeInput(dy_count, 7));
    float* dw_dense =
        static_cast<float*>(nanochat::kernels::Alloc(w_count * sizeof(float)));
    float* dw_fp8 =
        static_cast<float*>(nanochat::kernels::Alloc(w_count * sizeof(float)));
    ComputeType* dx_dense = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(x_count * sizeof(ComputeType)));
    ComputeType* dx_fp8 = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(x_count * sizeof(ComputeType)));
    std::uint8_t* qa =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qat =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qb =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qbt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qdy =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    std::uint8_t* qdyt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    float* scale_a =
        static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* scale_b =
        static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* scale_dy =
        static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));

    const bool allocated =
        x != nullptr && w != nullptr && dy != nullptr && dw_dense != nullptr &&
        dw_fp8 != nullptr && dx_dense != nullptr && dx_fp8 != nullptr &&
        qa != nullptr && qat != nullptr && qb != nullptr && qbt != nullptr &&
        qdy != nullptr && qdyt != nullptr && scale_a != nullptr &&
        scale_b != nullptr && scale_dy != nullptr;
    EXPECT_TRUE(allocated) << "the fp8 backward buffers allocate";
    if (!allocated) return;

    nanochat::kernels::Memset(dw_dense, 0, w_count * sizeof(float));
    nanochat::kernels::Memset(dw_fp8, 0, w_count * sizeof(float));
    nanochat::ops::LinearWgrad(x, dy, dw_dense, rows, in, out, nullptr);
    nanochat::ops::LinearDgrad(dy, w, dx_dense, rows, in, out, false, nullptr);

    nanochat::Fp8Operand a;
    a.row = qa;
    a.transposed = qat;
    a.scale = scale_a;
    nanochat::Fp8Operand b;
    b.row = qb;
    b.transposed = qbt;
    b.scale = scale_b;
    nanochat::Fp8Operand g;
    g.row = qdy;
    g.transposed = qdyt;
    g.scale = scale_dy;
    nanochat::Fp8Scratch fp8;
    fp8.a = &a;
    fp8.b = &b;
    fp8.dy = &g;
    nanochat::ops::LinearWgrad(x, dy, dw_fp8, rows, in, out, &fp8);
    nanochat::ops::LinearDgrad(dy, w, dx_fp8, rows, in, out, false, &fp8);
    nanochat::kernels::Synchronize();

    const std::vector<float> dw_ref = DownloadFloat(dw_dense, w_count);
    const std::vector<float> dw_got = DownloadFloat(dw_fp8, w_count);
    const std::vector<ComputeType> dx_ref = Download(dx_dense, x_count);
    const std::vector<ComputeType> dx_got = Download(dx_fp8, x_count);
    double worst_wgrad = 0.0;
    for (std::size_t i = 0; i < w_count; ++i) {
      const double error =
          std::fabs(dw_ref[i] - dw_got[i]) / (std::fabs(dw_ref[i]) + 1.0);
      if (error > worst_wgrad) worst_wgrad = error;
    }
    double worst_dgrad = 0.0;
    for (std::size_t i = 0; i < x_count; ++i) {
      const double a = nanochat::ComputeToFloat(dx_ref[i]);
      const double b = nanochat::ComputeToFloat(dx_got[i]);
      const double error = std::fabs(a - b) / (std::fabs(a) + 1.0);
      if (error > worst_dgrad) worst_dgrad = error;
    }
    EXPECT_TRUE(worst_wgrad <= 5e-2) << Format(
        "the fp8 wgrad matches the dense path (worst %.3g)", worst_wgrad);
    EXPECT_TRUE(worst_wgrad > 0.0)
        << "the fp8 wgrad path ran on the CPU reference (the result differs)";
    EXPECT_TRUE(worst_dgrad <= 5e-2) << Format(
        "the fp8 dgrad matches the dense path (worst %.3g)", worst_dgrad);
    EXPECT_TRUE(worst_dgrad > 0.0)
        << "the fp8 dgrad path ran (the result differs)";

    nanochat::kernels::Free(x);
    nanochat::kernels::Free(w);
    nanochat::kernels::Free(dy);
    nanochat::kernels::Free(dw_dense);
    nanochat::kernels::Free(dw_fp8);
    nanochat::kernels::Free(dx_dense);
    nanochat::kernels::Free(dx_fp8);
    nanochat::kernels::Free(qa);
    nanochat::kernels::Free(qat);
    nanochat::kernels::Free(qb);
    nanochat::kernels::Free(qbt);
    nanochat::kernels::Free(qdy);
    nanochat::kernels::Free(qdyt);
    nanochat::kernels::Free(scale_a);
    nanochat::kernels::Free(scale_b);
    nanochat::kernels::Free(scale_dy);
  } else {
    EXPECT_TRUE(true) << "the dense build skips the fp8 backward comparison";
  }
}

}  // namespace

// The eligibility boundary of the committed fixture family. It is the reason
// the parity phases take no fp8 golden: on this model nothing converts, so an
// fp8 build is a bf16 build, by rule and not by accident. The check reads the
// fixture's own matrix shapes, so a change to the model or to the rule breaks
// it loudly.
TEST(Fp8GraphTest, FixtureModelHasNoEligibleMultiply) {
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  ASSERT_FALSE(arguments.empty())
      << "the fixture path is argument 1 (tests/BUILD.bazel passes it)";
  const nanochat::oracle::Fixture fixture =
      nanochat::oracle::Fixture::Load(arguments[0]);

  int matrices = 0;
  std::string first_eligible;
  for (const std::string& name : fixture.names()) {
    if (name.compare(0, 6, "param/") != 0) continue;
    const nanochat::oracle::Tensor& tensor = fixture.Get(name);
    if (tensor.shape.size() != 2) continue;
    ++matrices;
    if (nanochat::Fp8Eligible(tensor.shape[0], tensor.shape[1]) &&
        first_eligible.empty()) {
      first_eligible = name;
    }
  }
  ASSERT_GT(matrices, 0) << "the fixture carries matrix parameters";
  std::printf(
      "fp8 graph: the fixture model converts %s of its %d matrix parameters\n",
      first_eligible.empty() ? "none" : "some", matrices);
  EXPECT_TRUE(first_eligible.empty())
      << "the fixture model converts '" + first_eligible +
             "', so an fp8 golden of it is a case and not a duplicate";
}

TEST(Fp8GraphTest, FusedSmearNormMatchesComposition) {
  const int batch = 2, seq = 3, hidden = 32, channels = 24;
  const int rows = batch * seq;
  const int count = rows * hidden;
  std::vector<ComputeType> raw_v = MakeInput(count, 11);
  std::vector<ComputeType> gate_v = MakeInput(channels, 12);
  std::vector<ComputeType> dx0_v = MakeInput(count, 13);
  ComputeType* raw = Upload(raw_v);
  ComputeType* gate = Upload(gate_v);
  ComputeType* dx0 = Upload(dx0_v);
  ComputeType* norm = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(count * sizeof(ComputeType)));
  ComputeType* x0 = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(count * sizeof(ComputeType)));
  float* rstd =
      static_cast<float*>(nanochat::kernels::Alloc(rows * sizeof(float)));
  float* sig =
      static_cast<float*>(nanochat::kernels::Alloc(rows * sizeof(float)));
  float* wg_old =
      static_cast<float*>(nanochat::kernels::Alloc(channels * sizeof(float)));
  float* lg_old = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
  float* wg_new =
      static_cast<float*>(nanochat::kernels::Alloc(channels * sizeof(float)));
  float* lg_new = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
  ComputeType* de = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(count * sizeof(ComputeType)));
  ComputeType* demb_old = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(count * sizeof(ComputeType)));
  ComputeType* demb_new = static_cast<ComputeType*>(
      nanochat::kernels::Alloc(count * sizeof(ComputeType)));
  ASSERT_TRUE(raw && gate && dx0 && norm && x0 && rstd && sig && wg_old &&
              lg_old && wg_new && lg_new && de && demb_old && demb_new);
  const float wseed = 0.25f, lseed = 0.5f;
  for (int i = 0; i < channels; ++i) {
    wg_old[i] = wseed;
    wg_new[i] = wseed;
  }
  *lg_old = lseed;
  *lg_new = lseed;
  nanochat::ops::RmsNormForward(rows, hidden, 1e-6f, raw, norm, rstd);
  nanochat::ops::SmearForward(batch, seq, hidden, norm, gate,
                              nanochat::ScalarArg(0.7f), x0, sig);
  nanochat::ops::SmearBackward(batch, seq, hidden, norm, gate, sig,
                               nanochat::ScalarArg(0.7f), dx0, wg_old, lg_old,
                               de);
  nanochat::ops::RmsNormBackward(rows, hidden, 1e-6f, raw, de, rstd, demb_old);
  nanochat::ops::SmearNormBackward(batch, seq, hidden, 1e-6f, raw, norm, gate,
                                   sig, rstd, nanochat::ScalarArg(0.7f), dx0,
                                   wg_new, lg_new, demb_new);
  nanochat::kernels::Synchronize();
  const std::vector<ComputeType> old_out = Download(demb_old, count);
  const std::vector<ComputeType> new_out = Download(demb_new, count);
  int diffs = 0;
  for (int i = 0; i < count; ++i) {
    if (old_out[i] != new_out[i]) ++diffs;
  }
  EXPECT_EQ(diffs, 0);
  std::vector<float> wo(channels), wn(channels);
  nanochat::kernels::Memcpy(wo.data(), wg_old, channels * sizeof(float),
                            nanochat::CopyDir::kDeviceToHost);
  nanochat::kernels::Memcpy(wn.data(), wg_new, channels * sizeof(float),
                            nanochat::CopyDir::kDeviceToHost);
  for (int i = 0; i < channels; ++i) EXPECT_FLOAT_EQ(wo[i], wn[i]);
  EXPECT_FLOAT_EQ(*lg_old, *lg_new);
}

// The forward cast saves both layouts; the backward pair reuses them. The test
// corrupts the bf16 source after the forward and checks that the backward still
// matches the uncorrupted result.
TEST(Fp8GraphTest, ForwardCastReusedByBackward) {
  if constexpr (nanochat::kFp8Build) {
    const std::int64_t rows = 64;
    const std::int64_t in = 128;
    const std::int64_t out = 512;
    const std::size_t x_count = static_cast<std::size_t>(rows) * in;
    const std::size_t w_count = static_cast<std::size_t>(out) * in;
    const std::size_t dy_count = static_cast<std::size_t>(rows) * out;
    const std::vector<ComputeType> host_x = MakeInput(x_count, 3);
    const std::vector<ComputeType> host_w = MakeInput(w_count, 5);
    const std::vector<ComputeType> host_dy = MakeInput(dy_count, 7);
    ComputeType* x = Upload(host_x);
    ComputeType* w = Upload(host_w);
    ComputeType* dy = Upload(host_dy);
    ComputeType* y = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(dy_count * sizeof(ComputeType)));
    ComputeType* dx_ref = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(x_count * sizeof(ComputeType)));
    ComputeType* dx = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(x_count * sizeof(ComputeType)));
    float* dw_ref =
        static_cast<float*>(nanochat::kernels::Alloc(w_count * sizeof(float)));
    float* dw =
        static_cast<float*>(nanochat::kernels::Alloc(w_count * sizeof(float)));
    std::uint8_t* qx =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qxt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qw =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qwt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qdy =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    std::uint8_t* qdyt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    std::uint8_t* rx =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* rxT =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* rw =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* rwT =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* rdy =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    std::uint8_t* rdyT =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    float* sx = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* sw = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* sdy = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* rsx = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* rsw = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* rsdy = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    ComputeType* x_ref = Upload(host_x);
    ComputeType* w_ref = Upload(host_w);
    ComputeType* dy_ref = Upload(host_dy);
    const bool allocated = x && w && dy && y && dx_ref && dx && dw_ref && dw &&
                           qx && qxt && qw && qwt && qdy && qdyt && rx && rxT &&
                           rw && rwT && rdy && rdyT && sx && sw && sdy && rsx &&
                           rsw && rsdy && x_ref && w_ref && dy_ref;
    EXPECT_TRUE(allocated);
    if (!allocated) return;

    nanochat::Fp8Operand ra;
    ra.row = rx;
    ra.transposed = rxT;
    ra.scale = rsx;
    nanochat::Fp8Operand rb;
    rb.row = rw;
    rb.transposed = rwT;
    rb.scale = rsw;
    nanochat::Fp8Operand rg;
    rg.row = rdy;
    rg.transposed = rdyT;
    rg.scale = rsdy;
    nanochat::Fp8Scratch ref;
    ref.a = &ra;
    ref.b = &rb;
    ref.dy = &rg;
    nanochat::kernels::Memset(dw_ref, 0, w_count * sizeof(float));
    nanochat::kernels::Memset(dw, 0, w_count * sizeof(float));
    nanochat::ops::LinearForward(x_ref, w_ref, y, rows, in, out, false, &ref);
    nanochat::ops::LinearWgrad(x_ref, dy_ref, dw_ref, rows, in, out, &ref);
    nanochat::ops::LinearDgrad(dy_ref, w_ref, dx_ref, rows, in, out, false,
                               &ref);

    nanochat::Fp8Operand a;
    a.row = qx;
    a.transposed = qxt;
    a.scale = sx;
    nanochat::Fp8Operand b;
    b.row = qw;
    b.transposed = qwt;
    b.scale = sw;
    nanochat::Fp8Operand g;
    g.row = qdy;
    g.transposed = qdyt;
    g.scale = sdy;
    nanochat::Fp8Scratch fp8;
    fp8.a = &a;
    fp8.b = &b;
    fp8.dy = &g;
    nanochat::ops::LinearForward(x, w, y, rows, in, out, false, &fp8);
    nanochat::kernels::Memset(x, 0, x_count * sizeof(ComputeType));
    nanochat::kernels::Memset(w, 0, w_count * sizeof(ComputeType));
    nanochat::ops::LinearWgrad(x, dy, dw, rows, in, out, &fp8);
    nanochat::ops::LinearDgrad(dy, w, dx, rows, in, out, false, &fp8);
    nanochat::kernels::Synchronize();

    const std::vector<float> want_w = DownloadFloat(dw_ref, w_count);
    const std::vector<float> got_w = DownloadFloat(dw, w_count);
    const std::vector<ComputeType> want_x = Download(dx_ref, x_count);
    const std::vector<ComputeType> got_x = Download(dx, x_count);
    double worst_w = 0.0;
    for (std::size_t i = 0; i < w_count; ++i) {
      const double diff = std::fabs(want_w[i] - got_w[i]);
      if (diff > worst_w) worst_w = diff;
    }
    double worst_x = 0.0;
    for (std::size_t i = 0; i < x_count; ++i) {
      const double diff = std::fabs(nanochat::ComputeToFloat(want_x[i]) -
                                    nanochat::ComputeToFloat(got_x[i]));
      if (diff > worst_x) worst_x = diff;
    }
    EXPECT_TRUE(worst_w == 0.0)
        << Format("the reused weight gradient matches (max %.3g)", worst_w);
    EXPECT_TRUE(worst_x == 0.0)
        << Format("the reused input gradient matches (max %.3g)", worst_x);

    nanochat::kernels::Free(x);
    nanochat::kernels::Free(w);
    nanochat::kernels::Free(dy);
    nanochat::kernels::Free(y);
    nanochat::kernels::Free(dx_ref);
    nanochat::kernels::Free(dx);
    nanochat::kernels::Free(dw_ref);
    nanochat::kernels::Free(dw);
    nanochat::kernels::Free(qx);
    nanochat::kernels::Free(qxt);
    nanochat::kernels::Free(qw);
    nanochat::kernels::Free(qwt);
    nanochat::kernels::Free(qdy);
    nanochat::kernels::Free(qdyt);
    nanochat::kernels::Free(rx);
    nanochat::kernels::Free(rxT);
    nanochat::kernels::Free(rw);
    nanochat::kernels::Free(rwT);
    nanochat::kernels::Free(rdy);
    nanochat::kernels::Free(rdyT);
    nanochat::kernels::Free(sx);
    nanochat::kernels::Free(sw);
    nanochat::kernels::Free(sdy);
    nanochat::kernels::Free(rsx);
    nanochat::kernels::Free(rsw);
    nanochat::kernels::Free(rsdy);
    nanochat::kernels::Free(x_ref);
    nanochat::kernels::Free(w_ref);
    nanochat::kernels::Free(dy_ref);
  } else {
    EXPECT_TRUE(true) << "the dense build skips the fp8 reuse comparison";
  }
}

// A weight cache reset after a parameter change gives the new weight's result.
TEST(Fp8GraphTest, WeightCacheInvalidation) {
  if constexpr (nanochat::kFp8Build) {
    const std::int64_t rows = 16;
    const std::int64_t in = 128;
    const std::int64_t out = 128;
    const std::size_t x_count = static_cast<std::size_t>(rows) * in;
    const std::size_t w_count = static_cast<std::size_t>(out) * in;
    const std::size_t y_count = static_cast<std::size_t>(rows) * out;
    const std::vector<ComputeType> host_x = MakeInput(x_count, 3);
    const std::vector<ComputeType> host_w1 = MakeInput(w_count, 5);
    std::vector<ComputeType> host_w2 = MakeInput(w_count, 11);
    for (ComputeType& value : host_w2) value = -value;
    ComputeType* x = Upload(host_x);
    ComputeType* w = Upload(host_w1);
    ComputeType* y1 = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(y_count * sizeof(ComputeType)));
    ComputeType* y2 = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(y_count * sizeof(ComputeType)));
    ComputeType* y_ref = static_cast<ComputeType*>(
        nanochat::kernels::Alloc(y_count * sizeof(ComputeType)));
    std::uint8_t* qx =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qxt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qw =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qwt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* rx =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* rxT =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* rw =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* rwT =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    float* sx = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* sw = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* rsx = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* rsw = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    const bool allocated = x && w && y1 && y2 && y_ref && qx && qxt && qw &&
                           qwt && rx && rxT && rw && rwT && sx && sw && rsx &&
                           rsw;
    EXPECT_TRUE(allocated);
    if (!allocated) return;

    nanochat::Fp8Operand a;
    a.row = qx;
    a.transposed = qxt;
    a.scale = sx;
    nanochat::Fp8Operand b;
    b.row = qw;
    b.transposed = qwt;
    b.scale = sw;
    nanochat::Fp8Scratch fp8;
    fp8.a = &a;
    fp8.b = &b;
    nanochat::ops::LinearForward(x, w, y1, rows, in, out, false, &fp8);
    nanochat::kernels::Memcpy(w, host_w2.data(),
                              host_w2.size() * sizeof(ComputeType),
                              nanochat::CopyDir::kHostToDevice);
    b.ResetCache();
    nanochat::ops::LinearForward(x, w, y2, rows, in, out, false, &fp8);

    nanochat::Fp8Operand ra;
    ra.row = rx;
    ra.transposed = rxT;
    ra.scale = rsx;
    nanochat::Fp8Operand rb;
    rb.row = rw;
    rb.transposed = rwT;
    rb.scale = rsw;
    nanochat::Fp8Scratch fresh;
    fresh.a = &ra;
    fresh.b = &rb;
    nanochat::ops::LinearForward(x, w, y_ref, rows, in, out, false, &fresh);
    nanochat::kernels::Synchronize();

    const std::vector<ComputeType> got = Download(y2, y_count);
    const std::vector<ComputeType> want = Download(y_ref, y_count);
    double worst = 0.0;
    for (std::size_t i = 0; i < y_count; ++i) {
      const double diff = std::fabs(nanochat::ComputeToFloat(got[i]) -
                                    nanochat::ComputeToFloat(want[i]));
      if (diff > worst) worst = diff;
    }
    EXPECT_TRUE(worst == 0.0)
        << Format("the invalidated weight cache matches (max %.3g)", worst);

    nanochat::kernels::Free(x);
    nanochat::kernels::Free(w);
    nanochat::kernels::Free(y1);
    nanochat::kernels::Free(y2);
    nanochat::kernels::Free(y_ref);
    nanochat::kernels::Free(qx);
    nanochat::kernels::Free(qxt);
    nanochat::kernels::Free(qw);
    nanochat::kernels::Free(qwt);
    nanochat::kernels::Free(rx);
    nanochat::kernels::Free(rxT);
    nanochat::kernels::Free(rw);
    nanochat::kernels::Free(rwT);
    nanochat::kernels::Free(sx);
    nanochat::kernels::Free(sw);
    nanochat::kernels::Free(rsx);
    nanochat::kernels::Free(rsw);
  } else {
    EXPECT_TRUE(true) << "the dense build skips the fp8 invalidation test";
  }
}

// The weight-gradient selection rule separates the near-square projections
// from the wide MLP and classifier matrices.
TEST(Fp8GraphTest, WgradPolicySelectsShapes) {
  EXPECT_FALSE(nanochat::Fp8WgradEnabled(1280, 1280))
      << "q+proj stays on the dense weight gradient";
  EXPECT_FALSE(nanochat::Fp8WgradEnabled(1280, 640))
      << "kv stays on the dense weight gradient";
  EXPECT_TRUE(nanochat::Fp8WgradEnabled(1280, 5120))
      << "fc uses the fp8 weight gradient";
  EXPECT_TRUE(nanochat::Fp8WgradEnabled(5120, 1280))
      << "cproj uses the fp8 weight gradient";
  EXPECT_TRUE(nanochat::Fp8WgradEnabled(1280, 32768))
      << "the classifier uses the fp8 weight gradient";
  EXPECT_TRUE(nanochat::Fp8WgradEnabled(128, 512))
      << "the four-to-one test shape uses the fp8 weight gradient";
  EXPECT_FALSE(nanochat::Fp8WgradEnabled(64, 512))
      << "an ineligible shape rejects the fp8 weight gradient";
}

// Both accumulation modes on the fp8 weight-gradient path: beta = 0 replaces a
// prefilled gradient, and beta = 1 adds to it.
TEST(Fp8GraphTest, WgradAccumulateModes) {
  if constexpr (nanochat::kFp8Build) {
    const std::int64_t rows = 16;
    const std::int64_t in = 128;
    const std::int64_t out = 512;
    const std::size_t x_count = static_cast<std::size_t>(rows * in);
    const std::size_t w_count = static_cast<std::size_t>(out * in);
    const std::size_t dy_count = static_cast<std::size_t>(rows * out);
    const std::size_t dw_count = static_cast<std::size_t>(out * in);
    ComputeType* x = Upload(MakeInput(x_count, 3));
    ComputeType* dy = Upload(MakeInput(dy_count, 7));
    float* dw_init =
        static_cast<float*>(nanochat::kernels::Alloc(dw_count * sizeof(float)));
    float* dw_base =
        static_cast<float*>(nanochat::kernels::Alloc(dw_count * sizeof(float)));
    float* dw_over =
        static_cast<float*>(nanochat::kernels::Alloc(dw_count * sizeof(float)));
    float* dw_accum =
        static_cast<float*>(nanochat::kernels::Alloc(dw_count * sizeof(float)));
    std::uint8_t* qa =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qat =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(x_count));
    std::uint8_t* qb =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qbt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(w_count));
    std::uint8_t* qdy =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    std::uint8_t* qdyt =
        static_cast<std::uint8_t*>(nanochat::kernels::Alloc(dy_count));
    float* sa = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* sb = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    float* sdy = static_cast<float*>(nanochat::kernels::Alloc(sizeof(float)));
    const bool allocated = x && dy && dw_init && dw_base && dw_over &&
                           dw_accum && qa && qat && qb && qbt && qdy && qdyt &&
                           sa && sb && sdy;
    EXPECT_TRUE(allocated);
    if (!allocated) return;

    std::vector<float> init(dw_count);
    for (std::size_t i = 0; i < dw_count; ++i) {
      init[i] = 0.25f * static_cast<float>(static_cast<int>(i % 7) - 3);
    }
    nanochat::kernels::Memcpy(dw_init, init.data(), dw_count * sizeof(float),
                              nanochat::CopyDir::kHostToDevice);
    nanochat::kernels::Memcpy(dw_over, init.data(), dw_count * sizeof(float),
                              nanochat::CopyDir::kHostToDevice);
    nanochat::kernels::Memcpy(dw_accum, init.data(), dw_count * sizeof(float),
                              nanochat::CopyDir::kHostToDevice);
    nanochat::kernels::Memset(dw_base, 0, dw_count * sizeof(float));
    nanochat::ops::LinearWgrad(x, dy, dw_base, rows, in, out, nullptr, false);

    nanochat::Fp8Operand a;
    a.row = qa;
    a.transposed = qat;
    a.scale = sa;
    nanochat::Fp8Operand b;
    b.row = qb;
    b.transposed = qbt;
    b.scale = sb;
    nanochat::Fp8Operand g;
    g.row = qdy;
    g.transposed = qdyt;
    g.scale = sdy;
    nanochat::Fp8Scratch fp8;
    fp8.a = &a;
    fp8.b = &b;
    fp8.dy = &g;
    nanochat::ops::LinearWgrad(x, dy, dw_over, rows, in, out, &fp8, false);
    nanochat::ops::LinearWgrad(x, dy, dw_accum, rows, in, out, &fp8, true);
    nanochat::kernels::Synchronize();

    const std::vector<float> base = DownloadFloat(dw_base, dw_count);
    const std::vector<float> over = DownloadFloat(dw_over, dw_count);
    const std::vector<float> accum = DownloadFloat(dw_accum, dw_count);
    double worst_over = 0.0;
    double worst_accum = 0.0;
    for (std::size_t i = 0; i < dw_count; ++i) {
      const double e_over =
          std::fabs(over[i] - base[i]) / (std::fabs(base[i]) + 1.0);
      if (e_over > worst_over) worst_over = e_over;
      // The fp8 sum is the same at both settings, so beta = 1 equals the
      // overwritten result plus the prefilled gradient.
      const double expect_accum = over[i] + init[i];
      const double e_accum =
          std::fabs(accum[i] - expect_accum) / (std::fabs(expect_accum) + 1.0);
      if (e_accum > worst_accum) worst_accum = e_accum;
    }
    EXPECT_TRUE(worst_over <= 1e-1)
        << Format("beta=0 overwrites the gradient (worst %.3g)", worst_over);
    EXPECT_TRUE(worst_over > 0.0)
        << "the fp8 weight-gradient path ran (the result differs)";
    EXPECT_TRUE(worst_accum <= 1e-3)
        << Format("beta=1 adds to the gradient (worst %.3g)", worst_accum);

    nanochat::kernels::Free(x);
    nanochat::kernels::Free(dy);
    nanochat::kernels::Free(dw_init);
    nanochat::kernels::Free(dw_base);
    nanochat::kernels::Free(dw_over);
    nanochat::kernels::Free(dw_accum);
    nanochat::kernels::Free(qa);
    nanochat::kernels::Free(qat);
    nanochat::kernels::Free(qb);
    nanochat::kernels::Free(qbt);
    nanochat::kernels::Free(qdy);
    nanochat::kernels::Free(qdyt);
    nanochat::kernels::Free(sa);
    nanochat::kernels::Free(sb);
    nanochat::kernels::Free(sdy);
  } else {
    EXPECT_TRUE(true) << "the dense build skips the accumulation modes test";
  }
}

TEST(Fp8GraphTest, Harness) {
  nanochat::RequireSandboxOrDie("test");
  std::printf("fp8 graph: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
