// The device-shaped seam check of the emulated backend.
//
// Generic seam tests use tiny shapes that the real H100 backend refuses. This
// target states shapes the device path takes: head width 128 for the Hopper
// attention tile and backward, and k at least 128 for the hand GEMM. Under a
// bf16 build the emulated seam reaches the real tile and the hand body; the CPU
// reference is the comparison oracle. Under fp32 the backend keeps the
// reference loops, and the same values still agree.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "backends/cpu/reference.h"
#include "backends/cuda/kernels/testing/sequence_ref.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"
#include "tools/cuda_sim/emu/cuda_emu.h"

namespace {

using nanochat::AttentionParams;
using nanochat::ComputeFromFloat;
using nanochat::ComputeToFloat;
using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;

std::vector<float> Pattern(std::size_t count, float scale, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const int raw =
        static_cast<int>((i * 37u + static_cast<unsigned>(seed) * 101u) % 61u) -
        30;
    values[i] = scale * static_cast<float>(raw) / 30.0f;
  }
  return values;
}

std::vector<ComputeType> Storage(const std::vector<float>& values) {
  std::vector<ComputeType> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[i] = ComputeFromFloat(values[i]);
  }
  return out;
}

std::vector<float> Floats(const std::vector<ComputeType>& values) {
  std::vector<float> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[i] = ComputeToFloat(values[i]);
  }
  return out;
}

void ExpectClose(const std::vector<float>& got, const std::vector<float>& want,
                 double bound, const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double limit = bound * (1.0 + std::fabs(want[i]));
    EXPECT_LE(std::fabs(static_cast<double>(got[i]) - want[i]), limit)
        << what << "[" << i << "] got " << got[i] << " want " << want[i];
  }
}

TEST(DeviceSeamTest, HopperAttentionForwardAndBackward) {
  nanochat::RequireSandboxOrDie("test");
  AttentionParams p;
  p.batch = 1;
  p.seq = 8;
  p.num_heads = 1;
  p.num_kv_heads = 1;
  p.head_dim = 128;
  p.causal = true;
  p.window_left = 4;
  p.window_right = 0;
  p.kv_len = 0;
  p.scale = 0.0f;

  const std::size_t qn = 1 * 8 * 1 * 128;
  const std::vector<float> q0 = Pattern(qn, 1.5f, 1);
  const std::vector<float> k0 = Pattern(qn, 1.5f, 2);
  const std::vector<float> v0 = Pattern(qn, 0.5f, 3);
  const std::vector<float> dout0 = Pattern(qn, 0.5f, 4);
  const std::vector<ComputeType> qs = Storage(q0);
  const std::vector<ComputeType> ks = Storage(k0);
  const std::vector<ComputeType> vs = Storage(v0);
  const std::vector<ComputeType> ds = Storage(dout0);
  std::vector<ComputeType> out(qn);
  std::vector<float> stats(1 * 1 * 8 * 2);
  nanochat::kernels::AttentionForward(p, qs.data(), ks.data(), vs.data(),
                                      out.data(), stats.data());
  if constexpr (nanochat::kComputeIsBf16) {
    EXPECT_GE(nanochat::emu::Stats().max_dynamic_shared_bytes, 200u * 1024u)
        << "the Hopper tile's window was the launch that ran";
  }

  std::vector<float> ref_stats;
  const std::vector<float> ref_out =
      nanochat::dev::seqref::AttentionForward(p, q0, k0, v0, &ref_stats);
  ExpectClose(Floats(out), ref_out, 5e-2, "attention forward out");
  ExpectClose(stats, ref_stats, 5e-2, "attention forward stats");

  std::vector<ComputeType> dq(qn), dk(qn), dv(qn);
  nanochat::kernels::AttentionBackward(p, qs.data(), ks.data(), vs.data(),
                                       stats.data(), ds.data(), out.data(),
                                       dq.data(), dk.data(), dv.data());
  std::vector<float> ref_dq, ref_dk, ref_dv;
  nanochat::dev::seqref::AttentionBackward(p, q0, k0, v0, ref_stats, dout0,
                                           ref_out, &ref_dq, &ref_dk, &ref_dv);
  ExpectClose(Floats(dq), ref_dq, 5e-2, "attention backward dq");
  ExpectClose(Floats(dk), ref_dk, 5e-2, "attention backward dk");
  ExpectClose(Floats(dv), ref_dv, 5e-2, "attention backward dv");
}

TEST(DeviceSeamTest, TileThenHandGemmComposes) {
  nanochat::RequireSandboxOrDie("test");
  const int seq = 4;
  const int dim = 128;
  AttentionParams p;
  p.batch = 1;
  p.seq = seq;
  p.num_heads = 1;
  p.num_kv_heads = 1;
  p.head_dim = dim;
  p.causal = true;
  p.window_left = 4;
  p.window_right = 0;
  p.kv_len = 0;

  const std::vector<float> q0 = Pattern(seq * dim, 1.5f, 21);
  const std::vector<float> k0 = Pattern(seq * dim, 1.5f, 22);
  const std::vector<float> v0 = Pattern(seq * dim, 0.5f, 23);
  const std::vector<ComputeType> qs = Storage(q0);
  const std::vector<ComputeType> ks = Storage(k0);
  const std::vector<ComputeType> vs = Storage(v0);
  std::vector<ComputeType> out(seq * dim);
  std::vector<float> stats(1 * 1 * seq * 2);
  nanochat::kernels::AttentionForward(p, qs.data(), ks.data(), vs.data(),
                                      out.data(), stats.data());
  if constexpr (nanochat::kComputeIsBf16) {
    EXPECT_GE(nanochat::emu::Stats().max_dynamic_shared_bytes, 200u * 1024u);
  }

  std::vector<float> ref_stats;
  const std::vector<float> ref_out =
      nanochat::dev::seqref::AttentionForward(p, q0, k0, v0, &ref_stats);
  std::vector<ComputeType> weight = Storage(Pattern(dim * dim, 0.5f, 24));
  GemmParams params;
  params.m = seq;
  params.n = dim;
  params.k = dim;
  params.lda = dim;
  params.ldb = dim;
  params.ldc = dim;
  std::vector<ComputeType> got(seq * dim);
  std::vector<ComputeType> want(seq * dim);
  nanochat::kernels::Gemm(GemmMode::kForward, params, out.data(), weight.data(),
                          got.data());
  nanochat::kernels::CpuRefGemm(GemmMode::kForward, params,
                                Storage(ref_out).data(), weight.data(),
                                want.data());
  ExpectClose(Floats(got), Floats(want), 5e-2, "tile then hand gemm");
}

TEST(DeviceSeamTest, HandGemmThroughSeam) {
  nanochat::RequireSandboxOrDie("test");
  const int m = 128;
  const int n = 128;
  const int k = 128;
  std::vector<ComputeType> a =
      Storage(Pattern(static_cast<std::size_t>(m) * k, 0.5f, 11));
  std::vector<ComputeType> b =
      Storage(Pattern(static_cast<std::size_t>(k) * n, 0.5f, 12));
  GemmParams params;
  params.m = m;
  params.n = n;
  params.k = k;
  params.lda = k;
  params.ldb = n;
  params.ldc = n;
  params.transpose_b = true;

  std::vector<ComputeType> got(m * n, ComputeFromFloat(0.0f));
  std::vector<ComputeType> want(m * n, ComputeFromFloat(0.0f));
  nanochat::kernels::Gemm(GemmMode::kForward, params, a.data(), b.data(),
                          got.data());
  nanochat::kernels::CpuRefGemm(GemmMode::kForward, params, a.data(), b.data(),
                                want.data());
  ExpectClose(Floats(got), Floats(want), 5e-2, "gemm forward");

  // Weight-gradient form: A stored transposed, B k-major, fp32 store.
  GemmParams wgrad;
  wgrad.m = m;
  wgrad.n = n;
  wgrad.k = k;
  wgrad.lda = m;
  wgrad.ldb = n;
  wgrad.ldc = n;
  wgrad.transpose_a = true;
  wgrad.transpose_b = false;
  std::vector<ComputeType> a_t(m * k);
  for (int row = 0; row < m; ++row) {
    for (int inner = 0; inner < k; ++inner) {
      a_t[static_cast<std::size_t>(inner) * m + row] =
          a[static_cast<std::size_t>(row) * k + inner];
    }
  }
  std::vector<float> got_fp32(m * n, 0.0f);
  std::vector<float> want_fp32(m * n, 0.0f);
  nanochat::kernels::GemmWgrad(wgrad, a_t.data(), b.data(), got_fp32.data());
  nanochat::kernels::CpuRefGemmWgrad(wgrad, a_t.data(), b.data(),
                                     want_fp32.data());
  ExpectClose(got_fp32, want_fp32, 5e-2, "gemm wgrad");

  if constexpr (nanochat::kComputeIsBf16) {
    // The device refusal rule holds on the emulated backend too.
    GemmParams invalid = params;
    invalid.k = 16;
    invalid.lda = 16;
    std::vector<ComputeType> small_a = Storage(Pattern(16 * 16, 0.5f, 13));
    std::vector<ComputeType> small_b = Storage(Pattern(16 * 128, 0.5f, 14));
    EXPECT_DEATH(
        {
          nanochat::kernels::Gemm(GemmMode::kForward, invalid, small_a.data(),
                                  small_b.data(), got.data());
        },
        "pipeline-depth");
  }
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
