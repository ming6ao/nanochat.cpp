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

// The single-query cache path, with the key/value history in the batched
// layout the rollout cache uses: `[position][slot][kv_head][dim]`. The CPU
// reference reads the same strides, so this is the one check that the decode
// kernel consumes the cache layout rather than the contiguous model layout.
TEST(DeviceSeamTest, DecodeAttentionReadsBatchedCache) {
  nanochat::RequireSandboxOrDie("test");
  AttentionParams p;
  p.batch = 2;
  p.seq = 1;
  p.num_heads = 4;
  p.num_kv_heads = 2;
  p.head_dim = 128;
  p.causal = true;
  p.window_left = 5;
  p.window_right = 0;
  p.kv_len = 24;
  p.kv_pos_stride = p.batch;
  p.kv_batch_stride = 1;
  p.scale = 0.0f;

  const int dim = p.head_dim;
  const int heads = p.num_heads;
  const int kv_heads = p.num_kv_heads;
  const int kv_len = p.kv_len;
  const int slots = p.batch;
  const std::size_t qn = slots * heads * dim;
  const std::size_t kvn =
      static_cast<std::size_t>(kv_len) * slots * kv_heads * dim;
  std::vector<float> q0 = Pattern(qn, 1.5f, 41);
  std::vector<float> k_cache(kvn, 0.0f);
  std::vector<float> v_cache(kvn, 0.0f);
  const std::vector<float> k_src = Pattern(kvn, 1.5f, 42);
  const std::vector<float> v_src = Pattern(kvn, 0.5f, 43);
  for (int b = 0; b < slots; ++b) {
    for (int j = 0; j < kv_len; ++j) {
      for (int h = 0; h < kv_heads; ++h) {
        for (int d = 0; d < dim; ++d) {
          const std::size_t cache_index =
              ((static_cast<std::size_t>(j) * slots + b) * kv_heads + h) * dim +
              d;
          const std::size_t packed_index =
              ((static_cast<std::size_t>(b) * kv_len + j) * kv_heads + h) *
                  dim +
              d;
          k_cache[cache_index] = k_src[packed_index];
          v_cache[cache_index] = v_src[packed_index];
        }
      }
    }
  }
  const std::vector<ComputeType> qs = Storage(q0);
  const std::vector<ComputeType> ks = Storage(k_cache);
  const std::vector<ComputeType> vs = Storage(v_cache);
  std::vector<ComputeType> out(qn);
  std::vector<float> stats(slots * heads * 2);
  nanochat::kernels::AttentionForward(p, qs.data(), ks.data(), vs.data(),
                                      out.data(), stats.data());

  // The packed reference has the contiguous layout, so compare against the
  // same numbers with the stride fields cleared.
  AttentionParams contiguous = p;
  contiguous.kv_pos_stride = 0;
  contiguous.kv_batch_stride = 0;
  std::vector<float> ref_stats;
  const std::vector<float> ref_out = nanochat::dev::seqref::AttentionForward(
      contiguous, q0, k_src, v_src, &ref_stats);
  ExpectClose(Floats(out), ref_out, 5e-2, "decode attention out");
  ExpectClose(stats, ref_stats, 5e-2, "decode attention stats");
}

TEST(DeviceSeamTest, SampleTokensGreedyAndDeviceDraw) {
  nanochat::RequireSandboxOrDie("test");
  nanochat::SampleTokensParams p;
  p.rows = 2;
  p.vocab_size = 32;
  p.padded_vocab_size = 32;
  p.softcap = 15.0f;
  p.temperature = 0.0f;
  p.top_k = 0;
  std::vector<ComputeType> logits(2 * 32, ComputeFromFloat(0.0f));
  logits[7] = ComputeFromFloat(5.0f);
  logits[32 + 19] = ComputeFromFloat(4.0f);
  const float quantiles[2] = {0.3f, 0.7f};
  int got[2] = {-1, -1};
  int want[2] = {-1, -1};
  nanochat::kernels::SampleTokens(p, logits.data(), quantiles, got);
  nanochat::kernels::CpuRefSampleTokens(p, logits.data(), quantiles, want);
  EXPECT_EQ(got[0], want[0]) << "greedy row 0";
  EXPECT_EQ(got[1], want[1]) << "greedy row 1";
  EXPECT_EQ(got[0], 7);
  EXPECT_EQ(got[1], 19);

  p.temperature = 1.0f;
  p.top_k = 4;
  std::vector<ComputeType> flat(2 * 32, ComputeFromFloat(0.0f));
  const float draws[2] = {0.2f, 0.8f};
  int first[2] = {-1, -1};
  int second[2] = {-1, -1};
  nanochat::kernels::SampleTokens(p, flat.data(), draws, first);
  nanochat::kernels::SampleTokens(p, flat.data(), draws, second);
  for (int r = 0; r < 2; ++r) {
    EXPECT_EQ(first[r], second[r]) << "device draw is reproducible";
    EXPECT_GE(first[r], 0);
    EXPECT_LT(first[r], p.vocab_size);
  }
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
