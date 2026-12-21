// The emulated seam GEMM entry against a host reference in double.
//
// `gemm.cu` is compiled from the device source with its seam entries renamed.
// The cases cover the three operand forms, both stores, a batch above one, a
// ragged row edge, and alpha and beta. A call the device refuses is not a case
// here; the device-shaped seam test states the refusal.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::ComputeFromFloat;
using nanochat::ComputeToFloat;
using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::kernels::EmuGemm;
using nanochat::kernels::EmuGemmWgrad;

std::vector<float> Pattern(std::size_t count, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const int raw =
        static_cast<int>((i * 37u + static_cast<unsigned>(seed) * 101u) % 61u) -
        30;
    values[i] = static_cast<float>(raw) / 128.0f;
  }
  return values;
}

std::vector<float> LogicalProduct(const std::vector<float>& a,
                                  const std::vector<float>& b,
                                  const std::vector<float>& c, int m, int n,
                                  int k, int batch, float alpha, float beta) {
  std::vector<float> out(static_cast<std::size_t>(m) * n * batch);
  for (int plane = 0; plane < batch; ++plane) {
    for (int row = 0; row < m; ++row) {
      for (int column = 0; column < n; ++column) {
        double sum = 0.0;
        for (int inner = 0; inner < k; ++inner) {
          sum += static_cast<double>(a[static_cast<std::size_t>(plane) * m * k +
                                       row * k + inner]) *
                 static_cast<double>(b[static_cast<std::size_t>(plane) * k * n +
                                       inner * n + column]);
        }
        const std::size_t slot =
            static_cast<std::size_t>(plane) * m * n + row * n + column;
        out[slot] = static_cast<float>(alpha * sum +
                                       beta * static_cast<double>(c[slot]));
      }
    }
  }
  return out;
}

struct Case {
  const char* name;
  int m;
  int n;
  int k;
  int batch;
  bool transpose_a;
  bool transpose_b;
  bool fp32_c;
  float alpha;
  float beta;
};

void RunCase(const Case& kase) {
  const int a_rows = kase.transpose_a ? kase.k : kase.m;
  const int a_cols = kase.transpose_a ? kase.m : kase.k;
  const int b_rows = kase.transpose_b ? kase.n : kase.k;
  const int b_cols = kase.transpose_b ? kase.k : kase.n;
  const std::size_t planes = static_cast<std::size_t>(kase.batch);
  std::vector<float> logical_a =
      Pattern(planes * static_cast<std::size_t>(kase.m) * kase.k, 1);
  std::vector<float> logical_b =
      Pattern(planes * static_cast<std::size_t>(kase.k) * kase.n, 5);
  std::vector<float> initial =
      Pattern(planes * static_cast<std::size_t>(kase.m) * kase.n, 9);
  for (float& value : logical_a)
    value = ComputeToFloat(ComputeFromFloat(value));
  for (float& value : logical_b)
    value = ComputeToFloat(ComputeFromFloat(value));
  for (float& value : initial) value = ComputeToFloat(ComputeFromFloat(value));

  std::vector<ComputeType> a(planes * static_cast<std::size_t>(a_rows) *
                             a_cols);
  for (int p = 0; p < kase.batch; ++p) {
    for (int row = 0; row < a_rows; ++row) {
      for (int col = 0; col < a_cols; ++col) {
        const int m = kase.transpose_a ? col : row;
        const int inner = kase.transpose_a ? row : col;
        a[static_cast<std::size_t>(p) * a_rows * a_cols + row * a_cols + col] =
            ComputeFromFloat(
                logical_a[static_cast<std::size_t>(p) * kase.m * kase.k +
                          m * kase.k + inner]);
      }
    }
  }
  std::vector<ComputeType> b(planes * static_cast<std::size_t>(b_rows) *
                             b_cols);
  for (int p = 0; p < kase.batch; ++p) {
    for (int row = 0; row < b_rows; ++row) {
      for (int col = 0; col < b_cols; ++col) {
        const int inner = kase.transpose_b ? col : row;
        const int n = kase.transpose_b ? row : col;
        b[static_cast<std::size_t>(p) * b_rows * b_cols + row * b_cols + col] =
            ComputeFromFloat(
                logical_b[static_cast<std::size_t>(p) * kase.k * kase.n +
                          inner * kase.n + n]);
      }
    }
  }

  GemmParams params;
  params.m = kase.m;
  params.n = kase.n;
  params.k = kase.k;
  params.batch_count = kase.batch;
  params.alpha = kase.alpha;
  params.beta = kase.beta;
  params.transpose_a = kase.transpose_a;
  params.transpose_b = kase.transpose_b;
  params.lda = a_cols;
  params.ldb = b_cols;
  params.ldc = kase.n;
  params.stride_a = static_cast<std::int64_t>(a_rows) * a_cols;
  params.stride_b = static_cast<std::int64_t>(b_rows) * b_cols;
  params.stride_c = static_cast<std::int64_t>(kase.m) * kase.n;

  const std::size_t outputs =
      planes * static_cast<std::size_t>(kase.m) * kase.n;
  const std::vector<float> want = LogicalProduct(
      logical_a, logical_b,
      kase.beta == 0.0f ? std::vector<float>(outputs, 0.0f) : initial, kase.m,
      kase.n, kase.k, kase.batch, kase.alpha, kase.beta);

  if (kase.fp32_c) {
    std::vector<float> c =
        kase.beta == 0.0f ? std::vector<float>(outputs, 0.0f) : initial;
    EmuGemmWgrad(params, a.data(), b.data(), c.data());
    for (std::size_t i = 0; i < outputs; ++i) {
      const double bound =
          2e-3 + 2e-3 * std::fabs(static_cast<double>(want[i]));
      EXPECT_LE(std::fabs(static_cast<double>(c[i]) - want[i]), bound)
          << kase.name << "[" << i << "] got " << c[i] << " want " << want[i];
    }
  } else {
    std::vector<ComputeType> c(outputs);
    for (std::size_t i = 0; i < outputs; ++i) {
      c[i] = ComputeFromFloat(kase.beta == 0.0f ? 0.0f : initial[i]);
    }
    EmuGemm(GemmMode::kForward, params, a.data(), b.data(), c.data());
    for (std::size_t i = 0; i < outputs; ++i) {
      const float got = ComputeToFloat(c[i]);
      const double bound =
          0.02 + 0.03 * std::fabs(static_cast<double>(want[i]));
      EXPECT_LE(std::fabs(static_cast<double>(got) - want[i]), bound)
          << kase.name << "[" << i << "] got " << got << " want " << want[i];
    }
  }
  std::printf("gemm seam: %-28s %s\n", kase.name,
              ::testing::Test::HasFailure() ? "has failure" : "ok");
}

TEST(GemmSeamEmuTest, ForwardDgradAndWgrad) {
  nanochat::RequireSandboxOrDie("test");
  if constexpr (!nanochat::kComputeIsBf16) {
    GTEST_SKIP() << "the hand GEMM body is a bf16 build";
    return;
  }
  RunCase({"forward_nt", 128, 128, 128, 1, false, true, false, 1.0f, 0.0f});
  RunCase({"dgrad_nn", 128, 128, 128, 1, false, false, false, 1.0f, 0.0f});
  RunCase({"wgrad_tn_fp32", 128, 128, 128, 1, true, false, true, 1.0f, 0.5f});
  RunCase({"batch_nt", 128, 128, 128, 2, false, true, false, 1.0f, 0.0f});
  RunCase({"ragged_nt", 129, 192, 128, 1, false, true, false, 1.0f, 0.0f});
  RunCase({"decode_nt_1", 1, 96, 64, 1, false, true, false, 1.0f, 0.0f});
  RunCase(
      {"decode_nt_16_beta", 16, 96, 64, 1, false, true, false, 1.0f, 0.25f});
  RunCase(
      {"decode_nt_32_ragged", 32, 70, 48, 1, false, true, false, 1.0f, 0.0f});
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
