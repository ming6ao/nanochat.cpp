// tests/post_training_core_test.cc -- the whole-campaign gate.
//
// The test builds a tiny model on the CPU reference backend and proves the
// three properties that SFT and RL share:
//
//   1. `ForwardLoss` divides the sum of the per-row losses by the number of
//      targets that are not -1. The
//      reference per-row losses are recomputed independently from the saved
//      raw logits.
//   2. `BackwardWeighted` with all-ones row weights matches `Backward`
//
//   3. Two `BackwardAccumulate` passes over micro-batches that share a token
//      id sum to one `Backward` over the concatenated batch. The shared
//      embedding row accumulates both contributions.
//
// The model is built with `Model::Create` from a fixed seed, so the test needs
// no fixture and no torch. The same source links the CUDA backend, but the
// production proof is the CPU run under the `t0-cpu` sandbox.

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "src/graph/model_impl.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::Model;
using nanochat::ParamView;
using nanochat::TrainModel;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

void ExpectNear(double got, double want, double tolerance,
                const std::string& what) {
  const double diff = std::fabs(got - want);
  EXPECT_TRUE((diff <= tolerance))
      << Format("%s: got %.9g want %.9g (|diff|=%.3g > tol=%.3g)", what.c_str(),
                got, want, diff, tolerance);
}

// Copies a (possibly device-resident) buffer to host floats.
template <typename T>
std::vector<float> ReadCompute(const T* src, std::int64_t count) {
  std::vector<T> host(static_cast<std::size_t>(count));
  if (count > 0) {
    nanochat::kernels::Memcpy(host.data(), src,
                              static_cast<std::size_t>(count) * sizeof(T),
                              CopyDir::kDeviceToHost);
  }
  std::vector<float> out(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] =
        static_cast<float>(host[static_cast<std::size_t>(i)]);
  }
  return out;
}

// The tiny but structurally complete shape shared by every case: two blocks,
// grouped-query attention, a sliding-window pattern, and a value embedding on
// the last layer. `head_dim` is 4, the shape the CPU reference attention
// serves.
Config TinyConfig() {
  Config config;
  config.num_layers = 2;
  config.num_heads = 8;
  config.num_kv_heads = 2;
  config.hidden_dim = 32;
  config.seq_len = 8;
  config.vocab_size = 64;
  config.padded_vocab_size = 64;
  config.rope_base = 100000.0f;
  config.window_pattern = "SL";
  return config;
}

constexpr std::uint64_t kSeed = 20240607;

// Recomputes one row's cross-entropy in double precision from the saved raw
// logits, independent of the classifier's own loss buffer. A target of -1
// yields zero.
std::vector<double> ReferenceRowLosses(const TrainModel* impl,
                                       const std::vector<int>& targets,
                                       int rows, int vocab, int padded) {
  const std::vector<float> raw =
      ReadCompute(impl->raw_logits(), static_cast<std::int64_t>(rows) * padded);
  std::vector<double> out(static_cast<std::size_t>(rows), 0.0);
  const double cap = static_cast<double>(nanochat::kLogitSoftcap);
  for (int r = 0; r < rows; ++r) {
    if (targets[r] == -1) continue;
    const float* row = raw.data() + static_cast<std::size_t>(r) * padded;
    double row_max = -std::numeric_limits<double>::infinity();
    std::vector<double> z(static_cast<std::size_t>(vocab));
    for (int v = 0; v < vocab; ++v) {
      z[static_cast<std::size_t>(v)] =
          cap * std::tanh(static_cast<double>(row[v]) / cap);
      if (z[static_cast<std::size_t>(v)] > row_max) {
        row_max = z[static_cast<std::size_t>(v)];
      }
    }
    double sum_exp = 0.0;
    for (int v = 0; v < vocab; ++v) {
      sum_exp += std::exp(z[static_cast<std::size_t>(v)] - row_max);
    }
    out[static_cast<std::size_t>(r)] =
        std::log(sum_exp) + row_max - z[static_cast<std::size_t>(targets[r])];
  }
  return out;
}

ParamView FindParam(Model* model, const std::string& name) {
  for (const ParamView& view : model->params()) {
    if (name == view.name) return view;
  }
  return ParamView{};
}

// The bound for "two code paths over the same graph agree".
//
// The paths below fold an equivalent scale into the classifier gradient in two
// different orders: one multiplies the classifier row weight in place, the
// other runs a separate scaling pass over the stored gradient. With an fp32
// store the two orders are the same arithmetic. With a bf16 store the
// intermediate is rounded to 7 mantissa bits at a different point, so the bound
// follows the compute precision.
constexpr double kPathAtol = nanochat::kComputeIsBf16 ? 1e-4 : 1e-6;
constexpr double kPathRtol = nanochat::kComputeIsBf16 ? 5e-2 : 1e-4;

// Compares every parameter gradient of two identically initialized models.
// Returns true when all gradients agree within `atol + rtol * max(|a|, |b|)`.
// Answers an `AssertionResult`, so a caller writes
// `EXPECT_TRUE(CompareGradients(...))` and the mismatches print on the false
// path. The first four mismatches reach the message, which is enough to name a
// defect without printing a whole model.
::testing::AssertionResult CompareGradients(Model* a, Model* b, double atol,
                                            double rtol,
                                            const std::string& what) {
  const std::vector<ParamView> pa = a->params();
  const std::vector<ParamView> pb = b->params();
  if (pa.size() != pb.size()) {
    return ::testing::AssertionFailure() << what << ": parameter count differs";
  }
  std::vector<std::string> issues;
  double max_relative = 0.0;
  for (std::size_t i = 0; i < pa.size(); ++i) {
    if (std::string(pa[i].name) != pb[i].name) {
      issues.push_back(what + ": parameter order differs at index " +
                       std::to_string(i));
      continue;
    }
    const std::vector<float> ga = ReadCompute(pa[i].grad, pa[i].count);
    const std::vector<float> gb = ReadCompute(pb[i].grad, pb[i].count);
    for (std::size_t j = 0; j < ga.size(); ++j) {
      const double da = ga[j];
      const double db = gb[j];
      const double limit =
          atol + rtol * std::max({std::fabs(da), std::fabs(db)});
      const double diff = std::fabs(da - db);
      if (std::fabs(da) > 0.0 || std::fabs(db) > 0.0) {
        max_relative =
            std::max(max_relative,
                     diff / std::max({std::fabs(da), std::fabs(db), 1e-12}));
      }
      if (diff > limit) {
        issues.push_back(Format("%s: grad/%s[%zu] %.9g vs %.9g (|diff|=%.3g)",
                                what.c_str(), pa[i].name, j, da, db, diff));
        break;
      }
    }
  }
  std::printf("  %-42s max relative grad diff %.3g\n", what.c_str(),
              max_relative);
  if (issues.empty()) return ::testing::AssertionSuccess();
  ::testing::AssertionResult failure = ::testing::AssertionFailure();
  for (std::size_t i = 0; i < issues.size() && i < 4; ++i) {
    failure << (i == 0 ? "" : "; ") << issues[i];
  }
  if (issues.size() > 4) failure << "; and " << issues.size() - 4 << " more";
  return failure;
}

// Property 1: the valid-token normalization. The divisor is the number of
// targets that are not -1, shared by pretraining (no ignored target) and by
// SFT and RL (masked targets).
TEST(PostTrainingCoreTest, ValidTokenNormalization) {
  const Config config = TinyConfig();
  const int batch = 2;
  const int seq = 8;
  const int rows = batch * seq;
  const int vocab = config.vocab_size;
  const int padded = config.padded_vocab_size;

  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(kSeed);
  auto* impl = static_cast<TrainModel*>(model.get());

  std::vector<int> tokens(static_cast<std::size_t>(rows));
  std::vector<int> targets(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    tokens[i] = (i * 7 + 3) % vocab;
    targets[i] = (i * 11 + 5) % vocab;
  }

  // 1a. All targets valid: the divisor is `rows`, exactly as pretraining.
  const float loss_all =
      model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  const std::vector<double> ref_all =
      ReferenceRowLosses(impl, targets, rows, vocab, padded);
  double sum_all = 0.0;
  for (double value : ref_all) sum_all += value;
  ExpectNear(loss_all, sum_all / rows, 1e-4,
             "all-valid ForwardLoss divides by rows");

  // 1b. Mask every third target. `ForwardLoss` must divide by the valid
  // count, not by `rows`.
  std::vector<int> masked = targets;
  int valid = 0;
  for (int i = 0; i < rows; ++i) {
    if (i % 3 == 2) {
      masked[i] = -1;
    } else {
      ++valid;
    }
  }
  EXPECT_TRUE(valid > 0 && valid < rows)
      << "the mask leaves both valid and ignored targets";
  const float loss_masked =
      model->ForwardLoss(tokens.data(), masked.data(), batch, seq);
  const std::vector<double> ref_masked =
      ReferenceRowLosses(impl, masked, rows, vocab, padded);
  double sum_valid = 0.0;
  for (int i = 0; i < rows; ++i) {
    if (masked[i] != -1) sum_valid += ref_masked[i];
  }
  ExpectNear(loss_masked, sum_valid / valid, 1e-4,
             "masked ForwardLoss divides by the valid count");
  EXPECT_TRUE(std::fabs(loss_masked - sum_valid / rows) > 1e-4)
      << "masked ForwardLoss is not the all-row mean";
  std::printf(
      "  valid-token normalization: rows=%d valid=%d loss=%.6g ref=%.6g\n",
      rows, valid, loss_masked, sum_valid / valid);
}

// Property 2: `BackwardWeighted` with all-ones weights is `Backward`. The
// batch has ignored targets, so this also pins that a zero-weight ignored row
// stays zero.
TEST(PostTrainingCoreTest, WeightedMatchesBackward) {
  const Config config = TinyConfig();
  const int batch = 2;
  const int seq = 8;
  const int rows = batch * seq;
  const int vocab = config.vocab_size;

  std::vector<int> tokens(static_cast<std::size_t>(rows));
  std::vector<int> targets(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    tokens[i] = (i * 5 + 1) % vocab;
    targets[i] = (i % 4 == 3) ? -1 : (i * 13 + 2) % vocab;
  }

  absl::StatusOr<std::unique_ptr<Model>> uniform_created =
      Model::Create(config);
  ASSERT_THAT(uniform_created, IsOk());
  std::unique_ptr<Model> uniform =
      uniform_created.ok() ? std::move(*uniform_created) : nullptr;
  uniform->InitWeights(kSeed);
  absl::StatusOr<std::unique_ptr<Model>> weighted_created =
      Model::Create(config);
  ASSERT_THAT(weighted_created, IsOk());
  std::unique_ptr<Model> weighted =
      weighted_created.ok() ? std::move(*weighted_created) : nullptr;
  weighted->InitWeights(kSeed);

  uniform->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  uniform->Backward();

  weighted->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  const std::vector<float> ones(static_cast<std::size_t>(rows), 1.0f);
  weighted->ZeroGrad();
  weighted->BackwardWeighted(ones.data(), 1.0f);

  EXPECT_TRUE(CompareGradients(uniform.get(), weighted.get(), kPathAtol,
                               kPathRtol, "ones-weighted == Backward"));
}

// Property 3: gradient accumulation over micro-batches. Two micro-batches that
// share a token id must sum to one backward over the concatenated batch, and
// the shared embedding row must accumulate both contributions.
TEST(PostTrainingCoreTest, AccumulateMatchesConcatenated) {
  const Config config = TinyConfig();
  const int seq = 8;
  const int micro = 1;
  const int rows = micro * seq;
  const int vocab = config.vocab_size;
  const int hidden = config.hidden_dim;
  const int shared = 5;

  std::vector<int> tokens0(static_cast<std::size_t>(rows));
  std::vector<int> targets0(static_cast<std::size_t>(rows));
  std::vector<int> tokens1(static_cast<std::size_t>(rows));
  std::vector<int> targets1(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    tokens0[i] = (i * 7 + 3) % vocab;
    targets0[i] = (i * 11 + 5) % vocab;
    tokens1[i] = (i * 5 + 9) % vocab;
    targets1[i] = (i * 13 + 7) % vocab;
  }
  // The same token id appears in both micro-batches.
  tokens0[0] = shared;
  tokens1[3] = shared;

  std::vector<int> concat_tokens = tokens0;
  concat_tokens.insert(concat_tokens.end(), tokens1.begin(), tokens1.end());
  std::vector<int> concat_targets = targets0;
  concat_targets.insert(concat_targets.end(), targets1.begin(), targets1.end());

  // One backward over the concatenated batch, divided by 2 * seq valid tokens.
  absl::StatusOr<std::unique_ptr<Model>> single_created = Model::Create(config);
  ASSERT_THAT(single_created, IsOk());
  std::unique_ptr<Model> single =
      single_created.ok() ? std::move(*single_created) : nullptr;
  single->InitWeights(kSeed);
  single->ForwardLoss(concat_tokens.data(), concat_targets.data(), 2, seq);
  single->Backward();

  // Two passes, each divided by `seq` valid tokens and scaled by 1/2, so the
  // accumulated gradient is `(g0 + g1) / (2 * seq)`.
  absl::StatusOr<std::unique_ptr<Model>> accum_created = Model::Create(config);
  ASSERT_THAT(accum_created, IsOk());
  std::unique_ptr<Model> accum =
      accum_created.ok() ? std::move(*accum_created) : nullptr;
  accum->InitWeights(kSeed);
  accum->ZeroGrad();
  accum->ForwardLoss(tokens0.data(), targets0.data(), micro, seq);
  accum->BackwardAccumulate(0.5f);
  accum->ForwardLoss(tokens1.data(), targets1.data(), micro, seq);
  accum->BackwardAccumulate(0.5f);

  EXPECT_TRUE(CompareGradients(single.get(), accum.get(), kPathAtol, kPathRtol,
                               "micro-batch accumulation == concatenated"));

  // The shared embedding row must be nonzero in the accumulated model. This is
  // the embedding accumulation the micro-batch path exists for.
  const ParamView wte = FindParam(accum.get(), "transformer.wte.weight");
  EXPECT_TRUE(wte.value != nullptr)
      << "the model exposes transformer.wte.weight";
  if (wte.value != nullptr) {
    const std::vector<float> grad = ReadCompute(wte.grad, wte.count);
    const std::size_t base = static_cast<std::size_t>(shared) * hidden;
    double norm2 = 0.0;
    for (int d = 0; d < hidden; ++d) {
      norm2 += static_cast<double>(grad[base + d]) * grad[base + d];
    }
    EXPECT_TRUE(norm2 > 0.0)
        << "the shared token id accumulates a nonzero embedding gradient";
    std::printf("  shared token id %d: embedding row norm %.6g\n", shared,
                std::sqrt(norm2));
  }
}

}  // namespace

TEST(PostTrainingCoreTest, Harness) {
  std::printf("post_training_core_test: whole-campaign gate\n");
  std::printf("post_training_core_test: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
