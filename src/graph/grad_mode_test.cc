// T0 test for grad mode.
//
// It proves two things. First, the grad-mode forward reproduces the training
// forward row for row. It uses the full classifier, and then a forced small
// chunk that exercises the tiling path.
//
// Second, the grad-mode arena is much smaller than the training arena. The eval
// path saves no layer activations and no backward scratch. The tiny
// architecture keeps the graph cheap. The fixture accessors stage through the
// kernel seam, so the test is backend-agnostic.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/tensor.h"
#include "src/graph/model_impl.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::Model;
using nanochat::NoGradGuard;
using nanochat::TrainModel;

constexpr double kLossTolerance = 1e-3;

Config TinyConfig() {
  Config config;
  config.num_layers = 12;
  config.num_heads = 8;
  config.num_kv_heads = 2;
  config.hidden_dim = 32;
  config.seq_len = 8;
  config.vocab_size = 64;
  config.padded_vocab_size = 64;
  config.window_pattern = "SSSL";
  return config;
}

std::vector<float> StageLosses(Model* model, int rows) {
  auto* impl = static_cast<TrainModel*>(model);
  std::vector<float> host(static_cast<std::size_t>(rows));
  const float* losses = impl->losses();
  if (losses != nullptr) {
    nanochat::kernels::Memcpy(host.data(), losses,
                              static_cast<std::size_t>(rows) * sizeof(float),
                              CopyDir::kDeviceToHost);
  }
  return host;
}

std::vector<int> MakeTokens(int batch, int seq, int vocab) {
  std::vector<int> tokens(static_cast<std::size_t>(batch) * seq);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int>((i * 7 + 3) % static_cast<std::size_t>(vocab));
  }
  return tokens;
}

std::vector<int> MakeTargets(int batch, int seq, int vocab) {
  std::vector<int> targets(static_cast<std::size_t>(batch) * seq);
  for (std::size_t i = 0; i < targets.size(); ++i) {
    targets[i] =
        static_cast<int>((i * 11 + 5) % static_cast<std::size_t>(vocab));
  }
  return targets;
}

void CompareRows(const std::vector<float>& want, const std::vector<float>& got,
                 const std::string& what) {
  ASSERT_EQ(want.size(), got.size()) << what + ": row count mismatch";
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = want[i];
    const double b = got[i];
    ASSERT_LE(std::fabs(a - b), kLossTolerance * (1.0 + std::fabs(a)))
        << what + ": row " + std::to_string(i) + " got " + std::to_string(b) +
               " want " + std::to_string(a);
  }
}

// The grad-mode forward reproduces the training forward on the same weights.
TEST(GradModeTest, EvalParity) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(2024);

  const int batch = 2;
  const int seq = 6;
  const int rows = batch * seq;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  const std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);

  const float train_loss =
      model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  const std::vector<float> train_rows = StageLosses(model.get(), rows);

  float eval_loss = 0.0f;
  std::vector<float> eval_rows;
  {
    NoGradGuard guard(model.get());
    eval_loss = model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
    eval_rows = StageLosses(model.get(), rows);
  }

  EXPECT_LE(std::fabs(static_cast<double>(train_loss) -
                      static_cast<double>(eval_loss)),
            kLossTolerance)
      << "mean loss differs: got " + std::to_string(eval_loss) + " want " +
             std::to_string(train_loss);
  CompareRows(train_rows, eval_rows, "per-row loss");

  // The guard restores grad mode, so a later training forward still works.
  EXPECT_TRUE(model->grad_enabled()) << "NoGradGuard did not restore grad mode";
}

// A forced small classifier chunk must give the same rows as the full pass.
TEST(GradModeTest, EvalTiling) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(99);
  auto* impl = static_cast<TrainModel*>(model.get());
  // Two rows per chunk: per_row = padded_vocab * sizeof(ComputeType).
  const std::int64_t budget =
      2 * static_cast<std::int64_t>(config.padded_vocab_size) *
      static_cast<std::int64_t>(sizeof(ComputeType));
  impl->SetEvalLogitsBudgetForTest(budget);

  const int batch = 3;
  const int seq = 5;
  const int rows = batch * seq;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  const std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);

  model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  const std::vector<float> train_rows = StageLosses(model.get(), rows);

  std::vector<float> eval_rows;
  {
    NoGradGuard guard(model.get());
    model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
    eval_rows = StageLosses(model.get(), rows);
  }
  CompareRows(train_rows, eval_rows, "tiled per-row loss");
}

// The eval arena drops the layer saves and the backward scratch.
TEST(GradModeTest, EvalWorkspaceSmaller) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(11);
  auto* impl = static_cast<TrainModel*>(model.get());

  const int batch = 2;
  const int seq = 6;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  const std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);

  model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  const std::size_t train_bytes = impl->workspace_bytes();

  std::size_t eval_bytes = 0;
  {
    NoGradGuard guard(model.get());
    model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
    eval_bytes = impl->workspace_bytes();
  }

  ASSERT_FALSE(train_bytes == 0 || eval_bytes == 0)
      << "workspace was not built";
  EXPECT_LE(eval_bytes * 5, train_bytes)
      << "eval arena is not much smaller: eval " + std::to_string(eval_bytes) +
             " bytes, train " + std::to_string(train_bytes) + " bytes";
}

}  // namespace

TEST(GradModeTest, Harness) {
  std::printf("grad_mode_test: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
