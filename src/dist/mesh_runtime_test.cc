// src/dist/mesh_runtime_test.cc -- the single-client multi-device runtime on
// the CPU backend.
//
// The gate: two replicas that split one global batch reduce with the in-process
// collective and equal one replica on the whole batch. The two runs differ only
// in the mesh size, so the loss and every parameter must agree.
//
// CPU only; no GPU and no broker.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/config.h"
#include "nanochat/mesh.h"
#include "nanochat/model.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "src/dist/mesh_runtime.h"
#include "src/harness/train.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Config;
using nanochat::MeshRuntime;
using nanochat::MeshRuntimeConfig;
using nanochat::MeshSpec;
using nanochat::Model;
using nanochat::ParamView;

constexpr std::uint64_t kSeed = 20241001;
Config TinyConfig() {
  Config config;
  config.num_layers = 2;
  config.num_heads = 8;
  config.num_kv_heads = 2;
  config.hidden_dim = 32;
  config.seq_len = 8;
  config.vocab_size = 64;
  config.padded_vocab_size = 64;
  config.window_pattern = "SL";
  return config;
}

MeshRuntimeConfig TinyRuntimeConfig(const Config& model) {
  MeshRuntimeConfig config;
  config.model = model;
  config.batch = 4;
  config.grad_accum = 2;
  config.seq = 8;
  config.seed = kSeed;
  config.scheduler.num_iterations = 2;
  return config;
}

std::vector<int> MakeIds(int rows, int vocab, int a, int b) {
  std::vector<int> ids(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    ids[static_cast<std::size_t>(i)] = (i * a + b) % vocab;
  }
  return ids;
}

// The tolerance for "N replicas equal one replica". A replica reduces the same
// global batch in a different summation order, so the two trajectories differ
// by accumulation roundoff. A bf16 build rounds every activation to 7 mantissa
// bits, which widens that gap, so the bound follows the compute precision.
constexpr double kReplicaTolerance = nanochat::kComputeIsBf16 ? 5e-3 : 1e-4;

// Compares the fp32 master weights, the canonical persistent state. Two
// replicas that ran the same global batch must agree on that state; the bf16
// compute copies can differ by one storage unit in the last place when the two
// fp32 masters straddle a rounding boundary, so they are not the right
// comparison target.
void CompareParameters(const Model& a, const Model& b, const std::string& what,
                       double tolerance) {
  const std::vector<ParamView> pa = a.params();
  const std::vector<ParamView> pb = b.params();
  ASSERT_EQ(pa.size(), pb.size()) << what + ": parameter count mismatch";
  double worst = 0.0;
  for (std::size_t i = 0; i < pa.size(); ++i) {
    for (std::int64_t j = 0; j < pa[i].count; ++j) {
      worst = std::max(worst, std::fabs(static_cast<double>(pa[i].master[j]) -
                                        static_cast<double>(pb[i].master[j])));
    }
  }
  EXPECT_LE(worst, tolerance)
      << what + ": parameter mismatch, worst = " + std::to_string(worst);
}

// Two replicas equal one replica on the same global batch.
TEST(MeshRuntimeTest, TwoReplicasEqualOne) {
  const Config model = TinyConfig();
  const MeshRuntimeConfig config = TinyRuntimeConfig(model);
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);

  MeshRuntime single(MeshSpec::Data(1), config);
  MeshRuntime pair(MeshSpec::Data(2), config);

  float loss_single = 0.0f;
  float loss_pair = 0.0f;
  for (int step = 0; step < 2; ++step) {
    loss_single = single.TrainStep(tokens.data(), targets.data());
    loss_pair = pair.TrainStep(tokens.data(), targets.data());
  }

  EXPECT_LE(std::fabs(loss_single - loss_pair), 1e-4f)
      << "the global loss differs: one replica " + std::to_string(loss_single) +
             ", two replicas " + std::to_string(loss_pair);
  CompareParameters(*single.model(0), *pair.model(0), "replica 0 vs one",
                    kReplicaTolerance);
  CompareParameters(*single.model(0), *pair.model(1), "replica 1 vs one",
                    kReplicaTolerance);
}

// Four replicas equal one replica: the collective scales past a pair.
TEST(MeshRuntimeTest, FourReplicasEqualOne) {
  const Config model = TinyConfig();
  MeshRuntimeConfig config = TinyRuntimeConfig(model);
  config.batch = 8;
  config.grad_accum = 1;
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);

  MeshRuntime single(MeshSpec::Data(1), config);
  MeshRuntime quad(MeshSpec::Data(4), config);
  single.TrainStep(tokens.data(), targets.data());
  quad.TrainStep(tokens.data(), targets.data());

  for (int rank = 0; rank < quad.world_size(); ++rank) {
    CompareParameters(*single.model(0), *quad.model(rank),
                      "replica " + std::to_string(rank) + " vs one",
                      kReplicaTolerance);
  }
}

// The replicas of one runtime stay byte-identical after several steps.
TEST(MeshRuntimeTest, ReplicasStayEqual) {
  const Config model = TinyConfig();
  const MeshRuntimeConfig config = TinyRuntimeConfig(model);
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 13, 1);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 17, 9);

  MeshRuntime pair(MeshSpec::Data(2), config);
  for (int step = 0; step < 3; ++step) {
    pair.TrainStep(tokens.data(), targets.data());
  }
  CompareParameters(*pair.model(0), *pair.model(1), "replica 0 vs replica 1",
                    0.0);
}

// The accessors and the configured shape.
TEST(MeshRuntimeTest, RuntimeShape) {
  const Config model = TinyConfig();
  MeshRuntimeConfig config = TinyRuntimeConfig(model);
  MeshRuntime pair(MeshSpec::Data(2), config);
  EXPECT_EQ(pair.world_size(), 2) << "world_size is not 2";
  EXPECT_EQ(pair.global_batch(), config.batch) << "global_batch is wrong";
  EXPECT_EQ(pair.slice_batch(), config.batch / 2) << "slice_batch is wrong";
  EXPECT_EQ(pair.effective_seq(), config.seq) << "effective_seq is wrong";
  EXPECT_EQ(pair.model(2), nullptr) << "model(2) must be null";
  EXPECT_GT(pair.param_count(0), 0) << "replica 0 has no parameters";
  EXPECT_EQ(pair.param_count(0), pair.param_count(1))
      << "the replicas have different parameter counts";
}

// The step metrics: one loss per replica, the reduced gradient norm, and the
// step time.
TEST(MeshRuntimeTest, Metrics) {
  const Config model = TinyConfig();
  const MeshRuntimeConfig config = TinyRuntimeConfig(model);
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);

  MeshRuntime pair(MeshSpec::Data(2), config);
  const std::uint64_t before = pair.ParamDigest(0);
  EXPECT_EQ(before, pair.ParamDigest(1)) << "the replicas start unequal";
  const float loss = pair.TrainStep(tokens.data(), targets.data());
  EXPECT_EQ(pair.ParamDigest(0), pair.ParamDigest(1))
      << "the replica digest differs after a step";
  EXPECT_NE(pair.ParamDigest(0), before) << "a step must change the parameters";
  const nanochat::MeshMetrics& metrics = pair.metrics();
  EXPECT_EQ(static_cast<int>(metrics.loss.size()), pair.world_size())
      << "metrics.loss must hold one entry per replica";
  EXPECT_GT(metrics.step_seconds, 0.0f) << "step_seconds must be positive";
  EXPECT_GE(metrics.grad_norm, 0.0f) << "grad_norm must not be negative";
  float mean = 0.0f;
  for (float value : metrics.loss) mean += value;
  mean /= static_cast<float>(metrics.loss.size());
  EXPECT_LE(std::fabs(mean - loss), 1e-4f)
      << "the mean per-replica loss differs from TrainStep";
}

// A save carries the optimizer state and the step, so a resumed run continues
// the schedule and equals one uninterrupted run.
TEST(MeshRuntimeTest, Resume) {
  const Config model = TinyConfig();
  const MeshRuntimeConfig config = TinyRuntimeConfig(model);
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);
  const std::string path = "mesh_runtime_resume.nchkpt01";

  MeshRuntime uninterrupted(MeshSpec::Data(1), config);
  uninterrupted.TrainStep(tokens.data(), targets.data());
  uninterrupted.TrainStep(tokens.data(), targets.data());
  EXPECT_EQ(uninterrupted.step(), 2) << "the step is not 2 after two steps";

  MeshRuntime resumed(MeshSpec::Data(1), config);
  resumed.TrainStep(tokens.data(), targets.data());
  resumed.Save(path);
  EXPECT_EQ(resumed.step(), 1) << "the step is not 1 after one step";

  MeshRuntime restarted(MeshSpec::Data(1), config);
  restarted.Load(path);
  EXPECT_EQ(restarted.step(), 1) << "the loaded step is not 1";
  restarted.TrainStep(tokens.data(), targets.data());

  CompareParameters(*uninterrupted.model(0), *restarted.model(0),
                    "resume vs uninterrupted", 0.0);
  std::remove(path.c_str());
}

// A parameter-only load moves the parameters and leaves the optimizer state and
// the step alone. Two runtimes that start from the same parameters and the same
// fresh optimizer state must stay equal after one step: one loaded the
// parameters through `LoadWeights`, and the other through the parameter-only
// `Checkpointer::LoadModel`.
TEST(MeshRuntimeTest, LoadWeightsKeepsOptimizerState) {
  const Config model = TinyConfig();
  const MeshRuntimeConfig config = TinyRuntimeConfig(model);
  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);
  const std::string full_path = "mesh_runtime_full.nchkpt01";
  const std::string params_path = "mesh_runtime_params_only.nchkpt01";

  // The source run trains one step, so its optimizer state is not zero.
  MeshRuntime source(MeshSpec::Data(1), config);
  source.TrainStep(tokens.data(), targets.data());
  source.Save(full_path);
  EXPECT_THAT(nanochat::Checkpointer::SaveModel(*source.model(0), params_path),
              IsOk())
      << "params-only: save failed";

  // `LoadWeights` reads the full file but stops before the optimizer
  // section. The step stays at zero and the parameters arrive.
  MeshRuntime loaded(MeshSpec::Data(1), config);
  loaded.LoadWeights(full_path);
  EXPECT_EQ(loaded.step(), 0) << "load_weights: the step moved";

  // The reference runtime gets the same parameters through the parameter-only
  // loader, so it also keeps the fresh optimizer state.
  MeshRuntime reference(MeshSpec::Data(1), config);
  ASSERT_TRUE(
      nanochat::Checkpointer::LoadModel(reference.model(0), params_path))
      << "load_weights: the reference parameter-only load failed";

  // One step from the same parameters and the same fresh optimizer state must
  // agree exactly. A loaded optimizer state would diverge.
  loaded.TrainStep(tokens.data(), targets.data());
  reference.TrainStep(tokens.data(), targets.data());
  CompareParameters(*loaded.model(0), *reference.model(0),
                    "load_weights vs a fresh optimizer", 0.0);
  std::remove(full_path.c_str());
  std::remove(params_path.c_str());
}

// The runtime forwards a `-1` target to the masked loss unchanged. An ignored
// row contributes nothing, so the loss equals the loss over the valid rows
// alone, and a different target on an ignored row changes nothing. This is the
// one-device supervised fine-tuning path.
TEST(MeshRuntimeTest, MaskedTargetsIgnoreLoss) {
  const Config model = TinyConfig();
  MeshRuntimeConfig config = TinyRuntimeConfig(model);
  config.batch = 4;
  config.grad_accum = 1;
  const int seq = config.seq;
  const int rows = config.batch * seq;
  const int valid_rows = config.batch / 2;

  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 13, 7);
  std::vector<int> targets = MakeIds(rows, model.vocab_size, 17, 3);
  for (int i = valid_rows * seq; i < rows; ++i) {
    targets[static_cast<std::size_t>(i)] = -1;
  }

  MeshRuntime runtime(MeshSpec::Data(1), config);
  const float masked = runtime.model(0)->ForwardLoss(
      tokens.data(), targets.data(), config.batch, seq);
  const float valid = runtime.model(0)->ForwardLoss(
      tokens.data(), targets.data(), valid_rows, seq);
  EXPECT_LE(std::fabs(masked - valid), 1e-5f)
      << "the masked loss differs from the valid-row loss: " +
             std::to_string(masked) + " vs " + std::to_string(valid);

  // Filling the ignored rows with a valid target changes the loss, so the
  // runtime honors the ignore index instead of treating it as token 0.
  std::vector<int> filled = targets;
  for (int i = valid_rows * seq; i < rows; ++i) {
    filled[static_cast<std::size_t>(i)] = 1;
  }
  const float filled_loss = runtime.model(0)->ForwardLoss(
      tokens.data(), filled.data(), config.batch, seq);
  EXPECT_GE(std::fabs(masked - filled_loss), 1e-6f)
      << "filling the ignored rows did not change the loss";

  // One runtime step returns the same masked loss.
  const float step_loss = runtime.TrainStep(tokens.data(), targets.data());
  EXPECT_TRUE(std::isfinite(step_loss))
      << "a masked runtime step returned a non-finite loss";
  EXPECT_LE(std::fabs(step_loss - masked), 1e-5f)
      << "the runtime step loss differs from the masked forward loss: " +
             std::to_string(step_loss) + " vs " + std::to_string(masked);
}

}  // namespace

TEST(MeshRuntimeTest, Harness) { nanochat::RequireSandboxOrDie("test"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
