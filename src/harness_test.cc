// src/harness_test.cc -- the training harness utilities and driver.
//
// Uses the same tiny architecture as `src/generate_test.cc` and
// `src/optim_test.cc` and checks, in order:
//   1. the `mfu.h` FLOP numbers against hand-computed values;
//   2. `Logger` writes a structured record to the run file;
//   3. the `Checkpointer` container round-trips every parameter;
//   4. one `TrainLoop` step matches a hand-run `Model::TrainStep`;
//   5. `EvalBpb` produces a finite bits-per-byte.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanochat/data.h"
#include "nanochat/dataloader.h"
#include "nanochat/logger.h"
#include "nanochat/mfu.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "nanochat/tensor.h"
#include "nanochat/tokenizer.h"
#include "src/cli.h"
#include "src/ops.h"
#include "src/tokenizer/split_pattern.h"
#include "src/tokenizer/tokenizer_internal.h"
#include "src/train.h"

namespace {

using nanochat::Checkpointer;
using nanochat::ComputeType;
using nanochat::Config;
using nanochat::DataLoader;
using nanochat::Logger;
using nanochat::LogRecord;
using nanochat::Model;
using nanochat::Optimizer;
using nanochat::OptimizerConfig;
using nanochat::Scheduler;
using nanochat::SchedulerConfig;
using nanochat::TrainConfig;
using nanochat::TrainLoop;
using HwCheck = nanochat::TrainConfig::HwCheck;

constexpr std::uint64_t kSeed = 20241001;
int g_failures = 0;

void Fail(const std::string& message) {
  std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  ++g_failures;
}

void ExpectTrue(bool value, const std::string& what) {
  if (!value) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void ExpectNear(double actual, double expected, double tolerance,
                const std::string& what) {
  if (std::fabs(actual - expected) > tolerance) {
    std::fprintf(stderr, "FAIL: %s: got %.10g want %.10g\n", what.c_str(),
                 actual, expected);
    ++g_failures;
  }
}

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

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

void TestMfu() {
  const Config config = TinyConfig();
  // Hand-computed for the tiny architecture. See the node spec:
  // 23600 matmul parameters; 6 * 23600 + 12 * 8 * 4 * 8 * 2 = 147744.
  ExpectNear(nanochat::EstimateFlopsPerToken(config), 147744.0, 1e-6,
             "EstimateFlopsPerToken");
  ExpectNear(nanochat::EstimatePrefillFlops(config, 4), 191360.0, 1e-6,
             "EstimatePrefillFlops");
  ExpectNear(nanochat::EstimateDecodeFlops(config, 8), 49248.0, 1e-6,
             "EstimateDecodeFlops");

  // One declared rate per GPU. An H100 NVL resolves to the `h100` declaration,
  // because the tree declares no NVL entry, so the reference line and the
  // roofline report divide by the same number on that GPU. A sub-SKU with its
  // own rate needs its own `devices[]` entry.
  ExpectNear(nanochat::PeakFlopsForDevice("NVIDIA H100 NVL"), 989e12, 1.0,
             "PeakFlops H100 NVL reads the h100 declaration");
  // A GPU with no declaration has no rate: the tree declares none of these,
  // and a second table of plausible numbers is what the declaration replaced.
  ExpectNear(nanochat::PeakFlopsForDevice("NVIDIA B200"), 0.0, 1e-9,
             "PeakFlops for an undeclared GPU reads 0");
  ExpectNear(nanochat::PeakFlopsForDevice("unknown device"), 0.0, 1e-9,
             "PeakFlops unknown");
  ExpectNear(nanochat::PeakFlopsForDevice(""), 0.0, 1e-9, "PeakFlops empty");

  const double expected_mfu = 1000.0 * 147744.0 / 11.34e12;
  ExpectNear(nanochat::ComputeMfu(config, 1000.0, 11.34e12), expected_mfu,
             1e-12, "ComputeMfu");
  ExpectNear(nanochat::ComputeMfu(config, 1000.0, 0.0), 0.0, 1e-12,
             "ComputeMfu unknown device");
}

// The 20-layer throughput shape: the `big` profile of the chain, and the shape
// the PGO target `profiles/pgo/big` measures on the H100. The command is
//
//   tools/nanochat roofline --device h100 --precision bf16 --batch 16
//       --layers 20 --heads 10 --kv-heads 5 --hidden 1280 --seq 1024
//       --vocab 32768 --padded-vocab 32768 --window-pattern SSL
//
// The rungs the report and quote are pinned here: 53.38 ms of model bound
// at 79.93 percent, and 64.09 ms once the Muon orthogonalisation's arithmetic
// is counted at the compute-type peak. A model flag that stops reaching the
// estimator, or a counter row that changes, breaks this test rather than a
// document.
//
// The shape is not written here. It comes from `ReferenceThroughputConfig`,
// which is also the default of `tools/nanochat roofline`, so the numbers below
// pin the default report and not a private copy of it.
void TestBigShapeRoofline() {
  const Config config = nanochat::ReferenceThroughputConfig();
  ExpectNear(static_cast<double>(config.num_layers), 20.0, 1e-9,
             "reference shape layers");
  ExpectNear(static_cast<double>(config.num_heads), 10.0, 1e-9,
             "reference shape heads");
  ExpectNear(static_cast<double>(config.num_kv_heads), 5.0, 1e-9,
             "reference shape kv-heads");
  ExpectNear(static_cast<double>(config.hidden_dim), 1280.0, 1e-9,
             "reference shape hidden");
  ExpectNear(static_cast<double>(config.seq_len), 1024.0, 1e-9,
             "reference shape seq");
  ExpectNear(static_cast<double>(config.padded_vocab_size), 32768.0, 1e-9,
             "reference shape padded vocab");
  ExpectTrue(config.window_pattern == "SSL", "reference shape window");

  nanochat::ModelPlan plan = nanochat::ReferenceThroughputPlan();
  ExpectNear(static_cast<double>(plan.batch), 16.0, 1e-9,
             "reference shape batch");
  ExpectTrue(plan.device_name == "h100", "reference shape device");
  ExpectNear(static_cast<double>(plan.total_tokens), 5.84e9, 1.0,
             "reference run length");
  plan.build = nanochat::ComputePrecision::kBf16;

  // 2,575,568,544 FLOP per token, which the reference's own
  // `model.estimate_flops()` agrees with to the digit, over 16384 tokens per
  // step.
  const double per_token = nanochat::EstimateFlopsPerToken(config);
  ExpectNear(per_token, 2.575568544e9, 1.0, "big shape FLOPs per token");
  ExpectNear(per_token * 16384.0, 42.2e12, 0.05e12, "big shape FLOPs per step");

  // The default reports the shipped stage, which runs the orthogonalisation.
  ExpectNear(static_cast<double>(plan.muon_ns_steps), 5.0, 1e-9,
             "reference shape Muon iterations");
  const nanochat::PerformanceEstimate estimate =
      nanochat::EstimatePerformance(config, plan);
  ExpectNear(1000.0 * estimate.step_seconds, 64.09, 0.05,
             "big shape roofline with the Muon arithmetic, ms");
  ExpectNear(estimate.optimizer_flops, 10.59e12, 0.01e12,
             "big shape Muon FLOPs per step");
  ExpectNear(estimate.model_mfu, 0.6657, 5e-4,
             "big shape MFU once the Muon arithmetic is counted");
  ExpectNear(static_cast<double>(estimate.tokens_per_step), 16384.0, 1e-9,
             "big shape tokens per step");
  // 5.84 billion tokens at 16384 per step, rounded up.
  ExpectNear(static_cast<double>(estimate.steps), 356446.0, 1e-9,
             "big shape run steps");

  // The structural row: the same plan with the iterations left out, which is
  // the shape of the model alone and the denominator the optimizer row divides.
  plan.muon_ns_steps = 0;
  const nanochat::PerformanceEstimate without_muon =
      nanochat::EstimatePerformance(config, plan);
  ExpectNear(1000.0 * without_muon.step_seconds, 53.38, 0.05,
             "big shape roofline without the Muon arithmetic, ms");
  ExpectNear(without_muon.model_mfu, 0.7993, 5e-4,
             "big shape roofline MFU without the Muon arithmetic");
}

void TestMuonFlops() {
  // The optimizer's arithmetic is a property of the shape and the iteration
  // count, so it is linear in the count and zero without it.
  Config config = TinyConfig();
  const double five = nanochat::EstimateMuonFlopsPerStep(config, 5);
  ExpectNear(nanochat::EstimateMuonFlopsPerStep(config, 0), 0.0, 1e-12,
             "Muon FLOPs at zero iterations");
  ExpectNear(nanochat::EstimateMuonFlopsPerStep(config, 10), 2.0 * five, 1e-9,
             "Muon FLOPs are linear in the iteration count");

  // The `h100` profile of src/train.cc's chain, against the independent count
  // of `backends/cuda/kernels/muon_benchmark.cc`. The benchmark reports
  // 271119.828 MFLOP per step, of which the 4x12 value gate is 0.018 MFLOP;
  // this estimator excludes that matrix because its arithmetic is zero at this
  // precision, so the two agree to 271119.810560 MFLOP. The two code paths
  // share no arithmetic, so the agreement is a check on both.
  Config h100;
  h100.num_layers = 8;
  h100.num_heads = 8;
  h100.num_kv_heads = 4;
  h100.hidden_dim = 512;
  h100.seq_len = 256;
  h100.vocab_size = 32768;
  h100.padded_vocab_size = 32768;
  h100.window_pattern = "L";
  // In FLOPs, so the tolerance is one FLOP out of 2.7e11.
  ExpectNear(nanochat::EstimateMuonFlopsPerStep(h100, 5), 271119810560.0, 1.0,
             "Muon FLOPs at the h100 profile");
}

void TestLogger() {
  const std::string path = TempPath("harness.log");
  {
    Logger logger(path);
    LogRecord record;
    record.step = 7;
    record.loss = 1.5f;
    record.lr = 0.25f;
    record.grad_norm = 3.0f;
    record.tokens_per_second = 100.0f;
    record.mfu = 0.5f;
    record.step_ms = 21000.0f;
    record.data_ms = 12.0f;
    record.forward_ms = 1500.0f;
    record.backward_ms = 3200.0f;
    record.sync_ms = 1200.0f;
    record.optim_ms = 1100.0f;
    record.eval_ms = 0.0f;
    logger.Log(record);
    logger.Info("hello");
    logger.Close();
  }
  std::ifstream in(path);
  std::string contents((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  if (contents.find("step 000007") == std::string::npos ||
      contents.find("loss 1.500000") == std::string::npos ||
      contents.find("mfu 50.00%") == std::string::npos ||
      contents.find("step_ms 21000.000") == std::string::npos ||
      contents.find("sync_ms 1200.000") == std::string::npos ||
      contents.find("[nanochat] hello") == std::string::npos) {
    Fail("Logger output missing an expected field: " + contents);
  }
}

// A fixed in-memory document source for the harness test: it yields each
// document once, `source_batch` at a time.
class VectorSource : public nanochat::DocumentSource {
 public:
  VectorSource(std::vector<std::string> documents, std::size_t source_batch)
      : documents_(std::move(documents)), source_batch_(source_batch) {}

  absl::StatusOr<bool> Next(std::vector<std::string>* documents) override {
    if (index_ >= documents_.size()) return false;
    documents->clear();
    const std::size_t end = index_ + source_batch_;
    for (; index_ < end && index_ < documents_.size(); ++index_) {
      documents->push_back(documents_[index_]);
    }
    return true;
  }

 private:
  std::vector<std::string> documents_;
  std::size_t source_batch_ = 1;
  std::size_t index_ = 0;
};

void TestTrainLoopMatchesHandRun() {
  Config config = TinyConfig();
  // The native tokenizer starts at 256 byte tokens, so the model vocab must be
  // larger than the tiny default.
  config.vocab_size = 512;
  config.padded_vocab_size = 512;
  const int batch = 2;
  const int seq = 8;

  const std::string tokenizer_path = TempPath("harness.nctoken");
  if (!nanochat::SaveTokenizer(tokenizer_path, nanochat::NanochatSplitPattern(),
                               {}, {{"<|bos|>", 256}})) {
    Fail("harness: SaveTokenizer failed");
    return;
  }
  std::unique_ptr<nanochat::Tokenizer> tokenizer =
      nanochat::LoadTokenizer(tokenizer_path);
  if (tokenizer == nullptr) {
    Fail("harness: LoadTokenizer failed");
    return;
  }
  auto documents = std::make_shared<std::vector<std::string>>(
      std::vector<std::string>{"alpha", "beta", "gamma", "delta", "epsilon",
                               "zeta", "eta", "theta", "iota", "kappa"});
  nanochat::DocumentSourceFactory factory = [documents]()
      -> absl::StatusOr<std::unique_ptr<nanochat::DocumentSource>> {
    return std::make_unique<VectorSource>(*documents, 4);
  };

  // The probe loader produces the hand-run input with the same settings as
  // `TrainLoop`: same documents, tokenizer, threads, and buffer.
  nanochat::DataLoader probe(factory, tokenizer.get(), batch, seq, kSeed, 1,
                             16);
  std::vector<int> tokens(static_cast<std::size_t>(batch) * seq);
  std::vector<int> targets(static_cast<std::size_t>(batch) * seq);
  if (!probe.Next(tokens.data(), targets.data())) {
    Fail("harness: the probe loader produced no batch");
    return;
  }

  // Hand-run: one TrainStep with the same weights and the same first batch.
  absl::StatusOr<std::unique_ptr<Model>> hand_created = Model::Create(config);
  if (!hand_created.ok()) {
    Fail("cannot create the model: " +
         std::string(hand_created.status().message()));
  }
  std::unique_ptr<Model> hand =
      hand_created.ok() ? std::move(*hand_created) : nullptr;
  hand->InitWeights(kSeed);
  SchedulerConfig scheduler_config;
  scheduler_config.num_iterations = 1;
  Scheduler scheduler(scheduler_config);
  OptimizerConfig optimizer_config;
  std::unique_ptr<Optimizer> optimizer =
      nanochat::CreateOptimizer(hand.get(), optimizer_config, scheduler);
  const float expected = hand->TrainStep(tokens.data(), targets.data(), batch,
                                         seq, optimizer.get());

  // Driver: the first training step must reproduce it.
  TrainConfig train_config;
  train_config.model = config;
  train_config.batch = batch;
  train_config.seq = seq;
  train_config.num_iterations = 1;
  train_config.log_every = 0;
  train_config.seed = kSeed;
  train_config.tokenizer_path = tokenizer_path;
  train_config.train_source = factory;
  train_config.tokenizer_threads = 1;
  train_config.document_buffer = 16;
  TrainLoop loop(std::move(train_config));
  const float got = loop.Run();
  ExpectNear(static_cast<double>(got), static_cast<double>(expected), 1e-5,
             "TrainLoop vs hand-run TrainStep");

  // Checkpointer round-trip through the `Checkpoint` container.
  const std::string checkpoint = TempPath("harness.ckpt");
  if (const absl::Status saved = Checkpointer::SaveModel(*hand, checkpoint);
      !saved.ok()) {
    Fail("Checkpointer::SaveModel failed: " + std::string(saved.message()));
  }
  absl::StatusOr<std::unique_ptr<Model>> reloaded_created =
      Model::Create(config);
  if (!reloaded_created.ok()) {
    Fail("cannot create the model: " +
         std::string(reloaded_created.status().message()));
  }
  std::unique_ptr<Model> reloaded =
      reloaded_created.ok() ? std::move(*reloaded_created) : nullptr;
  reloaded->InitWeights(kSeed + 99);
  if (!Checkpointer::LoadModel(reloaded.get(), checkpoint)) {
    Fail("Checkpointer::LoadModel failed");
  }
  const std::vector<nanochat::ParamView> a = hand->params();
  const std::vector<nanochat::ParamView> b = reloaded->params();
  if (a.size() != b.size()) {
    Fail("Checkpointer parameter count mismatch");
  } else {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      for (std::int64_t j = 0; j < a[i].count; ++j) {
        worst = std::max(
            worst,
            std::fabs(static_cast<double>(nanochat::AsF(a[i].value[j])) -
                      static_cast<double>(nanochat::AsF(b[i].value[j]))));
      }
    }
    if (worst > 0.0) Fail("Checkpointer round-trip changed a parameter");
  }

  // A bf16-stored file loads into the fp32 build: the reader converts each
  // element, and the writer stored the true tensor shape.
  {
    nanochat::Checkpoint stored;
    const absl::Status load = stored.Load(checkpoint);
    if (!load.ok()) {
      Fail("Checkpoint::Load failed: " + std::string(load.message()));
    }
    bool saw_matrix_shape = false;
    for (nanochat::TensorRecord& record : stored.tensors()) {
      if (record.shape.size() == 2) saw_matrix_shape = true;
      const std::size_t count = static_cast<std::size_t>(record.numel());
      std::vector<std::byte> narrowed(count * 2);
      for (std::size_t i = 0; i < count; ++i) {
        float value = 0.0f;
        std::memcpy(&value, record.data.data() + i * sizeof(float),
                    sizeof(value));
        const std::uint16_t bits = nanochat::FloatToBf16Bits(value);
        std::memcpy(narrowed.data() + i * 2, &bits, 2);
      }
      record.dtype = nanochat::DType::kBf16;
      record.data = std::move(narrowed);
    }
    if (!saw_matrix_shape) Fail("the writer did not store a matrix shape");
    const std::string narrow_path = TempPath("harness_bf16.ckpt");
    if (!stored.Save(narrow_path)) Fail("bf16 Checkpoint::Save failed");
    absl::StatusOr<std::unique_ptr<Model>> narrow_created =
        Model::Create(config);
    if (!narrow_created.ok()) {
      Fail("cannot create the model: " +
           std::string(narrow_created.status().message()));
    }
    std::unique_ptr<Model> narrow =
        narrow_created.ok() ? std::move(*narrow_created) : nullptr;
    narrow->InitWeights(kSeed + 7);
    if (!Checkpointer::LoadModel(narrow.get(), narrow_path)) {
      Fail("bf16 Checkpointer::LoadModel failed");
    }
    const std::vector<nanochat::ParamView> c = narrow->params();
    if (c.size() != a.size()) {
      Fail("bf16 load parameter count mismatch");
    } else {
      double worst_relative = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::int64_t j = 0; j < a[i].count; ++j) {
          const double want = static_cast<double>(nanochat::AsF(a[i].value[j]));
          const double got = static_cast<double>(nanochat::AsF(c[i].value[j]));
          const double scale = std::max(1e-6, std::fabs(want));
          worst_relative =
              std::max(worst_relative, std::fabs(want - got) / scale);
        }
      }
      // bf16 keeps seven mantissa bits, so the relative error is under 2^-8.
      if (worst_relative > 0.01) Fail("bf16 load error is too large");
    }
  }

  // EvalBpb on the validation loader.
  nanochat::DataLoader loader(factory, tokenizer.get(), batch, seq, kSeed, 1,
                              16);
  const float bpb = nanochat::EvalBpb(reloaded.get(), &loader, 1);
  if (!std::isfinite(bpb) || bpb <= 0.0f) {
    Fail("EvalBpb did not return a finite positive value");
  }
}

void TestGradientAccumulation() {
  const Config config = TinyConfig();
  const int micro_batch = 2;
  const int seq = 8;
  const int rows = micro_batch * seq;
  std::vector<int> tokens_a(static_cast<std::size_t>(rows));
  std::vector<int> targets_a(static_cast<std::size_t>(rows));
  std::vector<int> tokens_b(static_cast<std::size_t>(rows));
  std::vector<int> targets_b(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    tokens_a[static_cast<std::size_t>(i)] = (i * 7 + 3) % config.vocab_size;
    targets_a[static_cast<std::size_t>(i)] = (i * 11 + 5) % config.vocab_size;
    tokens_b[static_cast<std::size_t>(i)] = (i * 13 + 1) % config.vocab_size;
    targets_b[static_cast<std::size_t>(i)] = (i * 17 + 2) % config.vocab_size;
  }

  // Reference: one backward over the concatenated batch.
  absl::StatusOr<std::unique_ptr<Model>> reference_created =
      Model::Create(config);
  if (!reference_created.ok()) {
    Fail("cannot create the model: " +
         std::string(reference_created.status().message()));
  }
  std::unique_ptr<Model> reference =
      reference_created.ok() ? std::move(*reference_created) : nullptr;
  reference->InitWeights(kSeed);
  std::vector<int> tokens(tokens_a);
  tokens.insert(tokens.end(), tokens_b.begin(), tokens_b.end());
  std::vector<int> targets(targets_a);
  targets.insert(targets.end(), targets_b.begin(), targets_b.end());
  reference->ForwardLoss(tokens.data(), targets.data(), 2 * micro_batch, seq);
  reference->Backward();

  // Accumulated: two micro-batches, each scaled by 1/2, summed.
  absl::StatusOr<std::unique_ptr<Model>> accumulated_created =
      Model::Create(config);
  if (!accumulated_created.ok()) {
    Fail("cannot create the model: " +
         std::string(accumulated_created.status().message()));
  }
  std::unique_ptr<Model> accumulated =
      accumulated_created.ok() ? std::move(*accumulated_created) : nullptr;
  accumulated->InitWeights(kSeed);
  accumulated->ZeroGrad();
  accumulated->ForwardLoss(tokens_a.data(), targets_a.data(), micro_batch, seq);
  accumulated->BackwardAccumulate(0.5f);
  accumulated->ForwardLoss(tokens_b.data(), targets_b.data(), micro_batch, seq);
  accumulated->BackwardAccumulate(0.5f);

  const std::vector<nanochat::ParamView> ra = reference->params();
  const std::vector<nanochat::ParamView> aa = accumulated->params();
  if (ra.size() != aa.size()) {
    Fail("gradient accumulation: parameter count mismatch");
    return;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ra.size(); ++i) {
    for (std::int64_t j = 0; j < ra[i].count; ++j) {
      worst = std::max(
          worst, std::fabs(static_cast<double>(nanochat::AsF(ra[i].grad[j])) -
                           static_cast<double>(nanochat::AsF(aa[i].grad[j]))));
    }
  }
  if (worst > 1e-4) {
    Fail("gradient accumulation gradient mismatch: worst = " +
         std::to_string(worst));
  }
}

void TestModelFlagParsing() {
  Config config;
  if (!nanochat::cli::ApplyModelFlag("--layers", "3", &config) ||
      config.num_layers != 3) {
    Fail("ApplyModelFlag --layers failed");
  }
  if (!nanochat::cli::ApplyModelFlag("--window-pattern", "SSSL", &config) ||
      config.window_pattern != "SSSL") {
    Fail("ApplyModelFlag --window-pattern failed");
  }
  if (nanochat::cli::ApplyModelFlag("--layers", "not-a-number", &config)) {
    Fail("ApplyModelFlag accepted a bad integer");
  }

  // `--value-embedding` is the model field that had no flag, so no stage
  // command line could reproduce a base run with value embeddings off. A
  // boolean field takes exactly 0 or 1; a start value opposite to the one
  // under test proves the write and not only the return value.
  Config embedding;
  if (!nanochat::cli::ApplyModelFlag("--value-embedding", "0", &embedding) ||
      embedding.value_embedding) {
    Fail("ApplyModelFlag --value-embedding 0 failed");
  }
  if (!nanochat::cli::ApplyModelFlag("--value-embedding", "1", &embedding) ||
      !embedding.value_embedding) {
    Fail("ApplyModelFlag --value-embedding 1 failed");
  }
  if (nanochat::cli::ApplyModelFlag("--value-embedding", "true", &embedding) ||
      nanochat::cli::ApplyModelFlag("--value-embedding", "2", &embedding) ||
      nanochat::cli::ApplyModelFlag("--value-embedding", "", &embedding)) {
    Fail("ApplyModelFlag --value-embedding accepted a value other than 0 or 1");
  }

  // Every name `IsModelFlag` knows must also be a name `ApplyModelFlag` accepts
  // with a value it can parse: a flag one function knows and the other does not
  // would let a stage command line lose a model field silently. The table is
  // the test's, so the two functions can no longer disagree (section 3, B2).
  struct ModelFlagCase {
    const char* flag;
    const char* value;
  };
  const ModelFlagCase cases[] = {
      {"--layers", "2"},        {"--heads", "8"},
      {"--kv-heads", "2"},      {"--hidden", "32"},
      {"--seq", "8"},           {"--vocab", "64"},
      {"--padded-vocab", "64"}, {"--window-pattern", "SL"},
      {"--rope-base", "10000"}, {"--value-embedding", "0"},
  };
  for (const ModelFlagCase& item : cases) {
    Config parsed;
    if (!nanochat::cli::IsModelFlag(item.flag)) {
      Fail(std::string("IsModelFlag does not know ") + item.flag);
      continue;
    }
    if (!nanochat::cli::ApplyModelFlag(item.flag, item.value, &parsed)) {
      Fail(std::string("IsModelFlag knows ") + item.flag +
           " but ApplyModelFlag rejects it");
    }
  }
  Config untouched;
  if (nanochat::cli::IsModelFlag("--temperature") ||
      nanochat::cli::ApplyModelFlag("--temperature", "1", &untouched)) {
    Fail("the model flag table claims a flag that is not a model field");
  }

  const std::vector<std::string> parts = nanochat::cli::SplitCsv("a,b,,c");
  if (parts != std::vector<std::string>({"a", "b", "c"})) {
    Fail("SplitCsv mismatch");
  }
}

// `--hw-check` takes three words and rejects anything else. The mode starts at
// a value no enumerator holds, so each row proves the write and not only the
// return value.
void TestHwCheckParsing() {
  struct Case {
    const char* text;
    HwCheck want;
  };
  const Case cases[] = {
      {"auto", HwCheck::kAuto},
      {"on", HwCheck::kOn},
      {"off", HwCheck::kOff},
  };
  for (const Case& item : cases) {
    HwCheck mode = static_cast<HwCheck>(-1);
    if (!nanochat::ParseHwCheck(item.text, &mode) || mode != item.want) {
      Fail(std::string("ParseHwCheck rejected ") + item.text);
    }
  }
  HwCheck mode = HwCheck::kOn;
  if (nanochat::ParseHwCheck("sometimes", &mode) || mode != HwCheck::kOn) {
    Fail("ParseHwCheck accepted an unknown word, or changed the mode");
  }
}

// The Track 3 preset: dense attention, no value embeddings, and the AdamW/Muon
// rates and schedule.
void TestTrackThreeBaseline() {
  const TrainConfig config = nanochat::TrackThreeBaseline();
  if (config.model.num_layers != 12 || config.model.num_heads != 6 ||
      config.model.num_kv_heads != 6 || config.model.hidden_dim != 768 ||
      config.model.seq_len != 1024 || config.model.vocab_size != 32768 ||
      config.model.padded_vocab_size != 32768 ||
      config.model.window_pattern != "L" || config.model.value_embedding) {
    Fail("TrackThreeBaseline: model fields");
  }
  if (config.model.window_left(0) != -1 || config.model.window_left(5) != -1) {
    Fail("TrackThreeBaseline: the attention is not dense");
  }
  if (config.model.has_value_embedding(0) ||
      config.model.has_value_embedding(config.model.num_layers - 1)) {
    Fail("TrackThreeBaseline: value embeddings are enabled");
  }
  ExpectNear(config.optimizer.embedding_lr, 0.7, 1e-6,
             "TrackThree embedding_lr");
  ExpectNear(config.optimizer.unembedding_lr, 0.004, 1e-6,
             "TrackThree unembedding_lr");
  ExpectNear(config.optimizer.scalar_lr, 0.015, 1e-6, "TrackThree scalar_lr");
  ExpectNear(config.optimizer.matrix_lr, 0.025, 1e-6, "TrackThree matrix_lr");
  ExpectNear(config.optimizer.adam_eps, 1e-10, 1e-13, "TrackThree adam_eps");
  ExpectNear(config.scheduler.warmdown_ratio, 0.7, 1e-6,
             "TrackThree warmdown_ratio");
  ExpectNear(config.scheduler.final_lr_frac, 0.0, 1e-9,
             "TrackThree final_lr_frac");
  ExpectNear(config.scheduler.weight_decay_base, 0.05, 1e-6,
             "TrackThree weight_decay_base");
}

}  // namespace

// A legacy `NCMDL001` file still loads through `Checkpointer::LoadModel`. The
// project writes only the checkpoint container now, so this is the read-only
// path.
void TestLegacyCheckpoint() {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> writer_created = Model::Create(config);
  if (!writer_created.ok()) {
    Fail("cannot create the model: " +
         std::string(writer_created.status().message()));
  }
  std::unique_ptr<Model> writer =
      writer_created.ok() ? std::move(*writer_created) : nullptr;
  writer->InitWeights(kSeed);
  const std::vector<nanochat::ParamView> views = writer->params();
  if (views.empty()) {
    Fail("legacy checkpoint: the model has no parameters");
    return;
  }
  const nanochat::ParamView& first = views[0];
  const std::string name = first.name != nullptr ? first.name : "";
  const std::vector<float> values(static_cast<std::size_t>(first.count), 0.25f);

  const std::string path = TempPath("legacy.ncmdl");
  {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
      Fail("legacy checkpoint: cannot write the file");
      return;
    }
    out.write("NCMDL001", 8);
    const std::uint32_t count = 1;
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    const std::uint16_t name_len = static_cast<std::uint16_t>(name.size());
    out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
    out.write(name.data(), name_len);
    const std::uint64_t elements = static_cast<std::uint64_t>(values.size());
    out.write(reinterpret_cast<const char*>(&elements), sizeof(elements));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
  }

  absl::StatusOr<std::unique_ptr<Model>> reader_created = Model::Create(config);
  if (!reader_created.ok()) {
    Fail("cannot create the model: " +
         std::string(reader_created.status().message()));
  }
  std::unique_ptr<Model> reader =
      reader_created.ok() ? std::move(*reader_created) : nullptr;
  reader->InitWeights(kSeed + 13);
  if (!Checkpointer::LoadModel(reader.get(), path)) {
    Fail("legacy checkpoint: LoadModel failed");
    return;
  }
  const std::vector<nanochat::ParamView> loaded = reader->params();
  for (const nanochat::ParamView& view : loaded) {
    if (view.name == nullptr || name != view.name) continue;
    double worst = 0.0;
    for (std::int64_t j = 0; j < view.count; ++j) {
      worst = std::max(
          worst,
          std::fabs(static_cast<double>(nanochat::AsF(view.value[j])) -
                    static_cast<double>(values[static_cast<std::size_t>(j)])));
    }
    if (worst > 0.01) Fail("legacy checkpoint: a value did not load");
    break;
  }

  // A file that is neither a container nor a legacy file does not load.
  const std::string bad = TempPath("legacy_bad.ncmdl");
  {
    std::ofstream out(bad, std::ios::binary);
    out.write("NOTACHKP", 8);
  }
  absl::StatusOr<std::unique_ptr<Model>> other_created = Model::Create(config);
  if (!other_created.ok()) {
    Fail("cannot create the model: " +
         std::string(other_created.status().message()));
  }
  std::unique_ptr<Model> other =
      other_created.ok() ? std::move(*other_created) : nullptr;
  if (Checkpointer::LoadModel(other.get(), bad)) {
    Fail("legacy checkpoint: a bad file loaded");
  }
}

int main() {
  TestMfu();
  TestBigShapeRoofline();
  TestMuonFlops();
  TestLogger();
  TestModelFlagParsing();
  TestHwCheckParsing();
  TestTrackThreeBaseline();
  TestTrainLoopMatchesHandRun();
  TestGradientAccumulation();
  TestLegacyCheckpoint();
  if (g_failures != 0) {
    std::fprintf(stderr, "harness_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("harness_test: ok\n");
  return 0;
}
