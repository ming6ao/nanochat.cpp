// Model oracle test: proves the train graph in `src/model.cc` against the
// committed CPU fixture `tests/data/models/nanochat-default/debug_state.bin`.
//
//   1. build a Config from the fixture's `config/*` records;
//   2. load every `param/<name>` into the model's parameter views;
//   3. run ForwardLoss on `input/tokens` + `input/targets` and compare the raw
//      logits, the soft-capped logits, and the loss;
//   4. run Backward and compare every `grad/<name>`.
//
// The fixture came from nanochat's `gpt.py` (PyTorch, CPU). The model mirrors
// its math, and an fp32 build is expected to agree to fp32 roundoff (well under
// `1e-5`). A bf16 build compares the bf16 golden of the same phase, with the
// measured bound of that golden (`docs/precision.md`). This is the proof the P0
// model-skeleton node requires; //tests:oracle_test checks the rest of the
// fixture.

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "src/model_impl.h"
#include "tests/oracle_fixture.h"
#include "tests/param_stage.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::Model;
using nanochat::TrainModel;
using nanochat::oracle::Fixture;
using nanochat::oracle::Tensor;

// The fp32 bounds are the reference's single-precision roundoff. A bf16 build
// compares the bf16 golden of this phase, and it rounds every stored
// activation, so it carries the measured bounds of that golden: a forward of
// `1.22e-4` and a backward of `1.71e-3`, each bound at least twice its
// measurement. `models/nanochat-default/tolerances.json` states the same pair.
inline bool Fp32Build() { return nanochat::testutil::kFp32Compute; }
inline double ForwardTolerance() { return Fp32Build() ? 1e-5 : 2.5e-4; }
inline double BackwardTolerance() { return Fp32Build() ? 1e-5 : 3.5e-3; }
constexpr float kSoftcap = 15.0f;

double g_max_forward_error = 0.0;
double g_max_backward_error = 0.0;

std::string Format(const char* fmt, ...) {
  char buffer[1024];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

inline float AsFloat32(ComputeType value) { return static_cast<float>(value); }

std::string Join(const std::vector<std::string>& parts) {
  std::string joined;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i) joined += ", ";
    joined += parts[i];
  }
  return joined;
}

std::string LocateFixture() {
  std::vector<std::string> candidates;
  if (!nanochat::TestArguments().empty()) {
    candidates.emplace_back(nanochat::TestArguments()[0]);
  }
  if (const char* src_dir = std::getenv("TEST_SRCDIR")) {
    if (const char* workspace = std::getenv("TEST_WORKSPACE")) {
      candidates.emplace_back(
          std::string(src_dir) + "/" + workspace +
          "/tests/data/models/nanochat-default/debug_state.bin");
    }
    candidates.emplace_back(
        std::string(src_dir) +
        "/_main/tests/data/models/nanochat-default/debug_state.bin");
    candidates.emplace_back(
        std::string(src_dir) +
        "/nanochat_cpp/tests/data/models/nanochat-default/debug_state.bin");
  }
  candidates.emplace_back("tests/data/models/nanochat-default/debug_state.bin");
  candidates.emplace_back(
      "nanochat.cpp/tests/data/models/nanochat-default/debug_state.bin");
  candidates.emplace_back(
      "../tests/data/models/nanochat-default/debug_state.bin");

  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error("oracle fixture not found; tried: " +
                           Join(candidates));
}

// The golden of this build's precision. A bf16 build reads
// `debug_state_bf16.bin` beside the fp32 file, because a bf16 golden is a
// different artifact with its own bound (`docs/precision.md`).
std::string PrecisionGoldenPath(const std::string& fp32_path) {
  const std::string precision = nanochat::testutil::BuildPrecisionName();
  if (precision == "fp32") return fp32_path;
  const std::string suffix = ".bin";
  if (fp32_path.size() <= suffix.size() ||
      fp32_path.compare(fp32_path.size() - suffix.size(), suffix.size(),
                        suffix) != 0) {
    return fp32_path;
  }
  return fp32_path.substr(0, fp32_path.size() - suffix.size()) + "_" +
         precision + suffix;
}

Config ConfigFromFixture(const Fixture& fixture) {
  Config config;
  config.num_layers =
      static_cast<int>(fixture.Get("config/layers").scalar_int());
  config.num_heads = static_cast<int>(fixture.Get("config/heads").scalar_int());
  config.num_kv_heads =
      static_cast<int>(fixture.Get("config/kv_heads").scalar_int());
  config.hidden_dim = static_cast<int>(fixture.Get("config/embd").scalar_int());
  config.seq_len = static_cast<int>(fixture.Get("config/seq").scalar_int());
  config.vocab_size =
      static_cast<int>(fixture.Get("config/vocab").scalar_int());
  config.padded_vocab_size =
      static_cast<int>(fixture.Get("config/padded_vocab").scalar_int());
  config.rope_base = 100000.0f;

  const Tensor& pattern = fixture.Get("config/window_pattern");
  std::string window(pattern.data, pattern.data + pattern.numel());
  config.window_pattern = window;
  return config;
}

void LoadParameters(const Fixture& fixture, Model* model) {
  std::vector<nanochat::ParamView> views = model->params();
  for (const nanochat::ParamView& view : views) {
    const std::string record = std::string("param/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing parameter record '" + record + "'";
    const Tensor& source = fixture.Get(record);
    ASSERT_EQ(source.numel(), view.count)
        << Format("parameter '%s' count mismatch: model %lld fixture %lld",
                  view.name, static_cast<long long>(view.count),
                  static_cast<long long>(source.numel()));
    ASSERT_EQ(source.dtype, nanochat::oracle::DType::kFp32)
        << "parameter '" + record + "' is not fp32 in the fixture";
    const float* src = source.f32();
    // Stage the fixture values on the host, then upload in one copy so the same
    // helper works whether `view.value` is host (CPU) or device (CUDA).
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] = src[i];
    }
    nanochat::testutil::StageParameter(view, host.data());
  }
  // The write landed in the fp32 master, so rebuild every compute copy.
  model->SyncCompute();
}

template <typename T>
void CopyCompute(const T* src, std::int64_t count, std::vector<float>* out) {
  std::vector<T> host(static_cast<std::size_t>(count));
  if (count > 0) {
    nanochat::kernels::Memcpy(host.data(), src,
                              static_cast<std::size_t>(count) * sizeof(T),
                              nanochat::CopyDir::kDeviceToHost);
  }
  out->resize(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    (*out)[static_cast<std::size_t>(i)] =
        static_cast<float>(host[static_cast<std::size_t>(i)]);
  }
}

// This test is also the composition trace gate: the graph it drives runs every
// composition `src/ops.cc` defines - the norm, the qk prep, the value gate, the
// relu^2 MLP, attention, and the classifier - and the comparison below is
// against the committed fixture at the bounds
// `models/nanochat-default/tolerances.json` records for this file. A
// composition whose trace left those bounds fails here, which is the
// section 7.6 condition for touching either path.
void RunChecks(const Fixture& fixture) {
  const int batch = static_cast<int>(fixture.Get("config/batch").scalar_int());
  const int seq = static_cast<int>(fixture.Get("config/seq").scalar_int());
  const int vocab = static_cast<int>(fixture.Get("config/vocab").scalar_int());
  const int padded =
      static_cast<int>(fixture.Get("config/padded_vocab").scalar_int());
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;

  const Config config = ConfigFromFixture(fixture);
  // The historical `Create(config)` entry point: the caller's `Config` is the
  // authority, so the block list is derived from it and no plan is read or
  // built (a plan is the spec selector's property). The graph still runs the
  // composition tier for every piece.
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  auto* impl = static_cast<TrainModel*>(model.get());

  LoadParameters(fixture, model.get());

  const Tensor& tokens = fixture.Get("input/tokens");
  const Tensor& targets = fixture.Get("input/targets");
  const int* token_data = reinterpret_cast<const int*>(tokens.i32());
  const int* target_data = reinterpret_cast<const int*>(targets.i32());

  const float loss = model->ForwardLoss(token_data, target_data, batch, seq);
  const float want_loss = fixture.Get("forward/loss").scalar_f32();
  EXPECT_FALSE(std::fabs(static_cast<double>(loss) -
                         static_cast<double>(want_loss)) > ForwardTolerance())
      << Format("loss: got %.9g want %.9g (|diff|=%.3g)", loss, want_loss,
                std::fabs(static_cast<double>(loss) -
                          static_cast<double>(want_loss)));
  g_max_forward_error = std::max(
      g_max_forward_error,
      std::fabs(static_cast<double>(loss) - static_cast<double>(want_loss)));

  // Raw logits: model [rows, padded], fixture [batch, seq, vocab]. Stage the
  // whole device buffer once.
  const ComputeType* raw = impl->raw_logits();
  const Tensor& want_raw = fixture.Get("forward/raw_logits");
  std::vector<ComputeType> raw_host(static_cast<std::size_t>(rows) * padded);
  nanochat::kernels::Memcpy(
      raw_host.data(), raw,
      static_cast<std::size_t>(rows) * padded * sizeof(ComputeType),
      nanochat::CopyDir::kDeviceToHost);
  std::vector<float> raw_flat;
  raw_flat.resize(static_cast<std::size_t>(rows) * vocab);
  for (std::int64_t r = 0; r < rows; ++r) {
    for (int v = 0; v < vocab; ++v) {
      raw_flat[static_cast<std::size_t>(r) * vocab + v] =
          AsFloat32(raw_host[static_cast<std::size_t>(r) * padded + v]);
    }
  }
  // Track the raw-logit error too.
  {
    double max_error = 0.0;
    for (std::int64_t i = 0; i < rows * vocab; ++i) {
      max_error = std::max(
          max_error,
          std::fabs(static_cast<double>(raw_flat[static_cast<std::size_t>(i)]) -
                    static_cast<double>(want_raw.f32()[i])));
    }
    g_max_forward_error = std::max(g_max_forward_error, max_error);
    EXPECT_LE(max_error, ForwardTolerance())
        << Format("forward/raw_logits: max |diff| = %.3g", max_error);
  }

  // Post-softcap logits, reconstructed the same way gpt.py produces them.
  const Tensor& want_logits = fixture.Get("forward/logits");
  {
    double max_error = 0.0;
    for (std::int64_t i = 0; i < rows * vocab; ++i) {
      const float got =
          kSoftcap *
          std::tanh(raw_flat[static_cast<std::size_t>(i)] / kSoftcap);
      max_error = std::max(
          max_error, std::fabs(static_cast<double>(got) -
                               static_cast<double>(want_logits.f32()[i])));
    }
    g_max_forward_error = std::max(g_max_forward_error, max_error);
    EXPECT_LE(max_error, ForwardTolerance())
        << Format("forward/logits: max |diff| = %.3g", max_error);
  }

  // Backward and per-parameter gradient comparison.
  model->Backward();
  std::vector<nanochat::ParamView> views = model->params();
  for (const nanochat::ParamView& view : views) {
    const std::string record = std::string("grad/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing gradient record '" + record + "'";
    const Tensor& want = fixture.Get(record);
    ASSERT_EQ(want.numel(), view.count)
        << Format("gradient '%s' count mismatch: model %lld fixture %lld",
                  view.name, static_cast<long long>(view.count),
                  static_cast<long long>(want.numel()));
    std::vector<float> got;
    CopyCompute(view.grad, view.count, &got);
    double max_error = 0.0;
    std::int64_t worst = -1;
    for (std::int64_t i = 0; i < view.count; ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) -
                                    static_cast<double>(want.f32()[i]));
      if (diff > max_error) {
        max_error = diff;
        worst = i;
      }
    }
    g_max_backward_error = std::max(g_max_backward_error, max_error);
    EXPECT_LE(max_error, BackwardTolerance())
        << Format("grad/%s: max |diff| = %.3g at %lld (got %.9g want %.9g)",
                  view.name, max_error, static_cast<long long>(worst),
                  static_cast<double>(got[worst]),
                  static_cast<double>(want.f32()[worst]));
  }
}

}  // namespace

TEST(ModelOracleTest, Harness) {
  std::string path;
  const absl::Status gate1 = nanochat::RunCatching([&] {
    path = PrecisionGoldenPath(LocateFixture());
    // A missing low-precision golden is a named failure and not a skip: the
    // generator writes it from the reference environment.
    std::ifstream in(path, std::ios::binary);
    if (!in.good()) {
      throw std::runtime_error(
          "missing precision golden '" + path +
          "'; generate it with 'tools/dump_fixtures.py oracle --precision " +
          nanochat::testutil::BuildPrecisionName() + "'");
    }
  });
  ASSERT_THAT(gate1, IsOk());

  Fixture fixture;
  const absl::Status gate2 =
      nanochat::RunCatching([&] { fixture = Fixture::Load(path); });
  ASSERT_THAT(gate2, IsOk());

  std::printf("model_oracle_test: loaded %s (%zu records)\n", path.c_str(),
              fixture.size());
  RunChecks(fixture);

  std::printf(
      "model_oracle_test: max forward error %.3g, max backward error %.3g\n",
      g_max_forward_error, g_max_backward_error);
  std::printf("model_oracle_test: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
