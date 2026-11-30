// CPU oracle test.
//
// Reads the committed fixture
// `tests/data/models/nanochat-default/debug_state.bin` (produced offline by
// `tools/dump_fixtures.py oracle` from nanochat's `gpt.py`) and checks
// the reference math that the C++ model must reproduce:
//
//   1. the post-softcap logits are `15 * tanh(raw / 15)`;
//   2. the loss is the batch-mean cross-entropy of those logits;
//   3. `grad/logits` is `(softmax(logits) - onehot(targets)) / count`;
//   4. `grad/raw_logits` chains (3) through the softcap derivative;
//   5. every parameter has a matching, finite gradient;
//   6. the first optimizer step matches the canonical AdamW update for each
//      AdamW group, and the recorded loss curve descends.
//
// It then builds the C++ model from the same fixture and checks the full parity
// sequence (the Wave-boundary gate):
//
//   7. the model's forward raw logits, post-softcap logits, and loss;
//   8. every parameter gradient from the model's backward pass;
//   9. a short optimizer loop reproducing the recorded loss curve and parameter
//  trajectory (`step/<k>/loss`, `step/<k>/param/<name>`).
//
// The committed fixture uses `head_dim` 4, so it never reaches the promoted
// fused windowed forward. A closing section therefore checks the production
// `SSSL` dispatch (`head_dim` 128) and compares the shipped attention forward
// and backward at `head_dim` 128 with a real sliding window against the host
// reference.
//
// The model parity runs on the CPU backend by default and on the CUDA backend
// when the target is built under `--config=cuda` (`//tests:oracle_cuda_test`).
// Every device<->host transfer goes through `kernels::Memcpy`, so the same
// source works on both backends.

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "backends/cuda/kernels/testing/sequence_ref.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "src/model_impl.h"
#include "tests/oracle_fixture.h"
#include "tests/param_stage.h"
#include "tests/test_main.h"

// The promoted fused windowed forward is selected by two backend-internal
// predicates in `backends/cuda/kernels/attention_dispatch.h`: the fp32 tile and
// the bf16 tensor-core tile. That header is not part of the frozen
// `nanochat/kernels.h` seam, so the CUDA build includes it instead of editing
// the seam. The CPU build never references it; `NANOCHAT_BACKEND_CUDA` comes
// from `tests/BUILD.bazel`.
#if defined(NANOCHAT_BACKEND_CUDA)
#include "absl/status/status_matchers.h"
#include "backends/cuda/kernels/attention_dispatch.h"
#include "gtest/gtest.h"
#include "tests/test_main.h"
#endif

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::Model;
using nanochat::Optimizer;
using nanochat::OptimizerConfig;
using nanochat::Scheduler;
using nanochat::SchedulerConfig;
using nanochat::TrainModel;
using nanochat::oracle::Fixture;
using nanochat::oracle::Tensor;

// Tolerances. The fp32 bounds are the reference's single-precision roundoff:
// both the CPU and the fp32 CUDA backend are expected to agree with the
// PyTorch fixture that closely.
//
// A bf16 build cannot use them. It rounds every stored activation, so a
// computed quantity carries one bf16 step of the value's magnitude, which is
// four orders of magnitude wider than the fp32 unit. Every run prints its
// maxima, and each bf16 bound is at least twice the measurement of the
// committed `debug_state_bf16.bin`.
constexpr double kFp32ForwardTolerance = 1e-5;
constexpr double kFp32BackwardTolerance = 1e-5;
// A single optimizer step driven by the fixture's recorded gradients isolates
// the optimizer from backward roundoff and must match to fp32 roundoff.
constexpr double kFp32OptimizerTolerance = 1e-5;
// The full `TrainStep` loop is a strict gate. The fixture records an AdamW
// `eps` of 1e-4 (`config/opt/adam_eps`): several fixture parameters have a true
// gradient of exactly zero at this initialization, so at nanochat's default
// `eps=1e-10` their fp32 backward roundoff is amplified into large spurious
// updates. The larger `eps` freezes those directions and the trajectory
// becomes reproducible to fp32 roundoff.
constexpr double kFp32TrajectoryLossTolerance = 1e-5;
constexpr double kFp32TrajectoryParamTolerance = 1e-4;

// The measured bf16 maxima: a forward of `1.22e-4`, a backward of `1.71e-3`, an
// optimizer step of `7.76e-3`, a first-step loss of `4.68e-4`, and a first-step
// parameter set of `4.55e-2`.
constexpr double kBf16ForwardTolerance = 2.5e-4;
constexpr double kBf16BackwardTolerance = 3.5e-3;
constexpr double kBf16OptimizerTolerance = 1.6e-2;
constexpr double kBf16TrajectoryLossTolerance = 1e-3;
constexpr double kBf16TrajectoryParamTolerance = 1e-1;

// The internal consistency of one fixture, compared with itself: the softcap,
// the cross-entropy, the analytic classifier gradients, and the AdamW update.
// These checks hold in every precision, because the generator computes those
// records in fp32 beside the run. The measured bf16 maxima are `9.85e-10`,
// `3.05e-7`, `3.15e-9`, and `1.74e-7`, so the bounds are the fp32 ones and they
// keep 30 times the worst measurement.
constexpr double kFixtureRoundoff = 1e-6;
constexpr double kFixtureLossRoundoff = 1e-5;

inline bool Fp32Build() { return nanochat::testutil::kFp32Compute; }

inline double ForwardTolerance() {
  return Fp32Build() ? kFp32ForwardTolerance : kBf16ForwardTolerance;
}
inline double BackwardTolerance() {
  return Fp32Build() ? kFp32BackwardTolerance : kBf16BackwardTolerance;
}
inline double OptimizerTolerance() {
  return Fp32Build() ? kFp32OptimizerTolerance : kBf16OptimizerTolerance;
}
inline double TrajectoryLossTolerance() {
  return Fp32Build() ? kFp32TrajectoryLossTolerance
                     : kBf16TrajectoryLossTolerance;
}
inline double TrajectoryParamTolerance() {
  return Fp32Build() ? kFp32TrajectoryParamTolerance
                     : kBf16TrajectoryParamTolerance;
}
constexpr float kSoftcap = 15.0f;

double g_max_forward_error = 0.0;
double g_max_backward_error = 0.0;
double g_max_optimizer_error = 0.0;
double g_max_trajectory_loss_error = 0.0;
double g_max_trajectory_param_error = 0.0;
// The fixture against itself: the softcap reconstruction, the cross-entropy,
// the analytic classifier gradients, and the AdamW update the fixture records.
// These print, because a low-precision golden needs its own bound and a reader
// takes it from this line.
double g_max_softcap_error = 0.0;
double g_max_softcap_grad_error = 0.0;
double g_max_adamw_error = 0.0;
double g_max_fixture_loss_error = 0.0;

// The fused-path checks compare a kernel against a host reference computed in
// double, so in fp32 the deviation is single-precision roundoff. A bf16 build
// rounds the kernel itself, and the band below keeps at least twice the
// measurement of the committed run: the measured deviations are `3.2e-3` on an
// output near `0.62`, `0.106` on a statistic near `57`, and `2e-3`, `1.6e-2`,
// and `7.6e-2` on the three gradients. `oracle_test` prints each one.
inline double FusedPathAtol() { return Fp32Build() ? 1e-4 : 2e-2; }
inline double FusedPathRtol() { return Fp32Build() ? 1e-3 : 1e-1; }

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

std::string Join(const std::vector<std::string>& parts) {
  std::string joined;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i) joined += ", ";
    joined += parts[i];
  }
  return joined;
}

// Resolve the fixture path. Bazel passes `$(rootpath...)` as argv[1]; when the
// binary is run directly (for example by `tools/nanochat verify`) fall back to
// the runfiles tree and then to the source-relative path.
std::string LocateFixture() {
  std::vector<std::string> candidates;
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  if (!arguments.empty()) candidates.emplace_back(arguments[0]);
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

// The golden of this build's precision. A low-precision build reads
// `debug_state_<precision>.bin` beside the fp32 file, because a bf16 golden is
// a different artifact with its own bound (`docs/precision.md`).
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

double CrossEntropy(const float* logits, const std::int32_t* targets, int batch,
                    int seq, int vocab) {
  const int count = batch * seq;
  double total = 0.0;
  for (int i = 0; i < count; ++i) {
    const float* row = logits + static_cast<std::size_t>(i) * vocab;
    double max_logit = row[0];
    for (int v = 1; v < vocab; ++v) {
      max_logit = std::max(max_logit, static_cast<double>(row[v]));
    }
    double sum = 0.0;
    for (int v = 0; v < vocab; ++v) {
      sum += std::exp(static_cast<double>(row[v]) - max_logit);
    }
    const int target = targets[i];
    total += -(static_cast<double>(row[target]) - max_logit - std::log(sum));
  }
  return total / count;
}

// Check that one AdamW group's first step matches the canonical update used by
// nanochat's `setup_optimizer` / `adamw_step_fused`.
void CheckAdamWStep1(const Fixture& fixture, const std::string& name, double lr,
                     double beta1, double beta2, double eps,
                     double weight_decay) {
  const Tensor& p0 = fixture.Get("param/" + name);
  const Tensor& grad = fixture.Get("grad/" + name);
  const Tensor& p1 = fixture.Get("step/1/param/" + name);
  const std::int64_t count = p0.numel();
  ASSERT_FALSE(grad.numel() != count || p1.numel() != count)
      << name + ": parameter/gradient/update shape mismatch";
  const float* p0_data = p0.f32();
  const float* grad_data = grad.f32();
  const float* p1_data = p1.f32();
  double max_diff = 0.0;
  for (std::int64_t i = 0; i < count; ++i) {
    const double p = p0_data[i];
    const double g = grad_data[i];
    const double decayed = p * (1.0 - lr * weight_decay);
    const double exp_avg = (1.0 - beta1) * g;
    const double exp_avg_sq = (1.0 - beta2) * g * g;
    const double denom = std::sqrt(exp_avg_sq / (1.0 - beta2)) + eps;
    const double step_size = lr / (1.0 - beta1);
    const double updated = decayed - step_size * (exp_avg / denom);
    max_diff = std::max(max_diff,
                        std::fabs(updated - static_cast<double>(p1_data[i])));
  }
  g_max_adamw_error = std::max(g_max_adamw_error, max_diff);
  EXPECT_TRUE(max_diff < kFixtureRoundoff)
      << Format("AdamW step-1 mismatch for %s: max |diff| = %.3g", name.c_str(),
                max_diff);
}

// ---------------------------------------------------------------------------
// Model parity helpers
// ---------------------------------------------------------------------------
//
// The same source links the reference CPU backend by default and the CUDA
// backend under `--config=cuda`, so every device<->host transfer goes through
// `kernels::Memcpy` and every read of a parameter/logit goes through a host
// staging buffer.

inline float AsFloat32(ComputeType value) { return static_cast<float>(value); }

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

// Answers an `AssertionResult`, so the caller states the expectation. The first
// four rejected records reach the message.
::testing::AssertionResult LoadParameters(const Fixture& fixture,
                                          Model* model) {
  std::vector<std::string> issues;
  std::vector<nanochat::ParamView> views = model->params();
  for (const nanochat::ParamView& view : views) {
    const std::string record = std::string("param/") + view.name;
    if (!fixture.Has(record)) {
      issues.push_back("fixture is missing parameter record '" + record + "'");
      continue;
    }
    const Tensor& source = fixture.Get(record);
    if (source.numel() != view.count) {
      issues.push_back(
          Format("parameter '%s' count mismatch: model %lld fixture %lld",
                 view.name, static_cast<long long>(view.count),
                 static_cast<long long>(source.numel())));
      continue;
    }
    if (source.dtype != nanochat::oracle::DType::kFp32) {
      issues.push_back("parameter '" + record + "' is not fp32 in the fixture");
      continue;
    }
    const float* src = source.f32();
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] = src[i];
    }
    nanochat::testutil::StageParameter(view, host.data());
  }
  // The write landed in the fp32 master, so rebuild every compute copy.
  model->SyncCompute();
  if (issues.empty()) return ::testing::AssertionSuccess();
  ::testing::AssertionResult failure = ::testing::AssertionFailure();
  for (std::size_t i = 0; i < issues.size() && i < 4; ++i) {
    failure << (i == 0 ? "" : "; ") << issues[i];
  }
  if (issues.size() > 4) failure << "; and " << issues.size() - 4 << " more";
  return failure;
}

// Compares one device buffer against a fixture record and folds the maximum
// absolute difference into `*max_error`.
template <typename T>
void CompareToFixture(const T* got_dev, std::int64_t count, const Tensor& want,
                      const std::string& what, double tolerance,
                      double* max_error) {
  ASSERT_EQ(want.dtype, nanochat::oracle::DType::kFp32)
      << what + ": fixture record is not fp32";
  ASSERT_EQ(want.numel(), count) << Format(
      "%s: count mismatch (model %lld, fixture %lld)", what.c_str(),
      static_cast<long long>(count), static_cast<long long>(want.numel()));
  std::vector<float> got;
  CopyCompute(got_dev, count, &got);
  double max_diff = 0.0;
  std::int64_t worst = -1;
  for (std::int64_t i = 0; i < count; ++i) {
    const double diff =
        std::fabs(static_cast<double>(got[static_cast<std::size_t>(i)]) -
                  static_cast<double>(want.f32()[i]));
    if (diff > max_diff) {
      max_diff = diff;
      worst = i;
    }
  }
  *max_error = std::max(*max_error, max_diff);
  if (max_diff > tolerance) {
    const double got_worst =
        worst >= 0 ? static_cast<double>(got[static_cast<std::size_t>(worst)])
                   : 0.0;
    const double want_worst =
        worst >= 0 ? static_cast<double>(want.f32()[worst]) : 0.0;
    EXPECT_LE(max_diff, tolerance) << Format(
        "%s: max |diff| = %.3g at %lld (got %.9g want %.9g)", what.c_str(),
        max_diff, static_cast<long long>(worst), got_worst, want_worst);
  }
}

void RunChecks(const Fixture& fixture) {
  // --- configuration -------------------------------------------------------
  const std::int64_t layers = fixture.Get("config/layers").scalar_int();
  const std::int64_t heads = fixture.Get("config/heads").scalar_int();
  const std::int64_t kv_heads = fixture.Get("config/kv_heads").scalar_int();
  const std::int64_t embd = fixture.Get("config/embd").scalar_int();
  const std::int64_t vocab = fixture.Get("config/vocab").scalar_int();
  const std::int64_t padded_vocab =
      fixture.Get("config/padded_vocab").scalar_int();
  const std::int64_t seq = fixture.Get("config/seq").scalar_int();
  const std::int64_t batch = fixture.Get("config/batch").scalar_int();
  const std::int64_t steps = fixture.Get("config/steps").scalar_int();

  EXPECT_TRUE(layers == 2 && heads == 8 && kv_heads == 2 && embd == 32)
      << "unexpected model config in fixture";
  EXPECT_TRUE(vocab == 64 && padded_vocab == 64 && seq == 8 && batch == 2)
      << "unexpected token config in fixture";
  EXPECT_TRUE(steps >= 1) << "fixture must record at least one optimizer step";

  const Tensor& raw = fixture.Get("forward/raw_logits");
  const Tensor& logits = fixture.Get("forward/logits");
  const Tensor& loss = fixture.Get("forward/loss");
  const Tensor& grad_logits = fixture.Get("grad/logits");
  const Tensor& grad_raw = fixture.Get("grad/raw_logits");
  const Tensor& targets = fixture.Get("input/targets");

  EXPECT_TRUE(raw.shape.size() == 3 && raw.shape[0] == batch &&
              raw.shape[1] == seq && raw.shape[2] == vocab)
      << "forward/raw_logits has an unexpected shape";
  EXPECT_TRUE(logits.shape == raw.shape) << "forward/logits shape mismatch";
  EXPECT_TRUE(grad_logits.shape == raw.shape) << "grad/logits shape mismatch";
  EXPECT_TRUE(grad_raw.shape == raw.shape) << "grad/raw_logits shape mismatch";

  const std::int64_t element_count = raw.numel();
  const float* raw_data = raw.f32();
  const float* logits_data = logits.f32();
  const float* grad_logits_data = grad_logits.f32();
  const float* grad_raw_data = grad_raw.f32();
  const std::int32_t* target_data = targets.i32();

  // --- 1. softcap ----------------------------------------------------------
  double softcap_error = 0.0;
  for (std::int64_t i = 0; i < element_count; ++i) {
    const double expected =
        15.0 * std::tanh(static_cast<double>(raw_data[i]) / 15.0);
    softcap_error =
        std::max(softcap_error,
                 std::fabs(expected - static_cast<double>(logits_data[i])));
  }
  g_max_softcap_error = softcap_error;
  EXPECT_TRUE(softcap_error < kFixtureRoundoff)
      << Format("softcap mismatch: max |diff| = %.3g", softcap_error);

  // --- 2. cross-entropy loss ----------------------------------------------
  const double recomputed_loss =
      CrossEntropy(logits_data, target_data, static_cast<int>(batch),
                   static_cast<int>(seq), static_cast<int>(vocab));
  g_max_fixture_loss_error =
      std::fabs(recomputed_loss - static_cast<double>(loss.scalar_f32()));
  ExpectNear(recomputed_loss, loss.scalar_f32(), kFixtureLossRoundoff,
             "cross-entropy loss");

  // --- 3. d(loss)/d(logits) ------------------------------------------------
  double grad_logits_error = 0.0;
  double grad_raw_error = 0.0;
  const double count = static_cast<double>(batch * seq);
  for (std::int64_t i = 0; i < batch * seq; ++i) {
    const float* row = logits_data + i * vocab;
    const std::int32_t target = target_data[i];
    double max_logit = row[0];
    for (std::int64_t v = 1; v < vocab; ++v) {
      max_logit = std::max(max_logit, static_cast<double>(row[v]));
    }
    double sum = 0.0;
    for (std::int64_t v = 0; v < vocab; ++v) {
      sum += std::exp(static_cast<double>(row[v]) - max_logit);
    }
    for (std::int64_t v = 0; v < vocab; ++v) {
      const double probability =
          std::exp(static_cast<double>(row[v]) - max_logit) / sum;
      const double expected_logits =
          (probability - (v == target ? 1.0 : 0.0)) / count;
      grad_logits_error = std::max(
          grad_logits_error,
          std::fabs(expected_logits -
                    static_cast<double>(grad_logits_data[i * vocab + v])));
      const double softcap_derivative =
          1.0 -
          std::pow(static_cast<double>(logits_data[i * vocab + v]) / 15.0, 2.0);
      const double expected_raw = expected_logits * softcap_derivative;
      grad_raw_error = std::max(
          grad_raw_error,
          std::fabs(expected_raw -
                    static_cast<double>(grad_raw_data[i * vocab + v])));
    }
  }
  g_max_softcap_grad_error = std::max(grad_logits_error, grad_raw_error);
  EXPECT_TRUE(grad_logits_error < kFixtureRoundoff)
      << Format("grad/logits mismatch: max |diff| = %.3g", grad_logits_error);
  EXPECT_TRUE(grad_raw_error < kFixtureRoundoff)
      << Format("grad/raw_logits mismatch: max |diff| = %.3g", grad_raw_error);

  // --- 4. parameters and gradients ----------------------------------------
  std::vector<std::string> parameter_names;
  for (const std::string& name : fixture.names()) {
    if (name.rfind("param/", 0) == 0) {
      parameter_names.push_back(name.substr(std::string("param/").size()));
    }
  }
  EXPECT_TRUE(!parameter_names.empty()) << "fixture has no parameter records";

  double grad_magnitude = 0.0;
  for (const std::string& name : parameter_names) {
    const Tensor& parameter = fixture.Get("param/" + name);
    const std::string grad_name = "grad/" + name;
    ASSERT_TRUE(fixture.Has(grad_name))
        << "missing gradient for parameter " + name;
    const Tensor& gradient = fixture.Get(grad_name);
    ASSERT_EQ(gradient.shape, parameter.shape)
        << "gradient shape mismatch for parameter " + name;
    for (std::int64_t i = 0; i < parameter.numel(); ++i) {
      ASSERT_TRUE(std::isfinite(parameter.f32()[i]))
          << "non-finite parameter value in " + name;
    }
    for (std::int64_t i = 0; i < gradient.numel(); ++i) {
      const float value = gradient.f32()[i];
      ASSERT_TRUE(std::isfinite(value))
          << "non-finite gradient value in " + name;
      grad_magnitude += std::fabs(static_cast<double>(value));
    }
  }
  EXPECT_TRUE(grad_magnitude > 0.0) << "all recorded gradients are zero";

  // --- 5. optimizer trajectory --------------------------------------------
  std::vector<double> losses(static_cast<std::size_t>(steps) + 1);
  for (std::int64_t step = 0; step <= steps; ++step) {
    const std::string name = "step/" + std::to_string(step) + "/loss";
    ASSERT_TRUE(fixture.Has(name)) << "missing loss record " + name;
    losses[static_cast<std::size_t>(step)] = fixture.Get(name).scalar_f32();
    EXPECT_TRUE(std::isfinite(losses[static_cast<std::size_t>(step)]))
        << "non-finite loss in " + name;
  }
  EXPECT_TRUE(losses.back() < losses.front())
      << "optimizer steps did not reduce the loss";

  // Every parameter must have a recorded trajectory, and at least one must
  // actually change (a silent no-op optimizer would still pass the loss check
  // only by accident).
  double parameter_change = 0.0;
  for (const std::string& name : parameter_names) {
    const std::string initial_name = "step/0/param/" + name;
    const std::string final_name =
        "step/" + std::to_string(steps) + "/param/" + name;
    ASSERT_TRUE(fixture.Has(initial_name) && fixture.Has(final_name))
        << "missing optimizer trajectory for parameter " + name;
    const Tensor& initial = fixture.Get(initial_name);
    const Tensor& updated = fixture.Get(final_name);
    ASSERT_EQ(initial.shape, updated.shape)
        << "optimizer trajectory shape mismatch for parameter " + name;
    for (std::int64_t i = 0; i < initial.numel(); ++i) {
      parameter_change += std::fabs(static_cast<double>(updated.f32()[i]) -
                                    static_cast<double>(initial.f32()[i]));
    }
  }
  EXPECT_TRUE(parameter_change > 0.0)
      << "optimizer steps did not change any parameter";

  // --- 6. first step matches canonical AdamW ------------------------------
  const double scale = std::sqrt(768.0 / static_cast<double>(embd));
  const double unembedding_lr =
      fixture.Get("config/opt/unembedding_lr").scalar_f32();
  const double embedding_lr =
      fixture.Get("config/opt/embedding_lr").scalar_f32();
  const double scalar_lr = fixture.Get("config/opt/scalar_lr").scalar_f32();
  const double eps = fixture.Has("config/opt/adam_eps")
                         ? fixture.Get("config/opt/adam_eps").scalar_f32()
                         : 1e-10;
  // lm_head: AdamW, betas (0.8, 0.96), weight_decay 0.01.
  CheckAdamWStep1(fixture, "lm_head.weight", unembedding_lr * scale, 0.8, 0.96,
                  eps, 0.01);
  // token embedding: betas (0.8, 0.995), weight_decay 0.001.
  CheckAdamWStep1(fixture, "transformer.wte.weight", embedding_lr * scale, 0.8,
                  0.995, eps, 0.001);
  // value embeddings: half the embedding learning rate, weight_decay 0.01.
  CheckAdamWStep1(fixture, "value_embeds.1.weight", embedding_lr * scale * 0.5,
                  0.8, 0.995, eps, 0.01);
  // resid lambdas: 0.01x scalar learning rate, betas (0.8, 0.95), weight_decay
  // 0.05.
  CheckAdamWStep1(fixture, "resid_lambdas", scalar_lr * 0.01, 0.8, 0.95, eps,
                  0.05);
  // x0 lambdas: scalar learning rate, betas (0.96, 0.95), no weight decay.
  CheckAdamWStep1(fixture, "x0_lambdas", scalar_lr, 0.96, 0.95, eps, 0.0);
  // smear/backout scalars: fixed learning rate 0.2, betas (0.8, 0.95), no
  // decay.
  CheckAdamWStep1(fixture, "smear_gate.weight", 0.2, 0.8, 0.95, eps, 0.0);
  CheckAdamWStep1(fixture, "backout_lambda", 0.2, 0.8, 0.95, eps, 0.0);
}

// The model-parity gate: builds the C++ model from the fixture config, loads
// every parameter, and checks the forward, the backward, and a short optimizer
// trajectory against the recorded reference.
//
// The optimizer is validated two ways:
//
//   * a tight single step driven by the fixture's own recorded gradients
//  (`grad/<name>`), which isolates the optimizer from backward roundoff and
//     must reproduce `step/1/param`; and
//   * the full `TrainStep` loop, compared against `step/<k>/loss` and
//     `step/<k>/param/<name>`.
//
// The full loop is reproducible because the fixture raises AdamW's `eps` to
// `config/opt/adam_eps` (1e-4). The true gradients of `x0_lambdas`,
// `resid_lambdas`, and `backout_lambda` are exactly zero at this
// initialization (the zero-initialized output projections plus RMSNorm scale
// invariance), so their fp32 backward is pure roundoff at the ~1e-10 scale.
// nanochat's default `eps=1e-10` turns that roundoff into a large spurious
// update; 1e-4 freezes those directions while leaving the smallest real
// gradient (`mlp.c_proj`, ~1.7e-4) essentially intact. The tight single-step
// check above still isolates the optimizer from the backward.
void RunModelParity(const Fixture& fixture) {
  const int batch = static_cast<int>(fixture.Get("config/batch").scalar_int());
  const int seq = static_cast<int>(fixture.Get("config/seq").scalar_int());
  const int vocab = static_cast<int>(fixture.Get("config/vocab").scalar_int());
  const int padded =
      static_cast<int>(fixture.Get("config/padded_vocab").scalar_int());
  const int steps = static_cast<int>(fixture.Get("config/steps").scalar_int());
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;

  const Config config = ConfigFromFixture(fixture);
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  auto* impl = static_cast<TrainModel*>(model.get());
  EXPECT_TRUE(LoadParameters(fixture, model.get()));

  const Tensor& tokens = fixture.Get("input/tokens");
  const Tensor& targets = fixture.Get("input/targets");
  const int* token_data = reinterpret_cast<const int*>(tokens.i32());
  const int* target_data = reinterpret_cast<const int*>(targets.i32());

  // --- 1. forward: loss, raw logits, post-softcap logits --------------------
  const float loss = model->ForwardLoss(token_data, target_data, batch, seq);
  {
    const Tensor& want = fixture.Get("forward/loss");
    const double diff = std::fabs(static_cast<double>(loss) -
                                  static_cast<double>(want.scalar_f32()));
    g_max_forward_error = std::max(g_max_forward_error, diff);
    EXPECT_LE(diff, ForwardTolerance())
        << Format("forward/loss: got %.9g want %.9g (|diff|=%.3g)", loss,
                  want.scalar_f32(), diff);
  }

  std::vector<ComputeType> raw_host(static_cast<std::size_t>(rows) * padded);
  nanochat::kernels::Memcpy(
      raw_host.data(), impl->raw_logits(),
      static_cast<std::size_t>(rows) * padded * sizeof(ComputeType),
      nanochat::CopyDir::kDeviceToHost);

  {
    const Tensor& want = fixture.Get("forward/raw_logits");
    double max_diff = 0.0;
    for (std::int64_t r = 0; r < rows; ++r) {
      for (int v = 0; v < vocab; ++v) {
        const double got = static_cast<double>(
            AsFloat32(raw_host[static_cast<std::size_t>(r) * padded + v]));
        const double expected = static_cast<double>(
            want.f32()[static_cast<std::size_t>(r) * vocab + v]);
        max_diff = std::max(max_diff, std::fabs(got - expected));
      }
    }
    g_max_forward_error = std::max(g_max_forward_error, max_diff);
    EXPECT_LE(max_diff, ForwardTolerance())
        << Format("forward/raw_logits: max |diff| = %.3g", max_diff);
  }

  {
    const Tensor& want = fixture.Get("forward/logits");
    double max_diff = 0.0;
    for (std::int64_t r = 0; r < rows; ++r) {
      for (int v = 0; v < vocab; ++v) {
        const float raw =
            AsFloat32(raw_host[static_cast<std::size_t>(r) * padded + v]);
        const double got =
            static_cast<double>(kSoftcap * std::tanh(raw / kSoftcap));
        const double expected = static_cast<double>(
            want.f32()[static_cast<std::size_t>(r) * vocab + v]);
        max_diff = std::max(max_diff, std::fabs(got - expected));
      }
    }
    g_max_forward_error = std::max(g_max_forward_error, max_diff);
    EXPECT_LE(max_diff, ForwardTolerance())
        << Format("forward/logits: max |diff| = %.3g", max_diff);
  }

  // --- 2. backward: every parameter gradient --------------------------------
  model->Backward();
  for (const nanochat::ParamView& view : model->params()) {
    const std::string record = std::string("grad/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing gradient record '" + record + "'";
    CompareToFixture(view.grad, view.count, fixture.Get(record), record,
                     BackwardTolerance(), &g_max_backward_error);
  }

  // --- 3. optimizer trajectory ---------------------------------------------
  OptimizerConfig opt;
  opt.unembedding_lr = fixture.Get("config/opt/unembedding_lr").scalar_f32();
  opt.embedding_lr = fixture.Get("config/opt/embedding_lr").scalar_f32();
  opt.matrix_lr = fixture.Get("config/opt/matrix_lr").scalar_f32();
  opt.scalar_lr = fixture.Get("config/opt/scalar_lr").scalar_f32();
  opt.weight_decay = fixture.Get("config/opt/weight_decay").scalar_f32();
  opt.clip = fixture.Get("config/opt/clip").scalar_f32();
  if (fixture.Has("config/opt/adam_eps")) {
    opt.adam_eps = fixture.Get("config/opt/adam_eps").scalar_f32();
  }
  // `muon_ns_steps` and `muon_beta2` keep the setup_optimizer defaults (5,
  // 0.9).

  // The fixture's trajectory calls `optimizer.step()` directly with the
  // setup_optimizer defaults, so its schedules are constant: learning-rate
  // multiplier 1, Muon momentum 0.95, and zero weight decay. `num_iterations =
  // 0` collapses the schedules to those constants (see src/optim.cc); the
  // momentum limits are all 0.95 so the schedule is pinned regardless of step.
  SchedulerConfig sched;
  sched.num_iterations = 0;
  sched.warmup_steps = 0;
  sched.warmdown_ratio = 0.0f;
  sched.final_lr_frac = 0.0f;
  sched.weight_decay_base = 0.0f;
  sched.muon_momentum_warmup_steps = 0.0f;
  sched.muon_momentum_start = 0.95f;
  sched.muon_momentum_peak = 0.95f;
  sched.muon_momentum_final = 0.95f;
  const Scheduler scheduler(sched);

  auto make_model = [&]() -> absl::StatusOr<std::unique_ptr<Model>> {
    absl::StatusOr<std::unique_ptr<Model>> fresh_created =
        Model::Create(config);
    if (!fresh_created.ok()) return fresh_created.status();
    std::unique_ptr<Model> fresh = std::move(*fresh_created);
    if (!LoadParameters(fixture, fresh.get())) {
      return absl::InternalError("the fixture does not describe the model");
    }
    return fresh;
  };

  // 3a. Tight single-step parity, driven by the fixture's own gradients: load
  // `grad/<name>` into the model's gradient buffers, apply one 1-based
  // optimizer step, and compare every parameter to `step/1/param`. Because the
  // inputs are the recorded reference gradients, this isolates the optimizer
  // grouping, schedules, AdamW, and Muon from the backward's fp32 roundoff.
  {
    for (const nanochat::ParamView& view : model->params()) {
      const std::string record = std::string("grad/") + view.name;
      if (!fixture.Has(record)) continue;
      const Tensor& source = fixture.Get(record);
      const std::int64_t count =
          std::min<std::int64_t>(view.count, source.numel());
      std::vector<float> host(static_cast<std::size_t>(count));
      for (std::int64_t i = 0; i < count; ++i) {
        host[static_cast<std::size_t>(i)] = source.f32()[i];
      }
      nanochat::kernels::Memcpy(view.grad, host.data(),
                                static_cast<std::size_t>(count) * sizeof(float),
                                nanochat::CopyDir::kHostToDevice);
    }
    std::unique_ptr<Optimizer> step1 =
        nanochat::CreateOptimizer(model.get(), opt, scheduler);
    step1->Step(1);
    for (const nanochat::ParamView& view : model->params()) {
      const std::string record = std::string("step/1/param/") + view.name;
      ASSERT_TRUE(fixture.Has(record))
          << "fixture is missing trajectory record '" + record + "'";
      CompareToFixture(view.value, view.count, fixture.Get(record),
                       "optimizer step/1 " + std::string(view.name),
                       OptimizerTolerance(), &g_max_optimizer_error);
    }
  }

  // 3b. The full `TrainStep` loop on a fresh model. `TrainStep` zeroes the
  // gradient, runs forward/backward, then applies the 1-based optimizer step,
  // matching the fixture's `optimizer.step()` order.
  {
    absl::StatusOr<std::unique_ptr<Model>> made = make_model();
    ASSERT_THAT(made, IsOk());
    model = std::move(*made);
  }
  std::unique_ptr<Optimizer> optimizer =
      nanochat::CreateOptimizer(model.get(), opt, scheduler);

  // step/0 is the initial parameter set (recorded before any optimizer step).
  for (const nanochat::ParamView& view : model->params()) {
    const std::string record = std::string("step/0/param/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing trajectory record '" + record + "'";
    CompareToFixture(view.value, view.count, fixture.Get(record), record,
                     OptimizerTolerance(), &g_max_trajectory_param_error);
  }

  for (int k = 1; k <= nanochat::testutil::ComparedSteps(steps); ++k) {
    model->TrainStep(token_data, target_data, batch, seq, optimizer.get());
    // The fixture records the loss *after* the step, so recompute it on the
    // updated parameters to compare `step/<k>/loss` directly.
    const float step_loss =
        model->ForwardLoss(token_data, target_data, batch, seq);
    const std::string loss_record = "step/" + std::to_string(k) + "/loss";
    const double loss_diff =
        std::fabs(static_cast<double>(step_loss) -
                  static_cast<double>(fixture.Get(loss_record).scalar_f32()));
    g_max_trajectory_loss_error =
        std::max(g_max_trajectory_loss_error, loss_diff);
    EXPECT_LE(loss_diff, TrajectoryLossTolerance())
        << Format("%s: got %.9g want %.9g (|diff|=%.3g)", loss_record.c_str(),
                  step_loss, fixture.Get(loss_record).scalar_f32(), loss_diff);
    for (const nanochat::ParamView& view : model->params()) {
      const std::string record =
          "step/" + std::to_string(k) + "/param/" + view.name;
      ASSERT_TRUE(fixture.Has(record))
          << "fixture is missing trajectory record '" + record + "'";
      CompareToFixture(view.value, view.count, fixture.Get(record), record,
                       TrajectoryParamTolerance(),
                       &g_max_trajectory_param_error);
    }
  }
  if (!nanochat::testutil::ComparesTrajectory()) {
    std::printf(
        "oracle_test: %s\n",
        ("steps after " +
         std::to_string(nanochat::testutil::ComparedSteps(steps)) +
         " are not compared in a low-precision build (they are the end of an "
         "fp32 trajectory)")
            .c_str());
  }
}

// ---------------------------------------------------------------------------
// Promoted fused-path coverage (`head_dim` 128, sliding window)
// ---------------------------------------------------------------------------
//
// The fixture-driven checks above run at `head_dim` 4 and never reach the
// promoted fused forward. These checks close that gap:
//
//   1. the production `SSSL` dispatch: three of four layers are windowed and
//      take the fused branch, and the final full-context layer stays on cuBLAS;
//   2. a real sliding window at `head_dim` 128. The shipped forward and the
//      cuBLAS backward are compared with the host reference `sequence_ref.h`.

// Whether layer `layer` of `config` reaches the promoted fused forward. The
// CUDA build asks the backend predicate; the CPU build applies the same
// documented rule, because the predicate is CUDA-only.
bool LayerUsesFusedAttention(const Config& config, int layer) {
  nanochat::AttentionParams params;
  params.head_dim = config.head_dim();
  params.window_left = config.window_left(layer);
#if defined(NANOCHAT_BACKEND_CUDA)
  // The backend asks these two predicates in this order, so the test cannot
  // carry a stale copy of the rule.
  return nanochat::kernels::FusedAttentionFp32Covers(params) ||
         nanochat::kernels::FusedAttentionBf16Covers(
             params, nanochat::kernels::GetCaps().has_tensor_cores);
#else
  return params.window_left >= 0 && params.head_dim == 128;
#endif
}

// Compares a device result against the host reference with an absolute plus a
// relative bound. Reports the maximum absolute difference when the bound is
// exceeded.
void CompareHostVectors(const std::vector<float>& got,
                        const std::vector<float>& want, double atol,
                        double rtol, const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << Format(
      "%s: size mismatch (%zu vs %zu)", what.c_str(), got.size(), want.size());
  double max_diff = 0.0;
  std::size_t worst = 0;
  bool exceeded = false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double diff =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    if (diff > max_diff) {
      max_diff = diff;
      worst = i;
    }
    const double bound = atol + rtol * std::fabs(static_cast<double>(want[i]));
    if (diff > bound) exceeded = true;
  }
  ASSERT_FALSE(exceeded) << Format(
      "%s: max |diff| = %.3g at %zu (got %.9g want %.9g)", what.c_str(),
      max_diff, worst, got[worst], want[worst]);
  std::printf("  %-52s max |diff| %.3g\n", what.c_str(), max_diff);
}

// The four-layer production pattern `SSSL` at `head_dim` 128: the first three
// layers are windowed and reach the fused forward, and the last layer has full
// context and stays on cuBLAS. The model also runs end to end on this config so
// the fused path executes in the CUDA build.
TEST(OracleTest, SsslFusedPath) {
  Config config;
  config.num_layers = 4;
  config.num_heads = 2;
  config.num_kv_heads = 2;
  config.hidden_dim = 256;  // head_dim 128: the fused tile's only shape
  config.seq_len = 512;     // short_window() = 128
  config.vocab_size = 64;
  config.padded_vocab_size = 64;
  config.window_pattern = "SSSL";

  EXPECT_TRUE(config.head_dim() == 128)
      << "the SSSL fused-path case must use head_dim 128";
  int fused_layers = 0;
  for (int layer = 0; layer < config.num_layers; ++layer) {
    if (LayerUsesFusedAttention(config, layer)) ++fused_layers;
  }
  EXPECT_TRUE(LayerUsesFusedAttention(config, 0)) << "SSSL layer 0 is windowed";
  EXPECT_TRUE(LayerUsesFusedAttention(config, 1)) << "SSSL layer 1 is windowed";
  EXPECT_TRUE(LayerUsesFusedAttention(config, 2)) << "SSSL layer 2 is windowed";
  EXPECT_TRUE(!LayerUsesFusedAttention(config, 3))
      << "the final SSSL layer stays on cuBLAS";
  EXPECT_TRUE(fused_layers == 3)
      << Format("SSSL dispatch: expected 3 fused layers, got %d", fused_layers);

  // Run the model end to end on the fused path. seq exceeds the 128-token
  // window, so the masked-tile skip also runs. The loss only has to be finite
  // here; the numerical parity of the fused kernels is the check below.
  const int batch = 1;
  const int seq = 192;
  std::vector<int> tokens(static_cast<std::size_t>(batch) * seq);
  std::vector<int> targets(static_cast<std::size_t>(batch) * seq);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int>((i * 7 + 3) % 64);
    targets[i] = static_cast<int>((i * 11 + 5) % 64);
  }
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(20241003);
  const float loss =
      model->ForwardLoss(tokens.data(), targets.data(), batch, seq);
  EXPECT_TRUE(std::isfinite(loss))
      << "SSSL head_dim 128 windowed forward produced a finite loss";
  std::printf("fused-path: SSSL loss %.6g\n", loss);
}

// The shipped forward (the fused tiled kernel on CUDA) and the cuBLAS backward
// at `head_dim` 128 with a real sliding window, against the host reference.
TEST(OracleTest, FusedAttentionParity) {
  nanochat::AttentionParams params;
  params.batch = 1;
  params.seq = 192;  // > window 128, so the masked-tile skip runs
  params.num_heads = 2;
  params.num_kv_heads = 2;
  params.head_dim = 128;
  params.causal = true;
  params.window_left = 128;  // a real window: seq exceeds the window
  params.window_right = 0;
  params.kv_len = 0;
  params.scale = 0.0f;

  const int dim = params.head_dim;
  const int heads = params.num_heads;
  const int kv_heads = params.num_kv_heads;
  const int kv_len = params.kv_len > 0 ? params.kv_len : params.seq;
  const int q_count = params.batch * params.seq * heads * dim;
  const int kv_count = params.batch * kv_len * kv_heads * dim;
  const int stats_count = nanochat::AttentionStatsCount(params);

  nanochat::dev::Rng rng;
  const std::vector<float> q0 = nanochat::dev::RandomVec(q_count, &rng);
  const std::vector<float> k0 = nanochat::dev::RandomVec(kv_count, &rng);
  const std::vector<float> v0 = nanochat::dev::RandomVec(kv_count, &rng);
  const std::vector<float> w0 = nanochat::dev::RandomVec(q_count, &rng);

  nanochat::dev::DevBuf<ComputeType> q(nanochat::dev::ToStorage(q0));
  nanochat::dev::DevBuf<ComputeType> k(nanochat::dev::ToStorage(k0));
  nanochat::dev::DevBuf<ComputeType> v(nanochat::dev::ToStorage(v0));
  nanochat::dev::DevBuf<ComputeType> out(q_count);
  nanochat::dev::DevBuf<float> stats(stats_count);

  nanochat::kernels::AttentionForward(params, q.ptr, k.ptr, v.ptr, out.ptr,
                                      stats.ptr);
  nanochat::kernels::Synchronize();

  std::vector<float> ref_stats;
  const std::vector<float> ref_out =
      nanochat::dev::seqref::AttentionForward(params, q0, k0, v0, &ref_stats);
  CompareHostVectors(nanochat::dev::FromStorage(out.Download()), ref_out,
                     FusedPathAtol(), FusedPathRtol(),
                     "fused forward out (head_dim 128 window 128)");
  CompareHostVectors(stats.Download(), ref_stats, FusedPathAtol(),
                     FusedPathRtol(),
                     "fused forward stats (head_dim 128 window 128)");

  // Feed the reference statistics to the device backward so the comparison
  // isolates the backward from the forward's roundoff.
  stats.Upload(ref_stats);
  nanochat::dev::DevBuf<ComputeType> dout(nanochat::dev::ToStorage(w0));
  nanochat::dev::DevBuf<ComputeType> dq(q_count);
  nanochat::dev::DevBuf<ComputeType> dk(kv_count);
  nanochat::dev::DevBuf<ComputeType> dv(kv_count);
  nanochat::kernels::AttentionBackward(params, q.ptr, k.ptr, v.ptr, stats.ptr,
                                       dout.ptr, out.ptr, dq.ptr, dk.ptr,
                                       dv.ptr);
  nanochat::kernels::Synchronize();

  std::vector<float> ref_dq;
  std::vector<float> ref_dk;
  std::vector<float> ref_dv;
  nanochat::dev::seqref::AttentionBackward(params, q0, k0, v0, ref_stats, w0,
                                           ref_out, &ref_dq, &ref_dk, &ref_dv);
  CompareHostVectors(nanochat::dev::FromStorage(dq.Download()), ref_dq,
                     FusedPathAtol(), FusedPathRtol(),
                     "cuBLAS backward dq (head_dim 128 window 128)");
  CompareHostVectors(nanochat::dev::FromStorage(dk.Download()), ref_dk,
                     FusedPathAtol(), FusedPathRtol(),
                     "cuBLAS backward dk (head_dim 128 window 128)");
  CompareHostVectors(nanochat::dev::FromStorage(dv.Download()), ref_dv,
                     FusedPathAtol(), FusedPathRtol(),
                     "cuBLAS backward dv (head_dim 128 window 128)");
}

}  // namespace

TEST(OracleTest, Harness) {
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

  std::printf("oracle_test: loaded %s (%zu records)\n", path.c_str(),
              fixture.size());
  RunChecks(fixture);
  RunModelParity(fixture);

  std::printf(
      "oracle_test: max forward error %.3g, max backward error %.3g, "
      "max optimizer-step-1 error %.3g, max trajectory loss error %.3g, "
      "max trajectory parameter error %.3g\n",
      g_max_forward_error, g_max_backward_error, g_max_optimizer_error,
      g_max_trajectory_loss_error, g_max_trajectory_param_error);
  std::printf(
      "oracle_test: fixture self-consistency: softcap %.3g, cross-entropy "
      "%.3g, classifier gradients %.3g, AdamW step-1 %.3g\n",
      g_max_softcap_error, g_max_fixture_loss_error, g_max_softcap_grad_error,
      g_max_adamw_error);
  std::printf("oracle_test: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
