// The C application binary interface test (section 11, phase 1). It calls every
// function in `nanochat/capi.h` and checks the contract: the sandbox rule, the
// one owned handle per create, the flat struct copies, the thread-local error,
// and the round trip of the tokenizer, the loader, the optimizer, the model,
// and the two inference entry points.
//
// The static assertions below compare each flat C mirror struct to the C++
// struct in `nanochat/model.h` that it copies. A type change in the C++ struct
// stops this test at compile time, so an ABI drift cannot pass silently.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/capi.h"
#include "nanochat/checkpoint_metadata.h"
#include "nanochat/config.h"
#include "nanochat/data.h"
#include "nanochat/kernels.h"
#include "nanochat/mfu.h"
#include "nanochat/model.h"
#include "nanochat/tensor.h"
#include "src/harness/train.h"
#include "tests/test_main.h"

namespace {

// --- Drift checks against the C++ structs --------------------------------

// The assertions below compare each flat C mirror struct to the C++ struct in
// `nanochat/model.h` that it copies. A type change in the C++ struct stops this
// test at compile time, so an ABI drift cannot pass silently. A scalar is a
// size equality; a C mirror that carries a wider type than its C++ field -- the
// `bool`-to-`int` widening of `value_embedding`, and the
// `uint32_t`-to-`int64_t` of `world_size` -- is a size floor; and a pointer is
// a `decltype` equality. The C enums spell the stored values out, so a
// renumbered enumerator would change the container format in silence.
//
// The block is generated from include/nanochat/capi.h by
// `tools/gen_capi_mirrors.py --write` (docs/python.md#the-c-surface), so the
// rows
// follow the header's order and a hand does not type them.
// BEGIN GENERATED (tools/gen_capi_mirrors.py --write) static_assert
// clang-format off
static_assert(sizeof(nanochat_config::num_layers) ==
                  sizeof(nanochat::Config::num_layers),
              "nanochat_config.num_layers drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::num_heads) ==
                  sizeof(nanochat::Config::num_heads),
              "nanochat_config.num_heads drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::num_kv_heads) ==
                  sizeof(nanochat::Config::num_kv_heads),
              "nanochat_config.num_kv_heads drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::hidden_dim) ==
                  sizeof(nanochat::Config::hidden_dim),
              "nanochat_config.hidden_dim drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::seq_len) ==
                  sizeof(nanochat::Config::seq_len),
              "nanochat_config.seq_len drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::vocab_size) ==
                  sizeof(nanochat::Config::vocab_size),
              "nanochat_config.vocab_size drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::padded_vocab_size) ==
                  sizeof(nanochat::Config::padded_vocab_size),
              "nanochat_config.padded_vocab_size drifted from "
              "nanochat::Config");
static_assert(sizeof(nanochat_config::rope_base) ==
                  sizeof(nanochat::Config::rope_base),
              "nanochat_config.rope_base drifted from nanochat::Config");
static_assert(sizeof(nanochat_config::value_embedding) >=
                  sizeof(nanochat::Config::value_embedding),
              "nanochat_config.value_embedding drifted from nanochat::Config");
static_assert(sizeof(nanochat_device::total_memory_bytes) ==
                  sizeof(nanochat::Caps::total_memory_bytes),
              "nanochat_device.total_memory_bytes drifted from nanochat::Caps");
static_assert(std::is_same<decltype(nanochat_device::device_name),
                           decltype(nanochat::Caps::device_name)>::value,
              "nanochat_device.device_name drifted from nanochat::Caps");
static_assert(sizeof(nanochat_param::count) ==
                  sizeof(nanochat::ParamView::count),
              "nanochat_param.count drifted from nanochat::ParamView");
static_assert(sizeof(nanochat_param::rows) ==
                  sizeof(nanochat::ParamView::rows),
              "nanochat_param.rows drifted from nanochat::ParamView");
static_assert(sizeof(nanochat_param::cols) ==
                  sizeof(nanochat::ParamView::cols),
              "nanochat_param.cols drifted from nanochat::ParamView");
static_assert(std::is_same<decltype(nanochat_focus::position),
                           decltype(nanochat::ScoreFocus::position)>::value,
              "nanochat_focus.position drifted from nanochat::ScoreFocus");
static_assert(std::is_same<decltype(nanochat_focus::ids),
                           decltype(nanochat::ScoreFocus::ids)>::value,
              "nanochat_focus.ids drifted from nanochat::ScoreFocus");
static_assert(std::is_same<decltype(nanochat_focus::count),
                           decltype(nanochat::ScoreFocus::count)>::value,
              "nanochat_focus.count drifted from nanochat::ScoreFocus");
static_assert(
    std::is_same<decltype(nanochat_generate_params::num_samples),
                 decltype(nanochat::GenerateParams::num_samples)>::value,
    "nanochat_generate_params.num_samples drifted from "
    "nanochat::GenerateParams");
static_assert(
    std::is_same<decltype(nanochat_generate_params::max_tokens),
                 decltype(nanochat::GenerateParams::max_tokens)>::value,
    "nanochat_generate_params.max_tokens drifted from "
    "nanochat::GenerateParams");
static_assert(
    std::is_same<decltype(nanochat_generate_params::temperature),
                 decltype(nanochat::GenerateParams::temperature)>::value,
    "nanochat_generate_params.temperature drifted from "
    "nanochat::GenerateParams");
static_assert(std::is_same<decltype(nanochat_generate_params::top_k),
                           decltype(nanochat::GenerateParams::top_k)>::value,
              "nanochat_generate_params.top_k drifted from "
              "nanochat::GenerateParams");
static_assert(std::is_same<decltype(nanochat_generate_params::seed),
                           decltype(nanochat::GenerateParams::seed)>::value,
              "nanochat_generate_params.seed drifted from "
              "nanochat::GenerateParams");
static_assert(std::is_same<decltype(nanochat_generate_params::stop_id),
                           decltype(nanochat::GenerateParams::stop_id)>::value,
              "nanochat_generate_params.stop_id drifted from "
              "nanochat::GenerateParams");
static_assert(std::is_same<decltype(nanochat_generate_params::bos_id),
                           decltype(nanochat::GenerateParams::bos_id)>::value,
              "nanochat_generate_params.bos_id drifted from "
              "nanochat::GenerateParams");
static_assert(std::is_same<decltype(nanochat_generate_params::stop_ids),
                           decltype(nanochat::GenerateParams::stop_ids)>::value,
              "nanochat_generate_params.stop_ids drifted from "
              "nanochat::GenerateParams");
static_assert(sizeof(nanochat_checkpoint_metadata::schema) ==
                  sizeof(nanochat::CheckpointMetadata::schema),
              "nanochat_checkpoint_metadata.schema drifted from "
              "nanochat::CheckpointMetadata");
static_assert(sizeof(nanochat_checkpoint_metadata::stage) ==
                  sizeof(nanochat::CheckpointMetadata::stage),
              "nanochat_checkpoint_metadata.stage drifted from "
              "nanochat::CheckpointMetadata");
static_assert(sizeof(nanochat_checkpoint_metadata::step) ==
                  sizeof(nanochat::CheckpointMetadata::step),
              "nanochat_checkpoint_metadata.step drifted from "
              "nanochat::CheckpointMetadata");
static_assert(sizeof(nanochat_checkpoint_metadata::world_size) >=
                  sizeof(nanochat::CheckpointMetadata::world_size),
              "nanochat_checkpoint_metadata.world_size drifted from "
              "nanochat::CheckpointMetadata");
static_assert(sizeof(nanochat_checkpoint_metadata::precision) ==
                  sizeof(nanochat::CheckpointMetadata::precision),
              "nanochat_checkpoint_metadata.precision drifted from "
              "nanochat::CheckpointMetadata");
static_assert(static_cast<int>(nanochat::Stage::kBase) == NANOCHAT_STAGE_BASE,
              "NANOCHAT_STAGE_BASE drifted from nanochat::Stage");
static_assert(static_cast<int>(nanochat::Stage::kSft) == NANOCHAT_STAGE_SFT,
              "NANOCHAT_STAGE_SFT drifted from nanochat::Stage");
static_assert(static_cast<int>(nanochat::Stage::kRl) == NANOCHAT_STAGE_RL,
              "NANOCHAT_STAGE_RL drifted from nanochat::Stage");
static_assert(
    static_cast<int>(nanochat::ComputePrecision::kFp32) ==
        NANOCHAT_PRECISION_FP32,
    "NANOCHAT_PRECISION_FP32 drifted from nanochat::ComputePrecision");
static_assert(
    static_cast<int>(nanochat::ComputePrecision::kBf16) ==
        NANOCHAT_PRECISION_BF16,
    "NANOCHAT_PRECISION_BF16 drifted from nanochat::ComputePrecision");
static_assert(
    static_cast<int>(nanochat::ComputePrecision::kFp8) ==
        NANOCHAT_PRECISION_FP8,
    "NANOCHAT_PRECISION_FP8 drifted from nanochat::ComputePrecision");
// clang-format on
// END GENERATED (tools/gen_capi_mirrors.py --write)

// --- Test harness ---------------------------------------------------------

// The weighted and uniform backward paths reach the same value through
// different arithmetic. fp32 agrees to a tight tolerance.
// The gradient tolerance for "two code paths over the same graph agree". The
// paired runs fold an equivalent scale into the classifier gradient in two
// different orders, so an fp32 store makes them the same arithmetic while a
// bf16 store rounds the intermediate at a different point.
constexpr double kGradientTolerance = nanochat::kComputeIsBf16 ? 1e-1 : 1e-4;

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

void ClearSandboxEnv() {
  unsetenv("NANOCHAT_SANDBOX");
  unsetenv("NANOCHAT_SANDBOX_BACKEND");
}

// The sandbox rule: the sentinel, or the `none` backend record for a host with
// no launcher.
TEST(NanochatCapiTest, SandboxRule) {
  ClearSandboxEnv();
  EXPECT_TRUE(nanochat_init() != NANOCHAT_STATUS_OK)
      << "sandbox: rejects an unsandboxed process";
  EXPECT_TRUE(std::strlen(nanochat_last_error()) > 0)
      << "sandbox: sets the corrective message";

  ClearSandboxEnv();
  setenv("NANOCHAT_SANDBOX", "t0-cpu", 1);
  EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_OK)
      << "sandbox: accepts NANOCHAT_SANDBOX";

  ClearSandboxEnv();
  setenv("NANOCHAT_SANDBOX", "off", 1);
  EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_OK)
      << "sandbox: accepts the off sentinel";

  ClearSandboxEnv();
  setenv("NANOCHAT_SANDBOX_BACKEND", "none", 1);
  EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_OK)
      << "sandbox: accepts the none backend";

  // The removed bypass stays removed: an old invocation must not pass.
  ClearSandboxEnv();
  setenv("NANOCHAT_ALLOW_UNSANDBOXED", "1", 1);
  EXPECT_TRUE(nanochat_init() != NANOCHAT_STATUS_OK)
      << "sandbox: ignores the removed unsandboxed override";

  // Leave the process in the accepted state for the remaining calls.
  ClearSandboxEnv();
  setenv("NANOCHAT_SANDBOX", "t0-cpu", 1);
  EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_OK) << "init: ready";
}

// The capability gate of `nanochat_init` names the build's own precision.
// The expected name is computed here from the same two helpers the shim
// calls, not pinned to `fp32`: today's build is fp32, so a literal would pass
// on the wrong text and then fail to describe a bf16 build.
TEST(NanochatCapiTest, InitPrecisionGate) {
  const std::string precision_name =
      nanochat::PrecisionName(nanochat::BuildComputePrecision());
  EXPECT_TRUE(!precision_name.empty())
      << "init gate: the build precision has a name";
  // The helper and the compile-time flag must agree, in every build: an fp8
  // build computes in bf16, so the flag alone names only the fp32 case.
  const std::string flag_name =
      nanochat::kFp8Build ? "fp8"
                          : (nanochat::kComputeIsBf16 ? "bf16" : "fp32");
  EXPECT_TRUE(precision_name == flag_name)
      << "init gate: the name follows the build flag";

  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  const std::string device =
      caps.device_name != nullptr ? caps.device_name : "unknown";
  // The sentence the shim composes, worded here once, with the name filled in
  // from the build rather than written down.
  const std::string expected =
      "the device does not support the build precision (" + precision_name +
      "): " + device;

  if (!caps.Supports(nanochat::kComputeDType)) {
    // The device cannot run the build precision, so the gate fires and the
    // caller can read the text: it must carry the name computed above.
    EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_ERROR)
        << "init gate: an unsupported build precision fails";
    const std::string message = nanochat_last_error();
    EXPECT_TRUE(message.find(expected) != std::string::npos)
        << "init gate: the message names the build precision and the device";
    if (precision_name != "fp32") {
      EXPECT_TRUE(message.find("fp32") == std::string::npos)
          << "init gate: the message does not pin fp32";
    }
    // Leave the process ready for the cases below, as the sandbox case does.
    ClearSandboxEnv();
    setenv("NANOCHAT_SANDBOX", "t0-cpu", 1);
    return;
  }
  // The reference caps implement the fp32 and bf16 build precisions, so the
  // gate cannot fire on this backend and there is no message to read. The
  // device leg is where it fires (an fp8 build on a device without the E4M3
  // path) and it runs this same source, so the branch above is the real check.
  // What this backend can still verify is the sentence itself, composed from
  // the same helpers: it carries this build's name and no literal.
  EXPECT_TRUE(nanochat_init() == NANOCHAT_STATUS_OK)
      << "init gate: the device supports the build precision";
  EXPECT_TRUE(expected.find("(" + precision_name + ")") != std::string::npos)
      << "init gate: the text names the build precision, not a literal";
}

// The device enumeration ofThe reference backend reports one CPU device, and
// `nanochat_device_at` rejects an out-of-range ordinal.
TEST(NanochatCapiTest, DeviceEnumeration) {
  const int count = nanochat_device_count();
  EXPECT_TRUE(count >= 1) << "device: the count is positive";
  nanochat_device first;
  std::memset(&first, 0, sizeof(first));
  EXPECT_TRUE(nanochat_device_at(0, &first) == 0)
      << "device: ordinal 0 resolves";
  EXPECT_TRUE(first.device_name != nullptr && first.device_name[0] != '\0')
      << "device: ordinal 0 has a name";
  EXPECT_TRUE(first.device_index == 0)
      << "device: ordinal 0 is the first index";
  nanochat_device outside;
  std::memset(&outside, 0, sizeof(outside));
  EXPECT_TRUE(nanochat_device_at(count, &outside) != 0)
      << "device: an out-of-range ordinal is rejected";
  EXPECT_TRUE(nanochat_device_at(-1, &outside) != 0)
      << "device: a negative ordinal is rejected";
  EXPECT_TRUE(nanochat_device_at(0, nullptr) != 0)
      << "device: a null out pointer is rejected";
}

nanochat_config TinyConfig() {
  nanochat_config config;
  std::memset(&config, 0, sizeof(config));
  config.num_layers = 2;
  config.num_heads = 2;
  config.num_kv_heads = 1;
  // The value gate reads the first 12 channels, so the width must cover them;
  // a narrower model would skip the gate (ops::ValueResidualForward).
  config.hidden_dim = 32;
  config.seq_len = 8;
  // The loader fixture tokenizer has a vocabulary of 487 (ids up to 486), so
  // the model must cover it for `nanochat_eval_bpb` to index safely.
  config.vocab_size = 512;
  config.padded_vocab_size = 512;
  config.rope_base = 10000.0f;
  config.window_pattern = "S";
  // The expected parameter counts include the value embeddings and the
  // odd-layer value gate, so the tiny config keeps them on.
  config.value_embedding = 1;
  return config;
}

// The plan inputs ofThe expected counts below are hand-derived from the
// reference `GPT.num_scaling_params` grouping for `TinyConfig`:
// query/key/value/proj and MLP per layer, the value gate on the odd layer,
// `lm_head`, the token and value embeddings, and the scalars.
TEST(NanochatCapiTest, Params) {
  const nanochat_config config = TinyConfig();
  nanochat_params counts;
  std::memset(&counts, 0, sizeof(counts));
  EXPECT_TRUE(nanochat_params_get(&config, &counts) == NANOCHAT_STATUS_OK)
      << "params: get returns ok";
  EXPECT_TRUE(counts.total == counts.transformer_matrices + counts.lm_head +
                                  counts.embeddings + counts.scalars)
      << "params: total is the group sum";
  EXPECT_TRUE(counts.transformer_matrices == 22540)
      << "params: transformer_matrices";
  EXPECT_TRUE(counts.lm_head == 16384) << "params: lm_head";
  EXPECT_TRUE(counts.embeddings == 24576) << "params: embeddings";
  EXPECT_TRUE(counts.scalars == 30) << "params: scalars";
  EXPECT_TRUE(counts.total == 63530) << "params: total";
  EXPECT_TRUE(counts.flops_per_token > 0.0)
      << "params: flops_per_token is positive";

  EXPECT_TRUE(nanochat_params_get(nullptr, &counts) != NANOCHAT_STATUS_OK)
      << "params: a null config fails";
  EXPECT_TRUE(nanochat_params_get(&config, nullptr) != NANOCHAT_STATUS_OK)
      << "params: a null out fails";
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

// Reads one parameter gradient into a float vector. A parameter gradient is
// fp32 in every build, whatever the build compute type is.
std::vector<float> ReadGradient(nanochat_model* model, int index) {
  nanochat_param param;
  std::memset(&param, 0, sizeof(param));
  if (nanochat_param_info(model, index, &param) != 0) return {};
  const std::size_t bytes =
      static_cast<std::size_t>(param.count) * sizeof(float);
  std::vector<unsigned char> raw(bytes);
  if (nanochat_param_read(model, index, /*grad=*/1, 0, param.count,
                          raw.data()) != param.count) {
    return {};
  }
  std::vector<float> values(static_cast<std::size_t>(param.count));
  for (std::size_t i = 0; i < values.size(); ++i) {
    float value = 0.0f;
    std::memcpy(&value, raw.data() + i * 4, sizeof(value));
    values[i] = value;
  }
  return values;
}

// Checks that the gradient of `actual` equals `expected_scale` times the
// gradient of `expected`, element by element, with a relative tolerance. A
// near-zero element falls back to an absolute comparison.
void CheckScaledGradients(nanochat_model* expected, nanochat_model* actual,
                          double expected_scale, const char* what,
                          double tolerance) {
  const int count = nanochat_param_count(expected);
  ASSERT_EQ(count, nanochat_param_count(actual))
      << std::string(what) + ": parameter counts differ";
  for (int i = 0; i < count; ++i) {
    const std::vector<float> a = ReadGradient(expected, i);
    const std::vector<float> b = ReadGradient(actual, i);
    ASSERT_EQ(a.size(), b.size())
        << std::string(what) + ": gradient sizes differ";
    for (std::size_t j = 0; j < a.size(); ++j) {
      const double want = expected_scale * static_cast<double>(a[j]);
      const double got = static_cast<double>(b[j]);
      const double magnitude =
          std::fmax(1.0, std::fmax(std::fabs(want), std::fabs(got)));
      ASSERT_LE(std::fabs(got - want), tolerance * magnitude)
          << std::string(what) + ": gradient element differs";
    }
  }
}

nanochat_optim_config TinyOptimizerConfig() {
  nanochat_optim_config config;
  std::memset(&config, 0, sizeof(config));
  config.unembedding_lr = 0.004f;
  config.embedding_lr = 0.2f;
  config.matrix_lr = 0.02f;
  config.scalar_lr = 0.5f;
  config.weight_decay = 0.0f;
  config.muon_ns_steps = 5;
  config.muon_beta2 = 0.9f;
  config.adam_eps = 1e-10f;
  config.clip = 1.0f;
  config.num_iterations = 10;
  config.warmup_steps = 1;
  config.warmdown_ratio = 0.65f;
  config.final_lr_frac = 0.0f;
  config.weight_decay_base = 0.0f;
  config.muon_momentum_warmup_steps = 4.0f;
  config.muon_momentum_start = 0.85f;
  config.muon_momentum_peak = 0.97f;
  config.muon_momentum_final = 0.90f;
  return config;
}

// Model, parameter views, the forward/backward graph, the score and generate
// copies, and the checkpoint round trip.
nanochat_model* CheckModel() {
  // A width below the gate channels is rejected instead of reading out of
  // bounds in the smear and value gates.
  nanochat_config narrow = TinyConfig();
  narrow.hidden_dim = 8;
  EXPECT_TRUE(nanochat_model_create(&narrow, /*seed=*/0) == nullptr)
      << "model: a narrow hidden_dim is rejected";

  const nanochat_config config = TinyConfig();
  nanochat_model* model = nanochat_model_create(&config, /*seed=*/2024);
  EXPECT_TRUE(model != nullptr) << "model: create returns a handle";
  if (model == nullptr) return nullptr;

  EXPECT_TRUE(std::strlen(nanochat_version()) > 0) << "model: version is set";

  const int count = nanochat_param_count(model);
  EXPECT_TRUE(count > 0) << "model: parameter count is positive";

  nanochat_param param;
  EXPECT_TRUE(nanochat_param_info(model, 0, &param) == 0)
      << "model: param_info reads the first view";
  EXPECT_TRUE(param.name != nullptr && param.name[0] != '\0')
      << "model: param_info names the view";
  EXPECT_TRUE(param.value != nullptr)
      << "model: param_info gives a value pointer";
  EXPECT_TRUE(nanochat_param_info(model, count, &param) != 0)
      << "model: param_info rejects a bad index";

  // The backend and device description. The backend names the linked kernels,
  // and a CUDA backend must report a device.
  const char* backend = nanochat_backend();
  EXPECT_TRUE(std::strcmp(backend, "cpu") == 0 ||
              std::strcmp(backend, "cuda") == 0)
      << "device: backend is cpu or cuda";
  const int element_size = nanochat_compute_type_size();
  EXPECT_TRUE(element_size == 2 || element_size == 4)
      << "device: compute type size is 2 or 4";
  nanochat_device device;
  std::memset(&device, 0, sizeof(device));
  nanochat_device_info(&device);
  EXPECT_TRUE(device.device_name != nullptr && device.device_name[0] != '\0')
      << "device: name is set";
  EXPECT_TRUE(std::strcmp(backend, "cuda") != 0 ||
              std::strcmp(device.device_name, "cpu") != 0)
      << "device: cuda names a device";

  // The host-safe parameter copy. It is the only correct way to read or write
  // a parameter buffer on a device backend, because `param.value` points into
  // device memory there.
  const std::int64_t param_count = param.count;
  const std::size_t param_bytes = static_cast<std::size_t>(param_count) *
                                  static_cast<std::size_t>(element_size);
  std::vector<unsigned char> value(param_bytes);
  std::vector<unsigned char> value_copy(param_bytes);
  EXPECT_TRUE(nanochat_param_read(model, 0, /*grad=*/0, 0, param_count,
                                  value.data()) == param_count)
      << "param: read returns the element count";
  EXPECT_TRUE(nanochat_param_write(model, 0, /*grad=*/0, 0, param_count,
                                   value.data()) == param_count)
      << "param: write returns the element count";
  EXPECT_TRUE(nanochat_param_read(model, 0, /*grad=*/0, 0, param_count,
                                  value_copy.data()) == param_count)
      << "param: read back returns the element count";
  EXPECT_TRUE(value == value_copy)
      << "param: the copy round trip preserves the bytes";
  EXPECT_TRUE(nanochat_param_read(model, 0, /*grad=*/0, 0, param_count + 1,
                                  value.data()) < 0)
      << "param: read rejects a bad range";
  EXPECT_TRUE(
      nanochat_param_read(model, count, /*grad=*/0, 0, 1, value.data()) < 0)
      << "param: read rejects a bad index";

  const int batch = 2;
  const int seq = 4;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  const std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);

  const float loss =
      nanochat_forward_loss(model, tokens.data(), targets.data(), batch, seq);
  EXPECT_TRUE(std::isfinite(loss)) << "forward_loss: finite";

  nanochat_backward(model);

  // The optimizer consumes the gradients from the backward pass.
  const nanochat_optim_config optim_config = TinyOptimizerConfig();
  nanochat_optim* optimizer = nanochat_optim_create(model, &optim_config);
  EXPECT_TRUE(optimizer != nullptr) << "optim: create returns a handle";
  if (optimizer != nullptr) {
    nanochat_optim_step(optimizer, 1);
    EXPECT_TRUE(std::isfinite(nanochat_optim_grad_norm(optimizer)))
        << "optim: grad norm is finite";
    nanochat_optim_free(optimizer);
  }

  nanochat_zero_grad(model);

  // The named optimizer preset and the runtime metrics. The preset returns the
  // same fields as `TrackThreeBaseline`.
  nanochat_optim_config preset;
  std::memset(&preset, 0, sizeof(preset));
  EXPECT_TRUE(nanochat_optim_config_preset("track3", &preset) ==
              NANOCHAT_STATUS_OK)
      << "preset: track3 returns ok";
  EXPECT_TRUE(std::fabs(preset.embedding_lr - 0.7f) < 1e-6f)
      << "preset: track3 sets the embedding rate";
  EXPECT_TRUE(std::fabs(preset.warmdown_ratio - 0.7f) < 1e-6f)
      << "preset: track3 sets the warmdown ratio";
  EXPECT_TRUE(nanochat_optim_config_preset("nope", &preset) !=
              NANOCHAT_STATUS_OK)
      << "preset: an unknown name fails";

  nanochat_mesh* mesh = nanochat_mesh_create(nullptr, 1);
  EXPECT_TRUE(mesh != nullptr) << "mesh: create returns a handle";
  if (mesh != nullptr) {
    nanochat_runtime* runtime =
        nanochat_runtime_create(mesh, &config, &optim_config, batch, 1, seq, 7);
    EXPECT_TRUE(runtime != nullptr) << "runtime: create returns a handle";
    if (runtime != nullptr) {
      const float step_loss =
          nanochat_runtime_train_step(runtime, tokens.data(), targets.data());
      EXPECT_TRUE(std::isfinite(step_loss)) << "runtime: train_step is finite";
      nanochat_metrics metrics;
      std::memset(&metrics, 0, sizeof(metrics));
      EXPECT_TRUE(nanochat_runtime_metrics(runtime, &metrics) ==
                  NANOCHAT_STATUS_OK)
          << "runtime: metrics returns ok";
      EXPECT_TRUE(metrics.device_count == 1) << "runtime: one loss per device";
      EXPECT_TRUE(metrics.loss != nullptr) << "runtime: the loss buffer is set";
      EXPECT_TRUE(metrics.step_seconds > 0.0f)
          << "runtime: the step time is positive";
      std::uint64_t digest = 0;
      EXPECT_TRUE(nanochat_runtime_param_digest(runtime, 0, &digest) ==
                  NANOCHAT_STATUS_OK)
          << "runtime: digest returns ok";
      EXPECT_TRUE(digest != 0) << "runtime: digest is set";
      EXPECT_TRUE(nanochat_runtime_step(runtime) == 1)
          << "runtime: the step advances";

      // `nanochat_runtime_load_weights` reads the parameter records only, so
      // the parameters arrive and the step stays at zero.
      const std::string params_path = TempPath("capi_runtime_params.ckpt");
      nanochat_runtime_save(runtime, params_path.c_str());
      nanochat_runtime* warmed = nanochat_runtime_create(
          mesh, &config, &optim_config, batch, 1, seq, 7);
      EXPECT_TRUE(warmed != nullptr)
          << "runtime: the warmed runtime is created";
      if (warmed != nullptr) {
        nanochat_runtime_load_weights(warmed, params_path.c_str());
        EXPECT_TRUE(nanochat_runtime_step(warmed) == 0)
            << "runtime: load_weights keeps the step at zero";
        std::uint64_t warmed_digest = 0;
        EXPECT_TRUE(nanochat_runtime_param_digest(warmed, 0, &warmed_digest) ==
                    NANOCHAT_STATUS_OK)
            << "runtime: load_weights digest returns ok";
        EXPECT_TRUE(warmed_digest == digest)
            << "runtime: load_weights loads the parameters";
        nanochat_runtime_free(warmed);
      }
      std::remove(params_path.c_str());
      nanochat_runtime_free(runtime);
    }
    nanochat_mesh_free(mesh);
  }

  // ScoreBatch copies each ScoreResult to the flat C struct.
  std::vector<int> lengths = {seq, seq};
  std::vector<nanochat_focus> focus(static_cast<std::size_t>(batch));
  std::memset(focus.data(), 0, focus.size() * sizeof(nanochat_focus));
  const int focus_ids[3] = {1, 2, 3};
  focus[0].position = 1;
  focus[0].ids = focus_ids;
  focus[0].count = 3;
  focus[1].position = -1;
  std::vector<nanochat_score_result> score(static_cast<std::size_t>(batch));
  nanochat_score_batch(model, tokens.data(), batch, seq, lengths.data(),
                       focus.data(), score.data());
  EXPECT_TRUE(score[0].nll != nullptr) << "score_batch: nll buffer";
  EXPECT_TRUE(score[0].argmax != nullptr) << "score_batch: argmax buffer";
  EXPECT_TRUE(score[0].focus_logits != nullptr) << "score_batch: focus buffer";

  // GenerateBatch copies each GeneratedSequence to the flat C struct.
  const int prompt[2] = {1, 2};
  nanochat_generate_params params;
  std::memset(&params, 0, sizeof(params));
  params.num_samples = 2;
  params.max_tokens = 3;
  params.temperature = 0.0f;
  params.top_k = 0;
  params.seed = 42;
  params.stop_id = -1;
  params.bos_id = -1;
  params.stop_ids = nullptr;
  nanochat_sequences sequences;
  std::memset(&sequences, 0, sizeof(sequences));
  nanochat_generate(model, prompt, 2, &params, &sequences);
  EXPECT_TRUE(sequences.count == 2) << "generate: row count";
  EXPECT_TRUE(sequences.tokens != nullptr) << "generate: token buffer";
  EXPECT_TRUE(sequences.mask != nullptr) << "generate: mask buffer";
  EXPECT_TRUE(sequences.lengths != nullptr) << "generate: lengths buffer";
  EXPECT_TRUE(sequences.offsets != nullptr) << "generate: offsets buffer";
  EXPECT_TRUE(sequences.lengths != nullptr && sequences.lengths[0] > 0)
      << "generate: rows are nonempty";

  // The multi-prompt entry reuses the same staging buffers. Two prompts and
  // two samples produce four rows in prompt-major order.
  const int prompts[4] = {1, 2, 3, 4};
  nanochat_generate_multi_params multi_params;
  std::memset(&multi_params, 0, sizeof(multi_params));
  multi_params.num_prompts = 2;
  multi_params.prompt_len = 2;
  multi_params.row_stops = nullptr;
  multi_params.params = params;
  nanochat_sequences multi_sequences;
  std::memset(&multi_sequences, 0, sizeof(multi_sequences));
  nanochat_generate_multi(model, prompts, &multi_params, &multi_sequences);
  EXPECT_TRUE(multi_sequences.count == 4) << "generate_multi: row count";
  EXPECT_TRUE(multi_sequences.tokens != nullptr)
      << "generate_multi: token buffer";
  EXPECT_TRUE(multi_sequences.lengths != nullptr)
      << "generate_multi: lengths buffer";
  EXPECT_TRUE(multi_sequences.offsets != nullptr)
      << "generate_multi: offsets buffer";
  EXPECT_TRUE(multi_sequences.lengths != nullptr &&
              multi_sequences.lengths[0] > 0)
      << "generate_multi: rows are nonempty";

  // Checkpoint round trip through the C surface.
  const std::string path = TempPath("bindings_capi.nchkpt");
  nanochat_save(model, path.c_str());
  nanochat_load(model, path.c_str());

  return model;
}

// The harness `NCHKPT01` container loads through `nanochat_load`. A writer
// model saves the name-keyed container; a reader model with a different seed
// loads it and must match a fresh model that uses the writer's seed. The config
// turns the value embeddings off, so the test also covers the Track 3 shape.
TEST(NanochatCapiTest, HarnessCheckpoint) {
  nanochat_config c_config;
  std::memset(&c_config, 0, sizeof(c_config));
  c_config.num_layers = 2;
  c_config.num_heads = 2;
  c_config.num_kv_heads = 1;
  c_config.hidden_dim = 32;
  c_config.seq_len = 8;
  c_config.vocab_size = 512;
  c_config.padded_vocab_size = 512;
  c_config.rope_base = 10000.0f;
  c_config.window_pattern = "S";
  c_config.value_embedding = 0;

  nanochat::Config cpp_config;
  cpp_config.num_layers = c_config.num_layers;
  cpp_config.num_heads = c_config.num_heads;
  cpp_config.num_kv_heads = c_config.num_kv_heads;
  cpp_config.hidden_dim = c_config.hidden_dim;
  cpp_config.seq_len = c_config.seq_len;
  cpp_config.vocab_size = c_config.vocab_size;
  cpp_config.padded_vocab_size = c_config.padded_vocab_size;
  cpp_config.rope_base = c_config.rope_base;
  cpp_config.window_pattern = c_config.window_pattern;
  cpp_config.value_embedding = false;
  absl::StatusOr<std::unique_ptr<nanochat::Model>> writer_created =
      nanochat::Model::Create(cpp_config);
  EXPECT_TRUE(writer_created.ok()) << "harness: writer creates";
  if (!writer_created.ok()) return;
  std::unique_ptr<nanochat::Model> writer = std::move(*writer_created);
  writer->InitWeights(101);

  const std::string path = TempPath("bindings_harness.nchkpt01");
  EXPECT_TRUE(nanochat::Checkpointer::SaveModel(*writer, path).ok())
      << "harness: save writes the container";

  nanochat_model* same = nanochat_model_create(&c_config, /*seed=*/101);
  nanochat_model* reader = nanochat_model_create(&c_config, /*seed=*/202);
  EXPECT_TRUE(same != nullptr && reader != nullptr)
      << "harness: both handles create";
  if (same != nullptr && reader != nullptr) {
    nanochat_load(reader, path.c_str());
    const int count = nanochat_param_count(same);
    bool equal = count > 0 && count == nanochat_param_count(reader);
    for (int i = 0; i < count && equal; ++i) {
      nanochat_param param;
      if (nanochat_param_info(same, i, &param) != 0) {
        equal = false;
        break;
      }
      std::vector<float> writer_values(static_cast<std::size_t>(param.count));
      std::vector<float> reader_values(static_cast<std::size_t>(param.count));
      const int64_t read_a = nanochat_param_read(
          same, i, /*grad=*/0, 0, param.count, writer_values.data());
      const int64_t read_b = nanochat_param_read(
          reader, i, /*grad=*/0, 0, param.count, reader_values.data());
      equal = read_a == param.count && read_b == param.count &&
              writer_values == reader_values;
    }
    EXPECT_TRUE(equal) << "harness: loaded reader matches the writer weights";
  }
  nanochat_model_free(reader);
  nanochat_model_free(same);
}

// The weighted-backward entry point. On a masked batch with non-uniform row
// weights the gradient must match the uniform-scale reference. The backward
// pass is linear in the row scale, so a weight vector plus its complement
// (`1 - w`) accumulates the same gradient as the plain uniform backward. The
// scale argument is a uniform multiplier, so doubling it doubles every
// gradient.
TEST(NanochatCapiTest, WeightedBackward) {
  const nanochat_config config = TinyConfig();
  const int batch = 2;
  const int seq = 4;
  const int rows = batch * seq;

  nanochat_model* reference = nanochat_model_create(&config, /*seed=*/77);
  nanochat_model* weighted = nanochat_model_create(&config, /*seed=*/77);
  EXPECT_TRUE(reference != nullptr && weighted != nullptr)
      << "weighted: create returns two handles";
  if (reference == nullptr || weighted == nullptr) {
    nanochat_model_free(reference);
    nanochat_model_free(weighted);
    return;
  }

  // A tiny masked batch: rows 1 and 6 are ignored targets, so valid == 6.
  std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);
  targets[1] = -1;
  targets[6] = -1;

  // Non-uniform row weights. The ignored rows carry weight 0, which the
  // classifier also enforces on its own.
  const float pattern[8] = {1.0f, 0.0f, 0.5f, 2.0f, 0.75f, 1.25f, 0.0f, 3.0f};
  std::vector<float> weights(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    weights[static_cast<std::size_t>(i)] = pattern[i];
  }

  // The reference is the uniform backward at scale 1.
  nanochat_forward_loss(reference, tokens.data(), targets.data(), batch, seq);
  nanochat_zero_grad(reference);
  nanochat_backward(reference);

  // The weighted run accumulates `w` and then its complement `1 - w`. The
  // effective row scale is `w + (1 - w) == 1`, the uniform scale.
  std::vector<float> complement(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    complement[static_cast<std::size_t>(i)] =
        1.0f - weights[static_cast<std::size_t>(i)];
  }
  nanochat_forward_loss(weighted, tokens.data(), targets.data(), batch, seq);
  nanochat_zero_grad(weighted);
  nanochat_backward_weighted(weighted, weights.data(), 1.0f);
  nanochat_backward_weighted(weighted, complement.data(), 1.0f);
  CheckScaledGradients(reference, weighted, 1.0,
                       "weighted: non-uniform weights match the uniform "
                       "reference",
                       kGradientTolerance);

  // The scale argument is a uniform multiplier: doubling the scale doubles
  // every gradient.
  nanochat_zero_grad(weighted);
  nanochat_backward_weighted(weighted, weights.data(), 2.0f);
  nanochat_zero_grad(reference);
  nanochat_backward_weighted(reference, weights.data(), 1.0f);
  CheckScaledGradients(reference, weighted, 2.0,
                       "weighted: the scale doubles the gradient",
                       kGradientTolerance);

  // Error handling: a null model and a null weight buffer are errors, not
  // crashes, and each reports the function name. The plain backward first
  // seeds the thread-local error with a different name, so the check cannot
  // pass on a stale message.
  nanochat_backward(nullptr);
  EXPECT_TRUE(std::strstr(nanochat_last_error(),
                          "nanochat_backward_weighted") == nullptr)
      << "weighted: the error starts as the plain backward";
  nanochat_backward_weighted(nullptr, weights.data(), 1.0f);
  EXPECT_TRUE(std::strstr(nanochat_last_error(),
                          "nanochat_backward_weighted") != nullptr)
      << "weighted: a null model sets the error";
  nanochat_backward(nullptr);
  nanochat_backward_weighted(weighted, nullptr, 1.0f);
  EXPECT_TRUE(std::strstr(nanochat_last_error(),
                          "nanochat_backward_weighted") != nullptr)
      << "weighted: a null weight buffer sets the error";

  nanochat_model_free(reference);
  nanochat_model_free(weighted);
}

// The gradient-accumulation and combined-step entry points.
// `nanochat_backward_accumulate` matches the plain backward on identical
// models, and `nanochat_train_step` runs forward + backward + one optimizer
// step; a null optimizer skips the update.
TEST(NanochatCapiTest, TrainStep) {
  const nanochat_config config = TinyConfig();
  const int batch = 2;
  const int seq = 4;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  const std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);

  nanochat_model* plain = nanochat_model_create(&config, /*seed=*/91);
  nanochat_model* accum = nanochat_model_create(&config, /*seed=*/91);
  EXPECT_TRUE(plain != nullptr && accum != nullptr)
      << "accumulate: create returns two handles";
  if (plain != nullptr && accum != nullptr) {
    nanochat_forward_loss(plain, tokens.data(), targets.data(), batch, seq);
    nanochat_zero_grad(plain);
    nanochat_backward(plain);
    nanochat_forward_loss(accum, tokens.data(), targets.data(), batch, seq);
    nanochat_zero_grad(accum);
    nanochat_backward_accumulate(accum, 1.0f);
    CheckScaledGradients(plain, accum, 1.0,
                         "accumulate: matches the plain backward",
                         kGradientTolerance);
  }
  nanochat_model_free(plain);
  nanochat_model_free(accum);

  // A null model is an error, not a crash, and reports the function name.
  nanochat_backward(nullptr);
  nanochat_backward_accumulate(nullptr, 1.0f);
  EXPECT_TRUE(std::strstr(nanochat_last_error(),
                          "nanochat_backward_accumulate") != nullptr)
      << "accumulate: a null model sets the error";

  nanochat_model* trained = nanochat_model_create(&config, /*seed=*/13);
  EXPECT_TRUE(trained != nullptr) << "train_step: create returns a handle";
  if (trained != nullptr) {
    // A null optimizer runs the forward and backward without an update.
    const float bare = nanochat_train_step(trained, nullptr, tokens.data(),
                                           targets.data(), batch, seq);
    EXPECT_TRUE(std::isfinite(bare))
        << "train_step: a null optimizer returns a finite loss";

    const nanochat_optim_config optim_config = TinyOptimizerConfig();
    nanochat_optim* optimizer = nanochat_optim_create(trained, &optim_config);
    EXPECT_TRUE(optimizer != nullptr) << "train_step: create returns a handle";
    if (optimizer != nullptr) {
      const float loss = nanochat_train_step(trained, optimizer, tokens.data(),
                                             targets.data(), batch, seq);
      EXPECT_TRUE(std::isfinite(loss)) << "train_step: returns a finite loss";
      nanochat_optim_free(optimizer);
    }

    // A null model is an error, not a crash, and reports the function name.
    nanochat_train_step(nullptr, nullptr, tokens.data(), targets.data(), batch,
                        seq);
    EXPECT_TRUE(std::strstr(nanochat_last_error(), "nanochat_train_step") !=
                nullptr)
        << "train_step: a null model sets the error";
    nanochat_model_free(trained);
  }
}

// The reinforcement-learning step. `nanochat_rl_step` runs `ForwardLoss`, then
// `BackwardWeighted`, then `Optimizer::Step`, and the divisor `num_valid *
// num_passes * examples_per_rank` is computed in C++. These checks prove the
// divisor is applied, that the two normalization inputs scale the gradient,
// that the step starts from a fresh gradient, and that the optimizer step runs.
TEST(NanochatCapiTest, RlStep) {
  const nanochat_config config = TinyConfig();
  const int batch = 2;
  const int seq = 4;
  const int rows = batch * seq;
  const std::vector<int> tokens = MakeTokens(batch, seq, config.vocab_size);
  std::vector<int> targets = MakeTargets(batch, seq, config.vocab_size);
  targets[1] = -1;  // valid == rows - 2 == 6
  targets[6] = -1;

  // A non-uniform per-row advantage. The ignored rows carry weight 0, which
  // the classifier also enforces on its own.
  const float pattern[8] = {0.5f, 0.0f,   1.5f, -0.75f,
                            2.0f, -1.25f, 0.0f, 0.25f};
  std::vector<float> advantages(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    advantages[static_cast<std::size_t>(i)] = pattern[i];
  }

  // The reference gradient: the weighted backward at scale 1, which is the
  // RL step with num_passes == examples_per_rank == 1. At those values the
  // divisor is num_valid, so the RL scale is 1 and the two must agree.
  nanochat_model* reference = nanochat_model_create(&config, /*seed=*/55);
  EXPECT_TRUE(reference != nullptr)
      << "rl_step: create returns a reference handle";
  if (reference != nullptr) {
    nanochat_forward_loss(reference, tokens.data(), targets.data(), batch, seq);
    nanochat_zero_grad(reference);
    nanochat_backward_weighted(reference, advantages.data(), 1.0f);
  }

  nanochat_model* actual = nanochat_model_create(&config, /*seed=*/55);
  EXPECT_TRUE(actual != nullptr) << "rl_step: create returns a handle";
  if (reference != nullptr && actual != nullptr) {
    const float loss =
        nanochat_rl_step(actual, nullptr, tokens.data(), targets.data(),
                         advantages.data(), batch, seq, /*num_passes=*/1,
                         /*examples_per_rank=*/1, /*step=*/1);
    EXPECT_TRUE(std::isfinite(loss)) << "rl_step: returns a finite loss";
    CheckScaledGradients(reference, actual, 1.0,
                         "rl_step: the singular divisor matches the weighted "
                         "backward",
                         kGradientTolerance);

    // `examples_per_rank` enters the divisor: a value of 4 quarters every
    // gradient. Python never computes this factor.
    nanochat_rl_step(actual, nullptr, tokens.data(), targets.data(),
                     advantages.data(), batch, seq, /*num_passes=*/1,
                     /*examples_per_rank=*/4, /*step=*/1);
    CheckScaledGradients(reference, actual, 0.25,
                         "rl_step: examples_per_rank divides the gradient",
                         kGradientTolerance);

    // `num_passes` enters the divisor too: a value of 2 halves every gradient.
    nanochat_rl_step(actual, nullptr, tokens.data(), targets.data(),
                     advantages.data(), batch, seq, /*num_passes=*/2,
                     /*examples_per_rank=*/1, /*step=*/1);
    CheckScaledGradients(reference, actual, 0.5,
                         "rl_step: num_passes divides the gradient",
                         kGradientTolerance);
  }

  // The optimizer step runs: a parameter changes with a non-null optimizer and
  // stays put with a null one.
  const nanochat_optim_config optim_config = TinyOptimizerConfig();
  nanochat_model* held = nanochat_model_create(&config, /*seed=*/55);
  EXPECT_TRUE(held != nullptr) << "rl_step: create returns a held handle";
  if (held != nullptr) {
    nanochat_param param;
    std::memset(&param, 0, sizeof(param));
    EXPECT_TRUE(nanochat_param_info(held, 0, &param) == 0)
        << "rl_step: param_info reads the first view";
    const int element_size = nanochat_compute_type_size();
    const std::size_t bytes = static_cast<std::size_t>(param.count) *
                              static_cast<std::size_t>(element_size);
    std::vector<unsigned char> before(bytes);
    std::vector<unsigned char> after(bytes);
    EXPECT_TRUE(nanochat_param_read(held, 0, /*grad=*/0, 0, param.count,
                                    before.data()) == param.count)
        << "rl_step: read the initial value";

    // A null optimizer runs the step without an update.
    nanochat_rl_step(held, nullptr, tokens.data(), targets.data(),
                     advantages.data(), batch, seq, 1, 1, 1);
    EXPECT_TRUE(nanochat_param_read(held, 0, /*grad=*/0, 0, param.count,
                                    after.data()) == param.count)
        << "rl_step: read the unchanged value";
    EXPECT_TRUE(before == after)
        << "rl_step: a null optimizer leaves the parameters unchanged";

    nanochat_optim* optimizer = nanochat_optim_create(held, &optim_config);
    EXPECT_TRUE(optimizer != nullptr) << "rl_step: create returns an optimizer";
    if (optimizer != nullptr) {
      const float loss =
          nanochat_rl_step(held, optimizer, tokens.data(), targets.data(),
                           advantages.data(), batch, seq, 1, 1, /*step=*/1);
      EXPECT_TRUE(std::isfinite(loss))
          << "rl_step: a non-null optimizer returns a finite loss";
      EXPECT_TRUE(std::isfinite(nanochat_optim_grad_norm(optimizer)))
          << "rl_step: a non-null optimizer reports a finite grad norm";
      EXPECT_TRUE(nanochat_param_read(held, 0, /*grad=*/0, 0, param.count,
                                      after.data()) == param.count)
          << "rl_step: read the stepped value";
      EXPECT_TRUE(before != after)
          << "rl_step: the optimizer updates a parameter";
      nanochat_optim_free(optimizer);
    }
    nanochat_model_free(held);
  }

  // Error handling: a null pointer and a bad normalization input are errors,
  // not crashes, and each reports the function name. The plain backward first
  // seeds the thread-local error with a different name, so the check cannot
  // pass on a stale message.
  nanochat_backward(nullptr);
  nanochat_rl_step(nullptr, nullptr, tokens.data(), targets.data(),
                   advantages.data(), batch, seq, 1, 1, 1);
  EXPECT_TRUE(std::strstr(nanochat_last_error(), "nanochat_rl_step") != nullptr)
      << "rl_step: a null model sets the error";
  nanochat_rl_step(actual, nullptr, tokens.data(), targets.data(), nullptr,
                   batch, seq, 1, 1, 1);
  EXPECT_TRUE(std::strstr(nanochat_last_error(), "nanochat_rl_step") != nullptr)
      << "rl_step: a null advantage buffer sets the error";
  nanochat_rl_step(actual, nullptr, tokens.data(), targets.data(),
                   advantages.data(), batch, seq, /*num_passes=*/0, 1, 1);
  EXPECT_TRUE(std::strstr(nanochat_last_error(), "nanochat_rl_step") != nullptr)
      << "rl_step: a zero num_passes sets the error";

  nanochat_model_free(reference);
  nanochat_model_free(actual);
}

// Tokenizer, encode/decode, the document loader, and EvalBpb.
void CheckTokenizerAndLoader(const char* parquet_path,
                             const char* tokenizer_path,
                             nanochat_model* model) {
  nanochat_tokenizer* tokenizer = nanochat_tokenizer_load(tokenizer_path);
  EXPECT_TRUE(tokenizer != nullptr) << "tokenizer: load returns a handle";
  if (tokenizer == nullptr) return;

  const int needed = nanochat_encode(tokenizer, "hello", nullptr, 0);
  EXPECT_TRUE(needed > 0) << "encode: reports a positive length";
  std::vector<int> ids(static_cast<std::size_t>(needed));
  EXPECT_TRUE(nanochat_encode(tokenizer, "hello", ids.data(), needed) == needed)
      << "encode: fills the buffer";

  const int text_bytes =
      nanochat_decode(tokenizer, ids.data(), needed, nullptr, 0);
  EXPECT_TRUE(text_bytes > 0) << "decode: reports a positive length";
  std::vector<char> text(static_cast<std::size_t>(text_bytes) + 1, '\0');
  EXPECT_TRUE(nanochat_decode(tokenizer, ids.data(), needed, text.data(),
                              text_bytes + 1) == text_bytes)
      << "decode: fills the buffer";

  const char* parquet[1] = {parquet_path};
  nanochat_loader* loader =
      nanochat_loader_create(parquet, 1, "text", tokenizer, /*batch=*/1,
                             /*seq=*/4, /*seed=*/7, /*tokenizer_threads=*/1,
                             /*document_buffer=*/16);
  EXPECT_TRUE(loader != nullptr) << "loader: create returns a handle";
  if (loader != nullptr) {
    if (model != nullptr) {
      const float bpb = nanochat_eval_bpb(model, loader, /*steps=*/1);
      EXPECT_TRUE(std::isfinite(bpb)) << "eval_bpb: finite";
    }
    std::vector<int> tokens(static_cast<std::size_t>(1 * 4));
    std::vector<int> targets(tokens.size());
    const int next =
        nanochat_loader_next(loader, tokens.data(), targets.data());
    EXPECT_TRUE(next >= 0) << "loader: next reports a batch or the end";
    EXPECT_TRUE(next <= 0 || targets[0] == tokens[1])
        << "loader: next shifts the targets";
    int vocab = 0;
    const std::uint8_t* bytes = nanochat_loader_token_bytes(loader, &vocab);
    EXPECT_TRUE(bytes != nullptr) << "loader: token bytes are available";
    EXPECT_TRUE(vocab > 0) << "loader: vocab is positive";
    nanochat_loader_free(loader);
  }

  nanochat_tokenizer_free(tokenizer);
}

}  // namespace

// The checkpoint container surface. One write call and one read call round-trip
// every storage dtype, the attribute block, and both sections, so a host tool
// can reach the layout without repeating it.
TEST(NanochatCapiTest, CheckpointContainer) {
  const char* name = nullptr;
  int32_t code = 0;
  int32_t size = 0;
  EXPECT_TRUE(nanochat_checkpoint_dtype(0, &name, &code, &size) ==
                  NANOCHAT_STATUS_OK &&
              name != nullptr && std::strcmp(name, "float32") == 0 &&
              code == 0 && size == 4)
      << "checkpoint dtype fp32";
  EXPECT_TRUE(nanochat_checkpoint_dtype(1, &name, &code, &size) ==
                  NANOCHAT_STATUS_OK &&
              name != nullptr && std::strcmp(name, "bfloat16") == 0 &&
              code == 1 && size == 2)
      << "checkpoint dtype bf16";
  EXPECT_TRUE(nanochat_checkpoint_dtype(2, &name, &code, &size) ==
                  NANOCHAT_STATUS_OK &&
              name != nullptr && std::strcmp(name, "int8") == 0 && code == 2 &&
              size == 1)
      << "checkpoint dtype int8";
  EXPECT_TRUE(nanochat_checkpoint_dtype(3, &name, &code, &size) ==
                  NANOCHAT_STATUS_OK &&
              name == nullptr)
      << "checkpoint dtype ends at the last entry";
  EXPECT_TRUE(nanochat_checkpoint_dtype(0, nullptr, &code, &size) ==
              NANOCHAT_STATUS_ERROR)
      << "checkpoint dtype rejects a null out pointer";

  const float weights[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::int64_t weight_shape[2] = {2, 3};
  const std::uint16_t bias_bits[2] = {0x3f80u, 0x4000u};  // 1.0 and 2.0
  const std::int64_t bias_shape[1] = {2};
  const std::uint8_t quantized[6] = {1, 2, 3, 4, 5, 6};
  const std::int64_t quantized_shape[2] = {2, 3};
  const float scale = 0.5f;
  const std::int64_t scale_shape[1] = {1};
  const float momentum[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  const std::int64_t momentum_shape[1] = {4};

  const nanochat_record scale_record = {
      "quant.scale", 0, 1, scale_shape, &scale, sizeof(scale), 0, nullptr};
  const nanochat_record parameters[3] = {
      {"weight", 0, 2, weight_shape, weights, sizeof(weights), 0, nullptr},
      {"bias", 1, 1, bias_shape, bias_bits, sizeof(bias_bits), 0, nullptr},
      {"quantized", 2, 2, quantized_shape, quantized, sizeof(quantized), 1,
       &scale_record},
  };
  const nanochat_record optimizer[1] = {
      {"adamw.lm_head.m", 0, 1, momentum_shape, momentum, sizeof(momentum), 0,
       nullptr},
  };

  const std::string path = TempPath("capi_container.ckpt");
  EXPECT_TRUE(nanochat_checkpoint_write(path.c_str(), parameters, 3, optimizer,
                                        1) == NANOCHAT_STATUS_OK)
      << "checkpoint write";

  nanochat_checkpoint* owner = nullptr;
  const nanochat_record* records = nullptr;
  int64_t record_count = 0;
  const nanochat_record* state = nullptr;
  int64_t state_count = 0;
  EXPECT_TRUE(nanochat_checkpoint_read(path.c_str(), &owner, &records,
                                       &record_count, &state,
                                       &state_count) == NANOCHAT_STATUS_OK)
      << "checkpoint read";
  EXPECT_TRUE(owner != nullptr) << "checkpoint owner";
  if (owner == nullptr) return;

  EXPECT_TRUE(record_count == 3) << "checkpoint parameter count";
  EXPECT_TRUE(state_count == 1) << "checkpoint optimizer count";

  const nanochat_record& weight = records[0];
  EXPECT_TRUE(weight.name != nullptr && std::strcmp(weight.name, "weight") == 0)
      << "checkpoint record name";
  EXPECT_TRUE(weight.dtype == 0) << "checkpoint record dtype";
  EXPECT_TRUE(weight.ndim == 2 && weight.dims != nullptr &&
              weight.dims[0] == 2 && weight.dims[1] == 3)
      << "checkpoint record shape";
  EXPECT_TRUE(weight.bytes == static_cast<std::int64_t>(sizeof(weights)) &&
              std::memcmp(weight.data, weights, sizeof(weights)) == 0)
      << "checkpoint record payload";
  EXPECT_TRUE(weight.attribute_count == 0)
      << "checkpoint record has no attribute";

  EXPECT_TRUE(records[1].dtype == 1 && records[1].bytes == 4)
      << "checkpoint bf16 dtype";

  const nanochat_record& quantized_record = records[2];
  EXPECT_TRUE(quantized_record.attribute_count == 1)
      << "checkpoint int8 attribute count";
  EXPECT_TRUE(quantized_record.attributes != nullptr)
      << "checkpoint attribute pointer";
  if (quantized_record.attributes != nullptr) {
    const nanochat_record& attribute = quantized_record.attributes[0];
    EXPECT_TRUE(attribute.name != nullptr &&
                std::strcmp(attribute.name, "quant.scale") == 0)
        << "checkpoint attribute name";
    EXPECT_TRUE(attribute.bytes == static_cast<std::int64_t>(sizeof(scale)) &&
                std::memcmp(attribute.data, &scale, sizeof(scale)) == 0)
        << "checkpoint attribute payload";
  }
  EXPECT_TRUE(state[0].name != nullptr &&
              std::strcmp(state[0].name, "adamw.lm_head.m") == 0)
      << "checkpoint optimizer record";
  nanochat_checkpoint_free(owner);
  nanochat_checkpoint_free(nullptr);
}

// A version 1 header with no metadata section is a hard error (design
// decision D7), so a file that stops after the version word fails instead of
// loading with a partial block. The version 1 layout itself loads, and
// `CheckCheckpointMetadata` covers it.
TEST(NanochatCapiTest, CheckpointRejectsTruncatedVersionOne) {
  const std::string path = TempPath("capi_container_bad.ckpt");
  std::FILE* file = std::fopen(path.c_str(), "wb");
  EXPECT_TRUE(file != nullptr) << "checkpoint bad file opens";
  if (file != nullptr) {
    const char bytes[16] = {'N', 'C', 'H', 'K', 'P', 'T', '0', '1',
                            1,   0,   0,   0,   0,   0,   0,   0};
    std::fwrite(bytes, 1, sizeof(bytes), file);
    std::fclose(file);
  }
  nanochat_checkpoint* owner = nullptr;
  const nanochat_record* records = nullptr;
  int64_t record_count = 0;
  const nanochat_record* state = nullptr;
  int64_t state_count = 0;
  EXPECT_TRUE(nanochat_checkpoint_read(path.c_str(), &owner, &records,
                                       &record_count, &state,
                                       &state_count) == NANOCHAT_STATUS_ERROR)
      << "checkpoint rejects a truncated version 1 header";
  EXPECT_TRUE(owner == nullptr) << "checkpoint version 1 leaves no owner";
  nanochat_checkpoint_free(owner);
}

// The metadata surface. A version 0 file reads as the defaults of
// `CheckpointMetadata`, so a caller needs no presence test; a version 1 file
// carries the block, and every field reaches the flat struct and the flat
// accessors. An unreadable path and a malformed file return the failure status
// without filling any field.
TEST(NanochatCapiTest, CheckpointMetadata) {
  // The default config object of `nanochat.config.v1`: one key per
  // `nanochat::Config` member, in the declaration order of
  // `include/nanochat/config.h`. A version 0 file reports it, because the block
  // it lacks reads as the member initializers.
  const char kDefaultConfigJson[] =
      "{\"num_layers\":12,\"num_heads\":6,\"num_kv_heads\":6,"
      "\"hidden_dim\":768,\"seq_len\":2048,\"vocab_size\":32768,"
      "\"padded_vocab_size\":32768,\"rope_base\":100000,"
      "\"window_pattern\":\"SSSL\",\"value_embedding\":true}";

  // A version 0 container: the magic, the version word 0, and an empty
  // parameter list. Nothing follows, and the parameter-only read stops at the
  // end of the file, so these 16 bytes are a complete version 0 file (section
  // 5, with no metadata section).
  const std::string v0_path = TempPath("capi_metadata_v0.ckpt");
  std::FILE* v0_file = std::fopen(v0_path.c_str(), "wb");
  EXPECT_TRUE(v0_file != nullptr) << "metadata v0: file opens";
  if (v0_file != nullptr) {
    const char bytes[16] = {'N', 'C', 'H', 'K', 'P', 'T', '0', '1',
                            0,   0,   0,   0,   0,   0,   0,   0};
    std::fwrite(bytes, 1, sizeof(bytes), v0_file);
    std::fclose(v0_file);
  }

  nanochat_checkpoint* owner = nullptr;
  nanochat_checkpoint_metadata metadata = {};
  EXPECT_TRUE(nanochat_checkpoint_metadata_read(
                  v0_path.c_str(), &owner, &metadata) == NANOCHAT_STATUS_OK)
      << "metadata v0: read succeeds";
  EXPECT_TRUE(owner != nullptr) << "metadata v0: owner is set";
  if (owner != nullptr) {
    EXPECT_TRUE(metadata.schema == 1)
        << "metadata v0: schema is the metadata schema";
    EXPECT_TRUE(metadata.stage == NANOCHAT_STAGE_BASE)
        << "metadata v0: stage defaults to base";
    EXPECT_TRUE(metadata.step == 0) << "metadata v0: step defaults to zero";
    EXPECT_TRUE(metadata.world_size == 1)
        << "metadata v0: world size defaults to one";
    EXPECT_TRUE(metadata.precision == NANOCHAT_PRECISION_FP32)
        << "metadata v0: precision defaults to fp32";
    EXPECT_TRUE(metadata.config_json != nullptr &&
                std::strcmp(metadata.config_json, kDefaultConfigJson) == 0)
        << "metadata v0: config is the default object";
    EXPECT_TRUE(metadata.tokenizer_id != nullptr &&
                metadata.tokenizer_id[0] == '\0')
        << "metadata v0: tokenizer id is empty";
    EXPECT_TRUE(metadata.git_revision != nullptr &&
                metadata.git_revision[0] == '\0')
        << "metadata v0: git revision is empty";
    EXPECT_TRUE(metadata.created_utc != nullptr &&
                metadata.created_utc[0] == '\0')
        << "metadata v0: created is empty";
    EXPECT_TRUE(metadata.notes == nullptr && metadata.note_count == 0)
        << "metadata v0: no notes";
    EXPECT_TRUE(nanochat_checkpoint_metadata_stage(&metadata) ==
                    NANOCHAT_STAGE_BASE &&
                nanochat_checkpoint_metadata_step(&metadata) == 0 &&
                nanochat_checkpoint_metadata_world_size(&metadata) == 1 &&
                nanochat_checkpoint_metadata_config_json(&metadata) ==
                    metadata.config_json)
        << "metadata v0: the getters agree";
  }
  nanochat_checkpoint_free(owner);

  // A version 1 file with non-default run facts. The C writer takes records
  // only, so the block is written through the host writer that owns it, and the
  // C surface is checked as the reader a binding uses.
  const std::string v1_path = TempPath("capi_metadata_v1.ckpt");
  nanochat::Checkpoint wrote;
  nanochat::CheckpointMetadata facts;
  facts.stage = nanochat::Stage::kSft;
  facts.step = 4294967296LL + 7;  // Above 2^32: the whole 64-bit range stays.
  facts.world_size = 8;
  facts.precision = nanochat::ComputePrecision::kBf16;
  facts.config.num_layers = 4;
  facts.config.num_heads = 2;
  facts.config.num_kv_heads = 1;
  facts.config.hidden_dim = 64;
  facts.config.seq_len = 512;
  facts.config.vocab_size = 256;
  facts.config.padded_vocab_size = 256;
  facts.config.rope_base = 10000.0f;
  facts.config.window_pattern = "SL";
  facts.config.value_embedding = false;
  facts.tokenizer_id = "nanochat-32k.nctoken";
  facts.git_revision = "0123456789abcdef";
  facts.created_utc = "2026-02-14T00:00:00Z";
  facts.notes = {"first run", "resumed from step 4194304"};
  wrote.set_metadata(facts);
  EXPECT_TRUE(wrote.Save(v1_path).ok()) << "metadata v1: write succeeds";

  owner = nullptr;
  nanochat_checkpoint_metadata read = {};
  EXPECT_TRUE(nanochat_checkpoint_metadata_read(v1_path.c_str(), &owner,
                                                &read) == NANOCHAT_STATUS_OK)
      << "metadata v1: read succeeds";
  EXPECT_TRUE(owner != nullptr) << "metadata v1: owner is set";
  if (owner != nullptr) {
    EXPECT_TRUE(read.schema == 1) << "metadata v1: schema";
    EXPECT_TRUE(read.stage == NANOCHAT_STAGE_SFT) << "metadata v1: stage";
    EXPECT_TRUE(read.step == static_cast<int64_t>(facts.step))
        << "metadata v1: step keeps the full 64-bit value";
    EXPECT_TRUE(read.world_size == 8) << "metadata v1: world size";
    EXPECT_TRUE(read.precision == NANOCHAT_PRECISION_BF16)
        << "metadata v1: precision";
    EXPECT_TRUE(read.config_json != nullptr &&
                std::strcmp(read.config_json,
                            "{\"num_layers\":4,\"num_heads\":2,"
                            "\"num_kv_heads\":1,\"hidden_dim\":64,"
                            "\"seq_len\":512,\"vocab_size\":256,"
                            "\"padded_vocab_size\":256,\"rope_base\":10000,"
                            "\"window_pattern\":\"SL\","
                            "\"value_embedding\":false}") == 0)
        << "metadata v1: config is the written config";
    EXPECT_TRUE(read.tokenizer_id != nullptr &&
                std::strcmp(read.tokenizer_id, "nanochat-32k.nctoken") == 0)
        << "metadata v1: tokenizer id";
    EXPECT_TRUE(read.git_revision != nullptr &&
                std::strcmp(read.git_revision, "0123456789abcdef") == 0)
        << "metadata v1: git revision";
    EXPECT_TRUE(read.created_utc != nullptr &&
                std::strcmp(read.created_utc, "2026-02-14T00:00:00Z") == 0)
        << "metadata v1: created";
    EXPECT_TRUE(read.note_count == 2) << "metadata v1: note count";
    EXPECT_TRUE(read.note_count == 2 && read.notes != nullptr &&
                std::strcmp(read.notes[0], "first run") == 0 &&
                std::strcmp(read.notes[1], "resumed from step 4194304") == 0)
        << "metadata v1: notes";
    EXPECT_TRUE(
        nanochat_checkpoint_metadata_stage(&read) == NANOCHAT_STAGE_SFT &&
        nanochat_checkpoint_metadata_step(&read) ==
            static_cast<int64_t>(facts.step) &&
        nanochat_checkpoint_metadata_world_size(&read) == 8 &&
        nanochat_checkpoint_metadata_config_json(&read) == read.config_json)
        << "metadata v1: the getters agree";
  }
  nanochat_checkpoint_free(owner);

  // The flat accessors are nil-safe, so a caller that mirrors only the scalars
  // needs no null test of its own.
  EXPECT_TRUE(nanochat_checkpoint_metadata_stage(nullptr) == 0 &&
              nanochat_checkpoint_metadata_step(nullptr) == 0 &&
              nanochat_checkpoint_metadata_world_size(nullptr) == 0 &&
              nanochat_checkpoint_metadata_config_json(nullptr) == nullptr)
      << "metadata getters accept a null block";

  // An unreadable path. The struct keeps every value it had, and no handle is
  // returned, so a caller cannot see a half-filled block (design decision D7).
  const std::string absent_path = TempPath("capi_metadata_absent.ckpt");
  nanochat_checkpoint* absent_owner = nullptr;
  nanochat_checkpoint_metadata absent = {};
  absent.schema = -1;
  absent.stage = -1;
  absent.step = -1;
  absent.world_size = -1;
  absent.precision = -1;
  absent.note_count = -1;
  EXPECT_TRUE(nanochat_checkpoint_metadata_read(absent_path.c_str(),
                                                &absent_owner, &absent) ==
              NANOCHAT_STATUS_ERROR)
      << "metadata: a missing file fails";
  EXPECT_TRUE(absent_owner == nullptr)
      << "metadata: a missing file leaves no owner";
  EXPECT_TRUE(absent.schema == -1 && absent.stage == -1 && absent.step == -1 &&
              absent.world_size == -1 && absent.precision == -1 &&
              absent.config_json == nullptr && absent.tokenizer_id == nullptr &&
              absent.note_count == -1)
      << "metadata: a missing file fills nothing";
  EXPECT_TRUE(std::strlen(nanochat_last_error()) > 0)
      << "metadata: a missing file names the failure";

  // A malformed file: the version 1 header with a metadata word count above the
  // 64 KiB block cap, which is a hard error before any word is read.
  const std::string malformed_path = TempPath("capi_metadata_malformed.ckpt");
  std::FILE* malformed_file = std::fopen(malformed_path.c_str(), "wb");
  EXPECT_TRUE(malformed_file != nullptr) << "metadata malformed: file opens";
  if (malformed_file != nullptr) {
    const char bytes[16] = {'N', 'C', 'H', 'K', 'P', 'T', '0',  '1',
                            1,   0,   0,   0,   0,   0,   0x10, 0x00};
    std::fwrite(bytes, 1, sizeof(bytes), malformed_file);
    std::fclose(malformed_file);
  }
  nanochat_checkpoint* malformed_owner = nullptr;
  nanochat_checkpoint_metadata malformed = {};
  malformed.stage = -1;
  malformed.step = -1;
  malformed.world_size = -1;
  malformed.precision = -1;
  malformed.note_count = -1;
  EXPECT_TRUE(nanochat_checkpoint_metadata_read(malformed_path.c_str(),
                                                &malformed_owner, &malformed) ==
              NANOCHAT_STATUS_ERROR)
      << "metadata: a malformed file fails";
  EXPECT_TRUE(malformed_owner == nullptr)
      << "metadata: a malformed file leaves no owner";
  EXPECT_TRUE(malformed.schema == 0 && malformed.stage == -1 &&
              malformed.step == -1 && malformed.world_size == -1 &&
              malformed.precision == -1 && malformed.config_json == nullptr &&
              malformed.tokenizer_id == nullptr && malformed.note_count == -1)
      << "metadata: a malformed file fills nothing";
  nanochat_checkpoint_free(malformed_owner);

  // A bad magic names the failure too: the metadata read never guesses a
  // layout for a legacy `NCMDL001` file.
  const std::string legacy_path = TempPath("capi_metadata_legacy.ckpt");
  std::FILE* legacy_file = std::fopen(legacy_path.c_str(), "wb");
  EXPECT_TRUE(legacy_file != nullptr) << "metadata legacy: file opens";
  if (legacy_file != nullptr) {
    const char bytes[16] = {'N', 'C', 'M', 'D', 'L', '0', '0', '1',
                            0,   0,   0,   0,   0,   0,   0,   0};
    std::fwrite(bytes, 1, sizeof(bytes), legacy_file);
    std::fclose(legacy_file);
  }
  nanochat_checkpoint* legacy_owner = nullptr;
  nanochat_checkpoint_metadata legacy = {};
  EXPECT_TRUE(nanochat_checkpoint_metadata_read(legacy_path.c_str(),
                                                &legacy_owner, &legacy) ==
              NANOCHAT_STATUS_ERROR)
      << "metadata: a legacy model file fails";
  EXPECT_TRUE(legacy_owner == nullptr)
      << "metadata: a legacy model file leaves no owner";
  nanochat_checkpoint_free(legacy_owner);
}

TEST(NanochatCapiTest, Harness) {
  ASSERT_GE(nanochat::TestArguments().size(), 2u)
      << "the target names 2 fixture(s)";

  nanochat_model* model = CheckModel();
  if (model != nullptr) {
    CheckTokenizerAndLoader(nanochat::TestArguments()[0].c_str(),
                            nanochat::TestArguments()[1].c_str(), model);
    nanochat_model_free(model);
  } else {
    CheckTokenizerAndLoader(nanochat::TestArguments()[0].c_str(),
                            nanochat::TestArguments()[1].c_str(), nullptr);
  }
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
