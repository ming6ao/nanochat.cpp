// tests/rl_trace_test.cc -- the compact RL trace comparison gate.
//
// Compares the selected backend against the committed CPU reference fixture
// `tests/data/rl_trace.bin`. Discrete records (configuration, prompts, ids,
// tokens, shifted targets, valid-target counts, divisors) compare byte for
// byte. The bounded means (loss, gradient norm, parameter L2, advantages)
// compare through a measured relative bound.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gtest/gtest.h"
#include "tests/numerics_trace.h"
#include "tests/oracle_fixture.h"
#include "tests/rl_trace.h"
#include "tests/test_main.h"

namespace {

using nanochat::numerics::Record;
using nanochat::oracle::Fixture;
using nanochat::oracle::Tensor;
using nanochat::rltrace::RunRlTrace;
using nanochat::rltrace::TraceConfig;

// The measured worst difference between the CPU reference and the emulated
// device sources at the small RL shape is 5.66e-7 absolute and 2.96e-6
// relative. The bound keeps more than a factor of three on both measurements.
constexpr double kMeanAtol = 2e-6;
constexpr double kMeanRtol = 1e-5;

std::string LocateFixture() {
  const std::vector<std::string>& args = nanochat::TestArguments();
  if (!args.empty()) return args[0];
  const char* src = std::getenv("TEST_SRCDIR");
  const char* workspace = std::getenv("TEST_WORKSPACE");
  if (src != nullptr) {
    const std::string base(src);
    if (workspace != nullptr) {
      const std::string candidate =
          base + "/" + workspace + "/data/rl_trace.bin";
      std::ifstream in(candidate, std::ios::binary);
      if (in.good()) return candidate;
    }
    const std::string candidate = base + "/_main/data/rl_trace.bin";
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  std::ifstream local("tests/data/rl_trace.bin", std::ios::binary);
  if (local.good()) return "tests/data/rl_trace.bin";
  throw std::runtime_error("cannot find tests/data/rl_trace.bin");
}

bool IsBoundedMean(const std::string& name) {
  return name.find("/loss") != std::string::npos ||
         name.find("/grad_norm") != std::string::npos ||
         name.find("/param_l2/") != std::string::npos ||
         name.find("/advantages") != std::string::npos;
}

std::vector<float> FloatsOf(const std::vector<std::uint8_t>& bytes) {
  if (bytes.size() % sizeof(float) != 0) return {};
  std::vector<float> out(bytes.size() / sizeof(float));
  if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

}  // namespace

TEST(RlTraceTest, MatchesGolden) {
  const std::string path = LocateFixture();
  const Fixture golden = Fixture::Load(path);
  nanochat::rltrace::Stats stats;
  const std::vector<Record> got = RunRlTrace(TraceConfig(), &stats);
  const std::vector<std::string>& names = golden.names();
  ASSERT_EQ(got.size(), names.size()) << "record count differs from golden";
  ASSERT_EQ(static_cast<int>(got.size()), stats.records);

  int checked = 0;
  double max_mean_diff = 0.0;
  double max_mean_rel = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const Record& record = got[i];
    const Tensor& want = golden.Get(record.name);
    ASSERT_EQ(record.name, names[i]) << "record order differs at " << i;
    ASSERT_EQ(record.shape.size(), 1u) << record.name;
    ASSERT_EQ(record.shape[0], want.numel()) << record.name;
    const bool bounded = IsBoundedMean(record.name);
    if (bounded) {
      const std::vector<float> got_values = FloatsOf(record.payload);
      ASSERT_EQ(got_values.size(), static_cast<std::size_t>(want.numel()))
          << record.name;
      const float* want_values = reinterpret_cast<const float*>(want.data);
      for (std::size_t e = 0; e < got_values.size(); ++e) {
        const double diff = std::fabs(static_cast<double>(got_values[e]) -
                                      static_cast<double>(want_values[e]));
        const double limit =
            kMeanAtol +
            kMeanRtol * std::fabs(static_cast<double>(want_values[e]));
        EXPECT_TRUE(std::isfinite(got_values[e]) && diff <= limit)
            << record.name << " element " << e << ": got " << got_values[e]
            << " want " << want_values[e] << " diff " << diff << " limit "
            << limit;
        max_mean_diff = std::max(max_mean_diff, diff);
        max_mean_rel =
            std::max(max_mean_rel,
                     std::fabs(static_cast<double>(want_values[e])) > 0.0
                         ? diff / std::fabs(static_cast<double>(want_values[e]))
                         : diff);
        if (diff > limit) return;
      }
    } else {
      EXPECT_EQ(record.payload.size(), static_cast<std::size_t>(want.bytes))
          << record.name;
      EXPECT_EQ(
          std::memcmp(record.payload.data(), want.data, record.payload.size()),
          0)
          << record.name << " differs from the golden";
    }
    ++checked;
  }
  EXPECT_EQ(checked, static_cast<int>(got.size()));

  // The SFT phase uses the same next-token shift over its supervised second
  // half: targets outside that span stay -1 and weights are one only there.
  {
    const int32_t sft_valid = golden.Get("sft/valid_targets").scalar_int();
    EXPECT_EQ(sft_valid, nanochat::rltrace::kNumPrompts *
                             (nanochat::rltrace::kRowLen / 2));
    const Tensor& tokens = golden.Get("sft/tokens");
    const Tensor& targets = golden.Get("sft/targets");
    const int* token_data = reinterpret_cast<const int*>(tokens.i32());
    const int* target_data = reinterpret_cast<const int*>(targets.i32());
    const int seq = nanochat::rltrace::kRowLen;
    for (int row = 0; row < nanochat::rltrace::kNumPrompts; ++row) {
      for (int p = 0; p < seq; ++p) {
        const int index = row * seq + p;
        const bool supervised = p + 1 < seq && p + 1 >= seq / 2;
        const int want = supervised ? token_data[index + 1] : -1;
        EXPECT_EQ(target_data[index], want)
            << "SFT trace target at row " << row << " position " << p;
      }
    }
  }

  // The recorded layout pins the shifted rule. The first sampled target sits
  // at prompt_len - 1, the prompt targets stay -1, and there is one target per
  // sampled token.
  const int32_t valid = golden.Get("rl/step/1/valid_targets").scalar_int();
  EXPECT_EQ(valid, nanochat::rltrace::kValidTargets);
  const int64_t divisor = golden.Get("rl/step/1/divisor").scalar_int();
  EXPECT_EQ(divisor, nanochat::rltrace::kDivisor);

  // The golden target vector carries the next-token rule: at the last prompt
  // position the target is the first sampled token, prompt positions stay -1,
  // and the final position has no target.
  {
    const Tensor& tokens = golden.Get("rl/step/1/tokens");
    const Tensor& targets = golden.Get("rl/step/1/targets");
    const int* token_data = reinterpret_cast<const int*>(tokens.i32());
    const int* target_data = reinterpret_cast<const int*>(targets.i32());
    const int seq = nanochat::rltrace::kRowLen;
    for (int row = 0; row < nanochat::rltrace::kNumPrompts; ++row) {
      for (int p = 0; p < seq; ++p) {
        const int index = row * seq + p;
        const int want = (p + 1 < seq && p + 1 >= nanochat::rltrace::kPromptLen)
                             ? token_data[index + 1]
                             : -1;
        EXPECT_EQ(target_data[index], want)
            << "RL trace target at row " << row << " position " << p;
      }
    }
  }
  std::printf(
      "rl_trace: compared %d records, loss %.6g grad_norm %.6g, "
      "bounded mean max diff %.3g rel %.3g\n",
      checked, static_cast<double>(stats.loss),
      static_cast<double>(stats.grad_norm), max_mean_diff, max_mean_rel);
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
