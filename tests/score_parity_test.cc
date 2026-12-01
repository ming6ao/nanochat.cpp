// tests/score_parity_test.cc -- the CORE scoring-parity gate.
//
// Reads the synthetic CORE fixture produced by
// `tools/dump_fixtures.py eval` and runs the real `score_main` binary on
// it, then compares `score_main`'s result fixture against the PyTorch reference
// recorded in the same file:
//
//  * per-position NLL (`result/nll`) within an fp32 tolerance;
//  * per-position argmax (`result/argmax`) exactly;
//  * the focused logits (`result/focus_logits`) after applying the model's
//     logit softcap, since `ScoreBatch` returns the raw pre-softcap values.
//
// The fixture carries the model configuration and every parameter, so the test
// rebuilds the reference model, writes a checkpoint, and feeds both to
// `score_main`. The committed fixture is hermetic: it needs no network, no
// `eval_bundle.zip`, and no tokenizer. Its input covers the three CORE
// candidate-span shapes (multiple_choice, schema, language_modeling) plus a
// categorical focus set, which the test asserts before comparing the scores.
//
// `score_main` is launched as a subprocess from the runfiles tree, so this test
// exercises the binary's fixture input/output, not just `ScoreBatch`.

#include <sys/wait.h>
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

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "src/harness/train.h"
#include "tests/oracle_fixture.h"
#include "tests/param_stage.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Checkpointer;
using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::Model;
using nanochat::ParamView;
using nanochat::oracle::Fixture;
using nanochat::oracle::Tensor;

// fp32 roundoff between the reference and the CPU backend is ~1e-8 for this
// tiny graph; 1e-4 leaves ample headroom without hiding a real divergence.
//
// A bf16 build compares this fp32 golden through a cross-precision band, which
// is the scheme `//tests:train_parity_test` already uses. The tolerance
// multiplies `1 + |want|`, so the quantity the measurement states is the worst
// `|got - want| / (1 + |want|)`. The measured bf16 maxima are `0.00268` on the
// per-position negative log-likelihood and `0.0068` on the focused logits, and
// the bound is twice the larger. Every run prints both.
constexpr double kFp32Tolerance = 1e-4;
constexpr double kBf16Tolerance = 0.015;

// The most positions whose argmax may move in a low-precision build. The
// committed bf16 run moves none, so a broad drift fails.
constexpr int kArgmaxMoveBudget = 8;

inline double Tolerance() {
  return nanochat::testutil::kFp32Compute ? kFp32Tolerance : kBf16Tolerance;
}

double g_max_nll_ratio = 0.0;
double g_max_logit_ratio = 0.0;
int g_argmax_moves = 0;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

// The largest `|got - want| / (1 + |want|)` of one run: the quantity the
// tolerance multiplies. A bound twice this value holds every element.
void CheckClosed(double got, double want, const std::string& what,
                 double* worst_ratio) {
  const double closed = Tolerance() * (1.0 + std::fabs(want));
  const double difference = std::fabs(got - want);
  const double ratio = difference / (1.0 + std::fabs(want));
  *worst_ratio = std::max(*worst_ratio, ratio);
  EXPECT_LE(difference, closed)
      << Format("%s: got %.9g want %.9g", what.c_str(), got, want);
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
  config.window_pattern =
      std::string(pattern.data, pattern.data + pattern.numel());
  return config;
}

// Loads `param/<name>` into every model parameter. The names match PyTorch's
// `named_parameters()` (proven by the oracle test), so the mapping is direct.
void LoadParameters(const Fixture& fixture, Model* model) {
  for (const ParamView& view : model->params()) {
    const std::string record = std::string("param/") + view.name;
    ASSERT_TRUE(fixture.Has(record))
        << "fixture is missing parameter record '" + record + "'";
    const Tensor& source = fixture.Get(record);
    ASSERT_EQ(source.numel(), view.count)
        << Format("parameter '%s' count mismatch: model %lld fixture %lld",
                  view.name, static_cast<long long>(view.count),
                  static_cast<long long>(source.numel()));
    std::vector<float> host(static_cast<std::size_t>(view.count));
    for (std::int64_t i = 0; i < view.count; ++i) {
      host[static_cast<std::size_t>(i)] = source.f32()[i];
    }
    nanochat::testutil::StageParameter(view, host.data());
  }
  // The write landed in the fp32 master, so rebuild every compute copy.
  model->SyncCompute();
}

std::vector<int> ReadInts(const Tensor& tensor) {
  const std::int32_t* data = tensor.i32();
  return std::vector<int>(data, data + tensor.numel());
}

std::string Getenv(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : std::string();
}

// Locates `tests/data/models/nanochat-default/core_eval.bin` in the runfiles
// tree, then relative to the source tree for a manual run.
std::string LocateFixture() {
  std::vector<std::string> candidates;
  const std::vector<std::string>& arguments = nanochat::TestArguments();
  if (!arguments.empty()) candidates.emplace_back(arguments[0]);
  const std::string src_dir = Getenv("TEST_SRCDIR");
  const std::string workspace = Getenv("TEST_WORKSPACE");
  if (!src_dir.empty()) {
    if (!workspace.empty()) {
      candidates.push_back(src_dir + "/" + workspace +
                           "/tests/data/models/nanochat-default/core_eval.bin");
    }
    candidates.push_back(
        src_dir + "/_main/tests/data/models/nanochat-default/core_eval.bin");
  }
  candidates.emplace_back("tests/data/models/nanochat-default/core_eval.bin");
  candidates.emplace_back(
      "../tests/data/models/nanochat-default/core_eval.bin");
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error(
      "score fixture not found; pass "
      "tests/data/models/nanochat-default/core_eval.bin as argv[1]");
}

// Locates the stage binary next to the test in the runfiles tree. The
// `//src:nanochat_cli` data dependency is what puts it there.
std::string LocateScoreMain() {
  std::vector<std::string> candidates;
  const std::string override = Getenv("NANOCHAT_SCORE_MAIN");
  if (!override.empty()) candidates.push_back(override);
  const std::string src_dir = Getenv("TEST_SRCDIR");
  const std::string workspace = Getenv("TEST_WORKSPACE");
  if (!src_dir.empty()) {
    if (!workspace.empty()) {
      candidates.push_back(src_dir + "/" + workspace + "/src/nanochat_cli");
    }
    candidates.push_back(src_dir + "/_main/src/nanochat_cli");
  }
  candidates.emplace_back("bazel-bin/src/nanochat_cli");
  candidates.emplace_back("../bazel-bin/src/nanochat_cli");
  for (const std::string& candidate : candidates) {
    std::ifstream in(candidate, std::ios::binary);
    if (in.good()) return candidate;
  }
  throw std::runtime_error(
      "nanochat_cli not found in the runfiles tree; add //src:nanochat_cli to "
      "the test data or set NANOCHAT_SCORE_MAIN");
}

std::string ShellQuote(const std::string& text) {
  std::string quoted = "'";
  for (char c : text) {
    if (c == '\'') {
      quoted += "'\\''";
    } else {
      quoted += c;
    }
  }
  quoted += "'";
  return quoted;
}

std::string TempDir() {
  const std::string dir = Getenv("TEST_TMPDIR");
  return dir.empty() ? std::string("/tmp") : dir;
}

// The candidate spans recorded by the dumper. The CORE reduction scores
// prediction positions `[start - 1, end - 1)`; the test asserts the three
// shapes are present and that every span is well formed.
struct Span {
  int start = 0;
  int end = 0;
  int length = 0;
};

std::vector<Span> ReadSpans(const Fixture& fixture, int batch) {
  const std::vector<int> spans = ReadInts(fixture.Get("input/spans"));
  const std::vector<int> lengths = ReadInts(fixture.Get("input/lengths"));
  std::vector<Span> out(static_cast<std::size_t>(batch));
  for (int b = 0; b < batch; ++b) {
    out[static_cast<std::size_t>(b)].start = spans[2 * b];
    out[static_cast<std::size_t>(b)].end = spans[2 * b + 1];
    out[static_cast<std::size_t>(b)].length = lengths[b];
  }
  return out;
}

void CheckSpanShapes(const Fixture& fixture, int batch) {
  ASSERT_GE(batch, 5) << Format(
      "the fixture has %d rows, expected the three span shapes", batch);
  const std::vector<Span> spans = ReadSpans(fixture, batch);
  for (int b = 0; b < batch; ++b) {
    const Span& span = spans[static_cast<std::size_t>(b)];
    EXPECT_FALSE(span.start < 0 || span.start > span.end ||
                 span.end > span.length)
        << Format("row %d has an invalid span [%d, %d) over length %d", b,
                  span.start, span.end, span.length);
    EXPECT_FALSE(span.start != span.end && span.start < 1)
        << Format("row %d has a non-empty span starting before token 1", b);
  }
  // multiple_choice: a shared prefix (equal starts), different continuations.
  EXPECT_FALSE(
      !(spans[0].start == spans[1].start && spans[0].end != spans[1].end))
      << "rows 0-1 do not have the multiple_choice shape";
  // schema: a shared suffix, so the candidate spans have equal length while
  // the contexts (and therefore the ends) differ.
  EXPECT_FALSE(
      !((spans[2].end - spans[2].start) == (spans[3].end - spans[3].start) &&
        spans[2].end != spans[3].end))
      << "rows 2-3 do not have the schema shape";
  // language_modeling: the prompt alone is a strict prefix of the prompt with
  // the continuation.
  EXPECT_TRUE((spans[4].start < spans[4].end))
      << "row 4 does not have the language_modeling shape";
  const std::vector<int> focus_positions =
      ReadInts(fixture.Get("input/focus_positions"));
  int focused = 0;
  for (int position : focus_positions) {
    if (position >= 0) ++focused;
  }
  EXPECT_NE(focused, 0) << "the fixture carries no focus request";
}

// `score_main` returns raw pre-softcap logits; the reference stores the
// post-softcap values the model produces, so reapply the monotonic softcap.
float ApplySoftcap(float raw, float cap) { return cap * std::tanh(raw / cap); }

void CompareResults(const Fixture& reference, const Fixture& actual,
                    float softcap, int batch, int seq) {
  const Tensor& want_nll = reference.Get("result/nll");
  const Tensor& got_nll = actual.Get("result/nll");
  const Tensor& want_argmax = reference.Get("result/argmax");
  const Tensor& got_argmax = actual.Get("result/argmax");
  ASSERT_FALSE(got_nll.numel() != want_nll.numel() ||
               got_argmax.numel() != want_argmax.numel())
      << "score_main wrote a result of the wrong shape";
  for (std::int64_t i = 0; i < want_nll.numel(); ++i) {
    const int row = static_cast<int>(i / seq);
    const int position = static_cast<int>(i % seq);
    CheckClosed(got_nll.f32()[i], want_nll.f32()[i],
                Format("nll row %d position %d", row, position),
                &g_max_nll_ratio);
    if (got_argmax.i32()[i] != want_argmax.i32()[i]) {
      ++g_argmax_moves;
      if (nanochat::testutil::kFp32Compute) {
        EXPECT_EQ(got_argmax.i32()[i], want_argmax.i32()[i])
            << Format("argmax row %d position %d: got %d want %d", row,
                      position, got_argmax.i32()[i], want_argmax.i32()[i]);
      }
    }
  }

  const Tensor& want_offsets = reference.Get("result/focus_offsets");
  const Tensor& got_offsets = actual.Get("result/focus_offsets");
  ASSERT_EQ(got_offsets.numel(), want_offsets.numel())
      << "score_main wrote the wrong number of focus offsets";
  for (std::int64_t i = 0; i < want_offsets.numel(); ++i) {
    EXPECT_EQ(got_offsets.i32()[i], want_offsets.i32()[i]) << Format(
        "focus offset %lld: got %d want %d", static_cast<long long>(i),
        got_offsets.i32()[i], want_offsets.i32()[i]);
  }

  const Tensor& want_logits = reference.Get("result/focus_logits");
  const Tensor& got_logits = actual.Get("result/focus_logits");
  ASSERT_EQ(got_logits.numel(), want_logits.numel())
      << "score_main wrote the wrong number of focused logits";
  for (std::int64_t i = 0; i < want_logits.numel(); ++i) {
    const double got = ApplySoftcap(got_logits.f32()[i], softcap);
    CheckClosed(got, want_logits.f32()[i],
                Format("focus logit %lld", static_cast<long long>(i)),
                &g_max_logit_ratio);
  }
  (void)batch;
}

void RunParity(const std::string& fixture_path) {
  const Fixture fixture = Fixture::Load(fixture_path);
  const int batch = static_cast<int>(fixture.Get("config/batch").scalar_int());
  const int seq = static_cast<int>(fixture.Get("config/seq").scalar_int());
  const float softcap = fixture.Get("config/softcap").scalar_f32();
  if (fixture.Get("config/version").scalar_int() != 1) {
    throw std::runtime_error("unsupported score-parity fixture version");
  }
  if (batch <= 0 || seq <= 0) {
    throw std::runtime_error("the fixture has no usable batch or seq");
  }

  CheckSpanShapes(fixture, batch);

  const Config config = ConfigFromFixture(fixture);
  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  if (model == nullptr) {
    throw std::runtime_error("cannot create the model");
  }
  LoadParameters(fixture, model.get());

  const std::string checkpoint = TempDir() + "/core_eval.ckpt";
  const absl::Status saved = Checkpointer::SaveModel(*model, checkpoint);
  if (!saved.ok()) {
    throw std::runtime_error("cannot write the temporary checkpoint: " +
                             std::string(saved.message()));
  }

  const std::string out_path = TempDir() + "/core_eval_result.bin";
  const std::string binary = LocateScoreMain();
  // One binary runs every stage, so the subcommand names this one.
  std::string command =
      ShellQuote(binary) + " score --fixture " + ShellQuote(fixture_path) +
      " --out " + ShellQuote(out_path) + " --model " + ShellQuote(checkpoint) +
      " --layers " + std::to_string(config.num_layers) + " --heads " +
      std::to_string(config.num_heads) + " --kv-heads " +
      std::to_string(config.num_kv_heads) + " --hidden " +
      std::to_string(config.hidden_dim) + " --seq " +
      std::to_string(config.seq_len) + " --vocab " +
      std::to_string(config.vocab_size) + " --padded-vocab " +
      std::to_string(config.padded_vocab_size) + " --window-pattern " +
      ShellQuote(config.window_pattern);
  const int status = std::system(command.c_str());
  ASSERT_FALSE(status == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      << "nanochat_cli score did not run successfully (exit " +
             std::to_string(status) + ")";

  const Fixture actual = Fixture::Load(out_path);
  CompareResults(fixture, actual, softcap, batch, seq);
  std::printf("score_parity: matched %d x %d reference positions\n", batch,
              seq);
  std::printf(
      "score_parity: max nll ratio %.3g, max focused-logit ratio %.3g, "
      "argmax moves %d\n",
      g_max_nll_ratio, g_max_logit_ratio, g_argmax_moves);
  if (!nanochat::testutil::kFp32Compute) {
    EXPECT_LE(g_argmax_moves, kArgmaxMoveBudget)
        << "the argmax moved in more positions than the budget allows";
  }
}

}  // namespace

TEST(ScoreParityTest, Harness) {
  // No skip: a low-precision build compares this fp32 golden through the
  // band above, which is the scheme `tests/param_stage.h` states.
  const absl::Status gate1 =
      nanochat::RunCatching([&] { RunParity(LocateFixture()); });
  ASSERT_THAT(gate1, IsOk());
  std::printf("score_parity: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
