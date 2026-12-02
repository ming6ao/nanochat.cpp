// The model factory's three-state selector (docs/model.md#public-api).
//
// The two public `Model::Create` overloads differ in one way: `Create(config)`
// reads no spec at all, and `Create(config, spec_name)` reads one, where a null
// name still selects the built-in default spec. Both are one-line wrappers of
// `CreateTrainModel`, so the three states are spelled by `SpecSource` instead
// of by a nullable name. This test holds that distinction down: the plan-less
// path builds a model with no plan, and the named path with a null name reads
// the default spec and therefore rejects a `Config` that spec does not derive.
//
// The success case of the named path is not checked here. The default spec
// derives `Config`'s own defaults (12 blocks, 768 hidden, 32768 padded vocab),
// which allocates about 1.1 GB of parameters - over the `t0-cpu` memory budget
// and pointless for a selector check. The cheap half is the interesting one:
// the same `Config` is accepted by one source and rejected by the other, which
// is what a collapsed selector would get wrong. CPU only.

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/model.h"
#include "nanochat/plan.h"
#include "src/graph/model_impl.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Config;
using nanochat::Model;
using nanochat::TrainModel;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

void ExpectContains(const std::string& text, const std::string& needle,
                    const std::string& what) {
  EXPECT_NE(text.find(needle), std::string::npos)
      << what + ": \"" + text + "\" does not contain \"" + needle + "\"";
}

// The tiny architecture the other `src/` tests build: cheap to allocate.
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

// `SpecSource::kConfigOnly`: no spec is read, so the model is built and its
// plan is plan-less - no choices, no spec name, and no log line.
TEST(ModelFactoryTest, TheConfigOnlySourceIsPlanLess) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(config);
  ASSERT_THAT(created, IsOk());
  const std::unique_ptr<Model>& model = *created;
  const auto* train = dynamic_cast<const TrainModel*>(model.get());
  ASSERT_NE(train, nullptr)
      << "the config-only source did not build a TrainModel";
  EXPECT_TRUE(!train->plan().ok)
      << "the config-only plan is not ok (it is plan-less)";
  EXPECT_TRUE(train->plan().spec_name.empty())
      << "the config-only plan names no spec";
  EXPECT_TRUE(train->plan().choices.empty())
      << "the config-only plan has no composition choices";
  EXPECT_TRUE(train->plan().gaps.empty())
      << "the config-only plan lists no gaps";
  // The block list comes from the `Config` alone, and it is the one the
  // window pattern and the value-embedding flag imply.
  EXPECT_TRUE(train->spec().blocks.size() ==
              static_cast<std::size_t>(config.num_layers))
      << "the config-only spec has one block per layer";
  EXPECT_TRUE(train->spec().name == "config")
      << "the config-only spec is named after its source";
}

// `SpecSource::kByName` with a null name: the default spec is read, so a tiny
// `Config` that the default spec does not derive is rejected with the
// disagreement, not accepted as the plan-less path would accept it.
TEST(ModelFactoryTest, ANullNameStillReadsTheDefaultSpec) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> created =
      Model::Create(config, nullptr);
  EXPECT_TRUE(!created.ok())
      << "a null name did not select a spec to disagree with";
  const std::string error(created.status().message());
  ExpectContains(error, "spec \"default\" disagrees with the given Config",
                 "the null-name rejection names the default spec");
  ExpectContains(error, "the spec derives a Config whose num_layers is 12",
                 "the null-name rejection names the first differing field");
}

// `SpecSource::kByName` with an unknown name: the selector reads a file, and a
// name with no `models/<name>/spec.json` says so.
TEST(ModelFactoryTest, AnUnknownNameReportsTheMissingSpec) {
  const Config config = TinyConfig();
  absl::StatusOr<std::unique_ptr<Model>> created =
      Model::Create(config, "no-such-model-package");
  EXPECT_TRUE(!created.ok()) << "an unknown spec name built a model";
  const std::string error(created.status().message());
  ExpectContains(error, "models/no-such-model-package/spec.json",
                 "the unknown-name rejection names the path it read");
}

// The shared validation runs first and is the same for both sources: an
// invalid `Config` is rejected by `Config::Validate` before any spec is read,
// so the named source does not report the missing file.
TEST(ModelFactoryTest, BothSourcesShareTheValidation) {
  Config config = TinyConfig();
  config.num_layers = 0;
  const std::string expected =
      "model dimensions and vocabulary sizes must be positive";

  absl::StatusOr<std::unique_ptr<Model>> config_only = Model::Create(config);
  EXPECT_TRUE(!config_only.ok()) << "an invalid Config built a model";
  const std::string config_only_error(config_only.status().message());
  EXPECT_TRUE(config_only_error == expected)
      << Format("the config-only rejection is \"%s\", not \"%s\"",
                config_only_error.c_str(), expected.c_str());

  absl::StatusOr<std::unique_ptr<Model>> by_name =
      Model::Create(config, "no-such-model-package");
  EXPECT_TRUE(!by_name.ok()) << "an invalid Config built a by-name model";
  const std::string by_name_error(by_name.status().message());
  EXPECT_TRUE(by_name_error == expected)
      << Format("the by-name rejection is \"%s\", not \"%s\"",
                by_name_error.c_str(), expected.c_str());
}

}  // namespace

TEST(ModelFactoryTest, Harness) { std::printf("model_factory: ok\n"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
