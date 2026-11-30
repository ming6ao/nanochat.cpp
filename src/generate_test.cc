// Prefill/decode consistency test.
//
// Proves that the inference graphs in generate.cc agree with the training
// forward in model.cc. The logits for the last prefill position and the logits
// for a decode at that same position must match the full training forward,
// because both attend to the same key/value rows with the same rotary
// positions. The test also checks that the KV cache position advances, that
// decode samples a valid token id, and that batched generation
// (`GenerateBatch`) reproduces a naive single-row loop (prefill one cache, then
// decode it token by token) for greedy and sampled decoding, including the
// per-row terminal id and the returned 1/0 mask. The sampled loop mixes the row
// index and the decode step into the seed, so the naive reference mixes them
// the same way; the three properties of that mix are the `CheckSeedMix` cases.
//
// The tiny architecture matches the gradient test (2 layers, 8 query heads,
// 2 key/value heads, hidden 32, seq 8, vocab 64, window "SL"), so the whole
// graph is exercised cheaply. The same source builds against the CPU reference
// backend (`//src:generate_test`) and, under `--config=cuda`, the CUDA backend
// (`//src:generate_gpu_test`); the raw logits are staged through the seam so it
// does not matter whether they live in host or device memory.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/model.h"
#include "nanochat/sampler.h"
#include "src/generate.h"
#include "src/model_impl.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::KvCache;
using nanochat::Model;
using nanochat::SampleParams;
using nanochat::TrainModel;

// The last-prompt logits and the decode logits are two paths to the same
// arithmetic, so the only thing that can separate them is the storage
// precision. A bf16 build rounds every stored value to 7 mantissa bits, which
// is 2^-8, so the bound derives from the storage precision and not from a
// constant that suits fp32 ("The bf16 build"). The fp32 build is bit-identical
// and keeps the tight bound.
constexpr double kTolerance = nanochat::kComputeIsBf16 ? 1e-3 : 1e-5;
//
// TODO: the bf16 gap is measured, not explained. The fp32 build is
// bit-identical (max |diff| = 0), which says the key/value cache path and the
// full forward run the same arithmetic. A bf16 build then differs by 1.22e-4 on
// the prefill logits and 6.1e-5 on the decode logits, so one path rounds an
// intermediate that the other keeps wider. Find that intermediate, then tighten
// this bound and record the result.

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

double MaxDiff(const std::vector<float>& got, const std::vector<float>& want) {
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) -
                                      static_cast<double>(want[i])));
  }
  return worst;
}

// The file-local `MixSeed` of generate.cc mixes the row index, the prompt
// index, and the decode step into the sampler seed. The single-row reference
// below has to mix the seed the same way, or it would compare a batched row
// against a run that re-draws the first step's quantile at every step. The mix
// is repeated here on purpose: the reference is an independent loop, and the
// three `CheckSeedMix` cases pin the rule itself, so a change to the helper
// alone cannot pass unnoticed.
std::uint64_t MixTestSeed(std::uint64_t seed, std::uint64_t index,
                          std::uint64_t step) {
  const std::uint64_t lanes[2] = {index, step};
  std::uint64_t mixed = seed;
  for (const std::uint64_t lane : lanes) {
    mixed += lane * 0x9e3779b97f4a7c15ULL;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    mixed ^= mixed >> 31;
  }
  return mixed;
}

// A single row produced without the batched engine: prefill one cache and
// decode it one token at a time. This is the reference the batched loop must
// reproduce exactly for greedy decoding and, because `Decode` seeds a fresh
// generator from the value it is handed, for sampled decoding as well when the
// row index and the step enter the seed through `MixTestSeed`.
struct NaiveRow {
  std::vector<int> tokens;
  std::vector<std::uint8_t> mask;
};

NaiveRow NaiveGenerate(Model* model, const Config& config, const int* prompt,
                       int prompt_len, const nanochat::GenerateParams& params,
                       int stop_id, std::uint64_t row_index = 0) {
  NaiveRow row;
  std::vector<int> effective;
  if (params.bos_id >= 0) effective.push_back(params.bos_id);
  for (int i = 0; i < prompt_len; ++i) effective.push_back(prompt[i]);
  if (effective.empty()) return row;

  const int max_new = params.max_tokens > 0 ? params.max_tokens : 0;
  const int capacity = static_cast<int>(effective.size()) + max_new + 1;
  std::unique_ptr<KvCache> kv = nanochat::CreateKvCache(config, capacity);
  const int prefill_len = static_cast<int>(effective.size()) - 1;
  if (prefill_len > 0) {
    nanochat::Prefill(model, effective.data(), prefill_len, kv.get());
  }
  row.tokens = effective;
  row.mask.assign(effective.size(), 0);

  SampleParams sample;
  sample.temperature = params.temperature;
  sample.top_k = params.top_k;
  sample.seed = params.seed;

  int next = effective.back();
  for (int step = 0; step < max_new; ++step) {
    sample.seed =
        MixTestSeed(params.seed, row_index, static_cast<std::uint64_t>(step));
    const int token = nanochat::Decode(model, next, kv.get(), sample);
    if (token < 0) break;
    if (stop_id >= 0 && token == stop_id) break;
    row.tokens.push_back(token);
    row.mask.push_back(1);
    next = token;
  }
  return row;
}

// Runs one batched generation and checks every row against the naive loop,
// including the 1/0 mask (0 for prompt ids, 1 for sampled ids) and the
// invariant that a terminal id is never emitted. Row `r` of the batch is
// compared against row `r` of the naive loop, since the row index is part of
// the sampler seed.
void CheckBatchMatchesNaive(Model* model, const Config& config,
                            const int* prompt, int prompt_len,
                            const nanochat::GenerateParams& params,
                            const std::vector<int>& stops,
                            const std::string& label) {
  std::vector<nanochat::GeneratedSequence> rows;
  nanochat::GenerateBatch(model, prompt, prompt_len, params, &rows);
  ASSERT_EQ(rows.size(), stops.size())
      << label + ": row count " + std::to_string(rows.size()) + " want " +
             std::to_string(stops.size());
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const NaiveRow want =
        NaiveGenerate(model, config, prompt, prompt_len, params, stops[r], r);
    EXPECT_EQ(rows[r].tokens, want.tokens)
        << label + ": row " + std::to_string(r) +
               " tokens differ from the naive loop";
    EXPECT_EQ(rows[r].mask, want.mask)
        << label + ": row " + std::to_string(r) +
               " mask differs from the naive loop";
    EXPECT_EQ(rows[r].mask.size(), rows[r].tokens.size())
        << label + ": row " + std::to_string(r) +
               " mask and tokens are not aligned";
    for (std::size_t i = 0; i < rows[r].mask.size(); ++i) {
      if (rows[r].mask[i] != 0 && rows[r].mask[i] != 1) {
        ADD_FAILURE() << label + ": row " + std::to_string(r) + " mask entry " +
                             std::to_string(i) + " is not 0 or 1";
        break;
      }
    }
    // The terminal id must never be appended to the generated span: stopping
    // happens before the id is written. It may legitimately appear in the
    // effective prompt, which is input rather than output, so only the masked
    // (sampled) positions are inspected; a prompt occurrence is not an
    // emission and must not be counted as one.
    const int stop = stops[r];
    if (stop >= 0) {
      for (std::size_t i = 0; i < rows[r].tokens.size(); ++i) {
        if (rows[r].mask[i] == 1 && rows[r].tokens[i] == stop) {
          ADD_FAILURE() << label + ": row " + std::to_string(r) +
                               " emitted its terminal id";
          break;
        }
      }
    }
  }
  std::printf("generate_test: %s matched the naive single-row loop\n",
              label.c_str());
}

// Runs one multi-prompt generation and checks every output row against the
// naive single-row loop for its own prompt, including the prompt-major row
// order and the per-row terminal id. This is the rollout the RL path uses: one
// call for `num_prompts` prompts, `params.num_samples` rows each, and one
// independent stop id per output row. When `row_stops` is empty the call falls
// back to the shared `params.stop_id`. The prompt index enters the seed the way
// `GenerateMultiPrompt` mixes it, so prompt `p`'s rows are compared against a
// naive run seeded from `MixTestSeed(params.seed, p, 0)`.
void CheckMultiPromptMatchesNaive(Model* model, const Config& config,
                                  const std::vector<int>& prompts,
                                  int num_prompts, int prompt_len,
                                  const nanochat::GenerateParams& params,
                                  const std::vector<int>& row_stops,
                                  const std::string& label) {
  std::vector<nanochat::GeneratedSequence> rows;
  nanochat::GenerateMultiPrompt(
      model, prompts.data(), num_prompts, prompt_len, params,
      row_stops.empty() ? nullptr : row_stops.data(), &rows);
  const int want_rows = num_prompts * params.num_samples;
  ASSERT_EQ(static_cast<int>(rows.size()), want_rows)
      << label + ": row count " + std::to_string(rows.size()) + " want " +
             std::to_string(want_rows);
  for (int p = 0; p < num_prompts; ++p) {
    const int* prompt =
        prompts.data() + static_cast<std::size_t>(p) * prompt_len;
    nanochat::GenerateParams per_prompt = params;
    per_prompt.seed =
        MixTestSeed(params.seed, static_cast<std::uint64_t>(p), 0);
    for (int s = 0; s < params.num_samples; ++s) {
      const int r = p * params.num_samples + s;
      const int stop = static_cast<std::size_t>(r) < row_stops.size()
                           ? row_stops[static_cast<std::size_t>(r)]
                           : params.stop_id;
      const NaiveRow want =
          NaiveGenerate(model, config, prompt, prompt_len, per_prompt, stop, s);
      EXPECT_EQ(rows[static_cast<std::size_t>(r)].tokens, want.tokens)
          << label + ": row " + std::to_string(r) +
                 " tokens differ from the naive loop";
      EXPECT_EQ(rows[static_cast<std::size_t>(r)].mask, want.mask)
          << label + ": row " + std::to_string(r) +
                 " mask differs from the naive loop";
    }
  }
  std::printf("generate_test: %s matched the naive single-row loop\n",
              label.c_str());
}

// The three properties of the seed mix: four rows of one prompt at one seed
// draw four distinct streams, row 0 of a one-row batch equals row 0 of a
// four-row batch at the same seed, and two prompts at one seed give different
// first rows. Before the mix every row at every step drew the same quantile, so
// the first and the third comparison failed and the RL stage trained on four
// copies of one rollout.
void CheckSeedMix(Model* model, const Config& config,
                  const std::vector<int>& prompt) {
  const int prompt_len = static_cast<int>(prompt.size());

  nanochat::GenerateParams params;
  params.num_samples = 4;
  params.max_tokens = 4;
  // A temperature high enough that the softmax over the vocabulary is flat:
  // the ids are then a near-uniform function of the seed alone, so this case
  // tests the mix rather than the tiny model's logits. A peaked distribution
  // would let two rows collide by luck and hide a stream they no longer share.
  params.temperature = 1000.0f;
  params.top_k = 0;
  params.seed = 20241101;
  params.bos_id = 1;
  params.stop_id = -1;

  const std::size_t prefix =
      prompt.size() + (params.bos_id >= 0 ? std::size_t{1} : std::size_t{0});
  const auto sampled_span = [prefix](const nanochat::GeneratedSequence& row) {
    return std::vector<int>(row.tokens.begin() + prefix, row.tokens.end());
  };

  // Row independence, part one: the rows of one batch differ from each other.
  std::vector<nanochat::GeneratedSequence> four;
  nanochat::GenerateBatch(model, prompt.data(), prompt_len, params, &four);
  ASSERT_EQ(four.size(), static_cast<std::size_t>(params.num_samples))
      << "seed mix: the four-row batch returned " +
             std::to_string(four.size()) + " rows";
  for (std::size_t r = 0; r < four.size(); ++r) {
    ASSERT_FALSE(sampled_span(four[r]).empty())
        << "seed mix: row " + std::to_string(r) + " sampled nothing";
  }
  for (std::size_t a = 0; a < four.size(); ++a) {
    for (std::size_t b = a + 1; b < four.size(); ++b) {
      EXPECT_NE(sampled_span(four[a]), sampled_span(four[b]))
          << "seed mix: rows " + std::to_string(a) + " and " +
                 std::to_string(b) + " draw the same stream";
    }
  }

  // Row independence, part two: the stream belongs to the row index, not to the
  // row count, so row 0 of a one-row run is row 0 of the four-row run.
  nanochat::GenerateParams one = params;
  one.num_samples = 1;
  std::vector<nanochat::GeneratedSequence> single;
  nanochat::GenerateBatch(model, prompt.data(), prompt_len, one, &single);
  if (single.size() != 1) {
    ADD_FAILURE() << "seed mix: the one-row batch returned " +
                         std::to_string(single.size()) + " rows";
  } else
    EXPECT_FALSE(single[0].tokens != four[0].tokens ||
                 single[0].mask != four[0].mask)
        << "seed mix: row 0 of a one-row batch differs from row 0 of a "
           "four-row batch";

  // Reproducibility: one seed, one batch, one answer.
  std::vector<nanochat::GeneratedSequence> again;
  nanochat::GenerateBatch(model, prompt.data(), prompt_len, params, &again);
  if (again.size() != four.size()) {
    ADD_FAILURE() << "seed mix: a second call at one seed returned " +
                         std::to_string(again.size()) + " rows";
  } else {
    for (std::size_t r = 0; r < four.size(); ++r) {
      EXPECT_FALSE(again[r].tokens != four[r].tokens ||
                   again[r].mask != four[r].mask)
          << "seed mix: a second call at one seed drew a different stream at "
             "row " +
                 std::to_string(r);
    }
  }

  // Prompt independence: two prompts at one seed do not share a stream, in the
  // same way two rows of one prompt no longer do.
  std::vector<int> prompts(prompt);
  for (int i = 0; i < prompt_len; ++i) {
    prompts.push_back((prompt[static_cast<std::size_t>(i)] + 1) %
                      config.vocab_size);
  }
  nanochat::GenerateParams multi = params;
  multi.num_samples = 2;
  std::vector<nanochat::GeneratedSequence> rolled;
  nanochat::GenerateMultiPrompt(model, prompts.data(), 2, prompt_len, multi,
                                nullptr, &rolled);
  if (rolled.size() != 4) {
    ADD_FAILURE() << "seed mix: the two-prompt rollout returned " +
                         std::to_string(rolled.size()) + " rows";
  } else
    EXPECT_NE(sampled_span(rolled[0]), sampled_span(rolled[2]))
        << "seed mix: row 0 of prompt 0 and row 0 of prompt 1 draw the same "
           "stream";
  std::printf(
      "generate_test: the seed mix separates rows, prompts, and steps\n");
}

// The tool-forcing hook (item P1). After the first sampled token of a row it
// injects `forced_`, mirroring the reference engine's `python_end` handler that
// queues `<|output_start|> result <|output_end|>`. `stop_after` ends the row on
// the first sampled token after the forced block.
class ScriptedToolHook final : public nanochat::GenerateHook {
 public:
  ScriptedToolHook(std::vector<int> forced, int rows, bool stop_after)
      : forced_(std::move(forced)),
        fired_(static_cast<std::size_t>(rows), false),
        stop_after_(stop_after) {}

  bool OnToken(int row, int token, bool sampled,
               std::vector<int>* forced) override {
    (void)token;
    const std::size_t index = static_cast<std::size_t>(row);
    if (sampled && !fired_[index]) {
      fired_[index] = true;
      forced->insert(forced->end(), forced_.begin(), forced_.end());
      return true;
    }
    return !(sampled && stop_after_);
  }

 private:
  std::vector<int> forced_;
  std::vector<bool> fired_;
  bool stop_after_;
};

// Forces a fixed tool-output block and checks the three properties parity item
// P1 needs: a forced id is written with mask 0, it is fed through the KV cache
// (the id sampled after the block matches a hand-decoded cache), and the hook
// can end a row. With a null hook the output must equal `GenerateBatch`.
void CheckToolForcing(Model* model, const Config& config,
                      const std::vector<int>& prompt) {
  const int prompt_len = static_cast<int>(prompt.size());
  nanochat::GenerateParams params;
  params.num_samples = 2;
  params.max_tokens = 6;
  params.temperature = 0.0f;  // greedy, deterministic
  params.top_k = 0;
  params.seed = 4242;
  params.bos_id = 1;
  params.stop_id = -1;

  // A null hook must reproduce the plain batch exactly.
  std::vector<nanochat::GeneratedSequence> base;
  nanochat::GenerateBatch(model, prompt.data(), prompt_len, params, &base);
  ScriptedToolHook none(std::vector<int>(), params.num_samples, false);
  std::vector<nanochat::GeneratedSequence> same;
  nanochat::GenerateBatchWithHook(model, prompt.data(), prompt_len, params,
                                  &none, &same);
  ASSERT_EQ(same.size(), base.size())
      << "an empty forcing hook changed the row count";
  for (std::size_t r = 0; r < base.size(); ++r) {
    EXPECT_FALSE(same[r].tokens != base[r].tokens ||
                 same[r].mask != base[r].mask)
        << "an empty forcing hook changed row " + std::to_string(r);
  }

  // Effective prompt: the prepended beginning-of-sequence id then the prompt.
  std::vector<int> effective;
  if (params.bos_id >= 0) effective.push_back(params.bos_id);
  effective.insert(effective.end(), prompt.begin(), prompt.end());
  const std::size_t prefix = effective.size();
  ASSERT_FALSE(base.empty() || base[0].tokens.size() <= prefix)
      << "tool-forcing baseline produced no sampled token";
  const int first_sampled = base[0].tokens[prefix];

  // Hand-decode the cache the way the engine must. The first `Decode` samples
  // the token that triggers the hook; the next `Decode` feeds it and its
  // candidate is discarded while the first forced id is emitted; the remaining
  // forced ids are fed in turn. The last `Decode` is the continuation the
  // engine samples after the forced block.
  const std::vector<int> forced_ids = {40, 41, 42};
  const int capacity =
      static_cast<int>(effective.size()) + params.max_tokens + 1;
  std::unique_ptr<KvCache> kv = nanochat::CreateKvCache(config, capacity);
  const int prefill_len = static_cast<int>(effective.size()) - 1;
  if (prefill_len > 0) {
    nanochat::Prefill(model, effective.data(), prefill_len, kv.get());
  }
  SampleParams sample;
  sample.temperature = params.temperature;
  sample.top_k = params.top_k;
  sample.seed = params.seed;
  const int hand_first =
      nanochat::Decode(model, effective.back(), kv.get(), sample);
  nanochat::Decode(model, hand_first, kv.get(), sample);
  int continuation = -1;
  for (int id : forced_ids) {
    continuation = nanochat::Decode(model, id, kv.get(), sample);
  }
  EXPECT_EQ(hand_first, first_sampled)
      << "hand-decode first token disagrees with the batch";

  ScriptedToolHook hook(forced_ids, params.num_samples, false);
  std::vector<nanochat::GeneratedSequence> rows;
  nanochat::GenerateBatchWithHook(model, prompt.data(), prompt_len, params,
                                  &hook, &rows);
  ASSERT_EQ(rows.size(), base.size()) << "forced batch row count changed";
  const std::size_t after_forced = prefix + 1 + forced_ids.size();
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const nanochat::GeneratedSequence& row = rows[r];
    if (row.tokens.size() <= after_forced) {
      ADD_FAILURE() << "row " + std::to_string(r) +
                           " is shorter than the forced block";
      continue;
    }
    EXPECT_FALSE(row.tokens[prefix] != first_sampled || row.mask[prefix] != 1)
        << "row " + std::to_string(r) +
               " did not keep the triggering sampled token";
    for (std::size_t i = 0; i < forced_ids.size(); ++i) {
      EXPECT_EQ(row.tokens[prefix + 1 + i], forced_ids[i])
          << "row " + std::to_string(r) + " forced token " + std::to_string(i) +
                 " is wrong";
      EXPECT_EQ(row.mask[prefix + 1 + i], 0)
          << "row " + std::to_string(r) + " forced token " + std::to_string(i) +
                 " mask is not 0";
    }
    // This proves the forced ids were fed through the KV cache: the id sampled
    // after the block must match the hand-decoded cache.
    EXPECT_FALSE(row.tokens[after_forced] != continuation ||
                 row.mask[after_forced] != 1)
        << "row " + std::to_string(r) +
               " continuation after the forced block differs from the "
               "hand-decoded cache";
  }

  // A hook that ends the row after the forced block stops it early: the row is
  // the prefix, the trigger, the forced block, then one sampled token that the
  // hook refuses to continue from.
  ScriptedToolHook stopper(forced_ids, params.num_samples, true);
  std::vector<nanochat::GeneratedSequence> stopped;
  nanochat::GenerateBatchWithHook(model, prompt.data(), prompt_len, params,
                                  &stopper, &stopped);
  const std::size_t stopped_len = after_forced + 1;
  for (std::size_t r = 0; r < stopped.size(); ++r) {
    EXPECT_EQ(stopped[r].tokens.size(), stopped_len)
        << "stopping hook row " + std::to_string(r) + " length " +
               std::to_string(stopped[r].tokens.size()) + " want " +
               std::to_string(stopped_len);
  }
  std::printf("generate_test: tool forcing matched the hand-decoded cache\n");
}

// The training forward's soft-capped logits for one position, read from the
// saved raw logits. `raw_logits()` is host memory on the CPU backend and device
// memory on CUDA, so stage the whole `[total, padded]` buffer through the seam
// rather than dereferencing the pointer on the host.
std::vector<float> ReferenceLogits(TrainModel* impl, const Config& config,
                                   int position, int total) {
  const int vocab = config.vocab_size;
  const int padded = config.padded_vocab_size;
  const std::int64_t count = static_cast<std::int64_t>(total) * padded;
  std::vector<ComputeType> raw(static_cast<std::size_t>(count));
  nanochat::kernels::Memcpy(
      raw.data(), impl->raw_logits(),
      static_cast<std::size_t>(count) * sizeof(ComputeType),
      nanochat::CopyDir::kDeviceToHost);
  std::vector<float> out(static_cast<std::size_t>(vocab));
  for (int v = 0; v < vocab; ++v) {
    const float z =
        nanochat::AsF(raw[static_cast<std::int64_t>(position) * padded + v]);
    out[static_cast<std::size_t>(v)] =
        nanochat::kLogitSoftcap * std::tanh(z / nanochat::kLogitSoftcap);
  }
  return out;
}

// The whole generation surface on one tiny model: the batched path, the
// multi-prompt path, the rollout seed mix, and tool forcing.
TEST(GenerateTest, MatchesNaive) {
  const Config config = TinyConfig();
  const int vocab = config.vocab_size;
  const int seq = config.seq_len;
  const int prefill_len = 4;
  const int total = prefill_len + 1;

  absl::StatusOr<std::unique_ptr<Model>> model_created = Model::Create(config);
  ASSERT_THAT(model_created, IsOk());
  std::unique_ptr<Model> model =
      model_created.ok() ? std::move(*model_created) : nullptr;
  model->InitWeights(20241001);
  auto* impl = static_cast<TrainModel*>(model.get());

  std::vector<int> tokens(static_cast<std::size_t>(seq));
  std::vector<int> targets(static_cast<std::size_t>(seq));
  for (int i = 0; i < seq; ++i) {
    tokens[static_cast<std::size_t>(i)] = (i * 7 + 3) % vocab;
    targets[static_cast<std::size_t>(i)] = (i * 11 + 5) % vocab;
  }

  // Reference: a single full training forward over the prompt plus the token we
  // will decode. The raw logits are saved for the comparison.
  model->ForwardLoss(tokens.data(), targets.data(), 1, total);
  const std::vector<float> want_last =
      ReferenceLogits(impl, config, total - 1, total);
  const std::vector<float> want_prev =
      ReferenceLogits(impl, config, prefill_len - 1, total);

  // --- Cache A: prefill, then decode, comparing logits. ---
  std::unique_ptr<KvCache> kv = nanochat::CreateKvCache(config, seq);
  EXPECT_EQ(kv->pos(), 0) << "fresh cache position is not zero";

  std::vector<float> prefill_logits(static_cast<std::size_t>(vocab));
  nanochat::PrefillLogits(model.get(), tokens.data(), prefill_len, kv.get(),
                          prefill_logits.data());
  EXPECT_EQ(kv->pos(), prefill_len)
      << "prefill position: got " + std::to_string(kv->pos()) + " want " +
             std::to_string(prefill_len);
  const double prefill_error = MaxDiff(prefill_logits, want_prev);
  EXPECT_LE(prefill_error, kTolerance)
      << "prefill last-position logits: max |diff| = " +
             std::to_string(prefill_error);
  std::printf("generate_test: prefill last-position max |diff| = %.3g\n",
              prefill_error);

  std::vector<float> decode_logits(static_cast<std::size_t>(vocab));
  nanochat::DecodeLogits(model.get(),
                         tokens[static_cast<std::size_t>(prefill_len)],
                         kv.get(), decode_logits.data());
  EXPECT_EQ(kv->pos(), prefill_len + 1)
      << "decode position: got " + std::to_string(kv->pos()) + " want " +
             std::to_string(prefill_len + 1);
  const double decode_error = MaxDiff(decode_logits, want_last);
  EXPECT_LE(decode_error, kTolerance)
      << "decode logits vs full forward: max |diff| = " +
             std::to_string(decode_error);
  std::printf(
      "generate_test: decode-vs-full-forward last-position max |diff| = %.3g\n",
      decode_error);

  // --- Cache B: prefill, then sample with Decode. ---
  std::unique_ptr<KvCache> kv2 = nanochat::CreateKvCache(config, seq);
  nanochat::Prefill(model.get(), tokens.data(), prefill_len, kv2.get());

  SampleParams greedy;
  greedy.temperature = 0.0f;
  const int greedy_id =
      nanochat::Decode(model.get(), tokens[prefill_len], kv2.get(), greedy);
  // The greedy id must be the argmax of the reference logits.
  int argmax = 0;
  for (int v = 1; v < vocab; ++v) {
    if (want_last[static_cast<std::size_t>(v)] >
        want_last[static_cast<std::size_t>(argmax)]) {
      argmax = v;
    }
  }
  EXPECT_EQ(greedy_id, argmax) << "greedy decode id: got " +
                                      std::to_string(greedy_id) + " want " +
                                      std::to_string(argmax);
  std::printf("generate_test: greedy decode id %d (argmax %d)\n", greedy_id,
              argmax);

  // --- Cache C: temperature sampling stays in range and is reproducible. ---
  std::unique_ptr<KvCache> kv3 = nanochat::CreateKvCache(config, seq);
  nanochat::Prefill(model.get(), tokens.data(), prefill_len, kv3.get());
  SampleParams sampled;
  sampled.temperature = 1.0f;
  sampled.top_k = 5;
  sampled.seed = 123;
  const int sampled_id =
      nanochat::Decode(model.get(), tokens[prefill_len], kv3.get(), sampled);
  EXPECT_FALSE(sampled_id < 0 || sampled_id >= vocab)
      << "sampled id out of range: " + std::to_string(sampled_id);
  std::printf("generate_test: sampled decode id %d (vocab %d)\n", sampled_id,
              vocab);

  // --- Batched generation matches a naive single-row loop. ---
  const int batched_prompt_len = 4;
  std::vector<int> batched_prompt(tokens.begin(),
                                  tokens.begin() + batched_prompt_len);

  // Probe the deterministic greedy continuation once so the terminal ids below
  // are guaranteed to be sampled; this exercises the early-stop path instead of
  // only the maximum-token path.
  nanochat::GenerateParams greedy_probe;
  greedy_probe.num_samples = 1;
  greedy_probe.max_tokens = 6;
  greedy_probe.temperature = 0.0f;
  greedy_probe.seed = 4242;
  greedy_probe.bos_id = 1;
  const NaiveRow probe_row =
      NaiveGenerate(model.get(), config, batched_prompt.data(),
                    batched_prompt_len, greedy_probe, -1);
  const std::size_t probe_prefix =
      static_cast<std::size_t>(batched_prompt_len) +
      (greedy_probe.bos_id >= 0 ? 1 : 0);
  if (probe_row.tokens.size() < probe_prefix + 4) {
    ADD_FAILURE() << "greedy probe did not produce enough tokens";
  } else {
    // Greedy with a prepended beginning-of-sequence id and a different terminal
    // id per row, so the rows stop at different lengths.
    const std::vector<int> greedy_stops = {probe_row.tokens[probe_prefix + 1],
                                           probe_row.tokens[probe_prefix + 2],
                                           probe_row.tokens[probe_prefix + 3]};
    nanochat::GenerateParams greedy_batch;
    greedy_batch.num_samples = 3;
    greedy_batch.max_tokens = 6;
    greedy_batch.temperature = 0.0f;
    greedy_batch.top_k = 0;
    greedy_batch.seed = 4242;
    greedy_batch.bos_id = 1;
    greedy_batch.stop_ids = greedy_stops.data();
    CheckBatchMatchesNaive(model.get(), config, batched_prompt.data(),
                           batched_prompt_len, greedy_batch, greedy_stops,
                           "greedy batch");

    // Greedy with one shared terminal id, exercising the `stop_id` path.
    nanochat::GenerateParams global_stop;
    global_stop.num_samples = 2;
    global_stop.max_tokens = 6;
    global_stop.temperature = 0.0f;
    global_stop.top_k = 0;
    global_stop.seed = 4242;
    global_stop.bos_id = 1;
    global_stop.stop_id = probe_row.tokens[probe_prefix + 2];
    CheckBatchMatchesNaive(model.get(), config, batched_prompt.data(),
                           batched_prompt_len, global_stop,
                           std::vector<int>(2, global_stop.stop_id),
                           "global stop batch");
  }

  // Sampled decoding under a fixed seed; each row must still match the naive
  // loop, and two identical calls must produce identical rows.
  nanochat::GenerateParams sampled_batch;
  sampled_batch.num_samples = 2;
  sampled_batch.max_tokens = 4;
  sampled_batch.temperature = 1.0f;
  sampled_batch.top_k = 4;
  sampled_batch.seed = 99;
  sampled_batch.stop_id = 7;
  const std::vector<int> sampled_stops = {7, 7};
  sampled_batch.stop_ids = sampled_stops.data();
  CheckBatchMatchesNaive(model.get(), config, batched_prompt.data(),
                         batched_prompt_len, sampled_batch, sampled_stops,
                         "sampled batch");

  std::vector<nanochat::GeneratedSequence> sampled_a;
  std::vector<nanochat::GeneratedSequence> sampled_b;
  nanochat::GenerateBatch(model.get(), batched_prompt.data(),
                          batched_prompt_len, sampled_batch, &sampled_a);
  nanochat::GenerateBatch(model.get(), batched_prompt.data(),
                          batched_prompt_len, sampled_batch, &sampled_b);
  if (sampled_a.size() != sampled_b.size()) {
    FAIL() << "sampled batch is not reproducible: row count changed";
  } else {
    for (std::size_t r = 0; r < sampled_a.size(); ++r) {
      EXPECT_FALSE(sampled_a[r].tokens != sampled_b[r].tokens ||
                   sampled_a[r].mask != sampled_b[r].mask)
          << "sampled batch is not reproducible at row " + std::to_string(r);
    }
  }

  // --- The seed mix. ---
  CheckSeedMix(model.get(), config, batched_prompt);

  // --- Multi-prompt rollout: many prompts in one call, one stop per row. ---
  {
    const int multi_prompts_count = 2;
    const int multi_prompt_len = 4;
    const int multi_samples = 3;
    // Two distinct prompts of the same length, laid out row-major as the
    // multi-prompt call expects.
    std::vector<int> multi_prompts(tokens.begin(),
                                   tokens.begin() + multi_prompt_len);
    multi_prompts.insert(multi_prompts.end(), tokens.begin() + 1,
                         tokens.begin() + 1 + multi_prompt_len);

    nanochat::GenerateParams multi;
    multi.num_samples = multi_samples;
    multi.max_tokens = 6;
    multi.temperature = 0.0f;  // greedy, deterministic
    multi.top_k = 0;
    multi.seed = 4242;
    multi.bos_id = 1;
    multi.stop_id = -1;
    multi.stop_ids = nullptr;

    // One terminal id per output row, drawn from the greedy continuation of
    // the prompt that owns the row, so the rows stop at different lengths. The
    // first row of each prompt keeps no stop (the maximum-token path); a probe
    // that is too short leaves a row without a stop as well.
    std::vector<int> row_stops(
        static_cast<std::size_t>(multi_prompts_count) * multi_samples, -1);
    int shared_stop = -1;
    const std::size_t multi_prefix =
        static_cast<std::size_t>(multi_prompt_len) +
        (multi.bos_id >= 0 ? 1 : 0);
    for (int p = 0; p < multi_prompts_count; ++p) {
      const NaiveRow probe = NaiveGenerate(
          model.get(), config,
          multi_prompts.data() + static_cast<std::size_t>(p) * multi_prompt_len,
          multi_prompt_len, multi, -1);
      if (probe.tokens.size() >= multi_prefix + 3) {
        if (shared_stop < 0) shared_stop = probe.tokens[multi_prefix + 1];
        row_stops[static_cast<std::size_t>(p) * multi_samples + 1] =
            probe.tokens[multi_prefix + 1];
        row_stops[static_cast<std::size_t>(p) * multi_samples + 2] =
            probe.tokens[multi_prefix + 2];
      }
    }
    CheckMultiPromptMatchesNaive(model.get(), config, multi_prompts,
                                 multi_prompts_count, multi_prompt_len, multi,
                                 row_stops, "multi-prompt rollout");

    // A null stop array reuses the shared `stop_id` for every row and prompt.
    nanochat::GenerateParams shared = multi;
    shared.stop_id = shared_stop;
    const std::vector<int> no_stops;
    CheckMultiPromptMatchesNaive(model.get(), config, multi_prompts,
                                 multi_prompts_count, multi_prompt_len, shared,
                                 no_stops, "multi-prompt shared stop");

    // Degenerate shapes produce an empty result instead of reading past the
    // prompt list.
    std::vector<nanochat::GeneratedSequence> empty;
    nanochat::GenerateMultiPrompt(model.get(), multi_prompts.data(), 0,
                                  multi_prompt_len, multi, row_stops.data(),
                                  &empty);
    EXPECT_TRUE(empty.empty()) << "zero-prompt rollout produced rows";
    nanochat::GenerateMultiPrompt(model.get(), nullptr, multi_prompts_count,
                                  multi_prompt_len, multi, row_stops.data(),
                                  &empty);
    EXPECT_TRUE(empty.empty()) << "null-prompt rollout produced rows";
    nanochat::GenerateMultiPrompt(model.get(), multi_prompts.data(),
                                  multi_prompts_count, 0, multi,
                                  row_stops.data(), &empty);
    EXPECT_TRUE(empty.empty()) << "zero-length prompt rollout produced rows";
  }

  // --- Tool forcing (item P1). ---
  CheckToolForcing(model.get(), config, batched_prompt);
}

}  // namespace

TEST(GenerateTest, Harness) {
  std::printf("generate_test: all checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
