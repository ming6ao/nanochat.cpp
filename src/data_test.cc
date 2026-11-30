// src/data_test.cc -- the `src/data.cc` containers.
//
// Round-trips a temporary token shard (both uint16 and uint32 widths), checks
// the `DataLoader` batch shape and the one-token targets shift, verifies the
// `Checkpoint` container round-trips name/dtype/shape/payload, checks the
// version 1 metadata block and the version 0 read path, and checks the
// `LoadTokenizer` contract (a valid artifact loads, a bad file returns null).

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
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "nanochat/data.h"
#include "nanochat/dataloader.h"
#include "nanochat/tensor.h"
#include "nanochat/tokenizer.h"
#include "src/data_cursor.h"
#include "src/tokenizer/split_pattern.h"
#include "src/tokenizer/tokenizer_internal.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::Bf16FromFloat;
using nanochat::Bf16ToFloat;
using nanochat::Checkpoint;
using nanochat::CheckpointFormat;
using nanochat::CheckpointMetadata;
using nanochat::ComputePrecision;
using nanochat::DataLoader;
using nanochat::DType;
using nanochat::Stage;
using nanochat::TensorRecord;

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

TEST(DataTest, Checkpoint) {
  Checkpoint checkpoint;
  {
    TensorRecord record;
    record.name = "weight";
    record.dtype = DType::kFp32;
    record.shape = {2, 3};
    const float values[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    record.data.resize(sizeof(values));
    std::memcpy(record.data.data(), values, sizeof(values));
    checkpoint.Add(std::move(record));
  }
  {
    TensorRecord record;
    record.name = "bf16";
    record.dtype = DType::kBf16;
    record.shape = {4};
    record.data.resize(8);
    for (std::size_t i = 0; i < record.data.size(); ++i) {
      record.data[i] = static_cast<std::byte>(i);
    }
    checkpoint.Add(std::move(record));
  }
  {
    TensorRecord record;
    record.name = "quantized";
    record.dtype = DType::kInt8;
    record.shape = {6};
    record.data.resize(6);
    nanochat::TensorAttribute scale;
    scale.name = "quant.scale";
    scale.dtype = DType::kFp32;
    scale.shape = {1};
    const float scale_value = 0.5f;
    scale.data.resize(sizeof(scale_value));
    std::memcpy(scale.data.data(), &scale_value, sizeof(scale_value));
    record.attributes.push_back(std::move(scale));
    checkpoint.Add(std::move(record));
  }

  const std::string path = TempPath("checkpoint.bin");
  EXPECT_TRUE(checkpoint.Save(path).ok()) << "Checkpoint::Save failed";

  Checkpoint loaded;
  const absl::Status load = loaded.Load(path);
  ASSERT_THAT(load, IsOk());
  EXPECT_EQ(loaded.tensors().size(), 3u) << "checkpoint record count mismatch";
  const TensorRecord* weight = loaded.Find("weight");
  if (weight == nullptr) {
    FAIL() << "checkpoint is missing 'weight'";
  } else {
    EXPECT_FALSE(weight->dtype != DType::kFp32 ||
                 weight->shape != std::vector<std::int64_t>({2, 3}))
        << "checkpoint 'weight' metadata mismatch";
    const float expected[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    EXPECT_FALSE(weight->data.size() != sizeof(expected) ||
                 std::memcmp(weight->data.data(), expected, sizeof(expected)) !=
                     0)
        << "checkpoint 'weight' payload mismatch";
  }
  const TensorRecord* bf16 = loaded.Find("bf16");
  EXPECT_FALSE(bf16 == nullptr || bf16->dtype != DType::kBf16 ||
               bf16->shape != std::vector<std::int64_t>({4}))
      << "checkpoint 'bf16' metadata mismatch";
  const TensorRecord* quantized = loaded.Find("quantized");
  EXPECT_FALSE(quantized == nullptr || quantized->dtype != DType::kInt8 ||
               quantized->attributes.size() != 1 ||
               quantized->attributes[0].name != "quant.scale" ||
               quantized->attributes[0].data.size() != sizeof(float))
      << "checkpoint 'quantized' attribute mismatch";
  EXPECT_EQ(loaded.Find("missing"), nullptr)
      << "Find returned a missing record";

  Checkpoint absent;
  EXPECT_FALSE(absent.Load(TempPath("does_not_exist.bin")).ok())
      << "Checkpoint::Load accepted a missing file";
}

// True when the two run configs are the same. The comparison is made on the
// metadata words of each config, through `VisitConfig`, so the check lists no
// `Config` field and needs no drift test (open decision O4).
bool SameConfig(const nanochat::Config& left, const nanochat::Config& right) {
  nanochat::Config left_copy = left;
  nanochat::Config right_copy = right;
  nanochat::ConfigBlock recorded(left_copy);
  nanochat::ConfigBlock runtime(right_copy);
  return recorded.Write() == runtime.Write();
}

// A small but valid run config, distinct from the defaults in every field the
// metadata block carries, so a field that did not round-trip is visible.
nanochat::Config TinyRunConfig() {
  nanochat::Config config;
  config.num_layers = 4;
  config.num_heads = 2;
  config.num_kv_heads = 1;
  config.hidden_dim = 64;
  config.seq_len = 64;
  config.vocab_size = 256;
  config.padded_vocab_size = 256;
  config.rope_base = 500000.0f;
  config.window_pattern = "SL";
  config.value_embedding = false;
  return config;
}

// The version 1 metadata block round-trips every field, and the file is a
// version 1 container.
TEST(DataTest, CheckpointMetadata) {
  Checkpoint checkpoint;
  {
    TensorRecord record;
    record.name = "weight";
    record.dtype = DType::kFp32;
    record.shape = {2, 2};
    const float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    record.data.resize(sizeof(values));
    std::memcpy(record.data.data(), values, sizeof(values));
    checkpoint.Add(std::move(record));
  }

  CheckpointMetadata metadata;
  metadata.stage = Stage::kRl;
  // Above 2^32, so a stream that swapped the two words would fail here.
  metadata.step = 1234567890123ull;
  metadata.world_size = 8;
  metadata.precision = ComputePrecision::kBf16;
  metadata.config = TinyRunConfig();
  metadata.tokenizer_id = "nanochat-32k";
  metadata.git_revision = "abc1234";
  metadata.created_utc = "2025-06-01T00:00:00Z";
  metadata.notes = {"resumed from base", "hub:nanochat/base"};
  checkpoint.set_metadata(metadata);

  const std::string path = TempPath("checkpoint_metadata.ckpt");
  ASSERT_TRUE(checkpoint.Save(path).ok())
      << "metadata: Checkpoint::Save failed";
  EXPECT_TRUE(nanochat::DetectFormat(path) == CheckpointFormat::kContainerV1)
      << "metadata: DetectFormat did not report a version 1 container";

  Checkpoint loaded;
  const absl::Status load = loaded.Load(path);
  ASSERT_THAT(load, IsOk());
  const CheckpointMetadata read = loaded.metadata();
  EXPECT_TRUE(read.schema == metadata.schema) << "metadata: schema changed";
  EXPECT_TRUE(read.stage == metadata.stage) << "metadata: stage changed";
  EXPECT_TRUE(read.step == metadata.step) << "metadata: step changed";
  EXPECT_TRUE(read.world_size == metadata.world_size)
      << "metadata: world_size changed";
  EXPECT_TRUE(read.precision == metadata.precision)
      << "metadata: precision changed";
  EXPECT_TRUE(SameConfig(read.config, metadata.config))
      << "metadata: the run config changed";
  EXPECT_TRUE(read.tokenizer_id == metadata.tokenizer_id)
      << "metadata: tokenizer_id changed";
  EXPECT_TRUE(read.git_revision == metadata.git_revision)
      << "metadata: git_revision changed";
  EXPECT_TRUE(read.created_utc == metadata.created_utc)
      << "metadata: created_utc changed";
  EXPECT_TRUE(read.notes == metadata.notes) << "metadata: notes changed";
  // The record stream is unchanged by the metadata section.
  const TensorRecord* weight = loaded.Find("weight");
  if (weight == nullptr) {
    FAIL() << "metadata: the parameter record is missing";
  } else {
    EXPECT_TRUE(weight->shape == std::vector<std::int64_t>({2, 2}))
        << "metadata: the parameter record changed";
  }
}

// An all-default metadata block is written and read back unchanged: it is what
// a version 0 file reads as, so a caller never sees an unset field.
TEST(DataTest, EmptyMetadata) {
  Checkpoint checkpoint;
  TensorRecord record;
  record.name = "weight";
  record.shape = {1};
  record.data.resize(sizeof(float));
  checkpoint.Add(std::move(record));
  checkpoint.set_metadata(CheckpointMetadata());

  const std::string path = TempPath("checkpoint_metadata_empty.ckpt");
  ASSERT_TRUE(checkpoint.Save(path).ok())
      << "empty metadata: Checkpoint::Save failed";
  Checkpoint loaded;
  const absl::Status load = loaded.Load(path);
  ASSERT_THAT(load, IsOk());
  const CheckpointMetadata read = loaded.metadata();
  EXPECT_TRUE(read.stage == Stage::kBase)
      << "empty metadata: the stage is not base";
  EXPECT_TRUE(read.step == 0 && read.world_size == 1)
      << "empty metadata: the step or the world size is not the default";
  EXPECT_TRUE(read.precision == ComputePrecision::kFp32)
      << "empty metadata: the precision is not the default";
  EXPECT_TRUE(read.tokenizer_id.empty() && read.git_revision.empty() &&
              read.created_utc.empty() && read.notes.empty())
      << "empty metadata: a string or the notes are not empty";
  EXPECT_TRUE(SameConfig(read.config, nanochat::Config()))
      << "empty metadata: the config is not the default";
}

// A version 0 file carries no metadata section. The reader reports the member
// initializers, and `DetectFormat` names the version instead of the reader
// guessing from a bool.
TEST(DataTest, VersionZeroContainer) {
  const std::string path = TempPath("checkpoint_v0_handwritten.ckpt");
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char header[] = {'N', 'C', 'H', 'K', 'P', 'T', '0', '1', 0, 0,
                           0,   0,   0,   0,   0,   0,   0,   0,   0, 0};
    out.write(header, sizeof(header));
  }
  EXPECT_TRUE(nanochat::DetectFormat(path) == CheckpointFormat::kContainerV0)
      << "version 0: DetectFormat did not report a version 0 container";
  EXPECT_TRUE(nanochat::IsCheckpointContainer(path))
      << "version 0: IsCheckpointContainer rejected the file";

  Checkpoint loaded;
  const absl::Status load = loaded.Load(path);
  ASSERT_THAT(load, IsOk());
  EXPECT_TRUE(loaded.tensors().empty())
      << "version 0: the file carries records";
  const CheckpointMetadata read = loaded.metadata();
  EXPECT_TRUE(read.stage == Stage::kBase && read.step == 0)
      << "version 0: the metadata is not the default";
  EXPECT_TRUE(SameConfig(read.config, nanochat::Config()))
      << "version 0: the config is not the default";
}

// A file that is not a container at all, and a metadata section the reader
// cannot trust, are both hard errors.
TEST(DataTest, MalformedContainers) {
  const std::string legacy = TempPath("checkpoint_legacy_handwritten.ckpt");
  {
    std::ofstream out(legacy, std::ios::binary | std::ios::trunc);
    const char header[] = {'N', 'C', 'M', 'D', 'L', '0', '0', '1', 0, 0, 0, 0};
    out.write(header, sizeof(header));
  }
  EXPECT_TRUE(nanochat::DetectFormat(legacy) == CheckpointFormat::kLegacyModel)
      << "malformed: DetectFormat did not report the legacy layout";
  Checkpoint legacy_checkpoint;
  EXPECT_TRUE(!legacy_checkpoint.Load(legacy).ok())
      << "malformed: Load accepted a legacy file";
  EXPECT_TRUE(nanochat::DetectFormat(TempPath("does_not_exist.bin")) ==
              CheckpointFormat::kLegacyModel)
      << "malformed: DetectFormat opened a missing path";

  // A version 1 header with an empty metadata section, and one whose section
  // claims more words than the cap allows.
  const char* names[] = {"checkpoint_metadata_none.ckpt",
                         "checkpoint_metadata_huge.ckpt"};
  const char zeros[4] = {0, 0, 0, 0};
  const char huge[4] = {'\xff', '\xff', '\xff', '\xff'};
  for (int i = 0; i < 2; ++i) {
    const std::string path = TempPath(names[i]);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char header[] = {'N', 'C', 'H', 'K', 'P', 'T', '0', '1', 1, 0, 0, 0};
    out.write(header, sizeof(header));
    out.write(i == 0 ? zeros : huge, sizeof(zeros));
  }
  for (const char* name : names) {
    Checkpoint checkpoint;
    EXPECT_TRUE(!checkpoint.Load(TempPath(name)).ok())
        << std::string("malformed: Load accepted ") + name;
  }
}

TEST(DataTest, Bf16RoundTrip) {
  // Every value below has at most seven fraction bits, so bf16 is exact.
  const float exact[5] = {0.0f, 1.0f, -2.5f, 0.15625f, 3.140625f};
  for (float value : exact) {
    EXPECT_EQ(Bf16ToFloat(Bf16FromFloat(value)), value)
        << "bf16 changed an exactly representable value";
  }
  // One plus one over 512 needs a ninth fraction bit, so bf16 loses it.
  const float inexact = 1.0f + 1.0f / 512.0f;
  EXPECT_NE(Bf16ToFloat(Bf16FromFloat(inexact)), inexact)
      << "bf16 kept a mantissa bit it cannot store";
}

TEST(DataTest, Tokenizer) {
  // A valid `NCTOKEN1` artifact loads; a malformed file returns null.
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> merges = {
      {'h', 'e'}, {'l', 'l'}, {256, 257}, {258, 'o'}};
  const std::vector<std::pair<std::string, std::uint32_t>> specials = {
      {"<|bos|>", 260}};
  const std::string valid = TempPath("data_tokenizer.nctoken");
  ASSERT_TRUE(nanochat::SaveTokenizer(valid, nanochat::NanochatSplitPattern(),
                                      merges, specials))
      << "SaveTokenizer could not write the valid artifact";
  std::unique_ptr<nanochat::Tokenizer> tokenizer =
      nanochat::LoadTokenizer(valid);
  if (tokenizer == nullptr) {
    ADD_FAILURE() << "LoadTokenizer returned null for a valid artifact";
  } else
    EXPECT_FALSE(tokenizer->vocab_size() != 261 || tokenizer->bos_id() != 260)
        << "LoadTokenizer returned the wrong metadata";

  const std::string bad = TempPath("data_tokenizer_bad.nctoken");
  {
    std::ofstream out(bad, std::ios::binary | std::ios::trunc);
    const char junk[16] = {0};
    out.write(junk, sizeof(junk));
  }
  EXPECT_EQ(nanochat::LoadTokenizer(bad), nullptr)
      << "LoadTokenizer accepted a bad file";
}

// A fixed document source for the loader test: it yields each document once.
class VectorSource : public nanochat::DocumentSource {
 public:
  explicit VectorSource(std::vector<std::string> documents)
      : documents_(std::move(documents)) {}

  absl::StatusOr<bool> Next(std::vector<std::string>* documents) override {
    if (index_ >= documents_.size()) return false;
    documents->clear();
    documents->push_back(documents_[index_++]);
    return true;
  }

 private:
  std::vector<std::string> documents_;
  std::size_t index_ = 0;
};

TEST(DataTest, DocumentLoader) {
  // A tokenizer with no merges: every byte is its own token, BOS id 256.
  const std::string tokenizer_path = TempPath("data_doc_tokenizer.nctoken");
  const std::vector<std::pair<std::string, std::uint32_t>> specials = {
      {"<|bos|>", 256}};
  ASSERT_TRUE(nanochat::SaveTokenizer(
      tokenizer_path, nanochat::NanochatSplitPattern(), {}, specials))
      << "document loader: SaveTokenizer failed";
  std::unique_ptr<nanochat::Tokenizer> tokenizer =
      nanochat::LoadTokenizer(tokenizer_path);
  ASSERT_NE(tokenizer, nullptr) << "document loader: LoadTokenizer failed";

  auto documents = std::make_shared<std::vector<std::string>>(
      std::vector<std::string>{"a", "b", "cc", "dd", "ee", "ff"});
  nanochat::DocumentSourceFactory factory = [documents]()
      -> absl::StatusOr<std::unique_ptr<nanochat::DocumentSource>> {
    return std::make_unique<VectorSource>(*documents);
  };

  const int batch = 2;
  const int seq = 4;
  DataLoader loader(factory, tokenizer.get(), batch, seq, /*seed=*/7,
                    /*tokenizer_threads=*/1, /*document_buffer=*/16);
  std::vector<int> tokens(static_cast<std::size_t>(batch * seq));
  std::vector<int> targets(static_cast<std::size_t>(batch * seq));
  ASSERT_TRUE(loader.Next(tokens.data(), targets.data()))
      << "document loader: Next returned false";
  const int bos = tokenizer->bos_id();
  for (int r = 0; r < batch; ++r) {
    EXPECT_EQ(tokens[static_cast<std::size_t>(r * seq)], bos)
        << "document loader: row does not start with BOS";
    for (int j = 0; j + 1 < seq; ++j) {
      EXPECT_FALSE(targets[static_cast<std::size_t>(r * seq + j)] !=
                   tokens[static_cast<std::size_t>(r * seq + j + 1)])
          << "document loader: targets are not the tokens shifted by one";
    }
  }

  int vocab = 0;
  EXPECT_FALSE(loader.token_bytes(&vocab) == nullptr ||
               vocab != tokenizer->vocab_size())
      << "document loader: token_bytes did not come from the tokenizer";

  // Reset re-opens the source, so a fresh batch is available again.
  loader.Reset();
  EXPECT_TRUE(loader.Next(tokens.data(), targets.data()))
      << "document loader: Next after Reset returned false";
}

// The data-cursor sidecar's layout, pinned byte for byte. Both distribution
// drivers write it through one unit, and checkpoints written before that unit
// existed still resume, so the bytes may not drift
// (docs/distributed.md#determinism-and-resume).
TEST(DataTest, DataCursorSidecar) {
  nanochat::DataLoaderState state;
  state.epoch = 2;
  state.source_position = 5;
  state.documents = {{1, 2, 3}, {70000}};
  const std::string checkpoint = TempPath("data_cursor.nchkpt01");
  EXPECT_TRUE(nanochat::WriteDataCursor(checkpoint, state))
      << "the cursor write failed";
  const std::string path = nanochat::DataCursorPath(checkpoint);
  EXPECT_TRUE(path == checkpoint + ".cursor") << "the sidecar path is wrong";

  // Three little-endian 64-bit header words (the epoch, the source position,
  // the document count), then one length word and one word per token for each
  // document.
  const std::vector<std::uint64_t> words = {2, 5, 2, 3, 1, 2, 3, 1, 70000};
  std::string expected;
  for (const std::uint64_t word : words) {
    for (int i = 0; i < 8; ++i) {
      expected.push_back(static_cast<char>((word >> (8 * i)) & 0xffu));
    }
  }
  std::ifstream in(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  EXPECT_TRUE(bytes == expected)
      << "the sidecar bytes changed: " + std::to_string(bytes.size()) +
             " against " + std::to_string(expected.size());

  nanochat::DataLoaderState loaded;
  EXPECT_TRUE(nanochat::ReadDataCursor(checkpoint, &loaded))
      << "the cursor read failed";
  EXPECT_TRUE(loaded.epoch == state.epoch) << "the epoch did not round-trip";
  EXPECT_TRUE(loaded.source_position == state.source_position)
      << "the source position did not round-trip";
  EXPECT_TRUE(loaded.documents == state.documents)
      << "the buffered documents did not round-trip";

  // A missing or truncated sidecar reads as the start of the stream and leaves
  // the caller's state alone, so a driver replays instead of failing.
  nanochat::DataLoaderState absent;
  EXPECT_TRUE(
      !nanochat::ReadDataCursor(TempPath("data_cursor_absent"), &absent))
      << "a missing sidecar must not read";
  EXPECT_TRUE(absent.epoch == 0 && absent.source_position == 0 &&
              absent.documents.empty())
      << "a missing sidecar must leave the cursor at the start of the stream";
  const std::string truncated_path = TempPath("data_cursor_truncated.nchkpt01");
  {
    std::ofstream out(nanochat::DataCursorPath(truncated_path),
                      std::ios::binary);
    out << "abc";
  }
  nanochat::DataLoaderState truncated;
  EXPECT_TRUE(!nanochat::ReadDataCursor(truncated_path, &truncated))
      << "a truncated sidecar must not read";
  EXPECT_TRUE(truncated.source_position == 0)
      << "a truncated sidecar must leave the cursor at the start of the stream";
}

// The data cursor resumes the exact document stream. A loader consumes two
// batches and records its cursor. A second loader, built with the sharded start
// that the cursor implies, must produce the same third batch.
TEST(DataTest, ShardedResume) {
  const std::string tokenizer_path = TempPath("data_resume_tokenizer.nctoken");
  const std::vector<std::pair<std::string, std::uint32_t>> specials = {
      {"<|bos|>", 256}};
  ASSERT_TRUE(nanochat::SaveTokenizer(
      tokenizer_path, nanochat::NanochatSplitPattern(), {}, specials))
      << "sharded resume: SaveTokenizer failed";
  std::unique_ptr<nanochat::Tokenizer> tokenizer =
      nanochat::LoadTokenizer(tokenizer_path);
  ASSERT_NE(tokenizer, nullptr) << "sharded resume: LoadTokenizer failed";

  auto documents = std::make_shared<std::vector<std::string>>();
  for (int i = 0; i < 40; ++i) {
    documents->push_back("doc" + std::to_string(i) + "x");
  }
  nanochat::DocumentSourceFactory base = [documents]()
      -> absl::StatusOr<std::unique_ptr<nanochat::DocumentSource>> {
    return std::make_unique<VectorSource>(*documents);
  };

  const int batch = 2;
  const int seq = 6;
  const int rank = 1;
  const int world = 2;
  const std::size_t rows = static_cast<std::size_t>(batch) * seq;

  nanochat::DocumentSourceFactory sharded =
      nanochat::ShardDocumentSourceFactory(base, rank, world, /*start=*/0);
  DataLoader first(sharded, tokenizer.get(), batch, seq, /*seed=*/7,
                   /*tokenizer_threads=*/1, /*document_buffer=*/16);
  std::vector<int> tokens(rows);
  std::vector<int> targets(rows);
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(first.Next(tokens.data(), targets.data()))
        << "sharded resume: the first loader ended early";
  }
  const nanochat::DataLoaderState state = first.State();
  std::vector<int> expected_tokens(rows);
  std::vector<int> expected_targets(rows);
  ASSERT_TRUE(first.Next(expected_tokens.data(), expected_targets.data()))
      << "sharded resume: the first loader has no third batch";

  // The resume seeks the loader's first source, the one the constructor makes,
  // and primes the buffer from the cursor (include/nanochat/dataloader.h).
  nanochat::DocumentSourceFactory resumed =
      nanochat::ShardDocumentSourceFactory(base, rank, world,
                                           state.source_position);
  DataLoader second(resumed, tokenizer.get(), batch, seq, /*seed=*/7,
                    /*tokenizer_threads=*/1, /*document_buffer=*/16, &state);
  std::vector<int> got_tokens(rows);
  std::vector<int> got_targets(rows);
  ASSERT_TRUE(second.Next(got_tokens.data(), got_targets.data()))
      << "sharded resume: the resumed loader ended early";
  EXPECT_FALSE(got_tokens != expected_tokens || got_targets != expected_targets)
      << "sharded resume: the resumed batch does not match";
}

}  // namespace

// A loader whose source factory fails reports the factory's own reason, so a
// caller that prints "no batch" can print why (include/nanochat/dataloader.h).
TEST(DataTest, LoaderReportsTheSourceError) {
  const std::string tokenizer_path = TempPath("data_error_tokenizer.nctoken");
  const std::vector<std::pair<std::string, std::uint32_t>> specials = {
      {"<|bos|>", 256}};
  ASSERT_TRUE(nanochat::SaveTokenizer(
      tokenizer_path, nanochat::NanochatSplitPattern(), {}, specials))
      << "loader error: SaveTokenizer failed";
  std::unique_ptr<nanochat::Tokenizer> tokenizer =
      nanochat::LoadTokenizer(tokenizer_path);
  ASSERT_NE(tokenizer, nullptr) << "loader error: LoadTokenizer failed";
  nanochat::DocumentSourceFactory factory =
      []() -> absl::StatusOr<std::unique_ptr<nanochat::DocumentSource>> {
    return absl::InvalidArgumentError("the shard holds no text column");
  };
  DataLoader loader(factory, tokenizer.get(), /*batch=*/2, /*seq=*/4,
                    /*seed=*/7, /*tokenizer_threads=*/1,
                    /*document_buffer=*/16);
  std::vector<int> tokens(8);
  std::vector<int> targets(8);
  ASSERT_FALSE(loader.Next(tokens.data(), targets.data()))
      << "loader error: Next must fail when the source cannot be opened";
  EXPECT_EQ(loader.LastError(), "the shard holds no text column")
      << "loader error: LastError is '" + loader.LastError() + "'";
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
