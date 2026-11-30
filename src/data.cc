// The self-describing checkpoint container and the document-mode `DataLoader`.
//
// Everything here is host-side; it only reads and writes little-endian bytes.
// The loader reads parquet documents and tokenizes them during the run, so no
// pre-tokenized shard is needed.
//
// A rejection is an `absl::Status`. The document sources are the one shape that
// keeps `bool`, because `DocumentSource` in `include/nanochat/dataloader.h`
// fixes it, and each one converts at its own edge
// (`docs/dependency-admission.md`, the migration).
//
// `LoadTokenizer` lives in the `tokenizer` library
// (src/tokenizer/tokenizer.cc); this file does not define it.

#include "nanochat/data.h"
#include "nanochat/config_validate.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanochat/dataloader.h"
#include "nanochat/fields.h"
#include "nanochat/tokenizer.h"

namespace nanochat {
namespace {

// --- Little-endian stream helpers ------------------------------------------

void WriteU16(std::ostream& out, std::uint16_t value) {
  const unsigned char bytes[2] = {
      static_cast<unsigned char>(value & 0xffu),
      static_cast<unsigned char>((value >> 8) & 0xffu)};
  out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void WriteU32(std::ostream& out, std::uint32_t value) {
  const unsigned char bytes[4] = {
      static_cast<unsigned char>(value & 0xffu),
      static_cast<unsigned char>((value >> 8) & 0xffu),
      static_cast<unsigned char>((value >> 16) & 0xffu),
      static_cast<unsigned char>((value >> 24) & 0xffu)};
  out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void WriteU64(std::ostream& out, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    const unsigned char byte =
        static_cast<unsigned char>((value >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char*>(&byte), 1);
  }
}

void WriteI64(std::ostream& out, std::int64_t value) {
  WriteU64(out, static_cast<std::uint64_t>(value));
}

bool ReadBytes(std::istream& in, void* out, std::size_t count) {
  in.read(static_cast<char*>(out), static_cast<std::streamsize>(count));
  return static_cast<std::size_t>(in.gcount()) == count;
}

bool ReadU16(std::istream& in, std::uint16_t* value) {
  unsigned char bytes[2];
  if (!ReadBytes(in, bytes, sizeof(bytes))) return false;
  *value = static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8));
  return true;
}

bool ReadU32(std::istream& in, std::uint32_t* value) {
  unsigned char bytes[4];
  if (!ReadBytes(in, bytes, sizeof(bytes))) return false;
  *value = static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
  return true;
}

bool ReadU64(std::istream& in, std::uint64_t* value) {
  unsigned char bytes[8];
  if (!ReadBytes(in, bytes, sizeof(bytes))) return false;
  std::uint64_t result = 0;
  for (int i = 0; i < 8; ++i) {
    result |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  }
  *value = result;
  return true;
}

bool ReadI64(std::istream& in, std::int64_t* value) {
  std::uint64_t raw = 0;
  if (!ReadU64(in, &raw)) return false;
  *value = static_cast<std::int64_t>(raw);
  return true;
}

// Writes the name, dtype, rank, and dimensions that an attribute and a record
// share.
void WriteNameDTypeShape(std::ostream& out, const std::string& name,
                         DType dtype, const std::vector<std::int64_t>& shape) {
  const std::size_t clipped = std::min<std::size_t>(name.size(), 0xffffu);
  WriteU16(out, static_cast<std::uint16_t>(clipped));
  out.write(name.data(), static_cast<std::streamsize>(clipped));
  WriteU32(out, static_cast<std::uint32_t>(dtype));
  WriteU32(out, static_cast<std::uint32_t>(shape.size()));
  for (std::int64_t dim : shape) WriteI64(out, dim);
}

// Writes the payload byte count and the payload.
void WritePayload(std::ostream& out, const std::vector<std::byte>& data) {
  WriteU64(out, static_cast<std::uint64_t>(data.size()));
  if (!data.empty()) {
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
  }
}

// Writes one attribute record. An attribute has no attribute block.
void WriteAttribute(std::ostream& out, const TensorAttribute& attribute) {
  WriteNameDTypeShape(out, attribute.name, attribute.dtype, attribute.shape);
  WritePayload(out, attribute.data);
}

// Writes one self-describing record: name, dtype, shape, the attribute block,
// and the raw payload. Parameter records and optimizer-state records share this
// layout.
void WriteRecord(std::ostream& out, const TensorRecord& record) {
  WriteNameDTypeShape(out, record.name, record.dtype, record.shape);
  WriteU32(out, static_cast<std::uint32_t>(record.attributes.size()));
  for (const TensorAttribute& attribute : record.attributes) {
    WriteAttribute(out, attribute);
  }
  WritePayload(out, record.data);
}

// Reads one self-describing record. On failure it writes a short reason to
// `error` and returns false.

// Reads a name, dtype, rank, and dimensions. An attribute and a record share
// this prefix.
[[nodiscard]] absl::Status ReadNameDTypeShape(
    std::istream& in, std::string* name, DType* dtype,
    std::vector<std::int64_t>* shape) {
  std::uint16_t name_len = 0;
  if (!ReadU16(in, &name_len)) {
    return absl::InvalidArgumentError("truncated record name");
  }
  name->resize(name_len);
  if (name_len > 0 && !ReadBytes(in, name->data(), name_len)) {
    return absl::InvalidArgumentError("truncated record name");
  }
  std::uint32_t raw_dtype = 0;
  std::uint32_t rank = 0;
  if (!ReadU32(in, &raw_dtype) || !ReadU32(in, &rank)) {
    return absl::InvalidArgumentError("truncated record header");
  }
  const DType read_dtype = static_cast<DType>(raw_dtype);
  if (!IsStorageDType(read_dtype)) {
    return absl::InvalidArgumentError("unknown checkpoint dtype");
  }
  if (rank > 8) {
    return absl::InvalidArgumentError("checkpoint rank is too large");
  }
  *dtype = read_dtype;
  shape->resize(rank);
  for (std::uint32_t d = 0; d < rank; ++d) {
    if (!ReadI64(in, &(*shape)[d])) {
      return absl::InvalidArgumentError("truncated record shape");
    }
    if ((*shape)[d] < 0) {
      return absl::InvalidArgumentError("negative checkpoint dimension");
    }
  }
  return absl::Status();
}

// Reads the payload byte count and the payload.
[[nodiscard]] absl::Status ReadPayload(std::istream& in,
                                       std::vector<std::byte>* data) {
  std::uint64_t data_bytes = 0;
  if (!ReadU64(in, &data_bytes)) {
    return absl::InvalidArgumentError("truncated record payload size");
  }
  data->resize(static_cast<std::size_t>(data_bytes));
  if (data_bytes > 0 && !ReadBytes(in, data->data(), data_bytes)) {
    return absl::InvalidArgumentError("truncated record payload");
  }
  return absl::Status();
}

// Reads one attribute record. An attribute has no attribute block.
[[nodiscard]] absl::Status ReadAttribute(std::istream& in,
                                         TensorAttribute* attribute) {
  absl::Status status = ReadNameDTypeShape(
      in, &attribute->name, &attribute->dtype, &attribute->shape);
  if (!status.ok()) return status;
  return ReadPayload(in, &attribute->data);
}

[[nodiscard]] absl::Status ReadRecord(std::istream& in, TensorRecord* record) {
  absl::Status status =
      ReadNameDTypeShape(in, &record->name, &record->dtype, &record->shape);
  if (!status.ok()) return status;
  // The block is small in practice: an int8 record carries one attribute. Cap
  // the count so a malformed file cannot force a large allocation.
  constexpr std::uint32_t kMaxAttributes = 64;
  std::uint32_t attribute_count = 0;
  if (!ReadU32(in, &attribute_count)) {
    return absl::InvalidArgumentError("truncated record attribute count");
  }
  if (attribute_count > kMaxAttributes) {
    return absl::InvalidArgumentError(
        "checkpoint attribute count is too large");
  }
  record->attributes.resize(attribute_count);
  for (TensorAttribute& attribute : record->attributes) {
    status = ReadAttribute(in, &attribute);
    if (!status.ok()) return status;
  }
  return ReadPayload(in, &record->data);
}

constexpr char kCheckpointMagic[8] = {'N', 'C', 'H', 'K', 'P', 'T', '0', '1'};

// The version word names the layout inside the magic's layout family. Version 0
// is the container with no metadata section; version 1 adds it between the
// header and the parameter count. The magic stays `NCHKPT01` for both (open
// decision O5), so a mismatched pair can only be a legacy magic beside a
// container version word, which `DetectFormat` reports as `kLegacyModel` and
// `Load` rejects.
constexpr std::uint32_t kContainerVersion0 = 0;
constexpr std::uint32_t kContainerVersion1 = 1;

// Reports a fact about the file that `Checkpoint::Load` does not act on. The
// container has no logger, so the metadata reader writes its one warning per
// load to stderr: returning it as an error would turn "a newer file" into a
// failure, and a caller that never sees it would not know the block grew.
void Warn(const std::string& message) {
  std::fprintf(stderr, "checkpoint: warning: %s\n", message.c_str());
}

// Reads the metadata block of a version 1 file: the word count, then the words
// . Both directions of drift are accepted, because a
// checkpoint that already sits on the Hub has to keep loading: a shorter block
// keeps the member initializers and reports the fields it did not carry, and a
// longer block reports the trailing words this build does not know. A bad value
// inside the block is a hard error, and `metadata` is then unusable
// (`Checkpoint::Load` drops it and fails).
[[nodiscard]] absl::Status ReadMetadata(std::istream& in,
                                        CheckpointMetadata* metadata,
                                        const std::string& path) {
  auto bad = [&](const std::string& reason) {
    return absl::InvalidArgumentError(reason + ": " + path);
  };
  std::uint32_t num_words = 0;
  if (!ReadU32(in, &num_words)) {
    return bad("truncated checkpoint metadata header");
  }
  // A version 1 file always writes the block, so an empty one is a corrupted
  // header and not a file from an older writer.
  if (num_words == 0) return bad("checkpoint metadata section is empty");
  // The block length comes from the file, so the cap is checked before any word
  // is allocated or visited (rule 3).
  if (num_words > kMaxBlockWords) {
    return bad("checkpoint metadata section is too large");
  }
  std::vector<std::uint32_t> words(num_words);
  for (std::uint32_t i = 0; i < num_words; ++i) {
    if (!ReadU32(in, &words[i])) return bad("truncated checkpoint metadata");
  }
  const IFields::ReadResult result = metadata->Read(words, 0);
  if (result.pos == 0) return bad("invalid checkpoint metadata");
  if (result.extra_u32 != 0) {
    // The data is newer than this build: accept it and count what it carried
    // (design decision D6). One line per load, not one per word.
    Warn(path + " carries " + std::to_string(result.extra_u32) +
         " metadata word(s) this build does not know; loading anyway");
  }
  // The recorded config is the run config, so an impossible one is a hard
  // error at the load and not a surprise at the first GEMM.
  const absl::Status valid = ValidateConfig(metadata->config);
  if (!valid.ok()) {
    return bad("checkpoint metadata config is invalid (" +
               std::string(valid.message()) + ")");
  }
  return absl::Status();
}

}  // namespace

// ---------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------

bool IsCheckpointContainer(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[sizeof(kCheckpointMagic)] = {};
  return ReadBytes(in, magic, sizeof(magic)) &&
         std::memcmp(magic, kCheckpointMagic, sizeof(magic)) == 0;
}

CheckpointFormat DetectFormat(const std::string& path) {
  // The magic names the layout family, and `IsCheckpointContainer` is its one
  // check in the tree. A legacy `NCMDL001` file, and anything else that does
  // not start with the container magic, reads as `kLegacyModel` here and the
  // reader then reports the bad magic itself.
  if (!IsCheckpointContainer(path)) return CheckpointFormat::kLegacyModel;

  std::ifstream in(path, std::ios::binary);
  if (!in) return CheckpointFormat::kContainerV0;
  char magic[sizeof(kCheckpointMagic)] = {};
  std::uint32_t version = 0;
  if (!ReadBytes(in, magic, sizeof(magic)) || !ReadU32(in, &version)) {
    // The magic is there and the version word is not. Report the oldest layout
    // so `Load` reads the version word itself and reports the truncation
    // instead of this probe.
    return CheckpointFormat::kContainerV0;
  }
  if (version == kContainerVersion0) return CheckpointFormat::kContainerV0;
  // A version above 1 is newer than this build, so it reads as the newest
  // layout the enum has and the reader then rejects the version word, which is
  // the hard error open decision O5 asks for.
  return CheckpointFormat::kContainerV1;
}

namespace {

// The three sections of a container, read together so that a failure leaves the
// caller's checkpoint untouched.
struct ContainerContents {
  CheckpointMetadata metadata;
  std::vector<TensorRecord> tensors;
  std::vector<TensorRecord> optimizer_state;
};

[[nodiscard]] absl::StatusOr<ContainerContents> ReadContainer(
    const std::string& path, bool with_optimizer_state) {
  // The layout is chosen by one value, not by a bool.
  const CheckpointFormat format = DetectFormat(path);
  if (format == CheckpointFormat::kLegacyModel) {
    return absl::InvalidArgumentError("bad checkpoint magic: " + path);
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return absl::FailedPreconditionError("cannot open checkpoint: " + path);
  }

  char magic[8];
  if (!ReadBytes(in, magic, sizeof(magic)) ||
      std::memcmp(magic, kCheckpointMagic, sizeof(magic)) != 0) {
    return absl::InvalidArgumentError("bad checkpoint magic: " + path);
  }
  std::uint32_t version = 0;
  if (!ReadU32(in, &version)) {
    return absl::InvalidArgumentError("truncated checkpoint header: " + path);
  }
  if (version != kContainerVersion0 && version != kContainerVersion1) {
    return absl::InvalidArgumentError("unsupported checkpoint version " +
                                      std::to_string(version) + ": " + path);
  }
  // The magic names the layout family and the version word names the layout
  // inside it, so a pair that disagrees is a hard error. Under
  // open decision O5 the magic stays the same for both versions, so this only
  // catches a file that changed between the two reads.
  if ((format == CheckpointFormat::kContainerV1) !=
      (version == kContainerVersion1)) {
    return absl::InvalidArgumentError(
        "checkpoint magic and version disagree: " + path);
  }

  // A version 0 file has no metadata section, so it reads as the member
  // initializers of `CheckpointMetadata` and every field stays defined
  // . A version 1 file carries the block between the header and
  // the parameter count.
  ContainerContents contents;
  if (format == CheckpointFormat::kContainerV1) {
    absl::Status status = ReadMetadata(in, &contents.metadata, path);
    if (!status.ok()) return status;
  }

  std::uint32_t count = 0;
  if (!ReadU32(in, &count)) {
    return absl::InvalidArgumentError("truncated checkpoint header: " + path);
  }

  contents.tensors.reserve(count);
  for (std::uint32_t r = 0; r < count; ++r) {
    TensorRecord record;
    const absl::Status status = ReadRecord(in, &record);
    if (!status.ok()) {
      return absl::InvalidArgumentError(
          "checkpoint " + std::string(status.message()) + ": " + path);
    }
    contents.tensors.push_back(std::move(record));
  }

  // The optimizer-state section is optional. A parameter-only file ends after
  // the parameter records; a file with optimizer state carries a second count
  // and its records. This keeps every parameter-only file loadable. A
  // parameter-only read stops here, so it tolerates a truncated optimizer
  // section.
  if (with_optimizer_state && in.peek() != std::char_traits<char>::eof()) {
    std::uint32_t state_count = 0;
    if (!ReadU32(in, &state_count)) {
      return absl::InvalidArgumentError(
          "truncated checkpoint optimizer-state header: " + path);
    }
    contents.optimizer_state.reserve(state_count);
    for (std::uint32_t r = 0; r < state_count; ++r) {
      TensorRecord record;
      const absl::Status status = ReadRecord(in, &record);
      if (!status.ok()) {
        return absl::InvalidArgumentError("checkpoint optimizer state " +
                                          std::string(status.message()) + ": " +
                                          path);
      }
      contents.optimizer_state.push_back(std::move(record));
    }
  }
  return contents;
}

}  // namespace

absl::Status Checkpoint::Load(const std::string& path,
                              bool with_optimizer_state) {
  // The three sections are read into locals, so a failure leaves the checkpoint
  // exactly as it was (design decision D7: no partial load).
  absl::StatusOr<ContainerContents> contents =
      ReadContainer(path, with_optimizer_state);
  if (!contents.ok()) return contents.status();
  tensors_ = std::move(contents->tensors);
  optimizer_state_ = std::move(contents->optimizer_state);
  metadata_ = std::move(contents->metadata);
  return absl::Status();
}

absl::Status Checkpoint::Save(const std::string& path) const {
  // The metadata block is what version 1 adds, so a value the block cannot
  // carry makes `Write` return an empty stream: the file is then never created,
  // instead of carrying a partial block (design decision D7).
  const std::vector<std::uint32_t> metadata_words = metadata_.Write();
  if (metadata_words.empty() || metadata_words.size() > kMaxBlockWords) {
    return absl::InvalidArgumentError(
        "checkpoint metadata block cannot be carried: " + path);
  }
  // The recorded config is the run config, so an impossible one fails before
  // the write and not at the first GEMM after a load.
  const absl::Status valid = ValidateConfig(metadata_.config);
  if (!valid.ok()) {
    return absl::InvalidArgumentError(
        "checkpoint metadata config is invalid (" +
        std::string(valid.message()) + "): " + path);
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return absl::FailedPreconditionError(
        "cannot open checkpoint for writing: " + path);
  }

  // The header, then the metadata block, then the version 0 record stream
  // unchanged. The record framing is byte identical in both versions, so
  // nothing below this line moved.
  out.write(kCheckpointMagic, sizeof(kCheckpointMagic));
  WriteU32(out, kContainerVersion1);
  WriteU32(out, static_cast<std::uint32_t>(metadata_words.size()));
  for (std::uint32_t word : metadata_words) WriteU32(out, word);
  WriteU32(out, static_cast<std::uint32_t>(tensors_.size()));
  for (const TensorRecord& record : tensors_) WriteRecord(out, record);
  // The optimizer-state section follows the parameters. A parameter-only save
  // writes a zero count and stays loadable.
  WriteU32(out, static_cast<std::uint32_t>(optimizer_state_.size()));
  for (const TensorRecord& record : optimizer_state_) WriteRecord(out, record);
  if (!out) {
    return absl::FailedPreconditionError(
        "cannot write the checkpoint container: " + path);
  }
  return absl::Status();
}

const TensorRecord* Checkpoint::Find(std::string_view name) const {
  for (const TensorRecord& record : tensors_) {
    if (record.name == name) return &record;
  }
  return nullptr;
}

TensorRecord* Checkpoint::Find(std::string_view name) {
  for (TensorRecord& record : tensors_) {
    if (record.name == name) return &record;
  }
  return nullptr;
}

void Checkpoint::Add(TensorRecord record) {
  tensors_.push_back(std::move(record));
}

// ---------------------------------------------------------------------------
// DataLoader
// ---------------------------------------------------------------------------
//
// Document mode. A producer thread reads documents, tokenizes them with the
// reference encoder, and pushes them into a bounded deque. The consumer packs
// every row with the reference BOS-aligned best-fit rule: refill to
// `document_buffer`, take the largest document that fits, and crop the shortest
// document when none fits. `tokens` is the row and `targets` is its
// one-position shift.

struct DataLoader::Impl {
  DocumentSourceFactory source_factory;
  const Tokenizer* tokenizer = nullptr;
  int tokenizer_threads = 1;
  std::size_t document_buffer = 1000;
  std::uint64_t seed = 42;

  // The data cursor. `epoch` counts the `Reset` calls. The resume cursor is the
  // encoded `documents` buffer plus the source position, so `State` can
  // snapshot it consistently.
  std::int64_t epoch = 0;

  std::thread producer;
  std::mutex mutex;
  // The producer holds this gate across a source read, its encode, and the
  // push. `State` locks the gate too, so a snapshot never catches a read that
  // has not reached the buffer yet.
  std::mutex producer_gate;
  std::condition_variable space_available;
  std::condition_variable data_available;
  std::deque<std::vector<int>> documents;
  std::unique_ptr<DocumentSource> source;
  bool producer_done = false;
  bool stop = false;
  std::string producer_error;
  // The next encoded batch, read and encoded ahead of the moment it is wanted.
  // The producer thread is its only writer. A refill costs the tokenizer tens
  // of milliseconds on four cores, and the device waits for the whole of it
  // whenever the buffer is empty; doing the work early puts it under the
  // previous steps' device work instead.
  std::vector<std::vector<int>> pending;
  bool pending_ready = false;
  // The source position just after the batch that reached `documents` last. The
  // snapshot reports this rather than the source's live position, which a
  // prefetched batch has already advanced, so a resume replays exactly the
  // documents the buffer does not already hold.
  std::int64_t committed_position = 0;
  // The reason the consumer's last `Next` failed, written by the consumer
  // thread only, so it needs no lock.
  std::string last_error;

  ~Impl() { StopProducer(); }

  // Encodes one document batch. `tokenizer_threads` workers keep the producer
  // ahead of the training step. The result order matches `batch`.
  void EncodeBatch(const std::vector<std::string>& batch,
                   std::vector<std::vector<int>>* out) {
    const std::size_t count = batch.size();
    if (count == 0) return;
    const int bos = tokenizer != nullptr ? tokenizer->bos_id() : -1;
    if (tokenizer_threads <= 1 || count == 1) {
      for (std::size_t i = 0; i < count; ++i) {
        (*out)[i] = tokenizer->Encode(batch[i], bos);
      }
      return;
    }
    std::atomic<std::size_t> next{0};
    auto worker = [&]() {
      for (;;) {
        const std::size_t i = next.fetch_add(1);
        if (i >= count) break;
        (*out)[i] = tokenizer->Encode(batch[i], bos);
      }
    };
    std::vector<std::thread> pool;
    const int workers =
        std::min<int>(tokenizer_threads, static_cast<int>(count));
    for (int t = 1; t < workers; ++t) pool.emplace_back(worker);
    worker();
    for (std::thread& thread : pool) thread.join();
  }

  void ProducerLoop() {
    while (true) {
      // Read and encode the next batch before it is wanted. The append below
      // still happens at the moment the consumer's buffer runs low, so the
      // buffer holds the same documents in the same order at every placement
      // and the packing does not move.
      if (!pending_ready) {
        std::vector<std::string> batch;
        absl::StatusOr<bool> filled(false);
        if (source != nullptr) filled = source->Next(&batch);
        if (!filled.ok() || !*filled) {
          std::lock_guard<std::mutex> lock(mutex);
          if (!filled.ok()) {
            producer_error = std::string(filled.status().message());
          }
          producer_done = true;
          data_available.notify_all();
          break;
        }
        std::vector<std::vector<int>> encoded(batch.size());
        EncodeBatch(batch, &encoded);
        pending = std::move(encoded);
        pending_ready = true;
        {
          std::lock_guard<std::mutex> lock(mutex);
          if (stop) break;
        }
        if (pending.empty()) {
          // A source batch with nothing for this rank: drop it and read again,
          // which is what the reference's refill loop does.
          pending_ready = false;
          continue;
        }
      }
      {
        std::unique_lock<std::mutex> lock(mutex);
        space_available.wait(lock, [this] {
          return stop || documents.size() < document_buffer;
        });
        if (stop) break;
      }
      // The gate spans the push, and `State` takes the same gate, so a snapshot
      // never sees a batch that has not reached the buffer. The read and the
      // encode are already done, so the gate is held for a move only.
      std::lock_guard<std::mutex> gate(producer_gate);
      std::lock_guard<std::mutex> lock(mutex);
      if (stop) break;
      for (std::vector<int>& document : pending) {
        documents.push_back(std::move(document));
      }
      pending.clear();
      pending_ready = false;
      committed_position = source != nullptr ? source->position() : 0;
      data_available.notify_all();
    }
  }

  void StartProducer() {
    absl::StatusOr<std::unique_ptr<DocumentSource>> opened =
        absl::FailedPreconditionError("cannot open the document source");
    if (source_factory != nullptr) opened = source_factory();
    if (!opened.ok()) {
      producer_done = true;
      const std::string reason(opened.status().message());
      producer_error =
          reason.empty() ? "cannot open the document source" : reason;
      return;
    }
    source = std::move(*opened);
    producer_done = false;
    stop = false;
    producer_error.clear();
    pending_ready = false;
    pending.clear();
    committed_position = source->position();
    producer = std::thread([this]() { ProducerLoop(); });
  }

  void StopProducer() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
      documents.clear();
      space_available.notify_all();
      data_available.notify_all();
    }
    if (producer.joinable()) producer.join();
    // After the join the producer thread is gone, so the prefetched batch is
    // the producer's to drop and nobody else reads it.
    pending.clear();
    pending_ready = false;
  }

  [[nodiscard]] absl::StatusOr<bool> NextDocuments(int batch, int seq,
                                                   int* tokens, int* targets) {
    if (source == nullptr) {
      // The producer could not open the source. `producer_error` carries its
      // reason, which is empty when the factory returned null silently.
      return absl::UnknownError(producer_error);
    }
    const std::size_t capacity = static_cast<std::size_t>(seq) + 1;
    std::vector<int> row(capacity);
    std::unique_lock<std::mutex> lock(mutex);
    for (int r = 0; r < batch; ++r) {
      std::size_t pos = 0;
      while (pos < capacity) {
        // Refill to `document_buffer` before each placement, the same wait as
        // the reference `while len(doc_buffer) < buffer_size`. The producer
        // pulls whole source batches, so both sides see the same buffer.
        data_available.wait(lock, [this] {
          return documents.size() >= document_buffer || producer_done || stop;
        });
        if (documents.empty()) {
          // A clean end of input is `false` with an ok status; a producer
          // failure carries its reason.
          if (producer_done && !producer_error.empty()) {
            return absl::UnknownError(producer_error);
          }
          return false;
        }
        const std::size_t remaining = capacity - pos;
        // Pick the largest document that fits entirely.
        std::size_t best = documents.size();
        std::size_t best_len = 0;
        for (std::size_t i = 0; i < documents.size(); ++i) {
          const std::size_t length = documents[i].size();
          if (length <= remaining && length > best_len) {
            best = i;
            best_len = length;
          }
        }
        if (best < documents.size()) {
          std::copy(documents[best].begin(), documents[best].end(),
                    row.begin() + static_cast<std::ptrdiff_t>(pos));
          pos += best_len;
          documents.erase(documents.begin() +
                          static_cast<std::ptrdiff_t>(best));
        } else {
          // Crop the shortest document to fill the row exactly.
          std::size_t shortest = 0;
          for (std::size_t i = 1; i < documents.size(); ++i) {
            if (documents[i].size() < documents[shortest].size()) shortest = i;
          }
          const std::size_t take =
              std::min(remaining, documents[shortest].size());
          std::copy(
              documents[shortest].begin(),
              documents[shortest].begin() + static_cast<std::ptrdiff_t>(take),
              row.begin() + static_cast<std::ptrdiff_t>(pos));
          pos += take;
          documents.erase(documents.begin() +
                          static_cast<std::ptrdiff_t>(shortest));
        }
        space_available.notify_all();
      }
      for (int j = 0; j < seq; ++j) {
        const std::size_t base =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(seq);
        tokens[base + static_cast<std::size_t>(j)] =
            row[static_cast<std::size_t>(j)];
        targets[base + static_cast<std::size_t>(j)] =
            row[static_cast<std::size_t>(j) + 1];
      }
    }
    return true;
  }

  // A consistent snapshot of the cursor. The gate keeps the producer from
  // reading a batch that is not yet in the buffer, so the restored buffer and
  // position replay the packing exactly.
  DataLoaderState Snapshot() {
    DataLoaderState state;
    std::lock_guard<std::mutex> gate(producer_gate);
    std::lock_guard<std::mutex> lock(mutex);
    state.epoch = epoch;
    // The commit point, not the source's live position: a prefetched batch has
    // advanced the source past the documents that reached the buffer.
    state.source_position = source != nullptr ? committed_position : 0;
    state.documents.assign(documents.begin(), documents.end());
    return state;
  }

  void ResetDocuments() {
    StopProducer();
    {
      std::lock_guard<std::mutex> lock(mutex);
      documents.clear();
      producer_done = false;
      producer_error.clear();
      last_error.clear();
      stop = false;
      // A new epoch restarts the cursor.
      ++epoch;
    }
    StartProducer();
  }
};

DataLoader::DataLoader(DocumentSourceFactory source_factory,
                       const Tokenizer* tokenizer, int batch, int seq,
                       std::uint64_t seed, int tokenizer_threads,
                       std::size_t document_buffer,
                       const DataLoaderState* restore)
    : impl_(std::make_unique<Impl>()), batch_(batch), seq_(seq) {
  impl_->source_factory = std::move(source_factory);
  impl_->tokenizer = tokenizer;
  impl_->tokenizer_threads = tokenizer_threads > 0 ? tokenizer_threads : 1;
  impl_->document_buffer = document_buffer == 0 ? 1 : document_buffer;
  impl_->seed = seed;
  if (restore != nullptr) {
    // Prime the epoch and the encoded buffer before the producer starts. The
    // caller built `source_factory` to seek to `source_position`.
    impl_->epoch = restore->epoch;
    impl_->documents.assign(restore->documents.begin(),
                            restore->documents.end());
  }
  impl_->StartProducer();
}

DataLoader::~DataLoader() = default;

bool DataLoader::Next(int* tokens, int* targets) {
  if (tokens == nullptr || targets == nullptr || impl_ == nullptr) return false;
  if (batch_ <= 0 || seq_ <= 0) return false;
  const absl::StatusOr<bool> filled =
      impl_->NextDocuments(batch_, seq_, tokens, targets);
  impl_->last_error =
      filled.ok() ? std::string() : std::string(filled.status().message());
  return filled.ok() && *filled;
}

std::string DataLoader::LastError() const {
  if (impl_ == nullptr) return std::string();
  return impl_->last_error;
}

void DataLoader::Reset() {
  if (impl_ == nullptr) return;
  impl_->ResetDocuments();
}

DataLoaderState DataLoader::State() const {
  if (impl_ == nullptr) return DataLoaderState();
  return impl_->Snapshot();
}

const std::uint8_t* DataLoader::token_bytes(int* vocab_size) const {
  if (impl_ == nullptr || impl_->tokenizer == nullptr) {
    if (vocab_size != nullptr) *vocab_size = 0;
    return nullptr;
  }
  if (vocab_size != nullptr) *vocab_size = impl_->tokenizer->vocab_size();
  return impl_->tokenizer->TokenBytes();
}

// ---------------------------------------------------------------------------
// Document sharding
// ---------------------------------------------------------------------------

namespace {

// Filters one document stream by rank. The wrapper counts every document it
// reads from `source_`, so rank `rank_` keeps document `i` only when
// `i % world_size_ == rank_`. The count is deterministic from the start of the
// stream, so a `Reset` (a new epoch) reproduces the same partition.
//
// `begin_` is the global source position to resume at. The wrapper reads and
// drops every document before `begin_`, then continues the stride filter. The
// wrapper also reports `position`, the count of documents read from the
// underlying stream, which is the resumable cursor.
class ShardedDocumentSource final : public DocumentSource {
 public:
  ShardedDocumentSource(std::unique_ptr<DocumentSource> source, int rank,
                        int world_size, std::int64_t begin = 0)
      : source_(std::move(source)),
        rank_(rank),
        world_size_(world_size),
        begin_(begin) {}

  absl::StatusOr<bool> Next(std::vector<std::string>* documents) override {
    documents->clear();
    std::vector<std::string> batch;
    while (true) {
      batch.clear();
      const absl::StatusOr<bool> filled = source_->Next(&batch);
      if (!filled.ok()) {
        // A source that fails after it handed back documents keeps them, which
        // is what the boolean channel did.
        if (!documents->empty()) return true;
        return filled.status();
      }
      // The input ended.
      if (!*filled) return !documents->empty();
      for (std::string& document : batch) {
        if (index_ < begin_) {
          ++index_;
          continue;
        }
        const bool mine = (index_ % world_size_) == rank_;
        ++index_;
        if (mine) documents->push_back(std::move(document));
      }
      if (!documents->empty()) return true;
    }
  }

  std::int64_t position() const override { return index_; }

 private:
  std::unique_ptr<DocumentSource> source_;
  int rank_ = 0;
  int world_size_ = 1;
  std::int64_t begin_ = 0;
  std::int64_t index_ = 0;
};

}  // namespace

DocumentSourceFactory ShardDocumentSourceFactory(DocumentSourceFactory factory,
                                                 int rank, int world_size,
                                                 std::int64_t start) {
  // Only the source the loader's constructor makes carries the resume offset; a
  // source that a later `Reset` makes begins at 0, which is where a new epoch
  // starts.
  auto first_creation = std::make_shared<bool>(true);
  return [factory = std::move(factory), rank, world_size, start,
          first_creation]() -> absl::StatusOr<std::unique_ptr<DocumentSource>> {
    absl::StatusOr<std::unique_ptr<DocumentSource>> source = factory();
    if (!source.ok()) return source;
    const std::int64_t begin = *first_creation ? start : 0;
    *first_creation = false;
    return std::make_unique<ShardedDocumentSource>(std::move(*source), rank,
                                                   world_size, begin);
  };
}

}  // namespace nanochat
