// Host utilities and the training driver (harness workstream):
//
//   * `Logger` -- one structured `LogRecord` per step to stdout and an optional
//     run file;
//   * the `mfu.h` peak table and `ComputeMfu` -- the same `get_peak_flops`
//  contract as nanochat (the operation counters themselves live beside the
//     estimator, in `performance_model.cc`);
//   * `Checkpointer` -- save/load through the self-describing `Checkpoint`
//     container;
//   * `TrainLoop` -- the `ForwardLoss` -> `Backward` -> `Optimizer::Step` loop
//     with evaluation and checkpointing.
//
// This translation unit is CPU-safe: no CUDA call, no device header. The
// compute itself stays behind `Model`/`Optimizer`, and a rejection travels as
// an `absl::Status`.

#include "src/train.h"
#include "absl/status/statusor.h"
#include "nanochat/config_validate.h"
#include "src/train_step.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "nanochat/checkpoint_metadata.h"
#include "nanochat/data.h"
#include "nanochat/dataloader.h"
#include "nanochat/device_profile.h"
#include "nanochat/kernels.h"
#include "nanochat/logger.h"
#include "nanochat/mfu.h"
#include "nanochat/model.h"
#include "nanochat/optim.h"
#include "nanochat/scheduler.h"
#include "nanochat/tensor.h"
#include "nanochat/tokenizer.h"
#include "src/data_cursor.h"
#include "src/hw_gate.h"
#include "src/optim_state.h"
#include "src/parquet/reader.h"

namespace nanochat {

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------

struct Logger::Impl {
  std::string path;
  std::ofstream file;
  bool to_file = false;
};

Logger::Logger() : impl_(std::make_unique<Impl>()) {}

Logger::Logger(const std::string& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path;
  if (!path.empty()) {
    impl_->file.open(path, std::ios::out | std::ios::app);
    impl_->to_file = impl_->file.is_open();
  }
}

Logger::~Logger() = default;

void Logger::Log(const LogRecord& record) {
  char buffer[512];
  std::snprintf(
      buffer, sizeof(buffer),
      "step %06d | loss %.6f | lr %.6g | grad_norm %.6g | "
      "tok/s %.3f | mfu %.2f%% | model_tflops %.3f | optim_tflops %.3f | "
      "step_ms %.3f | data_ms %.3f | "
      "fwd_ms %.3f | bwd_ms %.3f | sync_ms %.3f | opt_ms %.3f | "
      "eval_ms %.3f",
      record.step, static_cast<double>(record.loss),
      static_cast<double>(record.lr), static_cast<double>(record.grad_norm),
      static_cast<double>(record.tokens_per_second),
      static_cast<double>(record.mfu) * 100.0,
      static_cast<double>(record.model_tflops),
      static_cast<double>(record.optim_tflops),
      static_cast<double>(record.step_ms), static_cast<double>(record.data_ms),
      static_cast<double>(record.forward_ms),
      static_cast<double>(record.backward_ms),
      static_cast<double>(record.sync_ms), static_cast<double>(record.optim_ms),
      static_cast<double>(record.eval_ms));
  const std::string line(buffer);
  std::fputs(line.c_str(), stdout);
  std::fputc('\n', stdout);
  if (impl_->to_file) {
    impl_->file << line << '\n';
    impl_->file.flush();
  }
}

void Logger::Info(const std::string& message) {
  const std::string line = "[nanochat] " + message;
  std::fputs(line.c_str(), stdout);
  std::fputc('\n', stdout);
  if (impl_->to_file) {
    impl_->file << line << '\n';
    impl_->file.flush();
  }
}

void Logger::Close() {
  if (impl_->to_file) {
    impl_->file.close();
    impl_->to_file = false;
  }
}

// ---------------------------------------------------------------------------
// MFU / FLOP accounting (mirrors nanochat's `estimate_flops`)
// ---------------------------------------------------------------------------

double PeakFlopsForDevice(const std::string& device_name) {
  // The reference rate is declared, not tabulated here. Each device entry in
  // `backends/<name>/caps.json` states the rate its reference recipe's Model
  // FLOPs Utilization line divides by and the precision that rate is quoted at
  // (`reference_peak_flops`, `reference_precision`), so a GPU has one
  // reference rate in one file. A device with no declaration has no rate: the
  // Model FLOPs Utilization line then reads 0 rather than a plausible number
  // from a second table.
  const DeviceProfile* profile = FindDeviceProfile(device_name);
  if (profile == nullptr) return 0.0;
  return profile->reference_peak_flops;
}

double PeakFlopsForCompute(const std::string& device_name) {
  return PeakFlopsForCompute(device_name, BuildComputePrecision());
}

double PeakFlopsForCompute(const std::string& device_name,
                           ComputePrecision precision) {
  // One rate accessor for the whole tree: the declaration's `PeakFlopsFor`,
  // which the benchmark report and the roofline estimator also call.
  return PeakFlopsFor(device_name, precision);
}

double ComputeMfu(const Config& config, double tokens_per_second,
                  double peak_flops) {
  if (!(peak_flops > 0.0) || !std::isfinite(peak_flops)) return 0.0;
  if (!(tokens_per_second > 0.0) || !std::isfinite(tokens_per_second)) {
    return 0.0;
  }
  const double mfu =
      tokens_per_second * EstimateFlopsPerToken(config) / peak_flops;
  if (mfu < 0.0) return 0.0;
  if (mfu > 1.0) return 1.0;
  return mfu;
}

// ---------------------------------------------------------------------------
// Checkpointer
// ---------------------------------------------------------------------------

namespace {

// Collects `model.params` into `checkpoint`. Shared by the parameter-only and
// parameter-plus-optimizer `SaveModel` overloads. The container stores fp32:
// bf16 is a converter-side choice.
void CollectModelRecords(const Model& model, Checkpoint* checkpoint) {
  for (const ParamView& view : model.params()) {
    if (view.value == nullptr || view.count <= 0) continue;
    TensorRecord record;
    record.name = view.name != nullptr ? view.name : "";
    record.dtype = DType::kFp32;
    // The true tensor shape, not a flattened count. The loader is name-keyed
    // and copies by element count, so the shape serves an external reader and
    // the future per-channel int8 scale.
    if (view.is_matrix()) {
      record.shape.assign(2, 0);
      record.shape[0] = view.rows;
      record.shape[1] = view.cols;
    } else {
      // `assign` rather than an initializer-list assignment: GCC's -O2
      // -Warray-bounds analysis mis-handles the `std::vector` initializer-list
      // path for a one-element `std::int64_t` shape.
      record.shape.assign(1, view.count);
    }
    const std::size_t count = static_cast<std::size_t>(view.count);
    std::vector<float> floats(count);
    if (view.master != nullptr) {
      kernels::Memcpy(floats.data(), view.master, count * sizeof(float),
                      CopyDir::kDeviceToHost);
    } else {
      std::vector<ComputeType> compute(count);
      kernels::Memcpy(compute.data(), view.value, count * sizeof(ComputeType),
                      CopyDir::kDeviceToHost);
      for (std::size_t i = 0; i < count; ++i) {
        floats[i] = ComputeToFloat(compute[i]);
      }
    }
    record.data.resize(count * sizeof(float));
    std::memcpy(record.data.data(), floats.data(), record.data.size());
    checkpoint->Add(std::move(record));
  }
}

// Copies a legacy `NCMDL001` file into the model parameters. The project no
// longer writes this format, so it is read only. The file holds fp32 parameters
// and carries no optimizer state.
bool LoadLegacyModel(Model* model, const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char magic[8];
  in.read(magic, sizeof(magic));
  if (!in || std::memcmp(magic, "NCMDL001", sizeof(magic)) != 0) return false;
  std::uint32_t count = 0;
  in.read(reinterpret_cast<char*>(&count), sizeof(count));
  if (!in) return false;
  const std::vector<ParamView> views = model->params();
  for (std::uint32_t index = 0; index < count; ++index) {
    std::uint16_t name_len = 0;
    in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
    if (!in) return false;
    std::string name(name_len, '\0');
    in.read(name.data(), name_len);
    std::uint64_t elements = 0;
    in.read(reinterpret_cast<char*>(&elements), sizeof(elements));
    if (!in) return false;
    std::vector<float> buffer(static_cast<std::size_t>(elements));
    if (elements > 0) {
      in.read(reinterpret_cast<char*>(buffer.data()),
              static_cast<std::streamsize>(buffer.size() * sizeof(float)));
      if (!in) return false;
    }
    for (const ParamView& view : views) {
      if (view.name == nullptr || name != view.name) continue;
      if (view.master == nullptr) break;
      const std::int64_t limit = std::min<std::int64_t>(
          view.count, static_cast<std::int64_t>(elements));
      if (limit > 0) {
        kernels::Memcpy(view.master, buffer.data(),
                        static_cast<std::size_t>(limit) * sizeof(float),
                        CopyDir::kHostToDevice);
      }
      break;
    }
  }
  // The file carries the fp32 master. Rebuild the compute copy from it.
  model->SyncCompute();
  return true;
}

// True when the two run configs are the same. The comparison is made on the
// metadata words of each config, through `VisitConfig`, so a `Config` field
// added later is covered without a second list of members and without a drift
// test (open decision O4).
bool SameConfig(Config left, Config right) {
  ConfigBlock recorded(left);
  ConfigBlock runtime(right);
  return recorded.Write() == runtime.Write();
}

}  // namespace

absl::Status Checkpointer::SaveModel(const Model& model,
                                     const std::string& path) {
  return SaveModel(model, nullptr, CheckpointSaveOptions(), path);
}

absl::Status Checkpointer::SaveModel(const Model& model,
                                     const Optimizer& optimizer,
                                     const std::string& path) {
  return SaveModel(model, &optimizer, CheckpointSaveOptions(), path);
}

absl::Status Checkpointer::SaveModel(const Model& model,
                                     const Optimizer& optimizer, int step,
                                     const std::string& path) {
  CheckpointSaveOptions options;
  options.step = step > 0 ? static_cast<std::uint64_t>(step) : 0;
  return SaveModel(model, &optimizer, options, path);
}

absl::Status Checkpointer::SaveModel(const Model& model,
                                     const Optimizer* optimizer,
                                     const CheckpointSaveOptions& options,
                                     const std::string& path) {
  auto fail = [](const std::string& message) {
    return absl::InvalidArgumentError(message);
  };

  Checkpoint checkpoint;
  CollectModelRecords(model, &checkpoint);
  // The AdamW moments and Muon buffers ride beside the parameters.
  if (optimizer != nullptr) SaveOptimizerState(*optimizer, &checkpoint);
  // The step also rides in the optimizer section, so a resume continues the
  // schedule from it instead of restarting the warmup. A step of zero means no
  // step is known; the record and the metadata field are then both omitted.
  if (options.step > 0) {
    if (options.step >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      return fail("the step does not fit the optimizer step record: " + path);
    }
    SaveOptimizerStep(static_cast<int>(options.step), &checkpoint);
  }

  // Fill the metadata block from what the model and the build know, plus what
  // only the caller knows (open decision O1).
  CheckpointMetadata metadata;
  metadata.stage = options.stage;
  metadata.step = options.step;
  metadata.world_size = options.world_size > 0
                            ? static_cast<std::uint32_t>(options.world_size)
                            : 1u;
  metadata.precision = options.precision;
  metadata.config = model.config();
  metadata.tokenizer_id = options.tokenizer_id;
  metadata.git_revision = options.git_revision;
  metadata.notes = options.notes;
  // The recipe rides in the metadata block (design decision D7), so a later
  // finetune inherits the batch shape and the rates from the file instead of
  // being told them again.
  metadata.recipe = options.recipe;
  // `created_utc` stays empty: a save has to be reproducible, and rule 4 of
  // `nanochat/checkpoint_metadata.h` makes the field informational, so a tool
  // that wants a stamp writes one instead of the trainer inventing one here.
  const absl::Status valid = ValidateConfig(metadata.config);
  if (!valid.ok()) {
    return fail("the model config is invalid (" + std::string(valid.message()) +
                "): " + path);
  }
  checkpoint.set_metadata(std::move(metadata));
  if (!checkpoint.Save(path)) {
    return absl::FailedPreconditionError(
        "cannot write the checkpoint container: " + path);
  }
  return absl::Status();
}

bool Checkpointer::LoadModel(Model* model, const std::string& path) {
  return LoadModel(model, nullptr, nullptr, path);
}

bool Checkpointer::LoadModel(Model* model, Optimizer* optimizer,
                             const std::string& path) {
  return LoadModel(model, optimizer, nullptr, path);
}

bool Checkpointer::LoadModel(Model* model, Optimizer* optimizer, int* step,
                             const std::string& path) {
  if (model == nullptr) return false;
  // One value routes the read. A legacy `NCMDL001` file holds parameters only,
  // so the optimizer state and the step stay unchanged.
  const CheckpointFormat format = DetectFormat(path);
  if (format == CheckpointFormat::kLegacyModel) {
    return LoadLegacyModel(model, path);
  }
  Checkpoint checkpoint;
  // A caller that passes no optimizer reads the parameters only. The step
  // record lives in the optimizer section, so a step-only caller reads the
  // section too.
  const bool with_optimizer_state = (optimizer != nullptr) || (step != nullptr);
  const absl::Status load = checkpoint.Load(path, with_optimizer_state);
  if (!load.ok()) {
    std::fprintf(stderr, "checkpoint: %s\n",
                 std::string(load.message()).c_str());
    return false;
  }
  // A version 1 file records the run config it was written with, so a mismatch
  // with the runtime model fails here, before a kernel reads a wrong-shape
  // weight. A version 0 file carries no config, so it cannot be
  // compared and loads as before.
  if (format == CheckpointFormat::kContainerV1 &&
      !SameConfig(checkpoint.metadata().config, model->config())) {
    std::fprintf(stderr, "checkpoint: the recorded run config differs: %s\n",
                 path.c_str());
    return false;
  }
  for (const ParamView& view : model->params()) {
    const TensorRecord* record =
        checkpoint.Find(view.name != nullptr ? view.name : "");
    if (record == nullptr) continue;
    const std::size_t count = static_cast<std::size_t>(view.count);
    const std::size_t stored_size = SizeOf(record->dtype);
    const std::size_t available = record->data.size() / stored_size;
    const std::size_t elements = std::min(count, available);
    if (elements == 0) continue;
    std::vector<float> master(elements);
    bool converted = true;
    for (std::size_t i = 0; i < elements && converted; ++i) {
      const std::byte* element = record->data.data() + i * stored_size;
      switch (record->dtype) {
        case DType::kFp32:
          std::memcpy(&master[i], element, sizeof(float));
          break;
        case DType::kBf16: {
          std::uint16_t bits = 0;
          std::memcpy(&bits, element, sizeof(bits));
          Bf16 stored;
          stored.bits = bits;
          master[i] = Bf16ToFloat(stored);
          break;
        }
        default:
          converted = false;
          break;
      }
    }
    // int8 needs a per-tensor scale, so it is not loadable yet.
    if (!converted) continue;
    if (view.master != nullptr) {
      kernels::Memcpy(view.master, master.data(), elements * sizeof(float),
                      CopyDir::kHostToDevice);
    } else {
      std::vector<ComputeType> compute(elements);
      for (std::size_t i = 0; i < elements; ++i) {
        compute[i] = ComputeFromFloat(master[i]);
      }
      kernels::Memcpy(view.value, compute.data(), elements * kComputeTypeSize,
                      CopyDir::kHostToDevice);
    }
  }
  // Rebuild every compute copy from the loaded fp32 master weights.
  model->SyncCompute();
  // A parameter-only file has no optimizer-state records; the moments stay at
  // their initial zeros (the SFT warm-start behavior).
  if (optimizer != nullptr) LoadOptimizerState(checkpoint, optimizer);
  // The step record is optional, so a parameter-only file leaves `*step`
  // unchanged and the driver restarts the schedule at 1.
  if (step != nullptr) {
    const int stored = LoadOptimizerStep(checkpoint);
    if (stored > 0) *step = stored;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Track 3 baseline preset
// ---------------------------------------------------------------------------

float DistributedBackwardScale(int grad_accum, int world_size) {
  const int accum = grad_accum > 0 ? grad_accum : 1;
  const int world = world_size > 0 ? world_size : 1;
  return 1.0f / static_cast<float>(accum * world);
}

TrainConfig TrackThreeBaseline() {
  TrainConfig config;
  Config& model = config.model;
  model.num_layers = 12;
  model.num_heads = 6;
  model.num_kv_heads = 6;
  model.hidden_dim = 768;
  model.seq_len = 1024;
  model.vocab_size = 32768;
  model.padded_vocab_size = 32768;
  model.window_pattern = "L";
  model.value_embedding = false;

  // The per-group learning rates and epsilon. The AdamW betas (0.8, 0.95) and
  // the AdamW weight decay (0.001) are not representable: `src/optim.cc`
  // hardcodes the per-group betas and decays, and
  // `OptimizerConfig::weight_decay` has no effect. Muon's decay maps through
  // the weight-decay schedule.
  OptimizerConfig& optimizer = config.optimizer;
  optimizer.embedding_lr = 0.7f;
  optimizer.unembedding_lr = 0.004f;
  optimizer.scalar_lr = 0.015f;
  optimizer.matrix_lr = 0.025f;
  optimizer.adam_eps = 1e-10f;

  // Stable first, then a linear decay over the last 70 percent.
  SchedulerConfig& scheduler = config.scheduler;
  scheduler.warmdown_ratio = 0.7f;
  scheduler.final_lr_frac = 0.0f;
  scheduler.weight_decay_base = 0.05f;
  return config;
}

// ---------------------------------------------------------------------------
// TrainLoop
// ---------------------------------------------------------------------------

namespace {

// Builds the document-mode loader factory. Each call opens the parquet dataset
// again, so `DataLoader::Reset` can cycle epochs.
DocumentSourceFactory MakeParquetFactory(std::vector<std::string> files,
                                         std::string column) {
  return [files = std::move(files), column = std::move(column)]()
             -> absl::StatusOr<std::unique_ptr<DocumentSource>> {
    return OpenParquetSource(files, column, 256);
  };
}

}  // namespace

TrainLoop::TrainLoop(TrainConfig config) : config_(std::move(config)) {
  if (config_.seq > 0) {
    config_.model.seq_len = config_.seq;
  } else {
    config_.seq = config_.model.seq_len;
  }
  const int seq = config_.effective_seq();
  if (config_.batch <= 0 || seq <= 0) {
    config_.batch = std::max(1, config_.batch);
    config_.seq = std::max(1, seq);
  }

  absl::StatusOr<std::unique_ptr<Model>> created = Model::Create(config_.model);
  if (created.ok()) model_ = std::move(*created);

  // Build the optimizer before the optional resume, so `LoadModel` can restore
  // the AdamW moments and Muon buffers beside the parameters. The optimizer
  // only reads the parameter registry, not the weights, so the order is safe.
  SchedulerConfig scheduler_config = config_.scheduler;
  if (scheduler_config.num_iterations <= 0) {
    scheduler_config.num_iterations = config_.num_iterations;
  }
  config_.scheduler = scheduler_config;
  scheduler_ = std::make_unique<Scheduler>(scheduler_config);
  optimizer_ = CreateOptimizer(model_.get(), config_.optimizer, *scheduler_);

  bool resumed = false;
  int resume_step = 0;
  if (!config_.resume_path.empty()) {
    std::ifstream probe(config_.resume_path, std::ios::binary);
    if (probe.good()) {
      resumed = Checkpointer::LoadModel(model_.get(), optimizer_.get(),
                                        &resume_step, config_.resume_path);
    }
  }
  if (!resumed) {
    model_->InitWeights(config_.seed);
    resume_step = 0;
  }
  resume_step_ = resume_step;
  // Start the terminal-save counter at the resumed step, so a run that performs
  // no step keeps the stored step record.
  last_step_ = resume_step;
  // The data cursor rides beside the checkpoint. A missing sidecar leaves both
  // at 0, so the run starts the epoch from the beginning.
  if (resumed) {
    ReadDataCursor(config_.resume_path, &resume_state_);
  }

  logger_ = std::make_unique<Logger>(config_.log_path);

  // The gradient sync. Rank 0 binds (or a single rank gets a no-op), so the
  // constructor does not wait for a peer; the accept is deferred to the first
  // step.
  DistributedConfig distributed;
  distributed.rank = config_.rank;
  distributed.world_size = config_.world_size;
  distributed.master = config_.master;
  distributed.port = config_.port;
  sync_ = CreateGradientSync(distributed);
  if (sync_ == nullptr) {
    // A world size above 1 without a sync would train each rank on its own
    // shard and save divergent checkpoints. Stop instead.
    if (config_.world_size > 1) {
      std::fprintf(stderr,
                   "train: cannot create the gradient sync for world_size %d\n",
                   config_.world_size);
      std::abort();
    }
    logger_->Info(
        "cannot create the gradient sync; the run has no distributed "
        "reduction");
  }

  tokenizer_ = LoadTokenizer(config_.tokenizer_path);
  if (tokenizer_ == nullptr) {
    logger_->Info("cannot load tokenizer: " + config_.tokenizer_path);
  } else {
    DocumentSourceFactory train_source =
        config_.train_source
            ? config_.train_source
            : MakeParquetFactory(config_.train_parquet, config_.text_column);
    // Shard documents by rank. A resume hands the stored source position to the
    // loader's first source, which is the stored epoch's: the constructor
    // primes the epoch and the encoded buffer from the cursor, so the packing
    // continues where it stopped. The in-process driver resumes the same way,
    // and the two may not disagree
    // (docs/distributed.md#determinism-and-resume). A `Reset` after
    // that opens the next epoch and starts at position 0.
    train_source = ShardDocumentSourceFactory(std::move(train_source),
                                              config_.rank, config_.world_size,
                                              resume_state_.source_position);
    DocumentSourceFactory val_source =
        config_.val_source
            ? config_.val_source
            : MakeParquetFactory(config_.val_parquet, config_.text_column);
    train_loader_ = std::make_unique<DataLoader>(
        train_source, tokenizer_.get(), config_.batch, seq, config_.seed,
        config_.tokenizer_threads, config_.document_buffer, &resume_state_);
    if (config_.val_source || !config_.val_parquet.empty()) {
      val_loader_ = std::make_unique<DataLoader>(
          val_source, tokenizer_.get(), config_.batch, seq, config_.seed + 1,
          config_.tokenizer_threads, config_.document_buffer);
    }
  }

  tokens_.assign(static_cast<std::size_t>(config_.batch) *
                     static_cast<std::size_t>(config_.effective_seq()),
                 0);
  targets_.assign(tokens_.size(), 0);
  peak_flops_ = PeakFlopsForCompute(config_.device_name);
}

TrainLoop::~TrainLoop() = default;

void TrainLoop::Save(int step) {
  if (config_.checkpoint_path.empty()) return;
  // One canonical checkpoint from rank 0. A data-parallel run keeps a full
  // replica on every rank, so a second file would be identical.
  if (config_.rank != 0) return;
  if (Checkpointer::SaveModel(*model_, *optimizer_, step,
                              config_.checkpoint_path)
          .ok()) {
    const DataLoaderState state =
        train_loader_ ? train_loader_->State() : DataLoaderState();
    WriteDataCursor(config_.checkpoint_path, state);
    logger_->Info("saved checkpoint at step " + std::to_string(step));
  } else {
    logger_->Info("failed to save checkpoint at step " + std::to_string(step));
  }
}

void TrainLoop::AllReduceGradients() {
  if (sync_ == nullptr || sync_->world_size() <= 1) return;

  std::vector<ParamView> views;
  std::int64_t total = 0;
  std::size_t max_param_bytes = 0;
  for (const ParamView& parameter : model_->params()) {
    if (parameter.grad == nullptr || parameter.count <= 0) continue;
    views.push_back(parameter);
    total += parameter.count;
    max_param_bytes =
        std::max(max_param_bytes, static_cast<std::size_t>(parameter.count) *
                                      sizeof(GradientType));
  }
  if (views.empty()) return;

  const std::size_t total_bytes =
      static_cast<std::size_t>(total) * sizeof(GradientType);
  // Four to eight buckets, each about 128 MiB, amortize the host reference's
  // per-call round trip. The elementwise sum is unchanged, so the reduced
  // result is bit-identical to the per-parameter path.
  constexpr std::size_t kTargetBucketBytes = 128ull << 20;
  // The synchronous path holds one reusable bucket. A larger bucket cuts the
  // number of host-staged ring round trips, which dominate the sync time on
  // the 2x T4 host-staging fallback.
  constexpr std::size_t kSyncBucketBytes = 128ull << 20;
  std::size_t buckets = 1;
  std::size_t average = std::min<std::size_t>(total_bytes, kSyncBucketBytes);
  if (sync_->IsAsynchronous()) {
    // An asynchronous backend keeps several buckets in flight, so the pack copy
    // of the next bucket overlaps the reduction of the current one. A
    // synchronous backend finishes inside `AllReduceSumAsync`, so one reusable
    // bucket is enough and it avoids holding a second copy of every gradient,
    // which is what lets the best-fit run fit on a 16 GiB T4.
    buckets = (total_bytes + kTargetBucketBytes - 1) / kTargetBucketBytes;
    buckets = std::max<std::size_t>(4, std::min<std::size_t>(8, buckets));
    buckets = std::min(buckets, views.size());
    average = (total_bytes + buckets - 1) / buckets;
  }
  const std::size_t stride = average + max_param_bytes;
  std::vector<GradientType*> buffers(buckets, nullptr);
  for (std::size_t b = 0; b < buckets; ++b) {
    buffers[b] = static_cast<GradientType*>(kernels::Alloc(stride));
    if (buffers[b] == nullptr) {
      std::fprintf(stderr, "train: cannot allocate a gradient bucket\n");
      std::abort();
    }
  }

  struct Pending {
    const ParamView* view;
    std::size_t offset;
  };
  std::vector<std::vector<Pending>> pending(buckets);
  std::vector<std::size_t> bucket_elems(buckets, 0);
  std::size_t bucket = 0;

  auto issue = [&](std::size_t b) {
    if (bucket_elems[b] == 0) return;
    sync_->AllReduceSumAsync(buffers[b],
                             static_cast<std::int64_t>(bucket_elems[b]));
  };
  auto copy_back = [&](std::size_t b) {
    for (const Pending& entry : pending[b]) {
      kernels::Memcpy(
          entry.view->grad, buffers[b] + entry.offset,
          static_cast<std::size_t>(entry.view->count) * sizeof(GradientType),
          CopyDir::kDeviceToDevice);
    }
    pending[b].clear();
    bucket_elems[b] = 0;
  };

  for (const ParamView& view : views) {
    const std::size_t elements = static_cast<std::size_t>(view.count);
    if (bucket_elems[bucket] > 0 &&
        (bucket_elems[bucket] + elements) * sizeof(GradientType) > average) {
      issue(bucket);
      if (bucket + 1 >= buckets) {
        // Every buffer is in flight. Wait, copy the sums back, and reuse them.
        sync_->Wait();
        for (std::size_t b = 0; b < buckets; ++b) copy_back(b);
        bucket = 0;
      } else {
        ++bucket;
      }
    }
    kernels::Memcpy(buffers[bucket] + bucket_elems[bucket], view.grad,
                    elements * sizeof(GradientType), CopyDir::kDeviceToDevice);
    pending[bucket].push_back({&view, bucket_elems[bucket]});
    bucket_elems[bucket] += elements;
  }
  issue(bucket);
  sync_->Wait();
  for (std::size_t b = 0; b < buckets; ++b) copy_back(b);
  for (GradientType* buffer : buffers) kernels::Free(buffer);
}

namespace {

using StepClock = std::chrono::steady_clock;

double SecondsBetween(StepClock::time_point start, StepClock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

// The phase split of one optimizer step. The device is synchronized at each
// phase boundary, so the device time lands in the phase that issued it instead
// of in the next phase's first blocking copy. The CPU backend's `Synchronize`
// is a no-op. A drain empties the whole queue, so one at every boundary of
// every step stops the host running ahead into the next step's data load. The
// drains therefore run on a logged step only, and the marks on any other step
// measure host issue time that nothing reads.
class PhaseTimer : public StepObserver {
 public:
  PhaseTimer(bool drain, double* data_s, double* forward_s, double* backward_s,
             double* sync_s, double* optim_s)
      : drain_(drain),
        data_s_(data_s),
        forward_s_(forward_s),
        backward_s_(backward_s),
        sync_s_(sync_s),
        optim_s_(optim_s) {}

  void MarkStepStart() { optim_start_ = StepClock::now(); }
  void MarkReduceStart() { sync_start_ = StepClock::now(); }

  void BeforeData() override { data_start_ = StepClock::now(); }

  void AfterGradReset() override {
    Drain();
    *optim_s_ += SecondsBetween(optim_start_, StepClock::now());
  }

  void AfterData() override {
    data_end_ = StepClock::now();
    *data_s_ += SecondsBetween(data_start_, data_end_);
  }

  void AfterForward() override {
    Drain();
    forward_end_ = StepClock::now();
    *forward_s_ += SecondsBetween(data_end_, forward_end_);
  }

  void AfterBackward() override {
    Drain();
    *backward_s_ += SecondsBetween(forward_end_, StepClock::now());
  }

  void AfterReduce() override {
    const StepClock::time_point now = StepClock::now();
    *sync_s_ += SecondsBetween(sync_start_, now);
    optim_start_ = now;
  }

  void AfterOptimizer() override {
    Drain();
    *optim_s_ += SecondsBetween(optim_start_, StepClock::now());
  }

 private:
  void Drain() {
    if (drain_) {
      kernels::Synchronize();
    }
  }

  bool drain_;
  double* data_s_;
  double* forward_s_;
  double* backward_s_;
  double* sync_s_;
  double* optim_s_;
  StepClock::time_point data_start_{};
  StepClock::time_point data_end_{};
  StepClock::time_point forward_end_{};
  StepClock::time_point sync_start_{};
  StepClock::time_point optim_start_{};
};

// The pretraining loop's rows: the loader over packed parquet rows, which opens
// the next epoch when it runs dry during a step.
class LoaderBatchSource : public MicroBatchSource {
 public:
  LoaderBatchSource(DataLoader* loader, int batch, int seq,
                    std::vector<int>* tokens, std::vector<int>* targets)
      : loader_(loader),
        batch_(batch),
        seq_(seq),
        tokens_(tokens),
        targets_(targets) {}

  bool Next(Batch* batch) override {
    if (!loader_->Next(tokens_->data(), targets_->data())) {
      loader_->Reset();
      if (!loader_->Next(tokens_->data(), targets_->data())) {
        return false;
      }
    }
    batch->tokens = tokens_->data();
    batch->targets = targets_->data();
    batch->batch = batch_;
    batch->seq = seq_;
    return true;
  }

 private:
  DataLoader* loader_;
  int batch_;
  int seq_;
  std::vector<int>* tokens_;
  std::vector<int>* targets_;
};

}  // namespace

float TrainLoop::Run() {
  const int seq = config_.effective_seq();
  const int batch = config_.batch;
  const int accum = config_.grad_accum > 0 ? config_.grad_accum : 1;
  // One optimizer step consumes `accum` micro-batches of `batch` sequences, so
  // the throughput must count every micro-batch. The old record counted one.
  const std::int64_t tokens_per_step =
      static_cast<std::int64_t>(batch) * seq * accum;
  const int first_step = resume_step_ + 1;
  if (resume_step_ > 0) {
    logger_->Info("resuming from step " + std::to_string(resume_step_));
  }
  logger_->Info("training for " + std::to_string(config_.num_iterations) +
                " steps, batch " + std::to_string(batch) + " x " +
                std::to_string(seq) + " x " + std::to_string(accum));

  // The analytic step bound. It is a limit, not a prediction: a measured step
  // below the bound is normal, and the gap is the finding. The harness does not
  // know the interconnect, so the bound excludes the gradient sync; the
  // estimator reports it when a link is configured. The report goes out once,
  // with the run summary.
  {
    ModelPlan plan;
    plan.batch = batch;
    plan.grad_accum = accum;
    plan.world_size = config_.world_size;
    const PerformanceLimits limits = LimitsForDevice(config_.device_name);
    const PerformanceEstimate bound =
        EstimatePerformance(config_.model, limits, plan);
    logger_->Info("analytic step bound " +
                  std::to_string(bound.step_seconds * 1000.0) + " ms");
    logger_->Info("\n" + FormatPerformanceReport(bound));
  }

  // The hardware correctness gate. Run it once, before the first step, so a bad
  // fp8 or tensor-core result aborts the run instead of wasting device time.
  // `kAuto` runs it on a real device and skips it on the CPU reference.
  {
    const Caps gate_caps = kernels::GetCaps();
    const bool run_gate = config_.hw_check == TrainConfig::HwCheck::kOn ||
                          (config_.hw_check == TrainConfig::HwCheck::kAuto &&
                           gate_caps.is_device);
    if (run_gate) {
      const HardwareGateResult gate = RunHardwareCorrectnessGate();
      if (!gate.passed) {
        logger_->Info("hardware correctness gate FAILED: " +
                      gate.first_failure);
        std::exit(2);
      }
      logger_->Info("hardware correctness gate passed (" +
                    std::to_string(gate.cases) + " cases)");
      if (gate.skipped > 0) {
        // A skip is not a pass: name what the device could not be asked, so a
        // green run on a pre-Ada GPU does not read as full coverage.
        logger_->Info("hardware correctness gate skipped " +
                      std::to_string(gate.skipped) +
                      " cases: " + gate.skipped_reason);
      }
    }
  }

  // A resume continues the schedule from the stored step, so the learning-rate
  // warmup does not replay. `num_iterations` is absolute.
  for (int step = first_step; step <= config_.num_iterations; ++step) {
    // Gradient accumulation: one optimizer step consumes `accum` micro-batches,
    // and each micro-batch gradient carries 1/accum. The model's loss is a
    // mean, so each rank holds the mean over its own batch; the backward
    // carries 1/world_size as well, and the all-reduce sum then gives the mean
    // over the global batch. That equals the one-rank update.
    const float inv_accum = 1.0f / static_cast<float>(accum);
    const float backward_scale =
        DistributedBackwardScale(accum, config_.world_size);

    const bool logging_step =
        config_.log_every > 0 && step % config_.log_every == 0;
    double data_s = 0.0;
    double forward_s = 0.0;
    double backward_s = 0.0;
    double sync_s = 0.0;
    double optim_s = 0.0;
    PhaseTimer timer(logging_step, &data_s, &forward_s, &backward_s, &sync_s,
                     &optim_s);
    LoaderBatchSource source(train_loader_.get(), batch, seq, &tokens_,
                             &targets_);

    // The one loop body both training drivers share. The loss is read on a step
    // that records it, and on the last step, which the run summary needs. The
    // read empties the queue, so a step that does not log pays neither.
    const bool read_loss = logging_step || step == config_.num_iterations;
    timer.MarkStepStart();
    const StepOutcome outcome = RunAccumulatedStep(
        model_.get(), optimizer_.get(), step, accum, backward_scale,
        LossAccumulation::kSum,
        read_loss ? LossRead::kAfterStep : LossRead::kNever, &source,
        [this, &timer] {
          timer.MarkReduceStart();
          // Sum the gradients across every rank before the step, so the clip
          // sees the global mean gradient. A world size of 1 is a no-op.
          AllReduceGradients();
        },
        &timer);

    if (read_loss && outcome.micro_batches > 0) {
      last_loss_ = outcome.loss * inv_accum;
    }
    const float loss = outcome.loss * inv_accum;

    // The training time excludes evaluation, so a periodic evaluation does not
    // distort the reported throughput.
    const double train_seconds =
        data_s + forward_s + backward_s + sync_s + optim_s;
    const double tokens_per_second =
        train_seconds > 0.0
            ? static_cast<double>(tokens_per_step) / train_seconds
            : 0.0;

    last_step_ = step;

    // Evaluation runs before the step is logged, so its milliseconds ride in
    // the same record. The model state is final for the step either way.
    double eval_s = 0.0;
    if (val_loader_ != nullptr && config_.eval_every > 0 &&
        step % config_.eval_every == 0) {
      const StepClock::time_point eval_start = StepClock::now();
      const float bpb =
          EvalBpb(model_.get(), val_loader_.get(), config_.eval_steps);
      eval_s = SecondsBetween(eval_start, StepClock::now());
      logger_->Info("step " + std::to_string(step) + " val bpb " +
                    std::to_string(bpb));
    }

    if (logging_step) {
      LogRecord record;
      record.step = step;
      record.loss = loss;
      record.lr = config_.optimizer.matrix_lr * scheduler_->LrMultiplier(step);
      record.grad_norm = optimizer_->GradNorm();
      record.tokens_per_second = static_cast<float>(tokens_per_second);
      record.mfu = static_cast<float>(
          ComputeMfu(config_.model, tokens_per_second, peak_flops_));
      // The step's arithmetic per part: the model's matmuls and attention at
      // the step's own throughput, and the Muon orthogonalisation at one step
      // per call. The two are reported beside `mfu`, never added into it.
      record.model_tflops = static_cast<float>(
          tokens_per_second * EstimateFlopsPerToken(config_.model) / 1e12);
      const double optim_flops = EstimateMuonFlopsPerStep(
          config_.model, config_.optimizer.muon_ns_steps);
      record.optim_tflops = static_cast<float>(
          train_seconds > 0.0 ? optim_flops / train_seconds / 1e12 : 0.0);
      record.step_ms = static_cast<float>(train_seconds * 1000.0);
      record.data_ms = static_cast<float>(data_s * 1000.0);
      record.forward_ms = static_cast<float>(forward_s * 1000.0);
      record.backward_ms = static_cast<float>(backward_s * 1000.0);
      record.sync_ms = static_cast<float>(sync_s * 1000.0);
      record.optim_ms = static_cast<float>(optim_s * 1000.0);
      record.eval_ms = static_cast<float>(eval_s * 1000.0);
      logger_->Log(record);
    }

    if (config_.save_every > 0 && step % config_.save_every == 0) {
      Save(step);
    }
  }

  if (!config_.checkpoint_path.empty()) Save(last_step_);
  logger_->Info("training complete at step " + std::to_string(last_step_) +
                ", last loss " + std::to_string(last_loss_));
  return last_loss_;
}

}  // namespace nanochat
