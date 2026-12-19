// The nanochat optimizer.
//
// This translation unit owns the parameter grouping and the schedules; every
// numerical update rule lives behind the kernel seam (`nanochat/kernels.h`).
// The grouping mirrors `GPT.setup_optimizer` in nanochat/gpt.py:
//
//   AdamW  lm_head, the token embedding, the value embeddings, the
//  resid/x0 scalars, and the smear/backout scalars (including the
//          1 x 24 smear gate).
//  Muon the remaining matrix parameters, stacked by (rows, cols).
//
// The schedules mirror nanochat's training loop (`get_lr_multiplier`,
// `get_muon_momentum`, `get_weight_decay`) and live in `Scheduler`.
//
// Gradient clipping is global across every parameter. `GradNorm` reduces the
// per-parameter gradients in one streaming pass and returns the scale, which
// every update folds into its gradient read (`grad_scale`); no buffer is
// staged. The Muon groups still stack, because the kernel's operand is
// `[num_params, rows, cols]`, but through one reusable buffer refilled per
// group rather than a copy of every gradient.

#include "nanochat/optim.h"

#include "src/graph/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "nanochat/data.h"
#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/scheduler.h"
#include "nanochat/tensor.h"
#include "src/optim/optim_state.h"

namespace nanochat {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDmodelRef = 768.0f;

// setup_optimizer scales every AdamW learning rate by 1/sqrt(dmodel/768).
float DmodelLrScale(int hidden_dim) {
  if (hidden_dim <= 0) return 1.0f;
  return std::sqrt(kDmodelRef / static_cast<float>(hidden_dim));
}

std::size_t ComputeBytes(std::int64_t count) {
  return static_cast<std::size_t>(count) * sizeof(ComputeType);
}

std::size_t GradientBytes(std::int64_t count) {
  return static_cast<std::size_t>(count) * sizeof(GradientType);
}

enum class AdamWKind {
  kLmHead = 0,
  kEmbedding,
  kValueEmbedding,
  kResid,
  kX0,
  kSmear,
};

// Stable record-name token for one AdamW group. The token must not change once
// a checkpoint exists.
const char* KindName(AdamWKind kind) {
  switch (kind) {
    case AdamWKind::kLmHead:
      return "lm_head";
    case AdamWKind::kEmbedding:
      return "embedding";
    case AdamWKind::kValueEmbedding:
      return "value_embedding";
    case AdamWKind::kResid:
      return "resid";
    case AdamWKind::kX0:
      return "x0";
    case AdamWKind::kSmear:
      return "smear";
  }
  return "unknown";
}

// Records one optimizer-state buffer as a float32 tensor record. The kernel
// seam stages a device buffer to the host.
void AddOptimizerStateRecord(Checkpoint* checkpoint, const std::string& name,
                             const float* data, std::int64_t count) {
  if (checkpoint == nullptr || data == nullptr || count <= 0) return;
  TensorRecord record;
  record.name = name;
  record.dtype = DType::kFp32;
  record.shape.assign(1, count);
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
  record.data.resize(bytes);
  kernels::Memcpy(record.data.data(), data, bytes, CopyDir::kDeviceToHost);
  checkpoint->AddOptimizerState(std::move(record));
}

// One AdamW parameter group: the parameters, their moment offsets, and the
// first/second moment buffers, which stay float on every device.
struct AdamWGroup {
  AdamWKind kind = AdamWKind::kLmHead;
  std::vector<ParamView> params;
  std::vector<std::int64_t> moment_offsets;
  float lr = 0.0f;  // nominal, pre-schedule
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-10f;
  float weight_decay = 0.0f;
  float* m = nullptr;
  float* v = nullptr;
  std::int64_t moment_count = 0;
};

// One Muon group: every parameter shares the same (rows, cols) so the group can
// be stacked into a single `[num_params, rows, cols]` update.
struct MuonGroup {
  int rows = 0;
  int cols = 0;
  int num_params = 0;
  float lr = 0.0f;  // nominal, pre-schedule, includes sqrt(max(1, rows/cols))
  int red_dim = -1;
  std::int64_t mat = 0;
  std::int64_t buf2_len = 0;
  std::vector<ParamView> params;
  // True when the model allocated the group's parameters as one contiguous run
  // of one shape slab, in this order. The run is then the stack the kernel
  // reads, so the step gathers no gradient, gathers no master, and scatters
  // nothing back (`src/graph/model_impl.h`, the shape slab). A group that is
  // not packed keeps its own buffers and is gathered and scattered as before.
  bool packed = false;
  bool owns_buffers = false;
  float* stacked_master = nullptr;
  ComputeType* stacked_values = nullptr;
  const GradientType* stacked_grads = nullptr;
  // The gathered gradient stack of a group the model did not lay out as one
  // run. Each such group owns its stack, because the whole stage is one
  // `OptimizerStage` call and two groups cannot share one buffer inside it.
  GradientType* stack = nullptr;
  float* buf1 = nullptr;
  float* buf2 = nullptr;
};

class NanochatOptimizer final : public Optimizer {
 public:
  NanochatOptimizer(Model* model, const OptimizerConfig& config,
                    const Scheduler& scheduler)
      : config_(config), scheduler_(scheduler) {
    Build(model);
  }

  ~NanochatOptimizer() override { Release(); }

  NanochatOptimizer(const NanochatOptimizer&) = delete;
  NanochatOptimizer& operator=(const NanochatOptimizer&) = delete;

  void Step(int step) override {
    // One streaming pass over the per-parameter gradients: the norm for the
    // logger and the clip scale for the updates. Nothing is staged.
    //
    // The norm and the clip scale stay on the device for the whole step. Every
    // update kernel reads the scale there (`grad_scale_dev`), so no host read
    // stands between the reduction and the updates, and the norm comes back
    // once at the end of the step, after the last kernel that could still be
    // outstanding.
    const float* grad_scale_dev = nullptr;
    if (num_spans_ > 0) {
      // The gradient norm is one device reduction over the ragged span list:
      // `kernels::GradNorm` reads the span table on the device, accumulates in
      // double, and publishes the norm and the clip scale (src/graph/ops.cc).
      // No gradient span is staged, in any precision.
      ops::GradNormForward(norm_grads_, norm_counts_, num_spans_, config_.clip,
                           norm_dev_, norm_dev_ + 1);
      grad_scale_dev = norm_dev_ + 1;
    }

    // The learning-rate multiplier is the schedule's, and only the schedule's:
    // `group.lr` already carries `init_lr_frac` (applied once in `Build`), so a
    // second scaling here would square the factor (design decision D3 in
    // `nanochat/optim.h`). A driver that resolves the rate from something other
    // than the step -- the SFT progress stream of design decision D1 -- hands
    // its value to `SetProgressMultiplier`, which replaces the schedule's
    // output for that step instead of multiplying it.
    const float lrm = lr_multiplier_override_ >= 0.0f
                          ? lr_multiplier_override_
                          : scheduler_.LrMultiplier(step);
    // The AdamW records, refilled each step for the same reason: the rate is
    // the step's.
    adamw_args_.clear();
    for (AdamWGroup& group : adamw_groups_) {
      for (std::size_t i = 0; i < group.params.size(); ++i) {
        AdamWGroupArgs record;
        record.n = static_cast<int>(group.params[i].count);
        record.params.lr = group.lr * lrm;
        record.params.beta1 = group.beta1;
        record.params.beta2 = group.beta2;
        record.params.eps = group.eps;
        record.params.weight_decay = group.weight_decay;
        record.params.step = step;
        record.params.grad_scale.dev = grad_scale_dev;
        record.master = group.params[i].master;
        record.value = group.params[i].value;
        record.grads = group.params[i].grad;
        record.m = group.m + group.moment_offsets[i];
        record.v = group.v + group.moment_offsets[i];
        adamw_args_.push_back(record);
      }
    }

    // The Muon schedules come from the shared Scheduler: the learning rate is
    // the matrix rate times the LR multiplier, momentum decays over the run,
    // and the decoupled weight decay follows the cosine schedule.
    const float momentum = scheduler_.MuonMomentum(step);
    const float muon_weight_decay = scheduler_.WeightDecay(step);

    // The set is the step's: a refilled list, because the learning rate and the
    // momentum of every group are the step's own.
    muon_args_.clear();
    for (MuonGroup& group : muon_groups_) {
      GatherStackedGrads(group);
      GatherStackedMaster(group);
      MuonGroupArgs args;
      args.params.num_params = group.num_params;
      args.params.rows = group.rows;
      args.params.cols = group.cols;
      args.params.lr = group.lr * lrm;
      args.params.momentum = momentum;
      args.params.beta2 = config_.muon_beta2;
      args.params.weight_decay = muon_weight_decay;
      args.params.ns_steps = config_.muon_ns_steps;
      args.params.red_dim = group.red_dim;
      args.params.nesterov = true;
      args.params.grad_scale.dev = grad_scale_dev;
      args.stacked_grads = group.packed ? group.stacked_grads : group.stack;
      args.stacked_master = group.stacked_master;
      args.stacked_values = group.stacked_values;
      args.buf1 = group.buf1;
      args.buf2 = group.buf2;
      muon_args_.push_back(args);
    }
    // One call for the whole stage: the AdamW parameters and the Muon groups.
    // Neither half reads a buffer of the other, so the backend chooses the
    // order and runs how much of it at once it likes; the gathers above and the
    // scatters below stay outside the call, so no parameter buffer is touched
    // by two groups inside it.
    kernels::OptimizerStage(
        adamw_args_.data(), static_cast<int>(adamw_args_.size()),
        muon_args_.data(), static_cast<int>(muon_args_.size()));
    for (MuonGroup& group : muon_groups_) ScatterStacked(group);
    if (model_ != nullptr) model_->NotifyWeightsUpdated();

    // The pre-clip norm stays on the device; the accessor copies it back. A
    // caller that does not read it therefore pays neither a copy nor a drain.
    norm_stale_ = grad_scale_dev != nullptr;
  }

  float GradNorm() const override {
    if (norm_stale_) {
      kernels::Memcpy(&grad_norm_, norm_dev_, sizeof(grad_norm_),
                      CopyDir::kDeviceToHost);
      norm_stale_ = false;
    }
    return grad_norm_;
  }

  // Overrides the learning-rate multiplier of the next `Step` calls, or returns
  // to the scheduler's own curve for a negative value (design decision D1). The
  // value is a multiplier, not a rate: `Step` still multiplies `group.lr` by it
  // exactly once, so no call site scales a rate.
  void SetProgressMultiplier(float multiplier) {
    lr_multiplier_override_ = multiplier;
  }

  // Visits every parameter with its offset in the concatenated `master`
  // record, which the grouping fixes: AdamW groups first (in
  // `setup_optimizer` order), then the Muon groups by shape. The offsets are
  // computed here so the record layout stays independent of the gradient
  // handling.
  template <typename Fn>
  void ForEachParam(Fn fn) const {
    std::int64_t offset = 0;
    for (const AdamWGroup& group : adamw_groups_) {
      for (const ParamView& view : group.params) {
        fn(view, offset);
        offset += view.count;
      }
    }
    for (const MuonGroup& group : muon_groups_) {
      for (const ParamView& view : group.params) {
        fn(view, offset);
        offset += view.count;
      }
    }
  }

  // The fp32 master weights are model state. In the fp32 build they alias the
  // parameters, so the record is a copy of the model state.
  void SaveMasterRecord(Checkpoint* checkpoint) const {
    if (checkpoint == nullptr || total_count_ <= 0) return;
    std::vector<float> host(static_cast<std::size_t>(total_count_), 0.0f);
    ForEachParam([&](const ParamView& view, std::int64_t offset) {
      if (view.master == nullptr || view.count <= 0) return;
      kernels::Memcpy(host.data() + offset, view.master,
                      static_cast<std::size_t>(view.count) * sizeof(float),
                      CopyDir::kDeviceToHost);
    });
    TensorRecord record;
    record.name = "master";
    record.dtype = DType::kFp32;
    record.shape.assign(1, total_count_);
    record.data.resize(host.size() * sizeof(float));
    std::memcpy(record.data.data(), host.data(), record.data.size());
    checkpoint->AddOptimizerState(std::move(record));
  }

  void LoadMasterRecord(const TensorRecord& record) {
    const std::size_t available = record.data.size();
    ForEachParam([&](const ParamView& view, std::int64_t offset) {
      if (view.master == nullptr || view.count <= 0) return;
      const std::size_t wanted =
          static_cast<std::size_t>(view.count) * sizeof(float);
      const std::size_t at = static_cast<std::size_t>(offset) * sizeof(float);
      if (at + wanted > available) return;
      kernels::Memcpy(view.master, record.data.data() + at, wanted,
                      CopyDir::kHostToDevice);
    });
    if (model_ != nullptr) model_->SyncCompute();
  }

  // Optimizer-state checkpoint records: the AdamW first/second moments and the
  // Muon momentum/second-moment buffers, beside the model parameters.
  void SaveState(Checkpoint* checkpoint) const {
    SaveMasterRecord(checkpoint);
    for (const AdamWGroup& group : adamw_groups_) {
      const std::string name = std::string("adamw.") + KindName(group.kind);
      AddOptimizerStateRecord(checkpoint, name + ".m", group.m,
                              group.moment_count);
      AddOptimizerStateRecord(checkpoint, name + ".v", group.v,
                              group.moment_count);
    }
    for (const MuonGroup& group : muon_groups_) {
      const std::int64_t mat_total =
          static_cast<std::int64_t>(group.num_params) * group.mat;
      const std::string name = "muon." + std::to_string(group.rows) + "x" +
                               std::to_string(group.cols);
      AddOptimizerStateRecord(checkpoint, name + ".buf1", group.buf1,
                              mat_total);
      AddOptimizerStateRecord(checkpoint, name + ".buf2", group.buf2,
                              group.buf2_len);
    }
  }

  // Copies every matching record into the group buffers. Returns true when at
  // least one record was restored.
  bool LoadState(const Checkpoint& checkpoint) {
    bool restored = false;
    auto load = [&](const std::string& name, float* data, std::int64_t count) {
      if (data == nullptr || count <= 0) return;
      const TensorRecord* record = checkpoint.FindOptimizerState(name);
      if (record == nullptr || record->dtype != DType::kFp32) return;
      const std::size_t wanted =
          static_cast<std::size_t>(count) * sizeof(float);
      const std::size_t bytes = std::min(wanted, record->data.size());
      if (bytes == 0) return;
      kernels::Memcpy(data, record->data.data(), bytes, CopyDir::kHostToDevice);
      restored = true;
    };
    for (const AdamWGroup& group : adamw_groups_) {
      const std::string name = std::string("adamw.") + KindName(group.kind);
      load(name + ".m", group.m, group.moment_count);
      load(name + ".v", group.v, group.moment_count);
    }
    for (const MuonGroup& group : muon_groups_) {
      const std::int64_t mat_total =
          static_cast<std::int64_t>(group.num_params) * group.mat;
      const std::string name = "muon." + std::to_string(group.rows) + "x" +
                               std::to_string(group.cols);
      load(name + ".buf1", group.buf1, mat_total);
      load(name + ".buf2", group.buf2, group.buf2_len);
    }
    const TensorRecord* master_record = checkpoint.FindOptimizerState("master");
    if (master_record != nullptr && master_record->dtype == DType::kFp32) {
      LoadMasterRecord(*master_record);
      restored = true;
    }
    return restored;
  }

  // Test-only introspection (declared by src/optim/optim_test.cc). Reports the
  // group that owns `name`: kind 0 = AdamW, 1 = Muon, the matrix extents, and
  // the nominal (pre-schedule) learning rate.
  bool GroupForTest(const char* name, int* kind, int* rows, int* cols,
                    float* lr) const {
    const std::string target(name);
    for (const AdamWGroup& group : adamw_groups_) {
      for (const ParamView& view : group.params) {
        if (target != view.name) continue;
        if (kind != nullptr) *kind = 0;
        if (rows != nullptr) *rows = view.rows;
        if (cols != nullptr) *cols = view.cols;
        if (lr != nullptr) *lr = group.lr;
        return true;
      }
    }
    for (const MuonGroup& group : muon_groups_) {
      for (const ParamView& view : group.params) {
        if (target != view.name) continue;
        if (kind != nullptr) *kind = 1;
        if (rows != nullptr) *rows = view.rows;
        if (cols != nullptr) *cols = view.cols;
        if (lr != nullptr) *lr = group.lr;
        return true;
      }
    }
    return false;
  }

 private:
  void Build(Model* model) {
    model_ = model;
    views_ = model->params();
    const float scale = DmodelLrScale(model->config().hidden_dim);

    struct Spec {
      AdamWKind kind;
      float lr;
      float beta1;
      float beta2;
      float weight_decay;
    };
    // The per-group learning rates, betas, and weight decays of
    // `setup_optimizer`, in its exact order.
    const Spec specs[] = {
        {AdamWKind::kLmHead, config_.unembedding_lr * scale, 0.8f, 0.96f,
         0.01f},
        {AdamWKind::kEmbedding, config_.embedding_lr * scale, 0.8f, 0.995f,
         0.001f},
        {AdamWKind::kValueEmbedding, config_.embedding_lr * scale * 0.5f, 0.8f,
         0.995f, 0.01f},
        {AdamWKind::kResid, config_.scalar_lr * 0.01f, 0.8f, 0.95f, 0.05f},
        {AdamWKind::kX0, config_.scalar_lr, 0.96f, 0.95f, 0.0f},
        {AdamWKind::kSmear, 0.2f, 0.8f, 0.95f, 0.0f},
    };
    adamw_groups_.resize(sizeof(specs) / sizeof(specs[0]));
    for (std::size_t i = 0; i < adamw_groups_.size(); ++i) {
      AdamWGroup& group = adamw_groups_[i];
      group.kind = specs[i].kind;
      // Design decision D3: the reference multiplies every group rate by
      // `init_lr_frac` once, before the first step, and lets the schedule take
      // it from there. The scaling happens here, where the per-group rate is
      // set, and nowhere else; the smear group is scaled like every other group
      // even though its rate is a constant of the recipe rather than a
      // configured rate.
      group.lr = specs[i].lr * config_.init_lr_frac;
      group.beta1 = specs[i].beta1;
      group.beta2 = specs[i].beta2;
      group.eps = config_.adam_eps;
      group.weight_decay = specs[i].weight_decay;
    }

    // Classify every parameter. The name is the only stable handle the public
    // Model API exposes, and the model reports parameters in grouping order.
    std::map<std::pair<int, int>, std::vector<ParamView>> muon_by_shape;
    for (const ParamView& view : views_) {
      const std::string name(view.name);
      int index = -1;
      if (name == "lm_head.weight") {
        index = 0;
      } else if (name == "transformer.wte.weight") {
        index = 1;
      } else if (name.rfind("value_embeds.", 0) == 0) {
        index = 2;
      } else if (name == "resid_lambdas") {
        index = 3;
      } else if (name == "x0_lambdas") {
        index = 4;
      } else if (name == "smear_gate.weight" || name == "smear_lambda" ||
                 name == "backout_lambda") {
        index = 5;
      }
      if (index >= 0) {
        adamw_groups_[static_cast<std::size_t>(index)].params.push_back(view);
        continue;
      }
      // Everything else is a matrix parameter owned by Muon, grouped by shape.
      muon_by_shape[std::make_pair(view.rows, view.cols)].push_back(view);
    }

    // `std::map` iterates in ascending shape order, matching Python's
    // `for shape in sorted({p.shape...})`.
    for (auto& entry : muon_by_shape) {
      MuonGroup group;
      group.rows = entry.first.first;
      group.cols = entry.first.second;
      group.params = std::move(entry.second);
      group.num_params = static_cast<int>(group.params.size());
      group.mat = static_cast<std::int64_t>(group.rows) * group.cols;
      const bool reduce_cols = group.rows >= group.cols;
      group.red_dim = reduce_cols ? -1 : -2;
      group.buf2_len = static_cast<std::int64_t>(group.num_params) *
                       (reduce_cols ? group.rows : group.cols);
      // `init_lr_frac` scales the Muon matrices too, once, in the same place as
      // the AdamW groups (design decision D3).
      group.lr = config_.matrix_lr * config_.init_lr_frac *
                 std::sqrt(std::max(1.0f, static_cast<float>(group.rows) /
                                              static_cast<float>(group.cols)));
      muon_groups_.push_back(std::move(group));
    }

    // The AdamW moments are per-group and offset by the parameter order; the
    // gradient spans feed `GradNorm`; `total_count_` sizes the concatenated
    // `master` record.
    std::vector<const GradientType*> grad_spans;
    std::vector<int> span_counts;
    std::int64_t total = 0;
    for (AdamWGroup& group : adamw_groups_) {
      for (const ParamView& view : group.params) {
        group.moment_offsets.push_back(group.moment_count);
        total += view.count;
        group.moment_count += view.count;
        grad_spans.push_back(view.grad);
        span_counts.push_back(static_cast<int>(view.count));
      }
    }
    for (const MuonGroup& group : muon_groups_) {
      for (const ParamView& view : group.params) {
        total += view.count;
        grad_spans.push_back(view.grad);
        span_counts.push_back(static_cast<int>(view.count));
      }
    }
    total_count_ = total;

    // The span table is device memory: `GradNorm` walks it on the device. It is
    // built once, because the parameter buffers never move.
    num_spans_ = static_cast<int>(grad_spans.size());
    if (num_spans_ > 0) {
      const std::size_t table =
          static_cast<std::size_t>(num_spans_) * sizeof(const GradientType*);
      norm_grads_ = static_cast<const GradientType**>(kernels::Alloc(table));
      kernels::Memcpy(norm_grads_, grad_spans.data(), table,
                      CopyDir::kHostToDevice);
      const std::size_t counts_bytes =
          static_cast<std::size_t>(num_spans_) * sizeof(int);
      norm_counts_ = static_cast<int*>(kernels::Alloc(counts_bytes));
      kernels::Memcpy(norm_counts_, span_counts.data(), counts_bytes,
                      CopyDir::kHostToDevice);
    }

    // A gathered gradient stack per group the model did not lay out as one run:
    // `MuonUpdate` reads `[num_params, rows, cols]`, and the whole Muon stage
    // is one `OptimizerStage` call, so a group cannot borrow a buffer another
    // group is using at the same time. A packed group needs no stack at all,
    // because the model's slab already is one, so only the odd shapes allocate.
    // One stack per group is at most one fp32 copy of a group's gradients, and
    // the shapes that need one are the ones no slab holds.
    for (MuonGroup& group : muon_groups_) group.packed = PackedRun(group);
    // One two-element buffer: the norm and the clip scale.
    norm_dev_ = static_cast<float*>(kernels::Alloc(2 * sizeof(float)));

    for (AdamWGroup& group : adamw_groups_) {
      group.m = static_cast<float*>(kernels::Alloc(
          static_cast<std::size_t>(group.moment_count) * sizeof(float)));
      group.v = static_cast<float*>(kernels::Alloc(
          static_cast<std::size_t>(group.moment_count) * sizeof(float)));
      if (group.moment_count > 0) {
        kernels::Memset(
            group.m, 0,
            static_cast<std::size_t>(group.moment_count) * sizeof(float));
        kernels::Memset(
            group.v, 0,
            static_cast<std::size_t>(group.moment_count) * sizeof(float));
      }
    }

    muon_args_.reserve(muon_groups_.size());
    std::size_t adamw_records = 0;
    for (const AdamWGroup& group : adamw_groups_) {
      adamw_records += group.params.size();
    }
    adamw_args_.reserve(adamw_records);
    for (MuonGroup& group : muon_groups_) {
      const std::int64_t mat_total =
          static_cast<std::int64_t>(group.num_params) * group.mat;
      // A packed group reads and writes the model's own slabs, so it allocates
      // nothing: `stacked_grads`, `stacked_master`, and `stacked_values` are
      // the run the model laid out (`src/graph/model_impl.h`, ShapeSlab). The
      // arithmetic and the order are the same, so the values are the same, and
      // the fixture is the gate.
      if (group.packed) {
        group.stacked_grads = group.params[0].grad;
        group.stacked_values = group.params[0].value;
        group.stacked_master = group.params[0].master;
      } else {
        group.owns_buffers = true;
        group.stacked_values =
            static_cast<ComputeType*>(kernels::Alloc(ComputeBytes(mat_total)));
        if constexpr (std::is_same_v<ComputeType, float>) {
          group.stacked_master = reinterpret_cast<float*>(group.stacked_values);
        } else {
          group.stacked_master = static_cast<float*>(kernels::Alloc(
              static_cast<std::size_t>(mat_total) * sizeof(float)));
        }
        group.stacked_grads = nullptr;
        group.stack = static_cast<GradientType*>(
            kernels::Alloc(GradientBytes(mat_total)));
      }
      group.buf1 = static_cast<float*>(
          kernels::Alloc(static_cast<std::size_t>(mat_total) * sizeof(float)));
      group.buf2 = static_cast<float*>(kernels::Alloc(
          static_cast<std::size_t>(group.buf2_len) * sizeof(float)));
      if (mat_total > 0) {
        kernels::Memset(group.buf1, 0,
                        static_cast<std::size_t>(mat_total) * sizeof(float));
      }
      if (group.buf2_len > 0) {
        kernels::Memset(
            group.buf2, 0,
            static_cast<std::size_t>(group.buf2_len) * sizeof(float));
      }
    }
  }

  void Release() {
    if (norm_grads_ != nullptr) kernels::Free(norm_grads_);
    if (norm_counts_ != nullptr) kernels::Free(norm_counts_);
    if (norm_dev_ != nullptr) kernels::Free(norm_dev_);
    for (AdamWGroup& group : adamw_groups_) {
      if (group.m != nullptr) kernels::Free(group.m);
      if (group.v != nullptr) kernels::Free(group.v);
    }
    for (MuonGroup& group : muon_groups_) {
      // buf1 and buf2 belong to the optimizer whether or not the group adopted
      // the model's slabs; only the two adopted pointers are the model's.
      if (group.owns_buffers) {
        if (group.stacked_values != nullptr)
          kernels::Free(group.stacked_values);
        if constexpr (!std::is_same_v<ComputeType, float>) {
          if (group.stacked_master != nullptr)
            kernels::Free(group.stacked_master);
        }
      }
      if (group.buf1 != nullptr) kernels::Free(group.buf1);
      if (group.buf2 != nullptr) kernels::Free(group.buf2);
      if (group.stack != nullptr) kernels::Free(group.stack);
    }
    norm_grads_ = nullptr;
    norm_counts_ = nullptr;
    norm_dev_ = nullptr;
  }

  // True when the model laid the group's parameters out as one run of one shape
  // slab: every member's `mat` elements are the next `mat` elements of the
  // first member's buffer, in `value`, `grad`, and `master` alike. The kernel
  // then reads `[num_params, rows, cols]` where the parameters already lie, and
  // the step copies nothing.
  static bool PackedRun(const MuonGroup& group) {
    if (group.num_params < 1) return false;
    const ParamView& first = group.params[0];
    if (first.value == nullptr || first.grad == nullptr ||
        first.master == nullptr) {
      return false;
    }
    for (int i = 1; i < group.num_params; ++i) {
      const std::int64_t offset = static_cast<std::int64_t>(i) * group.mat;
      const ParamView& view = group.params[static_cast<std::size_t>(i)];
      if (view.value != first.value + offset) return false;
      if (view.grad != first.grad + offset) return false;
      if (view.master != first.master + offset) return false;
    }
    return true;
  }

  // Gather one Muon group's gradients into its own stack, in the group's
  // parameter order, so the kernel sees the `[num_params, rows, cols]` layout
  // the flat buffer used to provide. A packed group skips this: its gradients
  // are already the stack.
  void GatherStackedGrads(const MuonGroup& group) {
    if (group.packed) return;
    for (int i = 0; i < group.num_params; ++i) {
      kernels::Memcpy(group.stack + static_cast<std::int64_t>(i) * group.mat,
                      group.params[static_cast<std::size_t>(i)].grad,
                      GradientBytes(group.mat), CopyDir::kDeviceToDevice);
    }
  }

  // Gather the fp32 master of every parameter in a stacked group.
  template <typename Group>
  static void GatherStackedMaster(Group& group) {
    if (group.packed) return;
    for (int i = 0; i < group.num_params; ++i) {
      kernels::Memcpy(
          group.stacked_master + static_cast<std::int64_t>(i) * group.mat,
          group.params[static_cast<std::size_t>(i)].master,
          static_cast<std::size_t>(group.mat) * sizeof(float),
          CopyDir::kDeviceToDevice);
    }
  }

  // Write the updated master and the compute copy back to every parameter.
  template <typename Group>
  static void ScatterStacked(Group& group) {
    if (group.packed) return;
    for (int i = 0; i < group.num_params; ++i) {
      const std::int64_t offset = static_cast<std::int64_t>(i) * group.mat;
      kernels::Memcpy(group.params[static_cast<std::size_t>(i)].master,
                      group.stacked_master + offset,
                      static_cast<std::size_t>(group.mat) * sizeof(float),
                      CopyDir::kDeviceToDevice);
      kernels::Memcpy(group.params[static_cast<std::size_t>(i)].value,
                      group.stacked_values + offset, ComputeBytes(group.mat),
                      CopyDir::kDeviceToDevice);
    }
  }

  // One Muon step over every stacked group. The schedules come from the shared
  // Scheduler, so the kernel sees only the resolved per-step scalars.
  Model* model_ = nullptr;
  OptimizerConfig config_;
  Scheduler scheduler_;
  std::vector<ParamView> views_;
  std::vector<AdamWGroup> adamw_groups_;
  std::vector<MuonGroup> muon_groups_;
  const GradientType** norm_grads_ = nullptr;  // device table, `num_spans_`
  int* norm_counts_ = nullptr;                 // device table, `num_spans_`
  int num_spans_ = 0;
  // One entry per Muon group, refilled each step: the learning rate and the
  // momentum of the stage are the step's, so the set is the step's too.
  std::vector<MuonGroupArgs> muon_args_;
  // One entry per AdamW parameter, refilled each step for the same reason.
  std::vector<AdamWGroupArgs> adamw_args_;
  float* norm_dev_ = nullptr;
  std::int64_t total_count_ = 0;
  // The norm, and whether the device holds a newer one. The accessor is
  // `const`, so both members are `mutable`.
  mutable float grad_norm_ = 0.0f;
  mutable bool norm_stale_ = false;
  // A negative value means "no override": `Step` uses `LrMultiplier(step)`.
  float lr_multiplier_override_ = -1.0f;
};

}  // namespace

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------
//
// `step` is 1-based (Optimizer::Step); nanochat's loop counter `it` is 0-based,
// so every schedule is evaluated at `it = step - 1`.

int Scheduler::WarmdownIters() const {
  // Round half to even, to match Python's `round` (D9). The product is
  // evaluated in double, as the reference does.
  const double value = static_cast<double>(config_.warmdown_ratio) *
                       static_cast<double>(config_.num_iterations);
  return static_cast<int>(std::nearbyint(value));
}

float Scheduler::LrMultiplier(int step) const {
  const int it = step - 1;
  const int warmup = config_.warmup_steps;
  const int num_iters = config_.num_iterations;
  const int warmdown = WarmdownIters();
  if (warmup > 0 && it < warmup) {
    return static_cast<float>(it + 1) / static_cast<float>(warmup);
  }
  if (warmdown <= 0 || it <= num_iters - warmdown) return 1.0f;
  const float progress =
      static_cast<float>(num_iters - it) / static_cast<float>(warmdown);
  return progress + (1.0f - progress) * config_.final_lr_frac;
}

// The SFT learning-rate multiplier (design decision D1): the body of
// `scripts/chat_sft.py:310-317`, in the same three branches and with the same
// endpoints. `progress` is the fraction of the run that has happened, not a
// step count, because an SFT run stops at the end of its data and a step total
// fixed before the run started does not describe it.
float Scheduler::LrMultiplierForProgress(float progress) const {
  const float warmup = config_.warmup_ratio;
  const float warmdown = config_.warmdown_ratio;
  // Branch 1: the warmup. The `warmup > 0` guard is what keeps the division
  // finite for the pinned SFT run, whose `warmup_ratio` is 0, and
  // it agrees with the reference: `progress < warmup_ratio` is false for every
  // non-negative `progress` when the ratio is 0.
  if (warmup > 0.0f && progress < warmup) {
    return (progress + 1e-8f) / warmup;
  }
  // Branch 2: the constant segment. It is inclusive at its right endpoint, so
  // the segment ends exactly at `1 - warmdown_ratio`.
  if (progress <= 1.0f - warmdown) return 1.0f;
  // Branch 3: the warmdown, ending at `final_lr_frac` for `progress == 1`. A
  // `warmdown_ratio` of 0 leaves no segment to walk, so the run ends at the
  // final fraction instead of dividing by zero.
  if (warmdown <= 0.0f) return config_.final_lr_frac;
  const float decay = (progress - (1.0f - warmdown)) / warmdown;
  return 1.0f + decay * (config_.final_lr_frac - 1.0f);
}

float Scheduler::MuonMomentum(int step) const {
  const int it = step - 1;
  const int num_iters = config_.num_iterations;
  const int warmdown = WarmdownIters();
  const int warmdown_start = num_iters - warmdown;
  const float warmup = config_.muon_momentum_warmup_steps;
  if (warmup > 0.0f && static_cast<float>(it) < warmup) {
    const float frac = static_cast<float>(it) / warmup;
    return (1.0f - frac) * config_.muon_momentum_start +
           frac * config_.muon_momentum_peak;
  }
  if (warmdown > 0 && it >= warmdown_start) {
    const float progress =
        static_cast<float>(it - warmdown_start) / static_cast<float>(warmdown);
    return config_.muon_momentum_peak * (1.0f - progress) +
           config_.muon_momentum_final * progress;
  }
  return config_.muon_momentum_peak;
}

float Scheduler::WeightDecay(int step) const {
  if (config_.num_iterations <= 0) return config_.weight_decay_base;
  const int it = step - 1;
  const float ratio =
      static_cast<float>(it) / static_cast<float>(config_.num_iterations);
  return config_.weight_decay_base * 0.5f * (1.0f + std::cos(kPi * ratio));
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

// Optimizer state. The records live in `Checkpoint`, not in the public
// `Optimizer` surface, so `src/harness/train.cc` moves them across the
// checkpoint boundary with these two functions.
void SaveOptimizerState(const Optimizer& optimizer, Checkpoint* checkpoint) {
  const auto* impl = dynamic_cast<const NanochatOptimizer*>(&optimizer);
  if (impl == nullptr) return;
  impl->SaveState(checkpoint);
}

bool LoadOptimizerState(const Checkpoint& checkpoint, Optimizer* optimizer) {
  auto* impl = dynamic_cast<NanochatOptimizer*>(optimizer);
  if (impl == nullptr) return false;
  return impl->LoadState(checkpoint);
}

// The progress schedule's entry point (design decision D1).
// `Optimizer::Step` resolves the learning-rate multiplier from
// `Scheduler::LrMultiplier`, which is the pretraining curve indexed by a step
// total. An SFT run follows `LrMultiplierForProgress` instead, and it needs the
// momentum and weight-decay schedules to keep their step indexing (design
// decision D2), so the driver resolves the multiplier and hands it over here.
// This replaces the schedule's output for the following steps; it never scales
// `group.lr`, because `init_lr_frac` already did that once in `Build` (design
// decision D3).
void SetOptimizerProgressMultiplier(Optimizer* optimizer, float multiplier) {
  auto* impl = dynamic_cast<NanochatOptimizer*>(optimizer);
  if (impl == nullptr) return;
  impl->SetProgressMultiplier(multiplier);
}

// Restores the scheduler's own curve, so a driver that stops feeding progress
// (or a later phase that drives the same optimizer from steps) sees
// `LrMultiplier(step)` again.
void ClearOptimizerProgressMultiplier(Optimizer* optimizer) {
  SetOptimizerProgressMultiplier(optimizer, -1.0f);
}

// The optimizer-step record. The container has no integer dtype, so one
// four-byte record carries the little-endian int32 step. `SaveOptimizerState`
// writes the group buffers; this writes the driver's counter beside them.
void SaveOptimizerStep(int step, Checkpoint* checkpoint) {
  if (checkpoint == nullptr) return;
  TensorRecord record;
  record.name = kOptimizerStepRecordName;
  record.dtype = DType::kFp32;
  record.shape.assign(1, 1);
  const std::uint32_t raw = static_cast<std::uint32_t>(step);
  record.data.resize(sizeof(std::uint32_t));
  record.data[0] = static_cast<std::byte>(raw & 0xffu);
  record.data[1] = static_cast<std::byte>((raw >> 8) & 0xffu);
  record.data[2] = static_cast<std::byte>((raw >> 16) & 0xffu);
  record.data[3] = static_cast<std::byte>((raw >> 24) & 0xffu);
  checkpoint->AddOptimizerState(std::move(record));
}

int LoadOptimizerStep(const Checkpoint& checkpoint) {
  const TensorRecord* record =
      checkpoint.FindOptimizerState(kOptimizerStepRecordName);
  if (record == nullptr || record->data.size() < sizeof(std::uint32_t)) {
    return 0;
  }
  const std::uint32_t raw =
      static_cast<std::uint32_t>(record->data[0]) |
      (static_cast<std::uint32_t>(record->data[1]) << 8) |
      (static_cast<std::uint32_t>(record->data[2]) << 16) |
      (static_cast<std::uint32_t>(record->data[3]) << 24);
  return static_cast<int>(static_cast<std::int32_t>(raw));
}

// Test-only introspection; declared (not frozen) by src/optim/optim_test.cc.
bool OptimizerParamGroupForTest(const Optimizer* optimizer, const char* name,
                                int* kind, int* rows, int* cols, float* lr) {
  const auto* impl = dynamic_cast<const NanochatOptimizer*>(optimizer);
  if (impl == nullptr || name == nullptr) return false;
  return impl->GroupForTest(name, kind, rows, cols, lr);
}

std::unique_ptr<Optimizer> CreateOptimizer(Model* model,
                                           const OptimizerConfig& config,
                                           const Scheduler& scheduler) {
  return std::make_unique<NanochatOptimizer>(model, config, scheduler);
}

}  // namespace nanochat
