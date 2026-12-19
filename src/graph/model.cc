// The train graph: a fixed forward pass, a hand-written reverse-order backward
// pass over the saved activations, and one optimizer step. There is no autograd
// engine and no graph IR (the non-goals in README.md); the topology lives here
// and nowhere else. md.
//
// The forward and backward mirror nanochat's gpt.py exactly:
//  embed -> norm -> smear -> N x (resid blend, QK-norm + RoPE + 1.2 scale,
//   sliding-window GQA with a ResFormer value gate, relu^2 MLP) -> mid-layer
//   backout -> final norm -> lm_head -> softcap -> cross-entropy.
//
// The reusable pieces (Linear, Block, Mlp, ValueResidual, Smear, Backout) live
// in ops.cc; this file only wires them into the training graph and its
// reverse-order backward.

#include "absl/status/statusor.h"
#include "src/graph/model_factory.h"
#include "src/graph/model_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/model_spec.h"
#include "nanochat/optim.h"
#include "src/graph/ops.h"

namespace nanochat {
namespace {

// Deterministic xorshift64* random source for InitWeights.
class Rng {
 public:
  explicit Rng(std::uint64_t seed)
      : state_(seed != 0 ? seed : 0x9e3779b97f4a7c15ull) {}

  std::uint64_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return state_;
  }

  float Uniform01() {
    return static_cast<float>((Next() >> 11) * (1.0 / 9007199254740992.0));
  }

  float Uniform(float lo, float hi) { return lo + (hi - lo) * Uniform01(); }

  float Normal() {
    double u1 = Uniform01();
    if (u1 < 1e-7) u1 = 1e-7;
    const double u2 = Uniform01();
    const double kTwoPi = 6.28318530717958647692;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(kTwoPi * u2));
  }

 private:
  std::uint64_t state_;
};

void FillNormal(float* data, std::int64_t count, float stddev, Rng* rng) {
  if (count <= 0) return;
  std::vector<float> host(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    host[static_cast<std::size_t>(i)] = stddev * rng->Normal();
  }
  kernels::Memcpy(data, host.data(),
                  static_cast<std::size_t>(count) * sizeof(float),
                  CopyDir::kHostToDevice);
}

void FillUniform(float* data, std::int64_t count, float lo, float hi,
                 Rng* rng) {
  if (count <= 0) return;
  std::vector<float> host(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    host[static_cast<std::size_t>(i)] = rng->Uniform(lo, hi);
  }
  kernels::Memcpy(data, host.data(),
                  static_cast<std::size_t>(count) * sizeof(float),
                  CopyDir::kHostToDevice);
}

void FillZeroFp32(float* data, std::int64_t count) {
  kernels::Memset(data, 0, static_cast<std::size_t>(count) * sizeof(float));
}

void FillZero(ComputeType* data, std::int64_t count) {
  kernels::Memset(data, 0,
                  static_cast<std::size_t>(count) * sizeof(ComputeType));
}

// Reads a single `ComputeType` that may live in device memory (CUDA backend)
// or host memory (CPU backend). Used for the scalar parameters `resid_`,
// `x0_lambda_`, `smear_lambda_`, and `backout_lambda_`.
float ReadHost(const ComputeType* p) {
  ComputeType raw = ToC(0.0f);
  kernels::Memcpy(&raw, p, sizeof(ComputeType), CopyDir::kDeviceToHost);
  return AsF(raw);
}

// The fp32 view of one scalar parameter, chosen by the build's compute type.
//
// One reason this exists: a scalar the optimizer owns belongs in device memory,
// and the host never needs it. An fp32 build keeps
// the value in its compute buffer, so the master copy is only one option. A
// reduced-precision build reads the master copy, and a null one would make
// every kernel read the default host value instead of the parameter: fail here
// rather than train on zeros.
//
// Both overloads exist in every build, and the compute type picks one, because
// a source may not test the precision define. The one the build does not call
// is unused on purpose.
[[maybe_unused]] const float* ScalarFloatView(const float* value,
                                              const float* master,
                                              const char* /*name*/) {
  if (master != nullptr) return master;
  return value;
}

[[maybe_unused]] const float* ScalarFloatView(const Bf16* /*value*/,
                                              const float* master,
                                              const char* name) {
  if (master != nullptr) return master;
  std::fprintf(stderr,
               "nanochat: %s has no fp32 master copy, and this build reads its "
               "scalars there.\n",
               name);
  std::abort();
}

// Number of targets that are not the ignore index. The classifier writes a zero
// loss for an ignored row and the backward zeroes its gradient, so these rows
// do not enter the mean.
std::int64_t CountValidTargets(const int* targets, std::int64_t rows) {
  std::int64_t valid = 0;
  for (std::int64_t i = 0; i < rows; ++i) {
    if (targets[i] != -1) ++valid;
  }
  return valid;
}

// Stages a host float array for a kernel pointer. The CPU reference backend
// reads host memory; the CUDA backend reads a device copy. The CUDA classifier
// entry point synchronizes before it returns, so the buffer is safe to release
// at the end of the scope that owns it.
// One pointwise call with the parameter block spelled out. The family replaced
// its scalar argument list with `PointwiseParams` for the row broadcast and the
// transcendental codes (docs/contract.md, the parameter block), so the graph
// reads one field per meaning instead of a positional argument.
void Pw(PointwiseOp op, int count, const ComputeType* a, const ComputeType* b,
        ComputeType* out, float alpha = 1.0f, float beta = 0.0f) {
  if (count <= 0) return;
  PointwiseParams params;
  params.op = op;
  params.count = count;
  params.alpha = alpha;
  params.beta = beta;
  kernels::PointwiseForward(params, a, b, out);
}

// Copies a device buffer through the host and converts every element. The
// master/compute sync runs only at initialization and at a checkpoint load, so
// the round trip is never on the training path.
template <typename Src, typename Dst, typename Convert>
void ConvertDeviceBuffer(const Src* src, Dst* dst, std::int64_t count,
                         Convert convert) {
  std::vector<Src> input(static_cast<std::size_t>(count));
  kernels::Memcpy(input.data(), src,
                  static_cast<std::size_t>(count) * sizeof(Src),
                  CopyDir::kDeviceToHost);
  std::vector<Dst> output(static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) {
    output[static_cast<std::size_t>(i)] =
        convert(input[static_cast<std::size_t>(i)]);
  }
  kernels::Memcpy(dst, output.data(),
                  static_cast<std::size_t>(count) * sizeof(Dst),
                  CopyDir::kHostToDevice);
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

TrainModel::TrainModel(const ModelSpec& spec, const Config& config,
                       const Plan& plan)
    : Model(config), spec_(spec), plan_(plan) {
  const int layers = config_.num_layers;

  backout_layer_ = layers / 2;
  lweights_.resize(static_cast<std::size_t>(layers));
  lgrads_.resize(static_cast<std::size_t>(layers));
  lacts_.resize(static_cast<std::size_t>(layers));
  params_.reserve(256);

  // Two device buffers that no parameter owns. The pointwise family has no
  // negation code, and both backout legs multiply by `-backout_lambda`. One
  // element of device memory holds that value, so neither leg reads the host:
  // one 1-element pointwise call per forward refreshes it, in place of two
  // blocking device-to-host copies per step. The second buffer is the running
  // total of the per-micro-batch means: four bytes that a step reads once
  // instead of one row per micro-batch.
  neg_backout_dev_ = static_cast<float*>(kernels::Alloc(sizeof(float)));
  kernels::Memset(neg_backout_dev_, 0, sizeof(float));
  loss_sum_dev_ = static_cast<float*>(kernels::Alloc(sizeof(float)));
  kernels::Memset(loss_sum_dev_, 0, sizeof(float));

  // Two passes over one description. The first counts the matrices of each
  // shape, and the second hands out one slice per matrix from the shape's own
  // device slab. The members of a shape are therefore contiguous in `value`,
  // `grad`, and `master` alike, and the optimizer reads a Muon group where it
  // lies: no gradient gather, no master gather, and no scatter writes it back.
  BuildParams(/*allocating=*/false);
  AllocateSlabs();
  params_.reserve(static_cast<std::size_t>(layers) * 8 + 16);
  BuildParams(/*allocating=*/true);
}

// The description of every parameter, in the optimizer's grouping order:
// unembedding, embedding, value embeddings, the per-layer scalars, then the
// per-block matrices. Both passes run this one body, so the counting pass and
// the allocating pass cannot disagree about the shapes. `allocating_` selects
// the pass, and it is the only difference between them.
void TrainModel::BuildParams(bool allocating) {
  allocating_ = allocating;
  const int layers = config_.num_layers;
  const int hidden = config_.hidden_dim;
  const int heads = config_.num_heads;
  const int kv_heads = config_.num_kv_heads;
  const int head_dim = config_.head_dim();
  const int query_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int mlp_dim = config_.mlp_dim();
  const int padded_vocab = config_.padded_vocab_size;

  {
    const Param& p = AddParam("lm_head.weight",
                              static_cast<std::int64_t>(padded_vocab) * hidden,
                              padded_vocab, hidden);
    lm_head_ = p.value;
    lm_head_grad_ = p.grad;
  }
  {
    const Param& p = AddParam("transformer.wte.weight",
                              static_cast<std::int64_t>(padded_vocab) * hidden,
                              padded_vocab, hidden);
    wte_ = p.value;
    wte_grad_ = p.grad;
  }
  for (int i = 0; i < layers; ++i) {
    if (!BlockHasValueEmbedding(i)) continue;
    char name[64];
    std::snprintf(name, sizeof(name), "value_embeds.%d.weight", i);
    const Param& p =
        AddParam(name, static_cast<std::int64_t>(padded_vocab) * kv_dim,
                 padded_vocab, kv_dim);
    lweights_[i].value_embeds = p.value;
    lgrads_[i].value_embeds_grad = p.grad;
    lweights_[i].has_ve = true;
  }
  {
    const Param& p = AddParam("resid_lambdas", layers, 0, 0);
    resid_ = p.value;
    resid_grad_ = p.grad;
    resid_f32_ = ScalarSource(p);
  }
  {
    const Param& p = AddParam("x0_lambdas", layers, 0, 0);
    x0_lambda_ = p.value;
    x0_lambda_grad_ = p.grad;
    x0_lambda_f32_ = ScalarSource(p);
  }
  {
    const Param& p =
        AddParam("smear_gate.weight", kSmearChannels, 1, kSmearChannels);
    smear_gate_ = p.value;
    smear_gate_grad_ = p.grad;
  }
  {
    const Param& p = AddParam("smear_lambda", 1, 0, 0);
    smear_lambda_ = p.value;
    smear_lambda_grad_ = p.grad;
    smear_lambda_f32_ = ScalarSource(p);
  }
  {
    const Param& p = AddParam("backout_lambda", 1, 0, 0);
    backout_lambda_ = p.value;
    backout_lambda_grad_ = p.grad;
    backout_lambda_f32_ = ScalarSource(p);
  }

  for (int i = 0; i < layers; ++i) {
    ops::BlockWeights& w = lweights_[i];
    ops::BlockGrads& g = lgrads_[i];
    char name[64];
    std::snprintf(name, sizeof(name), "transformer.h.%d.attn.c_q.weight", i);
    {
      const Param& p =
          AddParam(name, static_cast<std::int64_t>(query_dim) * hidden,
                   query_dim, hidden);
      w.c_q = p.value;
      g.c_q_grad = p.grad;
    }
    std::snprintf(name, sizeof(name), "transformer.h.%d.attn.c_k.weight", i);
    {
      const Param& p = AddParam(
          name, static_cast<std::int64_t>(kv_dim) * hidden, kv_dim, hidden);
      w.c_k = p.value;
      g.c_k_grad = p.grad;
    }
    std::snprintf(name, sizeof(name), "transformer.h.%d.attn.c_v.weight", i);
    {
      const Param& p = AddParam(
          name, static_cast<std::int64_t>(kv_dim) * hidden, kv_dim, hidden);
      w.c_v = p.value;
      g.c_v_grad = p.grad;
    }
    std::snprintf(name, sizeof(name), "transformer.h.%d.attn.c_proj.weight", i);
    {
      const Param& p = AddParam(
          name, static_cast<std::int64_t>(hidden) * hidden, hidden, hidden);
      w.c_proj_attn = p.value;
      g.c_proj_attn_grad = p.grad;
    }
    if (BlockHasValueEmbedding(i)) {
      std::snprintf(name, sizeof(name), "transformer.h.%d.attn.ve_gate.weight",
                    i);
      const Param& p =
          AddParam(name, kVeGateChannels * kv_heads, kv_heads, kVeGateChannels);
      w.ve_gate = p.value;
      g.ve_gate_grad = p.grad;
    }
    std::snprintf(name, sizeof(name), "transformer.h.%d.mlp.c_fc.weight", i);
    {
      const Param& p = AddParam(
          name, static_cast<std::int64_t>(mlp_dim) * hidden, mlp_dim, hidden);
      w.c_fc = p.value;
      g.c_fc_grad = p.grad;
    }
    std::snprintf(name, sizeof(name), "transformer.h.%d.mlp.c_proj.weight", i);
    {
      const Param& p = AddParam(
          name, static_cast<std::int64_t>(hidden) * mlp_dim, hidden, mlp_dim);
      w.c_proj_mlp = p.value;
      g.c_proj_mlp_grad = p.grad;
    }
  }
}

// One slab for each shape the counting pass saw, sized for exactly the number
// of parameters of that shape. A shape whose slice is not a whole number of
// 16-byte units keeps its own allocations, because a vectorized kernel may read
// its compute copy or its gradient copy in 16-byte loads and a slab slice would
// then start at an odd offset.
void TrainModel::AllocateSlabs() {
  constexpr std::int64_t kVectorBytes = 16;
  for (const auto& entry : shape_counts_) {
    const int rows = entry.first.first;
    const int cols = entry.first.second;
    const std::int64_t slice = static_cast<std::int64_t>(rows) * cols;
    const std::int64_t members = entry.second;
    const bool aligned =
        slice > 0 &&
        (slice * static_cast<std::int64_t>(sizeof(ComputeType))) %
                kVectorBytes ==
            0 &&
        (slice * static_cast<std::int64_t>(sizeof(GradientType))) %
                kVectorBytes ==
            0;
    if (!aligned) continue;
    ShapeSlab slab;
    slab.slice = slice;
    slab.capacity = members;
    const std::size_t elements = static_cast<std::size_t>(slice * members);
    slab.value = static_cast<ComputeType*>(
        kernels::Alloc(elements * sizeof(ComputeType)));
    slab.grad = static_cast<GradientType*>(
        kernels::Alloc(elements * sizeof(GradientType)));
    if constexpr (std::is_same_v<ComputeType, float>) {
      slab.master = reinterpret_cast<float*>(slab.value);
    } else {
      slab.master =
          static_cast<float*>(kernels::Alloc(elements * sizeof(float)));
    }
    slabs_.emplace(entry.first, slab);
  }
}

TrainModel::~TrainModel() {
  for (Param& p : params_) {
    if (p.slab_owned) continue;
    if (p.value != nullptr) kernels::Free(p.value);
    if (p.grad != nullptr) kernels::Free(p.grad);
    if constexpr (!std::is_same_v<ComputeType, float>) {
      if (p.master != nullptr) kernels::Free(p.master);
    }
  }
  for (auto& entry : slabs_) {
    ShapeSlab& slab = entry.second;
    if (slab.value != nullptr) kernels::Free(slab.value);
    if (slab.grad != nullptr) kernels::Free(slab.grad);
    if constexpr (!std::is_same_v<ComputeType, float>) {
      if (slab.master != nullptr) kernels::Free(slab.master);
    }
  }
  if (cos_table_dev_ != nullptr) kernels::Free(cos_table_dev_);
  if (sin_table_dev_ != nullptr) kernels::Free(sin_table_dev_);
  if (neg_backout_dev_ != nullptr) kernels::Free(neg_backout_dev_);
  if (loss_sum_dev_ != nullptr) kernels::Free(loss_sum_dev_);
}

TrainModel::Param& TrainModel::AddParam(const std::string& name,
                                        std::int64_t count, int rows,
                                        int cols) {
  Param p;
  p.name = name;
  p.count = count;
  p.rows = rows;
  p.cols = cols;
  const std::size_t elements = static_cast<std::size_t>(count);
  // The counting pass reserves the slab for this shape and hands back a view
  // that is non-null and never written: the caller's pointer assignments are
  // thrown away, and a bf16 build's `ScalarSource` aborts on a missing master.
  if (!allocating_) {
    if (rows > 0 && cols > 0) {
      shape_counts_[std::make_pair(rows, cols)] += 1;
    }
    counting_view_ = Param();
    counting_view_.name = name;
    counting_view_.count = count;
    counting_view_.rows = rows;
    counting_view_.cols = cols;
    ComputeType* scratch =
        reinterpret_cast<ComputeType*>(counting_storage_.data());
    counting_view_.value = scratch;
    counting_view_.grad = reinterpret_cast<GradientType*>(scratch);
    counting_view_.master = reinterpret_cast<float*>(scratch);
    return counting_view_;
  }
  const bool candidate =
      rows > 0 && cols > 0 && count == static_cast<std::int64_t>(rows) * cols;
  if (candidate) {
    auto slab = slabs_.find(std::make_pair(rows, cols));
    if (slab != slabs_.end() && slab->second.used < slab->second.capacity) {
      ShapeSlab& shape = slab->second;
      const std::int64_t offset = shape.used * shape.slice;
      p.value = shape.value + offset;
      p.grad = shape.grad + offset;
      p.master = shape.master + offset;
      p.slab_owned = true;
      shape.used += 1;
      FillZero(p.value, count);
      kernels::Memset(p.grad, 0, elements * sizeof(GradientType));
      if constexpr (!std::is_same_v<ComputeType, float>) {
        kernels::Memset(p.master, 0, elements * sizeof(float));
      }
      params_.push_back(std::move(p));
      return params_.back();
    }
  }
  p.value =
      static_cast<ComputeType*>(kernels::Alloc(elements * sizeof(ComputeType)));
  p.grad = static_cast<GradientType*>(
      kernels::Alloc(elements * sizeof(GradientType)));
  if constexpr (std::is_same_v<ComputeType, float>) {
    p.master = reinterpret_cast<float*>(p.value);
  } else {
    p.master = static_cast<float*>(kernels::Alloc(elements * sizeof(float)));
  }
  FillZero(p.value, count);
  kernels::Memset(p.grad, 0, elements * sizeof(GradientType));
  if constexpr (!std::is_same_v<ComputeType, float>) {
    kernels::Memset(p.master, 0, elements * sizeof(float));
  }
  params_.push_back(std::move(p));
  return params_.back();
}

bool TrainModel::BlockHasValueEmbedding(int layer) const {
  if (layer < 0 || static_cast<std::size_t>(layer) >= spec_.blocks.size()) {
    return false;
  }
  // The block list says whether this block consumes a value embedding (the
  // ResFormer value-gated residual); the derived `Config` says which layers the
  // embedding table covers. A block that declares the plain residual has none,
  // so the two answers cannot drift into a parameter with no gate or a gate
  // with no parameter.
  return spec_.blocks[static_cast<std::size_t>(layer)].residual ==
             ResidualKind::kBlend &&
         config_.has_value_embedding(layer);
}

int TrainModel::BlockWindowLeft(int layer) const {
  if (layer < 0 || static_cast<std::size_t>(layer) >= spec_.blocks.size()) {
    return -1;
  }
  // The mask kind is the block's declared meaning: a `sliding_window` block
  // gets the derived short window, and a `causal` block has no left extent.
  // `-1` is `Config`'s "full context" spelling.
  return spec_.blocks[static_cast<std::size_t>(layer)].attention ==
                 AttentionKind::kSlidingWindow
             ? config_.short_window()
             : -1;
}

// Both public entry points delegate to the factory in `model_factory.cc`, which
// owns the shared validation, the spec lookup, the plan, and the plan log line
// (docs/model.md#public-api). This file keeps the graph.
absl::StatusOr<std::unique_ptr<Model>> Model::Create(const Config& config) {
  return CreateTrainModel(config, SpecSource::kConfigOnly, nullptr);
}

absl::StatusOr<std::unique_ptr<Model>> Model::Create(const Config& config,
                                                     const char* spec_name) {
  return CreateTrainModel(config, SpecSource::kByName, spec_name);
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

void TrainModel::InitWeights(std::uint64_t seed) {
  const int layers = config_.num_layers;
  const int hidden = config_.hidden_dim;
  const int kv_heads = config_.num_kv_heads;
  const int mlp_dim = config_.mlp_dim();
  const int padded_vocab = config_.padded_vocab_size;
  const int kv_dim = config_.kv_dim();

  Rng rng(seed);
  auto master_for = [this](ComputeType* value) {
    for (Param& param : params_) {
      if (param.value == value) return param.master;
    }
    return static_cast<float*>(nullptr);
  };

  FillNormal(master_for(wte_), static_cast<std::int64_t>(padded_vocab) * hidden,
             0.8f, &rng);
  FillNormal(master_for(lm_head_),
             static_cast<std::int64_t>(padded_vocab) * hidden, 0.001f, &rng);

  const float s = std::sqrt(3.0f) / std::sqrt(static_cast<float>(hidden));
  const float denom = static_cast<float>(std::max(layers - 1, 1));
  // Scalar parameters: build on the host, then upload to the (possibly
  // device) parameter buffers.
  std::vector<float> resid_host(static_cast<std::size_t>(layers));
  std::vector<float> x0_host(static_cast<std::size_t>(layers));
  for (int i = 0; i < layers; ++i) {
    resid_host[static_cast<std::size_t>(i)] =
        1.15f - 0.10f * static_cast<float>(i) / denom;
    x0_host[static_cast<std::size_t>(i)] =
        0.20f - 0.15f * static_cast<float>(i) / denom;
  }
  kernels::Memcpy(master_for(resid_), resid_host.data(),
                  resid_host.size() * sizeof(float), CopyDir::kHostToDevice);
  kernels::Memcpy(master_for(x0_lambda_), x0_host.data(),
                  x0_host.size() * sizeof(float), CopyDir::kHostToDevice);
  const float smear_lambda_host = 0.0f;
  const float backout_lambda_host = 0.2f;
  kernels::Memcpy(master_for(smear_lambda_), &smear_lambda_host, sizeof(float),
                  CopyDir::kHostToDevice);
  kernels::Memcpy(master_for(backout_lambda_), &backout_lambda_host,
                  sizeof(float), CopyDir::kHostToDevice);
  FillUniform(master_for(smear_gate_), kSmearChannels, 0.0f, 0.02f, &rng);

  for (int i = 0; i < layers; ++i) {
    ops::BlockWeights& w = lweights_[i];
    FillUniform(master_for(const_cast<ComputeType*>(w.c_q)),
                static_cast<std::int64_t>(config_.query_dim()) * hidden, -s, s,
                &rng);
    FillUniform(master_for(const_cast<ComputeType*>(w.c_k)),
                static_cast<std::int64_t>(kv_dim) * hidden, -s, s, &rng);
    FillUniform(master_for(const_cast<ComputeType*>(w.c_v)),
                static_cast<std::int64_t>(kv_dim) * hidden, -s, s, &rng);
    FillZeroFp32(master_for(const_cast<ComputeType*>(w.c_proj_attn)),
                 static_cast<std::int64_t>(hidden) * hidden);
    FillUniform(master_for(const_cast<ComputeType*>(w.c_fc)),
                static_cast<std::int64_t>(mlp_dim) * hidden, -0.4f * s,
                0.4f * s, &rng);
    FillZeroFp32(master_for(const_cast<ComputeType*>(w.c_proj_mlp)),
                 static_cast<std::int64_t>(hidden) * mlp_dim);
    if (w.has_ve) {
      FillUniform(master_for(const_cast<ComputeType*>(w.value_embeds)),
                  static_cast<std::int64_t>(padded_vocab) * kv_dim, -s, s,
                  &rng);
      FillUniform(master_for(const_cast<ComputeType*>(w.ve_gate)),
                  kVeGateChannels * kv_heads, 0.0f, 0.02f, &rng);
    }
  }
  SyncCompute();
  InvalidateFp8WeightCache();
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------

void TrainModel::BuildRope(int seq) {
  const int head_dim = config_.head_dim();
  const int half = head_dim / 2;
  const std::size_t needed = static_cast<std::size_t>(seq) * half;
  cos_table_.assign(needed, 0.0f);
  sin_table_.assign(needed, 0.0f);
  for (int t = 0; t < seq; ++t) {
    for (int d = 0; d < half; ++d) {
      const float exponent =
          static_cast<float>(2 * d) / static_cast<float>(head_dim);
      const float inv_freq = 1.0f / std::pow(config_.rope_base, exponent);
      const float angle = static_cast<float>(t) * inv_freq;
      cos_table_[static_cast<std::size_t>(t) * half + d] = std::cos(angle);
      sin_table_[static_cast<std::size_t>(t) * half + d] = std::sin(angle);
    }
  }
  // The kernels read the tables from device memory, so keep a device copy.
  if (needed > rope_capacity_) {
    if (cos_table_dev_ != nullptr) kernels::Free(cos_table_dev_);
    if (sin_table_dev_ != nullptr) kernels::Free(sin_table_dev_);
    cos_table_dev_ =
        static_cast<float*>(kernels::Alloc(needed * sizeof(float)));
    sin_table_dev_ =
        static_cast<float*>(kernels::Alloc(needed * sizeof(float)));
    rope_capacity_ = needed;
  }
  kernels::Memcpy(cos_table_dev_, cos_table_.data(), needed * sizeof(float),
                  CopyDir::kHostToDevice);
  kernels::Memcpy(sin_table_dev_, sin_table_.data(), needed * sizeof(float),
                  CopyDir::kHostToDevice);
}

void TrainModel::EnsureRopeCapacity(int seq) {
  const int half = config_.head_dim() / 2;
  const std::size_t needed = static_cast<std::size_t>(seq) * half;
  if (needed <= rope_capacity_) return;
  BuildRope(seq);
}

void TrainModel::BuildTrainWorkspace(int batch, int seq) {
  const int layers = config_.num_layers;
  const int hidden = config_.hidden_dim;
  const int heads = config_.num_heads;
  const int kv_heads = config_.num_kv_heads;
  const int head_dim = config_.head_dim();
  const int query_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int mlp_dim = config_.mlp_dim();
  const int padded_vocab = config_.padded_vocab_size;

  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;
  const std::int64_t stats = static_cast<std::int64_t>(batch) * heads * seq * 2;

  struct CSlot {
    ComputeType** dest;
    std::int64_t count;
  };
  struct FSlot {
    float** dest;
    std::int64_t count;
  };
  std::vector<CSlot> compute_slots;
  std::vector<FSlot> float_slots;
  auto c = [&](ComputeType** dest, std::int64_t count) {
    compute_slots.push_back({dest, count});
  };
  auto f = [&](float** dest, std::int64_t count) {
    float_slots.push_back({dest, count});
  };
  struct BSlot {
    std::uint8_t** dest;
    std::int64_t count;
  };
  std::vector<BSlot> byte_slots;
  // Unused in a dense build, where no byte slot exists.
  [[maybe_unused]] auto b = [&](std::uint8_t** dest, std::int64_t count) {
    byte_slots.push_back({dest, count});
  };

  const bool fp8_shared_mlp =
      kFp8Build && Fp8Eligible(hidden, mlp_dim) && Fp8Eligible(mlp_dim, hidden);
  if (fp8_shared_mlp) {
    c(&fp8_shared_mlp_, rows * mlp_dim);
  }
  if constexpr (kFp8Build) {
    b(&fp8_row_, rows * mlp_dim);
    const std::int64_t block_dy_count =
        rows * static_cast<std::int64_t>(std::max(
                   mlp_dim, std::max(query_dim, std::max(kv_dim, hidden))));
    b(&block_dy_.row, block_dy_count);
    b(&block_dy_.transposed, block_dy_count);
    f(&block_dy_.scale, 1);
  }

  for (int i = 0; i < layers; ++i) {
    ops::BlockActivations& a = lacts_[i];
    c(&a.xr, rows * hidden);
    c(&a.h, rows * hidden);
    f(&a.rstd1, rows);
    c(&a.q_pre, rows * query_dim);
    c(&a.k_pre, rows * kv_dim);
    c(&a.q_final, rows * query_dim);
    c(&a.k_final, rows * kv_dim);
    c(&a.ve_values, rows * kv_dim);
    c(&a.ve_gate, rows * kv_heads);
    c(&a.v_final, rows * kv_dim);
    f(&a.attn_stats, stats);
    c(&a.attn_out, rows * hidden);
    c(&a.x_mid, rows * hidden);
    if (!fp8_shared_mlp) {
      c(&a.h2, rows * hidden);
      c(&a.act, rows * mlp_dim);
    }
    f(&a.rstd2, rows);
    c(&a.pre_act, rows * mlp_dim);
    c(&a.x_out, rows * hidden);
    if constexpr (kFp8Build) {
      Fp8Block& fp = a.fp8;
      b(&fp.h.transposed, rows * hidden);
      f(&fp.h.scale, 1);
      b(&fp.attn_out.transposed, rows * hidden);
      f(&fp.attn_out.scale, 1);
      b(&fp.h2.transposed, rows * hidden);
      f(&fp.h2.scale, 1);
      b(&fp.act.transposed, rows * mlp_dim);
      f(&fp.act.scale, 1);
      const std::int64_t q_count =
          static_cast<std::int64_t>(query_dim) * hidden;
      const std::int64_t kv_count = static_cast<std::int64_t>(kv_dim) * hidden;
      const std::int64_t proj_count =
          static_cast<std::int64_t>(hidden) * hidden;
      const std::int64_t mlp_w_count =
          static_cast<std::int64_t>(hidden) * mlp_dim;
      b(&fp.w_q.row, q_count);
      b(&fp.w_q.transposed, q_count);
      f(&fp.w_q.scale, 1);
      b(&fp.w_k.row, kv_count);
      b(&fp.w_k.transposed, kv_count);
      f(&fp.w_k.scale, 1);
      b(&fp.w_v.row, kv_count);
      b(&fp.w_v.transposed, kv_count);
      f(&fp.w_v.scale, 1);
      b(&fp.w_proj.row, proj_count);
      b(&fp.w_proj.transposed, proj_count);
      f(&fp.w_proj.scale, 1);
      b(&fp.w_fc.row, mlp_w_count);
      b(&fp.w_fc.transposed, mlp_w_count);
      f(&fp.w_fc.scale, 1);
      b(&fp.w_proj_mlp.row, mlp_w_count);
      b(&fp.w_proj_mlp.transposed, mlp_w_count);
      f(&fp.w_proj_mlp.scale, 1);
    }
  }

  c(&emb_raw_, rows * hidden);
  c(&emb_norm_, rows * hidden);
  c(&x0_, rows * hidden);
  c(&x_backout_, rows * hidden);
  c(&x_final_pre_, rows * hidden);
  c(&x_final_norm_, rows * hidden);
  c(&raw_logits_, rows * padded_vocab);
  if constexpr (kFp8Build) {
    // The classifier head, which is an eligible matmul at the production shape.
    b(&head_x_.transposed, rows * hidden);
    f(&head_x_.scale, 1);
    const std::int64_t head_w_count =
        static_cast<std::int64_t>(hidden) * padded_vocab;
    b(&head_w_.row, head_w_count);
    b(&head_w_.transposed, head_w_count);
    f(&head_w_.scale, 1);
    const std::int64_t head_dy_count =
        rows * static_cast<std::int64_t>(padded_vocab);
    b(&head_dy_.row, head_dy_count);
    b(&head_dy_.transposed, head_dy_count);
    f(&head_dy_.scale, 1);
  }
  c(&dlogits_, rows * padded_vocab);
  f(&losses_, rows);
  f(&row_scale_dev_, rows);
  // The classifier's per-row softmax statistics, the pair the fused forward
  // hands to its backward. One buffer of the training shape; the evaluation
  // path builds the same shape per chunk and passes no statistics.
  f(&classifier_stats_, 2 * rows);
  c(&dx_final_norm_, rows * hidden);
  c(&dx_final_pre_, rows * hidden);
  c(&dbackout_, rows * hidden);
  c(&g_a_, rows * hidden);
  c(&g_b_, rows * hidden);
  c(&demb_, rows * hidden);
  c(&x0_acc_, rows * hidden);
  c(&scratch_a_, rows * hidden);
  c(&scratch_b_, rows * hidden);
  f(&rstd_emb_, rows);
  f(&rstd_final_, rows);
  f(&smear_sig_, rows);

  ops::BlockScratch& sc = block_scratch_;
  c(&sc.dq, rows * query_dim);
  c(&sc.dk, rows * kv_dim);
  c(&sc.dv, rows * kv_dim);
  c(&sc.dh, rows * hidden);
  c(&sc.dxr, rows * hidden);
  c(&sc.dx_mid, rows * hidden);
  c(&sc.dh2, rows * hidden);
  c(&sc.dy_attn, rows * hidden);
  c(&sc.dact, rows * mlp_dim);
  c(&sc.dpre, rows * mlp_dim);
  c(&sc.dve, rows * kv_dim);

  std::size_t bytes = 0;
  for (const CSlot& slot : compute_slots) {
    bytes += static_cast<std::size_t>(slot.count) * sizeof(ComputeType);
  }
  for (const FSlot& slot : float_slots) {
    bytes += static_cast<std::size_t>(slot.count) * sizeof(float);
  }
  for (const BSlot& slot : byte_slots) {
    bytes += static_cast<std::size_t>(slot.count);
  }
  bytes += 4096;  // alignment slack

  workspace_.Reserve(bytes);
  workspace_.Reset();
  for (const CSlot& slot : compute_slots) {
    *slot.dest =
        workspace_.Alloc<ComputeType>(static_cast<std::size_t>(slot.count));
  }
  for (const FSlot& slot : float_slots) {
    *slot.dest = workspace_.Alloc<float>(static_cast<std::size_t>(slot.count));
  }
  for (const BSlot& slot : byte_slots) {
    *slot.dest =
        workspace_.Alloc<std::uint8_t>(static_cast<std::size_t>(slot.count));
  }

  // The two projection scratch slots are shared across layers; every layer's
  // block points at the same arena slots.
  for (int i = 0; i < layers; ++i) {
    lacts_[i].scratch_a = scratch_a_;
    lacts_[i].scratch_b = scratch_b_;
    lacts_[i].attn_k = nullptr;
    lacts_[i].attn_v = nullptr;
    if (fp8_shared_mlp) {
      lacts_[i].h2 = fp8_shared_mlp_;
      lacts_[i].act = fp8_shared_mlp_;
    }
    if constexpr (kFp8Build) {
      Fp8Block& fp = lacts_[i].fp8;
      fp.h.row = fp8_row_;
      fp.attn_out.row = fp8_row_;
      fp.h2.row = fp8_row_;
      fp.act.row = fp8_row_;
      fp.dy = &block_dy_;
      fp.ResetCache();
    }
  }
  if constexpr (kFp8Build) {
    head_x_.row = fp8_row_;
    head_fp8_.a = &head_x_;
    head_fp8_.b = &head_w_;
    head_fp8_.dy = &head_dy_;
    head_x_.ResetCache();
    head_w_.ResetCache();
    head_dy_.ResetCache();
    block_dy_.ResetCache();
  }

  BuildRope(seq);
}

void TrainModel::BuildEvalWorkspace(int batch, int seq) {
  const int hidden = config_.hidden_dim;
  const int heads = config_.num_heads;
  const int kv_heads = config_.num_kv_heads;
  const int head_dim = config_.head_dim();
  const int query_dim = heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int mlp_dim = config_.mlp_dim();
  const int padded_vocab = config_.padded_vocab_size;

  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;
  const std::int64_t stats = static_cast<std::int64_t>(batch) * heads * seq * 2;

  // Keep the classifier logits chunk small so the eval arena fits a large
  // batch. The cross-entropy term is per row, so the chunk boundary does not
  // change the result.
  const std::int64_t budget = eval_logits_budget_;
  const std::int64_t per_row =
      static_cast<std::int64_t>(padded_vocab) * sizeof(ComputeType);
  std::int64_t chunk = per_row > 0 ? budget / per_row : rows;
  if (chunk < 1) chunk = 1;
  if (chunk > rows) chunk = rows;
  eval_chunk_rows_ = chunk;

  struct CSlot {
    ComputeType** dest;
    std::int64_t count;
  };
  struct FSlot {
    float** dest;
    std::int64_t count;
  };
  std::vector<CSlot> compute_slots;
  std::vector<FSlot> float_slots;
  auto c = [&](ComputeType** dest, std::int64_t count) {
    compute_slots.push_back({dest, count});
  };
  auto f = [&](float** dest, std::int64_t count) {
    float_slots.push_back({dest, count});
  };

  c(&eval_emb_raw_, rows * hidden);
  c(&eval_emb_norm_, rows * hidden);
  c(&eval_x0_, rows * hidden);
  c(&eval_x_, rows * hidden);
  c(&eval_x_backout_, rows * hidden);
  c(&eval_x_final_pre_, rows * hidden);
  c(&eval_x_final_norm_, rows * hidden);
  c(&eval_logits_, chunk * padded_vocab);
  f(&eval_losses_, rows);
  f(&eval_rstd_emb_, rows);
  f(&eval_rstd_final_, rows);
  f(&eval_smear_sig_, rows);

  // One block set, reused by every layer. Forward-only callers leave the
  // pre-QkPrep saves null and read no KV cache.
  ops::BlockActivations& a = eval_block_;
  c(&a.xr, rows * hidden);
  c(&a.h, rows * hidden);
  f(&a.rstd1, rows);
  c(&a.q_final, rows * query_dim);
  c(&a.k_final, rows * kv_dim);
  c(&a.ve_values, rows * kv_dim);
  c(&a.ve_gate, rows * kv_heads);
  c(&a.v_final, rows * kv_dim);
  f(&a.attn_stats, stats);
  c(&a.attn_out, rows * hidden);
  c(&a.x_mid, rows * hidden);
  c(&a.h2, rows * hidden);
  f(&a.rstd2, rows);
  c(&a.pre_act, rows * mlp_dim);
  c(&a.act, rows * mlp_dim);
  c(&a.scratch_a, rows * hidden);
  c(&a.scratch_b, rows * hidden);
  a.q_pre = nullptr;
  a.k_pre = nullptr;

  std::size_t bytes = 0;
  for (const CSlot& slot : compute_slots) {
    bytes += static_cast<std::size_t>(slot.count) * sizeof(ComputeType);
  }
  for (const FSlot& slot : float_slots) {
    bytes += static_cast<std::size_t>(slot.count) * sizeof(float);
  }
  bytes += 4096;  // alignment slack

  eval_workspace_.Reserve(bytes);
  eval_workspace_.Reset();
  for (const CSlot& slot : compute_slots) {
    *slot.dest = eval_workspace_.Alloc<ComputeType>(
        static_cast<std::size_t>(slot.count));
  }
  for (const FSlot& slot : float_slots) {
    *slot.dest =
        eval_workspace_.Alloc<float>(static_cast<std::size_t>(slot.count));
  }

  // The block writes its output back into the single residual-stream buffer.
  // `BlockForward` consumes its input into `xr` before it writes `x_out`, so
  // the input and the output can share the buffer.
  a.attn_k = nullptr;
  a.attn_v = nullptr;
  a.cache_k = nullptr;
  a.cache_v = nullptr;
  a.cache_offset = 0;
  a.x_out = eval_x_;

  BuildRope(seq);
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

float TrainModel::ForwardLoss(const int* tokens, const int* targets, int batch,
                              int seq) {
  if (batch <= 0 || seq <= 0) return 0.0f;
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;
  const std::int64_t valid = PrepareLoss(tokens, targets, batch, seq);
  const float* losses = ActiveLosses();
  losses_host_.resize(static_cast<std::size_t>(rows));
  kernels::Memcpy(losses_host_.data(), losses,
                  static_cast<std::size_t>(rows) * sizeof(float),
                  CopyDir::kDeviceToHost);
  double total = 0.0;
  for (std::int64_t m = 0; m < rows; ++m) {
    total += static_cast<double>(losses_host_[static_cast<std::size_t>(m)]);
  }
  if (valid == 0) return 0.0f;
  return static_cast<float>(total / static_cast<double>(valid));
}

void TrainModel::ForwardLossAccumulate(const int* tokens, const int* targets,
                                       int batch, int seq, bool accumulate) {
  if (batch <= 0 || seq <= 0) return;
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;
  const std::int64_t valid = PrepareLoss(tokens, targets, batch, seq);
  // A micro-batch with no valid target contributes nothing, because the
  // classifier writes a zero for an ignored row. A divisor of one keeps the
  // accumulator's arithmetic valid and still clears a previous total.
  const std::int64_t divisor = valid > 0 ? valid : 1;
  ops::LossSumForward(ActiveLosses(), rows, divisor, accumulate, loss_sum_dev_);
}

float TrainModel::ConsumeLossSum() {
  float value = 0.0f;
  kernels::Memcpy(&value, loss_sum_dev_, sizeof(value), CopyDir::kDeviceToHost);
  return value;
}

std::int64_t TrainModel::PrepareLoss(const int* tokens, const int* targets,
                                     int batch, int seq) {
  const bool save_for_backward = grad_enabled_;
  if (save_for_backward) {
    if (batch != batch_ || seq != seq_ || workspace_.bytes_reserved() == 0) {
      batch_ = batch;
      seq_ = seq;
      BuildTrainWorkspace(batch, seq);
    }
    tokens_.assign(tokens, tokens + static_cast<std::size_t>(batch) * seq);
    targets_.assign(targets, targets + static_cast<std::size_t>(batch) * seq);
    rows_ = static_cast<std::int64_t>(batch) * seq;
    have_grad_activations_ = true;
  } else if (batch != eval_batch_ || seq != eval_seq_ ||
             eval_workspace_.bytes_reserved() == 0) {
    eval_batch_ = batch;
    eval_seq_ = seq;
    BuildEvalWorkspace(batch, seq);
  }

  RunForward(tokens, targets, batch, seq, save_for_backward);

  // The reference reduces with `F.cross_entropy(..., ignore_index=-1)` and the
  // default mean, which divides by the non-ignored targets. Pretraining has no
  // ignored target, so the divisor is `rows` there and the numbers are
  // unchanged. The count is a host scan of the ids the caller handed; it never
  // reaches the device.
  return CountValidTargets(targets, static_cast<std::int64_t>(batch) * seq);
}

void TrainModel::RunForward(const int* tokens, const int* targets, int batch,
                            int seq, bool save_for_backward) {
  const int layers = config_.num_layers;
  const int hidden = config_.hidden_dim;
  const int padded_vocab = config_.padded_vocab_size;
  const int vocab = config_.vocab_size;
  const std::int64_t rows = static_cast<std::int64_t>(batch) * seq;

  // Refresh the negated backout coefficient before either backout leg reads it.
  // One fp32 element replaces the blocking host read the forward and the
  // backward each made, and the coefficient cannot change inside a micro-batch.
  // It goes through the fp32 entry because a device scalar the kernels read is
  // fp32, and the pointwise family writes `ComputeType`.
  kernels::SumFp32(backout_lambda_f32_, 1, neg_backout_dev_, -1.0,
                   /*accumulate=*/false);

  // Select the arena set. The training set saves every layer for Backward; the
  // evaluation set reuses one block.
  ComputeType* emb_raw = save_for_backward ? emb_raw_ : eval_emb_raw_;
  ComputeType* emb_norm = save_for_backward ? emb_norm_ : eval_emb_norm_;
  ComputeType* x0 = save_for_backward ? x0_ : eval_x0_;
  ComputeType* x_backout = save_for_backward ? x_backout_ : eval_x_backout_;
  ComputeType* x_final_pre =
      save_for_backward ? x_final_pre_ : eval_x_final_pre_;
  ComputeType* x_final_norm =
      save_for_backward ? x_final_norm_ : eval_x_final_norm_;
  float* rstd_emb = save_for_backward ? rstd_emb_ : eval_rstd_emb_;
  float* rstd_final = save_for_backward ? rstd_final_ : eval_rstd_final_;
  float* smear_sig = save_for_backward ? smear_sig_ : eval_smear_sig_;

  // Embedding -> norm -> smear.
  kernels::EmbeddingForward(static_cast<int>(rows), hidden, tokens, wte_,
                            emb_raw);
  ops::RmsNormForward(rows, hidden, kRmsEps, emb_raw, emb_norm, rstd_emb);
  ops::SmearForward(batch, seq, hidden, emb_norm, smear_gate_,
                    ops::DevScalar(smear_lambda_f32_), x0, smear_sig);

  ops::BlockShape shape;
  shape.batch = batch;
  shape.seq = seq;
  shape.hidden = hidden;
  shape.num_heads = config_.num_heads;
  shape.num_kv_heads = config_.num_kv_heads;
  shape.head_dim = config_.head_dim();
  shape.rms_eps = kRmsEps;
  shape.qk_scale = kQkScale;
  shape.window_right = config_.window_right();
  shape.kv_len = 0;
  shape.attn_scale = 0.0f;
  shape.causal = true;

  const ComputeType* x = x0;
  // One read per step for the per-layer scalars, not two per layer.
  for (int i = 0; i < layers; ++i) {
    shape.window_left = BlockWindowLeft(i);
    ops::BlockActivations& acts =
        save_for_backward ? lacts_[static_cast<std::size_t>(i)] : eval_block_;
    ops::BlockForward(shape, lweights_[static_cast<std::size_t>(i)], acts,
                      tokens, cos_table(), sin_table(), x, x0,
                      ops::DevScalar(resid_f32_ + i),
                      ops::DevScalar(x0_lambda_f32_ + i));
    // Capture the mid-layer backout activation in both modes: the eval path
    // reads the buffer too, so gating the copy on `save_for_backward` made the
    // forward read uninitialized memory and moved the bits-per-byte result.
    if (i == backout_layer_) {
      kernels::Memcpy(
          x_backout, acts.x_out,
          static_cast<std::size_t>(rows * hidden) * sizeof(ComputeType),
          CopyDir::kDeviceToDevice);
    }
    x = acts.x_out;
  }

  // Mid-layer backout, final norm, classifier, softcap, cross-entropy.
  ops::BackoutForward(x, x_backout, ops::DevScalar(neg_backout_dev_),
                      x_final_pre, rows * hidden);
  ops::RmsNormForward(rows, hidden, kRmsEps, x_final_pre, x_final_norm,
                      rstd_final);

  // The classifier composition, not the fused family: the loss is built from
  // `Pointwise`, `RowReduce` and the per-row `Embedding` gather
  // (docs/contract.md, where a kind's implementation lives: the composition
  // tier is the definition).
  ops::ClassifierShape classifier;
  classifier.vocab_size = vocab;
  classifier.padded_vocab_size = padded_vocab;
  classifier.softcap = kLogitSoftcap;
  classifier.ignore_index = -1;
  // The composition below is the definition and ignores the two fields; the
  // fused family hands the statistics from the forward to the backward and
  // folds the loss normalization into its write. Only the training forward
  // fills the buffer, so evaluation states neither.
  classifier.stats = save_for_backward ? classifier_stats_ : nullptr;
  if (save_for_backward) {
    classifier.rows = static_cast<int>(rows);
    if constexpr (kFp8Build) head_x_.ResetCache();
    ops::LinearForward(x_final_norm, lm_head_, raw_logits_, rows, hidden,
                       padded_vocab, false, &head_fp8_);
    ops::ClassifierForward(classifier, raw_logits_, targets, losses_);
  } else {
    // Tile the classifier over row chunks so the logits buffer stays small.
    for (std::int64_t off = 0; off < rows; off += eval_chunk_rows_) {
      std::int64_t chunk = rows - off;
      if (chunk > eval_chunk_rows_) chunk = eval_chunk_rows_;
      classifier.rows = static_cast<int>(chunk);
      ops::LinearForward(x_final_norm + off * hidden, lm_head_, eval_logits_,
                         chunk, hidden, padded_vocab);
      ops::ClassifierForward(classifier, eval_logits_, targets + off,
                             eval_losses_ + off);
    }
  }
}

void TrainModel::RequireGradActivations(const char* caller) const {
  if (!grad_enabled_) {
    std::fprintf(stderr,
                 "nanochat: %s called with grad mode disabled; the forward "
                 "did not save activations. Enable grad mode before the "
                 "forward.\n",
                 caller);
    std::abort();
  }
  if (!have_grad_activations_) {
    std::fprintf(stderr, "nanochat: %s called before a training forward.\n",
                 caller);
    std::abort();
  }
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------

void TrainModel::ZeroGrad() {
  for (Param& p : params_) {
    kernels::Memset(p.grad, 0,
                    static_cast<std::size_t>(p.count) * sizeof(GradientType));
  }
  grads_zero_ = true;
}

void TrainModel::Backward() {
  RequireGradActivations("Backward()");
  ZeroGrad();
  BackwardAccumulate(1.0f);
}

void TrainModel::BackwardAccumulate(float scale) {
  RequireGradActivations("BackwardAccumulate()");
  const std::int64_t rows = rows_;
  if (rows == 0) return;
  const std::int64_t valid = CountValidTargets(targets_.data(), rows);
  if (valid == 0) return;
  BackwardInternal(nullptr, scale, static_cast<float>(valid));
}

void TrainModel::BackwardWeighted(const float* row_weights, float scale) {
  RequireGradActivations("BackwardWeighted()");
  if (row_weights == nullptr) {
    std::fprintf(stderr,
                 "nanochat: BackwardWeighted() called with a null row-weight "
                 "buffer.\n");
    std::abort();
  }
  const std::int64_t rows = rows_;
  if (rows == 0) return;
  const std::int64_t valid = CountValidTargets(targets_.data(), rows);
  if (valid == 0) return;
  BackwardInternal(row_weights, scale, static_cast<float>(valid));
}

void TrainModel::BackwardInternal(const float* row_weights, float scale,
                                  float divisor) {
  const int layers = config_.num_layers;
  const int hidden = config_.hidden_dim;
  const int padded_vocab = config_.padded_vocab_size;
  const int vocab = config_.vocab_size;
  const std::int64_t rows = rows_;
  if (rows == 0) return;

  // `x0_acc_` is per-backward workspace, not a parameter gradient, so it is
  // reset here. The parameter gradients are *not* reset: repeated calls sum,
  // which is what gradient accumulation needs.
  FillZero(x0_acc_, rows * hidden);

  // Classifier backward yields the per-row (sum-reduction) gradient; the loss
  // is a mean over valid targets, so divide by the valid count. A non-null
  // `row_weights` folds `row_weights[r] * scale / divisor` into the
  // classifier's per-row scale; a null pointer keeps the uniform path with one
  // scaling pass.
  ops::ClassifierShape classifier;
  classifier.rows = static_cast<int>(rows);
  classifier.vocab_size = vocab;
  classifier.padded_vocab_size = padded_vocab;
  classifier.softcap = kLogitSoftcap;
  classifier.ignore_index = -1;

  const float* host_row_scale = nullptr;
  std::vector<float> effective;
  if (row_weights != nullptr) {
    effective.resize(static_cast<std::size_t>(rows));
    for (std::int64_t m = 0; m < rows; ++m) {
      effective[static_cast<std::size_t>(m)] = row_weights[m] * scale / divisor;
    }
    host_row_scale = effective.data();
    // One upload per call. The fused classifier reads the weight in device code
    // (`ops::ClassifierShape::row_scale_dev`), and the composition reads the
    // host array, so both forms are supplied.
    kernels::Memcpy(row_scale_dev_, host_row_scale,
                    static_cast<std::size_t>(rows) * sizeof(float),
                    CopyDir::kHostToDevice);
  }
  classifier.row_scale = host_row_scale;
  classifier.row_scale_dev = row_weights != nullptr ? row_scale_dev_ : nullptr;
  // The mean over valid targets is a constant of the write, so the fused family
  // multiplies it in and no pass over the gradient follows.
  classifier.stats = classifier_stats_;
  classifier.dlogit_scale = row_weights != nullptr ? 1.0f : scale / divisor;

  const bool folded = ops::ClassifierBackward(classifier, raw_logits_,
                                              targets_.data(), dlogits_);
  // The weighted path already carries `scale / divisor` per row, so it takes
  // its scale inside the classifier and never took this pass. The unweighted
  // path takes the pass here unless the fused family folded it into the write.
  if (!folded && row_weights == nullptr) {
    Pw(PointwiseOp::kScale, static_cast<int>(rows * padded_vocab), dlogits_,
       nullptr, dlogits_, scale / divisor);
  }

  if constexpr (kFp8Build) head_dy_.ResetCache();
  const bool accumulate = !grads_zero_;
  ops::LinearWgrad(x_final_norm_, dlogits_, lm_head_grad_, rows, hidden,
                   padded_vocab, &head_fp8_, accumulate);
  ops::LinearDgrad(dlogits_, lm_head_, dx_final_norm_, rows, hidden,
                   padded_vocab, false, &head_fp8_);
  ops::RmsNormBackward(rows, hidden, kRmsEps, x_final_pre_, dx_final_norm_,
                       rstd_final_, dx_final_pre_);

  // Backout: x_final_pre = x_{L-1} - backout * x_backout.
  ops::BackoutBackward(dx_final_pre_, x_backout_,
                       ops::DevScalar(neg_backout_dev_), dbackout_,
                       backout_lambda_grad_, rows * hidden);

  // Reverse the blocks. g_a_/g_b_ ping-pong: dcur is the gradient w.r.t. the
  // output of the block about to be differentiated, dnext becomes its input
  // gradient.
  ops::BlockShape shape;
  shape.batch = batch_;
  shape.seq = seq_;
  shape.hidden = hidden;
  shape.num_heads = config_.num_heads;
  shape.num_kv_heads = config_.num_kv_heads;
  shape.head_dim = config_.head_dim();
  shape.rms_eps = kRmsEps;
  shape.qk_scale = kQkScale;
  shape.window_right = config_.window_right();
  shape.kv_len = 0;
  shape.attn_scale = 0.0f;
  shape.causal = true;

  ComputeType* dcur = g_a_;
  ComputeType* dnext = g_b_;
  kernels::Memcpy(dcur, dx_final_pre_,
                  static_cast<std::size_t>(rows * hidden) * sizeof(ComputeType),
                  CopyDir::kDeviceToDevice);
  // One read per step for the per-layer scalars, not two per layer.
  for (int i = layers - 1; i >= 0; --i) {
    if (i == backout_layer_) {
      Pw(PointwiseOp::kScaleAdd, static_cast<int>(rows * hidden), dcur,
         dbackout_, dcur, 1.0f, 1.0f);
    }
    shape.window_left = BlockWindowLeft(i);
    const ComputeType* x_in = (i == 0) ? x0_ : lacts_[i - 1].x_out;
    ops::BlockBackward(shape, lweights_[i], lacts_[i], lgrads_[i],
                       block_scratch_, tokens_.data(), cos_table(), sin_table(),
                       ops::DevScalar(resid_f32_ + i),
                       ops::DevScalar(x0_lambda_f32_ + i), x_in, x0_, dcur,
                       dnext, x0_acc_, resid_grad_ + i, x0_lambda_grad_ + i,
                       accumulate);
    std::swap(dcur, dnext);
  }

  // `dcur` is the gradient w.r.t. the post-smear embedding x0. The per-layer
  // x0_lambdas terms were accumulated separately in x0_acc_.
  Pw(PointwiseOp::kScaleAdd, static_cast<int>(rows * hidden), dcur, x0_acc_,
     dcur, 1.0f, 1.0f);
  ops::SmearNormBackward(batch_, seq_, hidden, kRmsEps, emb_raw_, emb_norm_,
                         smear_gate_, smear_sig_, rstd_emb_,
                         ops::DevScalar(smear_lambda_f32_), dcur,
                         smear_gate_grad_, smear_lambda_grad_, demb_);
  kernels::EmbeddingBackward(static_cast<int>(rows), hidden, tokens_.data(),
                             demb_, wte_grad_);
  grads_zero_ = false;
}

// ---------------------------------------------------------------------------
// Train step, parameter views, checkpointing
// ---------------------------------------------------------------------------

float TrainModel::TrainStep(const int* tokens, const int* targets, int batch,
                            int seq, Optimizer* optimizer) {
  if (!grad_enabled_) {
    std::fprintf(stderr,
                 "nanochat: TrainStep() called with grad mode disabled.\n");
    std::abort();
  }
  const float loss = ForwardLoss(tokens, targets, batch, seq);
  Backward();
  if (optimizer != nullptr) {
    optimizer->Step(++optimizer_step_);
    InvalidateFp8WeightCache();
  }
  return loss;
}

std::vector<ParamView> TrainModel::params() const {
  std::vector<ParamView> views;
  views.reserve(params_.size());
  for (const Param& p : params_) {
    ParamView view;
    view.name = p.name.c_str();
    view.value = p.value;
    view.grad = p.grad;
    view.master = p.master;
    view.count = p.count;
    view.rows = p.rows;
    view.cols = p.cols;
    views.push_back(view);
  }
  return views;
}

const float* TrainModel::ScalarSource(const Param& p) {
  return ScalarFloatView(p.value, p.master, p.name.c_str());
}

void TrainModel::SyncMaster() {
  if constexpr (!std::is_same_v<ComputeType, float>) {
    for (const Param& p : params_) {
      ConvertDeviceBuffer(p.value, p.master, p.count, [](ComputeType value) {
        return ComputeToFloat(value);
      });
    }
  }
  InvalidateFp8WeightCache();
}

void TrainModel::SyncCompute() {
  if constexpr (!std::is_same_v<ComputeType, float>) {
    for (const Param& p : params_) {
      ConvertDeviceBuffer(p.master, p.value, p.count,
                          [](float value) { return ComputeFromFloat(value); });
    }
  }
  InvalidateFp8WeightCache();
}

void TrainModel::InvalidateFp8WeightCache() {
  if constexpr (kFp8Build) {
    for (ops::BlockActivations& a : lacts_) {
      a.fp8.ResetWeights();
    }
    head_w_.ResetCache();
  }
}

// ---------------------------------------------------------------------------
// Scalar accessors (device-aware)
// ---------------------------------------------------------------------------

float TrainModel::resid(int layer) const { return ReadHost(resid_ + layer); }

float TrainModel::x0_lambda(int layer) const {
  return ReadHost(x0_lambda_ + layer);
}

float TrainModel::smear_lambda() const { return ReadHost(smear_lambda_); }

float TrainModel::backout_lambda() const { return ReadHost(backout_lambda_); }

}  // namespace nanochat
