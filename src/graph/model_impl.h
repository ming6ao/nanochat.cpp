#ifndef NANOCHAT_SRC_MODEL_IMPL_H_
#define NANOCHAT_SRC_MODEL_IMPL_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "nanochat/model.h"
#include "nanochat/model_spec.h"
#include "nanochat/plan.h"
#include "src/graph/ops.h"
#include "src/runtime/workspace.h"

// Concrete training model: the fixed train graph (forward, backward, optimizer
// step). The topology is a plain hand-written sequence of `ops` calls; there is
// no autograd engine and no graph IR.
//
// This header is private to `src/`: the rest of the tree talks to `Model`. It
// is public here only so the oracle/gradient tests under `src/` can read the
// saved logits, inspect the parameter views, and so
// `src/graph/inference_view.cc` can fill the read-only view the inference
// graphs read (`src/graph/inference_view.h`, docs/model.md#fixed-graphs).

namespace nanochat {

class TrainModel final : public Model {
 public:
  // `spec` is the description the graph is built from: the ordered block list
  // drives the topology (a block kind is a named meaning, not a branch on a
  // model name), and `config` is the derived struct it produced. `plan` is the
  // device-and-graph plan `Model::Create` built once; it may be plan-less (no
  // choices) for the historical `Create(config)` entry point, which reads no
  // spec. *This* Plan is unrelated to `python/nanochat_cpp/plan.py`.
  TrainModel(const ModelSpec& spec, const Config& config, const Plan& plan);
  ~TrainModel() override;

  void InitWeights(std::uint64_t seed) override;
  float ForwardLoss(const int* tokens, const int* targets, int batch,
                    int seq) override;
  void ForwardLossAccumulate(const int* tokens, const int* targets, int batch,
                             int seq, bool accumulate) override;
  float ConsumeLossSum() override;
  void Backward() override;
  void ZeroGrad() override;
  void BackwardAccumulate(float scale) override;
  void BackwardWeighted(const float* row_weights, float scale) override;
  float TrainStep(const int* tokens, const int* targets, int batch, int seq,
                  Optimizer* optimizer) override;
  void SetGradEnabled(bool enabled) override { grad_enabled_ = enabled; }
  bool grad_enabled() const override { return grad_enabled_; }
  std::vector<ParamView> params() const override;
  void SyncMaster() override;
  void SyncCompute() override;
  void NotifyWeightsUpdated() override { InvalidateFp8WeightCache(); }

  // --- test/debug accessors (not part of the public Model API) ---
  const ComputeType* raw_logits() const { return raw_logits_; }
  // The description this model was built from, and the plan it stored. A
  // plan-less model (the historical `Create(config)`) reports no choices.
  const ModelSpec& spec() const { return spec_; }
  const Plan& plan() const { return plan_; }
  // Per-row cross-entropy (nats) saved by the most recent ForwardLoss; length
  // `last_batch() * last_seq()`. `EvalBpb` sums these before dividing by bytes.
  // The grad-mode forward writes the eval-mode buffer instead.
  const float* losses() const { return ActiveLosses(); }
  int last_batch() const { return batch_; }
  int last_seq() const { return seq_; }
  // Bytes reserved by the arena the active grad mode uses. The test compares
  // the training and evaluation arenas through this accessor.
  std::size_t workspace_bytes() const {
    return grad_enabled_ ? workspace_.bytes_reserved()
                         : eval_workspace_.bytes_reserved();
  }
  // Test accessor: the number of saved fp8 block operands with a cache. The
  // weight cache invalidation test reads it after a weight update.
  int fp8_saved_operand_count() const {
    int count = 0;
    for (const ops::BlockActivations& a : lacts_) {
      if (a.fp8.h.ready()) ++count;
    }
    return count;
  }
  // Test accessor: shrink the eval classifier chunk to exercise the tiling
  // path. The production budget is 512 MiB.
  void SetEvalLogitsBudgetForTest(std::int64_t bytes) {
    eval_logits_budget_ = bytes;
  }

  // --- inference accessors (src/graph/inference_view.cc)
  // --------------------------- The prefill/decode topology lives in
  // generate.cc; these expose only the frozen weights, scalars, and rotary
  // tables it needs. No topology leaks in.
  const ComputeType* wte() const { return wte_; }
  const ComputeType* lm_head() const { return lm_head_; }
  const ComputeType* smear_gate() const { return smear_gate_; }
  // The per-layer weight blocks, one per layer in block order. The array form
  // is what `src/graph/inference_view.h` carries (raw pointer plus count).
  const ops::BlockWeights* layer_weights() const { return lweights_.data(); }
  const ops::BlockWeights& layer_weights(int layer) const {
    return lweights_[static_cast<std::size_t>(layer)];
  }
  // Device views of the mix scalars. The kernels read these directly.
  const float* resid_dev() const { return resid_f32_; }
  const float* x0_lambda_dev() const { return x0_lambda_f32_; }
  const float* smear_lambda_dev() const { return smear_lambda_f32_; }
  const float* backout_lambda_dev() const { return backout_lambda_f32_; }
  const float* cos_table() const { return cos_table_dev_; }
  const float* sin_table() const { return sin_table_dev_; }
  // Inference may run past the last training sequence length, so grow the
  // rotary table on demand before reading it.
  void EnsureRopeCapacity(int seq);

 private:
  struct Param {
    std::string name;
    ComputeType* value = nullptr;
    GradientType* grad = nullptr;
    float* master = nullptr;
    std::int64_t count = 0;
    int rows = 0;
    int cols = 0;
    // True when the three pointers are one slice of a shape slab. The slab
    // owns the memory, so the destructor frees it once and not once per
    // member.
    bool slab_owned = false;
  };

  // One device allocation per shape, and one slice per parameter of that
  // shape. The members of a shape are contiguous in `value`, `grad`, and
  // `master`, in parameter order, so an optimizer that groups matrices by shape
  // reads a group where it lies and copies nothing (the optimizer's
  // `packed` path). A shape whose slice is not a whole number of 16-byte units
  // keeps its own allocations instead, because a vectorized kernel may read the
  // compute copy and the gradient copy in 16-byte loads.
  struct ShapeSlab {
    std::int64_t slice = 0;     // elements in one parameter of the shape
    std::int64_t capacity = 0;  // parameters the plan reserved
    std::int64_t used = 0;      // parameters handed out so far
    ComputeType* value = nullptr;
    GradientType* grad = nullptr;
    float* master = nullptr;  // null when it aliases `value`
  };

  // The description of every parameter, run twice: once to count the shape
  // slabs, and once to hand out the slices. `allocating_` selects the pass.
  void BuildParams(bool allocating);
  void AllocateSlabs();

  Param& AddParam(const std::string& name, std::int64_t count, int rows,
                  int cols);
  // The fp32 view of one scalar parameter, for a kernel that reads it on the
  // device.
  static const float* ScalarSource(const Param& p);
  // True when `layer` carries the ResFormer value embedding: the block list
  // says whether the block consumes one (the value-gated residual), and the
  // derived `Config` says which layers carry the table. Two questions, one
  // answer each, so a block that declares the plain residual has no value
  // embedding regardless of the table.
  bool BlockHasValueEmbedding(int layer) const;
  // The left extent of `layer`'s attention window, from the block's declared
  // mask kind: a sliding-window block gets the derived short window and a
  // full-context block gets -1 (no left extent). `Config::window_left` is the
  // derived accessor; the graph reads the block list, so a block kind is a
  // named meaning rather than an index into a pattern string.
  int BlockWindowLeft(int layer) const;
  void BuildTrainWorkspace(int batch, int seq);
  void BuildEvalWorkspace(int batch, int seq);
  void InvalidateFp8WeightCache();
  // The shared forward topology for both grad modes. When `save_for_backward`
  // is true, it writes every layer's activations to `lacts_[i]` and the full
  // classifier logits to `raw_logits_`. When false, it reuses one block set and
  // tiles the classifier.
  void RunForward(const int* tokens, const int* targets, int batch, int seq,
                  bool save_for_backward);
  // Aborts when the most recent forward did not save activations for Backward.
  void RequireGradActivations(const char* caller) const;
  // Shared body of `BackwardAccumulate` and `BackwardWeighted`. `row_weights`
  // may be null for a uniform scale. Every row is divided by `divisor` (the
  // valid-target count). A non-null `row_weights` multiplies row `r` by
  // `row_weights[r] * scale / divisor` after the softcap chain rule.
  void BackwardInternal(const float* row_weights, float scale, float divisor);
  const float* ActiveLosses() const {
    return grad_enabled_ ? losses_ : eval_losses_;
  }
  // Runs one micro-batch forward under the caller's grad mode and returns the
  // number of valid target rows. Shared by `ForwardLoss` and
  // `ForwardLossAccumulate`, which differ only in how the per-row losses leave
  // the device.
  std::int64_t PrepareLoss(const int* tokens, const int* targets, int batch,
                           int seq);
  void BuildRope(int seq);

  // The description and the plan, both fixed at construction.
  ModelSpec spec_;
  Plan plan_;

  // Parameters, in the optimizer's grouping order.
  std::vector<Param> params_;
  // The shape slabs, and the count each shape takes from the counting pass.
  std::map<std::pair<int, int>, ShapeSlab> slabs_;
  std::map<std::pair<int, int>, std::int64_t> shape_counts_;
  bool allocating_ = false;
  // True between ZeroGrad and the first backward pass. The fp8 weight-gradient
  // gemms and the dense ones use beta = 0 for that first pass, so they write
  // the zeroed gradient instead of reading it.
  bool grads_zero_ = true;
  // A non-null view for the counting pass, whose pointer assignments are
  // thrown away. `Param` is default-constructed here and never written.
  Param counting_view_;
  std::array<std::uint64_t, 4> counting_storage_{};
  std::vector<ops::BlockWeights> lweights_;
  std::vector<ops::BlockGrads> lgrads_;
  std::vector<ops::BlockActivations> lacts_;

  ComputeType* wte_ = nullptr;
  GradientType* wte_grad_ = nullptr;
  ComputeType* lm_head_ = nullptr;
  GradientType* lm_head_grad_ = nullptr;
  ComputeType* resid_ = nullptr;
  GradientType* resid_grad_ = nullptr;
  ComputeType* x0_lambda_ = nullptr;
  GradientType* x0_lambda_grad_ = nullptr;
  // The fp32 view of the two per-layer scalars, for the kernels that read them
  // on the device.
  const float* resid_f32_ = nullptr;
  const float* x0_lambda_f32_ = nullptr;
  ComputeType* smear_gate_ = nullptr;
  GradientType* smear_gate_grad_ = nullptr;
  ComputeType* smear_lambda_ = nullptr;
  GradientType* smear_lambda_grad_ = nullptr;
  // The fp32 view of the smear coefficient, for the kernel that reads it on the
  // device.
  const float* smear_lambda_f32_ = nullptr;
  ComputeType* backout_lambda_ = nullptr;
  GradientType* backout_lambda_grad_ = nullptr;
  // The fp32 view of the backout coefficient, which `neg_backout_dev_` is
  // derived from.
  const float* backout_lambda_f32_ = nullptr;
  // `-backout_lambda`, in device memory: the pointwise family has no negation
  // code and both backout legs multiply by the negated value. `RunForward`
  // refreshes it before either leg reads it.
  float* neg_backout_dev_ = nullptr;

  // Global activations and gradient scratch, all carved from `workspace_`.
  ComputeType* emb_raw_ = nullptr;
  ComputeType* emb_norm_ = nullptr;
  ComputeType* x0_ = nullptr;
  ComputeType* x_backout_ = nullptr;
  ComputeType* x_final_pre_ = nullptr;
  ComputeType* x_final_norm_ = nullptr;
  float* rstd_emb_ = nullptr;
  float* rstd_final_ = nullptr;
  float* smear_sig_ = nullptr;
  ComputeType* raw_logits_ = nullptr;
  ComputeType* dlogits_ = nullptr;
  float* losses_ = nullptr;
  // The classifier's per-row (row_max, sum_exp) pairs, `2 * rows` floats. The
  // fused forward writes them and the fused backward reads them, so the
  // backward reads the logits once instead of three times.
  float* classifier_stats_ = nullptr;
  // The running total of the per-micro-batch means, in device memory.
  float* loss_sum_dev_ = nullptr;
  ComputeType* dx_final_norm_ = nullptr;
  ComputeType* dx_final_pre_ = nullptr;
  ComputeType* dbackout_ = nullptr;
  ComputeType* g_a_ = nullptr;
  ComputeType* g_b_ = nullptr;
  ComputeType* demb_ = nullptr;
  ComputeType* x0_acc_ = nullptr;
  ComputeType* scratch_a_ = nullptr;
  ComputeType* scratch_b_ = nullptr;

  // The fp8 operands and shared scratch of the classifier head. The head
  // activation operand is reset for each forward; the weight operand persists
  // until the optimizer updates the parameters.
  Fp8Operand head_x_;
  Fp8Operand head_w_;
  Fp8Operand head_dy_;
  Fp8Scratch head_fp8_;

  // The shared fp8 row buffer and the shared backward output-gradient operand.
  // The row buffer holds the current linear's row-major layout because one
  // forward uses one activation at a time; each saved transposed layout stays
  // in the layer's own operand.
  std::uint8_t* fp8_row_ = nullptr;
  Fp8Operand block_dy_;

  // The shared bf16 MLP forward scratch, used when both MLP matrices are fp8
  // eligible. The saved fp8 transposed operands carry the backward values.
  ComputeType* fp8_shared_mlp_ = nullptr;

  ops::BlockScratch block_scratch_;

  // Grad-mode state and the evaluation workspace. The evaluation arena is
  // separate from `workspace_` so an online validation call does not reallocate
  // the training arena. The eval block set is reused by every layer because the
  // eval path saves nothing for a backward pass.
  bool grad_enabled_ = true;
  bool have_grad_activations_ = false;
  Workspace eval_workspace_;
  ComputeType* eval_emb_raw_ = nullptr;
  ComputeType* eval_emb_norm_ = nullptr;
  ComputeType* eval_x0_ = nullptr;
  ComputeType* eval_x_ = nullptr;
  ComputeType* eval_x_backout_ = nullptr;
  ComputeType* eval_x_final_pre_ = nullptr;
  ComputeType* eval_x_final_norm_ = nullptr;
  ComputeType* eval_logits_ = nullptr;
  float* eval_losses_ = nullptr;
  float* eval_rstd_emb_ = nullptr;
  float* eval_rstd_final_ = nullptr;
  float* eval_smear_sig_ = nullptr;
  ops::BlockActivations eval_block_;
  int eval_batch_ = 0;
  int eval_seq_ = 0;
  std::int64_t eval_chunk_rows_ = 0;
  std::int64_t eval_logits_budget_ = static_cast<std::int64_t>(512) << 20;

  // Host staging buffers for the rotary tables; the device copies are what the
  // kernels read (`cos_table()`/`sin_table()`). The host vectors exist only so
  // `BuildRope` can compute the tables cheaply and upload them once.
  std::vector<float> cos_table_;
  std::vector<float> sin_table_;
  float* cos_table_dev_ = nullptr;
  float* sin_table_dev_ = nullptr;
  std::size_t rope_capacity_ = 0;

  // Host staging for the per-token losses so `ForwardLoss` can sum them
  // without dereferencing device memory.
  std::vector<float> losses_host_;

  // The device copy of the per-row weights a weighted backward carries. The
  // fused classifier reads one entry per row in device code, so the array is
  // uploaded once per call to `BackwardWeighted` rather than once per row
  // (`ops::ClassifierShape::row_scale_dev`).
  float* row_scale_dev_ = nullptr;

  // Host copy of the current batch, so Backward() (which takes no arguments)
  // sees exactly the ids ForwardLoss() ran with.
  std::vector<int> tokens_;
  std::vector<int> targets_;

  Workspace workspace_;
  int batch_ = 0;
  int seq_ = 0;
  std::int64_t rows_ = 0;
  int backout_layer_ = 0;
  // 1-based count of TrainStep() optimizer updates, so the schedules see the
  // same step numbering as an explicit training loop.
  int optimizer_step_ = 0;
};

// Internal inference entry points used by `src/graph/generate_test.cc`. The
// public `Prefill`/`Decode` discard the logits; these expose the soft-capped
// last-position logits so the test can prove that decode matches a full
// forward. They live in generate.cc and are not part of the public Model API.
void PrefillLogits(Model* model, const int* tokens, int num_tokens, KvCache* kv,
                   float* logits_out);
void DecodeLogits(Model* model, int token, KvCache* kv, float* logits_out);

}  // namespace nanochat

#endif  // NANOCHAT_SRC_MODEL_IMPL_H_
