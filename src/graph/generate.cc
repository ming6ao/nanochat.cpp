// The two inference graphs: prefill, which runs the trunk over a prompt and
// fills the KV cache, and decode, which attends one token against the cache and
// samples the next id. The topology lives here and in model.cc; the reusable
// pieces come from ops.cc. The cache is host-side storage.
//
// The public `KvCache` type hides the concrete layout, so callers only create a
// cache, hand it to Prefill/Decode, and read its position.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/rand.h"
#include "nanochat/sampler.h"
#include "src/graph/generate.h"
#include "src/graph/inference_view.h"
#include "src/graph/ops.h"
#include "src/runtime/workspace.h"

namespace nanochat {
namespace {

// Copies a (possibly device) buffer to a host vector. Used by the inference
// graph for the small per-row reads the seam exposes no kernel for.
std::vector<ComputeType> StageToHost(const ComputeType* src,
                                     std::int64_t count) {
  std::vector<ComputeType> host(static_cast<std::size_t>(count));
  if (count > 0) {
    kernels::Memcpy(host.data(), src,
                    static_cast<std::size_t>(count) * sizeof(ComputeType),
                    CopyDir::kDeviceToHost);
  }
  return host;
}

// A small persistent thread pool for the independent rows of a decode column.
// One worker serves the host logits pass and the per-row sampler. The pool is
// sized once, so a column pays no thread creation cost.
class RowPool {
 public:
  static RowPool& Instance() {
    static RowPool pool;
    return pool;
  }

  void ForEach(int count, const std::function<void(int)>& body) {
    if (count <= 0) return;
    if (count == 1 || workers_.empty()) {
      for (int i = 0; i < count; ++i) body(i);
      return;
    }
    std::lock_guard<std::mutex> call_lock(call_mu_);
    {
      std::lock_guard<std::mutex> lock(mu_);
      body_ = &body;
      count_ = count;
      next_.store(0, std::memory_order_relaxed);
      finished_.store(0, std::memory_order_relaxed);
      ++generation_;
    }
    start_cv_.notify_all();
    Drain();
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] {
      return finished_.load(std::memory_order_relaxed) == worker_count_;
    });
    body_ = nullptr;
  }

 private:
  RowPool() {
    const unsigned hw = std::thread::hardware_concurrency();
    const int threads = hw > 1 ? std::min<int>(static_cast<int>(hw), 8) : 1;
    worker_count_ = threads - 1;
    workers_.reserve(static_cast<std::size_t>(worker_count_));
    for (int i = 0; i < worker_count_; ++i) {
      workers_.emplace_back([this] { Loop(); });
    }
  }

  ~RowPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++generation_;
    }
    start_cv_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) worker.join();
    }
  }

  void Drain() {
    const std::function<void(int)>* body = nullptr;
    int count = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      body = body_;
      count = count_;
    }
    while (true) {
      const int i = next_.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) break;
      (*body)(i);
    }
  }

  void Loop() {
    int seen = 0;
    while (true) {
      std::unique_lock<std::mutex> lock(mu_);
      start_cv_.wait(lock,
                     [this, seen] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      lock.unlock();
      Drain();
      lock.lock();
      if (finished_.fetch_add(1, std::memory_order_relaxed) + 1 ==
          worker_count_) {
        done_cv_.notify_one();
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable start_cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  int worker_count_ = 0;
  const std::function<void(int)>* body_ = nullptr;
  int count_ = 0;
  std::atomic<int> next_{0};
  std::atomic<int> finished_{0};
  int generation_ = 0;
  bool stop_ = false;
};

// Mixes the row index, the prompt index, and the decode step into the sampler
// seed. `SampleToken` builds a fresh generator from `params.seed` on every
// call, so without this mix every row of a batch and every step of a row would
// draw the same quantile: the four samples of one group would hold the same
// text and every advantage would be zero.
//
// The mix is a splitmix64 finalizer over the three coordinates, so it stays a
// file-local helper: `include/nanochat/model.h` and
// `include/nanochat/sampler.h` are frozen and do not move (section 4, D7). The
// result depends only on the arguments, so row `r` of a batch equals row `r` of
// a one-row run at the same seed, and one seed reproduces one run.
std::uint64_t MixSeed(std::uint64_t seed, std::uint64_t index,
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

// Activation slots for one inference pass, sized once for `max_seq` rows and
// reused by every prefill/decode call. The block slots are a single set because
// layers run sequentially.
struct InferenceWorkspace {
  ComputeType* emb_raw = nullptr;
  ComputeType* emb_norm = nullptr;
  ComputeType* x0 = nullptr;
  ComputeType* x = nullptr;
  ComputeType* x_backout = nullptr;
  ComputeType* x_final_pre = nullptr;
  ComputeType* x_final_norm = nullptr;
  float* rstd_emb = nullptr;
  float* rstd_final = nullptr;
  float* smear_sig = nullptr;
  ComputeType* raw_logits = nullptr;
  ops::BlockActivations block;
  Workspace arena;
};

// The activation workspace one inference pass of `rows` token rows needs.
// Prefill uses the sequence capacity as its row count; batched decode uses the
// slot capacity.
void BuildInferenceWorkspace(const Config& config, std::int64_t rows,
                             InferenceWorkspace* workspace) {
  const int hidden = config.hidden_dim;
  const int heads = config.num_heads;
  const int kv_heads = config.num_kv_heads;
  const int query_dim = config.query_dim();
  const int kv_dim = config.kv_dim();
  const int mlp_dim = config.mlp_dim();
  const int padded = config.padded_vocab_size;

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

  const std::int64_t stats = static_cast<std::int64_t>(heads) * rows * 2;
  InferenceWorkspace& ws = *workspace;
  c(&ws.emb_raw, rows * hidden);
  c(&ws.emb_norm, rows * hidden);
  c(&ws.x0, rows * hidden);
  c(&ws.x, rows * hidden);
  c(&ws.x_backout, rows * hidden);
  c(&ws.x_final_pre, rows * hidden);
  c(&ws.x_final_norm, rows * hidden);
  f(&ws.rstd_emb, rows);
  f(&ws.rstd_final, rows);
  f(&ws.smear_sig, rows);
  c(&ws.raw_logits, rows * padded);

  ops::BlockActivations& a = ws.block;
  c(&a.xr, rows * hidden);
  c(&a.h, rows * hidden);
  f(&a.rstd1, rows);
  c(&a.q_final, rows * query_dim);
  c(&a.k_final, rows * kv_dim);
  c(&a.v_final, rows * kv_dim);
  c(&a.ve_values, rows * kv_dim);
  c(&a.ve_gate, rows * kv_heads);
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

  ws.arena.Reserve(bytes);
  ws.arena.Reset();
  for (const CSlot& slot : compute_slots) {
    *slot.dest =
        ws.arena.Alloc<ComputeType>(static_cast<std::size_t>(slot.count));
  }
  for (const FSlot& slot : float_slots) {
    *slot.dest = ws.arena.Alloc<float>(static_cast<std::size_t>(slot.count));
  }

  // The block writes its output back into the residual stream buffer.
  a.x_out = ws.x;
}

// Host-side key/value cache: one contiguous [max_seq, kv_dim] block per layer
// for keys and values, the smear previous-embedding slot, the current position,
// and the reusable inference workspace.
class KvCacheImpl final : public KvCache {
 public:
  KvCacheImpl(const Config& config, int max_seq)
      : config_(config), max_seq_(max_seq < 1 ? 1 : max_seq) {
    const int layers = config_.num_layers;
    const int hidden = config_.hidden_dim;
    const int kv_dim = config_.kv_dim();
    const std::size_t rows =
        static_cast<std::size_t>(max_seq_) * static_cast<std::size_t>(kv_dim);
    keys_ = static_cast<ComputeType*>(kernels::Alloc(
        static_cast<std::size_t>(layers) * rows * sizeof(ComputeType)));
    values_ = static_cast<ComputeType*>(kernels::Alloc(
        static_cast<std::size_t>(layers) * rows * sizeof(ComputeType)));
    prev_ = static_cast<ComputeType*>(
        kernels::Alloc(static_cast<std::size_t>(hidden) * sizeof(ComputeType)));
    kernels::Memset(
        keys_, 0,
        static_cast<std::size_t>(layers) * rows * sizeof(ComputeType));
    kernels::Memset(
        values_, 0,
        static_cast<std::size_t>(layers) * rows * sizeof(ComputeType));
    kernels::Memset(prev_, 0,
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType));
    BuildInferenceWorkspace(config_, max_seq_, &workspace_);
  }

  ~KvCacheImpl() override {
    if (keys_ != nullptr) kernels::Free(keys_);
    if (values_ != nullptr) kernels::Free(values_);
    if (prev_ != nullptr) kernels::Free(prev_);
  }

  int pos() const override { return pos_; }
  int capacity() const override { return max_seq_; }

  ComputeType* layer_keys(int layer) {
    return keys_ +
           static_cast<std::size_t>(layer) * max_seq_ * config_.kv_dim();
  }
  ComputeType* layer_values(int layer) {
    return values_ +
           static_cast<std::size_t>(layer) * max_seq_ * config_.kv_dim();
  }
  ComputeType* prev() { return prev_; }
  bool has_prev() const { return has_prev_; }
  void set_has_prev(bool value) { has_prev_ = value; }
  void set_pos(int value) { pos_ = value; }

  void CopyStateFrom(const KvCacheImpl& src) {
    const int kv_dim = config_.kv_dim();
    const std::size_t layer_bytes = static_cast<std::size_t>(src.max_seq_) *
                                    static_cast<std::size_t>(kv_dim) *
                                    sizeof(ComputeType);
    const std::size_t total_bytes =
        static_cast<std::size_t>(config_.num_layers) * layer_bytes;
    kernels::Memcpy(keys_, src.keys_, total_bytes, CopyDir::kDeviceToDevice);
    kernels::Memcpy(values_, src.values_, total_bytes,
                    CopyDir::kDeviceToDevice);
    kernels::Memcpy(
        prev_, src.prev_,
        static_cast<std::size_t>(config_.hidden_dim) * sizeof(ComputeType),
        CopyDir::kDeviceToDevice);
    pos_ = src.pos_;
    has_prev_ = src.has_prev_;
  }

  InferenceWorkspace& workspace() { return workspace_; }

 private:
  friend class BatchedKvCacheImpl;
  Config config_;
  int max_seq_ = 0;
  int pos_ = 0;
  bool has_prev_ = false;
  ComputeType* keys_ = nullptr;
  ComputeType* values_ = nullptr;
  ComputeType* prev_ = nullptr;
  InferenceWorkspace workspace_;
};

// A batched KV cache: one `[layer][position][slot][kv_dim]` array for keys and
// one for values, and one previous-embedding row per slot. The layer is the
// outer axis, so one layer's positions each hold `max_slots` rows next to each
// other; the projections of the active rows write the first `rows` rows of the
// current position directly. `kv_pos_stride = max_slots` and
// `kv_batch_stride = 1` carry that layout to attention.
class BatchedKvCacheImpl final : public BatchedKvCache {
 public:
  BatchedKvCacheImpl(const Config& config, int capacity, int max_slots)
      : config_(config),
        max_seq_(capacity < 1 ? 1 : capacity),
        max_slots_(max_slots < 1 ? 1 : max_slots) {
    const int layers = config_.num_layers;
    const int hidden = config_.hidden_dim;
    const int kv_dim = config_.kv_dim();
    const std::int64_t per_layer = static_cast<std::int64_t>(max_seq_) *
                                   static_cast<std::int64_t>(max_slots_) *
                                   kv_dim;
    const std::size_t bytes = static_cast<std::size_t>(layers) *
                              static_cast<std::size_t>(per_layer) *
                              sizeof(ComputeType);
    keys_ = static_cast<ComputeType*>(kernels::Alloc(bytes));
    values_ = static_cast<ComputeType*>(kernels::Alloc(bytes));
    prev_ = static_cast<ComputeType*>(kernels::Alloc(
        static_cast<std::size_t>(max_slots_) * hidden * sizeof(ComputeType)));
    BuildInferenceWorkspace(config_, max_slots_, &workspace_);
  }

  ~BatchedKvCacheImpl() override {
    if (keys_ != nullptr) kernels::Free(keys_);
    if (values_ != nullptr) kernels::Free(values_);
    if (prev_ != nullptr) kernels::Free(prev_);
  }

  int capacity() const override { return max_seq_; }
  int max_slots() const override { return max_slots_; }
  int pos() const override { return pos_; }
  bool has_prev() const override { return has_prev_; }
  void set_pos(int value) { pos_ = value; }
  void set_has_prev(bool value) { has_prev_ = value; }

  ComputeType* layer_keys(int layer) const {
    const int kv_dim = config_.kv_dim();
    const std::int64_t per_layer = static_cast<std::int64_t>(max_seq_) *
                                   static_cast<std::int64_t>(max_slots_) *
                                   kv_dim;
    return keys_ + static_cast<std::int64_t>(layer) * per_layer;
  }
  ComputeType* layer_values(int layer) const {
    const int kv_dim = config_.kv_dim();
    const std::int64_t per_layer = static_cast<std::int64_t>(max_seq_) *
                                   static_cast<std::int64_t>(max_slots_) *
                                   kv_dim;
    return values_ + static_cast<std::int64_t>(layer) * per_layer;
  }
  ComputeType* prev() const { return prev_; }
  InferenceWorkspace& workspace() { return workspace_; }
  std::vector<ComputeType>& host_logits() { return host_logits_; }

  void AppendSlot(int slot, const KvCache& prefilled) override {
    const auto& src = static_cast<const KvCacheImpl&>(prefilled);
    if (slot < 0 || slot >= max_slots_) return;
    const int kv_dim = config_.kv_dim();
    const int hidden = config_.hidden_dim;
    const int used = src.pos();
    if (used < 0 || used > max_seq_ || used > src.max_seq_) return;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_dim) * sizeof(ComputeType);
    const std::int64_t dst_stride =
        static_cast<std::int64_t>(max_slots_) * kv_dim * sizeof(ComputeType);
    const std::int64_t src_stride =
        static_cast<std::int64_t>(kv_dim) * sizeof(ComputeType);
    for (int layer = 0; layer < config_.num_layers; ++layer) {
      kernels::CopyRows(
          layer_keys(layer) + static_cast<std::int64_t>(slot) * kv_dim,
          src.keys_ + static_cast<std::int64_t>(layer) * src.max_seq_ * kv_dim,
          used, row_bytes, dst_stride, src_stride);
      kernels::CopyRows(
          layer_values(layer) + static_cast<std::int64_t>(slot) * kv_dim,
          src.values_ +
              static_cast<std::int64_t>(layer) * src.max_seq_ * kv_dim,
          used, row_bytes, dst_stride, src_stride);
    }
    kernels::Memcpy(prev_ + static_cast<std::int64_t>(slot) * hidden, src.prev_,
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kDeviceToDevice);
    pos_ = src.pos_;
    has_prev_ = src.has_prev_;
  }

  void MoveSlot(int dst, int src) override {
    if (dst < 0 || dst >= max_slots_ || src < 0 || src >= max_slots_ ||
        dst == src) {
      return;
    }
    const int kv_dim = config_.kv_dim();
    const int hidden = config_.hidden_dim;
    const int used = pos_;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kv_dim) * sizeof(ComputeType);
    const std::int64_t stride =
        static_cast<std::int64_t>(max_slots_) * kv_dim * sizeof(ComputeType);
    if (used > 0) {
      for (int layer = 0; layer < config_.num_layers; ++layer) {
        kernels::CopyRows(
            layer_keys(layer) + static_cast<std::int64_t>(dst) * kv_dim,
            layer_keys(layer) + static_cast<std::int64_t>(src) * kv_dim, used,
            row_bytes, stride, stride);
        kernels::CopyRows(
            layer_values(layer) + static_cast<std::int64_t>(dst) * kv_dim,
            layer_values(layer) + static_cast<std::int64_t>(src) * kv_dim, used,
            row_bytes, stride, stride);
      }
    }
    kernels::Memcpy(prev_ + static_cast<std::int64_t>(dst) * hidden,
                    prev_ + static_cast<std::int64_t>(src) * hidden,
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kDeviceToDevice);
  }

 private:
  Config config_;
  int max_seq_ = 0;
  int max_slots_ = 0;
  int pos_ = 0;
  bool has_prev_ = false;
  ComputeType* keys_ = nullptr;
  ComputeType* values_ = nullptr;
  ComputeType* prev_ = nullptr;
  std::vector<ComputeType> host_logits_;
  InferenceWorkspace workspace_;
};

// The single inference forward, shared by prefill (T > 1) and decode (T == 1).
// It appends the current key/value rows to `kv`, attends against the whole
// cache, and (optionally) writes the soft-capped last-position logits.
//
// `view` is the read-only view of the model (`src/graph/inference_view.h`):
// every weight, table, and mix scalar below comes from it, so this graph never
// sees the training model. `model` is the owner those readers apply to.
void RunInference(const InferenceView& view, const int* tokens, int num_tokens,
                  KvCacheImpl* kv, float* logits_out) {
  Model& model = *view.model;
  const Config& config = *view.config;
  const int hidden = config.hidden_dim;
  const int heads = config.num_heads;
  const int kv_heads = config.num_kv_heads;
  const int head_dim = config.head_dim();
  const int padded = config.padded_vocab_size;
  const int vocab = config.vocab_size;
  // The layer count comes from the view, beside the block array it bounds.
  const int layers = view.num_layers;
  const int half = head_dim / 2;

  const int t0 = kv->pos();
  const int t = num_tokens;
  if (t <= 0) return;
  // A single-token decode cannot grow its pointwise passes to the traffic
  // floor. Exempt only that step; prefill and training shapes keep the rule.
  ops::PointwiseFloorExemption floor_exemption(t == 1);
  if (t0 + t > kv->capacity()) {
    std::fprintf(stderr,
                 "nanochat: KV cache overflow: need %d positions, capacity "
                 "%d\n",
                 t0 + t, kv->capacity());
    std::abort();
  }
  const std::int64_t rows = t;

  InferenceWorkspace& ws = kv->workspace();

  // Embedding -> norm.
  kernels::EmbeddingForward(t, hidden, tokens, view.wte, ws.emb_raw);
  ops::RmsNormForward(rows, hidden, kRmsEps, ws.emb_raw, ws.emb_norm,
                      ws.rstd_emb);

  // Smear. Prefill uses the in-batch previous position; decode uses the cached
  // previous embedding (the "prev embedding slot"). Position 0 of a fresh
  // sequence has no previous token.
  const ComputeType* emb_norm = ws.emb_norm;
  if (t > 1) {
    ops::SmearForward(1, t, hidden, emb_norm, view.smear_gate,
                      view.smear_lambda(model), ws.x0, ws.smear_sig);
    kernels::Memcpy(kv->prev(), emb_norm + (rows - 1) * hidden,
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kDeviceToDevice);
  } else if (kv->has_prev()) {
    // Decode against the cached previous embedding. This per-row gate and mix
    // has no device kernel; stage the small buffers through the host.
    const ComputeType* prev = kv->prev();
    std::vector<ComputeType> eh = StageToHost(emb_norm, hidden);
    std::vector<ComputeType> ph = StageToHost(prev, hidden);
    std::vector<ComputeType> wh = StageToHost(view.smear_gate, kSmearChannels);
    std::vector<ComputeType> xh(static_cast<std::size_t>(hidden));
    float pre = 0.0f;
    for (int j = 0; j < kSmearChannels; ++j) {
      pre += AsF(eh[static_cast<std::size_t>(j)]) *
             AsF(wh[static_cast<std::size_t>(j)]);
    }
    const float s = Sigmoid(pre);
    const float gate = view.smear_lambda(model) * s;
    for (int j = 0; j < hidden; ++j) {
      xh[static_cast<std::size_t>(j)] =
          ToC(AsF(eh[static_cast<std::size_t>(j)]) +
              gate * AsF(ph[static_cast<std::size_t>(j)]));
    }
    kernels::Memcpy(ws.x0, xh.data(),
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kHostToDevice);
    kernels::Memcpy(ws.smear_sig, &s, sizeof(float), CopyDir::kHostToDevice);
    kernels::Memcpy(kv->prev(), eh.data(),
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kHostToDevice);
  } else {
    kernels::Memcpy(
        ws.x0, emb_norm,
        static_cast<std::size_t>(rows * hidden) * sizeof(ComputeType),
        CopyDir::kDeviceToDevice);
    kernels::Memcpy(kv->prev(), emb_norm,
                    static_cast<std::size_t>(hidden) * sizeof(ComputeType),
                    CopyDir::kDeviceToDevice);
  }
  kv->set_has_prev(true);

  // Trunk. The rotary tables are offset to the cache position so a decode token
  // is rotated at its absolute position. Grow the table if inference runs past
  // the last training sequence length.
  view.ensure_rope_capacity(model, t0 + t);
  ops::BlockShape shape;
  shape.batch = 1;
  shape.seq = t;
  shape.hidden = hidden;
  shape.num_heads = heads;
  shape.num_kv_heads = kv_heads;
  shape.head_dim = head_dim;
  shape.rms_eps = kRmsEps;
  shape.qk_scale = kQkScale;
  shape.window_right = config.window_right();
  shape.kv_len = t0 + t;
  shape.attn_scale = 0.0f;
  shape.causal = true;

  const float* cos =
      view.cos_table(model) + static_cast<std::size_t>(t0) * half;
  const float* sin =
      view.sin_table(model) + static_cast<std::size_t>(t0) * half;

  ops::BlockActivations& a = ws.block;
  const ComputeType* x = ws.x0;
  for (int i = 0; i < layers; ++i) {
    shape.window_left = config.window_left(i);
    a.cache_k = kv->layer_keys(i);
    a.cache_v = kv->layer_values(i);
    a.cache_offset = t0;
    a.attn_k = a.cache_k;
    a.attn_v = a.cache_v;
    ops::BlockForward(shape, view.layer_weights[i], a, tokens, cos, sin, x,
                      ws.x0, view.resid(model, i), view.x0_lambda(model, i));
    if (i == layers / 2) {
      kernels::Memcpy(
          ws.x_backout, a.x_out,
          static_cast<std::size_t>(rows * hidden) * sizeof(ComputeType),
          CopyDir::kDeviceToDevice);
    }
    x = a.x_out;
  }

  // Backout, final norm, classifier. The op takes the negated coefficient:
  // the pointwise family has no negation code, so a caller that holds the host
  // value negates it here.
  ops::BackoutForward(x, ws.x_backout, -view.backout_lambda(model),
                      ws.x_final_pre, rows * hidden);
  ops::RmsNormForward(rows, hidden, kRmsEps, ws.x_final_pre, ws.x_final_norm,
                      ws.rstd_final);
  ops::LinearForward(ws.x_final_norm, view.lm_head, ws.raw_logits, rows, hidden,
                     padded);

  kv->set_pos(t0 + t);

  if (logits_out == nullptr) return;
  // Soft-cap and slice the last position to the real vocabulary. `logits_out`
  // is host memory, so stage the last row of device logits once.
  const ComputeType* last = ws.raw_logits + (rows - 1) * padded;
  std::vector<ComputeType> last_host = StageToHost(last, vocab);
  for (int v = 0; v < vocab; ++v) {
    logits_out[v] =
        kLogitSoftcap *
        std::tanh(AsF(last_host[static_cast<std::size_t>(v)]) / kLogitSoftcap);
  }
}

// The batched decode forward. It is `RunInference` with `batch` active rows at
// one shared position: the projections, norms, value gate, and classifier see
// a batch of rows, and attention reads the batched cache through its strides.
// The key/value projections write the current position block of the cache
// directly, so the cache needs no copy after the block.
void RunDecodeBatchBody(const InferenceView& view, const int* tokens, int batch,
                        BatchedKvCacheImpl* kv) {
  Model& model = *view.model;
  const Config& config = *view.config;
  const int hidden = config.hidden_dim;
  const int heads = config.num_heads;
  const int kv_heads = config.num_kv_heads;
  const int head_dim = config.head_dim();
  const int padded = config.padded_vocab_size;
  const int layers = view.num_layers;
  const int half = head_dim / 2;

  const int t0 = kv->pos();
  const int t = 1;
  ops::PointwiseFloorExemption floor_exemption(t == 1);
  if (t0 + t > kv->capacity()) {
    std::fprintf(stderr,
                 "nanochat: batched KV cache overflow: need %d positions, "
                 "capacity %d\n",
                 t0 + t, kv->capacity());
    std::abort();
  }
  InferenceWorkspace& ws = kv->workspace();

  kernels::EmbeddingForward(batch, hidden, tokens, view.wte, ws.emb_raw);
  ops::RmsNormForward(batch, hidden, kRmsEps, ws.emb_raw, ws.emb_norm,
                      ws.rstd_emb);

  const ComputeType* emb_norm = ws.emb_norm;
  if (kv->has_prev()) {
    // The smear gate and mix have no device kernel; stage the small buffers
    // once for the whole batch and compute every row with the single-row
    // arithmetic.
    std::vector<ComputeType> eh = StageToHost(emb_norm, batch * hidden);
    std::vector<ComputeType> ph = StageToHost(kv->prev(), batch * hidden);
    std::vector<ComputeType> wh = StageToHost(view.smear_gate, kSmearChannels);
    std::vector<ComputeType> xh(static_cast<std::size_t>(batch) * hidden);
    std::vector<float> sig(static_cast<std::size_t>(batch));
    const float lambda = view.smear_lambda(model);
    for (int b = 0; b < batch; ++b) {
      const std::size_t base = static_cast<std::size_t>(b) * hidden;
      float pre = 0.0f;
      for (int j = 0; j < kSmearChannels; ++j) {
        pre += AsF(eh[base + static_cast<std::size_t>(j)]) *
               AsF(wh[static_cast<std::size_t>(j)]);
      }
      const float s = Sigmoid(pre);
      sig[static_cast<std::size_t>(b)] = s;
      const float gate = lambda * s;
      for (int j = 0; j < hidden; ++j) {
        xh[base + static_cast<std::size_t>(j)] =
            ToC(AsF(eh[base + static_cast<std::size_t>(j)]) +
                gate * AsF(ph[base + static_cast<std::size_t>(j)]));
      }
    }
    kernels::Memcpy(
        ws.x0, xh.data(),
        static_cast<std::size_t>(batch) * hidden * sizeof(ComputeType),
        CopyDir::kHostToDevice);
    kernels::Memcpy(ws.smear_sig, sig.data(),
                    static_cast<std::size_t>(batch) * sizeof(float),
                    CopyDir::kHostToDevice);
    kernels::Memcpy(
        kv->prev(), eh.data(),
        static_cast<std::size_t>(batch) * hidden * sizeof(ComputeType),
        CopyDir::kHostToDevice);
  } else {
    kernels::Memcpy(
        ws.x0, emb_norm,
        static_cast<std::size_t>(batch) * hidden * sizeof(ComputeType),
        CopyDir::kDeviceToDevice);
    kernels::Memcpy(
        kv->prev(), emb_norm,
        static_cast<std::size_t>(batch) * hidden * sizeof(ComputeType),
        CopyDir::kDeviceToDevice);
  }
  kv->set_has_prev(true);

  view.ensure_rope_capacity(model, t0 + t);
  ops::BlockShape shape;
  shape.batch = batch;
  shape.seq = t;
  shape.hidden = hidden;
  shape.num_heads = heads;
  shape.num_kv_heads = kv_heads;
  shape.head_dim = head_dim;
  shape.rms_eps = kRmsEps;
  shape.qk_scale = kQkScale;
  shape.window_right = config.window_right();
  shape.kv_len = t0 + t;
  shape.attn_scale = 0.0f;
  shape.causal = true;
  shape.attn_kv_pos_stride = kv->max_slots();
  shape.attn_kv_batch_stride = 1;

  const float* cos =
      view.cos_table(model) + static_cast<std::size_t>(t0) * half;
  const float* sin =
      view.sin_table(model) + static_cast<std::size_t>(t0) * half;

  ops::BlockActivations& a = ws.block;
  const ComputeType* x = ws.x0;
  const int kv_dim = config.kv_dim();
  for (int i = 0; i < layers; ++i) {
    shape.window_left = config.window_left(i);
    const std::int64_t position_offset =
        static_cast<std::int64_t>(t0) * kv->max_slots() * kv_dim;
    a.cache_k = nullptr;
    a.cache_v = nullptr;
    a.k_final = kv->layer_keys(i) + position_offset;
    a.v_final = kv->layer_values(i) + position_offset;
    a.attn_k = kv->layer_keys(i);
    a.attn_v = kv->layer_values(i);
    a.cache_offset = t0;
    ops::BlockForward(shape, view.layer_weights[i], a, tokens, cos, sin, x,
                      ws.x0, view.resid(model, i), view.x0_lambda(model, i));
    if (i == layers / 2) {
      kernels::Memcpy(
          ws.x_backout, a.x_out,
          static_cast<std::size_t>(batch * hidden) * sizeof(ComputeType),
          CopyDir::kDeviceToDevice);
    }
    x = a.x_out;
  }

  ops::BackoutForward(x, ws.x_backout, -view.backout_lambda(model),
                      ws.x_final_pre, batch * hidden);
  ops::RmsNormForward(batch, hidden, kRmsEps, ws.x_final_pre, ws.x_final_norm,
                      ws.rstd_final);
  ops::LinearForward(ws.x_final_norm, view.lm_head, ws.raw_logits, batch,
                     hidden, padded);
  kv->set_pos(t0 + t);
}

// Host soft-capped logits, kept for callers that read the logits rather than
// sample them. The rollout path calls `RunDecodeBatchSample` instead.
void RunDecodeBatch(const InferenceView& view, const int* tokens, int batch,
                    BatchedKvCacheImpl* kv, std::vector<float>* logits) {
  RunDecodeBatchBody(view, tokens, batch, kv);
  if (logits == nullptr) return;
  const Config& config = *view.config;
  const int padded = config.padded_vocab_size;
  const int vocab = config.vocab_size;
  std::vector<ComputeType>& host = kv->host_logits();
  host.resize(static_cast<std::size_t>(batch) * padded);
  kernels::Memcpy(host.data(), kv->workspace().raw_logits,
                  host.size() * sizeof(ComputeType), CopyDir::kDeviceToHost);
  logits->resize(static_cast<std::size_t>(batch) * vocab);
  RowPool::Instance().ForEach(batch, [&](int b) {
    const ComputeType* src = host.data() + static_cast<std::size_t>(b) * padded;
    float* dst = logits->data() + static_cast<std::size_t>(b) * vocab;
    for (int v = 0; v < vocab; ++v) {
      const float z = AsF(src[v]);
      dst[v] = kLogitSoftcap * std::tanh(z / kLogitSoftcap);
    }
  });
}

void RunDecodeBatchSample(const InferenceView& view, const int* tokens,
                          int batch, BatchedKvCacheImpl* kv,
                          const SampleTokensParams& params,
                          const float* quantiles, int* token_ids) {
  RunDecodeBatchBody(view, tokens, batch, kv);
  kernels::SampleTokens(params, kv->workspace().raw_logits, quantiles,
                        token_ids);
}

}  // namespace

std::unique_ptr<KvCache> CreateKvCache(const Config& config, int max_seq) {
  return std::make_unique<KvCacheImpl>(config, max_seq);
}

std::unique_ptr<BatchedKvCache> BatchedKvCache::Create(const Config& config,
                                                       int capacity,
                                                       int max_slots) {
  return std::make_unique<BatchedKvCacheImpl>(config, capacity, max_slots);
}

void DecodeBatch(Model* model, BatchedKvCache* cache, const int* tokens,
                 int rows, std::vector<float>* logits) {
  if (model == nullptr || cache == nullptr || tokens == nullptr || rows <= 0 ||
      logits == nullptr) {
    return;
  }
  auto* impl = static_cast<BatchedKvCacheImpl*>(cache);
  if (rows > impl->max_slots()) {
    std::fprintf(stderr,
                 "nanochat: batched decode has %d rows, cache holds %d slots\n",
                 rows, impl->max_slots());
    std::abort();
  }
  const InferenceView view = ViewForInference(*model);
  RunDecodeBatch(view, tokens, rows, impl, logits);
}

void DecodeBatchSample(Model* model, BatchedKvCache* cache, const int* tokens,
                       int rows, const SampleTokensParams& params,
                       const float* quantiles, int* token_ids) {
  if (model == nullptr || cache == nullptr || tokens == nullptr || rows <= 0 ||
      token_ids == nullptr || params.rows != rows) {
    return;
  }
  auto* impl = static_cast<BatchedKvCacheImpl*>(cache);
  if (rows > impl->max_slots()) {
    std::fprintf(stderr,
                 "nanochat: batched decode has %d rows, cache holds %d slots\n",
                 rows, impl->max_slots());
    std::abort();
  }
  const InferenceView view = ViewForInference(*model);
  RunDecodeBatchSample(view, tokens, rows, impl, params, quantiles, token_ids);
}

void Prefill(Model* model, const int* tokens, int num_tokens, KvCache* kv) {
  if (model == nullptr || kv == nullptr || tokens == nullptr) return;
  RunInference(ViewForInference(*model), tokens, num_tokens,
               static_cast<KvCacheImpl*>(kv), nullptr);
}

int Decode(Model* model, int token, KvCache* kv, const SampleParams& params) {
  if (model == nullptr || kv == nullptr) return -1;
  const InferenceView view = ViewForInference(*model);
  auto* cache = static_cast<KvCacheImpl*>(kv);
  RunInference(view, &token, 1, cache, nullptr);
  const Config& config = *view.config;
  SampleTokensParams sample;
  sample.rows = 1;
  sample.vocab_size = config.vocab_size;
  sample.padded_vocab_size = config.padded_vocab_size;
  sample.softcap = kLogitSoftcap;
  sample.temperature = params.temperature;
  sample.top_k = params.top_k;
  const float quantile = Rand(params.seed).NextFloat();
  int id = -1;
  kernels::SampleTokens(sample, cache->workspace().raw_logits, &quantile, &id);
  return id;
}

void PrefillLogits(Model* model, const int* tokens, int num_tokens, KvCache* kv,
                   float* logits_out) {
  if (model == nullptr || kv == nullptr || tokens == nullptr ||
      logits_out == nullptr) {
    return;
  }
  RunInference(ViewForInference(*model), tokens, num_tokens,
               static_cast<KvCacheImpl*>(kv), logits_out);
}

void DecodeLogits(Model* model, int token, KvCache* kv, float* logits_out) {
  if (model == nullptr || kv == nullptr || logits_out == nullptr) return;
  RunInference(ViewForInference(*model), &token, 1,
               static_cast<KvCacheImpl*>(kv), logits_out);
}

void GenerateBatch(Model* model, const int* prompt, int prompt_len,
                   const GenerateParams& params,
                   std::vector<GeneratedSequence>* out) {
  GenerateBatchWithHook(model, prompt, prompt_len, params, nullptr, out);
}

void GenerateBatchWithHook(Model* model, const int* prompt, int prompt_len,
                           const GenerateParams& params, GenerateHook* hook,
                           std::vector<GeneratedSequence>* out) {
  if (out == nullptr) return;
  out->clear();
  if (model == nullptr || prompt == nullptr || prompt_len < 0) return;

  const int num_samples = params.num_samples > 0 ? params.num_samples : 0;
  if (num_samples == 0) return;
  out->resize(static_cast<std::size_t>(num_samples));

  const InferenceView view = ViewForInference(*model);
  const Config& config = *view.config;
  const int vocab = config.vocab_size;

  // The effective prompt is an optional prepended beginning-of-sequence id
  // followed by the caller's ids. Every row shares it, so one prefill fills a
  // base cache and each sample slot copies that prefix.
  std::vector<int> effective;
  effective.reserve(static_cast<std::size_t>(prompt_len) + 1);
  if (params.bos_id >= 0) effective.push_back(params.bos_id);
  for (int i = 0; i < prompt_len; ++i) effective.push_back(prompt[i]);
  if (effective.empty()) return;

  const int max_new = params.max_tokens > 0 ? params.max_tokens : 0;
  const int capacity = static_cast<int>(effective.size()) + max_new + 1;

  std::unique_ptr<KvCache> base = CreateKvCache(config, capacity);
  const int prefill_len = static_cast<int>(effective.size()) - 1;
  if (prefill_len > 0) {
    Prefill(model, effective.data(), prefill_len, base.get());
  }

  // One batched cache: slot `r` carries row `r`'s history, and compaction moves
  // a remaining row into a slot when another row stops.
  std::unique_ptr<BatchedKvCache> cache =
      BatchedKvCache::Create(config, capacity, num_samples);
  if (cache == nullptr) return;
  for (int r = 0; r < num_samples; ++r) {
    cache->AppendSlot(r, *base);
    GeneratedSequence& row = (*out)[static_cast<std::size_t>(r)];
    row.tokens = effective;
    row.mask.assign(effective.size(), 0);
  }

  std::vector<int> next(static_cast<std::size_t>(num_samples),
                        effective.back());
  std::vector<char> active(static_cast<std::size_t>(num_samples), 1);
  std::vector<int> active_rows(static_cast<std::size_t>(num_samples));
  for (int r = 0; r < num_samples; ++r) active_rows[r] = r;
  std::vector<std::vector<int>> forced(static_cast<std::size_t>(num_samples));
  std::vector<std::size_t> forced_head(static_cast<std::size_t>(num_samples),
                                       0);
  std::vector<int> stops(static_cast<std::size_t>(num_samples));
  for (int r = 0; r < num_samples; ++r) {
    stops[static_cast<std::size_t>(r)] =
        params.stop_ids != nullptr ? params.stop_ids[r] : params.stop_id;
  }

  SampleTokensParams sample;
  sample.vocab_size = vocab;
  sample.padded_vocab_size = config.padded_vocab_size;
  sample.softcap = kLogitSoftcap;
  sample.temperature = params.temperature;
  sample.top_k = params.top_k;
  std::vector<int> input_tokens(static_cast<std::size_t>(num_samples));
  std::vector<float> quantiles(static_cast<std::size_t>(num_samples));
  std::vector<int> candidates(static_cast<std::size_t>(num_samples));

  // Decode one token column per step. The hook's forced ids override the
  // sampled candidate for their row, are emitted with mask 0, and feed the
  // cache on the next step exactly as `Decode` does. A row stops on its
  // terminal id, on a failed sample, on the hook, or after `max_new` steps;
  // the terminal id is not appended. Rows that stop do not take a slot in the
  // next column, and a remaining row moves into the freed slot.
  for (int step = 0; step < max_new; ++step) {
    const int rows = static_cast<int>(active_rows.size());
    if (rows <= 0) break;
    for (int j = 0; j < rows; ++j) {
      input_tokens[static_cast<std::size_t>(j)] = next[static_cast<std::size_t>(
          active_rows[static_cast<std::size_t>(j)])];
    }
    sample.rows = rows;
    for (int j = 0; j < rows; ++j) {
      const int r = active_rows[static_cast<std::size_t>(j)];
      const std::uint64_t seed =
          MixSeed(params.seed, static_cast<std::uint64_t>(r),
                  static_cast<std::uint64_t>(step));
      quantiles[static_cast<std::size_t>(j)] = Rand(seed).NextFloat();
    }
    DecodeBatchSample(model, cache.get(), input_tokens.data(), rows, sample,
                      quantiles.data(), candidates.data());
    for (int j = 0; j < rows; ++j) {
      const int r = active_rows[static_cast<std::size_t>(j)];
      GeneratedSequence& row = (*out)[static_cast<std::size_t>(r)];
      std::vector<int>& pending = forced[static_cast<std::size_t>(r)];
      const std::size_t head = forced_head[static_cast<std::size_t>(r)];
      const int candidate = candidates[static_cast<std::size_t>(j)];
      if (candidate < 0) {
        active[static_cast<std::size_t>(r)] = 0;
        continue;
      }
      const bool sampled = head >= pending.size();
      const int token = sampled ? candidate : pending[head];
      if (!sampled) {
        forced_head[static_cast<std::size_t>(r)] = head + 1;
      }
      const int stop = stops[static_cast<std::size_t>(r)];
      if (stop >= 0 && token == stop) {
        active[static_cast<std::size_t>(r)] = 0;
        continue;
      }
      row.tokens.push_back(token);
      row.mask.push_back(sampled ? 1 : 0);
      next[static_cast<std::size_t>(r)] = token;
      if (hook != nullptr && !hook->OnToken(r, token, sampled, &pending)) {
        active[static_cast<std::size_t>(r)] = 0;
      }
    }
    int slot = 0;
    while (slot < static_cast<int>(active_rows.size())) {
      const int r = active_rows[static_cast<std::size_t>(slot)];
      if (active[static_cast<std::size_t>(r)] != 0) {
        ++slot;
        continue;
      }
      const int last = static_cast<int>(active_rows.size()) - 1;
      if (slot != last) {
        cache->MoveSlot(slot, last);
        active_rows[static_cast<std::size_t>(slot)] =
            active_rows[static_cast<std::size_t>(last)];
      }
      active_rows.pop_back();
    }
  }
}

void GenerateMultiPrompt(Model* model, const int* prompts, int num_prompts,
                         int prompt_len, const GenerateParams& params,
                         const int* row_stops,
                         std::vector<GeneratedSequence>* out) {
  if (out == nullptr) return;
  out->clear();
  if (model == nullptr || prompts == nullptr) return;
  if (num_prompts <= 0 || prompt_len <= 0) return;
  if (params.num_samples <= 0) return;

  out->reserve(static_cast<std::size_t>(num_prompts) *
               static_cast<std::size_t>(params.num_samples));
  for (int prompt = 0; prompt < num_prompts; ++prompt) {
    // `row_stops` is aligned with the flattened output rows, so the rows this
    // prompt owns are its own `num_samples`-entry slice. A null pointer leaves
    // `params.stop_ids` in place, which each prompt then reuses.
    GenerateParams per_prompt = params;
    if (row_stops != nullptr) {
      per_prompt.stop_ids =
          row_stops + static_cast<std::size_t>(prompt) * params.num_samples;
    }
    // Mix the prompt index into the seed, so row `r` of one prompt does not
    // draw the quantile of row `r` of the next, the way two rows of one prompt
    // no longer draw the same one. The inner `GenerateBatch` then mixes the row
    // index and the step into this seed.
    per_prompt.seed =
        MixSeed(params.seed, static_cast<std::uint64_t>(prompt), 0);
    std::vector<GeneratedSequence> rows;
    GenerateBatch(model,
                  prompts + static_cast<std::size_t>(prompt) * prompt_len,
                  prompt_len, per_prompt, &rows);
    out->insert(out->end(), std::make_move_iterator(rows.begin()),
                std::make_move_iterator(rows.end()));
  }
}

namespace {

// One row of sampling over fp32 logits. The arithmetic and its order are the
// sampler the tree shipped, so the CPU reference keeps its exact token stream.
int SampleRow(const float* logits, int vocab, const SampleParams& params,
              Rand* rng) {
  if (logits == nullptr || vocab <= 0) return -1;

  // Temperature <= 0 selects the argmax (greedy) token.
  if (!(params.temperature > 0.0f)) {
    int best = 0;
    float best_value = logits[0];
    for (int i = 1; i < vocab; ++i) {
      if (logits[i] > best_value) {
        best_value = logits[i];
        best = i;
      }
    }
    return best;
  }

  thread_local std::vector<float> scores;
  thread_local std::vector<float> sorted;
  scores.assign(logits, logits + vocab);

  // Keep only the `top_k` highest logits.
  const int top_k = params.top_k;
  if (top_k > 0 && top_k < vocab) {
    sorted.assign(scores.begin(), scores.end());
    std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(),
                     std::greater<float>());
    const float threshold = sorted[top_k - 1];
    for (int i = 0; i < vocab; ++i) {
      if (scores[i] < threshold) {
        scores[i] = -std::numeric_limits<float>::infinity();
      }
    }
  }

  // Temperature, then a numerically stable softmax.
  const float inv_temp = 1.0f / params.temperature;
  float max_score = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < vocab; ++i) {
    scores[i] *= inv_temp;
    if (scores[i] > max_score) max_score = scores[i];
  }
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) {
    scores[i] = std::exp(scores[i] - max_score);
    sum += scores[i];
  }

  Rand local(params.seed);
  Rand* generator = rng != nullptr ? rng : &local;
  const float r = generator->NextFloat() * static_cast<float>(sum);
  float cumulative = 0.0f;
  for (int i = 0; i < vocab; ++i) {
    cumulative += scores[i];
    if (r <= cumulative) return i;
  }
  return vocab - 1;
}

}  // namespace

int SampleToken(const float* logits, int vocab, const SampleParams& params,
                Rand* rng) {
  return SampleRow(logits, vocab, params, rng);
}

}  // namespace nanochat
