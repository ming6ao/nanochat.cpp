#ifndef NANOCHAT_SRC_GENERATE_H_
#define NANOCHAT_SRC_GENERATE_H_

#include <memory>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/model.h"

// Tool forcing in the generation loop (item P1). The batched engine in
// `generate.cc` is tokenizer-agnostic: it never decodes text, so it cannot
// recognize a `<|python_start|>` block on its own. The forcing seam is
// therefore a caller-supplied hook that watches the emitted token stream and
// injects the tool-output ids.
//
// The reference `nanochat.engine.Engine.generate` yields one token column at a
// time and keeps a per-row queue of forced tokens; a forced token is written
// with mask 0, like a prompt id, and is fed back through the KV cache. This
// header exposes the same mechanism on the batched engine without teaching the
// engine about the tokenizer; a future C ABI binding can hand it to the Python
// driver (`python/nanochat_cpp/chat.py`), which today steps the model itself.

namespace nanochat {

// The per-token tool-forcing hook. The engine calls `OnToken` once for every
// emitted token, in emission order. `sampled` is true for a token the model
// sampled and false for a token this hook forced earlier. `row` indexes the
// output rows. The hook appends forced ids to `*forced`; the engine drains
// them one per step, feeds each through the KV cache exactly like a sampled
// token, and records it with mask 0, so the cache position and the token count
// stay exact. `OnToken` returns false to stop the row after the current token.
// A hook must be prepared to be called again with the forced ids it returned.
class GenerateHook {
 public:
  virtual ~GenerateHook() = default;
  virtual bool OnToken(int row, int token, bool sampled,
                       std::vector<int>* forced) = 0;
};

// `GenerateBatch` with an optional forcing hook. When `hook` is null the rows
// and masks are byte-identical to a `GenerateBatch` call. When `hook` is
// non-null it may inject forced tokens after any emitted token; a forced token
// is written with mask 0 and is fed to the KV cache exactly like a sampled
// token, so the continuation sampled after a forced block matches a run that
// decoded the same ids by hand. `out` is resized to `params.num_samples` rows.
void GenerateBatchWithHook(Model* model, const int* prompt, int prompt_len,
                           const GenerateParams& params, GenerateHook* hook,
                           std::vector<GeneratedSequence>* out);

// A batched KV cache for the decoding rows of one rollout. Every row owns one
// slot; at each position the cache stores the slots of that position next to
// each other, so a batched projection writes the active rows with no copy and
// a finished row leaves its slot free for a swap with the last active slot.
class BatchedKvCache {
 public:
  virtual ~BatchedKvCache() = default;
  // `capacity` is the number of positions a sequence may occupy and
  // `max_slots` is the largest active batch the cache can hold.
  static std::unique_ptr<BatchedKvCache> Create(const Config& config,
                                                int capacity, int max_slots);
  virtual int capacity() const = 0;
  virtual int max_slots() const = 0;
  virtual int pos() const = 0;
  virtual bool has_prev() const = 0;
  // Copies the prefilled prefix of `prefilled` into `slot` and adopts its
  // position and previous-embedding state. Every slot of one rollout shares
  // the same prompt length.
  virtual void AppendSlot(int slot, const KvCache& prefilled) = 0;
  // Moves the history of `src` into `dst` across the positions already filled,
  // so an active row can be moved into a compacted slot after another row
  // stops.
  virtual void MoveSlot(int dst, int src) = 0;
};

// Decodes one token column for the `rows` active slots `0 .. rows-1` and writes
// the soft-capped logits to `*logits` as `rows * vocab` floats. `tokens` is a
// host array of `rows` token ids; one token is fed to each slot. The cache
// advances its shared position by one.
void DecodeBatch(Model* model, BatchedKvCache* cache, const int* tokens,
                 int rows, std::vector<float>* logits);

// Decodes one token column and samples one token per row on the backend. The
// logits stay on the device; `params` names the row count, the softcap, the
// temperature, and the top-k filter, and `quantiles` is a host array of one
// uniform draw per row. `token_ids` is the host output array. This is the
// rollout path: it removes the full-vocabulary device-to-host copy and the
// host softmax from every column.
void DecodeBatchSample(Model* model, BatchedKvCache* cache, const int* tokens,
                       int rows, const SampleTokensParams& params,
                       const float* quantiles, int* token_ids);

}  // namespace nanochat

#endif  // NANOCHAT_SRC_GENERATE_H_
