#ifndef NANOCHAT_SRC_FP8_POLICY_H_
#define NANOCHAT_SRC_FP8_POLICY_H_

#include <algorithm>
#include <cstdint>

// The fp8 eligibility policy: which matrix multiplies convert to fp8, the cache
// of one quantized operand, and the per-layer set of saved operands.
//
// It is a policy, not a graph piece, so it lives beside the performance model
// that prices the same rule (`performance_model.cc`, `AssignMatrixPrecision`)
// rather than in `ops.h`. `ops.h` includes this header because the graph pieces
// pass the scratch through; the dependency runs one way, and nothing here knows
// about a graph, a tensor, or a kernel.

namespace nanochat {

// One quantized operand: the row-major bytes, the transposed k-major bytes, and
// the one dequantization scale both layouts share. A single-layout caller may
// leave `transposed` null and keeps the seam-8 behavior.
struct Fp8Operand {
  std::uint8_t* row = nullptr;
  std::uint8_t* transposed = nullptr;
  float* scale = nullptr;

  // The cache of the last source quantized into this slot. Layout 0 is the
  // row-major form, 1 the transposed form, and 2 both forms from one dual cast.
  mutable const void* cached_source = nullptr;
  mutable int cached_rows = 0;
  mutable int cached_cols = 0;
  mutable int cached_format = -1;
  mutable int cached_layout = -1;
  mutable bool cached = false;

  bool ready() const { return row != nullptr && scale != nullptr; }
  bool dual() const {
    return row != nullptr && transposed != nullptr && scale != nullptr;
  }

  bool Cached(const void* source, int rows, int cols, int format,
              int layout) const {
    if (!cached || source == nullptr || cached_source != source ||
        cached_rows != rows || cached_cols != cols || cached_format != format) {
      return false;
    }
    return cached_layout == 2 || cached_layout == layout;
  }

  void Remember(const void* source, int rows, int cols, int format,
                int layout) const {
    cached_source = source;
    cached_rows = rows;
    cached_cols = cols;
    cached_format = format;
    cached_layout = layout;
    cached = true;
  }

  void ResetCache() const {
    cached_source = nullptr;
    cached_rows = 0;
    cached_cols = 0;
    cached_format = -1;
    cached_layout = -1;
    cached = false;
  }
};

// One linear call's operand set. `a` is the forward activation and its
// transposed form for the weight gradient. `b` is the weight and its
// transposed form for the input gradient. `dy` is the output gradient that the
// backward pair shares.
struct Fp8Scratch {
  Fp8Operand* a = nullptr;
  Fp8Operand* b = nullptr;
  Fp8Operand* dy = nullptr;

  bool ready() const {
    return a != nullptr && b != nullptr && a->ready() && b->ready();
  }
  bool backward_ready() const { return dy != nullptr && dy->ready(); }
  void ResetCache() const {
    if (a != nullptr) a->ResetCache();
    if (b != nullptr) b->ResetCache();
    if (dy != nullptr) dy->ResetCache();
  }
};

// The saved fp8 operands of one block. The activation operands hold the two
// layouts from the forward cast so the backward weight gradient reuses them.
// The weight operands hold both layouts from one forward cast so the input
// gradient reuses them. `dy` is shared by every linear in the block because the
// backward walks the linears one pair at a time.
struct Fp8Block {
  Fp8Operand h;         // the activation shared by q, k, and v
  Fp8Operand attn_out;  // the activation of c_proj_attn
  Fp8Operand h2;        // the activation of c_fc
  Fp8Operand act;       // the activation of c_proj_mlp
  Fp8Operand w_q;
  Fp8Operand w_k;
  Fp8Operand w_v;
  Fp8Operand w_proj;
  Fp8Operand w_fc;
  Fp8Operand w_proj_mlp;
  Fp8Operand* dy = nullptr;

  Fp8Scratch Pair(Fp8Operand* a, Fp8Operand* b) const {
    Fp8Scratch scratch;
    scratch.a = a;
    scratch.b = b;
    scratch.dy = dy;
    return scratch;
  }

  void ResetActivations() const {
    h.ResetCache();
    attn_out.ResetCache();
    h2.ResetCache();
    act.ResetCache();
    if (dy != nullptr) dy->ResetCache();
  }

  void ResetWeights() const {
    w_q.ResetCache();
    w_k.ResetCache();
    w_v.ResetCache();
    w_proj.ResetCache();
    w_fc.ResetCache();
    w_proj_mlp.ResetCache();
  }

  void ResetCache() const {
    ResetActivations();
    ResetWeights();
  }

  bool ready() const {
    return h.ready() && attn_out.ready() && h2.ready() && act.ready() &&
           w_q.ready() && w_k.ready() && w_v.ready() && w_proj.ready() &&
           w_fc.ready() && w_proj_mlp.ready() && dy != nullptr && dy->ready();
  }
};

// The fp8 eligibility rule: both dimensions are divisible by 16, and the
// smaller dimension is at least 128.
inline bool Fp8Eligible(std::int64_t rows, std::int64_t cols) {
  return rows > 0 && cols > 0 && rows % 16 == 0 && cols % 16 == 0 &&
         std::min(rows, cols) >= 128;
}

// The weight-gradient selection rule. The fp8 weight gradient casts the saved
// activation and the output gradient into transposed layouts. Those casts cost
// more than the dense bf16 weight gradient saves on near-square matrices. It
// pays only when the long axis is at least four times the short axis. On the
// production shapes q+proj (1280 by 1280) and kv (1280 by 640) stay dense; fc
// (1280 by 5120), cproj (5120 by 1280), and cls (1280 by 32768) use fp8.
inline constexpr std::int64_t kFp8WgradAxisRatio = 4;

inline bool Fp8WgradEnabled(std::int64_t in, std::int64_t out) {
  if (!Fp8Eligible(out, in)) return false;
  const std::int64_t larger = std::max(in, out);
  const std::int64_t smaller = std::min(in, out);
  return larger >= kFp8WgradAxisRatio * smaller;
}

}  // namespace nanochat

#endif  // NANOCHAT_SRC_FP8_POLICY_H_
