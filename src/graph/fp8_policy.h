#ifndef NANOCHAT_SRC_FP8_POLICY_H_
#define NANOCHAT_SRC_FP8_POLICY_H_

#include <algorithm>
#include <cstdint>

// The fp8 eligibility policy: which matrix multiplies convert to fp8, and the
// scratch one conversion needs.
//
// It is a policy, not a graph piece, so it lives beside the performance model
// that prices the same rule (`performance_model.cc`, `AssignMatrixPrecision`)
// rather than in `ops.h`. `ops.h` includes this header because the graph pieces
// pass the scratch through; the dependency runs one way, and nothing here knows
// about a graph, a tensor, or a kernel.

namespace nanochat {

// The fp8 scratch for one linear call: the two byte operands and the two
// dequantization scales. The workspace owns the memory. A caller that passes a
// null scratch, or a scratch whose pointers are null, uses the dense
// compute-type path.
struct Fp8Scratch {
  std::uint8_t* a_bytes = nullptr;  // the activation operand
  std::uint8_t* b_bytes = nullptr;  // the weight operand
  float* a_scale = nullptr;
  float* b_scale = nullptr;

  // The cache of the last operand each slot quantized, keyed by source,
  // element count, format, and destination layout. The q/k/v projections state
  // the same hidden state in their a slot, so one quantize serves both calls.
  // The model clears the cache at each layer boundary, where the activation
  // contents can change behind a reused address.
  mutable const void* a_source = nullptr;
  mutable int a_count = 0;
  mutable int a_format = -1;
  mutable int a_layout = -1;
  mutable const void* b_source = nullptr;
  mutable int b_count = 0;
  mutable int b_format = -1;
  mutable int b_layout = -1;

  bool ready() const {
    return a_bytes != nullptr && b_bytes != nullptr && a_scale != nullptr &&
           b_scale != nullptr;
  }

  bool CachedA(const void* source, int count, int format, int layout) const {
    return source != nullptr && a_source == source && a_count == count &&
           a_format == format && a_layout == layout;
  }

  void RememberA(const void* source, int count, int format, int layout) const {
    a_source = source;
    a_count = count;
    a_format = format;
    a_layout = layout;
  }

  bool CachedB(const void* source, int count, int format, int layout) const {
    return source != nullptr && b_source == source && b_count == count &&
           b_format == format && b_layout == layout;
  }

  void RememberB(const void* source, int count, int format, int layout) const {
    b_source = source;
    b_count = count;
    b_format = format;
    b_layout = layout;
  }

  void ResetCache() const {
    a_source = nullptr;
    a_count = 0;
    a_format = -1;
    a_layout = -1;
    b_source = nullptr;
    b_count = 0;
    b_format = -1;
    b_layout = -1;
  }
};

// The fp8 eligibility rule: both dimensions are divisible by 16, and the
// smaller dimension is at least 128.
inline bool Fp8Eligible(std::int64_t rows, std::int64_t cols) {
  return rows > 0 && cols > 0 && rows % 16 == 0 && cols % 16 == 0 &&
         std::min(rows, cols) >= 128;
}

}  // namespace nanochat

#endif  // NANOCHAT_SRC_FP8_POLICY_H_
