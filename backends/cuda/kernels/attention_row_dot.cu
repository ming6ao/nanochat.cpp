// Scratch for the fused attention backward's per-row statistics.
//
// The query-gradient kernel computes `sum(dO * O)` while it stages the forward
// output and writes a prepared triple for the key-and-value kernel beside the
// row-dot plane. This file owns the cached allocation only; the copy engines
// and the two backward kernels do the work.

#include <cstddef>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attention_row_dot.h"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

namespace {

// One cached allocation per device thread, so a step allocates once and reuses
// it.
float* CachedRowDot(std::size_t count) {
  static thread_local float* buffer = nullptr;
  static thread_local std::size_t capacity = 0;
  if (count > capacity) {
    if (buffer != nullptr) Free(buffer);
    buffer = static_cast<float*>(Alloc(count * sizeof(float)));
    capacity = count;
  }
  return buffer;
}

}  // namespace

float* AttentionRowDotScratch(const AttentionParams& params) {
  // Four rows of the dot buffer hold one row-dot plane and three interleaved
  // prepared-statistics values per row.
  const int stride =
      params.stats_row_stride > 0 ? params.stats_row_stride : params.seq;
  const std::size_t rows =
      static_cast<std::size_t>(params.batch) * params.num_heads * stride;
  return CachedRowDot(4 * rows);
}

}  // namespace kernels
}  // namespace nanochat
