#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_BENCH_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_BENCH_H_

// Benchmark-only entry points into the attention family. The production seam
// exposes only the whole attention call. A benchmark that attributes the
// softmax and the head-layout copies needs the internal kernels of
// `attention.cu`, so this private header states their wrappers without adding
// a public seam entry.

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

void AttentionBenchSoftmaxForward(const AttentionParams& params,
                                  const ComputeType* scores, ComputeType* probs,
                                  float* stats);

void AttentionBenchSoftmaxBackward(const AttentionParams& params,
                                   const ComputeType* scores,
                                   const float* stats, ComputeType* probs,
                                   ComputeType* dprobs);

void AttentionBenchTransposeToHeads(int batch, int rows, int heads,
                                    int kv_heads, int dim,
                                    const ComputeType* in, ComputeType* out);

void AttentionBenchTransposeFromHeads(int batch, int rows, int heads,
                                      int kv_heads, int dim,
                                      const ComputeType* in, ComputeType* out);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_BENCH_H_
