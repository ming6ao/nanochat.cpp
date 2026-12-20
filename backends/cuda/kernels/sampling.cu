// CUDA token sampler: logit softcap, optional top-k, temperature softmax, and
// one draw per row from a host quantile. The decode graph hands over the raw
// device logits, so the host copies only one token id per row instead of the
// whole vocabulary row. One block owns one row; the visible vocabulary is
// split into contiguous chunks so the cumulative draw keeps token order and
// stays deterministic.

#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/device_utils.cuh"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

namespace {

using cuda_kernels::AsFloatDev;
using cuda_kernels::BlockReduceMax;

constexpr int kMaxSampleThreads = 256;

__device__ __forceinline__ float SoftcapLogit(ComputeType value, float cap) {
  return cap * tanhf(AsFloatDev(value) / cap);
}

// Maps a float to an unsigned key whose order matches the float order, so a
// radix select finds the top-k threshold without sorting the vocabulary.
__device__ __forceinline__ unsigned int OrderedKey(float value) {
  const unsigned int bits = __float_as_uint(value);
  return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float UnorderedFloat(unsigned int key) {
  const unsigned int bits =
      (key & 0x80000000u) != 0u ? (key & 0x7fffffffu) : ~key;
  return __uint_as_float(bits);
}

__global__ void SampleTokensKernel(const SampleTokensParams params,
                                   const ComputeType* __restrict__ logits,
                                   const float* __restrict__ quantiles,
                                   int* __restrict__ token_ids) {
  __shared__ float chunk_sums[kMaxSampleThreads];
  __shared__ float chunk_offsets[kMaxSampleThreads];
  __shared__ unsigned int histogram[256];
  __shared__ float best_values[kMaxSampleThreads];
  __shared__ int best_indices[kMaxSampleThreads];
  __shared__ float shared_threshold;
  __shared__ int target_chunk;
  __shared__ float target_r;
  __shared__ float target_offset;
  __shared__ int chosen_token;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int vocab = params.vocab_size;
  const int padded =
      params.padded_vocab_size > 0 ? params.padded_vocab_size : vocab;
  const ComputeType* lrow = logits + static_cast<long long>(row) * padded;
  const float cap = params.softcap;

  // Temperature <= 0 selects the argmax before any top-k filter, exactly as
  // the host sampler does. Ties keep the lowest token index.
  if (!(params.temperature > 0.0f)) {
    float best_value = -CUDART_INF_F;
    int best_index = -1;
    for (int i = tid; i < vocab; i += threads) {
      const float value = SoftcapLogit(lrow[i], cap);
      if (value > best_value) {
        best_value = value;
        best_index = i;
      }
    }
    best_values[tid] = best_value;
    best_indices[tid] = best_index;
    __syncthreads();
    if (tid == 0) {
      float top_value = -CUDART_INF_F;
      int top_index = -1;
      for (int t = 0; t < threads; ++t) {
        if (best_indices[t] < 0) continue;
        if (best_values[t] > top_value ||
            (best_values[t] == top_value && best_indices[t] < top_index)) {
          top_value = best_values[t];
          top_index = best_indices[t];
        }
      }
      token_ids[row] = top_index;
    }
    return;
  }

  float threshold = -CUDART_INF_F;
  const int top_k = params.top_k;
  if (top_k > 0 && top_k < vocab) {
    unsigned int prefix = 0u;
    int rank = top_k;
    for (int byte = 3; byte >= 0; --byte) {
      const int shift = byte * 8;
      const unsigned int high_mask =
          byte == 3 ? 0u : ~((1u << (shift + 8)) - 1u);
      for (int i = tid; i < 256; i += threads) histogram[i] = 0u;
      __syncthreads();
      for (int i = tid; i < vocab; i += threads) {
        const unsigned int key = OrderedKey(SoftcapLogit(lrow[i], cap));
        if ((key & high_mask) == prefix) {
          const unsigned int bucket = (key >> shift) & 0xFFu;
          atomicAdd(&histogram[bucket], 1u);
        }
      }
      __syncthreads();
      int bucket = 0;
      int remaining = rank;
      for (int b = 255; b >= 0; --b) {
        const int count = static_cast<int>(histogram[b]);
        if (count >= remaining) {
          bucket = b;
          break;
        }
        remaining -= count;
      }
      rank = remaining;
      prefix |= static_cast<unsigned int>(bucket) << shift;
      // The next byte zeroes the histogram, so every thread must finish this
      // scan before any thread starts the next pass.
      __syncthreads();
    }
    if (tid == 0) shared_threshold = UnorderedFloat(prefix);
    __syncthreads();
    threshold = shared_threshold;
  }

  const int chunk = (vocab + threads - 1) / threads;
  const int begin = tid * chunk;
  const int end = begin + chunk < vocab ? begin + chunk : vocab;
  const float inv_temp = 1.0f / params.temperature;

  float local_max = -CUDART_INF_F;
  for (int i = begin; i < end; ++i) {
    const float value = SoftcapLogit(lrow[i], cap);
    if (value < threshold) continue;
    local_max = fmaxf(local_max, value * inv_temp);
  }
  const float row_max = BlockReduceMax(local_max);
  if (row_max == -CUDART_INF_F) {
    if (tid == 0) token_ids[row] = vocab - 1;
    return;
  }

  float local_sum = 0.0f;
  for (int i = begin; i < end; ++i) {
    const float value = SoftcapLogit(lrow[i], cap);
    if (value >= threshold) {
      local_sum += expf(value * inv_temp - row_max);
    }
  }
  chunk_sums[tid] = local_sum;
  __syncthreads();

  if (tid == 0) {
    float running = 0.0f;
    for (int t = 0; t < threads; ++t) {
      chunk_offsets[t] = running;
      running += chunk_sums[t];
    }
    const float quantile = quantiles != nullptr ? quantiles[row] : 0.0f;
    const float r = quantile * running;
    int target = threads - 1;
    float cumulative = 0.0f;
    for (int t = 0; t < threads; ++t) {
      cumulative += chunk_sums[t];
      if (r <= cumulative) {
        target = t;
        break;
      }
    }
    target_chunk = target;
    target_r = r;
    target_offset = chunk_offsets[target];
  }
  __syncthreads();

  if (tid == target_chunk) {
    float cumulative = target_offset;
    const float r = target_r;
    int chosen = vocab - 1;
    for (int i = begin; i < end; ++i) {
      const float value = SoftcapLogit(lrow[i], cap);
      if (value >= threshold) {
        cumulative += expf(value * inv_temp - row_max);
      }
      if (r <= cumulative) {
        chosen = i;
        break;
      }
    }
    chosen_token = chosen;
  }
  __syncthreads();
  if (tid == 0) token_ids[row] = chosen_token;
}

}  // namespace

void SampleTokens(const SampleTokensParams& params, const ComputeType* logits,
                  const float* quantiles, int* token_ids) {
  const int rows = params.rows;
  const int vocab = params.vocab_size;
  if (rows <= 0 || vocab <= 0 || logits == nullptr || token_ids == nullptr) {
    return;
  }
  thread_local float* quantiles_dev = nullptr;
  thread_local int* tokens_dev = nullptr;
  thread_local int capacity = 0;
  if (rows > capacity) {
    if (quantiles_dev != nullptr) Free(quantiles_dev);
    if (tokens_dev != nullptr) Free(tokens_dev);
    quantiles_dev = static_cast<float*>(
        Alloc(static_cast<std::size_t>(rows) * sizeof(float)));
    tokens_dev =
        static_cast<int*>(Alloc(static_cast<std::size_t>(rows) * sizeof(int)));
    capacity = rows;
  }
  if (quantiles != nullptr) {
    Memcpy(quantiles_dev, quantiles,
           static_cast<std::size_t>(rows) * sizeof(float),
           CopyDir::kHostToDevice);
  } else {
    Memset(quantiles_dev, 0, static_cast<std::size_t>(rows) * sizeof(float));
  }
  const int threads = vocab >= 256 ? kMaxSampleThreads : 32;
  cuda_backend::Launch(SampleTokensKernel, dim3(rows), dim3(threads), 0, params,
                       logits, quantiles_dev, tokens_dev);
  Memcpy(token_ids, tokens_dev, static_cast<std::size_t>(rows) * sizeof(int),
         CopyDir::kDeviceToHost);
}

}  // namespace kernels
}  // namespace nanochat
