#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_WGMMA_LAUNCH_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_WGMMA_LAUNCH_H_

// The launcher of the warpgroup GEMM tile (Part 3 section 1, mechanisms 1, 2,
// 3, and 4).
//
// Backend-internal: `backends/cuda/gemm.cu` keeps the seam entry and calls one
// of these when the decision table selects the tile. The frozen seam gains no
// symbol.
//
// Two entries, because `GemmMode` is the caller's label and not an operand:
// `Gemm` and `GemmWgrad` differ only in the type they store.
//
// Each returns false when the tile did not take the call, which is not an
// error: the caller keeps cuBLAS. A false happens on a device that cannot run
// the warpgroup instruction, on a call the shape rule refuses, and on a store
// type this build does not hold.
//
// The declarations are unconditional and name no vendor type, so a host pass
// reads this header. Only a bf16 or fp8 build of an `sm_90a` target defines
// them.

#include <cstdint>

#include "backends/cuda/gemm/gemm_shape.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

//: The scheduled window of one block of the default schedule, in bytes. A host
//: test reads it to state the residency the tile asks for.
int GemmWgmmaSharedBytes();

//: True when this build and this device can run the tile: an `sm_90a` cubin on
//: a compute capability 9.0 part.
bool GemmWgmmaAvailable();

// The small-batch decode product. The caller has already resolved the call
// and checked `IsSmallDecodeGemm`.
bool LaunchSmallDecodeGemm(const ResolvedGemm& gemm, const ComputeType* a,
                           const ComputeType* b, ComputeType* c);

// `C = alpha * op(A) * op(B) + beta * C`, with C stored as `ComputeType`.
bool LaunchGemmWgmma(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, ComputeType* c);

// The same call with C stored as fp32, which is the weight-gradient form. The
// accumulator is fp32 in both, so this changes the store and nothing else.
bool LaunchGemmWgmmaToFp32(const GemmParams& params, const ComputeType* a,
                           const ComputeType* b, float* c);

// The scaled fp8 form of the same body. The output is the compute type for the
// forward and the input gradient, and fp32 for the weight gradient.
bool LaunchGemmWgmmaFp8(const ScaledGemmParams& params, const std::uint8_t* a,
                        const std::uint8_t* b, void* c, bool fp32_c);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_WGMMA_LAUNCH_H_
