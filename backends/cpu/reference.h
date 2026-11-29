#ifndef NANOCHAT_BACKENDS_CPU_REFERENCE_H_
#define NANOCHAT_BACKENDS_CPU_REFERENCE_H_

// The reference entry points a second backend calls while it serves the seam.
//
// `backends/cpu/BUILD.bazel` compiles `kernels.cc` twice: once as `:cpu`, which
// defines the seam's names, and once as `:reference`, which compiles the same
// source through `reference_prelude.h` and defines the `CpuRef` names beside
// it. This header is the declaration half of that pair, and it declares only
// what a delegating backend calls.
//
// Three entries, because the rest of the reference is not reachable from a
// backend that serves the seam itself: the library policy of an emulated
// backend hands every matrix multiply to the reference, and the engine's host
// runtime serves the memory entry points. `docs/emulation-engine.md`, the three
// backends, states the rule.
//
// A signature here and the prelude's name must both match the seam. A seam
// entry this header misses is a link error the first time a caller asks for it,
// and a name `reference_prelude.h` misses is a duplicate definition, so the
// two files fail loudly rather than drifting.

#include <cstdint>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

void CpuRefGemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
                const ComputeType* b, ComputeType* c);

void CpuRefGemmWgrad(const GemmParams& params, const ComputeType* a,
                     const ComputeType* b, float* c);

void CpuRefGemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                         const std::uint8_t* a, const std::uint8_t* b, void* c);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CPU_REFERENCE_H_
