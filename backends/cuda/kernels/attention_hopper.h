#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_H_

// What `attention.cu` asks of the Hopper forward tile: whether this device
// takes it, and the one launch. The tile is the device source
// `attention_hopper.cu`, which states `archs = ["sm_90a"]` on its own target,
// so the default build compiles no code of this header's subject. This header
// names no vendor type, so a host pass reads it.
//
// Every other build links `attention_hopper_absent.cc`, which answers the same
// two questions with false and nothing. Both sources define the pair, so
// `attention.cu` holds no guard and cannot tell which one it got.

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

// The forward arm a run takes. A shipped run leaves `kAuto` unset, so the arm
// is the tile on a GPU and a shape that take it. `kCublas` is the measurement
// arm of the batched decomposition, which is the baseline and the fallback.
//
// `NANOCHAT_ATTENTION_LIB` names an arm for a process, and `SelectAttentionArm`
// names one for a part of a run. A benchmark needs the second, because one
// process states the tile and the baseline of the same shape.
enum class AttentionArm {
  kAuto = 0,
  kTile = 1,
  kCublas = 2,
};

// The arm this program takes: the selector's value when a measurement set one,
// and the environment's answer otherwise.
AttentionArm NamedAttentionArm();

// Names the arm for the rest of the process. Only a measurement calls it: a
// shipped run never does, so its arm stays `kAuto` and the environment's rule.
void SelectAttentionArm(AttentionArm arm);

// Whether this build and this device take the tile for this shape. The shape
// conditions are in `attention_dispatch.h`; this adds the device answers: the
// GPU runs the warpgroup instruction, and its shared window accepts one block
// of the tile.
bool UseHopperAttention(const AttentionParams& p);

// Launches the fused forward tile. The caller has already asked
// `UseHopperAttention`; the stand-in returns without launching anything.
void LaunchHopperAttention(const AttentionParams& params, const ComputeType* q,
                           const ComputeType* k, const ComputeType* v,
                           ComputeType* out, float* stats);

// Whether this build and this device take the two backward kernels for this
// shape. It is the forward's answer plus one condition: the row dot of
// `attention_row_dot.cu` reads the forward output, so a caller that states none
// keeps the family.
bool UseHopperAttentionBackward(const AttentionParams& p, bool have_out);

// Launches the two backward kernels. `row_dot` is the per-row dot product of
// the forward output and its gradient. When `out` is given, the query-gradient
// kernel stages it with the output gradient and writes `row_dot` itself; when
// `out` is null, the caller supplies `row_dot` as before. The stand-in returns
// without launching anything.
void LaunchHopperAttentionBackward(const AttentionParams& params,
                                   const ComputeType* q, const ComputeType* k,
                                   const ComputeType* v, const float* stats,
                                   const ComputeType* dout,
                                   const float* row_dot, ComputeType* dq,
                                   ComputeType* dk, ComputeType* dv,
                                   const ComputeType* out = nullptr);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_ATTENTION_HOPPER_H_
