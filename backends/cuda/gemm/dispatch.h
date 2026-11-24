#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_

// The benchmark manifest of the GEMM rows, and the arm switch a measurement
// names (docs/kernels.md Part 3 section 6).
//
// **The list is not a routing table.** A shipped run asks the warpgroup body's
// judge and never this list: a call of the body's class runs on the body, or it
// stops at the host with its shape and its condition. What the list states is
// the rows the benchmark measures, with the name each row reports and the shape
// it keys, so a report and a shape cannot drift.
//
// The held list is one row per shape of the closed sample: thirteen Muon rows
// and fifteen Linear rows. `GemmRowCount` states the count, and `dispatch_test`
// is the gate that it matches the call sites.
//
// `GemmTileMode` is the measurement switch. A process reads it from
// `NANOCHAT_GEMM_LIB`, and a gate passes it in directly. The two arms are the
// warpgroup body and cuBLAS.

#include <string>

#include "backends/cuda/gemm/gemm_shape.h"

namespace nanochat {
namespace kernels {

enum class GemmTileMode {
  // The shipped answer: the warpgroup body takes every call of its class, and
  // cuBLAS takes every other call.
  kAuto,
  // cuBLAS takes every call, for the other half of the same measurement.
  kCublas,
  // The hand warpgroup tile of `docs/kernels.md` Part 3 section 4 takes every
  // call its judge accepts, for its own A/B measurement against cuBLAS.
  kWgmma,
};

// `mode` as a report or a log line spells it.
const char* GemmTileModeName(GemmTileMode mode);

// The mode `NANOCHAT_GEMM_LIB` names: "wgmma", "cublas", or "auto" for anything
// else, including an unset variable.
GemmTileMode GemmTileModeFromEnv();

// The rows of the closed list, in table order. One row per shape, each with the
// name the benchmark reports and the key it matches.
int GemmRowCount();
const char* GemmRowName(int index);
const ResolvedGemm& GemmRowGemm(int index);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_
