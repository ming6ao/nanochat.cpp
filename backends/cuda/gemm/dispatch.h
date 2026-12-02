#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_

// The benchmark manifest of the GEMM rows, and the arm switch a measurement
// names.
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
// There is no arm switch and no arm to name: the hand body is the one path, so
// a row states a rate and not a comparison.

#include <string>

#include "backends/cuda/gemm/gemm_shape.h"

namespace nanochat {
namespace kernels {

// The rows of the closed list, in table order. One row per shape, each with the
// name the benchmark reports and the key it matches.
int GemmRowCount();
const char* GemmRowName(int index);
const ResolvedGemm& GemmRowGemm(int index);

// True when this call is one of the Muon family's products over a batch: the
// square, the square of the square, or the apply product of one of the five
// groups, at that group's own batch count. The seam reads it to decide whether
// the hand body serves a batched call, which it does unconditionally.
bool GemmServesBatchedProduct(const ResolvedGemm& gemm);

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_DISPATCH_H_
