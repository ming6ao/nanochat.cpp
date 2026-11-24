// The gate of the warpgroup body's judge (docs/kernels.md Part 3 section 4).
//
// `JudgeWgmma` states the eight conditions a call must hold and six refusal
// names, and it is precision free and device free, so every one of them is
// checkable with no card. That matters for the two the device gate cannot
// reach: a call the judge refuses stops the host, so a case that reached a card
// would end the run instead of failing a check.
//
// This file holds the refusal side. `dispatch_test` holds the accept side: it
// states that the body takes every Linear row of the closed list, which is what
// keeps cuBLAS off those calls.
//
// The rule is also what the benchmark reads before it spends card time on a
// row, and what `bench_shapes` prunes its measurement rows with, so a rule
// change shows up here and not in a sweep.
//
// CPU only: no device, no driver, no toolkit.

#include <cstdint>
#include <cstdio>
#include <string>

#include "backends/cuda/gemm/gemm_shape.h"
#include "nanochat/kernels.h"

namespace {

using nanochat::GemmParams;
using nanochat::kernels::JudgeWgmma;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;
using nanochat::kernels::WgmmaRefusal;
using nanochat::kernels::WgmmaRefusalName;

int g_failures = 0;

void Expect(bool condition, const std::string& what, const char* case_name) {
  if (condition) return;
  std::fprintf(stderr, "FAIL: %s (%s)\n", what.c_str(), case_name);
  ++g_failures;
}

// One aligned block stands for the three pointers: the judge reads them only
// for their sixteen-byte alignment.
alignas(64) char g_storage[64];

const void* AlignedA() { return g_storage; }
const void* AlignedB() { return g_storage; }
void* AlignedC() { return g_storage; }

// The forward form of one Linear call: A stored m by k, B stored n by k, and
// bf16 C. Every case below starts from a call the body takes and breaks one
// condition of it.
GemmParams Forward() {
  GemmParams params;
  params.m = 1280;
  params.n = 1280;
  params.k = 1280;
  params.alpha = 1.0f;
  params.beta = 0.0f;
  params.transpose_b = true;
  return params;
}

// The weight-gradient form: A stored k by m, B stored k by n, fp32 C.
GemmParams WeightGradient() {
  GemmParams params;
  params.m = 1280;
  params.n = 1280;
  params.k = 1280;
  params.alpha = 1.0f;
  params.beta = 1.0f;
  params.transpose_a = true;
  return params;
}

WgmmaRefusal Judge(const ResolvedGemm& gemm, bool device_ok) {
  return JudgeWgmma(gemm, AlignedA(), AlignedB(), AlignedC(), device_ok);
}

// The three forms the build instantiates, and the store type each one pairs
// with. A call of one of them at its own store type is served.
void CheckTheThreeFormsHold() {
  const char* kCase = "the three forms hold";
  Expect(Judge(ResolveGemm(Forward(), /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "the forward form is served", kCase);

  GemmParams dgrad = Forward();
  dgrad.transpose_b = false;
  Expect(
      Judge(ResolveGemm(dgrad, /*fp32_c=*/false), true) == WgmmaRefusal::kNone,
      "the input-gradient form is served", kCase);

  Expect(Judge(ResolveGemm(WeightGradient(), /*fp32_c=*/true), true) ==
             WgmmaRefusal::kNone,
         "the weight-gradient form is served", kCase);
}

// A form the build does not hold: the two flags and the store type state which
// of the three bodies the call asks for, so a pair outside those three is a
// refusal and not a slow answer.
void CheckTheFormIsRefused() {
  const char* kCase = "a form outside the three";
  // The weight-gradient orientation at a bf16 store: that body writes fp32.
  Expect(Judge(ResolveGemm(WeightGradient(), /*fp32_c=*/false), true) ==
             WgmmaRefusal::kForm,
         "the tn orientation at bf16 C is refused", kCase);

  // The forward orientation at an fp32 store, which is the pair the benchmark's
  // `form:fp32-c` row used to state.
  Expect(Judge(ResolveGemm(Forward(), /*fp32_c=*/true), true) ==
             WgmmaRefusal::kForm,
         "the nt orientation at fp32 C is refused", kCase);

  // Both operands transposed: no body states it.
  GemmParams transposed = Forward();
  transposed.transpose_a = true;
  Expect(Judge(ResolveGemm(transposed, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kForm,
         "both operands transposed is refused", kCase);

  // The name the stop and the benchmark print for it.
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kForm)) == "form",
         "the form refusal names itself", kCase);
}

// A batch above one: the body maps one problem and holds no slice base.
void CheckTheBatchIsRefused() {
  const char* kCase = "a batch above one";
  GemmParams batched = Forward();
  batched.batch_count = 40;
  Expect(Judge(ResolveGemm(batched, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kBatch,
         "a batch of forty is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kBatch)) == "batch",
         "the batch refusal names itself", kCase);
}

// The two extent rules: the epilogue writes whole tiles and the instruction
// takes whole k atoms, so a partial tile row or a partial k atom is refused.
void CheckTheTileIsRefused() {
  const char* kCase = "a ragged extent";
  GemmParams ragged_m = Forward();
  ragged_m.m = 1000;
  Expect(Judge(ResolveGemm(ragged_m, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kTile,
         "a row count off the tile is refused", kCase);

  GemmParams ragged_k = Forward();
  ragged_k.k = 1000;
  Expect(Judge(ResolveGemm(ragged_k, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kTile,
         "a contraction axis off the atom is refused", kCase);

  // The columns are free: the last tile computes extra columns and the bulk
  // store clamps them.
  GemmParams ragged_n = Forward();
  ragged_n.n = 1000;
  Expect(Judge(ResolveGemm(ragged_n, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "a column count off the tile is served", kCase);

  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kTile)) == "tile",
         "the tile refusal names itself", kCase);
}

// The sixteen-byte boundary of the copy engine, at the leading dimensions and
// at the pointers.
void CheckTheBoundaryIsRefused() {
  const char* kCase = "a boundary off sixteen bytes";
  GemmParams off_lda = Forward();
  off_lda.lda = 1281;
  Expect(Judge(ResolveGemm(off_lda, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kStride,
         "a leading dimension off the boundary is refused", kCase);

  GemmParams off_ldc = Forward();
  off_ldc.ldc = 1279;
  Expect(Judge(ResolveGemm(off_ldc, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kStride,
         "an output leading dimension off the boundary is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kStride)) == "stride",
         "the stride refusal names itself", kCase);

  const ResolvedGemm gemm = ResolveGemm(Forward(), /*fp32_c=*/false);
  const void* off = g_storage + 1;
  Expect(JudgeWgmma(gemm, off, AlignedB(), AlignedC(), true) ==
             WgmmaRefusal::kPointer,
         "an operand pointer off the boundary is refused", kCase);
  Expect(JudgeWgmma(gemm, AlignedA(), AlignedB(), off, true) ==
             WgmmaRefusal::kPointer,
         "an output pointer off the boundary is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kPointer)) == "pointer",
         "the pointer refusal names itself", kCase);
}

// The device floor, which the caller reads from the driver and the judge takes
// as an argument, so the rule stays device free.
void CheckTheDeviceIsRefused() {
  const char* kCase = "a device below the floor";
  Expect(Judge(ResolveGemm(Forward(), /*fp32_c=*/false), /*device_ok=*/false) ==
             WgmmaRefusal::kDevice,
         "a card below sm_90a is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kDevice)) == "device",
         "the device refusal names itself", kCase);
}

// The order the judge tests its conditions in, which decides the name a call
// with two defects prints. The benchmark's refusal column and the stop's line
// both read one name, so a reordering is a change a reader sees. The order is
// the stated one: callable, form, batch, extent, boundary, pointer, device.
void CheckTheOrderOfTheConditions() {
  const char* kCase = "the order of the conditions";
  // An empty extent is a tile refusal, and it answers before every other
  // condition.
  GemmParams empty = WeightGradient();
  empty.m = 0;
  empty.batch_count = 4;
  empty.lda = 1279;
  Expect(
      Judge(ResolveGemm(empty, /*fp32_c=*/true), false) == WgmmaRefusal::kTile,
      "an empty extent is a tile refusal and answers first", kCase);

  // A form the build does not hold answers before the batch.
  GemmParams wrong_form = Forward();
  wrong_form.batch_count = 4;
  Expect(Judge(ResolveGemm(wrong_form, /*fp32_c=*/true), false) ==
             WgmmaRefusal::kForm,
         "the form answers before the batch", kCase);

  // The batch answers before the extent.
  GemmParams batched = Forward();
  batched.batch_count = 4;
  batched.m = 1000;
  Expect(Judge(ResolveGemm(batched, /*fp32_c=*/false), false) ==
             WgmmaRefusal::kBatch,
         "the batch answers before the extent", kCase);

  // The extent answers before the boundary.
  GemmParams ragged = Forward();
  ragged.k = 1000;
  ragged.lda = 1279;
  Expect(
      Judge(ResolveGemm(ragged, /*fp32_c=*/false), true) == WgmmaRefusal::kTile,
      "the extent answers before the boundary", kCase);

  // The boundary answers before the device, because the rule reads the shape
  // first and the caller supplies the device answer last.
  GemmParams stride = Forward();
  stride.lda = 1279;
  Expect(Judge(ResolveGemm(stride, /*fp32_c=*/false), false) ==
             WgmmaRefusal::kStride,
         "the stride answers before the device", kCase);

  // The pointer answers before the device.
  const ResolvedGemm ok = ResolveGemm(Forward(), /*fp32_c=*/false);
  const void* off = g_storage + 1;
  Expect(JudgeWgmma(ok, off, AlignedB(), AlignedC(), false) ==
             WgmmaRefusal::kPointer,
         "the pointer answers before the device", kCase);
}

}  // namespace

int main() {
  CheckTheThreeFormsHold();
  CheckTheFormIsRefused();
  CheckTheBatchIsRefused();
  CheckTheTileIsRefused();
  CheckTheBoundaryIsRefused();
  CheckTheDeviceIsRefused();
  CheckTheOrderOfTheConditions();

  if (g_failures != 0) {
    std::fprintf(stderr, "gemm_shape: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("gemm_shape: ok\n");
  return 0;
}
