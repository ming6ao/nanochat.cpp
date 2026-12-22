// The gate of the warpgroup body's judge.
//
// `JudgeWgmma` states the conditions a call must hold and the refusal names,
// and it is precision free and device free, so every one of them is checkable
// with no GPU. That matters for the two the device gate cannot reach: a call
// the judge refuses stops the host, so a case that reached a GPU would end the
// run instead of failing a check.
//
// This file holds the refusal side. `dispatch_test` holds the accept side: it
// states that the body takes every Linear row of the closed list, which is what
// keeps cuBLAS off those calls.
//
// The rule is also what the benchmark reads before it spends GPU time on a
// row, and what `bench_shapes` prunes its measurement rows with, so a rule
// change shows up here and not in a sweep.
//
// CPU only: no device, no driver, no toolkit.

#include <cstdio>
#include <string>

#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/kernels/muon_gemm_shape.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "tests/test_main.h"

namespace {

using nanochat::GemmParams;
using nanochat::kernels::IsSmallDecodeGemm;
using nanochat::kernels::JudgeWgmma;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;
using nanochat::kernels::WgmmaRefusal;
using nanochat::kernels::WgmmaRefusalName;

void Expect(bool condition, const std::string& what, const char* case_name) {
  EXPECT_TRUE(condition) << what << " (" << case_name << ")";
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

// The forms the build instantiates, and the store type each one pairs with. A
// call of one of them at its own store type is served.
TEST(GemmShapeTest, TheThreeFormsHold) {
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

  // The same orientation at a bf16 store, which the attention backward's two
  // gradient products state.
  Expect(Judge(ResolveGemm(WeightGradient(), /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "the attention-gradient form is served", kCase);
}

// A form the build does not hold: the two flags and the store type state which
// of the four bodies the call asks for, so a pair outside those four is a
// refusal and not a slow answer.
TEST(GemmShapeTest, TheFormIsRefused) {
  const char* kCase = "a form outside the four";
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

// A batch above one: the body maps the batch as its third axis, so the call is
// served when every plane stride sits on the boundary the copy engine states.
// A plane stride off that boundary is the only thing a batch can break.
TEST(GemmShapeTest, TheBatchIsServed) {
  const char* kCase = "a batch above one";
  GemmParams batched = Forward();
  batched.batch_count = 40;
  Expect(Judge(ResolveGemm(batched, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "a dense batch of forty is served", kCase);

  // The explicit form the Muon step states: the plane strides are its own, and
  // they are the caller's and not the dense inference.
  GemmParams stated = Forward();
  stated.batch_count = 40;
  stated.stride_a = 1280 * 1280;
  stated.stride_b = 1280 * 1280;
  stated.stride_c = 1280 * 1280;
  Expect(
      Judge(ResolveGemm(stated, /*fp32_c=*/false), true) == WgmmaRefusal::kNone,
      "a batch of stated plane strides is served", kCase);

  // One plane stride off the boundary, which the driver's map refuses too.
  GemmParams ragged = Forward();
  ragged.batch_count = 40;
  ragged.stride_a = 1279;
  Expect(Judge(ResolveGemm(ragged, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kStride,
         "a plane stride off the boundary is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kStride)) == "stride",
         "the stride refusal names itself", kCase);
}

// The two extent rules: the epilogue writes whole tiles and the instruction
// takes whole k atoms, so a partial tile row or a partial k atom is refused.
TEST(GemmShapeTest, TheTileIsRefused) {
  const char* kCase = "a ragged extent";
  // The rows are free: the output's map clamps the store at the row extent, so
  // a partial tile computes every row and writes the ones the output holds. A
  // decoding step is the reason, and it states a handful of rows.
  GemmParams ragged_m = Forward();
  ragged_m.m = 1000;
  Expect(Judge(ResolveGemm(ragged_m, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "a row count off the tile is served", kCase);
  GemmParams one_row = Forward();
  one_row.m = 1;
  Expect(Judge(ResolveGemm(one_row, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kNone,
         "a single row is served", kCase);

  // The contraction axis is not free: the instruction consumes whole atoms and
  // a staged slice is a whole number of them.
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
TEST(GemmShapeTest, TheBoundaryIsRefused) {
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
TEST(GemmShapeTest, TheDeviceIsRefused) {
  const char* kCase = "a device below the floor";
  Expect(Judge(ResolveGemm(Forward(), /*fp32_c=*/false), /*device_ok=*/false) ==
             WgmmaRefusal::kDevice,
         "a GPU below sm_90a is refused", kCase);
  Expect(std::string(WgmmaRefusalName(WgmmaRefusal::kDevice)) == "device",
         "the device refusal names itself", kCase);
}

// The order the judge tests its conditions in, which decides the name a call
// with two defects prints. The benchmark's refusal column and the stop's line
// both read one name, so a reordering is a change a reader sees. The order is
// the stated one: callable, form, batch, extent, boundary, pointer, device.
TEST(GemmShapeTest, TheOrderOfTheConditions) {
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

  // A form the build does not hold answers before the plane stride.
  GemmParams wrong_form = Forward();
  wrong_form.batch_count = 4;
  Expect(Judge(ResolveGemm(wrong_form, /*fp32_c=*/true), false) ==
             WgmmaRefusal::kForm,
         "the form answers before the plane stride", kCase);

  // The contraction axis answers before the plane stride.
  GemmParams batched = Forward();
  batched.batch_count = 4;
  batched.k = 1000;
  batched.stride_a = 1279;
  Expect(Judge(ResolveGemm(batched, /*fp32_c=*/false), false) ==
             WgmmaRefusal::kTile,
         "the contraction axis answers before the plane stride", kCase);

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

// The small-batch decode predicate: a dense forward product at most thirty-two
// rows takes the dedicated kernel, and every other form keeps the tile.
TEST(GemmShapeTest, TheSmallDecodePredicate) {
  const char* kCase = "the small decode predicate";
  GemmParams decode = Forward();
  decode.m = 16;
  Expect(IsSmallDecodeGemm(ResolveGemm(decode, /*fp32_c=*/false)),
         "sixteen rows take the decode kernel", kCase);
  GemmParams one = decode;
  one.m = 1;
  Expect(IsSmallDecodeGemm(ResolveGemm(one, /*fp32_c=*/false)),
         "one row takes the decode kernel", kCase);
  GemmParams limit = decode;
  limit.m = nanochat::kernels::kSmallDecodeMaxRows;
  Expect(IsSmallDecodeGemm(ResolveGemm(limit, /*fp32_c=*/false)),
         "the row limit takes the decode kernel", kCase);
  GemmParams over = decode;
  over.m = nanochat::kernels::kSmallDecodeMaxRows + 1;
  Expect(!IsSmallDecodeGemm(ResolveGemm(over, /*fp32_c=*/false)),
         "one row past the limit keeps the tile", kCase);
  Expect(!IsSmallDecodeGemm(ResolveGemm(decode, /*fp32_c=*/true)),
         "an fp32 store keeps the tile", kCase);
  GemmParams batched = decode;
  batched.batch_count = 2;
  Expect(!IsSmallDecodeGemm(ResolveGemm(batched, /*fp32_c=*/false)),
         "a batch keeps the tile", kCase);
  GemmParams dgrad = decode;
  dgrad.transpose_b = false;
  Expect(!IsSmallDecodeGemm(ResolveGemm(dgrad, /*fp32_c=*/false)),
         "the input-gradient form keeps the tile", kCase);
  GemmParams wgrad = decode;
  wgrad.transpose_a = true;
  wgrad.transpose_b = false;
  Expect(!IsSmallDecodeGemm(ResolveGemm(wgrad, /*fp32_c=*/true)),
         "the weight-gradient form keeps the tile", kCase);
  GemmParams narrow = decode;
  narrow.lda = 7;
  Expect(!IsSmallDecodeGemm(ResolveGemm(narrow, /*fp32_c=*/false)),
         "a leading dimension below k keeps the tile", kCase);
  GemmParams wide = decode;
  wide.n = nanochat::kernels::kSmallDecodeMaxExtent + 1;
  Expect(!IsSmallDecodeGemm(ResolveGemm(wide, /*fp32_c=*/false)),
         "an output above the small width keeps the tile", kCase);
  GemmParams deep = decode;
  deep.k = nanochat::kernels::kSmallDecodeMaxExtent + 8;
  Expect(!IsSmallDecodeGemm(ResolveGemm(deep, /*fp32_c=*/false)),
         "a contraction above the small depth keeps the tile", kCase);
}

TEST(GemmShapeTest, TheValueGateProductsAreLayoutRefusals) {
  const char* kCase = "the value gate is a layout refusal";
  const nanochat::GemmParams square =
      nanochat::kernels::muon_shape::SquareGemm(5, 12, 10);
  const nanochat::GemmParams square_square =
      nanochat::kernels::muon_shape::SquareSquareGemm(5, 12, 10);
  const nanochat::GemmParams apply =
      nanochat::kernels::muon_shape::ApplyGemm(5, 12, 10);
  for (const GemmParams& params : {square, square_square, apply}) {
    const WgmmaRefusal refusal =
        Judge(ResolveGemm(params, /*fp32_c=*/false), true);
    Expect(refusal == WgmmaRefusal::kTile || refusal == WgmmaRefusal::kStride,
           std::string("a layout refusal, not form or device: ") +
               WgmmaRefusalName(refusal),
           kCase);
  }
  // The value gate's square product fails the contraction atom first; its
  // leading dimensions also fail the stride condition.
  Expect(
      Judge(ResolveGemm(square, /*fp32_c=*/false), true) == WgmmaRefusal::kTile,
      "the value gate square fails the atom", kCase);

  // A k that clears the atom but a leading dimension off the sixteen-byte
  // boundary is the stride refusal, the other layout class the small product
  // serves.
  GemmParams unaligned = Forward();
  unaligned.m = 5;
  unaligned.n = 5;
  unaligned.k = 16;
  unaligned.lda = 12;
  unaligned.ldb = 16;
  unaligned.ldc = 8;
  Expect(Judge(ResolveGemm(unaligned, /*fp32_c=*/false), true) ==
             WgmmaRefusal::kStride,
         "an unaligned leading dimension is a stride refusal", kCase);
}

TEST(GemmShapeTest, Harness) { std::printf("gemm_shape: ok\n"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
