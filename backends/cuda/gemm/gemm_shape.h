#ifndef NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_SHAPE_H_
#define NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_SHAPE_H_

// The resolved form of one GEMM call, and the rule that decides whether the
// warpgroup body serves it.
//
// `ResolveGemm` settles every default the seam allows, by the same rules
// `GemmImpl` in `backends/cuda/gemm.cu` applies. One function serves the shape
// table, the launcher, and the kernel argument, so the three cannot disagree.
//
// Precision free: the struct holds extents, strides, flags, and the two
// scalars, and no element type. A host test can therefore check the rule.

#include <cstdint>
#include <cstdio>
#include <string>

#include "backends/cuda/gemm/wgmma_tile.h"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

struct ResolvedGemm {
  int m = 0;
  int n = 0;
  int k = 0;
  int batch_count = 1;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  std::int64_t stride_a = 0;
  std::int64_t stride_b = 0;
  std::int64_t stride_c = 0;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool transpose_a = false;
  bool transpose_b = false;
  // True when C is stored as fp32, which is the weight-gradient form. It is
  // part of the shape, because it selects the store path.
  bool fp32_c = false;
};

// `params` with every leading dimension and stride settled. `fp32_c` states the
// store type of the call.
inline ResolvedGemm ResolveGemm(const GemmParams& params, bool fp32_c) {
  ResolvedGemm gemm;
  gemm.m = params.m;
  gemm.n = params.n;
  gemm.k = params.k;
  gemm.batch_count = params.batch_count;
  gemm.transpose_a = params.transpose_a;
  gemm.transpose_b = params.transpose_b;
  gemm.alpha = params.alpha;
  gemm.beta = params.beta;
  gemm.fp32_c = fp32_c;
  gemm.lda =
      params.lda > 0 ? params.lda : (params.transpose_a ? params.m : params.k);
  gemm.ldb =
      params.ldb > 0 ? params.ldb : (params.transpose_b ? params.k : params.n);
  gemm.ldc = params.ldc > 0 ? params.ldc : params.n;
  const int rows_a = params.transpose_a ? params.k : params.m;
  const int rows_b = params.transpose_b ? params.n : params.k;
  gemm.stride_a = params.stride_a != 0
                      ? params.stride_a
                      : static_cast<std::int64_t>(rows_a) * gemm.lda;
  gemm.stride_b = params.stride_b != 0
                      ? params.stride_b
                      : static_cast<std::int64_t>(rows_b) * gemm.ldb;
  gemm.stride_c = params.stride_c != 0
                      ? params.stride_c
                      : static_cast<std::int64_t>(params.m) * gemm.ldc;
  return gemm;
}

// True when this call has an extent at all. Every path refuses an empty extent
// and nothing else here: which shapes are *fast enough* is each path's rule.
inline bool IsCallableGemm(const ResolvedGemm& gemm) {
  return gemm.m > 0 && gemm.n > 0 && gemm.k > 0 && gemm.batch_count > 0;
}

// The row limit of the dedicated small-batch decode kernel. A decode column
// holds a handful of rows, so the warpgroup tile wastes most of its row extent
// and its contraction split pays an extra reduction pass. This kernel streams
// one weight row once and needs no partial plane.
inline constexpr int kSmallDecodeMaxRows = 32;

// The width limit of the dedicated kernel. A wider output or a deeper
// contraction has enough work for the warpgroup tile, whose tensor cores beat
// the scalar decode kernel there.
inline constexpr int kSmallDecodeMaxExtent = 2048;

// True when the small-batch decode kernel serves this call. The kernel is a
// dense forward product: A stored m by k, B stored n by k, bf16 output, one
// plane, and at most `kSmallDecodeMaxRows` rows. Leading dimensions must cover
// the logical extents the kernel indexes.
inline bool IsSmallDecodeGemm(const ResolvedGemm& gemm) {
  constexpr int kVector = 16 / static_cast<int>(sizeof(ComputeType));
  return !gemm.fp32_c && !gemm.transpose_a && gemm.transpose_b &&
         gemm.batch_count == 1 && gemm.m > 0 && gemm.m <= kSmallDecodeMaxRows &&
         gemm.n > 0 && gemm.n <= kSmallDecodeMaxExtent && gemm.k > 0 &&
         gemm.k <= kSmallDecodeMaxExtent && gemm.lda >= gemm.k &&
         gemm.ldb >= gemm.k && gemm.ldc >= gemm.n && gemm.lda % kVector == 0 &&
         gemm.ldb % kVector == 0;
}

// The sixteen-byte boundary the warpgroup body's copy engine states, in bytes.
// The body stages both operands with the asynchronous copy and stores C with
// it, so every address it takes must sit on this boundary. A call that breaks
// one of those boundaries is not an error: cuBLAS keeps the call.
//
// These three helpers are precision free and device free, so `dispatch_test`
// checks the rule on the host. The device and architecture test lives in the
// launcher, because it needs the driver.
inline constexpr std::uintptr_t kAlignmentBytes = 16;

// True when a count of bf16 elements shares the boundary. The operands are bf16
// in both store forms, because the compute type is.
inline bool AlignedBf16(int elements) {
  return (static_cast<std::int64_t>(elements) * 2) %
             static_cast<std::int64_t>(kAlignmentBytes) ==
         0;
}

// True when a count of C elements shares the boundary. A weight gradient stores
// fp32, which needs four elements, and an activation stores bf16, which needs
// eight.
inline bool AlignedC(int elements, bool fp32_c) {
  const std::int64_t bytes = fp32_c ? 4 : 2;
  return (static_cast<std::int64_t>(elements) * bytes) %
             static_cast<std::int64_t>(kAlignmentBytes) ==
         0;
}

// True when a plane stride, in elements, shares the boundary. The copy engine's
// map states the distance between two planes in bytes, and the driver refuses a
// stride off this boundary, so a call that states one is not a call at all.
inline bool AlignedStride(std::int64_t elements, int bytes_per_element) {
  return (elements * bytes_per_element) %
             static_cast<std::int64_t>(kAlignmentBytes) ==
         0;
}

// True when a host or device address shares the boundary.
inline bool AlignedPointer(const void* pointer) {
  if (pointer == nullptr) return false;
  return reinterpret_cast<std::uintptr_t>(pointer) % kAlignmentBytes == 0;
}

// --- The warpgroup tile's own rule -----------
//
// The hand warpgroup tile is one schedule and three instantiations, and it is
// the answer the seam gives: a call the body cannot take stops at the host
// instead of falling back. So this rule is a judge and not a preference, and
// its names are what the stop prints.
//
// Seven conditions, five names. A pair of transpose flags the build does not
// instantiate and a store type that pairs with another form are one refusal,
// because both are the same question: which of the three bodies is this call.
//
// A batch above one is served and not refused. The body maps a third axis, so
// one map holds every plane of the batch and `blockIdx.z` names the plane. The
// seam already states `stride_a`, `stride_b`, and `stride_c`, so no caller
// moves its data to a stacked layout.

// One requirement the warpgroup tile states, in the order the rule tests them.
enum class WgmmaRefusal {
  kNone = 0,
  // A pair of transpose flags the build does not instantiate, or a store type
  // that belongs to another form.
  kForm,
  // `m` is not a whole number of the tile's rows, or `k` is not a whole number
  // of the instruction's atom.
  kTile,
  // A leading dimension, or the plane stride of a batch, off the sixteen-byte
  // boundary the copy engine states.
  kStride,
  // A pointer off the sixteen-byte boundary.
  kPointer,
  // A device below `sm_90a`, which is the instruction's floor.
  kDevice,
};

// `refusal` as the stop prints it, and as the benchmark's column spells it.
inline const char* WgmmaRefusalName(WgmmaRefusal refusal) {
  switch (refusal) {
    case WgmmaRefusal::kNone:
      return "none";
    case WgmmaRefusal::kForm:
      return "form";
    case WgmmaRefusal::kTile:
      return "tile";
    case WgmmaRefusal::kStride:
      return "stride";
    case WgmmaRefusal::kPointer:
      return "pointer";
    case WgmmaRefusal::kDevice:
      return "device";
  }
  return "none";
}

// The one answer a call the body cannot take gets: its shape, the condition
// that failed, and where to read what the body states. The launcher prints it
// and so does the seam, because the body computes the product or nothing does,
// so a refusal is a stop and it reads the same way whoever saw it first.
inline std::string WgmmaRefusalMessage(const ResolvedGemm& gemm,
                                       WgmmaRefusal refusal, bool fp32_c,
                                       int atom_k) {
  char buffer[1024];
  std::snprintf(buffer, sizeof(buffer),
                "fatal: the warpgroup GEMM tile cannot take "
                "m=%d n=%d k=%d batch=%d lda=%d ldb=%d ldc=%d%s%s%s: the "
                "condition that failed is %s.\n"
                "  it takes: a bf16 product at sm_90a, one of the three "
                "operand forms, any batch whose plane strides are on 16 bytes, "
                "any row count, k a "
                "multiple of %d, and every stride and pointer on 16 bytes.\n"
                "  see: backends/cuda/gemm/README.md for the form of each "
                "pass.\n",
                gemm.m, gemm.n, gemm.k, gemm.batch_count, gemm.lda, gemm.ldb,
                gemm.ldc, gemm.transpose_a ? " transpose_a" : "",
                gemm.transpose_b ? " transpose_b" : "", fp32_c ? " fp32_c" : "",
                WgmmaRefusalName(refusal), atom_k);
  return std::string(buffer);
}

// True when this call states one of the three operand forms the build
// instantiates, at the store type that form pairs with. The three are the
// model's three passes:
//
//   nt, bf16 C  A stored m by k and B stored n by k. The forward.
//   nn, bf16 C  A stored m by k and B stored k by n. The input gradient.
//   tn, either  A stored k by m and B stored k by n. The weight gradient at
//               fp32, and the attention backward's two gradients at bf16.
inline bool WgmmaFormHolds(const ResolvedGemm& gemm) {
  if (!gemm.transpose_a && gemm.transpose_b) return !gemm.fp32_c;
  if (!gemm.transpose_a && !gemm.transpose_b) return !gemm.fp32_c;
  // The mn-major pair, with either store. The model's weight gradient is the
  // fp32 one, and the attention backward's two gradient products are the bf16
  // one: `dK = dS^T Q` and `dV = P^T dO` contract over the query index with the
  // score matrix first, so the instruction transposes and no pass does.
  if (gemm.transpose_a && !gemm.transpose_b) return true;
  return false;
}

// The refusal that governs this call. `a`, `b`, and `c` are the call's own
// pointers, and `device_ok` is the device answer the caller read, because the
// judge is precision free and device free and this header holds no driver.
//
// A row count that is not a whole number of the tile's rows is served. The
// output's map clamps the store at the row extent, so a partial tile computes
// every row and writes the ones the output holds. That is the one extent rule
// this body relaxes, and the reason is a decoding step, which states a handful
// of rows. The contraction axis keeps its atom rule, because the instruction
// consumes whole atoms and a staged slice is a whole number of them.
inline WgmmaRefusal JudgeWgmma(const ResolvedGemm& gemm, const void* a,
                               const void* b, const void* c, bool device_ok) {
  if (!IsCallableGemm(gemm)) return WgmmaRefusal::kTile;
  if (!WgmmaFormHolds(gemm)) return WgmmaRefusal::kForm;
  if (gemm.k % wgmma_tile::kAtomK != 0) return WgmmaRefusal::kTile;
  if (!AlignedBf16(gemm.lda) || !AlignedBf16(gemm.ldb) ||
      !AlignedC(gemm.ldc, gemm.fp32_c)) {
    return WgmmaRefusal::kStride;
  }
  // The plane stride of a batch is the map's third axis, so it takes the same
  // boundary as a leading dimension. A batch of one never reads it.
  if (gemm.batch_count > 1 &&
      (!AlignedStride(gemm.stride_a, 2) || !AlignedStride(gemm.stride_b, 2) ||
       !AlignedStride(gemm.stride_c, gemm.fp32_c ? 4 : 2))) {
    return WgmmaRefusal::kStride;
  }
  if (!AlignedPointer(a) || !AlignedPointer(b) || !AlignedPointer(c)) {
    return WgmmaRefusal::kPointer;
  }
  if (!device_ok) return WgmmaRefusal::kDevice;
  return WgmmaRefusal::kNone;
}

// True when the warpgroup tile takes this call.
inline bool IsWgmmaCallable(const ResolvedGemm& gemm, const void* a,
                            const void* b, const void* c, bool device_ok) {
  return JudgeWgmma(gemm, a, b, c, device_ok) == WgmmaRefusal::kNone;
}

// True when two calls need the same tile schedule. The scalars are excluded: a
// shape is measured at one alpha and beta, and the tile applies any pair.
inline bool SameShape(const ResolvedGemm& a, const ResolvedGemm& b) {
  return a.m == b.m && a.n == b.n && a.k == b.k &&
         a.batch_count == b.batch_count && a.lda == b.lda && a.ldb == b.ldb &&
         a.ldc == b.ldc && a.stride_a == b.stride_a &&
         a.stride_b == b.stride_b && a.stride_c == b.stride_c &&
         a.transpose_a == b.transpose_a && a.transpose_b == b.transpose_b &&
         a.fp32_c == b.fp32_c;
}

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_GEMM_GEMM_SHAPE_H_
