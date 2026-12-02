#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_SHAPE_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_SHAPE_H_

// The three GEMM shapes of one Polar Express iteration, for a group of
// `num_params` matrices of `rows` by `cols` (section The Muon step).
//
// `muon.cu` issues these three and the hand GEMM's shape table reads the same
// three, so the two cannot drift. Tall (`rows > cols`) is `A = X^T X` and
// `prod = X B`; wide is `A = X X^T` and `prod = B X`.
//
// Header-only and precision free: they fill `GemmParams`, and the seam settles
// the leading dimensions and the strides.

#include <cstdint>

#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {
namespace muon_shape {

//: One Muon group of the twenty-layer profile: a stacked set of `rows` by
//: `cols` matrices, `batch` of them. The list lives here because two readers
//: need the same five: the GEMM benchmark's closed list, and the rule that
//: decides whether the hand body serves a product with a batch.
struct PolarGroup {
  const char* name;
  int rows;
  int cols;
  int batch;
};

//: The five groups of the twenty-layer profile. `muon_benchmark` derives its
//: own rows from a profile instead, so it names the same shapes by another
//: route and this list is the model's.
inline constexpr PolarGroup kPolarGroups[] = {
    {"5x12", 5, 12, 10},           {"640x1280", 640, 1280, 40},
    {"1280x1280", 1280, 1280, 40}, {"1280x5120", 1280, 5120, 20},
    {"5120x1280", 5120, 1280, 20},
};

inline constexpr int kPolarGroupCount =
    sizeof(kPolarGroups) / sizeof(kPolarGroups[0]);

// The smaller extent, and the element counts both layouts are built from.
inline int MinDim(int rows, int cols) { return rows < cols ? rows : cols; }

inline std::int64_t MatElements(int rows, int cols) {
  return static_cast<std::int64_t>(rows) * cols;
}

inline std::int64_t MinSquare(int rows, int cols) {
  const std::int64_t min_dim = MinDim(rows, cols);
  return min_dim * min_dim;
}

// `A = X^T X` (tall) or `A = X X^T` (wide): `min_dim` by `min_dim`, over the
// other extent.
inline GemmParams SquareGemm(int rows, int cols, int num_params) {
  const std::int64_t mat = MatElements(rows, cols);
  const std::int64_t min_sq = MinSquare(rows, cols);
  GemmParams params;
  params.batch_count = num_params;
  params.stride_a = mat;
  params.stride_b = mat;
  params.stride_c = min_sq;
  if (rows > cols) {
    params.m = cols;
    params.n = cols;
    params.k = rows;
    params.transpose_a = true;
  } else {
    params.m = rows;
    params.n = rows;
    params.k = cols;
    params.transpose_b = true;
  }
  return params;
}

// `A2 = A A`, over the `min_dim` by `min_dim` square, in place.
inline GemmParams SquareSquareGemm(int rows, int cols, int num_params) {
  const int min_dim = MinDim(rows, cols);
  const std::int64_t min_sq = MinSquare(rows, cols);
  GemmParams params;
  params.m = min_dim;
  params.n = min_dim;
  params.k = min_dim;
  params.batch_count = num_params;
  params.stride_a = min_sq;
  params.stride_b = min_sq;
  params.stride_c = min_sq;
  return params;
}

// `prod = X B` (tall) or `prod = B X` (wide): `rows` by `cols`. The caller
// passes the operands in the order the shape names: `(x, b)` for tall and
// `(b, x)` for wide.
inline GemmParams ApplyGemm(int rows, int cols, int num_params) {
  const std::int64_t mat = MatElements(rows, cols);
  const std::int64_t min_sq = MinSquare(rows, cols);
  GemmParams params;
  params.m = rows;
  params.n = cols;
  params.batch_count = num_params;
  params.stride_c = mat;
  if (rows > cols) {
    params.k = cols;
    params.stride_a = mat;
    params.stride_b = min_sq;
  } else {
    params.k = rows;
    params.stride_a = min_sq;
    params.stride_b = mat;
  }
  return params;
}

//: True when two calls name the same product. The scalars, the leading
//: dimensions, and the strides are excluded, because a product is named by its
//: extents and its transpose flags: `muon_shape` fills the rest.
inline bool SameProduct(const GemmParams& a, const GemmParams& b) {
  return a.m == b.m && a.n == b.n && a.k == b.k &&
         a.transpose_a == b.transpose_a && a.transpose_b == b.transpose_b;
}

//: True when `params` is one of the three products of one of the groups, at
//: that group's own batch count. This is the rule the seam reads to decide
//: whether the hand body serves a batched call, so it states the products by
//: building them and not by repeating the algebra here. The batch is part of
//: the match: `SameProduct` names a product by its extents, and the group also
//: states how many of them one call carries.
inline bool IsGroupProduct(const GemmParams& params) {
  for (const PolarGroup& group : kPolarGroups) {
    if (params.batch_count != group.batch) continue;
    if (SameProduct(params, SquareGemm(group.rows, group.cols, group.batch)) ||
        SameProduct(params,
                    SquareSquareGemm(group.rows, group.cols, group.batch)) ||
        SameProduct(params, ApplyGemm(group.rows, group.cols, group.batch))) {
      return true;
    }
  }
  return false;
}

}  // namespace muon_shape
}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_MUON_GEMM_SHAPE_H_
