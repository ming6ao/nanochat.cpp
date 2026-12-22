// The small-group Polar Express loop: one block per matrix, all iterations in
// one launch.
//
// The multi-launch path runs three batched products and two elementwise passes
// for every iteration. A matrix of the value-gate group is five by twelve, so
// the whole loop fits in a few hundred bytes of shared memory and the launch
// cost is the whole cost. Each block copies its matrix into shared memory,
// runs every iteration where it lies, and writes the matrix back once.
//
// The arithmetic matches the multi-launch path. A product accumulates in
// `double` in increasing index order, casts the sum to float, and stores it
// through `ComputeType`. The `b` combination reads the rounded `A` and `A A`
// values in float and stores through `ComputeType`. The final combination
// rounds through `ComputeType` as the separate elementwise pass does.

#include "backends/cuda/kernels/muon_small_loop.h"

#include <cstdint>

#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/device_utils.cuh"

namespace nanochat {
namespace kernels {
namespace {

using cuda_kernels::AsFloatDev;
using cuda_kernels::ToComputeDev;

// The largest matrix one block serves. The value-gate group is five by twelve,
// which is sixty elements; every test shape of the family is smaller.
constexpr int kMaxMatrixElements = 60;
constexpr int kThreads = 64;

// Polar Express coefficients, kept in sync with muon.cu and the CPU reference.
constexpr float kPolarCoeffs[5][3] = {
    {8.156554524902461f, -22.48329292557795f, 15.878769915207462f},
    {4.042929935166739f, -2.808917465908714f, 0.5000178451051316f},
    {3.8916678022926607f, -2.772484153217685f, 0.5060648178503393f},
    {3.285753657755655f, -2.3681294933425376f, 0.46449024233003106f},
    {2.3465413258596377f, -1.7097828382687081f, 0.42323551169305323f},
};

struct SmallLoopPlan {
  int rows;
  int cols;
  int min_dim;
  int ns_steps;
  bool tall;
  float coeffs[5][3];
};

__device__ __forceinline__ float ToFloat(ComputeType value) {
  return AsFloatDev(value);
}

__global__ void MuonSmallLoopKernel(SmallLoopPlan plan,
                                    ComputeType* __restrict__ x) {
  __shared__ ComputeType storage[4 * kMaxMatrixElements];
  ComputeType* sx = storage;
  ComputeType* sa = sx + kMaxMatrixElements;
  ComputeType* sb = sa + kMaxMatrixElements;
  ComputeType* sprod = sb + kMaxMatrixElements;

  const int p = blockIdx.x;
  const int rows = plan.rows;
  const int cols = plan.cols;
  const int min_dim = plan.min_dim;
  const long long mat = static_cast<long long>(rows) * cols;
  const long long min_sq = static_cast<long long>(min_dim) * min_dim;
  ComputeType* xm = x + static_cast<long long>(p) * mat;
  const int tid = threadIdx.x;

  for (long long i = tid; i < mat; i += blockDim.x) sx[i] = xm[i];
  __syncthreads();

  for (int it = 0; it < plan.ns_steps; ++it) {
    const float ca = plan.coeffs[it][0];
    const float cb = plan.coeffs[it][1];
    const float cc = plan.coeffs[it][2];

    // A = X^T X (tall) or X X^T (wide).
    for (long long index = tid; index < min_sq; index += blockDim.x) {
      const int i = static_cast<int>(index / min_dim);
      const int j =
          static_cast<int>(index - static_cast<long long>(i) * min_dim);
      double sum = 0.0;
      if (plan.tall) {
        for (int r = 0; r < rows; ++r) {
          sum += static_cast<double>(ToFloat(sx[r * cols + i])) *
                 static_cast<double>(ToFloat(sx[r * cols + j]));
        }
      } else {
        for (int c = 0; c < cols; ++c) {
          sum += static_cast<double>(ToFloat(sx[i * cols + c])) *
                 static_cast<double>(ToFloat(sx[j * cols + c]));
        }
      }
      sa[index] = ToComputeDev(static_cast<float>(sum));
    }
    __syncthreads();

    // b = cb * A + cc * (A A), with `A A` rounded through ComputeType first.
    for (long long index = tid; index < min_sq; index += blockDim.x) {
      const int i = static_cast<int>(index / min_dim);
      const int j =
          static_cast<int>(index - static_cast<long long>(i) * min_dim);
      double sum = 0.0;
      for (int l = 0; l < min_dim; ++l) {
        sum += static_cast<double>(ToFloat(sa[i * min_dim + l])) *
               static_cast<double>(ToFloat(sa[l * min_dim + j]));
      }
      const ComputeType a2 = ToComputeDev(static_cast<float>(sum));
      sb[index] = ToComputeDev(cb * ToFloat(sa[index]) + cc * ToFloat(a2));
    }
    __syncthreads();

    // prod = X B (tall) or B X (wide).
    for (long long index = tid; index < mat; index += blockDim.x) {
      const int r = static_cast<int>(index / cols);
      const int c = static_cast<int>(index - static_cast<long long>(r) * cols);
      double sum = 0.0;
      if (plan.tall) {
        for (int i = 0; i < cols; ++i) {
          sum += static_cast<double>(ToFloat(sx[r * cols + i])) *
                 static_cast<double>(ToFloat(sb[i * cols + c]));
        }
      } else {
        for (int i = 0; i < rows; ++i) {
          sum += static_cast<double>(ToFloat(sb[r * rows + i])) *
                 static_cast<double>(ToFloat(sx[i * cols + c]));
        }
      }
      sprod[index] = ToComputeDev(static_cast<float>(sum));
    }
    __syncthreads();

    // x = ca * x + prod.
    for (long long index = tid; index < mat; index += blockDim.x) {
      sx[index] = ToComputeDev(ca * ToFloat(sx[index]) + ToFloat(sprod[index]));
    }
    __syncthreads();
  }

  for (long long i = tid; i < mat; i += blockDim.x) xm[i] = sx[i];
}

}  // namespace

bool MuonSmallLoopSelected(int rows, int cols) {
  return rows > 0 && cols > 0 &&
         static_cast<long long>(rows) * cols <= kMaxMatrixElements;
}

void MuonSmallLoopUpdate(const MuonParams& params, ComputeType* x) {
  if (x == nullptr) return;
  const int num_params = params.num_params > 0 ? params.num_params : 1;
  const int rows = params.rows;
  const int cols = params.cols;
  if (num_params <= 0 || rows <= 0 || cols <= 0) return;
  if (!MuonSmallLoopSelected(rows, cols)) return;
  const int ns_steps =
      params.ns_steps < 0 ? 0 : (params.ns_steps > 5 ? 5 : params.ns_steps);
  if (ns_steps <= 0) return;

  SmallLoopPlan plan{};
  plan.rows = rows;
  plan.cols = cols;
  plan.min_dim = rows < cols ? rows : cols;
  plan.ns_steps = ns_steps;
  plan.tall = rows > cols;
  for (int it = 0; it < ns_steps; ++it) {
    for (int c = 0; c < 3; ++c) plan.coeffs[it][c] = kPolarCoeffs[it][c];
  }
  for (int it = ns_steps; it < 5; ++it) {
    plan.coeffs[it][0] = 0.0f;
    plan.coeffs[it][1] = 0.0f;
    plan.coeffs[it][2] = 0.0f;
  }
  cuda_backend::Launch(MuonSmallLoopKernel, dim3(num_params), dim3(kThreads), 0,
                       plan, x);
}

}  // namespace kernels
}  // namespace nanochat
