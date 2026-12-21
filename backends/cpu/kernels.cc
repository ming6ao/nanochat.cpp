// backends/cpu/kernels.cc -- the reference implementation of every symbol in
// nanochat/kernels.h. It is the correctness baseline, the oracle-on-CPU path,
// and the fallback when no accelerator is present.
//
// Most entry points here are naive loops, written for clarity rather than
// speed: double-width accumulators for reductions, float working state, and no
// vectorisation. `Gemm` is the exception: it blocks the output rows and
// columns into register tiles and packs the `b` operand, because the language
// model spends most of its time there. The build selects ComputeType (fp32)
// at compile time;
// the arithmetic below is always performed in float and converted at the
// storage boundary through AsFloat / ToCompute.
//
// Layout conventions (matched to the host graphs):
//   * Q/K/V activations are [batch, seq, heads, head_dim] row-major, the same
//  native layout nanochat's SDPA fallback uses (B, T, H, D).
//  * Attention statistics are [batch, num_heads, seq, 2] with (max, sum_exp).
//   * QkPrep proves the RMSNorm -> RoPE -> scale fusion. Because RoPE is a
//     rotation, it commutes with RMSNorm exactly, so the fusion is numerically
//     equivalent to nanochat's RoPE -> RMSNorm order.
//
// QkPrep backward contract: the `q`/`k` buffers passed to QkPrepBackward hold
// the *saved pre-norm projection outputs* (the activations the model kept for
// backward), and are overwritten with the gradient with respect to those
// projection outputs. The upstream gradients `dq`/`dk` are taken with respect
// to the final (RoPE'd, scaled) activation. Saving the pre-norm rows is what
// makes the normalization statistics recoverable, which is why the header says
// the backward "reads the saved forward outputs ... to recover the
// normalization statistics".
//
// This backend is the proof of the primitive and composition tier: the loops
// below are the primitives, `src/graph/ops.cc` is the definition of the
// compositions over them, and the reference trades speed for clarity.
// `backends/cpu/caps.json` states the section 7.4 consequence as data by
// declaring no fused-override bit, so the planner resolves every composition to
// the composition path here. The fused families that still live in this file
// (RmsNorm, QkPrep, Classifier, ValueGate) are the symbols `src/graph/ops.cc`
// calls today; they are removed once that call site is rewritten, and the
// README names them as the follow-up.

#include "nanochat/kernels.h"
#include "nanochat/device_profile.h"
#include "nanochat/fp8.h"
#include "nanochat/mesh.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// OpenMP is always on for this target: `backends/cpu/BUILD.bazel` puts
// `-fopenmp` in both `copts` and `linkopts`. The compiler therefore defines
// `_OPENMP`, and the pragmas below need no guard.
#include <omp.h>

namespace nanochat {
namespace kernels {
namespace {

// Storage <-> float boundary. fp32 is the only compute type today, so both
// conversions are the identity. The optimizer state and the reductions run in
// float. The float value of an operand. The dense GEMM takes either the compute
// type or a plain float, so both are accepted. The float case is the identity;
// a bf16 case converts. Without the float overload, a float operand in a bf16
// build would round through the compute type.
inline float AsFloatT(float v) { return v; }

template <typename T>
inline float AsFloatT(T v) {
  return static_cast<float>(v);
}

inline ComputeType ToComputeT(float v) { return v; }

inline float AsFloat(ComputeType v) { return AsFloatT(v); }

inline ComputeType ToCompute(float v) { return ToComputeT(v); }

inline float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The `kRowScale` guard (docs/contract.md, the `kRowScale` row). A width of 0,
// a width larger than the count, and a count that is not a multiple of it are
// declared errors, because a wrong width silently reads the wrong row and every
// number downstream still looks plausible. The seam has no error return, so the
// rejection is a message naming the count and the width plus no write at all: a
// loud no-op beats a plausible wrong answer, and the caller-side rejection
// belongs to the composition tier.
inline bool ValidRowScaleWidth(int count, int row_width) {
  return row_width > 0 && row_width <= count && count % row_width == 0;
}

inline void RejectRowScaleWidth(const char* entry, int count, int row_width) {
  std::fprintf(stderr,
               "pointwise: %s: kRowScale needs row_width > 0, "
               "row_width <= count and count %% row_width == 0 "
               "(count %d, row_width %d)\n",
               entry, count, row_width);
}

// The `kRotatePair` guard (docs/contract.md, the `kRotatePair` row). The head
// width must be even and must tile the count, and the head rows must tile the
// table positions, because a wrong `heads` or `seq` reads the wrong table
// position for every row and the activation still looks plausible. Same
// contract as the row-broadcast guard: a named message and no write at all.
inline bool ValidRotate(int count, const PointwiseParams& p) {
  if (p.row_width < 2 || p.row_width % 2 != 0 || p.row_width > count) {
    return false;
  }
  if (count % p.row_width != 0) return false;
  if (p.heads <= 0 || p.seq <= 0) return false;
  return (count / p.row_width) % p.heads == 0;
}

inline void RejectRotate(const char* entry, const PointwiseParams& p) {
  std::fprintf(stderr,
               "pointwise: %s: kRotatePair needs an even row_width in "
               "[2, count], count %% row_width == 0, (count / row_width) %% "
               "heads == 0, and heads and seq both positive "
               "(count %d, row_width %d, heads %d, seq %d)\n",
               entry, p.count, p.row_width, p.heads, p.seq);
}

// Zero a typed ComputeType range.
inline void ZeroFill(ComputeType* ptr, std::size_t count) {
  std::fill(ptr, ptr + count, ToCompute(0.0f));
}

// The thread count in environment variable `name`. Return `fallback` when the
// variable is unset, empty, or not positive.
inline int ThreadsFromEnv(const char* name, int fallback) {
  const char* env = std::getenv(name);
  if (env == nullptr) return fallback;
  const int parsed = std::atoi(env);
  return parsed > 0 ? parsed : fallback;
}

// Honour the NANOCHAT_NUM_THREADS contract. The sandbox sets it together with
// OMP_NUM_THREADS, but a library thread pool reads NANOCHAT_NUM_THREADS. Apply
// it once, before the first parallel region.
inline void ConfigureThreads() {
  static const bool configured = [] {
    omp_set_num_threads(
        ThreadsFromEnv("NANOCHAT_NUM_THREADS", omp_get_max_threads()));
    return true;
  }();
  (void)configured;
}

// The GEMM thread count. The kernel reductions depend on the thread order, so a
// caller that needs a stable golden pins NANOCHAT_NUM_THREADS to one. The GEMM
// does not need that: every output is one accumulator over a fixed reduction
// order, so any thread count gives the same bytes. NANOCHAT_GEMM_THREADS
// overrides the count for the GEMM alone, which lets such a caller use the CPU
// budget it was granted.
inline int GemmThreads() {
  return ThreadsFromEnv("NANOCHAT_GEMM_THREADS", omp_get_max_threads());
}

// Polar Express coefficients (num_iters=5), from nanochat/optim.py / the
// Polar Express paper (arXiv:2505.16932).
constexpr float kPolarCoeffs[5][3] = {
    {8.156554524902461f, -22.48329292557795f, 15.878769915207462f},
    {4.042929935166739f, -2.808917465908714f, 0.5000178451051316f},
    {3.8916678022926607f, -2.772484153217685f, 0.5060648178503393f},
    {3.285753657755655f, -2.3681294933425376f, 0.46449024233003106f},
    {2.3465413258596377f, -1.7097828382687081f, 0.42323551169305323f},
};

}  // namespace

// ---------------------------------------------------------------------------
// Device / memory (backend-owned)
// ---------------------------------------------------------------------------

void* Alloc(std::size_t bytes) {
  if (bytes == 0) return nullptr;
  return std::malloc(bytes);
}

void Free(void* ptr) { std::free(ptr); }

void Memcpy(void* dst, const void* src, std::size_t bytes, CopyDir dir) {
  // Every copy direction is a plain memcpy on the CPU reference backend.
  (void)dir;
  if (bytes == 0) return;
  std::memcpy(dst, src, bytes);
}

void CopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
              std::int64_t dst_stride_bytes, std::int64_t src_stride_bytes) {
  if (rows <= 0 || row_bytes == 0) return;
  char* d = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(d + static_cast<std::int64_t>(r) * dst_stride_bytes,
                s + static_cast<std::int64_t>(r) * src_stride_bytes, row_bytes);
  }
}

void Memset(void* ptr, int value, std::size_t bytes) {
  if (bytes == 0) return;
  std::memset(ptr, value, bytes);
}

void Synchronize() {
  // The reference backend is synchronous: every entry point returns after its
  // work is complete.
}

Caps GetCaps() {
#if defined(NANOCHAT_SIMULATOR)
  // Reference engine: `--config=sim` compiles this branch, and
  // `NANOCHAT_PROFILE` names the target device. The host graph then sees a
  // Hopper-class (or Turing/Ampere) device while every value is still computed
  // by the loops below. The profile changes the reported caps, never the
  // arithmetic; `//tests:sim_numerics_test` asserts that equality. An unset or
  // unknown profile falls through to the host caps, so the default CPU
  // behaviour is unchanged.
  if (const char* sim = std::getenv("NANOCHAT_PROFILE");
      sim != nullptr && *sim != '\0') {
    if (const DeviceProfile* profile = FindDeviceProfile(sim);
        profile != nullptr) {
      return CapsFromProfile(*profile);
    }
  }
#endif
  Caps caps;
  caps.device_index = 0;
  caps.compute_major = 0;
  caps.compute_minor = 0;
  caps.total_memory_bytes = 0;
  caps.is_device = false;
  caps.has_tensor_cores = false;
  // The mechanism bits are the ones `backends/cpu/caps.json` declares for the
  // `cpu` entry, read through the leaf `nanochat/device_profile.h`. The
  // declaration is the single source (`docs/contract.md`, the four places a
  // bit name appears), so this backend reports the nine bits it promises rather
  // than a second hand-written list. A declaration that cannot be found is a
  // bare binary outside the runfiles tree, so it keeps the CPU backend's
  // precision answer.
  caps.feature_mask = DeclaredFeatureMask("cpu");
  if (caps.feature_mask == 0) {
    // The fallback keeps the CPU reference's fp32 and bf16 support. It does not
    // claim any mechanism that the missing declaration would have supplied.
    caps.feature_mask = kFeatureFp32 | kFeatureBf16;
    caps.device_name = "cpu";
    return caps;
  }
  caps.device_name = "cpu";
  return caps;
}
// ---------------------------------------------------------------------------
// Library-backed GEMM
// ---------------------------------------------------------------------------
//
// Universal row-major GEMM: C = alpha * op(A) * op(B) + beta * C, repeated
// `batch_count` times with per-batch strides. `transpose_a`/`transpose_b`
// control the operand layout; `lda`/`ldb`/`ldc` are leading dimensions, where 0
// infers a dense row-major operand. `GemmMode` is advisory: the host supplies
// the already-selected operands, so all three modes compute the same product.
//
// The body packs the `b` panel for one column block into a contiguous buffer.
// It then walks the output rows in `kGemmMr`-row blocks. Each block packs its
// `a` rows and runs a `kGemmMr` by `kGemmNr` register kernel over the whole
// reduction. The reduction stays in `double`, exactly as the shipped loop.
namespace {

// The Gemm register tile: `kGemmMr` output rows by `kGemmNr` output columns
// held in `double` accumulators. The packed `b` panel is `kGemmNc` columns
// wide. The whole reduction stays in one `double` sum, so the rounding matches
// the shipped scalar code.
constexpr int kGemmMr = 4;
constexpr int kGemmNr = 16;
constexpr int kGemmNc = 128;

// One register tile: acc[MR][NR] += A[MR x k] * B[k x NR]. `ap` is the packed
// A row block (`ap[i * ap_stride + l]`); `bp` is the packed B panel
// (`bp[l * bp_stride + j]`). The unroll pragmas keep every accumulator in a
// vector register.
inline void GemmMicroBody(int k, const float* __restrict ap, int ap_stride,
                          const float* __restrict bp, int bp_stride,
                          double acc[kGemmMr][kGemmNr]) {
  for (int l = 0; l < k; ++l) {
    double av[kGemmMr];
#pragma GCC unroll 4
    for (int i = 0; i < kGemmMr; ++i) {
      av[i] = static_cast<double>(ap[i * ap_stride + l]);
    }
    const float* b = bp + static_cast<std::int64_t>(l) * bp_stride;
    double bv[kGemmNr];
#pragma GCC unroll 8
    for (int j = 0; j < kGemmNr; ++j) bv[j] = static_cast<double>(b[j]);
#pragma GCC unroll 4
    for (int i = 0; i < kGemmMr; ++i) {
#pragma GCC unroll 8
      for (int j = 0; j < kGemmNr; ++j) acc[i][j] += av[i] * bv[j];
    }
  }
}

void GemmMicroBase(int k, const float* __restrict ap, int ap_stride,
                   const float* __restrict bp, int bp_stride,
                   double acc[kGemmMr][kGemmNr]) {
  GemmMicroBody(k, ap, ap_stride, bp, bp_stride, acc);
}

#if defined(__x86_64__) || defined(__i386__)
// The same kernel compiled for AVX2 with fused multiply-add. Gemm dispatches to
// it only when the running CPU reports both features, so the baseline binary
// stays portable.
__attribute__((target("avx2,fma"))) void GemmMicroAvx2(
    int k, const float* __restrict ap, int ap_stride,
    const float* __restrict bp, int bp_stride, double acc[kGemmMr][kGemmNr]) {
  GemmMicroBody(k, ap, ap_stride, bp, bp_stride, acc);
}
#endif

using GemmMicroFn = void (*)(int, const float*, int, const float*, int,
                             double (*)[kGemmNr]);

// Resolve the widest micro-kernel the running CPU supports. The answer is
// cached because the feature test reads the CPU identification registers.
GemmMicroFn ResolveGemmMicro() {
#if defined(__x86_64__) || defined(__i386__)
  static const bool avx2_fma =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  if (avx2_fma) return &GemmMicroAvx2;
#endif
  return &GemmMicroBase;
}

// Pack the `mr` rows of A that start at row `ic` into a contiguous row-major
// block `apack[i * k + l]`. `transpose_a` selects the stored operand layout.
template <typename T>
void PackGemmA(const T* a, int lda, int ic, int mr, int k, bool transpose_a,
               float* apack) {
  if (transpose_a) {
    // a is stored [k, m]: element a[l, ic + i]. Walk l in the outer loop so the
    // rows of each reduction step come from one contiguous line.
    for (int l = 0; l < k; ++l) {
      const T* src = a + static_cast<std::int64_t>(l) * lda + ic;
      for (int i = 0; i < mr; ++i) {
        apack[static_cast<std::int64_t>(i) * k + l] = AsFloatT(src[i]);
      }
    }
  } else {
    // a is stored [m, k]: element a[ic + i, l].
    for (int i = 0; i < mr; ++i) {
      const T* src = a + static_cast<std::int64_t>(ic + i) * lda;
      float* dst = apack + static_cast<std::int64_t>(i) * k;
      for (int l = 0; l < k; ++l) dst[l] = AsFloatT(src[l]);
    }
  }
}

// Pack `groups` full register-width column groups of B into the shared panel.
// Group `g` holds the columns `[g * kGemmNr, (g + 1) * kGemmNr)` with
// `bpanel[g * group_stride + l * kGemmNr + j]`. The register-width inner axis
// is contiguous, so the micro-kernel walks the panel forward. `transpose_b`
// selects the stored operand layout.
template <typename T>
void PackGemmB(const T* b, int ldb, int jc, int groups, int k, int group_stride,
               bool transpose_b, float* bpanel) {
  if (transpose_b) {
    // b is stored [n, k]: element b[jc + g * kGemmNr + j, l].
    for (int g = 0; g < groups; ++g) {
      float* out = bpanel + static_cast<std::int64_t>(g) * group_stride;
      for (int j = 0; j < kGemmNr; ++j) {
        const T* src =
            b + static_cast<std::int64_t>(jc + g * kGemmNr + j) * ldb;
        for (int l = 0; l < k; ++l) {
          out[static_cast<std::int64_t>(l) * kGemmNr + j] = AsFloatT(src[l]);
        }
      }
    }
  } else {
    // b is stored [k, n]: element b[l, jc + g * kGemmNr + j].
    for (int l = 0; l < k; ++l) {
      const T* src = b + static_cast<std::int64_t>(l) * ldb + jc;
      for (int g = 0; g < groups; ++g) {
        float* out = bpanel + static_cast<std::int64_t>(g) * group_stride +
                     static_cast<std::int64_t>(l) * kGemmNr;
        for (int j = 0; j < kGemmNr; ++j) {
          out[j] = AsFloatT(src[g * kGemmNr + j]);
        }
      }
    }
  }
}

// Reduce one output element with the stored layouts. The partial tiles at the
// right and bottom edges use it, where the register tile does not fit.
template <typename T>
float GemmDotProduct(const T* a, const T* b, int lda, int ldb, int i, int j,
                     int k, bool transpose_a, bool transpose_b) {
  double sum = 0.0;
  for (int l = 0; l < k; ++l) {
    const float av =
        AsFloatT(transpose_a ? a[static_cast<std::int64_t>(l) * lda + i]
                             : a[static_cast<std::int64_t>(i) * lda + l]);
    const float bv =
        AsFloatT(transpose_b ? b[static_cast<std::int64_t>(j) * ldb + l]
                             : b[static_cast<std::int64_t>(l) * ldb + j]);
    sum += static_cast<double>(av) * static_cast<double>(bv);
  }
  return static_cast<float>(sum);
}

// Write one output element. A zero `beta` never reads the previous value, which
// matches the shipped contract.
template <typename T>
T GemmStore(T* dst, float partial, float alpha, float beta) {
  if (beta != 0.0f) {
    return T(alpha * partial + beta * static_cast<float>(*dst));
  }
  return T(alpha * partial);
}

}  // namespace

template <typename T, typename A>
void GemmImpl(GemmMode mode, const GemmParams& params, const A* a, const A* b,
              T* c) {
  (void)mode;
  const int m = params.m;
  const int n = params.n;
  const int k = params.k;
  if (m <= 0 || n <= 0 || k <= 0) return;

  // Stored extents (before the transpose flag) and inferred leading dims.
  const int rows_a = params.transpose_a ? k : m;
  const int cols_a = params.transpose_a ? m : k;
  const int rows_b = params.transpose_b ? n : k;
  const int cols_b = params.transpose_b ? k : n;
  const int lda = params.lda > 0 ? params.lda : cols_a;
  const int ldb = params.ldb > 0 ? params.ldb : cols_b;
  const int ldc = params.ldc > 0 ? params.ldc : n;

  const std::int64_t stride_a = params.stride_a > 0
                                    ? params.stride_a
                                    : static_cast<std::int64_t>(rows_a) * lda;
  const std::int64_t stride_b = params.stride_b > 0
                                    ? params.stride_b
                                    : static_cast<std::int64_t>(rows_b) * ldb;
  const std::int64_t stride_c = params.stride_c > 0
                                    ? params.stride_c
                                    : static_cast<std::int64_t>(m) * ldc;
  const int batch = params.batch_count > 0 ? params.batch_count : 1;

  const float alpha = params.alpha;
  const float beta = params.beta;
  const bool transpose_a = params.transpose_a;
  const bool transpose_b = params.transpose_b;
  const int panel_groups = (std::min(kGemmNc, n) + kGemmNr - 1) / kGemmNr;
  const int group_stride = k * kGemmNr;
  const GemmMicroFn micro = ResolveGemmMicro();

  for (int bi = 0; bi < batch; ++bi) {
    const A* ab = a + bi * stride_a;
    const A* bb = b + bi * stride_b;
    T* cb = c + bi * stride_c;

    // One packed `b` panel per column block. The workers only read it, and it
    // is rebuilt between the parallel regions, so no barrier is necessary. The
    // packed `a` block is private to a worker.
    std::vector<float> bpanel(static_cast<std::size_t>(group_stride) *
                              panel_groups);
    for (int jc = 0; jc < n; jc += kGemmNc) {
      const int nc = std::min(kGemmNc, n - jc);
      const int groups = nc / kGemmNr;
      PackGemmB(bb, ldb, jc, groups, k, group_stride, transpose_b,
                bpanel.data());
#pragma omp parallel num_threads(GemmThreads())
      {
        std::vector<float> apack(static_cast<std::size_t>(kGemmMr) * k);
#pragma omp for schedule(static)
        for (int ic = 0; ic < m; ic += kGemmMr) {
          const int mr = std::min(kGemmMr, m - ic);
          if (mr == kGemmMr) {
            PackGemmA(ab, lda, ic, mr, k, transpose_a, apack.data());
            for (int g = 0; g < groups; ++g) {
              double acc[kGemmMr][kGemmNr] = {};
              const float* bp =
                  bpanel.data() + static_cast<std::int64_t>(g) * group_stride;
              micro(k, apack.data(), k, bp, kGemmNr, acc);
              for (int i = 0; i < kGemmMr; ++i) {
                T* crow = cb + static_cast<std::int64_t>(ic + i) * ldc + jc +
                          g * kGemmNr;
                for (int j = 0; j < kGemmNr; ++j) {
                  crow[j] = GemmStore(crow + j, static_cast<float>(acc[i][j]),
                                      alpha, beta);
                }
              }
            }
            // Partial column tile at the right edge.
            for (int j = groups * kGemmNr; j < nc; ++j) {
              for (int i = 0; i < kGemmMr; ++i) {
                T* crow = cb + static_cast<std::int64_t>(ic + i) * ldc + jc + j;
                const float partial =
                    GemmDotProduct(ab, bb, lda, ldb, ic + i, jc + j, k,
                                   transpose_a, transpose_b);
                crow[0] = GemmStore(crow, partial, alpha, beta);
              }
            }
          } else {
            // Partial row tile at the bottom edge.
            for (int i = 0; i < mr; ++i) {
              T* crow = cb + static_cast<std::int64_t>(ic + i) * ldc + jc;
              for (int j = 0; j < nc; ++j) {
                const float partial =
                    GemmDotProduct(ab, bb, lda, ldb, ic + i, jc + j, k,
                                   transpose_a, transpose_b);
                crow[j] = GemmStore(crow + j, partial, alpha, beta);
              }
            }
          }
        }
      }
    }
  }
}

void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c) {
  GemmImpl(mode, params, a, b, c);
}

void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c) {
  GemmImpl(GemmMode::kWgrad, params, a, b, c);
}

// ---------------------------------------------------------------------------
// Scaled fp8 GEMM
// ---------------------------------------------------------------------------

namespace {

// The fp8 value of one byte, in the format of the operand.
float DecodeFp8(std::uint8_t bits, Fp8Format format) {
  return format == Fp8Format::kE4M3 ? Fp8E4M3Decode(bits) : Fp8E5M2Decode(bits);
}

std::uint8_t EncodeFp8(float value, Fp8Format format) {
  return format == Fp8Format::kE4M3 ? Fp8E4M3Encode(value)
                                    : Fp8E5M2Encode(value);
}

float Fp8Max(Fp8Format format) {
  return format == Fp8Format::kE4M3 ? kFp8E4M3Max : kFp8E5M2Max;
}

}  // namespace

void QuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                 std::uint8_t* dst, float* dequant) {
  const int count = params.count;
  if (count <= 0 || src == nullptr || dst == nullptr) {
    if (dequant != nullptr) *dequant = 1.0f;
    return;
  }
  // The amax over the tensor, then the dynamic scale. The floor keeps an
  // all-zero tensor finite.
  float amax = 0.0f;
  for (int i = 0; i < count; ++i) {
    const float magnitude = std::fabs(ComputeToFloat(src[i]));
    if (magnitude > amax) amax = magnitude;
  }
  const float magnitude = amax > params.amax_floor ? amax : params.amax_floor;
  const float fp8_max = Fp8Max(params.format);
  const float scale = fp8_max / magnitude;
  const bool transposed =
      params.layout == Fp8Layout::kTransposed && params.rows > 0 &&
      params.cols > 0 &&
      static_cast<std::int64_t>(params.rows) * params.cols ==
          static_cast<std::int64_t>(count);
  if (transposed) {
    for (int r = 0; r < params.rows; ++r) {
      for (int c = 0; c < params.cols; ++c) {
        const std::int64_t from =
            static_cast<std::int64_t>(r) * params.cols + c;
        const std::int64_t to = static_cast<std::int64_t>(c) * params.rows + r;
        // The encoder saturates, so a separate clamp is not necessary.
        dst[to] = EncodeFp8(ComputeToFloat(src[from]) * scale, params.format);
      }
    }
  } else {
    for (int i = 0; i < count; ++i) {
      // The encoder saturates, so a separate clamp is not necessary.
      dst[i] = EncodeFp8(ComputeToFloat(src[i]) * scale, params.format);
    }
  }
  if (dequant != nullptr) *dequant = magnitude / fp8_max;
}

void QuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                     std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                     float* dequant) {
  const int count = params.count;
  if (count <= 0 || src == nullptr || dst_row == nullptr ||
      dst_transposed == nullptr) {
    if (dequant != nullptr) *dequant = 1.0f;
    return;
  }
  float amax = 0.0f;
  for (int i = 0; i < count; ++i) {
    const float magnitude = std::fabs(ComputeToFloat(src[i]));
    if (magnitude > amax) amax = magnitude;
  }
  const float magnitude = amax > params.amax_floor ? amax : params.amax_floor;
  const float fp8_max = Fp8Max(params.format);
  const float scale = fp8_max / magnitude;
  const bool shaped = params.rows > 0 && params.cols > 0 &&
                      static_cast<std::int64_t>(params.rows) * params.cols ==
                          static_cast<std::int64_t>(count);
  if (!shaped) {
    for (int i = 0; i < count; ++i) {
      const std::uint8_t bits =
          EncodeFp8(ComputeToFloat(src[i]) * scale, params.format);
      dst_row[i] = bits;
      dst_transposed[i] = bits;
    }
  } else {
    for (int r = 0; r < params.rows; ++r) {
      for (int c = 0; c < params.cols; ++c) {
        const std::int64_t from =
            static_cast<std::int64_t>(r) * params.cols + c;
        const std::int64_t to = static_cast<std::int64_t>(c) * params.rows + r;
        const std::uint8_t bits =
            EncodeFp8(ComputeToFloat(src[from]) * scale, params.format);
        dst_row[from] = bits;
        dst_transposed[to] = bits;
      }
    }
  }
  if (dequant != nullptr) *dequant = magnitude / fp8_max;
}

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, void* c) {
  const int m = params.m;
  const int n = params.n;
  const int k = params.k;
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int batch = params.batch_count > 0 ? params.batch_count : 1;
  const float scale_a = params.scale_a != nullptr ? *params.scale_a : 1.0f;
  const float scale_b = params.scale_b != nullptr ? *params.scale_b : 1.0f;
  // The weight gradient is a parameter gradient, so it stays fp32. The forward
  // and the input gradient produce an activation, so they store the compute
  // type.
  const bool fp32_output = mode == GemmMode::kWgrad;

  // Dequantize the raw fp8 values, not the scaled values. A raw fp8 value is
  // exact in the compute type, because bf16 and float both carry more mantissa
  // and exponent bits. The two scales then factor out of the sum, so fold them
  // into `alpha` and reuse the blocked dense GEMM and its double accumulator. A
  // per-element scale would round to bf16 and make the reference inexact.
  const int rows_a = params.transpose_a ? k : m;
  const int cols_a = params.transpose_a ? m : k;
  const int rows_b = params.transpose_b ? n : k;
  const int cols_b = params.transpose_b ? k : n;
  const std::size_t count_a = static_cast<std::size_t>(batch) * rows_a * cols_a;
  const std::size_t count_b = static_cast<std::size_t>(batch) * rows_b * cols_b;

  std::vector<ComputeType> a_dequant(count_a);
  std::vector<ComputeType> b_dequant(count_b);
  for (std::size_t i = 0; i < count_a; ++i) {
    a_dequant[i] = ComputeFromFloat(DecodeFp8(a[i], params.format_a));
  }
  for (std::size_t i = 0; i < count_b; ++i) {
    b_dequant[i] = ComputeFromFloat(DecodeFp8(b[i], params.format_b));
  }

  GemmParams dense;
  dense.m = m;
  dense.n = n;
  dense.k = k;
  dense.batch_count = batch;
  dense.alpha = params.alpha * scale_a * scale_b;
  dense.beta = params.beta;
  dense.transpose_a = params.transpose_a;
  dense.transpose_b = params.transpose_b;
  if (fp32_output) {
    GemmImpl<float>(mode, dense, a_dequant.data(), b_dequant.data(),
                    static_cast<float*>(c));
  } else {
    GemmImpl<ComputeType>(mode, dense, a_dequant.data(), b_dequant.data(),
                          static_cast<ComputeType*>(c));
  }
}

// ---------------------------------------------------------------------------
// RmsNorm
// ---------------------------------------------------------------------------

void RmsNormForward(const RmsNormParams& params, const ComputeType* x,
                    ComputeType* out, float* rstd) {
  const int rows = params.rows;
  const int dim = params.dim;
  if (rows <= 0 || dim <= 0) return;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  for (int r = 0; r < rows; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * dim;
    double sum_sq = 0.0;
    for (int d = 0; d < dim; ++d) {
      const double v = AsFloat(x[base + d]);
      sum_sq += v * v;
    }
    const float r_row =
        1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_dim + params.eps);
    for (int d = 0; d < dim; ++d) {
      out[base + d] = ToCompute(AsFloat(x[base + d]) * r_row);
    }
    rstd[r] = r_row;
  }
}

void RmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                     const ComputeType* dy, const float* rstd,
                     ComputeType* dx) {
  const int rows = params.rows;
  const int dim = params.dim;
  if (rows <= 0 || dim <= 0) return;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  for (int r = 0; r < rows; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * dim;
    const float r_row = rstd[r];
    // Mirror the composition's primitive steps and roundings: the product is
    // rounded to the compute type before the double sum, and the row
    // coefficient is formed in the same float multiplication order. This keeps
    // the fused entry bit-identical to the composition.
    double dot = 0.0;
    for (int d = 0; d < dim; ++d) {
      const ComputeType product =
          ToCompute(AsFloat(x[base + d]) * AsFloat(dy[base + d]));
      dot += static_cast<double>(AsFloat(product));
    }
    const float dot_f = static_cast<float>(dot);
    const float c2 = inv_dim * (r_row * r_row * dot_f);
    for (int d = 0; d < dim; ++d) {
      const float xv = AsFloat(x[base + d]);
      const float dyv = AsFloat(dy[base + d]);
      const float term = -1.0f * (c2 * xv) + 1.0f * dyv;
      dx[base + d] = ToCompute(r_row * term);
    }
  }
}

// ---------------------------------------------------------------------------
// QkPrep (RMSNorm -> RoPE -> scale)
// ---------------------------------------------------------------------------

namespace {

// Applies RMSNorm, RoPE, then scale to one query or key tensor. `in` holds the
// saved pre-norm rows `[batch, seq, heads, head_dim]`; `out` receives the
// prepared rows in the same layout, or in `[batch, heads, seq, head_dim]` when
// `head_major` is set. Shared by the q and k passes of QkPrepForward.
void QkPrepApply(const QkPrepParams& params, const float* cos, const float* sin,
                 const ComputeType* in, ComputeType* out, int heads,
                 int dst_heads, bool head_major) {
  const int batch = params.batch;
  const int seq = params.seq;
  const int dim = params.head_dim;
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return;
  const int half = dim / 2;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float scale = params.scale;
  const int group = dst_heads / heads > 0 ? dst_heads / heads : 1;
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < seq; ++t) {
      for (int h = 0; h < heads; ++h) {
        const std::int64_t src =
            ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
        const int first = head_major ? h * group : h;
        const int last =
            head_major && h == heads - 1 ? dst_heads : first + group;
        const std::int64_t dst =
            head_major
                ? ((static_cast<std::int64_t>(b) * dst_heads + first) * seq +
                   t) *
                      dim
                : src;
        double sum_sq = 0.0;
        for (int d = 0; d < dim; ++d) {
          const double v = AsFloat(in[src + d]);
          sum_sq += v * v;
        }
        const float r =
            1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_dim + params.eps);
        for (int d = 0; d < dim; ++d) {
          out[dst + d] = ToCompute(AsFloat(in[src + d]) * r);
        }
        const std::int64_t row_cos = static_cast<std::int64_t>(t) * half;
        for (int d = 0; d < half; ++d) {
          const float c = cos[row_cos + d];
          const float s = sin[row_cos + d];
          const float x1 = AsFloat(out[dst + d]);
          const float x2 = AsFloat(out[dst + half + d]);
          out[dst + d] = ToCompute((x1 * c + x2 * s) * scale);
          out[dst + half + d] = ToCompute((-x1 * s + x2 * c) * scale);
        }
        // The prepared key is widened: the same row serves every query head of
        // the group, which is what the batched products read.
        for (int dh = first + 1; dh < last; ++dh) {
          const std::int64_t repeat =
              ((static_cast<std::int64_t>(b) * dst_heads + dh) * seq + t) * dim;
          for (int d = 0; d < dim; ++d) out[repeat + d] = out[dst + d];
        }
      }
    }
  }
}

// Gradients of one QkPrep tensor. `tensor` holds the saved pre-norm rows on
// entry and the input gradients on return; `grad` is the upstream gradient
// w.r.t. the final activation, in `[batch, heads, seq, head_dim]` when
// `grad_head_major` is set (the query stream) and in the saved rows' layout
// otherwise.
void QkPrepApplyBackward(const QkPrepParams& params, const float* cos,
                         const float* sin, const ComputeType* grad,
                         ComputeType* tensor, int heads, bool grad_head_major) {
  const int batch = params.batch;
  const int seq = params.seq;
  const int dim = params.head_dim;
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return;
  const int half = dim / 2;
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float scale = params.scale;
  std::vector<float> g(dim);
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < seq; ++t) {
      for (int h = 0; h < heads; ++h) {
        const std::int64_t base =
            ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
        const std::int64_t grad_base =
            grad_head_major
                ? ((static_cast<std::int64_t>(b) * heads + h) * seq + t) * dim
                : base;
        // Recover the RMSNorm statistic from the saved pre-norm row, and pull
        // the upstream gradient back through scale and RoPE.
        const std::int64_t row_cos = static_cast<std::int64_t>(t) * half;
        double sum_sq = 0.0;
        double dot = 0.0;
        for (int d = 0; d < half; ++d) {
          const float c = cos[row_cos + d];
          const float s = sin[row_cos + d];
          const float x1 = AsFloat(tensor[base + d]);
          const float x2 = AsFloat(tensor[base + half + d]);
          const float g1 = AsFloat(grad[grad_base + d]);
          const float g2 = AsFloat(grad[grad_base + half + d]);
          // dL/d(normed) = scale * R^T(dL/d(final)).
          g[d] = scale * (g1 * c - g2 * s);
          g[half + d] = scale * (g1 * s + g2 * c);
          sum_sq += static_cast<double>(x1) * x1 + static_cast<double>(x2) * x2;
          dot += static_cast<double>(x1) * g[d] +
                 static_cast<double>(x2) * g[half + d];
        }
        const float r =
            1.0f / std::sqrt(static_cast<float>(sum_sq) * inv_dim + params.eps);
        const float coeff = r * r * r * static_cast<float>(dot) * inv_dim;
        for (int d = 0; d < dim; ++d) {
          tensor[base + d] =
              ToCompute(r * g[d] - coeff * AsFloat(tensor[base + d]));
        }
      }
    }
  }
}

}  // namespace

void QkPrepForward(const QkPrepParams& params, const float* cos,
                   const float* sin, ComputeType* q, ComputeType* k) {
  const bool head_major = params.q_head_major && params.q_out != nullptr;
  QkPrepApply(params, cos, sin, q, head_major ? params.q_out : q,
              params.num_heads, params.num_heads, head_major);
  // The widened key is the fused family's (kernels.h, QkPrepParams::k_out);
  // the composition writes the key in place.
  QkPrepApply(params, cos, sin, k, k, params.num_kv_heads, params.num_kv_heads,
              false);
}

void QkPrepBackward(const QkPrepParams& params, const float* cos,
                    const float* sin, const ComputeType* dq,
                    const ComputeType* dk, ComputeType* q, ComputeType* k) {
  QkPrepApplyBackward(params, cos, sin, dq, q, params.num_heads,
                      params.q_head_major);
  QkPrepApplyBackward(params, cos, sin, dk, k, params.num_kv_heads, false);
}

// ---------------------------------------------------------------------------
// Attention (causal / sliding-window / group-query)
// ---------------------------------------------------------------------------

namespace {

// Key/value head for query head `h` under GQA. Contiguous grouping, matching
// PyTorch's enable_gqa (each key/value head serves `group` query heads).
inline int KvHead(int h, int num_heads, int num_kv_heads) {
  if (num_kv_heads <= 0 || num_kv_heads >= num_heads) return h;
  const int group = num_heads / num_kv_heads;
  const int kv = h / (group > 0 ? group : 1);
  return std::min(kv, num_kv_heads - 1);
}

// Whether query row at absolute position `qpos` may attend to key `j`.
inline bool KeyAllowed(const AttentionParams& p, std::int64_t qpos,
                       std::int64_t j) {
  if (p.causal && j > qpos) return false;
  if (p.window_left >= 0 && qpos - j > p.window_left) return false;
  if (p.window_right >= 0 && j - qpos > p.window_right) return false;
  return true;
}

// The row base of the query stream. `q_head_major` moves it to
// `[batch, heads, seq, head_dim]`, the layout the batched products read. The
// value, the output, and the key and value gradients keep the model stream
// layout.
inline std::int64_t QueryRowBase(const AttentionParams& p, int b, int t, int h,
                                 int seq, int heads, int dim) {
  if (p.q_head_major) {
    return ((static_cast<std::int64_t>(b) * heads + h) * seq + t) * dim;
  }
  return ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
}

}  // namespace

void AttentionForward(const AttentionParams& params, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats) {
  ConfigureThreads();
  const int batch = params.batch;
  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_heads = params.num_kv_heads > 0 ? params.num_kv_heads : heads;
  const int dim = params.head_dim;
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return;
  const std::int64_t kv_len =
      params.kv_len > 0 ? params.kv_len : static_cast<std::int64_t>(seq);
  if (kv_len <= 0) return;
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / std::sqrt(static_cast<float>(dim));
  // The key/value layout: one row per (position, batch) pair in the
  // contiguous form, or a caller-stated stride when a cache stores its
  // positions and rows in another order.
  const std::int64_t kv_pos_stride =
      params.kv_pos_stride > 0 ? params.kv_pos_stride : 1;
  const std::int64_t kv_batch_stride =
      params.kv_batch_stride > 0 ? params.kv_batch_stride : kv_len;
  const std::int64_t total_rows =
      static_cast<std::int64_t>(batch) * heads * seq;
#pragma omp parallel
  {
    std::vector<float> acc(dim);
    // Cache the scaled score of every allowed key. The softmax pass then reads
    // the cached value instead of recomputing the query-key dot product. Each
    // score is the same float the shipped code compares and exponentiates.
    std::vector<float> scores(kv_len);
#pragma omp for schedule(guided)
    for (std::int64_t row = 0; row < total_rows; ++row) {
      const int t = static_cast<int>(row % seq);
      const int h = static_cast<int>((row / seq) % heads);
      const int b = static_cast<int>(row / (seq * heads));
      const int kvh = KvHead(h, heads, kv_heads);
      const std::int64_t qpos = kv_len - seq + t;
      const std::int64_t qbase = QueryRowBase(params, b, t, h, seq, heads, dim);
      const std::int64_t obase =
          ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
      // Pass 1: max score over the visible window.
      float row_max = -std::numeric_limits<float>::infinity();
      bool any = false;
      for (std::int64_t j = 0; j < kv_len; ++j) {
        if (!KeyAllowed(params, qpos, j)) continue;
        const std::int64_t kbase =
            ((static_cast<std::int64_t>(b) * kv_batch_stride +
              j * kv_pos_stride) *
                 kv_heads +
             kvh) *
            dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) {
          dot += static_cast<double>(AsFloat(q[qbase + d])) *
                 static_cast<double>(AsFloat(k[kbase + d]));
        }
        const float score = scale * static_cast<float>(dot);
        scores[j] = score;
        if (score > row_max) row_max = score;
        any = true;
      }
      const std::int64_t stat_base =
          ((static_cast<std::int64_t>(b) * heads + h) * seq + t) * 2;
      if (!any) {
        for (int d = 0; d < dim; ++d) out[obase + d] = ToCompute(0.0f);
        stats[stat_base] = 0.0f;
        stats[stat_base + 1] = 0.0f;
        continue;
      }
      // Pass 2: sum of exponentials and unnormalised output.
      double sum_exp = 0.0;
      for (int d = 0; d < dim; ++d) acc[d] = 0.0f;
      for (std::int64_t j = 0; j < kv_len; ++j) {
        if (!KeyAllowed(params, qpos, j)) continue;
        const std::int64_t kbase =
            ((static_cast<std::int64_t>(b) * kv_batch_stride +
              j * kv_pos_stride) *
                 kv_heads +
             kvh) *
            dim;
        const std::int64_t vbase = kbase;
        const double weight =
            std::exp(static_cast<double>(scores[j] - row_max));
        sum_exp += weight;
        for (int d = 0; d < dim; ++d) {
          acc[d] += static_cast<float>(weight * AsFloat(v[vbase + d]));
        }
      }
      const float inv = static_cast<float>(1.0 / sum_exp);
      for (int d = 0; d < dim; ++d) {
        out[obase + d] = ToCompute(acc[d] * inv);
      }
      stats[stat_base] = row_max;
      stats[stat_base + 1] = static_cast<float>(sum_exp);
    }
  }
}

// The seam carries the forward output for the row dot of decision H6. This
// reference recovers that term from its own two passes, so it reads none of it.
void AttentionBackward(const AttentionParams& params, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* /*out*/, ComputeType* dq,
                       ComputeType* dk, ComputeType* dv) {
  ConfigureThreads();
  const int batch = params.batch;
  const int seq = params.seq;
  const int heads = params.num_heads;
  const int kv_heads = params.num_kv_heads > 0 ? params.num_kv_heads : heads;
  const int dim = params.head_dim;
  if (batch <= 0 || seq <= 0 || heads <= 0 || dim <= 0) return;
  const std::int64_t kv_len =
      params.kv_len > 0 ? params.kv_len : static_cast<std::int64_t>(seq);
  if (kv_len <= 0) return;
  const float scale = params.scale > 0.0f
                          ? params.scale
                          : 1.0f / std::sqrt(static_cast<float>(dim));

  const std::size_t q_count =
      static_cast<std::size_t>(batch) * seq * heads * dim;
  const std::size_t kv_count =
      static_cast<std::size_t>(batch) * kv_len * kv_heads * dim;
  ZeroFill(dq, q_count);
  ZeroFill(dk, kv_count);
  ZeroFill(dv, kv_count);

  const std::int64_t total_rows =
      static_cast<std::int64_t>(batch) * heads * seq;
  // `probs[row, j]` is the softmax probability and `ds[row, j]` is the
  // softmax-gradient term. Phase 1 fills both while it accumulates dq. Phase 2
  // reduces them into dk and dv. Both phases keep the shipped summation order.
  const std::size_t red_size = static_cast<std::size_t>(total_rows) * kv_len;
  std::vector<float> probs(red_size, 0.0f);
  std::vector<float> ds(red_size, 0.0f);

#pragma omp parallel
  {
    std::vector<float> dp(kv_len);
#pragma omp for schedule(guided)
    for (std::int64_t row = 0; row < total_rows; ++row) {
      const int t = static_cast<int>(row % seq);
      const int h = static_cast<int>((row / seq) % heads);
      const int b = static_cast<int>(row / (seq * heads));
      const int kvh = KvHead(h, heads, kv_heads);
      const std::int64_t qpos = kv_len - seq + t;
      const std::int64_t qbase = QueryRowBase(params, b, t, h, seq, heads, dim);
      const std::int64_t obase =
          ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
      const std::int64_t stat_base =
          ((static_cast<std::int64_t>(b) * heads + h) * seq + t) * 2;
      const float row_max = stats[stat_base];
      const float sum_exp = stats[stat_base + 1];
      if (sum_exp <= 0.0f) continue;
      const float inv = 1.0f / sum_exp;
      const std::size_t idx0 = static_cast<std::size_t>(row) * kv_len;
      float weighted_dp = 0.0f;
      for (std::int64_t j = 0; j < kv_len; ++j) {
        dp[j] = 0.0f;
        if (!KeyAllowed(params, qpos, j)) continue;
        const std::int64_t kbase =
            ((static_cast<std::int64_t>(b) * kv_len + j) * kv_heads + kvh) *
            dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) {
          dot += static_cast<double>(AsFloat(q[qbase + d])) *
                 static_cast<double>(AsFloat(k[kbase + d]));
        }
        const float p =
            std::exp(scale * static_cast<float>(dot) - row_max) * inv;
        probs[idx0 + static_cast<std::size_t>(j)] = p;
        double dpd = 0.0;
        for (int d = 0; d < dim; ++d) {
          dpd += static_cast<double>(AsFloat(dout[obase + d])) *
                 static_cast<double>(AsFloat(v[kbase + d]));
        }
        dp[j] = static_cast<float>(dpd);
        weighted_dp += p * dp[j];
      }
      for (std::int64_t j = 0; j < kv_len; ++j) {
        if (!KeyAllowed(params, qpos, j)) continue;
        const std::int64_t kbase =
            ((static_cast<std::int64_t>(b) * kv_len + j) * kv_heads + kvh) *
            dim;
        const float p = probs[idx0 + static_cast<std::size_t>(j)];
        const float dsj = p * (dp[j] - weighted_dp);
        ds[idx0 + static_cast<std::size_t>(j)] = dsj;
        const float dp_scale = dsj * scale;
        for (int d = 0; d < dim; ++d) {
          const float kv = AsFloat(k[kbase + d]);
          dq[qbase + d] = ToCompute(AsFloat(dq[qbase + d]) + dp_scale * kv);
        }
      }
    }
  }

  // Phase 2: accumulate dk and dv. A key/value row is owned by one worker, so
  // no atomics are needed. The inner order (query head, then query row) matches
  // the shipped accumulation order.
  const int group = (kv_heads > 0 && kv_heads < heads) ? heads / kv_heads : 1;
  const std::int64_t total_keys =
      static_cast<std::int64_t>(batch) * kv_heads * kv_len;
#pragma omp parallel for schedule(guided)
  for (std::int64_t key = 0; key < total_keys; ++key) {
    const int j = static_cast<int>(key % kv_len);
    const int kvh = static_cast<int>((key / kv_len) % kv_heads);
    const int b = static_cast<int>(key / (kv_len * kv_heads));
    int h_start;
    int h_end;
    if (kv_heads > 0 && kv_heads < heads) {
      h_start = kvh * group;
      h_end = std::min(heads, h_start + group);
    } else {
      h_start = kvh;
      h_end = std::min(heads, kvh + 1);
    }
    if (h_start >= h_end) continue;
    const std::int64_t kbase =
        ((static_cast<std::int64_t>(b) * kv_len + j) * kv_heads + kvh) * dim;
    for (int h = h_start; h < h_end; ++h) {
      for (int t = 0; t < seq; ++t) {
        const std::int64_t qpos = kv_len - seq + t;
        if (!KeyAllowed(params, qpos, j)) continue;
        const std::int64_t qbase =
            QueryRowBase(params, b, t, h, seq, heads, dim);
        const std::int64_t obase =
            ((static_cast<std::int64_t>(b) * seq + t) * heads + h) * dim;
        const std::int64_t row =
            (static_cast<std::int64_t>(b) * heads + h) * seq + t;
        const std::size_t idx = static_cast<std::size_t>(row) * kv_len +
                                static_cast<std::size_t>(j);
        const float p = probs[idx];
        const float dp_scale = ds[idx] * scale;
        for (int d = 0; d < dim; ++d) {
          const float qv = AsFloat(q[qbase + d]);
          const float dov = AsFloat(dout[obase + d]);
          dk[kbase + d] = ToCompute(AsFloat(dk[kbase + d]) + dp_scale * qv);
          dv[kbase + d] = ToCompute(AsFloat(dv[kbase + d]) + p * dov);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Pointwise
// ---------------------------------------------------------------------------
//
// One loop over the flat element count and one `switch` arm per code
// (docs/contract.md, why the enum stays closed). The switch has no `default`
// arm on purpose: the enum is closed, so a code this file forgets is a compile
// error rather than a silent fallthrough.
//
// `kRowScale` is the row broadcast (the row-scale code of the op table):
// `a` holds one scalar per row and `b`/`out` hold `count` values, so
// `out[r, c] = a[r] * b[r, c]` needs no materialized `rows x width` operand, no
// second pass, and no workspace slot that grows with the sequence length. It is
// the one code whose index expression is not `i`, so it is handled before the
// elementwise loop; the row scalar is read once per row, before the row it
// addresses is written, which is what keeps an `out` that aliases `a` reading
// the value it was given. It reads no scalar of the parameter block: the
// spec's field list for the code is `row_width` alone.

void PointwiseForward(const PointwiseParams& params, const ComputeType* a,
                      const ComputeType* b, ComputeType* out) {
  const int n = params.count;
  if (n <= 0 || a == nullptr || out == nullptr) return;
  const float alpha = params.alpha.host();
  const float beta = params.beta.host();

  if (params.op == PointwiseOp::kRowScale) {
    const int row_width = params.row_width;
    if (!ValidRowScaleWidth(n, row_width)) {
      RejectRowScaleWidth("PointwiseForward", n, row_width);
      return;
    }
    if (b == nullptr) return;
    const int rows = n / row_width;
    for (int r = 0; r < rows; ++r) {
      const std::int64_t base = static_cast<std::int64_t>(r) * row_width;
      const float scalar = AsFloat(a[r]);
      for (int c = 0; c < row_width; ++c) {
        out[base + c] = ToCompute(scalar * AsFloat(b[base + c]));
      }
    }
    return;
  }

  if (params.op == PointwiseOp::kRotatePair) {
    if (params.cos_table == nullptr || params.sin_table == nullptr) return;
    if (!ValidRotate(n, params)) {
      RejectRotate("PointwiseForward", params);
      return;
    }
    const int width = params.row_width;
    const int half = width / 2;
    const int rows = n / width;
    for (int r = 0; r < rows; ++r) {
      const std::int64_t base = static_cast<std::int64_t>(r) * width;
      const std::int64_t t = static_cast<std::int64_t>(r / params.heads) %
                             static_cast<std::int64_t>(params.seq);
      const std::int64_t table_base = t * half;
      for (int d = 0; d < half; ++d) {
        const float c = params.cos_table[table_base + d];
        const float s = params.sin_table[table_base + d];
        const float x1 = AsFloat(a[base + d]);
        const float x2 = AsFloat(a[base + half + d]);
        out[base + d] = ToCompute(alpha * (x1 * c + x2 * s));
        out[base + half + d] = ToCompute(alpha * (-x1 * s + x2 * c));
      }
    }
    return;
  }

  for (int i = 0; i < n; ++i) {
    const float av = AsFloat(a[i]);
    float result = 0.0f;
    switch (params.op) {
      case PointwiseOp::kScale:
        result = alpha * av;
        break;
      case PointwiseOp::kScaleAdd:
        result = alpha * av + beta * AsFloat(b[i]);
        break;
      case PointwiseOp::kGateMul:
        result = Sigmoid(av) * AsFloat(b[i]);
        break;
      case PointwiseOp::kReluSquare: {
        const float relu = av > 0.0f ? av : 0.0f;
        result = relu * relu;
        break;
      }
      case PointwiseOp::kSoftcap: {
        const float cap = alpha;
        result = cap * std::tanh(av / cap);
        break;
      }
      case PointwiseOp::kExp:
        result = std::exp(av);
        break;
      case PointwiseOp::kRsqrt:
        result = 1.0f / std::sqrt(av);
        break;
      case PointwiseOp::kLog:
        result = std::log(av);
        break;
      case PointwiseOp::kRowScale:
        // Unreachable: the row broadcast is handled above, before the loop,
        // because its index expression is not `i`. Named here so the switch
        // stays exhaustive with no `default` arm.
        break;
      case PointwiseOp::kAffine:
        result = alpha * (av - beta);
        break;
      case PointwiseOp::kSigmoid:
        result = Sigmoid(av);
        break;
      case PointwiseOp::kRotatePair:
        // Unreachable: the pair rotation is handled above, where one pass
        // owns both elements of a pair. Named here so the switch stays
        // exhaustive with no `default` arm.
        break;
    }
    out[i] = ToCompute(result);
  }
}

void PointwiseBackward(const PointwiseParams& params, const ComputeType* a,
                       const ComputeType* b, const ComputeType* dy,
                       ComputeType* da, ComputeType* db) {
  const int n = params.count;
  if (n <= 0 || a == nullptr || dy == nullptr) return;
  const float alpha = params.alpha.host();
  const float beta = params.beta.host();

  if (params.op == PointwiseOp::kRowScale) {
    const int row_width = params.row_width;
    if (!ValidRowScaleWidth(n, row_width)) {
      RejectRowScaleWidth("PointwiseBackward", n, row_width);
      return;
    }
    const int rows = n / row_width;
    // `da[r] = sum_c dy[r, c] * b[r, c]` is the per-row reduction of
    // docs/contract.md, the `kRowScale` row. It runs as a loop over the row
    // the caller already gave us, so the forward's broadcast costs no
    // allocation here either.
    if (da != nullptr) {
      for (int r = 0; r < rows; ++r) {
        const std::int64_t base = static_cast<std::int64_t>(r) * row_width;
        double sum = 0.0;
        for (int c = 0; c < row_width; ++c) {
          sum += static_cast<double>(AsFloat(dy[base + c])) *
                 static_cast<double>(AsFloat(b[base + c]));
        }
        da[r] = ToCompute(static_cast<float>(sum));
      }
    }
    if (db != nullptr) {
      for (int i = 0; i < n; ++i) {
        db[i] = ToCompute(AsFloat(a[i / row_width]) * AsFloat(dy[i]));
      }
    }
    return;
  }

  if (params.op == PointwiseOp::kRotatePair) {
    if (params.cos_table == nullptr || params.sin_table == nullptr) return;
    if (!ValidRotate(n, params)) {
      RejectRotate("PointwiseBackward", params);
      return;
    }
    if (da == nullptr) return;
    // The transposed rotation: the rotation is linear, so the backward reads
    // `dy` and never `a` (docs/contract.md, the `kRotatePair` row).
    const int width = params.row_width;
    const int half = width / 2;
    const int rows = n / width;
    for (int r = 0; r < rows; ++r) {
      const std::int64_t base = static_cast<std::int64_t>(r) * width;
      const std::int64_t t = static_cast<std::int64_t>(r / params.heads) %
                             static_cast<std::int64_t>(params.seq);
      const std::int64_t table_base = t * half;
      for (int d = 0; d < half; ++d) {
        const float c = params.cos_table[table_base + d];
        const float s = params.sin_table[table_base + d];
        const float g1 = AsFloat(dy[base + d]);
        const float g2 = AsFloat(dy[base + half + d]);
        da[base + d] = ToCompute(alpha * (g1 * c - g2 * s));
        da[base + half + d] = ToCompute(alpha * (g1 * s + g2 * c));
      }
    }
    return;
  }

  for (int i = 0; i < n; ++i) {
    const float av = AsFloat(a[i]);
    const float dyv = AsFloat(dy[i]);
    switch (params.op) {
      case PointwiseOp::kScale:
        if (da != nullptr) da[i] = ToCompute(alpha * dyv);
        break;
      case PointwiseOp::kScaleAdd:
        if (da != nullptr) da[i] = ToCompute(alpha * dyv);
        if (db != nullptr) db[i] = ToCompute(beta * dyv);
        break;
      case PointwiseOp::kGateMul: {
        const float sig = Sigmoid(av);
        const float bv = AsFloat(b[i]);
        if (da != nullptr) da[i] = ToCompute(dyv * bv * sig * (1.0f - sig));
        if (db != nullptr) db[i] = ToCompute(dyv * sig);
        break;
      }
      case PointwiseOp::kReluSquare:
        if (da != nullptr) {
          da[i] = ToCompute(av > 0.0f ? dyv * 2.0f * av : 0.0f);
        }
        break;
      case PointwiseOp::kSoftcap: {
        if (da != nullptr) {
          const float cap = alpha;
          const float t = std::tanh(av / cap);
          da[i] = ToCompute(dyv * (1.0f - t * t));
        }
        break;
      }
      case PointwiseOp::kExp:
        // d/da exp(a) = exp(a), recomputed from `a`. The contract says the
        // backward reads its operands and never `out`, so a fused override and
        // a composition can share one workspace
        // (docs/contract.md, the parameter block).
        if (da != nullptr) da[i] = ToCompute(dyv * std::exp(av));
        break;
      case PointwiseOp::kRsqrt: {
        // d/da a^(-1/2) = -0.5 * a^(-3/2), recomputed from `a`.
        if (da != nullptr) {
          const float r = 1.0f / std::sqrt(av);
          da[i] = ToCompute(-0.5f * dyv * r * r * r);
        }
        break;
      }
      case PointwiseOp::kLog:
        if (da != nullptr) da[i] = ToCompute(dyv / av);
        break;
      case PointwiseOp::kRowScale:
        // Unreachable: handled above, as in the forward.
        break;
      case PointwiseOp::kAffine:
        if (da != nullptr) da[i] = ToCompute(alpha * dyv);
        break;
      case PointwiseOp::kSigmoid: {
        const float sig = Sigmoid(av);
        if (da != nullptr) da[i] = ToCompute(dyv * sig * (1.0f - sig));
        break;
      }
      case PointwiseOp::kRotatePair:
        // Unreachable: handled above, as in the forward.
        break;
    }
  }
}

// ---------------------------------------------------------------------------
// Classifier (logit softcap + cross-entropy + vocab slice)
// ---------------------------------------------------------------------------

void ClassifierForward(const ClassifierParams& params,
                       const ComputeType* logits, const int* targets,
                       float* losses, float* stats) {
  ConfigureThreads();
  const int rows = params.rows;
  const int vocab = params.vocab_size;
  const int padded =
      params.padded_vocab_size > 0 ? params.padded_vocab_size : vocab;
  if (rows <= 0 || vocab <= 0) return;
  const float cap = params.softcap;
#pragma omp parallel
  {
    // The softcap is computed once per element, then the max and the sum walk
    // the cached values. The arithmetic is the shipped arithmetic.
    std::vector<float> z(vocab);
#pragma omp for schedule(static)
    for (int r = 0; r < rows; ++r) {
      const int target = targets[r];
      if (target == params.ignore_index) {
        losses[r] = 0.0f;
        continue;
      }
      const std::int64_t base = static_cast<std::int64_t>(r) * padded;
      // Softcap only the real vocabulary; the padded tail is never read.
      float row_max = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < vocab; ++j) {
        const float zj = cap * std::tanh(AsFloat(logits[base + j]) / cap);
        z[j] = zj;
        if (zj > row_max) row_max = zj;
      }
      double sum_exp = 0.0;
      for (int j = 0; j < vocab; ++j) {
        sum_exp += std::exp(static_cast<double>(z[j] - row_max));
      }
      // An out-of-range target contributes a zero, which is the behavior the
      // composition defines (`src/graph/ops.cc`, `ClassifierForward`). The read
      // used to be unguarded, which is undefined for an id the caller should
      // not produce but the RL stage did.
      const float target_z = (target >= 0 && target < vocab) ? z[target] : 0.0f;
      const float loss =
          static_cast<float>(std::log(sum_exp)) + row_max - target_z;
      losses[r] = loss;
      // The pair the backward would rebuild. This backend accumulates the sum
      // in double, so the stored value is the float-rounded sum and not the
      // double one; the backward widens it back. The two paths therefore agree
      // to the last bit of a float and not past it.
      if (stats != nullptr) {
        stats[2 * r] = row_max;
        stats[2 * r + 1] = static_cast<float>(sum_exp);
      }
    }
  }
}

void ClassifierBackward(const ClassifierParams& params,
                        const ComputeType* logits, const int* targets,
                        ComputeType* dlogits, const float* stats,
                        float dlogit_scale) {
  ConfigureThreads();
  const int rows = params.rows;
  const int vocab = params.vocab_size;
  const int padded =
      params.padded_vocab_size > 0 ? params.padded_vocab_size : vocab;
  if (rows <= 0 || vocab <= 0) return;
  const float cap = params.softcap;
  // Optional per-row weights. A null pointer keeps the unweighted arithmetic
  // exactly as it was.
  const float* row_scale = params.row_scale;
#pragma omp parallel
  {
    // `probs` holds the softcapped logit and `sech2` holds 1 - tanh^2, so each
    // element needs one tanh. The two exponentials of the shipped code stay
    // separate: the sum uses the double overload and the output uses the
    // float overload, exactly as the shipped code does.
    std::vector<float> probs(vocab);
    std::vector<float> sech2(vocab);
#pragma omp for schedule(static)
    for (int r = 0; r < rows; ++r) {
      const std::int64_t base = static_cast<std::int64_t>(r) * padded;
      const int target = targets[r];
      if (target == params.ignore_index) {
        for (int j = 0; j < padded; ++j) dlogits[base + j] = ToCompute(0.0f);
        continue;
      }
      float row_max = -std::numeric_limits<float>::infinity();
      if (stats != nullptr) {
        // The forward's pair, widened back to the working type. One pass over
        // the row replaces the two the rebuild needs.
        row_max = stats[2 * r];
      }
      for (int j = 0; j < vocab; ++j) {
        const float t = std::tanh(AsFloat(logits[base + j]) / cap);
        sech2[j] = 1.0f - t * t;
        const float z = cap * t;
        probs[j] = z;
        if (stats == nullptr && z > row_max) row_max = z;
      }
      double sum_exp = 0.0;
      if (stats != nullptr) {
        sum_exp = stats[2 * r + 1];
      } else {
        for (int j = 0; j < vocab; ++j) {
          sum_exp += std::exp(static_cast<double>(probs[j] - row_max));
        }
      }
      const float inv = static_cast<float>(1.0 / sum_exp);
      // The last multiply carries the caller's loss normalization. It keeps the
      // two roundings a separate scale pass had: the value rounds to the
      // compute type and the scale multiplies that rounded value, so a bf16
      // build keeps the bits it shipped with.
      if (row_scale != nullptr) {
        const float scale = row_scale[r];
        for (int j = 0; j < vocab; ++j) {
          const float p = std::exp(probs[j] - row_max) * inv;
          const float onehot = (j == target) ? 1.0f : 0.0f;
          // dL/d(raw logit) = (softmax - onehot) * d(softcap)/d(raw), then
          // the per-row weight multiplies the whole row.
          dlogits[base + j] =
              ToCompute(AsFloat(ToCompute((p - onehot) * sech2[j] * scale)) *
                        dlogit_scale);
        }
      } else {
        for (int j = 0; j < vocab; ++j) {
          const float p = std::exp(probs[j] - row_max) * inv;
          const float onehot = (j == target) ? 1.0f : 0.0f;
          // dL/d(raw logit) = (softmax - onehot) * d(softcap)/d(raw).
          dlogits[base + j] = ToCompute(
              AsFloat(ToCompute((p - onehot) * sech2[j])) * dlogit_scale);
        }
      }
      // The padded vocabulary tail is always zero.
      for (int j = vocab; j < padded; ++j) dlogits[base + j] = ToCompute(0.0f);
    }
  }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

void SampleTokens(const SampleTokensParams& params, const ComputeType* logits,
                  const float* quantiles, int* token_ids) {
  const int rows = params.rows;
  const int vocab = params.vocab_size;
  const int padded =
      params.padded_vocab_size > 0 ? params.padded_vocab_size : vocab;
  if (rows <= 0 || vocab <= 0 || logits == nullptr || token_ids == nullptr) {
    return;
  }
  const float cap = params.softcap;
  for (int row = 0; row < rows; ++row) {
    const ComputeType* lrow = logits + static_cast<std::int64_t>(row) * padded;
    if (!(params.temperature > 0.0f)) {
      int best = 0;
      float best_value = cap * std::tanh(AsFloat(lrow[0]) / cap);
      for (int i = 1; i < vocab; ++i) {
        const float value = cap * std::tanh(AsFloat(lrow[i]) / cap);
        if (value > best_value) {
          best_value = value;
          best = i;
        }
      }
      token_ids[row] = best;
      continue;
    }
    std::vector<float> scores(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
      scores[static_cast<std::size_t>(i)] =
          cap * std::tanh(AsFloat(lrow[i]) / cap);
    }
    const int top_k = params.top_k;
    if (top_k > 0 && top_k < vocab) {
      std::vector<float> sorted = scores;
      std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1),
                       sorted.end(), std::greater<float>());
      const float threshold = sorted[top_k - 1];
      for (int i = 0; i < vocab; ++i) {
        if (scores[static_cast<std::size_t>(i)] < threshold) {
          scores[static_cast<std::size_t>(i)] =
              -std::numeric_limits<float>::infinity();
        }
      }
    }
    const float inv_temp = 1.0f / params.temperature;
    float max_score = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
      scores[static_cast<std::size_t>(i)] *= inv_temp;
      if (scores[static_cast<std::size_t>(i)] > max_score) {
        max_score = scores[static_cast<std::size_t>(i)];
      }
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
      scores[static_cast<std::size_t>(i)] =
          std::exp(scores[static_cast<std::size_t>(i)] - max_score);
      sum += scores[static_cast<std::size_t>(i)];
    }
    const float quantile = quantiles != nullptr ? quantiles[row] : 0.0f;
    const float r = quantile * static_cast<float>(sum);
    float cumulative = 0.0f;
    int chosen = vocab - 1;
    for (int i = 0; i < vocab; ++i) {
      cumulative += scores[static_cast<std::size_t>(i)];
      if (r <= cumulative) {
        chosen = i;
        break;
      }
    }
    token_ids[row] = chosen;
  }
}

void EmbeddingForward(int tokens, int dim, const int* ids,
                      const ComputeType* table, ComputeType* out) {
  if (tokens <= 0 || dim <= 0) return;
  for (int i = 0; i < tokens; ++i) {
    const std::int64_t src = static_cast<std::int64_t>(ids[i]) * dim;
    const std::int64_t dst = static_cast<std::int64_t>(i) * dim;
    for (int d = 0; d < dim; ++d) out[dst + d] = table[src + d];
  }
}

void EmbeddingBackward(int tokens, int dim, const int* ids,
                       const ComputeType* dout, float* dtable) {
  if (tokens <= 0 || dim <= 0) return;
  // Add every token row to the dense gradient buffer. The caller clears the
  // buffer once with ZeroGrad, so repeated backward calls sum. A duplicate id
  // adds every occurrence. The scatter-add needs no zeroing pass.
  for (int i = 0; i < tokens; ++i) {
    float* row = dtable + static_cast<std::int64_t>(ids[i]) * dim;
    const std::int64_t src = static_cast<std::int64_t>(i) * dim;
    for (int d = 0; d < dim; ++d) {
      row[d] += AsFloat(dout[src + d]);
    }
  }
}

// ---------------------------------------------------------------------------
// AdamW
// ---------------------------------------------------------------------------

namespace {

// The gradient clip scale of one update. A caller may keep the norm on the
// "device" instead of reading it back; this backend's device memory is host
// memory, so the device scalar is an ordinary pointer. Both forms stay here,
// so the two optimizer families cannot drift.
inline float GradScale(const AdamWParams& params) {
  return params.grad_scale.host();
}

inline float GradScale(const MuonParams& params) {
  return params.grad_scale.host();
}

}  // namespace

void AdamWUpdate(int n, const AdamWParams& params, float* master,
                 ComputeType* value, const float* g, float* m, float* v) {
  if (n <= 0) return;
  const float bias1 =
      1.0f - std::pow(params.beta1, static_cast<float>(params.step));
  const float bias2 =
      1.0f - std::pow(params.beta2, static_cast<float>(params.step));
  const float step_size = params.lr / bias1;
  for (int i = 0; i < n; ++i) {
    // The clip scale rides on the gradient read, so the decoupled weight decay
    // below stays unscaled (one when the clip is inactive).
    const float grad = g[i] * GradScale(params);
    // Decoupled weight decay, applied to the fp32 master before the update.
    float pi = master[i] * (1.0f - params.lr * params.weight_decay);
    const float mi = m[i] + (1.0f - params.beta1) * (grad - m[i]);
    const float vi = v[i] + (1.0f - params.beta2) * (grad * grad - v[i]);
    m[i] = mi;
    v[i] = vi;
    const float denom = std::sqrt(vi / bias2) + params.eps;
    pi -= step_size * (mi / denom);
    master[i] = pi;
    value[i] = ToCompute(pi);
  }
}

// ---------------------------------------------------------------------------
// Muon (momentum -> Polar Express -> variance reduction -> cautious update)
// ---------------------------------------------------------------------------

namespace {

// Float matrix multiply used by MuonUpdate. The optimizer working state stays
// fp32 even when the model compute tensors use bf16.
//
// The fp32 build forwards to the tuned `Gemm`, whose operands are `ComputeType`
// (that is, `float`), so the fp32 optimizer arithmetic is unchanged. The bf16
// build cannot call it, because its operands are not `float`, so it uses a
// plain double-accumulator loop.
void MuonMatmul(int m, int n, int k, const float* a, const float* b, float* c,
                bool transpose_a, bool transpose_b) {
  // The operands are the fp32 Muon momentum, and the dense GEMM takes a float
  // operand directly, so this uses the blocked path in every build. A naive
  // loop here made the Newton-Schulz iterations the slowest part of the trace
  // by an order of magnitude.
  GemmParams params;
  params.m = m;
  params.n = n;
  params.k = k;
  params.alpha = 1.0f;
  params.beta = 0.0f;
  params.transpose_a = transpose_a;
  params.transpose_b = transpose_b;
  GemmImpl<float, float>(GemmMode::kForward, params, a, b, c);
}

}  // namespace

void MuonUpdate(const MuonParams& params, const float* stacked_grads,
                float* stacked_master, ComputeType* stacked_values, float* buf1,
                float* buf2) {
  ConfigureThreads();
  const int num_params = params.num_params > 0 ? params.num_params : 1;
  const int rows = params.rows;
  const int cols = params.cols;
  if (rows <= 0 || cols <= 0) return;
  const std::size_t mat = static_cast<std::size_t>(rows) * cols;
  const int ns_steps = std::min(std::max(params.ns_steps, 0), 5);
  const bool reduce_cols =
      params.red_dim == -1 || (params.red_dim != -2 && rows >= cols);
  const bool tall = rows > cols;

  // The variance reduction runs along the rows or the columns. Call that axis
  // "lines" and the other axis "k": a line is one row when `reduce_cols` is
  // true, and one column otherwise. `line_stride` and `k_stride` address
  // element (line, k) of the row-major matrix without a branch in the loop.
  const int lines = reduce_cols ? rows : cols;
  const int line_len = reduce_cols ? cols : rows;
  const int line_stride = reduce_cols ? cols : 1;
  const int k_stride = reduce_cols ? 1 : cols;

  const int k_extent = std::min(rows, cols);
  std::vector<float> x(mat, 0.0f);
  std::vector<float> a_mat(static_cast<std::size_t>(k_extent) * k_extent, 0.0f);
  std::vector<float> a2_mat(static_cast<std::size_t>(k_extent) * k_extent,
                            0.0f);
  std::vector<float> b_mat(static_cast<std::size_t>(k_extent) * k_extent, 0.0f);
  std::vector<float> prod(mat, 0.0f);

  for (int m = 0; m < num_params; ++m) {
    const std::size_t off = static_cast<std::size_t>(m) * mat;
    const float* grad = stacked_grads + off;
    float* master = stacked_master + off;
    ComputeType* value = stacked_values + off;
    float* momentum_buf = buf1 + off;
    float* second_buf =
        buf2 + static_cast<std::size_t>(m) * (reduce_cols ? rows : cols);

    // Nesterov momentum: update the first moment, then the accelerated
    // gradient.
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < mat; ++i) {
      const float gr = grad[i] * GradScale(params);
      momentum_buf[i] =
          momentum_buf[i] + (1.0f - params.momentum) * (gr - momentum_buf[i]);
      x[i] = params.nesterov ? (1.0f - params.momentum) * gr +
                                   params.momentum * momentum_buf[i]
                             : momentum_buf[i];
    }

    // MuonEq row equilibration: rescale each row to the mean row norm.
    double frob_eq = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : frob_eq)
    for (std::size_t i = 0; i < mat; ++i) {
      frob_eq += static_cast<double>(x[i]) * x[i];
    }
    const float target = static_cast<float>(std::sqrt(frob_eq)) /
                         std::sqrt(static_cast<float>(rows));
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
      double row_sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        const float xv = x[static_cast<std::size_t>(r) * cols + c];
        row_sq += static_cast<double>(xv) * xv;
      }
      const float row_norm =
          std::max(static_cast<float>(std::sqrt(row_sq)), 1e-6f);
      const float s = target / row_norm;
      for (int c = 0; c < cols; ++c) {
        x[static_cast<std::size_t>(r) * cols + c] *= s;
      }
    }

    // Normalise the Frobenius norm before the polar iterations.
    double frob_pre = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : frob_pre)
    for (std::size_t i = 0; i < mat; ++i) {
      frob_pre += static_cast<double>(x[i]) * x[i];
    }
    const float div = static_cast<float>(std::sqrt(frob_pre)) * 1.01f + 1e-6f;
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < mat; ++i) x[i] /= div;

    // Polar Express orthogonalisation.
    for (int it = 0; it < ns_steps; ++it) {
      const float ca = kPolarCoeffs[it][0];
      const float cb = kPolarCoeffs[it][1];
      const float cc = kPolarCoeffs[it][2];
      if (tall) {
        // A = X^T X (cols x cols)
        MuonMatmul(cols, cols, rows, x.data(), x.data(), a_mat.data(), true,
                   false);
        MuonMatmul(cols, cols, cols, a_mat.data(), a_mat.data(), a2_mat.data(),
                   false, false);
        for (int i = 0; i < cols; ++i) {
          for (int j = 0; j < cols; ++j) {
            const std::size_t ij = static_cast<std::size_t>(i) * cols + j;
            b_mat[ij] = cb * a_mat[ij] + cc * a2_mat[ij];
          }
        }
        MuonMatmul(rows, cols, cols, x.data(), b_mat.data(), prod.data(), false,
                   false);
        for (std::size_t i = 0; i < mat; ++i) x[i] = ca * x[i] + prod[i];
      } else {
        // A = X X^T (rows x rows)
        MuonMatmul(rows, rows, cols, x.data(), x.data(), a_mat.data(), false,
                   true);
        MuonMatmul(rows, rows, rows, a_mat.data(), a_mat.data(), a2_mat.data(),
                   false, false);
        for (int i = 0; i < rows; ++i) {
          for (int j = 0; j < rows; ++j) {
            const std::size_t ij = static_cast<std::size_t>(i) * rows + j;
            b_mat[ij] = cb * a_mat[ij] + cc * a2_mat[ij];
          }
        }
        MuonMatmul(rows, cols, rows, b_mat.data(), x.data(), prod.data(), false,
                   false);
        for (std::size_t i = 0; i < mat; ++i) x[i] = ca * x[i] + prod[i];
      }
    }

    // Muon+ renormalisation: snap the norm to sqrt(min(rows, cols)).
    double frob_post = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : frob_post)
    for (std::size_t i = 0; i < mat; ++i) {
      frob_post += static_cast<double>(x[i]) * x[i];
    }
    const float target_norm =
        std::sqrt(static_cast<float>(std::min(rows, cols)));
    const float frob_norm = static_cast<float>(std::sqrt(frob_post));
    const float scale = target_norm / std::max(frob_norm, 1e-6f);
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < mat; ++i) x[i] *= scale;

    // NorMuon variance reduction with a factored second moment along one axis.
    std::vector<float> v_mean(lines, 0.0f);
    std::vector<float> step_size(lines, 0.0f);
    double sum_vmean = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum_vmean)
    for (int line = 0; line < lines; ++line) {
      double s = 0.0;
      for (int k = 0; k < line_len; ++k) {
        const float xv = x[static_cast<std::size_t>(line) * line_stride +
                           static_cast<std::size_t>(k) * k_stride];
        s += static_cast<double>(xv) * xv;
      }
      v_mean[line] = static_cast<float>(s / line_len);
      sum_vmean += v_mean[line];
    }
    const float v_norm =
        std::sqrt(static_cast<float>(sum_vmean) * static_cast<float>(line_len));
#pragma omp parallel for schedule(static)
    for (int line = 0; line < lines; ++line) {
      second_buf[line] =
          second_buf[line] +
          (1.0f - params.beta2) * (v_mean[line] - second_buf[line]);
      step_size[line] = 1.0f / std::sqrt(std::max(second_buf[line], 1e-10f));
    }
    double sum_scaled = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : sum_scaled)
    for (int line = 0; line < lines; ++line) {
      sum_scaled +=
          static_cast<double>(v_mean[line] * static_cast<float>(line_len)) *
          step_size[line] * step_size[line];
    }
    const float denom =
        std::max(static_cast<float>(std::sqrt(sum_scaled)), 1e-10f);
    // Fold the global renormalisation into the per-line step size, then scale
    // the whole matrix along the reduction axis.
    const float v_scale = v_norm / denom;
#pragma omp parallel for schedule(static)
    for (int line = 0; line < lines; ++line) step_size[line] *= v_scale;
#pragma omp parallel for schedule(static)
    for (int line = 0; line < lines; ++line) {
      const float s = step_size[line];
      for (int k = 0; k < line_len; ++k) {
        x[static_cast<std::size_t>(line) * line_stride +
          static_cast<std::size_t>(k) * k_stride] *= s;
      }
    }

    // Cautious weight decay + parameter update, accumulated in the fp32 master
    // and mirrored into the compute copy.
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < mat; ++i) {
      const float pv = master[i];
      const float gv = x[i];
      const float decay =
          (gv * pv >= 0.0f) ? params.lr * params.weight_decay * pv : 0.0f;
      const float pi = pv - params.lr * gv - decay;
      master[i] = pi;
      value[i] = ToCompute(pi);
    }
  }
}

void OptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                    const MuonGroupArgs* muon, int muon_count) {
  // One stream and one queue of loops, so the two halves run in the order the
  // caller stated them: the AdamW parameters, then the Muon groups. The
  // reference backend has nothing to overlap them on, and the answer is the
  // answer the two single-family entries give when a caller writes the loops
  // itself.
  if (adamw != nullptr) {
    for (int i = 0; i < adamw_count; ++i) {
      const AdamWGroupArgs& record = adamw[i];
      AdamWUpdate(record.n, record.params, record.master, record.value,
                  record.grads, record.m, record.v);
    }
  }
  if (muon == nullptr) return;
  for (int i = 0; i < muon_count; ++i) {
    const MuonGroupArgs& group = muon[i];
    MuonUpdate(group.params, group.stacked_grads, group.stacked_master,
               group.stacked_values, group.buf1, group.buf2);
  }
}

// ---------------------------------------------------------------------------
// Reductions (the primitive tier's two entries)
// ---------------------------------------------------------------------------
//
// `RowReduce` is the highest-risk line in the seam: one
// descriptor serves RmsNorm's sum of squares, QkPrep's `head_dim` slice inside
// a wider row, and the Classifier's vocabulary-offset row reduction, so one
// indexing mistake reaches all three operators at once. It is written exactly
// as the descriptor reads it: segment `s` starts at `offset + s * count *
// stride` and walks `count` elements `stride` apart.
//
// `SpanReduce` is the ragged sibling: the span pointers and their lengths live
// in memory the caller filled, so nothing here returns to the host for them and
// nothing allocates. The order across spans is span 0 first, which is what
// makes this backend's answer reproducible; the seam says the order is
// unspecified, so a device that sums in another order is gated by a tolerance
// and not by bytes.

void RowReduce(const RowReduceParams& params, const ComputeType* a,
               float* out) {
  const int n_out = params.n_out;
  const int count = params.count;
  if (n_out <= 0 || count <= 0 || a == nullptr || out == nullptr) return;
  // A non-positive stride would fold every segment onto one element; the seam
  // declares 1 as the dense default and a caller has no reason to pass 0.
  const std::int64_t stride = params.stride > 0 ? params.stride : 1;
  const std::int64_t pitch = static_cast<std::int64_t>(count) * stride;
  for (int s = 0; s < n_out; ++s) {
    const ComputeType* seg =
        a + params.offset + static_cast<std::int64_t>(s) * pitch;
    switch (params.op) {
      case ReduceOp::kSumSq: {
        double sum = 0.0;
        for (int j = 0; j < count; ++j) {
          const double v = AsFloat(seg[static_cast<std::int64_t>(j) * stride]);
          sum += v * v;
        }
        out[s] = static_cast<float>(sum);
        break;
      }
      case ReduceOp::kSum: {
        double sum = 0.0;
        for (int j = 0; j < count; ++j) {
          sum += static_cast<double>(
              AsFloat(seg[static_cast<std::int64_t>(j) * stride]));
        }
        out[s] = static_cast<float>(sum);
        break;
      }
      case ReduceOp::kMax: {
        float best = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < count; ++j) {
          const float v = AsFloat(seg[static_cast<std::int64_t>(j) * stride]);
          if (v > best) best = v;
        }
        out[s] = best;
        break;
      }
      case ReduceOp::kLogSumExp: {
        // Max-stable: the row maximum is subtracted before the exponential and
        // added back, so a row of large logits does not overflow and the result
        // is the natural log of the sum of exponentials.
        float best = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < count; ++j) {
          const float v = AsFloat(seg[static_cast<std::int64_t>(j) * stride]);
          if (v > best) best = v;
        }
        double sum = 0.0;
        for (int j = 0; j < count; ++j) {
          const float v = AsFloat(seg[static_cast<std::int64_t>(j) * stride]);
          sum += std::exp(static_cast<double>(v - best));
        }
        out[s] = best + static_cast<float>(std::log(sum));
        break;
      }
    }
  }
}

void SpanReduce(const SpanReduceParams& params, const ComputeType* const* spans,
                const ComputeType* const* other, float* out) {
  if (out == nullptr) return;
  double acc = 0.0;
  if (spans != nullptr && params.counts != nullptr) {
    for (int s = 0; s < params.num_spans; ++s) {
      const ComputeType* span = spans[s];
      const int n = params.counts[s];
      if (span == nullptr || n <= 0) continue;
      const ComputeType* second = other != nullptr ? other[s] : nullptr;
      if (second == nullptr) {
        for (int i = 0; i < n; ++i) {
          acc += static_cast<double>(AsFloat(span[i]));
        }
      } else {
        // One entry point serves a plain sum and a dot: the second list is the
        // same ragged shape, so the per-span reduction of the pair is a dot.
        for (int i = 0; i < n; ++i) {
          acc += static_cast<double>(AsFloat(span[i])) *
                 static_cast<double>(AsFloat(second[i]));
        }
      }
    }
  }
  const float value = params.scale * static_cast<float>(acc);
  out[0] = params.accumulate ? out[0] + value : value;
}

// ---------------------------------------------------------------------------
// GradNorm (gradient-norm reporting and the clip scale)
// ---------------------------------------------------------------------------

void GradNorm(const float* const* grads, const int* counts, int num_spans,
              float clip, float* out_norm, float* out_scale) {
  if (grads == nullptr || counts == nullptr || num_spans <= 0) return;
  double sum_sq = 0.0;
  for (int s = 0; s < num_spans; ++s) {
    const float* span = grads[s];
    if (span == nullptr) continue;
    const int n = counts[s];
    for (int i = 0; i < n; ++i) {
      const double v = span[i];
      sum_sq += v * v;
    }
  }
  const float norm = static_cast<float>(std::sqrt(sum_sq));
  if (out_norm != nullptr) out_norm[0] = norm;
  if (out_scale != nullptr) {
    out_scale[0] = (clip > 0.0f && norm > clip) ? (clip / norm) : 1.0f;
  }
}

void ScalarDot(const ComputeType* a, const ComputeType* b, int n, float* out,
               float scale, bool accumulate) {
  if (n <= 0) return;
  double dot = 0.0;
  for (int i = 0; i < n; ++i) {
    dot +=
        static_cast<double>(AsFloat(a[i])) * static_cast<double>(AsFloat(b[i]));
  }
  const float value = scale * static_cast<float>(dot);
  out[0] = accumulate ? out[0] + value : value;
}

void SumFp32(const float* src, int n, float* out, double scale,
             bool accumulate) {
  if (n <= 0 || src == nullptr || out == nullptr) return;
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += static_cast<double>(src[i]);
  const float value = static_cast<float>(scale * sum);
  out[0] = accumulate ? out[0] + value : value;
}

void ValueGateForward(int rows, int hidden, int num_kv_heads, int head_dim,
                      const ComputeType* h, const ComputeType* ve,
                      const ComputeType* gate_w, ComputeType* v,
                      ComputeType* gate_out) {
  constexpr int kChannels = 12;
  if (rows <= 0 || hidden < kChannels || num_kv_heads <= 0 || head_dim <= 0) {
    return;
  }
  const int kv_dim = num_kv_heads * head_dim;
  for (int m = 0; m < rows; ++m) {
    const ComputeType* hrow = h + static_cast<std::int64_t>(m) * hidden;
    for (int kh = 0; kh < num_kv_heads; ++kh) {
      const ComputeType* wrow = gate_w + kh * kChannels;
      float pre = 0.0f;
      for (int j = 0; j < kChannels; ++j) {
        pre += AsFloat(hrow[j]) * AsFloat(wrow[j]);
      }
      const float gate = 3.0f / (1.0f + std::exp(-pre));
      gate_out[static_cast<std::int64_t>(m) * num_kv_heads + kh] =
          ToCompute(gate);
      ComputeType* vrow = v + static_cast<std::int64_t>(m) * kv_dim +
                          static_cast<std::int64_t>(kh) * head_dim;
      const ComputeType* verow = ve + static_cast<std::int64_t>(m) * kv_dim +
                                 static_cast<std::int64_t>(kh) * head_dim;
      for (int d = 0; d < head_dim; ++d) {
        vrow[d] = ToCompute(AsFloat(vrow[d]) + gate * AsFloat(verow[d]));
      }
    }
  }
}

void ValueGateBackward(int rows, int hidden, int num_kv_heads, int head_dim,
                       const ComputeType* h, const ComputeType* ve,
                       const ComputeType* gate_w, const ComputeType* gate,
                       const ComputeType* dv, float* gate_w_grad,
                       ComputeType* dh, ComputeType* dve) {
  constexpr int kChannels = 12;
  if (rows <= 0 || hidden < kChannels || num_kv_heads <= 0 || head_dim <= 0) {
    return;
  }
  const int kv_dim = num_kv_heads * head_dim;
  for (int m = 0; m < rows; ++m) {
    const ComputeType* hrow = h + static_cast<std::int64_t>(m) * hidden;
    ComputeType* dhrow = dh + static_cast<std::int64_t>(m) * hidden;
    for (int kh = 0; kh < num_kv_heads; ++kh) {
      const std::int64_t off = static_cast<std::int64_t>(m) * kv_dim +
                               static_cast<std::int64_t>(kh) * head_dim;
      const float g =
          AsFloat(gate[static_cast<std::int64_t>(m) * num_kv_heads + kh]);
      double dgate = 0.0;
      for (int d = 0; d < head_dim; ++d) {
        const float dvd = AsFloat(dv[off + d]);
        dgate += static_cast<double>(dvd) *
                 static_cast<double>(AsFloat(ve[off + d]));
        dve[off + d] = ToCompute(g * dvd);
      }
      const float dpre = static_cast<float>(dgate) * g * (1.0f - g / 3.0f);
      for (int j = 0; j < kChannels; ++j) {
        gate_w_grad[kh * kChannels + j] += dpre * AsFloat(hrow[j]);
        dhrow[j] = ToCompute(AsFloat(dhrow[j]) +
                             dpre * AsFloat(gate_w[kh * kChannels + j]));
      }
    }
  }
}

// The smear, the reference form of the family. It walks rows in order, so the
// two parameter gradients and the input gradient come out in the order the
// model's arithmetic was defined. A device that runs the family in parallel
// keeps that order where the contract can see it.
void SmearForward(const SmearParams& params, const ComputeType* emb_norm,
                  const ComputeType* gate_w, ComputeType* x0, float* sig) {
  if (params.batch <= 0 || params.seq <= 0 || params.hidden <= 0) return;
  if (params.hidden < params.channels || params.channels <= 0) return;
  const std::int64_t rows = params.rows();
  const std::int64_t hidden = params.hidden;
  // Resolved once, outside the row loop: the coefficient is either a host
  // scalar or a device view, and `host()` reads `*dev` when it is the latter.
  const float lambda = params.lambda.host();
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::int64_t base = row * hidden;
    const bool first = row % params.seq == 0;
    float pre = 0.0f;
    if (!first) {
      for (int j = 0; j < params.channels; ++j) {
        pre += AsFloat(emb_norm[base + j]) * AsFloat(gate_w[j]);
      }
    }
    const float s = first ? 0.0f : 1.0f / (1.0f + std::exp(-pre));
    if (sig != nullptr) sig[row] = s;
    const float gate = lambda * s;
    for (std::int64_t j = 0; j < hidden; ++j) {
      const float previous =
          first ? 0.0f : AsFloat(emb_norm[base - hidden + j]);
      x0[base + j] = ToCompute(AsFloat(emb_norm[base + j]) + gate * previous);
    }
  }
}

void SmearDecodeForward(const SmearDecodeParams& params,
                        const ComputeType* emb_norm, const ComputeType* prev,
                        const ComputeType* gate_w, ComputeType* x0,
                        ComputeType* prev_out, float* sig) {
  if (params.rows <= 0 || params.hidden <= 0 || params.channels <= 0) return;
  if (params.hidden < params.channels) return;
  const std::int64_t rows = params.rows;
  const std::int64_t hidden = params.hidden;
  const float lambda = params.lambda.host();
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::int64_t base = row * hidden;
    float pre = 0.0f;
    for (int j = 0; j < params.channels; ++j) {
      pre += AsFloat(emb_norm[base + j]) * AsFloat(gate_w[j]);
    }
    const float s = 1.0f / (1.0f + std::exp(-pre));
    if (sig != nullptr) sig[row] = s;
    const float gate = lambda * s;
    for (std::int64_t j = 0; j < hidden; ++j) {
      const float cur = AsFloat(emb_norm[base + j]);
      const float previous = prev != nullptr ? AsFloat(prev[base + j]) : 0.0f;
      x0[base + j] = ToCompute(cur + gate * previous);
      if (prev_out != nullptr) prev_out[base + j] = emb_norm[base + j];
    }
  }
}

void SmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                   const ComputeType* gate_w, const float* sig,
                   const ComputeType* d_x0, float* gate_w_grad,
                   float* lambda_grad, ComputeType* de) {
  if (params.batch <= 0 || params.seq <= 0 || params.hidden <= 0) return;
  if (params.hidden < params.channels || params.channels <= 0) return;
  const std::int64_t rows = params.rows();
  const std::int64_t hidden = params.hidden;
  const float lambda = params.lambda.host();
  double dlambda = 0.0;
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::int64_t base = row * hidden;
    const bool first = row % params.seq == 0;
    const bool tail = row % params.seq == params.seq - 1;
    // de starts as d_x0, then takes the gate term of this row and, last, the
    // gate term the following row points back with. The order is the order the
    // graph adds them in, so the bytes match the tree this replaced.
    for (std::int64_t j = 0; j < hidden; ++j) de[base + j] = d_x0[base + j];
    const float s = first ? 0.0f : sig[row];
    if (!first) {
      double dgate = 0.0;
      for (std::int64_t j = 0; j < hidden; ++j) {
        dgate += static_cast<double>(AsFloat(d_x0[base + j])) *
                 static_cast<double>(AsFloat(emb_norm[base - hidden + j]));
      }
      const float dgate_f = static_cast<float>(dgate);
      dlambda += static_cast<double>(dgate_f) * s;
      const float dpre = dgate_f * lambda * s * (1.0f - s);
      for (int j = 0; j < params.channels; ++j) {
        gate_w_grad[j] += dpre * AsFloat(emb_norm[base + j]);
        de[base + j] =
            ToCompute(AsFloat(de[base + j]) + dpre * AsFloat(gate_w[j]));
      }
    }
    if (!tail) {
      const float gate_next = lambda * sig[row + 1];
      for (std::int64_t j = 0; j < hidden; ++j) {
        de[base + j] = ToCompute(AsFloat(de[base + j]) +
                                 gate_next * AsFloat(d_x0[base + hidden + j]));
      }
    }
  }
  *lambda_grad += static_cast<float>(dlambda);
}

void SmearNormBackward(const SmearNormBackwardParams& params,
                       const ComputeType* emb_raw, const ComputeType* emb_norm,
                       const ComputeType* gate_w, const float* sig,
                       const float* rstd, const ComputeType* d_x0,
                       float* gate_w_grad, float* lambda_grad,
                       ComputeType* demb) {
  const SmearParams& smear = params.smear;
  const RmsNormParams& norm = params.norm;
  if (smear.batch <= 0 || smear.seq <= 0 || smear.hidden <= 0) return;
  if (smear.hidden < smear.channels || smear.channels <= 0) return;
  if (norm.rows != smear.rows() || norm.dim != smear.hidden) return;
  if (emb_raw == nullptr || emb_norm == nullptr || gate_w == nullptr ||
      sig == nullptr || rstd == nullptr || d_x0 == nullptr ||
      gate_w_grad == nullptr || lambda_grad == nullptr || demb == nullptr) {
    return;
  }
  const std::int64_t rows = smear.rows();
  const int row_count = static_cast<int>(rows);
  const int dim = norm.dim;
  const int count = row_count * dim;
  std::vector<ComputeType> de(static_cast<std::size_t>(count));
  SmearBackward(smear, emb_norm, gate_w, sig, d_x0, gate_w_grad, lambda_grad,
                de.data());
  // The CPU backend serves the composition path of the RMSNorm backward,
  // because it declares no `override_rms_norm` bit. The same primitive steps
  // and the same roundings keep the fused entry bit-identical to the two
  // separate calls the model made before the fusion.
  std::vector<ComputeType> product(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    product[static_cast<std::size_t>(i)] = ToCompute(
        AsFloat(emb_raw[i]) * AsFloat(de[static_cast<std::size_t>(i)]));
  }
  std::vector<float> dot(static_cast<std::size_t>(row_count), 0.0f);
  for (int r = 0; r < row_count; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * dim;
    double sum = 0.0;
    for (int c = 0; c < dim; ++c) {
      sum += static_cast<double>(
          AsFloat(product[static_cast<std::size_t>(base + c)]));
    }
    dot[static_cast<std::size_t>(r)] = static_cast<float>(sum);
  }
  std::vector<ComputeType> rcomp(static_cast<std::size_t>(row_count));
  std::vector<ComputeType> dotc(static_cast<std::size_t>(row_count));
  std::vector<ComputeType> c2(static_cast<std::size_t>(row_count));
  for (int r = 0; r < row_count; ++r) {
    rcomp[static_cast<std::size_t>(r)] =
        ToCompute(rstd[static_cast<std::size_t>(r)]);
    dotc[static_cast<std::size_t>(r)] =
        ToCompute(dot[static_cast<std::size_t>(r)]);
    c2[static_cast<std::size_t>(r)] = rcomp[static_cast<std::size_t>(r)];
  }
  for (int r = 0; r < row_count; ++r) {
    const std::size_t idx = static_cast<std::size_t>(r);
    c2[idx] = ToCompute(AsFloat(c2[idx]) * AsFloat(rcomp[idx]));
  }
  for (int r = 0; r < row_count; ++r) {
    const std::size_t idx = static_cast<std::size_t>(r);
    c2[idx] = ToCompute(AsFloat(c2[idx]) * AsFloat(dotc[idx]));
  }
  for (int r = 0; r < row_count; ++r) {
    const std::size_t idx = static_cast<std::size_t>(r);
    c2[idx] = ToCompute((1.0f / static_cast<float>(dim)) * AsFloat(c2[idx]));
  }
  for (int r = 0; r < row_count; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * dim;
    const float scalar = AsFloat(c2[static_cast<std::size_t>(r)]);
    for (int c = 0; c < dim; ++c) {
      const std::int64_t i = base + c;
      demb[i] = ToCompute(scalar * AsFloat(emb_raw[i]));
    }
  }
  for (int i = 0; i < count; ++i) {
    demb[i] = ToCompute(-1.0f * AsFloat(demb[i]) +
                        1.0f * AsFloat(de[static_cast<std::size_t>(i)]));
  }
  for (int r = 0; r < row_count; ++r) {
    const std::int64_t base = static_cast<std::int64_t>(r) * dim;
    const float rr = AsFloat(rcomp[static_cast<std::size_t>(r)]);
    for (int c = 0; c < dim; ++c) {
      const std::int64_t i = base + c;
      demb[i] = ToCompute(rr * AsFloat(demb[i]));
    }
  }
}

}  // namespace kernels

std::vector<DeviceInfo> EnumerateDevices() {
  // The reference backend is one host device. The multi-device runtime builds a
  // mesh directly in its tests, so enumeration stays truthful.
  DeviceInfo info;
  info.ordinal = 0;
  info.index = 0;
  info.name = "cpu";
  info.total_memory_bytes = 0;
  info.compute_major = 0;
  info.compute_minor = 0;
  info.is_device = false;
  info.has_tensor_cores = false;
  return {info};
}

void SelectDevice(int /*index*/) {
  // The reference backend is one host device, so every thread already uses it.
}

}  // namespace nanochat
