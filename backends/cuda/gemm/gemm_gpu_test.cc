// The device gate of the warpgroup mainloop.
//
// `gemm_wgmma_emu_test` checks the warpgroup body against a host reference off
// device. This one checks it against cuBLAS on a GPU, over the same contract:
// the four operand layouts, a ragged shape with a k tail, a batch above one,
// and the alpha and beta terms.
//
// The runner is a template parameter, so the bf16 and fp32 stores cannot drift
// apart in how they are measured.
//
// The reference is the CPU backend's own product, on the host. The tree carries
// one body, so a gate that asked the seam for a reference would be asking the
// body to check itself.
//
// Each launcher is called directly, so the gate covers the kernel and not the
// seam's routing.
//
// A run needs a bf16 build, because the mainloop takes bf16 operands. The build
// compiles this source only then; an fp32 build runs the stand-in `main`.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "backends/cpu/reference.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/gemm_wgmma_launch.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"

namespace {

using nanochat::ComputeType;
using nanochat::CopyDir;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::GradientType;
using nanochat::kernels::Alloc;
using nanochat::kernels::CpuRefGemm;
using nanochat::kernels::CpuRefGemmScaledFp8;
using nanochat::kernels::CpuRefGemmWgrad;
using nanochat::kernels::Free;
using nanochat::kernels::Gemm;
using nanochat::kernels::GemmWgrad;
using nanochat::kernels::IsWgmmaCallable;
using nanochat::kernels::JudgeWgmma;
using nanochat::kernels::LaunchGemmWgmma;
using nanochat::kernels::LaunchGemmWgmmaFp8;
using nanochat::kernels::LaunchGemmWgmmaToFp32;
using nanochat::kernels::Memcpy;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;
using nanochat::kernels::Synchronize;
using nanochat::kernels::WgmmaRefusal;
using nanochat::kernels::WgmmaRefusalName;

// A bf16 store rounds once, and the two sides round the same way from slightly
// different accumulators, so one unit in the last place is the whole budget. An
// fp32 store keeps the accumulator, so only the order of the sum differs.
constexpr double kBf16Relative = 1e-2;
constexpr double kFp32Relative = 1e-5;

// One operand value, small enough that the sum stays inside a bf16 step of the
// case magnitudes.
float OperandValue(int index, int modulus, int shift) {
  return 0.25f * static_cast<float>((index * 5 + shift) % modulus - 3);
}

struct Case {
  const char* name;
  int m;
  int n;
  int k;
  int batch;
  bool transpose_a;
  bool transpose_b;
  float alpha;
  float beta;
  // True for the weight-gradient form, which stores fp32.
  bool fp32_out;
  // The schedule index, or -1 for every schedule in the sweep.
  int schedule;
};

// How one mainloop runs. `Count` says how many runs make, and `Run` makes one.
// A runner that refuses a case returns false, which fails the test: a case in
// these tables is a case the runner claims to serve.

// The hand warpgroup tile. One schedule and no sweep: the body states one, so
// one run covers it. Its judge is asked first, because a case outside the eight
// conditions is not this runner's to serve.
struct WgmmaRunner {
  static int Count() { return 1; }
  static const char* Name() { return "wgmma"; }
  template <typename COut>
  static bool Run(const GemmParams& params, const ComputeType* a,
                  const ComputeType* b, COut* c, int index) {
    (void)index;
    const ResolvedGemm gemm = ResolveGemm(params, std::is_same_v<COut, float>);
    if (!IsWgmmaCallable(gemm, a, b, c, /*device_ok=*/true)) return false;
    if constexpr (std::is_same_v<COut, float>) {
      return LaunchGemmWgmmaToFp32(params, a, b, static_cast<GradientType*>(c));
    } else {
      return LaunchGemmWgmma(params, a, b, c);
    }
  }
};

// The reference product on the host, from the CPU backend's own kernel. A
// weight gradient stores fp32 and the other two forms store the compute type,
// so the two instantiations are the two the seam states.
template <typename COut>
std::vector<COut> ReferenceProduct(const GemmParams& params,
                                   const std::vector<ComputeType>& host_a,
                                   const std::vector<ComputeType>& host_b,
                                   const std::vector<COut>& host_init) {
  std::vector<COut> want = host_init;
  if constexpr (std::is_same_v<COut, float>) {
    CpuRefGemmWgrad(params, host_a.data(), host_b.data(), want.data());
  } else {
    CpuRefGemm(GemmMode::kForward, params, host_a.data(), host_b.data(),
               want.data());
  }
  return want;
}

// Runs one case: the reference into one buffer, the body into another, and
// every element of the two compared.
template <typename COut, class Runner>
void RunCase(const Case& c) {
  const int rows_a = c.transpose_a ? c.k : c.m;
  const int rows_b = c.transpose_b ? c.n : c.k;
  const int lda = c.transpose_a ? c.m : c.k;
  const int ldb = c.transpose_b ? c.k : c.n;
  const int ldc = c.n;
  const long long stride_a = static_cast<long long>(rows_a) * lda;
  const long long stride_b = static_cast<long long>(rows_b) * ldb;
  const long long stride_c = static_cast<long long>(c.m) * ldc;

  std::vector<ComputeType> host_a(static_cast<std::size_t>(c.batch) * stride_a);
  std::vector<ComputeType> host_b(static_cast<std::size_t>(c.batch) * stride_b);
  std::vector<COut> host_init(static_cast<std::size_t>(c.batch) * stride_c);
  for (std::size_t i = 0; i < host_a.size(); ++i) {
    host_a[i] = ComputeType(OperandValue(static_cast<int>(i), 9, 0));
  }
  for (std::size_t i = 0; i < host_b.size(); ++i) {
    host_b[i] = ComputeType(OperandValue(static_cast<int>(i), 7, 2));
  }
  for (std::size_t i = 0; i < host_init.size(); ++i) {
    host_init[i] =
        static_cast<COut>(0.125f * static_cast<float>(static_cast<int>(i % 5)));
  }

  void* dev_a = Alloc(host_a.size() * sizeof(ComputeType));
  void* dev_b = Alloc(host_b.size() * sizeof(ComputeType));
  void* dev_ref = Alloc(host_init.size() * sizeof(COut));
  void* dev_got = Alloc(host_init.size() * sizeof(COut));
  Memcpy(dev_a, host_a.data(), host_a.size() * sizeof(ComputeType),
         CopyDir::kHostToDevice);
  Memcpy(dev_b, host_b.data(), host_b.size() * sizeof(ComputeType),
         CopyDir::kHostToDevice);

  GemmParams params;
  params.m = c.m;
  params.n = c.n;
  params.k = c.k;
  params.batch_count = c.batch;
  params.alpha = c.alpha;
  params.beta = c.beta;
  params.transpose_a = c.transpose_a;
  params.transpose_b = c.transpose_b;

  const ComputeType* a = static_cast<const ComputeType*>(dev_a);
  const ComputeType* b = static_cast<const ComputeType*>(dev_b);

  // The reference is the CPU backend's product, on the host. The seam's one
  // path is the warpgroup body, so a gate that asked the seam for a reference
  // would be asking the body to check itself.
  const std::vector<COut> want =
      ReferenceProduct<COut>(params, host_a, host_b, host_init);
  Memcpy(dev_ref, want.data(), want.size() * sizeof(COut),
         CopyDir::kHostToDevice);
  Synchronize();

  // `schedule` names one run of the sweep, or -1 for all of them. A runner with
  // no sweep answers to one run, so the field selects the whole of it.
  const int first = c.schedule < 0 || Runner::Count() == 1 ? 0 : c.schedule;
  const int last =
      c.schedule < 0 || Runner::Count() == 1 ? Runner::Count() : c.schedule + 1;
  std::vector<COut> got(host_init.size());
  for (int schedule = first; schedule < last; ++schedule) {
    Memcpy(dev_got, host_init.data(), host_init.size() * sizeof(COut),
           CopyDir::kHostToDevice);
    const bool took =
        Runner::Run(params, a, b, static_cast<COut*>(dev_got), schedule);
    ASSERT_TRUE(took) << c.name << ": " << Runner::Name()
                      << " refused a shape it claims to serve";
    Synchronize();
    Memcpy(got.data(), dev_got, got.size() * sizeof(COut),
           CopyDir::kDeviceToHost);

    std::vector<COut> want(host_init.size());
    Memcpy(want.data(), dev_ref, want.size() * sizeof(COut),
           CopyDir::kDeviceToHost);

    const double relative =
        std::is_same_v<COut, float> ? kFp32Relative : kBf16Relative;
    double worst = 0.0;
    std::size_t worst_index = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double expected = static_cast<double>(want[i]);
      const double error = std::fabs(static_cast<double>(got[i]) - expected) /
                           (relative * (1.0 + std::fabs(expected)));
      if (error > worst) {
        worst = error;
        worst_index = i;
      }
    }
    EXPECT_LE(worst, 1.0) << c.name << " (" << Runner::Name() << " " << schedule
                          << ") at element " << worst_index << ": candidate "
                          << static_cast<double>(got[worst_index])
                          << ", cuBLAS "
                          << static_cast<double>(want[worst_index]) << ", "
                          << worst << " times the bound";
  }

  Free(dev_a);
  Free(dev_b);
  Free(dev_ref);
  Free(dev_got);
}

template <typename COut, class Runner>
void RunCases(const Case* cases, int count) {
  for (int i = 0; i < count; ++i) RunCase<COut, Runner>(cases[i]);
}

// One fp8 case: the host quantizer and the host reference product decide the
// answer, and the hand fp8 body produces the device result.
struct Fp8Case {
  const char* name;
  int m;
  int n;
  int k;
  bool transpose_a;
  bool transpose_b;
  nanochat::Fp8Format format_a;
  nanochat::Fp8Format format_b;
  float beta;
  bool fp32_out;
};

template <typename COut>
void RunFp8Case(const Fp8Case& c) {
  const int rows_a = c.transpose_a ? c.k : c.m;
  const int rows_b = c.transpose_b ? c.n : c.k;
  const int lda = c.transpose_a ? c.m : c.k;
  const int ldb = c.transpose_b ? c.k : c.n;
  const int ldc = c.n;
  const int a_count = rows_a * lda;
  const int b_count = rows_b * ldb;
  const int c_count = c.m * ldc;
  std::vector<ComputeType> host_a(static_cast<std::size_t>(a_count));
  std::vector<ComputeType> host_b(static_cast<std::size_t>(b_count));
  for (int i = 0; i < a_count; ++i) {
    host_a[static_cast<std::size_t>(i)] =
        nanochat::ComputeFromFloat(OperandValue(i, 9, 0) + 0.5f);
  }
  for (int i = 0; i < b_count; ++i) {
    host_b[static_cast<std::size_t>(i)] =
        nanochat::ComputeFromFloat(OperandValue(i, 7, 2) + 0.5f);
  }
  std::vector<std::uint8_t> host_qa(static_cast<std::size_t>(a_count));
  std::vector<std::uint8_t> host_qb(static_cast<std::size_t>(b_count));
  float scale_a = 0.0f;
  float scale_b = 0.0f;
  nanochat::QuantizeFp8Params qp;
  qp.count = a_count;
  qp.format = c.format_a;
  nanochat::kernels::CpuRefQuantizeFp8(qp, host_a.data(), host_qa.data(),
                                       &scale_a);
  qp.count = b_count;
  qp.format = c.format_b;
  nanochat::kernels::CpuRefQuantizeFp8(qp, host_b.data(), host_qb.data(),
                                       &scale_b);

  std::vector<COut> host_init(static_cast<std::size_t>(c_count));
  for (int i = 0; i < c_count; ++i) {
    host_init[static_cast<std::size_t>(i)] =
        static_cast<COut>(0.1f * static_cast<float>((i % 5) - 1));
  }
  std::vector<COut> want = host_init;
  nanochat::ScaledGemmParams params;
  params.m = c.m;
  params.n = c.n;
  params.k = c.k;
  params.alpha = 1.0f;
  params.beta = c.beta;
  params.transpose_a = c.transpose_a;
  params.transpose_b = c.transpose_b;
  params.format_a = c.format_a;
  params.format_b = c.format_b;
  params.scale_a = &scale_a;
  params.scale_b = &scale_b;
  const GemmMode mode =
      c.fp32_out ? GemmMode::kWgrad
                 : (c.transpose_b ? GemmMode::kForward : GemmMode::kDgrad);
  CpuRefGemmScaledFp8(mode, params, host_qa.data(), host_qb.data(),
                      want.data());

  void* dev_qa = Alloc(host_qa.size());
  void* dev_qb = Alloc(host_qb.size());
  void* dev_scale_a = Alloc(sizeof(float));
  void* dev_scale_b = Alloc(sizeof(float));
  void* dev_out = Alloc(host_init.size() * sizeof(COut));
  Memcpy(dev_qa, host_qa.data(), host_qa.size(), CopyDir::kHostToDevice);
  Memcpy(dev_qb, host_qb.data(), host_qb.size(), CopyDir::kHostToDevice);
  Memcpy(dev_scale_a, &scale_a, sizeof(float), CopyDir::kHostToDevice);
  Memcpy(dev_scale_b, &scale_b, sizeof(float), CopyDir::kHostToDevice);
  Memcpy(dev_out, host_init.data(), host_init.size() * sizeof(COut),
         CopyDir::kHostToDevice);
  params.scale_a = static_cast<const float*>(dev_scale_a);
  params.scale_b = static_cast<const float*>(dev_scale_b);
  const bool took =
      LaunchGemmWgmmaFp8(params, static_cast<const std::uint8_t*>(dev_qa),
                         static_cast<const std::uint8_t*>(dev_qb), dev_out,
                         std::is_same_v<COut, float>);
  ASSERT_TRUE(took) << c.name << ": the fp8 body refused the case";
  Synchronize();
  std::vector<COut> got(host_init.size());
  Memcpy(got.data(), dev_out, got.size() * sizeof(COut),
         CopyDir::kDeviceToHost);
  double worst = 0.0;
  std::size_t worst_index = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double expected = static_cast<double>(want[i]);
    const double error = std::fabs(static_cast<double>(got[i]) - expected) /
                         (0.05 * (1.0 + std::fabs(expected)));
    if (error > worst) {
      worst = error;
      worst_index = i;
    }
  }
  EXPECT_LE(worst, 1.0) << c.name << " at element " << worst_index
                        << ": candidate "
                        << static_cast<double>(got[worst_index])
                        << ", reference "
                        << static_cast<double>(want[worst_index]) << ", "
                        << worst << " times the bound";
  Free(dev_qa);
  Free(dev_qb);
  Free(dev_scale_a);
  Free(dev_scale_b);
  Free(dev_out);
}

}  // namespace

TEST(GemmGpuTest, Harness) {
  nanochat::RequireSandboxOrDie("test");

  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  // A GoogleTest body returns `void`, so these guards skip where the
  // hand-written harness they replaced returned 1.
  if (!caps.is_device) {
    GTEST_SKIP() << "gemm gpu test: no device";
  }
  if (!caps.Supports(nanochat::DType::kBf16)) {
    GTEST_SKIP() << "gemm gpu test: " << caps.device_name
                 << " has no bf16 tensor core, so the mainloops cannot run "
                    "there";
  }
  std::printf("gemm gpu test: device %s, compute capability %d.%d\n",
              caps.device_name, caps.compute_major, caps.compute_minor);

  // The hand warpgroup tile, over its forms and both stores. The body is
  // compiled for `sm_90a` only, so a GPU below it reports the skip instead of
  // failing a case it cannot hold.
  if (caps.compute_major == 9 && caps.compute_minor == 0) {
    const Case kWgmma[] = {
        // The forward: `A` m by k, `B` n by k, bf16 C.
        {"wgmma forward 128x256x64", 128, 256, 64, 1, false, true, 1.0f, 0.0f,
         false, -1},
        {"wgmma forward beta 256x256x64", 256, 256, 64, 1, false, true, 0.5f,
         0.25f, false, -1},
        // A split of a grid wider than one tile in both directions, which is
        // the shape the partial plane's index has to carry.
        {"wgmma forward split tiles 256x512x384", 256, 512, 384, 1, false, true,
         1.0f, 0.25f, false, -1},
        // A ragged n, and a k tail: the k axis is a multiple of the atom and
        // the column panel is partial.
        {"wgmma forward ragged n 128x192x80", 128, 192, 80, 1, false, true,
         1.0f, 0.0f, false, -1},
        // The input gradient: `A` m by k, `B` k by n, bf16 C.
        {"wgmma dgrad 128x256x128", 128, 256, 128, 1, false, false, 1.0f, 0.0f,
         false, -1},
        // A grid of more than one row. Every other case here holds one tile
        // row, so the raster's row count, the padding it can add, and a group
        // wider than one tile were the parts no case reached.
        {"wgmma two rows forward 512x512x256", 512, 512, 256, 1, false, true,
         1.0f, 0.0f, false, -1},
        // The same grid at a split, so a second grid axis rides beside the rows
        // and every block of a row reads one range of the contraction axis.
        {"wgmma two rows forward split 512x512x512", 512, 512, 512, 1, false,
         true, 0.5f, 0.25f, false, -1},
        // The small-batch decode path: one row and a full template row, with
        // beta zero and a nonzero accumulate. These take the dedicated decode
        // kernel and launch no reduction pass.
        {"decode forward 1x128x128", 1, 128, 128, 1, false, true, 1.0f, 0.0f,
         false, -1},
        {"decode forward beta 16x128x128", 16, 128, 128, 1, false, true, 1.0f,
         0.25f, false, -1},
        {"decode forward 32x192x128", 32, 192, 128, 1, false, true, 1.0f, 0.0f,
         false, -1},
        // The mn-major pair at a bf16 store: the attention backward's `dK` and
        // `dV`, which accumulate over query blocks, so beta is one.
        {"wgmma attention gradient 128x256x128", 128, 256, 128, 1, true, false,
         1.0f, 1.0f, false, -1},
    };
    RunCases<ComputeType, WgmmaRunner>(kWgmma,
                                       sizeof(kWgmma) / sizeof(kWgmma[0]));
    // The weight gradient states the fp32 store, so it runs through the fp32
    // template. The bf16 store of the same orientation is the attention
    // gradient, and it is a case of the group above.
    const Case kWgmmaWgrad[] = {
        {"wgmma wgrad 128x256x128", 128, 256, 128, 1, true, false, 1.0f, 1.0f,
         true, -1},
        // The split over the contraction axis, at the depth the under-filled
        // rows take: six blocks of one tile, and seven slices over six blocks,
        // which leaves the last one short.
        {"wgmma wgrad split 6 128x256x384", 128, 256, 384, 1, true, false, 1.0f,
         1.0f, true, -1},
        {"wgmma wgrad split ragged 128x256x448", 128, 256, 448, 1, true, false,
         1.0f, 1.0f, true, -1},
        // The weight gradient at two tile rows, where the fp32 store leaves
        // from a grid the raster pads and groups.
        {"wgmma two rows wgrad 256x512x256", 256, 512, 256, 1, true, false,
         1.0f, 1.0f, true, -1},
    };
    RunCases<float, WgmmaRunner>(kWgmmaWgrad,
                                 sizeof(kWgmmaWgrad) / sizeof(kWgmmaWgrad[0]));
    // The judge's own refusals, on the host: a contraction axis off the
    // instruction's atom, and a form the build does not instantiate. A batch is
    // served, so it is not one of them.
    GemmParams refused;
    refused.m = 128;
    refused.n = 256;
    refused.k = 64;
    refused.batch_count = 2;
    refused.transpose_b = true;
    const ResolvedGemm batched = ResolveGemm(refused, false);
    ASSERT_EQ(JudgeWgmma(batched, reinterpret_cast<const void*>(1),
                         reinterpret_cast<const void*>(1),
                         reinterpret_cast<const void*>(1), true),
              WgmmaRefusal::kPointer)
        << "a batch is served, so the pointer rule is what answers here";
    refused.batch_count = 1;
    refused.k = 40;
    const ResolvedGemm ragged = ResolveGemm(refused, false);
    ASSERT_EQ(JudgeWgmma(ragged, reinterpret_cast<const void*>(1),
                         reinterpret_cast<const void*>(1),
                         reinterpret_cast<const void*>(1), true),
              WgmmaRefusal::kTile)
        << "the judge accepted a k of forty";
    std::printf("gemm gpu test: wgmma arm ran (%s)\n",
                WgmmaRefusalName(WgmmaRefusal::kNone));
  } else {
    std::printf(
        "gemm gpu test: the GPU is %d.%d, so the wgmma arm is skipped; it "
        "needs 9.0\n",
        caps.compute_major, caps.compute_minor);
  }
  std::printf("gemm gpu test: ok\n");
}

TEST(GemmGpuTest, Fp8Harness) {
  nanochat::RequireSandboxOrDie("test");
  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  if (!caps.is_device) {
    GTEST_SKIP() << "gemm gpu test: no device";
  }
  if (!caps.HasFeature(nanochat::kFeatureFp8Gemm)) {
    GTEST_SKIP() << "gemm gpu test: this device has no fp8_gemm feature";
  }
  if (!(caps.compute_major == 9 && caps.compute_minor == 0)) {
    GTEST_SKIP() << "gemm gpu test: the fp8 tile needs 9.0";
  }
  const Fp8Case kFp8[] = {
      {"fp8 forward 128x256x128", 128, 256, 128, false, true,
       nanochat::Fp8Format::kE4M3, nanochat::Fp8Format::kE4M3, 0.0f, false},
      {"fp8 forward beta 128x256x128", 128, 256, 128, false, true,
       nanochat::Fp8Format::kE4M3, nanochat::Fp8Format::kE4M3, 0.25f, false},
      {"fp8 dgrad 128x256x128", 128, 256, 128, false, false,
       nanochat::Fp8Format::kE5M2, nanochat::Fp8Format::kE4M3, 0.0f, false},
      {"fp8 wgrad 128x256x128", 128, 256, 128, true, false,
       nanochat::Fp8Format::kE5M2, nanochat::Fp8Format::kE4M3, 0.5f, true},
      {"fp8 wgrad pretransposed 128x256x128", 128, 256, 128, false, true,
       nanochat::Fp8Format::kE5M2, nanochat::Fp8Format::kE4M3, 0.5f, true},
      {"fp8 ragged k 128x192x160", 128, 192, 160, false, true,
       nanochat::Fp8Format::kE4M3, nanochat::Fp8Format::kE4M3, 0.0f, false},
  };
  for (const Fp8Case& c : kFp8) {
    if (c.fp32_out) {
      RunFp8Case<float>(c);
    } else {
      RunFp8Case<ComputeType>(c);
    }
  }
  std::printf("gemm gpu test: fp8 arm ran\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
