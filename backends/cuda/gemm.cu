// The GEMM of the CUDA backend. One entry point serves forward, dgrad, and
// wgrad: the host graph supplies the operand roles and the transpose flags, so
// every mode is the universal
//
//  C = alpha * op(A) * op(B) + beta * C
//
// with op(X) = X^T when the corresponding transpose flag is set.
//
// **One path, and it is the hand body.** `gemm_wgmma.cu` computes every product
// this backend issues: the model's three passes, the attention backward's two
// gradients, the optimizer's batched products, and a decoding step's single
// row. `JudgeWgmma` in `gemm_shape.h` decides whether the body takes a call,
// and a call it cannot take stops at the host with its shape and its condition.
// There is no second implementation and no fallback, so a shape the tree cannot
// compute fails at its first call instead of running somewhere else.
//
// A build at another precision has no body: the tile is a bf16 warpgroup
// instruction. Such a build states that and stops, rather than reaching for a
// library the tree does not carry.
//
// **The performance class runs before the launch.** `gemm_class.h` holds the
// recorded rate of the closed list, and a call whose setup is too slow for its
// own arithmetic stops with the one change that clears it.

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/cuda/gemm/dispatch.h"
#include "backends/cuda/gemm/gemm_class.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/gemm_wgmma_launch.h"

namespace nanochat {
namespace kernels {

namespace {

const GemmClassBudget& ClassBudget() {
  static const GemmClassBudget budget = [] {
    const Caps caps = GetCaps();
    const std::string name =
        caps.device_name != nullptr ? caps.device_name : "";
    return GemmClassBudgetForDevice(name);
  }();
  return budget;
}

// The name of the closed-list row this call is, or an empty string.
std::string ClassRowName(const ResolvedGemm& gemm) {
  for (int index = 0; index < GemmRowCount(); ++index) {
    if (SameShape(GemmRowGemm(index), gemm)) return GemmRowName(index);
  }
  return std::string();
}

// The performance class of the shipped path, applied before the first launch
// of a call (gemm_class.h). A call the class refuses stops at the host with the
// one change that clears it: there is no fallback and no override, because a
// slow setup is unsupported and the caller must change the model or the batch
// before the work is dispatched.
//
// **Two rules stop, and one reports.** The pipeline-depth rule is structural,
// so it stops on any call of the body's class. The two rate rules rest on a
// measurement, and `docs/baselines.json` holds one for the closed list and for
// nothing else, so they stop on a closed-list shape only. A call of another
// configuration keeps the body and its verdict is reported by
// `CheckConfigGemmClass` before any run enables the stop.
void StopIfUnsupported(const ResolvedGemm& gemm) {
  const GemmClassBudget& budget = ClassBudget();
  if (!budget.Stated()) return;
  const GemmClassVerdict verdict = JudgeGemmClass(gemm, budget);
  if (verdict.Accepted()) return;
  std::string name = ClassRowName(gemm);
  const bool measured = !name.empty();
  if (!measured && verdict.refusal != GemmClassRefusal::kPipelineDepth) return;
  if (name.empty()) name = "a call of the body's class";
  std::fprintf(stderr, "%s\n",
               GemmClassMessage(name.c_str(), gemm, verdict, budget).c_str());
  std::exit(1);
}

// The body computes every product, or the call stops.
void Serve(const GemmParams& params, const ComputeType* a, const ComputeType* b,
           void* c, bool fp32_c) {
  if constexpr (!kComputeIsBf16) {
    std::fprintf(stderr,
                 "fatal: this build has no device GEMM. The body is a bf16 "
                 "warpgroup tile (m=%d n=%d k=%d), so a build at another "
                 "precision cannot serve the call.\n"
                 "  build with --config=hopper for a device product.\n",
                 params.m, params.n, params.k);
    std::exit(1);
  } else {
    const ResolvedGemm gemm = ResolveGemm(params, fp32_c);
    if (!IsCallableGemm(gemm)) return;
    if (!fp32_c && IsSmallDecodeGemm(gemm) && AlignedPointer(a) &&
        AlignedPointer(b) && AlignedPointer(c)) {
      LaunchSmallDecodeGemm(gemm, a, b, static_cast<ComputeType*>(c));
      return;
    }
    const WgmmaRefusal refusal =
        JudgeWgmma(gemm, a, b, c, GemmWgmmaAvailable());
    if (refusal != WgmmaRefusal::kNone) {
      const std::string message =
          WgmmaRefusalMessage(gemm, refusal, fp32_c, wgmma_tile::kAtomK);
      std::fputs(message.c_str(), stderr);
      std::exit(1);
    }
    // A call of the class: the body, and the performance class runs before the
    // launch so a slow setup stops instead of running slowly.
    StopIfUnsupported(gemm);
    const bool launched =
        fp32_c ? LaunchGemmWgmmaToFp32(params, a, b, static_cast<float*>(c))
               : LaunchGemmWgmma(params, a, b, static_cast<ComputeType*>(c));
    if (!launched) {
      const std::string message = WgmmaRefusalMessage(
          gemm, WgmmaRefusal::kDevice, fp32_c, wgmma_tile::kAtomK);
      std::fputs(message.c_str(), stderr);
      std::exit(1);
    }
  }
}

}  // namespace

void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c) {
  (void)mode;
  if (params.m <= 0 || params.n <= 0 || params.batch_count <= 0) return;
  if (params.k < 0) return;
  Serve(params, a, b, c, /*fp32_c=*/false);
}

void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c) {
  if (params.m <= 0 || params.n <= 0 || params.batch_count <= 0) return;
  if (params.k < 0) return;
  Serve(params, a, b, c, /*fp32_c=*/true);
}

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, void* c) {
  if constexpr (!kComputeIsBf16) {
    std::fprintf(stderr,
                 "fatal: this build has no fp8 GEMM. The body is a bf16 "
                 "warpgroup tile, so a build at another precision cannot serve "
                 "the call.\n"
                 "  build with --config=hopper for a device product.\n");
    std::exit(1);
  } else {
    if (params.m <= 0 || params.n <= 0 || params.batch_count <= 0) return;
    if (params.k < 0) return;
    if (params.fast_accum) {
      std::fprintf(stderr,
                   "fatal: fast_accum is not supported on this fp8 body; it is "
                   "an Ada attribute and this tile accumulates in fp32.\n");
      std::exit(1);
    }
    const bool fp32_c = mode == GemmMode::kWgrad;
    const bool launched = LaunchGemmWgmmaFp8(params, a, b, c, fp32_c);
    if (!launched) {
      std::fprintf(stderr,
                   "fatal: the warpgroup fp8 GEMM is not available on this "
                   "device (m=%d n=%d k=%d batch=%d).\n",
                   params.m, params.n, params.k, params.batch_count);
      std::exit(1);
    }
  }
}

}  // namespace kernels
}  // namespace nanochat
