// The performance class of a GEMM call (gemm_class.h, docs/kernels.md Part 3
// section 6).
//
// Every rule here is arithmetic over the call's own extents and three rates a
// caller supplies, so this translation unit holds no device, no driver, and no
// CUDA type. `gemm_class_test` drives it from the host.

#include "backends/cuda/gemm/gemm_class.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "backends/cuda/gemm/dispatch.h"
#include "backends/cuda/gemm/linear_shape.h"
#include "backends/cuda/gemm/wgmma_tile.h"
#include "nanochat/device_profile.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

namespace {

// The bytes of one operand element. The operands are bf16 in both store forms,
// because the compute type is.
constexpr double kOperandBytes = wgmma_tile::kElementBytes;

// The bytes of one element of C: four for the weight gradient, two otherwise.
double OutputBytes(const ResolvedGemm& gemm) { return gemm.fp32_c ? 4.0 : 2.0; }

// The two staged slices a steady k loop needs: one in flight and one being
// filled.
constexpr int kMinSlices = 2;

// The extents one call judges, as doubles, because every bound below is a
// ratio.
struct Extents {
  double m;
  double n;
  double k;
  double batch;
};

Extents Of(const ResolvedGemm& gemm) {
  return {static_cast<double>(gemm.m), static_cast<double>(gemm.n),
          static_cast<double>(gemm.k),
          static_cast<double>(gemm.batch_count > 0 ? gemm.batch_count : 1)};
}

// The intensity this shape reaches at an unbounded row count. A thin `n` or a
// thin `k` caps it, and then no amount of work in flight clears the bound.
double IntensityLimit(double n, double k, double output_bytes) {
  // flops / bytes as m grows: 2mnk / (2k(m+n) + s*m*n) -> 2nk / (2k + s*n).
  const double denominator = 2.0 * k + output_bytes * n;
  if (!(denominator > 0.0)) return 0.0;
  return 2.0 * n * k / denominator;
}

// The smallest row count that clears one bound, or 0 when no row count does.
// The intensity bound is not monotone in `m` at every shape, so the answer is
// stated only when the limit at an unbounded `m` clears the bound.
long long MinRowsFor(double n, double k, double output_bytes,
                     double min_intensity) {
  if (!(min_intensity > 0.0)) return 0;
  if (IntensityLimit(n, k, output_bytes) < min_intensity) return 0;
  // 2mnk >= t*(2k(m+n) + s*m*n)
  //   m*(2nk - 2kt - snt) >= 2ktn
  const double denominator =
      2.0 * n * k - 2.0 * k * min_intensity - output_bytes * n * min_intensity;
  if (!(denominator > 0.0)) return 0;
  const double rows = 2.0 * k * min_intensity * n / denominator;
  if (!std::isfinite(rows) || rows <= 0.0) return 0;
  // A whole number of the tile's rows, which the body also requires.
  const double tile_m = static_cast<double>(wgmma_tile::kDefault.tile_m);
  const double rounded = std::ceil(rows / tile_m) * tile_m;
  return static_cast<long long>(rounded);
}

// The smallest k that clears the intensity bound at this row and column count,
// or 0 when none does.
long long MinKFor(double m, double n, double output_bytes,
                  double min_intensity) {
  if (!(min_intensity > 0.0)) return 0;
  // k*(2mn - 2t(m+n)) >= t*s*m*n
  const double denominator = 2.0 * m * n - 2.0 * min_intensity * (m + n);
  if (!(denominator > 0.0)) return 0;
  const double depth = min_intensity * output_bytes * m * n / denominator;
  if (!std::isfinite(depth) || depth <= 0.0) return 0;
  // A whole number of the instruction's atoms, which is also one k slice when
  // the atom count is even.
  const double atom = static_cast<double>(wgmma_tile::kAtomK);
  const double rounded = std::ceil(depth / atom) * atom;
  return static_cast<long long>(rounded);
}

}  // namespace

const char* GemmClassRefusalName(GemmClassRefusal refusal) {
  switch (refusal) {
    case GemmClassRefusal::kNone:
      return "none";
    case GemmClassRefusal::kPipelineDepth:
      return "pipeline-depth";
    case GemmClassRefusal::kLaunchBound:
      return "launch-bound";
    case GemmClassRefusal::kStoreExposed:
      return "store-exposed";
  }
  return "none";
}

double GemmFlops(const ResolvedGemm& gemm) {
  const Extents e = Of(gemm);
  return 2.0 * e.m * e.n * e.k * e.batch;
}

double GemmBytes(const ResolvedGemm& gemm) {
  const Extents e = Of(gemm);
  const double operands = (e.m * e.k + e.k * e.n) * kOperandBytes;
  return (operands + e.m * e.n * OutputBytes(gemm)) * e.batch;
}

GemmClassVerdict JudgeGemmClass(const ResolvedGemm& gemm,
                                const GemmClassBudget& budget) {
  GemmClassVerdict verdict;
  verdict.flops = GemmFlops(gemm);
  verdict.bytes = GemmBytes(gemm);
  if (verdict.bytes > 0.0) verdict.intensity = verdict.flops / verdict.bytes;

  // The class is one problem. The body's own rule refuses a batch above one
  // (`WgmmaRefusal::kBatch`), so a batched call is another class's question and
  // this rule states nothing about it. The Muon rows of the closed list are
  // such calls, and they keep cuBLAS.
  if (gemm.batch_count != 1) return verdict;

  // Rule 1 is structural, so it holds with no rate at all: a contraction axis
  // shallower than two slices has no steady loop to fill.
  if (gemm.k < kMinSlices * wgmma_tile::kDefault.k_slice) {
    verdict.refusal = GemmClassRefusal::kPipelineDepth;
  }
  if (!budget.Stated()) return verdict;

  const Extents e = Of(gemm);
  const double output_bytes = OutputBytes(gemm);
  verdict.min_ideal_us = kLaunchMultiple * budget.launch_us;
  verdict.min_intensity =
      kIntensityShare * budget.peak_flops / budget.bandwidth_bytes_per_second;
  verdict.ideal_us = verdict.flops / budget.peak_flops * 1e6;

  // The two rate rules, and the numbers that clear them. A caller states both
  // even when only one refused, because the message names the change once.
  if (verdict.intensity > 0.0) {
    verdict.min_k = MinKFor(e.m, e.n, output_bytes, verdict.min_intensity);
    const long long by_intensity =
        MinRowsFor(e.n, e.k, output_bytes, verdict.min_intensity);
    // A launch bound is a whole-work bound: m must satisfy both.
    double rows_for_launch = 0.0;
    const double per_row = 2.0 * e.n * e.k * e.batch;
    if (per_row > 0.0) {
      rows_for_launch =
          verdict.min_ideal_us * 1e-6 * budget.peak_flops / per_row;
    }
    const double tile_m = static_cast<double>(wgmma_tile::kDefault.tile_m);
    long long by_launch = 0;
    if (rows_for_launch > 0.0) {
      by_launch =
          static_cast<long long>(std::ceil(rows_for_launch / tile_m) * tile_m);
    }
    verdict.min_rows = std::max<long long>(by_intensity, by_launch);
  }

  if (verdict.refusal == GemmClassRefusal::kPipelineDepth) return verdict;
  if (verdict.ideal_us < verdict.min_ideal_us) {
    verdict.refusal = GemmClassRefusal::kLaunchBound;
    return verdict;
  }
  if (verdict.intensity < verdict.min_intensity) {
    verdict.refusal = GemmClassRefusal::kStoreExposed;
    return verdict;
  }
  return verdict;
}

std::string GemmClassMessage(const char* row_name, const ResolvedGemm& gemm,
                             const GemmClassVerdict& verdict,
                             const GemmClassBudget& budget) {
  char head[512];
  std::snprintf(head, sizeof(head),
                "fatal: unsupported GEMM shape: %s (%d by %d by %d, batch %d) "
                "is %s.\n"
                "  the call reads %.1f FLOP for each byte it moves and costs "
                "%.3f us of work at %.1f TFLOP/s.\n"
                "  a supported call needs %.1f FLOP for each byte and %.1f "
                "us.\n",
                row_name, gemm.m, gemm.n, gemm.k, gemm.batch_count,
                GemmClassRefusalName(verdict.refusal), verdict.intensity,
                verdict.ideal_us, budget.peak_flops / 1e12,
                verdict.min_intensity, verdict.min_ideal_us);
  std::string out(head);
  switch (verdict.refusal) {
    case GemmClassRefusal::kPipelineDepth:
      out +=
          "  the contraction axis is one staged slice, so the pipeline has no "
          "steady loop.\n"
          "  change: widen k to at least 128, which is two slices of 64.";
      break;
    case GemmClassRefusal::kLaunchBound:
      if (verdict.min_rows > 0) {
        char fix[256];
        std::snprintf(fix, sizeof(fix),
                      "  change: raise the rows of one call to at least %lld "
                      "(batch times sequence),\n"
                      "  which is what clears the dispatch cost.",
                      verdict.min_rows);
        out += fix;
      } else {
        out +=
            "  change: no row count clears the dispatch cost at this k and n.\n"
            "  widen k or n, or run more devices, so one call carries more "
            "work.";
      }
      break;
    case GemmClassRefusal::kStoreExposed:
      if (verdict.min_k > 0) {
        char fix[256];
        std::snprintf(fix, sizeof(fix),
                      "  change: widen k to at least %lld. More rows do not "
                      "help this rule,\n"
                      "  because the bound is a ratio of work to staged "
                      "bytes.",
                      verdict.min_k);
        out += fix;
      } else {
        out +=
            "  change: no k clears the store bound at this n.\n"
            "  widen n, or batch several calls into one wider product.";
      }
      break;
    case GemmClassRefusal::kNone:
      out += "  the call is supported.";
      break;
  }
  out +=
      "\n  the rule is backends/cuda/gemm/gemm_class.h, and "
      "docs/kernels.md Part 3 section 4 states it.\n";
  return out;
}

// --- The pre-flight ---------------------------------------------------------

namespace {

void JudgeOne(GemmClassReport* report, const std::string& name,
              const ResolvedGemm& gemm, const GemmClassBudget& budget) {
  ++report->judged;
  GemmClassVerdict verdict = JudgeGemmClass(gemm, budget);
  if (verdict.Accepted()) return;
  report->ok = false;
  GemmClassRow row;
  row.name = name;
  row.gemm = gemm;
  row.verdict = verdict;
  report->refused.push_back(std::move(row));
}

}  // namespace

GemmClassReport CheckConfigGemmClass(const Config& model, int rows,
                                     const GemmClassBudget& budget) {
  GemmClassReport report;
  if (rows <= 0) {
    report.ok = false;
    return report;
  }
  for (const linear_shape::Layer& layer : linear_shape::Layers(model)) {
    JudgeOne(&report, std::string("linear:fwd:") + layer.name,
             ResolveGemm(linear_shape::Forward(rows, layer.in, layer.out),
                         /*fp32_c=*/false),
             budget);
    JudgeOne(&report, std::string("linear:dgrad:") + layer.name,
             ResolveGemm(linear_shape::Dgrad(rows, layer.in, layer.out),
                         /*fp32_c=*/false),
             budget);
    JudgeOne(&report, std::string("linear:wgrad:") + layer.name,
             ResolveGemm(linear_shape::Wgrad(rows, layer.in, layer.out),
                         /*fp32_c=*/true),
             budget);
  }
  return report;
}

GemmClassReport CheckClosedListGemmClass(const GemmClassBudget& budget) {
  GemmClassReport report;
  for (int index = 0; index < GemmRowCount(); ++index) {
    JudgeOne(&report, GemmRowName(index), GemmRowGemm(index), budget);
  }
  return report;
}

bool IsClosedListShape(const ResolvedGemm& gemm) {
  for (int index = 0; index < GemmRowCount(); ++index) {
    if (SameShape(GemmRowGemm(index), gemm)) return true;
  }
  return false;
}

GemmClassBudget GemmClassBudgetForDevice(const std::string& device_name) {
  GemmClassBudget budget;
  const DeviceProfile* profile = FindDeviceProfile(device_name);
  if (profile == nullptr) return budget;
  // The class is a bf16 class: the body's operands are bf16 in both store
  // forms, so the rate the rule divides by is the bf16 rate.
  budget.peak_flops = PeakFlopsFor(*profile, BuildPrecision::kBf16);
  budget.bandwidth_bytes_per_second = profile->peak_bandwidth_bytes_per_second;
  budget.launch_us = profile->launch_us;
  return budget;
}

}  // namespace kernels
}  // namespace nanochat
