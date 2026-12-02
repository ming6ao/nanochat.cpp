// The reference backend's capability report
// (docs/contract.md#the-four-places-a-bit-name-appears).
//
// Two facts, and they are coupled. `kernels::GetCaps()` answers with the nine
// bits `backends/cpu/caps.json` declares for the `cpu` entry, read through
// `nanochat/device_profile.h`, and none of those bits is an override bit. The
// second fact is what keeps the portable composition on the CPU leg: the
// `Fused` gate in `src/graph/ops.cc` reads the bit before it takes a backend
// family, and the planner declines the fused family for the same reason.

#include <cstdint>
#include <cstdio>
#include <string>

#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/model_spec.h"
#include "nanochat/plan.h"
#include "nanochat/tensor.h"
#include "src/spec/capability_names.h"
#include "tests/test_main.h"

namespace {

int BitCount(std::uint64_t mask) {
  int count = 0;
  for (; mask != 0; mask &= mask - 1) ++count;
  return count;
}

// The reference feature set the vocabulary implies: every named bit except the
// four overrides and the fp8 pair. The bits table of `docs/contract.md` makes
// an override bit device-only, and `backends/cpu/caps.json` declares no fp8
// bit, because its fp8 emulation is the oracle a GPU's fp8 bits are measured
// against rather than a mechanism this device offers.
std::uint64_t ExpectedReferenceMask() {
  std::uint64_t overrides = 0;
  for (int i = 0; i < nanochat::kCapabilityNameCount; ++i) {
    const std::uint64_t bit = nanochat::kCapabilityNames[i].bit;
    if (nanochat::IsOverrideCapability(bit)) overrides |= bit;
  }
  return nanochat::AllNamedCapabilityBits() & ~overrides &
         ~(nanochat::kFeatureFp8Storage | nanochat::kFeatureFp8Gemm);
}

// The declaration is the answer, and dtype support reads its precision bits.
TEST(ReferenceCapsTest, ReportedMask) {
  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  EXPECT_TRUE(!caps.is_device)
      << "the reference backend reports the host, not a device";
  EXPECT_TRUE(caps.feature_mask == ExpectedReferenceMask())
      << "the reference backend reports every declared bit (the vocabulary "
         "minus the four overrides and the fp8 pair)";
  EXPECT_TRUE(BitCount(caps.feature_mask) == 9)
      << "the reference declaration carries nine bits";
  EXPECT_TRUE(caps.Supports(nanochat::DType::kFp32) ==
              caps.HasFeature(nanochat::kFeatureFp32))
      << "fp32 dtype support reads the fp32 bit";
  EXPECT_TRUE(caps.Supports(nanochat::DType::kBf16) ==
              caps.HasFeature(nanochat::kFeatureBf16))
      << "bf16 dtype support reads the bf16 bit";
  EXPECT_TRUE(!caps.Supports(nanochat::DType::kFp8E4M3))
      << "the reference backend claims no fp8 storage";
}

TEST(ReferenceCapsTest, Fp8StorageBitDoesNotRequireGemm) {
  nanochat::Caps caps;
  caps.feature_mask = nanochat::kFeatureFp8Storage;
  EXPECT_TRUE(caps.Supports(nanochat::DType::kFp8E4M3))
      << "E4M3 storage support reads fp8_storage";
  EXPECT_TRUE(caps.Supports(nanochat::DType::kFp8E5M2))
      << "E5M2 storage support reads fp8_storage";
  EXPECT_TRUE(!caps.HasFeature(nanochat::kFeatureFp8Gemm))
      << "fp8 storage does not promise scaled GEMM";
}

TEST(ReferenceCapsTest, Fp32AndBf16ReadTheirOwnBits) {
  nanochat::Caps fp32_only;
  fp32_only.feature_mask = nanochat::kFeatureFp32;
  EXPECT_TRUE(fp32_only.Supports(nanochat::DType::kFp32))
      << "a fp32-only mask enables fp32";
  EXPECT_TRUE(!fp32_only.Supports(nanochat::DType::kBf16))
      << "a fp32-only mask does not enable bf16";

  nanochat::Caps bf16_only;
  bf16_only.feature_mask = nanochat::kFeatureBf16;
  EXPECT_TRUE(!bf16_only.Supports(nanochat::DType::kFp32))
      << "a bf16-only mask does not enable fp32";
  EXPECT_TRUE(bf16_only.Supports(nanochat::DType::kBf16))
      << "a bf16-only mask enables bf16";
}

// No override bit is set, so `ops::` takes the composition, and the planner
// makes the same call for the same reason.
TEST(ReferenceCapsTest, CompositionStaysOnTheReferenceBackend) {
  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  EXPECT_TRUE(!caps.HasFeature(nanochat::kFeatureOverrideRmsNorm))
      << "no override_rms_norm bit, so ops::RmsNormForward runs the "
         "composition";
  EXPECT_TRUE(!caps.HasFeature(nanochat::kFeatureOverrideQkPrep))
      << "no override_qk_prep bit, so ops::QkPrepForward runs the composition";
  EXPECT_TRUE(!caps.HasFeature(nanochat::kFeatureOverrideClassifier))
      << "no override_classifier bit, so ops::ClassifierForward runs the "
         "composition";
  EXPECT_TRUE(!caps.HasFeature(nanochat::kFeatureFusedAttention))
      << "no fused-attention bit, so ops::AttentionForward runs the primitive";

  const nanochat::ModelSpec spec = nanochat::DefaultModelSpec();
  nanochat::PlanRequest request;
  request.model = &spec;
  request.graph = nanochat::GraphKind::kTrain;
  std::string why_not;
  const nanochat::Plan plan = nanochat::BuildPlan(request, &why_not);
  EXPECT_TRUE(plan.ok)
      << "the reference backend builds a plan for the default spec: " + why_not;
  const nanochat::CompositionChoice* rms_norm = nullptr;
  for (const nanochat::CompositionChoice& choice : plan.choices) {
    if (choice.composition == nanochat::CompositionKind::kRmsNorm) {
      rms_norm = &choice;
    }
  }
  EXPECT_TRUE(rms_norm != nullptr)
      << "the plan carries the rms_norm composition";
  if (rms_norm != nullptr) {
    EXPECT_TRUE(!rms_norm->fused)
        << "rms_norm resolves to the composition, not to a fused family";
    EXPECT_TRUE(rms_norm->implementation == "composition")
        << "the plan names the composition as the implementation: " +
               rms_norm->implementation;
  }
}

}  // namespace

TEST(ReferenceCapsTest, Harness) {
  std::printf("reference caps: checks passed\n");
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
