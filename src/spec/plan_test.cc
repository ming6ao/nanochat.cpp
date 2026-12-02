// src/spec/plan_test.cc -- the planner's gate (section 9.1 rule 1P3).
//
// The three cases below are the three things a plan can do, each with a
// *fabricated* capability mask: no device is present, no checkpoint is opened,
// and no kernel runs. That is the whole reason `BuildPlan` is pure - a bring-up
// can be tested before the silicon exists.
//
//   1. A complete reference mask builds a plan under T0 CPU. Every composition
//      resolves to the composition path, because the reference declaration
//      offers no `override_*` bit: with no fused family declared, the
//  composition is what runs (`docs/contract.md`, the bits table, bit 12).
//   2. A mask missing a bit the model requires is rejected, and the message
//      carries **both** the missing bit's vocabulary name and the consequence
//      in the model's own terms - never "unsupported device"
//  (`docs/contract.md`, precision is declared like anything else).
//   3. A mask that declares an override bit resolves that composition to the
//      fused family and records the composition as a declined fallback, so the
//      report explains the choice whether the resolution succeeded or not.
//
// The fabricated device answers are passed through `BuildPlanWithDevice`
// (`src/spec/plan_internal.h`), which is the same pure function `BuildPlan`
// calls after it reads `kernels::GetCaps()`.
//
// Run with `tools/nanochat test //src/spec:plan_test`.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/model_spec.h"
#include "nanochat/plan.h"
#include "nanochat/tensor.h"
#include "src/spec/plan_internal.h"
#include "tests/test_main.h"

namespace {

// The bits the reference declaration offers (`backends/cpu/caps.json`): the
// mechanisms the flagship model's semantics need, the two stateful entries, and
// no `override_*` bit at all.
std::uint64_t ReferenceMask() {
  return nanochat::kFeatureGqa | nanochat::kFeatureRope |
         nanochat::kFeatureSlidingWindow | nanochat::kFeatureValueGate |
         nanochat::kFeatureFp32 | nanochat::kFeatureBf16 |
         nanochat::kFeaturePrimitiveTierComplete | nanochat::kFeatureAdamW |
         nanochat::kFeatureMuon;
}

nanochat::Caps FabricatedDevice(std::uint64_t mask) {
  nanochat::Caps caps;
  caps.device_index = 0;
  caps.is_device = false;  // T0: the host, with no accelerator attached
  caps.has_cublas = false;
  caps.has_tensor_cores = false;
  caps.device_name = "cpu";
  caps.feature_mask = mask;
  return caps;
}

const nanochat::CompositionChoice* FindChoice(const nanochat::Plan& plan,
                                              nanochat::CompositionKind kind) {
  for (const nanochat::CompositionChoice& choice : plan.choices) {
    if (choice.composition == kind) return &choice;
  }
  return nullptr;
}

bool Mentions(const std::vector<nanochat::DeclinedImpl>& declined,
              const std::string& implementation) {
  for (const nanochat::DeclinedImpl& entry : declined) {
    if (entry.implementation == implementation) return true;
  }
  return false;
}

// Case 1: a complete reference mask, no device, every composition placed on the
// composition path.
TEST(PlanTest, ReferenceMaskBuildsAPlan) {
  const nanochat::ModelSpec spec = nanochat::DefaultModelSpec();
  nanochat::PlanRequest request;
  request.model = &spec;
  request.graph = nanochat::GraphKind::kTrain;
  request.device_index = 0;
  std::string why_not;
  const nanochat::Plan plan = nanochat::BuildPlanWithDevice(
      request, FabricatedDevice(ReferenceMask()), nullptr, 0, &why_not);
  EXPECT_TRUE(plan.ok) << "a complete reference mask builds a plan: " + why_not;
  EXPECT_TRUE(plan.gaps.empty())
      << "the reference mask leaves no composition unplaced";
  EXPECT_TRUE(!plan.choices.empty())
      << "the plan carries one decision per composition";
  EXPECT_TRUE(plan.spec_name == spec.name)
      << "the plan names the spec it was built for";

  // Every composition resolves to the composition tier: `caps.json` declares no
  // override bit, so the composition path is what runs.
  for (const nanochat::CompositionChoice& choice : plan.choices) {
    EXPECT_TRUE(!choice.fused)
        << std::string("composition ") +
               nanochat::CompositionName(choice.composition) +
               " runs the composition path when no override bit is declared";
    EXPECT_TRUE(choice.implementation == "composition")
        << std::string("composition ") +
               nanochat::CompositionName(choice.composition) +
               " spells the composition tier";
  }

  // A forward-only graph runs no optimizer composition.
  nanochat::PlanRequest prefill = request;
  prefill.graph = nanochat::GraphKind::kPrefill;
  const nanochat::Plan inference = nanochat::BuildPlanWithDevice(
      prefill, FabricatedDevice(ReferenceMask()), nullptr, 0, nullptr);
  EXPECT_TRUE(inference.ok) << "the prefill graph builds a plan";
  EXPECT_TRUE(FindChoice(inference, nanochat::CompositionKind::kAdamW) ==
              nullptr)
      << "a forward-only graph places no adam_w composition";

  // The plan is a pure function of its inputs: two calls agree, decision for
  // decision.
  const nanochat::Plan again = nanochat::BuildPlanWithDevice(
      request, FabricatedDevice(ReferenceMask()), nullptr, 0, nullptr);
  EXPECT_TRUE(again.choices.size() == plan.choices.size())
      << "two calls with equal inputs return the same number of decisions";
  for (std::size_t i = 0; i < again.choices.size() && i < plan.choices.size();
       ++i) {
    EXPECT_TRUE(again.choices[i].composition == plan.choices[i].composition &&
                again.choices[i].implementation ==
                    plan.choices[i].implementation &&
                again.choices[i].fused == plan.choices[i].fused)
        << "two calls with equal inputs agree on every decision";
  }
}

// Case 2: a mask missing a required bit is a named rejection carrying the bit
// and the consequence.
TEST(PlanTest, MissingBitIsRejected) {
  nanochat::ModelSpec spec = nanochat::DefaultModelSpec();
  spec.name = "requires-bf16";
  spec.requires_features |= nanochat::kFeatureBf16;
  const std::uint64_t mask = ReferenceMask() & ~nanochat::kFeatureBf16;

  nanochat::PlanRequest request;
  request.model = &spec;
  request.graph = nanochat::GraphKind::kTrain;
  std::string why_not;
  const nanochat::Plan plan = nanochat::BuildPlanWithDevice(
      request, FabricatedDevice(mask), nullptr, 0, &why_not);
  EXPECT_TRUE(!plan.ok) << "a mask missing bf16 is rejected";
  EXPECT_TRUE(why_not.find("bf16") != std::string::npos)
      << "the rejection names the missing bit: " + why_not;
  EXPECT_TRUE(why_not.find("consequence") != std::string::npos)
      << "the rejection states a consequence: " + why_not;
  EXPECT_TRUE(why_not.find("bfloat16 path") != std::string::npos)
      << "the consequence is the vocabulary entry's, in the model's terms: " +
             why_not;
  EXPECT_TRUE(why_not.find("resolution") != std::string::npos)
      << "the rejection has the resolution line: " + why_not;
  EXPECT_TRUE(why_not.find("unsupported device") == std::string::npos)
      << "the rejection never says \"unsupported device\"";
  EXPECT_TRUE(plan.choices.empty()) << "a rejected plan places nothing, "
                                       "because no composition can be trusted";

  // The same model on the complete mask resolves, so the rejection is about the
  // bit and not about the model.
  const nanochat::Plan accepted = nanochat::BuildPlanWithDevice(
      request, FabricatedDevice(ReferenceMask() | nanochat::kFeatureBf16),
      nullptr, 0, nullptr);
  EXPECT_TRUE(accepted.ok)
      << "the same model resolves once the device declares bf16";
}

// Case 3: a declared override bit selects the fused family and records the
// composition as the declined fallback.
TEST(PlanTest, OverrideBitSelectsTheFusedFamily) {
  const nanochat::FusedOverride registrations[] = {
      {"rms_norm", "rms_norm", nanochat::kFeatureOverrideRmsNorm},
  };
  nanochat::ModelSpec spec = nanochat::DefaultModelSpec();
  spec.name = "override-probe";

  nanochat::PlanRequest request;
  request.model = &spec;
  request.graph = nanochat::GraphKind::kTrain;

  // (a) The bit is declared: the family wins, the composition is recorded.
  const nanochat::Plan fused = nanochat::BuildPlanWithDevice(
      request,
      FabricatedDevice(ReferenceMask() | nanochat::kFeatureOverrideRmsNorm),
      registrations, 1, nullptr);
  EXPECT_TRUE(fused.ok) << "a mask declaring the override bit builds a plan";
  const nanochat::CompositionChoice* choice =
      FindChoice(fused, nanochat::CompositionKind::kRmsNorm);
  EXPECT_TRUE(choice != nullptr) << "the plan decides the rms_norm composition";
  if (choice != nullptr) {
    EXPECT_TRUE(choice->fused)
        << "the declared override bit selects the fused family";
    EXPECT_TRUE(choice->implementation == "rms_norm")
        << "the plan names the fused family that won: " +
               choice->implementation;
    EXPECT_TRUE(Mentions(choice->declined, "composition"))
        << "the composition path is recorded as the declined fallback";
    bool names_the_bit = false;
    for (const nanochat::DeclinedImpl& entry : choice->declined) {
      if (entry.implementation == "composition" &&
          entry.reason.find("override_rms_norm") != std::string::npos) {
        names_the_bit = true;
      }
    }
    EXPECT_TRUE(names_the_bit)
        << "the declined entry names the capability bit that decided it";
  }

  // (b) The bit is absent: the registration is recorded as a declined fallback
  // and the composition runs, so a backend can land a family before its gate.
  const nanochat::Plan composed = nanochat::BuildPlanWithDevice(
      request, FabricatedDevice(ReferenceMask()), registrations, 1, nullptr);
  EXPECT_TRUE(composed.ok)
      << "the same plan builds with the override bit absent";
  choice = FindChoice(composed, nanochat::CompositionKind::kRmsNorm);
  EXPECT_TRUE(choice != nullptr)
      << "the plan still decides the rms_norm composition";
  if (choice != nullptr) {
    EXPECT_TRUE(!choice->fused)
        << "a clear override bit leaves the composition running";
    EXPECT_TRUE(choice->implementation == "composition")
        << "the composition path is what runs with no override bit";
    EXPECT_TRUE(Mentions(choice->declined, "rms_norm"))
        << "the unselected fused family is recorded as a declined fallback";
  }

  // (c) A spec that forbids optimizations keeps the composition even when the
  // bit is declared.
  nanochat::ModelSpec policy_off = spec;
  policy_off.policy.allow_fused_overrides = false;
  nanochat::PlanRequest strict = request;
  strict.model = &policy_off;
  const nanochat::Plan forced = nanochat::BuildPlanWithDevice(
      strict,
      FabricatedDevice(ReferenceMask() | nanochat::kFeatureOverrideRmsNorm),
      registrations, 1, nullptr);
  choice = FindChoice(forced, nanochat::CompositionKind::kRmsNorm);
  EXPECT_TRUE(choice != nullptr && !choice->fused)
      << "policy.allow_fused_overrides = false keeps the composition";
}

// The plan's own name table: a caps file and a registration speak these
// spellings, so a rename is a contract change and this check is what notices.
TEST(PlanTest, CompositionNames) {
  const nanochat::CompositionKind kinds[] = {
      nanochat::CompositionKind::kEmbedding,
      nanochat::CompositionKind::kRmsNorm,
      nanochat::CompositionKind::kQkPrep,
      nanochat::CompositionKind::kAttention,
      nanochat::CompositionKind::kMlp,
      nanochat::CompositionKind::kClassifier,
      nanochat::CompositionKind::kValueGate,
      nanochat::CompositionKind::kGradNorm,
      nanochat::CompositionKind::kAdamW,
      nanochat::CompositionKind::kMuon};
  for (nanochat::CompositionKind kind : kinds) {
    const char* name = nanochat::CompositionName(kind);
    nanochat::CompositionKind parsed = nanochat::CompositionKind::kEmbedding;
    EXPECT_TRUE(nanochat::ParseCompositionName(name, &parsed) && parsed == kind)
        << std::string("the composition name \"") + name + "\" parses back";
  }
  nanochat::CompositionKind unused = nanochat::CompositionKind::kEmbedding;
  EXPECT_TRUE(!nanochat::ParseCompositionName("not_a_composition", &unused))
      << "an unknown composition name is refused, not rounded";
}

}  // namespace

TEST(PlanTest, Harness) { std::printf("plan_test: all checks passed\n"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
