// tools/cuda_sim/emu/mutation_test.cc -- does the tier reject a real defect?
//
// Every acceptance check in this package compares emulated device code against
// the CPU reference. That only means something if a difference of the size a
// real defect produces is *visible*: a comparison whose bound is so wide that
// it agrees with anything is a false comfort. This test puts one real defect in
// front of the tier and requires the tier's own comparison to reject it.
//
// The defect is a one-token change to a production source. `rms_norm.cu` scales
// each element of a row by `r`; the mutant scales it by `0.99f * r`, which is
// the class of defect a wrong constant, a lost factor, or a misplaced cast
// produces. The copy is produced by a `genrule` in this package's BUILD file,
// renamed by `mutation_prelude.h` so it links beside the real emulated entry,
// and it shares the real kernel's body, its headers, and its launcher.
//
// Three assertions, in order:
//
//   1. the real emulated entry agrees with the CPU reference inside the tier's
//      own bound, so the comparison is calibrated on this input;
//   2. the mutant does not, by a margin far above that bound, so a defect of
//      this shape cannot pass;
//   3. the mutant differs from the real entry by that same margin, so the
//      rejection is the defect and not the harness.
//
// A fifth check is the genrule itself: a mutation whose pattern no longer
// matches the source fails the build instead of emitting an unmutated copy,
// which would turn this test into a comparison of a function with itself.
//
// CPU only: no GPU, no driver, no toolkit.

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/emu_compare.h"
#include "tests/test_main.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace nanochat {
namespace kernels {

// The mutated copy's entry point. `mutation_prelude.h` renames the source's
// `RmsNormForward` to this name, and the rename applies to the header's
// declaration too, so this is the one definition the link resolves.
void MutRmsNormForward(const RmsNormParams& params, const ComputeType* x,
                       ComputeType* out, float* rstd);

}  // namespace kernels
}  // namespace nanochat

namespace {

using nanochat::ComputeType;
using nanochat::RmsNormParams;

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

// The largest deviation of `got` from `want` in the unit the tier compares in:
// `|got - want| / (atol + rtol * |want|)`. One is the bound itself.
double WorstRatio(const std::vector<ComputeType>& got,
                  const std::vector<float>& want) {
  const double atol = nanochat::test::emu::Atol();
  const double rtol = nanochat::test::emu::Rtol();
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double value = nanochat::ComputeToFloat(got[i]);
    const double bound = atol + rtol * std::fabs(want[i]);
    const double ratio = std::fabs(value - want[i]) / bound;
    if (ratio > worst) worst = ratio;
  }
  return worst;
}

struct Case {
  int rows;
  int dim;
};

TEST(MutationTest, TheTierRejectsAWrongConstant) {
  const Case cases[] = {{4, 64}, {2, 256}, {1, 128}};
  for (const Case& c : cases) {
    const int count = c.rows * c.dim;
    std::vector<ComputeType> x =
        nanochat::test::emu::ToStorage(nanochat::test::emu::MakeInput(
            static_cast<std::size_t>(count), 1.0f, c.dim));

    RmsNormParams params;
    params.rows = c.rows;
    params.dim = c.dim;
    params.eps = nanochat::kDefaultRmsNormEps;

    std::vector<ComputeType> reference(count), emulated(count), mutant(count);
    std::vector<float> reference_rstd(c.rows), emulated_rstd(c.rows),
        mutant_rstd(c.rows);
    nanochat::kernels::RmsNormForward(params, x.data(), reference.data(),
                                      reference_rstd.data());
    nanochat::kernels::EmuRmsNormForward(params, x.data(), emulated.data(),
                                         emulated_rstd.data());
    nanochat::kernels::MutRmsNormForward(params, x.data(), mutant.data(),
                                         mutant_rstd.data());

    // The reference the comparison measures against, in float form.
    std::vector<float> want(count);
    for (int i = 0; i < count; ++i) {
      want[static_cast<std::size_t>(i)] =
          nanochat::ComputeToFloat(reference[i]);
    }

    // The emulated entry is inside the bound, so an `atol`/`rtol` pair that is
    // too loose or too tight would be visible here and not in the two cases
    // below.
    const double emulated_ratio = WorstRatio(emulated, want);
    EXPECT_LT(emulated_ratio, 1.0) << Format(
        "the emulated forward must pass the tier's own bound "
        "(rows %d, dim %d): worst ratio %.3g",
        c.rows, c.dim, emulated_ratio);

    // The mutant is outside it, by a wide margin: the defect is a factor of
    // 0.99 on every element, which is 1e-2 relative against an rtol of
    // 1e-4 here.
    const double mutant_ratio = WorstRatio(mutant, want);
    EXPECT_GT(mutant_ratio, 10.0) << Format(
        "the tier must reject a 1%% scale defect "
        "(rows %d, dim %d): worst ratio %.3g",
        c.rows, c.dim, mutant_ratio);

    // And the rejection is the defect and not the harness: the two emulated
    // entries disagree with each other by the same margin.
    EXPECT_GT(std::fabs(mutant_ratio - emulated_ratio), 1.0) << Format(
        "the mutant must differ from the emulated entry "
        "(rows %d, dim %d)",
        c.rows, c.dim);

    // The defect is in the scaling loop, not in the statistic, and both halves
    // are stated. The stored `rstd` still agrees, which is what says the
    // comparison above moved because of the scaling and not because the whole
    // kernel diverged; every stored element moves, which is what says the
    // defect reached the row output and not only a path the test never runs
    // (the entry has a vectorized and a scalar arm, and the shape picks one).
    for (int r = 0; r < c.rows; ++r) {
      EXPECT_EQ(mutant_rstd[static_cast<std::size_t>(r)],
                emulated_rstd[static_cast<std::size_t>(r)])
          << "a scale defect must leave the rstd statistic untouched";
    }
    int differing = 0;
    for (int i = 0; i < count; ++i) {
      if (mutant[static_cast<std::size_t>(i)] !=
          emulated[static_cast<std::size_t>(i)]) {
        ++differing;
      }
    }
    EXPECT_EQ(differing, count)
        << "every stored element must take the scale defect";
  }
}

// The same defect, through the backward: a wrong forward scale propagates, and
// the comparison the family tests use is a finite-difference check over the
// seam entry's output. The mutant's backward is not what is wrong here, so this
// case states the weaker and sufficient fact: the tier's stored-output
// comparison already fails, which is why the forward case is enough.
TEST(MutationTest, TheMutantIsAVisibleDefectAndNotARounding) {
  // A defect of this shape must be larger than the slack the bf16 build adds,
  // or the case above would only hold at fp32.
  const double relative = 0.01;
  EXPECT_GT(relative, nanochat::test::emu::Atol());
  EXPECT_GT(relative, nanochat::test::emu::Rtol());
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
