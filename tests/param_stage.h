#ifndef NANOCHAT_TESTS_PARAM_STAGE_H_
#define NANOCHAT_TESTS_PARAM_STAGE_H_

// Test-only helper for writing fixture parameters into a model.
//
// The canonical persistent weight is the fp32 master, and the compute copy is
// derived from it. A fixture carries fp32 values, so a test writes the master
// and then asks the model to rebuild the compute copy with
// `Model::SyncCompute`. In the fp32 build the master aliases the compute copy,
// so the write is the same write and the sync is a no-op.
//
// This header is part of the `//tests:oracle_fixture` library, so the fixture
// readers that need it already depend on it.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "nanochat/kernels.h"
#include "nanochat/model.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace testutil {

// True when this build stores compute tensors as fp32.
//
// A test that compares against a committed fp32 PyTorch golden stops in a
// low-precision build, and says why.
//
// The goldens are fp32 artifacts of a *trajectory*: each step trains from the
// previous step's parameters, and a bf16 or fp8 build follows a different
// trajectory. The measured bf16 error after five steps is a parameter L2 of
// `0.55` against a bound of `1e-3`, and a final parameter value of `4.96`, so
// no useful width exists against an fp32 golden. A low-precision gate needs a
// bf16 golden of its own, and that is a separate record.
//
// The low-precision gate that does exist is the numeric trace: its fixture
// carries a bf16 and an fp8 section, and `//tests:numerics_trace_test` compares
// its own section through the near-tie rule of `tests/numerics_trace.h`.
inline constexpr bool kFp32Compute = !nanochat::kComputeIsBf16;

// The precision name of this build: `fp32`, `bf16`, or `fp8`.
inline std::string BuildPrecisionName() {
  switch (nanochat::kBuildPrecision) {
    case nanochat::BuildPrecision::kBf16:
      return "bf16";
    case nanochat::BuildPrecision::kFp8:
      return "fp8";
    case nanochat::BuildPrecision::kFp32:
    default:
      return "fp32";
  }
}

// The precision a caller asked for, from `NANOCHAT_EXPECT_PRECISION`, or an
// empty string when the caller named none. `tools/nanochat test --config NAME`
// sets it.
//
// The three precisions share one Bazel output tree, so a build of one replaces
// the other legs' artifacts. A stale artifact would compare the wrong section
// and pass. A golden comparison therefore states the precision it expects.
inline std::string ExpectedPrecisionMismatch() {
  const char* expected = std::getenv("NANOCHAT_EXPECT_PRECISION");
  if (expected == nullptr || *expected == '\0') return std::string();
  const std::string got = BuildPrecisionName();
  if (got == expected) return std::string();
  return "this artifact computes in " + got + " and the caller asked for " +
         expected + "; rebuild with --config=" + expected +
         " (the three precisions share one output tree)";
}

// Returns true when a trajectory-fixture parity test must stop without running.
// The skip is printed, so a low-precision run records why the leg was not
// exercised and the reason is not mistaken for a pass.
inline bool SkipFp32Golden(const char* test_name) {
  if (kFp32Compute) return false;
  std::printf(
      "%s: skipped (low-precision build; the committed fixture is an fp32 "
      "trajectory)\n",
      test_name);
  return true;
}

// Writes `values` (length `view.count`) into the parameter's fp32 master.
// The caller calls `model->SyncCompute()` once after the last parameter.
inline void StageParameter(const ParamView& view, const float* values) {
  if (view.master == nullptr || view.count <= 0 || values == nullptr) return;
  kernels::Memcpy(view.master, values,
                  static_cast<std::size_t>(view.count) * sizeof(float),
                  CopyDir::kHostToDevice);
}

}  // namespace testutil
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_PARAM_STAGE_H_
