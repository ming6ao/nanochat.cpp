// tests/emu_compare.h -- the shared comparison kit of the emulation tier.
//
// Every acceptance check of the emulation engine compares real device code,
// which the host compiler compiles through `tools/cuda_sim/emu/cuda_emu.h`,
// against the CPU reference through the same seam. The tolerance, the
// deterministic input, the storage conversions, and the two-order driver are
// shared here so that three files state them once.
//
// CPU only: no GPU, no driver, no toolkit.

#ifndef NANOCHAT_TESTS_EMU_COMPARE_H_
#define NANOCHAT_TESTS_EMU_COMPARE_H_

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/cuda_emu.h"

namespace nanochat {
namespace test {
namespace emu {

//: The schedule order in effect, for a failure message.
inline const char* ScheduleName() {
  return ::nanochat::emu::ReverseSchedule() ? "descending" : "ascending";
}

inline std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

// The tolerance of the comparison. The emulated kernels store `ComputeType`, so
// a bf16 build rounds every result to seven mantissa bits while the CPU
// reference accumulates in double; the bounds carry that storage granularity.
// One pair serves every family. The bf16 branch is stated because a header
// cannot know its build, and it is exercised: `//tests:precision_bf16` runs the
// kernel, family, and reduction comparisons at `--config=bf16` beside the
// reference's own acceptance check (`backends/cpu/kernels_test.cc`), so the
// emulation tier has a bf16 verdict and not only an fp32 one.
//
// The finite-difference checks of `backends/cpu/kernels_test.cc` are the fp32
// gate and say so, because a stored loss makes a central difference noise.
inline double Atol() { return kComputeIsBf16 ? 0.02 : 1e-5; }

inline double Rtol() { return kComputeIsBf16 ? 0.03 : 1e-4; }

inline void ExpectClose(const std::vector<float>& got,
                        const std::vector<float>& want,
                        const std::string& what) {
  ASSERT_EQ(got.size(), want.size())
      << what << " [schedule=" << ScheduleName() << "]";
  for (std::size_t i = 0; i < got.size(); ++i) {
    // An exact match is a match, which covers the two infinities a masked
    // reduction leaves behind: `inf - inf` is a NaN and not a difference.
    if (got[i] == want[i]) continue;
    const double limit =
        Atol() +
        Rtol() * std::max<double>({std::fabs(got[i]), std::fabs(want[i])});
    ASSERT_NEAR(got[i], want[i], limit)
        << what << "[" << i << "] [schedule=" << ScheduleName() << "]";
  }
}

//: A deterministic, well-conditioned input. Large enough that the comparison
//: does not saturate, and varied enough that a wrong reduction order shows.
inline std::vector<float> MakeInput(std::size_t count, float scale, int seed) {
  std::vector<float> out(count);
  std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u + 1u;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    const float unit =
        static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f;
    out[i] = unit * scale;
  }
  return out;
}

inline ComputeType ToStorage(float value) { return ComputeFromFloat(value); }

inline float ToFloat(ComputeType value) { return ComputeToFloat(value); }

inline std::vector<float> ToFloat(const std::vector<ComputeType>& values) {
  std::vector<float> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = ToFloat(values[i]);
  return out;
}

inline std::vector<ComputeType> ToStorage(const std::vector<float>& values) {
  std::vector<ComputeType> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = ToStorage(values[i]);
  return out;
}

//: Runs `cases` in both schedule orders.
//: Ascending runs each thread up to its next barrier in thread order, so a
//: reader whose index is above the writer's happens to see the write;
//: descending runs it before the write and sees the previous phase. A family
//: that passes one order and fails the other is missing a barrier.
inline void RunBothOrders(void (*cases)()) {
  for (bool reverse : {false, true}) {
    ::nanochat::emu::SetReverseSchedule(reverse);
    cases();
  }
  ::nanochat::emu::SetReverseSchedule(false);
}

}  // namespace emu
}  // namespace test
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_EMU_COMPARE_H_
