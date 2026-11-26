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

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/cuda_emu.h"

namespace nanochat {
namespace test {
namespace emu {

//: The failures of the checks in this translation unit.
inline int& Failures() {
  static int failures = 0;
  return failures;
}

inline void Fail(const std::string& message) {
  std::fprintf(stderr, "FAIL [schedule=%s]: %s\n",
               ::nanochat::emu::ReverseSchedule() ? "descending" : "ascending",
               message.c_str());
  ++Failures();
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
// cannot know its build; the emulation tier itself runs fp32, which
// `docs/testing.md` states.
inline double Atol() { return kComputeIsBf16 ? 0.02 : 1e-5; }

inline double Rtol() { return kComputeIsBf16 ? 0.03 : 1e-4; }

inline void ExpectClose(const std::vector<float>& got,
                        const std::vector<float>& want,
                        const std::string& what) {
  if (got.size() != want.size()) {
    Fail(Format("%s: size %zu vs %zu", what.c_str(), got.size(), want.size()));
    return;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    // An exact match is a match, which covers the two infinities a masked
    // reduction leaves behind: `inf - inf` is a NaN and not a difference.
    if (got[i] == want[i]) continue;
    const double limit =
        Atol() +
        Rtol() * std::max<double>({std::fabs(got[i]), std::fabs(want[i])});
    if (!(std::fabs(static_cast<double>(got[i]) -
                    static_cast<double>(want[i])) <= limit)) {
      Fail(Format("%s[%zu]: emulated %.9g vs reference %.9g", what.c_str(), i,
                  got[i], want[i]));
      return;
    }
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

//: Runs `cases` in both schedule orders and answers the failure count.
//: Ascending runs each thread up to its next barrier in thread order, so a
//: reader whose index is above the writer's happens to see the write;
//: descending runs it before the write and sees the previous phase. A family
//: that passes one order and fails the other is missing a barrier.
inline int RunBothOrders(void (*cases)()) {
  for (bool reverse : {false, true}) {
    ::nanochat::emu::SetReverseSchedule(reverse);
    cases();
  }
  ::nanochat::emu::SetReverseSchedule(false);
  return Failures();
}

}  // namespace emu
}  // namespace test
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_EMU_COMPARE_H_
