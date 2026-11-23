// The capability answer of the emulated device (docs/simulator.md section 9).
//
// An emulated translation unit is the real device source compiled by the host
// compiler, and its host half asks two questions the device would answer: can
// this build run the instruction, and is this a part that holds it. The
// emulation stands for one Hopper part, so this file is the answer of that
// part.
//
// One definition, and the reason it lives here: `//backends/cpu` answers the
// same declaration with the reference backend's capabilities, and a simulator
// test links one of the two and never both, so a test that runs a Hopper
// instruction states a Hopper part.

#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {

Caps GetCaps() {
  Caps caps;
  caps.device_index = 0;
  caps.compute_major = 9;
  caps.compute_minor = 0;
  caps.total_memory_bytes = 0;
  caps.is_device = true;
  caps.has_cublas = false;
  caps.has_tensor_cores = true;
  caps.supports_fp32 = true;
  caps.supports_bf16 = true;
  caps.supports_fp8 = false;
  caps.feature_mask = kFeatureBf16 | kFeatureFp32;
  caps.device_name = "emulated hopper";
  return caps;
}

}  // namespace kernels
}  // namespace nanochat
