// The capability answer of the emulated device.
//
// An emulated translation unit is a real device source built by the host
// compiler, and its host half asks whether the device holds the instruction.
// The answer is the declaration row that `NANOCHAT_PROFILE` names, so one
// run states one device.
//
// A row cannot state two facts, and this file states them: the device index is
// 0, and every matrix multiply delegates to the CPU reference.

#include <cstdint>

#include "nanochat/device_profile.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/emu_profile.h"

namespace nanochat {
namespace kernels {

Caps GetCaps() {
  // The arm check refuses a profile with no instruction set before the first
  // kernel reaches a device instruction.
  (void)::nanochat::emu::ActiveEmulationArch();
  Caps caps = CapsFromProfile(::nanochat::emu::ActiveProfile());
  caps.device_index = 0;
  return caps;
}

}  // namespace kernels
}  // namespace nanochat
