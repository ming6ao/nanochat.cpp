#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PROFILE_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PROFILE_H_

// The active emulated device declaration.
//
// The capability answer, the runtime attributes, and the launch checks all read
// one row of the device declaration table. `NANOCHAT_PROFILE` names that row;
// an unset value answers `h100`, and an unknown value stops with the declared
// names.

#include <cstddef>

namespace nanochat {

struct DeviceProfile;

namespace emu {

// The active row. The returned reference stays valid for the life of the
// process.
const DeviceProfile& ActiveProfile();

// The fields the runtime and the launcher need without including the profile
// header in every emulated translation unit.
int ActiveMaxThreadsPerBlock();
std::size_t ActiveMaxSharedMemoryBytes();
int ActiveWarpSize();

// The instruction-set arm the active profile selects. The current tree has one
// arm, Hopper at compute capability 9.0. A profile with no arm stops with a
// named gap.
const char* ActiveEmulationArch();

}  // namespace emu
}  // namespace nanochat

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_EMU_PROFILE_H_
