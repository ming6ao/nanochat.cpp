// The active emulated device declaration.
//
// One resolver serves the capability answer, the runtime attributes, and the
// launch checks, so one run states one device row.

#include "tools/cuda_sim/emu/emu_profile.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#include "nanochat/device_profile.h"

namespace nanochat {
namespace emu {
namespace {

constexpr char kDefaultProfile[] = "h100";

}  // namespace

const DeviceProfile& ActiveProfile() {
  const char* named = std::getenv("NANOCHAT_PROFILE");
  const std::string wanted =
      (named != nullptr && *named != '\0') ? named : kDefaultProfile;
  const DeviceProfile* profile = FindDeviceProfile(wanted);
  if (profile == nullptr) {
    // An unknown name stops the run. Answering as another device would prove
    // the wrong instruction.
    std::fprintf(stderr, "emu: no declaration names \"%s\"; declared: %s\n",
                 wanted.c_str(), DeviceNameList().c_str());
    std::abort();
  }
  return *profile;
}

int ActiveMaxThreadsPerBlock() { return ActiveProfile().max_threads_per_block; }
std::size_t ActiveMaxSharedMemoryBytes() {
  return ActiveProfile().max_shared_memory_per_block;
}
int ActiveWarpSize() { return ActiveProfile().warp_size; }

const char* ActiveEmulationArch() {
  const DeviceProfile& profile = ActiveProfile();
  if (profile.compute_major == 9 && profile.compute_minor == 0) {
    return "sm_90a";
  }
  std::fprintf(stderr,
               "emu: no instruction arm for device \"%s\" at compute "
               "capability %d.%d\n",
               profile.name, profile.compute_major, profile.compute_minor);
  std::abort();
}

}  // namespace emu
}  // namespace nanochat
