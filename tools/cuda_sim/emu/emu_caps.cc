// The capability answer of the emulated device.
//
// An emulated translation unit is a real device source built by the host
// compiler, and its host half asks whether the device holds the instruction.
// The answer is the declaration row that `NANOCHAT_SIM_PROFILE` names, so one
// run states one device.
//
// A row cannot state two facts, and this file states them: the device index is
// 0, and `has_cublas` is false, because every matrix multiply delegates to the
// CPU backend.

#include <cstdio>
#include <cstdlib>
#include <string>

#include "nanochat/device_profile.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace kernels {
namespace {

constexpr char kDefaultProfile[] = "h100";

}  // namespace

Caps GetCaps() {
  const char* named = std::getenv("NANOCHAT_SIM_PROFILE");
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
  Caps caps = CapsFromProfile(*profile);
  caps.device_index = 0;
  caps.has_cublas = false;
  return caps;
}

}  // namespace kernels
}  // namespace nanochat
