// The profile runtime gate: one device declaration answers every runtime
// question.
//
// The capability answer (`GetCaps`), the two capability attributes, the shared
// memory answer, and the launch-limit refusals all read `NANOCHAT_PROFILE`
// through one resolver. A run that answered two devices would prove the wrong
// instruction.

#include <cstdlib>
#include <cstring>
#include <string>

#include "gtest/gtest.h"
#include "nanochat/device_profile.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"
#include "tools/cuda_sim/emu/cuda_emu.h"
#include "tools/cuda_sim/emu/emu_profile.h"

namespace {

void SetProfile(const char* name) {
  if (name == nullptr) {
    unsetenv("NANOCHAT_PROFILE");
    return;
  }
  setenv("NANOCHAT_PROFILE", name, 1);
}

__global__ void EmptyKernel() {}

TEST(ProfileRuntimeTest, AttributesFollowTheSelectedProfile) {
  nanochat::RequireSandboxOrDie("test");
  for (const nanochat::DeviceProfile* profile : nanochat::AllDeviceProfiles()) {
    SetProfile(profile->name);
    const nanochat::Caps caps = nanochat::kernels::GetCaps();
    EXPECT_EQ(std::string(caps.device_name), profile->name);
    EXPECT_EQ(caps.compute_major, profile->compute_major);
    EXPECT_EQ(caps.compute_minor, profile->compute_minor);
    EXPECT_EQ(caps.total_memory_bytes, profile->total_memory_bytes);

    int major = -1;
    int minor = -1;
    int shared = -1;
    EXPECT_EQ(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0),
        cudaSuccess);
    EXPECT_EQ(
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0),
        cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(
                  &shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0),
              cudaSuccess);
    EXPECT_EQ(major, profile->compute_major);
    EXPECT_EQ(minor, profile->compute_minor);
    EXPECT_EQ(shared, static_cast<int>(profile->max_shared_memory_per_block));
    EXPECT_EQ(nanochat::emu::ActiveMaxThreadsPerBlock(),
              profile->max_threads_per_block);
    EXPECT_EQ(nanochat::emu::ActiveWarpSize(), profile->warp_size);
    EXPECT_EQ(std::string(nanochat::emu::ActiveEmulationArch()), "sm_90a");
  }
  SetProfile(nullptr);
}

TEST(ProfileRuntimeTest, DefaultProfileIsH100) {
  nanochat::RequireSandboxOrDie("test");
  SetProfile(nullptr);
  const nanochat::DeviceProfile* h100 = nanochat::FindDeviceProfile("h100");
  ASSERT_NE(h100, nullptr);
  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  EXPECT_EQ(std::string(caps.device_name), "h100");
  EXPECT_EQ(caps.compute_major, h100->compute_major);
}

TEST(ProfileRuntimeTest, UnknownProfileStops) {
  nanochat::RequireSandboxOrDie("test");
  SetProfile("no-such-device");
  EXPECT_DEATH({ (void)nanochat::kernels::GetCaps(); }, "no declaration names");
  SetProfile(nullptr);
}

TEST(ProfileRuntimeTest, LaunchLimitsFollowTheProfile) {
  nanochat::RequireSandboxOrDie("test");
  SetProfile("h100");
  const nanochat::DeviceProfile* h100 = nanochat::FindDeviceProfile("h100");
  ASSERT_NE(h100, nullptr);
  EXPECT_DEATH(
      {
        nanochat::emu::LaunchEmulatedKernel(
            EmptyKernel, dim3(1), dim3(h100->max_threads_per_block + 1), 0);
      },
      "launch geometry invalid");
  EXPECT_DEATH(
      {
        nanochat::emu::LaunchEmulatedKernel(
            EmptyKernel, dim3(1), dim3(1),
            h100->max_shared_memory_per_block + 1);
      },
      "dynamic shared bytes");
  SetProfile(nullptr);
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
