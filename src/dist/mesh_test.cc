// src/dist/mesh_test.cc -- the device mesh for the single-client multi-device
// runtime.
//
// Covers the data-mesh construction, the rank-1 rule, the axis name, and the
// backend device enumeration. CPU only; no GPU and no broker.

#include <cstdio>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nanochat/mesh.h"
#include "nanochat/mesh_validate.h"
#include "nanochat/sandbox.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

TEST(MeshTest, DataMesh) {
  const nanochat::MeshSpec mesh = nanochat::MeshSpec::Data(4);
  EXPECT_THAT(nanochat::ValidateMeshSpec(mesh), IsOk())
      << "a data mesh failed validation";
  EXPECT_EQ(mesh.size(), 4) << "a data mesh of 4 has the wrong size";
  EXPECT_EQ(mesh.axes(), 1) << "a data mesh must have one axis";
  EXPECT_FALSE(mesh.axis_names.size() != 1 ||
               mesh.axis_names[0] != nanochat::kMeshDataAxis)
      << "a data mesh has the wrong axis name";
}

TEST(MeshTest, DataMeshClampsSize) {
  const nanochat::MeshSpec mesh = nanochat::MeshSpec::Data(0);
  EXPECT_TRUE(nanochat::ValidateMeshSpec(mesh).ok())
      << "a data mesh of 0 failed validation";
  EXPECT_EQ(mesh.size(), 1) << "a data mesh of 0 must clamp to 1";
}

TEST(MeshTest, DeviceIndices) {
  const nanochat::MeshSpec mesh = nanochat::MeshSpec::Data({3, 1});
  EXPECT_EQ(mesh.size(), 2) << "a device-index mesh has the wrong size";
  EXPECT_EQ(mesh.device_indices, std::vector<int>({3, 1}))
      << "the device indices are wrong";
  EXPECT_TRUE(nanochat::ValidateMeshSpec(mesh).ok())
      << "a device-index mesh failed validation";
  // The reference backend binds every thread to the one host device.
  nanochat::SelectDevice(0);
}

TEST(MeshTest, RejectsRankTwo) {
  nanochat::MeshSpec mesh;
  mesh.shape = {2, 2};
  mesh.axis_names = {"data", "model"};
  const absl::Status valid = nanochat::ValidateMeshSpec(mesh);
  EXPECT_FALSE(valid.ok()) << "a rank-2 mesh passed validation";
  EXPECT_FALSE(valid.message().empty())
      << "the rank-2 rejection carries no reason";
}

TEST(MeshTest, RejectsUnknownAxis) {
  nanochat::MeshSpec mesh;
  mesh.shape = {2};
  mesh.axis_names = {"model"};
  const absl::Status valid = nanochat::ValidateMeshSpec(mesh);
  EXPECT_FALSE(valid.ok()) << "an unknown axis name passed validation";
  EXPECT_FALSE(valid.message().empty())
      << "the axis-name rejection carries no reason";
}

TEST(MeshTest, RejectsEmptyMesh) {
  nanochat::MeshSpec mesh;
  EXPECT_FALSE(nanochat::ValidateMeshSpec(mesh).ok())
      << "an empty mesh passed validation";
}

TEST(MeshTest, EnumerateDevices) {
  const std::vector<nanochat::DeviceInfo> devices =
      nanochat::EnumerateDevices();
  EXPECT_FALSE(devices.empty()) << "EnumerateDevices returned no device";
  for (std::size_t i = 0; i < devices.size(); ++i) {
    EXPECT_FALSE(devices[i].name == nullptr || devices[i].name[0] == '\0')
        << "a device has an empty name";
    EXPECT_EQ(devices[i].ordinal, static_cast<int>(i))
        << "a device ordinal does not match its list position";
  }
}

}  // namespace

TEST(MeshTest, Harness) { nanochat::RequireSandboxOrDie("test"); }

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
