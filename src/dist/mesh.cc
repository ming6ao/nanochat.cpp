// src/dist/mesh.cc -- the host-side mesh for the single-client multi-device
// runtime. This file holds no vendor code and no compute: it validates the mesh
// shape and the axis name, so the runtime and the Python client share one rule.
// `EnumerateDevices` is backend-provided.

#include "nanochat/mesh.h"

#include <string>
#include <utility>

namespace nanochat {
namespace {

constexpr const char* kDataAxis = kMeshDataAxis;

}  // namespace

MeshSpec MeshSpec::Data(int size) {
  const int count = size < 1 ? 1 : size;
  std::vector<int> device_indices(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    device_indices[static_cast<std::size_t>(i)] = i;
  }
  return Data(std::move(device_indices));
}

MeshSpec MeshSpec::Data(std::vector<int> device_indices) {
  MeshSpec mesh;
  if (device_indices.empty()) device_indices.push_back(0);
  // `assign` and not a braced list: a one-element list reaches `std::copy`
  // through `stl_algobase.h`, and GCC 12 reports a false `-Warray-bounds` there
  // at `-O2`. The tree builds with warnings as errors, so the shorter spelling
  // costs a build.
  mesh.shape.assign(1, static_cast<int>(device_indices.size()));
  mesh.axis_names.assign(1, kDataAxis);
  mesh.device_indices = std::move(device_indices);
  return mesh;
}

int MeshSpec::size() const {
  int total = 1;
  for (int dim : shape) total *= dim;
  return total;
}

}  // namespace nanochat
