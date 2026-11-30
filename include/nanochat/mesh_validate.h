#ifndef NANOCHAT_MESH_VALIDATE_H_
#define NANOCHAT_MESH_VALIDATE_H_

#include <cstddef>
#include <string>

#include "absl/status/status.h"
#include "nanochat/mesh.h"

// The check for a `MeshSpec`. It lives beside `nanochat/mesh.h` rather than
// inside it, because a device source reaches `mesh.h` and that header parses no
// Abseil type. No device source reaches this header, so the check names a
// status here (`docs/dependency-admission.md`, the boundary rule).

namespace nanochat {

// Validates the mesh against the supported set: one axis, named "data", with a
// positive size, and a device-index list that either is empty or matches the
// size.
[[nodiscard]] inline absl::Status ValidateMeshSpec(const MeshSpec& mesh) {
  if (mesh.shape.empty()) {
    return absl::InvalidArgumentError("the mesh has no axes");
  }
  if (mesh.shape.size() != mesh.axis_names.size()) {
    return absl::InvalidArgumentError(
        "the mesh shape and the axis names differ in length");
  }
  if (mesh.shape.size() != 1) {
    return absl::InvalidArgumentError(
        "the runtime supports a rank-1 mesh only; this mesh has " +
        std::to_string(mesh.shape.size()) + " axes");
  }
  if (mesh.shape[0] < 1) {
    return absl::InvalidArgumentError("the mesh axis size must be positive");
  }
  if (mesh.axis_names[0] != kMeshDataAxis) {
    return absl::InvalidArgumentError(
        "the one mesh axis must be named \"" + std::string(kMeshDataAxis) +
        "\"; this mesh names it \"" + mesh.axis_names[0] + "\"");
  }
  if (!mesh.device_indices.empty() &&
      mesh.device_indices.size() != static_cast<std::size_t>(mesh.size())) {
    return absl::InvalidArgumentError(
        "the device index list does not match the mesh size");
  }
  return absl::Status();
}

}  // namespace nanochat

#endif  // NANOCHAT_MESH_VALIDATE_H_
