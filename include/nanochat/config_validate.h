#ifndef NANOCHAT_CONFIG_VALIDATE_H_
#define NANOCHAT_CONFIG_VALIDATE_H_

#include <cmath>
#include <string>

#include "absl/status/status.h"
#include "nanochat/config.h"

// The check for a `Config`. It lives beside `nanochat/config.h` rather than
// inside it, because a device source reaches `config.h` and that header parses
// no Abseil type. No device source reaches this header, so the check names a
// status here (`docs/dependency-admission.md`, the boundary rule).

namespace nanochat {

// Checks the model dimensions before the graph allocates its parameters. An
// empty window pattern means full-context attention at every layer.
[[nodiscard]] inline absl::Status ValidateConfig(const Config& config) {
  if (config.num_layers <= 0 || config.num_heads <= 0 ||
      config.num_kv_heads <= 0 || config.hidden_dim <= 0 ||
      config.seq_len <= 0 || config.vocab_size <= 0 ||
      config.padded_vocab_size <= 0) {
    return absl::InvalidArgumentError(
        "model dimensions and vocabulary sizes must be positive");
  }
  if (config.hidden_dim < 24) {
    return absl::InvalidArgumentError(
        "hidden_dim must be at least 24 for the smear and value "
        "gates");
  }
  if (config.hidden_dim % config.num_heads != 0) {
    return absl::InvalidArgumentError(
        "hidden_dim must be divisible by num_heads");
  }
  if (config.num_heads % config.num_kv_heads != 0) {
    return absl::InvalidArgumentError(
        "num_heads must be divisible by num_kv_heads");
  }
  if (config.head_dim() % 2 != 0) {
    return absl::InvalidArgumentError(
        "head_dim must be even for rotary embeddings");
  }
  if (config.padded_vocab_size < config.vocab_size) {
    return absl::InvalidArgumentError(
        "padded_vocab_size must be >= vocab_size");
  }
  if (!(config.rope_base > 0.0f) || !std::isfinite(config.rope_base)) {
    return absl::InvalidArgumentError("rope_base must be finite and positive");
  }
  for (char kind : config.window_pattern) {
    if (kind != 'S' && kind != 'L') {
      return absl::InvalidArgumentError(
          "window_pattern can contain only 'S' and 'L'");
    }
  }
  return absl::Status();
}

}  // namespace nanochat

#endif  // NANOCHAT_CONFIG_VALIDATE_H_
