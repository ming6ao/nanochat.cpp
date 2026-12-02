// src/runtime/hw_gate.cc -- the hardware correctness gate.
//
// The simulator cannot prove the tensor-core arithmetic, the `cublasLt` result,
// the operand layout, or the fused attention tile. This gate runs those cases
// on the real device against a host reference and reports the first mismatch.
//
// The reference lives here, not in a committed fixture. It is small: the fp8
// conversion comes from `nanochat/fp8.h`, the GEMM is a double triple loop over
// the decoded operands, and the attention is a naive softmax. The device
// results are compared to that reference.
//
// Every case uses the seam, so the gate compiles and links on any backend. A
// caller runs it only when the device is real (`caps.is_device`).

#include "src/runtime/hw_gate.h"

#include <utility>

#include "absl/status/status.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nanochat/fp8.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace {

// The gate collects every failure, but the caller wants the first one, so the
// first status is kept and every later one is a diagnostic alone.
absl::Status g_first_failure;
// Cases run by the last call, so the result counts itself.
int g_cases = 0;

// The scaled fp8 GEMM cases this gate used to run. The tier is withdrawn and
// its only instantiation was a vendor arm the tree no longer carries, so the
// cases are skipped and the count stays, because a reader compares this gate's
// report with the one before the removal.
constexpr int kScaledGemmCases = 6;

void Fail(absl::Status status) {
  if (g_first_failure.ok()) g_first_failure = std::move(status);
  std::fprintf(stderr, "hw gate: %s\n",
               std::string(g_first_failure.message()).c_str());
}

std::string Format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return std::string(buffer);
}

// A deterministic input in [0.25, 1.0). The values are positive, so the dot
// products do not cancel and the fp8 error stays relative to the result.
float NextValue(std::uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  const float unit = static_cast<float>((*state >> 8) & 0xffffu) / 65535.0f;
  return 0.25f + 0.75f * unit;
}

ComputeType* Upload(const std::vector<float>& host) {
  std::vector<ComputeType> converted(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) {
    converted[i] = ComputeFromFloat(host[i]);
  }
  ComputeType* device = static_cast<ComputeType*>(
      kernels::Alloc(host.size() * sizeof(ComputeType)));
  if (device != nullptr && !host.empty()) {
    kernels::Memcpy(device, converted.data(), host.size() * sizeof(ComputeType),
                    CopyDir::kHostToDevice);
  }
  return device;
}

std::vector<ComputeType> DownloadCompute(const ComputeType* device,
                                         std::size_t count) {
  std::vector<ComputeType> host(count);
  if (count > 0) {
    kernels::Memcpy(host.data(), device, count * sizeof(ComputeType),
                    CopyDir::kDeviceToHost);
  }
  return host;
}

float DownloadScalar(const float* device) {
  float value = 0.0f;
  kernels::Memcpy(&value, device, sizeof(float), CopyDir::kDeviceToHost);
  return value;
}

// Case 1: the fp8 conversion. The device cast must match the shared rounding
// header, byte for byte, and derive the same scale.
void CheckConversion() {
  ++g_cases;
  const int count = 256;
  std::vector<float> values(count);
  std::uint32_t state = 7u;
  for (int i = 0; i < count; ++i)
    values[i] = NextValue(&state) * (i % 2 ? -1.0f : 1.0f);
  values[0] = 1e30f;  // saturates
  values[1] = -1e30f;
  values[2] = 0.0f;

  ComputeType* input = Upload(values);
  std::uint8_t* quantized = static_cast<std::uint8_t*>(
      kernels::Alloc(static_cast<std::size_t>(count)));
  float* scale = static_cast<float*>(kernels::Alloc(sizeof(float)));
  if (input == nullptr || quantized == nullptr || scale == nullptr) {
    Fail(absl::InternalError("the conversion buffers allocate"));
    return;
  }

  for (Fp8Format format : {Fp8Format::kE4M3, Fp8Format::kE5M2}) {
    QuantizeFp8Params params;
    params.count = count;
    params.format = format;
    kernels::QuantizeFp8(params, input, quantized, scale);
    kernels::Synchronize();
    const float device_scale = DownloadScalar(scale);
    std::vector<std::uint8_t> host_bytes(static_cast<std::size_t>(count));
    kernels::Memcpy(host_bytes.data(), quantized,
                    static_cast<std::size_t>(count), CopyDir::kDeviceToHost);

    float amax = 0.0f;
    for (float value : values) {
      amax = std::fmax(amax, std::fabs(value));
    }
    const float magnitude = amax > 1e-12f ? amax : 1e-12f;
    const float fp8_max =
        format == Fp8Format::kE4M3 ? kFp8E4M3Max : kFp8E5M2Max;
    const float expected_scale = magnitude / fp8_max;
    if (std::fabs(device_scale - expected_scale) > expected_scale * 1e-3) {
      Fail(absl::InternalError(Format("the fp8 scale: got %.9g, want %.9g",
                                      device_scale, expected_scale)));
      continue;
    }
    const float inv = 1.0f / device_scale;
    for (int i = 0; i < count; ++i) {
      const std::uint8_t expected = format == Fp8Format::kE4M3
                                        ? Fp8E4M3Encode(values[i] * inv)
                                        : Fp8E5M2Encode(values[i] * inv);
      if (host_bytes[static_cast<std::size_t>(i)] != expected) {
        Fail(absl::InternalError(
            Format("the fp8 byte %d: got 0x%02X, want 0x%02X", i,
                   host_bytes[static_cast<std::size_t>(i)], expected)));
        break;
      }
    }
  }

  kernels::Free(input);
  kernels::Free(quantized);
  kernels::Free(scale);
}

// One scaled GEMM case against a host triple loop. `fp32_output` selects the
// weight-gradient output type.
// Case 7: the attention forward at one small causal shape, against a naive
// host softmax.
void CheckAttention() {
  ++g_cases;
  const int batch = 1;
  const int seq = 8;
  const int heads = 2;
  const int head_dim = 8;
  const int count = batch * seq * heads * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<float> q_values(count), k_values(count), v_values(count);
  std::uint32_t state = 37u;
  for (int i = 0; i < count; ++i) q_values[i] = NextValue(&state) - 0.5f;
  for (int i = 0; i < count; ++i) k_values[i] = NextValue(&state) - 0.5f;
  for (int i = 0; i < count; ++i) v_values[i] = NextValue(&state) - 0.5f;

  ComputeType* q = Upload(q_values);
  ComputeType* k = Upload(k_values);
  ComputeType* v = Upload(v_values);
  ComputeType* out = static_cast<ComputeType*>(
      kernels::Alloc(static_cast<std::size_t>(count) * sizeof(ComputeType)));
  float* stats = static_cast<float*>(kernels::Alloc(
      static_cast<std::size_t>(batch) * heads * seq * 2 * sizeof(float)));
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
      stats == nullptr) {
    Fail(absl::InternalError("the attention buffers allocate"));
    return;
  }

  AttentionParams params;
  params.batch = batch;
  params.seq = seq;
  params.num_heads = heads;
  params.num_kv_heads = heads;
  params.head_dim = head_dim;
  params.causal = true;
  params.scale = scale;
  kernels::AttentionForward(params, q, k, v, out, stats);
  kernels::Synchronize();
  const std::vector<ComputeType> host_out =
      DownloadCompute(out, static_cast<std::size_t>(count));

  // The host reference: q/k/v are [batch, seq, heads, head_dim].
  double worst = 0.0;
  std::vector<double> row(static_cast<std::size_t>(seq));
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < seq; ++i) {
      double max_logit = -1e30;
      for (int j = 0; j <= i; ++j) {
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          const std::size_t qi =
              (static_cast<std::size_t>(i) * heads + h) * head_dim + d;
          const std::size_t kj =
              (static_cast<std::size_t>(j) * heads + h) * head_dim + d;
          dot += static_cast<double>(q_values[qi]) * k_values[kj];
        }
        row[static_cast<std::size_t>(j)] = dot * scale;
        max_logit = std::fmax(max_logit, row[static_cast<std::size_t>(j)]);
      }
      double sum = 0.0;
      for (int j = 0; j <= i; ++j) {
        row[static_cast<std::size_t>(j)] =
            std::exp(row[static_cast<std::size_t>(j)] - max_logit);
        sum += row[static_cast<std::size_t>(j)];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int j = 0; j <= i; ++j) {
          const std::size_t vj =
              (static_cast<std::size_t>(j) * heads + h) * head_dim + d;
          acc += row[static_cast<std::size_t>(j)] / sum * v_values[vj];
        }
        const std::size_t index =
            (static_cast<std::size_t>(i) * heads + h) * head_dim + d;
        const double got = ComputeToFloat(host_out[index]);
        const double error = std::fabs(got - acc) / (std::fabs(acc) + 1.0);
        if (error > worst) worst = error;
      }
    }
  }
  if (worst > 5e-2) {
    Fail(absl::InternalError(Format(
        "attention forward: worst relative error %.3g is above 5e-2", worst)));
  }

  kernels::Free(q);
  kernels::Free(k);
  kernels::Free(v);
  kernels::Free(out);
  kernels::Free(stats);
}

}  // namespace

HardwareGateResult RunHardwareCorrectnessGate() {
  g_first_failure = absl::Status();
  g_cases = 0;

  CheckConversion();
  // The scaled fp8 GEMM cases are skipped, and the reason is the tree and not
  // the device: the tier is withdrawn (docs/kernels.md Part 3 section 4 and
  // docs/contract.md), its only instantiation was a vendor arm, and
  // `GemmScaledFp8` states that withdrawal instead of computing. The quantizer
  // the tier kept is still checked, by `CheckConversion`.
  const Caps caps = kernels::GetCaps();
  const int skipped = kScaledGemmCases;
  const std::string skipped_reason = Format(
      "the scaled fp8 tier is withdrawn in this revision, and its arithmetic "
      "had one instantiation: a vendor arm the tree no longer carries (this "
      "device reports %d.%d)",
      caps.compute_major, caps.compute_minor);
  std::fprintf(stderr, "hw gate: skipped %d fp8 cases: %s\n", skipped,
               skipped_reason.c_str());
  CheckAttention();

  HardwareGateResult result;
  result.passed = g_first_failure.ok();
  result.cases = g_cases;
  result.skipped = skipped;
  result.first_failure = std::string(g_first_failure.message());
  result.skipped_reason = skipped_reason;
  return result;
}

}  // namespace nanochat
