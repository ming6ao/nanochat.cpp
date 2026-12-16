// The side-by-side device agreement report.
//
// One binary builds for the CPU emulator (`cudasim`) and for the CUDA backend.
// It runs one deterministic case manifest through the seam, compares every case
// with a host reference, and writes one JSON report. The comparator compares a
// local emulator report with a Modal GPU report.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "backends/cuda/kernels/testing/sequence_ref.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"

#if defined(NANOCHAT_BACKEND_CUDASIM)
#include "tools/cuda_sim/emu/cuda_emu.h"
#endif

namespace {

using nanochat::AttentionParams;
using nanochat::BuildPrecision;
using nanochat::ComputeFromFloat;
using nanochat::ComputeToFloat;
using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::kBuildPrecision;

std::string PrecisionName() {
  switch (kBuildPrecision) {
    case BuildPrecision::kFp32:
      return "fp32";
    case BuildPrecision::kBf16:
      return "bf16";
    case BuildPrecision::kFp8:
      return "fp8";
  }
  return "?";
}

std::string BackendName() {
#if defined(NANOCHAT_BACKEND_CUDASIM)
  return "cudasim";
#elif defined(NANOCHAT_BACKEND_CUDA)
  return "cuda";
#else
  return "cpu";
#endif
}

std::string ProfileName() {
  const char* env = std::getenv("NANOCHAT_PROFILE");
  return (env != nullptr && *env != '\0') ? env : "h100";
}

std::uint64_t HashBytes(std::uint64_t hash, const void* data,
                        std::size_t bytes) {
  const auto* bytes_ptr = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= bytes_ptr[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

template <typename T>
std::uint64_t HashValue(std::uint64_t hash, const T& value) {
  return HashBytes(hash, &value, sizeof(value));
}

std::string Hex64(std::uint64_t value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%016llx",
                static_cast<unsigned long long>(value));
  return buffer;
}

std::string Escape(const std::string& text) {
  std::string out;
  for (char c : text) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

std::vector<float> Pattern(std::size_t count, float scale, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const int raw =
        static_cast<int>((i * 37u + static_cast<unsigned>(seed) * 101u) % 61u) -
        30;
    values[i] = ComputeToFloat(
        ComputeFromFloat(scale * static_cast<float>(raw) / 30.0f));
  }
  return values;
}

std::vector<ComputeType> Storage(const std::vector<float>& values) {
  std::vector<ComputeType> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[i] = ComputeFromFloat(values[i]);
  }
  return out;
}

std::vector<float> Floats(const std::vector<ComputeType>& values) {
  std::vector<float> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[i] = ComputeToFloat(values[i]);
  }
  return out;
}

template <typename T>
T* DeviceAlloc(std::size_t count) {
  void* raw = nanochat::kernels::Alloc(count * sizeof(T));
  if (raw == nullptr) std::abort();
  return static_cast<T*>(raw);
}

template <typename T>
void Upload(const std::vector<T>& host, T* device) {
  if (!host.empty()) {
    nanochat::kernels::Memcpy(device, host.data(), host.size() * sizeof(T),
                              nanochat::CopyDir::kHostToDevice);
  }
}

template <typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  if (count > 0) {
    nanochat::kernels::Memcpy(host.data(), device, count * sizeof(T),
                              nanochat::CopyDir::kDeviceToHost);
  }
  return host;
}

struct CaseResult {
  std::string id;
  std::string shape;
  std::string input_hash;
  double tolerance = 0.05;
  double max_abs_error = 0.0;
  double max_relative_error = 0.0;
  bool pass = false;
  std::vector<float> values;
};

void CompareWithReference(CaseResult* result, const std::vector<float>& got,
                          const std::vector<float>& want) {
  result->values = got;
  double max_abs = 0.0;
  double max_rel = 0.0;
  double max_scaled = 0.0;
  for (std::size_t i = 0; i < got.size() && i < want.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
    max_abs = std::fmax(max_abs, diff);
    max_rel = std::fmax(
        max_rel, diff / (1e-6 + std::fabs(static_cast<double>(want[i]))));
    max_scaled = std::fmax(
        max_scaled, diff / (result->tolerance *
                            (1.0 + std::fabs(static_cast<double>(want[i])))));
  }
  result->max_abs_error = max_abs;
  result->max_relative_error = max_rel;
  result->pass = got.size() == want.size() && max_scaled <= 1.0;
}

std::vector<float> ReferenceGemm(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 const std::vector<float>& c, int m, int n,
                                 int k, bool transpose_a, bool transpose_b,
                                 float alpha, float beta) {
  std::vector<float> out(static_cast<std::size_t>(m) * n);
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      double sum = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        const std::size_t a_index =
            transpose_a ? static_cast<std::size_t>(inner) * m + row
                        : static_cast<std::size_t>(row) * k + inner;
        const std::size_t b_index =
            transpose_b ? static_cast<std::size_t>(col) * k + inner
                        : static_cast<std::size_t>(inner) * n + col;
        sum +=
            static_cast<double>(a[a_index]) * static_cast<double>(b[b_index]);
      }
      const std::size_t slot = static_cast<std::size_t>(row) * n + col;
      out[slot] =
          static_cast<float>(alpha * sum + beta * static_cast<double>(c[slot]));
    }
  }
  return out;
}

void WriteCase(std::ostringstream& out, const CaseResult& result) {
  out << "{\n";
  out << "  \"id\": \"" << Escape(result.id) << "\",\n";
  out << "  \"shape\": \"" << Escape(result.shape) << "\",\n";
  out << "  \"input_hash\": \"" << result.input_hash << "\",\n";
  out << std::setprecision(9);
  out << "  \"tolerance\": " << result.tolerance << ",\n";
  out << "  \"max_abs_error\": " << result.max_abs_error << ",\n";
  out << "  \"max_relative_error\": " << result.max_relative_error << ",\n";
  out << "  \"pass\": " << (result.pass ? "true" : "false") << ",\n";
  out << "  \"values\": [";
  for (std::size_t i = 0; i < result.values.size(); ++i) {
    if (i != 0) out << ", ";
    out << result.values[i];
  }
  out << "]\n}";
}

void RunAttentionCases(std::vector<CaseResult>* cases) {
  AttentionParams p;
  p.batch = 1;
  p.seq = 4;
  p.num_heads = 1;
  p.num_kv_heads = 1;
  p.head_dim = 128;
  p.causal = true;
  p.window_left = 4;
  p.window_right = 0;
  p.kv_len = 0;
  p.scale = 0.0f;

  const std::vector<float> q0 = Pattern(4 * 128, 1.5f, 31);
  const std::vector<float> k0 = Pattern(4 * 128, 1.5f, 32);
  const std::vector<float> v0 = Pattern(4 * 128, 0.5f, 33);
  const std::vector<float> dout0 = Pattern(4 * 128, 0.5f, 34);
  const std::vector<ComputeType> qs = Storage(q0);
  const std::vector<ComputeType> ks = Storage(k0);
  const std::vector<ComputeType> vs = Storage(v0);
  const std::vector<ComputeType> ds = Storage(dout0);
  const std::size_t count = 4 * 128;
  ComputeType* q_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* k_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* v_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* d_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* out_dev = DeviceAlloc<ComputeType>(count);
  float* stats_dev = DeviceAlloc<float>(1 * 1 * 4 * 2);
  Upload(qs, q_dev);
  Upload(ks, k_dev);
  Upload(vs, v_dev);
  Upload(ds, d_dev);
  nanochat::kernels::AttentionForward(p, q_dev, k_dev, v_dev, out_dev,
                                      stats_dev);
  nanochat::kernels::Synchronize();
  const std::vector<ComputeType> out = Download(out_dev, count);
  const std::vector<float> stats = Download(stats_dev, 1 * 1 * 4 * 2);

  std::vector<float> ref_stats;
  const std::vector<float> ref_out =
      nanochat::dev::seqref::AttentionForward(p, q0, k0, v0, &ref_stats);
  CaseResult forward;
  forward.id = "attention_forward";
  forward.shape = "b1 s4 h1 kv1 d128 causal window4";
  forward.input_hash = Hex64(HashValue(
      HashValue(HashValue(0xcbf29ce484222325ull, p.batch), p.seq), p.head_dim));
  CompareWithReference(&forward, Floats(out), ref_out);
  cases->push_back(forward);

  ComputeType* dq_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* dk_dev = DeviceAlloc<ComputeType>(count);
  ComputeType* dv_dev = DeviceAlloc<ComputeType>(count);
  nanochat::kernels::AttentionBackward(p, q_dev, k_dev, v_dev, stats_dev, d_dev,
                                       out_dev, dq_dev, dk_dev, dv_dev);
  nanochat::kernels::Synchronize();
  const std::vector<ComputeType> dq = Download(dq_dev, count);
  const std::vector<ComputeType> dk = Download(dk_dev, count);
  const std::vector<ComputeType> dv = Download(dv_dev, count);
  std::vector<float> ref_dq, ref_dk, ref_dv;
  nanochat::dev::seqref::AttentionBackward(p, q0, k0, v0, ref_stats, dout0,
                                           ref_out, &ref_dq, &ref_dk, &ref_dv);
  std::vector<float> got_backward = Floats(dq);
  const std::vector<float> got_dk = Floats(dk);
  const std::vector<float> got_dv = Floats(dv);
  got_backward.insert(got_backward.end(), got_dk.begin(), got_dk.end());
  got_backward.insert(got_backward.end(), got_dv.begin(), got_dv.end());
  std::vector<float> ref_backward = ref_dq;
  ref_backward.insert(ref_backward.end(), ref_dk.begin(), ref_dk.end());
  ref_backward.insert(ref_backward.end(), ref_dv.begin(), ref_dv.end());
  CaseResult backward;
  backward.id = "attention_backward";
  backward.shape = "b1 s4 h1 kv1 d128 causal window4";
  backward.input_hash = Hex64(HashValue(
      HashValue(HashValue(0x9e3779b97f4a7c15ull, p.batch), p.seq), p.head_dim));
  CompareWithReference(&backward, got_backward, ref_backward);
  cases->push_back(backward);

  nanochat::kernels::Free(q_dev);
  nanochat::kernels::Free(k_dev);
  nanochat::kernels::Free(v_dev);
  nanochat::kernels::Free(d_dev);
  nanochat::kernels::Free(out_dev);
  nanochat::kernels::Free(stats_dev);
  nanochat::kernels::Free(dq_dev);
  nanochat::kernels::Free(dk_dev);
  nanochat::kernels::Free(dv_dev);
}

void RunGemmCases(std::vector<CaseResult>* cases) {
  const int m = 16;
  const int n = 16;
  const int k = 128;
  const std::vector<float> a_logical =
      Pattern(static_cast<std::size_t>(m) * k, 0.5f, 41);
  const std::vector<float> b_logical =
      Pattern(static_cast<std::size_t>(k) * n, 0.5f, 42);
  const std::vector<float> c_initial(static_cast<std::size_t>(m) * n, 0.0f);
  const std::vector<ComputeType> a = Storage(a_logical);
  const std::vector<ComputeType> b = Storage(b_logical);
  ComputeType* a_dev = DeviceAlloc<ComputeType>(a.size());
  ComputeType* b_dev = DeviceAlloc<ComputeType>(b.size());
  Upload(a, a_dev);
  Upload(b, b_dev);

  {
    GemmParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.lda = k;
    params.ldb = k;
    params.ldc = n;
    params.transpose_b = true;
    ComputeType* c_dev =
        DeviceAlloc<ComputeType>(static_cast<std::size_t>(m) * n);
    nanochat::kernels::Gemm(GemmMode::kForward, params, a_dev, b_dev, c_dev);
    nanochat::kernels::Synchronize();
    const std::vector<ComputeType> c =
        Download(c_dev, static_cast<std::size_t>(m) * n);
    nanochat::kernels::Free(c_dev);
    const std::vector<float> want = ReferenceGemm(
        a_logical, b_logical, c_initial, m, n, k, false, true, 1.0f, 0.0f);
    CaseResult result;
    result.id = "gemm_forward_nt";
    result.shape = "m16 n16 k128 nt bf16";
    result.input_hash =
        Hex64(HashValue(HashValue(HashValue(0x1111111111111111ull, m), n), k));
    CompareWithReference(&result, Floats(c), want);
    cases->push_back(result);
  }
  {
    // Weight gradient: A stored transposed [k, m], B [k, n], fp32 C.
    std::vector<ComputeType> a_t(static_cast<std::size_t>(m) * k);
    for (int row = 0; row < m; ++row) {
      for (int inner = 0; inner < k; ++inner) {
        a_t[static_cast<std::size_t>(inner) * m + row] =
            a[static_cast<std::size_t>(row) * k + inner];
      }
    }
    std::vector<float> a_t_logical(static_cast<std::size_t>(m) * k);
    for (int row = 0; row < m; ++row) {
      for (int inner = 0; inner < k; ++inner) {
        a_t_logical[static_cast<std::size_t>(inner) * m + row] =
            a_logical[static_cast<std::size_t>(row) * k + inner];
      }
    }
    ComputeType* a_t_dev = DeviceAlloc<ComputeType>(a_t.size());
    Upload(a_t, a_t_dev);
    GemmParams params;
    params.m = m;
    params.n = n;
    params.k = k;
    params.lda = m;
    params.ldb = n;
    params.ldc = n;
    params.transpose_a = true;
    params.transpose_b = false;
    float* c_dev = DeviceAlloc<float>(static_cast<std::size_t>(m) * n);
    nanochat::kernels::Memset(c_dev, 0,
                              static_cast<std::size_t>(m) * n * sizeof(float));
    nanochat::kernels::GemmWgrad(params, a_t_dev, b_dev, c_dev);
    nanochat::kernels::Synchronize();
    const std::vector<float> c =
        Download(c_dev, static_cast<std::size_t>(m) * n);
    nanochat::kernels::Free(c_dev);
    nanochat::kernels::Free(a_t_dev);
    const std::vector<float> want = ReferenceGemm(
        a_t_logical, b_logical, c_initial, m, n, k, true, false, 1.0f, 0.0f);
    CaseResult result;
    result.id = "gemm_wgrad_tn";
    result.shape = "m16 n16 k128 tn fp32";
    result.input_hash =
        Hex64(HashValue(HashValue(HashValue(0x2222222222222222ull, m), n), k));
    CompareWithReference(&result, c, want);
    cases->push_back(result);
  }
  nanochat::kernels::Free(a_dev);
  nanochat::kernels::Free(b_dev);
}

void WriteReport(const std::string& path) {
  std::vector<CaseResult> cases;
  RunAttentionCases(&cases);
  RunGemmCases(&cases);

  const nanochat::Caps caps = nanochat::kernels::GetCaps();
  std::ostringstream out;
  out << "{\n";
  out << "  \"suite\": \"device-agreement-v1\",\n";
  out << "  \"manifest_hash\": \"";
  std::uint64_t manifest = 0xcbf29ce484222325ull;
  for (const CaseResult& result : cases) {
    for (char c : result.input_hash) manifest = HashValue(manifest, c);
  }
  out << Hex64(manifest) << "\",\n";
  out << "  \"leg\": {\n";
  out << "    \"backend\": \"" << Escape(BackendName()) << "\",\n";
  out << "    \"profile\": \"" << Escape(ProfileName()) << "\",\n";
  out << "    \"device_name\": \""
      << Escape(caps.device_name != nullptr ? caps.device_name : "") << "\",\n";
  out << "    \"arch\": \"sm_" << caps.compute_major << caps.compute_minor
      << "\",\n";
  out << "    \"precision\": \"" << PrecisionName() << "\",\n";
  out << "    \"compute_major\": " << caps.compute_major << ",\n";
  out << "    \"compute_minor\": " << caps.compute_minor << ",\n";
  out << "    \"is_device\": " << (caps.is_device ? "true" : "false") << "\n";
  out << "  },\n";
#if defined(NANOCHAT_BACKEND_CUDASIM)
  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  out << "  \"emulation\": {\n";
  out << "    \"launches\": " << stats.launches << ",\n";
  out << "    \"threads\": " << stats.threads << ",\n";
  out << "    \"max_block_threads\": " << stats.max_block_threads << ",\n";
  out << "    \"max_dynamic_shared_bytes\": " << stats.max_dynamic_shared_bytes
      << ",\n";
  out << "    \"window_reads\": " << nanochat::emu::WindowReads() << ",\n";
  out << "    \"poisoned_shared_bytes\": "
      << nanochat::emu::PoisonedSharedBytes() << "\n";
  out << "  },\n";
#endif
  out << "  \"cases\": [\n";
  for (std::size_t i = 0; i < cases.size(); ++i) {
    if (i != 0) out << ",\n";
    std::ostringstream item;
    WriteCase(item, cases[i]);
    out << item.str();
  }
  out << "\n  ]\n}\n";

  if (path.empty()) {
    std::fputs(out.str().c_str(), stdout);
    return;
  }
  std::ofstream file(path);
  file << out.str();
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("test");
  std::string report_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--report") == 0 && i + 1 < argc) {
      report_path = argv[++i];
    }
  }
  WriteReport(report_path);
  return 0;
}
