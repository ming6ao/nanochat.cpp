// tests/replay_driver.cc -- the record list, replayed on the device sources.
//
// The driver walks the records in order and calls the `Emu` name of each entry,
// with the two verdicts of `docs/testing.md`: propagated (call n's result feeds
// call n+1, so the first divergence is where the drift started) and isolated
// (every input is restored, so one run names every wrong call). An entry with
// no device leg is skipped, and its recorded output seeds the buffer.

#include "tests/replay.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "tools/cuda_sim/emu/emu_kernels.h"

namespace nanochat {
namespace test {
namespace replay {
namespace {

template <typename T>
constexpr double kEpsilon = std::numeric_limits<T>::epsilon();

using ::nanochat::kernels::EmuAdamWUpdate;
using ::nanochat::kernels::EmuAttentionBackward;
using ::nanochat::kernels::EmuAttentionForward;
using ::nanochat::kernels::EmuClassifierBackward;
using ::nanochat::kernels::EmuClassifierForward;
using ::nanochat::kernels::EmuEmbeddingBackward;
using ::nanochat::kernels::EmuEmbeddingForward;
using ::nanochat::kernels::EmuGradNorm;
using ::nanochat::kernels::EmuMuonUpdate;
using ::nanochat::kernels::EmuPointwiseBackward;
using ::nanochat::kernels::EmuPointwiseForward;
using ::nanochat::kernels::EmuQkPrepBackward;
using ::nanochat::kernels::EmuQkPrepForward;
using ::nanochat::kernels::EmuQuantizeFp8;
using ::nanochat::kernels::EmuQuantizeFp8Both;
using ::nanochat::kernels::EmuRmsNormBackward;
using ::nanochat::kernels::EmuRmsNormForward;
using ::nanochat::kernels::EmuRowReduce;
using ::nanochat::kernels::EmuSampleTokens;
using ::nanochat::kernels::EmuScalarDot;
using ::nanochat::kernels::EmuSmearBackward;
using ::nanochat::kernels::EmuSmearDecodeForward;
using ::nanochat::kernels::EmuSmearForward;
using ::nanochat::kernels::EmuSmearNormBackward;
using ::nanochat::kernels::EmuSpanReduce;
using ::nanochat::kernels::EmuSumFp32;
using ::nanochat::kernels::EmuValueGateBackward;
using ::nanochat::kernels::EmuValueGateForward;

// ---------------------------------------------------------------------------
// The buffers the replay owns
// ---------------------------------------------------------------------------

//: One allocation of the recording, shadowed for the replay. A block is keyed
//: by the recorder's number, a bare pointer by its address.
struct Shadow {
  std::vector<char> bytes;
  bool written = false;
};

class Buffers {
 public:
  void Reset() { shadows_.clear(); }

  //: The shadow for one recorded pointer, created on first use; null in, null
  //: out, so an entry keeps the shape of the call.
  char* Resolve(const Arg& arg) {
    if (arg.address == 0) return nullptr;
    const std::uint64_t key = arg.block != 0 ? arg.block : arg.address;
    Shadow& shadow = shadows_[key];
    const std::int64_t size = arg.block != 0 ? arg.region : arg.bytes;
    if (static_cast<std::int64_t>(shadow.bytes.size()) < size) {
      shadow.bytes.resize(static_cast<std::size_t>(size), 0);
    }
    return shadow.bytes.data() + arg.offset;
  }

  bool Written(const Arg& arg) const {
    if (arg.address == 0) return true;
    const std::uint64_t key = arg.block != 0 ? arg.block : arg.address;
    const auto it = shadows_.find(key);
    return it != shadows_.end() && it->second.written;
  }

  void MarkWritten(const Arg& arg) {
    if (arg.address == 0) return;
    shadows_[arg.block != 0 ? arg.block : arg.address].written = true;
  }

  void Release(const Arg& arg) {
    if (arg.address == 0) return;
    shadows_.erase(arg.block != 0 ? arg.block : arg.address);
  }

 private:
  std::unordered_map<std::uint64_t, Shadow> shadows_;
};

Buffers g_buffers;

//: Per-entry time, for the budget investigation the runner prints on request.
std::uint64_t g_entry_ns[static_cast<std::size_t>(Entry::kCount)] = {};

char* Resolve(const Record& record, std::size_t index) {
  return g_buffers.Resolve(record.args[index]);
}

template <typename T>
T* As(const Record& record, std::size_t index) {
  return reinterpret_cast<T*>(Resolve(record, index));
}

//: The parameter block of one record, with every pointer field pointed at the
//: replay's buffer. Per call, because the two verdicts restore different
//: shadows behind one field.
std::vector<char> PatchedParams(const Record& record) {
  std::vector<char> storage = record.params;
  for (const ParamPointer& field : record.param_pointers) {
    char* target = Resolve(record, field.arg);
    std::memcpy(storage.data() + field.offset, &target, sizeof(target));
  }
  return storage;
}

template <typename T>
const T* Params(const std::vector<char>& storage) {
  return reinterpret_cast<const T*>(storage.data());
}

// ---------------------------------------------------------------------------
// The bounds
// ---------------------------------------------------------------------------

//: The tier's pair, which `tests/emu_compare.h` states. The kit is a gtest
//: library and this is a payload, so the pair is restated here.
double TierAtol() { return kComputeIsBf16 ? 0.02 : 1e-5; }

double TierRtol() { return kComputeIsBf16 ? 0.03 : 1e-4; }

//: The per-code bound of `docs/contract.md`: absolute, over a stated operand
//: envelope.
double PointwiseBound(PointwiseOp op) {
  switch (op) {
    case PointwiseOp::kScale:
      return 8e-6;
    case PointwiseOp::kScaleAdd:
      return 2e-5;
    case PointwiseOp::kGateMul:
      return 4e-6;
    case PointwiseOp::kReluSquare:
      return 6e-5;
    case PointwiseOp::kSoftcap:
      return 8e-6;
    case PointwiseOp::kExp:
      return 3e-7;
    case PointwiseOp::kRsqrt:
      return 1e-6;
    case PointwiseOp::kLog:
      return 2e-5;
    case PointwiseOp::kRowScale:
      return 8e-6;
    case PointwiseOp::kAffine:
      return 8e-6;
    case PointwiseOp::kSigmoid:
      return 4e-6;
    case PointwiseOp::kRotatePair:
      return 1e-5;
  }
  return 1e-5;
}

const char* OpName(PointwiseOp op) {
  switch (op) {
    case PointwiseOp::kScale:
      return "kScale";
    case PointwiseOp::kScaleAdd:
      return "kScaleAdd";
    case PointwiseOp::kGateMul:
      return "kGateMul";
    case PointwiseOp::kReluSquare:
      return "kReluSquare";
    case PointwiseOp::kSoftcap:
      return "kSoftcap";
    case PointwiseOp::kExp:
      return "kExp";
    case PointwiseOp::kRsqrt:
      return "kRsqrt";
    case PointwiseOp::kLog:
      return "kLog";
    case PointwiseOp::kRowScale:
      return "kRowScale";
    case PointwiseOp::kAffine:
      return "kAffine";
    case PointwiseOp::kSigmoid:
      return "kSigmoid";
    case PointwiseOp::kRotatePair:
      return "kRotatePair";
  }
  return "?";
}

bool IsFloat(Elem elem) {
  return elem == Elem::kCompute || elem == Elem::kFloat;
}

std::int64_t ElementBytes(Elem elem) {
  switch (elem) {
    case Elem::kCompute:
      return static_cast<std::int64_t>(sizeof(ComputeType));
    case Elem::kFloat:
    case Elem::kInt:
      return 4;
    case Elem::kByte:
      return 1;
    case Elem::kPointer:
      return static_cast<std::int64_t>(sizeof(void*));
  }
  return 1;
}

//: The element at `index`, read from a buffer of `elem` elements.
float Element(const char* base, std::int64_t index, Elem elem) {
  const std::int64_t stride = ElementBytes(elem);
  const char* at = base + index * stride;
  switch (elem) {
    case Elem::kCompute:
      return ComputeToFloat(*reinterpret_cast<const ComputeType*>(at));
    case Elem::kFloat:
      return *reinterpret_cast<const float*>(at);
    case Elem::kInt:
      return static_cast<float>(*reinterpret_cast<const int*>(at));
    case Elem::kByte:
      return static_cast<float>(*reinterpret_cast<const std::uint8_t*>(at));
    case Elem::kPointer:
      return 0.0f;
  }
  return 0.0f;
}

struct Worst {
  bool ok = true;
  std::int64_t index = -1;
  double got = 0.0;
  double want = 0.0;
  double limit = 0.0;
  double relative = 0.0;
};

Worst CompareBuffer(const char* got, const char* want, const Arg& arg,
                    const Bound& bound) {
  Worst worst;
  if (arg.bytes <= 0) return worst;
  if (!IsFloat(arg.elem) || bound.exact) {
    if (std::memcmp(got, want, static_cast<std::size_t>(arg.bytes)) == 0) {
      return worst;
    }
    worst.ok = false;
    const std::int64_t stride = ElementBytes(arg.elem);
    const std::int64_t count = arg.bytes / stride;
    for (std::int64_t i = 0; i < count; ++i) {
      if (std::memcmp(got + i * stride, want + i * stride,
                      static_cast<std::size_t>(stride)) != 0) {
        worst.index = i;
        break;
      }
    }
    return worst;
  }
  const std::int64_t stride = ElementBytes(arg.elem);
  const std::int64_t count = arg.bytes / stride;
  for (std::int64_t i = 0; i < count; ++i) {
    const float a = Element(got, i, arg.elem);
    const float b = Element(want, i, arg.elem);
    // An exact match covers the infinities a masked row leaves behind.
    if (a == b) continue;
    const double limit =
        bound.atol +
        bound.rtol * std::max<double>({std::fabs(a), std::fabs(b)});
    const double error = std::fabs(static_cast<double>(a) - b);
    if (error > limit) {
      worst.ok = false;
      worst.index = i;
      worst.got = a;
      worst.want = b;
      worst.limit = limit;
      worst.relative =
          error / std::max<double>({std::fabs(a), std::fabs(b), 1e-30});
      return worst;
    }
  }
  return worst;
}

// ---------------------------------------------------------------------------
// The call
// ---------------------------------------------------------------------------

//: The one call of a record, on the device sources. The argument order is the
//: signature's; a parameter-block pointer is patched by `PatchedParams` and is
//: not an explicit argument.
void Dispatch(const Record& record) {
  const std::vector<char> storage = PatchedParams(record);
  switch (record.entry) {
    case Entry::kRmsNormForward:
      EmuRmsNormForward(*Params<RmsNormParams>(storage),
                        As<const ComputeType>(record, 0),
                        As<ComputeType>(record, 1), As<float>(record, 2));
      return;
    case Entry::kRmsNormBackward:
      EmuRmsNormBackward(
          *Params<RmsNormParams>(storage), As<const ComputeType>(record, 0),
          As<const ComputeType>(record, 1), As<const float>(record, 2),
          As<ComputeType>(record, 3));
      return;
    case Entry::kQkPrepForward:
      EmuQkPrepForward(*Params<QkPrepParams>(storage),
                       As<const float>(record, 0), As<const float>(record, 1),
                       As<ComputeType>(record, 2), As<ComputeType>(record, 3));
      return;
    case Entry::kQkPrepBackward:
      EmuQkPrepBackward(*Params<QkPrepParams>(storage),
                        As<const float>(record, 0), As<const float>(record, 1),
                        As<const ComputeType>(record, 2),
                        As<const ComputeType>(record, 3),
                        As<ComputeType>(record, 4), As<ComputeType>(record, 5));
      return;
    case Entry::kAttentionForward:
      EmuAttentionForward(
          *Params<AttentionParams>(storage), As<const ComputeType>(record, 0),
          As<const ComputeType>(record, 1), As<const ComputeType>(record, 2),
          As<ComputeType>(record, 3), As<float>(record, 4));
      return;
    case Entry::kAttentionBackward:
      EmuAttentionBackward(
          *Params<AttentionParams>(storage), As<const ComputeType>(record, 0),
          As<const ComputeType>(record, 1), As<const ComputeType>(record, 2),
          As<const float>(record, 3), As<const ComputeType>(record, 4),
          As<const ComputeType>(record, 5), As<ComputeType>(record, 6),
          As<ComputeType>(record, 7), As<ComputeType>(record, 8));
      return;
    case Entry::kPointwiseForward:
      EmuPointwiseForward(
          *Params<PointwiseParams>(storage), As<const ComputeType>(record, 0),
          As<const ComputeType>(record, 1), As<ComputeType>(record, 2));
      return;
    case Entry::kPointwiseBackward:
      EmuPointwiseBackward(
          *Params<PointwiseParams>(storage), As<const ComputeType>(record, 0),
          As<const ComputeType>(record, 1), As<const ComputeType>(record, 2),
          As<ComputeType>(record, 3), As<ComputeType>(record, 4));
      return;
    case Entry::kClassifierForward: {
      const auto* call = Params<scalars::ClassifierForward>(storage);
      EmuClassifierForward(call->params, As<const ComputeType>(record, 0),
                           As<const int>(record, 1), As<float>(record, 2),
                           As<float>(record, 3));
      return;
    }
    case Entry::kClassifierBackward: {
      const auto* call = Params<scalars::ClassifierBackward>(storage);
      EmuClassifierBackward(call->params, As<const ComputeType>(record, 0),
                            As<const int>(record, 1),
                            As<ComputeType>(record, 2),
                            As<const float>(record, 3), call->dlogit_scale);
      return;
    }
    case Entry::kEmbeddingForward: {
      const auto* params = Params<scalars::Embedding>(storage);
      EmuEmbeddingForward(params->tokens, params->dim, As<const int>(record, 0),
                          As<const ComputeType>(record, 1),
                          As<ComputeType>(record, 2));
      return;
    }
    case Entry::kEmbeddingBackward: {
      const auto* params = Params<scalars::Embedding>(storage);
      EmuEmbeddingBackward(
          params->tokens, params->dim, As<const int>(record, 0),
          As<const ComputeType>(record, 1), As<float>(record, 2));
      return;
    }
    case Entry::kAdamWUpdate: {
      const auto* call = Params<scalars::AdamW>(storage);
      EmuAdamWUpdate(call->n, call->params, As<float>(record, 0),
                     As<ComputeType>(record, 1), As<const float>(record, 2),
                     As<float>(record, 3), As<float>(record, 4));
      return;
    }
    case Entry::kMuonUpdate: {
      const auto* params = Params<MuonParams>(storage);
      EmuMuonUpdate(*params, As<const float>(record, 0), As<float>(record, 1),
                    As<ComputeType>(record, 2), As<float>(record, 3),
                    As<float>(record, 4));
      return;
    }
    case Entry::kRowReduce:
      EmuRowReduce(*Params<RowReduceParams>(storage),
                   As<const ComputeType>(record, 0), As<float>(record, 1));
      return;
    case Entry::kSpanReduce: {
      const auto* params = Params<SpanReduceParams>(storage);
      const int n = params->num_spans;
      std::vector<const ComputeType*> spans(static_cast<std::size_t>(n));
      std::vector<const ComputeType*> other(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        spans[static_cast<std::size_t>(i)] =
            As<const ComputeType>(record, static_cast<std::size_t>(i));
      }
      // The counts argument is recorded last, so the count of arguments names
      // the shape of the call: `n` spans alone, or `n` spans and `n` others.
      const bool has_other =
          record.args.size() == static_cast<std::size_t>(2 * n + 2);
      if (has_other) {
        for (int i = 0; i < n; ++i) {
          other[static_cast<std::size_t>(i)] =
              As<const ComputeType>(record, static_cast<std::size_t>(n + i));
        }
      }
      const std::size_t out = static_cast<std::size_t>(has_other ? 2 * n : n);
      EmuSpanReduce(*params, spans.data(), has_other ? other.data() : nullptr,
                    As<float>(record, out));
      return;
    }
    case Entry::kGradNorm: {
      const auto* params = Params<scalars::GradNorm>(storage);
      const int n = params->num_spans;
      std::vector<const float*> grads(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) {
        grads[static_cast<std::size_t>(i)] =
            As<const float>(record, static_cast<std::size_t>(i));
      }
      EmuGradNorm(
          grads.data(), As<const int>(record, static_cast<std::size_t>(n)), n,
          params->clip, As<float>(record, static_cast<std::size_t>(n) + 1),
          As<float>(record, static_cast<std::size_t>(n) + 2));
      return;
    }
    case Entry::kScalarDot: {
      const auto* params = Params<scalars::ScalarDot>(storage);
      EmuScalarDot(As<const ComputeType>(record, 0),
                   As<const ComputeType>(record, 1), params->n,
                   As<float>(record, 2), params->scale, params->accumulate);
      return;
    }
    case Entry::kSumFp32: {
      const auto* params = Params<scalars::SumFp32>(storage);
      EmuSumFp32(As<const float>(record, 0), params->n, As<float>(record, 1),
                 params->scale, params->accumulate);
      return;
    }
    case Entry::kValueGateForward: {
      const auto* params = Params<scalars::ValueGate>(storage);
      EmuValueGateForward(params->rows, params->hidden, params->num_kv_heads,
                          params->head_dim, As<const ComputeType>(record, 0),
                          As<const ComputeType>(record, 1),
                          As<const ComputeType>(record, 2),
                          As<ComputeType>(record, 3), As<float>(record, 4));
      return;
    }
    case Entry::kValueGateBackward: {
      const auto* params = Params<scalars::ValueGate>(storage);
      EmuValueGateBackward(
          params->rows, params->hidden, params->num_kv_heads, params->head_dim,
          As<const ComputeType>(record, 0), As<const ComputeType>(record, 1),
          As<const ComputeType>(record, 2), As<const float>(record, 3),
          As<const ComputeType>(record, 4), As<float>(record, 5),
          As<ComputeType>(record, 6), As<ComputeType>(record, 7));
      return;
    }
    case Entry::kSmearForward:
      EmuSmearForward(*Params<kernels::SmearParams>(storage),
                      As<const ComputeType>(record, 0),
                      As<const ComputeType>(record, 1),
                      As<ComputeType>(record, 2), As<float>(record, 3));
      return;
    case Entry::kSmearDecodeForward:
      EmuSmearDecodeForward(
          *Params<kernels::SmearDecodeParams>(storage),
          As<const ComputeType>(record, 0), As<const ComputeType>(record, 1),
          As<const ComputeType>(record, 2), As<ComputeType>(record, 3),
          As<ComputeType>(record, 4), As<float>(record, 5));
      return;
    case Entry::kSmearBackward:
      EmuSmearBackward(*Params<kernels::SmearParams>(storage),
                       As<const ComputeType>(record, 0),
                       As<const ComputeType>(record, 1),
                       As<const float>(record, 2),
                       As<const ComputeType>(record, 3), As<float>(record, 4),
                       As<float>(record, 5), As<ComputeType>(record, 6));
      return;
    case Entry::kSmearNormBackward:
      EmuSmearNormBackward(
          *Params<kernels::SmearNormBackwardParams>(storage),
          As<const ComputeType>(record, 0), As<const ComputeType>(record, 1),
          As<const ComputeType>(record, 2), As<const float>(record, 3),
          As<const float>(record, 4), As<const ComputeType>(record, 5),
          As<float>(record, 6), As<float>(record, 7),
          As<ComputeType>(record, 8));
      return;
    case Entry::kSampleTokens:
      EmuSampleTokens(*Params<SampleTokensParams>(storage),
                      As<const ComputeType>(record, 0),
                      As<const float>(record, 1), As<int>(record, 2));
      return;
    case Entry::kQuantizeFp8:
      EmuQuantizeFp8(*Params<QuantizeFp8Params>(storage),
                     As<const ComputeType>(record, 0),
                     As<std::uint8_t>(record, 1), As<float>(record, 2));
      return;
    case Entry::kQuantizeFp8Both:
      EmuQuantizeFp8Both(*Params<QuantizeFp8Params>(storage),
                         As<const ComputeType>(record, 0),
                         As<std::uint8_t>(record, 1),
                         As<std::uint8_t>(record, 2), As<float>(record, 3));
      return;
    default:
      return;
  }
}

// ---------------------------------------------------------------------------
// The memory the driver serves
// ---------------------------------------------------------------------------

//: True for an entry the recorder serves itself. `kGetCaps` and the three
//: matrix multiplies are not here: they are the entries the ledger calls
//: `delegated`, and the replay does not judge them.
bool IsMemoryEntry(Entry entry) {
  switch (entry) {
    case Entry::kAlloc:
    case Entry::kFree:
    case Entry::kMemcpy:
    case Entry::kCopyRows:
    case Entry::kMemset:
    case Entry::kSynchronize:
      return true;
    default:
      return false;
  }
}

void ServeMemory(const Record& record) {
  switch (record.entry) {
    case Entry::kAlloc:
      // Creating the shadow is the allocation.
      Resolve(record, 0);
      return;
    case Entry::kFree:
      g_buffers.Release(record.args[0]);
      return;
    case Entry::kMemcpy: {
      const auto* params = Params<scalars::Memcpy>(record.params);
      char* dst = Resolve(record, 0);
      const char* src = Resolve(record, 1);
      if (dst != nullptr && src != nullptr) {
        std::memmove(dst, src, static_cast<std::size_t>(params->bytes));
      }
      return;
    }
    case Entry::kCopyRows: {
      const auto* params = Params<scalars::CopyRows>(record.params);
      char* dst = Resolve(record, 0);
      const char* src = Resolve(record, 1);
      if (dst != nullptr && src != nullptr && params->rows > 0) {
        for (int r = 0; r < params->rows; ++r) {
          std::memmove(
              dst + static_cast<std::int64_t>(r) * params->dst_stride_bytes,
              src + static_cast<std::int64_t>(r) * params->src_stride_bytes,
              static_cast<std::size_t>(params->row_bytes));
        }
      }
      return;
    }
    case Entry::kMemset: {
      const auto* params = Params<scalars::Memset>(record.params);
      char* dst = Resolve(record, 0);
      if (dst != nullptr) {
        std::memset(dst, params->value,
                    static_cast<std::size_t>(params->bytes));
      }
      return;
    }
    default:
      return;
  }
}

// ---------------------------------------------------------------------------
// The comparison of one record
// ---------------------------------------------------------------------------

std::string Describe(const Record& record) {
  const std::string name = EntryName(record.entry);
  if (record.entry == Entry::kPointwiseForward ||
      record.entry == Entry::kPointwiseBackward) {
    const auto* params = Params<PointwiseParams>(record.params);
    return name + "(" + OpName(params->op) + ", count " +
           std::to_string(params->count) + ")";
  }
  return name;
}

//: One record's divergence, or an empty string when every output matches.
std::string Judge(const Record& record) {
  const Bound bound = BoundFor(record);
  for (std::size_t i = 0; i < record.args.size(); ++i) {
    const Arg& arg = record.args[i];
    if (arg.role == 0 || arg.bytes <= 0 || arg.address == 0) continue;
    if (record.after[i].empty()) continue;
    const char* got = Resolve(record, i);
    if (got == nullptr) continue;
    const Worst worst = CompareBuffer(got, record.after[i].data(), arg, bound);
    if (worst.ok) continue;
    char line[256];
    std::snprintf(line, sizeof(line),
                  "%s, element %lld: got %.9g, want %.9g, "
                  "rel %.2g, bound %.2g",
                  Describe(record).c_str(), static_cast<long long>(worst.index),
                  worst.got, worst.want, worst.relative, worst.limit);
    return std::string(line);
  }
  return std::string();
}

}  // namespace

// ---------------------------------------------------------------------------
// The bounds, per entry
// ---------------------------------------------------------------------------

Bound BoundFor(const Record& record) {
  Bound bound;
  switch (record.entry) {
    case Entry::kPointwiseForward:
    case Entry::kPointwiseBackward: {
      const auto* params = Params<PointwiseParams>(record.params);
      // The declared bound is absolute over a stated envelope, and outside the
      // envelope the caller owns the bound: "2 ulp of its output magnitude"
      // (`docs/contract.md`, the accuracy bounds). The two terms together state
      // both clauses, and a step at this shape carries activations above the
      // envelope's magnitudes.
      bound.atol = PointwiseBound(params->op);
      bound.rtol = 2.0 * kEpsilon<float>;
      return bound;
    }
    case Entry::kMemcpy:
    case Entry::kCopyRows:
    case Entry::kMemset:
    case Entry::kSampleTokens:
      bound.exact = true;
      return bound;
    default:
      bound.atol = TierAtol();
      bound.rtol = TierRtol();
      return bound;
  }
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

Report Run(const std::vector<Record>& records, Verdict verdict) {
  Report report;
  report.calls = static_cast<int>(records.size());
  g_buffers.Reset();

  for (const Record& record : records) {
    // The isolated verdict restores every recorded input; the propagated one
    // keeps the emulated answer of the call that wrote the buffer.
    for (std::size_t i = 0; i < record.args.size(); ++i) {
      const Arg& arg = record.args[i];
      if (arg.address == 0) continue;
      const bool input = arg.role == 0 || arg.role == 2;
      const bool restore =
          input && (verdict == Verdict::kIsolated || !g_buffers.Written(arg));
      char* target = g_buffers.Resolve(arg);
      if (restore && !record.before[i].empty()) {
        std::memcpy(target, record.before[i].data(), record.before[i].size());
      }
    }

    if (IsMemoryEntry(record.entry)) {
      ServeMemory(record);
      continue;
    }
    if (!HasDeviceLeg(record.entry)) {
      // `GetCaps` and the three matrix multiplies: seed the outputs with the
      // reference's answer and report the call as skipped.
      for (std::size_t i = 0; i < record.args.size(); ++i) {
        const Arg& arg = record.args[i];
        if (arg.role == 0 || arg.address == 0 || record.after[i].empty()) {
          continue;
        }
        char* target = g_buffers.Resolve(arg);
        std::memcpy(target, record.after[i].data(), record.after[i].size());
        g_buffers.MarkWritten(arg);
      }
      if (record.entry != Entry::kGetCaps) ++report.skipped;
      continue;
    }

    const auto dispatch_start = std::chrono::steady_clock::now();
    Dispatch(record);
    if (std::getenv("NANOCHAT_REPLAY_TIME") != nullptr) {
      const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - dispatch_start)
                          .count();
      g_entry_ns[static_cast<std::size_t>(record.entry)] += ns;
    }
    for (const Arg& arg : record.args) {
      if (arg.role != 0) g_buffers.MarkWritten(arg);
    }

    const std::string diverged = Judge(record);
    if (!diverged.empty()) {
      ++report.divergent;
      Divergence divergence;
      divergence.step = record.step;
      divergence.ordinal = record.ordinal;
      divergence.total = report.calls;
      divergence.entry = record.entry;
      divergence.detail = diverged;
      report.divergences.push_back(divergence);
    }
  }
  return report;
}

std::string Format(const Report& report, Verdict verdict,
                   std::uint64_t features) {
  std::string out;
  for (const Divergence& divergence : report.divergences) {
    char line[512];
    std::snprintf(line, sizeof(line), "step %d, call %d of %d, %s\n",
                  divergence.step, divergence.ordinal + 1, divergence.total,
                  divergence.detail.c_str());
    out += line;
  }
  char summary[512];
  std::snprintf(summary, sizeof(summary),
                "replay %s: %d calls, %d skipped, %d divergent, "
                "features 0x%llx\n",
                verdict == Verdict::kPropagated ? "propagated" : "isolated",
                report.calls, report.skipped, report.divergent,
                static_cast<unsigned long long>(features));
  out += summary;
  if (std::getenv("NANOCHAT_REPLAY_TIME") != nullptr) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(Entry::kCount); ++i) {
      if (g_entry_ns[i] == 0) continue;
      char row[128];
      std::snprintf(row, sizeof(row), "  time %-22s %.3f s\n",
                    EntryName(static_cast<Entry>(i)),
                    static_cast<double>(g_entry_ns[i]) / 1e9);
      out += row;
    }
  }
  return out;
}

}  // namespace replay
}  // namespace test
}  // namespace nanochat
