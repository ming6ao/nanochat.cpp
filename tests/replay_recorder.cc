// tests/replay_recorder.cc -- the seam, recorded.
//
// Every definition records its call and forwards it to the `CpuRef` name of the
// same entry, so this file is the seam of the replay binary and a missed entry
// is a link error. The size rule of one entry sits beside that entry, because a
// wrong size is a false verdict.

#include "tests/replay.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "backends/cpu/reference.h"
#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace test {
namespace replay {
namespace {

//: `kVeGateChannels` of `src/graph/ops.h`: the channels the value gate reads.
constexpr int kGateChannels = 12;

int KvRows(const AttentionParams& params) {
  return params.kv_len > 0 ? params.kv_len : params.seq;
}

//: The row broadcast holds one scalar per row in `a` (`count / row_width`) and
//: `count` entries in `b`; every other code holds `count` in `a`. The seam
//: header's prose states the operands the other way round; the arithmetic in
//: `backends/cpu/kernels.cc` and `docs/contract.md` is this one.
std::int64_t PointwiseA(const PointwiseParams& params) {
  if (params.op == PointwiseOp::kRowScale && params.row_width > 0) {
    return params.count / params.row_width;
  }
  return params.count;
}

//: `b` and `db` hold `count` entries on every code that reads them.
std::int64_t PointwiseB(const PointwiseParams& params) { return params.count; }

//: The offset of a `ScalarArg`'s device pointer, which is the field a record
//: patches; patching the value's offset would overwrite the value.
constexpr std::size_t DevOffset() { return offsetof(ScalarArg, dev); }

std::int64_t TableEntries(const PointwiseParams& params) {
  const std::int64_t width =
      params.row_width > 0 ? params.row_width : params.count;
  return static_cast<std::int64_t>(params.seq) * (width / 2);
}

}  // namespace

const char* EntryName(Entry entry) {
  switch (entry) {
    case Entry::kAlloc:
      return "Alloc";
    case Entry::kFree:
      return "Free";
    case Entry::kMemcpy:
      return "Memcpy";
    case Entry::kCopyRows:
      return "CopyRows";
    case Entry::kMemset:
      return "Memset";
    case Entry::kSynchronize:
      return "Synchronize";
    case Entry::kGetCaps:
      return "GetCaps";
    case Entry::kGemm:
      return "Gemm";
    case Entry::kGemmWgrad:
      return "GemmWgrad";
    case Entry::kQuantizeFp8:
      return "QuantizeFp8";
    case Entry::kQuantizeFp8Both:
      return "QuantizeFp8Both";
    case Entry::kGemmScaledFp8:
      return "GemmScaledFp8";
    case Entry::kRmsNormForward:
      return "RmsNormForward";
    case Entry::kRmsNormBackward:
      return "RmsNormBackward";
    case Entry::kQkPrepForward:
      return "QkPrepForward";
    case Entry::kQkPrepBackward:
      return "QkPrepBackward";
    case Entry::kAttentionForward:
      return "AttentionForward";
    case Entry::kAttentionBackward:
      return "AttentionBackward";
    case Entry::kPointwiseForward:
      return "PointwiseForward";
    case Entry::kPointwiseBackward:
      return "PointwiseBackward";
    case Entry::kClassifierForward:
      return "ClassifierForward";
    case Entry::kClassifierBackward:
      return "ClassifierBackward";
    case Entry::kSampleTokens:
      return "SampleTokens";
    case Entry::kEmbeddingForward:
      return "EmbeddingForward";
    case Entry::kEmbeddingBackward:
      return "EmbeddingBackward";
    case Entry::kAdamWUpdate:
      return "AdamWUpdate";
    case Entry::kMuonUpdate:
      return "MuonUpdate";
    case Entry::kRowReduce:
      return "RowReduce";
    case Entry::kSpanReduce:
      return "SpanReduce";
    case Entry::kGradNorm:
      return "GradNorm";
    case Entry::kScalarDot:
      return "ScalarDot";
    case Entry::kSumFp32:
      return "SumFp32";
    case Entry::kValueGateForward:
      return "ValueGateForward";
    case Entry::kValueGateBackward:
      return "ValueGateBackward";
    case Entry::kSmearForward:
      return "SmearForward";
    case Entry::kSmearDecodeForward:
      return "SmearDecodeForward";
    case Entry::kSmearBackward:
      return "SmearBackward";
    case Entry::kSmearNormBackward:
      return "SmearNormBackward";
    case Entry::kCount:
      break;
  }
  return "?";
}

bool HasDeviceLeg(Entry entry) {
  switch (entry) {
    case Entry::kAlloc:
    case Entry::kFree:
    case Entry::kMemcpy:
    case Entry::kCopyRows:
    case Entry::kMemset:
    case Entry::kSynchronize:
    case Entry::kGetCaps:
    case Entry::kGemm:
    case Entry::kGemmWgrad:
    case Entry::kGemmScaledFp8:
      return false;
    default:
      return true;
  }
}

// ---------------------------------------------------------------------------
// The recorder
// ---------------------------------------------------------------------------

Recorder& Recorder::Instance() {
  static Recorder recorder;
  return recorder;
}

void Recorder::Reset() {
  records_.clear();
  blocks_.clear();
  next_block_ = 1;
  step_ = 0;
  recording_ = true;
  open_ = false;
}

const Recorder::Block* Recorder::Find(const void* pointer) const {
  const std::uint64_t address = reinterpret_cast<std::uint64_t>(pointer);
  for (const Block& block : blocks_) {
    if (address >= block.base &&
        address < block.base + static_cast<std::uint64_t>(block.size)) {
      return &block;
    }
  }
  return nullptr;
}

std::int64_t Recorder::BytesToEnd(const void* pointer) const {
  const Block* block = Find(pointer);
  if (block == nullptr) return -1;
  const std::uint64_t address = reinterpret_cast<std::uint64_t>(pointer);
  return block->size - static_cast<std::int64_t>(address - block->base);
}

void* Recorder::AllocBlock(std::size_t bytes) {
  void* pointer = std::calloc(bytes == 0 ? 1 : bytes, 1);
  if (pointer == nullptr) {
    std::fprintf(stderr, "replay: the recorder cannot allocate %zu bytes\n",
                 bytes);
    std::abort();
  }
  Block block;
  block.id = next_block_++;
  block.base = reinterpret_cast<std::uint64_t>(pointer);
  block.size = static_cast<std::int64_t>(bytes);
  blocks_.push_back(block);
  return pointer;
}

void Recorder::FreeBlock(void* pointer) {
  const std::uint64_t address = reinterpret_cast<std::uint64_t>(pointer);
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    if (blocks_[i].base == address) {
      std::free(pointer);
      blocks_.erase(blocks_.begin() + static_cast<std::ptrdiff_t>(i));
      return;
    }
  }
  // A pointer the recorder did not allocate belongs to its caller, which frees
  // it. Nothing here owns it.
}

void Recorder::Begin(Entry entry, const void* params,
                     std::size_t params_bytes) {
  if (!recording_) return;
  records_.push_back(Record{});
  Record& record = records_.back();
  record.step = step_;
  record.ordinal = static_cast<int>(records_.size()) - 1;
  record.entry = entry;
  if (params != nullptr && params_bytes > 0) {
    record.params.assign(static_cast<const char*>(params),
                         static_cast<const char*>(params) + params_bytes);
  }
  open_ = true;
}

void Recorder::AddArg(const void* pointer, std::int64_t bytes, Elem elem,
                      std::uint8_t role, bool patch, std::size_t offset) {
  if (!open_ || records_.empty()) return;
  Record& record = records_.back();
  // A null pointer is an argument the call did not pass, so there is nothing
  // to snapshot and the driver passes null on the replay.
  if (pointer == nullptr) bytes = 0;
  Arg arg;
  arg.address = reinterpret_cast<std::uint64_t>(pointer);
  arg.bytes = bytes;
  arg.elem = elem;
  arg.role = role;
  const Block* block = Find(pointer);
  if (block != nullptr) {
    arg.block = block->id;
    arg.offset = static_cast<std::int64_t>(
        reinterpret_cast<std::uint64_t>(pointer) - block->base);
    arg.region = block->size;
  } else {
    // A pointer the recorder did not allocate: a stack buffer of `ops.cc`, or
    // an array the caller built. It keeps its address as its identity, and the
    // driver allocates a shadow of `max(bytes)` for it.
    arg.block = 0;
    arg.offset = 0;
    arg.region = bytes;
  }
  if (arg.block != 0 && arg.offset + arg.bytes > arg.region) {
    std::fprintf(stderr,
                 "replay: %s call %d states %lld bytes at offset %lld of a "
                 "%lld-byte allocation\n",
                 EntryName(record.entry), record.ordinal,
                 static_cast<long long>(arg.bytes),
                 static_cast<long long>(arg.offset),
                 static_cast<long long>(arg.region));
    std::abort();
  }
  const std::size_t index = record.args.size();
  record.args.push_back(arg);
  record.before.emplace_back();
  record.after.emplace_back();
  if (role != 1 && bytes > 0) {
    record.before.back().assign(static_cast<const char*>(pointer),
                                static_cast<const char*>(pointer) + bytes);
  }
  if (patch && bytes >= 0 && pointer != nullptr) {
    ParamPointer field;
    field.offset = static_cast<std::uint32_t>(offset);
    field.arg = static_cast<std::uint32_t>(index);
    record.param_pointers.push_back(field);
  }
}

void Recorder::In(const void* pointer, std::int64_t bytes, Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 0, false, 0);
}

void Recorder::Out(void* pointer, std::int64_t bytes, Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 1, false, 0);
}

void Recorder::InOut(void* pointer, std::int64_t bytes, Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 2, false, 0);
}

void Recorder::InAuto(const void* pointer, Elem elem) {
  if (!recording_) return;
  const std::int64_t bytes = BytesToEnd(pointer);
  if (bytes < 0) {
    std::fprintf(stderr, "replay: a bare pointer has no extent (%s)\n",
                 records_.empty() ? "?" : EntryName(records_.back().entry));
    std::abort();
  }
  AddArg(pointer, bytes, elem, 0, false, 0);
}

void Recorder::OutAuto(void* pointer, Elem elem) {
  if (!recording_) return;
  const std::int64_t bytes = BytesToEnd(pointer);
  if (bytes < 0) {
    std::fprintf(stderr, "replay: a bare pointer has no extent (%s)\n",
                 records_.empty() ? "?" : EntryName(records_.back().entry));
    std::abort();
  }
  AddArg(pointer, bytes, elem, 1, false, 0);
}

void Recorder::InOutAuto(void* pointer, Elem elem) {
  if (!recording_) return;
  const std::int64_t bytes = BytesToEnd(pointer);
  if (bytes < 0) {
    std::fprintf(stderr, "replay: a bare pointer has no extent (%s)\n",
                 records_.empty() ? "?" : EntryName(records_.back().entry));
    std::abort();
  }
  AddArg(pointer, bytes, elem, 2, false, 0);
}

void Recorder::ParamIn(std::size_t offset, const void* pointer,
                       std::int64_t bytes, Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 0, true, offset);
}

void Recorder::ParamOut(std::size_t offset, void* pointer, std::int64_t bytes,
                        Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 1, true, offset);
}

void Recorder::ParamInOut(std::size_t offset, void* pointer, std::int64_t bytes,
                          Elem elem) {
  if (!recording_) return;
  AddArg(pointer, bytes, elem, 2, true, offset);
}

void Recorder::End() {
  if (!recording_ || !open_) return;
  Record& record = records_.back();
  for (std::size_t i = 0; i < record.args.size(); ++i) {
    const Arg& arg = record.args[i];
    if (arg.role == 0 || arg.bytes <= 0 || arg.address == 0) continue;
    const char* base =
        reinterpret_cast<const char*>(static_cast<std::uintptr_t>(arg.address));
    record.after[i].assign(base, base + arg.bytes);
  }
  open_ = false;
}

}  // namespace replay
}  // namespace test
}  // namespace nanochat

// ---------------------------------------------------------------------------
// The seam
// ---------------------------------------------------------------------------
//
// Every definition below records and then forwards. `CpuRefMemcpy` is used
// instead of `kernels::Memcpy` where the recorder copies a destination back,
// because the seam's name would re-enter this file.

namespace nanochat {
namespace kernels {

using ::nanochat::test::replay::DevOffset;
using ::nanochat::test::replay::Elem;
using ::nanochat::test::replay::Entry;
using ::nanochat::test::replay::KvRows;
using ::nanochat::test::replay::PointwiseA;
using ::nanochat::test::replay::PointwiseB;
using ::nanochat::test::replay::Recorder;
using ::nanochat::test::replay::TableEntries;

namespace {

constexpr std::int64_t kC = static_cast<std::int64_t>(sizeof(ComputeType));
constexpr int kGateChannels = 12;

Recorder& R() { return Recorder::Instance(); }

}  // namespace

void* Alloc(std::size_t bytes) {
  ::nanochat::test::replay::scalars::Alloc params;
  params.bytes = bytes;
  R().Begin(Entry::kAlloc, &params, sizeof(params));
  void* pointer = R().AllocBlock(bytes);
  R().Out(pointer, static_cast<std::int64_t>(bytes), Elem::kByte);
  R().End();
  return pointer;
}

void Free(void* ptr) {
  R().Begin(Entry::kFree, nullptr, 0);
  if (ptr != nullptr) R().In(ptr, 0, Elem::kByte);
  R().End();
  R().FreeBlock(ptr);
}

void Memcpy(void* dst, const void* src, std::size_t bytes, CopyDir dir) {
  ::nanochat::test::replay::scalars::Memcpy params;
  params.bytes = static_cast<std::int64_t>(bytes);
  params.dir = static_cast<int>(dir);
  R().Begin(Entry::kMemcpy, &params, sizeof(params));
  R().Out(dst, params.bytes, Elem::kByte);
  R().In(src, params.bytes, Elem::kByte);
  CpuRefMemcpy(dst, src, bytes, dir);
  R().End();
}

void CopyRows(void* dst, const void* src, int rows, std::size_t row_bytes,
              std::int64_t dst_stride_bytes, std::int64_t src_stride_bytes) {
  ::nanochat::test::replay::scalars::CopyRows params;
  params.rows = rows;
  params.row_bytes = static_cast<std::int64_t>(row_bytes);
  params.dst_stride_bytes = dst_stride_bytes;
  params.src_stride_bytes = src_stride_bytes;
  R().Begin(Entry::kCopyRows, &params, sizeof(params));
  if (rows > 0 && row_bytes > 0) {
    const std::int64_t dst_span =
        static_cast<std::int64_t>(rows - 1) * dst_stride_bytes +
        static_cast<std::int64_t>(row_bytes);
    const std::int64_t src_span =
        static_cast<std::int64_t>(rows - 1) * src_stride_bytes +
        static_cast<std::int64_t>(row_bytes);
    R().Out(dst, dst_span, Elem::kByte);
    R().In(src, src_span, Elem::kByte);
  }
  CpuRefCopyRows(dst, src, rows, row_bytes, dst_stride_bytes, src_stride_bytes);
  R().End();
}

void Memset(void* ptr, int value, std::size_t bytes) {
  ::nanochat::test::replay::scalars::Memset params;
  params.bytes = static_cast<std::int64_t>(bytes);
  params.value = value;
  R().Begin(Entry::kMemset, &params, sizeof(params));
  R().InOut(ptr, params.bytes, Elem::kByte);
  CpuRefMemset(ptr, value, bytes);
  R().End();
}

void Synchronize() {
  R().Begin(Entry::kSynchronize, nullptr, 0);
  CpuRefSynchronize();
  R().End();
}

Caps GetCaps() {
  R().Begin(Entry::kGetCaps, nullptr, 0);
  R().End();
  Caps caps = CpuRefGetCaps();
  // `is_device` stays false, so the pointwise traffic floor of
  // `src/graph/ops.cc` does not refuse a step at a test shape. The override
  // bits come from the runner, which states one feature set per process:
  // `ops.cc` caches the answer in a function-local static.
  caps.is_device = false;
  const char* features = std::getenv("NANOCHAT_REPLAY_FEATURES");
  if (features != nullptr && features[0] != '\0') {
    caps.feature_mask |=
        static_cast<std::uint64_t>(std::strtoull(features, nullptr, 0));
  }
  return caps;
}

// --- Library-backed GEMM ---------------------------------------------------

void Gemm(GemmMode mode, const GemmParams& params, const ComputeType* a,
          const ComputeType* b, ComputeType* c) {
  R().Begin(Entry::kGemm, &params, sizeof(params));
  R().InAuto(a, Elem::kCompute);
  R().InAuto(b, Elem::kCompute);
  R().OutAuto(c, Elem::kCompute);
  CpuRefGemm(mode, params, a, b, c);
  R().End();
}

void GemmWgrad(const GemmParams& params, const ComputeType* a,
               const ComputeType* b, float* c) {
  R().Begin(Entry::kGemmWgrad, &params, sizeof(params));
  R().InAuto(a, Elem::kCompute);
  R().InAuto(b, Elem::kCompute);
  R().OutAuto(c, Elem::kFloat);
  CpuRefGemmWgrad(params, a, b, c);
  R().End();
}

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, void* c) {
  R().Begin(Entry::kGemmScaledFp8, &params, sizeof(params));
  R().InAuto(a, Elem::kByte);
  R().InAuto(b, Elem::kByte);
  R().OutAuto(c, Elem::kCompute);
  if (params.scale_a != nullptr) {
    R().ParamIn(offsetof(ScaledGemmParams, scale_a), params.scale_a, 4,
                Elem::kFloat);
  }
  if (params.scale_b != nullptr) {
    R().ParamIn(offsetof(ScaledGemmParams, scale_b), params.scale_b, 4,
                Elem::kFloat);
  }
  CpuRefGemmScaledFp8(mode, params, a, b, c);
  R().End();
}

void QuantizeFp8(const QuantizeFp8Params& params, const ComputeType* src,
                 std::uint8_t* dst, float* dequant) {
  const std::int64_t count = params.count;
  R().Begin(Entry::kQuantizeFp8, &params, sizeof(params));
  R().In(src, count * kC, Elem::kCompute);
  R().Out(dst, count, Elem::kByte);
  R().Out(dequant, 4, Elem::kFloat);
  CpuRefQuantizeFp8(params, src, dst, dequant);
  R().End();
}

void QuantizeFp8Both(const QuantizeFp8Params& params, const ComputeType* src,
                     std::uint8_t* dst_row, std::uint8_t* dst_transposed,
                     float* dequant) {
  const std::int64_t count = params.count;
  R().Begin(Entry::kQuantizeFp8Both, &params, sizeof(params));
  R().In(src, count * kC, Elem::kCompute);
  R().Out(dst_row, count, Elem::kByte);
  R().Out(dst_transposed, count, Elem::kByte);
  R().Out(dequant, 4, Elem::kFloat);
  CpuRefQuantizeFp8Both(params, src, dst_row, dst_transposed, dequant);
  R().End();
}

// --- Compute (fwd / bwd) ---------------------------------------------------

void RmsNormForward(const RmsNormParams& params, const ComputeType* x,
                    ComputeType* out, float* rstd) {
  const std::int64_t elements =
      static_cast<std::int64_t>(params.rows) * params.dim;
  R().Begin(Entry::kRmsNormForward, &params, sizeof(params));
  R().In(x, elements * kC, Elem::kCompute);
  R().Out(out, elements * kC, Elem::kCompute);
  R().Out(rstd, static_cast<std::int64_t>(params.rows) * 4, Elem::kFloat);
  CpuRefRmsNormForward(params, x, out, rstd);
  R().End();
}

void RmsNormBackward(const RmsNormParams& params, const ComputeType* x,
                     const ComputeType* dy, const float* rstd,
                     ComputeType* dx) {
  const std::int64_t elements =
      static_cast<std::int64_t>(params.rows) * params.dim;
  R().Begin(Entry::kRmsNormBackward, &params, sizeof(params));
  R().In(x, elements * kC, Elem::kCompute);
  R().In(dy, elements * kC, Elem::kCompute);
  R().In(rstd, static_cast<std::int64_t>(params.rows) * 4, Elem::kFloat);
  R().Out(dx, elements * kC, Elem::kCompute);
  CpuRefRmsNormBackward(params, x, dy, rstd, dx);
  R().End();
}

void QkPrepForward(const QkPrepParams& params, const float* cos,
                   const float* sin, ComputeType* q, ComputeType* k) {
  const std::int64_t half = params.head_dim / 2;
  const std::int64_t table = static_cast<std::int64_t>(params.seq) * half;
  const std::int64_t rows =
      static_cast<std::int64_t>(params.batch) * params.seq;
  const std::int64_t query = rows * params.num_heads * params.head_dim;
  const std::int64_t key = rows * params.num_kv_heads * params.head_dim;
  R().Begin(Entry::kQkPrepForward, &params, sizeof(params));
  R().In(cos, table * 4, Elem::kFloat);
  R().In(sin, table * 4, Elem::kFloat);
  R().InOut(q, query * kC, Elem::kCompute);
  R().InOut(k, key * kC, Elem::kCompute);
  if (params.q_out != nullptr) {
    R().ParamOut(offsetof(QkPrepParams, q_out), params.q_out, query * kC,
                 Elem::kCompute);
  }
  if (params.k_out != nullptr) {
    R().ParamOut(offsetof(QkPrepParams, k_out), params.k_out, key * kC,
                 Elem::kCompute);
  }
  CpuRefQkPrepForward(params, cos, sin, q, k);
  R().End();
}

void QkPrepBackward(const QkPrepParams& params, const float* cos,
                    const float* sin, const ComputeType* dq,
                    const ComputeType* dk, ComputeType* q, ComputeType* k) {
  const std::int64_t half = params.head_dim / 2;
  const std::int64_t table = static_cast<std::int64_t>(params.seq) * half;
  const std::int64_t rows =
      static_cast<std::int64_t>(params.batch) * params.seq;
  const std::int64_t query = rows * params.num_heads * params.head_dim;
  const std::int64_t key = rows * params.num_kv_heads * params.head_dim;
  R().Begin(Entry::kQkPrepBackward, &params, sizeof(params));
  R().In(cos, table * 4, Elem::kFloat);
  R().In(sin, table * 4, Elem::kFloat);
  R().In(dq, query * kC, Elem::kCompute);
  R().In(dk, key * kC, Elem::kCompute);
  R().Out(q, query * kC, Elem::kCompute);
  R().Out(k, key * kC, Elem::kCompute);
  CpuRefQkPrepBackward(params, cos, sin, dq, dk, q, k);
  R().End();
}

void AttentionForward(const AttentionParams& params, const ComputeType* q,
                      const ComputeType* k, const ComputeType* v,
                      ComputeType* out, float* stats) {
  const std::int64_t rows =
      static_cast<std::int64_t>(params.batch) * params.seq;
  const std::int64_t query = rows * params.num_heads * params.head_dim;
  const std::int64_t kv = static_cast<std::int64_t>(params.batch) *
                          KvRows(params) * params.num_kv_heads *
                          params.head_dim;
  const std::int64_t stat = AttentionStatsCount(params);
  R().Begin(Entry::kAttentionForward, &params, sizeof(params));
  R().In(q, query * kC, Elem::kCompute);
  R().In(k, kv * kC, Elem::kCompute);
  R().In(v, kv * kC, Elem::kCompute);
  R().Out(out, query * kC, Elem::kCompute);
  R().Out(stats, stat * 4, Elem::kFloat);
  CpuRefAttentionForward(params, q, k, v, out, stats);
  R().End();
}

void AttentionBackward(const AttentionParams& params, const ComputeType* q,
                       const ComputeType* k, const ComputeType* v,
                       const float* stats, const ComputeType* dout,
                       const ComputeType* out, ComputeType* dq, ComputeType* dk,
                       ComputeType* dv) {
  const std::int64_t rows =
      static_cast<std::int64_t>(params.batch) * params.seq;
  const std::int64_t query = rows * params.num_heads * params.head_dim;
  const std::int64_t kv = static_cast<std::int64_t>(params.batch) *
                          KvRows(params) * params.num_kv_heads *
                          params.head_dim;
  const std::int64_t stat = AttentionStatsCount(params);
  R().Begin(Entry::kAttentionBackward, &params, sizeof(params));
  R().In(q, query * kC, Elem::kCompute);
  R().In(k, kv * kC, Elem::kCompute);
  R().In(v, kv * kC, Elem::kCompute);
  R().In(stats, stat * 4, Elem::kFloat);
  R().In(dout, query * kC, Elem::kCompute);
  R().In(out, query * kC, Elem::kCompute);
  R().Out(dq, query * kC, Elem::kCompute);
  R().Out(dk, kv * kC, Elem::kCompute);
  R().Out(dv, kv * kC, Elem::kCompute);
  CpuRefAttentionBackward(params, q, k, v, stats, dout, out, dq, dk, dv);
  R().End();
}

void PointwiseForward(const PointwiseParams& params, const ComputeType* a,
                      const ComputeType* b, ComputeType* out) {
  const std::int64_t count = params.count;
  R().Begin(Entry::kPointwiseForward, &params, sizeof(params));
  R().In(a, PointwiseA(params) * kC, Elem::kCompute);
  // `b` is recorded even when the code does not read it, so the argument order
  // is the signature's on both sides of the replay.
  R().In(b, b != nullptr ? PointwiseB(params) * kC : 0, Elem::kCompute);
  R().Out(out, count * kC, Elem::kCompute);
  if (params.alpha.dev != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, alpha) + DevOffset(),
                params.alpha.dev, 4, Elem::kFloat);
  }
  if (params.beta.dev != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, beta) + DevOffset(), params.beta.dev,
                4, Elem::kFloat);
  }
  if (params.cos_table != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, cos_table), params.cos_table,
                TableEntries(params) * 4, Elem::kFloat);
  }
  if (params.sin_table != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, sin_table), params.sin_table,
                TableEntries(params) * 4, Elem::kFloat);
  }
  CpuRefPointwiseForward(params, a, b, out);
  R().End();
}

void PointwiseBackward(const PointwiseParams& params, const ComputeType* a,
                       const ComputeType* b, const ComputeType* dy,
                       ComputeType* da, ComputeType* db) {
  const std::int64_t count = params.count;
  R().Begin(Entry::kPointwiseBackward, &params, sizeof(params));
  R().In(a, PointwiseA(params) * kC, Elem::kCompute);
  R().In(b, b != nullptr ? PointwiseB(params) * kC : 0, Elem::kCompute);
  R().In(dy, count * kC, Elem::kCompute);
  R().Out(da, PointwiseA(params) * kC, Elem::kCompute);
  R().Out(db, db != nullptr ? PointwiseB(params) * kC : 0, Elem::kCompute);
  if (params.alpha.dev != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, alpha) + DevOffset(),
                params.alpha.dev, 4, Elem::kFloat);
  }
  if (params.beta.dev != nullptr) {
    R().ParamIn(offsetof(PointwiseParams, beta) + DevOffset(), params.beta.dev,
                4, Elem::kFloat);
  }
  CpuRefPointwiseBackward(params, a, b, dy, da, db);
  R().End();
}

void ClassifierForward(const ClassifierParams& params,
                       const ComputeType* logits, const int* targets,
                       float* losses, float* stats) {
  const std::int64_t rows = params.rows;
  ::nanochat::test::replay::scalars::ClassifierForward call;
  call.params = params;
  call.has_stats = stats != nullptr ? 1 : 0;
  const std::size_t params_offset =
      offsetof(::nanochat::test::replay::scalars::ClassifierForward, params);
  R().Begin(Entry::kClassifierForward, &call, sizeof(call));
  R().In(logits, rows * params.padded_vocab_size * kC, Elem::kCompute);
  R().In(targets, rows * 4, Elem::kInt);
  R().Out(losses, rows * 4, Elem::kFloat);
  R().Out(stats, 2 * rows * 4, Elem::kFloat);
  // A parameter-block pointer is recorded last, so the explicit arguments keep
  // the signature's order on both sides of the replay.
  if (params.row_scale != nullptr) {
    R().ParamIn(params_offset + offsetof(ClassifierParams, row_scale),
                params.row_scale, rows * 4, Elem::kFloat);
  }
  CpuRefClassifierForward(params, logits, targets, losses, stats);
  R().End();
}

void ClassifierBackward(const ClassifierParams& params,
                        const ComputeType* logits, const int* targets,
                        ComputeType* dlogits, const float* stats,
                        float dlogit_scale) {
  const std::int64_t rows = params.rows;
  ::nanochat::test::replay::scalars::ClassifierBackward call;
  call.params = params;
  call.has_stats = stats != nullptr ? 1 : 0;
  call.has_row_scale = params.row_scale != nullptr ? 1 : 0;
  call.dlogit_scale = dlogit_scale;
  const std::size_t params_offset =
      offsetof(::nanochat::test::replay::scalars::ClassifierBackward, params);
  R().Begin(Entry::kClassifierBackward, &call, sizeof(call));
  R().In(logits, rows * params.padded_vocab_size * kC, Elem::kCompute);
  R().In(targets, rows * 4, Elem::kInt);
  R().Out(dlogits, rows * params.padded_vocab_size * kC, Elem::kCompute);
  R().In(stats, stats != nullptr ? 2 * rows * 4 : 0, Elem::kFloat);
  if (params.row_scale != nullptr) {
    R().ParamIn(params_offset + offsetof(ClassifierParams, row_scale),
                params.row_scale, rows * 4, Elem::kFloat);
  }
  CpuRefClassifierBackward(params, logits, targets, dlogits, stats,
                           dlogit_scale);
  R().End();
}

void SampleTokens(const SampleTokensParams& params, const ComputeType* logits,
                  const float* quantiles, int* token_ids) {
  const std::int64_t rows = params.rows;
  const std::int64_t padded = params.padded_vocab_size > 0
                                  ? params.padded_vocab_size
                                  : params.vocab_size;
  R().Begin(Entry::kSampleTokens, &params, sizeof(params));
  R().In(logits, rows * padded * kC, Elem::kCompute);
  R().In(quantiles, rows * 4, Elem::kFloat);
  R().Out(token_ids, rows * 4, Elem::kInt);
  CpuRefSampleTokens(params, logits, quantiles, token_ids);
  R().End();
}

void EmbeddingForward(int tokens, int dim, const int* ids,
                      const ComputeType* table, ComputeType* out) {
  ::nanochat::test::replay::scalars::Embedding params{tokens, dim};
  R().Begin(Entry::kEmbeddingForward, &params, sizeof(params));
  R().In(ids, static_cast<std::int64_t>(tokens) * 4, Elem::kInt);
  R().InAuto(table, Elem::kCompute);
  R().Out(out, static_cast<std::int64_t>(tokens) * dim * kC, Elem::kCompute);
  CpuRefEmbeddingForward(tokens, dim, ids, table, out);
  R().End();
}

void EmbeddingBackward(int tokens, int dim, const int* ids,
                       const ComputeType* dout, float* dtable) {
  ::nanochat::test::replay::scalars::Embedding params{tokens, dim};
  R().Begin(Entry::kEmbeddingBackward, &params, sizeof(params));
  R().In(ids, static_cast<std::int64_t>(tokens) * 4, Elem::kInt);
  R().In(dout, static_cast<std::int64_t>(tokens) * dim * kC, Elem::kCompute);
  R().InOutAuto(dtable, Elem::kFloat);
  CpuRefEmbeddingBackward(tokens, dim, ids, dout, dtable);
  R().End();
}

void AdamWUpdate(int n, const AdamWParams& params, float* master,
                 ComputeType* value, const float* g, float* m, float* v) {
  const std::int64_t count = n;
  ::nanochat::test::replay::scalars::AdamW call;
  call.params = params;
  call.n = n;
  R().Begin(Entry::kAdamWUpdate, &call, sizeof(call));
  R().InOut(master, count * 4, Elem::kFloat);
  R().InOut(value, count * kC, Elem::kCompute);
  R().In(g, count * 4, Elem::kFloat);
  R().InOut(m, count * 4, Elem::kFloat);
  R().InOut(v, count * 4, Elem::kFloat);
  if (params.grad_scale.dev != nullptr) {
    R().ParamIn(offsetof(AdamWParams, grad_scale) + DevOffset(),
                params.grad_scale.dev, 4, Elem::kFloat);
  }
  CpuRefAdamWUpdate(n, params, master, value, g, m, v);
  R().End();
}

void MuonUpdate(const MuonParams& params, const float* stacked_grads,
                float* stacked_master, ComputeType* stacked_values, float* buf1,
                float* buf2) {
  const std::int64_t count =
      static_cast<std::int64_t>(params.num_params) * params.rows * params.cols;
  R().Begin(Entry::kMuonUpdate, &params, sizeof(params));
  R().In(stacked_grads, count * 4, Elem::kFloat);
  R().InOut(stacked_master, count * 4, Elem::kFloat);
  R().InOut(stacked_values, count * kC, Elem::kCompute);
  R().InOut(buf1, count * 4, Elem::kFloat);
  // The factored second moment is `[num_params, rows, 1]` or
  // `[num_params, 1, cols]`, so its extent is stated by its own allocation.
  R().InOutAuto(buf2, Elem::kFloat);
  if (params.grad_scale.dev != nullptr) {
    R().ParamIn(offsetof(MuonParams, grad_scale) + DevOffset(),
                params.grad_scale.dev, 4, Elem::kFloat);
  }
  CpuRefMuonUpdate(params, stacked_grads, stacked_master, stacked_values, buf1,
                   buf2);
  R().End();
}

// --- Reductions ------------------------------------------------------------

void RowReduce(const RowReduceParams& params, const ComputeType* a,
               float* out) {
  R().Begin(Entry::kRowReduce, &params, sizeof(params));
  R().InAuto(a, Elem::kCompute);
  R().Out(out, static_cast<std::int64_t>(params.n_out) * 4, Elem::kFloat);
  CpuRefRowReduce(params, a, out);
  R().End();
}

void SpanReduce(const SpanReduceParams& params, const ComputeType* const* spans,
                const ComputeType* const* other, float* out) {
  R().Begin(Entry::kSpanReduce, &params, sizeof(params));
  // The counts are device memory, and the recorder is a host process, so the
  // snapshot of one span needs the lengths it reads here.
  std::vector<int> counts(static_cast<std::size_t>(params.num_spans));
  if (params.counts != nullptr) {
    std::memcpy(counts.data(), params.counts, counts.size() * sizeof(int));
  }
  for (int i = 0; i < params.num_spans; ++i) {
    const std::int64_t elements =
        static_cast<std::int64_t>(i < static_cast<int>(counts.size())
                                      ? counts[static_cast<std::size_t>(i)]
                                      : 0);
    R().In(spans[i], elements * kC, Elem::kCompute);
  }
  if (other != nullptr) {
    for (int i = 0; i < params.num_spans; ++i) {
      const std::int64_t elements =
          static_cast<std::int64_t>(i < static_cast<int>(counts.size())
                                        ? counts[static_cast<std::size_t>(i)]
                                        : 0);
      R().In(other[i], elements * kC, Elem::kCompute);
    }
  }
  R().InOut(out, 4, Elem::kFloat);
  R().ParamIn(offsetof(SpanReduceParams, counts), params.counts,
              static_cast<std::int64_t>(params.num_spans) * 4, Elem::kInt);
  CpuRefSpanReduce(params, spans, other, out);
  R().End();
}

void GradNorm(const float* const* grads, const int* counts, int num_spans,
              float clip, float* out_norm, float* out_scale) {
  ::nanochat::test::replay::scalars::GradNorm params;
  params.num_spans = num_spans;
  params.clip = clip;
  R().Begin(Entry::kGradNorm, &params, sizeof(params));
  std::vector<int> lengths(static_cast<std::size_t>(num_spans));
  if (counts != nullptr) {
    std::memcpy(lengths.data(), counts, lengths.size() * sizeof(int));
  }
  for (int i = 0; i < num_spans; ++i) {
    R().In(grads[i], static_cast<std::int64_t>(lengths[i]) * 4, Elem::kFloat);
  }
  R().In(counts, static_cast<std::int64_t>(num_spans) * 4, Elem::kInt);
  R().Out(out_norm, 4, Elem::kFloat);
  R().Out(out_scale, 4, Elem::kFloat);
  CpuRefGradNorm(grads, counts, num_spans, clip, out_norm, out_scale);
  R().End();
}

void ScalarDot(const ComputeType* a, const ComputeType* b, int n, float* out,
               float scale, bool accumulate) {
  ::nanochat::test::replay::scalars::ScalarDot params;
  params.n = n;
  params.scale = scale;
  params.accumulate = accumulate;
  R().Begin(Entry::kScalarDot, &params, sizeof(params));
  R().In(a, static_cast<std::int64_t>(n) * kC, Elem::kCompute);
  R().In(b, static_cast<std::int64_t>(n) * kC, Elem::kCompute);
  R().InOut(out, 4, Elem::kFloat);
  CpuRefScalarDot(a, b, n, out, scale, accumulate);
  R().End();
}

void SumFp32(const float* src, int n, float* out, double scale,
             bool accumulate) {
  ::nanochat::test::replay::scalars::SumFp32 params;
  params.n = n;
  params.scale = scale;
  params.accumulate = accumulate;
  R().Begin(Entry::kSumFp32, &params, sizeof(params));
  R().In(src, static_cast<std::int64_t>(n) * 4, Elem::kFloat);
  R().InOut(out, 4, Elem::kFloat);
  CpuRefSumFp32(src, n, out, scale, accumulate);
  R().End();
}

// --- Value gate and smear ---------------------------------------------------

void ValueGateForward(int rows, int hidden, int num_kv_heads, int head_dim,
                      const ComputeType* h, const ComputeType* ve,
                      const ComputeType* gate_w, ComputeType* v,
                      ComputeType* gate_out) {
  ::nanochat::test::replay::scalars::ValueGate params{rows, hidden,
                                                      num_kv_heads, head_dim};
  const std::int64_t row = rows;
  const std::int64_t kv =
      static_cast<std::int64_t>(rows) * num_kv_heads * head_dim;
  R().Begin(Entry::kValueGateForward, &params, sizeof(params));
  R().In(h, row * hidden * kC, Elem::kCompute);
  R().In(ve, kv * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(num_kv_heads) * kGateChannels * kC,
         Elem::kCompute);
  R().InOut(v, kv * kC, Elem::kCompute);
  R().Out(gate_out, static_cast<std::int64_t>(rows) * num_kv_heads * 4,
          Elem::kFloat);
  CpuRefValueGateForward(rows, hidden, num_kv_heads, head_dim, h, ve, gate_w, v,
                         gate_out);
  R().End();
}

void ValueGateBackward(int rows, int hidden, int num_kv_heads, int head_dim,
                       const ComputeType* h, const ComputeType* ve,
                       const ComputeType* gate_w, const ComputeType* gate,
                       const ComputeType* dv, float* gate_w_grad,
                       ComputeType* dh, ComputeType* dve) {
  ::nanochat::test::replay::scalars::ValueGate params{rows, hidden,
                                                      num_kv_heads, head_dim};
  const std::int64_t row = rows;
  const std::int64_t kv =
      static_cast<std::int64_t>(rows) * num_kv_heads * head_dim;
  R().Begin(Entry::kValueGateBackward, &params, sizeof(params));
  R().In(h, row * hidden * kC, Elem::kCompute);
  R().In(ve, kv * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(num_kv_heads) * kGateChannels * kC,
         Elem::kCompute);
  R().In(gate, static_cast<std::int64_t>(rows) * num_kv_heads * 4,
         Elem::kFloat);
  R().In(dv, kv * kC, Elem::kCompute);
  R().InOut(gate_w_grad,
            static_cast<std::int64_t>(num_kv_heads) * kGateChannels * 4,
            Elem::kFloat);
  R().InOut(dh, row * hidden * kC, Elem::kCompute);
  R().Out(dve, kv * kC, Elem::kCompute);
  CpuRefValueGateBackward(rows, hidden, num_kv_heads, head_dim, h, ve, gate_w,
                          gate, dv, gate_w_grad, dh, dve);
  R().End();
}

void SmearForward(const SmearParams& params, const ComputeType* emb_norm,
                  const ComputeType* gate_w, ComputeType* x0, float* sig) {
  const std::int64_t rows = params.rows();
  R().Begin(Entry::kSmearForward, &params, sizeof(params));
  R().In(emb_norm, rows * params.hidden * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(params.channels) * kC,
         Elem::kCompute);
  R().Out(x0, rows * params.hidden * kC, Elem::kCompute);
  R().Out(sig, rows * 4, Elem::kFloat);
  if (params.lambda.dev != nullptr) {
    R().ParamIn(offsetof(SmearParams, lambda) + DevOffset(), params.lambda.dev,
                4, Elem::kFloat);
  }
  CpuRefSmearForward(params, emb_norm, gate_w, x0, sig);
  R().End();
}

void SmearDecodeForward(const SmearDecodeParams& params,
                        const ComputeType* emb_norm, const ComputeType* prev,
                        const ComputeType* gate_w, ComputeType* x0,
                        ComputeType* prev_out, float* sig) {
  const std::int64_t rows = params.rows;
  R().Begin(Entry::kSmearDecodeForward, &params, sizeof(params));
  R().In(emb_norm, rows * params.hidden * kC, Elem::kCompute);
  R().In(prev, rows * params.hidden * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(params.channels) * kC,
         Elem::kCompute);
  R().Out(x0, rows * params.hidden * kC, Elem::kCompute);
  R().Out(prev_out, rows * params.hidden * kC, Elem::kCompute);
  R().Out(sig, rows * 4, Elem::kFloat);
  if (params.lambda.dev != nullptr) {
    R().ParamIn(offsetof(SmearDecodeParams, lambda) + DevOffset(),
                params.lambda.dev, 4, Elem::kFloat);
  }
  CpuRefSmearDecodeForward(params, emb_norm, prev, gate_w, x0, prev_out, sig);
  R().End();
}

void SmearBackward(const SmearParams& params, const ComputeType* emb_norm,
                   const ComputeType* gate_w, const float* sig,
                   const ComputeType* d_x0, float* gate_w_grad,
                   float* lambda_grad, ComputeType* de) {
  const std::int64_t rows = params.rows();
  R().Begin(Entry::kSmearBackward, &params, sizeof(params));
  R().In(emb_norm, rows * params.hidden * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(params.channels) * kC,
         Elem::kCompute);
  R().In(sig, rows * 4, Elem::kFloat);
  R().In(d_x0, rows * params.hidden * kC, Elem::kCompute);
  R().InOut(gate_w_grad, static_cast<std::int64_t>(params.channels) * 4,
            Elem::kFloat);
  R().InOut(lambda_grad, 4, Elem::kFloat);
  R().Out(de, rows * params.hidden * kC, Elem::kCompute);
  if (params.lambda.dev != nullptr) {
    R().ParamIn(offsetof(SmearParams, lambda) + DevOffset(), params.lambda.dev,
                4, Elem::kFloat);
  }
  CpuRefSmearBackward(params, emb_norm, gate_w, sig, d_x0, gate_w_grad,
                      lambda_grad, de);
  R().End();
}

void SmearNormBackward(const SmearNormBackwardParams& params,
                       const ComputeType* emb_raw, const ComputeType* emb_norm,
                       const ComputeType* gate_w, const float* sig,
                       const float* rstd, const ComputeType* d_x0,
                       float* gate_w_grad, float* lambda_grad,
                       ComputeType* demb) {
  const SmearParams& smear = params.smear;
  const std::int64_t rows = smear.rows();
  R().Begin(Entry::kSmearNormBackward, &params, sizeof(params));
  R().In(emb_raw, rows * smear.hidden * kC, Elem::kCompute);
  R().In(emb_norm, rows * smear.hidden * kC, Elem::kCompute);
  R().In(gate_w, static_cast<std::int64_t>(smear.channels) * kC,
         Elem::kCompute);
  R().In(sig, rows * 4, Elem::kFloat);
  R().In(rstd, rows * 4, Elem::kFloat);
  R().In(d_x0, rows * smear.hidden * kC, Elem::kCompute);
  R().InOut(gate_w_grad, static_cast<std::int64_t>(smear.channels) * 4,
            Elem::kFloat);
  R().InOut(lambda_grad, 4, Elem::kFloat);
  R().Out(demb, rows * smear.hidden * kC, Elem::kCompute);
  if (smear.lambda.dev != nullptr) {
    R().ParamIn(offsetof(SmearParams, lambda) + DevOffset(), smear.lambda.dev,
                4, Elem::kFloat);
  }
  CpuRefSmearNormBackward(params, emb_raw, emb_norm, gate_w, sig, rstd, d_x0,
                          gate_w_grad, lambda_grad, demb);
  R().End();
}

}  // namespace kernels
}  // namespace nanochat
