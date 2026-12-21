// tests/replay.h -- one step recorded against the reference and replayed on the
// device sources.
//
// The recorder *is* the seam of the replay binary: it defines every entry point
// of `nanochat/kernels.h`, records the call, and forwards it to the `CpuRef`
// name, so the reference is the recording and the list cannot drift. The driver
// replays each record on the `Emu` names and names the seam entry that
// diverged.
//
// The design is `docs/testing.md`, "The per-composition replay". CPU only.

#ifndef NANOCHAT_TESTS_REPLAY_H_
#define NANOCHAT_TESTS_REPLAY_H_

#include <cstdint>
#include <string>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"

namespace nanochat {
namespace test {
namespace replay {

//: The one name of a seam entry point. The order is the seam header's, and
//: `EntryName` answers the spelling the seam uses.
enum class Entry : std::uint8_t {
  kAlloc = 0,
  kFree,
  kMemcpy,
  kCopyRows,
  kMemset,
  kSynchronize,
  kGetCaps,
  kGemm,
  kGemmWgrad,
  kQuantizeFp8,
  kQuantizeFp8Both,
  kGemmScaledFp8,
  kRmsNormForward,
  kRmsNormBackward,
  kQkPrepForward,
  kQkPrepBackward,
  kAttentionForward,
  kAttentionBackward,
  kPointwiseForward,
  kPointwiseBackward,
  kClassifierForward,
  kClassifierBackward,
  kSampleTokens,
  kEmbeddingForward,
  kEmbeddingBackward,
  kAdamWUpdate,
  kMuonUpdate,
  kRowReduce,
  kSpanReduce,
  kGradNorm,
  kScalarDot,
  kSumFp32,
  kValueGateForward,
  kValueGateBackward,
  kSmearForward,
  kSmearDecodeForward,
  kSmearBackward,
  kSmearNormBackward,
  kCount,
};

const char* EntryName(Entry entry);

//: True when the emulation engine exports a device implementation of the entry,
//: which is the condition for a replay verdict. The ten entries without one
//: are the three matrix multiplies (delegated to the reference by the library
//: policy), the six memory and device entries (served by the host runtime),
//: and `GetCaps`.
bool HasDeviceLeg(Entry entry);

//: The element width of a pointer argument, so a snapshot knows its extent.
enum class Elem : std::uint8_t {
  kCompute = 0,  // `ComputeType`
  kFloat,        // fp32 on every device
  kInt,          // token ids, targets, ragged counts
  kByte,         // fp8 operands
  kPointer,      // an array of device pointers
};

//: One pointer argument of a recorded call.
struct Arg {
  //: The allocation the recorder numbered, or zero for a pointer it did not
  //: allocate (a stack buffer of `src/graph/ops.cc`, a span list).
  std::uint64_t block = 0;
  //: The pointer's value at record time, which is how a pointer array is
  //: rebuilt for the replay.
  std::uint64_t address = 0;
  std::int64_t offset = 0;
  std::int64_t bytes = 0;
  Elem elem = Elem::kCompute;
  //: 0 = read, 1 = written, 2 = both.
  std::uint8_t role = 0;
  //: The size of the allocation the pointer lands in.
  std::int64_t region = 0;
};

//: A pointer field inside the parameter block. The driver patches it to the
//: replay's own buffer, so a kernel reads the emulated memory and not a stale
//: host address.
struct ParamPointer {
  std::uint32_t offset = 0;
  std::uint32_t arg = 0;
};

struct Record {
  int step = 0;
  int ordinal = 0;
  Entry entry = Entry::kCount;
  std::vector<char> params;
  std::vector<Arg> args;
  std::vector<ParamPointer> param_pointers;
  std::vector<std::vector<char>> before;
  std::vector<std::vector<char>> after;
};

//: The recorder. One global instance, because the seam is a set of free
//: functions.
class Recorder {
 public:
  static Recorder& Instance();

  void Reset();
  const std::vector<Record>& records() const { return records_; }

  void SetStep(int step) { step_ = step; }
  int step() const { return step_; }

  //: Off while the driver runs: an emulated kernel that allocates scratch calls
  //: `Alloc`, and that call must not append to the list being replayed.
  void SetRecording(bool on) { recording_ = on; }
  bool recording() const { return recording_; }

  // --- One call -------------------------------------------------------------

  void Begin(Entry entry, const void* params, std::size_t params_bytes);
  void In(const void* pointer, std::int64_t bytes, Elem elem);
  void Out(void* pointer, std::int64_t bytes, Elem elem);
  void InOut(void* pointer, std::int64_t bytes, Elem elem);
  //: The bytes from `pointer` to the end of its allocation. Used where the seam
  //: states no extent (an embedding table, a row-reduction operand).
  void InAuto(const void* pointer, Elem elem);
  void OutAuto(void* pointer, Elem elem);
  void InOutAuto(void* pointer, Elem elem);
  //: A pointer field of the parameter block.
  void ParamIn(std::size_t offset, const void* pointer, std::int64_t bytes,
               Elem elem);
  void ParamOut(std::size_t offset, void* pointer, std::int64_t bytes,
                Elem elem);
  void ParamInOut(std::size_t offset, void* pointer, std::int64_t bytes,
                  Elem elem);
  void End();

  // --- The memory the recorder owns ----------------------------------------

  void* AllocBlock(std::size_t bytes);
  void FreeBlock(void* pointer);
  //: The bytes from `pointer` to the end of its allocation, or -1 when the
  //: pointer is not inside one.
  std::int64_t BytesToEnd(const void* pointer) const;

 private:
  struct Block {
    std::uint64_t id = 0;
    std::uint64_t base = 0;
    std::int64_t size = 0;
  };

  const Block* Find(const void* pointer) const;
  void AddArg(const void* pointer, std::int64_t bytes, Elem elem,
              std::uint8_t role, bool patch, std::size_t offset);

  std::vector<Record> records_;
  std::vector<Block> blocks_;
  std::uint64_t next_block_ = 1;
  int step_ = 0;
  bool recording_ = true;
  bool open_ = false;
};

//: The parameter block of an entry whose seam signature carries scalars and no
//: structure. Both sides of the replay read one definition, so the recorded
//: blob and the replayed blob are the same bytes.
namespace scalars {

struct Alloc {
  std::size_t bytes = 0;
};

struct Memcpy {
  std::int64_t bytes = 0;
  int dir = 0;
};

struct CopyRows {
  int rows = 0;
  std::int64_t row_bytes = 0;
  std::int64_t dst_stride_bytes = 0;
  std::int64_t src_stride_bytes = 0;
};

struct Memset {
  std::int64_t bytes = 0;
  int value = 0;
};

struct AdamW {
  AdamWParams params;
  int n = 0;
};

struct Embedding {
  int tokens = 0;
  int dim = 0;
};

struct ValueGate {
  int rows = 0;
  int hidden = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
};

struct ScalarDot {
  int n = 0;
  float scale = 1.0f;
  bool accumulate = false;
};

struct SumFp32 {
  int n = 0;
  double scale = 1.0;
  bool accumulate = false;
};

struct GradNorm {
  int num_spans = 0;
  float clip = 0.0f;
};

//: A classifier call states two things its parameter block does not: whether
//: the call passes row statistics, and the loss normalization the backward
//: folds in.
struct ClassifierForward {
  ClassifierParams params;
  std::int64_t has_stats = 0;
};

struct ClassifierBackward {
  ClassifierParams params;
  std::int64_t has_stats = 0;
  std::int64_t has_row_scale = 0;
  float dlogit_scale = 1.0f;
};

}  // namespace scalars

//: One divergence line: the call it belongs to and the worst element.
struct Divergence {
  int step = 0;
  int ordinal = 0;
  int total = 0;
  Entry entry = Entry::kCount;
  std::string detail;
};

struct Report {
  int calls = 0;
  int skipped = 0;
  int divergent = 0;
  std::vector<Divergence> divergences;
  bool ok() const { return divergent == 0; }
};

//: The two verdicts of `docs/testing.md`.
enum class Verdict {
  //: The emulated result of call n feeds call n+1, so the first divergence is
  //: the call that started the drift.
  kPropagated = 0,
  //: Every recorded input is restored before each call, so one run names every
  //: wrong call.
  kIsolated = 1,
};

Report Run(const std::vector<Record>& records, Verdict verdict);

//: The report, as the lines the runner prints.
std::string Format(const Report& report, Verdict verdict,
                   std::uint64_t features);

//: The step: one `BlockForward`, one `BlockBackward`, and the entries a block
//: does not reach.
void RunStep();

//: The bounds of one entry. `kExact` compares byte for byte; the pointwise
//: entries read the per-code table of `docs/contract.md`, and every other entry
//: takes the tier's pair.
struct Bound {
  bool exact = false;
  double atol = 0.0;
  double rtol = 0.0;
};

Bound BoundFor(const Record& record);

}  // namespace replay
}  // namespace test
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_REPLAY_H_
