// The Hopper attention forward tile against a naive softmax in double.
//
// The kernel is the real one. `attention_hopper.cu` is copied, its dynamic
// shared window is rewritten to the block's buffer, and the host compiler runs
// it through the emulation arm of `hopper_ops.cuh`. The launcher is the tile's
// own, so the four tensor maps, the grid, the shared window, and the mask of a
// step are the ones a device build states.
//
// What the check covers is what a rate cannot. It covers the descriptor
// addressing of both rings, and the transposition the producer runs over the
// value ring. It covers the mask of a tile that is not fully visible, the
// online state of the row maximum and the row sum, and the rescale a later step
// applies to the output accumulator. It covers the epilogue's two statistics.
//
// **Where the comparison is.** The tile saves the row maximum in natural units
// (`running_max * ln2`). It saves the row sum in the units of
// `exp2(score * log2(e))`, which is the natural exponential. So the reference
// states both directly, from the same double arithmetic that forms the output.
// It states the maximum of the scaled dot products, and the sum of their
// exponentials under that maximum.
//
// **What the window answers for.** A step reads four shared buffers through a
// descriptor. The tile declares its two query panels, and its key ring
// registers the boxes two tiled copies fill. Both of those resolve against
// their own bounds, and the target asserts that no read of them takes the
// window. The value tile is the exception. `StageTransposeValue` writes it with
// kernel stores, and no device call names it. A refusal without the window
// names it once per ring stage, at 96 KiB and at 128 KiB into the window, as
// eight atom descriptors 4096 bytes apart.
//
// **What it does not cover.** The engine completes every asynchronous step at
// the point of issue, so a missing wait, a missing fence, and a transaction
// count are invisible here. Only a GPU run catches those, and only a GPU run
// states the accumulation order.
//
// The nine cases are one query block with one key tile, the same shape with a
// sliding window, the same shape with a window of zero, four heads over two
// key-value heads, a key cache longer than the query stream, and two query
// blocks over two batches. The last three state a branch the others do not.
// They are a head-major query with its own scale, a window over a long cache,
// which skips its leading key tile, and a key context without a mask at all.
//
// Four of them are not the obvious shape, and each is there for a reason. Two
// heads over one key-value head is degenerate, because the correct divisor and
// several wrong ones all map both heads to zero. Every shape whose query and
// key lengths are equal turns the ring over at phase zero, so the second stage
// never runs. A window that starts inside the first key tile never skips one.
// And a query whose head count equals its key-value head count never divides.
//
// CPU only, so it carries the `sim` tag and rides the default loop.

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/tensor.h"
#include "tools/cuda_sim/emu/cuda_emu.h"

// The arm selector `emu_prelude.h` states for an emulated source. This test
// launches no kernel of its own, so it needs the arm and not the launch
// replacement the prelude installs, and it reads the engine's own count of the
// element reads from that arm.
#define NANOCHAT_HOPPER_EMU_ARM 1
#include "backends/cuda/kernels/hopper_ops.cuh"

#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::AttentionParams;
using nanochat::AttentionStatsCount;
using nanochat::ComputeFromFloat;
using nanochat::ComputeToFloat;
using nanochat::ComputeType;
using nanochat::kernels::EmuLaunchHopperAttention;

// The bound of one compared number: the form the hardware gate states for this
// tile, `bound * (1 + |want|)`, at the five percent the tensor-core forward
// carries. The unit term keeps a number near zero out of a division by its own
// magnitude, which the row maximum can be.
constexpr double kTolerance = 0.05;

// The head width of the tile, and the key tile it stages per step.
constexpr int kDim = 128;

// The operand scale of the query and the key. A step saves a row maximum in
// natural units, and the bound of the comparison, `0.05 * (1 + |want|)`,
// carries a unit. So the bound cannot see a wrong unit on a maximum below
// 0.127, and a dropped `ln2` would pass. The query and the key therefore
// carry 2.0, which puts the largest row maximum of each case between 0.9
// and 1.6. The value keeps 0.5, so an output stays a mixture of many rows.
constexpr float kQueryScale = 2.0f;

//: One shape of the case list below. `kv_len` is the length of the key and
//: value stream, which is longer than the query stream in the key-cache case.
//: The last four fields state a mask and a layout that most cases leave at the
//: default.
struct Case {
  const char* name;
  int batch;
  int seq;
  int kv_len;
  int heads;
  int kv_heads;
  int window_left;
  bool causal = true;
  int window_right = 0;
  //: Zero asks the tile for `1 / sqrt(head_dim)`, which is its own default.
  float scale = 0.0f;
  bool head_major = false;
};

int g_failures = 0;

//: A deterministic input. The values are small enough that no score saturates,
//: and the row maximum is large enough that the bound of the statistics can see
//: a unit error in them. They vary enough that a wrong mask or a wrong lane map
//: moves the output.
std::vector<float> Pattern(std::size_t count, float scale, int seed) {
  std::vector<float> out(count);
  std::uint32_t state = static_cast<std::uint32_t>(seed) * 2654435761u + 1u;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    const float unit =
        static_cast<float>((state >> 8) & 0xffffu) / 65535.0f - 0.5f;
    out[i] = unit * scale;
  }
  return out;
}

const char* OrderName() {
  return ::nanochat::emu::ReverseSchedule() ? "descending" : "ascending";
}

void Fail(const Case& kase, const char* what, std::size_t index, double got,
          double want) {
  ++g_failures;
  if (g_failures > 8) return;
  std::fprintf(stderr,
               "attention_hopper: %s (%s): %s[%zu] emulated %.9g, reference "
               "%.9g\n",
               kase.name, OrderName(), what, index, got, want);
}

void ExpectClose(const Case& kase, const char* what, std::size_t index,
                 double got, double want) {
  if (std::fabs(got - want) <= kTolerance * (1.0 + std::fabs(want))) return;
  Fail(kase, what, index, got, want);
}

//: The mask of one query row, which is the family's own rule and the tile's
//: `MaskAllows` over the same four fields.
bool KeyAllowed(const AttentionParams& p, long long kv_len, long long qpos,
                long long key_pos) {
  if (key_pos >= kv_len) return false;
  if (p.causal && key_pos > qpos) return false;
  if (p.window_left >= 0 && qpos - key_pos > p.window_left) return false;
  if (p.window_right >= 0 && key_pos - qpos > p.window_right) return false;
  return true;
}

//: The key-value head of one query head, which is `KvHeadDev`'s mapping.
int KvHead(int h, int heads, int kv_heads) {
  if (kv_heads <= 0 || kv_heads >= heads) return h;
  const int group = heads / kv_heads;
  const int kv = h / (group > 0 ? group : 1);
  return kv < kv_heads ? kv : kv_heads - 1;
}

//: The row base of one query row, which is `[batch, seq, heads, dim]` in the
//: model stream and `[batch, heads, seq, dim]` in the head-major form.
std::size_t QueryBase(const AttentionParams& p, int b, int t, int h) {
  if (p.q_head_major) {
    return ((static_cast<std::size_t>(b) * p.num_heads + h) * p.seq + t) *
           p.head_dim;
  }
  return ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
         p.head_dim;
}

//: The query of one case in the layout the tile reads. The two layouts hold the
//: same numbers, and a case with `q_head_major` hands the tile the head-major
//: one.
std::vector<ComputeType> QueryForCase(const std::vector<ComputeType>& stream,
                                      const AttentionParams& p) {
  if (!p.q_head_major) return stream;
  std::vector<ComputeType> out(stream.size());
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.seq; ++t) {
      for (int h = 0; h < p.num_heads; ++h) {
        for (int d = 0; d < p.head_dim; ++d) {
          const std::size_t from =
              ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
                  p.head_dim +
              d;
          out[QueryBase(p, b, t, h) + d] = stream[from];
        }
      }
    }
  }
  return out;
}

//: The reference: a softmax per query row in double, over the stored operands
//: the tile reads. `q` is in the layout `q_head_major` names, `k` and `v` are
//: `[batch, kv_len, kv_heads, dim]`, the output is the model stream, and the
//: two statistics are `[batch, heads, seq, 2]`.
struct Reference {
  std::vector<float> out;
  std::vector<float> stats;
};

Reference NaiveSoftmax(const AttentionParams& p,
                       const std::vector<ComputeType>& q,
                       const std::vector<ComputeType>& k,
                       const std::vector<ComputeType>& v) {
  const int dim = p.head_dim;
  const int heads = p.num_heads;
  const int kv_heads = p.num_kv_heads > 0 ? p.num_kv_heads : heads;
  const long long kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  const double scale =
      p.scale > 0.0f ? p.scale : 1.0 / std::sqrt(static_cast<double>(dim));
  Reference reference;
  reference.out.assign(static_cast<std::size_t>(p.batch) * p.seq * heads * dim,
                       0.0f);
  reference.stats.assign(static_cast<std::size_t>(AttentionStatsCount(p)),
                         0.0f);
  for (int b = 0; b < p.batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      const int kvh = KvHead(h, heads, kv_heads);
      for (int t = 0; t < p.seq; ++t) {
        const long long qpos = kv_len - p.seq + t;
        const std::size_t q_base = QueryBase(p, b, t, h);
        const std::size_t o_base =
            ((static_cast<std::size_t>(b) * p.seq + t) * heads + h) * dim;
        double row_max = 0.0;
        bool any = false;
        for (long long j = 0; j < kv_len; ++j) {
          if (!KeyAllowed(p, kv_len, qpos, j)) continue;
          const std::size_t k_base =
              ((static_cast<std::size_t>(b) * kv_len + j) * kv_heads + kvh) *
              dim;
          double dot = 0.0;
          for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(ComputeToFloat(q[q_base + d])) *
                   static_cast<double>(ComputeToFloat(k[k_base + d]));
          }
          const double score = scale * dot;
          if (!any || score > row_max) row_max = score;
          any = true;
        }
        const std::size_t stat_base =
            ((static_cast<std::size_t>(b) * heads + h) * p.seq + t) * 2;
        if (!any) continue;
        double sum_exp = 0.0;
        std::vector<double> acc(dim, 0.0);
        for (long long j = 0; j < kv_len; ++j) {
          if (!KeyAllowed(p, kv_len, qpos, j)) continue;
          const std::size_t k_base =
              ((static_cast<std::size_t>(b) * kv_len + j) * kv_heads + kvh) *
              dim;
          double dot = 0.0;
          for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(ComputeToFloat(q[q_base + d])) *
                   static_cast<double>(ComputeToFloat(k[k_base + d]));
          }
          const double weight = std::exp(scale * dot - row_max);
          sum_exp += weight;
          for (int d = 0; d < dim; ++d) {
            acc[d] +=
                weight * static_cast<double>(ComputeToFloat(v[k_base + d]));
          }
        }
        for (int d = 0; d < dim; ++d) {
          reference.out[o_base + d] = static_cast<float>(acc[d] / sum_exp);
        }
        reference.stats[stat_base] = static_cast<float>(row_max);
        reference.stats[stat_base + 1] = static_cast<float>(sum_exp);
      }
    }
  }
  return reference;
}

//: One case: the stored operands, the tile's launch, and the three comparisons.
void RunCase(const Case& kase) {
  AttentionParams p;
  p.batch = kase.batch;
  p.seq = kase.seq;
  p.num_heads = kase.heads;
  p.num_kv_heads = kase.kv_heads;
  p.head_dim = kDim;
  p.causal = kase.causal;
  p.window_left = kase.window_left;
  p.window_right = kase.window_right;
  p.kv_len = kase.kv_len;
  p.scale = kase.scale;
  p.q_head_major = kase.head_major;
  const int kv_len = p.kv_len > 0 ? p.kv_len : p.seq;
  const int kv_heads = p.num_kv_heads > 0 ? p.num_kv_heads : p.num_heads;
  const int q_count = p.batch * p.seq * p.num_heads * kDim;
  const int kv_count = p.batch * kv_len * kv_heads * kDim;
  const int stats_count = AttentionStatsCount(p);

  const std::vector<float> q_f = Pattern(q_count, kQueryScale, 11);
  const std::vector<float> k_f = Pattern(kv_count, kQueryScale, 13);
  const std::vector<float> v_f = Pattern(kv_count, 0.5f, 17);
  std::vector<ComputeType> stream(q_count);
  std::vector<ComputeType> k(kv_count);
  std::vector<ComputeType> v(kv_count);
  for (int i = 0; i < q_count; ++i) stream[i] = ComputeFromFloat(q_f[i]);
  for (int i = 0; i < kv_count; ++i) {
    k[i] = ComputeFromFloat(k_f[i]);
    v[i] = ComputeFromFloat(v_f[i]);
  }
  const std::vector<ComputeType> q = QueryForCase(stream, p);

  const Reference reference = NaiveSoftmax(p, q, k, v);
  std::vector<ComputeType> out(q_count, ComputeFromFloat(0.0f));
  std::vector<float> stats(stats_count, 0.0f);
  ::nanochat::emu::WindowReads() = 0;
  const std::int64_t reads_before =
      ::nanochat::cuda_kernels::hopper::detail::ElementReads();
  // A refused operand read stops the run with a diagnostic, so reaching the
  // comparisons below is the statement that the refusal never fired.
  EmuLaunchHopperAttention(p, q.data(), k.data(), v.data(), out.data(),
                           stats.data());
  const std::int64_t element_reads =
      ::nanochat::cuda_kernels::hopper::detail::ElementReads() - reads_before;

  const int before = g_failures;
  for (int i = 0; i < q_count; ++i) {
    ExpectClose(kase, "out", static_cast<std::size_t>(i),
                ComputeToFloat(out[i]), reference.out[i]);
  }
  for (int i = 0; i < stats_count; ++i) {
    ExpectClose(kase, "stats", static_cast<std::size_t>(i), stats[i],
                reference.stats[i]);
  }
  // A window of zero leaves one visible key per row, so the softmax is a copy
  // of the value row. The bound above cannot see one key too many: in the long
  // case, one extra key among three hundred and eighty-four moves the output by
  // about a quarter of a percent. So this case pins the mask by exactness
  // instead, and the output has to match the stored row.
  if (p.window_left == 0) {
    for (int b = 0; b < p.batch; ++b) {
      for (int h = 0; h < p.num_heads; ++h) {
        const int kvh = KvHead(h, p.num_heads, kv_heads);
        for (int t = 0; t < p.seq; ++t) {
          const long long qpos = kv_len - p.seq + t;
          // The output is the model stream whatever the query layout is.
          const std::size_t o_base =
              ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
              kDim;
          const std::size_t v_base =
              ((static_cast<std::size_t>(b) * kv_len + qpos) * kv_heads + kvh) *
              kDim;
          for (int d = 0; d < kDim; ++d) {
            const double got = ComputeToFloat(out[o_base + d]);
            const double want = ComputeToFloat(v[v_base + d]);
            if (got == want) continue;
            Fail(kase, "exact", o_base + d, got, want);
          }
        }
      }
    }
  }
  const std::int64_t window_reads = ::nanochat::emu::WindowReads();
  if (window_reads <= 0) {
    ++g_failures;
    std::fprintf(
        stderr,
        "attention_hopper: %s (%s): the value ring resolved through no "
        "window read\n",
        kase.name, OrderName());
  }
  // A read the window answered is a read no declaration bounded. The tile
  // declares its two query panels and its key ring registers the boxes a tiled
  // copy fills, so the one operand the window answers for is the value tile it
  // transposed itself: one of the three descriptor operands of an element step,
  // and a third of the reads. A declared operand that took the window stops the
  // run before this point, so a wrong number here is a read count that moved or
  // an operand that lost its declaration.
  if (element_reads != 3 * window_reads) {
    ++g_failures;
    std::fprintf(
        stderr,
        "attention_hopper: %s (%s): %lld element reads and %lld window "
        "reads, which is not the three-one split of the tile's operands\n",
        kase.name, OrderName(), static_cast<long long>(element_reads),
        static_cast<long long>(window_reads));
  }
  std::printf(
      "attention_hopper: %-29s %-10s %-5s (window reads %lld, element reads "
      "%lld)\n",
      kase.name, OrderName(), g_failures == before ? "ok" : "WRONG",
      static_cast<long long>(window_reads),
      static_cast<long long>(element_reads));
}

//: The nine cases. The first three hold one shape of one query block and one
//: key tile and differ in their mask alone, so they are the same arithmetic
//: under the full context, the sliding window, and the window of zero. The next
//: three are the grouped-query mapping, a key cache longer than the query
//: stream, and a second query block over two batches. The last three state a
//: branch the others do not: a head-major query with its own scale, a window
//: over a long cache, which skips its leading key tile, and a key context
//: without a mask at all.
constexpr Case kCases[] = {
    {"one block one tile", 1, 128, 128, 1, 1, -1},
    {"the sliding window", 1, 128, 128, 1, 1, 32},
    {"the window of zero", 1, 128, 128, 1, 1, 0},
    {"four heads two kv heads", 1, 128, 128, 4, 2, -1},
    {"seq 128 over 384 keys", 1, 128, 384, 1, 1, -1},
    {"batch 2 seq 192", 2, 192, 192, 1, 1, -1},
    {"head major and a scale", 1, 128, 128, 2, 2, -1, true, 0, 0.25f, true},
    {"a window over a long cache", 1, 128, 384, 1, 1, 32},
    {"the unmasked context", 1, 128, 128, 1, 1, -1, false, -1},
};

}  // namespace

int main() {
  const auto start = std::chrono::steady_clock::now();
  // Both schedule orders, so a missing barrier is a mismatch and not a
  // coincidence: ascending runs each thread to its next barrier in thread
  // order, and descending runs the reader before the writer it should have
  // waited for.
  for (bool reverse : {false, true}) {
    ::nanochat::emu::SetReverseSchedule(reverse);
    for (const Case& kase : kCases) RunCase(kase);
  }
  ::nanochat::emu::SetReverseSchedule(false);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  if (g_failures != 0) {
    std::fprintf(stderr, "attention_hopper: %d check(s) failed in %.1f s\n",
                 g_failures, seconds);
    return 1;
  }
  std::printf("attention_hopper: ok in %.1f s\n", seconds);
  return 0;
}
