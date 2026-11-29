// The Hopper attention backward against the host reference.
//
// The two kernels are the real ones. `attention_hopper_bwd.cu` is copied, its
// dynamic shared windows are rewritten to the block's buffer, and the host
// compiler runs it through the emulation arm of `hopper_ops.cuh`. The launcher
// is the unit's own, so the eight tensor maps, the two grids, the two shared
// windows, and the mask of a step are the ones a device build states.
//
// **What the check covers.** It covers the descriptor arithmetic of the one
// form the forward never states: the mn-major read of a staged panel, which
// `dQ = dS K`, `dV = P^T dO`, and `dK = dS^T Q` all take. It covers the
// transposed score of the second kernel, the accumulated walk over the query
// blocks of one key block, the grouped-query fold of two heads into one
// key/value head, the mask of a tile that is not fully visible, and the two
// epilogues.
//
// **What the comparison is.** The reference is
// `dev::seqref::AttentionBackward`, the same host reference the device test
// uses, driven by the statistics of `dev::seqref::AttentionForward`. The
// per-row dot product the kernels read is stated from the forward output with
// the identity `row_dot = dO . O`, which is the identity the seam change rests
// on. So the file tests that identity as well as the kernels.
//
// **What it does not cover.** The engine completes every asynchronous step at
// the point of issue, so a missing wait, a missing fence, a missing transaction
// count, and a ring that overlaps a store are invisible here. The device gate
// is the judge of those.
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
// launches through the unit's launcher and never through the seam, so it needs
// the arm and the count of the element reads the arm reports.
#define NANOCHAT_HOPPER_EMU_ARM 1
#include "backends/cuda/kernels/hopper_ops.cuh"

#include "backends/cuda/kernels/testing/sequence_ref.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::AttentionParams;
using nanochat::ComputeFromFloat;
using nanochat::ComputeToFloat;
using nanochat::ComputeType;
using nanochat::dev::seqref::AttentionBackward;
using nanochat::dev::seqref::AttentionForward;
using nanochat::kernels::EmuLaunchHopperAttentionBackward;

//: The bound of one compared number: the form the hardware gate states for this
//: tile, `bound * (1 + |want|)`, at the five percent the tensor-core backward
//: carries. The operands round to bf16 and the gradients accumulate over every
//: query row of a walk, so the rounding of the probability and of the score
//: gradient is what the bound has to hold.
constexpr double kTolerance = 5e-2;

//: The head width of the tile, and the key tile it stages per step.
constexpr int kDim = 128;

//: The operand scale of the query and the key. A step reads a row maximum in
//: natural units, and the bound `0.05 * (1 + |want|)` carries a unit, so a
//: dropped `ln2` has to move a statistic that is not near zero. The value keeps
//: 0.5, so a gradient stays a mixture of many rows.
constexpr float kQueryScale = 2.0f;

//: One shape of the case list below. The last four fields state a mask and a
//: layout that most cases leave at the default.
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
//: and they vary enough that a wrong mask or a wrong lane map moves a gradient.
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
               "attention_hopper_bwd: %s (%s): %s[%zu] emulated %.9g, "
               "reference %.9g\n",
               kase.name, OrderName(), what, index, got, want);
}

void ExpectClose(const Case& kase, const char* what, std::size_t index,
                 double got, double want) {
  if (std::fabs(got - want) <= kTolerance * (1.0 + std::fabs(want))) return;
  Fail(kase, what, index, got, want);
}

//: The linear layout of one query row, which is `[batch, heads, seq, dim]` in
//: the head-major form and `[batch, seq, heads, dim]` in the model stream.
std::size_t QueryBase(const AttentionParams& p, int b, int t, int h) {
  if (p.q_head_major) {
    return ((static_cast<std::size_t>(b) * p.num_heads + h) * p.seq + t) *
           p.head_dim;
  }
  return ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
         p.head_dim;
}

//: One case: the stored operands, the forward statistics the backward reads,
//: the two launches, and the three comparisons.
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
  const int stats_count = nanochat::AttentionStatsCount(p);

  // The operands, quantized to the compute type and read back, so the kernel
  // and the reference see the same numbers.
  std::vector<float> q_f = Pattern(q_count, kQueryScale, 11);
  std::vector<float> k_f = Pattern(kv_count, kQueryScale, 13);
  std::vector<float> v_f = Pattern(kv_count, 0.5f, 17);
  std::vector<float> do_f = Pattern(q_count, 0.5f, 19);
  for (int i = 0; i < q_count; ++i) {
    q_f[i] = ComputeToFloat(ComputeFromFloat(q_f[i]));
    do_f[i] = ComputeToFloat(ComputeFromFloat(do_f[i]));
  }
  for (int i = 0; i < kv_count; ++i) {
    k_f[i] = ComputeToFloat(ComputeFromFloat(k_f[i]));
    v_f[i] = ComputeToFloat(ComputeFromFloat(v_f[i]));
  }

  // The forward statistics, which are the same operands the kernels recompute
  // the probability from.
  std::vector<float> ref_stats(stats_count, 0.0f);
  const std::vector<float> ref_out =
      AttentionForward(p, q_f, k_f, v_f, &ref_stats);
  // The per-row dot product, from the identity the seam change rests on.
  std::vector<float> row_dot(
      static_cast<std::size_t>(p.batch) * p.num_heads * p.seq, 0.0f);
  for (int b = 0; b < p.batch; ++b) {
    for (int h = 0; h < p.num_heads; ++h) {
      for (int t = 0; t < p.seq; ++t) {
        // The forward output and its gradient keep the model stream whatever
        // the query layout is, so the dot reads the stream index.
        const std::size_t base =
            ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
            kDim;
        double dot = 0.0;
        for (int d = 0; d < kDim; ++d) {
          dot += static_cast<double>(ref_out[base + d]) * do_f[base + d];
        }
        row_dot[(static_cast<std::size_t>(b) * p.num_heads + h) * p.seq + t] =
            static_cast<float>(dot);
      }
    }
  }
  std::vector<float> want_dq;
  std::vector<float> want_dk;
  std::vector<float> want_dv;
  AttentionBackward(p, q_f, k_f, v_f, ref_stats, do_f, ref_out, &want_dq,
                    &want_dk, &want_dv);

  // The query in the layout the kernel reads.
  std::vector<ComputeType> q(q_count);
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.seq; ++t) {
      for (int h = 0; h < p.num_heads; ++h) {
        for (int d = 0; d < kDim; ++d) {
          const std::size_t stream =
              ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
                  kDim +
              d;
          q[QueryBase(p, b, t, h) + d] = ComputeFromFloat(q_f[stream]);
        }
      }
    }
  }
  std::vector<ComputeType> k(kv_count);
  std::vector<ComputeType> v(kv_count);
  std::vector<ComputeType> dout(q_count);
  for (int i = 0; i < kv_count; ++i) {
    k[i] = ComputeFromFloat(k_f[i]);
    v[i] = ComputeFromFloat(v_f[i]);
  }
  for (int i = 0; i < q_count; ++i) dout[i] = ComputeFromFloat(do_f[i]);

  std::vector<ComputeType> grad_q(q_count, ComputeFromFloat(0.0f));
  std::vector<ComputeType> grad_k(kv_count, ComputeFromFloat(0.0f));
  std::vector<ComputeType> grad_v(kv_count, ComputeFromFloat(0.0f));
  ::nanochat::emu::WindowReads() = 0;
  const std::int64_t reads_before =
      ::nanochat::cuda_kernels::hopper::detail::ElementReads();
  // A refused operand read stops the run with a diagnostic, so reaching the
  // comparisons below is the statement that the refusal never fired.
  EmuLaunchHopperAttentionBackward(
      p, q.data(), k.data(), v.data(), ref_stats.data(), dout.data(),
      row_dot.data(), grad_q.data(), grad_k.data(), grad_v.data());
  const std::int64_t element_reads =
      ::nanochat::cuda_kernels::hopper::detail::ElementReads() - reads_before;

  const int before = g_failures;
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.seq; ++t) {
      for (int h = 0; h < p.num_heads; ++h) {
        for (int d = 0; d < kDim; ++d) {
          const std::size_t stream =
              ((static_cast<std::size_t>(b) * p.seq + t) * p.num_heads + h) *
                  kDim +
              d;
          ExpectClose(kase, "dq", stream,
                      ComputeToFloat(grad_q[QueryBase(p, b, t, h) + d]),
                      want_dq[stream]);
        }
      }
    }
  }
  for (int i = 0; i < kv_count; ++i) {
    ExpectClose(kase, "dk", static_cast<std::size_t>(i),
                ComputeToFloat(grad_k[i]), want_dk[i]);
    ExpectClose(kase, "dv", static_cast<std::size_t>(i),
                ComputeToFloat(grad_v[i]), want_dv[i]);
  }
  // Every operand of both kernels is a declared region: the two resident tiles
  // are declared by their staging pass and every ring tile is registered by the
  // copy that fills it. A window read is therefore an operand that lost its
  // declaration, and the second kernel has no hand-written tile to explain one.
  const std::int64_t window_reads = ::nanochat::emu::WindowReads();
  if (window_reads != 0) {
    ++g_failures;
    std::fprintf(stderr,
                 "attention_hopper_bwd: %s (%s): %lld reads resolved through "
                 "the window instead of a declaration\n",
                 kase.name, OrderName(), static_cast<long long>(window_reads));
  }
  std::printf("attention_hopper_bwd: %-29s %-10s %-5s (element reads %lld)\n",
              kase.name, OrderName(), g_failures == before ? "ok" : "WRONG",
              static_cast<long long>(element_reads));
}

//: The nine cases. The first three hold one query block and two key tiles and
//: differ in their mask alone, so they are the same arithmetic under the full
//: context, the sliding window, and the window of zero. The next three state
//: the grouped-query fold, two batches over three query blocks, and a second
//: key block. The last three state a branch the others do not: a head-major
//: query with its own scale, an unmasked context with a walk of four query
//: blocks over one key block, and a tail query block.
constexpr Case kCases[] = {
    {"one block two tiles", 1, 128, 128, 1, 1, -1},
    {"the sliding window", 1, 128, 128, 1, 1, 32},
    {"the window of zero", 1, 128, 128, 1, 1, 0},
    {"four heads two kv heads", 1, 128, 128, 4, 2, -1},
    {"batch 2 seq 192", 2, 192, 192, 1, 1, -1},
    {"two key blocks", 1, 256, 256, 2, 2, 48},
    {"head major and a scale", 1, 128, 128, 2, 2, -1, true, 0, 0.25f, true},
    {"a walk over four blocks", 1, 256, 256, 1, 1, -1, false, -1},
    {"a tail query block", 1, 160, 160, 2, 2, -1},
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
    std::fprintf(stderr, "attention_hopper_bwd: %d check(s) failed in %.1f s\n",
                 g_failures, seconds);
    return 1;
  }
  std::printf("attention_hopper_bwd: ok in %.1f s\n", seconds);
  return 0;
}
