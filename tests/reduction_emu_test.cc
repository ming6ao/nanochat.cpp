// tests/reduction_emu_test.cc -- the emulation engine's reduction check.
//
// The four reduction entry points the training step calls: the row reduction
// over its four combine ops, the ragged span reduction as a plain sum and as a
// dot, the gradient norm with its clip scale, and the two accumulators the loss
// and the clipping read (`ScalarDot`, `SumFp32`).
//
// Two properties are the point of this suite. The `GradNorm`, `ScalarDot` and
// `SumFp32` entry points accumulate into `__device__` globals, which the
// emulator maps to host globals and each finalize kernel resets, so a stale
// accumulator would surface as a wrong value on the second call and not on the
// first: every case runs twice for that reason. The span and gradient families
// read a ragged list of spans, so the shape varies per span and a wrong
// `counts` index reads another span's bytes.
//
// It sits beside `family_emu_test` and not in it because of its launch shape:
// each of these entry points reduces a fixed block budget, so one call
// dispatches a few thousand blocks of a few hundred threads, and the engine
// pays one context switch per thread per barrier. Same comparison, different
// cost.
//
// The reference is `//backends/cpu` through the same seam. CPU only.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/emu_compare.h"
#include "tools/cuda_sim/emu/emu_kernels.h"

namespace {

using nanochat::ComputeType;
using nanochat::ReduceOp;
using nanochat::RowReduceParams;
using nanochat::SpanReduceParams;
using nanochat::test::emu::ExpectClose;
using nanochat::test::emu::Failures;
using nanochat::test::emu::Format;
using nanochat::test::emu::MakeInput;
using nanochat::test::emu::ToStorage;

// --- RowReduce --------------------------------------------------------------

const char* ReduceName(ReduceOp op) {
  switch (op) {
    case ReduceOp::kSumSq:
      return "kSumSq";
    case ReduceOp::kSum:
      return "kSum";
    case ReduceOp::kMax:
      return "kMax";
    case ReduceOp::kLogSumExp:
      return "kLogSumExp";
  }
  return "?";
}

void CheckRowReduce(ReduceOp op, int n_out, int count, std::int64_t stride,
                    std::int64_t offset) {
  RowReduceParams params;
  params.n_out = n_out;
  params.count = count;
  params.stride = stride;
  params.offset = offset;
  params.op = op;
  // The family's own indexing: segment `s` starts at `offset + s * count *
  // stride`, and element `j` of it is `stride` further on. The buffer states
  // exactly the range the last segment reads, so an index off the end is a read
  // the caller never made either.
  const std::int64_t dense = stride > 0 ? stride : 1;
  const std::int64_t total =
      offset + (n_out - 1) * count * dense + (count - 1) * dense + 1;
  const std::vector<ComputeType> a =
      ToStorage(MakeInput(static_cast<std::size_t>(total), 2.0f, 19));
  std::vector<float> ref(static_cast<std::size_t>(n_out), 0.0f);
  std::vector<float> emu(static_cast<std::size_t>(n_out), 0.0f);
  nanochat::kernels::RowReduce(params, a.data(), ref.data());
  nanochat::kernels::EmuRowReduce(params, a.data(), emu.data());
  ExpectClose(
      emu, ref,
      Format("row reduce %s n_out=%d count=%d stride=%lld offset=%lld",
             ReduceName(op), n_out, count, static_cast<long long>(stride),
             static_cast<long long>(offset)));
}

// --- SpanReduce -------------------------------------------------------------

void CheckSpanReduce(int spans, bool with_other) {
  std::vector<int> counts(static_cast<std::size_t>(spans));
  for (int s = 0; s < spans; ++s)
    counts[static_cast<std::size_t>(s)] = 1 + s % 7;

  std::vector<std::vector<ComputeType>> span_storage;
  std::vector<std::vector<ComputeType>> other_storage;
  std::vector<const ComputeType*> span_list;
  std::vector<const ComputeType*> other_list;
  for (int s = 0; s < spans; ++s) {
    const std::size_t n =
        static_cast<std::size_t>(counts[static_cast<std::size_t>(s)]);
    span_storage.push_back(ToStorage(MakeInput(n, 2.0f, 23 + s)));
    other_storage.push_back(ToStorage(MakeInput(n, 1.0f, 29 + s)));
    span_list.push_back(span_storage.back().data());
    other_list.push_back(other_storage.back().data());
  }

  SpanReduceParams params;
  params.num_spans = spans;
  params.counts = counts.data();
  params.scale = 0.5f;
  params.accumulate = false;

  std::vector<float> ref(1, 0.0f);
  std::vector<float> emu(1, 0.0f);
  nanochat::kernels::SpanReduce(params, span_list.data(),
                                with_other ? other_list.data() : nullptr,
                                ref.data());
  nanochat::kernels::EmuSpanReduce(params, span_list.data(),
                                   with_other ? other_list.data() : nullptr,
                                   emu.data());
  ExpectClose(emu, ref,
              Format("span reduce spans=%d %s", spans,
                     with_other ? "as a dot" : "as a sum"));

  // The accumulating form adds to what the caller left in the destination, and
  // the module global is reset by the previous call: a stale accumulator would
  // double this value.
  ref[0] = 0.75f;
  emu[0] = 0.75f;
  params.accumulate = true;
  nanochat::kernels::SpanReduce(params, span_list.data(), nullptr, ref.data());
  nanochat::kernels::EmuSpanReduce(params, span_list.data(), nullptr,
                                   emu.data());
  ExpectClose(emu, ref, Format("span reduce spans=%d accumulating", spans));
}

// --- GradNorm ---------------------------------------------------------------

void CheckGradNorm(int spans, float clip) {
  std::vector<int> counts(static_cast<std::size_t>(spans));
  for (int s = 0; s < spans; ++s)
    counts[static_cast<std::size_t>(s)] = 1 + s % 5;
  std::vector<std::vector<float>> storage;
  std::vector<const float*> grads;
  for (int s = 0; s < spans; ++s) {
    storage.push_back(
        MakeInput(static_cast<std::size_t>(counts[static_cast<std::size_t>(s)]),
                  2.0f, 31 + s));
    grads.push_back(storage.back().data());
  }
  float norm_ref = 0.0f;
  float scale_ref = 0.0f;
  float norm_emu = 0.0f;
  float scale_emu = 0.0f;
  // Twice, so the module accumulator's reset is part of the check: a second
  // call that kept the first call's sum reports a different norm.
  for (int pass = 0; pass < 2; ++pass) {
    nanochat::kernels::GradNorm(grads.data(), counts.data(), spans, clip,
                                &norm_ref, &scale_ref);
    nanochat::kernels::EmuGradNorm(grads.data(), counts.data(), spans, clip,
                                   &norm_emu, &scale_emu);
    ExpectClose(
        {norm_emu}, {norm_ref},
        Format("grad norm spans=%d clip=%.3g pass=%d", spans, clip, pass));
    ExpectClose({scale_emu}, {scale_ref},
                Format("grad norm scale spans=%d clip=%.3g pass=%d", spans,
                       clip, pass));
  }
}

// --- ScalarDot and SumFp32 --------------------------------------------------

void CheckScalarDot(int n, float scale, bool accumulate) {
  const std::vector<ComputeType> a = ToStorage(MakeInput(n, 2.0f, 41));
  const std::vector<ComputeType> b = ToStorage(MakeInput(n, 1.5f, 43));
  float ref = 0.25f;
  float emu = 0.25f;
  nanochat::kernels::ScalarDot(a.data(), b.data(), n, &ref, scale, accumulate);
  nanochat::kernels::EmuScalarDot(a.data(), b.data(), n, &emu, scale,
                                  accumulate);
  ExpectClose({emu}, {ref},
              Format("scalar dot n=%d scale=%.3g accumulate=%d", n, scale,
                     static_cast<int>(accumulate)));
}

void CheckSumFp32(int n, double scale, bool accumulate) {
  const std::vector<float> src =
      MakeInput(static_cast<std::size_t>(n), 3.0f, 47);
  float ref = 0.5f;
  float emu = 0.5f;
  nanochat::kernels::SumFp32(src.data(), n, &ref, scale, accumulate);
  nanochat::kernels::EmuSumFp32(src.data(), n, &emu, scale, accumulate);
  ExpectClose({emu}, {ref},
              Format("sum fp32 n=%d scale=%.3g accumulate=%d", n, scale,
                     static_cast<int>(accumulate)));
}

void RunCases() {
  for (ReduceOp op : {ReduceOp::kSumSq, ReduceOp::kSum, ReduceOp::kMax,
                      ReduceOp::kLogSumExp}) {
    CheckRowReduce(op, 3, 5, 1, 0);
    CheckRowReduce(op, 2, 4, 3, 1);
  }

  // Two spans and not one: a wrong `counts` index reads the other span's
  // bytes. The span count also sets the grid, because the family spreads a
  // fixed block budget over the chunk, so this is the smallest ragged list that
  // still makes the index a check.
  CheckSpanReduce(2, false);
  CheckSpanReduce(2, true);

  // One clip that bites and one pass pair, which is what makes the module
  // accumulator's reset part of the check.
  CheckGradNorm(2, 0.5f);

  CheckScalarDot(9, 0.5f, false);
  CheckScalarDot(9, 0.5f, true);

  CheckSumFp32(9, 0.125, false);
  CheckSumFp32(9, 0.125, true);
}

}  // namespace

int main() {
  nanochat::RequireSandboxOrDie("test");

  if (nanochat::test::emu::RunBothOrders(&RunCases) != 0) {
    std::printf("%d check(s) failed\n", Failures());
    return 1;
  }
  const nanochat::emu::LaunchStats& stats = nanochat::emu::Stats();
  std::printf("reduction emu: all checks passed (%lld launches)\n",
              static_cast<long long>(stats.launches));
  return 0;
}
