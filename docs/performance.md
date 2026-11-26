# Performance: measurement, the optimization loop, and the CPU backend

This document describes how to measure a performance gap in `nanochat.cpp`,
how to run the optimization loop that follows a measurement, and what the CPU
backend measured. The general method is in the `performance-investigation`
skill. [The profile-guided optimization
loop](#the-profile-guided-optimization-loop) is the loop. [CPU backend
performance](#cpu-backend-performance) is the CPU backend record.

The host is one WSL2 machine whose GPU is below `sm_75`, so the tree no longer
supports it and no device number here came from this host any more. A device
measurement needs a Turing GPU or newer, on this host or on another one. CUPTI
is not available under WSL2. Kernel counters need native Linux.

## Measure through the entry point

Run every timing through `tools/nanochat`. The entry point applies the sandbox
and submits the job to the single-GPU queue. Do not run a benchmark binary
directly.

- `tools/nanochat doctor` reports the revision, the toolchain, the device, the
  sandbox limits, and the queue state. Use it before a measurement.
- `tools/nanochat bench <name>` builds and submits one named benchmark under the
  `t3-bench` profile. The name is the one `tools/modal/app.py` spells, and the
  command states the build inputs the target needs, so an `sm_90a` or bf16-only
  arm is not a reader's problem. `bench all` runs every one the GPU takes.
  `--out DIR` keeps one document per binary, and `--merge PATH` joins them.
- `tools/nanochat bench -- <binary> ...` runs any binary under the `t3-bench`
  profile, for a measurement the registry does not name.
- `tools/nanochat profile [opts]` is the older spelling of that attention run.
  It takes the same controls and is an alias.

Record the revision, the build configuration, the precision, and the device
with each number. `tools/nanochat doctor` prints most of them.

## The measurement protocol

1. Confirm the device is idle (`tools/nanochat doctor`).
2. Warm up. Then time a batch with one synchronization at the end.
3. Report the best of several rounds for throughput. Report the median across
   runs for latency. State which statistic you report.
4. Do not set `CUDA_LAUNCH_BLOCKING` for timing.
5. Keep the before and after numbers with their configuration.

Every device benchmark of this tree times through
`backends/cuda/kernels/testing/bench_protocol.h`. The header states one window
of calls between one event pair, the flush of the second-level cache and the
measured cost of that flush, and the three statistics of one measurement. A
row states one of them, and the default is the minimum. A row of one benchmark
is therefore comparable with a row of another.

The same header decides whether a row is measured cold. `RowFlushPolicy` reads
the row's own roofline time. A call shorter than one quarter of a flush is
measured with the flush once before the window. A subtraction of two large
numbers would otherwise be the measurement. Every benchmark takes that
decision here, so one rule covers every row of the tree.

**One row, one number.** `AddTiming` writes the statistic the report carries.
The default is the minimum, which is the number a rate gate reads, and a run
states the median or both with `--statistic`. A row therefore costs one
number, and a report that compares two settings is twice as short as one that
stated the pair.

### The launch, barrier, and elementwise budget of one stage

The protocol above applied to a stage: before a campaign fuses an optimizer
stage into one kernel, it measures three things separately -- what the
dispatch costs, what an elementwise pass costs, and what the arithmetic it
displaces costs in a hand-written kernel. The Muon optimizer stage is the
worked example (`docs/kernels.md` [the GEMM: the warpgroup body and
cuBLAS](kernels.md#the-gemm-the-warpgroup-body-and-cublas) has the arithmetic
of the bet).

The recorded rows for this stage were measured on a GPU the tree no longer
supports, so they are removed. Measure them again on a supported GPU before
you cite a number. The commands and the shape are still correct:

```bash
tools/nanochat bench muon_bench -- --parts sync --json
tools/nanochat bench muon_bench -- --parts stage --sizes h100 --muon --json
tools/nanochat bench muon_bench -- --parts stage --sizes big --muon --json
```

**Dispatch.** Time an empty launch at one block, at the resident grid, and at
a full batched-GEMM grid. Then time a cooperative launch of the resident grid
and one cooperative grid barrier at two grid sizes. The conclusion from the
removed rows is that a launch of a full batched grid costs about one order of
magnitude more than a grid barrier. One fused iteration therefore removes
launch gaps that are a rounding error against the elementwise passes it also
removes. That is the measurement that decided where the rest of the effort
went.

**The elementwise passes, as a share of the step.** Three existing rows give
the share with no new kernel. `polar:<shape>:step` is the loop's fifteen
batched GEMMs alone, `muon:<shape>:step` at `ns=0` is the rest of the
optimizer phase, and `muon:<shape>:step` at `ns=5` is the whole step, so:

```text
loop                 = muon:step(ns=5) - muon:step(ns=0)
launch + elementwise = loop - polar:step
share of the step     = (launch + elementwise) / muon:step(ns=5)
```

The removed rows put the share above the 2 percent floor of the [the
cause](#the-cause) inequality at both profiles. The batched GEMM was therefore
written instead of stopping on a negative result.

**The pass savings, measured end to end.** The fusion folds three elementwise
passes into their neighbours and drops one buffer, which takes the stage
workspace from `2·total + 3·min_total` to `2·total + 2·min_total`. Compare the
`muon_fused:` row against the `muon:` row over the same buffers. The
conclusion from the removed rows is that the fused path loses to the shipped
multi-launch path at every large shape, and that the `ns=0` control row
carries the same loss. The loss is therefore the cost of one block size for
sixteen phases and not the cost of the folded passes, and the shipped path
stays.

**The hand GEMM, against cuBLAS.** The benchmark times the three products of
one iteration -- `A`, `A·A`, and `prod` -- as hand GEMM and as
`kernels::Gemm`, at the two groups the campaign reports. The removed rows show
the hand GEMM below the cuBLAS rate, by a small margin on the largest group
and a large one on the targeted group. The targeted group missed the 85
percent gate. The one group that met the gate met it because cuBLAS is weak
there, not because the hand kernel is fast. A rate gate against cuBLAS is
therefore a poor selector on its own. The end-to-end `muon_fused:` row against
the `muon:` row is the measurement that decides.

## The debugging interface

### The attention benchmark

`backends/cuda/kernels/attention_benchmark.cc` times `AttentionForward` and
`AttentionBackward` with CUDA events. The shapes are the `d8_s512` training
shape, a sliding-window variant, a grouped-query variant, the production
`SSSL` mixed-window pattern, and a head-dimension sweep.

The head-dimension sweep shows the redundancy in `OnlineSoftmaxTile` and
`SoftmaxGradTile`. The tile recomputes the query-key dot product for each
owned output dimension. The issued work grows with the square of the head
dimension. The necessary work grows with the head dimension.

A steeper exponent in the sweep confirms the redundancy. A flatter exponent
after a change confirms the fix. See the `roofline` reference in the skill.
The benchmark reports the rate against the necessary operation count. A
correct implementation approaches the device ceiling.

### Validate a candidate fix

Do not edit the shipped tile first. Build the candidate under `dev/kernels`
with the same seam signatures. Check it against
`backends/cuda/kernels/testing/sequence_ref.h`. Time it with
`backends/cuda/kernels/testing/bench_utils.h` at the same shapes. Promote it
into `device_utils.cuh` after the correctness check passes and the sweep
exponent flattens. The `summarize_times.py` script and the exponent snippet in
the skill produce the numbers.

### Add a benchmark

Follow `backends/cuda/kernels/README.md`. Use
`backends/cuda/kernels/testing/bench_utils.h` for the report and
`backends/cuda/kernels/testing/bench_protocol.h` for the timing:

- `BenchOptions` holds the warm-up, the iterations, the rounds, the JSON flag,
  the output path, and the statistic. Do not read those six controls in the
  benchmark. `ParseBenchOptions` reads them for a benchmark with no other flag.
  `ConsumeBenchOption` reads them one argument at a time in a benchmark that has
  flags of its own. `BenchUsage` prints the accepted set.
- `Harness::Time` runs the calls of one measurement. It takes the warm-up, the
  rounds, and the flush from `BenchOptions`, and it returns a `Timing`. A row
  whose call needs its own iteration count passes that count as the third
  argument.
- `RowFlushPolicy` decides whether one row is measured with the flush before
  every call or once before the window.
- `AddTiming` writes the rows of that measurement: the minimum under the row's
  name by default, or the median, or the pair. The caller states the row in
  full, so the family, the phase, and the traffic travel with it.
- `RowPolicy` chooses the flush policy of one row from its own traffic, and
  `MeasureRow` runs one measurement through `AddTiming`. A memory-bound family
  calls `MeasureRow` and states nothing else.
- `BenchReport::Add` collects a row.
- `BenchReport::SetRowIdentity` states the family and the phase that every later
  row inherits. State a family the model states, or the kernel's own.
- `BenchReport::UseDevicePeak` states the two denominators of every row: the
  running GPU's declared rate at a precision, and its declared peak bandwidth.
  One call, and no benchmark names a device or a table.
- `BenchReport::SetPeakFlops` and `SetPeakBandwidth` state a denominator by
  hand, for a GPU the table does not hold.
- `BenchReport::Print` prints a table. It writes JSON to `options.out` when
  set.
- A memory-bound family states `row.bytes` and no rate. The report then writes
  the row's byte rate and its share of the memory peak. A row of a row kernel
  and a row of the attention tile then answer the same question about two limits
  of the roofline.

Build the target as a `cuda_binary` next to the code it measures. Do not add a
benchmark to the `all` test suite.

### Machine-readable output

`BenchReport` in `nanochat/bench.h` is the one writer of the
`nanochat.bench.v3` schema:

```json
{
  "schema": "nanochat.bench.v3",
  "device": "h100",
  "precision": "bf16",
  "peak_flops": 989000000000000.0,
  "peak_bandwidth": 3350000000000.0,
  "rows": [
    {"name": "attention_fwd:d8_s512", "family": "attention", "phase": "forward",
     "precision": "bf16", "shape": "B=8 T=512 H=4 KV=4 D=128 wl=-1",
     "ms": 12.3, "gflops": 45.6, "work_ratio": 2.0, "mfu": 0.33},
    {"name": "rms_norm:r=4096:d=768", "family": "rms_norm", "phase": "forward",
     "precision": "bf16", "shape": "R=4096 D=768", "ms": 0.0621, "gflops": 0.0,
     "work_ratio": 0.0, "mfu": 0.0, "bytes": 12632064.0,
     "memory_share": 0.0607}
  ]
}
```

`gflops` is the rate against the necessary operation count. `work_ratio` is
the issued work over the necessary work. `device`, `precision`, `peak_flops`,
and `peak_bandwidth` appear only when the report states them, and `mfu` is the
row's `gflops` over that `peak_flops`, clamped to `[0, 1]`. The share belongs
to the precision the report names, so a bf16 run divides by the tensor-core
rate and an fp32 run by the CUDA-core rate ([precision.md](precision.md)). A
row that issues no arithmetic states `0`, and the table prints `-` for it.

`bytes` and `memory_share` are the other limit of the roofline. A row states
the traffic of one measured call in `bytes`, and the report writes the traffic
over its `peak_bandwidth` as `memory_share`, clamped as `mfu` is. A row that
states no traffic omits both keys, so a compute-bound report reads as it did
before these two keys existed. The share of a memory-bound family was a
console number before these keys, and one benchmark drew it from the device
table itself. It is now a field of the row, so a reader of the document takes
it and needs no rate.

One header writes the document for every benchmark. A device benchmark reaches
it through `backends/cuda/kernels/testing/bench_utils.h`, and the forward-only
harness benchmark `src/eval_bench_command.cc` reaches it directly and times
with a steady clock, so that target links no CUDA runtime. A benchmark adds
rows. Where its report carries a field that is not a row, the benchmark adds
one extra top-level field with `SetExtra`. It does not format JSON itself.

In the table, the denominators stand above the header as one comment line. The
`GB/s` column appears only when a row states its traffic. The `MFU` and `mem`
columns appear only when a row reports that share. A benchmark that states no
peak prints the three-column table of the earlier reports. Feed the file to
the skill's `summarize_times.py`.

The four identity keys join a measured row to a predicted one: `family`,
`phase`, `precision`, and `shape`. The model names the family and the phase,
and the benchmark names the same family and adds the shape
([performance-model.md](performance-model.md) [the numbers a benchmark
reports](performance-model.md#the-numbers-a-benchmark-reports)). Both sides
state `ms` in milliseconds and both state `work_ratio`, so a predicted row and
a measured row compare field by field with no conversion step:

```bash
tools/nanochat roofline --device h100 --json > roof.json
tools/nanochat profile --json --out bench.json
tools/nanochat attain --bench bench.json --roofline roof.json
```

`attain` prints the fraction of the bound each family reached, the binding
limit, and the gap. Its output is the attainment record of
performance-model.md [the attainment
record](performance-model.md#the-attainment-record).

**A family is a join key, so a pair joins only work both sides state.** A
per-kernel benchmark states the kernel it times. One model row can cover
several kernels: `norms_and_pointwise` prices the norms, the pointwise steps,
the QkPrep, and the value gate in one traffic count. No single-kernel row
states that count, so each reads `no bound row`. A kernel renamed to the
aggregate would read the whole step against one pass, a fraction far above
1.0.

`grad_norm` and `decode` join nothing for the same reason: the model states no
clip row, and it prices a decode step with `EstimateDecodeFlops` and not with
a row. A family that matches no model row is reported unjoined.

**An aggregate row is compared against the sum of its members.** `AGGREGATES`
in `python/nanochat_cpp/attain.py` states the member families of an aggregate
row, and `attain` sums their rows of the same phase and precision. The sum is
the aggregate's own unit, so one bound meets one measurement. A group states a
fraction only when every member is present once and the summed traffic is the
bound's traffic within one percent. Otherwise it states the member that is
missing, or how far the traffic falls short, and it states no fraction.

## The step record

One record shape holds a step, and every stage writes it. `LogRecord` is that
shape: the step number, the loss, the learning rate, the gradient norm, the
tokens a second, and the utilization beside it.

`mfu` divides the model arithmetic by the declared peak. The optimizer's rate is
reported beside it and never added to it, so a fused Muon step cannot inflate
the number a reader compares against a bound.

The time fields are one step split by phase: `step_ms` is the training time,
and it holds the data fetch, the forward, the backward, the sync, and the
optimizer. `eval_ms` sits outside it, so a periodic evaluation does not distort
the throughput of a step. A phase reads zero when it did not run on that step,
which is how a reader tells a step that ran no data fetch from one that took no
time to fetch.

`Logger` writes the record: to a file when it is given a path, and to standard
output when it is not.

## Root-cause checklist

Split the step before you choose a fix:

- Attention forward and backward
  (`backends/cuda/kernels/attention_benchmark.cc`).
- Memory access in the attention tile: uncoalesced key/value loads, a serial
  dot product, and no key/value reuse across query rows.
- Backward key/value atomics, especially in grouped-query attention.
- GEMM (cuBLAS). Confirm the rate. Do not assume it.
- QkPrep, Pointwise, Classifier, and Embedding.
- The optimizer and the global-norm clip.
- Launch overhead and the backward `Memset` of the query/key/value gradients.
- Host-side gaps: data loading, logging, checkpointing, and evaluation.

Benchmarks to use, one per family and one file per family: the per-family
`<family>_benchmark` binaries of `backends/cuda/kernels/`
(`rms_norm_benchmark`, `pointwise_benchmark`, `grad_norm_benchmark`,
`attention_benchmark`, `muon_benchmark`, `gemm_benchmark`), the prototype row
sets under `dev/kernels/` (`qk_prep_bench`, `decode_fused_bench`,
`wgmma_bench`), and `nanochat_cli eval_bench`. `tools/nanochat bench` names
each of them.

The checklist orders the parts by hand. For the loop that measures the split
from a device trace and lands the two largest items, read
[performance.md](performance.md). The loop writes
its artifacts under `profiles/`, which git ignores: a trace is a measurement
of one host on one day, and it is hundreds of megabytes.

## Profiling limits

CUPTI does not initialize under WSL2. `torch.profiler`, Nsight Systems, and
Nsight Compute cannot attribute device time on this host. The reference
profile report (`profiles/d8_s512/PROFILE_REPORT.md`) contains host operator
time only.

Use the CUDA event benchmarks for device time. Profile on native Linux for
occupancy, bandwidth, and warp stall reasons. Record the revision.

## Eval GEMM attribution

A measured eval gap shows one dominant cause. The workload is d12, `B=16`,
`T=1024`, and fp32. The reference is PyTorch nanochat.

| Part | PyTorch | nanochat.cpp | Delta |
|---|---|---|---|
| lm_head GEMM | 92.9 ms | 229.1 ms | +136.2 ms |
| Classifier softcap and cross-entropy | 61.2 ms | 18.5 ms | -42.7 ms |
| Full forward | 686.6 ms | 882.7 ms | +196.1 ms |

The language-model head GEMM was the cause. The shape is `M=16384`, `N=32768`,
and `K=768`.

`cublasGemmStridedBatchedEx` with `CUBLAS_GEMM_DEFAULT` reached 3.6 TFLOP/s.
`cublasSgemm` reached 8.8 TFLOP/s. The two calls take the same operands and
the same flags.

`backends/cuda/gemm.cu` now uses `cublasSgemm` for a single fp32 GEMM. The
full forward dropped to 679 ms. The reference is 687 ms. Reproduce the numbers
with `nanochat_cli eval_bench`:

```bash
tools/nanochat build --config=cuda //src:nanochat_cli
tools/nanochat bench -- bazel-bin/src/nanochat_cli eval_bench --batch 16 --seq 1024 \
  --layers 12 --heads 6 --kv-heads 6 --hidden 768 \
  --vocab 32768 --padded-vocab 32768
```

## Baselines

Keep a committed baseline of the `nanochat.bench.v3` output for the production
shape. Then a regression is visible without a new measurement. Update the
baseline only with the revision and the configuration that produced it. The
merge-gate benchmark is one `tools/nanochat bench attention_bench --json` run
at a wave boundary.

Every named benchmark has an entry. The attention one is `attention_tile`,
which states the tile beside the cuBLAS baseline, and `attention_ladder`
states the floor diagnostics. `muon_stage_and_sync` states both parts of the
optimizer step in one document. `gemm_wgmma_production` and
`gemm_wgmma_measurement` state the hand body against cuBLAS. `pointwise_bf16`,
`rms_norm_bf16`, `grad_norm_bf16`, `qk_prep_bf16`, and `decode_bf16` state the
four families below the ridge point, the fusion boundary, and the batch-1
decode step. Each names the command that produced it, so a reader runs it
again instead of trusting a number.

---

## The profile-guided optimization loop


One stage runs on one GPU, one iteration produces a pair of measurements, and
the pair decides the next guess. The Python surface owns `pgo.py` and the
Modal functions, the Harness owns the stage loggers, and the architect owns
this document and the skill.

This document specifies a loop that measures one stage on one GPU, reads a
CUDA activity trace, and lands the two largest optimizations that the trace
supports.

### Goal

Two facts start the loop. Before the gradient norm moved to the device, the
GPU was idle for 81 percent of a base step on the H100, so that step was not
arithmetic bound. The record is `profiles/h100-base-20step/REPORT.md`, a local
artifact. CUPTI does not initialise on the local GPU under WSL2 and it does
initialise in the Modal container, so the trace must come from the container
(performance.md [the scheduling graph](#the-scheduling-graph)).

Read performance.md for the measurement protocol and the
root-cause checklist. Read [post-training.md](post-training.md)
for the two Modal legs and the two gates of [post-training.md](post-training.md#the-scale-up-of-that-chain).

One command runs one loop for one target. A target is a stage and a device:
the stage is `base`, `sft`, `rl`, or `eval`, and the device is `h100` or `t4`.
One run uses one GPU on Modal.

The loop does five things. It runs the stage for 50 steps or 3 minutes,
whichever ends first, and it collects a Nsight Systems trace of that run. It
exports the trace to Chrome trace JSON and analyzes it. It names the two
optimizations with the largest measured ceiling, implements both, and measures
the pair. It repeats.

The pair must account for at least 5 percent of the step time, or 5 percent of
the throughput, together. One idea of the pair may be smaller than the bar.
The loop stops at the iteration cap, or when the best remaining pair falls
below the bar.

### What the tree holds today

| Part | Path | State |
|---|---|---|
| One H100 base trace, traced and analyzed | `profiles/h100-base-20step/` | A local artifact, and git ignores it. 20 steps, 190317 device operations |
| The same trace after the gradient-norm fix | `profiles/h100-base-after-gradnorm/` | A local artifact. The step falls from 76.9 to 36.6 ms of device time, and 25.4 ms of the remaining device time is 7,190 tiny GEMM launches |
| One measured base step at the reference shape | `profiles/h100-big-ref/`, and the `train_h100_big` entry of [baselines.json](baselines.json) | Measured. 180.37 ms per step against a 64.09 ms bound, so the fraction is 0.355. No trace yet, so the gap is not split |
| The analyzer that produced it | `.agents/skills/pgo/scripts/summarize_trace.py` | The standalone form. `nanochat_cpp.pgo analyze` is the tested form |
| The Modal function that produced it | `tools/modal/app.py`, `profile_h100` | Done for `base` on `h100` only |
| The uniform step record | `include/nanochat/logger.h`, `LogRecord` | Done. `step_ms`, `mfu`, `forward_ms`, `backward_ms`, `optim_ms`, `sync_ms`, `data_ms` |
| The predicted step time | `tools/nanochat roofline` | Done. CPU only, no queue |
| The stage loggers | `src/sft_command.cc`, `src/rl_worker_command.cc` | **Gap.** Both print free text, so only `base` writes `metrics.jsonl` |
| The deterministic loop | `python/nanochat_cpp/pgo.py`, `python/tests/pgo_test.py` | Done. Five commands, five schemas, 29 T0 tests |
| The stage-generic tracer and measurer | `tools/modal/app.py`, `profile_stage` and `measure_stage` | Done. Four stages, both devices, the 180 second cap, one driver |
| The procedure | `.agents/skills/pgo/` | Done. `SKILL.md`, three references, four wrappers, one wrapper test |
| The entry point | `tools/nanochat pgo` | Done. A forwarder, so the loop obeys the one-command rule |
| A Bazel disk cache for the image | `.bazelrc`, `tools/modal/app.py` | **Landed as a run-time cache.** The image holds no build, and each container builds once against `NANOCHAT_BAZEL_CACHE` on the `nanochat-build-cache` Volume. [the traps this work already hit](#the-traps-this-work-already-hit) records why the image cannot hold it |

#### The traps this work already hit

| Trap | Fact |
|---|---|
| A bare `--` before the application | Version 2023.4.4 reads it as an empty long option and rejects the whole line as ambiguous. Put the application directly after the options |
| `--duration` | Absent in 2023.4.4. Enforce the 3 minute cap from the host and accept a non-zero exit that still wrote a trace |
| `cublas_api_sum` | Not a report name in 2023.4.4, and the database holds no cuBLAS table. A host question needs `--sample=cpu --backtrace=fp` |
| The profiler itself | It adds about 28 percent to the step time. Score on the untraced run only |
| `add_local_dir` | It hashes the tree, so each patch invalidates the image. A disk cache Volume is required for this loop to be affordable |
| CUPTI on the local GPU | Not available under WSL2. Every trace comes from the container |
| A Volume inside an image build | Modal attaches a Volume to a function, not to an image, so `--disk_cache` cannot reach a build inside an image. Row PGO.5 is therefore a run-time cache and not an image cache, and the build moved to the container for that reason |
| `--sample` in 2023.4.4 | Valid, and it needs `--backtrace` to name a function. The default trace takes no sample |
| A stage that needs a warm start | `sft`, `rl`, and `eval` run here on a fresh model. The trace measures a throughput, and the shapes do not change |

### The loop

#### The phases

| Phase | Command | Artifact |
|---|---|---|
| 0 baseline | `tools/nanochat pgo measure --stage base --device h100 --point before` | `before/measurement.json` |
| 1 trace | `tools/nanochat pgo trace --stage base --device h100` | `before/trace/` |
| 2 analyze | `tools/nanochat pgo analyze --stage base --device h100` | `before/analysis.json`, `before/chrome.json` |
| 3 rank | the `pgo-analyst` subagent reads `analysis.json` and the source | `ideas.json`, exactly two ideas |
| 4 implement | two `pgo-implementer` subagents, one worktree each, or one when the file sets overlap | `idea-K/patch.diff`, `evidence.json` |
| 5 verify | one `pgo-verifier` on the patch, then the combined gate on the merged tree | `gate.json` |
| 6 apply and measure | apply both patches, then `measure --point after` | `after/measurement.json` |
| 7 compare and record | `tools/nanochat pgo compare --stage base --device h100` | `verdict.json`, `loop.json` |

`tools/nanochat pgo status --stage S --device D` prints the phase the loop
needs next, so an interrupted session resumes in one command. The `pgo` rows
forward to `python -m nanochat_cpp.pgo`, and the skill's four wrappers forward
there too. `pgo trace` runs `modal run tools/modal/app.py::profile_stage`, and
`pgo measure` runs `::measure_stage`; each one then copies the artifacts home
with `modal volume get`.

The orchestrator runs phases 0, 1, 2, 6, and 7 as scripts, so a number in the
state file never comes from a language model. Phases 3, 4, and 5 are the three
agent roles of [the scheduling graph](#the-scheduling-graph).

#### The measurement protocol of the loop

The trace window and the scored window are different, on purpose:

- **The trace** runs 50 steps or 180 seconds, whichever ends first. Fifty steps
  is enough to find the structure, and a short trace keeps the profiler cost and
  the Modal bill small.
- **The scored run** uses the full 180 seconds of budget, untraced, with no
  profiler. Fifty steps is about 20 seconds here, and its median is noise.

The step median is the median of the steady window: the driver's first two
steps and its last one stay out, because they carry start-up and the
checkpoint write.

Two runs per measurement point. Take the minimum, because interference only
ever slows a run. The pair wins only when both conditions hold:

1. the gain is at least 5 percent on `step_ms` or on `tokens/s`;
2. the two runs before and the two runs after do not overlap.

Condition 2 is not decoration. The measured steady steps of the reference run
spread from 0.397 to 0.443 seconds, which is 11 percent, and the decision bar
is 5 percent. A single run cannot carry a 5 percent decision.

#### The pair goes in together

The loop applies both ideas as one change and measures once. It does not
measure one idea at a time, so the verdict is the verdict of the pair.

This has three consequences. They are the price of the shorter loop, and each
one has a rule:

- **A regression names no culprit.** The loop reverts both patches, records the
  pair in `loop.json.rejected` with the measured number, and takes the next two
  candidates. It does not split the pair to find the culprit.
- **The two patches must merge.** The analyst states the file set of each idea.
  When the two sets intersect, one implementer writes both ideas as one patch in
  one worktree, and the loop loses nothing but wall clock.
- **The gate reads the merged tree.** The correctness check of [the per-stage contract](#the-per-stage-contract) runs
  once, on the tree that carries both patches, and its numbers compare against
  the `before` run.

#### The ranking and the stop rule

The analyzer emits a signature table with a ceiling for each signature. The
ceiling is the share of the step time that the signature owns, measured from
the trace:

| Signature | Idea shape | Ceiling |
|---|---|---|
| `host_own_code` at a named function | move the work to the device | that host time divided by the step |
| `launches_under_3us` | fuse the pointwise chain, or batch the GEMM | launch host time plus the removed kernel time |
| `blocking_dtoh_scalars` | keep the value on the device | the sum of the drain windows |
| `dtoh_bytes_per_parameter` | reduce on the device | the copy time plus the stall it induces |
| `tiny_gemm_tile` | retile, or one batched call | device time times the efficiency gap |
| `idle_without_host_signature` | none. The trace cannot see it | zero, and the next iteration adds `--sample=cpu` |

The ranking rule:

1. Sort the signatures by ceiling, largest first, and drop any that a previous
   iteration already rejected.
2. Take the top two. Their **pair ceiling** is the sum, clamped to 0.9, because
   no pair of ideas removes a whole step. The measurement decides the rest.
3. Proceed when the pair ceiling is at least 5 percent. An individual ceiling
   may be smaller.

A signature that no idea answers never takes a slot. `idle_unexplained` is the
device time that no stall accounts for, so the next trace must sample the CPU.
`pgo.py` keeps it in the table, reports it as unactionable, and leaves it out
of the ranking.

The ceilings are not additive in truth. They are an upper bound, and the
measurement decides. The loop therefore records both numbers, the predicted
pair ceiling and the measured gain, so a reader sees how good the forecast
was.

The loop stops when any of these is true:

- `iteration == max_iterations`;
- the best remaining pair ceiling is below 5 percent;
- two consecutive iterations each gained less than 5 percent.

### The artifact contract

One target is one folder directly under the root, and its name carries the
shape, the stage, and the device. The name is one path component, such as
`nanochat-d20-base-h100`, so a path tells a reader which model it measures.
The `--name` option sets it, and `<stage>-<device>` is the default.

```
profiles/pgo/<name>/
  loop.json                     the state: metric history, rejected ideas, spend
  RESULT.md                     the status page: the last number, the history,
                                the command, and the longest kernels
  iter-01/
    before/measurement.json     two untraced runs
    before/trace/               base.nsys-rep, timeline CSVs, sums
    before/analysis.json        the signature table with ceilings
    before/chrome.json          the Chrome trace, for Perfetto
    ideas.json                  the pair, with files and ceilings
    idea-1/{patch.diff,evidence.json}
    idea-2/{patch.diff,evidence.json}
    gate.json                   the combined correctness gate
    after/measurement.json      two untraced runs
    verdict.json                kept or reverted, with the noise check
    DECISION.md                 one page: the pair, the numbers, the gate
  REPORT.md                     every iteration, both metrics, one table
```

| Produced by | Path | Consumed by |
|---|---|---|
| `pgo measure` | `measurement.json` | `pgo compare`, the analyst |
| `profile_stage` | `trace/` | `pgo analyze` |
| `pgo analyze` | `analysis.json` | the analyst, `pgo compare` |
| the analyst | `ideas.json` | both implementers, the verifier |
| an implementer | `patch.diff`, `evidence.json` | the verifier, the orchestrator |
| the verifier and the gate | `gate.json` | `pgo compare` |
| `pgo compare` | `verdict.json` | `pgo record` |
| `pgo record` | `loop.json` | the next iteration, and the next session |

#### Retention

A trace is hundreds of megabytes, and it describes one host on one day. Keep
the argument and drop the trace. The record is a few kilobytes, and it is what
the next session reads.

- Keep every iteration's `loop.json`, `REPORT.md`, `DECISION.md`, `ideas.json`,
  `gate.json`, `verdict.json`, `measurement.json`, and `analysis.json`. Never
  delete a record.
- Keep the trace of the two latest iterations of a target. Delete the trace of
  an older iteration: the `before/trace/` and `after/trace/` directories, and
  `before/chrome.json`.
- Delete a target that no report cites.

This command keeps the two latest iterations of one target and deletes the
traces of the others:

```bash
cd profiles/pgo/<target>
ls -d iter-* | sort | head -n -2 |
  xargs -r -I{} rm -rf {}/before/trace {}/before/chrome.json {}/after/trace
```

The Chrome trace is the largest file: `iter-01` of `nanochat-d8-base-h100`
held 150 MB in `before/chrome.json`. The directory `profiles/` held 915 MB in
three targets. The budget for the whole directory is 2 GB. Run the command
when the directory passes that budget, or when a campaign closes.

The schemas carry a version, and the tests read them:

```json
{"schema": "nanochat.pgo.analysis.v1", "stage": "base", "device": "h100",
 "steps": 50, "wall_ms": 21800.0, "gpu_idle_percent": 81.3,
 "step": {"wall_ms": 436.4, "device_busy_ms": 81.8, "driver_calls": 16178,
          "host_in_cuda_api_ms": 103.6, "host_own_code_ms": 187.9},
 "signatures": [{"id": "host_own_code", "evidence": {"stalls_ms": [51.5, 41.6]},
                 "ceiling": 0.58, "hint": "src/ops.cc:1344"}]}
```

```json
{"schema": "nanochat.pgo.ideas.v1", "iteration": 1, "pair_ceiling": 0.70,
 "ideas": [{"id": "pgo-1", "title": "reduce the gradient norm on the device",
            "signature": "host_own_code", "ceiling": 0.58,
            "files": ["src/ops.cc"],
            "mechanism": "the bf16 branch stages every span to the host",
            "numeric_tolerance": "loss and grad_norm within 1e-4 relative",
            "test_plan": ["//src:optim_test"], "risk": "reduction order"}]}
```

```json
{"schema": "nanochat.pgo.loop.v1",
 "target": {"stage": "base", "device": "h100"},
 "budget": {"trace_steps": 50, "seconds": 180, "measure_runs": 2},
 "threshold": 0.05, "max_iterations": 5, "iteration": 2,
 "baseline": {"step_ms": 0.322, "tokens_per_second": 12700, "mfu": 0.0032},
 "history": [{"iteration": 1, "pair": ["pgo-1", "pgo-2"], "pair_ceiling": 0.70,
              "before": {"step_ms": 0.322}, "after": {"step_ms": 0.114},
              "gain": 0.646, "mfu_after": 0.009, "verdict": "kept"}],
 "rejected": [{"id": "pgo-9", "pair_ceiling": 0.003, "why": "below the bar"}]}
```

### The scheduling graph

```
        measure, two runs ---+
                             +--> trace --> analyze --> rank (the analyst)
        roofline, CPU only --+                             |
                                                          v  ideas.json
                          +-------------------------------+-----------------+
                          v                                                 v
                 impl-1, worktree A                            impl-2, worktree B
                          | patch.diff                                      | patch.diff
                          v                                                 v
                      verify-1                                          verify-2
                          +-------------------------------+-----------------+
                                                          v
                                         merge both, then the combined gate
                                                          v
                                          measure, two runs, then verdict
                                                          v
                                                      loop.json
```

| Role | Kind | Writes | Returns |
|---|---|---|---|
| orchestrator | the main agent | the working tree, `loop.json` | the decision, and the report |
| `pgo-analyst` | `bg_delegate`, inspect only | nothing | `ideas.json`, with exactly two ideas and their file sets |
| `pgo-implementer` | `subagent`, one per idea, `worktree: true` | its own worktree only | `patch.diff`, `evidence.json` |
| `pgo-verifier` | `bg_delegate`, inspect only | nothing | `gate.json` for the patch, and for the merged tree |

The rules that keep the graph safe in this repository:

- An implementer never touches a GPU and never calls Modal. It builds its
  worktree and runs the T0 tier. Measurement stays in the orchestrator, so the
  loop keeps the single-GPU discipline of `AGENTS.md` [the scheduling graph](#the-scheduling-graph).

  It never edits a frozen header, `MODULE.bazel`, `.bazelrc`, or another
  workstream's directory. A patch that needs one comes back rejected.
- One writer per worktree, per `AGENTS.md` [what the tree holds today](#what-the-tree-holds-today). Two implementers run in
  parallel only when the analyst's file sets do not intersect.
- The two verifiers run in parallel on the two patches. The combined gate is
  one run, in the orchestrator, because it reads the merged tree.
- No role commits. The orchestrator applies the patches to the working tree and
  asks the operator before a commit.

### The per-stage contract

| Stage | Launch | Scored metric | Correctness gate |
|---|---|---|---|
| `base` | `pipeline.stage_base`, `base_steps=50` | `step_ms`, `tokens/s`, MFU | loss trace and `grad_norm` within tolerance, `//tests:oracle_cuda_test` |
| `sft` | `sft.run(num_iterations=50)` | `step_ms`, `tokens/s`, MFU | loss trace, `//tests:sft_parity_test` |
| `rl` | `rl.run(steps=50)` | `rollout_ms`, `optim_ms`, `tokens/s`; MFU of the optimizer phase, named as such | mean reward and loss, `//tests:oracle_cuda_test` |
| `eval` | `pipeline.stage_eval`, in process | `samples/s` and `tokens/s`. No MFU, because no training | `bpb_base` and `bpb_rl` within tolerance |

Two stages need words. `rl` mixes a Python rollout with device work in a
worker, so its trace needs `--sample=cpu` and its MFU describes one phase
only. `eval` has no MFU at all, so the 5 percent bar applies to `samples/s`
and the report must say so.

The gate is a tolerance, not an equality, because two of the likely ideas
change a reduction order. The idea record states its tolerance before the
patch exists. A change that cannot state a tolerance is not an optimization,
and it does not enter the loop.

### The measurement

The first trace gives the forecast the loop must beat. One steady base step on
the H100, traced:

| Fact | Value |
|---|---|
| Wall time of one step, traced | 436.4 ms |
| Wall time of one step, untraced | 322 ms, from the engine's own record |
| Device busy | 81.8 ms, 18.7 percent |
| Driver calls | 16178 |
| Host inside a CUDA call | 103.6 ms |
| Host in its own code | 187.9 ms |
| Device to host bytes | 374 MB |
| Kernels shorter than 3 us | 94049 of 190317 in the whole trace |

The analyzer reports this signature table for that step, and
`docs/performance.md` [The profile-guided optimization
loop](#the-profile-guided-optimization-loop), [reproduction](#reproduction)
records the command that writes it again:

| Signature | Ceiling |
|---|---|
| `host_own_code` | 0.4306 |
| `driver_call_overhead` | 0.2374 |
| `dtoh_bytes` | 0.0996 |
| `blocking_dtoh_scalars` | 0.0958 |
| `idle_unexplained` | 0.0890 |

The pair ceiling is 0.668, so the loop proceeds. The pair is the host side of
the step twice over: the code the host runs while the device waits, and the
driver calls it sits inside. Those two are disjoint, so their ceilings add.

The first idea of that pair has landed: commit `8b71b0c` moved the gradient
norm to `kernels::GradNorm`, so the 374 MB of host staging per step left the
tree. The second idea the loop took from the same trace is the per-layer
blocking scalar read, and it stays open. Iteration 2 of this target needs a
fresh trace of the current tree, because the signature table has moved.

### The first iteration, measured

The loop ran on `base` on the H100 with a cap of one iteration. The tree
before the iteration measured 69.18 ms per step, 59209 tokens per second, and
1.4845 percent MFU.

The trace put the host side of the step first: `driver_call_overhead` 0.3241,
`blocking_dtoh_scalars` 0.3197, `host_own_code` 0.2726, and `tiny_gemm_tile`
0.2172. The pair held two ideas:

1. one staged read per scalar array per pass, in `src/model.cc`, replacing 32
   synchronous copies per step with two;
2. one batched GEMM per head in the grouped-query attention backward, in
   `backends/cuda/kernels/attention.cu`, replacing 2048 launches per step with a
   call per head.

The measurement returned 42.90 ms per step, 95496 tokens per second, and
2.3512 percent MFU. The gain was 38.0 percent of the step and 58.4 percent of
the MFU. The two points of the comparison do not overlap. Idea 1 alone
measured 64.76 ms and 1.5704 percent, which is 6.4 percent of the step.

Two things about the tree came out of the iteration and belong in the plan.

The first is the noise floor of the correctness gate. Two runs of the
unchanged tree differ by 9.1e-4 relative on the loss over 200 steps. The
cublasLt plan cache picks its algorithm by timing, so the reduction
order follows the run. A declared tolerance of 1e-4 therefore sits below the
tree's own spread, and it fails for every patch. The gate now compares against
the measured floor, which `references/gates.md` of the skill records.

The second is the cost of the profiler. It was 28 percent of an older 322 ms
step, and it was 1.7 times a 69 ms step. The step issues about 16000 driver
calls either way, and each call costs about 3 microseconds to instrument. The
overhead therefore follows the call count, so a faster step carries a larger
multiple. Nothing in the loop compares a traced millisecond with a measured
one, which is why [the measurement protocol in the profile-guided optimization
loop](#the-measurement-protocol-of-the-loop)
holds.

`iter-01/ideas.json` records the candidate the pair did not take. Both
`ops::SmearForward` and `ops::SmearBackward` run on the host and stage the
whole activation. They own the 25 ms stall of the trace, and their ceiling is
0.2726. A device path needs a new seam entry or a new `PointwiseOp` code. Such
a change edits `include/nanochat/kernels.h`, a frozen header, so the architect
must approve it before iteration 2 takes it. [kernels.md](kernels.md) [the two
kernel designs](kernels.md#two-kernel-designs-and-what-landed) carries the
related design, which removes the two per-layer scalar readbacks without
touching the Smear path.

### Cost and wall clock

| Item | Per iteration |
|---|---|
| Trace run | one container, 180 seconds of budget, about 3 minutes wall |
| Measure runs | two containers, about 3 minutes each |
| GPU time | about 9 to 12 minutes on one H100 SXM, about 1.2 US dollars |
| Build | dominated by the image rebuild until row PGO.5 lands |
| Agent work | one analyst, two implementers, two verifiers, one gate |

Five iterations cost about six dollars of GPU time and one working day of
agent time. The build cost, not the GPU cost, is the reason row 5 is a
prerequisite.

### Non-goals

- Attribution between two ideas of one pair.
- A search over hyperparameters, batch sizes, or model shapes. The job file, the
  corpus, the seed, and the shape stay fixed across iterations, so the numbers
  stay comparable.
- Multi-device targets. One GPU, one stage, one Modal container.
- Local GPU measurement. CUPTI does not work there.
- Automatic commits. The loop stops at a reviewed working tree.
- A scheduler for several loops at once. Two loops for two targets may run in
  parallel on Modal, and that is all this document allows.

## CPU backend performance


### The measured baseline

This document records a baseline for base training on the CPU. The baseline
compares the PyTorch nanochat reference with the `nanochat.cpp` CPU backend.
Use this baseline to measure a future change to the CPU backend.

The CPU backend in `backends/cpu/kernels.cc` started as a correctness
reference. Phases 1 to 3 of this document added a blocked and
threaded GEMM. They also vectorized the optimizer and the elementwise
families. The scalar baseline and the promoted baseline are both below.

#### Host and configuration

- Host: 12 vCPU under WSL2, 7.8 GiB RAM. The GPU is not used.
- Sandbox profile: `train` (800% CPU, 8 cores, 6 GiB).
- Model: depth 4, dimension 256, 2 heads, 2 key/value heads, head dimension 128.
- Context length: 512. Window pattern: `L` (full attention).
- Device batch: 2. Total batch: 1024. Gradient accumulation: 1.
- Steps: 10. Warmup: 1. Evaluation, sampling, and saving disabled.
- Parameter count: 36,700,242. Estimated operations per token: 7.195896e7.
- Training tokens per run: 10,240.

#### Procedure

1. Start from the PyTorch reference directory.

   ```bash
   cd ~/repos/nanochat
   ```

2. Set the environment for the PyTorch reference.

   ```bash
   export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
   export TORCH_COMPILE_DISABLE=1 NANOCHAT_DTYPE=float32
   export WANDB_RUN=dummy WANDB_MODE=disabled
   ```

3. Run the PyTorch reference on the CPU. The sandbox wrapper supplies the
   resource limits.

   ```bash
   ~/repos/nanochat.cpp/tools/nanochat run train -- \
     bash -c 'export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; \
     exec .venv/bin/python -m scripts.base_train --device-type=cpu \
       --depth=4 --max-seq-len=512 --window-pattern=L \
       --device-batch-size=2 --total-batch-size=1024 --num-iterations=10 \
       --warmup-steps=1 --eval-every=-1 --core-metric-every=-1 \
       --sample-every=-1 --save-every=-1 --run=dummy --model-tag=cpu_bench_torch'
   ```

4. Run the `nanochat.cpp` CPU backend. Build `//src:nanochat_cli` and run the
   binary under the sandbox. Derive the model shape and the horizon with
   `nanochat_cpp.plan` ([python.md](python.md) [planning layer](python.md#planning-layer)).

   ```bash
   cd ~/repos/nanochat.cpp
   tools/nanochat build //src:nanochat_cli
   tools/nanochat run train -- bazel-bin/src/nanochat_cli train \
     --train-parquet <train-parquet> --tokenizer <tokenizer.nctoken> \
     --layers 4 --heads 4 --kv-heads 4 --hidden 512 --seq 512 --vocab <vocab> \
     --window-pattern L --batch 2 --grad-accum 1 --num-iterations 10 \
     --warmup-steps 1 --eval-every -1 --save-every -1 \
     --checkpoint <checkpoint-dir>/model.ckpt --log <checkpoint-dir>/train.log
   ```

#### Results

The table gives the mean rate for steps 1 to 9. Step 0 contains the first-run
cost and is not part of the mean. The promoted row gives the best mean rate
over steps 2 to 10 of three measured runs. See "Promoted baseline" below.

| Configuration | Revision | Threads | tokens/s | GFLOP/s | seconds per 10k tokens |
|---|---|---:|---:|---:|---:|
| PyTorch CPU, 8 threads | reference | 8 | 1,299 | 93.5 | 7.7 |
| PyTorch CPU, 1 thread | reference | 1 | 454 | 32.7 | 22.0 |
| `nanochat.cpp` CPU, scalar | `759083e` | 1 | 7.2 | 0.51 | 1,398 |
| `nanochat.cpp` CPU, promoted | `124ceb0` | 8 | 591.1 | 42.5 | 16.9 |

The ratios are:

- PyTorch at 8 threads against the scalar `nanochat.cpp`: about 182 times.
- PyTorch at 1 thread against the scalar `nanochat.cpp`: about 63 times.
- PyTorch at 8 threads against the promoted `nanochat.cpp`: about 2.2 times.
- The promoted `nanochat.cpp` against the scalar `nanochat.cpp`: about 82
  times.

#### Promoted baseline (Phase 4)

Phase 4 of this document promotes the Phase 1 to 3 changes and
records the new baseline. The measurement follows the protocol in Cause,
design, and plan, [measurement protocol](#measurement-protocol). The device
was idle. The GPU had no compute process. The `nanochat.slice` sandbox had no
task.

One warmup run precedes three measured runs. Each run is the bridge command in
step 4 above under the `train` profile. The profile gives 8 CPU threads. The
rate is the mean over steps 2 to 10. Step 1 is not part of the mean, because
it contains the first-run cost.

| Run | tokens/s | seconds per step |
|---|---:|---:|
| warmup | 588.3 | 1.741 |
| run 1 | 582.3 | 1.759 |
| run 2 | 591.1 | 1.732 |
| run 3 | 585.4 | 1.749 |

The best-of-N rate is 591.1 tokens/s at 8 threads. The step time is 1.732
seconds. The gate is at most 5 seconds per step. The gate result is pass.

The end-to-end speedup against the 7.2 tokens/s baseline is 82.1 times.

The revision is `124ceb0`. The raw log is
`/tmp/cpu-gap-p4b-run2.log`. The machine-readable value is
`/tmp/cpu-gap-p4b-e2e.json`.

The three correctness tests in [correctness gates](#correctness-gates) pass:

```bash
tools/nanochat test --nocache_test_results \
  //backends/cpu:kernels_test //tests:oracle_test //tests:train_parity_test
```

The log is `/tmp/cpu-gap-p4-section8.log`.

#### Findings

The findings below describe the scalar baseline at revision `759083e`.

1. `Gemm` in `backends/cpu/kernels.cc` is a scalar triple loop with `double`
   accumulation. It has no tiling, no single-instruction-multiple-data
   vectorization, and no threading. The whole run uses one core. The measured
   `user` time is 23m35s and the measured `real` time is 23m48s.
2. The build already uses `-O2` (`nanochat.bzl`). The gap is algorithmic. It is
   not a missing compiler flag.
3. The 63-times single-thread gap comes from the vectorized and cache-blocked
   linear algebra library in PyTorch. That library uses a scalar loop as its
   comparison.
4. The remaining 2.86 times comes from PyTorch thread scaling across 8 cores.
5. Set `MKL_NUM_THREADS` together with `OMP_NUM_THREADS`. Without that setting,
   the first run reached only 1,049 tokens/s, because the math library started
   more threads than the 8-core cgroup allows.

#### Revisions

Record the revision of this repository and the revision of the reference
repository with every new measurement. The scalar baseline comes from
`nanochat.cpp` revision `759083e` on branch `cpu`. The promoted baseline comes
from `nanochat.cpp` revision `124ceb0`. The reference is the PyTorch nanochat
checkout.

#### Raw data

The summary data is the `cpu_train` entry of [baselines.json](baselines.json).
The raw logs are
in `/tmp/`:

| File | Content |
|---|---|
| `cpp_10step.log` | The scalar `nanochat.cpp` CPU run. |
| `torch_t1*.log` | The PyTorch runs with one thread. |
| `torch_t8*.log` | The PyTorch runs with eight threads. |
| `torch_10step.log` | The first PyTorch run, with `MKL_NUM_THREADS` unset. |
| `cpu-gap-p4-run*.log` | The promoted `nanochat.cpp` runs. |
| `cpu-gap-p4b-run*.log` | The Phase 4 re-measurement runs. |
| `cpu-gap-p4-section8.log` | The [correctness gates](#correctness-gates) correctness tests. |

### Cause, design, and plan

This document turns the CPU gap analysis into a work order. It states the
measured problem, the design of the fix, the work phases, the owner of each
phase, and the numeric gate that closes it.

Status at writing: a proposal. No code change existed then, and the analysis
had measurements but no measured predictions. The phase results record them
below.

Related documents:

- The measured baseline, above.
- Sections 1 to 7 above: the measurement protocol.
- [testing.md](testing.md): the test tiers and the definition of done.
- [build.md](build.md): backend selection.
- [build.md](build.md#dependency-invariants): the dependency rules.
- [AGENTS.md](../AGENTS.md): the ownership map.

---

#### Purpose

The CPU backend is the correctness reference. It is also 182 times slower than
the PyTorch reference for base training. This plan closes most of that gap
without a third-party runtime dependency.

The plan has stages. Phase 1 is the critical change and carries a kill gate.
The later phases are optional.

---

#### The measured problem

The gap and the configuration are in The measured baseline, above.

| Stack | tokens/s | seconds per step |
|---|---:|---:|
| PyTorch reference, 8 threads | 1,299 | 0.79 |
| nanochat.cpp, CPU backend | 7.2 | 143 |

The ratio is 182 times.

The table gives the cost of each family for one training step. Each number is
a measured best-of-N.

| Component | ms per step | Share | Rate |
|---|---:|---:|---:|
| lm_head dgrad GEMM | 72,604 | 51% | 0.24 GFLOP/s |
| lm_head wgrad GEMM | 22,953 | 16% | 0.75 GFLOP/s |
| lm_head forward GEMM | 17,598 | 12% | 0.98 GFLOP/s |
| Muon optimizer | 12,673 | 9% | |
| MLP GEMMs, forward and backward | ~13,000 | 9% | ~1 GFLOP/s |
| Classifier softcap and cross-entropy | 2,304 | 1.6% | 0.17 GFLOP/s |
| Attention, forward and backward | ~1,550 | 1.1% | ~3 GFLOP/s |
| AdamW | 135 | 0.1% | 2.2 GFLOP/s |
| Total | ~143,000 | 100% | |

The three language-model head GEMMs alone are 113 s. The shapes are:

| GEMM | M | N | K | Note |
|---|---:|---:|---:|---|
| forward | 1024 | 32768 | 256 | |
| wgrad | 32768 | 256 | 1024 | transposed A |
| dgrad | 1024 | 256 | 32768 | worst access pattern |

---

#### The cause

`Gemm` in `backends/cpu/kernels.cc` is a scalar triple loop. The loop order is
`i`, `j`, `l`. The code reads operand `b` as `b[l * ldb + j]`. The inner loop
steps `l`, so each load lands on a different cache line. The `dgrad` shape has
the worst pattern and runs at 0.24 GFLOP/s.

The same code has no threads and no single-instruction-multiple-data
vectorization.

A first try used `gprof`. The flat profile blamed `AttentionForward` for 89%
of the time. The direct measurement showed that attention is 1% of the step.
The `-O2` inlining breaks the `gprof` call graph. Do not use `gprof` for this
backend. Use the microbenchmark in [reproduction](#reproduction).

---

#### Design

##### The GEMM change

Change only the body of `kernels::Gemm`. Keep the signature and the operand
semantics. The new body does this:

1. Walk the output rows `i` in the outer loop.
2. Hold one accumulator row of `n` values in `double`.
3. For each reduction step `l`, broadcast `a` and accumulate the whole row of
   `b` into the accumulator.
4. Write the accumulator row to `c` at the end.

This order makes the `b` read contiguous in `j`. It removes the cache-line
stride of the shipped order. The `a` read becomes a scalar broadcast.

The `double` accumulator stays. It is the arithmetic of the shipped code. It
avoids the parity risk in [numerics](#numerics).

##### Threading contract

Parallelize the output-row loop with OpenMP. `docs/build.md` already lists
OpenMP as an allowed CPU dependency.

The thread count comes from the environment:

- `python/nanochat_cpp/sandbox.py` sets `OMP_NUM_THREADS` for every profile.
- The same wrapper sets `NANOCHAT_NUM_THREADS` for library thread pools.
- If neither variable exists, OpenMP uses the hardware concurrency.

Do not hardcode a thread count. Do not create threads per `Gemm` call. Let
OpenMP manage the pool.

The build must add `-fopenmp` to the CPU backend. The file is
`backends/cpu/BUILD.bazel`, which the Runtime workstream owns.

##### Numerics

The `double` accumulator keeps the summation precision of the shipped code.
The reordered summation changes the rounding slightly, but at `double`
precision the difference is negligible.

Do not switch to an fp32 accumulator in Phase 1. At `K=4096` the fp32
accumulator differs from the shipped code by 5.7e-5. The oracle tolerance is
1e-5. An fp32 accumulator needs a full parity check first.

##### Later stages

Phase 2 adds register blocking and operand packing. This is the path to the
OpenBLAS rate.

Phase 3 accelerates `MuonUpdate`, the classifier, and attention. These become
the largest items after Phase 1.

---

#### Ownership and interfaces

The frozen seam does not change. `include/nanochat/kernels.h` keeps every
signature. The public API and the model do not change.

| Item | Owner (directory) |
|---|---|
| `kernels::Gemm` body and `backends/cpu/BUILD.bazel` | Runtime (`backends/cpu/`) |
| `MuonUpdate` body | Runtime (`backends/cpu/`) |
| Classifier and attention bodies | Runtime (`backends/cpu/`) |
| This document and the baseline documents | Architect (`docs/`) |

One writer per file. Coordinate before a change to a shared file. See
AGENTS.md [purpose](#purpose).

---

#### Correctness gates

Run these tests after every phase:

- `tools/nanochat test //backends/cpu:kernels_test`
- `tools/nanochat test //tests:oracle_test`
- `tools/nanochat test //tests:train_parity_test`

The `train_parity` gate is the strict one. It compares the loss, the gradient,
and the parameter trajectory against the PyTorch reference. A fast wrong
answer is not progress.

Also run the full CPU suite before a merge:

- `tools/nanochat test`

---

#### Measurement protocol

1. Record the revision with `tools/nanochat doctor`.
2. Confirm the device is idle and no other CPU job runs.
3. Warm up. Then time a batch with the best-of-N rule.
4. Report the best round for throughput. State the thread count.
5. Set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` together for the PyTorch side.
   Without the second setting the first run reached only 1,049 tokens/s.
6. Keep the before and after numbers with the revision and the configuration.

---

#### Alternatives considered and rejected

- **Link a CPU BLAS as the first step.** A BLAS reaches 258 to 414 GFLOP/s.
  It also adds a third-party runtime dependency, which the design avoids.
  Keep it as the Phase 2 fallback, not the first step.
- **Use an fp32 accumulator immediately.** It is faster on paper. It changes
  the rounding by up to 5.7e-5 and risks the oracle. Rejected for Phase 1.
- **Parallelize without reordering the loops.** Threads alone give only 3.4
  times at `dgrad`. The loop order is the main cause. Rejected.
- **Use `gprof` for the attribution.** It misattributes the time under `-O2`.
  Rejected. Use the direct microbenchmark.
- **Add a framework or a code generator.** The design forbids a framework
  dependency and an autograd engine. Rejected.

---

#### Reproduction

The microbenchmark sources are in `/tmp/nanochat-cpu-bench/`. Compile and run
them against the CPU backend:

```bash
cd ~/repos/nanochat.cpp
g++ -O2 -std=c++20 -fopenmp -DNANOCHAT_PRECISION=0 -Iinclude -I. \
  backends/cpu/kernels.cc /tmp/nanochat-cpu-bench/gemm_omp.cc \
  -o /tmp/nanochat-cpu-bench/gemm_omp
tools/nanochat run train -- /tmp/nanochat-cpu-bench/gemm_omp
```

The end-to-end run is the bridge command in The measured baseline, step 4.

---

#### References

- The shipped GEMM: `backends/cpu/kernels.cc`, function `Gemm`.
- The kernel seam: `include/nanochat/kernels.h`, function `Gemm`.
- The measurement protocol: performance.md.
- The test tiers: testing.md.
- The backend rules: build.md, kernels.md.
- The ownership map: AGENTS.md.
- The measured baseline, above.
