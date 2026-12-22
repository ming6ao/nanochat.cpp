# Profiling: the protocol, the benchmarks, and the optimization loop

This document describes how to profile a step in `nanochat.cpp`: how to time
it, which benchmark measures it, and what the CPU backend measured. The
general method is in the `performance-investigation` skill. [The profile-guided
optimization loop](#the-profile-guided-optimization-loop) is the loop that
follows a measurement. [The step record](#the-step-record) is what a run writes
about itself. [CPU backend performance](#cpu-backend-performance) is the CPU
backend procedure.

The bound that judges a step, and the distance from a measured step to that
bound, are [roofline.md](roofline.md).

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

The header warms up with `--warmup` calls and, when `--warmup-ms` is positive,
continues until the device time reaches that floor. The report records the
warmup count, the time floor, the iteration count, the round count, and the
statistic.

The same header decides whether a row is measured cold. `RowPolicy` computes
the roofline time as the larger of the traffic time and the compute time. A row
whose roofline time is less than one quarter of a flush is measured with the
flush once before the window. The row writes its `flush_policy`. A benchmark
that measures a traffic-bound operation writes the moved bytes in `bytes` and
the minimum roofline traffic in `min_bytes` when the two differ.

Report a device benchmark from repeated runs. Each run carries the clock and
power range, and the merge reports the median and range across runs beside the
per-row minimum.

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
worked example (`docs/kernels.md` [the GEMM: the warpgroup body](kernels.md#the-gemm-the-warpgroup-body) has the arithmetic
of the bet).

The recorded rows for this stage were measured on a GPU the tree no longer
supports, so they are removed. Measure them again on a supported GPU before
you cite a number. The commands and the shape are still correct:

```bash
tools/nanochat bench muon_bench -- --parts sync --json
tools/nanochat bench muon_bench -- --parts stage --sizes h100 --muon --json
tools/nanochat bench muon_bench -- --parts stage --sizes anchor_medium --muon --json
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

The removed rows put the share above the 2 percent floor of the stage
inequality at both profiles. The batched GEMM was therefore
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

## The fp8 linear benchmark

`tools/nanochat bench fp8_bench` runs `dev/kernels/fp8_linear_bench.cc` at the
five production shapes: `q+proj`, `kv`, `fc`, `cproj`, and `cls`, each at
16,384 rows. The job passes the protocol controls `--warmup 20`, `--warmup-ms
50`, `--iters 20`, `--rounds 10`, and `--statistic both`, and repeats the
measured run five times. The merge reports the minimum, median, and maximum of
each row across the five runs.

The rows are one component each:

- `cast:row`, `cast:transpose`, `cast:both:act`, `cast:both:weight`, and
  `cast:both:dy` measure the single-layout and dual-layout casts. State the
  byte rate as the moved bytes over the time; a dual cast moves six bytes per
  element because the amax pass reads the source before the cast reads it
  again and writes two layout bytes. A dual cast of 16,384 by 1,280 elements
  must reach 2.2 TB/s.
- `gemm:fwd`, `gemm:dgrad`, `gemm:wgrad`, and `gemm:wgrad:accumulate` measure
  the direct scaled GEMMs. The last two differ only in `beta`: `gemm:wgrad`
  uses `beta = 0`, and `gemm:wgrad:accumulate` uses `beta = 1`. Their time
  difference is the cost of the output read in the epilogue; it must stay
  below 10 percent of the weight-gradient GEMM time.
- `linear:fwd`, `linear:dgrad`, `linear:wgrad`, `linear:pair`, and
  `linear:pair:warm` measure the graph operations with their operand caches.
  `linear:pair` resets the weight cache; `linear:pair:warm` keeps it, as a
  second micro-batch does. The phase rows `linear:pair:fwd`,
  `linear:pair:wgrad`, and `linear:pair:dgrad` run with the caches of the warm
  pair. Their sum explains the warm pair time, and the cold pair adds the
  weight cast.

Record the measured rows in the `fp8_linear_bench_h100` entry of
[baselines.json](baselines.json). Do not compare a row across shapes: the
weight-gradient rule selects the dense body on `q+proj` and `kv`, and the fp8
body on `fc`, `cproj`, and `cls`.

## The base-training benchmark record

`step_bench` and the base stage write the numbers a base-training run reports:
the step time, the phase split, tokens per second, model and optimizer TFLOP/s,
and Model FLOPs Utilization (MFU). Three additions make the record
comprehensive.

### The step benchmark

`step_bench` (`src/harness/step_bench_command.cc`) now reports:

- `mfu`, the model MFU over the declared build-precision peak, and `mfu_raw`,
  the unclamped value, with `mfu_out_of_range` when any row exceeds 1.0;
- `precision_weighted_mfu`, the model rate over the harmonic peak of the
  operation precision assignment, beside `weighted_peak_flops`;
- `tokens_per_step`, `flops_per_token`, `parameters`, `model_flops_per_step`,
  `optim_flops_per_step`, `model_tflops`, and `optim_tflops`;
- `roofline_step_ms`, the phase bounds, and `attainment` (bound over measured);
- the spread of every row: `ms_min`, `ms_median`, `ms_max`, `ms_mean`, and
  `repeats`;
- the total device memory of the running device in
  `device_total_memory_bytes`.

The accumulation token count includes `grad_accum`, each phase sums its
micro-batches, and the source serves every step. A phase row and the step row
therefore describe the same optimizer step.

### The three benchmark anchors

The benchmark keeps three shapes, one per anchor. Each anchor keeps head width
128, vocabulary 32768, the `SSL` window, and value embeddings on.

| Anchor | Layers | Hidden | Heads | KV heads | Sequence | Batch | Tokens per step |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 8 | 512 | 4 | 2 | 2048 | 116 | 237,568 |
| medium | 20 | 1280 | 10 | 5 | 2048 | 27 | 55,296 |
| large | 24 | 1536 | 12 | 12 | 1024 | 30 | 30,720 |

`model_fit.py --anchors` produces the candidate batches from the memory model.
The model includes the attention scratch term, value embeddings on, and a
headroom floor below the device total. The sweep runs each anchor across
sequences 512, 1024, and 2048 at the candidate memory fractions. The Modal job
rejects a candidate whose sampled peak exceeds `max_memory_fraction` (default
0.92). The final shape of each anchor is the candidate with the highest model
MFU in the 85 to 92 percent memory band. The selected pair is stored in
`STEP_BENCH_SHAPES` in `tools/modal/app.py` and in the `anchor_*` profiles of
`python/nanochat_cpp/pipeline.py`.

### The base stage over the real corpus

The Modal job `base_bench` runs `nanochat_cpp.pipeline.stage_base` over the real
corpus and writes one `nanochat.bench.v3` document per run, then merges the
runs:

```bash
modal run tools/modal/app.py::gpu_job --name base_bench --argv \
  '{"job": {"profile": "anchor_medium", "batch": 27, "grad_accum": 1,
            "corpus": "files",
            "corpus_path": "/runs/corpus/h100-42ff097e4481",
            "tokenizer_path": "/runs/corpus/h100-42ff097e4481/tokenizer.nctoken"},
    "steps": 12, "runs": 3}'
```

The report states the base stage's steady window, its compute/data/other split,
the model MFU, the roofline attainment, the spread across runs, and the
hardware snapshot before and after the run. The Modal wrapper samples
`nvidia-smi` while the step loop runs, so peak memory use, clock range, power
draw, and temperature travel beside the rate.

The measured anchor results are in `docs/baselines.json`. The small anchor is
input bound: the loader adds 37.42 ms of its 332.62 ms base step, and its loss
under the default optimizer rates diverges to a missing value after step 3.
The timing rows remain valid, and the metrics serializer writes `null` for a
non-finite value so every step remains in the record. The medium and large
base stages are compute bound: the loader adds 0.56 ms and 0.63 ms, their
median steps are 434.97 ms and 442.16 ms, their model MFU is 35.19 percent and
32.35 percent, and their sampled memory is 87.9 percent and 91.6 percent of the
device total.

`step_bench_suite` runs the three selected anchor shapes on the H100 leg:

```bash
modal run tools/modal/app.py::gpu_job --name step_bench_suite --argv \
  '{"runs": 3}'
```

`step_bench_suite` accepts a `sweep` list instead of `shapes` to run candidates. Each
candidate names an anchor, a sequence, and a batch. The job records rejected
candidates with their sampled memory and MFU.

`base_bench_multi` runs the same base-stage measurement on the eight-GPU H100 leg
(`H100X8` in `tools/modal/app.py`). The leg stays outside the chain leg table
and only this job names it. A Modal workspace must grant eight H100 GPUs for
this job: the check in `_check_gpus` stops a container with one GPU before the
run begins.

### Hardware facts, spread, and the baseline gate

`nanochat_cpp.bench_report` parses the GPU query, merges repeated runs, records
the hardware and software facts, and compares a report with a stored baseline:

```bash
PYTHONPATH=python python3 -m nanochat_cpp.bench_report \
  --bench report.json --baseline docs/baselines.json \
  --name step_bench_anchor_medium --tolerance 0.05
```

A row that exceeds the baseline by more than the tolerance fails. A baseline
row that is missing from the report also fails. A row whose baseline and
measurement are both below `floor_ms` (default 0.05 ms) passes, because a
microsecond-scale row is timer noise and not a regression. When a document
states its memory use, the memory share must sit inside the 85 to 92 percent
band and keep 3072 MiB of headroom. Every base-training baseline entry
therefore carries the run count, the spread, the hardware facts, the memory
share and headroom, the optimizer share, and the revision it measured.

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
harness benchmark `src/harness/eval_bench_command.cc` reaches it directly and times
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
([roofline.md](roofline.md) [the numbers a benchmark
reports](roofline.md#the-numbers-a-benchmark-reports)). Both sides
state `ms` in milliseconds and both state `work_ratio`, so a predicted row and
a measured row compare field by field with no conversion step:

```bash
tools/nanochat roofline --device h100 --json > roof.json
tools/nanochat profile --json --out bench.json
tools/nanochat attain --bench bench.json --roofline roof.json
```

`attain` prints the fraction of the bound each family reached, the binding
limit, and the gap. Its output is the attainment record of
roofline.md [the attainment
record](roofline.md#the-attainment-record).

**A family is a join key, so a pair joins only work both sides state.** A
per-kernel benchmark states the kernel it times. One model row can cover
several kernels: `norms_and_pointwise` prices the norms, the pointwise steps,
the QkPrep, and the value gate in one traffic count. No single-kernel row
states that count, so each reads `no bound row`. A kernel renamed to the
aggregate would read the whole step against one pass, a fraction far above
1.0.

`grad_norm` and `decode` join nothing for the same reason: the model states no
clip row, and it prices a decode step with `EstimateDecodeFlops` and not with
a row. A family that matches no model row is reported unjoined. An aggregate
row is read from the sum of its members, and [the attainment
record](roofline.md#the-attainment-record) states when the sum can carry a
fraction.

## The step record

One record shape holds a step, and every stage writes it. `LogRecord` is that
shape: the step number, the loss, the learning rate, the gradient norm, the
tokens a second, and the utilization beside it.

`mfu` divides the model arithmetic by [the weighted
peak](roofline.md#the-weighted-peak), so a mixed-precision step has one
denominator. The optimizer's rate is reported beside it and never added to it,
so a fused Muon step cannot inflate the number a reader compares against a
bound.

The time fields are one step split by phase: `step_ms` is the training time,
and it holds the data fetch, the forward, the backward, the sync, and the
optimizer. `eval_ms` sits outside it, so a periodic evaluation does not distort
the throughput of a step. A phase reads zero when it did not run on that step,
which is how a reader tells a step that ran no data fetch from one that took no
time to fetch.

`Logger` writes the record: to standard output always, and into a file when a
run names one.

### The log line

One logged step is one line. `Logger` prints it to standard output always, and
to the file `--log` names when a run gives one, opened to append, so a resume
keeps the record the earlier run wrote. A run log therefore holds two kinds of
line: the record of a logged step, and a `[nanochat] ` note.

The record line is one fixed format in `src/harness/train.cc`, so a reader parses it and
a benchmark compares two of them field by field instead of by eye:

```
step %06d | loss %.6f | lr %.6g | grad_norm %.6g | tok/s %.3f | mfu %.2f%% | model_tflops %.3f | optim_tflops %.3f | step_ms %.3f | data_ms %.3f | fwd_ms %.3f | bwd_ms %.3f | sync_ms %.3f | opt_ms %.3f | eval_ms %.3f
```

`--log-every` sets the cadence, and zero turns the line off. The last step's
loss is read even when that step is not logged, because the closing
`training complete at step` note reports it.

An evaluation runs before the step it belongs to is logged, so its milliseconds
ride in that step's own record and no evaluation is charged to a step it did not
run on. `--eval-every` sets that cadence, `--eval-steps` the number of
validation batches, and a periodic evaluation writes its own note,
`[nanochat] step N val bpb`, before the record line.

### The run directory

One run owns one directory, `<root>/<run_id>`. The root is the job's `out_root`,
then `NANOCHAT_RUNS_DIR`, then a temporary root, so a test run never writes into
the source tree (`python/nanochat_cpp/pipeline.py`). A chain writes one
subdirectory per stage inside that directory, and
[post-training.md](post-training.md#one-chain-on-three-hosts) states that
layout.

The directory holds the checkpoint, and the record of its steps beside it.

### The metric record

The mesh driver writes two files, and Python reads them and displays the rows
without computing a record of its own.

- `metrics.jsonl` holds one JSON object per step. The driver appends the record
  as the step ends and flushes it, so a reader that polls the file sees the last
  step while the run is still going. A resume appends to the file it found; only
  a run that starts from the first step truncates it. The shape is
  `MeshStepRecord` in `src/dist/mesh_train.h`, and it follows the step record above
  and adds one loss entry per device: `version`, `step`, `loss`, `grad_norm`,
  `tokens_per_sec`, `mfu`, `model_tflops`, `optim_tflops`, `step_seconds`,
  `data_seconds`, `compute_seconds`, `seconds`, and `device_loss`. The three
  time fields are measured, never estimated: `step_seconds` is the wall clock
  between two step starts, `data_seconds` is the batch load, and
  `compute_seconds` is the training call.
- `summary.json` is one object, written when the run stops. It holds the
  schema `version`, the `checkpoint` path, the `steps` the run took,
  `mean_loss`, `steady_mfu`, and one `replica_digests` entry per rank on a run
  of more than one rank. A run that a signal stopped still writes it.

The three files are siblings, so one directory is one run and a run is never
split across two. A field a consumer does not know is ignored, and an unknown
schema version is rejected.

The stage binary keeps the same record in the two files its flags name, `--log`
for the lines above and `--checkpoint` for the container, so a single-process
run has no run directory to find.

### The checkpoint cadence

`--save-every N` writes a checkpoint every N steps, and zero disables the
periodic save. The last step is saved whenever the run names a checkpoint path,
so a run shorter than one interval still leaves a container. A run that performs
no step keeps the step record it was resumed from instead of writing a newer
one.

A resume reads the step and the data cursor from the container, so the cadence
is absolute: a resumed run saves at the same steps the interrupted one would
have, and it writes the token stream on from the cursor rather than from the
start. The mesh driver saves on the same rule, and it also saves before a
signal leaves, so a stopped run keeps the work it did.

The container itself, its metadata block, and its version rules are
[checkpoint-format.md](checkpoint-format.md)'s subject.

## The step budget: where the time goes, and what to try

The tables below decompose one training step of the medium anchor shape:
20 layers, hidden 1280, heads 10 and 5, batch 27, sequence 2048, and the `SSL`
window. The `step_bench_anchor_medium` entry states the phase split. It
reads 428.67 ms a step against the 182.92 ms bound, which is 0.427 attainment
and 35.70 percent model MFU.

| Phase | Measured (ms) | Bound (ms) | Fraction |
|---|---:|---:|---:|
| Forward | 133.81 | 59.02 | 0.441 |
| Backward | 261.55 | 110.06 | 0.421 |
| Optimizer | 31.96 | 13.84 | 0.433 |
| **Step** | **428.67** | **182.92** | **0.427** |

**The step is device bound.** The data phase is 0.002 ms of the step. The
host path is not the limit, and the rest of the work is kernels.

**The reached fraction of the bound ranks the work.** The
[roofline](roofline.md) bound of the same shape is 182.92 ms a step, split as
59.02 forward, 110.06 backward, and 13.84 optimizer. The family entries at the
same shape bind the phases to measured kernels:

| Family | Measured (ms) | Bound (ms) | Fraction |
|---|---:|---:|---:|
| Attention, mixed forward and backward | 40.27 | 13.21 | 0.328 |
| Optimizer stage, Muon | 27.60 | 13.84 | 0.501 |
| Classifier, forward and backward | 15.01 | 4.33 | 0.288 |
| Embedding, forward and backward | 0.80 | 0.09 | 0.113 |
| RMS norm, forward and backward | 0.43 | part of 15.28 | — |
| QkPrep seam, forward and backward | 0.53 | part of 15.28 | — |
| Smear, forward and backward | 7.21 | part of 15.28 | — |
| Value gate, forward and backward | 0.55 | part of 15.28 | — |

The measured entries are `attention_anchor_medium_bf16`,
`muon_stage_anchor_medium`, `step_passes_anchor_medium_bf16`, `rms_norm_bf16`,
`qk_prep_bf16`, and `pointwise_bf16` of `docs/baselines.json`. Attention is
the family with the largest gap, at 0.330 of its bound after the roofline was
corrected to count visible causal pairs and the five products of a fused
backward. The optimizer stage reads 0.501 of its bound, and the classifier
reads 0.288.

**A few kernels run under their own byte rate.** `SmearBackward` reads 0.018
of the memory peak at 6.987 ms. The `GradNorm` span reads 0.801 of the peak
at 0.975 ms. `ClassifierForward` moves 3.62 GB at 9.344 ms, which is 0.116 of
the memory peak. A pass at those rates is a candidate for a kernel change
before anything else changes.

**The optimizer is the block that the plan mis-priced.** The Muon stage
benchmark reads 27.60 ms against its 13.84 ms bound: products 16.41 ms at
65.2 percent of the peak and elementwise passes 11.19 ms. The AdamW update
reads 3.56 ms against its 3.13 ms bound. A change that removes only launches
touches a small slice of the phase.

### The ideas, their ceilings, and their gates

A ceiling is the share of the step that one idea could return if it reached its
own bound. It is an upper bound and not a promise.

| Idea | Why it is there | Ceiling | Gate |
|---|---|---:|---|
| A fused Muon elementwise chain | 11.19 ms of elementwise passes against a 3.13 ms bound | up to 8 ms | The optimizer family reaches half its 3.13 ms elementwise bound |
| A fused classifier epilogue | 9.344 ms of classifier forward; the logits plane is 3.62 GB at 55296 rows | up to 10.7 ms | `linear:fwd:cls` keeps its tolerance, and the eval arena falls |
| Norm fused with the residual and the smear | 0.43 ms of norm, 7.21 ms of smear, and `SmearBackward` at 0.018 of the peak | up to 5 ms | The family reaches 1 TB/s |
| The pointwise chain | 3.15 ms across the forward and backward rows | up to 2 ms | The family reaches its memory bound |
| Attention | 40.27 ms at 0.328 of its bound | up to 13 ms | The family's own gates of 200 forward and 150 backward TFLOP/s |

**What the order is.** Attention has the largest gap at 37.33 ms, the
classifier next at 10.68 ms, and the optimizer elementwise passes next at
8.06 ms. The classifier epilogue pays twice because evaluation pays the same
cost.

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
`step_passes_bench`, `wgmma_bench`), and `nanochat_cli eval_bench`. `tools/nanochat bench` names
each of them.

The checklist orders the parts by hand. For the loop that measures the split
from a device trace and lands the two largest items, read
[profiling.md](profiling.md). The loop writes
its artifacts under `.nanochat/profiles/`, which git ignores: a trace is a
measurement of one host on one day, and it is hundreds of megabytes.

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

### The forward rate, and the batch it takes

The evaluation path is one forward pass under `NoGradGuard`, so its arithmetic
is one third of a training step. `nanochat_cli eval_bench` at the default throughput
shape reports one point at the maximum batch that fits. One H100 80GB HBM3 at
bf16, five forwards and one warm-up:

| Batch | Rows | ms a forward | Tokens a second | Arena | Against the 55000 baseline |
|---:|---:|---:|---:|---:|---:|
| 1152 | 1,179,648 | 2515.33 | 468984 | 69.53 GiB | 8.53 |

**The maximum batch is 1152.** Batch 1280 fails in `cudaMalloc` with an
82,894,651,648-byte allocation out of memory on the same device. The arena is
69.53 GiB at batch 1152 and the model and workspace need the rest. The
evaluation rate is therefore reported at the maximum batch only. Low batches
are not performance points.

**The batch of one is refused, and the reason is the pointwise floor.** The
process stops with `unsupported pointwise pass: scale-add over 1310720
elements`. The pass moves 7.86 MB where one launch of this GPU moves 10.05 MB,
so it fails the fusion rule of `include/nanochat/pointwise_class.h`. Evaluation
therefore has a floor of its own: 1675000 elements a call at hidden 1280, which
is two sequences of 1024 tokens. A single-token decode is exempt because its
shape cannot grow; a real-device generation run does not stop there.

**The arena is the logits plane.** The evaluation arena reads about 0.061 MiB
a row at this shape. It is 2.48 GiB at batch 32 and 69.53 GiB at batch 1152,
so the batch limit is the device memory that holds the logits plane.

**The forward reaches 0.51 of its own bound.** The forward row of the
[roofline](roofline.md) bound is 17.73 ms a step at batch 16, which is 1276.6 ms
at batch 1152. The measured forward is 2515.33 ms. The training step reaches
0.42 of its whole bound. Evaluation runs nearer its bound than training does,
and the families it saves are the backward and the optimizer.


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
decode step. `pointwise_bf16`, `rms_norm_bf16`, and `grad_norm_bf16` include
the medium-anchor rows and backward passes. `attention_anchor_medium_bf16`
and `step_passes_anchor_medium_bf16` state the attention and remaining pass families
at the medium anchor shape, and `step_passes_bench` is the shared `dev/kernels`
binary for the classifier, embedding, value gate, smear, and AdamW rows. Each
names the command that produced it, so a reader runs it again instead of
trusting a number.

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
(profiling.md [the scheduling graph](#the-scheduling-graph)).

[The measurement protocol](#the-measurement-protocol) and [the root-cause
checklist](#root-cause-checklist) hold the method. Read
[post-training.md](post-training.md#one-chain-on-three-hosts) for the two Modal
legs, and [the two gates of the leg](post-training.md#the-two-gates-of-the-leg)
for their gates.

One command runs one loop for one target. A target is a stage and a device:
the stage is `base`, `sft`, `rl`, or `eval`, and the device is `h100` or `t4`.
One run uses one GPU on Modal.

The loop does five things. It runs the stage for 50 steps or 3 minutes,
whichever ends first, and it collects a CUPTI activity trace of that run with
`tools/modal/cupti_trace.cc`. The collector writes the timeline and summary CSVs
for the analyzer. It exports the trace to Chrome trace JSON and analyzes it. It
names the two optimizations with the largest measured ceiling, implements both,
and measures the pair. It repeats.

The pair must account for at least 5 percent of the step time, or 5 percent of
the throughput, together. One idea of the pair may be smaller than the bar.
The loop stops at the iteration cap, or when the best remaining pair falls
below the bar.

### The loop

One command runs one step of the loop, and `tools/nanochat pgo status
--stage S --device D` prints the step the loop needs next, so an interrupted
session resumes in one command. `pgo measure --point before` writes
`before/measurement.json`, `pgo trace` writes `before/trace/`, and `pgo
analyze` writes `before/analysis.json` and `before/chrome.json`. `pgo compare`
writes `verdict.json` and `loop.json`, and `pgo measure --point after` writes
`after/measurement.json`. The `pgo` rows forward to
`python -m nanochat_cpp.pgo`, and the skill's four wrappers forward there too.
`pgo trace` runs `modal run tools/modal/app.py::trace_stage`, and `pgo
measure` runs `::measure_stage`; each one then copies the artifacts home with
`modal volume get`.

The orchestrator runs the measure, the trace, the analysis, the apply, and the
compare as scripts, so a number in the state file never comes from a language
model. The rank, the implement, and the verify steps are the three agent roles
of [the scheduling graph](#the-scheduling-graph).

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

The directory is `.nanochat/profiles/`, the local directory of
[prerequisites.md](prerequisites.md#where-an-install-writes).
A host that ran an older bootstrap has its records at the checkout root, under
the shorter path this document cites. `tools/bootstrap/bootstrap.py check`
reports it, and one move puts it under the local directory.

One target is one folder directly under the root, and its name carries the
shape, the stage, and the device. The name is one path component, such as
`nanochat-d20-base-h100`, so a path tells a reader which model it measures.
The `--name` option sets it, and `<stage>-<device>` is the default.

```
.nanochat/profiles/pgo/<name>/
  loop.json                     the state: metric history, rejected ideas, spend
  RESULT.md                     the status page: the last number, the history,
                                the command, and the longest kernels
  iter-01/
    before/measurement.json     two untraced runs
    before/trace/               CUPTI timelines and sums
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
| `trace_stage` | `trace/` | `pgo analyze` |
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
cd .nanochat/profiles/pgo/<target>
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
                 "ceiling": 0.58, "hint": "src/graph/ops.cc:1344"}]}
```

```json
{"schema": "nanochat.pgo.ideas.v1", "iteration": 1, "pair_ceiling": 0.70,
 "ideas": [{"id": "pgo-1", "title": "reduce the gradient norm on the device",
            "signature": "host_own_code", "ceiling": 0.58,
            "files": ["src/graph/ops.cc"],
            "mechanism": "the bf16 branch stages every span to the host",
            "numeric_tolerance": "loss and grad_norm within 1e-4 relative",
            "test_plan": ["//src/optim:optim_test"], "risk": "reduction order"}]}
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
  loop keeps the single-GPU discipline that [the scheduling graph](#the-scheduling-graph) states.

  It never edits a frozen header, `MODULE.bazel`, `.bazelrc`, or another
  workstream's directory. A patch that needs one comes back rejected.
- One writer per worktree, as [../AGENTS.md](../AGENTS.md) states in its rules
  on worktrees. Two implementers run in parallel only when the analyst's file
  sets do not intersect.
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
`docs/profiling.md` [The profile-guided optimization
loop](#the-profile-guided-optimization-loop), [the debugging interface](#the-debugging-interface)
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

### The noise floor of the gate

Two runs of the unchanged tree differ by 9.1e-4 relative on the loss over 200
steps. The cublasLt plan cache picks its algorithm by timing, so the reduction
order follows the run. A declared tolerance of 1e-4 therefore sits below the
tree's own spread, and it fails for every patch. The gate compares against the
measured floor, which `references/gates.md` of the skill records, and
[the log](#logs) states the run that measured it.

### The cost of the profiler

The profiler cost 28 percent of an older 322 ms step, and 1.7 times a 69 ms
step. The step issues about 16000 driver calls either way, and each call costs
about 3 microseconds to instrument. The overhead therefore follows the call
count, so a faster step carries a larger multiple. Nothing in the loop compares
a traced millisecond with a measured one, which is why [the measurement protocol
in the profile-guided optimization
loop](#the-measurement-protocol-of-the-loop) holds.

### The host path the pair did not take

`iter-01/ideas.json` records a candidate of the same trace. Both
`ops::SmearForward` and `ops::SmearBackward` run on the host and stage the
whole activation. They own a ceiling of 0.2726 on that trace. A device path
needs a new seam entry or a new `PointwiseOp` code. Such a change edits
`include/nanochat/kernels.h`, a frozen header, so the architect must approve it
before a loop takes it. [kernels.md](kernels.md) [the two kernel
designs](kernels.md#two-kernel-designs) carries the related
design, which removes the two per-layer scalar readbacks without touching the
Smear path.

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

The CPU backend in `backends/cpu/kernels.cc` started as a correctness
reference. A blocked and threaded GEMM followed, and the optimizer and the
elementwise families became vectorized.

What that bought is the `cpu_train` entry of [baselines.json](baselines.json).
The entry states the host, the shape, the horizon, the revision of each
baseline, every run, and the ratios between them, so the numbers are not
restated here. This section states how to measure the pair again, which is the
part an entry cannot carry. The run that made the entry is the dated CPU
baseline of [the log](#logs).

### The pair

The pair is the PyTorch nanochat reference and the `nanochat.cpp` CPU backend,
at one shape and one horizon, on a host with no device. The entry's `config`
block states the shape and the horizon, and its `promoted_measurement` block
states the protocol: one warmup run, then the best mean rate over the steady
steps of three measured runs. A rerun starts from the entry and not from a copy
of it.

The rate is a mean over the steady steps. The first step carries the first-run
cost, so it stays out of the mean. Add a row to the entry, with its revision,
when a change moves the rate.

### The procedure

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

### The correctness gate

The three correctness tests pass before a rate is recorded:

```bash
tools/nanochat test --nocache_test_results \
  //backends/cpu:kernels_test //tests:oracle_test //tests:train_parity_test
```

### The findings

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

## Logs

A dated record of a real run, newest first. An entry states the command and
what happened. This is a record and not a reference: it holds the measurements
that no other file holds.

### 2026-12-20 — the small decode GEMMs, scalar staging, and grouped attention on the H100

The decode path now takes three changes. A dedicated small-batch GEMM kernel
serves the query, key, value, and attention-output projections when the output
width and contraction depth are at most 2048; it stages the activation and
weight tiles with three asynchronous copy buffers and launches no reduction
pass. The wider MLP projections and the classifier stay on the warpgroup tile.
`SmearDecodeForward` (seam 11) moves the decode smear to one device launch, and
the inference view passes the mix scalars as device pointers. The grouped
decode attention path splits the visible key range across blocks and joins the
partial softmax states in one combine kernel.

The RL target `nanochat-d20-rl-h100-attn-rewrite` ran the same `anchor_medium`
job with four steps and two runs. The best step fell from 1,728.17 ms to
1,415.60 ms, a gain of 312.57 ms or 18.1 percent. The `rollout_decode` phase
fell from 1,718.52 ms to 1,363.78 ms in the second run. The CUPTI trace shows
4,212 copies per step of which 258 are device-to-host, one per token column
against 46 before; the reduce kernel runs 40 times per column against 120. The
small-batch GEMM averages 10.41 us a call, the grouped attention split kernel
59.16 us plus 2.78 us for its combine pass, and the remaining warpgroup and
reduce kernels 14.96 and 3.07 us. Correctness passed in the device
`attention_gpu_test` and `gemm_gpu_test` runs, the emulated kernel test, the
replay test, and the Python pipeline test.

```text
tools/nanochat pgo measure --root .nanochat/profiles/pgo \
  --name nanochat-d20-rl-h100-attn-rewrite --stage rl --device h100 \
  --point after --steps 4 --runs 2
```

### 2026-12-20 — the parallel decode attention kernel on the H100

`AttentionDecodeForwardKernel` split the visible key range across groups of
threads in one block and raised the block from 128 to 512 threads. The key dot
product uses all warps, and the value product reduces the group partials in
shared memory. Correctness passed in `attention gpu test`, including the new
head-width 64, 128, and 256 and grouped-query decode cases.

The RL target `nanochat-d20-rl-h100-attn-rewrite` ran the same `anchor_medium`
job with four steps and two runs. The best step fell from 3,205.19 ms to
1,728.17 ms, a gain of 1,477.02 ms or 46.1 percent. The CUPTI trace showed the
attention kernel at 1,867 ms per step before and 409 ms per step after. The
average call fell from 365 us to 80 us.

```text
tools/nanochat pgo measure --root .nanochat/profiles/pgo \
  --name nanochat-d20-rl-h100-attn-rewrite --stage rl --device h100 \
  --point before --steps 4 --runs 2
```

### 2026-12-20 — the Modal profiler fault and the CUPTI trace

The Modal H100 container runs driver `620.70.10`. Nsight Systems 2023.4.4 stops
with `No GPU associated to the given UUID` in `GpuTicksConverter`. Nsight Systems
2025.1.3 and 2026.5.2 stop with a `PostMortemTimeConverter` failure. Nsight
Compute 2024.1.1, 2025.1.1, and 2026.4.1 fail to initialize the counter
library. A one-block CUDA program reproduces every fault, so the fault belongs
to the host driver and not to a kernel. `nsys profile --trace=osrt` alone still
writes a host report.

The trace step now uses the CUPTI activity preload library by default. The
library records kernels, copies, memsets, and runtime calls in one CSV per
process, and the container merges them into the two timeline CSVs and the
summary CSVs. The RL target trace has 354,246 kernels, 50,003 copies, 8,775
memsets, and 769,485 runtime calls over three steps. A steady step is 3.25 s
and 85.7 percent device busy.
`AttentionDecodeForwardKernel` holds 1.867 s of that step, or 57.5 percent. The
small decode GEMMs and their reduce kernels hold 0.457 s, or 14 percent. Each
token column also makes 46 device-to-host copies, most of them two-byte
scalars, and those blocking copies serialize the queue. The next decode work is
the attention kernel first, then the small decode GEMM path.

### 2026-12-20 — the deep rollout decode path on the H100

`nanochat-d20-rl-h100-batched` ran the `anchor_medium` RL job at four steps.
The job holds four prompts, four samples, and 256 maximum tokens with tool
forcing. The before point read 3,799.86 ms per step and 3,911.32 ms mean
`rollout_decode`. The after point read 3,205.19 ms per step and 3,221.06 ms
mean `rollout_decode`. The gain is 594.67 ms, or 15.7 percent of the step.

The change has two parts. `SampleTokens` (seam 10) moves the logit softcap and
the sampling draw to one device block per row, so a token column copies one
token id per row instead of the full vocabulary. The single-query attention
path in `backends/cuda/kernels/attention.cu` reads the batched key/value cache
in place through its strides, so the decode column runs no full-cache head
transpose and visits only the visible sliding window.

```text
tools/nanochat pgo measure --root .nanochat/profiles/pgo \
  --name nanochat-d20-rl-h100-batched --stage rl --device h100 --point after \
  --steps 4 --runs 1
```

### 2026-12-17 — the maximum-batch evaluation point on the H100

`nanochat_cli eval_bench` ran at the default throughput shape through the H100
leg of the Modal image to find the maximum batch that fits and its rate. The
binary is a command of the stage binary that the image already builds.

```bash
modal run tools/modal/app.py::gpu_job --name eval_bench \
  --argv '[\"--batch\",\"1152\",\"--seq\",\"1024\",\"--layers\",\"20\",
    \"--heads\",\"10\",\"--kv-heads\",\"5\",\"--hidden\",\"1280\",
    \"--vocab\",\"32768\",\"--padded-vocab\",\"32768\",
    \"--window-pattern\",\"SSL\",\"--iters\",\"5\",\"--warmup\",\"1\",
    \"--json\"]'
```

| Batch | ms a forward | Tokens a second | Arena |
|---:|---:|---:|---:|
| 1152 | 2515.33 | 468984 | 69.53 GiB |

Batch 1280 fails in `cudaMalloc` with an 82,894,651,648-byte allocation out of
memory. Batch 1 stops at the pointwise floor, and its message names 1310720
elements against the 1675000 that one launch needs at hidden 1280. The reference
facts are in [the forward rate and the batch it
takes](#the-forward-rate-and-the-batch-it-takes).

### 2026-12-01 — the GEMM imbalance, and why a unit range did not take it

The measurement below refused a change to [the hand warpgroup
mainloop](kernels.md#the-hand-warpgroup-mainloop). The change balanced a call's
work over the multiprocessors. It read 51 percent slower on one row and 14
percent slower on another, and the tree no longer holds it. This entry keeps
the reasoning of both sides, because the next reader will ask the same
question.

**The profile made the imbalance the obvious loss.** Two rows of the
`gemm_wgmma_production` entry stand out. `linear:wgrad:fc` reads 486 TFLOP/s
against the vendor's 575, and `linear:wgrad:cproj` reads 482 against 577. Both
shapes issue 200 output tiles: `5120 by 1280` is 40 tiles by 5, and `1280 by
5120` is 10 by 20. One tile is 128 rows by 256 columns, one block holds one
multiprocessor, and the H100 has 132 of them. 200 tiles over 132 slots leaves
68 blocks with two tiles and 64 blocks with one. The call then runs two waves
of tile time for one and a half waves of work, and a quarter of the slots wait
in the second wave.

**The headroom looked worth the work.** One call moves 214.7 GFLOP. At the
vendor's own 575 TFLOP/s that is 373 microseconds. The walk measured 442
microseconds, which is 1.19 times the balanced time, so a perfect balance was
worth about 16 percent of the row.

**The hypothesis, and the parts it reused.** A tile is the unit of work here,
and 200 does not divide 132. A smaller unit is one staged slice of one tile. A
`k` of 16384 holds 256 slices, so the same call holds 51200 units. Each block
takes a contiguous range of 388 units, and the makespan falls from 512 units to
388. The reduction a cut tile needs already existed: the split over the
contraction axis writes one fp32 plane a tile, the reduction pass sums planes
in a fixed order, and the emulated gate covered both. A host rule guarded the
change. A call takes a unit range only when the predicted gain beats 10 percent
and every block still owns a whole tile. Those conditions kept the wide shapes,
such as `linear:fwd:cls` with its 16384 tiles, on the grouped raster.

**What the hypothesis left out was the cache.** The grouped raster is not a
preference about order. A group holds about one wave of tiles, so the blocks
that run together read the same A panels and the same B panels. The second
level cache then holds those panels. A contiguous range breaks that property.
Block b starts at unit b times 51200 over 132, so neighbours start one and a
half tiles apart. The 132 blocks that run at once then span the whole tile
grid.

The traffic follows from that. For `linear:wgrad:fc` the concurrent set holds
all of A, which is 168 MB, and each block reads its own B panel of 8.4 MB. The
memory time of that traffic has a floor near 388 microseconds, and the compute
is 373 microseconds. The call therefore becomes memory bound, and the balance
cannot show. The estimate is the number that the design left out.

**The two readings.** One H100 80GB HBM3 at bf16, one run each, from the
benchmark under the H100 leg of the Modal image:

```bash
modal run tools/modal/app.py::gpu_job --name gemm_bench \
  --argv '["--shapes","production","--paths","cublas,wgmma","--json"]'
```

| Row | cuBLAS | Walk | Unit range | Ratio |
|---|---:|---:|---:|---:|
| `linear:wgrad:fc` | 360.4 us | 442.1 us | 667.7 us | 1.511 |
| `linear:wgrad:cproj` | 379.5 us | 446.1 us | 508.1 us | 1.139 |

The other thirteen rows of the sweep are the control, because the rule left
them on the walk. They summed to 8472 microseconds against the committed
entry's 8497, a ratio of 0.997. Every row of both runs verified against cuBLAS
at a relative error of zero, so the loss is the schedule and not the
arithmetic.

**One defect of the first try is worth its own line.** The cut tile needed
an fp32 store beside the output's own store, and the first version held both
behind one runtime branch. Every walk row then read 2.2 to 2.4 times its
baseline, because the pair of store bodies cost the accumulator its registers.
A template parameter removed that cost, and the control above is the read after
that fix. A change to the epilogue must therefore state one store body per
instantiation.

**What the measurement settles.** Three statements now hold for this tile.
Balance and locality cannot both hold at one and a half tiles a block. A
compact wave leaves a quarter of the slots idle, and a balanced range pays more
than a quarter in traffic. The split over the contraction axis cannot pay for
the gap either. Two fp32 planes a tile cost 8 percent at a split of two, and 20
percent at five, and those are the depths that would balance such a call.
The next lever on these rows is not the assignment. It is the epilogue,
because the body's fp32 store costs 28 percent where the vendor's costs 11.

The row `linear:fwd:cls` in the same sweep kept its 16384 tiles on the raster.
It read 2272 microseconds against the entry's 2219, which is the noise of the
shape and not a result.

### 2026-11-02 — the first iteration of the loop on `base` at the H100

The loop ran on `base` on the H100 with a cap of one iteration. These are the
commands of its deterministic half, in the order the loop runs them.

```bash
tools/nanochat pgo init --stage base --device h100 --iterations 1
tools/nanochat pgo measure --stage base --device h100 --point before
tools/nanochat pgo trace --stage base --device h100
tools/nanochat pgo analyze --stage base --device h100
tools/nanochat pgo measure --stage base --device h100 --point after
tools/nanochat pgo compare --stage base --device h100
```

The tree before the iteration measured 69.18 ms per step, 59209 tokens per
second, and 1.4845 percent MFU.

The trace put the host side of the step first: `driver_call_overhead` 0.3241,
`blocking_dtoh_scalars` 0.3197, `host_own_code` 0.2726, and `tiny_gemm_tile`
0.2172. The pair held two ideas:

1. one staged read per scalar array per pass, in `src/graph/model.cc`, replacing 32
   synchronous copies per step with two;
2. one batched GEMM per head in the grouped-query attention backward, in
   `backends/cuda/kernels/attention.cu`, replacing 2048 launches per step with a
   call per head.

The measurement returned 42.90 ms per step, 95496 tokens per second, and
2.3512 percent MFU. The gain was 38.0 percent of the step and 58.4 percent of
the MFU. The two points of the comparison do not overlap. Idea 1 alone
measured 64.76 ms and 1.5704 percent, which is 6.4 percent of the step. Two
runs of the unchanged tree differ by 9.1e-4 relative on the loss over 200
steps, which is the noise floor the gate now compares against. The profiler
itself cost 28 percent of the older 322 ms step, and 1.7 times this one.

### 2026-10-04 — the CPU baseline of base training, against the PyTorch reference

The pair of [CPU backend performance](#cpu-backend-performance) ran on the
workstation with no device, under the `train` sandbox profile: 800% CPU on 8
cores, 6 GiB of memory. The commands are that section's procedure, and the
numbers are the `cpu_train` entry of [baselines.json](baselines.json).

The host and the configuration of both runs:

- Host: 12 vCPU under WSL2, 7.8 GiB RAM. The GPU was not used.
- Sandbox profile: `train` (800% CPU, 8 cores, 6 GiB).
- Model: depth 4, dimension 256, 2 heads, 2 key/value heads, head dimension 128.
- Context length: 512. Window pattern: `L` (full attention).
- Device batch: 2. Total batch: 1024. Gradient accumulation: 1.
- Steps: 10. Warmup: 1. Evaluation, sampling, and saving disabled.
- Parameter count: 36,700,242. Estimated operations per token: 7.195896e7.
- Training tokens per run: 10,240.

The promoted backend reached the rate and the step time the entry's
`promoted_measurement` block states, against a step-time gate of 5 seconds, and
the three correctness tests of [the correctness
gate](#the-correctness-gate) passed. The first PyTorch run reached 1,049 tokens
a second, which is what named the thread oversubscription of `MKL_NUM_THREADS`.
