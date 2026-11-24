# The device GEMM package

`backends/cuda/gemm/` holds the device paths a GEMM call may take, and the
measurement that chooses among them. The seam entry points are not here:
`backends/cuda/gemm.cu` keeps `Gemm`, `GemmWgrad`, and `GemmScaledFp8` and asks
the paths in turn.

`docs/kernels.md` Part 3 is the design and the measured record. `docs/kernels.md`
Part 3 section 5 is the protocol a promotion follows. This document states what
the package holds and how to gate it.

## 1. The files

| File | What |
|---|---|
| `gemm_wgmma.cu`, `gemm_wgmma_launch.h` | The hand warpgroup body, and its two launchers (section 5) |
| `wgmma_tile.h` | The body's schedule, and every count derived from it |
| `cutlass_bf16.cu`, `cutlass_launch.h` | The vendor mainloop behind `Gemm` and `GemmWgrad` (section 2) |
| `cutlass_candidate.cu`, `cutlass_candidates.{h,cc}` | One kernel body, and the registry of four candidates (section 3) |
| `cutlass_fp8.cu` | The fp8 arm of the same mainloop (section 4) |
| `cutlass_kernel.cuh` | The vendor body's shared declarations |
| `cutlass_rules.h` | The decision table a promotion writes, and its lookup |
| `bench_shapes.{h,cc}` | The measurement rows, and every quantity each row derives |
| `gemm_benchmark.cc` | The sweep over two row families and four arms |
| `dispatch.{h,cc}`, `gemm_shape.h`, `linear_shape.h` | The resolved call, the closed row list, the judges, and the CUTLASS scheduler arguments |
| `gemm_gpu_test.cc` | The device gate of both mainloops |
| `gemm_bf16_only_main.cc` | The stand-in `main` an fp32 build compiles instead |

The primitives are `backends/cuda/kernels/hopper_ops.cuh`, which serves the
device, the emulation, and a host pass from one interface.

## 2. The vendor mainloop

`cutlass_bf16.cu` does not write a mainloop. It drives the one NVIDIA CUTLASS
supplies, and `docs/kernels.md` Part 3 section 2 states the fetch and the gates.

**What the package holds.**

| File | What |
|---|---|
| `cutlass_bf16.cu` | Eight CUTLASS kernel instantiations and the launch behind them |
| `cutlass_launch.h` | The two launchers, readable by a host pass |
| `gemm_shape.h` | The resolved call, and the rule of each device path |

**One tile, one schedule, eight kernels.** The tile is 128 by 256 by 64 with a
2 by 1 cluster. The builder chooses three stages for it, which is 215,040 B of
the 227 KiB a block may ask for. The eight kernels are the four operand
orientations of `GemmParams` times the two store types, because a layout tag and
an epilogue element are compile-time parameters. `dev/cutlass/README.md` records
the probe that found the tile and the constraint that removed the 64 by 256
candidate.

The object holds the seven mechanisms of `docs/kernels.md` Part 3 section 1.
`UTMALDG.3D` and `UTMALDG.3D.MULTICAST` copy the operands, `HGMMA.64x256x16.F32`
`.BF16` is the arithmetic, `UTMASTG.3D` stores C, and `USETMAXREG` splits the
registers between the warpgroups.

**The rule, and why it refuses.** The rule tests four conditions, in this order:
a non-empty extent, at least 4096 output elements, a stride in whole sixteen-byte
units, and a pointer on that boundary. The size condition is a measurement and
not a proof. A Tensor Memory Accelerator descriptor is built per call, so a shape
smaller than one tile loses to the launch it saves. The 5 by 12 Muon group is 60
outputs and stays on cuBLAS.

A refused call is not an error. cuBLAS keeps it, and the benchmark prints the
reason.

**Three settings are not the builder's defaults.**
`StageCountAutoCarveout` makes the builder size the pipeline from what the
epilogue leaves of the window, because a hand-written stage count did not fit.
`PersistentScheduler` keeps a block over a run of tiles, which is the half of the
scheduler the probe measured as the larger one. `LinearCombination` is one
fused visitor for `alpha * acc + beta * C`.

**The build states `sm_90a` on itself.** `cutlass_bf16` is the only target in the
tree that names an architecture, and `rules_cuda` takes it as a replacement for
the command-line value rather than an addition. The default build of `//...`
therefore stays at `sm_75` and compiles no Hopper code. The target also states
its own warning options, because the CUTLASS headers emit thousands of warnings
and the tree builds with `-Werror`.

**What is still not here.**
- A rate. `dev/cutlass` and this file measure nothing; `gemm_benchmark` does.
- An emulated leg. The engine maps the Tensor Memory Accelerator and the
  warpgroup instruction through `backends/cuda/kernels/hopper_ops.cuh`
  (section 9.5 of [simulator.md](../../docs/simulator.md)), and this adapter
  drives NVIDIA CUTLASS, whose instructions are its own inline assembly and not
  calls to that header. So `cutlass_bf16.cu` is card-only, and the off-device
  gate is the warpgroup body of section 5.
- The stream-K and grouped tiers.

## 3. The candidate registry and the sweep

`docs/kernels.md` Part 3 section 5.1 timed one kernel body against cuBLAS and
read 0.051 to 0.154 of it. Section 5.2 found the cause in the machine code: the
accumulator left the register file inside the k loop. Section 5.9 then found the
cause in the build and cleared it, so the four candidates are clean kernels at
this revision.

**What the package holds.**

| File | What |
|---|---|
| `cutlass_candidates.h`, `cutlass_candidates.cc` | The registry of four candidates, and the lookups a report and a command line use |
| `cutlass_candidate.cu` | One kernel body, compiled once for each candidate |
| `cutlass_bf16.cu` | The dispatcher: the choice of candidate, the device test, and the two seam entries |
| `bench_shapes.h`, `bench_shapes.cc` | The 29 measurement rows, and every quantity each row derives |
| `gemm_benchmark.cc` | The sweep: two row families, four arms, one protocol |
| `cutlass_rules.h` | The decision table and its lookup |

**Four candidates.** `wide-n` is the tile of section 2, kept because its 256
wide N suits the classifier, whose N is 32768. `balanced` halves N, which halves
the accumulator and is the candidate section 5.2 expects to survive. `deep-k`
doubles the k slice, for a long loop with few tiles. `tall-m` doubles M, for the
weight gradient. Each candidate is one compiler process. One source file holds
every kernel body, and the build compiles it once for each registry index. One
process therefore holds one candidate's eight instantiations, and never two.

**The spill gate needs no card.** `tools/gemm_spill_gate.py` reads the output of
`cuobjdump -sass` for each built object, and it refuses a candidate whose `LDL`
or `STL` instructions fall between its `HGMMA` instructions. It refuses a
candidate whose k loop calls out as well, which is the defect of section 5.9.
Section 5.2 took a card run and a hand inspection to find the defect; this gate
takes three minutes. Its `--sass` mode reads a text file, so its own test needs
no toolchain.

It ran on the first build, and every candidate spilled:

| Candidate | Tile | Stages | Kernels that spill | The worst instantiation |
|---|---|---:|---|---|
| `wide-n` | 128x256x64 | 3 | 8 of 8 | 8 HGMMA, 64 LDL, 64 STL |
| `balanced` | 128x128x64 | 5 | 8 of 8 | 8 HGMMA, 32 LDL, 32 STL |
| `deep-k` | 128x128x128 | 2 | 8 of 8 | 16 HGMMA, 32 LDL, 32 STL |
| `tall-m` | 256x128x64 | 3 | 8 of 8 | 16 HGMMA, 64 LDL, 68 STL |

The `wide-n` row states the two numbers of section 5.2 exactly. The gate
therefore reproduces that finding. The `balanced` row halves the count and keeps
the symptom. The spill is therefore not a property of the tile. Section 5.9
names the property it is: the target did not define `NDEBUG`, so the `assert`
of every vendored header became a device call, and ptxas serialized the
multiplies around it.

**The second run, with `-DNDEBUG`.** One rebuild of the same four translation
units reads clean for all of them:

| Candidate | Kernels that spill | The worst instantiation | Stack |
|---|---|---|---:|
| `wide-n` | 0 of 8 | 8 HGMMA, no local access | 0 B |
| `balanced` | 0 of 8 | 8 HGMMA, no local access | 0 B |
| `deep-k` | 0 of 8 | 16 HGMMA, no local access | 0 B |
| `tall-m` | 0 of 8 | 16 HGMMA, no local access | 0 B |

The same objects hold no `CALL.ABS.NOINC` and no ptxas warning. Section 5.9 of
`docs/kernels.md` is the measurement.

**The sweep.** `gemm_benchmark` measures four arms: cuBLAS, one candidate at a
time of the registry, the warpgroup body, and the shipped seam. Every arm runs
through the seam, so a measurement covers the wiring a training step takes.
Six steps bound the protocol, and each one answers a defect of the measurement
before it:

1. The operands are filled on the device. A two GiB row therefore costs no host
   copy, and the benchmark profile's host budget is 5 to 6 GiB.
2. One workspace serves every row. It is sized from the largest row that runs.
3. A row past the card's budget is reported as skipped, with its bytes and the
   reason.
4. The second-level cache is flushed before every timed call. The classifier
   operands are 63 MB and the cache is 50 MB, so a warm cache would choose the
   winner.
5. Every arm reports the minimum and the median of the rounds. The minimum
   compares with a committed baseline, and the median is what a decision
   reads.
6. Every candidate is checked against cuBLAS before its timing is reported. A
   small row compares every element; a big row reduces the squared norm of the
   difference on the device.

Steps 4 and 5 are `backends/cuda/kernels/testing/bench_protocol.h`, which
`dev/kernels/wgmma_bench.cu` times through as well. One header states the
window, the flush, and the pair of rows, so a row of this sweep and a row of that
probe report the same statistic. A measurement states two rows: the minimum under
the arm's own name, and the median in a `:median` companion.

**The build.** The target states `archs = ["sm_90a"]` for itself, as
`wgmma_bench` does, so a build of this binary with no flag is a Hopper build.
`.bazelrc` keeps its own default of `sm_75` for every other target.

`--self-test` proves the check itself: an identical copy must match, and a
perturbed copy must be rejected by name. `--rows measurement` runs the scaling
families of section 5.5, which say how a kernel scales and never select a
candidate. `--auto-iters` takes a row's iteration count from its own work, so a
round runs at least 50 ms.

**The decision table.** `cutlass_rules.h` maps a production shape to the arm the
sweep chose, in the order candidate, then the warpgroup body, then cuBLAS.
`tools/gemm_rules.py --write` writes the block from a `gemm_bench --json` report
of the production rows, and `--check` compares the committed block with the
report that produced it. The table is data, so a hand edit fails a gate instead
of changing a shipped decision. `dispatch_test` states that a written row keys a
shape of the closed list.

The run that writes the table states nine windows, because one window of three
calls is too noisy at the margin:

```bash
modal run tools/modal/app.py::card_job --name gemm_bench \
    --argv '["--rows","production","--rounds","9","--json"]'
```

A row near the margin moves by about half a point between runs at three
windows, which is a third of the 0.04 margin, so a near-tie crosses the line in
roughly one run in six. Nine windows cut that error by about 1.7. The report
states the count it used in `rounds`, and `tools/gemm_rules.py` prints it, so a
reader sees which noise the table came from. A rerun never rewrites the table:
the table is the record of the run that decided it.

**The card runs.** Two runs on an H100 80GB HBM3 measured both families at the
protocol above, one before the build flag of section 5.9 and one after. The numbers are the
`gemm_cutlass` and `gemm_scaling` entries of `docs/baselines.json`, and
`docs/kernels.md` Part 3 section 5.8 is the record. The first measured spilling
kernels, so its timings state the defect and not the adapter. The second reads
0.576 to 1.176 of cuBLAS on the production rows, and it promotes nine of them.
The candidates move from 84 to 96 TFLOP/s to 576 to 705.

- The best candidate on each production row reads 0.576 to 1.176 of cuBLAS. The
  gate asks for 0.95. Twelve rows are faster than cuBLAS and six are clearly
  slower.
- `wide-n` wins eight rows and `balanced` two. `deep-k` wins none at this
  revision. The 5 by 12 group refuses every candidate by the size rule, and
  `align:offset` refuses them by the pointer rule.
- cuBLAS holds 693 to 787 TFLOP/s above 4096, which is 70 to 80 percent of the
  peak. The candidates hold 576 to 705.
- The check accepted every measured arm, so no fast arm was wrong.

`tools/gemm_rules.py --write` wrote the 28 rows from the second report and
promoted nine of them, each by more than the 0.04 margin of section 5.4 item 5.
`CutlassCandidateFor` therefore serves those nine shapes and answers -1 for the
other 19. Three rows were faster than cuBLAS and stayed on it, because their win
is inside the margin. The flush also moved the cuBLAS column by 0 to 12 percent
against the warm cache entry it replaced. The classifier forward moved most,
because its operands are 126 MB against a 50 MB cache.

**The seam arm passed on the card.** `gemm_benchmark --seam` measured the shipped
path on all 28 production rows, and no row was rejected. The nine promoted rows
read 0.87 to 0.97 of cuBLAS, which is the promotion's gain in the path a training
step takes. Its first run found a defect in the protocol and not in a kernel. A
weight-gradient row states `beta = 1`, so one call accumulates one product. The
arm ran eleven calls and the reference ran one, so the check read ten times the
reference. The reference now runs the same count.

**A third run reproduced the spread, and one promotion sits on the boundary.**
The confirmation run of the production rows moved the cuBLAS column by -3 to +9
percent, which is the spread the 0.04 margin exists for. Three rows changed
which candidate they would pick, and
`linear:fwd:cproj` fell under the 0.04 margin: it was promoted by 4.59 percent
and this run would keep cuBLAS.

Four further runs of that one row, alone at the same protocol, read 4.28, 4.89,
4.50, and 4.41 percent. The win is 4.4 percent with a spread of half a point, so
the promotion is the better guess and the table stands as the record of the run
that wrote it. What the spread fixes is the sample: one window of three calls is
too noisy at the margin, so the run that writes the table states nine windows.
`docs/kernels.md` Part 3 section 5.4 item 5 states the measurement.

**What is still not here.**

- The crossover of section 5.6 item 3. `kCutlassMinOutputElements` is still an
  argument, and no sweep varies it.
- The six rows the candidate loses. `linear:wgrad:kv` at 0.576 is the worst, and
  a tile with a short N is the shape they ask for.
- A candidate that wins above 8192 on a square shape. cuBLAS keeps 0.81 of the
  lead there, because the operands leave the second-level cache.

## 4. The fp8 arm

`docs/kernels.md` Part 3 section 3 is the record. This section states what the
package holds, why the tile is not the bf16 `wide-n` row, and what is still open.

**What it is.** `cutlass_fp8.cu` puts the seam's `GemmScaledFp8` on the same
warp-specialized mainloop with an fp32 accumulator. It carries all three forms
the seam issues: the forward at E4M3 by E4M3, and the dgrad and wgrad at E5M2 by
E4M3. Two seam entries exist, one for each store form. Only an fp8 build
compiles the target, and only an fp8 build of `gemm.cu` calls it, through
`if constexpr (kFp8Build)`.

```bash
tools/nanochat build --config=cutlass --config=cuda --config=fp8 \
  --@rules_cuda//cuda:archs=sm_90 //backends/cuda/gemm:cutlass_fp8
```

**The scale never reaches the host.** `GemmScaledFp8` states one scale for each
operand as a device pointer. One single-thread launch forms
`alpha * scale_a[0] * scale_b[0]` into a device float, and the epilogue reads
alpha from that address through the fused `LinearCombination`. Beta stays a
by-value scalar. The slot is four bytes, allocated once for the thread, and it is
not part of the CUTLASS workspace, because the epilogue reads it while the
kernel runs.

**The forward tile is `balanced`, not `wide-n`, and a host test said so.** The
fp8 accumulation path of CUTLASS keeps two fp32 accumulators, because it promotes
one into the other every `mma_promotion_interval` k blocks. At 256 wide N and two
warpgroups one accumulator is 128 registers. Both kernels of the first build read
168 registers with a 256 byte stack frame, and `tools/gemm_spill_gate.py` found
the accumulator in local memory inside their k loops.

| Form | Tile | Stages | Registers | Stack | Spill gate |
|---|---|---:|---:|---:|---|
| forward, `wide-n` | 128x256x64 | 3 | 168 | 256 B | 2 of 2 kernels spill |
| forward, `balanced` | 128x128x64 | 5 | 168 | 0 | clean |
| dgrad | 128x128x128 | 2 | 168 | 8 B | clean |
| wgrad | 128x128x128 | 2 | 168 | 0 | clean |

The fp8 operand is one byte. Five stages of the `balanced` tile stage 81920 B of
the 227 KiB window, and two stages of a 128 deep slice stage 65536 B.

**The backward forms need a deeper k slice.** The two backward calls are not
K-major in both operands. CUTLASS therefore stages the awkward operand through
its transposing collective, and that path is unreachable at a k slice of 64. A
probe instantiation reported `RS loops require more than 2 MMA k-iterations for
correctness` for the dgrad form, and `Invalid warp thread shape` for the wgrad
one. At a k slice of 128 both compile, and `kFp8BackwardTile` states that slice.
The 8 bytes of stack on the dgrad kernel is not the accumulator: the gate reads
no local access between two multiplies.

**The gate needed `QGMMA` to see the body.** `tools/gemm_spill_gate.py` looked
only for `HGMMA`, the bf16 and fp16 multiply, so an fp8 body read as "no k loop
to check" and passed unseen. Hopper spells the eight-bit multiply `QGMMA`. The
gate accepts both prefixes now, and its `cutlass_fp8` directory label names the
arm, which has no registry index.

**Every form the seam issues is covered, and no other is.** `CallSupported` reads
one rule from `gemm_shape.h`, `Fp8ScaledFormSupported`, which maps a pair and an
orientation to a form. The forward is E4M3 by E4M3 and K-major in both operands,
the dgrad is E5M2 by E4M3 with A K-major, and the wgrad is E5M2 by E4M3 with A
M-major. A call with another pair or orientation is refused, and cublasLt keeps
it. The arm is therefore four kernels and not eight: the two forward stores, the
dgrad at the compute type, and the wgrad at fp32.

The benchmark states the pair from the row's own orientation through the same
rule. Without that it stated E4M3 for every row, so every backward row was
refused and both of its fp8 columns timed cublasLt.

**Nothing is promoted.** `NANOCHAT_GEMM_FP8=cutlass` is the only way a shipped
call reaches the arm, and a training run does not set it. `gemm_benchmark --fp8`
sets it for the arm it times and clears it afterwards. A promotion needs a card
run against the tolerance and the margin of section 5.4.

**The measurement.** `gemm_benchmark --fp8` quantizes each row's own operands
with the seam's `QuantizeFp8`, then times the same call on cublasLt and on the
arm. It needs an fp8 build and a Hopper device, so the binary is built twice:

```bash
tools/nanochat build --config=cuda --config=fp8 \
  --@rules_cuda//cuda:archs=sm_90 //backends/cuda/gemm:gemm_benchmark
```

A host that builds one CUTLASS target at a time adds `--config=cutlass`, which
is the host-local cap of [build.md](../../docs/build.md).

The card route runs through the app's fp8 image. `tools/modal/app.py` holds a
third leg, `H100_FP8`, and one card job on it:

```bash
modal run tools/modal/app.py::card_job --name gemm_bench_fp8 \
  --argv '["--rows","production","--json"]'
```

The leg is not in `LEG_ORDER`, so the post-training chain never runs it, and both
chain legs keep fp32 and bf16.

**The measurement ran, and the arm is behind on four rows of five.** One run of
the fp8 image on an H100 80GB HBM3 measured the arm against cublasLt:

| Row | cublasLt | The arm | Fraction |
|---|---:|---:|---:|
| `linear:fwd:cls` | 1.2531 ms | 1.6689 ms | 0.751 |
| `linear:fwd:cproj` | 0.1795 ms | 0.2190 ms | 0.820 |
| `linear:fwd:fc` | 0.2074 ms | 0.2479 ms | 0.837 |
| `linear:fwd:q+proj` | 0.0662 ms | 0.0731 ms | 0.906 |
| `linear:fwd:kv` | 0.0424 ms | 0.0411 ms | 1.031 |

The gate asks for 0.95. One row meets it, by 3 points, which is inside the margin
of `docs/kernels.md` Part 3 section 5.4, so nothing is promoted. The rows are the
`gemm_fp8` entry of [baselines.json](../../docs/baselines.json).

**Two limits bound the run, and the library states the first.** cublasLt answers
status 15 for every operand form but the K-major pair, so the Muon rows and the
two backward families carry no measurement. `src/ops.cc` calls the same seam
entry for the dgrad and the wgrad, so on Hopper the tier's own backward path ends
in that answer. The second is ours: the two backward instantiations faulted on
the card with an illegal memory access, so the arm states the K-major pair only.
The benchmark applies both limits before it calls, and prints `fp8 arms skipped`
for a row outside them.

**The host gate.** `//backends/cuda/gemm:dispatch_test` checks the arm's verdict
without a card and without the vendor header. It covers the accepted dense call,
the four refusals in their order, and the fp8 row alignment that separates that
arm from bf16. It also covers the batch refusal, the tile fields, and the staged
bytes.

## 5. The warpgroup body

`docs/kernels.md` Part 3 section 4 is the plan and the record. This section states
what the package holds, what the body takes, and what a card read.

**The files.** `wgmma_tile.h` states the schedule and every count derived from
it. `gemm_wgmma.cu` states the body: one k loop, one pipeline, one epilogue, and
three instantiations. `gemm_wgmma_launch.h` states the two launchers. The
primitives are `backends/cuda/kernels/hopper_ops.cuh`, which serves the device,
the emulation, and a host pass from one interface. The translation unit compiles
in 19 seconds, and it holds no vendor header.

**One schedule.** A block owns 128 rows by 256 columns of C, over a k slice of
64 and a pipeline of three stages. Two consumer warpgroups own 64 rows each and
issue the whole 256 columns, and one producer warpgroup issues every copy. The
window is 148,480 B and the store buffer beside it is 65,536 B, so a block asks
for 214,016 B of the 232,448 B the part allows: one block holds a multiprocessor.

**Three instantiations, and the pass each one serves.**

| The form | `A` stored | `B` stored | C | The pass |
|---|---|---|---|---|
| `nt` | m by k | n by k | bf16 | The Linear forward |
| `nn` | m by k | k by n | bf16 | The Linear input gradient |
| `tn` | k by m | k by n | fp32 | The Linear weight gradient |

The orientation is stated twice: the descriptor states the two offsets, and the
instruction's last two immediates state the orientation. A body that states one
without the other reads the wrong bytes and returns a wrong answer, which is what
the first card run of the two mn-major forms did.

**The eight conditions, and the six names.** `JudgeWgmma` in `gemm_shape.h`
states them. The names are what the stop prints and what the benchmark's column
spells.

| The condition | The refusal |
|---|---|
| One of the three forms, at the store type that form pairs with | `form` |
| A batch of exactly one | `batch` |
| `m` a multiple of 128, and `k` a multiple of 16 | `tile` |
| Every leading dimension on 16 bytes | `stride` |
| Every pointer on 16 bytes | `pointer` |
| A device at `sm_90a` | `device` |

**A refused shape stops.** The seam returns void, so the failure is a stop and
not a status. `StopOnWgmmaRefusal` prints the shape, the condition, and the
correction, and it exits. It runs before a map is built and before a launch, so a
refused shape costs no card time. The benchmark asks the same judge first, so a
sweep reports the refusal and continues.

**The gates, and what each one read.**

```bash
tools/nanochat build --config=hopper //backends/cuda/gemm:gemm_wgmma
python3 tools/gemm_spill_gate.py        # the built object
tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test
modal run tools/modal/app.py::card_job --name gemm_check
modal run tools/modal/app.py::card_job --name gemm_bench \
  --argv '["--rows","production","--arms","cublas,wgmma","--rounds","9","--json"]'
```

The first three need no card. The spill gate reads three k loops with no `LDL`,
no `STL`, and no stack frame. The emulated leg runs the real source against a
host reference in double, over the three forms, both stores, a k tail, and a
ragged column panel.

**The card read.** The device gate passed every case on an H100 80GB HBM3. The
sweep reads 0.279 to 0.986 of cuBLAS over the 15 served rows, at 0.136 to 0.803
of the card peak, and the `gemm_wgmma` entry of `docs/baselines.json` holds the
rows. Nothing is promoted: the arm runs only when `NANOCHAT_GEMM_LIB` names it.

**What the seam does with the reading.** A shipped call answers by class. `m` a
whole number of the tile's rows, `k` a whole number of atoms, and a batch of one
is the body's class: such a call runs on the body, and one the body cannot take
stops at the host with its shape and its condition. A call outside the class
keeps the library, and that is decoding's one-token step, evaluation's batch of
prompts, and the attention family's products over the (batch, head) axis. The
Muon product reaches `MuonBatchedGemm` in its own family's file, so it is not
one of the callers of either path.

`NANOCHAT_GEMM_LIB` still names an arm for a measurement: `cublas` for the
reference, `cutlass` for a vendor candidate, and `wgmma` for the body. A gate
states its reference with `cublas`, because a gate that asked the seam for a
reference would be asking the body to check itself.

**Four mechanisms bought that reading.** `RasterTile` walks the grid in groups
of about one wave, so the resident blocks share operand panels through the
second-level cache. The body states two schedules. A call that walks several
tiles runs three stages with the store buffer beside the window, because the part
holds 227 KB and a fourth stage beside a 64 KB store does not fit. A call that
splits owns one tile a block, so its store lies over the window and it keeps four
stages. A block walks several tiles, so the fill is paid once a call and a
tile's last store drains under the next tile's products. And `SplitFor` states
the split over the contraction axis: a call whose tiles leave the card idle takes
several blocks a tile, each over a range of the axis, and `WgmmaReduceKernel`
sums the partial planes in fp32. `NANOCHAT_WGMMA_SPLIT` names the count for a
measurement or a gate, and the rule states it otherwise.

**The pass a split pays for is a kernel of its own, and its shape matters.**
Sixteen blocks a tile and one sixteen-byte request a lane read the pass at 3.27
and 2.60 TB/s on the two rows that split. Four blocks a tile and a scalar a lane
read it at 593 GB/s, which held 41 percent of `linear:wgrad:kv`. The trace and
the two changes are in [../../docs/kernels.md](../../docs/kernels.md) Part 3
section 6.2, and `gemm_profile` is the card job that measured them.
## 6. The gates

| Gate | Command |
|---|---|
| Off device: the body, the block runtime, both stores | `tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test` |
| The row list, the verdict, the arm switch, the seam's defaults | `tools/nanochat test //backends/cuda/gemm:dispatch_test` |
| The candidate registry, and the measurement rows | `tools/nanochat test //backends/cuda/gemm:candidate_registry_test //backends/cuda/gemm:bench_shapes_test` |
| Device: both mainloops against cuBLAS on every contract case | `tools/nanochat test --gpu --config=hopper --config=bf16 //backends/cuda/gemm:gemm_gpu_test` |
| Rate: the four arms over the closed list | `tools/nanochat bench -- bazel-bin/backends/cuda/gemm/gemm_benchmark` |
| The spill: no candidate keeps its accumulator in local memory | `python3 tools/gemm_spill_gate.py` |

The device gate runs the two mainloops over one comparison. The vendor mainloop
takes its own table, at shapes its alignment rule accepts. The warpgroup body
takes its class. Both need `--config=bf16`, because their operands are bf16. A
refusal counts as a failure there, so a case in a table is a case the mainloop
claims to serve.

The emulated leg runs the real `gemm_wgmma.cu` through the block runtime. It
checks the three forms, both stores, a k tail, and a ragged column panel. It
cannot check a bank conflict, the register count, the occupancy, or the wait: the
emulator's `__pipeline_wait_prior` is a no-op, so one call carries that risk.

The device gate runs on an NVIDIA H100 80GB HBM3 at `sm_90a` and bf16. On Modal:

```bash
modal run tools/modal/app.py::card_job --name gemm_check
```

**A precision build is a selection, not a flag in a source.** The vendor and
body sources join a bf16 or fp8 build, and the fp32 build holds neither. A
stand-in `main` keeps the two GPU labels in every test list.

