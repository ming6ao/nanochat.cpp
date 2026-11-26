# Kernels: the seam, its tiers, and the hand-written bodies

This document states the kernel seam a backend answers, the four tiers its
entries fall into, and the two hand-written bodies that ship on the GPU: the
warpgroup GEMM and the two row-kernel designs.

The seam is `include/nanochat/kernels.h`. It is frozen and architect-owned,
and every backend implements it whole.

## The seam and its four tiers

The tier of an entry says who supplies the work.

| Tier | Content | Supplied by |
|---|---|---|
| Primitive | the twenty entries named below | the backend |
| Stateful | `AdamWUpdate`, `MuonUpdate` | the backend, for training, declared by a bit |
| Composition | `RmsNorm`, `QkPrep`, `Classifier`, the value gate, `GradNorm`, `ScalarDot`, `SumFp32` | `src/ops.cc`, once, for every backend |
| Fused override | a single-kernel replacement for one composition | a backend, optional, behind a capability bit |

The tiers are separate because the owners differ. The composition tier is
`src/ops.cc`, and the Workflow workstream owns it. The stateful tier is
`src/optim.cc`, and the Optimizer workstream owns it. A fused override belongs
to the backend that writes it.

The optimizers are not compositions. `AdamWUpdate` carries per-parameter-group
moment state, and `MuonUpdate` runs a batched GEMM and the Newton-Schulz
iterations.

### The primitive tier

Six utilities: `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize`, and
`GetCaps`. Twelve required arithmetic entries: `Gemm` and `GemmWgrad`;
`RowReduce` and `SpanReduce`; `PointwiseForward` and `PointwiseBackward`;
`EmbeddingForward` and `EmbeddingBackward`; `AttentionForward` and
`AttentionBackward`; `SmearForward` and `SmearBackward`. Two optional fp8
entries add `QuantizeFp8` and `GemmScaledFp8`.

The tier boundary is what a backend supplies, not what it computes by hand. A
primitive that delegates to a library is still a primitive: `Gemm` calls
cuBLAS on CUDA and a reference loop on the CPU.

`Attention` stays primitive. Its iteration space is T x T, and no composition
of the other primitives reproduces its tiling without materializing a T x T
tensor. The required variant is causal, group-query, full context, and sliding
window, at one tile size. The only model in the tree uses the sliding window,
so a full-context-only attention cannot run it.

The two reductions are separate entries on purpose. A per-segment reduce is a
coalesced scan inside one work group. A ragged reduce to one scalar is a
device-wide reduction over a list the device reads itself. They are different
algorithms with different correctness risks, and a device may run them on
different units.

### The published partition

Every entry of the seam, with its tier. The seam has 33 symbols, and this table
classifies all 33. `caps.json` carries no utility or primitive inventory because
the linker requires the complete seam. This table is the readable tier view.

| Entry point | Tier | Note |
|---|---|---|
| `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize`, `GetCaps` | primitive | the six utilities |
| `Gemm` | primitive | cuBLAS on CUDA, a reference loop on the CPU |
| `GemmWgrad` | primitive | accumulates into fp32 parameter gradients |
| `RowReduce` | primitive | per-segment scalars, with a combine op and an offset |
| `SpanReduce` | primitive | a ragged list in device memory to one scalar |
| `AttentionForward`, `AttentionBackward` | primitive | causal, group-query, full and sliding window |
| `PointwiseForward`, `PointwiseBackward` | primitive | one closed op-code table, grown additively |
| `EmbeddingForward` | primitive | the gather |
| `EmbeddingBackward` | primitive | the scatter-add |
| `SmearForward`, `SmearBackward` | primitive | the bigram residual and its backward |
| `QuantizeFp8`, `GemmScaledFp8` | primitive | optional, behind the `fp8_storage` and `fp8_gemm` bits |
| `AdamWUpdate`, `MuonUpdate` | stateful | required for training |
| `RmsNormForward`, `RmsNormBackward` | composition, plus fused override | sum of squares through a row reduction, then pointwise |
| `QkPrepForward`, `QkPrepBackward` | composition, plus fused override | a row reduction on `head_dim`, the rotation, the scale |
| `ClassifierForward`, `ClassifierBackward` | composition, plus fused override | softcap and cross-entropy through pointwise and a row reduction with a vocabulary offset |
| `ValueGateForward`, `ValueGateBackward` | composition, plus fused override | a small gate network over pointwise |
| `GradNorm` | composition | `SpanReduce` across several spans |
| `ScalarDot` | composition | `SpanReduce` with a second operand |
| `SumFp32` | composition | the fp32 loss sum with no second operand |

The `RowReduce` descriptor is unproven. The CPU backend wrote `RmsNorm` forward
and backward as compositions over `RowReduce` and `Pointwise` alone. It compared
them with the fused family at the fp32 parity bound. Two call sites needed a
field the descriptor lacks.

The backward's dot, `sum x * dy`, has no combine op and no second operand, so the
composition reaches the polarization identity in two `kSumSq` calls. The
classifier's vocabulary offset has no segment pitch, so a `padded_vocab_size` row
takes one call per row. Both findings are reported to the contract owner, and
neither is patched. An additive seam change is owed. The tests that state the
limits are `TestRmsNormComposition` and `TestRowReduceClassifierOffset`.

A composition supplies its own backward as one unit, because
[model.md](model.md#no-autograd-engine), so a fused backward is derived and
tested as one unit.

### The fallback chain

For each composition the planner resolves one implementation:

```text
if the backend declares the fused override bit and the shapes match:
    use the override
else:
    use the composition
```

Three conditions keep the chain honest.

1. **The composition defines the semantics.** A fused override is an
   optimization, and both paths satisfy the same fixture within the record
   classes of [testing.md](testing.md#oracle-fixtures).
2. **`src/ops.cc` is the composition tier.** Every function there is
   expressible over primitives alone, and each fused family lives in the
   backend as an override.
3. **The resolution happens once.** The planner records the choice, and a launch
   reads the plan.

The consequence for the CPU backend is deliberate. It is primitives plus
compositions, and its fused families are unreachable: its `caps.json` declares
no `override_*` bit, so the planner resolves every composition to the
composition path. The fused symbols that remain in `backends/cpu/kernels.cc`
go once `src/` calls the composition instead. The fixtures prove that the
values stay inside the committed tolerance.

### When a composition cannot express its backward

A composition becomes the definition of a fused family only if its backward is
writable over primitives. Today a backward saves state inside the kernel:
`QkPrepBackward` recovers the norm statistics from the saved forward `q` and
`k`, and `ClassifierBackward` reads the saved logits. A composition makes the
same decision at the composition level.

When a composition's backward needs an operation the primitive set lacks, add
the missing primitive. Do not keep a fused family. A new primitive serves
every future composition, and a fused family serves one composition and must
be reimplemented on every backend.

Two conditions bound the rule. A composition declares its saved slots, which
are static and named in [model.md](model.md), so a fused override and a
composition share a workspace. `Attention` is the exception, and it is already
primitive: a backward that needs a T x T intermediate is not a composition.

Before a fused override is removed, its composition backward matches the fused
backward's trace at the `T1 GPU correctness` shapes, within tolerance.

### The seam version

The seam version lives in the `include/nanochat/kernels.h` header comment. It
rises once per change set under the evolution rules of
[model-bringup.md](model-bringup.md#evolution-rules). An addition is free, a
removal needs one deprecation release, and a meaning change needs a new name.
The contract model below states what the one version covers.

### A parameter check in a debug build

The seam has no failure channel, so a bad parameter is a wrong number rather
than a status. `src/kernel_params_check.h` gives a composition in `src/ops.cc`
one way to state what the family it calls assumes, and a debug build then names
the boundary and the condition that a caller broke.

A release build pays nothing: under `NDEBUG` the macro is `((void)0)`. The check
calls no kernel, reads no device memory, and waits for nothing, so a debug build
keeps the asynchrony of a release build. A `ScalarArg` that the caller keeps on
device passes unchecked, because reading it would add the host round trip the
check exists to avoid.

### The contract model

The seam stays one contract with one version. One backend build implements the
complete `include/nanochat/kernels.h` header. It does not pin a version per
family. A missing seam symbol fails at link time.

The header preamble records the seam version. Each in-tree `caps.json` file pins
the version its backend implements. `tools/contract_vocabulary.py --check`
compares those pins with `kKernelSeamVersion`. A backend cannot ship a partial
seam with a composition fallback. Its bring-up cost covers the whole seam
([the primitive tier](#the-primitive-tier)).

## The GEMM: the warpgroup body and cuBLAS

The tree asks one device path for a GEMM call and keeps cuBLAS for every call
it does not take.

1. The hand warpgroup mainloop of `backends/cuda/gemm/gemm_wgmma.cu`. It is the
   shipped answer for every call of its class ([the hand warpgroup mainloop](#the-hand-warpgroup-mainloop)).
2. cuBLAS, through the seam's `Gemm`, `GemmWgrad`, and `GemmScaledFp8`.

**The arithmetic, the plan, the tile loop, and the results of this section are
removed.** They held the Hopper mainloop that the tree borrowed from NVIDIA
CUTLASS, its scaled fp8 arm, the candidate registry, and the sweep that
promoted a candidate onto a shape. The five candidates cost eight vendor
instantiations each and several minutes of compile time per target, and the
measurement never gave a promoted row more than 1.18 of cuBLAS. The vendor
headers left the tree in this revision, so the numbers stay where they were
and only these sections are missing. [the rate backlog](#the-rate-backlog)
keeps the rate record and the levers that survive.

No frozen header changes, and the seam gains no entry point: `Gemm`,
`GemmWgrad`, and `GemmScaledFp8` hold every signature these paths need.

The seam names no vendor library. Which of the three entry points a backend
serves itself, and which it delegates to the CPU backend, is that backend's
**library policy**, and `Caps::has_cublas` states it. cuBLAS is therefore an
arm of one entry point inside one backend, and it is not a layer of the tree.

The warpgroup body is a measurement switch and not a build:
`NANOCHAT_GEMM_LIB` names the library arm for an A/B run, and an unset
variable leaves the body.

### The hand warpgroup mainloop

**The performance class, and why a call stops.** The seam answers one path for
a call of its class and cuBLAS for every other call. It also answers a third
question before it dispatches: is this call worth the GPU at all. The rule is
`backends/cuda/gemm/gemm_class.h`, and it holds three conditions.

1. **The pipeline depth.** A contraction axis shallower than two staged slices
   has no steady loop to overlap the fill with. That is a property of the
   schedule and not of a GPU, so it holds everywhere.
2. **The launch bound.** The call's whole arithmetic at the declared peak must
   cost at least five launches. Below that the dispatch is the measurement.
3. **The store exposure.** The call's roofline bound, which is
   `min(peak, intensity * bandwidth)`, must reach half the declared peak. A call
   under it moves three bytes for every two it reuses.

A call the rule refuses **stops at the host and ends the process** with the
rule, the shape, both numbers, the device rate, and the one change that clears
it: rows to a stated count, `k` to a stated depth, or a statement that no `k`
clears the rule at that width. There is no fallback and no switch.

**Two rules stop on a measured shape only.** The depth rule is structural, so
it stops any call of the body's class. The two rate rules compare against
`docs/baselines.json`, and that file holds a measured fraction of cuBLAS for
the closed list and for nothing else. So a rate refusal stops a closed-list
shape, which the `gemm_wgmma` entry covers. Any other call keeps the body and
its verdict is reported by `CheckConfigGemmClass` before a run states a larger
batch.

**The two constants are calibrated, and the calibration is in the gate.** With
`kIntensityShare = 0.5` and `kLaunchMultiple = 5` the tightest shipped row,
`linear:wgrad:kv`, keeps 2.7 times the intensity margin and 1.8 times the
launch margin. A rule tightened past those numbers would end a training run at
its first step, so `//backends/cuda/gemm:gemm_class_test` states both. The
same gate states the shapes the rule refuses, and `bench_shapes_test` states
that no row of the measurement sweep is one of them: a refused shape cannot be
a row, because it would stop the sweep instead of failing a check.


**Status.** Steps 1 to 5 have run, and the rate work took six tries: the
raster and the deeper pipeline, the split over the contraction axis, the
reduction pass that split pays for, and a walk over the tiles. The body is 128
by 256 by 64, three instantiations over the three operand forms, a producer
warpgroup, a bulk store, and a grouped raster. It states two schedules ([the
walk that pays the fill once](#the-walk-that-pays-the-fill-once)). A walk runs
three stages with the store beside the window. A split call runs four with the
store over it. Two other schedules for the walk were measured and refused, and
[the walk that pays the fill once](#the-walk-that-pays-the-fill-once) states
them. The device gate passed on an H100 80GB HBM3 over all three forms and
both stores. The GPU row is the `gemm_wgmma` entry of
[baselines.json](baselines.json): 0.807 to 1.024 of cuBLAS over the 15 served
rows at a mean of 0.894, with `linear:wgrad:kv` and `linear:dgrad:fc` at or
past parity, and every row in the performance class of the section above. [the
pass the split pays for](#the-pass-the-split-pays-for) states the last change,
which held 41 and 25 percent of the two rows that split. Step 6 is held at the
boundary the operator set: the judge and the host stop are in, the library
path stays for the Muon product, and the removal waits for that product to
have a home of its own. This revision replaces the eight steps and the refusal
design of the first plan.

Four things changed. The work is the big tensor shapes. A second kernel is a
cost to avoid. The library is a baseline, so a shape the body cannot take
stops at the host. And the Muon product is the benchmark's own question, which
the model answers later.

The subject is the warpgroup body: a hand-written kernel on the warpgroup
instruction. The compile cost decided it. One candidate translation unit of
the vendor route held 523,446 preprocessed lines and compiled in 4:16 on the
development host, and the whole vendor arm took 44 minutes there. The body is
one translation unit of 38,279 lines and compiles in 19 seconds. The vendor
arm left the tree in this revision, so the body is the one device path.

**The four decisions of this revision.**

1. **One schedule, and no registry of its own.** The body states one tile and
   one pipeline depth. It takes no cluster, so the launch form stays the tree's
   one launch. No shape selects another schedule of the body, and the vendor
   registry that would have chosen one is gone.
2. **One body, three instantiations.** The forward stores bf16 from a
   transposed second operand, the input gradient stores bf16 from a plain one,
   and the weight gradient stores fp32 from a transposed first operand. Each
   instantiation serves five rows of the closed list, and the batch axis is not
   one of them. Those 15 `linear` rows are the class.
3. **The Muon product is the benchmark's family, and not a GEMM row.** The
   benchmark states its own Muon shapes. It names the smallest square product
   whose rate is within the margin of the best rate of the set, and the model
   then follows that answer.
4. **A shape the body cannot take stops at the host.** The check runs before the
   operand maps are built and before any launch, so a refused shape costs no GPU
   time and no library call. It prints the shape, the condition, and the
   correction, and it stops. The seam returns void, so the failure is a stop and
   not a status. The stop is a local helper beside the judge, modelled on
   `nanochat::RequireSandboxOrDie` in `include/nanochat/sandbox.h`, so the
   package gains no logger edge.

**What the body replaces.**

1. **A refusal replaces the fallback inside the class.** cuBLAS keeps no call of
   the class, and it keeps every call outside it.
2. **The fp8 tier is refused and withdrawn** in
   [versions.md](versions.md), because its arm is parked and the
   library leaves. The k-split, which stream-K also supplies, is the backlog item
   of the rows that under-fill the GPU ([the walk that pays the fill once](#the-walk-that-pays-the-fill-once)).
3. **The device floor is `sm_90a`,** so the T4 leaves the supported list.
4. **The closed shape list stops being a routing table.** It becomes the
   benchmark manifest, the seam reads no table, and the Muon rows move into a
   family that the benchmark states for itself.

The warpgroup body is the emulated leg of the package, because the emulation
engine maps the mechanisms it calls. It serves every row of the class.

**Why the rate is reachable.** Phase 0 measured the instruction at 98.3
percent of the GPU peak with no data movement, over the 1280 by 1280 by 1280
shape. cuBLAS holds 693 to 785 TFLOP/s on the rows above 4096, which is 70 to
79 percent of the declared peak. The instruction is therefore
not the ceiling. The copy, the shared layout, the pipeline depth, and the
store hold the gap, and each one is a mechanism of [the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop).

**What the tree holds, after steps 1 to 4.**

| Item | State |
|---|---|
| `backends/cuda/gemm/wgmma_tile.h` | The schedule: 128 by 256 tile, two consumer warpgroups and one producer, k slice 64, three stages, the store buffer beside the window, and the register budget of the two roles |
| `backends/cuda/gemm/gemm_wgmma.cu` | The body: the tiled copy, the three-stage handoff, the `m64n256k16` product at three operand forms, the producer warpgroup, `setmaxnreg`, and the swizzled bulk store. One translation unit, 8.9 KB of object |
| `backends/cuda/kernels/hopper_ops.cuh` | The atom at `m64n256k16`, `m64n128k16`, and `m64n64k16`, the tiled copy and its bulk store, the `mbarrier`, `setmaxnreg`, and the two orientations of a descriptor. The emulator links this header, so it serves two workstreams |
| `//backends/cuda/gemm:gemm_wgmma` | Builds at bf16 and `sm_90a` in 19 seconds |
| `tools/cuda_sim/emu:gemm_wgmma_emu_test` | The off-device gate, in the default loop: nine cases over the three forms, both stores, a k tail, a ragged column panel, and the alpha and beta terms |
| Mechanisms 1 to 6 of [the hand warpgroup mainloop](#the-hand-warpgroup-mainloop) | Present. The pipeline is three deep, and the seventh mechanism, the cluster, is out of this pass |
| Mechanism 7 of [the hand warpgroup mainloop](#the-hand-warpgroup-mainloop) | Absent: the cluster, the multicast copy, and the tail. The launch form states no cluster dimension, the emulation states that the multicast forms of the bulk copy are outside its first cut, and one block holds a multiprocessor at 214,016 B |

**The schedule.** One tile, and every count below is derived from it. A
schedule that asks for a window the part cannot hold fails a static assert in
`wgmma_tile.h` and not a GPU run.

| Count | Value | The reason |
|---|---|---|
| The tile of C | 128 by 256 | Two warpgroups. Each one owns 64 rows and the instruction's whole 256 columns |
| The k slice | 64 | Four `k16` atoms, which is one 128-byte swizzle span of a staged row |
| The depth | 3 stages | A stage is 48 KiB. A fourth stage and the store buffer do not both fit |
| One stage of A, of B | 16 KiB, 32 KiB | 128 by 64 by 2 B, and 256 by 64 by 2 B |
| The window | 148,480 B | Three stages, both barrier sets, aligned to 1,024 B, which is the span the 128-byte swizzle repeats on |
| The store buffer | 65,536 B | The whole of C at bf16, or half of it at fp32 |
| The shared total | 214,016 B | Inside the 232,448 B opt-in limit, and above half of it, so one block holds a multiprocessor |
| Threads | 384 | One producer warpgroup and two consumer warpgroups, which is the granularity `setmaxnreg` needs |
| The accumulator | 128 registers a thread | 64 by 256 over 128 threads, so the producer gives its share back |
| Arithmetic intensity | 85 flop a staged byte | 4.19 MFLOP against 49,152 B |

Three consequences follow, and each one is part of a step and not a
preference.

- **The fp32 store leaves in two halves.** A 128 by 256 fp32 exchange tile is
  131,072 B, and it does not fit beside three stages. The store buffer is
  65,536 B, one consumer warpgroup's whole tile at bf16 or half of it at fp32,
  so the epilogue writes thirty-two rows to each region, bulk-stores them, and
  repeats. The bf16 store needs no split.
- **The window sits on a kilobyte, not on a hundred and twenty-eight bytes.**
  The descriptor states a base offset of zero, so the copy engine's fill and the
  instruction's read must agree about the swizzle frame. One kilobyte is that
  frame, and the two numbers above are the cost of it.
- **The wide tile replaces the narrow one.** The 128 by 128 schedule is deleted.
  A second schedule is the cost this revision exists to avoid, and [the GEMM: the warpgroup body and cuBLAS](#the-gemm-the-warpgroup-body-and-cublas)
  already states that tuning a narrow tile is not the work.

**What the body takes.** Eight conditions. No row of the 15 linear rows fails
one of them. The table therefore guards the shape the model adds next, and it
lists no present exception.

| Condition | Its reason |
|---|---|
| A bf16 product, with C at bf16 or fp32 | The two store paths |
| One of the three operand forms the build instantiates | Each form states its own two maps and its own descriptor pair |
| A batch of exactly one | The body maps one problem, so another slice would read the first slice's operands and write a wrong answer |
| `M` is a multiple of 128 | The epilogue writes whole tiles, so no row is masked and no work is wasted |
| `K` is a multiple of 16 | The instruction's k atom |
| Any `N` | A partial N tile computes extra columns, and the bulk store clamps them |
| Every pointer and every stride on 16 bytes | The copy engine's granularity |
| A device at `sm_90a` | The instruction |

**The three instantiations, and the rows each one serves.** One k loop, one
pipeline, one epilogue, and one store path. A form states the two operand maps
and the two descriptors; the rest of the body is shared.

| The instantiation | Its rows |
|---|---|
| A stored M by K, B stored N by K, bf16 C | The five `linear:fwd` rows |
| A stored M by K, B stored K by N, bf16 C | The five `linear:dgrad` rows |
| A stored K by M, B stored K by N, fp32 C | The five `linear:wgrad` rows |

The three hold the 15 linear rows of the closed list. Those rows cost 4.36 ms
of the 9.80 ms that one call of the 28 rows costs on cuBLAS, which is 45
percent of a sample. That is the whole of the class.

**The old refusals, and what each one becomes.** The first plan refused three
classes. One was never about the arithmetic, and the other two were the wrong
answer for a shape the model does not have to issue.

| The old refusal | Rows | Why the old body refused it | What replaces it |
|---|---:|---|---|
| `layout` | 10 | The body staged both operands k-contiguous, and one descriptor pair states one orientation. A call in another orientation reads the wrong bytes, which is a wrong answer and not a slow one | An axis of the same body. The k loop, the pipeline, and the epilogue stay shared, so the cost is one instantiation, and the three instantiations are the model's three passes |
| `batch` | 10 | The body mapped one problem, so the grid was two dimensions and the pointer arithmetic held no slice base | Nothing, because the class holds no batched row. The Muon product moves to the benchmark's own family, and a later architecture that keeps a batched GEMM asks for the axis then |
| `tiles`, the tiny group | 3 | A 128 by 256 tile cannot fill a GPU with ten tiles, and 60 outputs is launch cost | The fused Muon kernel, and the benchmark states which shape wins |
| `tiles`, the weight gradients | 4 | The GPU holds 132 blocks, and 25 to 200 tiles is under two waves | It is served. The wave loss is a number in the report, and the k-split is its backlog item |

**The Muon product has its own home, and it is not a row of this class.** A
Muon polar product is a batched call of forty small matrices. The body maps
one problem, so it cannot serve a batch, and the product therefore reaches
`MuonBatchedGemm` in the Muon family's own file. That is one library call with
the arithmetic the seam served before, so the step's rate and numerics are the
ones they had, and the GEMM seam carries the model's single-problem calls
only. The rest of this section states the class the benchmark measures: the 15
Linear rows.

**The Muon product belongs to the benchmark.** A Muon call is not a row of the
GEMM class, and the GEMM body states nothing for it. The benchmark describes
the shapes, times the arms, and names the smallest shape that keeps the rate.

| Item | The benchmark's answer |
|---|---|
| The rows | A square product `XᵀX` at a side of 512, 640, 1024, 1280, 2560, and 5120, at the batch the model uses, so the ladder spans a quarter of a tile to a full GPU |
| The kernels | The one GEMM body, which is required, and the fused Muon kernel, which is an optional arm |
| The report | The rate of each row and its kernel, in the order of the side, so the smallest winner is the first row that meets the margin |
| The choice | The smallest side whose rate is within 0.04 of the best rate of the set, which is the measured run-to-run margin |

The margin is the point of the sweep. A small square holds few tiles, so a
launch and a partial wave cost it more than a large one. The answer is the
smallest side that pays those costs within 4 percent, and it is the shape a
later architecture change cites.

The 13 Muon rows of the closed list hold 5.44 ms of that 9.80 ms, which is 55
percent of a step. No instantiation of this body touches that share. The
launch-bound 5 by 12 group shows why the split matters. Three rows of the
sample are 1.96 ms of it, and all three are launch cost.

**The fp8 tier is withdrawn.** `GemmScaledFp8` reaches cublasLt, and the
callers are three sites in `src/ops.cc` and one in `src/hw_gate.cc`. The
vendor fp8 arm held the tier's only device instantiation, and it left the tree
with the rest of the vendor mainloop. The tier is therefore refused on the
host and withdrawn in versions.md. Unparking one fp8 forward
instantiation stays possible, and it is two more kernels and a 92-second
target, which is the cost this plan exists to avoid.

**The device floor is `sm_90a`.** The body compiles for that architecture and
the host check refuses every other device. The T4 leaves the supported list,
which withdraws the fp32 tile and its two GPU gates. No tree claims a device
it cannot serve. A withdrawal is a version change, so it belongs to
versions.md and to the device declaration in
`backends/cuda/caps.json`. An architecture above `sm_90a` needs its own target
and its own matrix instruction, so each one is a separate bring-up and this
plan covers none of them.

**The one stop, and what an immediate stop means.** No row of the class stops
today. The stop is the guard for the shape the model adds next, and it is the
whole of the fallback design.

1. The check is the host's: the extents, the batch, the strides, the pointers,
   the store type, and the device. It reads no GPU state and it takes no lock.
2. It prints one line. The line states the shape, the condition that failed, and
   the call site.
3. It stops the process. Nothing else computes the product, so a fallback would
   only move the cost. The seam returns void, so there is no status to return.
4. A benchmark row that meets the stop prints it and continues. The report states
   the row as refused, so a sweep costs no kernel time.

**What the GPU read, and what the second try bought.** The device gate found
the one defect the emulation could not: the operand orientation is the
instruction's own pair of immediates, and the two forms with an mn-major
operand read the wrong bytes without it (risk 1). The first sweep then read
0.265 to 0.812 of cuBLAS over the 15 served rows, and two facts bounded that
number.

1. **The launcher asked the driver a question a call.** The first sweep read
   0.014 to 0.43 and the fixed part was 3.46 ms a call, which is far more than
   the products themselves. `kernels::GetCaps` reads the device's properties
   from the driver, and the launcher asked it on every call. It is one static
   now. The same rule is what `src/ops.cc` states about the same question.
2. **The body re-read the operands of every block.** A block read a whole A
   panel and a whole B panel for its own tile and shared neither with a
   neighbour, so the steady state was the memory system and not the tensor core.
   The marginal slice time was already at the compute bound, which said the
   pipeline was not the limit: the operands were.

**The second try, and what it read.** Two changes, and they landed together:

1. **The launch walks the grid in groups.** A group is about one wave of blocks,
   `group_m` rows by `group_n` columns of tiles, and the walk visits a column of
   groups before the next column. The resident blocks then read their panels from
   the second-level cache, and a column of groups keeps its B panels resident.
   The grid is padded to whole groups, so a padded position holds no tile, and
   the walk that owns it skips it before any barrier.
2. **The pipeline is four stages deep, and the store buffer lies over it.** The
   stacking is what a fourth stage paid for: the epilogue runs after the k loop,
   every copy has landed, and those bytes hold nothing a reader wants. The
   overlay costs one barrier, because both consumer warpgroups must be past their
   last product before either writes there. Section 12.3 replaces both of those
   with three stages and a store region of its own.

The same 15 rows then read 0.279 to 0.986 of cuBLAS. The sum over the rows
moved from 0.605 to 0.792, and the rows with many tiles read 0.70 to 0.99 at
0.49 to 0.80 of the GPU peak. Three rows were inside the 0.04 margin of
an item on that run: `linear:dgrad:cls` at 0.986, `linear:dgrad:fc`
at 0.976, and `linear:fwd:cproj` at 0.973. The run that added the split read
two of them, at 0.977 and 0.981, because the classifier row moved inside the
drift this sample carries. The row below 0.28 is `linear:wgrad:kv`, which
holds 25 tiles on a GPU of 132 blocks, and it is the under-filled shape below.

**The split over the contraction axis, and what it bought.** A block owns one
output tile and the whole contraction axis, so the grid is the tile count.
That is right for a shape whose tiles fill the GPU and wrong for one whose
tiles do not: `linear:wgrad:kv` is 25 tiles on a GPU of 132 blocks, so its
ceiling is 25/132 of the peak whatever the block does. Its per-block rate is
0.72 of the peak, against 0.80 on a row that fills the GPU, so occupancy and
not the block was the whole of its 0.136.

The split answers it. `SplitFor` states the count, and **the count divides**.
A call whose tiles fill the GPU takes one block a tile. A call that leaves the
GPU idle takes the largest count whose grid still fits one wave.

A count that rounds up leaves blocks with no multiprocessor. Those blocks run
after the first wave has drained, so the call pays two waves of a short
contraction range in place of one wave of a long one. `linear:wgrad:kv` holds
25 tiles on 132 blocks. Six splits give 150 blocks and a tail of eighteen;
five give 125 blocks in one wave. `linear:wgrad:q+proj` holds 50 tiles: three
splits give 150 blocks and a tail of eighteen, and two give 100 blocks in one
wave. The partial planes a split writes also fall with the count.

Each block then takes a range of the contraction axis and writes a partial
plane in fp32, and one reduction pass sums the planes and applies `alpha` and
`beta`. The pass takes `kReduceBlocks` blocks a tile and one sixteen-byte
request a lane, because a pass with one block a tile has the problem the split
answers and a scalar lane stands in line for every request. [the pass the
split pays for](#the-pass-the-split-pays-for) states the rates.

Three details are the design and not the wiring. A partial is **fp32 whatever
the output's width**, because the pass sums in fp32; the store width follows
the target and is a template parameter, and a bf16 partial that summed in bf16
would round six times. The pass sums in the splits' own order, so a split call
is as repeatable as one block. And the epilogue of a split block writes its
own plane, so a store's column coordinate is the tile's and not the output's;
a store that keeps the output's columns writes outside the plane for every
tile past the first column, which is what the emulated gate caught.

| Row | Tiles | Split | Blocks | Before | After | Fraction |
|---|---:|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 25 | 5 | 125 | 0.1339 ms | 0.0837 ms | 0.420 to 0.682 |
| `linear:wgrad:q+proj` | 50 | 2 | 100 | 0.1745 ms | 0.1228 ms | 0.547 to 0.787 |

The two rows gained 1.60 and 1.42 times. `linear:wgrad:q+proj` now clears the
0.70 gate, and `linear:wgrad:kv` is 0.018 short of it. The sum over the 15 rows
moved from 0.776 to 0.786. [the pass the split pays
for](#the-pass-the-split-pays-for) continues from here, and its fifth reading
of the same rows takes `linear:wgrad:kv` to parity.

Both rows read below parity on this reading, and the reason is **not** the
operand traffic this section first stated. No row of the class is bound by
memory bandwidth. The table below states the staged bytes each row moves and
the rate it moves them, from the run that recorded the entry:

| Row | Staged GB | GB/s | Times 3.35 TB/s |
|---|---:|---:|---:|
| `linear:dgrad:cls` | 16.11 | 9260 | 2.76 |
| `linear:dgrad:fc` | 2.52 | 8639 | 2.58 |
| `linear:fwd:cproj` | 2.52 | 8610 | 2.57 |
| `linear:fwd:cls` | 16.11 | 5749 | 1.72 |
| `linear:wgrad:q+proj` | 0.63 | 5123 | 1.53 |
| `linear:wgrad:kv` | 0.31 | 3758 | 1.12 |

Every row moves its staged bytes faster than the memory system supplies them,
because the 50 MB second-level cache serves most of the traffic. The byte
count therefore does not order these rows.

The limiter is inside the block, and a trace of the two rows names it. Section
12.2 states that measurement: the tensor loop runs at or above the rate a row
that fills the GPU reaches, and the reduction pass held 41 and 25 percent of
these two calls at an eighth of the memory rate before the fix.

**The gates.**

1. **Correctness.** Every served row matches the reference over all three forms
   and both stores, off device and on the GPU. The device gate states one tile
   row for most cases, which leaves the raster's row count, its padding, and a
   group wider than one tile untested; three cases with two tile rows state
   them.
2. **Rate.** The report states each served row against cuBLAS as its baseline.
   Parity is the target and not a route: a row below parity still runs on the
   one body, and its number is a backlog item.
3. **The Muon family.** The report names the smallest square product within the
   margin of the best rate, and the model change that follows is a separate step
   with its own measurement.
4. **The library is gone.** `bazel query 'somepath(//src:model,
   @cuda//:cublasLt)'` returns nothing, and one run of a shipped profile reaches
   no stop and issues no fp8 call.
5. **Cost.** One body, three instantiations, and no vendor header. A clean build
   stays under two minutes on the development host.

A step lands only when its own gate holds, and a step that misses writes the
number it read and not a reason.

**The steps, in order.** Each one is a session. Step 6 is staged across four
owners, and the library removal is its last part, gated on the profile run of
gate 4.

| Step | Work | The command that decides it | What it read |
|---|---|---|---|
| 1. The wide schedule | Move `wgmma_tile.h` to 128 by 256 by 64 at three stages and 384 threads, add `m64n256k16` to `hopper_ops.cuh` with its host arm, and state the store buffer beside the window | `tools/nanochat build --config=hopper //backends/cuda/gemm:gemm_wgmma` | **Done.** Green in 19 seconds. The atom holds 154 registers on its own and the body holds 168 a thread |
| 2. The producer and the store | One producer warpgroup that issues the copy, two consumer warpgroups behind named barriers, `setmaxnreg` at the split, and a bulk store of the accumulator | `cuobjdump -sass <the built object>` | **Done.** Three k loops, no `LDL`, no `STL`, and no stack frame. The first draft spilled 512 bytes, because a register array indexed by a loop variable leaves the register file; a compile-time slot index cleared it |
| 3. The two other forms | The `nn` map pair for the input gradient, and the `tn` pair with the fp32 store for the weight gradient, as one template axis | `tools/nanochat build --config=hopper //backends/cuda/gemm:gemm_wgmma` | **Done.** Three instantiations in one translation unit, 168 registers each, and no stack frame |
| 4. The off-device gate | State the tree's one launch form, take the encoder from the emulation's own header, and drop the error query | `tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test` | **Done, and `manual` is off.** Nine cases pass: three forms, both stores, a k tail, a ragged column panel, two row tiles, and the alpha and beta terms. The encoder's box rule was relaxed to the driver's: a box may exceed the tensor's extent, which is what a partial last tile needs |
| 5. The GPU gate | Gain a `wgmma` arm in `gemm_benchmark`, then time it against cuBLAS as a baseline over the 15 served rows | `modal run tools/modal/app.py::gpu_job --name gemm_check`, then `--name gemm_bench --argv '["--rows","production","--arms","cublas,wgmma","--rounds","9","--json"]'` | **Done, and nothing is promoted.** The device gate passed every case of the three forms and both stores. The `gemm_wgmma` entry of [baselines.json](baselines.json) holds all 15 rows, and that entry is the reading: a range in this table goes stale against it. |
| 6. The seam | One body or a host stop: the judge, the three instantiations, no table, no library edge, the fp8 tier withdrawn, and the device floor. The library removal is the last part | `tools/nanochat test //backends/cuda/gemm:gemm_gpu_test`, then `bazel query 'somepath(//src:model, @cuda//:cublasLt)'` | **Landed but for two rows.** A shipped call of the body's class runs on the body, and one the body cannot take stops at the host with its shape and its condition; the Muon product has its own batched entry; the fp8 tier is withdrawn; the shape list is the benchmark manifest and no shipped call reads it. The GPU gate passes over all three forms and both stores. What stays is the library path for the shapes outside the class, and the row below states it. |

**What landed, and what two rows still owe.** The record states both, so the
next session starts where this one stopped.

1. **The Muon product has its own home.** `backends/cuda/kernels/muon_gemm.h` is
   `MuonBatchedGemm`, one batched library call in the Muon family's own file, and
   the six Polar Express products of `muon.cu` reach it instead of the seam. Its
   arithmetic is unchanged, so its rate and its numerics are the ones they had,
   and the `//backends/cuda:gemm` dependency left that library's build.
2. **The attention family still issues batched products through the seam.**
   `backends/cuda/kernels/attention.cu` states `BatchedGemm` and
   `BatchedGemmStrided`, and both call `Gemm` with a batch over the (batch,
   head) axis. So a batched call keeps the library path, and the seam's
   "one body or a host stop" cannot yet be the answer for every bf16 call. The
   two helpers are the same shape of entry `MuonBatchedGemm` is: one line each,
   for that family's owner.
3. **The seam answers by class.** `GemmImpl` tests the class first: `m` a whole
   number of the tile's rows, `k` a whole number of atoms, and a batch of one.
   A call outside it keeps the library, and that is a statement about the class
   and not a fallback: decoding issues one token a step, evaluation issues a
   batch of prompts, and both have always been the library's. A call inside it
   runs on the body, or the launcher stops with its shape and its condition.
4. **The fp8 tier is withdrawn.** `GemmScaledFp8` stops unless a run names an
   arm, `M` and the two GPU jobs state theirs, and
   versions.md records the withdrawal. The
   storage format and the quantizer stay: only the tier's route is gone.
5. **The T4 has left the list.** `backends/cuda/caps.json` declares the H100
   alone, the default architecture is `sm_90`, and `tools/modal/app.py` deploys
   one leg. The fp32 and fp8 tiers retired with their devices and arms.
6. **The library edge stays while the class has an outside.** `bazel query
   'somepath(//src:model, @cuda//:cublasLt)'` still answers, through the calls
   outside the class. Removing it means serving the decode and evaluation shapes
   too, which is a body of its own and not a condition.

**What step 6 changed around the body.** The shape list is one function, and
the function is the only answer the seam gives. A new shape is added by one
condition and a rebuild.

The judge, the three instantiations, the host stop, the `src/ops.cc` calls,
and the fp8 refusal landed. The vendor arm landed with them: `dispatch.{h,cc}`
lost its routing table and its switch, `backends/cuda/gemm/BUILD.bazel` lost
the vendor targets, `third_party/cutlass.bzl` and the `@cutlass` repository
left `MODULE.bazel`, and `tools/gemm_rules.py` and `tools/gemm_spill_gate.py`
retired with the registry.

One row still owes its change.

| File | Change | Owner |
|---|---|---|
| `docs/post-training.md`, [performance-model.md](performance-model.md) | The documents stop describing a second leg, and the T4 rows retire | Architect |

The Muon product and the fp8 refusal were prerequisites and not conveniences.
A profile that still issues either call through this seam stops on the host
until its own kernel lands or the tier is withdrawn. That stop is the point:
it costs no GPU time, and it names one shape.

**What step 4 must change.** Three lines, and each one is a contract of the
emulation and not a preference:

1. The kernel states `cuda_backend::Launch`, which is the tree's one launch
   form. `emu_prelude.h` replaces it, and the host compiler cannot parse
   `<<<>>>`.
2. The encoder splits once on `NANOCHAT_HOPPER_EMU_ARM`: the emulation holds
   `cuTensorMapEncodeTiled` directly, and a device build reaches it through
   `cudaGetDriverEntryPoint` so the unit links no driver library.
3. The launcher states no error query, because the stubs hold no
   `cudaGetLastError`. The device arm keeps its attribute call and its launch.

**The risks, in the order they would hurt.**

1. **The descriptor is the whole kernel.** The product reads both operands
   through sixty-four bits of fields, and a wrong field is a wrong answer and not
   a slow one. `dev/kernels/wgmma_bench.cu` found three defects on a GPU and
   every one was addressing, so the emulated test must check the addressing
   before a GPU run is worth the queue time. **The GPU found a fourth.** The
   descriptor states two offsets and no orientation, and the orientation is the
   instruction's own last two immediates: the pair the tree's first draft left
   at `0, 0`. The k-major rows were right because zero is k-major, and the two
   forms with an mn-major operand read the wrong bytes and returned a wrong
   answer. The body now passes the orientation of each form, and the emulation
   takes it from the same place, so the two cannot disagree again.
2. **The judge is now the only answer, so a wrong condition stops a run.** A
   condition that is too strict stops a valid call, and one that is too loose
   gives a wrong answer. The judge is host-only, so the off-device leg of step 4
   covers every form and both stores before a GPU is spent.
3. **The register budget decides the width.** A block of 384 threads holds
   65,536 registers over the multiprocessor, which is 170 for each thread. The
   accumulator takes 128 of the consumer's 232, and `setmaxnreg` moves the rest
   from the producer. A consumer that needs more than 232 loses the second
   warpgroup, and the answer is the narrow tile this plan deleted. The spill gate
   answers it with no GPU.
4. **Three stages is fewer than the vendor arm's, and the wide N is where the
   vendor lost.** The vendor tile held 0.804 of cuBLAS on the classifier row at
   128 by 256. A body that reads below 1.00 there is the expected first reading.
   The answer is a deeper pipeline, and a fourth stage needs a store buffer the
   window cannot hold, so the store must split further before the depth rises.
5. **The model waits for the Muon answer.** 55 percent of a sample is outside
   this body, so a rate campaign on the 45 percent that remains cannot move the
   whole step. The Muon rows are the ones to measure first for a step-time gain,
   and this plan deliberately keeps them out of the GEMM class.
6. **Two tries is the whole budget.** A body that misses its rate gate twice is
   not a third schedule. The record states the two numbers it read, and the
   question returns to the architect.
7. **The compile cost left with the arm.** A build now compiles the body alone,
   so the cost gate holds for the whole tree and not only for a clean one.

**The retirement rule.** This section is a plan and the repository does not
keep plans. Each step's durable part moves into the section that owns it: the
rate and the mechanism into [the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop), the measurement into
[baselines.json](baselines.json), the arm and its refusals into
[backends/cuda/gemm/README.md](../backends/cuda/gemm/README.md). This section
is deleted when step 6 lands.

### The rate backlog

**State.** One device arm is left, and the warpgroup body is the shipped
answer for every call of its class. Nine production rows read 0.9518 to 1.1757
of the library on the retired candidate arm. cuBLAS itself holds 693 to 785
TFLOP/s from 4096 up, which is 70 to 79 percent of the declared peak (entry
`gemm_scaling` of [baselines.json](baselines.json)).

So the bf16 multiply is within 5 to 25 percent of the library, and the library
is within 80 percent of the GPU. No bf16 change can double the rate. Only the
width of the operand can.

The levers below are in the order of their return. Each states the row it
rests on, the gain, and the cost, and a lever that lands keeps its measurement
here.

#### The two rows that are tile problems

**Evidence.** `linear:fwd:cls` reads 0.766 of cuBLAS at N=32768 in the
`gemm_wgmma` entry, and it is the largest matrix multiply of the closed shape
list. It holds 2.34 ms of the 9.20 ms that the fifteen rows cost.
`linear:wgrad:kv` reads 0.682 on the warpgroup body, and 1.010 after the fix
of [the pass the split pays for](#the-pass-the-split-pays-for). Both rows are
tile problems and not tail problems, and for the second row the defect was the
pass the split pays for.

**Gain.** 0.45 ms of the 2.26 ms classifier row, and a corrected
weight-gradient row.

**Measured, and refused: the tall tile at a deeper k slice.** The arithmetic
of the tile sets this lever. A tile's arithmetic intensity is `M*N/(M+N)` FLOP
for each staged byte. The accumulator holds `M*N` registers in total, and a
block holds one 224-register consumer warpgroup for each 64 rows.

At `M = 128` a block asks for 61,440 of the 65,536 registers. At `M = 192` it
asks for 86,016, which does not fit. `N` is capped at 256 by the widest
instruction. So `M*N = 32,768`, and **85.3 FLOP for each staged byte is the
ceiling of this instruction on this register file**. Every row of the table
already reads 85.3.

A tile of 256 by 128 reads the same 85.3, and it lowers the tile count of
`linear:wgrad:kv` from 25 to 30. A k slice of 128 keeps the intensity and
leaves two pipeline stages only. The lever cannot move either row.

**Measured, and refused: the cluster multicast.** A cluster of two blocks
stages one B panel for both, which raises the intensity to 128 FLOP for each
staged byte. The mechanism works: the two blocks pass a stage through `mapa`
and a remote `mbarrier` arrival, and the GPU returns the reference answer.

It reads 1.01 times the old time on `linear:fwd:q+proj` and 0.68 times on
`linear:wgrad:kv`, which is 47 percent slower. Two reasons, and neither is a
defect of the code:

1. **It removes bytes, and bytes are not the wall.** [the hand warpgroup mainloop](#the-hand-warpgroup-mainloop) states a
   staged-byte rate above the memory peak on every row of the class, so the
   cache already serves most of the traffic.
2. **A cluster needs an even group row count.** `linear:wgrad:kv` holds five tile
   rows, so its group fell from five to two and its grid grew from 25 blocks to
   30. With the split that is 150 blocks against 125, which returns the row to
   two waves: the cost the split rule removed.

The patch is not in the tree. Both of these levers are refused and neither is
the next one: the profiler of [the pass the split pays
for](#the-pass-the-split-pays-for) ran, and it named the pass the split pays
for, which is now fixed.

**Measured: what the trace of `linear:fwd:cls` names.** The `gemm_profile` GPU
job wrapped the sweep in Nsight Systems for this row alone, at
`--rounds 2 --iters 50 --arms wgmma`, and the trace holds one kernel of each
arm:

| Kernel | Tile | Blocks | Mean of a call |
|---|---|---:|---:|
| `GemmWgmmaKernel<kNt, Bf16, false>` | 128 by 256 | 132 | 2.308 ms |
| `sm90_xmma_..._tilesize128x128x64` | 128 by 128 | 120 | 1.870 ms |

Two things follow. The body spends its whole time in one kernel, so there is
no pass to remove and the gap is inside the mainloop. The row's loss is also
not the tile. cuBLAS reads 1.870 ms on a **narrower** tile, at 64 FLOP a
staged byte against the body's 85. The tile levers of [the two rows that are
tile problems](#the-two-rows-that-are-tile-problems) are therefore the wrong
answer for this row as well.

The term that separates this row from `linear:dgrad:cls` is the store. One
session read both rows, and both stage 16.11 GB:

| Row | Store | Body | cuBLAS | Fraction |
|---|---:|---:|---:|---:|
| `linear:dgrad:cls` | 42 MB | 1.912 ms | 1.726 ms | 0.903 |
| `linear:fwd:cls` | 1.07 GB | 2.289 ms | 1.771 ms | 0.773 |

The difference is 0.377 ms for 1.07 GB, which is a marginal store rate of
2.83 TB/s against the 3.35 TB/s memory peak. So the classifier forward moves its
C at 84 percent of the memory peak and cuBLAS hides more of that traffic
behind its products. The lever this names is the overlap of the epilogue with
the k loop, and not the tile, the intensity, or the split. It needs a
memory-workload trace, which this job does not collect.

#### The pass the split pays for

**What the profile found.** Nothing in this document priced the reduction pass
a split pays for, and [the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop) named the issue path instead. The
`gemm_profile` GPU job wraps `gemm_bench` in Nsight Systems and returns the
total of each kernel. One row a run, at `--rounds 2 --iters 50`:

| Row | Main kernel | Pass before | Pass after | Share before | Share after |
|---|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 48 µs | 33.17 µs | 5.94 µs | 41% | 11% |
| `linear:wgrad:q+proj` | 89 µs | 30.55 µs | 7.46 µs | 25% | 7.7% |

The trace states the other half of the finding. The main loop beats cuBLAS on
both rows, by 1.19 and 1.07 times, so [the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop)'s "per-multiprocessor issue" describes
a row that fills the GPU and not these two.

**Why the pass was slow.** It was latency bound. Four blocks a tile left six
warps on a multiprocessor, and every lane walked a scalar plane: 593 GB/s,
which is an eighth of the memory peak and 5.5 times slower than the
benchmark's own 100 MiB flush at 3.24 TB/s.

**What landed.** `kReduceBlocks` moves from 4 to 16, and one lane reads four
neighbours of a plane in one request and stores four. The sum keeps the
splits' own order, so a split call stays as repeatable as one block. The pass
now reads 3.31 and 2.64 TB/s. Nineteen emulation cases hold the arithmetic,
including both store widths of a split and a ragged panel under one, and the
device gate passed over the three forms and both stores.

| Row | Before | After | Gain | Fraction before | Fraction after |
|---|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 0.0837 ms | 0.0562 ms | 1.49 | 0.682 | **1.010** |
| `linear:wgrad:q+proj` | 0.1228 ms | 0.0978 ms | 1.26 | 0.787 | **0.976** |

`linear:wgrad:kv` is the first row of the class at parity with cuBLAS, and the
mean of the 15 rows moves from 0.786 to 0.809. `linear:fwd:cls` reads 2.730
ms, which is inside the 2.475 to 2.802 ms spread that row carries across the
readings, and no split reaches it.

**What is left here.** The pass is no longer a target: at 0.99 and 0.78 of the
memory peak, the only way to make it cheaper is to move fewer bytes, which
means a grouped weight gradient. Section 12.3 states the term this section
left open, the per-tile fill and drain.

#### The walk that pays the fill once

**What the profile implied.** A block of twenty slices ran a slice in 1.03 µs
and a block of 512 ran one in 0.80 µs, so a block carried about five
microseconds its k loop did not. [the pass the split pays
for](#the-pass-the-split-pays-for) left that term open: it is the pipeline
fill and the store drain, and a block that holds a whole multiprocessor has
nothing to overlap them with.

**What landed.** Three changes in one body.

1. **A walk.** A block loops over the tiles the launch hands it, strided by the
   block count, and the grid is one block a multiprocessor.
2. **The store buffer beside the window.** It used to lie over the window's first
   stages, which is why the epilogue had to bar the producer out. It owns its
   64 KB now, so the producer refills the stages the epilogue frees while the
   epilogue runs.
3. **The last drain deferred.** A tile's last store is committed, and its wait
   runs at the next tile's epilogue: the next tile's k loop covers it.

The price is the fourth pipeline stage. The part holds 227 KB, and a
four-stage window beside a 64 KB store is 257 KB, so the schedule states three
stages.

**What the GPU read.** Three builds of the same binary, one sweep each:

| Build | Mean of 15 | Rows of ten to twenty slices | Rows that write fp32 |
|---|---:|---:|---:|
| Four stages, store over the window | 0.809 | 0.62 to 0.74 | 0.81 to 1.01 |
| Three stages, store beside, walk | 0.871 | 0.82 to 0.88 | 0.72 to 1.02 |
| The same, last drain deferred | **0.877** | 0.83 to 0.99 | 0.72 to 1.02 |

| Row | Before | After |
|---|---:|---:|
| `linear:dgrad:kv` | 0.623 | **0.845** |
| `linear:fwd:fc` | 0.704 | **0.854** |
| `linear:dgrad:cproj` | 0.698 | **0.880** |
| `linear:fwd:q+proj` | 0.738 | **0.875** |
| `linear:dgrad:q+proj` | 0.730 | **0.905** |
| `linear:fwd:cls` | 0.655 | **0.768** |
| `linear:dgrad:cls` | 0.854 | **0.992** |
| `linear:wgrad:kv` | 1.010 | **0.923** |
| `linear:wgrad:q+proj` | 0.976 | **0.938** |
| `linear:wgrad:fc` | 0.810 | **0.721** |

**What it bought and what it cost.** The seven rows of ten to twenty slices
gained 18 to 36 percent, which is the term [the pass the split pays
for](#the-pass-the-split-pays-for) named. The five rows that write fp32 lost 5
to 11 percent: their blocks hold enough slices to hide the fill already, and
they now run one stage shallower.

**The two schedules that recovered them.** A split call owns one tile a block,
so it has nothing to walk and nothing but the pipeline to spend shared memory
on. Its producer has issued every slice before the epilogue starts, so its
store lies over the window, as the fourth stage always did, and the two
consumers order themselves with one barrier. A walk call's producer refills
during the epilogue, so its store is its own bytes and the window gives up the
stage. Both live in one body: the split flag selects the instantiation, so the
schedule, the store placement, and the request size follow it. No launch
argument carries them.

| Split call | four stages, store over the window, one bf16 or two fp32 passes |
|---|---|
| Walk call | three stages, store beside the window, deferred drain |

| Build | `linear:wgrad:kv` | `linear:wgrad:q+proj` | Mean of 15 |
|---|---:|---:|---:|
| Three stages everywhere | 0.923 | 0.938 | 0.877 |
| Split four stages, store beside, four passes | 1.031 | 0.993 | 0.888 |
| Split four stages, store over, two passes | **1.012** | **0.983** | **0.885** |
| The same binary, a second run | **1.022** | **0.994** | 0.875 |

The build that ships is the third, and the split's stage count is what these
two rows want: it beats the half region by more than that build's own
confound, and it needs no fourth store pass. `linear:dgrad:cls` is the one row
of the sweep this session cannot pin, at 0.980 and 0.866 on two runs of one
binary.

**Measured, and refused: two schedules for the walk that writes fp32 C.** The
rows that write fp32 lost 5 to 11 percent when the walk took the third stage.
Two builds tried to buy the stage back, and the GPU refused both. Their
controls agree. The twelve rows that neither build touched move by at most 4.7
and 3.0 percent, at a mean under 0.5 percent. Each session therefore carries
no offset.

The first build halved the fp32 store pair from 65,536 B to 32,768 B and took
a fourth stage. Four stages beside that pair are 230,400 B, and the launch
asks 231,424 B with its window alignment, inside the 232,448 B limit. The
epilogue then needs four passes instead of two, and the passes cost more than
the stage returns. The second build went the other way: the whole pair, one
store pass, and two stages. It loses more on the depth than it gains on the
pass.

| `linear:wgrad:` row | `fc` | `cproj` | `cls` |
|---|---:|---:|---:|
| Three stages, wide pair, two passes | **0.760** | **0.775** | **0.799** |
| Four stages, halved pair, four passes | 0.582 | 0.634 | 0.592 |
| Two stages, whole pair, one pass | 0.554 | 0.566 | 0.599 |

So the shipped schedule is the best of the three, and each alternative spends
one knob that the GPU charges more for than the stage it buys. The
`gemm_wgmma_fp32_walk` entry of [baselines.json](baselines.json) holds all 15
rows of both runs, with the command that produced them.

**What is left for these rows.** Nothing in the schedule. The three knobs are
the depth, the store pair, and the pass count, and this table states all four
corners of them. The next lever is the store itself. `linear:wgrad:cls` reads
0.799, and its 168 MB of fp32 leaves through two passes over a 64 KiB pair. A
store path that moved it once per tile at fp32 would change the epilogue and
not the schedule, and it needs its own measurement.

**One defect the emulation caught.** The first draft of the walk arrived twice
on the stage handoff at a tile boundary, once for the previous slice and once
at the end of the tile, and the nine-tile raster case deadlocked. One
`pending` slice now states the arrival, so a tile of one slice and a tile of
twenty state the same count.

#### The launch-bound Muon group

The three Muon 5 by 12 rows stay on cuBLAS, because the warpgroup body refuses
a shape below its tile. They are launch overhead and not rate, so they belong
to the fused Muon kernel and to no GEMM tile.

#### The partition for a rounded wave

**The premise.** `linear:wgrad:fc` and `linear:wgrad:cproj` hold 200 tiles on
a GPU of 132 blocks. The walk rounds that to two waves, so 264 slots serve 200
tiles and the wave is 0.758 full. That is the `wave` term of [the two rows
that are tile problems](#the-two-rows-that-are-tile-problems). It is also the
whole of those two rows' gap: they read 0.760 and 0.775 against a ceiling of
0.758.

**The lever.** A balanced partition of the flattened (tile, slice) space. Each
block takes a contiguous range of units, so the 200 tiles spread over 132
blocks at 1.52 tiles each, which is 1.52 waves instead of two. A tile the
range boundary falls inside is written by two blocks into two partial planes,
and the reduction pass sums them. The plane count is what separates this lever
from an integer split. Three whole splits of the same call reach 1.67 waves
and write 600 planes. The partition reaches 1.52 with 331.

**Measured, and refused.** The emulation returns the reference answer on five
partition cases, including a boundary inside a tile, both stores, and a ragged
column panel. The GPU refuses it: `linear:wgrad:fc` reads 0.538 against 0.760,
and `linear:wgrad:cproj` reads 0.700 against 0.775. The thirteen rows the mode
never reaches move by at most 4.3 percent, so the sessions carry no offset.

**Why, and it is the raster.** `RasterTile` hands a wave of blocks one compact
group of tiles, so the group's B panels stay in the second-level cache while
the wave reads them. For `linear:wgrad:fc` that group is 26 rows by 5 columns,
which is 130 slots, one wave. For `linear:wgrad:cproj` it is 6 by 10, which is
60 slots, half a wave. A contiguous range puts the 132 blocks at 132 positions
spread over the whole tile space, so a wave reads every panel and the cache
stops serving the traffic. The row with the wave-sized group loses 46 percent
and the row with the half-wave group loses 11, which is the order the
mechanism predicts.

**What the fix is, and what it is not.** It is not a wider rule: one that
streamed more shapes would lose more. The fix is a two-level partition. It
keeps one whole wave per raster group and streams the blocks of the last group
only, so the group stays compact and the rounding still pays. That is a change
to the raster as well as to the partition, and it is the next attempt on these
two rows. The `gemm_wgmma_stream` entry of [baselines.json](baselines.json)
holds all 15 rows of the run, and the patch is not in the tree.

## Two kernel designs, and what landed

The arithmetic below is agreed. Both changes keep the frozen seam's meaning
and neither adds a family. Each section states what shipped, what the gate is,
and what is left.

### Vectorized row kernels

**The pointwise family's own class.** A row or elementwise pass reuses no
operand, so its arithmetic intensity is one or two FLOP for each byte by
construction: `relu^2` over the `big` MLP reads 0.5 against a GEMM's 961.
Judged by the GEMM's bound, every pass in the tree would be refused, and a
rule that fails a well-formed memory-bound pass measures the wrong resource.
So the family states its own rule, `backends/cuda/kernels/pointwise_class.h`.

A pass is read against the memory rate and it breaks on the dispatch. The seam
states one contiguous run and no strides, so a pass cannot lose the vector
unit to a layout; it can only be too small. The rule is therefore one
condition: a pass must move at least one launch of traffic, which is 10.05 MB
on the H100. The second number, `kMemoryShare = 0.8`, is the share of the
memory peak a pass that clears the floor should reach. It is a target and not
a gate: the recorded entry `pointwise_bf16` reads 0.57 to 0.80 over the four
production passes, so three of them are under it and a kernel change closes
that gap, not a threshold change.

**This rule stops a step, and it does not stop a kernel.** The rule lives
above the seam (`include/nanochat/pointwise_class.h`), and `src/ops.cc`
applies it at every pointwise call the graph issues: a pass under the floor
ends the process with `fatal: unsupported pointwise pass`, the code, both
numbers, and the count that would clear it. It is applied on a real device
only, because the reference backend declares no rate and states no budget.

**A simulated answer states no verdict.** Under `--config=sim` the reference
engine reports a declared device's launch cost and bandwidth while every loop
still runs on the host, so the card's cost is not this process's cost. The
capability fields of that answer drive the plan and its performance fields
drive the roofline report. Neither one judges a pass, so the build compiles
the floor out and a fixture shape below one launch still runs its emulation
leg.

The rule cannot live in the kernel seam, and the reason is the family's own
gate: `//backends/cuda/kernels:pointwise_gpu_test` calls the kernel with a few
thousand elements and compares every one against a host reference, so a stop
there would refuse the test that proves the kernel this rule is calibrated
against.

**The consequence is a shape floor on a run, and it is large.** The binding
pass of a step is the narrowest one, which is `rows * hidden` for the norm and
the residual add: that pass moves `4 * rows * hidden` bytes at bf16. So a run
on a GPU needs `rows * hidden` of at least 2.51 million. The `big` profile
clears it at 16,384 rows of hidden 1280. The `demo`, `standard`, and `h100`
profiles do not: `h100` at batch 16 is 2.10 million, which is 16 percent
short, and batch 20 at a 256-token sequence is the smallest count that clears
it. A run at one of those three profiles now stops at its first elementwise
pass. `//backends/cuda/kernels:pointwise_benchmark` states the rate of the
passes that clear the floor, and
`//backends/cuda/kernels:pointwise_class_test` states the rule.


**State.** Shipped for five families and refused for the sixth. The helper is
header-only in `backends/cuda/kernels/device_utils.cuh`, so it inlines and
never merges a kernel boundary, and it landed as `ComputeVector`,
`FloatVector`, `VectorReady`, and `VectorGrid`. This section previously named
a `Packed<T>` with `LoadPacked` and `StorePacked`; no such symbol exists, so a
reader of an older note looks for the wrong name. `ComputeVector` is
`alignas(16)` and holds `16 / sizeof(ComputeType)` elements, so the fp32 build
packs four.

| Family | State | What moves in a vector |
|---|---|---|
| `pointwise.cu` | Shipped before this section | both operands and the result, for every flat code and the row-scale code |
| `attention.cu` | Shipped before this section | the streaming legs |
| `adamw.cu`, `muon.cu`, `muon_fused.cu` | Shipped before this section | the fp32 state and the compute copy beside it |
| `rms_norm.cu` | This change | `x`, `out`, `dy`, `dx`: the write pass of the forward and of the backward |
| `embedding.cu` | This change | the forward's gather of `out`, one table row per vector |
| `classifier.cu` | This change | the backward's write of `dlogits` |
| `grad_norm.cu` | Not done, on purpose | nothing: the reason is below |

**No reduction moves.** Every family in the table keeps its scalar reduction
helper. Only the element-wise traffic is packed. A packed call is therefore
identical to the scalar one in every bit, and not merely close. This is
stricter than the plan asked for: the plan accepted a moved per-thread sum and
let the oracle tolerance decide. The tree does not need to accept that,
because no reduction has to be packed to reach the bytes.

**`grad_norm.cu` is the one refusal, and the reason is arithmetic.** Its
partial kernel accumulates the sum of squares in double, and that norm is the
value the clip scale divides every gradient by. A packed load re-maps a thread
onto four consecutive elements instead of a strided set, so the double
accumulation order changes and the norm moves in its last bits. That is a
change to every update of the step, and it is not a change the plan's "Low"
risk column priced in. The read is also already coalesced: one warp reads 32
consecutive floats, so the vector form saves one instruction per four elements
and not one byte of traffic. It buys no bandwidth and spends the reference, so
it stays out until a GPU measurement asks for it.

**The byte rate is in, and now it is a field.** A row states the algorithm's
traffic of one call, and the report writes the byte rate and the share of the
GPU's memory peak beside the row's time (`nanochat/bench.h`). A kernel that
reads a row twice counts that read once, because the second pass is the one
the cache absorbs. Without the number a packed loop shows up as a time with no
denominator, which is why the plan put the rate first.

**The three conditions hold in every family.** The pointer is 16-byte aligned,
the row width divides by the vector width, and the row's own base is aligned
by that divisibility. `VectorReady` states the first two for the caller, and
the scalar kernel is the fallback. A buffer the caller does not own is
therefore never read past its end, and a shape the tests use can never reach a
packed loop by accident.

**What the gates are.** The existing family tests ride the GPU tiers. They now
cover both paths: a tiny shape whose row width is 4 or 8 takes the packed
loop, and a shape whose width is odd takes the scalar one. The CPU suite is
unchanged, because the CPU backend has one loop and that loop is the
reference.

The CPU leg ran and passed. `tools/nanochat test --profile h100`
compiles the same `.cu` sources with the host compiler, and it runs each block
as a set of fibers. Three tests therefore compare every packed path with the
CPU reference: `//tests:oracle_test`, `//tests:train_parity_test`, and
`//tests:numerics_trace_test`. All three passed.

What is left is the on-GPU tier, which measures and does not re-derive the
arithmetic. This section is therefore `Correct off device, and the GPU tiers
are pending a GPU run`.

### The classifier statistics hand-off

The classifier holds `raw_logits_` and `dlogits_`, each 4.3 GB at `R = 32768`
and `padded_vocab = 32768` in fp32. The logits buffer moves six times per
step, and two of those passes rebuild statistics that the forward pass already
had.

Two independent changes remove most of that traffic.

1. **The statistics hand-off.** `ClassifierForward` writes `(row_max, sum_exp)`
   per row and `ClassifierBackward` reads the pair. The pair is `2 * rows`
   floats, about 256 KB. The value is the same bit for bit on a device, because
   both calls use the same input, the same reduction, and the same order. Two
   logits reads and one `RowLogSumExp` call leave.
2. **The fused scale.** `ClassifierBackward` takes a `dlogit_scale` and writes
   `dlogits[j] = (p - onehot) * sech2 * row_scale * dlogit_scale`. The separate
   `PointwiseForward(kScale)` pass disappears. The store keeps the two roundings
   that pass had: the value rounds to the compute type, and the scale multiplies
   that rounded value. A bf16 build therefore keeps the bits it shipped with,
   and an fp32 build sees one multiplication by one constant.

Backward logits reads fall from 3 to 1 and scale passes from 2 to 0, which is
about 17 GB less traffic per step.

**The count applies to the fused family, and a GPU runs the fused family.**
`backends/cuda/caps.json` declares `override_classifier` on both `h100` and
`t4`, so the CUDA path takes the fused kernel. `src/ops.cc` takes the
composition only on a device without the bit. The CPU backend, the reference
values, and the evaluation path keep the composition, and
`src/reference_caps_test.cc` pins that the reference mask has no such bit.

The seam change is additive, and the architect owns the header. It landed with
the two new arguments trailing and defaulted, so no call site moved:

```cpp
// Forward writes the per-row statistics when `stats` is non-null:
// stats[2*r] = row_max, stats[2*r+1] = sum_exp. Evaluation passes null.
void ClassifierForward(const ClassifierParams& params,
                       const ComputeType* logits, const int* targets,
                       float* losses, float* stats = nullptr);

// Backward consumes the statistics when `stats` is non-null, and rebuilds them
// otherwise. `dlogit_scale` folds the loss normalization into the write.
void ClassifierBackward(const ClassifierParams& params,
                        const ComputeType* logits, const int* targets,
                        ComputeType* dlogits, const float* stats = nullptr,
                        float dlogit_scale = 1.0f);
```

The defaults keep every call site valid, and the null path keeps the current
behaviour, so the kernel test compares the two paths.

**What landed, and what each piece owns.** Both backend arms state both
arguments. `backends/cuda/kernels/classifier.cu` writes the pair from the
`RowLogSumExp` it already ran, and reads it instead of rebuilding.
`backends/cpu/kernels.cc` does the same. `src/ops.h` gains `stats` and
`dlogit_scale` on `ClassifierShape`.

`ops::ClassifierBackward` returns a bool that says whether the call folded the
scale. Only the fused arm can fold it, and the composition must still see its
pass. `src/model.cc` allocates `classifier_stats_` as `2 * rows` floats. It
fills that buffer on the training forward only, and drops the full-buffer
`kScale` pass when the call folded. The weighted path states `dlogit_scale` of
one, because its per-row array already carries `scale / divisor`. It therefore
keeps the arithmetic it had.

**One caveat, stated so no one chases it.** The CPU arm accumulates `sum_exp`
in double, so the pair it stores is the float-rounded sum and the rebuild is
the double one. The two paths there agree to the last bit of a float and not
past it, which the test states as a `1e-6` tolerance. On a device both paths
call the same float reduction, so the test compares those two for exact
equality.

**What this session did not measure, and what decides it.** The 17 GB and the
step time are the design's arithmetic and not a recorded run. The gate is the
step protocol of `docs/performance.md`. It takes two untraced runs of 200
steps on `base` at the H100, one before and one after. Each run reports the
step time and the Model FLOPs share. A `base` row enters
[baselines.json](baselines.json) only when the two runs agree on a direction.

The correctness gate ran here, and it needs no GPU.
`//backends/cpu:kernels_test` compares the two paths. `tools/nanochat test
--profile h100` runs the fused classifier through the emulator, because the
declared `h100` mask carries `override_classifier`, so
`//tests:train_parity_test` and `//tests:numerics_trace_test` compare the
hand-off with the CPU reference and both passed.
`//backends/cuda/kernels:classifier_gpu_test` is the on-GPU check. It compares
the two paths for exact equality, beside a `vocab` that divides by the vector
width and one that does not, and it did not run here.

**The rejected option.** `llm.c` overwrites the logits buffer with the
gradients, which would remove `dlogits_` and 4.3 GB of arena. This tree cannot
do it. `BackwardAccumulate` may run more than once per forward pass, and
`src/harness_test.cc` calls it twice with a half scale. The second call would
read gradients where it expects logits.

## See also

- model.md — the graphs the seam serves, and the optimizer step.
- [build.md](build.md) — the layers and the dependency invariants.
- [performance.md](performance.md) — the measurement protocol and the loop.
- [precision.md](precision.md) — the fp8 tier.
- [emulation-engine.md](emulation-engine.md) — the interposer and the emulation
  engine.
