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
| Composition | `RmsNorm`, `QkPrep`, `Classifier`, the value gate, `GradNorm`, `ScalarDot`, `SumFp32` | `src/graph/ops.cc`, once, for every backend |
| Fused override | a single-kernel replacement for one composition | a backend, optional, behind a capability bit |

The tiers are separate because the owners differ. The composition tier is
`src/graph/ops.cc`, and the Workflow workstream owns it. The stateful tier is
`src/optim/optim.cc`, and the Optimizer workstream owns it. A fused override belongs
to the backend that writes it.

The optimizers are not compositions. `AdamWUpdate` carries per-parameter-group
moment state, and `MuonUpdate` runs a batched GEMM and the Newton-Schulz
iterations.

### The primitive tier

Six utilities: `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize`, and
`GetCaps`. Thirteen required arithmetic entries: `Gemm` and `GemmWgrad`;
`RowReduce` and `SpanReduce`; `PointwiseForward` and `PointwiseBackward`;
`EmbeddingForward` and `EmbeddingBackward`; `AttentionForward` and
`AttentionBackward`; `SmearForward`, `SmearDecodeForward`, and
`SmearBackward`. Two optional fp8
entries add `QuantizeFp8` and `GemmScaledFp8`.

The tier boundary is what a backend supplies, not what it computes by hand. A
primitive that delegates to a library is still a primitive: on CUDA, `Gemm` and
`GemmWgrad` run the hand warpgroup body, and on the CPU they are a reference
loop.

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

Every entry of the seam, with its tier. The seam has 37 symbols, and this table
classifies all 37. `caps.json` carries no utility or primitive inventory because
the linker requires the complete seam. This table is the readable tier view.

| Entry point | Tier | Note |
|---|---|---|
| `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize`, `GetCaps` | primitive | the six utilities |
| `Gemm` | primitive | the hand warpgroup body on CUDA, a reference loop on the CPU |
| `GemmWgrad` | primitive | accumulates into fp32 parameter gradients |
| `RowReduce` | primitive | per-segment scalars, with a combine op and an offset |
| `SpanReduce` | primitive | a ragged list in device memory to one scalar |
| `AttentionForward`, `AttentionBackward` | primitive | causal, group-query, full and sliding window |
| `PointwiseForward`, `PointwiseBackward` | primitive | one closed op-code table, grown additively |
| `SampleTokens` | primitive | logit softcap and one device token draw per row from a host quantile |
| `EmbeddingForward` | primitive | the gather |
| `EmbeddingBackward` | primitive | the scatter-add |
| `SmearForward`, `SmearDecodeForward`, `SmearBackward`, `SmearNormBackward` | primitive | the bigram residual, the cached-previous decode smear, its backward, and the fused smear plus RMSNorm backward |
| `QuantizeFp8`, `QuantizeFp8Both`, `GemmScaledFp8` | primitive | optional fp8 tier: the hand warpgroup body serves the three forms; the dual cast writes both operand layouts and the backward reuses them, including the fp8 weight gradient |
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
them with the fused `RmsNorm` pair at the fp32 parity bound. Two call sites
needed a field the descriptor lacks.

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
2. **`src/graph/ops.cc` is the composition tier.** Every function there is
   expressible over primitives alone, and each fused kernel lives in the
   backend as an override.
3. **The resolution happens once.** The planner records the choice, and a launch
   reads the plan.

The consequence for the CPU backend is deliberate. It is primitives plus
compositions, and its fused overrides are unreachable: its `caps.json` declares
no `override_*` bit, so the planner resolves every composition to the
composition path. The fused symbols that remain in `backends/cpu/kernels.cc`
go once `src/` calls the composition instead. The fixtures prove that the
values stay inside the committed tolerance.

### When a composition cannot express its backward

A composition becomes the definition of a fused kernel only if its backward is
writable over primitives. Today a backward saves state inside the kernel:
`QkPrepBackward` recovers the norm statistics from the saved forward `q` and
`k`, and `ClassifierBackward` reads the saved logits. A composition makes the
same decision at the composition level.

When a composition's backward needs an operation the primitive set lacks, add
the missing primitive. Do not keep a fused kernel. A new primitive serves
every future composition, and a fused kernel serves one composition and must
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
than a status. `src/graph/kernel_params_check.h` gives a composition in `src/graph/ops.cc`
one way to state what the entry it calls assumes, and a debug build then names
the boundary and the condition that a caller broke.

A release build pays nothing: under `NDEBUG` the macro is `((void)0)`. The check
calls no kernel, reads no device memory, and waits for nothing, so a debug build
keeps the asynchrony of a release build. A `ScalarArg` that the caller keeps on
device passes unchecked, because reading it would add the host round trip the
check exists to avoid.

### The contract model

The seam stays one contract with one version. One backend build implements the
complete `include/nanochat/kernels.h` header. It does not pin a version per
entry. A missing seam symbol fails at link time.

The header preamble records the seam version. Each in-tree `caps.json` file pins
the version its backend implements. `tools/contract_vocabulary.py --check`
compares those pins with `kKernelSeamVersion`. A backend cannot ship a partial
seam with a composition fallback. Its bring-up cost covers the whole seam
([the primitive tier](#the-primitive-tier)).

## The GEMM: the warpgroup body

The tree asks one device path for every GEMM call: the hand warpgroup mainloop
of `backends/cuda/gemm/gemm_wgmma.cu` ([the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop)). The seam has no second implementation
and no library arm. A call the body cannot take stops at the host with its shape
and its condition.

**One family states a stand-in, and it is temporary.** The Muon batched product
(`backends/cuda/kernels/muon_gemm.cu`) sends a call whose *layout* the body
refuses to the vendor library, because one of its groups is degenerate. That
stand-in is this family's and not the seam's, and
[the section below](#the-library-stand-in-for-a-degenerate-group) states what it
serves, what it costs, and the two ways to delete it.

**The arithmetic, the plan, the tile loop, and the results of this section are
removed.** They held the Hopper mainloop that the tree borrowed from NVIDIA
CUTLASS, its scaled fp8 arm, the candidate registry, and the sweep that
promoted a candidate onto a shape. The five candidates cost eight vendor
instantiations each and several minutes of compile time per target, and the
measurement never gave a promoted row more than 1.18 of cuBLAS. The vendor
headers left the tree in this revision, so the numbers stay where they were
and only these sections are missing.

No frozen header changes, and the seam gains no entry point: `Gemm`,
`GemmWgrad`, and `GemmScaledFp8` hold every signature these paths need.

The seam names no vendor library. There is no library policy to state for the
GEMM: the CUDA backend serves `Gemm` and `GemmWgrad` itself, and
`GemmScaledFp8` states the fp8 tier's withdrawal. `Caps::has_cublas` and
`NANOCHAT_GEMM_LIB` are gone with the library arm; the body is the only path
that the seam answers.

### The library stand-in for a degenerate group

**The refusal.** The body's rules describe its staging layout and not the
arithmetic. It consumes whole sixteen-element contraction atoms, and it stages
both operands and the store through a copy engine that states sixteen-byte
cells, so `k` must be a multiple of the atom and every leading dimension and
plane stride must sit on that boundary (`backends/cuda/gemm/gemm_shape.h`,
`JudgeWgmma`). The row count is relaxed, because the store clamps at the row
extent.

One Muon group is below the atom. The value gate is
`transformer.h.N.attn.ve_gate.weight` of shape `[kv_heads, kVeGateChannels]`, and
`kVeGateChannels` is 12 (`src/graph/ops.h`), so an `anchor_medium` profile group states
`m=5 n=5 k=12 batch=10 lda=12 ldb=12 ldc=5` with a plane stride of sixty
elements. Three of the six conditions fail: `tile` on `k`, and `stride` on the
two leading dimensions and on the plane stride. The gate is a Muon parameter
because it is a `transformer_matrices` parameter of the reference's grouping
(`docs/python.md`, the category table), so the grouping cannot simply move it.

**The stand-in.** `MuonBatchedGemm` asks the judge before it asks the seam. A
refusal of `tile`, `stride`, or `pointer` goes to
`cublasGemmStridedBatchedEx`; a refusal of `form` or `device` keeps its stop,
because the library is a stand-in for a layout and not a claim about a form the
build does not instantiate. The library is column-major and the seam is
row-major, so the call is the transposed product with the operands swapped:
`m` and `n` exchange, `b` arrives with `ldb` and its own transpose flag, `a`
with `lda` and its own, and the two plane strides swap with them. The arithmetic
is unchanged: fp32 accumulation over the same operands in the same order per
element, so an optimizer step keeps its values.

**What it costs.** One library dispatch for each refused product, which is
fifteen dispatches a step for this group. The group is ten matrices of sixty
elements, so the dispatch is the whole cost and the arithmetic is nothing. No
rate row covers it and none should be cited: `docs/baselines.json` measures the
body against the library on the closed list of the model's Linear shapes only.

**The two ways to delete it.** Either one removes the library from the tree
again, and the check is a search for a library call under `backends/cuda/`.

| Route | What it does | The constraint | Where it lives |
|---|---|---|---|
| Pad the operand to the atom | Stage `A`, `B`, and `C` into a sixteen-element contraction and sixteen-byte pitches, run the body, copy the result back | The pad must stay inside the product calls. NorMuon reduces the mean squares over the row and column counts and its global scale over them too, so a padded *group* changes the update even though a padded product does not | `backends/cuda/kernels/muon.cu`, beside the three product calls |
| A small-matrix product | One kernel that walks a degenerate group with plain loops and fp32 accumulation, and states no atom | It must keep the element order the reference fixes, because the family's tolerance and the committed fixture are the gates | `backends/cuda/kernels/`, with a row in the family's benchmark |

The pad is the smaller change and keeps one arithmetic path. The small-matrix
product is the smaller *cost*, because this group's products are about ninety
thousand operations a step, and it keeps a library out of the tree. Neither one
is measured yet.

**What this section does not decide.** `backends/cuda/gemm.cu` has no library
fallback for any other caller, although `backends/cuda/gemm/README.md` still
states that it keeps one for a call the body does not take. The two disagree,
and this section fixes the disagreement for the Muon family only. Whether the
seam restores a stand-in for every refusal is the GEMM workstream's question and
stays open here.

### The hand warpgroup mainloop

**The performance class, and why a call stops.** The seam answers one path for
every call. It also answers a second question before it dispatches: is this call
worth the GPU at all. The rule is `backends/cuda/gemm/gemm_class.h`, and it
holds three conditions.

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


**Status.** The body is 128 by 256 by 64, three instantiations over the three
operand forms, a producer warpgroup, a bulk store, and a grouped raster. It
states two schedules: a walk and a split. A walk runs three stages with the
store beside the window. A split call runs four with the store over it. Two
other schedules for the walk were measured and refused. The device gate passed
on an H100 80GB HBM3 over all three forms and both stores. The GPU row is the
`gemm_wgmma` entry of
[baselines.json](baselines.json): 0.807 to 1.024 of cuBLAS over the 15 served
rows at a mean of 0.894, with `linear:wgrad:kv` and `linear:dgrad:fc` at or
past parity, and every row in the performance class of the section above. The
split's reduction pass is the last change, and it held 41 and 25 percent of the
two rows that split. The judge and the host stop are in, and the body serves
every call, including the Muon product's batch.

Four facts decide the body. The work is the big tensor shapes. A second kernel
is a cost to avoid. cuBLAS is a baseline, so a shape the body cannot take stops
at the host. And the Muon product is the benchmark's own question, which the
model answers later.

The subject is the warpgroup body: a hand-written kernel on the warpgroup
instruction. The compile cost decided it. One candidate translation unit of
the vendor route held 523,446 preprocessed lines and compiled in 4:16 on the
development host, and the whole vendor arm took 44 minutes there. The body is
one translation unit of 38,279 lines and compiles in 19 seconds. The vendor
arm is not in the tree, so the body is the one device path.

**The four decisions of the body.**

1. **One schedule, and no registry of its own.** The body states one tile and
   one pipeline depth. It takes no cluster, so the launch form stays the tree's
   one launch. No shape selects another schedule of the body, and the vendor
   registry that would have chosen one is gone.
2. **One body, four kernels over three forms.** The forward stores bf16 from a
   transposed second operand, the input gradient stores bf16 from a plain one,
   the weight gradient stores fp32 from a transposed first operand, and the
   attention backward's two gradients store bf16 from that same transposed
   first operand. Each serves five rows of the closed list. The batch is the
   map's third axis, so a batched call of any form is still one launch and no
   pass copies a group into a stacked layout. Those 15 `linear` rows are the
   class; the Muon products are batched calls the same body serves.
3. **The Muon product is the benchmark's own shape set, not a GEMM row.** The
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

1. **A refusal replaces the fallback everywhere.** No call reaches cuBLAS; a
   shape the body cannot take stops at the host instead.
2. **The fp8 tier is served by the hand body.** The fp8 seams keep the
   E4M3/E4M3 forward and E5M2/E4M3 input-gradient operands. The weight-gradient
   pair keeps the dense body because the two saved operands would need a
   transpose and a full-size quantize for one product.
3. **The device floor is `sm_90a`,** so the T4 leaves the supported list.
4. **The closed shape list stops being a routing table.** It becomes the
   benchmark manifest, the seam reads no table, and the Muon rows move into the
   shape set that the benchmark states for itself.

The warpgroup body is the emulated leg of the package, because the emulation
engine maps the mechanisms it calls. It serves every row of the class.

**Why the rate is reachable.** The instruction alone, with no data movement,
reads 98.3 percent of the GPU peak over the 1280 by 1280 by 1280 shape.
cuBLAS holds 693 to 785 TFLOP/s on the rows above 4096, which is 70 to
79 percent of the declared peak. The instruction is therefore
not the ceiling. The copy, the shared layout, the pipeline depth, and the
store hold the gap, and each one is a mechanism of [the hand warpgroup
mainloop](#the-hand-warpgroup-mainloop).

**The files and the targets of the body.**

| Item | State |
|---|---|
| `backends/cuda/gemm/wgmma_tile.h` | The schedule: 128 by 256 tile, two consumer warpgroups and one producer, k slice 64, three stages, the store buffer beside the window, and the register budget of the two roles |
| `backends/cuda/gemm/gemm_wgmma.cu` | The body: the tiled copy, the three-stage handoff, the `m64n256k16` product at three operand forms, the producer warpgroup, `setmaxnreg`, and the swizzled bulk store. One translation unit, 8.9 KB of object |
| `backends/cuda/kernels/hopper_ops.cuh` | The atom at `m64n256k16`, `m64n128k16`, and `m64n64k16`, the tiled copy and its bulk store, the `mbarrier`, `setmaxnreg`, and the two orientations of a descriptor. The emulator links this header, so it serves two workstreams |
| `//backends/cuda/gemm:gemm_wgmma` | Builds at bf16 and `sm_90a` in 19 seconds |
| `tools/cuda_sim/emu:gemm_wgmma_emu_test` | The off-device gate, in the default loop: eleven cases over the three forms, both stores, a k tail, a ragged column panel, and the alpha and beta terms |
| The pipeline, the tiled copy, the shared layout, and the bulk store | Present. The pipeline is three deep, the copy is the tiled copy and its bulk store, and the body states each one |
| The cluster, its multicast copy, and the tail | Absent. The launch form states no cluster dimension, the emulation states that the multicast forms of the bulk copy are outside its first cut, and one block holds a multiprocessor at 214,016 B |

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

Three consequences follow, and each one is part of the schedule and not a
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
  A second schedule is the cost this revision exists to avoid, and [the GEMM: the warpgroup body](#the-gemm-the-warpgroup-body)
  already states that tuning a narrow tile is not the work.

**What the body takes.** Seven conditions. No row of the 15 linear rows fails
one of them. The table therefore guards the shape the model adds next, and it
lists no present exception.

| Condition | Its reason |
|---|---|
| A bf16 product, with C at bf16 or fp32 | The two store paths |
| One of the three operand forms the build instantiates | Each form states its own two maps and its own descriptor pair |
| Any batch, with every plane stride on 16 bytes | The maps are rank three, `blockIdx.z` names the plane, and the caller's own `stride_a`, `stride_b`, and `stride_c` place it |
| Any `M` and any `N` | The epilogue's output map clamps the store at the row extent, and a partial column tile is clamped the same way |
| `K` is a multiple of 16 | The instruction's k atom |
| Every pointer and every leading dimension on 16 bytes | The copy engine's granularity |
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
| `batch` | 10 | The body mapped one problem, so the grid was two dimensions and the pointer arithmetic held no slice base | An axis of the same body. The maps are rank three, `blockIdx.z` names the plane, and the caller's own plane strides place it, so no pass copies a group into a stacked layout. The Muon products are batched calls that reach this body |
| `tiles`, the tiny group | 3 | A 128 by 256 tile cannot fill a GPU with ten tiles, and 60 outputs is launch cost | The fused Muon kernel, and the benchmark states which shape wins |
| `tiles`, the weight gradients | 4 | The GPU holds 132 blocks, and 25 to 200 tiles is under two waves | It is served. The wave loss is a number in the report, and the row under-fills the GPU |

**The Muon product reaches the same body.** A Muon polar product is a batched
call of forty small matrices. `MuonBatchedGemm` forwards to the seam's `Gemm`,
which serves the body because the maps are rank three. There is no library call
and no second path.

**The Muon product belongs to the benchmark.** A Muon call is not one of the
15 Linear rows, though the same body serves it. The benchmark describes the
shapes, times the arms, and names the smallest shape that keeps the rate.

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

The 13 Muon rows of the closed list hold 5.44 ms of that 9.80 ms, 55 percent of a
step. They run on the same body now, and the benchmark's shape set still decides
which side the model uses. The launch-bound 5 by 12 group shows why the split
matters: three rows of the sample are 1.96 ms, all launch cost.

**The fp8 tier is served by the hand warpgroup body.** `GemmScaledFp8` runs
`wgmma.mma_async.m64n256k32` over eight-bit operands with an fp32 accumulator,
and applies the two tensorwise scales in the epilogue. The quantizer runs two
parallel passes without host traffic. `QuantizeFp8Both` writes the row-major
and transposed k-major operands from one amax pass and one cast pass. The
forward saves both layouts, and the input-gradient and weight-gradient GEMMs
reuse them with one shared output-gradient cast. No graph path runs a staging
transpose over the quantized bytes.

**The device floor is `sm_90a`.** The body compiles for that architecture and
the host check refuses every other device. The T4 leaves the supported list,
which withdraws the fp32 tile and its two GPU gates. No tree claims a device
it cannot serve. A withdrawal is a version change, so it belongs to
[the contract versions](contract.md#the-four-contracts) and to the device
declaration in `backends/cuda/caps.json`. An architecture above `sm_90a` needs its own target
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
   now. The same rule is what `src/graph/ops.cc` states about the same question.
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
   last product before either writes there. The shipped walk replaces both of
   those with three stages and a store region of its own.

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
answers and a scalar lane stands in line for every request. The rates are
below.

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
moved from 0.776 to 0.786. The pass continues from here, and its fifth reading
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

The limiter is inside the block, and a trace of the two rows names it. The
tensor loop runs at or above the rate a row that fills the GPU reaches, and the
reduction pass held 41 and 25 percent of these two calls at an eighth of the
memory rate before the fix.

**The gates.**

1. **Correctness.** Every served row matches the reference over all three forms
   and both stores, off device and on the GPU. The device gate states one tile
   row for most cases, which leaves the raster's row count, its padding, and a
   group wider than one tile untested; three cases with two tile rows state
   them.
2. **Rate.** The report states each served row against cuBLAS as its baseline.
   Parity is the target and not a route: a row below parity still runs on the
   one body, and the report states how far under parity it reads.
3. **The Muon product.** The report names the smallest square product within the
   margin of the best rate, and the model change that follows is a separate step
   with its own measurement.
4. **The library is gone.** No device source names cuBLAS or cublasLt, and one
   run of a shipped profile reaches no stop and issues no fp8 call.
5. **Cost.** One body, three instantiations, and no vendor header. A clean build
   stays under two minutes on the development host.

**The shape list is one function.** The function is the only answer the seam
gives, so a new shape is added by one condition and a rebuild.

The fp8 refusal is a prerequisite of that answer. A profile that reaches the fp8
seam stops on the host until the tier returns; the Muon product is served by the
same body. The stop costs no GPU time and names one shape.

**What the off-device leg requires.** Three lines, and each one is a contract
of the emulation and not a preference:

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
   gives a wrong answer. The judge is host-only, so the off-device leg covers
   every form and both stores before a GPU is spent.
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
   this body's Linear rows, so a rate campaign on the 45 percent that remains
   cannot move the whole step. The Muon rows are the ones to measure first for a
   step-time gain, and the benchmark's own shape set still names the answer even
   though the body serves the product.
6. **Two tries is the whole budget.** A body that misses its rate gate twice is
   not a third schedule. The record states the two numbers it read, and the
   question returns to the architect.
7. **The compile cost left with the arm.** A build now compiles the body alone,
   so the cost gate holds for the whole tree and not only for a clean one.

**Where a rate result lands.** A rate and the mechanism behind it go in [the
hand warpgroup mainloop](#the-hand-warpgroup-mainloop), a measured row goes in
[baselines.json](baselines.json), and an arm with its refusals goes in
[backends/cuda/gemm/README.md](../backends/cuda/gemm/README.md).

## The Muon stage as one call

**The chain, and why it leaves the device half idle.** One Muon group runs
thirty-eight launches (`backends/cuda/kernels/muon_fused.h` counts them). The
first seven prepare the momentum, the equilibration, and the divisor. Each Polar
Express iteration then runs three batched products and two elementwise passes.
The last six renormalise, reduce the variance, and write the update. The passes
depend on each other, so the memory system and the tensor pipes take turns. A
group's products move almost no traffic, and its elementwise passes move almost
no arithmetic. A step runs thirteen groups, and no group's product waits on
another group's anything.

**The seam addition.** Seam 5 adds `OptimizerStage`, which states both halves of
the stage in one call: every AdamW parameter and every Muon group
(`AdamWGroupArgs`, `MuonGroupArgs`, `include/nanochat/kernels.h`). The contract
has two parts. Each record's answer is the answer `AdamWUpdate` or `MuonUpdate`
gives it. Nothing is reordered across the call's own boundary. A backend with one
stream therefore conforms by looping, which is also the order the halves take. A
caller with only a Muon half states no AdamW records, so one entry covers both
halves and the Muon half alone.

**Why one entry and not a stream slot.** A stream parameter on the seam would
change the meaning of every entry. A caller that forgot a join would read a
buffer a kernel had not finished writing. The stage entry states work that shares
no buffer. The backend joins its lanes before it returns, so no other entry knows
a lane exists.

**The two lanes.** `backends/cuda/device.{h,cu}` adds a lane. Lane 0 is the
legacy default stream every entry already uses. Lane 1 is a
`cudaStreamNonBlocking` stream created on first use. The non-blocking flag is
the whole mechanism: a blocking stream synchronizes with the legacy default
stream, which would serialize the two lanes and buy nothing. `OptimizerStage`
puts the AdamW half on the overlap lane and dispatches the Muon groups
round-robin over both. It records an event on the default stream before it
starts, and one on lane 1 before it returns, so the seam's one-stream ordering
holds for every later entry.

The working set is per lane, because one lane writes its stack while the other
lane works. It costs 1.31 GB at the widest group of the `anchor_medium` profile at bf16,
and 2.6 GB at fp32.

Two hazards remain. `cudaMalloc` synchronizes the device, so the working set
grows on first use inside the pipeline and the first step of a run overlaps less
than the ones after it. The batched product also binds its library handle to the
lane's stream on every call (`muon_gemm.cu`), because one handle bound to one lane
would order the other lane's product behind it.

**The emulated answer.** The engine runs one kernel at a time and completes it
where it is written. So `LaneUsable` is false there, the joins have nothing to
wait for, and the set entry takes the ordered loop.
`//backends/cpu:kernels_test` asserts that the set form and the single-group form
produce the same bytes, in both backends that compile it.

**What the schedule is worth.** The shipped schedule is `OptimizerStage`. The
medium-anchor step baseline (`docs/baselines.json`,
`step_bench_anchor_medium`) reads the optimizer phase at 31.958 ms against
13.838 ms. `muon_stage_anchor_medium` reads part of it: the Muon stage is
27.597 ms, with 16.41 ms of products and 11.19 ms of elementwise passes.

**Why the ceiling is here.** The benchmark's five groups sum to 16.41 ms of
products, and a perfect two-lane packing of them would finish faster than the
26.27 ms one call of the stage takes (`docs/baselines.json`,
`muon_set_and_loop`). Both kinds of kernel size their grid to the whole device,
so two of them time-share one set of multiprocessors. The schedule recovers the
launch tails and nothing more.

The passing conclusion is the one to keep. The elementwise passes are work the
device must still do. They are not capacity that the products leave free. So no
schedule hides them. The gain also falls as the products grow. It reads 6.9
percent at zero Polar Express iterations, 5.9 percent at one, and 4.8 percent at
five.

**The second half: AdamW beside Muon.** The two halves of an optimizer step share
no buffer. AdamW states 293.6M elements at the `anchor_medium` profile. That is about 5.3
GB of traffic, and the Muon products reach 0.65 of their compute bound. So the
streaming half can in principle fill the bandwidth that the products leave. It
also has no phase of its own. It can start at the first launch and run through
the whole stage.

Seam 6 states that in one entry. `OptimizerStage` takes the AdamW records and the
Muon groups of one step (`backends/cuda/kernels/optimizer_stage.cu`). The backend
queues the AdamW half on the overlap lane and then runs the Muon set call. The
Muon groups that land on that lane follow the AdamW calls in stream order, so no
event is needed to keep their order. The groups that land on the default stream
start at once. The call joins before it returns, so the scatters and the
pre-clip norm readback that follow are ordered.

**What the whole stage is worth.** The `muon_set_and_loop` benchmark
(`docs/baselines.json`) reads 26.272 ms for one call of the stage against
27.597 ms for one call per record, which is 4.8 percent of the stage. The
medium-anchor step baseline (`step_bench_anchor_medium`) reads the
optimizer phase at 31.958 ms against 13.838 ms. The elementwise passes are work
the device must still do, and they are not capacity the products leave free.

**What the stage does not fix.** The overhead the fold removes is a pass over the
stack, and the stage adds none of it back. It only recovers the launch tails of a
chain that stays phase-locked, and the streaming half of a step whose memory
system is already busy. The passes themselves are the cost, and the schedule that
removes them is the fused path at the price of its hand GEMM.

## Two kernel designs

Both changes keep the frozen seam's meaning, and neither adds an entry point.

### Vectorized row kernels

**The pointwise entries have their own class.** A row or elementwise pass
reuses no operand, so its arithmetic intensity is one or two FLOP for each byte
by construction: `relu^2` over the `anchor_medium` MLP reads 0.5 against a GEMM's 961.
Judged by the GEMM's bound, every pass in the tree would be refused, and a
rule that fails a well-formed memory-bound pass measures the wrong resource.
So the pointwise entries state their own rule,
`backends/cuda/kernels/pointwise_class.h`.

A pass is read against the memory rate and it breaks on the dispatch. The seam
states one contiguous run and no strides, so a pass cannot lose the vector
unit to a layout; it can only be too small. The rule is therefore one
condition: a pass must move at least one launch of traffic, which is 10.05 MB
on the H100. The second number, `kMemoryShare = 0.8`, is the share of the
memory peak a pass that clears the floor should reach. It is a target and not
a gate: the recorded entry `pointwise_bf16` reads 0.65 to 0.84 on the large
arithmetic passes and lower on the transcendental and small rows, so a kernel
change closes that gap, not a threshold change.

**This rule stops a step, and it does not stop a kernel.** The rule lives
above the seam (`include/nanochat/pointwise_class.h`), and `src/graph/ops.cc`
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

The rule cannot live in the kernel seam, and the reason is the pointwise gate:
`//backends/cuda/kernels:pointwise_gpu_test` calls the kernel with a few
thousand elements and compares every one against a host reference, so a stop
there would refuse the test that proves the kernel this rule is calibrated
against.

**The consequence is a shape floor on a run, and it is large.** The binding
pass of a step is the narrowest one, which is `rows * hidden` for the norm and
the residual add: that pass moves `4 * rows * hidden` bytes at bf16. So a run
on a GPU needs `rows * hidden` of at least 2.51 million. The
`anchor_medium` profile clears it at 55,296 rows of hidden 1280. The `demo`
and `standard` profiles do not. A run at one of those profiles now stops at its
first elementwise pass.

**Single-token decode is exempt.** The decode step runs one row through the
inference graph, so its pointwise passes cannot grow to the floor, and refusing
them would stop every generated token on a device. `src/graph/generate.cc`
creates an `ops::PointwiseFloorExemption` for `num_tokens == 1` only. Prefill,
evaluation, and training keep the rule. The inference workspace aligns every
slot on sixteen bytes, so the hand GEMM's pointer rule holds at any sequence
length. `//backends/cuda/kernels:pointwise_benchmark` states
the rate of the passes that clear the floor, and
`//backends/cuda/kernels:pointwise_class_test` states the rule.


**State.** Shipped for every kernel in the table below except `grad_norm.cu`.
The helper is header-only in `backends/cuda/kernels/device_utils.cuh`, so it
inlines and never merges a kernel boundary, and it landed as `ComputeVector`,
`FloatVector`, `VectorReady`, and `VectorGrid`. This section previously named
a `Packed<T>` with `LoadPacked` and `StorePacked`; no such symbol exists, so a
reader of an older note looks for the wrong name. `ComputeVector` is
`alignas(16)` and holds `16 / sizeof(ComputeType)` elements, so the fp32 build
packs four.

| Kernel | State | What moves in a vector |
|---|---|---|
| `pointwise.cu` | Shipped before this section | both operands and the result, for every flat code and the row-scale code |
| `attention.cu` | Shipped before this section | the streaming legs |
| `adamw.cu`, `muon.cu`, `muon_fused.cu` | Shipped before this section | the fp32 state and the compute copy beside it |
| `rms_norm.cu` | This change | `x`, `out`, `dy`, `dx`: the write pass of the forward and of the backward |
| `embedding.cu` | This change | the forward's gather of `out`, one table row per vector |
| `classifier.cu` | This change | the backward's write of `dlogits` |
| `grad_norm.cu` | Not done, on purpose | nothing: the reason is below |

**No reduction moves.** Every kernel in the table keeps its scalar reduction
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

**The three conditions hold in every kernel.** The pointer is 16-byte aligned,
the row width divides by the vector width, and the row's own base is aligned
by that divisibility. `VectorReady` states the first two for the caller, and
the scalar kernel is the fallback. A buffer the caller does not own is
therefore never read past its end, and a shape the tests use can never reach a
packed loop by accident.

**What the gates are.** The existing kernel tests ride the GPU tiers. They now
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

**The count applies to the fused classifier entry, and a GPU runs it.**
`backends/cuda/caps.json` declares `override_classifier` on both `h100` and
`t4`, so the CUDA path takes the fused kernel. `src/graph/ops.cc` takes the
composition only on a device without the bit. The CPU backend, the reference
values, and the evaluation path keep the composition, and
`src/spec/reference_caps_test.cc` pins that the reference mask has no such bit.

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

`ops::ClassifierBackward` returns a bool that says whether the call folded the
scale. Only the fused arm can fold it, and the composition must still see its
pass. `src/graph/model.cc` allocates `classifier_stats_` as `2 * rows` floats. It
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

**What decides it.** The 17 GB and the step time are the design's arithmetic and
not a recorded run. The gate is the step protocol of [profiling.md](profiling.md#the-measurement-protocol).
It takes two untraced runs of 200 steps on `base` at the H100, one before and
one after. Each run reports the step time and the Model FLOPs share. A `base`
row enters [baselines.json](baselines.json) only when the two runs agree on a
direction.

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
`src/harness/harness_test.cc` calls it twice with a half scale. The second call would
read gradients where it expects logits.

## See also

- [model.md](model.md) — the graphs the seam serves, and the optimizer step.
- [build.md](build.md) — the layers and the dependency invariants.
- [profiling.md](profiling.md) — the measurement protocol and the loop.
- [precision.md](precision.md) — the fp8 tier.
- [emulation-engine.md](emulation-engine.md) — the interposer and the emulation
  engine.
