## Part 3. The GEMM: the vendor mainloop and the warpgroup body

The tree asks three device paths for a GEMM call, in this order, and keeps
cuBLAS for every call none of them takes.

1. The hand warpgroup mainloop of `backends/cuda/gemm/gemm_wgmma.cu`. It is the
   shipped answer for every call of its class (section 4).
2. The Hopper mainloop that NVIDIA CUTLASS supplies, one candidate of the
   registry at a time (section 2 and section 5).
3. The scaled fp8 arm of that same mainloop (section 3).

Section 1 states the seven mechanisms a Hopper mainloop needs. Section 5 states
the candidate registry and the measurement protocol that promotes a candidate.
Section 6 is the rate backlog.

No frozen header changes, and the seam gains no entry point: `Gemm`,
`GemmWgrad`, and `GemmScaledFp8` hold every signature these paths need.

Every arm is a measurement switch and not a build: `NANOCHAT_GEMM_LIB` names
one arm for an A/B run, and an unset variable leaves the shipped answer.

### 1. What the Hopper mainloop must have

The reference implementation is NVIDIA CUTLASS at `b2f249a`. The Hopper path of
that library supplies seven mechanisms. The hand warpgroup body of
`backends/cuda/gemm/gemm_wgmma.cu` holds the first six.

| # | Mechanism, and where CUTLASS does it | The warpgroup body |
|---|---|---|
| 1 | WGMMA takes a 64-bit shared descriptor for each operand. No register copy, no `ldmatrix` (`cute/arch/mma_sm90_gmma.hpp`, `mma_async.m64n128k16`) | The `m64n256k16` product over a descriptor pair |
| 2 | One thread issues a whole tile copy, through the Tensor Memory Accelerator (TMA) (`sm90_mma_tma_gmma_ss_warpspecialized.hpp:355`) | One tiled copy a box, five boxes a stage |
| 3 | A 128-byte swizzled shared atom, so the descriptor encodes a conflict free read | The 128-byte swizzle on both operands, in either orientation |
| 4 | Four to six stages, counted from the 227 KiB device window | Three stages of 48 KiB |
| 5 | One producer warp, one consumer warpgroup, and named barriers | One producer warpgroup and two consumer warpgroups, with `setmaxnreg` at the split |
| 6 | The accumulator goes register to shared to global as one bulk store for each subtile | The swizzled store buffer beside the window, one bulk store a panel |
| 7 | A cluster with multicast, an L2 swizzle, and a stream-K scheduler | Absent: the launch form states no cluster dimension, and section 4 says why |

Mechanism 1 carries about half of the gap on its own. Mechanism 6 is why the
weight gradient rows lose a further fifth of their rate.

A vendor candidate holds the same seven, because the seven are the code of
`sm90_mma_tma_gmma_ss_warpspecialized.hpp`. One candidate instantiates that code
at its own tile and stage count, and the registry of section 5 names each one.

### 2. The vendor mainloop: the fetch, the tile, and the gates

The tree does not write a Hopper mainloop. NVIDIA CUTLASS holds it, and
[dev/cutlass/README.md](../dev/cutlass/README.md) is the bring-up record.

| Decision | The answer | The record |
|---|---|---|
| How the headers arrive | `third_party/cutlass.bzl` fetches commit `b2f249ac` as an external repository | [build.md](build.md#third-party-code) |
| Why not tracked files | The lint pass checks every `git ls-files` source, and the headers break four of its five checks | `third_party/cutlass.bzl` |
| Which architecture | The adapter target states `archs = ["sm_90a"]` on itself, so `.bazelrc` gains nothing | `dev/cutlass/README.md` § 1 |
| Which tile | 128 by 256 by 64, cluster 2 by 1, three stages, 215,040 B | `dev/cutlass/README.md` § 3 |
| Which shapes | Four conditions in `gemm_shape.h`; a refused call keeps cuBLAS | `backends/cuda/gemm/README.md` § 16 |
| Which tile widths | The cooperative schedule refuses a tile narrower than 128 in M, so no candidate states 64 by 256 | `dev/cutlass/README.md` |

The object of one candidate holds `UTMALDG.3D`, `UTMALDG.3D.MULTICAST`,
`UTMASTG.3D`, `HGMMA.64`, and `USETMAXREG`. Those are mechanisms 2 to 7 of
section 1 in one build.

**The vendor arm has no emulated leg.** The emulation engine maps a mechanism
only through `backends/cuda/kernels/hopper_ops.cuh`, and NVIDIA CUTLASS states
its instructions as its own inline assembly (section 9.5 of
[simulator.md](simulator.md)). The hand warpgroup body calls that header, so the
off-device leg is the body and not the vendor mainloop.

**Gate 0 is a rate for each SM and not for the card.** One warpgroup on one SM
cannot exceed that SM's share of the peak, which is 989 TFLOP/s over 132 SMs, or
7.49 TFLOP/s. The gate reads 85 percent of that share from the one-block row and
85 percent of the peak from the full-grid row. `dev/kernels/wgmma_bench.cu`
reports both rows, under the `wgmma:` prefix, and `//dev/kernels:README.md`
holds the run command. The probe needs `sm_90a`, so its target states that
architecture for itself and the target carries `manual`.

**Gate 0's result.** `dev/kernels/wgmma_bench.cu` measures one warpgroup on a
resident 64 by 64 A tile and a 128 by 64 B tile. It reads that tile through a
hand-built descriptor, and the timed loop moves no global memory. The card job
`wgmma_bench` of `tools/modal/app.py` builds it at `sm_90a` and runs it on the
H100 leg, and `--rows phase0` returns these rows from the one document it
states. One warpgroup held 7.415 TFLOP/s, which is 99.0 percent of the per-SM
share of the peak. Two warpgroups on every SM held 972.1 TFLOP/s, which is 98.3
percent of the card peak. **The gate passed.** Both rows are a minimum of three
windows of three calls, with the second-level cache flushed before every call,
over the protocol of `backends/cuda/kernels/testing/bench_protocol.h`.

That source file absorbed the standalone Phase 0 probe, so the same binary and
the same card job also carry the Phase H1 rows of [attention.md](attention.md)
Part 8 under the `attention-wgmma:` prefix. The two prefixes are why one card
job returns the Phase 0 rows alone.

The rows are under `wgmma_probe` in [baselines.json](baselines.json), and
`dev/kernels/wgmma_probe_report.md` is the record of the run.

**What the result states.** The instruction is not the ceiling. With no data
movement it holds 96 percent of the card peak, which is above every cuBLAS row
this card measured. The gap between a hand kernel and cuBLAS is therefore the
data path alone: the copy, the shared layout, the pipeline depth, the epilogue,
and the occupancy. Mechanisms 2 to 7 of section 1 are the whole of that work.

**The reuse probe, and what it settled.** `//dev/cutlass` fetches NVIDIA CUTLASS
at `b2f249ac` through [../third_party/cutlass.bzl](../third_party/cutlass.bzl),
and its probe compiles the SM90 collective builder and the eight seam cases.
Three facts came out of it, and each one removes a decision.

| Fact | Consequence |
|---|---|
| The headers build here, at CUDA 12.0 and C++20 | The vendor path needs no toolkit change |
| A `cuda_library` that states `archs = ["sm_90a"]` builds beside the command-line `sm_75` | `.bazelrc` gains nothing, and the default build is untouched |
| The cooperative schedule refuses a tile narrower than 128 in M | No candidate states a 64 by 256 tile |

`dev/cutlass/README.md` is the record, and the registry of section 5 is what puts
one candidate behind `Gemm` and `GemmWgrad`.

### 3. The fp8 route: what the vendor supplies, and what it costs

**State.** The arm is written, and it is clean off a card. `cutlass_fp8.cu` puts
the seam's `GemmScaledFp8` on the warp-specialized mainloop. It carries all three
forms the seam issues: the forward's E4M3 pair, and the two backward pairs that
state E5M2 for the output gradient. `gemm_shape.h` holds the arm's own refusal
rules beside `JudgeCutlass`, and `gemm.cu` calls the arm behind
`NANOCHAT_GEMM_FP8=cutlass`. Nothing is promoted: an unset variable leaves every
call on cublasLt, so a shipped step does not change until a card measurement
promotes a shape. `gemm_benchmark --fp8` times the arm beside cublasLt on the
same operands. The card run is the one gate that is still open.

**The one question that decides the design.** `GemmScaledFp8` takes
`scale_a` and `scale_b` as device pointers. The epilogue must therefore multiply
the accumulator by their product. The tree's rule is that such a scalar never
reaches the host (Part 2 section 1). A host read of the two scales would add one
synchronizing copy to every eligible matrix multiply, so it is not an option.
Two vendor facts decide whether a device form exists.

1. `cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp` line 220
   defines `Sm90LinearCombination` with `Sm90ScalarBroadcast` for both alpha and
   beta, so alpha is a broadcast scalar and not a fused pointer.
2. `sm90_visitor_load_tma_warpspecialized.hpp` line 1010 defines that node, and
   its `Arguments` carries `scalar_ptrs` at line 1019 beside `scalars` and
   `dScalar`. The pointer form is present, so the epilogue loads alpha from
   device memory at run time.

**The design that follows.** One single-thread launch forms
`alpha * scale_a[0] * scale_b[0]` into a four-byte device slot, and the
epilogue's `scalar_ptrs[0]` names that slot. The slot is not part of the CUTLASS
workspace, because the epilogue reads it while the kernel runs. The mainloop
takes `float_e4m3_t` operands with an fp32 accumulator, which the same
`CollectiveBuilder` supplies. Beta stays a by-value scalar, because C is stored
in the output precision and needs no dequantization. No host read, and one extra
launch of one thread.

**The tile, and the spill that a host found.** The forward states one tile,
`kFp8Tile`, because an fp8 axis over the four bf16 rows would be sixty-four
instantiations. The first tile was the probe's `wide-n` row, 128 by 256 by 64 at
three stages, and it spilled. `cuobjdump -res-usage` read 168 registers with a
256 byte stack frame, and the spill gate of section 5.4 found the accumulator
in local memory inside the k loop of both instantiations.

The cause is the vendor's fp8 accumulation path. One-byte operands accumulate in
fp32 for many k blocks, so CUTLASS builds the fp8 mainloop with
`GmmaFP8Accumulation`, which keeps two fp32 accumulators and promotes one into
the other every `mma_promotion_interval` k blocks. At 256 wide N and two
warpgroups, one accumulator is 128 registers, so two do not fit. The probe's
`balanced` row halves N, which halves the accumulator, and the fp8 operand being
one byte leaves room for five stages where bf16 has three. The rebuilt target
then read 168 registers with no stack frame, and the gate read clean over both k
loops. No card was needed for either reading.

The gate needed a fix of its own. It looked only for `HGMMA`, which is the bf16
and fp16 multiply, so an fp8 body read as "no k loop to check" and passed
unseen. Hopper spells the eight-bit multiply `QGMMA`, and the gate now accepts
both. The four bf16 candidates read clean either way, so the change adds a check
without changing a verdict.

**The backward forms need a deeper k slice, and the build said so.** A probe that
instantiated the two backward orientations at the forward's tile failed with two
vendor asserts, and neither one is a refusal of the form. The dgrad form
reported `RS loops require more than 2 MMA k-iterations for correctness`, and
the wgrad form reported `Invalid warp thread shape` and a shared-memory atom that
does not divide the tile. CUTLASS routes both through a collective that stages
the awkward operand with a transposition, and that path is not reachable at a k
slice of 64. The probe then instantiated both forms at the k slice of the
probe's `deep-k` row, 128 by 128 by 128 at two stages, and both compiled. That
is `kFp8BackwardTile`.

The four kernels read 168 registers each. Three have no stack frame, the dgrad
kernel holds 8 bytes, and the gate reads clean over all four k loops. The 8
bytes is not the accumulator: nothing reads local memory between two multiplies.

**The cost that bounds the row.** One target, four instantiations, and a measured
build of 92 seconds. `dev/cutlass/README.md` measures one instantiation at 19 s
and 1.2 GiB. The peak of the compiler process therefore bounds the row, and not
the count: one device compile held 3.3 GiB. An fp8 axis over the existing four
rows would be sixty-four instantiations. The fp8 arm therefore needs its own
rows under the build's fp8 config, and not a third template axis on the four.
The registry's count is a build budget and not a free parameter.

**What the arm does not cover.** The three forms are the whole of it. A call that
states any other pair or orientation is refused, and cublasLt keeps it, because
the seam issues no such call. The forward is E4M3 by E4M3 and K-major in both
operands. The dgrad and wgrad state E5M2 for the output gradient, and neither is
K-major in both operands. A form is refused rather than instantiated, which is
what keeps the arm at four kernels.

The benchmark states the pair from the row's orientation, through the same rule
the arm uses. Before that it stated E4M3 for every row, so every backward row was
refused and both fp8 columns of that row timed cublasLt. The remaining gap is
narrower and it is the seam's: `GemmScaledFp8` returns void, so a report cannot
state whether the arm ran. A row the judge refuses by its shape, or a device
that is not Hopper, still reads as an arm that ran.

**The card run, and what it answered.** One run of the fp8 image on an H100
80GB HBM3 measured the arm against cublasLt on the same quantized operands, over
`--rows production`. The gate asks for 0.95, which is the arm's time within 1.05
of the library's.

| Row | cublasLt | The arm | Fraction |
|---|---:|---:|---:|
| `linear:fwd:cls` | 1.2531 ms | 1.6689 ms | 0.751 |
| `linear:fwd:cproj` | 0.1795 ms | 0.2190 ms | 0.820 |
| `linear:fwd:fc` | 0.2074 ms | 0.2479 ms | 0.837 |
| `linear:fwd:q+proj` | 0.0662 ms | 0.0731 ms | 0.906 |
| `linear:fwd:kv` | 0.0424 ms | 0.0411 ms | 1.031 |

**One row meets the gate.** `linear:fwd:kv` beats the library by 3 points, which
is inside the margin of section 5.4, and the other four are 9 to 25 percent
behind. The arm therefore does not beat cublasLt on this tier. No promotion
follows: the tile is one row, and section 5.4 states a margin that one run
cannot supply. The rows are the `gemm_fp8` entry of
[baselines.json](baselines.json).

**Two facts bound the run, and both are about the library.** Only five of the
production rows carry an fp8 measurement.

1. **The library serves the fp8 product at one operand form.** cublasLt answers
   status 15 for every form but the K-major pair, which is the forward's. The
   Muon rows and the dgrad and wgrad rows state other forms. This is not a
   property of the arm: `src/ops.cc` calls `GemmScaledFp8` for the dgrad and the
   wgrad whenever the eligibility rule holds, and on Hopper that call ends in the
   same abort. The fp8 tier therefore cannot run a backward call on this card
   through the library, which [precision.md](precision.md) Part 1 section 5.2
   states as the path.
2. **The arm's backward forms fault on the card.** The two instantiations
   compile, pass the host gate, and hold 168 registers with no accumulator in
   local memory. The first backward row ended the run with
   `cudaDeviceSynchronize: an illegal memory access`, from the transposing
   collective that the deeper k slice enables. The arm therefore states the
   K-major pair only, and the two instantiations stay compiled and unrouted until
   a card shows them correct.

The benchmark applies both limits before it calls anything, so a row outside the
pair prints `fp8 arms skipped` with the reason and the sweep continues. The first
two card runs proved why that guard is needed: an unguarded row took the whole
run down, once in `cublasLtMatmulAlgoGetHeuristic` and once in the synchronize.

**What is left of item 4a.** The arm is written, clean off a card, and measured,
and it loses to the library on four of five rows. Two questions remain, and each
one needs the card. A tile with a wider N is the first, because the classifier
row is the largest loss and it is N-wide. The transposing collective behind the
two backward forms is the second. Neither is a promotion candidate at this
revision.

The card route holds one image of its own. `tools/modal/app.py` states
`H100_FP8`, a third leg at fp8, and one card job on it. The image is not in
`LEG_ORDER`, so no run of the chain picks it up, and both chain legs keep the
precisions they had. A caller must not fold the arm into the bf16 image, because
the report's `host.precision` is a fact of the library that ran. The command is:

```bash
modal run tools/modal/app.py::card_job --name gemm_bench_fp8 \
  --argv '["--rows","production","--json"]'
```

The build helper gained `fp8` in `SUPPORTED_PRECISIONS` for the same reason: the
image passes the leg's precision through the one builder, so it states the
`--define` and no Bazel config of its own.

### 4. The hand warpgroup mainloop

**Status.** Steps 1 to 5 have run, and the rate work took six tries: the raster
and the deeper pipeline, the split over the contraction axis, the reduction pass
that split pays for, and a walk over the tiles. The body is 128 by 256 by 64,
three instantiations over the three operand forms, a producer warpgroup, a bulk
store, and a grouped raster. It states two schedules: a call that walks runs three
stages with the store beside the window, and a call that splits runs four with the
store over it (section 6.3). The device gate passed on an
H100 80GB HBM3 over all three forms and both stores. The card row reads 0.623 to
1.010 of cuBLAS over the 15 served rows: `linear:wgrad:kv` is at parity, and the
other fourteen sit inside or below the margin. Section 6.2 states the last
change, which held 41 and 25 percent of the two rows that split. Step 6 is held
at the boundary the operator set: the judge and the host stop are in, the library
path stays for the Muon product, and the removal waits for that product to have a
home of its own. This revision replaces the eight steps and the refusal design of
the first plan.

Four things changed. The work is the big tensor shapes. A second kernel is a
cost to avoid. The library is a baseline, so a shape the body cannot take stops
at the host. And the Muon product is the benchmark's own question, which the
model answers later.

The subject is the warpgroup body: a hand-written kernel on the warpgroup
instruction. The reason is the compile cost of the vendor route. One candidate
translation unit of `cutlass_bf16.cu` holds 523,446 preprocessed lines and
compiles in 4:16 on the development host, and the whole vendor arm takes 44
minutes there. The body is one translation unit of 38,279 lines and compiles in
19 seconds.

**The four decisions of this revision.**

1. **One schedule, and no registry of its own.** The body states one tile and
   one pipeline depth. It takes no cluster, so the launch form stays the tree's
   one launch. No shape selects another schedule of the body. The vendor
   candidates stay in the tree as the registry of section 5, which the benchmark
   measures and the decision table promotes.
2. **One body, three instantiations.** The forward stores bf16 from a
   transposed second operand, the input gradient stores bf16 from a plain one,
   and the weight gradient stores fp32 from a transposed first operand. Each
   instantiation serves five rows of the closed list, and the batch axis is not
   one of them. Those 15 `linear` rows are the class.
3. **The Muon product is the benchmark's family, and not a GEMM row.** The
   benchmark states its own Muon shapes and its own candidate kernels. It names
   the smallest square product whose rate is within the margin of the best rate
   of the set, and the model then follows that answer.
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
   [../spec/versions.md](../spec/versions.md), because its arm is parked and the
   library leaves. The k-split, which stream-K also supplies, is the backlog item
   of the rows that under-fill the card (section 6.3).
3. **The device floor is `sm_90a`,** so the T4 leaves the supported list.
4. **The closed shape list stops being a routing table.** It becomes the
   benchmark manifest, the seam reads no table, and the Muon rows move into a
   family that the benchmark states for itself.

The warpgroup body is the emulated leg of the package, because the emulation
engine maps the mechanisms it calls. It serves every row of the class.

**Why the rate is reachable.** Phase 0 measured the instruction at 98.3 percent
of the card peak with no data movement, over the 1280 by 1280 by 1280 shape.
cuBLAS holds 693 to 787 TFLOP/s on the rows above 4096, which is 70 to 80
percent of the declared peak (section 5.8). The instruction is therefore not
the ceiling. The copy, the shared layout, the pipeline depth, and the store hold
the gap, and each one is a mechanism of section 4.

**What the tree holds, after steps 1 to 4.**

| Item | State |
|---|---|
| `backends/cuda/gemm/wgmma_tile.h` | The schedule: 128 by 256 tile, two consumer warpgroups and one producer, k slice 64, three stages, the store buffer beside the window, and the register budget of the two roles |
| `backends/cuda/gemm/gemm_wgmma.cu` | The body: the tiled copy, the three-stage handoff, the `m64n256k16` product at three operand forms, the producer warpgroup, `setmaxnreg`, and the swizzled bulk store. One translation unit, 8.9 KB of object |
| `backends/cuda/kernels/hopper_ops.cuh` | The atom at `m64n256k16`, `m64n128k16`, and `m64n64k16`, the tiled copy and its bulk store, the `mbarrier`, `setmaxnreg`, and the two orientations of a descriptor. The emulator links this header, so it serves two workstreams |
| `//backends/cuda/gemm:gemm_wgmma` | Builds at bf16 and `sm_90a` in 19 seconds |
| `tools/cuda_sim/emu:gemm_wgmma_emu_test` | The off-device gate, in the default loop: nine cases over the three forms, both stores, a k tail, a ragged column panel, and the alpha and beta terms |
| Mechanisms 1 to 6 of section 4 | Present. The pipeline is three deep, and the seventh mechanism, the cluster, is out of this pass |
| Mechanism 7 of section 4 | Absent: the cluster, the multicast copy, and the tail. The launch form states no cluster dimension, the emulation states that the multicast forms of the bulk copy are outside its first cut, and one block holds a multiprocessor at 214,016 B |

**The schedule.** One tile, and every count below is derived from it. A
schedule that asks for a window the part cannot hold fails a static assert in
`wgmma_tile.h` and not a card run.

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

Three consequences follow, and each one is part of a step and not a preference.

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
  A second schedule is the cost this revision exists to avoid, and section 3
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

The three hold the 15 linear rows of the closed list. Those rows cost 4.36 ms of
the 9.80 ms that one call of the 28 rows costs on cuBLAS, which is 45 percent of
a sample. That is the whole of the class.

**The old refusals, and what each one becomes.** The first plan refused three
classes. One was never about the arithmetic, and the other two were the wrong
answer for a shape the model does not have to issue.

| The old refusal | Rows | Why the old body refused it | What replaces it |
|---|---:|---|---|
| `layout` | 10 | The body staged both operands k-contiguous, and one descriptor pair states one orientation. A call in another orientation reads the wrong bytes, which is a wrong answer and not a slow one | An axis of the same body. The k loop, the pipeline, and the epilogue stay shared, so the cost is one instantiation, and the three instantiations are the model's three passes |
| `batch` | 10 | The body mapped one problem, so the grid was two dimensions and the pointer arithmetic held no slice base | Nothing, because the class holds no batched row. The Muon product moves to the benchmark's own family, and a later architecture that keeps a batched GEMM asks for the axis then |
| `tiles`, the tiny group | 3 | A 128 by 256 tile cannot fill a card with ten tiles, and 60 outputs is launch cost | The fused Muon kernel of Part 1, and the benchmark states which shape wins |
| `tiles`, the weight gradients | 4 | The card holds 132 blocks, and 25 to 200 tiles is under two waves | It is served. The wave loss is a number in the report, and the k-split is its backlog item |

**The Muon product has its own home, and it is not a row of this class.** A Muon
polar product is a batched call of forty small matrices. The body maps one
problem, so it cannot serve a batch, and the product therefore reaches
`MuonBatchedGemm` in the Muon family's own file. That is one library call with
the arithmetic the seam served before, so the step's rate and numerics are the
ones they had, and the GEMM seam carries the model's single-problem calls only.
The rest of this part states the class the benchmark measures: the 15 Linear rows.

**The Muon product belongs to the benchmark.** A Muon call is not a row of the
GEMM class, and the GEMM body states nothing for it. The benchmark describes the
shapes, times the candidate kernels, and names the smallest shape that keeps the
rate.

| Item | The benchmark's answer |
|---|---|
| The rows | A square product `XᵀX` at a side of 512, 640, 1024, 1280, 2560, and 5120, at the batch the model uses, so the ladder spans a quarter of a tile to a full card |
| The kernels | The one GEMM body, which is required, and the fused Muon kernel of Part 1, which is an optional arm |
| The report | The rate of each row and its kernel, in the order of the side, so the smallest winner is the first row that meets the margin |
| The choice | The smallest side whose rate is within 0.04 of the best rate of the set, held over two runs by the margin of section 5.4 item 5 |

The margin is the point of the sweep. A small square holds few tiles, so a
launch and a partial wave cost it more than a large one. The answer is the
smallest side that pays those costs within 4 percent, and it is the shape a
later architecture change cites.

The 13 Muon rows of the closed list hold 5.44 ms of that 9.80 ms, which is 55
percent of a step. No instantiation of this body touches that share. The
launch-bound 5 by 12 group shows why the split matters. Three rows of the sample
are 1.96 ms of it, and all three are launch cost.

**The fp8 tier is withdrawn.** `GemmScaledFp8` tries the CUTLASS fp8 arm and then
cublasLt, and the callers are three sites in `src/ops.cc` and one in
`src/hw_gate.cc`. When the library leaves, the call has no arm, because the fp8
arm is parked and its one winning row is a small shape. The tier is therefore
refused on the host and withdrawn in [../spec/versions.md](../spec/versions.md).
Unparking one fp8 forward instantiation stays possible, and it is two more
kernels and a 92-second target, which is the cost this plan exists to avoid.

**The device floor is `sm_90a`.** The body compiles for that architecture and the
host check refuses every other device. The T4 leaves the supported list, which
withdraws the fp32 tile and its two card gates. No tree claims a device it
cannot serve. A withdrawal is a version change, so it belongs to
[../spec/versions.md](../spec/versions.md) and to the device declaration in
`backends/cuda/caps.json`. An architecture above `sm_90a` needs its own target
and its own matrix instruction, so each one is a separate bring-up and this plan
covers none of them.

**The one stop, and what an immediate stop means.** No row of the class stops
today. The stop is the guard for the shape the model adds next, and it is the
whole of the fallback design.

1. The check is the host's: the extents, the batch, the strides, the pointers,
   the store type, and the device. It reads no card state and it takes no lock.
2. It prints one line. The line states the shape, the condition that failed, and
   the call site.
3. It stops the process. Nothing else computes the product, so a fallback would
   only move the cost. The seam returns void, so there is no status to return.
4. A benchmark row that meets the stop prints it and continues. The report states
   the row as refused, so a sweep costs no kernel time.

**What the card read, and what the second try bought.** The device gate found the
one defect the emulation could not: the operand orientation is the instruction's
own pair of immediates, and the two forms with an mn-major operand read the wrong
bytes without it (risk 1). The first sweep then read 0.265 to 0.812 of cuBLAS
over the 15 served rows, and two facts bounded that number.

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

The same 15 rows then read 0.279 to 0.986 of cuBLAS. The sum over the rows moved
from 0.605 to 0.792, and the rows with many tiles read 0.70 to 0.99 at 0.49 to
0.80 of the card peak. Three rows were inside the 0.04 margin of section 5.4
item 5 on that run: `linear:dgrad:cls` at 0.986, `linear:dgrad:fc` at 0.976, and
`linear:fwd:cproj` at 0.973. The run that added the split read two of them, at
0.977 and 0.981, because the classifier row moved inside the drift this sample
carries. The row below 0.28 is `linear:wgrad:kv`, which holds
25 tiles on a card of 132 blocks, and it is the under-filled shape below.

**The split over the contraction axis, and what it bought.** A block owns one
output tile and the whole contraction axis, so the grid is the tile count. That
is right for a shape whose tiles fill the card and wrong for one whose tiles do
not: `linear:wgrad:kv` is 25 tiles on a card of 132 blocks, so its ceiling is
25/132 of the peak whatever the block does. Its per-block rate is 0.72 of the
peak, against 0.80 on a row that fills the card, so occupancy and not the block
was the whole of its 0.136.

The split answers it. `SplitFor` states the count, and **the count divides**. A
call whose tiles fill the card takes one block a tile. A call that leaves the
card idle takes the largest count whose grid still fits one wave.

A count that rounds up leaves blocks with no multiprocessor. Those blocks run
after the first wave has drained, so the call pays two waves of a short
contraction range in place of one wave of a long one. `linear:wgrad:kv` holds 25
tiles on 132 blocks. Six splits give 150 blocks and a tail of eighteen; five give
125 blocks in one wave. `linear:wgrad:q+proj` holds 50 tiles: three splits give
150 blocks and a tail of eighteen, and two give 100 blocks in one wave. The
partial planes a split writes also fall with the count.

Each block then takes a range of the contraction axis and writes a partial plane
in fp32, and one reduction pass sums the planes and applies `alpha` and `beta`.
The pass takes `kReduceBlocks` blocks a tile and one sixteen-byte request a lane,
because a pass with one block a tile has the problem the split answers and a
scalar lane stands in line for every request. Section 6.2 states the rates.

Three details are the design and not the wiring. A partial is **fp32 whatever
the output's width**, because the pass sums in fp32; the store width follows the
target and is a template parameter, and a bf16 partial that summed in bf16 would
round six times. The pass sums in the splits' own order, so a split call is as
repeatable as one block. And the epilogue of a split block writes its own plane,
so a store's column coordinate is the tile's and not the output's; a store that
keeps the output's columns writes outside the plane for every tile past the
first column, which is what the emulated gate caught.

| Row | Tiles | Split | Blocks | Before | After | Fraction |
|---|---:|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 25 | 5 | 125 | 0.1339 ms | 0.0837 ms | 0.420 to 0.682 |
| `linear:wgrad:q+proj` | 50 | 2 | 100 | 0.1745 ms | 0.1228 ms | 0.547 to 0.787 |

The two rows gained 1.60 and 1.42 times. `linear:wgrad:q+proj` now clears the
0.70 gate, and `linear:wgrad:kv` is 0.018 short of it. The sum over the 15 rows
moved from 0.776 to 0.786. Section 6.2 continues from here, and its fifth
reading of the same rows takes `linear:wgrad:kv` to parity.

Both rows read below parity on this reading, and the reason is **not** the
operand traffic this section first stated. No row of the class is bound by memory
bandwidth. The table below states the staged bytes each row moves and the rate it
moves them, from the run that recorded the entry:

| Row | Staged GB | GB/s | Times 3.35 TB/s |
|---|---:|---:|---:|
| `linear:dgrad:cls` | 16.11 | 9260 | 2.76 |
| `linear:dgrad:fc` | 2.52 | 8639 | 2.58 |
| `linear:fwd:cproj` | 2.52 | 8610 | 2.57 |
| `linear:fwd:cls` | 16.11 | 5749 | 1.72 |
| `linear:wgrad:q+proj` | 0.63 | 5123 | 1.53 |
| `linear:wgrad:kv` | 0.31 | 3758 | 1.12 |

Every row moves its staged bytes faster than the memory system supplies them,
because the 50 MB second-level cache serves most of the traffic. The byte count
therefore does not order these rows.

The limiter is inside the block, and a trace of the two rows names it. Section
12.2 states that measurement: the tensor loop runs at or above the rate a row
that fills the card reaches, and the reduction pass held 41 and 25 percent of
these two calls at an eighth of the memory rate before the fix.

**The gates.**

1. **Correctness.** Every served row matches the reference over all three forms
   and both stores, off device and on the card. The device gate states one tile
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
| 2. The producer and the store | One producer warpgroup that issues the copy, two consumer warpgroups behind named barriers, `setmaxnreg` at the split, and a bulk store of the accumulator | `tools/gemm_spill_gate.py <the built object>` | **Done.** Three k loops, no `LDL`, no `STL`, and no stack frame. The first draft spilled 512 bytes, because a register array indexed by a loop variable leaves the register file; a compile-time slot index cleared it |
| 3. The two other forms | The `nn` map pair for the input gradient, and the `tn` pair with the fp32 store for the weight gradient, as one template axis | `tools/nanochat build --config=hopper //backends/cuda/gemm:gemm_wgmma` | **Done.** Three instantiations in one translation unit, 168 registers each, and no stack frame |
| 4. The off-device gate | State the tree's one launch form, take the encoder from the emulation's own header, and drop the error query | `tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test` | **Done, and `manual` is off.** Nine cases pass: three forms, both stores, a k tail, a ragged column panel, two row tiles, and the alpha and beta terms. The encoder's box rule was relaxed to the driver's: a box may exceed the tensor's extent, which is what a partial last tile needs |
| 5. The card gate | Gain a `wgmma` arm in `gemm_benchmark`, then time it against cuBLAS as a baseline over the 15 served rows | `modal run tools/modal/app.py::card_job --name gemm_check`, then `--name gemm_bench --argv '["--rows","production","--arms","cublas,wgmma","--rounds","9","--json"]'` | **Done, and nothing is promoted.** The device gate passed every case of the three forms and both stores. The row reads 0.265 to 0.812 of cuBLAS, at 0.127 to 0.590 of the card peak, and the `gemm_wgmma` entry of [baselines.json](baselines.json) holds all 15 rows. |
| 6. The seam | One body or a host stop: the judge, the three instantiations, no table, no library edge, the fp8 tier withdrawn, and the device floor. The library removal is the last part | `tools/nanochat test //backends/cuda/gemm:gemm_gpu_test`, then `bazel query 'somepath(//src:model, @cuda//:cublasLt)'` | **Landed but for two rows.** A shipped call of the body's class runs on the body, and one the body cannot take stops at the host with its shape and its condition; the Muon product has its own batched entry; the fp8 tier is withdrawn; the shape list is the benchmark manifest and no shipped call reads it. The card gate passes over all three forms and both stores. What stays is the library path for the shapes outside the class and the T4's withdrawal, and the two rows below state them. |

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
   arm, `M` and the two card jobs state theirs, and
   [../spec/versions.md](../spec/versions.md) records the withdrawal. The
   storage format and the quantizer stay: only the tier's route is gone.
5. **The T4 still owes its withdrawal.** That change is a version of its own:
   `backends/cuda/caps.json` and [../spec/versions.md](../spec/versions.md)
   state it, and the T4 leg of `tools/modal/app.py` and the roofline rows of
   [performance-model.md](performance-model.md) move with it in one change.
6. **The library edge stays while the class has an outside.** `bazel query
   'somepath(//src:model, @cuda//:cublasLt)'` still answers, through the calls
   outside the class and the candidate arm. Removing it means serving the decode
   and evaluation shapes too, which is a body of its own and not a condition.

**What step 6 changes around the body.** The shape list is one function, and the
function is the only answer the seam gives. A new shape is added by one
condition and a rebuild.

| File | Change | Owner |
|---|---|---|
| `backends/cuda/gemm/gemm_shape.h` | The judge states the eight conditions, with `kForm`, `kBatch`, `kTile`, `kStride`, `kPointer`, and `kDevice` as its refusal names | Kernel agent |
| `backends/cuda/gemm/gemm_wgmma.cu` | The three instantiations and the host stop | Kernel agent |
| `backends/cuda/gemm/dispatch.{h,cc}`, `cutlass_rules.h` | The routing table, `GemmRoute`, and `kCutlassMinOutputElements` go | Kernel agent |
| `backends/cuda/gemm/README.md` | The arm, its eight conditions, and its refusal names | Kernel agent |
| `backends/cuda/gemm/BUILD.bazel` | The vendor targets leave the library and stay with the benchmark | Kernel agent |
| `tools/gemm_rules.py`, and its test | Retired with the table | Kernel agent |
| `src/ops.cc` | The Muon product leaves the GEMM seam, and the three fp8 calls take the refusal. Every linear call is unchanged | Workflow |
| `src/hw_gate.cc` | The fp8 probe takes the refusal | Harness |
| `backends/cuda/caps.json`, [../spec/versions.md](../spec/versions.md) | The T4 leaves the device list, and the fp32 and fp8 tiers retire with their devices and arms | Runtime, architect |
| `tools/modal/app.py` | The two fp32 card jobs retire with the device | Python surface |

The Muon and fp8 rows are prerequisites and not conveniences. A profile that
still issues either call through this seam stops on the host until its own kernel
lands or the tier is withdrawn. That stop is the point: it costs no GPU time, and
it names one shape.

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
   a slow one. `dev/kernels/wgmma_bench.cu` found three defects on a card and
   every one was addressing, so the emulated test must check the addressing
   before a card run is worth the queue time. **The card found a fourth.** The
   descriptor states two offsets and no orientation, and the orientation is the
   instruction's own last two immediates: the pair the tree's first draft left
   at `0, 0`. The k-major rows were right because zero is k-major, and the two
   forms with an mn-major operand read the wrong bytes and returned a wrong
   answer. The body now passes the orientation of each form, and the emulation
   takes it from the same place, so the two cannot disagree again.
2. **The judge is now the only answer, so a wrong condition stops a run.** A
   condition that is too strict stops a valid call, and one that is too loose
   gives a wrong answer. The judge is host-only, so the off-device leg of step 4
   covers every form and both stores before a card is spent.
3. **The register budget decides the width.** A block of 384 threads holds
   65,536 registers over the multiprocessor, which is 170 for each thread. The
   accumulator takes 128 of the consumer's 232, and `setmaxnreg` moves the rest
   from the producer. A consumer that needs more than 232 loses the second
   warpgroup, and the answer is the narrow tile this plan deleted. The spill gate
   answers it with no card.
4. **Three stages is fewer than the vendor arm's, and the wide N is where the
   vendor lost.** The candidate held 0.804 of cuBLAS on the classifier row at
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
7. **The compile cost returns with the arm, and only with the arm.** A build that
   selects no candidate compiles the body alone, so the cost gate holds for a
   clean tree and not for a vendor build.

**The retirement rule.** This section is a plan and the repository does not keep
plans. Each step's durable part moves into the section that owns it: the rate and
the mechanism into section 4, the measurement into [baselines.json](baselines.json),
the arm and its refusals into
[backends/cuda/gemm/README.md](../backends/cuda/gemm/README.md). This section is
deleted when step 6 lands.

### 5. The candidate registry

**Status.** All six steps of section 5.7 are done, and step 5 ran twice on an
H100 80GB HBM3. The first run measured spilling kernels and promoted nothing.
Section 5.9 found the cause in the build, cleared it, and the second run
promoted nine of the 28 production rows to a candidate, and cuBLAS keeps the
other 19. Nothing here changes a frozen header, a
capability bit, or a `caps.json` field.

#### 5.1 The measurement that asks for it

One run of `gemm_bench --json` on the H100 leg timed three arms on one set of
operands: cuBLAS, the Hopper mainloop of `cutlass_bf16.cu`, and the hand
`mma.sync` tile that the package held at that revision.
The fraction is the cuBLAS time divided by the arm time, so the gate of step 2e
asks for 0.95 or more.

| Row | cuBLAS | CUTLASS | Hand tile | CUTLASS fraction | Hand fraction |
|---|---:|---:|---:|---:|---:|
| Muon `1280x1280:A` | 0.2230 ms | 1.8669 ms | 0.7414 ms | 0.119 | 0.301 |
| Linear forward `fc` | 0.2598 ms | 2.3470 ms | 0.9654 ms | 0.111 | 0.269 |
| Linear wgrad `kv` | 0.0524 ms | 1.0294 ms | 0.3779 ms | 0.051 | 0.139 |
| Classifier forward | 1.5888 ms | 14.7225 ms | 5.7837 ms | 0.108 | 0.275 |

The CUTLASS arm reads 0.051 to 0.154 on every row, at 2.6 to 9.4 percent of the
card peak. The hand tile read 0.14 to 0.43, at 7 to 29 percent. The adapter was
therefore 2.0 to 3.4 times slower than that tile, and the spilling build was the
cause (section 5.9). The full
row set is the `gemm_cutlass` entry of [baselines.json](baselines.json).

These 28 rows are the production sample. They say what the adapter does in the
one model, and not how it scales. Section 5.5 adds the row families that
measure the kernel itself.

This table is the measurement that asked for section 5. The sweep of section
5.4 replaced it. One tile became four candidates, the hand column became the
row's own schedule, the operands arrived cold, and each candidate was checked
against cuBLAS. Section 5.8 states the re-measured numbers, and the
`gemm_cutlass` entry of [baselines.json](baselines.json) carries their rows.

#### 5.2 What the generated machine code shows

Every one of the eight kernels spills the accumulator to local memory inside the
k loop. Sixty-four stores and sixty-four loads sit between the multiply
instructions, and the stack is 576 bytes. The multiply writes registers 64 to
191, and the ceiling is 168: 384 threads at one block per multiprocessor is
65536 divided by 384. The accumulator does not fit, so its tail leaves the
register file on every step.

Three experiments narrowed the cause. Each one is a local rebuild, and none of
them stays in the tree.

- The device flag `-O3` in place of `-O2` changed nothing: same 168 registers,
  same 576-byte stack, same sixty-four spills.
- A 128 by 128 by 64 tile halved the spill and kept the symptom.
- The pingpong schedule with no cluster reached 255 registers and a 2520-byte
  stack.

The local machine code comes from CUDA 12.0 on the development host, and the
container ran CUDA 12.4.1. The measured fractions are the authority, and this
inspection only explains their shape.

A 9x gap on a mature library is not the warpgroup ceiling of section 3. It is a
defect of this instantiation. The tree must find that defect before it records
the negative result of section 5.8. A removal that stops on a defect states the
wrong reason for a right decision.

#### 5.3 What CUTLASS supplies, and what the fetch does not

`third_party/cutlass.bzl` extracts `include/` and `LICENSE.txt` only. The
external repository holds no `tools/`, `test/`, or `examples/`, so
`cutlass_profiler` and its generated kernel list are not reachable. Widening the
fetch is not viable: the archive is 169 MB, the generated list is thousands of
translation units, and the development host holds 7.8 GiB.

The headers the fetch does hold are the pieces a registry needs.

| Header | Use |
|---|---|
| `cutlass/gemm/collective/collective_builder.hpp` | One candidate for each instantiation; the tile, the cluster, and the stage count |
| `cutlass/epilogue/collective/collective_builder.hpp` | The epilogue schedule and the fused alpha and beta |
| `cutlass/gemm/device/gemm_universal_adapter.h` | `can_implement`, `get_workspace_size`, and `run` |
| `cutlass/kernel_hardware_info.h` | The device identifier and the multiprocessor count |
| `cutlass/device_kernel.h` | The odr-use a kernel body needs, and the handle for an occupancy query |
| `cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp` | Stream-K, whose split count is a run-time value. The header is present, and the SM90 mainloop of the vendor refuses any scheduler but `PersistentScheduler` at compile time |
| `cutlass/cluster_launch.hpp`, `cutlass/cuda_host_adapter.hpp` | Cluster launch and graph capture, for a later phase |

The method of CUTLASS is therefore the thing to copy, and not the tool. The
method has five parts: a kernel list, a check for each candidate, one timing
protocol, a machine-readable report, and a stored choice.

#### 5.4 The five pieces

1. **A candidate registry.** `backends/cuda/gemm/cutlass_candidates.h` holds the
   table, and one source file, `cutlass_candidate.cu`, holds every kernel body.
   A candidate is a tile, a cluster, a stage count, a kernel schedule, and an
   epilogue schedule. The table is `constexpr`, so a candidate's translation
   unit takes its own row as template arguments. Build cost bounds the count, so
   start with four candidates. One candidate is eight instantiations: four
   orientations and two store types. `dev/cutlass/README.md` measures one
   instantiation at 19 s and 1.2 GiB. The build therefore compiles that one
   source file once for each index. That keeps the memory peak inside the host
   budget.
2. **A spill gate.** A host check runs `cuobjdump -sass` over each candidate
   object and rejects a candidate with `STL` or `LDL` between its `HGMMA`
   instructions. This gate would have caught the defect above in three minutes
   with no card. The tool is `tools/gemm_spill_gate.py`, and a card is no part
   of its run.
3. **A check for each candidate.** The benchmark compares each candidate with
   cuBLAS over the operands it times, using the comparison of
   `gemm_gpu_test.cc`. A candidate that is fast and wrong must not win.
4. **One timing protocol.** The benchmark flushes the second-level cache between
   iterations, reports the median and the minimum of the rounds, and reports the
   occupancy the driver answers for the candidate. The flush stops a warm cache
   from choosing the winner: the classifier operands are 63 MB and the
   second-level cache is 50 MB. The protocol is
   `backends/cuda/kernels/testing/bench_protocol.h`, which
   `dev/kernels/wgmma_bench.cu` times through as well, so a row of one benchmark
   and a row of the other state the same statistic. One measurement states two
   rows, the minimum under the row's own name and the median in a `:median`
   companion.
5. **A decision table.** `backends/cuda/gemm/cutlass_rules.h` maps a shape to a
   candidate, with an explicit order of candidate, then the warpgroup body, then
   cuBLAS. `JudgeCutlass` reads that table, and `NANOCHAT_GEMM_CANDIDATE` is the
   benchmark-only override, as `NANOCHAT_GEMM_LIB` is. A tool under `tools/`
   writes the header from the benchmark report, so the table is data.
   The tool is `tools/gemm_rules.py`: `--write` writes the block and `--check`
   fails a hand edit.

   **A promotion needs a margin, and not a tie.** Two runs of one sweep disagree
   by up to 4 percent on a row whose arms are close. The tool therefore promotes
   an arm only when it beats cuBLAS by 0.04 of the cuBLAS time. The flag is
   `--min-margin`, and its default is that measured value. Section 5.8 states
   the spread it comes from.

   **The run that writes the table states nine windows.** One window of three
   calls leaves about half a point of noise on a row near the margin, and two
   runs then disagree by about 1.3 points, which is a third of the margin. A
   row whose true win is 4.4 percent therefore crosses the 4 percent line in
   roughly one run in six. The deciding run passes `--rounds 9`, which cuts the
   standard error of the comparison by about 1.7, and the report states the
   count it used in its `rounds` field. The table records the run that wrote it,
   so a rerun never rewrites it: a rerun of the same rows would flip a shipped
   decision on that noise.

The choice is offline. A training step pays one table lookup. A run-time timing
pass would put card work on the start of every step, and the shape rule would
stop being a host-only check.

#### 5.5 The measurement rows

The 28 rows of the closed list are the production sample: they are the shapes the
one model issues. They cannot say how a kernel scales, because they cluster in
one region and they all come from one profile. A candidate that wins on them can
still fall off a cliff at 4096 or at 16. So the benchmark needs a second row
family, and this design adds five families beside it.

**The production rows choose, and the measurement rows characterise.** Only the
closed list feeds the decision table of section 5.4. The extra families decide
whether a candidate is fit to enter the sweep, and they are the record that a
later tuning session reads.

**The rows.**

| Row | Shape | Work | What it measures |
|---|---|---:|---|
| `scale:16` | 16x16x16 | 8 KFLOP | The launch floor |
| `scale:64` | 64x64x64 | 524 KFLOP | A quarter of one tile |
| `scale:256` | 256x256x256 | 33 MFLOP | Below the 128 by 256 tile |
| `scale:1024` | 1024x1024x1024 | 2.1 GFLOP | One partial wave |
| `scale:2048` | 2048x2048x2048 | 17 GFLOP | One full wave |
| `scale:4096` | 4096x4096x4096 | 137 GFLOP | Four waves |
| `scale:8192` | 8192x8192x8192 | 1.1 TFLOP | An operand above the second-level cache |
| `scale:16384` | 16384x16384x16384 | 8.8 TFLOP | A large matrix, 512 MiB an operand |
| `scale:32768` | 32768x32768x32768 | 70 TFLOP | The device memory ceiling |
| `aspect:thin-m` | 128x4096x4096 | 4.3 GFLOP | Too few tiles in M |
| `aspect:thin-n` | 4096x128x4096 | 4.3 GFLOP | Too few tiles in N |
| `aspect:deep-k` | 1024x1024x32768 | 69 GFLOP | A long k loop and few tiles |
| `aspect:thin-k` | 4096x4096x64 | 2.1 GFLOP | One k slice |
| `aspect:tall` | 16384x256x2048 | 17 GFLOP | A decoder-like shape |
| `batch:1` | 512x512x512, batch 1 | 0.27 GFLOP | One slice |
| `batch:8` | 512x512x512, batch 8 | 2.1 GFLOP | A few slices |
| `batch:40` | 512x512x512, batch 40 | 11 GFLOP | The Muon batch |
| `batch:128` | 512x512x512, batch 128 | 34 GFLOP | Many slices |
| `batch:muon-tall` | 4096x4096x1024, batch 4, A transposed | 137 GFLOP | The `A = XᵀX` form |
| `batch:muon-wide` | 1024x4096x4096, batch 4 | 137 GFLOP | The `XXᵀ` and `B X` forms |
| `ragged:m` | 1000x1000x1024 | 2.0 GFLOP | A partial M tile |
| `ragged:k` | 1024x1024x1000 | 2.1 GFLOP | A partial k slice |
| `ragged:lda` | 1024x1024x1024, `lda = k + 1` | 2.1 GFLOP | A leading dimension off the tile |
| `form:nn` | 2048x2048x2048, plain A and B | 17 GFLOP | The first operand form |
| `form:tn` | 2048x2048x2048, transposed A | 17 GFLOP | The second operand form |
| `form:nt` | 2048x2048x2048, transposed B | 17 GFLOP | The third operand form |
| `form:tt` | 2048x2048x2048, both transposed | 17 GFLOP | The fourth operand form |
| `form:fp32-c` | 2048x2048x2048, fp32 C | 17 GFLOP | The weight-gradient store |
| `align:offset` | 1024x1024x1024, one element off the boundary | 2.1 GFLOP | The general path |

**The harness computes the work.** A row holds extents, a batch, two transpose
flags, and a store type. The report derives the flop count, the operand bytes,
and the tile count from those fields. A mistyped row therefore fails the host
test, and not a card run.

**One buffer set serves every row.** The largest row needs 8 GiB: two 2 GiB
operands and a 4 GiB fp32 C. The harness sizes the workspace once from the
largest row and reuses it, so no row pays for an allocation.

**The fill is on the device.** Today `Fill` in `gemm_benchmark.cc` builds the
operands on the host and copies them. That works at 60 MB and it cannot work at
2 GiB, because the sandbox caps host memory at 5 to 6 GiB in the benchmark
profile. The design therefore fills on the device with one small launch, and the
host holds no operand.

**The check on a big row is a reduction.** A full comparison of a 4 GiB C buffer
needs a second buffer and a host copy, and neither fits the budget. For a big row
the check computes the Frobenius norm of the difference and a sampled row set on
the device, and it compares those two values with cuBLAS. The small rows keep the
full element comparison of `gemm_gpu_test.cc`.

**The iteration count follows the work.** A round must run at least 50 ms. The
harness therefore sets the iteration count from the row's ideal time at the
declared peak, with a floor of 3 and a ceiling of 1000. The row reports its count, so a reader
can see that `scale:32768` ran three times and `scale:16` ran a thousand.

**A card with less memory skips a row, and says so.** The harness takes a device
budget from the card, and it reports a row that exceeds the budget as skipped,
with the byte count and the reason. A small card therefore runs a prefix of the
set, and the report names the rows it dropped.

**The extra rows do not enter the table.** They answer a question about a kernel
and not about a model, so they never select a candidate for a production shape.
They do gate one thing. A candidate whose curve stays below the cuBLAS curve at
every work size leaves the registry before the card sweep of section 5.7.

**The scaling row is a curve, so its gate is monotonicity.** For two square
probes with a larger side, the rate must not fall by more than a factor of two.
The gate excepts the tiny rows, because a launch dominates their time. Section 7
already states that exception for the 5 by 12 group.

#### 5.6 How each arm gains

**The CUTLASS arm gains in five ways.**

1. The gate targets the defect. The spill is the 9x, and a candidate without it
   is a different kernel. Phase 0 measured the same instruction at 96 percent of
   the card peak with no data movement.
2. The arm stops betting on one instantiation. Today one tile serves the 5 by 12
   group, the classifier at 32768 wide, and the weight gradient with an fp32
   store. No single kernel is right for all four.
3. The crossover stops being an argument. `kCutlassMinOutputElements` is 4096
   elements by argument, and the tiny group pays about 0.003 ms per step
   because of it.
4. The flush removes the warm-cache illusion, so the winner is the winner under
   the data path a training step pays.
5. The occupancy column shows the residency cliff that a reader must otherwise
   infer.

**What the protocol buys each arm.**

1. The measurement becomes trustworthy: the sweep gains the flush, the median,
   and the numerical check.
2. The choice becomes per shape. The decision table promotes a candidate row by
   row, and a run states one candidate and not the whole registry.
3. The vectorized row kernels and the classifier hand-off of Part 4 each need a
   before and after row, and this protocol supplies one for both arms.

#### 5.7 The work order, and the limits

| Step | Work | State | The command that decides it |
|---|---|---|---|
| 1 | The measurement families of section 5.5: the rows, the device fill, and the budget skip | **Done** | `tools/nanochat test //backends/cuda/gemm:bench_shapes_test` |
| 2 | A registry of four candidates, one source compiled once for each index | **Done, and the gate fails**: every candidate spills | `tools/gemm_spill_gate.py` after a build of `//backends/cuda/gemm:gemm_benchmark` |
| 3 | The check for each candidate in the benchmark | **Done, not yet run on a card** | `gemm_benchmark --self-test` |
| 4 | The flush, the medians, and the occupancy column | **Done** | A `gemm_bench` run of the production rows |
| 5 | One card run of the sweep, on both row families | **Done twice**: the first on spilling kernels, the second after section 5.9, which promotes nine rows | `modal run tools/modal/app.py::card_job --name gemm_bench --argv '["--rows","all","--json"]'`, then the deciding run, which states nine windows: the same with `--rows production --rounds 9` |
| 6 | The table, the seam lookup, and the promotion that follows it | **Done**: 28 rows, nine promoted, and the seam serves them | `tools/gemm_rules.py --report FILE --check`, then the dependency query of gate G4 |
| 7 | The shipped seam on a card, row by row | **Done, and it passed**: 28 rows, no rejection | `modal run tools/modal/app.py::card_job --name gemm_bench --argv '["--rows","production","--seam","--json"]'` |

**What landed, and where it is recorded.** `backends/cuda/gemm/README.md`
section 17 is the package's own record. It holds the four candidates, the spill
gate, the six steps of the sweep, and what is still missing. Four gates run
without a card. `candidate_registry_test` checks the table of candidates.
`bench_shapes_test` checks the rows and their arithmetic. `dispatch_test` checks
the lookup, and that every written row keys a shape of the closed list.
`gemm_rules_test` and `gemm_spill_gate_test` check the two tools.

**What the card run decides.** Step 5 is the one measurement this design exists
to take. It answers the question of section 5.2. Does a candidate without the
spill exist at all, and does it reach the 1.05 fraction of step 2e? The spill
gate answers the same question earlier and without a card. A sweep of four
candidates that all spill states a result about the tiles, and not about the
instruction.

**The spill gate's first run.** The gate ran on the four built objects at
`sm_90a` with the development host's CUDA 12.0. Every candidate fails it: each
one of the eight instantiations of each candidate touches local memory inside
its k loop.

| Candidate | Tile | Stages | Kernels that spill | The worst instantiation |
|---|---|---:|---|---|
| `wide-n` | 128x256x64 | 3 | 8 of 8 | 8 HGMMA, 64 LDL, 64 STL |
| `balanced` | 128x128x64 | 5 | 8 of 8 | 8 HGMMA, 32 LDL, 32 STL |
| `deep-k` | 128x128x128 | 2 | 8 of 8 | 16 HGMMA, 32 LDL, 32 STL |
| `tall-m` | 256x128x64 | 3 | 8 of 8 | 16 HGMMA, 64 LDL, 68 STL |

The `wide-n` row states the two numbers of section 5.2 exactly: sixty-four
loads and sixty-four stores. The gate therefore reproduces that finding, and it
is not a new instrument. The `balanced` row halves the count and keeps the
symptom, which agrees with the second local experiment of that section.

**What that decides.** The candidate list of section 5.4 was the bet of section
11.6 item 2: four tiles, and one of them without the spill. The gate says the
spill is not a property of the tile. Section 5.4 also states that a spilling
candidate leaves the registry before a sweep. The registry therefore holds no
candidate that the gate accepts, and the sweep of step 5 ran anyway. The next
section states what it read.

The design adds no fused kernel, no new instruction, and no megakernel. It does
not fix the spill by itself: a candidate must exist without it, and the spill
gate decides whether the candidate is real.

| File | Change | Owner |
|---|---|---|
| `backends/cuda/gemm/cutlass_candidates.{h,cc}` | The registry | Kernel agent |
| `backends/cuda/gemm/cutlass_candidate.cu` | One kernel body, compiled once for each candidate | Kernel agent |
| `backends/cuda/gemm/bench_shapes.{h,cc}` | The measurement rows, the device fill, and the budget skip | Kernel agent |
| `backends/cuda/gemm/gemm_benchmark.cc` | The check, the flush, and the occupancy column | Kernel agent |
| `backends/cuda/gemm/dispatch.{h,cc}` and `cutlass_rules.h` | The table and the lookup | Kernel agent |
| `include/nanochat/bench.h` | The new report fields | Harness |
| `tools/gemm_rules.py`, `tools/gemm_spill_gate.py` | The table writer and the spill gate | Oracle |
| This document, and the `gemm_cutlass` and `gemm_scaling` entries of [baselines.json](baselines.json) | The record | Architect |

One row of that table is closed. The per-row iteration count and the occupancy
a candidate answers print in the benchmark's table. They now also travel in the
machine-readable report, as two optional row keys beside `ms` and `gflops`
(`include/nanochat/bench.h`). A row that states neither omits both, so an older
row of the same schema reads as it did.

`//src:bench_test` guards the three cases. An unstated field writes no key, a
stated one writes an integer, and the median row of a measurement carries the
same two facts as the minimum. `gemm_benchmark` states the iteration count on
every arm and the occupancy on the candidates. It states neither on the seam
row, which is the warpgroup body or cuBLAS on most shapes.

#### 5.8 What the card run read

**Two runs, one revision, one card.** Both ran on an H100 80GB HBM3 at bf16
after the build flag of section 5.9. Every arm they timed was therefore a
kernel that keeps its accumulator in registers. The first run stated
`--rows all --json`. The second stated `--rows production --json`, which is the
family the decision table may read. The protocol is section 5.4: a 100 MiB flush of the second-level
cache before every timed call at 0.035 ms, three rounds, and the minimum of the
rounds. The check accepted every measured arm of both runs, and no row was
skipped for the device budget.

**The production rows, and the gate.** The fraction is the cuBLAS time over the
arm time, so the promotion gate asks for 0.95 or more (section 5.7).

| Arm | Old, spilling kernels | New, this revision |
|---|---|---|
| The best candidate on each row | 0.137 to 0.315 | **0.576 to 1.176** |

Twelve of the 25 callable rows are faster than cuBLAS. Six are clearly slower:
`linear:wgrad:kv` 0.576, `linear:fwd:cls` 0.804, `muon:640x1280:A` 0.812,
`muon:640x1280:A2` 0.941, and `linear:dgrad:cls` and `linear:dgrad:cproj` at
0.952. The 5 by 12 Muon group refuses every candidate by the size rule of
`gemm_shape.h`, and `align:offset` refuses them by the pointer rule.

**Two runs disagree by more than a tie.** This is why the margin of section 5.4
item 5 exists. The two runs agree to about 1 percent on most rows. Five rows
moved by more than 3 points between them.

| Row | First run | Second run |
|---|---:|---:|
| `linear:wgrad:cls` | 0.942 | 1.005 |
| `linear:fwd:q+proj` | 1.020 | 0.978 |
| `linear:fwd:kv` | 0.973 | 1.007 |
| `linear:wgrad:fc` | 0.974 | 1.016 |
| `linear:wgrad:kv` | 0.644 | 0.576 |

A promotion taken on a single run would therefore have shipped three coin flips.

**What the table promotes.** `tools/gemm_rules.py --write` read the second run
and promoted nine rows. Each one beats cuBLAS by more than 0.04 in that run, and
each one also beat it in the other run.

| Row | Candidate | Fraction of cuBLAS |
|---|---|---:|
| `muon:1280x5120:prod` | `wide-n` | 1.176 |
| `muon:5120x1280:prod` | `wide-n` | 1.130 |
| `muon:1280x5120:A2+A2` | `wide-n` | 1.127 |
| `linear:wgrad:q+proj` | `balanced` | 1.118 |
| `muon:5120x1280:A` | `wide-n` | 1.103 |
| `muon:1280x5120:A` | `wide-n` | 1.085 |
| `linear:wgrad:cproj` | `wide-n` | 1.055 |
| `linear:dgrad:fc` | `wide-n` | 1.048 |
| `linear:fwd:cproj` | `wide-n` | 1.046 |

Three rows were faster and stayed on cuBLAS, because their win is inside the
margin: `linear:wgrad:fc` 1.016, `linear:fwd:kv` 1.007, and `linear:wgrad:cls`
1.005. CuBLAS serves the other 19 rows. `deep-k` wins no row at this revision:
`wide-n` wins eight and `balanced` two.

**The measurement rows, and the curve.** cuBLAS holds 693 to 787 TFLOP/s from
4096 up, which is 70 to 80 percent of the card's declared bf16 peak. The
candidates hold 576 to 705 TFLOP/s, which is 58 to 71 percent, against 84 to 96
before the build flag. At `scale:4096` the best candidate is faster than cuBLAS,
701.5 against 692.8 TFLOP/s. The monotonicity gate of section 5.5 passes.

**The shipped seam is on the gate too.** `gemm_benchmark --seam` clears
`NANOCHAT_GEMM_LIB` and calls the seam for each row. The arm it measures is
therefore the one a training step runs: the warpgroup body for a call of its
class, and cuBLAS for every other call. Its own check compares that arm with the cuBLAS
reference, so a promoted row is gated on a card before it ships. The arm is
separate from `all`, because the table writer reads a report of the three
measured arms.

**The seam run passed.** All 28 production rows matched their reference, and no
row was rejected. On the nine promoted rows the seam read 0.87 to 0.97 of the
cuBLAS time, which is the promotion's gain in the shipped path. Two rows read
10 to 14 percent slower than the sweep did on the same shape: `linear:dgrad:cls`
and `linear:wgrad:cls`, the two largest rows in the model. Both keep cuBLAS, so
no shipped decision rests on them.

**The arm's first run found a defect in the protocol, and not in a kernel.** The
three weight-gradient rows were rejected with a relative error of exactly ten.
A weight-gradient row states `beta = 1`, so a measured arm leaves eleven products
in C: two warmup calls and nine timed ones. A run that does not measure cuBLAS
took its reference from a single call, so the two sides differed by ten products
and by nothing else. The reference is now measured under the same call count, and
the timing of that call is dropped. The defect was invisible while every run
measured cuBLAS, because then both sides accumulated the same number of times.

**What the run decides.** The gate of step 2e is met on 19 of the 25 callable
rows, and it is missed on six. The nine promotions make a real part of the model
run the candidate: one call of each production row reads 10.30 ms against 10.61
ms on cuBLAS. cuBLAS therefore stays in the library for the rows the candidate
loses. Section 6's step 5, its removal, does not follow yet. Section 9's stop
condition does not apply either, because the adapter is no longer behind by a
factor of three.

**What it also corrects.** The `gemm_cutlass` entry this replaces was measured
twice over: once on a warm cache, and once on kernels that called out of their
own k loop. The flush moved the cuBLAS column of the older entry by 0 to 12
percent. The build flag moved the candidate column by a factor of 2.6 to 3.9.
The note of the entry states both.

The rows of both families are the `gemm_cutlass` and `gemm_scaling` entries of
[baselines.json](baselines.json).

#### 5.9 The cause of the spill, and the flag that clears it

**A local rebuild found it, and no card was needed.** Section 5.8 states that
every candidate spills its accumulator. This section states why. It also states
the measurement that showed the reason without a card.

**The kernel called out of its own k loop.** The target never defined
`NDEBUG`. Every `assert` of the vendored CUTLASS headers therefore compiled into
a device call to `__assertfail`. ptxas cannot inline that call, and two defects
follow.

1. ptxas serializes the `wgmma` instructions around the call. Its warning names
the reason: `C7509: wgmma.mma_async instructions are serialized due to the
presence of Extern calls`. All eight instantiations of a candidate report it.
2. The call forces the accumulator out of the register file around every call
site. Candidate 0 measured a 576-byte stack, 2090 `LDL`, and 1124 `STL`.

**One build flag clears both.** The `cutlass_bf16` target now states
`-DNDEBUG`. One rebuilt translation unit of candidate 0 then reads:

| Row | Before | After |
|---|---:|---:|
| `CALL.ABS.NOINC` | 24 | 0 |
| Stack | 576 B | 0 B |
| `LDL` and `STL` | 2090 and 1124 | 0 and 0 |
| Registers | 168 | 168 |
| ptxas warnings | `C7509`, eight of eight | none |

**The gate accepts all four candidates.** `tools/gemm_spill_gate.py` reads clean
for `wide-n`, `balanced`, `deep-k`, and `tall-m`. Each one holds 8 of 8 kernel
bodies with no local access between the multiplies. `wide-n` and `balanced` hold
64 `HGMMA` each, and `deep-k` and `tall-m` hold 128 each. The same objects hold
no call and no stack.

**The register reallocation never worked, and it no longer matters.** The PTX of
every candidate holds 16 `setmaxnreg` instructions, and ptxas drops all of them
with `C7508: 'setmaxnreg' ignored; unable to determine register count at entry`.
The budget is therefore static at 168 registers, which is 65536 divided by 384
threads. A 128-wide tile needs 128 of them for the accumulator, and that fits.
The spill came from the calls and never from the tile.

**What this decides.** Section 5.2 read the spill as a property of the tile.
It was a property of the build. The negative result of section 5.8 therefore
rests on broken machine code, and the card measurement must run again before
the stop of section 4 stands. The decision table of section 5.4 item 5 is inert
until then, and cuBLAS keeps every shape in the meantime.

**The gate gained a second rule.** A call between two multiplies is now a
refusal of its own. `tools/gemm_spill_gate.py` reports it as `SERIALIZES`, names
the call count, and exits non-zero. Two cases of `gemm_spill_gate_test` state the
rule: a call inside the k loop refuses the body, and a call outside it does not.

**The flag is target-local.** No other device code in the tree holds a runtime
`assert`, so no other target inherits the defect. The shared option list stays
as it is.

### 6. The rate backlog

**State.** Nine production rows ride a candidate, and twelve rows beat cuBLAS. The
promoted rows read 0.9518 to 1.1757 of the library (entry `gemm_cutlass` of
[baselines.json](baselines.json)). cuBLAS itself holds 693 to 787 TFLOP/s from
4096 up, which is 70 to 80 percent of the declared peak (entry `gemm_scaling`).

So the bf16 multiply is within 5 to 25 percent of the library, and the library is
within 80 percent of the card. No bf16 change can double the rate. Only the width
of the operand can.

The levers below are in the order of their return. Each states the row it rests
on, the gain, and the cost, and a lever that lands keeps its measurement here.

#### 6.1 The two rows that are tile problems

**Evidence.** `linear:fwd:cls` reads 0.8038 of cuBLAS on the CUTLASS arm at
N=32768, and it is the largest matrix multiply of the closed shape list.
`linear:wgrad:kv` reads 0.5761 on that arm, 0.682 on the warpgroup body, and
1.010 after the fix of section 6.2. Both rows are tile problems and not tail
problems, and for the second row the defect was the pass the split pays for.

**Gain.** 0.45 ms of the 2.26 ms classifier row, and a corrected weight-gradient
row.

**Measured, and refused: the tall tile at a deeper k slice.** The arithmetic of
the tile sets this lever. A tile's arithmetic intensity is `M*N/(M+N)` FLOP for
each staged byte. The accumulator holds `M*N` registers in total, and a block
holds one 224-register consumer warpgroup for each 64 rows.

At `M = 128` a block asks for 61,440 of the 65,536 registers. At `M = 192` it
asks for 86,016, which does not fit. `N` is capped at 256 by the widest
instruction. So `M*N = 32,768`, and **85.3 FLOP for each staged byte is the
ceiling of this instruction on this register file**. Every row of the table
already reads 85.3.

A tile of 256 by 128 reads the same 85.3, and it lowers the tile count of
`linear:wgrad:kv` from 25 to 30. A k slice of 128 keeps the intensity and leaves
two pipeline stages, and the retired `deep-k` candidate lost on two stages
everywhere. The lever cannot move either row.

**Measured, and refused: the cluster multicast.** A cluster of two blocks stages
one B panel for both, which raises the intensity to 128 FLOP for each staged
byte. The mechanism works: the two blocks pass a stage through `mapa` and a
remote `mbarrier` arrival, and the card returns the reference answer.

It reads 1.01 times the old time on `linear:fwd:q+proj` and 0.68 times on
`linear:wgrad:kv`, which is 47 percent slower. Two reasons, and neither is a
defect of the code:

1. **It removes bytes, and bytes are not the wall.** Section 4 states a
   staged-byte rate above the memory peak on every row of the class, so the
   cache already serves most of the traffic.
2. **A cluster needs an even group row count.** `linear:wgrad:kv` holds five tile
   rows, so its group fell from five to two and its grid grew from 25 blocks to
   30. With the split that is 150 blocks against 125, which returns the row to
   two waves: the cost the split rule removed.

The patch is not in the tree. Both of these levers are refused and neither is the
next one: the profiler of section 6.2 ran, and it named the pass the split pays
for, which is now fixed. The lever left for a row that holds fewer than one wave
is the per-multiprocessor issue path, and it needs a trace on a native Linux
Hopper host.

#### 6.2 The pass the split pays for

**What the profile found.** Nothing in this document priced the reduction pass a
split pays for, and section 4 named the issue path instead. The `gemm_profile`
card job wraps `gemm_bench` in Nsight Systems and returns the total of each
kernel. One row a run, at `--rounds 2 --iters 50`:

| Row | Main kernel | Pass before | Pass after | Share before | Share after |
|---|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 48 µs | 33.17 µs | 5.94 µs | 41% | 11% |
| `linear:wgrad:q+proj` | 89 µs | 30.55 µs | 7.46 µs | 25% | 7.7% |

The trace states the other half of the finding. The main loop beats cuBLAS on
both rows, by 1.19 and 1.07 times, so section 4's "per-multiprocessor issue"
describes a row that fills the card and not these two.

**Why the pass was slow.** It was latency bound. Four blocks a tile left six
warps on a multiprocessor, and every lane walked a scalar plane: 593 GB/s, which
is an eighth of the memory peak and 5.5 times slower than the benchmark's own
100 MiB flush at 3.24 TB/s.

**What landed.** `kReduceBlocks` moves from 4 to 16, and one lane reads four
neighbours of a plane in one request and stores four. The sum keeps the splits'
own order, so a split call stays as repeatable as one block. The pass now reads
3.31 and 2.64 TB/s. Nineteen emulation cases hold the arithmetic, including both
store widths of a split and a ragged panel under one, and the device gate passed
over the three forms and both stores.

| Row | Before | After | Gain | Fraction before | Fraction after |
|---|---:|---:|---:|---:|---:|
| `linear:wgrad:kv` | 0.0837 ms | 0.0562 ms | 1.49 | 0.682 | **1.010** |
| `linear:wgrad:q+proj` | 0.1228 ms | 0.0978 ms | 1.26 | 0.787 | **0.976** |

`linear:wgrad:kv` is the first row of the class at parity with cuBLAS, and the
mean of the 15 rows moves from 0.786 to 0.809. `linear:fwd:cls` reads 2.730 ms,
which is inside the 2.475 to 2.802 ms spread that row carries across the
readings, and no split reaches it.

**What is left here.** The pass is no longer a target: at 0.99 and 0.78 of the
memory peak, the only way to make it cheaper is to move fewer bytes, which means
a grouped weight gradient. Section 12.3 states the term this section left open,
the per-tile fill and drain.

#### 6.3 The walk that pays the fill once

**What the profile implied.** A block of twenty slices ran a slice in 1.03 µs and
a block of 512 ran one in 0.80 µs, so a block carried about five microseconds its
k loop did not. Section 6.2 left that term open: it is the pipeline fill and the
store drain, and a block that holds a whole multiprocessor has nothing to overlap
them with.

**What landed.** Three changes in one body.

1. **A walk.** A block loops over the tiles the launch hands it, strided by the
   block count, and the grid is one block a multiprocessor.
2. **The store buffer beside the window.** It used to lie over the window's first
   stages, which is why the epilogue had to bar the producer out. It owns its
   64 KB now, so the producer refills the stages the epilogue frees while the
   epilogue runs.
3. **The last drain deferred.** A tile's last store is committed, and its wait
   runs at the next tile's epilogue: the next tile's k loop covers it.

The price is the fourth pipeline stage. The part holds 227 KB, and a four-stage
window beside a 64 KB store is 257 KB, so the schedule states three stages.

**What the card read.** Three builds of the same binary, one sweep each:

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
gained 18 to 36 percent, which is the term section 6.2 named. The five rows that
write fp32 lost 5 to 11 percent: their blocks hold enough slices to hide the fill
already, and they now run one stage shallower.

**The two schedules that recovered them.** A split call owns one tile a block, so
it has nothing to walk and nothing but the pipeline to spend shared memory on. Its
producer has issued every slice before the epilogue starts, so its store lies over
the window, as the fourth stage always did, and the two consumers order
themselves with one barrier. A walk call's producer refills during the epilogue,
so its store is its own bytes and the window gives up the stage. Both live in one
body: the split flag already selected the instantiation, so the schedule, the
store placement, and the request size follow it and no launch argument carries
them.

| Split call | four stages, store over the window, one bf16 or two fp32 passes |
|---|---|
| Walk call | three stages, store beside the window, deferred drain |

| Build | `linear:wgrad:kv` | `linear:wgrad:q+proj` | Mean of 15 |
|---|---:|---:|---:|
| Three stages everywhere | 0.923 | 0.938 | 0.877 |
| Split four stages, store beside, four passes | 1.031 | 0.993 | 0.888 |
| Split four stages, store over, two passes | **1.012** | **0.983** | **0.885** |
| The same binary, a second run | **1.022** | **0.994** | 0.875 |

The build that ships is the third, and the split's stage count is what these two
rows want: it beats the half region by more than that build's own confound, and it
needs no fourth store pass. `linear:dgrad:cls` is the one row of the sweep this
session cannot pin, at 0.980 and 0.866 on two runs of one binary.

**One defect the emulation caught.** The first draft of the walk arrived twice on
the stage handoff at a tile boundary, once for the previous slice and once at the
end of the tile, and the nine-tile raster case deadlocked. One `pending` slice
now states the arrival, so a tile of one slice and a tile of twenty state the
same count.

#### 6.4 Take fp8 where the library answers

**Evidence.** cublasLt at fp8 beats bf16 cuBLAS by 1.16 to 1.61 times on the five
forward rows of the closed list. The arm reads 0.7509 to 1.0306 of cublasLt, so a
per-row choice is necessary. `tools/gemm_rules.py` makes that choice from a
report.

**Blocking defect.** cublasLt answers status 15 for every operand form but the
K-major pair. `src/ops.cc` calls `GemmScaledFp8` for the dgrad and the wgrad
whenever `Fp8Eligible` holds, and on Hopper that call reaches the same refusal.
An fp8 step therefore stops instead of falling back. Clear that first.

**Cost.** The scale product must stay on the device, by the rule of Part 2
section 1. The transposing collective behind the two backward forms is the second
question of section 3, and it is still open.

**Measure.** The command below, on the `H100_FP8` leg.

```bash
modal run tools/modal/app.py::card_job --name gemm_bench_fp8 \
  --argv '["--rows","production","--json"]'
```

#### 6.5 Measure a wider cluster before a scheduler

**Evidence.** The candidates fall with size: 0.895 of cuBLAS at 8192, 0.810 at
16384, and 0.807 at 32768. Stream-K would fix that, and the route is closed: the
SM90 kernel of the vendor refuses any scheduler but `PersistentScheduler` at
compile time.

**Proposal.** Measure a 2 by 2 cluster with multicast. The tile of
`backends/cuda/gemm/README.md` section 2 is 128 by 256 by 64 on a 2 by 1
cluster, and its operands are multicast already.

**Gain.** Up to 1.24 times at 32768.

#### 6.6 The launch-bound Muon group

The three Muon 5 by 12 rows hold no candidate, because the rule refuses a shape
below 4096 output elements. They are launch overhead and not rate, so they belong
to the fused Muon kernel of Part 1 and to no GEMM tile.

## Part 4. Two kernel designs, and what landed

The arithmetic below is agreed. Both changes keep the frozen seam's meaning and
neither adds a family. Each section states what shipped, what the gate is, and
what is left.

### 1. Vectorized row kernels

**State.** Shipped for five families and refused for the sixth. The helper is
header-only in `backends/cuda/kernels/device_utils.cuh`, so it inlines and never
merges a kernel boundary, and it landed as `ComputeVector`, `FloatVector`,
`VectorReady`, and `VectorGrid`. This section previously named a `Packed<T>`
with `LoadPacked` and `StorePacked`; no such symbol exists, so a reader of an
older note looks for the wrong name. `ComputeVector` is `alignas(16)` and holds
`16 / sizeof(ComputeType)` elements, so the fp32 build packs four.

| Family | State | What moves in a vector |
|---|---|---|
| `pointwise.cu` | Shipped before this part | both operands and the result, for every flat code and the row-scale code |
| `attention.cu` | Shipped before this part | the streaming legs |
| `adamw.cu`, `muon.cu`, `muon_fused.cu` | Shipped before this part | the fp32 state and the compute copy beside it |
| `rms_norm.cu` | This change | `x`, `out`, `dy`, `dx`: the write pass of the forward and of the backward |
| `embedding.cu` | This change | the forward's gather of `out`, one table row per vector |
| `classifier.cu` | This change | the backward's write of `dlogits` |
| `grad_norm.cu` | Not done, on purpose | nothing: the reason is below |

**No reduction moves.** Every family in the table keeps its scalar reduction
helper. Only the element-wise traffic is packed. A packed call is therefore
identical to the scalar one in every bit, and not merely close. This is stricter
than the plan asked for: the plan accepted a moved per-thread sum and let the
oracle tolerance decide. The tree does not need to accept that, because no
reduction has to be packed to reach the bytes.

**`grad_norm.cu` is the one refusal, and the reason is arithmetic.** Its partial
kernel accumulates the sum of squares in double, and that norm is the value the
clip scale divides every gradient by. A packed load re-maps a thread onto four
consecutive elements instead of a strided set, so the double accumulation order
changes and the norm moves in its last bits. That is a change to every update of
the step, and it is not a change the plan's "Low" risk column priced in. The
read is also already coalesced: one warp reads 32 consecutive floats, so the
vector form saves one instruction per four elements and not one byte of traffic.
It buys no bandwidth and spends the reference, so it stays out until a card
measurement asks for it.

**The byte-rate column is in.** `row_benchmark.cc` reports `GB/s` beside
`ms/iter`. The count is the algorithmic traffic of one call. A kernel that reads
a row twice counts that read once, because the second pass is the one the cache
absorbs. Without the column a packed loop shows up as a time with no
denominator, which is why the plan put the column first.

**The three conditions hold in every family.** The pointer is 16-byte aligned,
the row width divides by the vector width, and the row's own base is aligned by
that divisibility. `VectorReady` states the first two for the caller, and the
scalar kernel is the fallback. A buffer the caller does not own is therefore
never read past its end, and a shape the tests use can never reach a packed loop
by accident.

**What the gates are.** The existing family tests ride the GPU tiers. They now
cover both paths: a tiny shape whose row width is 4 or 8 takes the packed loop,
and a shape whose width is odd takes the scalar one. The CPU suite is unchanged,
because the CPU backend has one loop and that loop is the reference.

The simulator leg ran and passed. `tools/nanochat test --profile h100`
compiles the same `.cu` sources with the host compiler, and it runs each block as
a set of fibers. Three tests therefore compare every packed path with the CPU
reference: `//tests:oracle_test`, `//tests:train_parity_test`, and
`//tests:numerics_trace_test`. All three passed.

What is left is the on-card tier, which measures and does not re-derive the
arithmetic. This part is therefore `Correct off device, and the GPU tiers are
pending a card run`.

### 2. The classifier statistics hand-off

The classifier holds `raw_logits_` and `dlogits_`, each 4.3 GB at `R = 32768`
and `padded_vocab = 32768` in fp32. The logits buffer moves six times per step,
and two of those passes rebuild statistics that the forward pass already had.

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

**The count applies to the fused family, and a card runs the fused family.**
`backends/cuda/caps.json` declares `override_classifier` on both `h100` and
`t4`, so the CUDA path takes the fused kernel. `src/ops.cc` takes the
composition only on a device without the bit. The CPU backend, the simulator's
reference, and the evaluation path keep the composition, and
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

**One caveat, stated so no one chases it.** The CPU arm accumulates `sum_exp` in
double, so the pair it stores is the float-rounded sum and the rebuild is the
double one. The two paths there agree to the last bit of a float and not past
it, which the test states as a `1e-6` tolerance. On a device both paths call the
same float reduction, so the test compares those two for exact equality.

**What this session did not measure, and what decides it.** The 17 GB and the
step time are the design's arithmetic and not a recorded run. The gate is the
step protocol of `docs/performance.md`. It takes two untraced runs of 200 steps
on `base` at the H100, one before and one after. Each run reports the step time
and the Model FLOPs share. A `base` row enters [baselines.json](baselines.json)
only when the two runs agree on a direction.

The correctness gate ran here, and it needs no card. `//backends/cpu:kernels_test`
compares the two paths. `tools/nanochat test --profile h100` runs the fused
classifier through the emulator, because the declared `h100` mask carries
`override_classifier`, so `//tests:train_parity_test` and
`//tests:numerics_trace_test` compare the hand-off with the CPU reference and
both passed. `//backends/cuda/kernels:classifier_gpu_test` is the on-card check.
It compares the two paths for exact equality, beside a `vocab` that divides by
the vector width and one that does not, and it did not run here.

**The rejected option.** `llm.c` overwrites the logits buffer with the gradients,
which would remove `dlogits_` and 4.3 GB of arena. This tree cannot do it.
`BackwardAccumulate` may run more than once per forward pass, and
`src/harness_test.cc` calls it twice with a half scale. The second call would
read gradients where it expects logits.

## See also

- [model.md](model.md) — the graphs the seam serves, and the optimizer step.
- [build.md](build.md) — the layers and the dependency invariants.
- [performance.md](performance.md) — the measurement protocol and the loop.
- [precision.md](precision.md) — the fp8 tier.
- [simulator.md](simulator.md) — the interposer and the emulation engine.
