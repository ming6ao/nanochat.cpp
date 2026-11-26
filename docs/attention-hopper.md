# The Hopper attention path

The Hopper path is one subject: the tile that runs on a compute capability
9.0 GPU, its geometry, its seam change, the phases that measured it, and the
backward it plans. [attention.md](attention.md) holds the family view: the
paths, the window saving, the tensor-core decision, the bf16 tile, and the
flash kernel.

## The measured reason

The ceiling probe of [the GEMM
section](kernels.md#the-gemm-the-warpgroup-body-and-cublas) runs
`wgmma.mma_async.m64n128k16` from a resident shared-memory tile on the H100
leg and reads 972.1 TFLOP/s on 264 blocks, which is 98.3 percent of the 989
TFLOP/s that `backends/cuda/caps.json` declares. The warp-level tile of the
flash kernel reads 89.7 TFLOP/s on the issued work of the production shape. No
warp-level `mma.sync` kernel reaches the declared rate on this GPU, so the gap
is the instruction and the schedule around it, not the arithmetic and not the
library.

## The decisions

| Decision | Choice |
|---|---|
| H1. Instruction | `wgmma.mma_async.m64nNk16`, with the query operand in shared memory and the probability operand in registers. It is architecture conditional, so the target states `archs = ["sm_90a"]` and no `.bazelrc` line moves ([build.md](build.md)) |
| H2. Load path | The Tensor Memory Accelerator for the query, key, value, and output tiles, with one `mbarrier` per stage. This path holds no `cp.async` and no `ldmatrix`: the warpgroup instruction reads shared memory itself |
| H3. Warp specialization | One producer warp issues the copies and never computes; the consumer warpgroups issue the products and never wait on a global load. `setmaxnreg` moves registers from the producer to the consumers |
| H4. Overlap | Two consumer warpgroups interleave, so one runs the softmax of a key tile while the other issues the score product of the next tile |
| H5. The pair | A cluster of two CTAs. One multicast copy fills the key and value stage of both, and each CTA owns an adjacent 128-row query tile. The pair therefore reads half the key and value bytes of two independent blocks |
| H6. The row dot | A preprocess kernel writes `sum(dO * O)` per row, as the reference does, so the query-gradient kernel keeps one pass and issues seven products a pair instead of nine. [The seam change](#the-seam-change) states the seam change it needs |
| H7. Coverage | The `mma.sync` family of the flash kernel stays for a GPU below `sm_90` and as the fallback of [The dispatch](#the-dispatch). The host reference that the flash kernel's device test measures against stays the one oracle for both paths |

## The geometry

| Quantity | Value |
|---|---|
| Query rows per CTA | 128, in two tiles of 64, one per consumer warpgroup |
| Key rows per tile | 128 |
| Threads | 128 producer threads and 256 consumer threads, 384 in total; the first phase runs 32 producer threads and 128 consumer threads |
| Stages | Two of the key tile and two of the value tile |
| Registers | The score accumulator is 64 by 128 fp32 per warpgroup, which is 64 registers a thread; the output accumulator is another 64; the probability operand of the second product is another 64 |
| Shared memory at width 128 | Query 32 KiB resident, key 2 by 32 KiB, value 2 by 32 KiB, and the barriers: 160 KiB |
| Shared memory at width 64 | The same three buffers at half the width: 80 KiB |

At width 128 the request leaves one block per multiprocessor and a pair spans
two of them. The production shape has 512 blocks, which is two waves of the
GPU.

## The seam change

Decision H6 needs the forward output in the backward. `AttentionBackward`
therefore takes `const ComputeType* out` after `dout`, in
`include/nanochat/kernels.h`, which is a frozen header and an architect
change. That extension has landed, and no path reads it yet: each one recovers
`sum(dO * O)` inside its own pass, and the preprocess kernel of phase H5 is
what changes that.

Both definitions moved with it, in `backends/cuda/kernels/attention.cu` and
`backends/cpu/kernels.cc`. So did the caller in `src/ops.cc`, which holds the
forward output, the device reference in
`backends/cuda/kernels/testing/sequence_ref.h`, the stand-in that
`tools/cuda_sim/emu/emu_kernels.h` interposes, and every test that calls the
seam.

Acceptance is what lets phase H5 use one pass. The refusal would have left the
two-pass query kernel of [the flash kernel](attention.md#the-flash-kernel), 4.1, which costs two of the
nine products a pair, and the phase gate of [the phase record](#the-phase-record) states which one it
measures.

## The forward tile

One key tile, in order:

1. The producer issues the copy of key tile `t + 1` and value tile `t + 1` into
the stage that tile `t - 1` released, and arrives on that stage's barrier.
2. The consumer waits the barrier of stage `t`, then issues the score product
from the resident query tile and the staged key tile.
3. It waits the product, applies the mask of the flash kernel [the key tile loop](attention.md#the-flash-kernel-key-tile-loop), computes the
running maximum in base two, and writes the probability operand to registers.
4. It issues the value product with that operand, rescales the output
accumulator, and updates the row sum. The row reductions stay in the
warpgroup: a row of the 64-row accumulator lies in four lanes of one warp, so
the shuffle is over four lanes and then over the four warps through shared
memory. 5. The output leaves through shared memory and one copy at the end of
the block.

The pair of [The decisions](#the-decisions) differs in one step only: the copies of step 1 name both
CTAs of the cluster, so one instruction fills the stage of each.

**The operand form.** The instruction reads each operand as a run of core
matrices, and a core matrix is eight rows of eight elements with the rows
sixteen bytes apart. A staged tile must therefore be **interleaved**: for each
group of eight rows the two halves of the `k` axis sit adjacent, and the next
group of eight rows follows. The descriptor states that form with a leading
offset of 128 bytes and a stride offset of 256.

A plain row-major tile is not readable. A sum-based check cannot see the
difference, because the sum of a product is invariant under the row and column
permutation that the wrong form induces, so a probe of this family must check
one element at a time or compare against a reference built in the staged
layout. The first version of the copy probe did neither, and a one-hot probe
was what caught it: of fourteen elements, only the five whose row and column
are both multiples of eight were read at all.

The value product's second operand is the staged value tile, which has the
opposite orientation. The transpose bit is not what fixes it: the interleaved
form is a property of which axis the staged rows hold, so the value tile is
staged **transposed**, as `dim` rows by `kAtomN` keys, and both products then
read the operand form this section describes with the transpose bits clear.
The staged transposition is one thread reading eight keys of one head-width
row, which is coalesced across the warp, and writing the sixteen bytes the
interleaved form keeps adjacent.

That is measured, not assumed, and the measurement now covers the space a copy
path would need. The sweep states 1,564 configurations and six one-hot triples
have to land on their expected `(row, dim)`: the interleaved staging whose
rows are the key index, which is the tile a copy engine can fill, over 64 atom
steps and the two offsets in both orders and both transpose bits; three
swizzle widths, which are the layouts a Tensor Memory Accelerator descriptor
reads, over seven atom steps and 25 offset pairs and both transpose bits; and
the transposed staging over both transpose bits. **One configuration reads:
the transposed staging with both bits clear, an atom step of 256, and the
offsets of 128 and 256 bytes.** The best of the others lands four of the six,
and it is that same tile read with the transpose bit set. So a copy of the
value tile is not a value operand in any form this GPU reads, and the
transpose cannot leave the copy. That is the fact decision H2b runs into: the
copy path can carry the key ring, and the value ring stays a transposing pass.
The staged value tile therefore has the same descriptor parameters as the
staged key tile, and the tile of [The geometry](#the-geometry) needs no second staged form.

**The accumulator map.** The map is measured two ways and both agree. Fifteen
one-hot elements each land in exactly one register, and a decode of the whole
table is a bijection: 8,192 slots, none missing and none repeated. With `lane`
the thread's index in the warpgroup and `index` the register:

| Field | Value |
|---|---|
| row | `16 * (lane / 32) + (lane % 32) / 4 + 8 * ((index / 2) % 2)` |
| column | `8 * (index / 4) + 2 * (lane % 4) + (index % 2)` |

So one warp holds sixteen rows, a lane holds two of them eight apart, a row
lives in the four lanes of one quad, and a register holds two adjacent columns
of an eight-column group. That is the map of the `mma.sync` accumulator of
[the flash kernel](attention.md#the-flash-kernel), repeated sixteen times along the key axis, so the row reductions of
the softmax are a shuffle over four lanes and never cross a warp.

The formula is now checked and not only stated: the probe decodes all 8,192
slots and compares each against the two lines above, and no slot disagrees.

**The register operand.** The value product takes the probability tile as its
first operand in registers, and that operand has no descriptor. One element at
a time gives it, with `reg` the register and `half` the two-byte half of it:

| Field | Value |
|---|---|
| row | `16 * (lane / 32) + (lane % 32) / 4 + 8 * (reg % 2)` |
| key | `8 * (reg / 2) + 2 * (lane % 4) + half` |

So the register operand is the accumulator map with the two fields exchanged,
which is the fact the value product needs: a score element and its probability
share the same lane, the same `2 * (lane % 4)` term, and one eight-element
block index. The probability operand therefore leaves the score accumulator of
the lane that holds it with **no shuffle**: an accumulator slot at `index`
becomes the register `2 * (index / 4) + ((index / 2) % 2)` and the half `index
% 2`. The decode of that table is a bijection over 1,024 slots, none missing
and none repeated.

The consequence is checked and not only argued. All 8,192 slots of a 64 by 128
score tile have one accumulator slot and one register slot, no slot is
repeated on either side, and the two name the same lane for every one of them.
So the one cost of the probability operand is the bf16 rounding and the
register move, and the shared round trip of the bf16 tile, [the score scratch tile](attention.md#the-score-scratch-tile), stays
gone.

## The phase record

| Phase | Change | Gate |
|---|---|---|
| H1 | The prototype of the tile in `dev/kernels/`, as the probe of [The measured reason](#the-measured-reason) is: a resident query tile, copies of key and value, and the products with no softmax | The prototype reads 500 TFLOP/s or more with two query tiles per staged key tile, and the copy-only row states the bytes a second the copies sustain. **Measured: passed** at 755.4 TFLOP/s and 6.03 TB/s, from a binary that is not in the tree; the committed probe measures the same rows by sixteen-byte stores, at 295.4 TFLOP/s and 2.36 TB/s, and the Tensor Memory Accelerator path of H2b is what restores the recorded rate. The shared-ring rows below take the committed source to 643.1 TFLOP/s, at six query tiles behind one staged key tile |
| H2 | The forward tile of the flash kernel's arithmetic: mask, base-two softmax, both products, one consumer warpgroup, staged by a 16-byte copy into the interleaved form | The family test passes at the bf16 tolerance of [testing.md](testing.md) on every case of [the phase record](#the-phase-record); the forward row of `attention_benchmark` reads 200 TFLOP/s or more |
| H2b | The copy path of decision H2 by the Tensor Memory Accelerator, which needs the 128-byte swizzle and descriptor layout type 1 rather than the interleaved form | A one-hot map and a laid-out reference pass on the staged path, and the rate matches the copy-free path within 15 percent at the intensity of two query tiles. **Partly measured, and neither half passes yet**: a rank-five map fills the interleaved form exactly, 0 bad of 8,192 words, at 1.051 TB/s, which is a thread's rate and not an engine's, because this form's innermost run is sixteen bytes; and the swizzled box that does reach the recorded 6.03 TB/s is not yet shown to be readable, since the key operand's sweep of 541 configurations lands three of six at best. The value tile is outside this gate: [The forward tile](#the-forward-tile)'s sweep finds no staging of it that reads, so the value ring stays a transposing pass |
| H3 | Warp specialization and the overlap of decision H4 | The forward row reads 350 TFLOP/s or more; a trace shows the tensor pipe busy above 60 percent. **Measured: missed on the store path and met on the engine path.** The 384-thread store-path block reads 115.8 TFLOP/s, because the ring is thread work and the split takes threads from it; the same roles over an engine-fed swizzled ring read **381.0 TFLOP/s**, which clears the gate. The thirty-two checks of the store-path set pass, and the section below the H2 prototype states both numbers. No trace was run: the image holds no Nsight Compute |
| H4 | The pair of decision H5 | The forward row reads 500 TFLOP/s or more; the key and value bytes of the pair are half of two independent blocks |
| H5 | The query gradient with the preprocess kernel of decision H6 | The family test passes; the backward row reads 250 TFLOP/s or more. The row times both directions, so [the backward tile](#the-backward-tile) states the reading this takes |
| H6 | The key and value gradient | The family test passes; the backward row reads 300 TFLOP/s or more; no atomics and no softmax backward launch. [The backward tile](#the-backward-tile) is the plan of both phases |
| H7 | The dispatch, the stand-in, the documentation, and the baselines entry | `tools/nanochat lint`, the CPU tests, the family test on the GPU, and a baselines entry under a new name |

A phase is reported and not promoted when it misses its gate, as in the flash
[the flash kernel](attention.md#the-flash-kernel) [[the phase record](#the-phase-record)](#the-phase-record).

**The tile has landed, and the comparison promotes it.**
`backends/cuda/kernels/attention_hopper.cu` holds the tile: two consumer
warpgroups of 64 query rows each, one producer warpgroup, a key ring and a
value ring of two stages filled by the copy engine, the transposition pass in
the producer, and the trimmed exponential. `attention_hopper.h` is what the
dispatch asks. `//backends/cuda/kernels:attention_hopper_test` compares the
tile with `seqref::AttentionForward`, over both query layouts, the four masks,
the tail block, and the grouped-query heads. `attention_bench` states its rate
over the forward rows of the family at the same shapes, with the cuBLAS
baseline beside each row. The rate report answers the gate. It is positive on
every production row.

Both runs are at one protocol and one revision. The dense `d8_s512` row reads
0.0215 ms against the family's 0.0426. The quarter-context window reads 0.0190
against 0.0297, and its head-major twin reads 0.0186 against 0.0292. The
grouped-query shape reads 0.0210 against 0.0416, and `b4_s2048_h8_win512`
reads 0.1138 against 0.2003. So the tile is ahead by 1.56 to 1.98 times. The
entry `attention_hopper` of [baselines.json](baselines.json) holds every row
of both runs, with the command that produced each one.

`kPromoted` in the tile's source is what that comparison sets. A shipped run
therefore takes the tile on a GPU of compute capability 9.0, and
`NANOCHAT_ATTENTION_LIB=cublas` is how a measurement refuses it and states the
baseline instead. The GEMM arm follows the same rule with `NANOCHAT_GEMM_LIB`.
The tile answers for 9.0 alone, because its target compiles `sm_90a` and no
other architecture, so a GPU of another generation takes the batched
decomposition. The absolute gate of the phase, 200 TFLOP/s on the forward row,
is unmet by both paths. [The floor of a block](#the-floor-of-a-block) states why the absolute figure is the
wrong question at this shape: a block of two key tiles states a floor and not
a rate.

The family forward and the bf16 tile of the bf16 tile and the flash kernel
left the tree at this point. The rows below are the measurement that removed
them, and the current report states the tile beside the cuBLAS baseline in one
document (`attention_bench --paths tile,cublas`).

**The H1 result.** `//dev/kernels:wgmma_bench --rows h1` measured these rows
on the H100 leg, over a 128-key tile of 32 KiB against a resident query tile,
with a four-stage window and the release of [The forward tile](#the-forward-tile). The staged rows name
the copy path, because the two paths do not agree.

| Row | Path | Rate | Share of the peak |
|---|---|---:|---:|
| Products from a resident key tile | none | 963.9 to 979.7 TFLOP/s | 97.5 to 99.1 percent |
| Products from a staged tile, one query tile | Tensor Memory Accelerator | 375.6 TFLOP/s | 38.0 percent |
| Products from a staged tile, two query tiles | Tensor Memory Accelerator | 755.4 TFLOP/s | 76.4 percent |
| The copies with no products | Tensor Memory Accelerator | 6.03 TB/s | none |
| Products from a staged tile, one query tile | sixteen-byte stores | 145.4 to 151.6 TFLOP/s | 14.7 to 15.3 percent |
| Products from a staged tile, two query tiles | sixteen-byte stores | 284.7 to 295.4 TFLOP/s | 28.8 to 29.9 percent |
| The copies with no products | sixteen-byte stores | 2.29 to 2.43 TB/s | none |

The two staged halves of the table are the same geometry over two copy paths.
The Tensor Memory Accelerator rows come from the binary that first measured
this phase and are not reproducible from the tree; the store rows are, and
both staged rows are exactly the copy cap of their path multiplied by the
arithmetic one staged byte buys: 6.03 TB/s at 128 FLOP per byte is 772, and
2.36 TB/s is 302. Measured, that is 755.4 of 772 and 289.0 to 295.4 of 302,
which is 98 and 96 to 98 percent of what each path allows. The staged rows are
the spread of five runs; the GPU's clock and its neighbours move the resident
row by 1.6 percent and the copies by 4 percent. The shared-ring rows below
carry that arithmetic further, over six geometries and three runs that agree
to within 0.7 percent.

The copy rows are the ones the staged rows read, because a copy row fixes the
arithmetic that one staged byte must buy:

| Tile | Arithmetic per staged byte | Cap at 6.03 TB/s | Cap at 2.36 TB/s |
|---|---:|---:|---:|
| One query tile, score product only | 64 FLOP | 386 TFLOP/s | 151 TFLOP/s |
| Two query tiles, score product only | 128 FLOP | 772 TFLOP/s | 302 TFLOP/s |
| Four query tiles, score product only | 256 FLOP | 1,543 TFLOP/s | 604 TFLOP/s |
| Six query tiles, score product only | 384 FLOP | 2,315 TFLOP/s | 906 TFLOP/s |
| The tile of [The geometry](#the-geometry): two query tiles, both products, key and value staged | 262 FLOP | 1,580 TFLOP/s | 618 TFLOP/s |

**The shared ring, and what it buys.** A key tile costs 32 KiB of copies and
serves every query tile that reads it, so the arithmetic of one staged byte is
the count of query rows behind that tile. Two warpgroups of one block share
one ring, which doubles that count for the same copies and needs no new
instruction. The committed source now carries both counts as template
parameters, and `dev/kernels/wgmma_probe_report.md` [The backward
tile](#the-backward-tile) is the record of three runs:

| Warpgroups | Query tiles of each | Arithmetic per staged byte | Cap | Measured | Share of the peak |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 64 FLOP | 156 TFLOP/s | 151.7 | 15.3 percent |
| 1 | 2 | 128 FLOP | 302 TFLOP/s | 293.8 | 29.7 percent |
| 1 | 3 | 192 FLOP | 453 TFLOP/s | 424.9 | 43.0 percent |
| 2 | 1 | 128 FLOP | 312 TFLOP/s | 308.5 | 31.2 percent |
| 2 | 2 | 256 FLOP | 604 TFLOP/s | 535.4 | 54.1 percent |
| 2 | 3 | 384 FLOP | 906 TFLOP/s | 643.1 | 65.0 percent |

So the copies stop being the constraint above 256 FLOP a staged byte. The
six-query-tile row reads 643.1 TFLOP/s of a 906 cap, and its copies reach only
1.67 of the 2.36 TB/s the path supplies, so the limit of that row is the issue
path the copies share with the products and not the copies. That is what H3
changes and what H2b does not. The tile of [The geometry](#the-geometry) keeps 262 FLOP a staged
byte, because the value tile doubles the staged bytes along with the products,
so the store path still binds the forward tile at 604 TFLOP/s and H2b keeps
its place before H3.

The H1 gate stays where it is and is still unmet by the store path. The gate
reads two query tiles behind one staged key tile, which is 293.8 TFLOP/s on
sixteen-byte stores against 755.4 on the Tensor Memory Accelerator. The ladder
passes 500 TFLOP/s only at four query tiles behind one staged key tile, which
is a different geometry from the one the gate names.

Three further rows bound the store path. The depth of the ring does not matter
once it is deep enough to cover one tile of copies: two stages read 2.14 TB/s,
four read 2.29 to 2.36, and five read 2.30. The order of the stores does not
matter either: varying the `k` block first reads 2.29 to 2.37 TB/s and varying
the row of the core matrix first reads 2.34 to 2.43, so the interleaved form
costs no bank conflict this path can see. The per-block rate is 17.4 to 18.0
gigabytes a second, against the 27.4 one block reaches alone, so the limit is
the device and not one scheduler.

At the production shape the issued arithmetic is 18.8 GFLOP, which is 71.8 MB
of staged tile at that intensity: 21.4 microseconds of high-bandwidth memory
at 3.35 TB/s, 11.9 of the second-level cache at the measured 6.03 TB/s, and
19.0 of compute at the peak. The tile therefore sits at the balance point,
which is what decision H5 exists to move: the pair's multicast halves those
bytes.

**What the rows do not say.** Every row above is measured over operands in the
interleaved form, and two checks now stand behind that. One compares a full
product with a host reference one element at a time, which is 1.9e-07 relative
to the largest element of the reference; a row-major stage fails it, and a
sum-based check cannot. The other compares the staged product with the
resident product, and both stagings agree exactly, so the ring, its barriers,
and its stages are right. Neither check existed when the recorded rows were
measured, and the withdrawal of the old correctness row is why.

Two checks cover the second product and the register operand instead of a
rate. The value product lands six one-hot triples of six only on the
transposed staging with both transpose bits clear and an atom stride of 256;
the direct staging reaches four of six at best, over both bits and three
strides. The register operand decodes as a bijection over 1,024 slots, and its
row and key formulas are the accumulator's two formulas exchanged, so the
probability of a score tile reaches the value product from the same lane with
no shuffle.

The staged rows time a score product only, so they say nothing about the
second product's operand traffic, about the cost of the transposed staging
pass, about the exponential, or about the epilogue. Those are the costs
[The geometry](#the-geometry) lists and the gates [the phase record](#the-phase-record) allows for.

**The H2 prototype.** The `attention-flash:` rows of the same binary price the
whole tile instead of the score product alone: the score product, the base-two
softmax in the registers, the value product from the probability operand the
score lane already holds, and the running maximum, sum, and rescale. One
`FlashStep` is the only written form of the step, so a resident row and a
staged row cannot state two chains. No phase gate is stated against them,
because they are a prototype ceiling and not the production tile.

The check runs first and it passes, for both masks. One element at a time
against the host reference of the family reads 2.09e-03 of a reference scale
of 0.184 with no bad element of 8,192 for the dense step, and 1.00e-03 of a
scale of 1.000 with none for the causal boundary tile. The row sums read
2.11e-07 and 1.34e-07, which is the bf16 rounding of the probability operand.
The dense check is the first end-to-end test of the register operand, whose
element order the H1 rows measured with one-hot elements and never carried a
full product through. Both stagings then agree with the resident step of the
same mask exactly, in all eight geometries.

The boundary tile is the mask the forward keeps: the query block and the key
tile start at the same offset, so a row sees the keys up to its own index. It
issues a full 128-key tile for every query row and needs the triangle of it,
so the row states `work_ratio` as 256 over the query rows plus one, which is
3.94 at 64 rows and 1.98 at 128.

| Row | Path | Rate | Share |
|---|---|---:|---:|
| The chain with no traffic, one warpgroup, one block | none | 3.37 TFLOP/s | 45.0 percent of the per-SM share |
| The chain with no traffic, one warpgroup, every SM | none | 452.1 TFLOP/s | 45.7 percent of the peak |
| The same chain with the softmax off | none | 790.6 TFLOP/s | 79.9 percent of the peak |
| The same chain, causal boundary tile | none | 452.0 TFLOP/s | 45.7 percent of the peak |
| The key ring, two stages / three stages, one warpgroup | copy engine | 2.26 / 2.43 TB/s | none |
| The key ring, two stages / three stages, two warpgroups | copy engine | 2.22 / 2.49 TB/s | none |
| The key and value rings, two stages / three stages, one warpgroup | plain stores | 0.977 / 0.993 TB/s | none |
| The key and value rings, two stages / three stages, two warpgroups | plain stores | 1.131 / 1.600 TB/s | none |
| The value ring alone, two stages / three stages, two warpgroups | plain stores | 1.150 / 1.172 TB/s | none |
| The whole tile, 64 query rows, dense / causal | both rings | 95.96 / 95.70 TFLOP/s | 9.7 percent |
| The whole tile, 128 query rows, dense / causal | both rings | 225.4 / 210.2 TFLOP/s | 21.3 to 22.8 percent |
| The whole tile, 128 query rows, softmax off | both rings | 254.9 TFLOP/s | 25.8 percent |

**The chain costs 43 percent of the step.** The score product alone reads
978.7 TFLOP/s on the same GPU. The whole step reads 452.1. The same step with
the softmax switched off reads 790.6, which is 80 percent of the peak, so the
softmax and its serialized place between the two products are the whole of the
gap and the instruction is not in it. One block reads 44.7 percent of the
per-SM share and the full grid 45.7 percent of the peak, so no occupancy is
lost either. That is what decision H4 is for, and the ceiling row now prices
what it can recover: thirty-four points of the peak.

**The exponential is 4 instructions, and 3 of them are waste.** The census of
one step states where those points sit. One thread, 64 score slots: 463
instructions of the fp32 pipe, 66 of the special function unit, and 16 of the
tensor pipe. The fp32 count is 261 multiplies, 70 maxima, 66 adds, and 66
range tests. `exp2f` is not 1 instruction at these compiler flags. It is a
range test against -126, a halving, the instruction, and a squaring. The
halving and the squaring exist to return a denormal result, and the step
rounds every probability to the compute type 1 step later, where a value below
2^-126 is not representable. So the repair computes a number that the rounding
discards. `ex2.approx.ftz.f32` states the same probability in 1 instruction,
and it is close enough for the operand it feeds. Over the range -20 to 0,
where that operand is representable at all, the two forms differ by at most
8.2e-07 relative, and 117 samples of 4,000,000 round to a different `bf16`
operand. That figure is from this tree's host GPU, which states the same
instruction.

**No C++ form states it.** `exp2f` is the 4 instructions above, `__expf` adds
a multiply by log2(e) and keeps the repair, and CUDA 12.0 declares no
`__exp2f`. Only the translation-unit-wide `-use_fast_math` gives 1
instruction, and it also changes every divide, square root, and denormal rule
in the file. That is why the source states the instruction, and it is the same
reason the file already writes its products, its barriers, and its copies as
PTX: those have no C++ form at all. Where the language does state the
instruction, the file uses it, so the maxima are `fmaxf`, the fused
multiply-adds are `fmaf`, the quad reductions are `__shfl_xor_sync`, and the
probability packing is `__floats2bfloat162_rn`, which one
`F2FP.BF16.F32.PACK_AB` states.

The other half of the fp32 work is the scale. A row maximum is monotone under
a positive scale, so the step can read the maximum from the raw score and
state `score * scale - maximum` in one fused multiply-add inside the
exponential's argument. That replaces 64 multiplies and 64 adds with 64 fused
multiply-adds and leaves 203 instructions of the fp32 pipe against 463.
`kTrim` states both changes, and the `attention_trim_probe` entry of
[baselines.json](baselines.json) holds the rows.

**Measured, the pair is worth 13 to 14 percent.** Every trimmed row sits
beside its own untrimmed control, in one run of one build:

| Row, 132 blocks | TFLOP/s | Share of the peak |
|---|---:|---:|
| Two warpgroups, dense, softmax off | 989.0 | 100.0 percent |
| Two warpgroups, dense, untrimmed | 616.6 | 62.3 percent |
| Two warpgroups, dense, trimmed | **698.9** | **70.7 percent** |
| Two warpgroups, dense, trimmed and guarded | 703.7 | 71.2 percent |
| Two warpgroups, causal, untrimmed | 486.3 | 49.2 percent |
| Two warpgroups, causal, trimmed and guarded | **601.5** | **60.8 percent** |
| One warpgroup, dense, untrimmed | 448.3 | 45.3 percent |
| One warpgroup, dense, trimmed and guarded | 483.2 | 48.9 percent |
| One warpgroup, dense, softmax off | 803.3 | 81.2 percent |
| The engine-fed tile, dense, untrimmed | 380.5 | 38.5 percent |
| The engine-fed tile, dense, trimmed and guarded | 395.6 | 40.0 percent |
| The engine-fed tile, dense, softmax off | 400.8 | 40.5 percent |
| The engine-fed tile, causal, untrimmed | 388.1 | 39.2 percent |
| The engine-fed tile, causal, trimmed and guarded | 390.9 | 39.5 percent |

The trim alone is the row that matters, because its own paragraph below
rejects the guard. Only the two-warpgroup dense geometry states both, at 698.9
and 703.7, and the other trimmed rows of the table carry the guard as well.

Each rate is the median of 3 runs of 1 build, and the spread is 1 to 2
percent except the one-warpgroup untrimmed row at 4.7. The checks run first
and they pass: the trimmed step reproduces the error of the untrimmed step
against the host reference to every digit the check prints, 2.09e-03 dense and
1.00e-03 causal, with no bad element of 8,192, and the trimmed engine-fed step
is exact against the trimmed resident step on both masks.

**The causal tile gains more than the dense one, 23.7 percent against 13.3.**
A boundary tile writes the sentinel into every masked score, so its mask adds
a compare and a select a slot, which is 128 more instructions of the same fp32
pipe. That pipe is the congested one in the untrimmed step, so the same 260
instructions leave it gain more there. On the engine-fed tile the two masks
gain 4.0 and 0.7 percent, because the copy path rather than the chain holds
both.

**The exponentials are the floor, and one warpgroup gains less than two.** The
66 exponentials hold the special function unit 8 cycles each, which is 528
cycles a step against the 983 that the two products hold the tensor pipe. A
trimmed step therefore leaves that pipe as the exposed chain, and it is why
one warpgroup gains 7.8 percent where two gain 13.3: the second warpgroup's
products cover the first's exponentials, and the fp32 work is what used to
stop them. The same reading states the next lever. The exponentials are the
only scalar cost left in the chain, so halving them is what H4 would have to
overlap, and the engine-fed tile no longer needs the overlap at all: at 395.6
it is 1.3 percent under its own softmax-off row, so the copy path is the only
thing holding it.

**The rescale guard earns nothing.** A third switch states the rescale of the
output accumulator as a skip, because a row maximum that did not move gives a
factor of exactly one under either exponential. It reads 703.7 against 698.9
for the trim alone, which is inside the spread, and its own 3 runs agree to
1.5 percent. So the vote and the branch cost what the 64 multiplies cost. The
timed row is also the most favourable case the guard can have, because it
repeats one key tile and the maximum never moves after the first step. The
lever is rejected, and the two that stay are the instruction and the fused
multiply-add.

**A launch can fail in silence.** The first run of these rows reported the
trimmed step as wrong. The cause was not the arithmetic: the opt-in dynamic
shared-memory window belongs to one instantiation of a templated kernel, and
the trimmed instantiation was launched without its own `cudaFuncSetAttribute`,
so the device refused it. A refused launch reports nothing from
`cudaDeviceSynchronize`, and the check then compared the buffer of the
previous launch. `SyncFlash` reads the last error as well now, so that class
of failure names itself.

**The mask is free.** The boundary tile reads 452.0 TFLOP/s against 452.1
dense, which is 0.3 percent, and a staged row moves by 0.0 to 6.1 percent,
which is inside or beside the spread. The tile is therefore bound by the chain
and not by the arithmetic: the select per score and the exponentials it forces
to zero cost nothing measurable, so the half of the work a causal mask removes
is a gain in necessary work and not a loss in rate.

**The value ring was the limit, and the reason was scheduling before it was
hardware.** A transposition is not a contiguous sixteen-byte move, so no copy
engine carries one and the value ring is plain strided loads and interleaved
stores. It read 0.43 to 1.17 TB/s alone against 2.16 to 2.36 for the key ring,
and the two readings of the same transpose differed by nothing, which is what
pointed at the schedule rather than at the pattern. Four iterations in flight
then lifted the product rows by 54 percent, and the copy rows by less, because
a copy row has nothing to hide the latency under.

What survives of the original claim is narrower: the value ring still has no
copy-engine form, because the descriptor sweep of [The forward tile](#the-forward-tile) finds no readable
swizzled layout for it, so the transpose cannot leave the plain path. What
does not survive is the size of the penalty: most of it was a missing unroll.

**Ring depth belongs to the key ring only.** The key ring gains 7.7 percent at
one warpgroup from a third stage, 2.255 to 2.429 TB/s, and 12 percent at two,
2.224 to 2.493. The mixed ring does not move with depth at all. So the third
stage is what the copy engine needs and the value staging ignores, which is
the same fact as the paragraph above from the other side.

**Behind the rings the same effect is worth 12 percent.** The staged row reads
225.4 TFLOP/s and 254.9 with the softmax off. So the chain is no longer what holds
the staged row: the copy path is, and the split is 43 percent of a resident
step against 12 behind the rings.

**The staging passes were latency bound, and that cost 54 percent.** Four
iterations in flight, `#pragma unroll 4` on the three plain staging passes and
nothing else, moved the staged row from 146.8 to 225.4 TFLOP/s at two
warpgroups and from 52.5 to 96.0 at one. The evidence that the mechanism is
latency and not bandwidth is that the same pass read 2.23 TB/s in one binary
and 0.64 in the next, while the `cp.async` row beside it stayed within two
percent: a load-to-store loop with no unrolling waits on its own loads, and
whether the compiler overlaps them moves the pass by a factor of three. Four
iterations also let the staging hide under the products, which is why the
product rows gain half again as much as the copy rows do.

A copy row is therefore a lower bound and not a cap. The staged row reads
above its own mixed-ring copy row, 225.4 against 160.8, because a copy row has
no compute to hide the staging latency under.

**A copy row is a lower bound, not a cap.** The staged row now reads above its
own mixed-ring copy row at every depth, 225.4 against 160.8 at two warpgroups,
because the copy row cannot hide the staging latency under compute and the
product row can. So the ratio of a staged row to its copy row is not an
efficiency, and the earlier readings of 72 to 88 percent were measuring the
copy row's own stall. Against the score-only rows at the same reuse the whole
tile is three quarters at 128 query rows, 295.4 against 225.4, and two thirds
at 64, 150.1 against 95.96. The unroll closed most of the distance to the
score-only row without touching the transpose.

Runs of this source before the mask axis agree with every row within 1.3
percent, which is the spread of the GPU and not of the code. The checks are
identical between runs, and the operands are fixed, so the step is
deterministic.

**The copy-engine value ring.** [The forward tile](#the-forward-tile) says the value tile cannot be copied
as itself, so this revision puts the transposition where it is cheap instead:
the copy engine fills the value ring in the key ring's own form, and one
shared pass transposes a stage into the tile the value product reads. The rows
are the `attention-flash:` rows whose shape states `value_staging=shared`, and
the pass is `StageTransposeShared`.

It is right, and it is the wrong place to put the time. Both checks read
0.000e+00 against the resident step, with no bad element of 16,384, on both
masks, so the unit mapping and the element order inside a unit are correct.
The copies of both rings by the copy engine read 2.448 TB/s, against 1.511 for
the strided value pass and 1.326 for the vector one. The same copies with the
transposition read 1.710, so the pass costs 1.53 microseconds a tile, 5.06
against 3.53.

| Row | Plain value ring | Shared-transpose value ring |
|---|---:|---:|
| Copies of both rings | 1.511 TB/s | 2.448 TB/s |
| The same copies with the transposition | none | 1.710 TB/s |
| The step, dense | 215.1 TFLOP/s | 155.9 TFLOP/s |
| The step, causal | 217.8 TFLOP/s | 153.5 TFLOP/s |

So the pass costs more serialized than the faster ring gains, and the reason
is that this path is thread work on both sides. The copies are thread work at
58 to 72 megabytes a second a thread, so a producer warpgroup carries 1.0 to
1.2 TB/s, which is the whole ring, and the transposition then has no thread to
run on until the products of the step are finished. The two ways out are the
two the plan already names: the pair of decision H5, which halves the bytes a
step stages, and decision H2b, which takes the copies off the threads entirely
-- and then the producer warp has nothing to do but issue one instruction a
stage, so the transposition has a role of its own to run in.

**The copy engine.** Decision H2b moves the copies off the threads. The map is
the whole question, because a tiled copy writes a box in the box's own
dimension order. This file's interleaved form is one permutation of the global
tile, and a rank-five map states it exactly: eight elements, eight rows of one
core matrix, the two halves of a sixteen-wide block, the key groups, and the
head-width blocks, with one stride each taken from the row-major source. The
shared order of a tiled copy is the order of the axes, so the map lands the
tile `StageCopy` lands and no operand form changes.

**It is exact and it is slow.** The check compares the copied tile with the
tile the form names, one 32-bit word at a time, and reads 0 bad of 8,192. The
rate is 1.018 TB/s over 132 blocks, which is 7.71 GB/s a block: about what one
thread carries, and less than half of the 2.448 TB/s the same two rings read
through `cp.async`. The reason is the box. The engine is fast on a box whose
innermost run is long, and this form's innermost run is sixteen bytes, so the
five axes leave it issuing the same small transactions a thread issues.

**The swizzled box is the fast one.** The same ring filled as two swizzled
panels of sixty-four columns reads **6.578 TB/s**, which is 49.8 GB/s a block
and above the 6.03 TB/s the plan recorded from a binary that is not in the
tree. So the engine's advantage is the box and nothing else: sixteen bytes of
inner run is a thread's rate, a hundred and twenty-eight is the engine's.

So the fast path needs the swizzled two-dimensional box, and that is exactly
the form the instruction has not been shown to read. The key operand's sweep
now states 1,213 configurations: the two 128-byte swizzles this file writes,
the swizzled panels the copy engine fills with a 128-byte swizzle, atom steps
from sixteen bytes to eight kilobytes, and the offsets of a descriptor whose
rows are a hundred and twenty-eight bytes. The best of them lands three of six
one-hot triples, and the interleaved form is still the only one that reads all
six.

One caveat decides what to do next. The sweep advances the descriptor by one
uniform step a sixteen-element atom, and a swizzled tile of a hundred and
twenty-eight columns is two panels of sixty-four, so the step from the fourth
atom to the fifth is a panel jump and not the step the other three take. The
sweep therefore does not finish the engine's form: it says that no uniform
step reads it, and the next measurement needs an addressing model with a panel
in it and not another stride.

**The panel carries the reading.** The one gap the sweep left was the step: a
swizzled tile of a hundred and twenty-eight columns is two panels of
sixty-four, so the step from the fourth atom to the fifth is a panel jump. A
configuration now states two more fields, the atoms one panel holds and the
step to the next, and with them the swizzled form reads: **nine configurations
land six of six**, the interleaved one and eight swizzled ones — four written
by threads and four filled by the copy engine — all with an atom step of
thirty-two bytes, a stride offset of 1,024 bytes, four atoms a panel, a panel
step of 16 KiB, and descriptor layout type 1. The leading offset is not
discriminating: 16, 32, 128, and 256 bytes all read.

**The engine-fed tile.** So the tile of [The geometry](#the-geometry) is written with both rings
moved by the copy engine and no thread staging them. The key ring stays in the
swizzled panel form and the score product reads it with the descriptor the
sweep names. The value ring arrives in the same form and one shared pass
transposes it into the interleaved tile the value product reads. A producer
warpgroup issues four copies a tile, waits their transaction barrier, and runs
the transposition; two consumer warpgroups issue the products and never wait
on a global load.

| Row | Rate | Share of the peak |
|---|---:|---:|
| The tile, dense | **381.0 TFLOP/s** | 38.5 percent |
| The tile, causal | 388.6 TFLOP/s | 39.3 percent |
| The tile, softmax off | 400.4 TFLOP/s | 40.5 percent |
| The staged flash tile of the same geometry | 215.1 TFLOP/s | 21.8 percent |
| The warp-specialized store-path tile | 115.8 TFLOP/s | 11.7 percent |

The check is exact on both masks: 0.000e+00 against the resident step, no bad
element of 16,384. So the swizzled key reading, the panel step, and the
transposition of a swizzled stage are all right together.

**That is the gate, and the copy path is no longer what holds it.** The tile
costs 2.9 microseconds a tile in a block. The copy-free chain of two
warpgroups costs 1.8 at 616.9 TFLOP/s, and the copies are asynchronous, so the
gap is the producer's own path: four instructions to issue, the transaction
wait, and the transposition of 32 KiB a stage. The next lever is inside that
path and not in the ring.

**The store order of the pass is a dead end, and the register file is why.**
The producer's thread pass writes 128 contiguous bytes a lane, so every lane's
run starts on a 128-byte boundary, which is one full bank sweep: a model of
the 32 banks reads 32 lanes on 4 banks, 32 cycles for the warp's 512 bytes,
against 4 cycles for the same 512 spread over all 32. The piece a lane writes
can be moved by the lane's own index, and that does spread them. It is also a
third slower:
**253.7 TFLOP/s against 380.6 dense, and 263.6 against 395.3 trimmed.** The
reason is in the build. A runtime piece index means the 8 rows that one lane
holds can no longer be registers indexed by compile-time constants, and the
rotated instantiations spill 208 bytes of stack against 136. So the pass keeps
its registers only while every index of it is a constant, the store order
cannot be had without the spill, and this experiment does not separate the
bank effect from it. The rows are the `store=rotated` rows of
`dev/kernels/wgmma_bench.cu` and the `attention_store_probe` entry of
[baselines.json](baselines.json). The rotated pass is exact against the
trimmed resident step on both masks, 0.000e+00 with no bad element of 16,384,
so the loss is the pass and not a wrong read.

**The warp instruction is slower here, measured.** One `ldmatrix.trans` reads
four core matrices and four stores a lane write those rows, so the pass trades
thirty-two permutes and sixteen sixteen-byte accesses a core matrix for one
load and four stores. It reads 327.4 TFLOP/s against the thread pass's 381.3
on the dense row, 321.2 against 389.4 on the causal one, and 383.2 against
402.2 with the softmax off: 14 to 18 percent slower. Both forms are checked
exactly on both masks, so the loss is the pass and not a wrong read. The
reason is the address arithmetic: every lane recomputes the panel, the chunk,
its swizzle, and four destination offsets, and that outweighs the accesses it
saves. The thread pass holds one core matrix of the tile in its own registers
and is a straight line, so it stays.

**The structural arrangement is slower too.** The pass can move to the
consumers: each of the two warpgroups then transposes half of a stage after
the barrier and before its own product, and the producer only issues copies.
That reads 312.6 TFLOP/s dense and 290.2 causal against the producer's 378.1
and 386.7, because the step then waits behind the pass and a barrier of the
block, where the producer's arrangement overlaps the pass with the step before
it. Its checks are exact on both masks, so the loss is the arrangement and not
a wrong read.

| Who runs the pass, and how | Dense | Causal |
|---|---:|---:|
| The producer warpgroup, one core matrix a thread | **378.1 TFLOP/s** | **386.7** |
| The producer warpgroup, `ldmatrix.trans` and four stores a lane | 326.1 | 319.2 |
| The consumers, half a stage each | 312.6 | 290.2 |

So the producer's thread pass is the fastest of the three arrangements, and
the tile's 2.9 microseconds a tile is that path. The two levers left are
outside it: the pair of decision H5 halves the engine's global read, which is
1.7 TB/s of the 6.578 and not the limit, and every CTA of a cluster would
still transpose its own stage; and the ring depth is closed by the shared
window, which spends 224 of the 227 KiB. A run of this source moves the three
rows by about one percent, which is the spread of the GPU.

**The H3 prototype.** The same binary now carries the warp-specialized block
of decision H3, and `--rows h3` states its rows. The producer is the first
warpgroup and it issues every copy. The consumers are the warpgroups after it
and they issue every product. A stage passes from one role to the other
through two `mbarrier` objects a stage, so neither role waits for the other
beyond the tile that is in flight, and `setmaxnreg` takes registers from the
producer and gives them to the consumers.

Thirty-two checks pass before any row is timed. They cover two producer
widths, one or two consumer warpgroups, a ring of two or three stages, both
masks, and two tile counts: one step, and enough steps for the ring to wrap
twice. Every check reads 0.000e+00 against the resident step of the same
operands, with no bad element of 8,192 or 16,384. So the barrier handoff, the
release wait, the stage offsets, the role boundary on a warpgroup edge, and
the register move are right.

The producer width is the one lever of the set. One warp stages with 32
threads, and one warpgroup stages with 128. Each row states the ring its own
block fills, and then the step that reads the ring. The ratio column is the
step rate over the ring rate times the arithmetic one staged byte buys.

| Producer threads | Consumers | Stages | Ring rate | Step rate | Share of the peak | Step over its ring |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 2 | 0.304 TB/s | 19.0 TFLOP/s | 1.9 percent | 0.97 |
| 32 | 2 | 2 | 0.306 TB/s | 37.2 TFLOP/s | 3.8 percent | 0.95 |
| 128 | 1 | 2 | 0.991 TB/s | 58.8 TFLOP/s | 6.0 percent | 0.93 |
| 128 | 2 | 2 | 0.991 TB/s | 113.2 TFLOP/s | 11.4 percent | 0.89 |
| 32 | 1 | 3 | 0.305 TB/s | 19.0 TFLOP/s | 1.9 percent | 0.97 |
| 32 | 2 | 3 | 0.305 TB/s | 37.3 TFLOP/s | 3.8 percent | 0.95 |
| 128 | 1 | 3 | 0.999 TB/s | 59.4 TFLOP/s | 6.0 percent | 0.93 |
| 128 | 2 | 3 | 1.000 TB/s | 115.8 TFLOP/s | 11.7 percent | 0.90 |

The causal boundary tile reads 112.0 to 114.6 TFLOP/s on the two-warpgroup
rows, which is 1.0 to 1.1 percent under the dense row, so the mask is still
free. The row with the softmax off reads 116.3 to 118.1, which is 2.0 to 2.7
percent over the chain, so the softmax is not in the limit either.

**The ring is the whole limit.** Each step row reaches 89 to 97 percent of the
ring rate its own block sustains, times the arithmetic one staged byte buys,
so the tile converts its copy path into rate and nothing else stands between
them. Two consumer warpgroups double the intensity and the row doubles with
it, and the time does not move: 37.1 to 39.3 ms a window at one consumer
against 38.4 to 40.5 at two. So the consumers are idle. In one block the ring
costs 8.7 microseconds a tile and the step 9.6, while one consumer warpgroup
needs 1.2 at the 456.9 TFLOP/s of the resident chain. So the interleave of
decision H4 is free, and it is worth nothing while the producer binds the
ring.

**The ring is a per-thread store path.** It costs 9.5 gigabytes a second a
thread at one warp and 7.8 at one warpgroup: 0.31 TB/s over 32 threads and
1.00 over 128, against 1.6 TB/s for the two warpgroups of the staged flash
tile. The two consumer warpgroups that make the tile worth having are
therefore paid for in the producer that must feed them, and a wider block is
not free either, because the register budget [the risks](#the-risks) records is already spent.
The staged flash tile of the same geometry reads 222.9 TFLOP/s, twice this
row, because its 256 threads stage the ring and issue the products and the
copies hide under the products.

So phase H3 is **reported and not promoted**. The gate reads 350 TFLOP/s and
the fastest row of the set reads 115.8. Warp specialization does not move a
copy path that costs a thread a sixteen-byte group, and the measurement is the
number behind the order the plan already states: decision H2b keeps its place
before H3, because only a copy path that one instruction issues, and not one
thread a sixteen-byte group, can be faster than the role that carries it.

Three runs of this source read 115.8, 116.2, and 117.1 TFLOP/s on the best
row, which is the spread of the GPU and not of the code.

**The trace gate was not run.** The image of the H100 leg holds Nsight Systems
and not Nsight Compute, so no row states the tensor pipe occupancy. The rate
gate settles the same question: a tile at 11.7 percent of the declared peak
cannot hold the tensor pipe above 60 percent.

**Two rows of the set are the register budget.** The 384-thread block holds
both roles at 168 registers a thread, which is the launch bound of that width,
and its consumer path spills 88 bytes a thread. The 256-thread block holds 224
and spills 56. Neither spill shows in a rate, because no row of this set is
bound by its consumers, and `setmaxnreg` is what lets the wider block launch
at all.

## The dispatch

Decisions H4 and H5 add a cluster of two to the predicate, so that one
multicast copy fills the key and value stage of both blocks. No such path has
landed: [batch the grouped-query heads into one
block](#batch-the-grouped-query-heads-into-one-block) is its plan, and the
dispatch must keep the single-CTA path because a cluster can refuse to form.

The path that has landed carries three conditions of its own.
`FusedAttentionHopperCovers` is the family's shape rule with
`head_dim == 128`, which is the tile's key width; `UseHopperAttention` adds
the device answers, which are compute capability 9.0 and a shared window of
224 KiB; and `NANOCHAT_ATTENTION_LIB` names an arm for a measurement, with
`cublas` stating the baseline at a shape the tile would take. The tile needs
no cluster, because a key tile of one block is no operand of a second block's,
so the cluster question of this section stays with decisions H5 and H4.

The two backward predicates stay one: a shape that the forward takes, the
backward takes. That is why the statistics layout stays as [the risks](#the-risks) require.

## The risks

- **The instruction is architecture conditional.** The file compiles at
  `sm_90a` only, so the default `//...` build and the emulation engine never
  compile or run it. The pattern of `attention_flash_absent.cc` keeps the other
  builds linking, and the gate is the GPU test of the H100 leg. The cubin a
  build holds names one generation, so `UseHopperAttention` asks for compute
  capability 9.0 exactly and every other GPU keeps the family: a launch of this
  module anywhere else would fail, and a fallback cannot fail.
- **Two kernels produce one statistic.** The family and the new path write the
  same two numbers per row, and the backward predicates cannot tell them apart.
  The layout of `AttentionStatsCount` therefore stays, and the two paths must
  agree in units and in scale.
- **A cluster can refuse to form.** A GPU that reports `sm_90` may answer false
  for a cluster of two, as a partitioned instance does. The dispatch asks the
  driver and falls back, rather than failing a launch.
- **The register budget is the whole budget.** Two 64-row accumulators and the
  probability operand leave no room, and one more stage of the key tile spills.
  `setmaxnreg` is what makes the two roles fit in one block. Measured on the H3
  rows: the 384-thread block holds both roles at 168 registers a thread, which
  is the launch bound of that width, and its consumer path spills 88 bytes a
  thread; the 256-thread block holds 224 and spills 56. So the budget is tight
  at the width the tile needs, and a wider block is not free.
- **The probe is an upper bound and not a forecast.** It issues products from a
  resident tile with no softmax and no global traffic. The softmax of a 128-key
tile is one vector pass over 16,384 values against two products of the same
size, so the tile cannot reach the probe's rate.
- **The value ring has no copy path, and that bounds the campaign.** [The forward tile](#the-forward-tile)
  sweeps 1,564 stagings, transpose bits, atom steps, and descriptor offsets, and
  one reads: the transposed staging with both bits clear. So the copies can never
  carry the value tile, and the mixed ring stays at the plain path's rate
  whichever copy engine feeds the key tile. A ring of 1.6 TB/s at the tile's 128
  FLOP a staged byte caps the tile at 205 TFLOP/s, and the two levers that move
  that figure are the intensity of decision H5 and a transposing pass that reads
  and writes shared memory instead of global memory.
- **The seam change is a frozen header.** Decision H6 moves four definition
  sites, one of which is another workstream's.
- **The emulation engine has a leg for addressing and none for time.**
  [Batch the grouped-query heads into one block](#batch-the-grouped-query-heads-into-one-block) of
  [emulation-engine.md](emulation-engine.md) maps the warpgroup product, the
  tiled copy, the `mbarrier` object, and the named barrier. So the CPU now
  checks the operand
  forms of [The forward tile](#the-forward-tile), the descriptor fields, and the staged regions. Every
  asynchronous step completes at the point of issue there, so a missing fence, a
  missing wait, and a transaction count stay unchecked. The probe of
  `dev/kernels/wgmma_bench.cu` states its instructions as inline assembly and
  not as calls to `backends/cuda/kernels/hopper_ops.cuh`. It therefore has no
  emulated leg until it is rewritten onto that header.

## The rate backlog

**State.** The shipped forward reads 71.9 TFLOP/s and the shipped backward
34.1, from the entry `attention_flash_ldmatrix` of
[baselines.json](baselines.json). The probe rows of the Hopper path read 395.6
on the engine path and 978.9 from a resident tile. So the GPU does not lose
the arithmetic of this family at the instruction. It loses it in the path that
stages the operands, and in the backward, which has no warpgroup tile.

The levers below are in the order of their return. Each states the row it
rests on, the gain that row supports, the cost of the change, and the
measurement that confirms it. A lever that a measurement already rejects is in
the closing table and is not repeated.

### The engine-fed warp-specialized tile

**Evidence.** `attention-flash:staged` of `attention_engine_probe` reads 395.6
TFLOP/s dense and 390.9 causal with the copy engine, two consumer warpgroups,
and the transposition pass in the producer. No other row of this GPU reaches
the H3 gate of 350 on a staged tile.

**Where it stands.** The tile is in
`backends/cuda/kernels/attention_hopper.cu`, and `attention_hopper.h` carries
the two questions the dispatch asks. It is promoted: the comparison of section
6 puts it ahead of the family on every production row by 1.56 to 1.98 times.

**What it reads.** `attention_bench` states the forward rows of the family on
the tile. The dense `d8_s512` row reads 0.0215 ms against the family's 0.0426,
the quarter-context window 0.0190 against 0.0297, the grouped-query shape
0.0210 against 0.0416, and `b4_s2048_h8_win512` 0.1138 against 0.2003. The
entry `attention_hopper` of [baselines.json](baselines.json) holds every row
of both runs and the commands that produced them.

**What it does not reach.** The H2 gate of 200 TFLOP/s, and neither does the
family at 50.5. [The floor of a block](#the-floor-of-a-block) states why the absolute figure is the wrong
question for this shape: a block of two key tiles is a floor of a block.

**Cost.** One `sm_90a`-only kernel, its absent-source twin, one dispatch
predicate, the device gate, and the rate report. The register budget is the
constraint in [the risks](#the-risks): 168 registers a thread at 384 threads, with a
120-byte per-thread load spill where the probe's own consumer spilled 88.

**Measure.** The command below, whose rows are the entry `attention_hopper`.

```bash
modal run tools/modal/app.py::gpu_job --name attention_bench --argv
'["--paths","tile","--json","--iters","50","--rounds","5","--warmup","10"]'
```

### Take the value transposition off the producer's path

**Evidence.** The producer's path is 2.9 microseconds a tile against 1.8 for
the copy-free chain, and it is the only term left in that row. The pass holds
because one of 1,594 value stagings reads, and it is the transposed staging.
The pass alone reads 1.710 TB/s against 2.448 for the copies alone, and a
serialized pass drops the tile to 155.9 TFLOP/s.

**Proposal.** Write the value tensor transposed in the global layout, so that
a tiled copy fills the transposed staging and no pass runs. The projection
already stores its output through shared memory, so the store order costs
little.

**Gain.** Up to 1.6 times the engine tile, because the change removes 1.1 of
the 2.9 microseconds.

**Cost.** A tensor layout that the value projection, the forward, and the
backward share. That is a change to a frozen contract, so the architect must
approve it first.

**Measure.** A `--rows flash` arm whose value ring the copy engine fills from
a transposed buffer.

### Add a second producer warpgroup

**Evidence.** The producer width decides the ring rate. `producer_threads=32`
reads 0.304 to 0.306 TB/s and `producer_threads=128` reads 0.991 to 1.0 TB/s.
The thread pass is the fastest of the three transposition arrangements, at
380.6 against 326.6 for `ldmatrix.trans` and 314.7 for the consumer pass.

**Proposal.** One producer warpgroup issues the key ring. A second issues the
value ring and runs its pass.

**Gain.** Up to 1.4 times the staged tile.

**Cost.** 128 more threads, and a register split that `setmaxnreg` must carry.
The register budget is already tight, so this arm may refuse at 384
threads.

**Measure.** The `attention-special` row family prices producer width already.
Add a `producer_warpgroups=2` arm to it.

### Take the softmax trim and nothing else

**Evidence.** `ex2.approx.ftz.f32` with the scale folded into the exponent
takes the fp32 pipe from 463 instructions a step to 203. The rows read 616.6
to 698.9 copy-free, 486.3 to 601.5 causal, and 380.5 to 395.6 on the engine
tile.

**Gain.** 4 percent on the engine tile and 13 to 24 percent copy-free.

**Rejected beside it.** The rescale guard reads 703.7 against 698.9, which is
inside the spread of the run. Do not take it.

### Batch the grouped-query heads into one block

**Evidence.** The grouped-query backward reads 5,499.6 GFLOP/s against
23,957.2 for the dense backward, so it is the worst row of the family. Four
query heads share one key-value head at the production shape, so one staged
tile serves four times the arithmetic and the global read does not move.

**State.** This is decision H5, and it is unstarted.

**Gain.** Up to 4 times on the grouped-query rows, which are the production
shape.

**Cost.** A cluster of two CTAs with multicast. A cluster can refuse to form,
so the dispatch must ask the driver and keep the single-CTA path.

### Give the backward the same tile

**Evidence.** The backward reads 34.1 TFLOP/s against the H5 gate of 150. It
also carries twice the arithmetic of the forward. Per unit of work it is the
most expensive item of one training step.

**State.** Phases H5 and H6 are the plan: the query gradient behind a
preprocess kernel, and the key and value gradients with no atomics and no
softmax backward launch. The seam change of [The seam change](#the-seam-change) has landed, and so has
the first half of H5: `FlashAttentionRowDotKernel` states `row_dot` from the
forward output in one pass over the query rows, and the family's query kernel
then walks its key tiles once. `NANOCHAT_ATTENTION_BWD=rowdot` names that form
and `attention_bench
--twin` times it beside the shipped one in a single run.

**What the first half reads.** One run of one binary on the H100 leg, at the
tighter protocol of 50 iterations and 5 rounds:

| Shape | Two passes, ms | Row dot, ms | Gain | Two passes, TFLOP/s | Row dot, TFLOP/s |
|---|---:|---:|---:|---:|---:|
| `d8_s512` | 0.1725 | 0.1473 | 1.171 | 25.0 | 29.2 |
| `d8_s512_win128` | 0.1061 | 0.0945 | 1.122 | 17.9 | 20.0 |
| `gqa_b2_t512_h8_kv2` | 0.3568 | 0.3281 | 1.087 | 6.0 | 6.6 |
| `b4_s2048_h8_win512` | 0.8425 | 0.6955 | 1.211 | 35.8 | 43.3 |

The device gate passes with both forms on every case of the flash kernel
[The dispatch](#the-dispatch), and the row-dot errors sit beside the two-pass ones: 0.0020 against
0.0015 on the query gradient of `window-d128-fwd-bwd`, and 0.0074 on the value
gradient of both.

**Why it is measured and not promoted.** `kRowDotPromoted` stays false for two
reasons. The phase gate reads 250 TFLOP/s and this row reads 43.3, so the gain
of the pass does not reach the gate on its own: the warpgroup tile of [the
engine-fed warp-specialized tile](#the-engine-fed-warp-specialized-tile) is
the rest of the phase, and the pass is the part of it that does not depend on
the tile. And the identity sums the same quantity in another order, from a
two-byte forward output, so promotion owes the two strict rows a run:
`//backends/cuda/kernels:sequence_oracle_gpu_test` at 1e-4 and
`//tests:oracle_test` at 1e-3, neither of which the switch reaches today.

**Gain.** The largest absolute step-time item, once the forward of [the
engine-fed warp-specialized tile](#the-engine-fed-warp-specialized-tile)
lands.

**Measure.** The backward row of `attention_benchmark`, against 150 TFLOP/s.

### Price narrow keys on the engine tile

**Evidence.** The narrow form was rejected on the store path, at 628.5 against
642.6 staged and 969.1 against 978.9 resident. That test does not apply to the
engine tile, where the shared window closes the ring depth at 224 of 227 KiB.

**Proposal.** Measure `m64n64k16` on the engine geometry. The narrow form
halves the key ring and the accumulator, which buys stages.

**Cost.** One more row in `dev/kernels/wgmma_bench.cu`. Nothing ships from it
until the row pays.

### Measured dead ends

Do not repeat any of these. Each one is a row of this GPU at the revision the
baselines entry names.

| Lever | Row | Result |
|---|---|---|
| Rotate the store order of the pass | `store=rotated` | 253.7 against 380.6, a third of the rate, from a 208-byte spill |
| Skip the output rescale | `guard=on` | 703.7 against 698.9, inside the spread |
| Deepen the store-path ring past four stages | `copy_depth` | 2.355 TB/s at four, 2.356 at five, 2.125 at two |
| Vary the store order of the interleaved form | `copies` | 2.29 to 2.43 TB/s, no timing difference |
| Raise the query rows of the narrow form past 512 | `shape` | refused by the 65,536-register file |
| Read the value operand with the transpose bit set | `value-operand` | four of six triples land, against six of six |

### The floor of a block

A block of this tile cannot finish faster than about thirteen microseconds,
and the production window gives a block two key tiles, so the floor is most of
what such a layer costs. The floor is a latency, not a rate: the ladder rows
of `attention_bench --shapes ladder` state it, and they are part of the report
so that a later session can check it again.

| Row | Key tiles of a block | ms |
|---|---:|---:|
| `floor_1tile` | 1 | 0.0127 |
| `floor_2tile_causal` | 2 | 0.0151 |
| `floor_2tile_window` | 2, both masked | 0.0183 |
| `ladder_t512_4tiles` | 4 | 0.0210 |
| `ladder_t1024_8tiles` | 8 | 0.0328 |
| `ladder_t2048_16tiles` | 16 | 0.0565 |

Above four tiles the ladder is a rate: 2.7 microseconds a tile at one wave.
Below four it is the floor, and a masked tile adds about three microseconds to
it.

**The rule the floor imposes.** A block's floor is the *serial* path of its
staging, and a pass that moves sixteen bits an access pays a memory latency an
element. Two such passes were the whole floor of this tile: the query stage
and the output store. Both now move sixteen bytes an access, one vector load
and one vector store an iteration, and the floor fell from 0.0308 to 0.0127
ms. So every staging and store path of this family states its access width,
and a new one is sixteen bytes or it is a defect.

**The other rows of the report are how the floor is separated from the rate.**
`floor_*` holds one wave and varies the key tiles of a block; `ladder_*` holds
one wave and raises the sequence, so a row that does not move with the tile
count states a floor; `grid_*` holds the shape and raises the block count, so
a row whose time rises with the waves states a cost of a block rather than of
the launch. A report that holds only the production rows cannot tell those
three apart, which is what [The rate backlog](#the-rate-backlog) asked of a later session.

## The backward tile

Phases H5 and H6 replace the two warp-level backward kernels of the flash
kernel with two warpgroup kernels, so that the backward stops costing eight
times the forward. This section is the plan of that work: what each kernel
owns, the geometry the register file allows, the products, the numerics, the
steps, and the rows that bound each risk. Nothing of it has landed except the
two prerequisites, the seam change of [The seam change](#the-seam-change) and the row-dot pass of [give
the backward the same tile](#give-the-backward-the-same-tile).

### What the plan is judged by

Section 6 states both gates on one row, and the benchmark times both kernels:

| Phase | Gate | The reading this section takes |
|---|---|---|
| H5 | the family test passes; the backward row reads 250 TFLOP/s | The row is the sum of the two directions, so H5 alone cannot pass it. H5 is judged on its own kernel's row, and H6 on the combined row |
| H6 | the family test passes; the backward row reads 300 TFLOP/s | As written |

Two things about a rate gate of this family need stating before the work
starts. First, [the floor of a block](#the-floor-of-a-block) bounds every tile
of this file: on a production shape a block owns two to sixteen key tiles, and
the best tile in the tree reads 152.1 TFLOP/s on the sixteen-tile ladder row,
against the 200 that [the phase record](#the-phase-record) asks of the forward. So a gate of 250 on the
combined row may be out of reach at a production shape, whatever the tile.
Second, the rule of [the phase record](#the-phase-record) already answers that: a phase that misses its
rate gate is reported and not promoted. H2 and H3 took that path.

### The two kernels

One kernel per direction, so no element is written twice and no atomic is
needed.

| Kernel | Products a pair | What it owns |
|---|---:|---|
| the query gradient | 3 | One query block. Writes `dq` once, in the layout the caller's query uses |
| the key and value gradient | 4 | One key block of one key-value head. Writes `dk` and `dv` once, and folds the query heads that read that key-value head into the same registers |

The family issues nine products a pair, of which the row-dot form of [give the
backward the same tile](#give-the-backward-the-same-tile) removes two. These
two kernels issue seven, in the accounting that states eight.

### The products, and the symmetry that makes them readable

The key and value kernel **computes the score transposed**. Its rows are keys
and its columns are queries, so the probability and the score gradient leave
its accumulators in the orientation the two gradient products need. The
consequence is that the whole backward needs no transposed operand, and the
transposed read the dead ends of [measured dead ends](#measured-dead-ends)
refuse never happens.

| Kernel | Product | A operand | B operand | Wrapper |
|---|---|---|---|---|
| query | `S = Q Kᵀ` | Q, shared | K, shared | `ScoreAtom<64>` |
| query | `dP = dO Vᵀ` | dO, shared | Vᵀ, staged transposed | `ScoreAtom<64>` |
| query | `dQ += dS K` | dS, registers | K, shared | `ValueAtom` |
| key and value | `Sᵀ = K Qᵀ` | K, shared | Q, shared | `ScoreAtom<64>` |
| key and value | `dPᵀ = V dOᵀ` | V, shared | dO, shared | `ScoreAtom<64>` |
| key and value | `dK += scale * dSᵀ Q` | dSᵀ, registers | Q, shared | `ValueAtom` |
| key and value | `dV += Pᵀ dO` | Pᵀ, registers | dO, shared | `ValueAtom` |

The query kernel's value ring is the one transposed staging, and the forward
tile already implements it: a raw ring the copy engine fills, and a
transposing pass in the producer. [Take the value transposition off the producer's path](#take-the-value-transposition-off-the-producers-path) prices that pass at 2.9
microseconds a tile against 1.8 for a plain copy.

### The geometry, and why the key tiles are narrow

The register file fixes the shapes. A consumer warpgroup is 128 threads, and
the forward's launch bound gives a consumer 224 registers at 384 threads.

| Kernel | Threads | Consumers | Owns | Score tile | Stages | Shared | Registers of tile |
|---|---:|---:|---|---:|---:|---:|---:|
| query gradient | 384 | 2 | 64 query rows each | 64 keys | 2 to 3 | 208 KiB | 144 |
| key and value | 256 | 1 | 64 key rows | 64 query rows | 3 to 4 | 144 KiB | 208 |

**The query kernel.** `S` at 64 by 64 is 32 registers, `dP` is 32, the `dS`
register operand is 16, and the `dQ` accumulator at 64 by 128 is 64. That is
144 of 224, which leaves the addresses, the statistics, and the loop state
inside the budget. At 128 keys `S` and `dP` would be 64 each, and the tiles
alone would take the whole budget.

**The key and value kernel.** `dK` at 64 by 128 is 64, `dV` is 64, `Sᵀ` at 64
by 64 is 32, `dPᵀ` is 32, and the two register operands are 16. That is 208 of
the 256 a block of one producer warpgroup and one consumer warpgroup allows,
which is why this kernel runs one consumer and not two.

**Shared memory.** The query kernel at three stages asks 208 KiB: Q 32 KiB and
dO 32 KiB resident for two consumers, a key ring of 16 KiB a stage, and a raw
and a transposed value ring of 16 KiB a stage each. The forward asks 224 KiB,
and the ceiling is 227 KiB.

[Price narrow keys on the engine tile](#price-narrow-keys-on-the-engine-tile) asks for the price of the narrow key form on the engine geometry.
This plan is the consumer that needs the answer: the backward cannot use 128
keys until the register file allows two score accumulators of that width.

### The row dot, the statistics, and the mask

The row dot comes from the pass of [give the backward the same
tile](#give-the-backward-the-same-tile), `dO . O` a query row, written once
before either kernel. The query kernel reads it a query row at a time. The key
and value kernel reads it a query **column** at a time, because its rows are
keys, so it stages three arrays of 64 floats for each query chunk: the row
dot, the row maximum in natural units, and the inverse sum. In the transposed
accumulator map the query is the column, so a per-column constant costs what
the forward's per-row constant costs: two registers a lane and one load.

The mask is `KeyAllowedDev` with the query from the column and the key from
the row, under the tile-level full visibility test the forward and the family
already use. Grouped-query attention needs no fold kernel: the key block loops
over the query heads that read its key-value head and accumulates into the
same `dK` and `dV` registers.

### The numerics

Two roundings decide the tolerance of the device test.

- **The score gradient is bf16**, as the register operand of the third and fourth
  products, which is what the family does.
- **The row dot is `dO . O`**, read from a two-byte forward output. The identity
  sums the same quantity in another order, so it differs from the family's
  `sum(P * dP)` by about one rounding of the output. The measured difference on
  the family's form is 0.0020 against 0.0015 on the query gradient of
  `window-d128-fwd-bwd`, inside the 3e-2 that `docs/testing.md` states for bf16.

So the device test compares against `seqref::AttentionBackward` at 3e-2, and
the two strict rows of 1e-4 and 1e-3 stay out of reach of this path until a
decision moves them. **Decision B1.** The tile either carries the row dot and
those two rows are re-measured against it, or the tile recomputes the dot in a
first pass and pays the two products of [give the backward the same
tile](#give-the-backward-the-same-tile) back.

### The steps

| Step | Change | Gate |
|---|---|---|
| B3 | The row-dot pass in its own device source, `attention_row_dot.cu` with one launcher and one scratch accessor. **Landed with the pass of [give the backward the same tile](#give-the-backward-the-same-tile)**: the pass was written in its own source, so no second copy was ever made | Every existing gate stays green, which `attention_check --tile hopper` confirms on the GPU |
| B4 | The prototype in `dev/kernels/`: the seven products of [the products, and the symmetry that makes them readable](#the-products-and-the-symmetry-that-makes-them-readable) as probe rows, over a staged key tile and a staged transposed value tile | The product-only geometry reads 500 TFLOP/s or more, which is what [the phase record](#the-phase-record) asked of the H1 prototype |
| B5 | `attention_hopper_backward.cu` with the query-gradient kernel, its predicate and stand-in, the device test, and the benchmark rows | The family test passes at 3e-2 on every case of the flash kernel [The dispatch](#the-dispatch); the query row is measured and reported |
| B6 | The key and value kernel in the same source, on the transposed-score formulation | The family test passes; the combined backward row is measured and reported |
| B7 | The dispatch default, this section, and the baselines entry | `tools/nanochat lint`, the CPU suite, the emulation gate, the GPU test, and `attention_bench` on the GPU |

B3 comes first because both kernels read the pass and the family's one-pass
form already depends on it, so a stable home removes a second copy before
there is one.

### The risks, and the row that bounds each

| Risk | The row that bounds it | The fallback |
|---|---|---|
| Register pressure in the key and value kernel | 208 of 256 registers of tile at one consumer | A 32-query chunk puts it at 168, at the cost of a narrower score product |
| The transposed value ring | The forward's own pass, 2.9 microseconds a tile | Two stages of 64-key tiles, or the output gradient as a register operand |
| The floor of a block | 102.7 to 152.1 TFLOP/s on the ladder rows of [the floor of a block](#the-floor-of-a-block) | Report and do not promote, as H2 and H3 did |
| Query traffic under grouped-query attention | Four query heads share one key head at the production shape | Measure the intensity before the fold: the staged query bytes grow by the group size |
| The row-dot identity | 0.0020 against 0.0015 at 3e-2 | Recompute the dot in a first pass |

The kill criterion is one sentence. If the combined backward row does not beat
the family's row on every production shape, the tile is reported and not
promoted, and the family keeps the backward.

## See also

- [attention.md](attention.md) — the family view and the three other paths.
- [performance.md](performance.md) — the measurement protocol.
- [performance-model.md](performance-model.md) — the bound that judges a tile.
- [precision.md](precision.md) — the fp32, bf16, and fp8 policies.
- [hosts.md](hosts.md#the-h100-node-run-book) — the memory margin and the node plan.
- [emulation-engine.md](emulation-engine.md) — the emulation engine limits.
