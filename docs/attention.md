# Attention

Attention has two forward paths and two backward paths. The forward is the
Hopper tile of [the Hopper path](#the-hopper-path) where the GPU and the
shape take it. Every other forward shape takes the batched cuBLAS
decomposition, which is also the baseline every measurement of the tile
compares against. The backward is the same tile's two warpgroup kernels,
`attention_hopper_bwd.cu`, where the tile covers the shape. Every other backward
shape takes the banded loop or the batched decomposition.

| Path | Covers | Engine |
|---|---|---|
| Hopper tile | a compute capability 9.0 GPU in a bf16 or fp8 build, head width 128, a one-sided window | warpgroups and the copy engine |
| fp32 tile | a windowed shape at head width 128, fp32 build | CUDA cores |
| cuBLAS | every other forward shape, a decode step, and the whole backward of an fp32 build | cuBLAS |
| Hopper backward | the same shape rule as the forward tile | tensor cores |

The predicate lives in `backends/cuda/kernels/attention_dispatch.h`. The two
tiles are `attention_hopper.cu` and `attention_hopper_bwd.cu`, and the fp32 tile
with the banded and dense backward is `attention.cu`. The measured rows are the
`attention_tile` and `attention_tile_bwd` entries of
[baselines.json](baselines.json).

Three designs in this document did not land. The bf16 `wmma` tile, the fused
forward of the flash kernel, and then that kernel's two backward kernels left
the tree, because a path of the Hopper tile replaces each of them on every shape
it covered. [The flash kernel](#the-flash-kernel) is a record. The table above
states what the tree runs today.

Read [profiling.md](profiling.md) for the measurement protocol and
[kernels.md](kernels.md) for the kernel inventory.

## The window saving

The cuBLAS path runs dense GEMMs and masks the result afterwards, so every
query-key pair costs time, even a masked pair. "Issued work" counts all dense
pairs. "Necessary work" counts only the visible ones. Their ratio is the mask
waste a tile removes.

| Case | Issued pairs | Necessary pairs | Issued / necessary |
|---|---|---|---|
| `d8_s512` full causal | 8,388,608 | 4,202,496 | 1.996 |
| `d8_s512` window 128 | 8,388,608 | 1,849,344 | 4.536 |
| GQA `B=2 T=512 H=8 KV=2` | 4,194,304 | 2,101,248 | 1.996 |
| `d8_s512` `SSSL` mean | 8,388,608 | 2,437,632 | 3.441 |
| head-dim sweep `d32` to `d256` | 131,072 | 66,048 | 1.984 |

The window 128 layer needs 44 percent of the full-causal work, and it issues
4.54 times its necessary work. Its measured time was the same as the full
layer's. That is the defect a fused tile fixes. The `SSSL`
pattern is three window layers to one full layer, so three quarters of the
production layers pay less in theory and the same in practice.

## The tensor-core decision

The promoted fp32 tile runs on the CUDA cores. A bf16 build moves every other
matrix multiply to the tensor cores, so the question is what happens to the
tile there.

### Why the fp32 tile loses in a bf16 build

Take the depth-24 shape: 24 layers, 12 heads, head width 128, sequence 2048,
`SSSL`.

| Path | Attention arithmetic per token | Engine rate | Time per token |
|---|---:|---:|---:|
| Fused windowed tile, fp32 | 0.396 GFLOP | 20 to 40 TFLOP/s | 9.9 to 19.8 microseconds |
| Dense cuBLAS, bf16 | 0.906 GFLOP | 791 TFLOP/s | 1.15 microseconds |
| Dense cuBLAS, fp8 | 0.906 GFLOP | 1,187 TFLOP/s | 0.76 microseconds |

The windowed tile does 2.29 times less arithmetic and still loses by a large
factor, because the engine rate decides it. The dense path pays for its speed
with memory traffic. At this shape one micro-batch of one layer moves about
6 GiB through the score and probability matrices, which is about 17 percent of
the step. [The bf16 tensor-core tile](#the-bf16-tensor-core-tile) removes that
traffic instead of racing it.

### The three options

| Option | What it does | Off-GPU verifiable |
|---|---|---|
| A. Tensor-core tile | Rewrite the tile with `mma` or `wgmma` | No, without a new emulator feature |
| B. Retire the tile | Send the windowed forward to cuBLAS in the non-fp32 builds | Yes |
| C. Keep the fp32 tile | No change | Yes |

The decision was **option B first, then option A behind a measurement gate**.
Option B removes code and needs no new kernel: a non-fp32 build sends the
windowed forward to the cuBLAS path, which already exists and already runs at
the bf16 rate. Option C stays in the fp32 build, where the promoted tile wins.
Option A is [the bf16 tensor-core tile](#the-bf16-tensor-core-tile), and its
gate passed.

### The fp8 operands

The fp8 build needs no separate attention kernel: the two products become
scaled fp8 GEMMs through the seam from [precision.md](precision.md).

| Tensor | Build | Reason |
|---|---|---|
| `q`, `k`, `v` operands | E4M3 | Input to the products |
| Scores | fp32 | The softmax needs the range |
| Probability matrix | E4M3, or the compute type | Input to the value product |
| Output accumulator | fp32 | The accumulation spans every key tile |
| Row maximum, row sum, statistics | fp32 | A reduction with an exponential |

Use one scale per tensor for a saved probability matrix. Do not reuse the
score scale, because the exponential changes the range.

### The invariants

1. The row maximum, the row sum, and the saved statistics are fp32.
2. The output accumulator is fp32.
3. The causal and window mask is exact. A skipped tile must be provably
   invisible to every query row in the block.
4. The dispatch predicate stays narrow and tested.
5. The kernel seam holds no vendor type.
6. The fp32 build keeps the promoted tile, because it wins there.
7. Every new tile has a gate with a measured number.

## The bf16 tensor-core tile

**This tile is a record.** The tile left the tree when the tile of [the Hopper
path](#the-hopper-path) was promoted. That tile replaces it on every shape
it covered, and a shape the tile refuses is cheaper batched. The code, its
target, and its device case are gone. The reasoning and the measurements stay,
because [the flash kernel](#the-flash-kernel) and [the Hopper
path](#the-hopper-path) both argue against them.

The bf16 tile runs the windowed forward on a GPU with
tensor cores, and the dense cuBLAS forward keeps every other shape.

### Why the dense path loses on Hopper

On Hopper the dense bf16 forward is memory bound, not compute bound. At the
depth-24 shape, batch 16, and sequence 2048:

| Value | Dense bf16 cuBLAS | Fused bf16 tile, window 512 |
|---|---:|---:|
| Arithmetic per token per layer | 12.6 MFLOP | 5.7 MFLOP |
| Traffic per token per layer | about 196 KB | about 55 KB |
| Arithmetic intensity | about 64 flop/byte | about 104 flop/byte |

The Hopper ridge point is 989 TFLOP/s over 3.35 TB/s, which is 295 flop/byte.
The dense path sits below the ridge, so the device rate does not help it. The
tile sits above the dense path's intensity, so it converts more of the rate
into time.

Two further wins follow. The dense forward asks `CachedBuffer(0, 3 * matrix)`
for its score, its probability, and its gradient scratch, which at this shape
is 4.50 GiB in bf16. The tile asks for none, and [the H100 run
book](h100-run-book.md#the-memory-plan) records a bf16 margin of about 1 GiB at
batch 16, so the removal is a batch-size win as well as a time win. Second,
the tile reads the model layout, so three transposes leave the path.

### Precision: H100 already runs bf16

| Place | Fact |
|---|---|
| `.bazelrc` `build:hopper` | `sm_90`, `precision=bf16`, `backend=cuda` |
| `tools/modal/app.py`, the `H100` leg | GPU `H100`, architecture `sm_90`, precision `bf16` |
| [precision.md](precision.md) [Policy per target](precision.md#policy-per-target) | Ampere and newer compute in bf16 |
| the H100 node in [hosts.md](hosts.md) | the node runs the demo chain at bf16 |

The tile adds no precision work. It adds one consumer of the bf16 build, and
two rules keep that honest:

1. The tile's source is compiled only by the CUDA compiler in a bf16 or fp8
   build, because the build selects it
   (`backends/cuda/kernels/BUILD.bazel`). An fp32 build links the stand-in, which
   answers false and launches nothing, so it cannot stage a four-byte element
   into a two-byte tile. The fp32 tile in `attention.cu` is the only fp32 path.
2. The dispatch reads `Caps::has_tensor_cores` at run time, so a bf16 build on a
   GPU without tensor cores keeps cuBLAS.

### The tile

#### Schedule

| Item | Value | Reason |
|---|---|---|
| Query rows per block, `Br` | 64 | Four warps, one warp per 16 rows |
| Key rows per tile, `Bc` | 64 | Four 16-key sub-tiles |
| Threads | 128 | One warp per 16 query rows |
| Grid | `(ceil(seq / Br), heads, batch)` | The index scheme of the fp32 tile |
| Resident blocks | 2 per streaming multiprocessor | 225,280 bytes of the 232,448 available |

#### Microkernel

The microkernel uses the `wmma` interface with 16 by 16 by 16 bf16 fragments
and fp32 accumulators. It is the first tensor-core code in the tree. The
fragment layout of `wmma` is not a contract the kernel writes against, so a
layout mistake cannot reach the mask arithmetic. Neither product needs a
shared transpose: the key tile is staged as `[key][dim]`, which is the
column-major form of a `[dim][key]` operand. The value tile is staged the same
way and reads as a row-major operand.

A later revision can replace `wmma` with hand-written `mma.sync` fragments.
That revision removes the score scratch tile of [the score scratch
tile](#the-score-scratch-tile), because the documented fragment layout then
gives each element its row.

#### Shared memory

At `head_dim` 128 and `Br = Bc = 64`: the row stride is 136 elements, which is
the head width plus eight for bank padding.

| Buffer | Bytes | Lifetime |
|---|---:|---|
| Query tile, 64 by 136 | 17,408 | Whole block |
| Key tile, 2 stages of 64 by 136 | 34,816 | Double buffered |
| Value tile, 2 stages of 64 by 136 | 34,816 | Double buffered |
| Probability tile, 4 warps of 16 by 72 | 9,216 | One key tile |
| Score scratch, 4 warps of 16 by 64 fp32 | 16,384 | One key tile |
| Total | 112,640 | |

The request exceeds the 48 KB default, so the launcher calls
`cudaFuncSetAttribute` once for the opt-in limit. `//tests:cuda_sim_test`
fails a launch above 48 KB without that call, so the emulator catches the
omission.

#### The score scratch tile

The `wmma` accumulator layout is not part of its interface, so a kernel cannot
read the row of one accumulator element. The tile stores its four score
fragments into a per-warp scratch tile of 16 rows by 64 columns in fp32, then
processes one row per two lanes. The shared traffic is about 4.6 KB per token
per layer, which is 1.9 nanoseconds of the aggregate shared bandwidth of the
device.

The measured run puts the tile at 22.7 TFLOP/s, which is 2.3
percent of the bf16 peak. The tile is therefore at neither the memory bound
nor the tensor-core roof. Three likely limiters are four warps per block, one
dependent accumulation chain per key sub-tile, and the scratch round trip. The
`mma.sync` revision of [microkernel](#microkernel) removes the first two.

#### The key tile loop

For each visible key tile, in this order:

1. **Stage.** Copy the next key and value tile into the free pipeline stage
   before waiting for the current one, so the copy overlaps the arithmetic.
2. **Skip.** The visible key tiles are one contiguous range: the left window
   bounds it from below, and causality or the right window bounds it from above.
   The block drops a run of leading tiles and a run of trailing tiles, and it
   tests nothing inside the range.
3. **Score.** `S = scale * Q Kᵀ` as four sub-tiles of 16 keys, each over eight
   steps of the head dimension.
4. **Mask.** Apply `KeyAllowedDev` to every stored score and write `-inf` to a
   hidden pair. The mask runs on the scratch tile, so it sees the true row and
   column of every element.
5. **Online softmax.** Per row, in fp32: the tile maximum, then
   `alpha = exp(previous - updated)`, then `p = exp(s - updated)`, then the
   running sum.
6. **Rescale.** Multiply the output accumulator by `alpha`. The alpha of each
   row is published into a 16 by 16 tile and loaded as an accumulator fragment,
   so the element-wise product needs no layout knowledge.
7. **Round.** Store `p` as bf16 into the probability tile. This is the one new
   rounding step against the fp32 tile, and it matches the shipped cuBLAS path,
   whose scratch buffer already holds the compute type.
8. **Value product.** `O += P V` as eight sub-tiles of 16 head elements per
   sixteen keys.

#### Epilogue

The output accumulator of each warp is its own 16 query rows. The epilogue
writes a zero row and the pair `(0, 0)` when the row sum is zero, which is the
empty-window contract of the reference. Otherwise it writes `O / row_sum` as
bf16, and writes `(row_max, row_sum)` as fp32 to the statistics. The layout
stays `[batch, heads, seq, 2]` from `AttentionStatsCount`, because the
backward reads it.

#### Numerics

| Value | Type |
|---|---|
| `q`, `k`, `v`, probability tile | bf16 |
| Score and output accumulators | fp32 |
| Row maximum, row sum, `alpha` | fp32 |
| Statistics | fp32 |
| The exponential | `expf` |

The accuracy target is the bf16 target of [testing.md](testing.md), which is
1e-2 relative. The strict 1e-5 tolerance belongs to the fp32 build and does not
move.

### Dispatch

`attention_dispatch.h` holds the two shape predicates, and `attention.cu`
holds the branch order.

```c
bool FusedAttentionFp32Covers(const AttentionParams& p);
bool FusedAttentionBf16Covers(const AttentionParams& p, bool tensor_cores);
```

The fp32 predicate is the one that `attention_dispatch.h` states for the fp32
tile. The bf16 predicate adds the bf16 build,
a device with tensor cores, the window, and head width 128. Both keep
`!p.q_head_major`, because the tiles read the model stream. The header is
host-only, so `attention_test.cc` includes it and checks the same conditions
without a GPU.

`AttentionForward` selects the tile of [the Hopper path](#the-hopper-path),
then the fp32 tile, then cuBLAS. The seam keeps its two entries, and
`include/nanochat/kernels.h` stays byte for byte.

```bash
# The attention gate, covering both head widths of the predicate.
modal run tools/modal/app.py::gpu_job --name attention_check

# The benchmark rows of the log entry.
modal run tools/modal/app.py::gpu_job --name attention_bench --argv
'["--json"]'
```

Both jobs run the binary from the image's own build, so every number belongs to
the library that image built. The image sets `NANOCHAT_SANDBOX_BACKEND=none`, so
the T1 profile is a marker and the binary runs in place.

The benchmark also reports the dense path on the same shape: a head-major query
keeps the batched path, so one run measures both branches at one shape in one
build. That twin is marginally favoured, because it skips the query transpose.
The rows land in the `attention_bf16` entry of [baselines.json](baselines.json).

## The flash kernel

**This kernel is a record.** Its forward left the tree with the Hopper tile's
promotion, and its two backward kernels left it when the tile's warpgroup pair
replaced them. Nothing in the tree compiles this design: `attention_flash.cu`,
`FusedAttentionFlashCovers`, and the `NANOCHAT_ATTENTION_BWD` knob are gone. The
section stays because it is the argument the tile's two kernels answer, and
because the rows it measured are the baselines those kernels are compared
against.

The bf16 tile fuses the windowed forward. The tree still spends at least 52
milliseconds of attention in one step of the production shape. Two causes
remain. The bf16 tile covers neither the backward nor the head-major query that
the fused `qk_prep` writes, and the tile reaches 22.7 TFLOP/s, which is 2.3
percent of the peak. The flash kernel designs one kernel for both passes, in the
layouts that the model already holds.

### The measured defect

One traced base step of the earlier throughput shape, now retired, from
`profiles/pgo-big/base-h100/iter-02/before/trace/`: 20 layers, hidden 1280, ten
query heads over five key-value heads, head width 128, sequence 1024, the `SSL`
window, batch 16, and 16,384 tokens per step. The numbers in this section
describe that historical shape and not the medium anchor.

| Work | Launches per step | Milliseconds per step |
|---|---:|---:|
| Softmax, forward | 20 | 10.84 |
| Softmax, backward | 59 | 12.28 |
| Head transposes, both passes | 220 | 9.93 |
| `qk_prep`, both passes | 80 | 11.65 |
| The four products, dense or banded | inside the GEMM row | not split |
| **The bound for the whole kernel** | — | **3.18** |

The softmax forward runs once per layer, so no layer takes the fused bf16 tile.
`QueryIsHeadMajor` in `src/graph/ops.cc` sets `q_head_major` when the fused `qk_prep`
is registered, and both dispatch predicates require `!q_head_major`. The two
fused overrides are therefore exclusive. The tree keeps the cheaper one by
accident: `qk_prep` saves 11.65 ms, and the dense attention pays 33.1 ms of
softmax and transpose passes that a fused tile would not issue.

The dense forward issues 1.72 TFLOP per step at this shape. That is 1.95 times
the arithmetic the counter table counts, because a masked pair costs the same
as a visible one. The backward has no fused path: the dense forward and the
banded backward stage or write eleven head-major buffers on every layer, which
is the 220 transpose launches.

### The decisions

| # | Decision | Reason |
|---|---|---|
| F1 | One kernel for both passes | The softmax passes and the transposes serve only the cuBLAS decomposition |
| F2 | Accept the head-major query, and keep the stream layout for k, v, out, dk and dv | The fused `qk_prep` already writes the query head-major, and one head's query rows are contiguous in that layout |
| F3 | `mma.sync` m16n8k16 with fp32 accumulators, not `wmma` | The `wmma` fragment layout hides the row of a score element, which forces the fp32 scratch tile of the bf16 tile, [The score scratch tile](#the-score-scratch-tile), and 22.7 TFLOP/s |
| F4 | Keep the probability operand in registers between the two products | Two adjacent 16 by 8 accumulators are the 16 by 16 A operand of the value product, so the scratch round trip leaves |
| F5 | Two backward kernels, and no atomics | dQ is written once per query row, and dK with dV once per key row, so two runs agree bit for bit |
| F6 | Recompute the score and the probability from the saved statistics | Two extra products per pair, against the score and probability matrices that the banded loop reads and writes |
| F7 | Scores, statistics and accumulators in fp32; the probability operand in the compute type | The invariants of the tensor-core decision, [The invariants](#the-invariants) do not move |
| F8 | No seam change before the `qk_prep` fold | `AttentionParams` already carries the scale, the window, `kv_len`, `stats_row_stride` and `q_head_major` |

### The forward tile

#### The flash-kernel schedule

| Item | Value | Reason |
|---|---|---|
| Query rows, `Br` | 128 | Eight warps, one 16-row fragment set per warp |
| Key rows, `Bc` | 64 | Four 16-key sub-tiles per product |
| Threads | 256 | Eight warps |
| Grid | `(ceil(seq / Br), heads, batch)` | Each block owns its own output rows |
| Blocks per streaming multiprocessor | 1 | 120 KiB of shared memory, and about 120 registers per thread |
| Key and value stages | 2 | The copy of the next tile overlaps the arithmetic of the current one |

#### The flash-kernel shared memory

The row stride is the head width plus eight elements, which is 272 bytes and a
multiple of sixteen.

| Buffer | Bytes | Lifetime |
|---|---:|---|
| Query tile, 128 by 136 | 34,816 | Whole block |
| Key tile, 2 stages of 64 by 136 | 34,816 | Double buffered |
| Value tile, 2 stages of 64 by 136 | 34,816 | Double buffered |
| Total | 104,448 | |

Decision F4 keeps the probability operand in registers, so the probability
free. At head width 64 the same three buffers read 55,296 bytes.

The request exceeds the 48 KiB default, so the launcher calls
`cudaFuncSetAttribute` once for the opt-in limit. `//tests:cuda_sim_test` fails
a launch above 48 KiB without that call.

#### The microkernel

One instruction serves both products: `mma.sync.aligned.m16n8k16` with bf16
operands and an fp32 accumulator. Each warp owns 16 query rows and the whole
128-column output accumulator of those rows.

The score accumulator of a warp is a 16 by 64 tile in eight `m16n8` fragments.
A row of that tile spans four lanes of a quad, so the row maximum, the row sum
and the rescale factor need a shuffle over four lanes and no shared memory.
That is the whole difference against the bf16 tile, [The score scratch tile](#the-score-scratch-tile): the tile reads and
writes the row of a score in registers, so the fp32 scratch tile of 16,384
bytes leaves the kernel.

The probability operand of the value product is the same eight fragments,
rounded to bf16 in registers. Two adjacent 16 by 8 fragments hold the 16 by 16 A
operand, and the B operand is the staged value tile.

Both products read their operands with `ldmatrix`, as the reference kernel does
(`SmemCopyAtom` of its `kernel_traits.h`). One `ldmatrix.x4` fills the four
registers of the query operand, and one fills two key fragments or two
value fragments. The value product needs the transpose form, because its `k`
dimension is the key index and the staged value row is not: `ldmatrix.x4.trans`
transposes the eight-row segments it reads, so the value tile stays in the
`[key][dim]` layout of the staging copy and no second staging pass exists. The
padding of eight elements in a staged row is the only layout requirement: it
keeps every segment aligned to sixteen bytes, and it puts the eight rows of one
matrix on distinct banks, so no swizzle is needed.

#### The flash-kernel key tile loop

The loop is the one of the bf16 tile, [the key tile loop](#the-key-tile-loop), with three changes.

1. **Layout.** The query tile reads `[batch, heads, seq, dim]` when
   `q_head_major` is set, and `[batch, seq, heads, dim]` otherwise. One index
   function serves both, so the predicate no longer rejects a caller.
2. **Mask.** `KeyAllowedDev` runs on the accumulator fragment, so a tile that
   is wholly visible skips the mask. A window of `-1` is the full causal case,
   which now takes the same path.
3. **Reduce.** The row maximum and the row sum are warp quads, not lanes of a
   shared tile. The statistics are written once, by the lane that holds the
   row, in the layout of `AttentionStatsCount`.

A block issues `(window + Br) / window` of the necessary arithmetic at the
production shape, which is 1.25 for a window of 512.

#### The fp8 operand

The fp8 build keeps the bf16 probability operand of a bf16 build, because the
kernel rounds `P` in registers to the compute type and the compute type of an
fp8 build is bf16. The scores stay fp32 and the accumulator stays fp32. The
per-row E4M3 scale of the tensor-core decision, [The fp8 operands](#the-fp8-operands) is not landed, and it is a later change
to the one packing step.

### The backward

Two kernels, one per direction, so no element is written twice.

#### The query kernel

One block per `(query block, head, batch)`. It loops over the visible key tiles
and recomputes the score, because the forward keeps no probability matrix. The
saved statistics give the row maximum and the row sum, so `P` is exact in one
step.

`row_dot` is the one value a single pass cannot produce, because it sums over
every key of the row. The kernel therefore makes two passes over the same
visible tiles, and each pass stages its tiles again:

1. **Pass 0.** `S = scale * Q K^T`, masked by `KeyAllowedDev`, then
   `P = exp(S - row_max) / row_sum`, then `dP = dO V^T`, then
   `row_dot = sum(P * dP)` per query row, a quad reduction. The lane that owns
the row writes `row_dot` where the key and value kernel reads it.
2. **Pass 1.** The same score, probability and output-gradient products, then
   `dS = P * (dP - row_dot)` in registers, then `dQ += scale * dS K`, in fp32
   across the key tiles and written once.

Two properties hold the cost of the second pass down. Pass 0 writes no
gradient, so it needs no accumulator beyond `row_dot`. And the identity
`row_dot = dO . O` removes the pass completely. The seam carries the forward
output, so one element-wise pass states the dot and the query kernel walks its
key tiles once; `NANOCHAT_ATTENTION_BWD=rowdot` takes that form, and
`attention_bench --twin` times both in one run. It reads 1.17 times the two-pass
backward at `d8_s512` and 1.21 times at `b4_s2048_h8_win512`. [The seam
change](#the-seam-change) states why that form is measured and not promoted.

#### The key and value kernel

One block per `(key block, key-value head, batch)`. It owns 128 key rows, one
16-row fragment set per warp, and it loops over the query tiles whose window
contains the key block, staging 32 query rows at a time. The block recomputes
the score again.

1. **Score and probability.** The same two steps, for each query tile in the
   window.
2. **Output gradient product.** `dP = dO V^T`, for the same tile.
3. **Score gradient.** `dS = P * (dP - row_dot)`, per query row.
4. **Key gradient.** `dK += scale * dS^T Q`, in fp32 across the query tiles.
5. **Value gradient.** `dV += P^T dO`, in fp32 across the query tiles.

Grouped-query attention needs no fold kernel. The block owns one key-value head
and loops over the query heads that read it, which is two at the production
shape. The two heads accumulate into the same fp32 registers.

#### Shared memory of the flash kernel

The query kernel, at head width 128:

| Buffer | Bytes |
|---|---:|
| Query tile, 128 by 136 | 34,816 |
| Output gradient tile, 128 by 136 | 34,816 |
| Key tile, 2 stages | 34,816 |
| Value tile, 2 stages | 34,816 |
| Total | 139,264 |

The key and value kernel, at the same width:

| Buffer | Bytes |
|---|---:|
| Key tile, 128 by 136 | 34,816 |
| Value tile, 128 by 136 | 34,816 |
| Query tile, 32 by 136 | 8,704 |
| Output gradient tile, 32 by 136 | 8,704 |
| Row maximum, inverse sum, row dot, 3 by 32 fp32 | 384 |
| Total | 87,424 |

The score gradient needs no tile. It lives in the accumulator fragments of the
step that produces it, and the row dot reads it there. The query kernel's
139,264 bytes is the flash kernel's high-water mark, and the device gate
compares it with the opt-in limit, so a GPU whose limit is below it keeps
cuBLAS.

#### The arithmetic cost

The flash kernel issues nine products per query and key pair: five in the query
kernel, which is two in pass 0 and three in pass 1, and four in the key and
value kernel. The banded loop issues five, and the counter table counts four.
The backward row therefore gains an issued-work ratio of 2.25 in the report of
[roofline.md](roofline.md) [The work-ratio check](roofline.md#the-work-ratio-check), and the design states
that number rather than hiding it.

One product per pair is 0.433 TFLOP of this step, so the four products the
kernel issues over the shipped banded loop are 1.7 TFLOP, which is 1.7 ms at
the declared peak. It buys the removal of the score and probability traffic,
which is 0.94 GiB of scratch at this shape, and the 9.93 ms of transposes. The
two passes of [The query kernel](#the-query-kernel) are half of that extra work,
and the seam change they wait on is what retires it.

### The flash-kernel dispatch

One predicate replaces the two of `attention_dispatch.h` for a bf16 build.

```c
bool FusedAttentionFlashCovers(const AttentionParams& p, bool tensor_cores) {
  const int width = p.head_dim;
  return kComputeIsBf16 && tensor_cores && (width == 64 || width == 128) &&
         p.window_right == 0 && p.kv_len <= p.seq;
}
```

Three conditions change against the bf16 tile, [Dispatch](#dispatch).

1. The head-major query is accepted, because F2 reads it.
2. A full-causal layer is accepted, because the tile keeps the window in the
   mask.
3. A decode step keeps cuBLAS, because `kv_len > seq` needs the cache path and
   a different tile split.

`attention.cu` selects the Hopper tile of [the Hopper
path](#the-hopper-path) first, then the fp32 tile, then cuBLAS. The tile's
backward predicate selects the backward, ahead of the banded loop. The seam
keeps its two entries and its version.

The predicate reads both query layouts, so a bf16 build sends every windowed
and full-causal head-width-64 or head-width-128 backward to the flash kernel,
and the banded loop keeps the rest. The `*_cublas` rows of `attention_benchmark`
name the baseline arm, so they measure the dense path, which reads its head-major
query without a transpose. The dense comparison is the `attention_bf16` entry
of [baselines.json](baselines.json), and [The flash kernel](#the-flash-kernel)
reads both entries.

### The three changes, and the rate each one reached

The forward tile came first, with both query layouts and the full-causal case,
and its production row reached 47.3 TFLOP/s. The two backward kernels came
second, and the production backward reached 27.3 TFLOP/s. The third change
folds `qk_prep` into the tile, and it has no rate, because it has not landed:
`include/nanochat/kernels.h` `AttentionParams` carries no `cos`, no `sin`, and
no `rms_eps`. The 11.65 ms it would remove is a projection.

Each change lands behind its own gate. The forward tile clears the attention
gate at the bf16 tolerance of [testing.md](testing.md). The two backward kernels
clear that test and a trace with no softmax pass and no attention transpose
launch. The `qk_prep` fold has not landed, so its gate waits on the seam change
that carries `cos`, `sin`, and `rms_eps` in `AttentionParams`; that gate is a
loss trace inside the measured noise floor of 9.1e-4 over 200 steps. A change
that misses its rate gate is reported and not promoted. The rate a change must
reach and the rate it read are both rows of
[baselines.json](baselines.json). The measurement is one base stage of the
medium anchor profile through `tools/modal/app.py::measure_stage`, at the protocol of
[profiling.md](profiling.md) [Baselines](profiling.md#baselines).

The two revisions after those readings moved the rate and changed no gate. The
ldmatrix revision put the production forward at 71.9 TFLOP/s and the backward
at 34.1, and the flush exponential put them at 74.3 and 34.8.

The step projection is linear in the flash kernel's time. At 25 ms for the
flash kernel the step reads 182 ms, which is a Model FLOPs Utilization of 23.4
percent against the 20.5 percent of the trace. Folding `qk_prep` into the tile
removes a further 11.65 ms and reads 170 ms, which is 25.1 percent.

### The flash-kernel results

One run of one binary: NVIDIA H100 80GB HBM3, `sm_90`, bf16, through the two
GPU jobs `attention_check` and `attention_bench`. Every measured row is in the
`attention_flash` entry of [baselines.json](baselines.json).

**The correctness gate passed.** The attention gate holds the bf16 tolerance of
[testing.md](testing.md), which is 3e-2 relative, on both passes. The case list
adds a two-block windowed case, a full-causal case, a head-major case, and head
width 64. The largest error of the two-block case is 0.0031 on the output,
0.0013 on the query gradient, and 0.0060 on the value gradient.

**The step gate of the backward kernels was not measured.** It needs one base stage of the
medium anchor profile through `measure_stage`, and only the flash kernel was timed.

**Both rate gates missed.** The production row is `b4_s2048_h8_win512`.

| Row | Flash kernel | The bf16 tile path | Ratio | Gate | Verdict |
|---|---:|---:|---:|---:|---|
| Forward, production | 47.3 TFLOP/s | 22.7 TFLOP/s | 2.08 | 200 | miss |
| Backward, production | 27.3 TFLOP/s | 31.0 TFLOP/s | 0.88 | 150 | miss |
| Forward, `d8_s512_win128` | 22.9 TFLOP/s | 14.7 TFLOP/s | 1.56 | — | — |
| Backward, `d8_s512_win128` | 14.1 TFLOP/s | 7.8 TFLOP/s | 1.82 | — | — |
| Forward, `d8_s512` full causal | 0.0684 ms | 0.1048 ms | 1.53 | — | — |
| Backward, `d8_s512` full causal | 0.2275 ms | 0.1865 ms | 0.82 | — | — |

The forward wins on every row, and by 1.53 to 2.66 times. The backward wins on
every windowed row, by 1.32 to 1.82 times, and loses on the two full-causal
rows, where the banded loop issued five products to the flash kernel's nine.
Grouped query is the weakest backward row, at 4.24 TFLOP/s.

**The tile is bound by its own efficiency.** The forward issues 1.25 times the
necessary arithmetic at a window of 512, so 47.3 TFLOP/s of necessary work is
59 TFLOP/s of issued work, which is 6 percent of the bf16 peak. A block issues
9,216 `mma` instructions, so the instruction roof of one block is about
4.7 microseconds and the measurement is about four times that. The three
candidates are the softmax exponential, which is one `expf` per score element,
the scalar shared-memory loaders, which issue two to four loads per `mma`, and
the one resident block per multiprocessor. A profile decides between them, and
none of the three is a change to the flash kernel's structure.

**The judgment at the time was to keep it.** [The three changes](#the-three-changes-and-the-rate-each-one-reached)
states that a change which misses its rate gate is reported and not promoted,
and the forward and the backward were both under the rate their gate named. The
kernel was selected in a bf16 build, so the tree ran it then. Two figures argued
for that selection: the forward was faster on every row, and the kernel removed
the softmax passes and the 220 transpose launches of the traced step. Two argued
against it: the forward reached 4.8 percent of the peak, and the full-causal
backward was slower than the banded loop it replaced. The Hopper tile's two
kernels answer both figures, and they are what the tree runs now.

### Risks

- **The fragment map is a hardware layout.** F4 relies on the `m16n8`
  accumulator of one instruction being the `m16k16` A operand of another. That
  holds on `sm_80` and newer and is a documented layout, but a GPU below
  `sm_80` keeps cuBLAS, and the predicate says so.
- **One block per streaming multiprocessor is a bet.** The register budget
  decides it. A miss at 120 registers per thread costs the launch, so `Br` of
  64 is the fallback and it needs no other change.
- **The extra products are not free on every shape.** At a short sequence the
  dense path is not memory bound, and a 2.25 work ratio loses. The predicate
  keeps a sequence floor, which the forward tile's first measurement sets.
- **Two kernels read the forward statistics.** A wrong `stats_row_stride` or a
  wrong query offset is silent, and it scales one row by the wrong sum. The
  attention gate covers a windowed case at a block boundary for that reason.
- **A shared-memory region that overlaps its neighbour is silent.** The three
  buffers of the key and value kernel are sized by one template each, and an
  offset that names the wrong one moves a staged tile onto its neighbour
  without a compile error. The attention gate is what caught an overlap of that
  kind, so a new buffer joins the size expression and the offset expression in
  one change.
- **This design does not touch the GEMM, the optimizer, or the launch count.**
  Those are the larger terms of the step, and
  [roofline.md](roofline.md) [The split at the throughput shape](roofline.md#the-split-at-the-throughput-shape) states the share of
  each.

### Alignment with the reference kernel

The reference is the Ampere path of flash-attention (`csrc/flash_attn/src`):
`mma.sync` fragments, `cp.async` staging, and the online softmax in base two.
The flash kernel takes three things from it.

1. **The operand load.** `ldmatrix.x4` and `ldmatrix.x4.trans` replace the
   scalar loaders of [the microkernel](#the-microkernel), which issued two to four loads and a merge
   per fragment.
2. **The base-two exponential.** The softmax scale carries `log2(e)`, so one
   fused multiply-add and one `exp2` serve each score. The mask writes the
   sentinel into the score, so the probability pass holds no branch and no
   row-empty guard, and the saved row maximum is converted back to natural
   units at the epilogue.
3. **The mask split.** The three kernels keep the tile-level visibility test,
   which is the reference's peeled boundary loop in a runtime form.

Four differences against the reference remain, and each is a separate change.

| Difference | The reference | Why it is not landed here |
|---|---|---|
| Warps and query rows | Four warps, 32 query rows each, at head width 128 | It needs two fragment sets per warp in all three kernels, and the reference measures 8 warps as 28 percent slower |
| Key tile at head width 64 | 128 keys | It doubles the score registers, and the reference pairs it with four warps |
| The row dot product | One element-wise kernel computes `sum(dO * O)` before the backward, so the query kernel runs one pass | The pass and the one-pass kernel have landed behind `NANOCHAT_ATTENTION_BWD`, and the row reads 1.17 to 1.21 times the two-pass form. The backward keeps these two kernels, because [the Hopper path](#the-hopper-path) is forward only |
| The output epilogue | Staged in shared memory, written in 16-byte stores | Small; the epilogue is one write per row |

The shared tile keeps two barriers per key tile, which is the reference's
schedule as well, so the rate gate does not count it as a defect.

**The build state.** The three kernels compile at `sm_90` in a bf16 build with
no spill: 164 and 132 registers for the forward at head width 128 and 64, 244
and 216 for the query kernel, and 240 and 182 for the key and value kernel.

The numeric gate and the rate rows were measured on the H100 leg of
`tools/modal/app.py` after this revision, and the rows are the
`attention_flash_ldmatrix` entry of [baselines.json](baselines.json).

| Row | Before, ms | After, ms | Gain | TFLOP/s | MFU |
|---|---:|---:|---:|---:|---:|
| `attention_fwd:d8_s512` | 0.06845 | 0.04563 | 1.50x | 47.2 | 4.8 percent |
| `attention_bwd:d8_s512` | 0.22752 | 0.17963 | 1.27x | 24.0 | 2.4 percent |
| `attention_fwd:d8_s512_win128` | 0.04142 | 0.03131 | 1.32x | 30.2 | 3.1 percent |
| `attention_bwd:d8_s512_win128` | 0.13423 | 0.11114 | 1.21x | 17.0 | 1.7 percent |
| `attention_fwd:b4_s2048_h8_win512` | 0.31858 | 0.20952 | 1.52x | 71.9 | 7.3 percent |
| `attention_bwd:b4_s2048_h8_win512` | 1.10463 | 0.88387 | 1.25x | 34.1 | 3.4 percent |

The rate is the necessary work over the time, so it understates the work the
flash kernel issues. The tile quantum of [the key tile loop](#the-key-tile-loop) puts the production forward at
1.25 times that count, which is 89.7 TFLOP/s and 9.1 percent of the peak, and
the backward issues nine products a pair where the accounting counts eight, so
its issued rate is 47.8 TFLOP/s and 4.8 percent.

Both rate gates still miss: the production forward reads 71.9 TFLOP/s against
the 200 of the forward tile, and the backward 34.1 against the 150 of the
backward kernels. Two structural differences remain in
the table above, and the products of the query kernel are the larger of them:
its second pass is two of the nine. The Hopper path answers both: the warpgroup path
replaces the warp geometry, and its decision H6 adds the preprocess kernel that
removes the second pass.

**The flush exponential, measured on this path.** The Hopper path states why `exp2f` is
4 instructions here and why `ex2.approx.ftz.f32` states the same probability in
1. The helper is `cuda_kernels::FastExp2`, and all four sites of this kernel call
it: the forward probability, the rescale factor, and the probability of each
backward pass. The census over the same source reads 5,019 to 4,915 instructions
for the forward at head width 128, 4,627 to 4,515 at 64, 5,733 to 5,637 for the
query gradient, and 4,046 to 3,998 for the key and value gradient, and every one
of the 34, 32, and 16 range tests leaves. The rows are the
`attention_flash_exp` entry of [baselines.json](baselines.json), and the gain
they measure is 1.00 to 1.03 on the forward and 1.01 to 1.05 on the backward:
3.3 percent on the two largest fully visible shapes, 0.8 on the single-system
pattern, and flat on the window of 128, where the masked tiles expose less of the
softmax. **Neither rate gate moves**, because this path is bound by the warp-level
product and not by its scalar work: the production forward now reads 74.3
TFLOP/s against the 200 of the forward tile, and the backward 34.8 against the
150 of the backward kernels.

**The numeric gate.** `//backends/cuda/kernels:attention_gpu_test` passed in the
same image at the bf16 tolerance of [testing.md](testing.md), on every case of
[The flash kernel](#the-flash-kernel). The largest figures the test prints are 0.0038 on a forward output,
0.0094 on a value gradient, and 0.0887 on the statistics of the block-boundary
case. The block-boundary case is the one [The flash kernel](#the-flash-kernel) records for the revision
before this one, at 0.0031 on the output, 0.0013 on the query gradient, and
0.0060 on the value gradient, and this run reproduces all three to the digits
the test prints. The two revisions therefore agree where the test can see.

## The Hopper path

The Hopper path is the tile that runs on a compute capability 9.0 GPU: the
measured reason, the decisions, the geometry, the seam change, the forward it
runs, the dispatch, and the risks. The other paths of this document are what it
falls back to. Its measured rows are the `attention_tile` entry of
[baselines.json](baselines.json), and
`//backends/cuda/kernels:attention_hopper_test` is its device gate.

### The measured reason

The ceiling probe of [the GEMM
section](kernels.md#the-gemm-the-warpgroup-body) runs
`wgmma.mma_async.m64n128k16` from a resident shared-memory tile on the H100
leg and reads 972.1 TFLOP/s on 264 blocks, which is 98.3 percent of the 989
TFLOP/s that `backends/cuda/caps.json` declares. The warp-level tile of the
flash kernel reads 89.7 TFLOP/s on the issued work of the production shape. No
warp-level `mma.sync` kernel reaches the declared rate on this GPU, so the gap
is the instruction and the schedule around it, not the arithmetic and not the
library.

### The decisions of the Hopper path

| Decision | Choice |
|---|---|
| H1. Instruction | `wgmma.mma_async.m64nNk16`, with the query operand in shared memory and the probability operand in registers. It is architecture conditional, so the target states `archs = ["sm_90a"]` and no `.bazelrc` line moves ([build.md](build.md)) |
| H2. Load path | The Tensor Memory Accelerator for the query, key, value, and output tiles, with one `mbarrier` per stage. This path holds no `cp.async` and no `ldmatrix`: the warpgroup instruction reads shared memory itself |
| H3. Warp specialization | One producer warp issues the copies and never computes; the consumer warpgroups issue the products and never wait on a global load. `setmaxnreg` moves registers from the producer to the consumers |
| H4. Overlap | Two consumer warpgroups interleave, so one runs the softmax of a key tile while the other issues the score product of the next tile |
| H5. The pair | A cluster of two CTAs. One multicast copy fills the key and value stage of both, and each CTA owns an adjacent 128-row query tile. The pair therefore reads half the key and value bytes of two independent blocks |
| H6. The row dot | A preprocess kernel writes `sum(dO * O)` per row, as the reference does, so the query-gradient kernel keeps one pass and issues seven products a pair instead of nine. [The seam change](#the-seam-change) states the seam change it needs |
| H7. Coverage | The tile serves the width the tree states. Every other shape takes the batched decomposition, and so does a GPU below `sm_90`, whose build links the stand-in. The host reference that the device test measures against is the one oracle for both paths |

### The geometry

| Quantity | Value |
|---|---|
| Query rows per CTA | 128, in two tiles of 64, one per consumer warpgroup |
| Key rows per tile | 128 |
| Threads | 128 producer threads and 256 consumer threads, 384 in total; the first phase runs 32 producer threads and 128 consumer threads |
| Stages | Two of the key tile and two of the value tile |
| Registers | The score accumulator is 64 by 128 fp32 per warpgroup, which is 64 registers a thread; the output accumulator is another 64; the probability operand of the second product is another 64 |
| Shared memory at width 128 | Query 32 KiB resident, key 2 by 32 KiB, value 2 by 32 KiB, and the raw ring the copy fills before the transposition, 2 by 32 KiB: 224 KiB |
| Shared memory at width 64 | Nothing. The tile states the head width 128, and a forward of another width keeps the batched decomposition |

At width 128 the request leaves one block per multiprocessor and a pair spans
two of them. The production shape has 512 blocks, which is two waves of the
GPU.

### The seam change

Decision H6 needs the forward output in the backward. `AttentionBackward`
therefore takes `const ComputeType* out` after `dout`, in
`include/nanochat/kernels.h`, which is a frozen header and an architect
change. That extension has landed, and no path reads it yet: each one recovers
`sum(dO * O)` inside its own pass, and the preprocess kernel of decision H6
is what changes that.

Both definitions moved with it, in `backends/cuda/kernels/attention.cu` and
`backends/cpu/kernels.cc`. So did the caller in `src/graph/ops.cc`, which holds the
forward output, the device reference in
`backends/cuda/kernels/testing/sequence_ref.h`, the stand-in that
`tools/cuda_sim/emu/emu_kernels.h` interposes, and every test that calls the
seam.

Acceptance is what lets the backward use one pass. The refusal would leave the
two-pass query kernel of [the flash kernel](#the-flash-kernel), which costs two of
the nine products a pair.

### The forward tile of the Hopper path

One key tile, in order:

1. The producer issues the copy of key tile `t + 1` and value tile `t + 1` into
the stage that tile `t - 1` released, and arrives on that stage's barrier.
2. The consumer waits the barrier of stage `t`, then issues the score product
from the resident query tile and the staged key tile.
3. It waits the product, applies the mask of the flash kernel [the key tile loop](#the-flash-kernel-key-tile-loop), computes the
running maximum in base two, and writes the probability operand to registers.
4. It issues the value product with that operand, rescales the output
accumulator, and updates the row sum. The row reductions stay in the
warpgroup: a row of the 64-row accumulator lies in four lanes of one warp, so
the shuffle is over four lanes and then over the four warps through shared
memory.
5. The output leaves through shared memory and one copy at the end of the
   block.

The pair of [The decisions of the Hopper
path](#the-decisions-of-the-hopper-path) differs in one step only: the copies of
step 1 name both CTAs of the cluster, so one instruction fills the stage of
each.

**The operand form.** The instruction reads each operand as a run of core
matrices, and a core matrix is eight rows of eight elements with the rows
sixteen bytes apart. A staged tile must therefore be **interleaved**: for each
group of eight rows the two halves of the `k` axis sit adjacent, and the next
group of eight rows follows. The descriptor states that form with a leading
offset of 128 bytes and a stride offset of 256.

A plain row-major tile is not readable. A sum-based check cannot see the
difference, because the sum of a product is invariant under the row and column
permutation that the wrong form induces, so a probe of this copy must check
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
value tile is not a value operand in any form this GPU reads, the transpose
cannot leave the copy, and the copy path carries the key ring alone, with the
value ring a transposing pass.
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
[the flash kernel](#the-flash-kernel), repeated sixteen times along the key axis, so the row reductions of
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
register move, and the shared round trip of the bf16 tile, [the score scratch tile](#the-score-scratch-tile), stays
gone.

### The dispatch

Decisions H4 and H5 add a cluster of two to the predicate, so that one
multicast copy fills the key and value stage of both blocks. No such path has
landed, and the dispatch must keep the single-CTA path because a cluster can
refuse to form.

The path that has landed carries three conditions of its own.
`FusedAttentionHopperCovers` states the whole fused shape rule, with
`head_dim == 128`, which is the tile's key width; `UseHopperAttention` adds
the device answers, which are compute capability 9.0 and a shared window of
224 KiB; and `NANOCHAT_ATTENTION_LIB` names an arm for a measurement, with
`cublas` stating the baseline at a shape the tile would take. The tile needs
no cluster, because a key tile of one block is no operand of a second block's,
so the cluster question of this section stays with decisions H5 and H4.

The two backward predicates stay one: a shape that the forward takes, the
backward takes. That is why the statistics layout stays as [the risks](#the-risks) require.

### The head width is a conformance rule

One head width ships, and it is 128. `ValidateModelSpec` refuses a model that
states another, and `//tests:plan_gate_test` states the refusal.

The instruction sets the rule. The value product and both gradient products are
`m64n128k16`, so the `n` of the instruction is the head width, and the
accumulator is 64 rows by that width. The width of 128 is the widest whose two
accumulators, the score tile, and the operand words compile at 168 registers
with no spill. A width of 256 needs 128 accumulator slots, which is half the
register file before the second accumulator. So 128 is the top of the range, and
"128 or more" is not the rule.

The rule reaches the model, and the lower interface states no such rule.
`ValidateConfig` refuses an odd width alone, because the fixture model states
head width 4 and the tiny configurations of the tests state widths below 128.
Moving the rule there is a migration of those configurations, and not an edit.

### The risks

- **The instruction is architecture conditional.** The file compiles at
  `sm_90a` only, so the default `//...` build never compiles it and links
  `attention_hopper_absent.cc` instead. The emulation engine reaches the same
  two kernels through the launchers of `attention_hopper_bwd.cu`, and the gate
  on a device is the H100 leg. The cubin a
  build holds names one generation, so `UseHopperAttention` asks for compute
  capability 9.0 exactly and every other GPU keeps the batched decomposition: a launch of this
  module anywhere else would fail, and a fallback cannot fail.
- **Two kernels produce one statistic.** The flash kernel and the new path write the
  same two numbers per row, and the backward predicates cannot tell them apart.
  The layout of `AttentionStatsCount` therefore stays, and the two paths must
  agree in units and in scale.
- **A cluster can refuse to form.** A GPU that reports `sm_90` may answer false
  for a cluster of two, as a partitioned instance does. The dispatch asks the
  driver and falls back, rather than failing a launch.
- **The register budget is the whole budget.** Two 64-row accumulators and the
  probability operand leave no room, and one more stage of the key tile spills.
  `setmaxnreg` is what makes the two roles fit in one block. Measured: the
  384-thread block holds both roles at 168 registers a thread, which is the
  launch bound of that width, and its consumer path spills 88 bytes a thread;
  the 256-thread block holds 224 and spills 56. So the budget is tight
  at the width the tile needs, and a wider block is not free.
- **The probe is an upper bound and not a forecast.** It issues products from a
  resident tile with no softmax and no global traffic. The softmax of a 128-key
tile is one vector pass over 16,384 values against two products of the same
size, so the tile cannot reach the probe's rate.
- **The value ring has no copy path, and that bounds the tile's rate.** [The
  forward tile of the Hopper path](#the-forward-tile-of-the-hopper-path)
  sweeps 1,564 stagings, transpose bits, atom steps, and descriptor offsets, and
  one reads: the transposed staging with both bits clear. So the copies can never
  carry the value tile, and the mixed ring stays at the plain path's rate
  whichever copy engine feeds the key tile. A ring of 1.6 TB/s at the tile's 128
  FLOP a staged byte caps the tile at 205 TFLOP/s, and the two levers that move
  that figure are the intensity of decision H5 and a transposing pass that reads
  and writes shared memory instead of global memory.
- **The seam change is a frozen header.** Decision H6 moves four definition
  sites, one of which is another workstream's.
- **The emulation engine has a leg for addressing and none for time.** The
  emulation engine of [emulation-engine.md](emulation-engine.md) maps the
  warpgroup product, the tiled copy, the `mbarrier` object, and the named
  barrier. So the CPU now checks the operand forms of [The forward
  tile of the Hopper path](#the-forward-tile-of-the-hopper-path), the descriptor
  fields, and the staged regions. Every
  asynchronous step completes at the point of issue there, so a missing fence, a
  missing wait, and a transaction count stay unchecked. The probe of
  `dev/kernels/wgmma_bench.cu` states its instructions as inline assembly and
  not as calls to `backends/cuda/kernels/hopper_ops.cuh`. It therefore has no
  emulated leg until it is rewritten onto that header.

## See also

- [the Hopper path](#the-hopper-path) — the tile, its geometry, and its risks.
- [profiling.md](profiling.md) — the measurement protocol.
- [roofline.md](roofline.md) — the bound that judges a tile.
- [precision.md](precision.md) — the fp32, bf16, and fp8 policies.
- [kernels.md](kernels.md) — the kernel inventory.
- [emulation-engine.md](emulation-engine.md) — the emulation engine limits.

## Logs

A dated record of a real run, newest first. An entry states the command and
what happened. This is a record and not a reference: it holds the measurements
that no other file holds.

### 2026-11-06 — the bf16 tile and the dense path on the H100

One run of one binary on one GPU: NVIDIA H100 80GB HBM3, `sm_90`, bf16, through
`modal run tools/modal/app.py::gpu_job --name attention_bench --argv
'["--json"]'`. The tile row and the dense row of a pair therefore differ only by
the forward branch. Every row of the run is in the `attention_bf16` entry of
[baselines.json](baselines.json).

Two readings. The tile won on every windowed row, and the win was smaller as
the shape got smaller, because a fixed launch and staging cost weighs more
there. Both paths were far below the tensor-core roof: the dense path is bound
by the score matrix it streams, and the tile is bound by its own tile
efficiency. That is why the tile won by 1.27 to 1.54 rather than by the 2.3
factor of arithmetic it saves.

The backward rows moved the other way, and by design. Both backwards ran the
same banded cuBLAS loop, so the only difference is the query transpose that the
head-major twin does not pay, and the dense twin was marginally faster.

### 2026-12-21 — the gap against the corrected roofline

The medium anchor benchmark now uses the model's short window of 512 tokens
(a quarter of 2048 rounded up to 128), not the old 256. On the H100 leg the
original tree at that shape measured 18.275 ms forward and 44.901 ms backward
for the mixed twenty-layer step. The optimized tile measures 9.190 ms forward
and 30.855 ms backward, 40.045 ms together.

The old roofline counted every token against the full window instead of the
visible causal pairs, and it counted four backward products although the fused
two-kernel backward must recompute the score and its gradient. The corrected
medium-shape attention bound is 3.783 ms forward and 9.429 ms backward,
13.212 ms together. The gap falls from 49.96 ms to 26.83 ms, which closes 46
percent of the original gap at this revision. The remaining gap is the two
kernels' seven products against the five-product bound and the tile masking
overhead on the short window.

What changed on the path:

- The value ring is read as an mn-major swizzled operand, so the forward has no
  transpose pass and no raw ring.
- Query and output-gradient tiles reach both backward kernels and the forward
  query tile through the copy engine. The backward also stages the forward
  output with them and computes the row dot once per query row, then writes one
  prepared statistics triple for the key-and-value kernel.
- The row and query range masks became one unsigned range compare, the
  reciprocal is one approximate instruction, the first WGMMA atom is
  output-only, and the epilogues store packed bf16 pairs with streaming global
  stores.
- The schedule puts long query and key blocks first within each group to keep
  the copy-engine data hot in L2 and the last wave short.

The results are the `attention:medium_ssl_mixed` rows of a run of
`modal run tools/modal/app.py::gpu_job --name attention_bench --argv
'["--shapes","medium","--paths","tile,bwd","--json"]'`.
