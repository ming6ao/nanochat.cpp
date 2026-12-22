# The device GEMM package

`backends/cuda/gemm/` holds the device path a GEMM call may take. The seam entry
points are not here: `backends/cuda/gemm.cu` keeps `Gemm`, `GemmWgrad`, and
`GemmScaledFp8`, and asks the warpgroup body for every call it can state. A call
the body cannot take stops at the host with its shape and its condition; the
seam keeps no library arm.

**One family states a small product.** `backends/cuda/kernels/muon_gemm.cu` sends a
product whose layout the body refuses to the small-matrix product of
`backends/cuda/kernels/muon_small_gemm.cu`, because its group of value gates is
`[kv_heads, kVeGateChannels]` and the gate width is below the contraction atom.
That is the Muon family's call and not the seam's. `docs/kernels.md` states the
small product, its arithmetic, and its cost.

`docs/kernels.md` Part 3 is the design and the measured record. This document
states what the package holds and how to gate it.

**The vendor mainloop is gone.** This package held the Hopper mainloop that NVIDIA
CUTLASS supplies, its scaled fp8 arm, and a registry of five candidates that a
sweep promoted onto a shape. The candidates cost eight vendor instantiations
each, and a full build of the package took 44 minutes on the development host. A
promoted row never read better than 1.18 of cuBLAS, so the arm left the tree. The
record of what it measured is in `docs/kernels.md` Part 3 section 6.

## 1. The files

| File | What |
|---|---|
| `gemm_wgmma.cu`, `gemm_wgmma_launch.h` | The hand warpgroup body, and its two launchers (section 2) |
| `wgmma_tile.h` | The body's schedule, and every count derived from it |
| `bench_shapes.{h,cc}` | The measurement rows, and every quantity each row derives |
| `gemm_shape_test.cc` | The judge's gate: the six refusal names, on the host |
| `gemm_class.{h,cc}` | The performance class: the call the seam refuses, and its host gate |
| `gemm_benchmark.cc` | The sweep over two row families and three arms |
| `dispatch.{h,cc}`, `gemm_shape.h`, `linear_shape.h` | The resolved call, the closed row list, and the judge |
| `gemm_gpu_test.cc` | The device gate of the body |
| `gemm_bf16_only_main.cc` | The stand-in `main` an fp32 build compiles instead |

The primitives are `backends/cuda/kernels/hopper_ops.cuh`, which serves the
device, the emulation, and a host pass from one interface.

## 2. The warpgroup body

`docs/kernels.md` Part 3 section 4 is the plan and the record. This section states
what the package holds, what the body takes, and what a GPU read.

**The files.** `wgmma_tile.h` states the schedule and every count derived from
it. `gemm_wgmma.cu` states the body: one k loop, one pipeline, one epilogue, and
three instantiations. `gemm_wgmma_launch.h` states the two launchers. The
primitives are `backends/cuda/kernels/hopper_ops.cuh`, which serves the device,
the emulation, and a host pass from one interface. The translation unit compiles
in 19 seconds, and it holds no vendor header.

**One tile, and two schedules.** A block owns 128 rows by 256 columns of C, over
a k slice of 64. Two consumer warpgroups own 64 rows each and issue the whole 256
columns, and one producer warpgroup issues every copy. The schedule follows the
store placement:

| Call | Stages | Window | Store | Request |
|---|---:|---:|---|---:|
| Walk | 3 | 148,480 B | 65,536 B beside it | 215,040 B |
| Split | 4 | 197,632 B | over the window | 198,656 B |

The part allows 232,448 B, and a request states its window alignment as well, so
one block holds a multiprocessor either way. Two other schedules for the walk
were measured and refused, and docs/kernels.md Part 3 section 6.3 states both:
the depth and the store pair are the only knobs they can trade, and each trade
costs more than it returns.

**Two modes of the grid, and the counts that select them.** A call is one of
two, and no table states which: `SplitFor` answers from the tile count, the
resident blocks, and the contraction axis.

| Mode | Grid | Store | Selects when |
|---|---|---|---|
| Direct | 132 blocks, a strided walk over the tiles | C | the tiles leave fewer waves than the GPU can fill in one |
| Tile split | one tile a block, the axis split between them | partial planes | the tiles leave the GPU idle |

A third mode was built and refused: a balanced partition of the flattened (tile,
slice) space. It reaches 1.52 waves where the walk pays two. It loses more to the
raster than it gains from the wave, because a contiguous range puts a wave's
blocks across the whole tile space. The group's panels then leave the cache
(docs/kernels.md Part 3 section 6.5).

**Three forms, four kernels, and the pass each one serves.**

| The form | `A` stored | `B` stored | C | The pass |
|---|---|---|---|---|
| `nt` | m by k | n by k | bf16 | The Linear forward |
| `nn` | m by k | k by n | bf16 | The Linear input gradient |
| `tn` | k by m | k by n | fp32 | The Linear weight gradient |
| `tn` | k by m | k by n | bf16 | The attention backward's `dK` and `dV` |

The orientation is stated twice: the descriptor states the two offsets, and the
instruction's last two immediates state the orientation. A body that states one
without the other reads the wrong bytes and returns a wrong answer, which is what
the first GPU run of the two mn-major forms did.

**The seven conditions, and the five names.** `JudgeWgmma` in `gemm_shape.h`
states them. The names are what the stop prints and what the benchmark's column
spells.

| The condition | The refusal |
|---|---|
| One of the four kernels, at the store type it pairs with | `form` |
| `m` a multiple of 128, and `k` a multiple of 16 | `tile` |
| Every leading dimension on 16 bytes, and every plane stride of a batch | `stride` |
| Every pointer on 16 bytes | `pointer` |
| A device at `sm_90a` | `device` |

**A refused shape stops.** The seam returns void, so the failure is a stop and
not a status. `StopOnWgmmaRefusal` prints the shape, the condition, and the
correction, and it exits. It runs before a map is built and before a launch, so a
refused shape costs no GPU time. The benchmark asks the same judge first, so a
sweep reports the refusal and continues.

**The gates, and what each one read.**

```bash
tools/nanochat build --config=hopper //backends/cuda/gemm:gemm_wgmma
cuobjdump -sass bazel-bin/backends/cuda/gemm/gemm_wgmma.pic.o
tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test
modal run tools/modal/app.py::gpu_job --name gemm_check
modal run tools/modal/app.py::gpu_job --name gemm_bench \
  --argv '["--rows","production","--arms","cublas,wgmma","--rounds","9","--json"]'
```

The first three need no GPU. The disassembly reads three k loops with no `LDL`,
no `STL`, and no stack frame. The emulated leg runs the real source against a
host reference in double, over the three forms, both stores, a k tail, and a
ragged column panel.

**The GPU read.** The device gate passed every case on an H100 80GB HBM3. The
sweep reads 0.279 to 0.986 of cuBLAS over the 15 served rows, at 0.136 to 0.803
of the GPU peak, and the `gemm_wgmma` entry of `docs/baselines.json` holds the
rows. The body is the shipped answer and not a promoted candidate: a shipped
call of its class runs on it.

**What the seam does with the reading.** A shipped call answers by the judge. `k`
a whole number of atoms, every leading dimension and plane stride on a
sixteen-byte boundary, and one of the three instantiated forms is the body's
class: such a call runs on the body, and one the body cannot take stops at the
host with its shape and its condition. The Muon product reaches
`MuonBatchedGemm` in its own family's file, so it is not a caller of the seam's
path: it asks the judge itself and uses the small-matrix product for a refusal
of layout (`docs/kernels.md`, the small-matrix product).

The class rule and the judge now agree about a batch, and the mode decides when
the class states it. The judge serves a batch. The class admits a batched call
only when the shape is one of the Muon family's products, and only in the
`wgmma-batched` arm, so the shipped mode keeps every batched call on the
library and the arm is what measures the products. `NANOCHAT_GEMM_LIB` names the
three arms: `wgmma` for the shipped answer, `cublas` for the reference, and
`wgmma-batched` for the products.

**The fallback is the call the family issued itself.** A promoted shape skips
the tuned plan and takes the plain strided library call, which is the one the
Muon family used before it reached the seam. The plan times its candidates and
keeps the fastest, so it is a different algorithm and it would change the last
bits of an optimizer step for no measured gain. A promoted call the judge
refuses, on a device below `sm_90a` or a stride off the boundary, falls through
to that same library call instead of stopping the host.

**The batch axis.** The map's third axis is the batch, and its stride is the
caller's own `stride_a`, `stride_b`, or `stride_c`, so a batched call reads its
planes where they lie and no pass copies them into a stacked layout.
`blockIdx.z` names the plane, so the walk, the raster, and the split over the
contraction axis stay one matrix's. A batch fills the GPU with the tiles of
every plane, so the split rule weighs the batch's tile count and a batched call
takes one block a tile and no partial pass. When a split is forced anyway, a
batch's partial planes are one whole slab, and the reduction pass reads its own
slab.

`gemm_wgmma_emu_test` covers the axis on the host: six batched cases over the
three forms and both stores, with padding between the planes of every operand
and of the output, so a map that assumed a dense stack fails the comparison and
a store past its plane moves a value the check reads back. Two of the six force
a split, which is the reduction pass's share of the batch.

`NANOCHAT_GEMM_LIB` still names an arm for a measurement: `cublas` for the
reference, and `wgmma-batched` for the products. An unset variable and `wgmma`
are one run, because the body is the shipped answer. A gate states its reference
with `cublas`, because a gate that asked the seam for a reference would be asking
the body to check itself.

**Four mechanisms bought that reading.** `RasterTile` walks the grid in groups
of about one wave, so the resident blocks share operand panels through the
second-level cache. The body states two schedules. A walk runs three stages with
the store buffer beside the window. The part holds 227 KB, so a fourth stage
beside a 64 KB store does not fit. A call that splits owns one tile a block, so
its store lies over the window. It keeps four stages.

**The walk and the split.** A block walks several tiles, so the fill is paid once
a call. A tile's last store drains under the next tile's products. `SplitFor`
states the split over the contraction axis: a call whose tiles leave the GPU
idle takes several blocks a tile, each over a range of the axis. `WgmmaReduceKernel`
then sums the partial planes in fp32. `NANOCHAT_WGMMA_SPLIT` names the count for a
measurement or a gate, and the rule states it otherwise.

**The pass a split pays for is a kernel of its own, and its shape matters.**
Sixteen blocks a tile and one sixteen-byte request a lane read the pass at 3.27
and 2.60 TB/s on the two rows that split. Four blocks a tile and a scalar a lane
read it at 593 GB/s, which held 41 percent of `linear:wgrad:kv`. The trace and
the two changes are in
[../../../docs/kernels.md](../../../docs/kernels.md) Part 3 section 6.2, and
`gemm_profile` is the GPU job that measured them.
## 3. The gates

| Gate | Command |
|---|---|
| Off device: the body, the block runtime, both stores, and the tile split | `tools/nanochat test //tools/cuda_sim/emu:gemm_wgmma_emu_test` |
| The row list, the accept side of the judge, the arm switch, the seam's defaults | `tools/nanochat test //backends/cuda/gemm:dispatch_test` |
| The six refusal names of the judge | `tools/nanochat test //backends/cuda/gemm:gemm_shape_test` |
| The measurement rows | `tools/nanochat test //backends/cuda/gemm:bench_shapes_test` |
| The performance class: the refused shapes, the margin of every shipped row, and that no measurement row is refused | `tools/nanochat test //backends/cuda/gemm:gemm_class_test` |
| Device: the body against cuBLAS on every contract case | `tools/nanochat test --gpu --config=hopper --config=bf16 //backends/cuda/gemm:gemm_gpu_test` |
| Rate: the three arms over the closed list | `tools/nanochat bench -- bazel-bin/backends/cuda/gemm/gemm_benchmark` |
| The spill: no accumulator leaves the register file | `cuobjdump -sass` of the built object |

The device gate runs the body over one comparison, and it needs
`--config=bf16`, because the operands are bf16. A refusal counts as a failure
there, so a case in a table is a case the body claims to serve.

The emulated leg runs the real `gemm_wgmma.cu` through the block runtime. It
checks the three forms, both stores, a k tail, and a ragged column panel. It
cannot check a bank conflict, the register count, the occupancy, or the wait: the
emulator's `__pipeline_wait_prior` is a no-op, so one call carries that risk.

The device gate runs on an NVIDIA H100 80GB HBM3 at `sm_90a` and bf16. On Modal:

```bash
modal run tools/modal/app.py::gpu_job --name gemm_check
```

**A precision build is a selection, not a flag in a source.** The body source
joins a bf16 or fp8 build, and the fp32 build holds it not. A stand-in `main`
keeps the GPU label in every test list.

