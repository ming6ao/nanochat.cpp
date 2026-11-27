# Emulation engine

The emulation engine runs the device code of `nanochat.cpp` on a host
computer, and it answers as the device that a declaration file names. Three
things answer as a named device: the CPU backend, the emulation engine, and
the API interposer. Two of them are backends, and the interposer is a prover.
The CPU backend is the reference, and it arbitrates every value.

The CUDA backend builds for Hopper and newer, and one device comes from one
declaration row. `backends/cuda/caps.json` holds one row, the H100. The development host has no Hopper device, so the emulation engine is the
only way to check a Hopper build on it.

The engine proves the device arithmetic, the addressing, and the staging. It
proves no rate and no ordering, and it never replaces the CPU backend.

## The device answer

Four layers hold the whole. Every backend shares the first three.

| Layer | Holds |
|---|---|
| The declaration | one row per device, in `backends/*/caps.json` |
| The resolver | `CapsFromProfile`, one capability answer from one row |
| The seam | the closed interface of `nanochat/kernels.h` |
| The library policy | which seam entries a backend serves, and which it delegates |

A row states the compute capability, the memory size, the block limits, the
rates, and the capability bits the device honours. The resolver reads the row
and returns it as `Caps`, so one device is described in one place.

Two facts cannot come from a row: the device index, and whether a vendor
library serves a matrix multiply. A backend states both. The emulated backend
states them in `tools/cuda_sim/emu/emu_caps.cc`: index 0, and no vendor
library, because its matrix multiplies delegate to the CPU backend.

A backend is compiled for the architecture it targets. This command builds
every device source and stops:

```bash
tools/nanochat build --config=cuda --@rules_cuda//cuda:archs=sm_90 \
    --define=precision=bf16 //backends/cuda:device_compile
```

### The capability negotiation

Both sides declare. The planner resolves. Nothing else decides.

```text
model requires:  gqa, rope, sliding_window, value_gate, bf16
device offers:   gqa, rope, sliding_window, value_gate, fp32
resolution:      rejected: the bf16 bit is absent
                 and the model declares no fp32 fallback
```

1. **Capability bits, not booleans.** `Caps` carries one 64-bit feature mask
   beside its precision flags. Booleans do not compose, and each new boolean
   touches a shared header.
2. **Precision is declared like anything else.** A device that offers no fp8
   path declares neither `fp8_storage` nor `fp8_gemm`, and the model either
   runs the dense path or fails with a named gap.
3. **The bits are named in the bits table of `docs/contract.md`.** One
   table holds the name, the meaning, the numeric obligation, and the owning
   layer.
4. **The resolution happens once, when the planner builds the plan.** The plan
   names the implementation of each composition, and the fallbacks it declined.
5. **A rejection names the gap.** The message lists the missing bits and the
   consequence. It never reports "unsupported device".
6. **The plan is observable.** The planner logs it, and `tools/nanochat doctor`
   prints it, so a user proves why a path changed without reading source.
7. **The default device is explicit.** No device becomes the default through
   registration.

### The planner interface

A plan has one dimension more than a model: `(model, device, graph)`. Decode
and training want different choices on one device, and a mesh run wants one
plan per rank, so the planner is not a member of the model.

[model.md](model.md#the-device-and-graph-plan) states the request, the five
graphs, the ten compositions, the registration, and the refusals.

A plan is pure, so a test builds one for a fabricated capability mask. That is
what lets this tier prove a backend before the backend exists.

## The three backends

A backend is one implementation of the seam beside one library policy.

| Backend | The implementation | The declaration | The library policy |
|---|---|---|---|
| `cpu` | the loops of `backends/cpu/` | a row names it | serves the matrix multiply itself |
| `emu` | the device sources, compiled by the host compiler | a row names it | delegates every library entry to `cpu` |
| `cuda` | the same sources on the GPU | the GPU's own properties match a row | the hand tile, and cuBLAS for the calls that the tile refuses |

Three levels say what a check can prove.

| Level | What it replaces | What it proves |
|---|---|---|
| The library | the runtime and the vendor math libraries | the call shape |
| The language | the device language | the arithmetic, the addressing, the staging |
| The seam | the backend | nothing about the device |

The collective seam has one implementation for each backend, and no vendor
library. `src/distributed.cc` holds the host reference, and
`backends/cuda/collective/native_sync.cu` holds the native ring. The
interposer therefore needs no collective mock.
[distributed.md](distributed.md) states the seam.

## The API interposer

The interposer is a shared library that exports the CUDA runtime and cuBLAS
symbols. `tests/cuda_sim_preload_test.sh` preloads it, so the dynamic linker
binds the calls of `device.cu`, `gemm.cu`, and every launch stub to it.

The interposer serves host memory from `malloc` and `free`. It maps
`cudaMemcpy` to `memcpy` and `cudaMemset` to `memset`. It never calls the real
runtime. The real `libcudart.so.12` may stay loaded, because the binary has a
`NEEDED` entry for it, and no call reaches it.

A version script pins the exported set, so the symbol gate reads the exact
version nodes from `readelf -V`. The nodes are `libcudart.so.12`,
`libcublas.so.12`, and `libcublasLt.so.12`.

The kernel launch stub is compiler-generated, and a macro cannot redirect it.
The interposer intercepts the runtime launch call and the fat-binary hooks at
load time. Two handle contracts are load-bearing. The mock `cublasCreate_v2`
writes a non-null handle, because `gemm.cu` creates the handle only when the
stored one is null. The mock `__cudaRegisterFatBinary` returns a non-null
token, because the registration hooks pass it back.

### The symbols it exports

| Family | Symbols | A production binary reaches it |
|---|---|---|
| Memory | `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset` | yes |
| Device | `cudaGetDevice`, `cudaGetDeviceCount`, `cudaSetDevice`, `cudaGetDeviceProperties_v2`, `cudaGetErrorString`, `cudaGetLastError`, `cudaDeviceSynchronize` | yes |
| Launch | `cudaLaunchKernel`, `cudaFuncSetAttribute`, `__cudaPushCallConfiguration`, `__cudaPopCallConfiguration`, `__cudaRegisterFatBinary`, `__cudaRegisterFatBinaryEnd`, `__cudaUnregisterFatBinary`, `__cudaRegisterFunction` | yes |
| Cooperative | `cudaLaunchCooperativeKernel`, `cudaDeviceGetAttribute`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | yes |
| cuBLAS | `cublasCreate_v2`, `cublasSgemm_v2`, `cublasGemmEx`, `cublasGemmStridedBatchedEx`, `cublasGetStatusString` | yes |
| cuBLASLt | `cublasLtCreate`, `cublasLtDestroy`, `cublasLtMatmul`, and its descriptor, layout, preference, heuristic, and status entry points | yes |
| Streams, events, graphs | `cudaStreamCreate`, `cudaEventCreate`, `cudaGraphInstantiate`, and their families | no, reserved for a later path |

`check_symbols.py` reads the version script as the required set. It compares
the mock with the undefined symbols of a real CUDA binary, and it fails on a
missing name. It allows extra names in the mock.

Two answers are the design's. `cudaDevAttrCooperativeLaunch` answers **0**,
and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` answers **1**. A run
therefore takes the **phase loop** of the fused Muon path: one launch for each
phase execution, and no grid barrier. That is also the only driver that the
emulation engine can run, because it runs one block at a time. The cooperative
stub records the call it was given, so a test can assert that a driver
attempted one.

`cublasGemmEx` is the one-batch form of `cublasGemmStridedBatchedEx`, which
`gemm.cu` reaches when a GEMM's operands are not all fp32. The two share one
body, so they record the same arguments.

### The rules it checks

| Check | Rule |
|---|---|
| Binding canary | The first log record names the declared device, which proves the mock ran |
| Container bounds | Every pointer range is inside a live allocation |
| Launch limits | `blockDim` is within the declared limit, and every grid dimension is positive |
| Shared memory | The dynamic size is within the limit, and a size above 48 KB follows the matching attribute call |
| cuBLAS compute type | A GEMM on a tensor-core device accumulates with `CUBLAS_COMPUTE_32F` |
| Legacy cuBLAS | The legacy algorithm enum is reported as legacy |
| Transpose and leading dimension | `lda`, `ldb`, and `ldc` are consistent with the transpose flags |
| Handle order | `cublasCreate` runs before any cuBLAS call, and a destroyed handle is not reused |
| Copy direction | The kind matches the source and destination |
| fp8 operand type | On an fp8 device, the operands are `CUDA_R_8F_E4M3` or `CUDA_R_8F_E5M2` |
| fp8 accumulator | The accumulator is `CUDA_R_32F` |
| fp8 scale | A finite scale greater than zero exists for each operand |
| fp8 capability | No fp8 call appears on a device without the fp8 bits |

The interposer writes one JSON record for each call: the name, the arguments,
the verdict, and the declared device. A test asserts named invariants, and it
normalizes every pointer value.

### What it does not do

The interposer does not compute. It records and validates, then returns, so
the numerical results come from the CPU backend. The two runs stay separate:
the interposer proves the call shape, and the CPU backend proves the values.
The emulation engine of [the emulation engine](#the-emulation-engine) unites
the two for one kernel.

The numerical CUDA tests do not run under the interposer, because they compare
values that an API-only library cannot supply.

## The emulation engine

The engine compiles the real device sources with the host compiler, runs them
on the host, and compares each result with the CPU backend. It needs no
toolkit, no driver, and no GPU.

### How one kernel runs

1. **The host compiler compiles the device source.** A build rule copies each
   `.cu` file to a `.cc` name, because the C++ rules of Bazel take no `.cu`
   file.
2. **A prelude stands in front of the translation unit.** It replaces the
   backend launch call with a host launcher, and it prefixes the seam entry
   points, so the emulated code links beside the CPU backend in one binary.
3. **A block runs as a set of fibers.** Each device thread becomes one
   cooperative fiber on the launching thread, because the threads share the
   block memory and meet at a barrier. They do not need to run in parallel. The
   launcher fills every mapped `__shared__` object with a poison byte before each
   block, so a read of a location the kernel never wrote fails a comparison
   instead of agreeing with zero or inheriting the previous block's window.
4. **Blocks run one at a time,** in `(z, y, x)` order. A block that cannot
   release a barrier stops with a diagnostic, and it does not hang. A thread
   that spins on a flag another thread writes never returns to the scheduler,
   so that form does hang. No family in the tree writes it.
5. **The engine defers nothing.** Every asynchronous step completes where it is
   written. A commit, a staged copy, and a barrier wait have no later finish.

Step 3 makes one launch need one host task, so a block of hundreds of threads
runs inside the test sandbox. Step 5 removes the second thread of control, and
a second thread of control is a scheduler, and a scheduler is a performance
model.

### The language it maps

| Group | Names | The host meaning |
|---|---|---|
| Qualifiers | `__global__`, `__device__`, `__forceinline__`, `__restrict__`, `__launch_bounds__`, `__grid_constant__`, `__align__` | empty |
| Geometry | `threadIdx`, `blockIdx`, `blockDim`, `gridDim` | one plain struct for each fiber |
| Block memory | `__shared__` | a function-static array |
| | `extern __shared__` | a rewrite makes the declaration a pointer to the block buffer |
| Cooperation | `__syncthreads` | a barrier over the fibers of the block |
| | `__shfl_xor_sync` | a shuffle window that the block owns |
| | `atomicAdd` | a host atomic |
| Arithmetic | `__nv_bfloat16` and its pair | the project `Bf16` type |
| | the fp8 types and the conversion intrinsics | `include/nanochat/fp8.h`, which the CPU backend uses too |
| | `rsqrtf` and `<cmath>` | one line, and the standard library |
| Runtime | `cudaFuncSetAttribute` | accepted, with no effect |
| | `__threadfence` and its two scopes | empty, because no step is deferred |
| | `atomicAdd` on `float`, `double`, and `unsigned int` | a host atomic under one lock |
| | `float4`, `float2`, `uint4`, `uint2`, `int4`, `int2` and their `make_` forms | the vector types at the vendor alignments |
| | `__byte_perm` | four byte selects; a nibble above seven is refused |
| | `cudaDeviceGetAttribute` | the Hopper answers: capability 9.0, one multiprocessor, no cooperative launch, the opt-in shared ceiling |
| | `cudaGetDriverEntryPoint` | the emulated `cuTensorMapEncodeTiled` |
| | `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize` | the host's memory |

The device sources use a small part of this table. They call the C library
arithmetic functions, the four geometry structs, the two block-memory forms,
one shuffle, one atomic, and the qualifiers that a parameter and a shared
array state. An unused row costs one line.

### The Hopper mechanisms

`backends/cuda/kernels/hopper_ops.cuh` is one interface with three arms: the
device arm compiles the instruction, a host pass compiles an empty arm, and
the emulation arm is the host mapping. `emu_prelude.h` selects the third.

| Mechanism | The device | The emulation |
|---|---|---|
| The warpgroup product | `wgmma.mma_async` in its three forms | each thread computes the accumulator slots its lane owns, from the measured lane map |
| The descriptor | sixty-four bits of fields | the same fields, decoded, and a field or an offset that does not fit is refused |
| The tiled copy | `cp.async.bulk.tensor` | the box of the map, with the 128-byte swizzle and a zero fill past an extent |
| The `mbarrier` object | eight bytes of shared memory | the same eight bytes, and a wait that the scheduler tests again |
| The named barrier | `bar.sync id, count` | an arrival count in the block runtime |
| The register budget | `setmaxnreg` | accepted, with no effect |
| The staged region | none | a bounds check on every operand read, against the region it lands in: a declared panel, a box a copy filled, or the block's window |

The staged-region check is the highest value in this table. A GPU reads past a
staged region in silence, and the engine stops with the descriptor, the
layout, the row, and the region.

One test covers five of the seven rows. `//tools/cuda_sim/emu:hopper_emu_test`
runs the warpgroup product, the descriptor, the tiled copy, the `mbarrier`,
and the staged region. The named barrier and the register budget have their
host arm and no case in that target. The Hopper attention forward tile states
all seven, and `//tools/cuda_sim/emu:attention_hopper_emu_test` compares it
against a softmax in double.

### The block's window

A block's window is the dynamic shared memory its launch states. The engine
derives the window and never registers it, because a kernel that stores a tile
by hand names it to no device call. One constant token, `kWindowTokenBase`, states its first byte. The
constant is a kilobyte, so the low ten bits of a window token are the low ten
bits of the offset. Those are the bits `Swizzle128` permutes.

A pointer converts in three steps, and the first step that holds it answers. A
declared panel or a copy's box comes first. The window comes second. A one-byte
placeholder comes last, for a host buffer a test stages itself. The region
lookup resolves in the same order, and it counts the reads the window answered.
A declared operand may not leave every declared region. So a read from a
declared panel into the window stops, and a read of a hand-stored tile takes the
window's bound.

The descriptor states its address in fourteen bits of sixteen-byte units. That
field holds addresses under two hundred and fifty-six kilobytes. The whole
space stays under it, so the window takes the head of the space.

A registered window would be the wrong model. The first containing region
answers, so a window registered before the panels would answer for every address
inside it. The panels would lose their bounds, and the check that found the
three addressing defects would be dead for the tile that needs it most.

### What it resolves instead of emulating

A matrix multiply inside a device source is not emulated. The emulated library
declares no General Matrix Multiply, so the call links to the CPU backend,
which sits in the same binary.

| Call | In the emulated build |
|---|---|
| `Gemm`, `GemmWgrad` | the CPU backend |
| `GemmScaledFp8` | the CPU backend: its one device body is in `gemm.cu`, which is not compiled here |
| `Alloc`, `Free`, `Memcpy`, `Memset` | the host runtime of the engine |

The engine holds no vendor math library, and no device source needs a
stand-in. A kernel that calls the seam gets a real value. This is the library
policy of [the three backends](#the-three-backends), and the delegation is the
rule and not a workaround: **a backend that cannot serve a library entry point
delegates it to `cpu`.**

### The one rule

> A kernel reaches an accelerator instruction through a named header, and the
> engine maps the header. A kernel does not write the instruction itself.

The rule keeps the vocabulary at about a dozen language names. The engine
cannot grow an instruction set by accident, because it maps no instruction.
The tree holds one exception: the bf16 attention backward of
[attention.md](attention.md) [The flash kernel](attention.md#the-flash-kernel)
states its own assembly, for the warp-level product and for the operand load,
so it is outside this engine.

## What the model needs

Each feature sets a floor for the vocabulary. Remove one row, and the model
stops being expressible.

| Feature | The floor |
|---|---|
| The norms, the pointwise family, the optimizer, the smear, the classifier | geometry, block memory, a block barrier |
| The softmax reductions, the attention masks | the warp shuffle, because a reduction over a warp depends on the lane order |
| The attention tile, the grouped-query widening | `blockIdx` in three dimensions, and the dynamic block buffer |
| Embedding scatter-add, the gradient norm, the span reduction | an atomic add |
| The rotation of the query and the key | the two constant tables, which is why the pointwise parameters carry them |
| Sliding window | arithmetic only |
| The fused query and key preparation | a second buffer in the same launch |
| bf16 storage | the compute type and its rounding, which sets the tolerance |
| The fp8 layer set | the conversion intrinsics, through the one shared header |
| The Hopper attention forward | the warpgroup product, the tiled copy, the descriptor |
| The fused Muon phase loop | block memory, and the phase loop |

Two items are load bearing. Lane identity is one, because the shuffle and the
accumulator slot both name a lane. The staged-region bound is the other,
because a GPU gives no such check.

## bf16 and fp8

### One rounding, shared

One header, `include/nanochat/fp8.h`, holds the encoding, the decoding, and
the round trip for both formats. The CPU backend and the emulation engine
include it, so the two convert through one implementation and the comparison
is exact by construction. A second implementation would break that property.

The scale stays on the host side. The backend applies the scale, rounds, and
unrounds, and the accumulator stays fp32.

### The conversion intrinsics

`tools/cuda_sim/emu/cuda_fp8.h` maps the six intrinsics of `<cuda_fp8.h>`:

| CUDA construct | Host mapping |
|---|---|
| `__nv_fp8_e4m3`, `__nv_fp8_e5m2` | the project type for each format |
| `__nv_cvt_float_to_fp8` | the shared rounding function |
| `__nv_cvt_fp8_to_float` | the inverse |
| `__nv_cvt_fp8x2_to_half2` | two conversions, then a pack |
| `__nv_cvt_halfraw2_to_fp8x2` | two conversions, then a pack |

### The scaled GEMM

`GemmScaledFp8` runs through `cublasLtMatmul` on the GPU, and the fp8 tier is
withdrawn: a call reaches that arm only when the run names it through
`NANOCHAT_GEMM_FP8`. The interposer of [the API
interposer](#the-api-interposer) proves the call shape, and the CPU backend
computes its only numeric answer. The fp8 layer set is the eligible matrix
multiplies of [precision.md](precision.md), and `src/fp8_policy.h` states the
rule.

`backends/cuda/caps.json` declares the fp8 support of each device and its
three rates: fp32, bf16, and fp8. That file is the one copy of the numbers, so
this document states the rule and not the rates.

The rate is dense and non-sparse. `//tests:device_profile_test` holds three
rules. A nonzero fp8 rate means the support flag is set, and the opposite. An
fp8 device reports compute capability 8.9 or higher. And a device without fp8
support rejects an fp8 build at startup.

### The numeric trace

One fixture carries a section for each precision. Two legs read it, and
neither needs a GPU.

| Leg | Comparison |
|---|---|
| CPU backend, fp8 | Exact against the fp8 section |
| Emulation engine, fp8 | Exact against the fp8 section |

The GPU leg is retired with the chain's, and for the same reason: the
pointwise floor ends a run whose narrowest pointwise pass moves less than one
launch of traffic, and this trace is pinned to the shape of its committed
golden.

The trace compares the fp8 discrete results byte for byte, so it carries no
numeric row. The floating-point bounds are the fp8 parity bounds of
[testing.md](testing.md). The tolerance is wide, and it must be: fp8 carries
three mantissa bits. Do not tighten it without evidence. The greedy
identifiers stay exact, because a greedy step is a comparison and not an
accumulation.

### The invariants

1. The engine changes capabilities, never values.
2. One rounding function serves the CPU backend and the engine.
3. The interposer proves the call shape and computes nothing.
4. The engine never replaces the CPU backend.
5. The fp8 leg has no GPU leg, so the CPU backend and the engine are its
   whole proof.
6. The collective operand stays fp32.
7. A rate rule states no verdict. The engine's answer carries a card's launch
   cost and bandwidth while the loops run on the host, so the pointwise floor
   is compiled out of a `--config=sim` build
   ([kernels.md](kernels.md#vectorized-row-kernels)).

## Running it

An emulation run needs no GPU. It exercises Hopper-class behaviour on the
host. The fast CPU-only tests also ride the default `tools/nanochat test`
loop, because they carry the `sim` tag.

```bash
# The graph and the oracle, on a declared device.
tools/nanochat test --profile h100 --suite correctness

# Every comparison against the CPU reference, the fast ones and the four
# reduction entry points, and the coverage ledger.
tools/nanochat test //tests:kernel_emu_test //tests:family_emu_test
tools/nanochat test //tests:reduction_emu_test
tools/nanochat test //tools/cuda_sim:coverage_test

# The API conformance and the symbol gate.
tools/nanochat test --profile h100 --suite api

# The emulated kernels, against the CPU backend.
tools/nanochat test --profile h100 --suite kernel --config=bf16

# The fp8 rounding, the graph, and the declaration rows.
tools/nanochat test --profile h100 --suite fp8 --config=fp8

# The emulated hand tensor-core GEMM.
tools/nanochat test --profile h100 --suite gemm

# The Hopper attention forward tile, against a softmax in double.
tools/nanochat test //tools/cuda_sim/emu:attention_hopper_emu_test
```

`--profile` names the declaration row and sets `NANOCHAT_PROFILE`, and
every suite answers as that device: the reference backend reads the row, and
the emulated unit reads it through the same resolver. The api suite adds
`LD_PRELOAD` and the log path through its own wrapper, so it runs alone.

## Status

The declaration, the resolver, the seam, and the three backends are in the
tree. These are the facts of today.

| Part | What the tree holds | What it does not hold |
|---|---|---|
| The declaration | two rows: `cpu` and `h100` | nothing |
| The resolver | one answer from one row, called by the reference backend, the CUDA backend, and the emulated unit | nothing |
| The library policy | `Caps::has_cublas`, set by the resolver, and cleared by the emulated unit | one field per backend: under `--config=sim` the reference backend still reports the resolver's value |
| The CPU backend | every seam entry, and the fused RmsNorm pair | nothing |
| The API interposer | the runtime, the cuBLAS, and the cuBLASLt families | a numeric answer |
| The emulation engine | a test library, beside the CPU backend | the seam: no target answers it under `kernels::` |

The engine compares these families against the CPU backend: RmsNorm, every
code of the Pointwise family, the fp8 cast, the value gate, the attention
forward and backward on the arms `attention.cu` carries, the fused Muon phase
driver, the warpgroup GEMM body, `AdamW`, the embedding pair, the classifier
pair, `QkPrep`, `RowReduce`, `SpanReduce`, `GradNorm`, `ScalarDot`, `SumFp32`,
and the smear pair. The Hopper attention forward tile is the exception. Its
target compares it with a softmax in double that the test writes, and that
target links no CPU backend. Every comparison runs twice, in both schedule
orders, so a missing barrier is a mismatch and not a coincidence.

`tools/cuda_sim/coverage.json` states the status of every seam entry point, and
`//tools/cuda_sim:coverage_test` fails when the seam gains one with no row, when
the engine exports an emulated entry point no row claims, and when a row that is
not a full comparison states no reason or no gate. The table below is that
ledger, summarised.

It does not compare the flash family, the plain Muon path, `GemmScaledFp8`, or
the collective. The emulated forward of the seam still keeps the family. The
stand-in of the tile answers that the tile covers no shape there, and the
comparison above states the tile's own values. The flash family states its own
`mma.sync` and `ldmatrix`, which is the one exception to the rule below.

## Limits

| Limit | Reason | The gate that stays |
|---|---|---|
| The per-lane layout of a tile | the engine holds the slots a lane owns, so the values are right and the ownership is not proven | a GPU |
| A missing fence or a weak wait | no asynchronous step is deferred | a GPU |
| A spin wait on another thread's flag | the engine runs one fiber at a time, so a spin never yields to the scheduler | review, and a GPU |
| Registers, occupancy, bank conflicts, rate | the host has no such property | a GPU, and [profiling.md](profiling.md) |
| The call shape of a vendor library | the interposer records and does not compute | a GPU |
| A read of an uninitialized `__shared__ bool` | the poison byte is not a legal `bool`, so the read is visible and is still undefined by the language; the fill takes a real defect and stops hiding it behind zero | a GPU |
| A functional PTX interpreter | it is a large external dependency, and it does not target this toolkit | not a goal |
| A tensor-core accumulation order | only hardware has it | a GPU |
| A read past a tile the kernel stored by hand | the descriptor names a bare address, so the engine bounds the read with the block's window and not with the tile | a GPU |

A kernel passes a fragment only to the calls of the mechanism. A kernel that
reads one element of an accumulator by index depends on the vendor layout, and
the engine would agree with it by accident.

## See also

- [build.md](build.md): the layers, the build configurations, and the backends.
- [kernels.md](kernels.md): the seam, the kernel inventory, and the GEMM arms.
- attention.md [The Hopper path](attention.md#the-hopper-path): the Hopper path
  and its tile.
- [testing.md](testing.md): the test tiers, the trace, and the tolerances.
- [precision.md](precision.md): the fp8 design this document supports.
