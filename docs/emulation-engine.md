# Emulation engine

The emulation engine runs the device sources of `nanochat.cpp` on a host
computer. It needs no toolkit, no driver, and no GPU. It answers as the device
that a declaration row names, and it compares each result with the CPU backend.

Three parts can answer as a device: the CPU backend, the emulation engine, and
the API interposer. The two backends compute. The interposer only proves: it
records each call, it checks the call shape, and it returns.

The CUDA backend builds for Hopper and newer, and this host holds no Hopper
device. The engine is therefore the only way to check a Hopper build here.

## The problem

A device path can fail in four ways. A GPU reports the first three in silence:
it reads a poisoned buffer and it returns a number.

| The failure | The consequence |
|---|---|
| A wrong value | a bad rounding or a bad reduction order |
| A wrong address | a read leaves a staged panel, a tile, or the block window |
| A wrong stage | a barrier is missing, or a copy lands after its use |
| A wrong call | a bad launch limit, copy direction, or library argument |

Each answer replaces one layer, and it proves what that layer can hold.

| Level | What it replaces | What it proves |
|---|---|---|
| The library | the runtime and the vendor math libraries | the call shape, and nothing numeric |
| The language | the device language | the arithmetic, the addressing, the staging |
| The seam | the backend | nothing about the device |

## The design

Six rules hold the whole.

1. **The CPU backend arbitrates every value.** The engine changes device
   behaviour, and it never changes a number.
2. **One rounding serves both.** `include/nanochat/fp8.h` holds the encoding,
   the decoding, and the round trip, so a comparison is exact by construction.
3. **The interposer computes nothing.**
4. **A backend delegates what it cannot serve,** to `cpu`, in the same binary.
5. **A rate, an order, and a schedule belong to a GPU**
   ([profiling.md](profiling.md)).
6. **A kernel reaches an accelerator instruction through a named header, and
   the engine maps that header.**

Rule 6 keeps the vocabulary at about a dozen names. The tree now holds no
exception. The last one was the bf16 flash backward, which stated its own
`mma.sync` and `ldmatrix`. Those two kernels left the tree, and the two kernels
that replaced them reach the warpgroup instruction through `hopper_ops.cuh`. So
every fused kernel has an emulated comparison ([Coverage](#coverage)).

## The device answer

Four layers hold the answer, and every backend shares them.

| Layer | Holds |
|---|---|
| The declaration | one row per device, in `backends/*/caps.json` |
| The resolver | `CapsFromProfile`, one answer from one row |
| The seam | the closed interface of `nanochat/kernels.h` |
| The library policy | which seam entries a backend serves, and which it delegates |

A row states the compute capability, the memory size, the block limits, the
rates, and the feature bits of one device, and the resolver returns it as a
`Caps`. Two facts cannot come from a row: the device index, and whether a vendor
math library serves a matrix multiply. A backend states both, and
`tools/cuda_sim/emu/emu_caps.cc` states index 0 and no vendor library for the
engine.

A backend is compiled for the architecture it targets. This command builds every
device source and stops:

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

The set is one 64-bit mask, and [the capability
bits](contract.md#the-capability-bits) name each bit. A boolean does not compose,
and each new boolean touches a shared header. A device with no fp8 path declares
neither `fp8_storage` nor `fp8_gemm`, so the model runs its dense path or it
fails with a named gap.

The planner resolves once, when it builds the plan. A rejection lists the missing
bits and the consequence, and it never reports "unsupported device". The planner
logs the plan and `tools/nanochat doctor` prints it, and no device becomes the
default through registration.

A plan has one dimension more than a model has: `(model, device, graph)`. Decode
and training want different choices on one device, and a mesh run wants one plan
per rank ([model.md](model.md#the-device-and-graph-plan)). A plan is pure, so a
test builds one for a fabricated mask, and that is what lets this tier prove a
device path before the device exists.

## The three backends

A backend is one implementation of the seam beside one library policy.

| Backend | The implementation | The declaration | The library policy |
|---|---|---|---|
| `cpu` | the loops of `backends/cpu/` | a row names it | serves the matrix multiply itself |
| `cudasim` | the device sources, compiled by the host compiler | `emu_caps.cc` answers, and no row names it | delegates every library entry to `cpu` |
| `cuda` | the same sources on the GPU | the GPU properties match a row | the hand body, and a shape it cannot judge stops at the host |

The collective seam has one implementation per backend and no vendor library, so
the interposer needs no collective mock ([distributed.md](distributed.md)).
`EnumerateDevices` and `SelectDevice` are not seam entries: `src/dist`'s select
names the backend as their provider, and the emulated answer is the reference's
one host device.

## The API interposer

The interposer is a shared library that exports the CUDA runtime, cuBLAS, and
cuBLASLt symbols. `tests/cuda_sim_preload_test.sh` preloads it, so the dynamic
linker binds the calls of `device.cu`, `gemm.cu`, and every launch stub to it.
The runtime and launch groups are the production path; the cuBLAS groups are the
mock's own coverage, because no device source calls a vendor library now.

It serves host memory from `malloc` and `free`, it maps `cudaMemcpy` to `memcpy`
and `cudaMemset` to `memset`, and it never calls the real runtime. The real
`libcudart.so.12` may stay loaded, because the binary has a `NEEDED` entry for it,
and no call reaches it. A version script pins the exported set, so the symbol gate
reads the exact version nodes from `readelf -V`.

The compiler emits the kernel launch stub, and a macro cannot redirect it, so the
interposer intercepts the runtime launch call and the fat-binary hooks at load
time. The mock `__cudaRegisterFatBinary` returns a non-null token, because the
registration hooks pass it back. The mock `cublasCreate_v2` returns a non-null
handle for the mock's own cases; no production source creates one now.

### The symbols it exports

The version nodes are `libcudart.so.12`, `libcublas.so.12`, and
`libcublasLt.so.12`. The mock covers six groups: memory and device; launch;
cooperative; cuBLAS; cuBLASLt; and streams, events, and graphs. A production
binary reaches the runtime and launch groups; the two vendor-library groups are
kept for the mock's cases and the symbol gate. `check_symbols.py` reads the
version script as the required set, compares the mock with the undefined symbols
of a real CUDA binary, and fails on a missing name. The version script is
therefore the one list, and this section states only the groups.

Two answers are the design's. `cudaDevAttrCooperativeLaunch` answers **0**, and
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` answers **1**. A run therefore
takes the **phase loop** of the fused Muon path: one launch for each phase
execution, and no grid barrier. It is also the only driver the engine can run,
because the engine runs one block at a time. The cooperative stub records each
call, so a test asserts that a driver attempted one.

`cublasGemmEx` is the one-batch form of `cublasGemmStridedBatchedEx`. The mock
keeps both as its own cases, which `//tests:cuda_sim_test` drives directly; no
device source reaches them now that `gemm.cu` routes every product to the hand
body.

### The rules it checks

| Check | Rule |
|---|---|
| Binding canary | the first log record names the declared device |
| Container bounds | every pointer range is inside a live allocation |
| Launch limits | `blockDim` is within the declared limit, and every grid dimension is positive |
| Shared memory | the dynamic size is within the limit, and a size above 48 KB follows the matching attribute call |
| cuBLAS compute type | a GEMM on a tensor-core device accumulates with `CUBLAS_COMPUTE_32F`, and the legacy algorithm enum is reported as legacy |
| Transpose and leading dimension | `lda`, `ldb`, and `ldc` agree with the transpose flags |
| Handle order | `cublasCreate` runs before any cuBLAS call, and a destroyed handle is not reused |
| Copy direction | the kind matches the source and the destination |
| fp8 operands | on an fp8 device the operands are `CUDA_R_8F_E4M3` or `CUDA_R_8F_E5M2`, the accumulator is `CUDA_R_32F`, and each operand carries a finite scale above zero |
| fp8 capability | no fp8 call appears on a device without the fp8 bits |

The interposer writes one JSON record for each call: the name, the arguments, the
verdict, and the declared device. A test asserts named invariants, and it
normalizes every pointer value.

### What it does not do

The interposer records and validates, then it returns. It computes nothing, so
the numerical results come from the CPU backend. The two runs stay separate: the
interposer proves the call shape, and the CPU backend proves the values.
[The emulation engine](#the-emulation-engine) unites the two for one kernel. The
numerical CUDA tests never run under the interposer, because they compare values
that an API-only library cannot supply.

## The emulation engine

The engine compiles the real device sources with the host compiler, it runs them
on the host, and it compares each result with the CPU backend.

### How one kernel runs

1. **The host compiler compiles the device source.** A build rule copies each
   `.cu` file to a `.cc` name, because the C++ rules of Bazel take no `.cu`
   file.
2. **A prelude stands in front of the translation unit.** It replaces the backend
   launch call with a host launcher. It prefixes the seam entry points, so the
   emulated code links beside the CPU backend in one binary.
3. **A block runs as a set of fibers.** Each device thread becomes one
   cooperative fiber on the launching thread. The threads share the block memory
   and they meet at a barrier, and they do not need to run in parallel. The
   launcher fills every mapped `__shared__` object with a poison byte before each
   block. A read of a location the kernel never wrote then fails a comparison
   instead of agreeing with zero.
4. **Blocks run one at a time,** in `(z, y, x)` order. A block that cannot
   release a barrier stops with a diagnostic. A thread that spins on a flag
   another thread writes never returns to the scheduler, so that form does hang,
   and no device kernel in the tree writes it.
5. **The engine defers nothing.** A commit, a staged copy, and a barrier wait
   complete where they are written.

The fill in step 3 reads one named section, and two compiler facts decide what
lands in it. A function-local static with vague linkage -- the local of a
template or of an `inline` function -- is given a `UNIQUE` symbol, and GCC 13
and newer put that symbol in the named section, where `ld.bfd` refuses two of
them at once; GCC 12 instead gives it a section of its own and drops the one the
mapping asks for, which takes the object out of the fill in silence. The emulated
units are therefore compiled `-fno-gnu-unique` (`tools/cuda_sim/emu/BUILD.bazel`,
`_EMU_LINKAGE_COPTS`), and a device source declares scratch memory in a plain
accessor of internal linkage rather than in a template
(`backends/cuda/kernels/device_utils.cuh`, `ReduceSumScratch`).
`//tools/cuda_sim/emu:mma_emu_test` asserts that the reduction scratch is inside
the filled range, so a future change to either half is a failure and not a
silence.

Step 3 makes one launch need one host task, so a block of hundreds of threads runs
inside the test sandbox. Step 5 removes the second thread of control, and a second
thread of control is a scheduler, and a scheduler is a performance model.

### The language it maps

The engine maps language names, and it maps no instruction (rule 6).

| Group | Names | The host meaning |
|---|---|---|
| Qualifiers | `__global__`, `__device__`, `__restrict__`, `__launch_bounds__`, `__grid_constant__`, `__align__` | empty |
| Geometry | `threadIdx`, `blockIdx`, `blockDim`, `gridDim` | one plain struct for each fiber |
| Block memory | `__shared__`, `extern __shared__` | a static array, or a pointer to the block buffer |
| Cooperation | `__syncthreads`, `__shfl_xor_sync`, `atomicAdd` | a barrier, a shuffle window, and a host atomic |
| Arithmetic | `__nv_bfloat16`, the fp8 types, `rsqrtf` | the project `Bf16` and fp8 types, and `<cmath>` |
| Memory and runtime | `Alloc`, `Free`, `Memcpy`, `Memset`, `Synchronize` | the host's memory |
| | `cudaFuncSetAttribute`, `__threadfence` | accepted, and empty, because no step is deferred |
| | `cudaDeviceGetAttribute`, `cudaGetDriverEntryPoint` | the Hopper answers, and the emulated `cuTensorMapEncodeTiled` |
| Vector types | `float4`, `uint4`, `int4` and their pairs, and their `make_` forms | the vendor alignments |
| | `__byte_perm` | four byte selects; a nibble above seven is refused |

The device sources use a small part of this table. They call the C library
arithmetic functions, the four geometry structs, and the two block-memory forms.
They use one shuffle, one atomic, and the qualifiers that a parameter and a shared
array state.

### The Hopper mechanisms

`hopper_ops.cuh` is one interface with three arms: the device arm compiles the
instruction, a host pass compiles an empty arm, and the emulation arm is the host
mapping. `emu_prelude.h` selects the third.

| Mechanism | The device | The emulation |
|---|---|---|
| The warpgroup product | `wgmma.mma_async` | each thread computes the accumulator slots its lane owns, from the measured lane map |
| The descriptor | sixty-four bits of fields | the same fields, decoded; a field or an offset that does not fit is refused |
| The tiled copy | `cp.async.bulk.tensor` | the box of the map, with the 128-byte swizzle and a zero fill past an extent |
| The `mbarrier` object | eight bytes of shared memory | the same eight bytes, and a wait that the scheduler tests again |
| The named barrier | `bar.sync id, count` | an arrival count in the block runtime |
| The register budget | `setmaxnreg` | accepted, with no effect |
| The staged region | none | a bounds check on every operand read, against a declared panel, a filled box, or the window of the block |

The staged-region check is the highest value in this table. A GPU reads past a
staged region in silence, and the engine stops with the descriptor, the layout,
the row, and the region.

`//tools/cuda_sim/emu:hopper_emu_test` covers five of the seven rows. The named
barrier and the register budget have their host arm and no case there. The Hopper
attention forward tile states all seven, and
`//tools/cuda_sim/emu:attention_hopper_emu_test` compares it against a softmax in
double.

### The block's window

A block's window is the dynamic shared memory that its launch states. The engine
derives the window and it never registers it, because a kernel that stores a tile
by hand names it to no device call. `kWindowTokenBase` states the first byte of
the window, and it is a kilobyte. The low ten bits of a token are therefore the
low ten bits of the offset that `Swizzle128` permutes.

A pointer converts in three steps, and the first step that holds it answers. The
order is a declared panel or a filled box, then the window, then a one-byte
placeholder for a host buffer. A read from a declared panel into the window
stops, because a declared operand may not leave every declared region.

The descriptor states its address in fourteen bits of sixteen-byte units, which
holds addresses under two hundred and fifty-six kilobytes, so the window takes the
head of that space.

A registered window would be the wrong model. The first containing region answers,
so a window registered before the panels would answer for every address inside it.
The panels would then lose the bounds of the check that found three addressing
defects.

### What it resolves instead of emulating

The engine emulates no matrix multiply inside a device source. The emulated
library declares no General Matrix Multiply, so the call links to the CPU backend
in the same binary.

| Call | In the emulated build |
|---|---|
| `Gemm`, `GemmWgrad` | the CPU backend |
| `GemmScaledFp8` | the CPU backend; the CUDA entry states the withdrawal and stops, so there is no device body |
| `Alloc`, `Free`, `Memcpy`, `Memset` | the host runtime of the engine |

A kernel that calls the seam gets a real value, and no device source needs a
stand-in. The delegation is the rule and not a workaround.

## What the model needs

Each feature sets a floor for the vocabulary, and the removal of one row stops the
model being expressible.

| Feature | The floor |
|---|---|
| The norms, the pointwise codes, the optimizer, the smear | geometry, block memory, a block barrier |
| The softmax reductions, the attention masks | the warp shuffle, because a reduction over a warp depends on the lane order |
| The attention tile, the grouped-query widening | `blockIdx` in three dimensions, and the dynamic block buffer |
| Embedding scatter-add, the gradient norm, the span reduction | an atomic add |
| The rotation of the query and the key | the two constant tables, which the pointwise parameters carry |
| Sliding window, the fused query and key preparation | arithmetic only, and a second buffer in the same launch |
| bf16 storage | the compute type and its rounding, which sets the tolerance |
| The fp8 layer set | the conversion intrinsics, through the one shared header |
| The Hopper attention forward, the fused Muon phase loop | the warpgroup product, the tiled copy, and the descriptor |

Two items are load bearing. Lane identity is one, because the shuffle and the
accumulator slot both name a lane. The staged-region bound is the other, because
a GPU gives no such check.

## bf16 and fp8

One header, `include/nanochat/fp8.h`, holds the encoding, the decoding, and the
round trip for both formats. The CPU backend and the engine include it, so the two
convert through one implementation and the comparison is exact by construction. A
second implementation would break that property. The scale stays on the host side:
the backend applies the scale, rounds, and unrounds, and the accumulator stays
fp32.

### The conversion intrinsics

`tools/cuda_sim/emu/cuda_fp8.h` maps the six intrinsics of `<cuda_fp8.h>`: the two
`__nv_fp8_*` types, `__nv_cvt_float_to_fp8`, `__nv_cvt_fp8_to_float`,
`__nv_cvt_fp8x2_to_half2`, and `__nv_cvt_halfraw2_to_fp8x2`. A scalar conversion
calls the shared rounding function, and a packed form converts twice and then
packs.

### The scaled GEMM

`GemmScaledFp8` is withdrawn. The CUDA entry prints the withdrawal and stops; it
reaches no library, and there is no device arm to name. The CPU backend computes
the only numeric answer, while the interposer keeps the `cublasLtMatmul` call
shape as a mock case. The fp8 layer set is the eligible matrix multiplies of
[precision.md](precision.md), and `src/graph/fp8_policy.h` states the rule.

`backends/cuda/caps.json` records each device's dense rates and the features this
backend promises on it. `//tests:device_profile_test` holds three rules over that
declaration. A device that promises fp8 records its rate; a recorded rate does not
imply the promise, because a rate is what the silicon can do and a feature is what
the backend offers. An fp8 device reports compute capability 8.9 or higher. An
fp8 build on a device is refused at startup by `BuildPrecisionRefusal`, which
`src/harness/commands.cc` applies to every subcommand before the first step, so the run
stops with a message instead of dying inside an eligible multiply. No arm can be
named, because the vendor fp8 arm left the tree with the rest of the vendor
mainloop. The `fp8_storage` and `fp8_gemm` pair is absent from every entry,
because this revision withdrew the tier and a declaration may not promise what
the tree does not serve.

### The numeric trace

One fixture carries a section for each precision, and two legs read it: the CPU
backend at fp8, and the engine at fp8. Both compare exactly against the fp8
section, and neither needs a GPU.

The GPU leg is retired with the chain's, and for the same reason. The pointwise
floor ends a run whose narrowest pointwise pass moves less than one launch of
traffic, and this trace is pinned to the shape of its committed golden.

The fp8 discrete results compare byte for byte. The trace also records the four
computed means of each section — the training loss of each step, the evaluation
bits per byte, the SFT loss, and the RL loss — and those compare through the one
relative bound that `tests/numerics_trace.h` states. The rest of the
floating-point bounds are the fp8 parity bounds of [testing.md](testing.md). The
bounded-mean bound is wide, and it must be: fp8 carries three mantissa bits. The
greedy identifiers stay exact, because a greedy step is a comparison and not an
accumulation, and the loss is the quantity that a mean hides the rounding in.

## Coverage

`tools/cuda_sim/coverage.json` holds one row for each of the 35 entry points of the
seam, and one row for each export of the engine. An export that is not a seam
entry point gets its row in the ledger's auxiliary map, and the counts below
cover both. `//tools/cuda_sim:coverage_test` fails on three cases. The seam gains
an entry point with no row. The engine exports an entry point that no row claims.
A row that is not a full comparison states no reason or no gate.

| Status | Count | Meaning |
|---|---|---|
| `compared` | 34 | the emulated device code is compared with the CPU backend in full |
| `delegated` | 8 | the library policy or the host runtime serves the entry point |

Every comparison runs twice, in both schedule orders, so a missing barrier is a
mismatch and not a coincidence. The ledger has no `partial` row: the Hopper
attention forward and backward and the hand GEMM entry are compared through the
seam at bf16 as well as through their own launchers.

Three sources also have a comparison target of their own: `gemm_wgmma.cu`,
`attention_hopper.cu`, and `attention_hopper_bwd.cu`. The row dot body is part
of the emulated backward comparison. `collective/native_sync.cu` has no
comparison target of its own.

The replay reaches the same seam entries in one step and in a training step's
own order, so a divergence names the entry and not the stage, and it compares a
fused composition against the composition it replaces on one input, which no
per-kernel comparison can do.

So the engine proves the seam. `--config=cudasim` links
[the three backends](#the-three-backends) `cudasim` backend, and
`//backends/cudasim:seam_test` runs the reference's own analytic identities and
finite-difference checks against what it serves.

### The graph

The same backend now runs the model. `//src:model` links `cudasim` through the
same `select` that names the other two, so a build states the backend and every
driver, command, and test in the tree then reaches the device sources
(`src/BUILD.bazel`, the `model` library). Two runs prove it:

```bash
tools/nanochat test --config=cudasim --suite graph
tools/nanochat test --config=cudasim --config=sim //tests:oracle_test
```

`//tests:sim_graph` carries `//tests:oracle_test` and
`//tests:sim_numerics_test`. The oracle reads the same committed fixture the CPU
gate reads and checks the forward, the backward, and the first optimizer step,
so it compares the emulated graph against an independent golden and not against
itself. Measured on the twelve-vCPU host: 10.2 s for the fused forward, 1.2 s
for the attention parity, and 77.9 s for the harness, which is why that target
is `size = "moderate"` and not `small`. `sim_numerics_test` adds 21 s and pins
that a capability answer moves no value.

Two facts follow from the fixture shape and are not defects:

- the committed fixture uses `head_dim` 4, so it takes the dense and the batched
  attention arm; the device-shaped seam test reaches the Hopper tile at `head_dim`
  128 and bf16;
- the fp32 control build keeps the reference matrix multiplies; the bf16 device
  suite routes the hand GEMM body through the seam and compares it with the
  reference.

`--config=sim` is part of the pair and not an extra. It compiles the pointwise
floor out, and the emulated answer is a host whose traffic is zero, so a product
built with `--config=cudasim` alone stops at its first model step.
`tools/nanochat build --backend=cudasim` now states both configs.

The post-training RL and SFT paths now have their own compact gates, and a
compact numeric trace covers all phases on the emulator; the full ten-layer
numeric trace still stays on the CPU loop because it costs 211 s on the
reference loops.

### RL and post-training

The RL objective has two layers to check. The Python bridge builds the shifted
target rows and the advantages; the C++ step and the device sources compute the
weighted classifier backward and the optimizer update. The emulation tier checks
both layers with separate gates:

- `//tests:rl_trace_test` runs a compact trace at two layers, hidden 128,
  sequence 32, four greedy rollouts, four sampled targets per row, and two
  optimizer steps. The committed fixture `tests/data/rl_trace.bin` records the
  exact prompts, sampled ids, shifted targets, weights, valid-target count, and
  divisor, beside bounded means for the loss, gradient norm, parameter L2, and
  advantages. The same test runs on the CPU reference and on
  `--config=cudasim --config=sim`.
- `//python:rl_emulated_test` drives the real `nanochat_cli rl_worker` through
  `nanochat_cpp.rl.run`, with the backend selected by the build. It compares the
  loss, gradient norm, and mean rewards against the committed CPU golden
  `tests/data/rl_emulated_golden.json`, then resumes from the saved RL
  checkpoint and checks the next step number and stage metadata.
- `//tests:replay_test` records a second `ClassifierForward` and
  `ClassifierBackward` call with a shifted sampled target set, ignored prompt
  rows, and a non-uniform `row_scale` array. The replay compares that weighted
  RL classifier call with the CPU reference and a fault injection names the
  call.

`//tests:numerics_emulator_test` runs a compact numeric trace at two layers,
sequence 8, with one training step, one evaluation batch, a small generation
phase, SFT, and RL. The committed CPU fp32 golden is
`tests/data/numerics_emulator.bin`; the same test compares the selected
backend, including `--config=cudasim --config=sim`.

`//python:sft_emulated_test` packs one small shard, warm starts the real
`nanochat_cli sft` driver, runs one iteration, and checks the saved SFT
checkpoint metadata on the selected backend.

`//python:rl_test` covers the streaming rollout protocol and calculator tool
forcing with a fake worker. The emulator does not prove the Python bridge's
own target construction, the reward formula, or the Python calculator parser;
the host-side tests pin those rules.

## How to verify

```bash
# The whole seam, served by the emulated backend, under the reference's own
# identities. This is the backend gate.
tools/nanochat test --config=cudasim --config=sim //backends/cudasim:seam_test

# The graph, the oracle, and the capability answer on a declared device.
tools/nanochat test --profile h100 --suite correctness

# The model, from the device sources, against the committed fixture.
tools/nanochat test --config=cudasim --suite graph

# Every kernel against the CPU backend, the coverage ledger, and the replay.
tools/nanochat test --profile h100 --suite kernel

# The device-shaped seam, Hopper attention, hand GEMM, profile runtime, and
# bf16 kernel comparison.
tools/nanochat test --profile h100 --suite device

# The compact RL trace and compact numeric trace: CPU and emulated device
# sources compare against committed fixtures.
tools/nanochat test //tests:rl_trace_test
tools/nanochat test --config=cudasim --config=sim //tests:rl_trace_test
tools/nanochat test --config=cudasim --config=sim //tests:numerics_emulator_test

# The real SFT and RL worker bridges, checkpoint resume, and CPU golden on the
# selected backend.
tools/nanochat test --config=cudasim --config=sim //python:sft_emulated_test
tools/nanochat test --config=cudasim --config=sim //python:rl_emulated_test

# One step, recorded against the reference and replayed on the device sources
# (including the weighted RL classifier path).
tools/nanochat test //tests:replay_test

# The API conformance and the symbol gate.
tools/nanochat test --profile h100 --suite api

# The device sources at bf16, the fp8 rounding, and the tensor-core GEMM.
tools/nanochat test --profile h100 --suite kernel --config=bf16
tools/nanochat test --profile h100 --suite fp8 --config=fp8
tools/nanochat test --profile h100 --suite gemm

# The Hopper attention forward tile against a softmax in double.
tools/nanochat test //tools/cuda_sim/emu:attention_hopper_emu_test

# The tier's own failure mode: a deliberately broken copy of `rms_norm.cu`
# that the comparison must reject, and the two interposer rules that answer a
# failure instead of a record.
tools/nanochat test //tools/cuda_sim/emu:mutation_test //tests:cuda_sim_test
```

| Run | What it proves |
|---|---|
| `--suite api` | the call shape, under `LD_PRELOAD` |
| `--suite gemm`, `attention_hopper_emu_test` | the hand tile and the Hopper tile, on their own launchers |
| `--suite device` | the device-shaped seam, Hopper attention, hand GEMM, profile runtime, and bf16 kernel comparison |
| `--suite graph` | the model: forward, backward, and one optimizer step against the committed fixture |
| `coverage_test` | the ledger matches the seam and the exports |
| `//backends/cudasim:seam_test` | the seam the emulated backend serves, against the reference's identities |
| `mma_emu_test` | the reduction scratch inside the poison fill, and the four `wmma` layouts |
| `mutation_test` | that the comparison, its bound, and the launcher reject a one-token defect in a production kernel |
| `cuda_sim_test` | the interposer's rules, as positive and as negative cases: a bad leading dimension and an fp8 call on a device that declares no fp8 path are refused, not recorded as accepted |
| `replay_test` | the step's own shapes and order, one seam entry per verdict, the weighted RL classifier path, and the two arithmetic paths of one composition compared on one input ([testing.md](testing.md#the-per-composition-replay)) |
| `rl_trace_test` | the compact RL/SFT trace, its shifted target layout, and the bounded-mean comparison on the CPU and emulated backends |
| `numerics_emulator_test` | the compact numeric trace over training, evaluation, generation, SFT, and RL on the CPU and emulated backends |
| `//python:rl_emulated_test` | the real RL worker streaming bridge, checkpoint save and resume, and the CPU golden on the selected backend |
| `//python:sft_emulated_test` | the real SFT driver packing, warm start, and saved checkpoint on the selected backend |

`--profile` names the declaration row, and it sets `NANOCHAT_PROFILE`. Every suite
answers as that device: the reference backend reads the row, and the emulated unit
reads it through the same resolver. The api suite adds `LD_PRELOAD` and the log
path through its own wrapper, so it runs alone. A full matrix of gates is in
[testing.md](testing.md).

## Agreement with a real GPU

The side-by-side agreement check runs one deterministic case manifest on two
legs. The CPU leg runs the emulated device sources with `cudasim`,
`--config=sim`, bf16, and a declared profile. The Modal leg runs the CUDA
backend with bf16 on an H100 or H200 container. Both legs use the same inputs,
case identifiers, shapes, and tolerances.

The case manifest covers the seam families, the Hopper attention forward,
backward, and row dot, and the hand GEMM forms, stores, batch, and ragged edges.
Each case states its input hash and its tolerance. The reference is the CPU
reference or a double-precision host reference for the same input.

Each leg writes one JSON report. The report states:

- the manifest hash and case count;
- the leg identity: backend, profile, architecture, precision, compute
  capability, GPU name, driver, and toolkit;
- for each case: input hash, output size, maximum absolute error, maximum
  relative error, reference bound, and verdict;
- for the CPU leg: launch counters, element reads, window reads, and poison
  coverage.

The comparator passes when both reports name the same manifest and case set,
both legs pass their reference bounds, every identity matches the expected
profile, and each simulator value stays inside the case tolerance of the real
GPU value. It fails on a missing case, a skipped case, a changed input hash, an
identity mismatch, or an out-of-tolerance value. A mutation test changes one
value and requires the comparator to reject it.

The Modal leg writes its report and case output under the run volume. The CPU
leg writes its report beside the local run. The comparator prints one table of
case name, worst absolute difference, worst relative difference, and verdict.
The report is the record of one agreement run. The shared runner is
`//tests:device_agreement`, the comparator is `nanochat_cpp.agreement`, and the
Modal entry point runs a leg and calls the comparator.

## Correctness metrics and observation

The emulation tier reports these signals:

| Signal | Source | Use | Failure rule |
|---|---|---|---|
| Coverage summary | `tools/cuda_sim/coverage.json`, `//tools/cuda_sim:coverage_test` | number of `compared`, `delegated`, and `partial` seam rows | missing row, unclaimed export, or missing reason or gate |
| Case error | comparison tests and the agreement report | maximum absolute and relative error per case | value above the case bound |
| Replay verdict | `//tests:replay_test` | per-entry propagated and isolated result | divergence at an entry |
| Launch geometry | `LaunchStats` in `tools/cuda_sim/emu/cuda_emu.h` | launches, total threads, maximum block threads, maximum dynamic shared memory, attribute and occupancy queries, cooperative launches | impossible geometry, wrong arm, or missing expected launch |
| Hopper operand reads | `ElementReads` and `WindowReads` | descriptor reads and reads answered by the block window | nonzero window reads for a declared operand; abort names descriptor, layout, row, and region |
| Poison coverage | `PoisonedSharedBytes` and `PoisonCovers` | bytes filled before each block and scratch inside the filled range | scratch outside the fill or stale read that passes |
| Fault rejection | `//tools/cuda_sim/emu:mutation_test` | deliberately broken kernel copy | mutant accepted |
| Hardware gate | `//tests:hw_gate_cuda_test` | cases run on the real device and skipped cases | first mismatch or missing expected case |
| Agreement report | side-by-side CPU and Modal legs | identity, manifest, per-case differences, and verdict | missing case, identity mismatch, or value outside tolerance |

The counters are diagnostic and not a rate claim. They show which emulated arm
ran and whether a bounds check or poison fill was active. A failing report names
the case and the counter that moved.

## Limits

| Limit | Reason | The gate that stays |
|---|---|---|
| The per-lane layout of a tile | the engine holds the slots that a lane owns, so the values are right and the ownership is not proven | a GPU |
| A missing fence or a weak wait | no asynchronous step is deferred | a GPU |
| A spin wait on a flag of another thread | the engine runs one fiber at a time, so a spin never yields to the scheduler | review, and a GPU |
| Registers, occupancy, bank conflicts, rate | the host has no such property | a GPU, and [profiling.md](profiling.md) |
| The call shape of a vendor library | the interposer records and does not compute | a GPU |
| A read of an uninitialized `__shared__ bool` | the poison byte is no legal `bool`, so the read is visible and the language leaves it undefined; the fill converts a real defect into a failure | a GPU |
| A functional PTX interpreter | it is a large external dependency, and it does not target this toolkit | not a goal |
| A tensor-core accumulation order | only hardware holds it | a GPU |
| A read past a tile that a kernel stored by hand | the descriptor names a bare address, so the engine bounds the read with the window of the block and not with the tile | a GPU |

A kernel passes a fragment only to the calls of the mechanism. A kernel that reads
one element of an accumulator by index depends on the vendor layout, and the engine
would agree with it by accident.

## See also

- [build.md](build.md): the layers, the build configurations, and the backends.
- [kernels.md](kernels.md): the seam, the kernel inventory, and the GEMM arms.
- attention.md [The Hopper path](attention.md#the-hopper-path): the Hopper path
  and its tile.
- [testing.md](testing.md): the test tiers, the trace, and the tolerances.
- [precision.md](precision.md): the fp8 design this document supports.
