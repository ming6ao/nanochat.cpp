# Emulation engine evaluation: CPU correctness for H100 and newer GPUs

Worktree: `/home/egrader/repos/nanochat.cpp.emulation-eval`
Branch: `emulation-eval` at commit `5b0bd08`.

## Goal

Use the CPU-only emulation engine to test correctness for H100 and newer
device targets. The engine must execute the real device code paths for those
targets and compare their results with the CPU reference.

## Current state

The emulation engine is substantial and works today.

- `tools/cuda_sim/emu` compiles the real device sources with the host compiler.
- The fiber scheduler maps CUDA threads, block memory, barriers, shuffles, and
  atomics onto one host thread.
- The Hopper mechanism header `backends/cuda/kernels/hopper_ops.cuh` has a host
  arm. It maps the warpgroup product, tensor map copies, `mbarrier`, named
  barriers, `setmaxnreg`, and staged-region bounds checks.
- `backends/cudasim` serves the seam from emulated device sources. It delegates
  the matrix multiplies to the CPU reference.
- `backends/cuda/caps.json` declares the `h100` row. The emulated capability
  answer `tools/cuda_sim/emu/emu_caps.cc` reads `NANOCHAT_PROFILE` and the
  declaration table.
- The coverage ledger currently reports 41 entries: 30 `compared`, 9
  `delegated`, and 2 `partial`.

Checks run in this worktree:

- `python3 tools/cuda_sim/check_coverage.py --root .` passes.
- `tools/nanochat test --profile h100 --no-compile --suite profile` passes.
- `tools/nanochat test --profile h100 --no-compile
  //tools/cuda_sim/emu:gemm_wgmma_emu_test
  //tools/cuda_sim/emu:attention_hopper_emu_test
  //tools/cuda_sim/emu:attention_hopper_bwd_emu_test` passes.

These checks prove the emulated kernels in isolation. They do not prove the
H100 path through the seam or the model.

## Gaps against the goal

### 1. The H100 attention and GEMM paths are not used by the seam or the model

`tools/cuda_sim/emu/BUILD.bazel` links
`:emulated_attention_hopper_absent` into `:emulated_kernels` instead of the
real Hopper attention tile and backward. `AttentionForward` and
`AttentionBackward` therefore take the batched fallback, not the Hopper path.
Both ledger rows remain `partial`.

`backends/cudasim/kernels.cc` sends `Gemm` and `GemmWgrad` to `CpuRefGemm`
and `CpuRefGemmWgrad`. The hand warpgroup GEMM body is tested only on its own
launcher. The model graph on `cudasim` therefore proves the composition and the
fallback paths, not the H100 tensor-core paths.

### 2. The default profiled test run does not execute the H100 gates

`tools/nanochat test --profile h100` runs `//tests:sim_host` or
`//tests:sim_all` at the default fp32 build. These suites have three gaps.

- `sim_all` excludes `sim_graph`. The model on `cudasim` needs the separate
  command `tools/nanochat test --config=cudasim --suite graph`.
- `sim_kernel` omits `//tools/cuda_sim/emu:attention_hopper_emu_test` and
  `//tools/cuda_sim/emu:attention_hopper_bwd_emu_test`.
- `sim_correctness` runs the CPU reference backend with simulated capabilities.
  It does not run the model through the device sources.

The `h100` profile also names `reference_precision` `bf16`, but the profiled
test command does not select `--config=bf16`. The Hopper attention predicate
requires `kComputeIsBf16`, so an fp32 profiled run can never reach it.

### 3. Device answers are hardcoded to Hopper 9.0

`tools/cuda_sim/emu/emu_runtime.cc` returns `9.0` from
`cudaDeviceGetAttribute` for every profile. It also uses one multiprocessor and
one active block per multiprocessor. `tools/cuda_sim/emu/cuda_emu.h` validates
launches against the constants `1024` threads and `227 KiB` of shared memory.

`GetCaps()` reads the selected profile, but the runtime attributes do not.
A profile for a newer device would report one capability through `GetCaps()`
and another through the driver query. `attention_hopper.cu` checks
`major == 9 && minor == 0`, and `gemm_wgmma.cu` checks the same pair, so a
newer profile cannot reach the Hopper code.

### 4. Newer architectures have no emulation arm

The engine maps the Hopper instruction set only. Newer NVIDIA targets use other
matrix instructions and resources. For example, Blackwell uses `tcgen05`
instructions and tensor memory. The engine also lacks cluster launch,
`cluster.sync`, distributed shared memory, and multicast bulk copies.

`backends/cuda/caps.json` declares only `h100`. The device list, matrix
generator, interposer tests, and profile commands all derive from this
declaration.

### 5. One device body is compiled out on the host

`backends/cuda/kernels/attention_row_dot.cu` guards its kernel body with
`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)`. The host compiler does
not define `__CUDA_ARCH__`, so the emulated body is empty. No exported ledger
row compares this kernel. A test that injects `row_dot` does not test the real
device pass.

### 6. Asynchronous behaviour remains outside the engine model

The engine completes every copy at the point of issue. It does not model
pending `mbarrier` transaction bytes, missing `wgmma.wait_group`, missing
fences, wrong transaction counts, or a ring that overlaps a store. These checks
stay hardware-only until the engine gains a deferred-operation model.

### 7. Emulated source selection is manual and incomplete

`tools/cuda_sim/emu/BUILD.bazel` lists each `.cu` source by hand. A new device
source can miss the emulation build without a gate that names it. The source
list and the architecture selection should derive from the device target and
the selected device profile.

## Recommended implementation order

### Phase 1: make the device profile the single runtime answer

1. Add one helper in the emulation package that returns the active
   `DeviceProfile` for `NANOCHAT_PROFILE`, including the default `h100` rule.
   Use it from `emu_caps.cc` and `emu_runtime.cc`.
2. Read `compute_major`, `compute_minor`, `max_threads_per_block`,
   `max_shared_memory_per_block`, `warp_size`, and `total_memory_bytes` from
   that profile in `cudaDeviceGetAttribute`, the launch checks, and
   `cudaFuncSetAttribute`.
3. Return a clear error when the profile has no emulation arm. Do not answer as
   Hopper 9.0 for another profile.
4. Add a unit test that runs the attribute and launch-limit checks for every
   declared profile row.

Acceptance: a declared profile answers the same capability through `GetCaps()`,
`cudaDeviceGetAttribute`, and the launcher. An undeclared or unsupported
profile stops with a named message.

### Phase 2: join the Hopper kernels to the seam and the model

1. Mirror the device `select()` in `tools/cuda_sim/emu/BUILD.bazel`. Link
   `:emulated_attention_hopper` and `:emulated_attention_hopper_bwd` into
   `:emulated_kernels` for bf16 and fp8 builds. Keep the stand-in only for
   builds that cannot call the bf16 tile.
2. Compile `backends/cuda/gemm.cu` and `backends/cuda/gemm/gemm_wgmma.cu` in the
   emulation package. Rename their seam entries with the prelude, for example
   `EmuGemm` and `EmuGemmWgrad`. Route the emulated backend to these entries and
   keep `CpuRefGemm` as the comparison oracle.
3. Fix the `attention_row_dot.cu` guard. Define an emulated architecture macro
   or move the guard so the host build compiles the real body. Compare the row
   dot against the host reference and call it from the emulated backward.
4. Add a seam case with `head_dim = 128`, a short sequence, `kv_len <= seq`, and
   `window_right = 0`. Assert that the Hopper arm ran and compare values with
   the CPU reference.
5. Add a bf16 model or block graph case that reaches the Hopper attention tile
   and the hand GEMM. The committed model fixture uses `head_dim = 4`, so it
   cannot reach the tile. Use a small shape that keeps `head_dim = 128`.
6. Update `tools/cuda_sim/coverage.json` and the two partial rows after the seam
   comparison passes.

Acceptance: `AttentionForward`, `AttentionBackward`, `Gemm`, and `GemmWgrad`
run the real bf16 Hopper device code in the emulated backend. The comparisons
against the CPU reference pass in both schedule orders.

### Phase 3: make one correctness command cover the selected device

1. Add a device-emulation suite or option that selects the emulated backend,
   `--config=sim`, and the profile precision. For `h100`, this is bf16.
2. Put the seam test, kernel comparisons, reduction comparisons, replay, both
   Hopper attention tests, the GEMM test, and the bf16 model graph in that
   suite. Do not leave `sim_graph` outside the device suite.
3. Make `tools/nanochat test --profile h100` run this suite, or print the exact
   separate commands if the backend selection stays manual.
4. Add a test that switches profiles in separate processes. Static caches in
   `attention_hopper.cu` and `gemm_wgmma.cu` bind the first profile in a
   process. Keep one profile per test process, or key those caches by profile.

Acceptance: one documented command proves the H100 path on a CPU-only host at
bf16.

### Phase 4: add architecture-aware emulation for newer targets

1. Add an architecture identifier and an emulation-arm table. Map each declared
   device to one instruction-set emulation arm. Start with `sm_90a` for Hopper.
   Add H200 if the tree supports it, because it shares the Hopper instruction
   set.
2. Make the emulated compile define the architecture macro the device source
   expects. Keep the existing Hopper emulation arm first in the preprocessor
   order. Add a build check that every architecture-conditional source selects
   the same arm in emulation and in the device build.
3. Teach `tools/nanochat` to resolve architecture-specific suffixes such as
   `sm_90a` and `sm_100a` from the declaration and target. Update the generated
   conformance matrix and the profile tests.
4. Add Hopper mechanisms that newer Hopper kernels need: thread block clusters,
   `cluster.sync`, cluster shared addressing, and multicast bulk copies. Add
   explicit cases for named barriers and `setmaxnreg`.
5. Add a Blackwell or later arm only with the matching kernels. Map the new
   matrix instructions and tensor memory operations first. Do not let the
   engine silently run Hopper emulation for a compute capability above 9.0.
6. Derive the emulated source list and architecture selection from the device
   build rules. Add a gate that fails when a device `.cu` source has no
   emulation route or ledger entry.

Acceptance: every declared device profile names a supported emulation arm. A
profile above the supported instruction set stops with a named gap. A new
architecture has a device kernel, an emulation arm, a comparison, and a ledger
row.

### Phase 5: strengthen asynchronous checks if the goal needs them

The current design completes each asynchronous step immediately. This is a
useful correctness choice, and it keeps the model simple. If CPU tests must
catch missing waits, fences, and transaction counts, add a deferred-operation
state machine. Record pending copies, `mbarrier` transaction bytes, and
`wgmma` groups. Fail when a consumer reads a value before its producer
completes. Keep the current immediate mode as a fast path for cases that do not
need this check.

## Remaining hardware-only limits

Keep the hardware correctness gate for these items:

- tensor-core accumulation order;
- per-lane fragment ownership;
- register count, occupancy, and bank conflicts;
- missing fences and weak memory ordering;
- a spin wait on another thread's flag;
- a read past a tile that a kernel stored by hand;
- a vendor library call that the interposer only records.

## Verification commands

```bash
cd /home/egrader/repos/nanochat.cpp.emulation-eval

tools/nanochat test --profile h100 --no-compile --suite profile
tools/nanochat test --profile h100 --no-compile \
    //tools/cuda_sim/emu:gemm_wgmma_emu_test \
    //tools/cuda_sim/emu:attention_hopper_emu_test \
    //tools/cuda_sim/emu:attention_hopper_bwd_emu_test
tools/nanochat test --config=cudasim --config=sim --no-compile \
    //backends/cudasim:seam_test

# After Phase 2, add the bf16 device-emulation command here.
```
