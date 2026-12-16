# Emulation engine: CPU correctness for H100 and newer GPUs

Status: in progress. Phases 1 to 5 are implemented in this worktree; Phase 6 is partial and Phase 7 is deferred.
Owners: Simulator, Attention and Hand GEMM kernel agents, Oracle, Architect.
Retirement: move durable rules into `docs/emulation-engine.md` and
`docs/testing.md`, then delete this file.

## Goal

Run the real H100 and newer device code on CPU, compare it with the CPU
reference, and prove agreement with a real H100 or H200 on Modal. Make
correctness observable through one report and explicit engine counters.

## Constraints

- The hand GEMM needs bf16 or fp8, compute capability 9.0, `k % 16 == 0`, and
  `k >= 128` for a single-plane call.
- The Hopper attention tile needs bf16 or fp8, tensor cores, `head_dim` 128,
  `window_right == 0`, and `kv_len <= seq`.
- Small seam shapes cannot reach the tile or the hand GEMM.
- Device sources cache capability and launcher answers in static state. Use one
  profile per process.
- `backends/cuda/caps.json` is the single device declaration.

## Side-by-side agreement

One deterministic case manifest runs on two legs:

| Leg | Where | Build and profile | Report |
|---|---|---|---|
| CPU emulator | local CPU | `cudasim`, `--config=sim`, bf16, profile `h100` or `h200` | values and emulator counters |
| Real GPU | Modal H100 or H200 | `cuda`, bf16, architecture `sm_90` | same values and device identity |

Cases cover the seam families, the Hopper attention forward, backward, and row
dot, and the hand GEMM forms, stores, batch, and ragged edges. Each case states
its input hash, output size, and tolerance.

Each leg writes a JSON report with the manifest hash, leg identity, per-case
result, and counters. Identity states backend, profile, architecture, precision,
compute capability, GPU name, driver, and toolkit. Each case states the input
hash, reference bound, maximum absolute and relative error, and verdict.

The comparator fails on a missing or skipped case, a changed input hash, an
identity mismatch, a failed reference bound, or a simulator value outside the
case tolerance around the real GPU value. It prints one table of case,
identity, worst absolute and relative difference, and verdict. A mutation test
must prove that the comparator rejects a changed value.

## Implementation order

### Phase 1: profile-driven runtime

Owner: Simulator.

1. Resolve the active `DeviceProfile` from `NANOCHAT_PROFILE` in one helper.
   Keep the `h100` default and the named error.
2. Use it in `emu_caps.cc` and `emu_runtime.cc` for capability, shared memory,
   thread limit, warp size, and occupancy. Keep engine-only multiprocessor and
   active-block answers and label them as such.
3. Test every declared profile against `GetCaps`, runtime attributes, and
   launch-limit refusals.

Gate: `tools/nanochat test --profile h100 //tools/cuda_sim/emu:profile_runtime_test`.

### Phase 2: Hopper attention through the seam

Owner: Simulator, Attention kernel agent, Oracle.

1. Link the real Hopper attention forward and backward into `:emulated_kernels`
   for bf16 and fp8. Keep the stand-in only for builds without the tile.
2. Compile the real `attention_row_dot.cu` body in the emulated build through
   an emulated architecture guard.
3. Add a seam case with `head_dim = 128`, short `seq`, `kv_len <= seq`,
   `window_right = 0`, and causal masking. Run both schedule orders and assert
   that the Hopper launcher ran.
4. Compare the row dot and backward with the host reference. Update the ledger
   rows and document counts.

Gate: `--profile h100 --config=bf16 //tests:kernel_emu_test` and
`//tools/cuda_sim:coverage_test`.

### Phase 3: hand GEMM through the seam

Owner: Simulator, Hand GEMM agent.

1. Compile `gemm.cu` and `gemm_wgmma.cu` at bf16 and fp8. Rename their seam
   entries with a dedicated prelude to `EmuGemm` and `EmuGemmWgrad`. Add ledger
   rows.
2. Route emulated `Gemm` and `GemmWgrad` to the hand body for device-valid
   builds. Keep the CPU reference in an explicit reference harness for small
   shapes.
3. Match the device refusal message for a wrong architecture, `k % 16 != 0`, or
   `k < 128`.
4. Compare three forms, both stores, batch above one, ragged edges, and both
   schedule orders. Add a small graph case with `head_dim = 128`,
   `hidden_dim % 128 == 0`, and every linear contraction at least 128.

Gate: the device seam test, GEMM comparison, and graph case under
`--config=cudasim --config=sim --config=bf16 --profile h100`.

### Phase 4: device suite and observability

Owner: Oracle, Architect.

1. Add the Hopper attention tests to the kernel suite.
2. Add a `sim_device` suite with the device seam, GEMM comparison, Hopper
   attention tests, bf16 device graph, and profile runtime test.
3. Make `tools/nanochat test --profile DEVICE --suite device` select `cudasim`,
   `--config=sim`, and the profile precision.
4. Emit the common report with case errors, launch counters, element reads,
   window reads, poison coverage, and coverage summary. Add a test for required
   report fields.
5. Document report fields and pass rules in `docs/emulation-engine.md` and
   `docs/testing.md`.

Gate: `tools/nanochat test --profile h100 --suite device`.

### Phase 5: side-by-side Modal agreement

Owner: Simulator, Python surface, Oracle.

1. Add one shared agreement source under `tests/`. Build it for the emulated
   backend and the Modal CUDA image.
2. Add H100 and H200 Modal functions and a local entry point that runs the CPU
   leg, runs the Modal leg, and compares the reports. Write reports and outputs
   under the run volume.
3. Add the H200 declaration to `backends/cuda/caps.json` with Hopper capability
   and H200 memory and rates. Update profile, matrix, and interposer tests.
4. Add the comparator mutation test. Reject a missing case, changed input hash,
   identity mismatch, failed bound, and out-of-tolerance value.

Gate: comparator test, then one agreement run on H100 and one on H200.

### Phase 6: newer architectures

Owner: Simulator, Architect.

1. Add an architecture table that maps each declared device to one instruction
   arm. Start with Hopper for H100 and H200. Refuse a profile with no arm.
2. Add build and CLI architecture selection and resolve suffixes such as
   `sm_90a` and `sm_100a`.
3. Add cluster launch, cluster shared addressing, multicast copies, and direct
   named-barrier and `setmaxnreg` cases when a Hopper kernel needs them.
4. Add a Blackwell arm only with matching kernels. Map its matrix and tensor
   memory instructions separately.
5. Derive the emulated source list from device targets. Fail on a device source
   with no emulation route or ledger row.

Gate: profile matrix, architecture dispatch test, coverage test, and one
agreement run per declared architecture.

### Phase 7: optional deferred asynchronous checks

Owner: Simulator.

Add an opt-in strict mode for pending copies, `mbarrier` bytes, and `wgmma`
groups. Fail on a read before completion or a wrong phase wait. Add mutants for
a missing wait, fence, and transaction count. Keep the current immediate mode as
the default.

## Decisions

1. **Invalid device shape:** the emulated backend stops as the device does. The
   small-shape tests use the explicit reference harness.
2. **H200 scope:** both H100 and H200 are in scope. Both legs run one case
   manifest.
3. **Agreement cadence:** the CPU comparator runs on every change. The Modal run
   runs at wave boundaries.
4. **Strict asynchronous checks:** deferred. The hardware gate covers waits,
   fences, accumulation order, and per-lane layout until the strict mode lands.
