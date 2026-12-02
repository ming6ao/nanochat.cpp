# Testing

## Test tiers

| Tier | What | Cost | Scheduling |
|---|---|---|---|
| T0 CPU | reference kernels, workflow, oracle on CPU | ms–s | parallel, each under `t0-cpu` |
| T1 GPU correctness | tiny shapes (`B=2, T=8`), single kernel | < 100 ms | serialized via broker |
| T2 GPU parity | full oracle, loss curve, small training | seconds–minutes | serialized, exclusive |
| T3 GPU benchmark/profile | throughput, Nsight | minutes+ | scheduled, exclusive, native Linux |
| Emulation (CPU only) | one device declaration, and the three backends that answer as a device in it: `cpu`, `emu`, and the API interposer | ms-s | `t0-cpu`, no broker |

Rule: **the inner development loop is T0.** GPU tiers are gates, not iteration
tools. If you are waiting on the GPU to test logic, that logic should have
been tested on CPU. All tiers run under a resource profile; see
[sandbox.md](sandbox.md).

### The four conformance tiers

Four of the tiers above are the **conformance** tiers, and those four are the
Tier axis of the matrix in
[model-bringup.md](model-bringup.md#the-conformance-matrix):

| Tier | Proves | Needs silicon |
|---|---|---|
| `T0 CPU` | The reference semantics of every graph, on the CPU backend | no |
| `Emulation` | A declared device's behaviour, through the CPU backend, the emulated kernels, and the API interposer | no |
| `T1 GPU correctness` | One tiny shape per primitive (`B=2, T=8`) on the GPU | yes |
| `T2 GPU parity` | The full oracle, the loss curve, and a small training run, against the committed goldens | yes |

`T3 GPU benchmark/profile` is deliberately not among them: a throughput number
that moves is information, not a pass or a fail, so no matrix row is a
benchmark row.

**Tier per device, not tier per model.** This rule is what keeps a table of
models × devices × tiers from growing into a slow gate:

- `T0 CPU` for every model, always. This is the definition of conformant.
- `Emulation` for a declared device with no physical sample on this host.
- `T1 GPU correctness` for a device that has silicon here, at tiny shapes.
- `T2 GPU parity` only for the flagship model, at a wave boundary.

**Graph coverage is a column of every row.** A row names which of the five
graphs of [model.md](model.md) it proves. The minimum for a passing row is the
train step *and* decode; a complete row covers all five, and a row that skips
a graph names the one it skips. Without that column a model that runs its
train step and breaks in prefill looks green.

**The matrix is generated and checked, never maintained.** It is rendered by
`python3 tools/gen_matrix.py` from `models/*/spec.json` and
`backends/*/caps.json`, and the region is validated against the derivation
with `python3 tools/gen_matrix.py --check`. A row for an undeclared model, a
tier the tier
rule does not produce, a duplicate row, and a passing row that skips the train
step or decode all fail, with the offending label named.
`//tests:matrix_gate_test` runs the check in the T0 loop, so a hand-edited row
breaks a gate instead of drifting, and `tools/isolation_gate.py` is the
companion gate of [cross-package
non-interference](model-bringup.md#cross-package-non-interference): it
regenerates a model's fixtures, diffs them against the committed bytes under
`tests/data/models/<name>/`, and confirms every other model is unchanged.

### Emulation: the CPU-only tier

The emulation tier exercises H100-class behavior on a host without a Hopper
device ([emulation-engine.md](emulation-engine.md)). It takes no GPU queue, so
it runs like T0 -- under the `t0-cpu` profile, in parallel with other T0 work.
The suites are:

```bash
# Everything: oracle, training parity, API, emulated kernels, profile
# consistency. Every run is fp32 (docs/precision.md).
tools/nanochat test --profile h100
tools/nanochat test --profile t4

# One suite.
tools/nanochat test --profile h100 --suite correctness   # the CPU backend
tools/nanochat test --profile h100 --suite api           # API interposer
tools/nanochat test --profile h100 --suite kernel        # emulated kernels
tools/nanochat test --profile h100 --suite gemm          # emulated tensor-core GEMM
tools/nanochat test --profile h100 --suite profile       # device table

# The other emulation targets. The first compares what
# `//tests:kernel_emu_test` leaves: AdamW, the embedding lookup, the
# classifier, the smear, and the query and key preparation. The second
# compares the reduction entries, which are slower because each dispatches
# a few thousand blocks. The third is the coverage ledger of the seam.
tools/nanochat test //tests:family_emu_test
tools/nanochat test //tests:reduction_emu_test
tools/nanochat test //tools/cuda_sim:coverage_test

# The seam, served by the emulated backend, under the reference's own
# identities and finite-difference checks.
tools/nanochat test --config=cudasim --config=sim //backends/cudasim:seam_test

# The model, from the device sources: the forward, the backward, and the first
# optimizer step against the committed fixture, plus the capability-answer
# invariant. About 110 s, so it rides a wave boundary and not the per-commit
# gate.
tools/nanochat test --config=cudasim --suite graph

# Compile the CUDA backend for the target architecture, and stop.
tools/nanochat build --config=cuda --@rules_cuda//cuda:archs=sm_90 \
    --define=precision=bf16 //backends/cuda:device_compile
```

The reference-engine suites add `--config=sim` and pass
`--test_env=NANOCHAT_PROFILE=<device>`, which makes `kernels::GetCaps()`
answer from `include/nanochat/device_profile.h` while every value is still
computed by the CPU reference loops. `//tests:sim_numerics_test` asserts that
the caps change and the numerics do not, so a profile can never silently move
a result.

A rate rule states no verdict for that answer. The profile's launch cost and
bandwidth describe a card the host is not, so `--config=sim` compiles the
pointwise floor out
([kernels.md](kernels.md#vectorized-row-kernels)). Capability answers still
drive the plan, and a fixture pinned below one launch keeps its emulation leg.

The emulation tier runs the CPU backend once, and every suite compares against
the committed fp32 fixtures. The numeric trace covers fp32 only
(`docs/testing.md` [The numerics integration
test](#the-numerics-integration-test), [reference
configuration](#reference-configuration)). The simulated device reports the
bf16 capability of its profile through `Caps::Supports(DType::kBf16)`
([precision.md](precision.md) [The bf16 compute
path](precision.md#the-bf16-compute-path)).

A host with no CUDA toolkit runs the same loop under a narrower target set.
`tools/nanochat test` with no target states `//:host_tests` there and says so,
because `//...` analyzes the device packages and the analysis, not a test, is
what fails: their targets need the vendor headers and the `nvcc` host pass.
`//:host_tests` is `//:all_tests` minus `//backends/cuda`, `//backends/cuda/collective`,
`//backends/cuda/kernels`, and `//dev/kernels`, so a host that has the toolkit
keeps the whole tree and a host that does not still runs every CPU suite: 106
tests on the twelve-vCPU host, emulation tier included. A test that needs the
vendor headers degrades instead of failing to build, and
`//tests:cuda_device_prop_abi_test` is the one case: it reports the gap and
passes when `<driver_types.h>` is absent.

The profiled run narrows for the same reason, one suite at a time. A
`--profile NAME` run on a host with the toolkit compiles the device backend and
states `//tests:sim_all`; on a host without it, the compile is skipped and the
set is `//tests:sim_host`, which is `sim_all` minus `//tests:sim_api`. That
suite is the interposition path: it preloads the interposer over a binary `nvcc`
built, so both of its members need the vendor headers at analysis.
`tools/image/` builds that binary where the host cannot.

The per-kernel comparisons and the seam's own acceptance check also run at
`--config=bf16`, and `//tests:precision_bf16` carries them. A stored bf16 value
keeps seven mantissa bits, so the direct comparisons take the storage slack
`backends/cpu/kernels_test.cc` states, and the finite-difference checks stay the
fp32 gate: a central difference over `1e-2` divides a `~4e-3` stored loss by
`2e-2` and carries an absolute error of order `0.2`, so the helper announces
that it is skipped instead of comparing noise. The fp32 build is unchanged and
remains the correctness gate.

The native collective's host transport bounds its wait with a deadline and
returns `kTimeout`. A rank that never issues the all-reduce is therefore
reported as a timeout instead of hanging the suite.
`//backends/cuda/collective:schedule_test` covers that case.

The native collective (`backends/cuda/collective/`, on every CUDA build) adds
two CPU-only tests to the default T0 loop, and one T1
GPU test. `//backends/cuda/collective:schedule_test` runs the ring at world
sizes 1, 2, 4, and 8 over the in-process memory transport, then judges the
schedule trace. `//backends/cuda/collective:transport_select_test` checks the
per-neighbor selection, including a mixed group.
`//backends/cuda/collective:nvlink_test` (tags `gpu`, `manual`) reduces across
two GPUs. On a host without NVLink peer access the T1 test exercises the
host-staged fallback. See
[mesh.md](mesh.md) [Native collectives over NVLink and
RDMA](mesh.md#native-collectives-over-nvlink-and-rdma).

The suite targets carry the `sim` tag. They are CPU-only and fast, so they
stay in the default `tools/nanochat test` loop; the tag exists so a merge gate
can select or exclude them by name. Two exceptions carry `manual`.
`//tests:cuda_sim_preload_test` links the real CUDA backend, and its own
runner supplies `LD_PRELOAD`, `NANOCHAT_SIM_LOG`, and the profile, so
`tools/nanochat test //tests:sim_api` reaches it.
`//tests:numerics_trace_test` replays a 10-layer trace, which is too slow for
the inner loop; run it through `tools/nanochat test --suite correctness` or by
name.

The fabricated `cudaDeviceProp` layout is pinned by
`//tests:cuda_device_prop_abi_test`, a compile-time cross-check of
`cudaDevicePropPrefix` against the real `<driver_types.h>`; it needs the CUDA
toolkit headers but no device.

## The test harness

Every C++ test is a GoogleTest binary. `//tests:test_main` supplies the entry
point, so a test file holds no `main`, and `tools/nanochat test` runs it like
any other target.

| Piece | Where it is stated |
|---|---|
| The framework pin and its boundary | [dependency-admission.md](dependency-admission.md#record-2-googletest-1180) |
| The dependency list a target adds | `gtest_deps()` in `nanochat.bzl` |
| The entry point, the sandbox guard, and the fixture arguments | `tests/test_main.{h,cc}` |

A test target adds `gtest_deps()` to its `deps`, and it holds no test helper of
its own. Four rules follow.

1. A case is `TEST(Suite, Name)`. The suite names the subject, for example
   `Plan` or `Data`, and the name states the behavior.
2. An assertion is a GoogleTest macro. Use `EXPECT_THAT` with a matcher when
the value has one, for example `HasSubstr` for a message and `IsOk` for a
   status. Use `EXPECT_EQ`, `EXPECT_NEAR`, or `EXPECT_LE` for a value.
3. A status is an assertion, not a `bool`. `EXPECT_THAT(status, IsOk())`
   passes, and `ASSERT_THAT(status, IsOk())` stops the case that would read a
   value the status did not produce. `absl::IsOk` and `absl::StatusIs` come
   from `absl/status/status_matchers.h`, which is a `testonly` target of the
   Abseil pin.
4. A fixture path arrives as a positional argument of the target, which
   `nanochat::TestArguments()` returns in order. A test body asserts the count
   with `ASSERT_GE(nanochat::TestArguments().size(), 1u)` and reads
   `nanochat::TestArguments()[0]`.

The tree holds no `Fail`, `Expect`, or `Check` helper. A helper that takes a
message is an assertion macro, and a helper that takes one `std::string` is a
`FAIL()` or an `ADD_FAILURE() <<` at the call site.

One header keeps its own typed checks: `backends/cuda/kernels/testing/
gpu_test_utils.h` is parsed by `attention_hopper_test.cu`, and no device source
may include a GoogleTest header. That header counts its own failures, so a test
that includes it keeps a `main` that returns non-zero when the count is not
zero. The conversion of that tier waits for a Turing host, because no such test
can run here.

## How tests are sandboxed

`tools/nanochat test` runs Bazel with
`--run_under='python/nanochat_cpp/sandbox.py --profile=… --'`, so every test
action gets its own cgroup, and forces `--spawn_strategy=local` so the wrapper
can reach the systemd user manager. A GPU suite uses
`--run_under='tools/nanochat gpuq submit --profile=t1-gpu --'` instead: the
queue worker sandboxes each test action and owns the device (sandbox.md).
Sandboxing per test action means the result does not depend on whether a Bazel
server is already running. The trade-off is that Bazel's own filesystem
sandbox is disabled for these runs; the resource sandbox is the priority. See
sandbox.md.

One level up, a test run in a session worktree rides the session boundary. The
client and its Bazel server start inside `nanochat-agent-<id>.slice`, so the
build phase of the suite has a memory ceiling. Test actions still get their
own profile scope, so a run is bounded twice. The network is denied by
default, because the session supervisor holds one namespace and the suite then
costs what a normal run costs, 2.8 s measured. A run that finds no supervisor
starts one, so the deny holds and the run does not degrade to the host network
(sandbox.md).

## Fixture generator commands

The offline fixture generator is one grouped script. Pass a fixture name after
the script name.

| Script | Fixture names |
|---|---|
| `tools/dump_fixtures.py` | `oracle`, `train`, `rl`, `generate`, `eval`, `plan`, `tokenizer`, `loader`, `chat`, `api`, `numerics`, `checkpoint`, `sft`, `sft_loop` |

For example, run `python3 tools/dump_fixtures.py oracle --out
tests/data/models/nanochat-default/debug_state.bin`. A model-scoped kind
defaults its output to `tests/data/models/<name>/`, so the `--out` flag is
needed only for a file in another place. The shared `tools/fixture_format.py`
writer keeps the common record layouts stable, and `tools/fixture_common.py`
holds the shared helpers. Each fixture kind keeps its own format and runtime
requirements.

Two of the kinds are the SFT pair. `tools/dump_fixtures.py sft` writes four
files, and `tools/dump_fixtures.py sft_loop` writes the fifth, and both are
tier T0. What each file holds, and the settings the two share, are [the
fixtures](parity.md#fixtures) of `docs/parity.md`. Both kinds are hermetic: they
read a reference checkout to generate the bytes and never again afterwards, so
every gate that consumes a fixture imports no torch, opens no network socket,
and needs no tokenizer artifact. `sft_loop` reads the shard, the base
checkpoint, and the pack fixture, so it runs second.
The pinned settings live in one module, `tools/sft_fixture.py`, which both
kinds import, so the step and the loop fixtures cannot disagree.

The layout of every record, its dtype, its shape, the pinned settings, and the
SHA-256 of each file are recorded in `tests/data/sft_fixtures.txt`, because a
binary cannot carry a header comment. `docs/parity.md` [Supervised fine-tuning
reference parity](parity.md#supervised-fine-tuning-reference-parity),
[fixtures](parity.md#fixtures) is the design. Both kinds print the digest of
each file they write, so a re-pin is copied from the generator's output
instead of derived a second time.

## Oracle fixtures

`tests/data/models/nanochat-default/debug_state.bin` is produced offline by
nanochat's `gpt.py` (see [model.md](model.md)). `tests/oracle_test.cc` compares
logits, loss, and gradients, then runs a few optimizer steps and matches
losses. Tolerances are per backend: fp32 CUDA ~1e-5.

The multi-step trajectory is a strict gate (loss `1e-5`, parameter `1e-4`).
`tools/dump_fixtures.py oracle` records the AdamW `eps` it used as
`config/opt/adam_eps` (currently `1e-4`), and the C++ test matches it. Several
fixture parameters have a true gradient of exactly zero at this
initialization. At nanochat's default `eps=1e-10` their fp32 roundoff would be
amplified into unreproducible updates. Regenerate the fixture with `python
tools/dump_fixtures.py oracle --adam-eps 1e-4`.

Fixtures are data, so GPU tests never need torch at runtime. Use fixed seeds.

## Training-parity harness

`tools/dump_fixtures.py train` records a multi-step *training trajectory* from
nanochat's PyTorch `gpt.py`. It holds the initial parameters and the exact
token/target batch at every step. After every step it holds the loss, the
global gradient norm, and the L2 norm of every parameter (and optionally the
final parameter tensors).
`tests/train_parity_test.cc` drives `nanochat.cpp`'s `TrainStep` from the same
initial parameters over the same batches with the same optimizer and
learning-rate schedule, and compares the loss, gradient, and parameter
trajectories. This is the scaled-up version of the oracle trajectory gate. It
catches a bug that only appears after the first update, when the
zero-initialized output projections activate the attention and MLP backward.

The committed fixture
`tests/data/models/nanochat-default/train_parity.bin` is the compact CPU case,
with `--nonzero-projections`, so the whole graph is active at step 0. It runs
as `//tests:train_parity_test` (CPU) and `//tests:train_parity_cuda_test`
(GPU). Because the fixture shares the exact batches, this gate covers the
model, backward pass, optimizer, and schedules. It does **not** cover the data
pipeline, and the loader difference is [the data loader entry](parity.md#d1-data-loader-packing-and-ordering) in [parity.md](parity.md). The
same source builds as the standalone `//tests:train_parity` binary for an
arbitrary production fixture:

```bash
python3 tools/dump_fixtures.py train --out /tmp/train_parity_d8_s512_50.bin \
    --layers 8 --heads 4 --kv-heads 4 --embd 512 --vocab 32768 --pad-to 32768 \
    --seq 512 --batch 8 --steps 50 --window L --adam-eps 1e-4
tools/nanochat gpu --profile t2-parity -- \
    ./bazel-bin/tests/train_parity /tmp/train_parity_d8_s512_50.bin
```

A 50-step run at `d8_s512` matches the reference: loss `6e-6`, parameter L2
`1.7e-3`, gradient L2 `4.3e-5`.

`TRAIN_PARITY_STOP=1` stops at the first divergent step, which is useful for
bisecting a shape- or schedule-dependent bug. Like the oracle, the fixture is
generated on the CPU with torch and the runtime tests never import torch.

## SFT parity gates

[Supervised fine-tuning reference parity](parity.md#supervised-fine-tuning-reference-parity)
in `docs/parity.md` owns the claim: [the four rungs](parity.md#the-four-rungs),
the pinned settings, and the fixtures. This section lists the gate of each rung
and the state of every gate. Each gate compares one backend against one
committed fixture, as `docs/parity.md` requires.

| Gate | Tier | Fixture | What it compares |
|---|---|---|---|
| `//python:sft_data_parity_test` | T0 CPU | `sft_pack_fixture.bin` | The render ids and mask, the packed rows, the mixture order, and the two `stop` values |
| `//tests:sft_fixture_load_test` | T0 CPU | All five `sft_*` files | That the containers, the shard, the checkpoint, and the pack JSON all read |
| `//tests:sft_step_parity_test` | T0 CPU | `sft_step_fixture.bin`, `sft_base_fixture.ckpt` | The per-step loss, gradient norm, parameter L2, rate, and momentum |
| `//tests:sft_step_parity_gpu_test` | T1 GPU | The same two files | The same eight-step trajectory on the CUDA backend |
| `//tests:sft_step_parity` | T2 | A fixture named on the command line | A larger trajectory through the standalone binary |
| `//tests:sft_loop_parity_test` | T0 CPU | `sft_loop_fixture.bin`, `sft_step_fixture.bin` | `LrMultiplierForProgress`, the momentum, the epoch, and the packed bits-per-byte |
| `//tests:sft_parity_test` | T0 CPU | The loop, step, rows, and base fixtures | The real `nanochat_cli sft` output lines and the checkpoint it writes |

Every fixture name above is under `tests/data/`. The gates compare against the
recorded values, not against each other:

- `//python:sft_data_parity_test` compares `render_conversation` and `pack_rows`
  with the transcribed reference packer, and `TaskMixture` with the recorded
  seed-42 order.
- `//tests:sft_fixture_load_test` proves the fixtures load on this host, with no
  reference checkout, no torch, and no tokenizer artifact.
- `//tests:sft_step_parity_test` drives `ForwardLoss`, `BackwardWeighted`, and
  `Optimizer::Step` for eight steps, and then compares every final parameter.
- `//tests:sft_loop_parity_test` recomputes the rate multiplier from the
  recorded progress and the momentum from the step, then compares the two
  against the trace and reproduces the recorded bits-per-byte.
- `//tests:sft_parity_test` runs the real binary, so it pins the flags, the
  accumulation, the progress stream, the evaluation cadence, and the `Recipe`
  block of the checkpoint it writes.

`//tests:sft_parity_test` carries no tag. It needs no GPU, because it runs the
real binary on the CPU reference backend, and it costs about 40 ms, so the T0
loop runs it. `//tests:sft_step_parity_gpu_test` carries `gpu` and `manual`.

State of the gates, as of the last recorded run in this tree:

| Gate | Result |
|---|---|
| `//python:sft_data_parity_test` | Passed at T0, 9 test cases |
| `//tests:sft_fixture_load_test` | Passed at T0 |
| `//tests:sft_step_parity_test` | Passed at T0; the measured maxima are printed per run |
| `//tests:sft_loop_parity_test` | Passed at T0; the maximum schedule difference is `5.96e-08` |
| `//tests:sft_step_parity_gpu_test` | Not run on this host |
| `//tests:sft_parity_test` | Passed at T0 CPU; the measured maxima are a loss of `1.03e-3`, a schedule of `3.58e-7`, a bits-per-byte of `1.48e-4`, and a parameter L2 of `1.51e-1` |
| `//tests:sft_step_parity` | Not run on this host |

A GPU tier that did not run is not evidence. `docs/parity.md` records the SFT acceptance row for
the CPU backend only, and it leaves the loop and validation rows open.

### The bounds these gates read

The first three bounds are the pretraining numbers. The SFT step trajectory
reads a wider class, and the reason is one setting: [the pinned settings](parity.md#pinned-settings) of
`docs/parity.md` pins `adam_eps = 1e-10`, the reference value. A
near-zero gradient then divides its moment by `sqrt(v) + 1e-10`, so the last
bits of a gradient that both sides compute in a different order become a
full-size step. The pretraining oracle fixture avoids this by pinning `1e-4`
(`tools/dump_fixtures.py oracle`); the SFT recipe cannot.

| Quantity | Bound | Where it applies |
|---|---|---|
| Loss | `1e-5` absolute and relative | The pretraining fixture (`//tests:oracle_test`, `//tests:train_parity_test`) |
| Parameter L2 | `1e-4` relative | The pretraining trajectory (`//tests:train_parity_test`) |
| fp32 CUDA | about `1e-5` relative | The GPU leg of a pretraining parity gate (`//tests:train_parity_cuda_test`) |
| Schedule values (`lr`, momentum, progress) | `1e-6` absolute and relative | Every SFT gate. These are exact settings, so only the fp32 round trip separates the two sides |
| SFT loss, per step | `2e-3` absolute and relative | `//tests:sft_step_parity_test`, `//tests:sft_parity_test` |
| SFT gradient norm, per step | `1e-3` absolute, `2e-2` relative | The same two gates |
| SFT parameter L2, per step | `1e-3` absolute, `5e-3` relative | The same two gates |
| SFT validation loss, against the train curve | `5e-2` relative | `//tests:sft_loop_parity_test`: the evaluation reads every row while `train/loss/<k>` logs one micro-batch |

`//tests:sft_step_parity_test` prints its measured maxima on every run, so a
drift is visible even when it passes. The measured values of the recorded run
are `9.05e-4` for the loss, `8.4e-3` for the gradient norm, `1.56e-1` absolute
(`1.3e-3` relative) for the parameter L2, and `5.96e-8` for the schedule.

The total parameter L2 is the gate, and the per-parameter norms are
diagnostics. A few scalars do disagree by percent-scale relative differences
(`x0_lambdas` `4.2e-1`, `backout_lambda` at a norm of `0.058` against
`0.404`), because the reference gradient of those parameters is itself
roundoff at this scale. A wrong rate, a wrong epsilon, or a wrong parameter
grouping moves the total parameter L2 by percent, not by `1e-3`: the same
trajectory at `adam_eps = 1e-4` misses the first step's parameter L2 by 5
percent.

## Tokenizer tests

The tokenizer, the trainer, and the parquet reader are host
utilities. Every test is tier T0. The tests need no GPU and no broker. The
exact commands are:

```bash
# The tokenizer package: round trip, splitter, reference parity, trainer,
# reader. The suite label runs all five targets.
tools/nanochat test //src/tokenizer:all

# The `LoadTokenizer` contract and the `DataLoader` shift.
tools/nanochat test //src/data:data_test

# The `NCTOKEN1` reader and merge reconstruction, torch-free.
tools/nanochat test //python:data_test

# The whole CPU suite and the style gate.
tools/nanochat test
tools/nanochat lint
```

`//src/tokenizer:tokenizer_parity_test` and `//src/tokenizer:bpe_trainer_test`
read the committed fixture `tests/data/tokenizer_fixture.bin`, so they never
import Python. The native command lines build and run through the sandbox:

```bash
tools/nanochat build //src/tokenizer:tok_train_main
tools/nanochat run t0-cpu -- <tok_train_main> --text corpus.txt \
    --vocab-size 512 --out /tmp/tokenizer.nctoken
tools/nanochat run t0-cpu -- <tok_train_main> --parquet 'data/*.parquet' \
    --vocab-size 512 --max-chars 2000000 --out /tmp/tokenizer.nctoken
```

The Python tests need the system `python3` only. A full run needs the
reference virtual environment (torch, pyarrow) and the parquet dataset; see
[python.md](python.md).

## Python API tests

The Python surface (python.md) has one `py_test` per module and one
C surface test. Every target is tier T0. The commands are:

```bash
# The C surface: every function in `nanochat/capi.h`, the sandbox rule, and
# the owned handles.
tools/nanochat test //bindings:nanochat_capi_test

# The ctypes core loads the CPU library and runs one forward/backward step.
tools/nanochat test //python:core_test

# The on-demand builder key and the library search order. Hermetic: it never
# compiles.
tools/nanochat test //python:build_test

# The `Trainer` loss curve and the `Evaluator` bits-per-byte result match the
# committed `//tests:api_fixture`.
tools/nanochat test //python:api_test

# The planning layer against `//tests:plan_fixture`, the chat prompt renderer
# and the per-task isolation, the orchestration argv, the checkpoint logic, the
# evaluation fixture, and the `NCTOKEN1` reader.
tools/nanochat test //python:plan_test //python:chat_test \
    //python:toolchain_test //python:checkpoint_test \
    //python:eval_fixture_test //python:data_test
```

`//python:all` runs every Python target. `//bindings:all` runs the C surface
test. Both ride `//:all_tests` and the default `tools/nanochat test`.

The notebooks directory adds two T0 tests:
`//notebooks:args_test` for the model and training argument data classes, and
`//notebooks:kaggle_setup_test` for the host-contract parser.
`//notebooks:all` runs both. They ride `//:all_tests` and the default
`tools/nanochat test`.

The Python targets use the local `python3` toolchain from `rules_python`, so
they need no third-party wheel. `tools/dump_fixtures.py api`,
`tools/dump_fixtures.py plan`, and `tools/dump_fixtures.py chat` produce the
committed fixtures offline.

## Finite-difference checks

A kernel entry with a backward is checked with a finite-difference gradient
test next to the kernel in `backends/cuda/kernels/`. The fused backward is
derived and tested as a unit; see model.md § No autograd engine.
`backends/cuda/kernels/README.md` describes the per-kernel test and benchmark
convention.

## Bazel tagging

```python
cc_test(
    name = "rms_norm_gpu_test",
    srcs = ["rms_norm_test.cc"],
    tags = ["gpu"],   # excluded from the default CPU loop
    ...
)
```

- `-gpu` filter for the fast default test loop.
- `--local_test_jobs=1` for GPU runs.
- `tools/nanochat test --gpu //...` discovers every `gpu`-tagged test. Do not
  add the `manual` tag to a test that this command must discover, because Bazel
  excludes `manual` targets from wildcard expansion.

---

## Correctness gates: the emulation tier and the Hopper startup check


This section states the correctness gates for the emulation tier and the
Hopper check. The rest of the gate set is in
[emulation-engine.md](emulation-engine.md).

This document answers three questions:

1. Which part of the fp8 and bf16 correctness can the tier prove without a
   GPU?
2. How does the project prove the remaining part on a real Hopper GPU?
3. How does the project keep the tier fast?

The reference designs are [precision.md](precision.md), this document, and
[attention.md](attention.md).

### The split

The emulation tier is CPU-only and it takes no GPU queue (section "Emulation:
the CPU-only tier"). It computes real values on the CPU backend. It cannot
compute a tensor-core result, because the CPU has no tensor core.

The plan therefore has two halves:

- **The first part** extends the tier, so the off-GPU proof is as complete as
  possible.
- **The second part** adds a fast hardware check at the start of a training run.

The third part keeps the tier fast.

### The coverage boundary

The table states which surface proves which claim. The last column names the
only gate that can prove the claim.

| Surface | Simulator after the extension | Hopper startup gate |
|---|---|---|
| fp8 rounding, E4M3 and E5M2 | Exact, through a shared header | Confirm exact |
| The amax, scale, and cast kernel | Emulator against the CPU reference | Confirm |
| The scaled GEMM, forward | The CPU reference value only | The real value |
| The scaled GEMM, dgrad and wgrad | The CPU reference value only | The real value |
| The fp8 layout, three GEMMs | Named, not proven | Proven |
| The `fast_accum` flag | The call shape only | Proven |
| The fp8 layer set | Exact on the graph | Confirm |
| The graph: loss, gradients, optimizer | Exact against the CPU golden | Confirm within 1e-2 |
| The tensor-core attention tile | Not possible | Proven |
| The `cublasLt` call shape | Interposer | Confirm on the device |
| The arena and the workspace size | The size model only | Proven |
| The collective numerics | The host reference, exact | Confirm on NVLink |

Two limits are load bearing. [the reason this stays
fast](#the-reason-this-stays-fast) states that the interposer proves the call
shape and computes nothing. [emulation-engine.md](emulation-engine.md)
[limits](emulation-engine.md#limits) states that only hardware proves a
tensor-core layout.

### Extend the tier

This section follows the phases of
emulation-engine.md. Each subsection names the
deliverable and the gate.

#### The profile and the capability fields

`DeviceProfile` carries `supports_fp8` beside the fp8 peak rate. In
`include/nanochat/tensor.h`, `Caps::Supports(DType)` reads `feature_mask` and
uses `fp8_storage` for fp8 dtype tags. The scaled GEMM gate reads
`fp8_gemm` separately.

Extend `//tests:device_profile_test` with the assertions in
[emulation-engine.md](emulation-engine.md#the-scaled-gemm).
Two assertions hold today: a nonzero fp8 rate matches the flag, and an fp8
device reports compute capability 8.9 or higher. The third assertion, the
startup rejection of an fp8
build on a device without support, needs the fp8 build, so it lands in A3.

Gate: the test passes.

#### The shared rounding header

The header is `include/nanochat/fp8.h`. It sits under `include/nanochat/`, so
the CPU backend and the emulation engine both reach it below the seam, and the
two share one rounding.

The header holds the encoding, the decoding, and the round trip for both
formats:

- `Fp8E4M3Encode`, `Fp8E4M3Decode`, `Fp8E4M3Round`;
- `Fp8E5M2Encode`, `Fp8E5M2Decode`, `Fp8E5M2Round`.

Both formats round to nearest with ties to even. Both saturate at the format
maximum, 448 for E4M3 and 57344 for E5M2. The emulation engine needs the
encode and the decode for the CUDA conversion intrinsics
([emulation-engine.md](emulation-engine.md#the-conversion-intrinsics)).

The invariants of `emulation-engine.md` require one implementation. Two
implementations would break the exact emulation leg.

The unit test is `//tests:fp8_rounding_test`. It pins the hand-computed
encodings, the round trip over every finite code, the tie rule against an
independent direct scan, saturation, the infinity, the NaN, and the sign bit.

Gate: the test passes. It passes today.

#### The fp8 graph of the CPU backend

Add the storage tags and the scaled GEMM seam
([precision.md](precision.md) [the storage tags](precision.md#the-storage-tags)
and [the GEMM seam](precision.md#the-gemm-seam)). Implement
`GemmScaledFp8` in `backends/cpu/kernels.cc`. The implementation quantizes,
accumulates in fp32, and dequantizes.

The seam and both engines are present, except the operand reuse across calls.
The seam, both backends, the build config, and the model plumbing are in.
`--config=fp8` and `test --config=fp8` select the fp8 build. `src/graph/ops.cc`
quantizes the eligible forward and backward matmuls, and `src/graph/model.cc` owns
the workspace slots (one byte per operand, one fp32 per scale, rebuilt per
step). `//tests:fp8_graph_test` compares the fp8 forward and backward against
the dense path at an eligible shape.

The operand reuse, rules 2 to 4 of [the backward pass](precision.md#the-backward-pass),
is the remaining follow-up: the code quantizes a tensor again even
when the same step already quantized it. The result is correct; the extra
casts are a cost only.

Gate:

```bash
tools/nanochat test --profile h100 --suite correctness --config=fp8
```

The run must reach the committed fp8 golden. The golden is the CPU emitter's
output ([the fp8 trace leg](#the-fp8-trace-leg)), so the CPU and emulation
legs hold today. The device leg is retired
([the target list](#test-architecture-fixture-replay)).

#### The `cublasLt` coverage

The fp8 path calls `cublasLtMatmul`. Add the 15 symbols of
[emulation-engine.md](emulation-engine.md#the-symbols-it-exports) to
`tools/cuda_sim/cuda_sim.map` under the `libcublasLt.so.12` node. Add the
eight validation rules in [the speed measures](#the-speed-measures).

The map exports the `cublasLt` symbols, the mock implements them in
`tools/cuda_sim/interposer.cc`, and the ABI lives in
`tools/cuda_sim/cuda_sim_abi.h`. `//tests:cuda_sim_preload_test` issues a
scaled GEMM through the real `gemm.cu` and asserts the recorded call shape.
`check_symbols.py` resolves 57 required symbols.

Gate: `tools/cuda_sim/check_symbols.py` resolves every symbol, and the
negative case still fails. Both hold today.

#### The emulation engine

Add `tools/cuda_sim/emu/cuda_fp8.h` with the six intrinsics of
[emulation-engine.md](emulation-engine.md#the-conversion-intrinsics). Each
intrinsic
uses the shared rounding header.

Map `extern __shared__`. This mapping unblocks the value gate and the fused
attention forward. Map `mma` to a scalar loop for one narrow case only. Record
in attention.md [The bf16 tensor-core
tile](attention.md#the-bf16-tensor-core-tile), [The bf16 tensor-core
tile](attention.md#the-bf16-tensor-core-tile), that the tile still needs
hardware.

The tree holds it except the `mma` scalar loop. `cuda_fp8.h` maps the
conversion intrinsics to `nanochat/fp8.h`. `cuda_emu.h` carries a per-block
dynamic shared buffer, and the BUILD file rewrites the `extern __shared__`
declaration in the emulated copy of `value_gate.cu` and `attention.cu`. The
device sources do not change; only the copies do.

`//tests:kernel_emu_test` compares the emulated cast, the value gate, and the
attention forward (the cuBLAS path and the fused windowed path) against the
CPU reference. It also asserts that the dynamic shared path ran.

The `mma` scalar loop for fp8 stays open: that instruction needs hardware
(attention.md [The bf16 tensor-core
tile](attention.md#the-bf16-tensor-core-tile), [The bf16 tensor-core
tile](attention.md#the-bf16-tensor-core-tile)). `mma.h` itself is mapped, and
`//tools/cuda_sim/emu:gemm_wgmma_emu_test` is the leg that uses it: it runs
the bf16 warpgroup body of `backends/cuda/gemm/` through the block runtime
over the three operand forms, both stores, a k tail, and a ragged column
panel. It sits in its own target because the body is bf16 by construction and
this test is fp32, and `tools/nanochat test --suite sim_gemm` runs it.

Gate: the emulated cast, the value gate, and the attention forward match the
CPU reference. All three hold today.

#### The fp8 trace leg

The fixture carries an fp8 section beside the fp32 and bf16 sections, so the
fp8 build compares its own section. The section is produced by the CPU emitter
under `--config=fp8`, through `tools/dump_fixtures.py numerics`.

The fixture is the **CPU emitter's output**, not a PyTorch fixture. The trace
compares the discrete results across targets; the PyTorch parity gates are the
oracle and the training parity. The floating-point fp8 bound is
[emulation-engine.md](emulation-engine.md#the-numeric-trace), applied by the
fp8 parity tests, and not by this gate.

A bf16 or fp8 build resolves the logits at 8 mantissa bits, so the top two
logits can tie. The tie rule of [greedy tie rule](#greedy-tie-rule) governs
the identifiers of every section: a record compares exactly where its margin
exceeds the tie threshold, and otherwise requires the run to resolve a near tie
at the same position. The `margin_units` records carry that evidence.

Gate: every leg compares its own section, byte for byte on the exact class,
through the tie rule on the identifiers, and within one relative bound on the
bounded-mean class. Those four means are what holds a whole bf16 or fp8
trajectory.

### The Hopper startup gate

#### The goal

Prove, once per fresh run on the real GPU, the four things that the tier
cannot. Abort before the first optimizer step on a mismatch. Do not fall back
to bf16, because [../README.md](../README.md) § What this is not forbids a
runtime precision branch.

`src/runtime/hw_gate.cc` implements the cases and a host reference.
`src/harness/train.cc` runs it before the first step when the device is real, and
exits with code 2 on a mismatch. `nanochat_cli train --hw-check {auto,on,off}`
selects the behaviour. `//tests:hw_gate_cuda_test` is the standalone twin.
There is no stamp, by decision: the gate always runs on a fresh run.

#### The shape of the gate

Write one function, `RunHardwareCorrectnessGate`, in `src/runtime/hw_gate.cc` with its
header in `src/runtime/hw_gate.h`. The Runtime workstream owns `src/runtime/`. The same source
also builds as a standalone test target, so the project tests the logic once.

The gate uses the real workspace and the real seam calls. Every case uses a
tiny shape: `B=2`, `T=8`, `hidden=64`, `vocab=128`.

| Step | Check | Bound |
|---|---|---|
| 1 | The device fp8 conversion against the shared rounding table | Exact |
| 2 | The scaled GEMM, forward, E4M3, `fast_accum` on | 1e-2 relative |
| 3 | The scaled GEMM, dgrad, E5M2, `fast_accum` off | 1e-2 relative |
| 4 | The scaled GEMM, wgrad, E5M2, `fast_accum` off | 1e-2 relative |
| 5 | The three layouts on a non-square matrix | 1e-2 relative |
| 6 | The `fast_accum` pair: the flag changes the result, and both stay inside the bound | 1e-2 relative |
| 7 | The attention forward and backward at one small shape | 1e-2 relative |
| 8 | A two-step training step: the loss and the gradient norm | 1e-2 relative |

Step 5 uses a non-square matrix, so a wrong stride shows. Step 6 is the
fast-accumulation contract. Step 7 is the tensor-core attention. Step 8 ties
the graph to the device.

The golden values come from the CPU reference with a fixed seed. They live in
`src/runtime/hw_gate.cc`, not in a committed fixture, so the gate needs no torch at
run time.

#### The integration into training

`nanochat_cli train` gains `--hw-check {auto,on,off}`. The default is `auto`.

`auto` runs the gate when three conditions hold:

- the build has an fp8 or a bf16 path;
- the device is Hopper-class;
- the run is not a resume.

`auto` skips the gate on a resume when the checkpoint carries a passing stamp
for the same commit and the same device.

Put the call in `src/harness/train.cc` inside `Train()`. Put it after the model and
the workspace exist, and before the first step. The analytic bound report at
`src/harness/train.cc` is the place to put it beside.

On a mismatch, the gate logs the failing case with the two values. The process
then exits with code 2.

The gate writes three fields into the checkpoint: `hw_check/commit`,
`hw_check/device`, and `hw_check/result`.

The gate is in-process. It reuses the CUDA context and the `cublasLt` handle
that training needs. A separate process would pay a second context setup.

#### The cost budget

| Item | Cost |
|---|---|
| The CUDA context and the handle | Already paid by training |
| The first `cublasLt` heuristic query | 0.1 to 0.5 s |
| The conversion table | Less than 1 ms |
| The three GEMMs and the layouts | Less than 10 ms |
| The small attention forward and backward | Less than 20 ms |
| The two training steps at depth 2 | About 50 ms |
| **Total added to a fresh run** | **Less than 1 s** |

The gate runs once per fresh run. The cost is far below one training step at
the production shape.

#### The warmup variant

The learning-rate warmup is a schedule, not a correctness phase
(`src/optim/optim.cc`). Keep it separate.

If the operator wants a live check, add `--hw-check=warmup`. That mode logs
the loss and the gradient norm of the first `N` steps. The operator compares
them against the golden offline. Keep it off by default, because it costs the
production step time.

#### The continuous integration twin

Add `//tests:hw_gate_cuda_test` with the tags `gpu` and `manual`. The target
links the same `src/runtime/hw_gate.cc`. Run it through
`tools/nanochat test --gpu`. It is the same check, without a training run
around it.

#### The fault injection

The gate needs a way to prove that it fails. Add a debug flag,
`--hw-check-inject=case`, that corrupts one golden value. The test asserts the
exit code 2.

### Keep the tier fast

#### The suite split

Do not put the fp8 work into the slow `correctness` suite alone. Split the
work by cost.

| Suite | Contents | Target | When |
|---|---|---|---|
| `fp8-fast` | The rounding unit, the seam GEMM at a tiny shape, the profile rows, the shared-header equality | Less than 2 s | Every edit, in the default T0 loop |
| `correctness` | The oracle, the training parity, the fp32 trace | The current cost | Per commit |
| `fp8-full` | The fp8 oracle, the fp8 training parity, the fp8 trace at a tiny shape, the emulated cast kernel | Less than 60 s | Merge gate |
| `api` | The `cublasLt` call shape, the symbol gate | Less than 30 s | Merge gate only |
| `compile` | `sm_90` under `-Werror` | The build time | Merge gate only |

#### The speed measures

1. **One process per suite.** Build the model once and run every fp8 case in it.
   The current `correctness` suite runs four separate binaries.
2. **Tiny shapes in the fast suite.** Use `B=2, T=8, hidden=64, vocab=128`. The
   trace config in testing.md section
   6.2 is 10 layers, hidden 384, sequence 256, and batch 4. That config is too
   slow for the inner loop, so it stays `manual`.
3. **Committed goldens.** Compare the discrete results byte for byte. The
   trace holds the discrete classes byte for byte and one bounded-mean class
   against the bound `tests/numerics_trace.h` states, so no run needs a hash.
4. **No torch at run time.** The fixtures are data.
5. **Pin the reference thread count to one.** The CPU reductions depend on the
   thread count. The pin also removes contention.
6. **Do not rebuild the CUDA backend for a CPU-only suite.** Only the `api` and
   `compile` suites need it.
7. **Run under `t0-cpu` at 200 percent with `--local_test_jobs=2`.** Two
   CPU-bound jobs run at once. The aggregate slice still bounds the host.
8. **Emulate only what the gate needs.** Map `extern __shared__` and one scalar `mma`
   case. Do not emulate the attention at the production shape.
9. **Record the time.** Print the wall time per suite from the profiled run, so
   a regression is visible.

#### The reason this stays fast

The CPU backend computes every value. Its cost scales with the
shape, the number of steps, and the number of layers. The fast suite pays none
of that, because it checks the rounding and one tiny GEMM. The heavy graph
checks move to the merge gate.

## The numerics integration test


This document defines an integration test for numeric agreement across three
targets. The three targets are the CPU backend, the emulated CUDA build, and a
CUDA GPU. The test uses a 10-layer model. It covers training, evaluation,
supervised fine-tuning (SFT), and reinforcement learning (RL).

The test follows Path A. Path A is a staged precision contract. This document
also records what Path A does not do.

The trace library, the emitter, the two Bazel targets, the fixture, the
the emulation wiring, and the merge-gate entry are present, and the fixture
holds
one section per precision. The optional `--trace` option of the harness is not
implemented.

### The reduction, stated first

Path A does not compare floating-point results across targets. It compares the
results that two arithmetic implementations can agree on. State them before
the design.

1. Every leg compares the fixture's discrete classes byte for byte. A
   difference there is a failure.
2. The discrete classes are the **exact class** (configuration, inputs, token
   ids, masks, and valid-target counts) and the **near-tie class** (the greedy
   identifiers and the argmax, which [greedy tie rule](#greedy-tie-rule)
   compares). Every one of them is an integer or a fixed constant.
3. The **bounded-mean class** is the four computed means of each section, and
   each compares through one relative bound that `tests/numerics_trace.h`
   states. A mean averages the rounding errors of its terms, so it survives a
   precision that a maximum cannot.
4. The fixture carries one section per precision (`fp32/`, `bf16/`, `fp8/`), and
   each build compares the section that names its own precision.
5. The caps invariant is exact, and `//tests:sim_numerics_test` proves it in one
   process. That test changes `NANOCHAT_PROFILE` and requires every recorded
   value to be bit-identical. It is the guard that no numeric path reads
   `GetCaps()`.
6. Every other floating-point result is not a record. Its contract is the
   per-stage parity tests of testing.md, each with one bound and one
   committed fixture.
6. A device run would repeat across two runs and compare the discrete records
   again, because a byte order is not a contract but a discrete result is. No
   target runs one today ([the target list](#test-architecture-fixture-replay)).

The post-training rows of [the parity summary](parity.md#summary) carry the
status of the SFT renderer, the SFT packer, the SFT loop, the `rl_step`
subcommand, and the RL fixture. This trace gives kernel-level coverage of the
discrete results only.
The SFT arithmetic evidence is `//tests:sft_step_parity_test`, not this test.

### What the recon established

Five facts shape the design.

1. The CPU backend uses `double` accumulators. See the GEMM microkernel in
   `backends/cpu/kernels.cc`. The CUDA kernels use `float` accumulators, and
   GEMM calls cuBLAS. parity.md records these differences with status `equivalent`
   ([the QK-norm and RoPE order](parity.md#d2-qk-norm-and-rope-order) and
   [the attention backend](parity.md#d3-attention-backend)).
2. Under `--config=sim`, the CPU loops compute every value. The cap override is
   the only change. `tests/sim_numerics_test.cc` asserts the invariant. The
   "emulation" leg is therefore a cap-override regression guard. It is not a
   third numeric implementation.
3. No test compares two backends against each other. Every parity gate
   compares one backend against a committed fixture. See testing.md.
4. The CUDA device kernels use atomic operations. The attention key and value
   gradients, the embedding scatter-add, the value-gate weight gradient, and
   the block combine all use atomics. Atomic order is not a contract.
5. A bf16 or fp8 build rounds the logits to 7 mantissa bits, so the top two
   logits can tie exactly. The fixture therefore carries one section per
   precision, and each build compares its own section.

One more fact fixes the architecture. Bazel selects the backend at link time
(see `src/BUILD.bazel`). The CPU backend and the CUDA backend define the same
`nanochat::kernels::*` symbols. One process cannot hold both. Each leg
compares its own section of one committed fixture.

### The contract

The contract has four clauses.

1. Each leg equals its fixture section: byte for byte in the exact class,
   through the tie rule in the near-tie class, and within the stated bound in
   the bounded-mean class.
2. A device run reproduces its section across two runs. No target runs one
today ([the target list](#test-architecture-fixture-replay)).
3. The greedy token identifiers and the argmax hold the section on every
   target: exactly where the recorded margin clears the tie threshold, and
   through the tie rule everywhere else.
4. The caps invariant is exact: a simulated profile changes no value.

Clause 3 uses the sampled evaluation entry of [parity.md](parity.md#e1-sampled-evaluation-rng). parity.md records greedy
generation as bit-identical. [greedy tie rule](#greedy-tie-rule) defines the
tie rule.

### Record classes and where the bounds live

The fixture has four classes of record, and two kinds of value that are not
records.

| Value | Where it lives | Comparison |
|---|---|---|
| Configuration, inputs, token ids, masks, valid-target counts | The fixture | Byte for byte, on every backend and every precision |
| Greedy identifiers and argmax | The fixture | The tie rule of [greedy tie rule](#greedy-tie-rule): exact where the margin clears the threshold, otherwise a near tie in must be a near tie out |
| Logit margins | The fixture, beside the identifier they decided | `report_only`: the evidence the tie rule reads. The run must produce a finite value |
| The training loss of each step, the evaluation bits per byte, the SFT loss, and the RL loss | The fixture | `atol + rtol * |want|`, one bound per record in `tests/numerics_trace.h` |
| Gradient norm, parameter L2, reward, advantage | The parity fixtures | One bound per test, below |

The bounded-mean class is what gives a bf16 or fp8 build a gate over a whole
trajectory. A mean averages the independent rounding errors of its terms, so it
survives the rounding that a maximum does not, and it grows slowly along a
trajectory. The measured worst deltas are `1.1e-4` on a training loss of `6.29`,
`9.7e-4` on a bits per byte of `6.95`, `1.4e-3` on an SFT loss of `3.22`, and
`3e-6` on an RL loss of `3.1e-5`. Each bound keeps a factor of at least two on
its measurement, and the SFT loss is the tightest at `2.3`. A broken kernel
moves a loss by `O(1)`, so the gate keeps two orders of magnitude on the other
side.

A parity fixture is a *trajectory*: each step trains from the previous step's
parameters, so a build that rounds differently separates from the record. A
low-precision build therefore compares step 0 and the first step of
`//tests:oracle_test`, `//tests:train_parity_test`, and
`//tests:sft_step_parity_test`, because the first step starts from the fixture's
own parameters and is a perturbation of the same arithmetic.

Every other phase compares the same fp32 golden through a measured
cross-precision band. `tests/param_stage.h` states the rule, each test states
its own bound at twice its measurement, and `//tests:precision_bf16` runs all
eleven legs. `docs/precision.md` states the scheme, the band of each phase, and
what a low-precision build does not compare.

One phase has a golden of its own. `//tests:oracle_test` and
`//src/graph:model_oracle_test` compare `debug_state.bin` in an fp32 build and
`debug_state_bf16.bin` in a bf16 build, which `tools/dump_fixtures.py oracle
--precision bf16` writes from the reference's own bf16 path. A missing golden is
a named failure, not a skip. The other five phases add no golden, and fp8 adds
none at all: the fixture model has no matrix multiply that
`src/graph/fp8_policy.h` would convert, so an fp8 golden would duplicate a bf16 one.

| Artifact | Test | Bound |
|---|---|---|
| Train loss, gradient norm, parameter L2 | `//tests:train_parity_test` | testing.md |
| The same on the device | `//tests:train_parity_cuda_test` | testing.md |
| Evaluation bits per byte and per-batch loss | `//tests:score_parity_test` | testing.md |
| SFT loss, gradient norm, parameter L2, learning rate, momentum | `//tests:sft_step_parity_test` | testing.md |
| RL reward, advantage, loss, gradient norm | `//tests:rl_parity_test` | Exact against `tests/data/models/nanochat-default/rl_parity.bin` |
| The fp8 floating-point bounds | The fp8 parity tests | [emulation-engine.md](emulation-engine.md#the-numeric-trace) |

This gate applies no numeric tolerance. It has no per-group table, no skip, no
warning path, and no host pin. A record mismatch is a failure.

### Test architecture: fixture replay

The test follows the existing `oracle_test` pattern. One source file builds as
two Bazel targets. One committed fixture is the reference.

- The **fixture** `tests/data/models/nanochat-default/numerics_golden_10l.bin` comes from the CPU
  emitter. A reviewer checks the file. A developer commits the file. The file
  does not need PyTorch at runtime.
- The **CPU target** `//tests:numerics_trace_test` runs the model, then
  compares its section against the fixture in process.
- The **emulation leg** runs the same target under `--config=sim`.
- The **device leg is retired.** The target that shared this source and carried
  the `gpu` tag was removed when `src/graph/ops.cc` began to refuse a run whose
  narrowest pointwise pass moves less than one launch of traffic
  (`include/nanochat/pointwise_class.h`). The trace is pinned to the shape of the
  committed golden, so a device run needs a new fixture, not a new flag.
- The **comparison runs in process**, by record name.

The discrete records are portable by construction. Each one is an integer or a
fixed constant, so the same bytes come out of any host. A re-emission that
changes one of them is a real change, not a host difference. The generator
checks this: a re-emission on this host reproduced the committed sha256 byte for
byte, and the bounded means reproduced to the last bit as well, because the
emitter pins the thread count to one.

#### Fixture format

The fixture reuses the little-endian record layout of the `NCHKPT01` container
(`src/data/data.cc`) under its own magic `NANONUM1`. The container is `[8-byte
magic][u32 version][u32 count]`, then one record per `[u16 name length][name][u8
dtype][u8 width][u64 shape...][payload]`.

Every record name carries its section as a prefix. The fixture holds the
sections in the order `fp32`, `bf16`, `fp8`, and each section carries the same
78 names in the same order.

| Record group | Names |
|---|---|
| Identity | `header/version`, `header/magic`, `header/seed`, `header/steps` |
| Configuration | `config/layers`, `config/heads`, `config/kv_heads`, `config/hidden`, `config/seq`, `config/batch`, `config/vocab`, `config/padded_vocab`, `config/window_pattern`, `config/value_embedding`, `config/rope_base`, `config/parameters` |
| Optimizer and schedule | `opt/*`, `sched/*` |
| Phase inputs | `train/batches`, `eval/steps`, `gen/prompt_len`, `gen/tokens`, `gen/num_samples`, `sft/ignore_every`, `rl/num_samples`, `rl/prompt_len`, `rl/tokens`, `rl/num_passes`, `rl/examples_per_rank`, `rl/reward_rule` |
| Evaluation | `eval/tokens/<b>`, `eval/argmax/<b>` |
| Generation | `gen/prompt`, `gen/ids`, `gen/mask` |
| SFT | `sft/valid_targets`, `sft/zero_weights` |
| RL | `rl/prompt/<r>`, `rl/ids/<r>`, `rl/valid_targets` |

The trace pins the host thread count to one. The CPU reference reductions
depend on the thread count, and a pinned count keeps a re-emission stable.

The schema check runs before any value is compared. It requires all three
sections to exist, requires the three suffix lists to be identical, and
requires the dtype and the shape of every record to match the run.

#### Re-emission

One command builds the emitter under each precision and writes the single
file.

```bash
python3 tools/dump_fixtures.py numerics
```

The generator runs the emitter through `tools/nanochat run t0-cpu --`,
prefixes each record name with its section, and writes the container.
`--check` regenerates into a temporary directory and compares the bytes with
the committed file. The manifest records the size, the SHA-256, the FNV-1a
digest, the record count, the record names, and the producer facts.

A change to the graph, the configuration, the seed, or the tokenizer changes
the fixture. Re-emit it in the same change, and update the manifest and
`tolerances.json` with it. A change that moves only the floating-point results
does not touch this fixture.

### Trace contents and model configuration

#### Trace contents

The trace drives five optimizer steps, then records the discrete results of
the four phases.

- The header holds the magic string, the seed, and the step count.
- The configuration holds the `Config` values and the parameter count.
- The optimizer and schedule groups hold the reference recipe as data.
- The evaluation section holds the token ids of two batches and their argmax.
- The generation section holds the prompt, the greedy identifiers, and the mask.
- The SFT section holds the valid-target count and the zero-weight count.
- The RL section holds four rollouts and the valid-target count.

#### Reference configuration

The trace is pinned to the shape of the committed golden, so a device run needs
a GPU at `sm_75` or newer and a fixture of its own. The sandbox caps memory at
5 GiB high and 6 GiB max.

```text
num_layers = 10
num_heads = 6
num_kv_heads = 3
hidden_dim = 384
seq_len = 256
batch = 4
vocab_size = 512
padded_vocab_size = 512
window_pattern = "SSSL"
value_embedding = true
seed = 42
steps = 5
```

`padded_vocab_size` is a separate field. `src/graph/model.cc` reads it directly. If
the test leaves the field at the default 32768, the classifier stays wide and
the logits use about 268 MB.

Use `fp32` only. Keep the shapes small. The test measures agreement, not
speed.

#### Greedy tie rule

A random 10-layer model can produce near-ties at the argmax. One unit of
roundoff can flip the result. The trace therefore records the logit margin of
every position beside the identifier it decided, and compares the identifiers
through one rule.

A maximum over the logits amplifies a one-unit change; a loss is a mean, so the
same change disappears in it. That asymmetry is why a coarse-precision section
cannot compare an identifier byte for byte. The rule is:

1. a masked position compares exactly;
2. a position whose fixture margin exceeds the tie threshold compares exactly;
3. any other position may move, but only when the run also resolves a near tie
   there;
4. at most 24 positions may move in one record, so a broad drift fails even
   where every position is a near tie.

The margin is recorded in units of the compute type at the row's largest
magnitude, not in logits. An absolute threshold cannot work, because one
representable step grows with the magnitude: a margin of `0.0078` is one bf16
step near a magnitude of one, and `0.03125` is one step near four. The
threshold is therefore the precision's noise floor:

| Section | Threshold | Positions exempt, measured |
|---|---|---|
| fp32 | 1 unit | 8 of 2048 |
| bf16 | 2 units | 31 of 2048 |
| fp8 | 8 units | 703 of 2048 |

The fp8 threshold is eight units because the classifier operands are E4M3, three
mantissa bits. `tests/numerics_trace.h` states the rule,
`tools/isolation_gate.py` applies the same rule, and
`models/nanochat-default/tolerances.json` states the threshold and the budget
per section.

The implementation measures the margin at the position that predicts each
sampled token. It reads the logits from the training graph over the whole row,
so one forward covers every step of a rollout. The separate diagnostic
threshold `kMinMargin` is `1e-5`: the fp32 leg fails below it, and a bf16 or fp8
leg prints the value. The measured minima of the committed fixture are:

| Section | Evaluation | Generation | RL |
|---|---|---|---|
| fp32 | `3.73e-3` | `5.75e-2` | `3.73e-2` |
| bf16 | `0` | `4.69e-2` | `1.56e-2` |
| fp8 | `0` | `6.25e-2` | `0` |

A bf16 or fp8 build rounds the logits to 7 mantissa bits, so the top two logits
can be exactly equal and the margin is exactly zero. Those positions are the
ones the rule relaxes, and only those. The margin records are evidence, not a
bound: a margin moves whenever a logit moves, and a logit moves below the
resolution of every recorded mean.

#### Trace inputs

Every input comes from the seed 42 and the committed tokenizer, so the fixture
needs no data file. The trace records no batch and no weight vector.

- The six pretraining batches come from a xoshiro256\*\* source seeded with
  `seed ^ 0x9e3779b97f4a7c15`. Each row draws `seq + 1` ids in `[0, vocab)`, and
  the row is the input and its one-position shift is the target.
- The evaluation batches come from the committed tokenizer
  `tests/data/loader_tokenizer.nctoken` and 128 fixed documents. The loader
  refills its buffer to 64 documents, so the packing does not depend on
  producer timing.
- The generation prompt is 16 ids from a source seeded with
  `seed ^ 0x2545f4914f6cdd1d`. Greedy decoding adds 16 ids and no stop token.
- The RL rollout uses four prompts of 16 ids each, from a source seeded with
  `seed ^ 0x5bf03635ef1b0a0d`. Greedy decoding adds 32 ids per row. The reward
  rule is a weighted mean of the generated ids, mapped to `[0, 1]`. The
  advantage is the reward minus the mean reward over the four rows.
- The SFT section reuses the first evaluation batch. The weight is 1 on the
  second half of each row and 0 on the first half, and every fifth target is the
  ignore index. The recorded normalizer is the valid-target count.
- The RL section takes the weights from the advantages on the sampled positions
  and 0 elsewhere. The scale is `1 / (num_passes * examples_per_rank)`, so the
  normalizer is `num_valid * num_passes * examples_per_rank`.

### Commands and wall-clock budget

```bash
tools/nanochat test //tests:numerics_trace_test
tools/nanochat test --profile t4 --suite correctness
```

A 10-layer CPU run with `double` GEMM over five steps is the slow part. It
takes about 60 seconds under the `t0-cpu` profile. The GPU leg takes about 10
seconds, including the repeat run of clause 2.

The CPU target carries the `manual` tag, so it stays out of the default test
loop. `tools/nanochat test --suite correctness` runs it, and
`tools/nanochat test //tests:numerics_trace_test` runs it alone. Keep the
per-merge GPU budget in the merge-gate section of [AGENTS.md](../AGENTS.md).

### Risks

- The discrete results are derived from floats, so a change that flips one
  argmax changes the fixture. A flip at a peaked position is a real change and a
  re-emission. A flip at a tied position is accepted by
  [greedy tie rule](#greedy-tie-rule), because no test can tell two tied
  candidates apart.
- A low-precision build can tie at the argmax. The margin records make that a
  measured fact and not a guess, and the tie rule bounds what a tied position
  may do. A section whose margins are mostly ties still compares every peaked
  position exactly.
- A cuBLAS version change can change the device floating-point results. The
  device floating-point contract is `//tests:train_parity_cuda_test`, and the
  tolerance record pins the CUDA and cuBLAS versions.
- The fixture depends on the pinned host thread count and on the tokenizer
  artifact of the evaluation phase. Regenerate it after a change to either.
- The trace covers the discrete results only. A pure floating-point drift that
  flips no identifier is caught by the parity tests, not here.
- The GPU's memory and the 5 GiB sandbox cap bound the sequence length and the
  vocabulary. Keep `seq_len` at or below 256.

## Proposed: per-composition replay

**Status: approved for implementation. No file named here exists yet.** The
change lands as four parts. The first two contain no behaviour change, the third
deletes one test target and moves its cases, and the fourth is the replay. The
retirement rule of
[README.md](README.md#how-to-add-a-document-and-to-retire-one) applies when the
replay lands: the durable sections move into
[the emulation tier](#emulation-the-cpu-only-tier) and
[the numerics integration test](#the-numerics-integration-test), and this
heading is removed.

### The gap

Three gates can fail on the emulation tier, and each one names a different
unit.

| Gate | Names on failure |
|---|---|
| `//tests:kernel_emu_test`, `//tests:reduction_emu_test` | The seam entry and the first offending element of one argument |
| The parity gates | The stage: a loss, a gradient norm, a count of bits per byte |
| The numeric trace | The record: `fp32/gen/ids`, `eval/argmax/<b>` |

A stage is wider than one seam entry. `QkPrepForward` of `src/graph/ops.cc` composes
one reduction and four pointwise calls for the norm of the query, then one more
pointwise call for its rotation. It composes the same six for the key. So one
stage reaches the seam twelve times, and the fused path reaches it once. A wrong
span reduction and a wrong rotation order therefore report as one stage. The
risk list above states the same limit from the other side. A floating-point
drift can flip no identifier, and only a parity gate sees it, and that gate
names a stage.

The kernel tests do name one seam entry. But the test file picks the shape and
the parameters, so the tests do not show what a real step calls, in what order,
or with which parameter values. A divergence that needs a shape the test does
not build stays invisible.

One composition also carries two arithmetic paths. `src/graph/ops.cc` reads one
override bit per composition, and each bit swaps a whole composition for one
fused entry. Three compositions carry a bit today:
`kFeatureOverrideRmsNorm`, `kFeatureOverrideQkPrep`, and
`kFeatureOverrideClassifier`. No gate compares a fused path against the
composition it replaces on the same input. A replay compares them, because both
paths are seam calls, and the record states which path ran.

This host pays for the ambiguity. The local device is below the compute
capability the tree supports ([hosts.md](hosts.md)), so the emulated kernels are
the device instrument, and their verdict is the one an operator reads.

### The precedent, and what it does not give

llama.cpp compares a graph between two backends by running it **one node at a
time**. `ggml_backend_compare_graph_backend` copies the graph into the second
backend, then walks the node list. `ggml_graph_view(graph, i, i + 1)` builds a
one-node subgraph, both backends compute it, and a callback compares the two
results. The walk is the ordinary forward pass cut into steps, so each
comparison reads correct inputs, and the first mismatch names a node index and
an operation. The reference costs no fixture, because both backends compute one
description.

This tree has no node list. [architecture.md](architecture.md) states the rule:
the five graphs are code, so a backward pass is a written program. The replay
therefore needs a list of **calls** instead of a list of nodes, and the seam
supplies it. `include/nanochat/kernels.h` is closed and versioned, and every
device kernel reaches the model through it.

The seam is at version 4 (`kKernelSeamVersion`) and holds 33 entries. A replay
records the seam and not the graph, so it attributes a divergence to a seam
entry. A wrong composition order stays the parity gates' business.

### What the seam offers today

The two implementations already exist in the tree, and neither defines the
seam's own names. That is what makes one binary possible.

- `//backends/cpu:reference` compiles `backends/cpu/kernels.cc` a second time
  through `backends/cpu/reference_prelude.h`, so every entry answers under a
  `CpuRef` name.
- `//tools/cuda_sim/emu:emulated_kernels` compiles the real device sources
  through `tools/cuda_sim/emu/emu_prelude.h`, so every emulated entry answers
  under an `Emu` name, declared in `tools/cuda_sim/emu/emu_kernels.h`.

The coverage is not the whole seam, and the plan states it.

| Group | Entries | Verdict the replay can give |
|---|---|---|
| Arithmetic entries | 24 | Emulated device code against the reference, and judged |
| Memory and device | 6 | Recorded as the allocation map, and not judged |
| Matrix multiply | 3 | Recorded, and no device leg |

The three matrix-multiply entries have no device leg because the emulated
backend hands them to `CpuRefGemm` (`backends/cudasim/BUILD.bazel`, the
delegation rule). A comparison there would compare the reference with itself.
The hand GEMM of `backends/cuda/gemm/` is not emulated at all, so the replay
does not judge it.

### The design

Three parts, all under `tests/`, plus the preparatory landings below that
unblock them.

**The record and the recorder.** `tests/replay.h` and
`tests/replay_recorder.cc`. The recorder defines every entry of the seam, so it
*is* the seam of the replay binary. A seam entry that the recorder misses is a
link error at `//src/graph:ops`, so the list cannot drift, and no ledger or count
guards it. The recorder forwards each call to the `CpuRef` name and appends one
record:

- the step, the ordinal, and the entry name;
- the parameter block, by value, as bytes;
- one descriptor per pointer argument: the allocation identifier, the byte
  offset, the byte count, and the direction;
- the fields that select a code path, such as `PointwiseParams::op` and
  `GemmMode`;
- a snapshot of every input, taken at call time, and a snapshot of every output,
  taken after the call returns.

The snapshot is not optional. `src/graph/ops.cc` passes a stack buffer to
`kernels::Memcpy` from inside the non-fused `RmsNormForward`, and that buffer
lives only for the call.

The recorder serves the five memory entries itself. It numbers each block from
`Alloc`, so a recorded address becomes an identifier, and a block keeps its
number for the life of the run. `Free`, `Memcpy`, `Memset`, and `Synchronize`
become records like the rest. The recorder reads a destination back through
`CpuRefMemcpy` and never through `kernels::Memcpy`, because that name would
re-enter the recorder.

`GetCaps` needs one decision. It answers `CpuRefGetCaps()` with two changes.
`is_device` stays false, and the recorder sets the override bits that
`NANOCHAT_REPLAY_FEATURES` names. `is_device` false keeps the pointwise floor of
`src/graph/ops.cc` out of a tiny step, and the override bits choose the fused path or
the composition. `Fused()` caches the answer in a function-local static, so one
process states one feature set. The runner supplies the variable, and one
process runs one feature set.

**The driver.** `tests/replay_driver.cc`. It replays the records in order on the
emulated implementation and gives two verdicts for each record.

- The **propagated** verdict compares after each call, so the result of call *n*
  feeds call *n+1*, and the first divergence names the call that started the
  drift.
- The **isolated** verdict allocates fresh buffers, restores the recorded
  inputs, and judges the call alone, so one run names every wrong call.

The first verdict answers "where did this start". The second answers "what is
broken". The driver skips a record whose entry has no device leg, and the
summary reports the count of skipped calls.

**The bounds.** The two-value pair lives in `tests/emu_compare.h` today, as
`Atol()` and `Rtol()`, keyed on the build precision alone. The pair gains an
argument that names the seam entry, and the default row keeps the present
values, so the three existing tests of the tier do not change.

The two pointwise entries do not get a new number. `docs/contract.md`
[the accuracy bounds](contract.md#the-accuracy-bounds) already declares one
absolute bound per pointwise code, over a stated operand envelope, and it states
the gate form as `abs(got - ref) <= the declared bound`. The replay reads that
table for the two pointwise entries. Every other entry keeps the pair.

### The step

`tests/replay_step.cc` builds one step at the smallest shape that reaches every
seam entry. The shape is one `ops::BlockShape` of batch 2, sequence 8, hidden
64, 4 heads, 2 key-value heads, and head width 16, with `has_ve` true and
causal masking.

The calls are one `ops::BlockForward` and one `ops::BlockBackward`, then one
call each of the entries a block does not reach: `ops::SmearForward` and
`ops::SmearBackward`, `ops::ClassifierForward` and `ops::ClassifierBackward`,
`ops::LossSumForward`, `ops::GradNormForward`, and one update each of
`kernels::AdamWUpdate` and `kernels::MuonUpdate`. `kernels::QuantizeFp8` runs
once so the fp8 quantizer keeps a leg. Every buffer comes from
`kernels::Alloc`, which is the recorder, so every buffer carries an identifier.

### The report

One line per divergence, and one summary.

```
step 1, call 7 of 41, PointwiseForward(kRsqrt), 4096x64, rel 3.1e-2 > 1e-4
```

The line carries the step, the ordinal and the count, the entry with the code
that selected the path, the shape, the worst relative error, and the bound.
The summary carries the first divergent call, the count of divergent calls, the
count of skipped calls, and the feature set of the run.

### The gate

One payload, one runner, and the runner joins the `all` and `sim_kernel`
suites. The payload is `//tests:replay_payload`, a `cc_binary` of `small` size
with the `sim` tag, so it rides the default loop beside
`//tests:kernel_emu_test`. The runner is `//tests:replay_test`, a `sh_test` in
the shape `//tests:cuda_sim_preload_test` already uses: it runs the payload once
per feature set.

Acceptance has five clauses.

1. Both schedule orders of `RunBothOrders` run the whole record list, so a
   missing barrier still fails.
2. On the reference shape and the fp32 tier, both verdicts report no
   divergence.
3. One corrupted record makes exactly one divergence. The line names that
   record's step, ordinal, and entry, and the process exits non-zero. The fault
   goes into the record store, not into an emulated kernel, because the
   emulator has no injection hook and the device sources belong to another
   workstream.
4. A run with an override bit set records that composition's fused entry. A run
   with the bit clear records the composition and no fused entry. Clause 4 runs
   for the three override bits of `src/graph/ops.cc`, so the two arithmetic paths of
   one composition are compared on one input. `kFeatureFusedAttention` carries
   no branch in `src/graph/ops.cc`, so it changes no record.
5. The wall clock of one run stays under 5 seconds.

### The landings

- **The graph split.** The Workflow workstream owns `src/graph/ops.cc`, and the
  Harness workstream owns `src/BUILD.bazel`. The `//src/graph:ops` library
  compiles `src/graph/ops.cc` alone. It keeps the `NANOCHAT_SIMULATOR` select,
  and `//src/graph:model` takes `":ops"` in its dependencies. The
  include list of `src/graph/ops.cc` is `src/graph/ops.h`, `nanochat/kernels.h`,
  `nanochat/pointwise_class.h`, and `src/graph/kernel_params_check.h`, so the library
  is a leaf. The split is needed because `//src:model` links the backend the
  build selects, and that backend defines the seam names the recorder must own.
- **The declarations.** The Runtime workstream owns
  `backends/cpu/reference.h`. The header declares three of the 33 `CpuRef`
  names today. It gains the other 30, which
  `backends/cpu/reference_prelude.h` already defines. The header states its own
  purpose as the declaration half of that pair, so the gap is a defect and not a
  feature. A test-local copy of those declarations would state a second
  signature for a symbol the linker binds without a check, so the header is the
  only sound place.
- **The `family_emu_test` target.** The Oracle workstream owns `tests/`.
  The target `//tests:family_emu_test` and the file `tests/family_emu_test.cc`
  go.

  - Its ten cases move into `RunCases` of `tests/kernel_emu_test.cc`. They are
    AdamW, the embedding lookup and its scatter-add, the classifier and its
    backward, the smear and its backwards, and the query and key preparation in
    both destinations. The three targets call no emulated entry in common
    today, so the union loses nothing and no case runs twice. After the merge
    the kernel target compares 19 seam entries and three private exports, and
    the reduction target compares five, which together are the 24 entries with
    a device leg.
  - The reduction entries stay in `//tests:reduction_emu_test`:
    `RowReduce`, `SpanReduce`, `GradNorm`, `ScalarDot`, and `SumFp32`. Their
    cost is the launch geometry and not the arithmetic.
  - The two targets record 0.8 seconds and 21.0 seconds, so the merged target
    keeps the `small` size class. Both files link the same dependency set, so
    the change is source-only and one build entry goes. `tests/emu_compare.h`
    states one tolerance pair for every entry, so the kit does not change.
  - The label leaves the two command lists that name it:
    [the emulation tier](#emulation-the-cpu-only-tier) of this document, and
    [emulation-engine.md](emulation-engine.md). The comment above
    `:emu_compare` in `tests/BUILD.bazel` lists the cases that arrive from
    `tests/family_emu_test.cc`, so it moves with them. All four edits land
    together.
- **The replay.** The Oracle workstream owns `tests/`. It adds
  `tests/replay.h`, `tests/replay_recorder.cc`, `tests/replay_driver.cc`,
  `tests/replay_step.cc`, `tests/replay_main.cc`, `tests/replay_test.sh`, and
  the build entries above. It adds `:replay_test` to the `all` and `sim_kernel`
  suites.

### What it is not

- It does not replace a committed fixture. A fixture finds a wrong
  **reference**. The replay finds a wrong **device kernel**.
- It does not cover a whole model. It runs one step at the smallest shape that
  reaches every seam entry.
- It is not a seam change, a backends change, or a runtime facility in `src/`.
  The first three parts are a library split, a declaration list, and one deleted
  test target, and none of them moves a symbol a caller sees.

### Risks

- The recorder is test code with its own bug surface. A wrong record makes a
  false failure or a false pass. Clause 3 checks the finder and the report, and
  clause 2 checks the clean run, and neither one proves a snapshot is faithful.
  Keep the size rule of one entry beside that entry in the recorder.
- A recorded pointer may address a block the recorder did not allocate, if a
  caller passes a stack buffer, which `src/graph/ops.cc` does. The recorder stores the
  bytes and not the address, so the replay reads the snapshot. A pointer the
  replay cannot resolve is a recorded error and not a silent zero.
- The replay judges the seam, not the graphs. A wrong composition order is
  caught by the parity gates, not here.
- One step of records is host memory. The snapshots of one block step at the
  tiny shape stay under a few mebibytes, and a larger shape breaks the 5 second
  budget of clause 5.
- The tier runs fp32 only, so a bf16 row of the bounds has no measurement
  behind it. Do not add one without a bf16 run.
- Three entries have no device leg, and the replay reports them as skipped. A
  change to the hand GEMM needs `//tests:kernel_emu_test` or a device gate, and
  this replay cannot replace either.
- The recorder pins `kKernelSeamVersion` 4. A seam bump is a link error in the
  recorder, which is the intended prompt to review the record of the new entry.
