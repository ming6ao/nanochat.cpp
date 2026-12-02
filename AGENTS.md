# AGENTS.md — Multi-agent coordination

How several coding agents work on `nanochat.cpp` in parallel without conflicting
edits, and how they share the single local GPU for tests.

See `docs/build.md` for the layers and `docs/README.md` for the reference set.
This file is about process.

> **Run everything through `tools/nanochat`.** Do not call `bazel test`,
> `nanochat_cli`, or any `*_test`/`*_dev` binary directly. The entry point
> applies the resource sandbox, the GPU job queue, and the Bazel test wrapper
> for you. Run `tools/nanochat help`; see
> [docs/command-line.md](docs/command-line.md#the-entry-point),
> [docs/sandbox.md](docs/sandbox.md) and [docs/testing.md](docs/testing.md).
> Executables refuse to start outside it.

The host: one **WSL2** machine with 12 vCPU and 7.8 GiB of memory. Its GPU is
below `sm_75`, so the tree no longer supports that GPU: the CPU backend and the
simulator run here, and a device gate needs a Turing GPU or newer on this host
or on another one. The driver is 536.99, and CUDA is 12.0. The project pins
Bazel 9.2.0 in `.bazelversion` and runs it through Bazelisk. The host has no
cmake, ninja, or clang. CUPTI is **not** available under WSL2, so Nsight/perf
profiling must happen on native Linux.

---

## 1. Ownership map: one directory, one owner

Each agent owns a directory and everything under it. **No two agents edit the
same file.** Ownership is the conflict-avoidance mechanism; reviews happen
through the integrator.

| Workstream | Owns | Depends on |
|---|---|---|
| **Architect / Integrator** | `include/nanochat/*.h`, `MODULE.bazel`, `.bazelrc`, top-level `BUILD` files, `tools/nanochat`, `python/nanochat_cpp/cli.py`, `python/nanochat_cpp/_entry.py`, `README.md`, `AGENTS.md`, `CONTRIBUTING.md`, `docs/**` | — |
| **Contract** (the architect) | `docs/contract.md`, the frozen headers below, `src/spec/**` (the vocabulary, the model description, the plan, and the device table), and this document | — |
| **Model owners** (one per model) | `models/<name>/**`: the definition and `tolerances.json`, never a fixture payload | `docs/**`, the frozen headers |
| **Runtime** | `include/nanochat/tensor.h`, `src/runtime/**`, `backends/cpu/` (`caps.json` is the device's single declaration; no header row is added per device) | frozen `kernels.h` |
| **Oracle** | `tools/dump_*.py`, `tests/`, `tests/data/*.bin`, `tests/data/models/**` | frozen `tensor.h` |
| **Kernel agents** (one per kernel file) | `backends/cuda/kernels/<kernel>.cu` + `<kernel>_test.cc` + `<kernel>_benchmark.cc` in the same directory | frozen `kernels.h` |
| **Kernel agents** (shared) | `backends/cuda/kernels/testing/**` (host test scaffolding), `dev/kernels/**` (unpromoted prototypes) | — |
| **Kernel agents** (the hand GEMM) | `backends/cuda/gemm/**` and `backends/cuda/gemm.cu` | frozen `kernels.h`, frozen `tensor.h` |
| **Collective** | `backends/cuda/collective/**` | frozen `kernels.h`, `src/runtime/rendezvous.h` |
| **Workflow** | `src/graph/**`: ops, the model, the factory, the inference view, generate (the rollout seed mix), and the private headers those units own | `kernels.h`, CPU backend |
| **Optimizer** | `src/optim/**` | `kernels.h` |
| **Harness** | `src/harness/**` (the flag parser, the command table, the loop, eval, the meter, the RL worker), `src/nanochat_cli.cc`, `src/plan_main.cc`, `include/nanochat/{data,scheduler,logger,mfu}.h` | Model API |
| **Python surface** | `python/**` except `cli.py` and `_entry.py` (`pipeline.py` and `tests/pipeline_test.py` are here), `bindings/**`, `tools/modal/app.py`, `tools/modal/modal_app_test.py` | C ABI `capi.h`, Model API |
| **Distributed** | `src/dist/**` (the mesh, the mesh collective, the mesh runtime, the mesh train driver), `include/nanochat/mesh*.h` | `src/harness/train.h`, the seam |
| **Data pipeline** | `src/data/**`, `src/tokenizer/**`, `src/parquet/**`, `include/nanochat/{tokenizer,bpe_trainer}.h` | frozen `data.h` |
| **Notebooks** | `notebooks/**` | `docs/hosts.md` |
| **Simulator** | `tools/cuda_sim/**` (the API interposer, the emulation engine, `cuda_sim.map`, `check_symbols.py`), and `backends/cudasim/**` (the emulated backend: it serves the seam from the device sources, and it consumes `//backends/cpu:reference` and `//tools/cuda_sim/emu`) | `docs/emulation-engine.md`, frozen `tensor.h` |
| **Build** | `MODULE.bazel`, `.bazelrc`, `BUILD.bazel` (setup only) | Architect |
| **Bootstrap** | `tools/bootstrap/**` (`bootstrap.py`, `host_packages.py`, `toolchain.toml`, `packages.lock.toml`, `bootstrap_test.py`, `README.md`) | `docs/prerequisites.md`, the entry point's command table |
| **Gate runner** | `tools/ci/**` (`gates.sh`) | `AGENTS.md` 5.5, the entry point's command table |

The one-job chain of [docs/post-training.md](docs/post-training.md) adds no
workstream, because decision D9 gives each of its files an owner that already
exists. `python/nanochat_cpp/pipeline.py` and `python/tests/pipeline_test.py`
are the Python surface's, as are `tools/modal/app.py` and
`tools/modal/modal_app_test.py`. `src/cli.{h,cc}` is the Harness's, beside
`src/harness/train_command.cc` and `src/nanochat_cli.cc`, so one workstream owns the
flag parser, the handler that reads it, and the binary that runs it.
`src/graph/generate.cc` is the Workflow's. A per-directory `BUILD.bazel` still
belongs to the directory's owner (`AGENTS.md` §6), so `python/BUILD.bazel` is
the Python surface's and `src/BUILD.bazel` is the Harness's, because the two
entry binaries and the test aggregation are its; the
one stage binary is declared there and the chain's two tests in
`python/BUILD.bazel`, so the root `BUILD.bazel` gains nothing.

**Frozen interfaces** (contract-owned: the architect; coordinate before
editing):

- `include/nanochat/kernels.h` — the backend seam.
- `include/nanochat/device_profile.h` — the simulator's capability table and
  the one device rate accessor (additive; `PeakFlopsForDevice` reads it).
- `include/nanochat/tensor.h` — `Tensor`, `ComputeType`, `DType`, `Caps`.
- `include/nanochat/config.h` — `Config`.
- `include/nanochat/model.h` — the public Model API.
- `include/nanochat/capi.h` — the C ABI for the in-process Python API.
- `include/nanochat/plan.h` — the pure `BuildPlan` and its `PlanRequest`
  (contract-owned).
- `include/nanochat/model_spec.h` — the closed `ModelSpec` description
  (contract-owned).

A frozen header may still gain symbols during Wave 0. After the freeze, edits
stay architect-owned, and additive changes are preferred.

A bring-up may not edit a frozen header, a shared build file, or another
package without a contract extension first; that is the rejection list of
[docs/model-bringup.md](docs/model-bringup.md). The device axis is
closed: no new backend is planned, so the one GPU the tree runs on is the one
it will run on.

---

## 2. Commits, worktrees, and one writer per tree

- **A worktree on `main` is never committed in.** Leave every change in the
  working tree, uncommitted. Ask the operator for explicit approval before a
  commit, and wait for that approval. Do not commit because a task looks
  finished, and do not commit because a gate passed.
- **A worker subagent may commit in its own worktree.** One tree has one writer,
  so a subagent that needs a commit takes a worktree of its own and commits
  there. The rule above is about the worktree the operator shares.
- **A commit on `main` is not a grant.** Section 1 still states the owner of
  every directory, and the frozen headers below it are still the architect's.
- **A separate worktree is a tool for isolation, and it is optional.** Use one
  when a change needs a scratch tree of its own:

```bash
git worktree add ../nanochat.cpp.<ws>
```

- **One writer per tree.** Two agents never edit one tree at the same time.

---

## 3. Sequencing: freeze first, then fan out

Parallelism is gated on interface readiness, not on agent availability.

**Wave 0 (serial, blocking) — do not parallelize before this**

1. `MODULE.bazel` + `.bazelrc` + Bazel/CUDA spike (`sm_75`, one kernel, one
   `gpu` test).
2. Freeze `kernels.h`, `tensor.h`, `config.h`, `model.h`.
3. CPU reference backend: every kernel as a naive loop.
4. `tools/dump_fixtures.py oracle` +
   `tests/data/models/nanochat-default/debug_state.bin` fixtures.
5. `Model` skeleton on the CPU backend (forward + backward end to end).

**Wave 1 (parallel).** Kernel agents each own one kernel file: the implementation,
its finite-difference test in the same directory, and the oracle fixture test.

**Wave 2 (parallel).** Workflow, optimizer, harness — unblocked because the CPU
backend from Wave 0 already runs the full graph.

**Wave 3 (serial).** Oracle parity (fwd -> bwd -> loss curve), Turing port,
fusion/tuning.

The CPU backend is what makes Wave 2 parallel with Wave 1. Never let the GPU be
on the critical path for correctness iteration.

---

## 4. Definition of Done (per workstream)

The canonical checklist — build, CPU tests, small-shape GPU correctness,
finite-difference checks, oracle parity, and formatting — lives in
[docs/testing.md](docs/testing.md). Scheduling of the GPU tiers is in §5.

---

## 5. Coordinating the single local GPU via the sandbox gateway

There is **one GPU** and **one host**. Two failure modes are worth avoiding.
The first is several agents launching training jobs or benchmarks at once. That
thrashes the one GPU and invalidates timings. The second is a runaway test
that exhausts host RAM or CPU.

The process-launch boundary handles both, through `python/nanochat_cpp/sandbox.py` (limits) and
the GPU job queue (one worker owns the GPU). See [docs/sandbox.md](docs/sandbox.md)
for the limits and [docs/gpu-scheduling.md](docs/gpu-scheduling.md) for the
queue.

### 5.1 Tier the tests

Test tiers are defined in [docs/testing.md](docs/testing.md). The scheduling
rule here is: T0 runs in parallel under the `t0-cpu` profile; T1/T2/T3 are
serialized through the queue and exclusive; T3 runs on native Linux.

Rule: **the inner development loop is T0.** GPU tiers are gates, not iteration
tools. If an agent finds itself waiting on the GPU to test logic, it should have
been testing on CPU.

### 5.2 The sandbox gateway

The entry point is **`tools/nanochat`** (`tools/nanochat help`): it picks the
profile, applies the sandbox, submits the GPU job, and builds the correct Bazel
test command. Use it for every run:

```bash
tools/nanochat build                 # the CPU backend product
tools/nanochat test                  # all non-GPU tests, each sandboxed
tools/nanochat test --gpu <target>   # GPU tests, one queue job per action
tools/nanochat lint                  # Google C++ Style gate (clang-format + checks)
tools/nanochat train -- <binary> ...  # profile=train
tools/nanochat eval  -- <binary> ...  # profile=eval
tools/nanochat verify -- <binary> ... # profile=t2-parity
tools/nanochat gpuq status            # the queue depth and the worker
```

Below it, the GPU queue owns the device. One worker process runs the jobs in
first-in, first-out order, and it assigns the devices. The worker runs each job
through `python/nanochat_cpp/sandbox.py`. That program applies a cgroup v2 budget (RAM, CPU,
pids, wall clock) through the **unprivileged systemd user manager**, then
verifies the limits. It needs no root and no container runtime. Full sources:
`tools/nanochat`, `python/nanochat_cpp/gpu_queue.py`, `python/nanochat_cpp/sandbox.py`,
`tools/sandbox/profiles.json`.

- GPU suites: `tools/nanochat test --gpu <target>` submits one job per test
  action; a bare GPU binary runs as `tools/nanochat gpu -- <binary>`.
- The queue: `tools/nanochat gpuq list`, `gpuq status`, `gpuq logs <id>`,
  `gpuq cancel <id>`, `gpuq stop`, `gpuq prune`.
- A bare CPU test or binary: `tools/nanochat run t0-cpu -- <binary>`.
- Keep a log (`/tmp/nanochat-gpu.log`) so agents can see who used the GPU, and
  `/tmp/nanochat-sandbox.log` for the per-launch limits.

**Profiles.** Every launch runs under a named profile. The profile states the
CPU quota, the two memory bounds, the task count, the CPU affinity, and the wall
clock, and `tools/nanochat` picks it for you. The profiles and their numbers are
generated into [docs/sandbox.md](docs/sandbox.md#profiles) from
`tools/sandbox/profiles.json`, so do not restate a number here: a copy drifts,
and this file is the one a reader trusts most.

The aggregate ceiling is installed automatically on the first launch; the
drop-in is `tools/sandbox/nanochat.slice`. Every launch is placed in
`nanochat.slice`, so concurrent T0 jobs cannot add up past the host budget even
if each is small.

### 5.3 Test tagging in Bazel

```python
cc_test(
    name = "rms_norm_gpu_test",
    srcs = ["rms_norm_test.cu"],
    tags = ["gpu", "manual"],   # excluded from default runs
    ...
)
```

- `-gpu` filter for the fast default test loop.
- `--local_test_jobs=1` for GPU runs.
- `manual` keeps GPU targets out of `bazel test //...` churn.

### 5.4 Discipline

- **Tiny shapes by default.** The tier shapes are in
  [docs/testing.md](docs/testing.md#the-four-conformance-tiers). A T1 test
  takes microseconds, not seconds.
- **Fixed seeds and committed fixtures.** The oracle is data, so GPU tests never
  need torch at runtime.
- **One job at a time on the GPU.** No concurrent training, no concurrent
  benchmarks, no profiler alongside a test.
- **Sandbox everything that runs longer than a few seconds.** Training, eval,
  GPU tests, and benchmarks go through `tools/nanochat`; the aggregate
  `nanochat.slice` is the only thing preventing cross-agent out-of-memory.
- **Builds are bounded and serialized.** A separate worktree starts its own
  Bazel server; `.bazelrc` caps its heap and idle lifetime and `tools/nanochat`
  holds one build lock, so concurrent worktrees queue instead of multiplying the
  budget. Run `tools/nanochat shutdown` when a worktree is finished, then
  `tools/nanochat prune --worktree <root> --apply`: the output base outlives the
  worktree and piles up (see [docs/sandbox.md](docs/sandbox.md)).
- **Never bypass the entry point.** Executables call
  `nanochat::RequireSandboxOrDie` at startup and exit with the corrective
  command when launched outside `tools/nanochat`
  ([docs/command-line.md](docs/command-line.md#the-entry-point)).
- **Benchmarks are separate from correctness.** A benchmark that runs anytime
  will eventually collide with a test; run benchmarks through the queue and
  record the commit hash.
- **Profile artifacts are not source.** `.nanochat/profiles/` is ignored by
  git, and one trace is hundreds of megabytes. Keep every record and the last
  two traces per target. The retention command is in [docs/profiling.md](docs/profiling.md)
  [retention](docs/profiling.md#retention).
- **`CUDA_LAUNCH_BLOCKING=1`** only for debugging, never for timing.
- **Profile on native Linux.** Under WSL2, CUPTI is unavailable; do not try
  Nsight there.
- **Detect a stuck GPU.** If a job leaves the device in a bad state, the
  worker's `nvidia-smi` gate refuses the next job until it clears; the
  integrator can `nvidia-smi` / reset.

### 5.5 Merge-gate GPU budget

The integrator runs, for each change that lands on `main`:

- `tools/ci/gates.sh` (doctor and lint, in order, on one host).
- `tools/nanochat lint` (the Google C++ Style gate).
- `bazel test //... --test_tag_filters=-gpu` (all CPU tests, under `t0-cpu`).
  A host with no CUDA toolkit states `tools/nanochat test` instead: it answers
  `//:host_tests`, which is `//:all_tests` minus the four packages whose targets
  need the toolkit, because `//...` fails at analysis there and not at a test.
  The emulation suites ride this loop: they are CPU-only and need no queue.
  Two targets carry `manual` and stay out of it. `//tests:cuda_sim_preload_test`
  needs `tools/nanochat test //tests:sim_api`. `//tests:numerics_trace_test`
  replays a 10-layer trace, which is too slow for the inner loop; run it
  through the simulator suite below.
- `//python:pipeline_test` rides that loop too. It is the gate of the whole
  post-training chain ([the integration
  gate](docs/post-training.md#the-integration-gate)): one job file, base then
  SFT then RL at the `demo` profile, over the
  committed fixtures and the real stage executables, about 5 s. It has no CUDA
  twin: the chain's device leg was retired when `src/graph/ops.cc` began to refuse a
  run whose narrowest pointwise pass moves less than one launch of traffic
  (`include/nanochat/pointwise_class.h`). The floor is a shape floor, `rows *
  hidden` of at least 2.51 million, and the `demo` profile is 4,096 rows of
  hidden 128 over a corpus of 119 tokens, so no batch reaches it. A device chain
  run states the floor itself, which is `h100` at batch 20.
- `tools/nanochat test --profile h100` when the change touches a kernel, the
  backend seam, or the device profile (`docs/emulation-engine.md`). It is still
  CPU only. Its `correctness` suite carries the CPU and simulator legs of the
  staged
  numeric trace (`docs/testing.md`), so that run also gates Path A. Its
  `kernel` suite carries `//backends/cudasim:seam_test`, which runs the seam the
  emulated backend serves through the reference's own identities, so a change
  to that backend fails here and not on a GPU;
  `//tools/cuda_sim/emu:mma_emu_test`, which pins the reduction scratch inside
  the poison fill; the family and reduction comparisons; the coverage ledger;
  and `//tests:replay_test`, one step recorded against the reference and
  replayed on the device sources.
- `tools/nanochat test --config=cudasim --suite graph` at a Wave boundary, and
  on any change to `backends/cudasim/**`, `tools/cuda_sim/**`, or `src/model`.
  It runs the real model from the device sources against the committed fixture,
  which is the one leg that proves the backend and not only the seam. It costs
  about 150 s, so it does not ride the per-commit loop.
- A single T1 GPU smoke test covering the changed kernel (`t1-gpu`).
- T2 parity only at Wave boundaries, not per commit (`t2-parity`). The numeric
  trace at that tier is `//tests:numerics_trace_test` under `--config=sim`; its
  device leg was retired with the chain's, for the same pointwise floor, because
  the trace is pinned to the shape of its committed golden.

This keeps GPU time bounded and predictable.

---

## 6. Conflict avoidance checklist

- One directory, one owner; frozen headers touched only by the architect.
- Bazel dependency edges enforce the dependency invariants in `docs/build.md`;
  an agent literally cannot reach across a layer.
- Stubs exist from Wave 0, so the tree always builds and links.
- New files go under the agent's own directory; never append to another agent's
  file.
- `BUILD.bazel` files are owned per directory; only the build agent edits the
  root ones.
- Shared docs (`README.md`, `AGENTS.md`, `CONTRIBUTING.md`, `docs/**`) are
  architect-owned.
- One document covers one subject. A campaign plan is not a document: its
  durable sections move into the reference document when its last row lands.
  The retirement rule is at the end of `docs/README.md`. Do not add a
  `*-plan.md` file expecting it to stay.

---

## 7. Communication artifacts

- Per-workstream brief: the frozen header(s), the owned directory, the
  Definition of Done, the exact test command. Agents should not need to read the whole repo.
- `backends/cuda/kernels/README.md`: the convention for the per-kernel tests
  and benchmarks that sit next to each kernel.
- `dev/kernels/README.md`: the convention for the unpromoted prototypes.
- `docs/profiling.md`: the measurement protocol, the debugging interface
  (`tools/nanochat doctor` / `profile`), and the benchmark battery. Read it
  before investigating a slowdown. `tools/nanochat doctor` is the first command
  to run when a timing looks wrong. The profile-guided optimization loop is
  there too, under its own heading.
- `docs/roofline.md`: the bound that judges a step, and the attainment record
  that joins a bound with a measurement.
- `docs/baselines.json`: the measured baselines. A performance claim cites one
  entry, not a number in prose.

---

## 8. Anti-patterns

- Editing a frozen header to make a kernel compile.
- Running training or long benchmarks on the GPU outside the queue.
- Running training, eval, a GPU test, or a benchmark without `tools/nanochat`.
- Calling `bazel test`, `nanochat_cli`, or a `*_test`/`*_dev` binary directly
  instead of going through `tools/nanochat`, whose command surface is in
  [docs/command-line.md](docs/command-line.md#the-entry-point).
- Using the GPU as the first place to test logic instead of the CPU reference.
- Two agents editing the same file "because it was small".
- Committing in the worktree the operator shares, or committing without
  explicit approval. §2 states the rule and the one exception.
- Adding a third-party runtime dependency without an admission record in
  `docs/dependency-admission.md`.
- Building a compiler/IR/autograd engine — see `README.md` § What this is not.
