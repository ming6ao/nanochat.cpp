# Hosts: the toolchain, the resources, and the run books

This tree runs on a workstation, a notebook, and an H100 node. This document
states the toolchain each one needs, the resources each one gives, and one run
book per host.

The limits a process runs under are [sandbox.md](sandbox.md)'s subject. The
device a job runs on is [gpu-scheduling.md](gpu-scheduling.md)'s.

## Goals

- Keep one source tree for every host.
- Keep the compute code free of host concerns.
- Let each host choose its compiler, its sandbox, and its devices.
- Fail loudly when a binary runs outside the entry point.

## Host differences

| Concern | Workstation | Kaggle Notebook | Mechanism |
|---|---|---|---|
| Host compiler | gcc-12 | image gcc | `.bazelrc.local` |
| CUDA arch | none | sm_75 | `--@rules_cuda//cuda:archs=sm_75` |
| Precision | fp32 | fp32 | build default |
| Sandbox | systemd cgroups | none | `NANOCHAT_SANDBOX_BACKEND` |
| GPU count | one | two | `NANOCHAT_GPU_DEVICES` |
| Build jobs | four | two | `.bazelrc.local` |

## Toolchain

### The current defect

The tracked `.bazelrc` pins `CC` to `/usr/bin/gcc-12`. That path is correct
for the WSL2 host. It is wrong for every other host, and it stops the build
there.

### Decision: keep gcc, do not switch to clang

Do not switch the host compiler to clang. The reasons follow.

- `nvcc` calls the host compiler through `-ccbin`. NVIDIA tests this path with gcc.
- The WSL2 host has no clang. A switch adds a dependency to that host.
- Kaggle already has a gcc that the image CUDA supports.
- The defect is the hard-coded path, not the compiler family.

A clang migration is later work. It pays off for compile speed and for
`clangd`. It does not change device code correctness. Do it only when a
measurement shows a clear benefit.

Clang can compile CUDA source directly, without `nvcc`. That path needs a
different `rules_cuda` toolchain. It is a separate project with its own risk.

### Fix

- Remove `CC` and `CXX` from the tracked `.bazelrc`.
- Add `try-import %workspace%/.bazelrc.local` at the end of `.bazelrc`.
- Keep the gcc-12 pins in a host file, `.bazelrc.wsl`.
- Let each host write its own `.bazelrc.local`.
- Set `CUDA_HOME` in the host file when autodetection fails.

### Named configs

| Config | Arch | Precision | Backend |
|---|---|---|---|
| default | sm_75 | fp32 | cpu |
| `cuda` | sm_75 | fp32 | cuda |
| `hopper` | sm_90 | bf16 | cuda |

A Turing build passes `--config=cuda --@rules_cuda//cuda:archs=sm_75`, because
Turing has no bf16 and the T4 runs fp32 ([precision.md](precision.md)). The
tree keeps no named Turing config: the build helper emits the flags.

The `hopper` config selects the bf16 CUDA build for a Hopper GPU, `sm_90`. It
is the hand-run form of the same build the chain's H100 leg runs. A simulated
build adds the engine: `--config=hopper --config=sim` answers from the device
profile table instead of the GPU
([build.md](build.md#backends-precision-and-devices)). It is a hand-run
shorthand only: `_build._build_command` still emits its explicit flag triple,
`--config=cuda --define=precision=<p> --@rules_cuda//cuda:archs=<a>`, and
never a named config, so the H100 leg and a hand run are the same build.

The Kaggle host file sets the arch to sm_75 and the resource budget. It does
not set the backend. The backend stays per-command, so the CPU test loop keeps
the CPU backend and fp32.

## The sandbox on a host without cgroups

A host without cgroup v2, such as a Kaggle Notebook, sets
`NANOCHAT_SANDBOX_BACKEND=none`. The entry point then runs the command
directly and keeps the guard. The selection, the behaviour of `none`, the
verifier, and the forwarding of the choice to a test action are in
[sandbox.md](sandbox.md). The GPU is [gpu-scheduling.md](gpu-scheduling.md)'s
subject.

## Build resources

The tracked `.bazelrc` sizes the Bazel server for the 12 vCPU workstation. A
host with fewer cores must lower `--jobs` and `--local_resources`.

| Setting | Workstation | Kaggle |
|---|---|---|
| `--jobs` | 4 | 2 |
| `--local_resources=memory` | 3072 | 2048 |
| server heap | 1500m | 1024m |

Put the host values in `.bazelrc.local`.

## Kaggle

Design and procedure for `nanochat.cpp` and `pi` on a Kaggle Notebook.
Sections 1 to 7 define the toolchain, the optional sandbox, and the device
selection.

`tools/kaggle/bootstrap.sh` prepares the host and
`tools/kaggle/github-setup.sh` prepares the clone.

### Host description

| Property | Value |
|---|---|
| Environment | container, no systemd |
| GPU | two T4 GPUs, sm_75 |
| GPU memory | 16 GiB per GPU |
| CUDA | the image toolkit, version 12.x |
| CPU and RAM | the notebook plan quota |
| Working directory | `/kaggle/working`, writable |
| Input directory | `/kaggle/input`, read only |
| Output | `/kaggle/working`, within the output quota |
| Session | the notebook session limit |

The notebook uses one container. The container has no systemd and no cgroup v2
user manager. The resource sandbox in sandbox.md cannot run here.

### Sandbox decision

Do not use the sandbox on Kaggle. Set `NANOCHAT_SANDBOX_BACKEND=none`. The
container is the resource boundary, and the notebook quota is the ceiling.

The `none` backend still keeps the entry-point guarantee. A binary outside
`tools/nanochat` still fails.

Do not set `NANOCHAT_SANDBOX` by hand. The entry point handles the
configuration. The sentinel is only for a manual one-off run.

An agent session is also off on this host, because the session is a systemd
slice. `tools/nanochat session start` refuses with a message, and a build
skips the session routing instead of failing the read-back. The container
quota is the build's only ceiling.

### Setup

The bootstrap script `tools/kaggle/bootstrap.sh` prepares one session. It does
this:

1. Install `git`, `build-essential`, `curl`, and `ripgrep` when absent.
2. Install Bazelisk into `~/.local/bin`.
3. Install Node.js 22.19 or newer.
4. Install `pi` with the pi installer.
5. Export `CUDA_HOME=/usr/local/cuda` and add `nvcc` to `PATH`.
6. Write `.bazelrc.local` for the Kaggle host.
7. Write `~/.nanochat.env` with the host contract.
8. Run `tools/nanochat doctor`.

`~/.nanochat.env` holds the host contract: `NANOCHAT_SANDBOX_BACKEND`,
`NANOCHAT_CPP_BACKEND`, `NANOCHAT_CPP_PRECISION`, `NANOCHAT_CUDA_ARCH`,
`NANOCHAT_CPP_CACHE`, and `CUDA_HOME`. The notebook reads the file after
bootstrap. The terminal sources it with `source ~/.nanochat.env`.

The Kaggle host file sets only the arch and the resource budget:

```
build --@rules_cuda//cuda:archs=sm_75
build --jobs=2
build --local_resources=memory=2048
startup --host_jvm_args=-Xmx1024m
```

The backend and the precision stay per-command. The CPU test loop keeps the
CPU backend and fp32. A GPU command adds `--config=cuda`.

#### The setup module

The notebook loader cell clones the repository and adds `python/` and
`notebooks/` to `sys.path`. The module `notebooks/kaggle_setup.py` does the
rest:

1. `ensure_repository` fetches and pulls.
2. `run_bootstrap` runs `tools/kaggle/bootstrap.sh`.
3. `load_host_env` reads `~/.nanochat.env`.
4. `apply_host_path` prepends the tool directories to `PATH`.
5. `build_library` builds the T4 library and pins `NANOCHAT_CPP_LIB`.

The notebook calls `kaggle_setup.setup()` once. A change to a setup step takes
effect on the next run, so you do not import the notebook again.

Set the notebook to GPU T4 x2 and Internet on. The committed notebook metadata
requests both. Confirm them in the notebook settings.

### Build and test

Run every command through `tools/nanochat`, as on the workstation.

| Command | What it does |
|---|---|
| `tools/nanochat build` | Build every target for sm_75, CPU backend |
| `tools/nanochat test` | CPU tests under the `none` sandbox |
| `tools/nanochat test --gpu //...` | T1 GPU tests, fp32 |
| `tools/nanochat test --gpu //tests:oracle_cuda_test` | T2 oracle parity |

The first session must prove the toolchain. Do this in order:

1. `tools/nanochat doctor`
2. `tools/nanochat build`
3. `tools/nanochat test`
4. `tools/nanochat test --gpu //backends/cuda/kernels:precision_gpu_test`
5. `tools/nanochat test --gpu //tests:oracle_cuda_test`
6. `tools/nanochat test --gpu //tests:train_parity_cuda_test`

The entry point gains a `--config NAME` option for `build` and `test`. It
forwards the named config to Bazel.

### Data and persistence

The repository lives under `/kaggle/working/nanochat.cpp`. The directory is
writable. It does not persist between sessions unless the notebook saves it.

- Put the parquet dataset and the checkpoints under `/kaggle/working`.
- Put read-only data in a Kaggle dataset, and mount it at `/kaggle/input`.
- The repository holds the oracle fixtures in `tests/data/`. They need no download.
- Commit the notebook to save the output. The session stops when the time
  limit expires, and the running processes stop with it.

### Running pi

`pi` needs Node.js 22.19 or newer. The bootstrap installs it. Then run pi in
the repository directory.

- The terminal interface needs a terminal. Use the notebook terminal when it
  exists.
- Print mode needs no terminal. Use `pi --print "..."`.
- Start the terminal interface under `tmux` for a long session.
- Set the provider key with an environment variable. Do not write the key to
  the repository.

Example print-mode call:

```bash
pi --print "Run tools/nanochat doctor and summarize the device state."
```

### Clone, commit, and merge pull requests

#### Credentials

Use one fine-grained personal access token for the `nanochat.cpp` repository.
Give the token these permissions:

- Contents: read and write
- Pull requests: read and write
- Metadata: read

Store the token in a Kaggle Notebook secret with the label `GH_TOKEN`. Kaggle
secrets belong to the notebook and stay out of the repository.

A deploy key can push a branch. A deploy key cannot call the pull-request API.
Use the token for both push and merge.

#### Session setup

A Python cell reads the secret and exports it. Child shells and `pi` then
inherit the value.

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GH_TOKEN")
os.environ["NANOCHAT_REPO"] = "owner/nanochat.cpp"
os.environ["GIT_AUTHOR_NAME"] = "Kaggle Agent"
os.environ["GIT_AUTHOR_EMAIL"] = "kaggle@example.com"
```

A shell cell then prepares the host:

```bash
tools/kaggle/bootstrap.sh
tools/kaggle/github-setup.sh
```

#### The GitHub helper

`tools/kaggle/github-setup.sh` does this:

1. Install `gh` into `~/.local/bin` when absent.
2. Stop when `NANOCHAT_REPO` or `GH_TOKEN` is absent.
3. Run `gh auth setup-git`. Git then uses the token.
4. Set `user.name` and `user.email` from `GIT_AUTHOR_NAME` and `GIT_AUTHOR_EMAIL`.
5. Clone `nanochat.cpp` into `/kaggle/working/nanochat.cpp`.

The key line is `gh auth setup-git`. A remote URL with the token leaks the
token to `git remote -v` and to the model context.

```bash
##!/usr/bin/env bash
set -euo pipefail

: "${GH_TOKEN:?set GH_TOKEN from a Kaggle secret}"
: "${NANOCHAT_REPO:?set NANOCHAT_REPO to owner/nanochat.cpp}"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v gh >/dev/null 2>&1; then
  ver=2.63.2
  tmp=$(mktemp -d)
  curl -fsSL "https://github.com/cli/cli/releases/download/v${ver}/gh_${ver}_linux_amd64.tar.gz" \
    | tar -xz -C "$tmp"
  install -m 0755 "$tmp/gh_${ver}_linux_amd64/bin/gh" "$HOME/.local/bin/gh"
fi

gh auth setup-git
git config --global user.name  "${GIT_AUTHOR_NAME:-Kaggle Agent}"
git config --global user.email "${GIT_AUTHOR_EMAIL:-kaggle@example.com}"

dest=/kaggle/working/nanochat.cpp
clone_url="https://github.com/$NANOCHAT_REPO"
[[ -d $dest ]] || git clone "$clone_url" "$dest"
git -C "$dest" fetch --all --prune
```

Set `NANOCHAT_REPO` to the account and the repository, for example
`owner/nanochat.cpp`.

#### Branch, commit, push, and pull request

```bash
cd /kaggle/working/nanochat.cpp
git switch -c agent/t4-kaggle
git add -A
git commit -m "feat: add the T4 build config"
git push -u origin agent/t4-kaggle
gh pr create --fill --base main
```

#### Merge

```bash
gh pr merge --squash --delete-branch
gh pr merge --auto --squash     # wait for the checks
```

GitHub does not let a user approve their own pull request. When `main`
requires an approving review, the token cannot supply it. Use a second
account, a machine user, or `--admin`. When only status checks gate `main`,
`gh pr merge --auto --squash` waits for the checks.

#### What pi may do

- The project `AGENTS.md` stops the main agent from a commit without approval.
- A prompt can grant the approval for the session. Example: "Commit to a
  branch and open a pull request. Do not merge."
- Keep the merge as a human step. The agent opens the pull request.

#### Session lifetime

A Kaggle session ends at the time limit. The container and its processes stop.

- Push every branch before the session ends. The session loses a local commit
  otherwise.
- `/kaggle/working` does not survive a new session on its own. Clone the
  repository again, or keep it in a Kaggle dataset.
- The `pi` session directory is ephemeral. Put durable notes in the repository.

#### Security

- Use a fine-grained token for one repository, with a short expiry.
- Do not put the token in a remote URL. Use `gh auth setup-git`.
- Do not print the environment. The token enters the model context.
- Rotate the token after a shared session.

### Two T4 GPUs

The model is single-device. One job uses one GPU. Two GPUs give two options.

Option A: two independent jobs. Run one job on device 0 and one on device 1.
The queue runs one job at a time, so this option needs stage Q6 of
gpu-scheduling.md: one job per free device subset.

Option B: data-parallel training. One process owns each GPU. The processes
all-reduce their gradients with the native ring, then each process steps its
optimizer.
The design is in [python.md](python.md) [migration](python.md#migration).
Start it only after the single-GPU path is fast.

### Limits and risks

| Risk | Effect | Response |
|---|---|---|
| No cgroup sandbox | A runaway job can exhaust the container | Rely on the notebook quota |
| Session time limit | Processes stop without warning | Save often. Commit the notebook |
| Output quota | Large checkpoints fail to save | Keep few checkpoints |
| No internet | Bazelisk, npm, and pi fail to install | Preload a Kaggle dataset |
| GPU quota | A weekly GPU-hour limit | Keep the GPU for gates |
| Driver mismatch | The image CUDA and the driver disagree | Check with `tools/nanochat doctor` |
| `rules_cuda` autodetect | The toolkit path is not found | Set `CUDA_HOME` |
| No CUDA toolkit | The CUDA build cannot compile | Use the emulation tier: `tools/nanochat test --profile h100` needs no toolkit |

### Definition of done

1. `tools/kaggle/bootstrap.sh` prepares a fresh session.
2. `tools/nanochat build` succeeds with the `none` sandbox.
3. `tools/nanochat test` passes.
4. The T1 GPU tests pass in fp32.
5. The T2 oracle and train-parity gates pass on sm_75.
6. `pi --print` runs a `tools/nanochat` command.
7. `gh pr create` opens a pull request from the session.
8. `gh pr merge` merges the pull request on the origin.

## The pipeline chain

The chain runs on three hosts, and each one contributes what its runtime
fixes. The stages, the per-host procedure, the gates, and the host block of a
run's report are in [post-training.md](post-training.md) [One chain on three
hosts](post-training.md#one-chain-on-three-hosts), [Generation for
rollouts](post-training.md#generation-for-rollouts). The setup of the Kaggle
host is [kaggle](#kaggle) above, and the H100 node is [the H100 node run
book](#the-h100-node-run-book).

## The H100 node run book

A run book for one depth-24 pretraining run on eight H100 GPUs. It states the
memory plan, the batch plan, the data plan, the launch, the acceptance
criteria, and the record to keep. The designs it depends on are precision.md,
[attention.md](attention.md), [performance-model.md](performance-model.md),
and [emulation-engine.md](emulation-engine.md).

### Goal

Train one depth-24 model on eight H100 GPUs, and compare the result and the
step time against the reference.

The reference is the nanochat leaderboard entry for commit `a825e63`: a
depth-24 model with fp8 training, a token-to-parameter ratio of 8, and an
average of 1.65 hours over five runs.

### The node

| Item | Value |
|---|---|
| Accelerator | 8 H100 SXM GPUs, 80 GiB each |
| Interconnect | NVLink 4.0 with NVSwitch, one node |
| Host toolkit | CUDA 12.0 or newer; record the exact version |
| Collective | The native ring with the NVLink transport |
| Node count | One |
| Second transport | An RDMA adapter with GPUDirect RDMA, if the native ring is used |

Prerequisites:

   ring has its NVLink transport.
2. The bf16 compute path from `docs/precision.md` Stage 2a.
3. The fp8 path from precision.md, if fp8 is used.
4. The acceptance criteria in [the H100 node run book](#the-h100-node-run-book). Agree them before the run starts.

Record the `nvlink` view of the node with `nvidia-smi topo -m`. The
`docs/distributed.md` [The single-client multi-device
runtime](distributed.md#the-single-client-multi-device-runtime) discovery step
owns the probe list.

### The memory plan

Every number below is for depth 24, sequence 2048, batch 16 per GPU, and the
value embeddings on. The source is the model-fit engine, which mirrors
`BuildTrainWorkspace` in `src/model.cc` and `NanochatOptimizer::Build` in
`src/optim.cc`.

| Group | bf16 activations | fp8 activations |
|---|---:|---:|
| Parameters, gradients, and the fp32 master | 12.9 GiB | 11.6 GiB |
| The optimizer state | 7.8 GiB | 7.8 GiB |
| The training arena | 52.2 GiB | 26.1 GiB |
| The dense attention scratch | 4.5 GiB | 2.2 GiB |
| **Total** | **77.4 GiB** | **47.8 GiB** |

Two points are load bearing:

1. **The dense attention scratch is not in the arena.** The cuBLAS attention
   forward allocates a cached `[batch, heads, seq, kv_len]` buffer through
   `Alloc`. At this shape the request is three matrices, which is 4.5 GiB in
   bf16. The arena model does not count it. Size the GPU from the total row.
2. **The bf16 total leaves about 1 GiB of margin.** The GPU budget is 80 GiB
   minus a reserve of about 1.5 GiB for the CUDA context and the library
   workspaces. A bf16 run at batch 16 fits, and only just. Measure the free
   memory after the first step, before a long run.

The fp8 activation path removes the tight margin. It also allows batch 32, at
a total of 76.1 GiB. Prefer batch 32 with fp8 activations over batch 16 with
bf16 activations, if the step time allows it.

The Track 3 preset turns the value embeddings off. That drops the parameter
and optimizer rows to 7.3 GiB and 3.3 GiB. The arena is unchanged. Use the
preset only if the model change is acceptable, because the value embeddings
help the reference result.

### The batch and step plan

| Quantity | Value |
|---|---|
| Sequence length | 2048 |
| Device batch per GPU | 16 |
| GPUs | 8 |
| Tokens per forward | 262,144 |
| Total batch | 1,048,576 |
| Gradient accumulation | 4 |

The total batch follows the reference formula in
`python/nanochat_cpp/plan.py`: `B_REF * (D / D_REF) ** 0.383`, rounded to a
power of two. At depth 24 the result is 1,048,576 for both horizons below.

| Token-to-parameter ratio | Tokens | Optimizer steps | Total arithmetic |
|---|---:|---:|---:|
| 8:1 | 5.84 billion | 5,570 | 2.79 times 10^19 FLOPs |
| 12:1 | 8.76 billion | 8,356 | 4.18 times 10^19 FLOPs |

The arithmetic count comes from `EstimateFlopsPerToken` in
`src/performance_model.cc`, which returns 4.775 billion FLOPs per token for
this configuration.

Use the 8:1 ratio for the GPT-2 comparison. The reference uses ratio 8 for the
same target, and a 12:1 run needs about 50 percent more time.

### The data plan

The run needs 5.84 billion tokens at ratio 8. The reference uses NVIDIA
ClimbMix shards, and it downloads about 150 shards for a GPT-2 capability run.

1. Download the shards with the dataset helper.
2. Train the tokenizer on about 2 billion characters, and write one `NCTOKEN1`
   artifact. The vocabulary size is 32768.
3. Hold one validation shard for the bits-per-byte loop.
4. Measure the token count per shard, and record it. Do not assume the reference
   count.
5. Confirm the sustained input rate.

The input rate is the hard requirement. The reference trains at about 983
thousand tokens per second on the same node. The loader and the tokenizer must
sustain at least that rate across eight reading ranks, or the GPUs idle.

The native parquet reader matches `pyarrow` on real ClimbMix shards. See
[data.md](data.md). Measure the rate before the long run.

### The launch

One process per rank, one queue job for the group:

```bash
tools/nanochat dist --nproc-per-node 8 --profile train \
    --device 0,1,2,3,4,5,6,7 -- <nanochat_cli> train \
    --layers 24 --heads 12 --kv-heads 12 --hidden 1536 --seq 2048 \
    --vocab 32768 --window-pattern SSSL \
    --batch 16 --grad-accum 4 --num-iterations 5570 \
    --train-parquet 'data/*.parquet' --val-parquet 'data/val/*.parquet' \
    --tokenizer tokenizer.nctoken \
    --device 'NVIDIA H100 80GB HBM3' \
    --save-every 1000 --eval-every 500 --log-every 10
```

`tools/nanochat dist` starts one process per rank. It submits one queue job
for the group, applies the `train` sandbox profile, and sets the five rank
variables that `nanochat_cli train` reads:

| Variable | Meaning |
|---|---|
| `NANOCHAT_WORLD_SIZE` | The group size |
| `NANOCHAT_RANK` | The global rank |
| `NANOCHAT_LOCAL_RANK` | The rank on this node |
| `NANOCHAT_MASTER_ADDR` | The rank 0 host |
| `NANOCHAT_MASTER_PORT` | The rank 0 port |

overrides a variable.

Run one step first, then check the free memory, then start the full run.

### The broker and the sandbox on a native host

The sandbox profiles in `tools/sandbox/profiles.json` are host-local. They
were written for a 12 vCPU and 7.7 GiB WSL2 host. The H100 node has a
different CPU and memory budget.

Before the run:

1. Re-derive the `train` profile for the node. The profile bounds the CPU, the
   host memory, the process count, and the wall clock. It does not bound the
   device memory.
2. Confirm the aggregate ceiling in `tools/sandbox/nanochat.slice`.
3. Treat the eight GPUs as one resource. Submit one queue job for the whole
   group, as `tools/nanochat dist` does.
4. Confirm that `tools/nanochat doctor` reports the device, the sandbox, and the
   lock state.

Do not run the training outside the entry point. Every executable calls
`nanochat::RequireSandboxOrDie` at startup, and it exits with a corrective
command.

### The acceptance run

The acceptance run has four criteria. Agree them before the run.

| # | Criterion | Measure |
|---|---|---|
| 1 | The loss curve matches the reference shape | The bits-per-byte curve against the reference curve |
| 2 | The step time reaches the bound | The measured step against the bound in performance-model.md |
| 3 | The capability reaches the target | The CORE score against the GPT-2 threshold of 0.256525 |
| 4 | The run is reproducible | Two short runs at the same seed give the same loss |

Criteria 1 and 2 need no capability evaluation, so check them early. Stop the
run if criterion 2 is far above the bound, because a long run at the wrong
rate wastes the node.

Run the pipeline in this order:

1. One step, to check the memory and the launch.
2. Fifty steps, to check the loss trajectory and the step time.
3. The full run.
4. The evaluation in section 9.

### The evaluation

| Metric | Tool | Side |
|---|---|---|
| Bits per byte | The validation loop, on the validation shard | The C++ harness |
| CORE | `nanochat_cli score` plus the Python reduction | Split |
| Samples | The generate path | The C++ harness |

The C++ side computes the logits. The Python side owns the task data and the
reduction. See [eval.md](eval.md).

Compare against the reference:

| Metric | Reference value |
|---|---|
| CORE, GPT-2 threshold | 0.256525 |
| CORE, nanochat commit `a825e63` | 0.2626 |
| Validation bits per byte, commit `a825e63` | 0.71800 |

The bits-per-byte value is comparable only on the same dataset and the same
tokenizer. Record both.

### The run record

Record one row per run. The broker log and the sandbox log hold the rest.

| Field | Value |
|---|---|
| Date and revision | |
| Node and driver | |
| Toolkit version | |
| Build configuration | |
| Precision | |
| Token-to-parameter ratio | |
| Tokens and steps | |
| Wall-clock time and step time | |
| Peak device memory | |
| Validation bits per byte | |
| CORE score | |
| Prediction against measurement | |
| Deviations from this book | |

Store the record beside the checkpoint, or in this document. The record is the
only durable evidence of the run.
