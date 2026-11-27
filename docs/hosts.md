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

| Concern | Workstation | Free Notebook | Mechanism |
|---|---|---|---|
| Host compiler | gcc-12 | image gcc | `.bazelrc.local` |
| Backend | `cpu`, or `cuda` on a Hopper host | `cpu` | `NANOCHAT_CPP_BACKEND` |
| Device answer | `NANOCHAT_PROFILE`, or the card | the `h100` row | `NANOCHAT_PROFILE` |
| Sandbox | systemd cgroups | none | `NANOCHAT_SANDBOX_BACKEND` |
| Build jobs | four | two | `.bazelrc.local` |

### A free host runs the emulation tier

A Kaggle or Colab container has no Hopper GPU, so it runs no device code. It
does not need one. The emulation tier builds the device sources with the host
compiler and answers as the row that `NANOCHAT_PROFILE` names, so a free
session keeps every correctness gate the tree has.

```
python3 tools/kaggle/bootstrap.py setup
tools/nanochat test --profile h100 --suite correctness --no-compile
```

`--no-compile` skips the device build, which a free container cannot afford and
does not need: the suite compares values, and the values come from the CPU.

A free host proves the arithmetic, the addressing, the staging, and the call
shape. It proves no rate and no ordering, because it runs no device. The
`--suite kernel` and `--suite gemm` commands work there for the same reason, and
so does the chain at the `demo` profile.

The two files the session reads come from that one script. `.bazelrc.local`
selects no architecture, and `~/.nanochat.env` selects the CPU backend and the
`h100` row.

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

The named configurations and the values each one sets are the table of
[build.md](build.md#build-configurations). This host adds no configuration of
its own.

The `hopper` config is the hand-run form of the same build the chain's H100 leg
runs. A simulated build adds the engine: `--config=hopper --config=sim`
answers from the device profile table instead of the GPU
([build.md](build.md#backends-precision-and-devices)). It is a hand-run
shorthand only: `_build._build_command` still emits its explicit flag triple,
`--config=cuda --define=precision=<p> --@rules_cuda//cuda:archs=<a>`, and
never a named config, so the H100 leg and a hand run are the same build.

The Kaggle host file sets the job and memory budget of the Bazel server: two
jobs, 2048 MB of local memory, and a 1024 MB heap. It states no CUDA
architecture, because the session compiles no device code. It does not set the
backend either: the environment file selects the CPU backend, so the CPU test
loop keeps the CPU backend and fp32.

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

### The Kaggle notebook run book

```bash
#!/usr/bin/env bash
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
git switch -c agent/kaggle
git add -A
git commit -m "feat: add the Kaggle build config"
git push -u origin agent/kaggle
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

1. `python3 tools/kaggle/bootstrap.py setup` prepares a fresh session.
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
rollouts](post-training.md#generation-for-rollouts). The H100 node is [the H100
node run book](#the-h100-node-run-book).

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

1. The native ring selects a transport per peer, and this node's ring has its
   NVLink transport.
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
4. The evaluation.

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
