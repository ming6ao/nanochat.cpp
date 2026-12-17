# Hosts: the toolchain, the resources, and the notebooks

This tree runs on a workstation, a notebook, and an H100 node. This document
states the toolchain each one needs and the resources each one gives, the run
book for a Kaggle session, and the procedure the notebooks run.

The limits a process runs under are [sandbox.md](sandbox.md)'s subject. The
device a job runs on is [gpu-scheduling.md](gpu-scheduling.md)'s. The one
planned run on the H100 node is [h100-run-book.md](h100-run-book.md)'s subject.

## Goals

- Keep one source tree for every host.
- Keep the compute code free of host concerns.
- Let each host choose its compiler, its sandbox, and its devices.
- Fail loudly when a binary runs outside the entry point.

## Host differences

| Concern | Workstation | Free Notebook | Mechanism |
|---|---|---|---|
| Host compiler | gcc-12 | image gcc | `.nanochat/bazelrc` |
| Backend | `cpu`, or `cuda` on a Hopper host | `cpu` | `NANOCHAT_CPP_BACKEND` |
| Device answer | `NANOCHAT_PROFILE`, or the card | the `h100` row | `NANOCHAT_PROFILE` |
| Sandbox | systemd cgroups | none | `NANOCHAT_SANDBOX_BACKEND` |
| Build jobs | four | two | `.nanochat/bazelrc` |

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

The two files the session reads come from that one script. `.nanochat/bazelrc`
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
- The defect is the hard-coded path, not the compiler.

A clang migration is later work. It pays off for compile speed and for
`clangd`. It does not change device code correctness. Do it only when a
measurement shows a clear benefit.

Clang can compile CUDA source directly, without `nvcc`. That path needs a
different `rules_cuda` toolchain. It is a separate project with its own risk.

### Fix

- Remove `CC` and `CXX` from the tracked `.bazelrc`.
- Add `try-import %workspace%/.nanochat/bazelrc` at the end of `.bazelrc`.
- Keep the gcc-12 pins in a host file. `tools/bootstrap/hosts/wsl2.bazelrc`
  is the tracked example.
- Let each host write its own `.nanochat/bazelrc`.
- Set `CUDA_HOME` in the host file when autodetection fails.

### The compiler the entry point resolves

The tracked file selects no compiler, so a host with `gcc-12` alone failed every
command inside a repository fetch. `tools/nanochat` now resolves one compiler
and passes it as `--repo_env=CC`, which keeps the value in the repository cache
key. This section prints the rule once, because a reviewer reads it here and
not in the source.

A caller's own statement wins, in this order: `--repo_env=CC` on the command
line, `CC` in the environment, a `--repo_env=CC` line in `.bazelrc`,
`~/.bazelrc` or the host file, then the probe. The probe takes `gcc-12` when
`nvcc` is present, then plain `gcc`, then the newest `gcc-NN` on `PATH`.

A command-line flag beats an rc-file line. So the entry point probes only when
nothing else stated a compiler, and a host pin is never overruled. A run that
names its own rc file with `--bazelrc` or `BAZELRC` keeps it, and the probe
states nothing.

`tools/nanochat doctor` prints the answer on its `compiler` line, with the place
that named it. `tools/bootstrap/bootstrap.py install --write-bazelrc` writes the
same two lines into the host file, and it no longer needs the toolkit to do so.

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

Put the host values in `.nanochat/bazelrc`.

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
| No CUDA toolkit | The device compile and `//tests:sim_api` need the vendor headers | Nothing on a profiled run: it skips the compile and states `//tests:sim_host`. `tools/nanochat image run` builds the device leg |

### Definition of done

1. `python3 tools/kaggle/bootstrap.py setup` prepares a fresh session.
2. `tools/nanochat build` succeeds with the `none` sandbox.
3. `tools/nanochat test` passes.
4. The T1 GPU tests pass in fp32.
5. The T2 oracle and train-parity gates pass on sm_75.
6. `pi --print` runs a `tools/nanochat` command.
7. `gh pr create` opens a pull request from the session.
8. `gh pr merge` merges the pull request on the origin.

## The notebooks

`notebooks/` holds the notebooks, the modules they import, and the committed
example job. The Kaggle set is `setup.ipynb`, `pretrain.ipynb`, `eval.ipynb`,
and `posttrain.ipynb`, and no notebook carries a `nanochat-cpp-` prefix.
`modal_pretrain.ipynb` replaces the first step on Modal, and
`colab_pipeline.ipynb` runs the whole chain on a Colab T4. The shared code is
`session.py` and `hub_checkpoint.py`, and
[notebooks/README.md](../notebooks/README.md) owns every notebook and every
module.

The order a reader runs them:

| Step | Notebook | What it does |
|---|---|---|
| 1 | `pretrain.ipynb` | Downloads the data and the tokenizer, pretrains the base model, and publishes the `base` stage. |
| 2 | `eval.ipynb` | Downloads a published stage and measures it. It writes no checkpoint. |
| 3 | `posttrain.ipynb` | Downloads the `base` stage, fine-tunes it in a one-device `MeshRuntime` loop, and publishes the `sft` stage. |

`setup.ipynb` is a manual session check and the `pi` agent. It is optional,
because every pipeline notebook runs its own setup.

`modal_pretrain.ipynb` replaces the first step when the training runs on Modal.
The notebook stays on Kaggle and the C++ driver runs in a Modal container: set
`NANOCHAT_TARGET=modal`, add the `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`
secrets, and deploy `tools/modal/app.py` first. It publishes the same `base`
stage, so the two steps after it are unchanged. `colab_pipeline.ipynb` replaces
all three steps on a free Colab T4: one job file, `pipeline_job.json`, runs
base training, then SFT, then RL.

One repository holds the model set, `<namespace>/nanochat-<run_name>`, with
one folder per stage and a `reports/` folder for the review artifacts. The
tokenizer lives in `<namespace>/nanochat-tokenizer`, one root file per
vocabulary size. The namespace is derived from `HfApi.whoami()`, and
`HF_USERNAME` overrides it. A published checkpoint is public by default.

### Reinforcement learning in a notebook

The hand-rolled loop, the one-call facade, the persistent worker, the
streaming calculator tool forcing, and the three-stage chain of [the chain:
one job file, three
stages](post-training.md#the-chain-one-job-file-three-stages) exist. The
multi-prompt C ABI binding remains separate from the Python worker protocol.

This section shows how to run reinforcement learning (RL) in a notebook.
[Implementations](distributed.md#implementations) of this page and `docs/distributed.md` [The training seam between
Python and C++](distributed.md#the-training-seam-between-python-and-c),
[Training loop integration](distributed.md#training-loop-integration) hold the
same design from the other side. [the chain: one job file, three
stages](post-training.md#the-chain-one-job-file-three-stages) gives the
one-job chain that runs this call last, after base training and SFT.

#### Purpose

A notebook user must write the data policy and the reward policy. The user
must not write the training mechanism. One call must start an RL run. The C++
driver must hold the model and the optimizer.

#### Today: compose it by hand

A user can write an RL loop today with the public API. The loop is long.

```python
import nanochat_cpp as nc
from nanochat_cpp import chat

model = nc.Model(nc.Config(...))
opt = nc.Optimizer(model, num_iterations=steps)
task = chat.build_task("gsm8k")
stop = tokenizer.encode_special("<|assistant_end|>")

for step in range(1, steps + 1):
    ids, targets, weights = [], [], []
    for conv in prompts:
        prompt = render_for_completion(conv)
        rows = model.generate(prompt, num_samples=4, temperature=1.0,
                              stop_ids=[stop])
        rew = [task.reward(conv, tokenizer.decode(r.tokens)) for r in rows]
        mean = sum(rew) / len(rew)
        for row, r in zip(rows, rew):
            # Build tokens = prompt + row tokens. Pad to seq_len.
            # Set targets = -1 on the prompt. Set weight = r - mean.
            ...
    model.forward_loss(ids, targets)
    model.zero_grad()
    model.backward_weighted(weights, scale=1.0 / valid_tokens)
    opt.step(step)
```

The loop has six problems.

1. The user writes the mechanism and duplicates `TrainLoop`.
2. `render_for_completion` is private (`python/nanochat_cpp/chat.py`).
3. Only GSM8K has a `reward` method (`python/nanochat_cpp/tasks.py`).
4. `generate` takes one prompt and many samples. It does not do multi-prompt
   rollout.
5. The loop crosses the application binary interface (ABI) every step.
6. The divisor lives in Python, not C++. This breaks the single-source rule.

#### The worker

A long-lived process holds the model and the optimizer. It speaks a pipe
protocol with the Python bridge. One step has seven parts.

1. Python renders a batch of prompts.
2. Python sends `stream_begin`, then one `stream_step` per column. The bridge
   decodes python blocks, evaluates the calculator, and sends forced ids back.
3. The worker advances one token column and returns it, or the batched
   `rollout` message returns whole rows when tool forcing is off.
4. Python scores the rows and computes the advantage.
5. Python sends an `advantage` message with weights.
6. The worker runs one RL step. The step is `ForwardLoss`, then
   `BackwardWeighted`, then `Optimizer::Step`.
7. The worker returns the loss and the gradient norm.

The `rl_step` subcommand shares the step logic. It reads a fixture. It is the
correctness gate. The project trusts the worker only after
`//tests:rl_parity_test` passes at tier T2.

#### Notebook concerns

- **Kaggle.** The notebook sets `NANOCHAT_SANDBOX_BACKEND=none`
  (`docs/python.md` [sandbox rule](python.md#sandbox-rule)). In this mode the facade must start the worker
  directly. It must not call `tools/nanochat`, because Kaggle has no systemd
  user manager.
- **Workstation.** The facade calls `tools/nanochat` with a new profile and
  command, for example `tools/nanochat train -- rl_worker ...`. The GPU queue
  and the sandbox apply.
- **Checkpoints.** The `rl` path already resolves to `chatrl_checkpoints`
  (`python/nanochat_cpp/checkpoint.py`). A warm start and the optimizer state
  use the checkpoint container.
- **Sizes.** A notebook GPU is small. Keep the rollout batch and `num_samples`
  small.
