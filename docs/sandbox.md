# Execution sandbox, session isolation, and resource governance

Every long-running or agent-launched process — build, test, training, eval,
GPU tests, dev-kernel tests, benchmarks — runs through
`python/nanochat_cpp/sandbox.py`, which applies a named resource **profile**
using cgroup v2. This is an execution concern, not a compute concern: it never
appears in `kernels.h`, `tensor.h`, `config.h`, or `model.h`, and nothing in
`src/` links against it.

The sandbox has two jobs. The first is resource governance: one process tree
cannot starve the host. The second is blast radius: one agent session cannot
reach another session's files, the network, or another session's build. The
first job is in the tree. The second is the session scope, and
[session-isolation.md](session-isolation.md) is its design record.

This document states the limits. It does not choose a device.
[gpu-scheduling.md](gpu-scheduling.md) states who runs a job on the GPU, in
what order, and how the result comes back.

The sandbox is optional. Set `NANOCHAT_SANDBOX_BACKEND=none` on a host without
cgroup v2, such as a Kaggle Notebook. The entry point then runs the command
directly and keeps the entry-point guard. See
[hosts.md](hosts.md).

## The backend selection

`NANOCHAT_SANDBOX_BACKEND` chooses the backend.

| Value | Behavior |
|---|---|
| `systemd` | `systemd-run --user --scope` and cgroup v2 |
| `none` | no sandbox; the command runs directly |
| `auto` | probe `systemd-run`, and use it when the probe succeeds |

The entry point chooses in this order: the variable when it is set; otherwise
`auto`; in `auto`, `systemd-run --user --scope true`, then `systemd` when the
probe succeeds and `none` when it fails.

The `none` backend sets `NANOCHAT_SANDBOX=off`, starts no scope, applies no
`taskset`, installs no aggregate slice, and logs one line to
`/tmp/nanochat-sandbox.log`. It keeps the entry-point guarantee: a binary that
runs outside `tools/nanochat` still fails, because the sentinel is absent. The
verifier skips its read-back, because a host without cgroups cannot verify
them, and the container is the boundary instead.

A test action needs the same selection as its caller, and Bazel gives one a
small environment. Three lines of `.bazelrc` forward it:

```
test --test_env=NANOCHAT_SANDBOX_BACKEND
test --test_env=NANOCHAT_GPU_DEVICES
test --test_env=LD_LIBRARY_PATH
```

The third forwards the driver mount, because Bazel vendors the toolkit's
libraries but not `libcuda.so.1`, and `cudaMalloc` fails without it.

## Mechanism (WSL2, unprivileged)

- **Primary:** `systemd-run --user --scope -p <props> --`.
  Gives `MemoryHigh`/`MemoryMax`/`MemorySwapMax`, `CPUQuota`, `TasksMax`, and
  `RuntimeMaxSec`, with correct exit-code and signal propagation. No root, no
  container runtime, no new dependency.
- **CPU pinning:** `taskset` (`sched_setaffinity`). The `cpuset` controller is
  **not** delegated to the user manager on this WSL image, so `AllowedCPUs=` is
  silently ignored and must not be relied on.
- **Hard backstops:** the verifier clears the core limit
  (`resource.RLIMIT_CORE`), and every launch sets `RuntimeMaxSec` from the
  profile wall clock.
  `RLIMIT_NPROC` is deliberately left alone — it is per-UID host-wide and would
  break unrelated agent processes; `TasksMax` is the per-cgroup fork-bomb
  guard instead.
- **Optional isolation:** `unshare --user --map-root-user --mount --pid --net
  --mount-proc` for untrusted runs. Verified working unprivileged. GPU profiles
  that use it must bind `/dev/nvidia*` into the mount namespace; GPUs need no
  network, so `--net` is safe there.

## Budget model

The host is 12 vCPU / 7.8 GiB under WSL2. The sandbox budget reserves headroom
for WSL itself, systemd, the Bazel server, and the agent shells: **≤ 8 CPUs
and ≤ 6 GiB for all nanochat work combined.**

Two tiers of limit:

1. **Per-job profile** — one cgroup per launch, from `tools/sandbox/profiles.json`.
2. **Aggregate slice** — `~/.config/systemd/user/nanochat.slice` with its own
   `MemoryMax`/`CPUQuota`, so several concurrent T0 jobs cannot add up past the
   host budget even if each is individually small.

`MemoryHigh` (reclaim) sits below `MemoryMax` (OOM), and `MemorySwapMax=0`
keeps OOM deterministic instead of a slow swap death.

## Install

```bash
mkdir -p ~/.config/systemd/user
cp tools/sandbox/nanochat.slice ~/.config/systemd/user/
systemctl --user daemon-reload
```

If the slice is not installed, launches still work but only get per-profile
limits, with no aggregate ceiling.

Install [Bazelisk](https://github.com/bazelbuild/bazelisk) so the Bazel
version pinned in the tree's `.bazelversion` is honored. `tools/nanochat`
prefers it and falls back to a system `bazel`.

## Profiles

The numbers come from `tools/sandbox/profiles.json`, which the launcher reads.
`docs/README.md` states why a table a machine reads is generated here and not
copied.

<!-- BEGIN GENERATED: sandbox-profiles -->
| Profile | CPUQuota | Mem high | Mem max | pids | affinity | wall clock |
|---|---|---|---|---|---|---|
| `t0-cpu` | 200% | 1536M | 2G | 512 | 0-1 | 3600 |
| `build` | 400% | 4G | 5G | 512 | 0-3 | — |
| `t1-gpu` | 200% | 2G | 3G | 512 | 0-1 | 900 |
| `t2-parity` | 800% | 5G | 6G | 256 | 0-7 | 7200 |
| `t3-bench` | 1000% | 5G | 6G | 256 | 0-11 | 1800 |
| `train` | 800% | 5G | 6G | 512 | 0-7 | 43200 |
| `eval` | 400% | 3G | 4G | 512 | 0-3 | 7200 |
| `kaggle-cpu` | 200% | 2G | 3G | 256 | 0-1 | 21600 |
| `kaggle-gpu` | 400% | 8G | 11G | 256 | 0-3 | 43200 |
<!-- END GENERATED: sandbox-profiles -->

What each profile is for, in one line:

- `t0-cpu` runs the default CPU tests and the oracle on CPU.
- `build` runs one build inside a session scope.
- `t1-gpu` runs a tiny kernel test, at `B=2`, `T=8`.
- `t2-parity` runs an exclusive GPU job that holds the queue.
- `t3-bench` runs an exclusive benchmark, on native Linux for Nsight.
- `train` runs a training job.
- `eval` runs a forward-only evaluation.
- `kaggle-cpu` and `kaggle-gpu` run a notebook on the Kaggle host.

`build` is the one profile with no wall clock. A Bazel server outlives the
client that started it, so the server would keep the scope alive past any
backstop, and the next build would die at that moment. Memory bounds that
scope instead. Use it through the session, not by hand; see [the session
scope](session-isolation.md#session-scope).

A profile that hosts a Bazel server needs a large `pids` value. On a cold
output base the Bazel server starts about one hundred `skyframe` threads
before it loads the first target. A `TasksMax` of 128 kills that start with
`pthread_create failed (EAGAIN)`, and Bazel reports it as an out-of-memory
crash. The `t0-cpu`, `t1-gpu`, `build`, and `eval` profiles therefore carry
512 tasks. The aggregate ceiling is the `nanochat.slice` value of 1024.

The profile also exports thread-count env (`OMP_NUM_THREADS`,
`NANOCHAT_NUM_THREADS`) matching `CPUQuota`, because cuBLAS and the OpenMP CPU
backend otherwise spawn 12 workers and thrash. The cgroup is the ceiling; the
env is the polite hint. The defaults assume the 12 vCPU / 7.8 GiB host; edit
`tools/sandbox/profiles.json` for other machines.

Every profile carries a wall clock. The launcher passes `RuntimeMaxSec` at the
profile value plus 60 seconds. `gpuq submit` uses the profile value as the
default job timeout, so one number bounds both layers. The worker kills a long
job at the profile runtime and writes a note. The scope stops only a job that
escaped the worker, so the record wins. `verify` cannot read the wall clock
back, because no cgroup file exposes it. Set the value as a backstop, not as a
policy: a cold tree build plus a suite must still fit inside it.

## Entry point

Use `tools/nanochat` for every run. It chooses the profile, applies the
sandbox, and wires the Bazel test wrapper.

```bash
tools/nanochat build                  # in a session: slice + no network
tools/nanochat build --net host ...   # one build that may fetch
tools/nanochat test                   # all non-GPU tests, each sandboxed
tools/nanochat check                  # build, then CPU tests
tools/nanochat run <profile> -- <cmd> # any profile
tools/nanochat session start          # one record and one slice per session
tools/nanochat session status         # slice, memory, scopes, build server
tools/nanochat session stop           # stop the slice and reap the record
```

`tools/nanochat help` lists every command. The GPU commands -- `test --gpu`,
`train`, `eval`, `bench`, `verify`, and `gpuq` -- submit a job instead of
running one, so gpu-scheduling.md states which one routes
where.

The entry point sits outside the model layers L0 to L6 in
[architecture.md](architecture.md#the-level-stack), and it changes neither the
kernel seam nor the public API. The emulation tier rides the same entry point:
`tools/nanochat test --profile` runs the CPU-only capability, API, collective,
and emulation checks with no GPU broker
([emulation-engine.md](emulation-engine.md)). The one layering exception that
the emulation tier needs is in [build.md](build.md#dependency-invariants) rule
2.

### Lower-level scripts

These are the pieces the entry point uses; call them directly only when you
need to. `python/nanochat_cpp/sandbox.py` applies the cgroup budget.

```bash
# A single binary under a profile.
python/nanochat_cpp/sandbox.py --profile=train -- \
    ./bazel-bin/src/nanochat_cli train --config d8

# Escape the aggregate slice (benchmarks that want the whole host).
python/nanochat_cpp/sandbox.py --no-slice --profile=t3-bench -- ./bench
```

## Runtime guard

`python/nanochat_cpp/sandbox.py` exports `NANOCHAT_SANDBOX=<profile>`, or
`NANOCHAT_SANDBOX=off` on the `none` backend. Executables call
`nanochat::RequireSandboxOrDie(<task>)` at startup; if the sentinel is absent
they print the corrective command and exit non-zero. This is the guarantee: a
binary launched outside the entry point fails instead of running unbounded.
The guard is declared in `include/nanochat/sandbox.h`.

## Verification

Before running the command, `python/nanochat_cpp/sandbox.py verify` reads
`memory.max`, `cpu.max`, `pids.max`, and the CPU affinity back from the
process cgroup and exits non-zero if they do not match the requested profile.
A budget that was silently not applied is treated as a failure, not as a
sandboxed run. Each launch is logged to `/tmp/nanochat-sandbox.log`.

A session launch checks two more claims, and both writes come from the
verifier because systemd cannot set them from outside:

- `memory.oom.group=1` in the scope, so one kill takes the whole compile tree.
- The session slice `memory.max`, so every command in one session shares one
  ceiling.

Both are written and then read back. The verifier also reads the slice
name back from the parent cgroup path, so a scope that landed outside its
slice is a failure.

## Bazel

Test processes are children of the long-lived Bazel server, so wrapping the
`bazel` client does not cap them. `tools/nanochat test` handles this by
passing `--run_under='python/nanochat_cpp/sandbox.py --profile=… --'`, which
sandboxes each test action, together with `--spawn_strategy=local`, which is
required so the wrapper can reach the systemd user manager and
`/sys/fs/cgroup`. A GPU test action uses `--run_under='tools/nanochat gpuq
submit --profile=t1-gpu --'` instead: the worker sandboxes the test and owns
the device.

```bash
tools/nanochat test                 # --test_tag_filters=-gpu, per-test sandbox
tools/nanochat test --gpu <target>  # one queue job per test action
```

Bazel's own filesystem sandbox is disabled for these runs, so the resource
sandbox and the test's own hermeticity are what bound a run.

### Builds

A build runs inside the session scope, and the build verifies where the Bazel
server landed. Both parts matter, because the recorded crash came from
the gap between them.

The Bazel client starts a long-lived server and then exits. The server keeps
compiling after the client returns, and no cgroup held that server. Its heap
and its four compile jobs were bounded by flags only, so two worktrees could
exceed the host together. The kernel then killed a process of its own
choosing. It often chose one outside the build.

Three rules close the gap:

- **The scope comes from the session.** A per-invocation scope cannot hold the
  server. Bazel reuses a running server for an output base, so every later
  build compiles inside the cgroup of the first invocation, under that
  invocation's limits and its wall clock.
- **The build verifies the server cgroup.** After a build, `tools/nanochat
  build` reads `/proc/<pid>/cgroup` for the process that `bazel info
  server_pid` names, and fails if the path is not the session slice. An
  unapplied budget is a failure, as for every other launch (`## Verification`).
- **The server is stopped, not left idle.** `systemctl --user stop` on the
  slice stops every command inside it, and `tools/nanochat session stop` runs
  that stop and then reaps the record.

The build command needs no new step. `tools/nanochat build` reads the session
record of its worktree and starts Bazel in the slice, so one `session start`
covers every later build in that worktree:

```bash
tools/nanochat session start           # record, slice, and no command
tools/nanochat build //src:nanochat_cli
```

The build prints where the server landed, and a build that runs anywhere else
fails:

```text
session: nanochat-cpp: bazel server in
  /user.slice/.../nanochat.slice/nanochat-agent-nanochat-cpp.slice/...scope
```

Inside the session the build gets five controls:

| Control | Setting | Effect |
|---|---|---|
| slice `memory.max` | session budget | two commands in one session share one ceiling |
| scope `MemoryMax` | `build` profile | a runaway compile kills this session only |
| `memory.oom.group` | `1` | one kill takes the compile tree, not one action |
| `CPUQuota` | `build` profile | `--jobs=4` gets the session share and no more |
| `TasksMax` | 512 | the server's thread start needs it ([the profiles](#profiles)) |

The verifier writes the slice ceiling and the OOM group, then reads both back,
because systemd cannot set a property on a transient slice. A write that does
not take is a failure, like every other unapplied budget.

`.bazelrc` keeps the limits from inside. It caps the server heap
(`--host_jvm_args=-Xmx1500m`), lets an idle server exit
(`--max_idle_secs=600`), lets the kernel stop it under memory pressure
(`--shutdown_on_low_sys_mem`), and bounds the action pool (`--jobs=4`,
`--local_resources=memory=3072`). Those flags are the polite hint. The cgroup
is the ceiling, and the OOM kill now has a small and correct victim.

The build phase of `tools/nanochat test` rides the same boundary, because a
test run compiles before it runs anything. Its test actions keep their own
profile scope through `--run_under`, so a run is bounded twice.

The build lock stays, and it stays outside the session. `tools/nanochat build`
and the build phase of `tools/nanochat test` take an exclusive lock, so
concurrent sessions queue instead of each running a full action pool. The lock
descriptor is closed on the Bazel client, so the detached server cannot
inherit it and hold the lock forever. The lock is the queue for the CPU. The
session slice is the RAM ceiling.

Two changes belong to the writable set, and [the session
enclave](session-isolation.md#the-session-enclave) gives them. The first is a
per-session `--output_user_root`, so the enclave mounts one directory and a
prune deletes one session. The second is a shared read-only
`--repository_cache`, so a build needs no network.

### Reaping Bazel output bases

Bazel names each output base `md5(workspace_path)` under
`~/.cache/bazel/_bazel_$USER`. Every worktree is a distinct workspace, so it
gets its own output base (roughly 150-310 MB), and that base survives the
worktree. One node accumulates dozens of dead trees and several GB. All of it
streams through the page cache and inflates the WSL2 `Vmmem` reading.
`tools/nanochat
shutdown` stops a server but does not delete its output base.

The coordinator reaps them with one command. It is a dry run by default and
only removes bases whose recorded workspace (`execroot/DO_NOT_BUILD_HERE`) no
longer exists; a base a live server holds is never removed.

```bash
# After a node is landed or closed and its worktree directory is removed:
tools/nanochat prune --worktree <removed-worktree-root> --apply

# After each wave, or whenever memory looks high:
tools/nanochat prune            # review
# tools/nanochat prune --apply  # reap
```

Steady state is an empty `tools/nanochat prune`: if it lists anything, a
worktree was removed without reaping its base. Use `--worktree DIR` to
restrict the reap to bases at or under a just-removed directory, `--sizes` to
report bytes, and `--json` for machine-readable output. The mechanism is
`python/nanochat_cpp/prune.py`; the command wraps it.

## WSL2 caveats

- `systemd-run` as **root** fails ("Interactive authentication required"); only
  `--user` works. Do not design for system-level cgroups here.
- **cpuset is not delegated** to the user manager in this WSL image, so
  `AllowedCPUs=` is silently ignored. Use `taskset`.
- `MemorySwapMax=0` matters: the 2 GiB swap otherwise turns an OOM into a long
  stall.
- `RLIMIT_NPROC` is intentionally not set: it is per-UID host-wide and would
  break unrelated agent processes. `TasksMax` is the per-cgroup guard.
- The outermost guard is `.wslconfig` (`[wsl2] memory=8GB`, `processors=10`),
  which caps the whole distro independent of any script.
- **Order matters:** start the cgroup first and the namespaces second.
  `systemd-run --user` reaches the user manager over the session bus, so a
  mount or network namespace hides the bus and the launch fails.
- A user namespace gives no `systemd-run --scope` of its own. Create the scope
  outside, then enter the namespaces inside the scope.
- GPU VRAM is not a cgroup resource. A CUDA OOM still takes the GPU; VRAM
  budgeting stays with the broker's single-job rule and tiny-shape convention.
- Profile on native Linux: CUPTI is unavailable under WSL2.

### The agent process and the crash dumps

The coding agent starts inside a session scope. Its node heap limit is 2 GiB,
and it reached 1.7 GiB resident. The session scope covers the
agent, its shell, and every command that the shell starts:

```bash
tools/nanochat session start --agent pi     # slice, then the agent
```

Without a session, start the agent in a hand scope, so the agent tree still
carries a budget:

```bash
systemd-run --user --scope --quiet --collect \
  -p MemoryHigh=3G -p MemoryMax=4G --description "pi agent" pi
```

A hand scope covers the agent and nothing else. A sandboxed job makes its own
scope under `nanochat.slice`, so the two budgets add. Keep the sum of the high
watermarks at the 8 GiB guest ceiling: 3 GiB for the agent and 5 GiB for
`nanochat.slice`.

The shell startup file defines this as a `pi` function, so a new terminal gets
the bound with no extra step.

WSL writes a crash dump to Windows when a guest process dies from a fatal
signal. The folder is `%LOCALAPPDATA%\Temp\wsl-crashes`. A recorded run of
`qmd embed` worker aborted eight times, and each abort wrote about 1.8 GB.
Eight dumps filled 14 GB of the host disk. A dump also holds process memory,
which can hold a credential token.

WSL has no switch that turns the capture off. Two settings control it.
`maxCrashDumpCount` sets how many dumps WSL keeps, and the default is 10.
`crashDumpFolder` sets the directory. The `.wslconfig` file therefore sets
`maxCrashDumpCount=1`.

An earlier version of this document used `crashDumpEnabled`. That key does not
exist. WSL 3.0.5 prints `Unknown key 'wsl2.crashDumpEnabled'` and ignores the
line, so the capture stayed at the default retention of 10 dumps.

Capture is on for one fault only, so the next fatal guest signal names the
driver behind the `0x3B` bugcheck. The change takes effect at the next guest
start, because `.wslconfig` is read when the virtual machine boots. Reprocess
one fault, then set `maxCrashDumpCount=0` and delete the folder, because WSL
never reaps it:

```bash
rm -f /mnt/c/Users/*/AppData/Local/Temp/wsl-crashes/*.dmp
```

## Deliberately not used, for the boundary

No Docker, Podman, bubblewrap, or firejail for the session boundary. The kernel
already provides cgroup v2 and user namespaces, and a container runtime would be
a new third-party dependency and an image to maintain for no isolation we need.

A container per session is also the wrong size for this host. One image plus
one Bazel server per session exceeds 7.8 GiB before a compile starts. The GPU
is below `sm_75`, so no session can own part of the device in any case.

The tree uses the kernel primitives directly: `systemd-run` for the cgroup,
`unshare` for the namespaces, and `taskset` for the affinity. The command
`unshare --user --map-root-user --mount --pid --net --mount-proc` is verified
working unprivileged on this host.

### The one image is a toolchain, not a boundary

A container answers a different question in one place. The device compile needs
`nvcc`, the CUDA headers, and the C library headers to be one build, and a host
whose userspace is newer than the pinned toolkit cannot produce that build at
all: Ubuntu 26.04's glibc 2.43 declares `sinpi`, `cospi`, and `rsqrt` with
`noexcept` where CUDA 12.9 declares them without. `tools/image/` builds that
toolchain as an image, and `tools/nanochat image` runs one command in it.

That image supplies a `PATH` entry and a `CUDA_PATH` and nothing else. It
mounts the checkout, the Bazel home, and the build lock, runs as the caller's
uid, and carries a sandbox profile's memory, CPU, and pid limits on the
container — but its processes belong to the daemon, so they are bounded by the
runtime and not by `nanochat.slice`. One containerized compile at a time: it is
a step on the device path, not a way to run the loop. The queue, the session,
and the fixtures are unchanged, and a host whose userspace matches the pin
needs no runtime at all.

## Logs

A dated record of a real failure or measurement, newest first.

### 2026-10-01 — host memory exhausted

Bazel servers outside every cgroup took the host. The build now fails when the
server is not in the session slice, which is the failure this entry records.
