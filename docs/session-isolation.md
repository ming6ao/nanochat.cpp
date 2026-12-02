# The session: one boundary per agent session

A session is one isolation unit — one record, one slice, one supervisor,
one network namespace — and the profile budgets and the entry point it runs
under are [sandbox.md](sandbox.md)'s subject. The supervisor holds that
namespace for the life of the session, so the Bazel server stays reachable
between commands, while the slice carries the memory ceiling and the orphan
teardown that the namespaces cannot. The writable set is the worktree: the
frozen headers, the sibling worktrees, and the credential directories are
closed to it.

## Session scope

One **session scope** per agent session is the isolation unit. The record is a
file under `~/.local/state/nanochat/sessions/`, and its slice is a systemd
user slice named `nanochat-agent-<id>.slice`. The slice sits under
`nanochat.slice` by the systemd name hierarchy, so the aggregate ceiling stays
in force.

Every command the session starts goes into that slice: the build, the tests,
the GPU job, and the shell. The build goes in because the Bazel server leaves
the client behind and keeps the cgroup of its parent; see [the
builds](sandbox.md#builds). A session that exhausts memory then loses its own
work, and not the host.

A session also owns the network, and one long-lived **supervisor** holds those
namespaces. The supervisor is a child process of nothing and the parent of
everything the session runs, so every command inherits one network namespace.
That namespace is why a denied build is cheap: the Bazel server stays
reachable between commands, and a repeat build costs 0.5 s instead of a server
start.

Two limits hold one session. The slice carries the session memory ceiling, so
several commands in one session share it. Each scope inside the slice carries
one profile budget. The verifier writes both and reads both back.

The slice has no wall clock. A Bazel server outlives the client that started
it, so a wall clock would stop the server in the middle of a later build.

Stages, in order. Each stage is useful alone, and each one is a separate
change to `sandbox.py`.

| Stage | Adds | Risk | State |
|---|---|---|---|
| S1 | per-session slice, build read-back | low | in the tree |
| S2 | private network namespace, deny by default | low | in the tree |
| S3 | session supervisor, one namespace, orphan teardown | medium | in the tree |
| S4 | minimal writable set, read-only frozen headers | high | in the tree |

The interface is `tools/nanochat session start|status|stop`. The record, the
slice, the placement check, and the supervisor control live in
`python/nanochat_cpp/session.py`. The supervisor is
`python/nanochat_cpp/supervisor.py`. The session enclave below gives the
design, the filesystem contract, and the limits.

## The session enclave

_A design record. All four stages are in the tree: the record, the slice, the
build routing, the private network namespace, the supervisor's namespace, and
the writable set, each with its read-back. The GPU queue is another subject:
[gpu-scheduling.md](gpu-scheduling.md) states it, and it moves nothing into a
session._

### The problem

An agent session runs as the same user as every other session. It can read,
write, and delete any file that the user owns. It can write to `main`, to
another session's worktree, and to a frozen header. It has the whole network.
Its children live on after the step that started them, in no cgroup at all.

That shape caused three incidents, and they are recorded in the log at the end
of this document.

The ownership map in `AGENTS.md` is a rule about files. Nothing
enforces it. A session scope turns three of those rules into enforced rules:
the worktree, the network, and the process lifetime.

### The boundary

The supervisor is the **parent** of everything the session runs. Containment
comes from process inheritance, so no command creates a namespace and no
command is wrapped. "Every command is sandboxed" is a fact of process
parentage.

This is the difference from Claude Code and from Codex. Both start one sandbox
per command, under a policy. That shape needs a human approval step, because a
command that finds a path around the wrapper is unconstrained. A session with
no human in the loop needs the enclosing shape.

The nesting order is fixed, and it is what the supervisor itself starts in:

1. `systemd-run --user --unit=nanochat-supervisor-<id> --slice=<session slice>`
   with the profile budget.
2. `unshare --user --map-root-user --mount --net`.
3. The supervisor process, then its commands as children.

The cgroup is outermost because `systemd-run --user` needs the session bus,
and a network or mount namespace hides it. A user namespace gives no scope of
its own, so the scope cannot come from inside.

**There is no process namespace.** That was the plan and the measurement
rejected it. A process namespace makes `systemd-run --user --scope` fail with
`Failed to connect to bus`, and every test action needs that scope for its own
cgroup. Measured: a user and mount namespace keeps the bus
working, and adding a process namespace breaks it.

| Namespaces | `systemd-run --user --scope` |
|---|---|
| user + mount | works |
| user + net | works |
| user + mount + net | works |
| user + pid | **fails** |

Orphan teardown comes from the slice instead, and it already did the job. A
process cannot leave a cgroup without privilege, so a `setsid` child is still
in the slice, and `systemctl --user stop <slice>` ends it. That was measured:
a detached child survived a command, then died with the slice.

### Why the supervisor holds one namespace

A network namespace created inside a user namespace cannot be joined from
outside: `nsenter --net` answers `Operation not permitted`, because the caller
is not root in the namespace that owns it. So a namespace per command cannot
share its loopback, and Bazel's client and server need one loopback.

The supervisor therefore holds the namespace for the life of the session and
runs each command as a child. The Bazel server started by the first build
stays reachable by the second, which is what makes a denied build cheap.
Measured:

| Run | Wall clock |
|---|---|
| deny, namespace per command (S2) | 21 s, server restart every time |
| deny, supervisor namespace (S3) | **0.5 s** for a repeat build |

### The writable set (S4)

The supervisor gets a mount namespace, so it decides what the session can
change. One fact decides the plan: **the user namespace already protects the
system.** Root inside it is the host user, and the host user does not own
`/usr` or `/etc`, so a session cannot write there with or without a mount. A
probe agreed: `touch /usr/local/x` inside the namespace fails with
`Permission denied`. Remounting `/usr` read-only would add a claim and no
protection, and on this host the kernel refuses that bind anyway.

What the session can reach is the home directory. The plan protects that:

| Path | Mode | Why |
|---|---|---|
| the worktree's parent | `ro` | a sibling worktree is one accidental `rm` away |
| the worktree | `rw` | the one place a session may change |
| `include/nanochat` | `ro` | the frozen headers, unless `--architect` |
| `~/.ssh`, `~/.aws`, `~/.config/gh`, `~/.netrc` | hidden | a build never needs a credential |

A bind mount inherits the read-only flag of its source mount, so the worktree
needs `mount --bind` and then `-o remount,bind,rw`. Without the second step
the worktree stays read-only and every build fails.

Every claim is read back before the supervisor serves its first command. The
test tries the operation itself. It creates a file in each read-only path and
expects `EROFS`, lists each hidden directory and expects nothing, and writes a
probe into the worktree and expects success. A claim that does not hold stops
`session start` and names the path. The ready file carries the claims, so
`session status` prints them.

`--architect` keeps `include/nanochat` writable, because that workstream owns
those files. The reachable set is the same otherwise.

### The network (S2)

Deny by default. A build in a session runs in a private network namespace with
one interface, `lo`, and no route. A fetch at build time is a hidden input,
and the oracle fixtures are committed data.

The mechanism is three facts, and each one was measured on this host:

| Fact | Consequence |
|---|---|
| `unshare --user --map-root-user --net` needs no privilege | the namespace is available on this host |
| a new namespace has `lo` **down**, so loopback fails | `netprep` runs `ip link set lo up` first |
| the client and server talk over loopback TCP | they must share one namespace |

The third fact set the shape. Bazel needs loopback, so the user namespace
stays and `lo` comes up. A `unshare --user --map-user=<uid>` form keeps the
user identifier but loses `CAP_NET_ADMIN`, so `ip link` fails;
`--map-root-user` is the form that works. Bazel then runs as root inside its
own user namespace. That is invisible to Bazel, and file ownership still maps
to the same host user.

`netprep` refuses to continue when any interface besides `lo` exists. That is
the read-back: a namespace with a route must not run a build that claims to be
hermetic. `session status` reads the same fact from the server's
`/proc/<pid>/ns/net`, so a server that kept the host network fails the check.

A denied build runs with no network and still succeeds in about 4.5 seconds on
a warm output base, because every external repository is already in it. The
cost is one Bazel server start per denied run: the next launch enters a
different namespace, so the previous server is unreachable and Bazel replaces
it. `tools/nanochat build` stops it first, so the replacement is not a race.

That cost was measured on the full CPU suite. The suite is 121
targets.

| Run | Wall clock | Server |
|---|---|---|
| no session, server alive | 0.6 s to 2.4 s | reused |
| no session, server restarted | 40 s to 48 s | cold |
| `test` in a session, deny | 21 s to 22 s | restarted every run |
| `test` in a session, host network | 2.8 s | reused |

So a namespace per command costs about 20 s per invocation, and the reason is
the server start, not the namespace. That measurement is why S3 exists. With a
supervisor the namespace outlives the command, and the same denied run costs
what a normal run costs:

| Run | Wall clock |
|---|---|
| `test`, no session | 0.6 s to 2.4 s |
| `test`, session, supervisor, deny | **2.8 s** |
| `test`, session, no supervisor, deny | 21 s |

Both `build` and `test` deny by default in a session, and the deny costs
nothing. A denied run that finds no supervisor starts one, so the session's
network mode always holds: the run takes the supervisor's namespace and the
server is reused afterwards. The start is idempotent, it clears a stale
socket, and it keeps the mount role of the record. This replaced a fallback to
the host network, which announced a policy the run did not keep.

Deny has exactly one meaning: the supervisor's namespace. A denied command
that reaches the host-network path is a logic error and not a fallback, so
that path refuses it by name. `--net host` means "run this command outside the
supervisor, on the host network", and it costs one server start, because the
server is then in the wrong namespace.

The measured peak of the whole CPU suite is 3.22 GiB against the 4 GiB `build`
profile, so the ceiling holds for the suite and not for a CUDA suite. A build
with `--config=cuda` needs a session with a larger profile,
or a hand scope.

Two things need the network, and each has one explicit path:

- **The first fetch on a fresh tree.** `tools/nanochat build --net host ...`,
  or `session start --net host` for a session that always fetches. A build that
  fails without the network prints that line.
- **The Python surface and Hugging Face.** The same one flag, and the sandbox
  log records the mode of every launch.

The GPU queue needs no network. It needs the device.

A proxy with an allowlist is the step after S2. The namespace is what makes it
an enforcement boundary instead of advice.

### The build goes first

[The builds](sandbox.md#builds) give the mechanism. This section gives the
reason the build is stage S1.

The build is the only step that can take the whole host down. It is the
largest memory consumer, it runs for minutes, and it leaves a detached process
behind. The GPU job is the second largest, and the queue serializes it
already. So the build is the first thing to put in a boundary.

Three rules hold:

- The build lock stays outside the session, because the CPU is shared.
- The session slice caps one session, and `nanochat.slice` caps all sessions.
- `--jobs=4` stays the per-server hint. Do not raise it for a session.

The read-back is the gate. `tools/nanochat build` fails when the server is not
in the session slice, because a build that ran somewhere else is the exact
recorded failure. That failure is now a stopped build with a message
instead of a stopped host.

The measured cost of S1 is one cold rebuild per worktree, because the server
starts in a new cgroup. After that the tree is warm and nothing changes.

### The GPU stays brokered

The session must not hold `/dev/nvidia*`, and it must not own the device. It
submits a job to `gpuq`. The worker runs outside every session, and it runs
the job in a profile scope.

This is the one place where a session stays less privileged than the host, and
it is the main design error to avoid. Two namespaces cannot share one device
safely here, and the GPU is below `sm_75` in any case. One device, one owner,
one record in `/tmp/nanochat-gpu.log`.

### Lifecycle and observability

`tools/nanochat session` is the whole interface:

```bash
tools/nanochat session start --agent pi     # record, slice, supervisor
tools/nanochat session start --net host     # record only, no namespace
tools/nanochat session start --architect    # keep the frozen headers writable
tools/nanochat session status [--json]      # slice, supervisor, claims, server
tools/nanochat session stop                 # supervisor, slice, record
```

Each of those fields is part of the record: the identity, the network mode,
the mount role, and the worktree. A supervisor that a command starts on demand
reads the record, so it keeps the role and the network of the `session start`
that wrote it.

- The record is the session. `--id NAME` names it, and the default is the
  worktree directory name, so `nanochat.cpp` becomes `nanochat-cpp`.
- `session start` with `net=deny` starts the supervisor as a transient service
  in the session slice, then waits for its ready file. The ready file holds the
  process identifier and the user, mount, and network namespace identifiers.
  `status` reads them back, so "the supervisor is up" is a fact and not an
  assumption.
- `status` reports `state=idle` when no command runs in the slice. It fails only
  when no record exists, and then it names the command that creates one.
- `status` prints the slice ceiling, one line per command scope, the supervisor
  and its network namespace, one line per writable-set claim, and the build
  server with the namespace it is in.
- `stop` stops the supervisor unit first, then the slice, then reaps the record
  and the socket and ready files. The slice stop is the teardown: a process in
  it dies even when it called `setsid`.
- `/tmp/nanochat-sandbox.log` gains one line per session launch:
  `sandbox: session=<id> slice=<slice> cgroup=<path>`, and one line per denied
  namespace: `sandbox: net=deny netns=<inode> interfaces=lo`.

The supervisor speaks newline-delimited JSON over a Unix socket in the session
state directory. A request names `argv`, `cwd`, and `env`. A reply is a
sequence of `{"stream": "out"|"err", "data": ...}` frames and one
`{"exit": N}` frame. Output streams while the command runs, so a long build
shows progress. One command at a time, because the build lock already
serializes Bazel.

### Migration

1. Done: `tools/nanochat shutdown`, then `tools/nanochat session start`. The
   first build after that reports the server inside the slice.
2. Done: S1, the record, the slice, and the placement read-back.
3. Done: S2, the private network namespace, with `netprep` as its read-back.
4. Done: S3, the supervisor that holds one namespace and runs commands as
   children, with orphan teardown by the slice.
5. Done: S4, the writable set, the hidden credentials, and the read-only
   frozen headers, with every claim read back before the first command.
6. Add `session stop` beside `shutdown` and `prune` in the worktree retirement
   step.

A host without cgroup v2 keeps `NANOCHAT_SANDBOX_BACKEND=none`, and the
session is then off: `session start` refuses, and a command skips the routing.
A test that checks the routing must set `NANOCHAT_SESSION_DIR` to a temporary
directory, so a real session in the worktree cannot reach it.

A tree whose output base holds no external repository needs one run with
`--net host` first. After that the deny rule costs nothing.

### Decisions

1. The session is the isolation unit: one session, one record, one slice, one
   supervisor, one log line.
2. The record is the session, not the slice. A transient slice disappears when
   it is empty, so the record on disk is what a later command reads.
3. The supervisor is the parent of every command. Do not wrap single commands.
4. The cgroup is outermost, and the namespaces are inside it.
5. **No process namespace.** It breaks the systemd bus, and the test tier needs
   that bus for its per-action scope. Orphan teardown comes from the slice.
6. One namespace per session, not one per command, because a namespace created
   inside a user namespace cannot be joined from outside.
7. The supervisor is a transient service in the session slice, so its memory is
   inside the session ceiling and the slice stop kills it.
8. The supervisor's ready file carries the namespace identifiers, and `status`
   reads them back. "The supervisor is up" is a measurement.
9. The build is the first step in the boundary, because it is the largest
   consumer and it detaches.
10. The build verifies the server cgroup and the server namespace. An unapplied
    budget is a failure.
11. The verifier writes the slice ceiling and the OOM group, because systemd
    cannot set a property on a transient slice. It reads each one back.
12. The `build` profile has no wall clock, because the server outlives the
    client. Memory bounds that scope instead.
13. The GPU is brokered, and it stays outside every session.
14. The network is denied by default, and `--net host` is one visible opt-in.
15. The server identifier comes from `<output_base>/server/server.pid.txt`. A
    `bazel info` call from the host would start a host server, which is the
    state the read-back must detect.
16. A server that cannot serve this command is stopped before the command, so
    the read-back confirms a placement instead of rescuing one.
17. The user namespace is the system protection. `/usr` and `/etc` need no
    mount claim, because root inside the namespace is the host user.
18. The writable set is relative to the worktree, so a missing worktree is an
    error and not an empty plan.
19. A credential directory is hidden, because a build never needs one.
20. `--architect` is the only way to keep the frozen headers writable.
21. Kernel primitives for the session boundary. No container runtime and no
    bubblewrap. The one image the tree builds is the device compile's
    toolchain (`tools/image/`), which supplies a compiler and nothing about the
    boundary: it runs one command, as the caller, with the caller's mounts.
22. `unshare`, `systemd-run`, and the supervisor stay wrapped by
    `python/nanochat_cpp/`. `tools/nanochat` gains subcommands, not scripts.

### Non-goals

- A change to the GPU queue, the existing profile budgets, or the fixture
  format. S1 adds one profile and changes no other.
- A change to a frozen header, to the C++ guard, or to `kernels.h`.
- A container image or an environment per session. The device-build image is
  a toolchain for one command, not a session environment: it grants no
  workspace, no network policy, and no lifecycle.
- A proxy with a domain allowlist. That comes after S2 has run for a while.
- A virtual machine per session. The host cannot hold them.
- A process namespace. The measurement in [the boundary](#the-boundary) rejects it.
- A new third-party dependency.

### Limits

- The kernel is shared. A namespace is not a defence against a kernel defect.
- A bind mount shares storage. A write inside the worktree is a write on the
  host disk.
- A user namespace limits no CPU time. Only the cgroup does, so keep both.
- The private network namespace has loopback up, by design, because Bazel needs
  it. A denied build can reach a service that listens on the host's loopback
  only through a shared namespace, and it does not share one.
- The deny rule costs one server start per run when the server is in another
  network namespace. The supervisor keeps one namespace, so a repeat run reuses
  the server. A session that runs many small builds is still faster with
  `session start --net host`, which is what that mode is for.
- The whole CPU suite peaks at 3.22 GiB. The `build` profile carries 4 GiB high
  and 5 GiB max, which holds one device compile beside the Bazel server and
  stays under the 6 GiB aggregate. Two such compiles do not fit at once, so a
  `--config=cuda` build states `--jobs=2`.
- The read-back proves placement, not enforcement. `verify` still reads the
  limits back from the cgroup.
- The writable set does not stop a session from reading a file that stays
  readable. It protects writes, and it hides the credential paths it names; a
  token in another file is still readable.
- The set covers the home directory. The rest of the system is protected by
  ownership, not by a mount, so a future writable system path needs a new
  claim.

## Logs

A dated record of a real failure or measurement, newest first.

### 2026-11-11 — the namespace, measured

One run of the full CPU suite, 121 tests, under a user and mount namespace. The
namespace held the bus and the cost the paragraph above states.

### 2026-11-11 — eight crash dumps, 14 GB

A fatal signal in an unsupervised child wrote eight dumps, 14 GB in total, to
`%LOCALAPPDATA%\Temp\wsl-crashes`.

### 2026-11-10 — the agent tree at 1.7 GiB

The agent process reached 1.7 GiB resident with no scope around its tree. The
session scope covers that tree now.
