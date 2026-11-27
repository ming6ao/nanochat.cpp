# GPU scheduling: the local queue and the remote targets

A GPU is a scarce device, and several agents share one. This document states
who runs a job on a device, in what order, and how the result comes back. It
covers the local queue, which is in the tree, and the three remote paths that
run outside it: Modal, Colab, and Kaggle.

The boundary with [sandbox.md](sandbox.md) is one question. The sandbox limits
a process: its memory, its CPU, and its wall clock. This document chooses a
device. A job is under both, and a remote host enforces only the second.

The queue was first documented in sandbox.md. It moved here when
the remote targets arrived, so that one document answers one question.

## The job and the target

A **job** is one command and the conditions it runs under:

| Field | Meaning |
|---|---|
| profile | the resource budget of `tools/sandbox/profiles.json` |
| command | the command and its arguments, as one leaf process |
| directory | the working directory, which is a worktree |
| environment | the selected variables, such as a Bazel action's test environment |
| timeout | the wall-clock cap, in seconds |

A **target** runs a job and returns a record: the state, the exit code, the
start and end times, the device it used, and the logs.

Two responsibilities stay apart:

1. **Selection.** A target decides which device runs the job and how many jobs
   run at once.
2. **Limits.** On this host the profile enforces the limits through
   `python/nanochat_cpp/sandbox.py`. On a remote host the provider enforces
   what its own runtime allows, and `NANOCHAT_SANDBOX_BACKEND` is `none`.

One target is a queue with a record for every job. Three are commands a caller
runs against a provider, and the provider holds the state. [the capability
matrix](#the-capability-matrix) states what each target guarantees.

## Why one worker owns the device

The local queue replaced an advisory file lock on the device. The four defects
of that lock are the reason for the design.

1. A lock is advisory. A process that does not call the entry point ignores
   it.
2. An agent cannot see the order or the wait time. A lock file records
   neither.
3. A short smoke test waits behind a long training run with no explanation.
4. A lock file says nothing about the job. A crash leaves no record.

The queue fixes all four. The worker is the only runner, so it serializes by
construction. No shared lock file exists.

## The local queue

`python/nanochat_cpp/gpu_queue.py` holds the store, the worker, and the
client. `tools/nanochat gpuq` is the client interface. The optional systemd
unit of [worker lifetime](#worker-lifetime) is not shipped: the on-demand
detached worker is the path that works on WSL2 and on a Kaggle Notebook.

### Design summary

- One long-lived worker process owns the GPU.
- A SQLite database holds the job records and the state machine. Plain files
  hold the logs.
- A client command submits a job, starts the worker when necessary, waits, and
  returns the job exit code.
- The worker runs each job through the existing sandbox path, so every resource
  limit stays in force.
- The worker owns the devices and assigns them. The client does not name a
  device.
- The order is first-in, first-out. One job runs at a time.

The `nvidia-smi` gate is a pre-flight check and not a lock, so it does not
return.

### Store and schema

Use SQLite for the job records and the state machine, and plain files for the
logs. Five reasons support this choice.

1. `sqlite3` is in the Python standard library. It is not a third-party
   dependency, so the non-goal in [non-goals and the limits of the
   design](#non-goals-and-the-limits-of-the-design) stays true.
2. The claim is one transaction. Two workers cannot claim the same job.
3. Recovery after a crash is one query. A torn write cannot corrupt the state.
4. Status is one query. Many clients can read while the worker writes, because
   of write-ahead logging.
5. The store is one file. A backup is one file copy.

Do not store the logs in the database. A log is large, and it streams. A file
supports `tail`, and it avoids bloat. The log paths come from the identifier,
so the database does not store them. The paths are `<base>/logs/<id>.stdout`
and `<base>/logs/<id>.stderr`.

Location: `$XDG_STATE_HOME/nanochat/gpu-queue/`, default
`~/.local/state/nanochat/gpu-queue/`. Use a persistent path, not `/tmp`. The
state then survives a logout. Create the directory with mode `0700`.

```text
<base>/
  queue.db          # the job records and the state machine
  logs/
    <job-id>.stdout
    <job-id>.stderr
  worker.log        # the worker's own log
```

Set these pragmas at open: `journal_mode=WAL`, `busy_timeout=5000`,
`synchronous=NORMAL`, `foreign_keys=ON`.

```sql
CREATE TABLE jobs (
  id        TEXT PRIMARY KEY,      -- also the log file name
  state     TEXT NOT NULL,         -- see the state machine
  command   TEXT NOT NULL,         -- JSON array: the command and its arguments
  directory TEXT NOT NULL,         -- the working directory
  profile   TEXT NOT NULL,         -- the sandbox profile
  env       TEXT NOT NULL,         -- JSON object: the selected variables
  timeout   INTEGER NOT NULL DEFAULT 0,   -- seconds; 0 means no cap
                                          -- (submit defaults to the wall clock)
  submitter TEXT,
  submitted INTEGER NOT NULL,      -- nanoseconds; the queue order
  started   INTEGER,
  ended     INTEGER,
  devices   TEXT,                  -- assigned by the worker
  worker    TEXT,                  -- the worker that ran the job
  exit_code INTEGER,
  note      TEXT
);

CREATE INDEX jobs_queue_order ON jobs(state, submitted);

CREATE TABLE workers (
  id        TEXT PRIMARY KEY,      -- the worker identity
  pid       INTEGER NOT NULL,
  devices   TEXT NOT NULL,         -- the pool the worker owns
  started   INTEGER NOT NULL,
  heartbeat INTEGER NOT NULL
);
```

Fifteen columns hold the whole queue. Each one earns its place:

| Column | Why it is necessary |
|---|---|
| `id` | the key, and the log file name |
| `state` | the state machine |
| `command` | the command to run |
| `directory` | the worktree to run in |
| `profile` | the sandbox budget |
| `env` | the test environment of a Bazel action |
| `timeout` | the only wall-clock cap |
| `submitter` | shows who queued the job |
| `submitted` | the queue order |
| `started`, `ended` | the duration in `gpuq status` |
| `devices` | the device assignment |
| `worker` | the crash reconciliation |
| `exit_code` | the job result |
| `note` | the failure reason |

Store only the selected environment variables in `env`. Do not copy the whole
environment. Record `directory`, so the job runs in the worktree of the
submitter.

The state machine moves forward only, and a terminal state never changes:

```text
queued ──► running ──► done
   │           ├────► failed
   │           └────► cancelled
   └──────────────► cancelled
```

The worker owns `running`, `done`, and `failed`. A client may cancel a queued
job, and it may request the cancellation of a running job.

Submit inserts one row in one transaction. It sets `submitted` to the current
time in nanoseconds, and the row starts in `state='queued'`. The worker never
sees a half-written job, because the transaction is atomic.

Every job runs under the sandbox. The `command` column holds a leaf command,
and the worker always runs it as:

```text
python/nanochat_cpp/sandbox.py --profile <profile> -- <command...>
```

There is no second mode. This removes a `wrapper` column, and the worker has
one launch path.

Some current commands are not leaf commands. `tools/nanochat test --gpu`
starts a Bazel client, and the Bazel server is a detached daemon. Wrap that
client in a sandbox scope, and the server inherits the scope. The server then
holds the scope open, and the memory cap applies to the server itself.

So do not submit the whole Bazel invocation. Submit each GPU test action, with
`--run_under` set to the queue submit command:

```text
--run_under=tools/nanochat gpuq submit --profile=t1-gpu --
```

Bazel then appends the test binary and its arguments. Each action becomes one
leaf job, and the worker sandboxes that leaf. The Bazel client and the server
stay outside the sandbox, and the GPU is granted for the test alone.

`dist` and `client` are not Bazel actions. Submit the group launcher as one
leaf job. The worker sandboxes the launcher, and the ranks are children of it.

### The worker and its lease

The job state is durable. The worker state is a lease.

The worker is a Python module, `python/nanochat_cpp/gpu_queue.py`. Python owns
orchestration, and it reaches the sandbox through the one allowed form
`python/nanochat_cpp/sandbox.py --profile <name> -- <cmd...>`. The module
imports only the standard library.

The `workers` table holds one row per live worker. The worker writes a
heartbeat every 5 seconds. A worker is alive when the heartbeat is newer than
15 seconds and the process at `pid` is alive.

The design does not need a boot identifier. An earlier draft used
`/proc/sys/kernel/random/boot_id`, the random value the kernel makes at each
startup. The heartbeat age already covers a reboot, because a reboot takes
longer than 15 seconds. A client that sees a live row but receives no
heartbeat within the timeout also starts a new worker. The column is dropped.

The worker holds its phase in memory: `starting`, `idle`, `running`,
`draining`, `stopped`. The table needs only the lease fields, and the worker
process needs no durable state.

The lease is also a step-down signal. A worker that cannot write its
heartbeat, or whose row another worker removed, stops after the current job.
Without that rule an orphan polls beside its replacement, and `gpuq status`
reports no worker while two of them run.

### Device ownership

The worker is the resource manager. It owns the devices, and the client does
not name one.

1. At start, the worker reads the local device list, from
   `nvidia-smi --query-gpu=index --format=csv,noheader`, or from
   `NANOCHAT_GPU_DEVICES` when it is set.
2. The worker stores the pool in `workers.devices`.
3. At claim, the worker assigns the devices to the job and writes
   `jobs.devices`.
4. The worker exports `NANOCHAT_GPU_DEVICES` for the job, and the sandbox turns
   that value into `CUDA_VISIBLE_DEVICES`.

Stage 1 runs one job at a time and assigns the whole pool. A later stage can
run one job per free device subset. The per-device lock files disappear,
because the pool is the allocator.

### Start, claim, run, and finish

**Start.** The worker reconciles first: every job in `state='running'` whose
worker is not alive becomes `failed`, with the note `worker died`. It deletes
the worker rows that are not alive, reads the device pool, inserts a new
worker row, and starts the heartbeat loop. It does not re-queue a recovered
job, because a training run is not idempotent. The submitter resubmits when
the job is safe to repeat.

**Claim.** One transaction serializes the writers:

```sql
BEGIN IMMEDIATE;
UPDATE jobs
   SET state='running', started=?, worker=?, devices=?
 WHERE id = (SELECT id FROM jobs
              WHERE state='queued'
              ORDER BY submitted
              LIMIT 1)
   AND state='queued';
COMMIT;
```

The change count must be `1`. A count of `0` means another worker claimed the
job first. `ORDER BY submitted` gives the first-in, first-out order.

**Run.** The worker reads the claimed row, appends one line to
`/tmp/nanochat-gpu.log`, and runs the `nvidia-smi` gate when `nvidia-smi` is
present. It refuses the job when a foreign process owns the assigned device,
unless `--force` is set. It then starts the sandbox launch with `setsid`, so
the job owns a process group, sets the working directory to `directory`, and
redirects standard output and standard error to the two log files. It waits
for the child, polling the cancellation file and the timeout in the same loop,
and it kills the process group on a cancel request or a timeout.

**Finish.** The worker writes `state`, `exit_code`, `ended`, and `note` in one
transaction. A signal is a negative `exit_code`, the value Python returns.
Then it reads the next queued job.

**Cancel and stop.** Cancellation is a request and not a job state, so it is
not a column.

- `gpuq cancel <id>` creates `<base>/logs/<id>.cancel` for a running job, or
  sets `state='cancelled'` for a queued job.
- The worker polls for the cancel file, kills the process group, and writes
  `state='cancelled'`. It removes the file when the job ends.
- `gpuq stop` sends `SIGTERM` to the worker process from the `workers` row. The
  worker finishes the current job and exits.
- `gpuq stop --now` also cancels the current job.
- An idle worker exits after `idle_sec` (default 1800) and deletes its row.

The worker never takes a GPU lock. It is the only runner.

### The singleton guard

Two workers must not run at the same time. The guard is the lease plus one
atomic directory create, because `mkdir` is atomic on a local filesystem.

1. Read the `workers` table. When a live row exists, reuse that worker.
2. Stop a worker whose process lives but whose lease went stale, then delete
   its row. Such an orphan would poll beside the new worker, so the client
   repairs a split instead of doubling it.
3. Otherwise `mkdir <base>/worker.starting`. The call fails when another client
   is already starting a worker.
4. Start the worker and wait for the first heartbeat.
5. Remove `<base>/worker.starting`.

This guard is not a GPU lock. It protects one process identity. The optional
systemd unit of [worker lifetime](#worker-lifetime) enforces the same rule.

### The client

`tools/nanochat gpuq <action>` is the interface.

| Action | Behavior |
|---|---|
| `submit [opts] -- <cmd...>` | enqueue a job; wait by default |
| `list` | list the queued, running, and finished jobs |
| `status [job]` | show the queue depth and one job |
| `wait <job>` | block until the job finishes; return its exit code |
| `logs <job> [--follow]` | print the job logs |
| `cancel <job>` | request cancellation |
| `start` | start the worker |
| `stop` | stop the worker after the current job |
| `prune [--keep-days N]` | reap job logs older than the retention window |

`submit` options: `--profile NAME`, `--timeout SECONDS`, `--directory DIR`,
`--submitter NAME`, `--no-wait`, `--json`. There is no `--device` option. The
worker owns the devices and assigns them. `--timeout` defaults to the profile
wall clock, and `--timeout 0` asks for no cap.

`submit` waits by default. It prints the queue position, follows the logs, and
exits with the job exit code, so the agent experience matches a direct call.
With `--no-wait` it prints the job identifier and exits `0`.

`--json` makes the output machine readable. This option is the hook a later
orchestration layer reads.

### Command routing

Each command of the entry point keeps its name and its arguments. The
implementation submits a job instead of calling the device.

| Command | Behavior |
|---|---|
| `gpu --profile P -- <cmd>` | `gpuq submit --profile P -- <cmd>` |
| `test --gpu <target>` | build under the build lock; submit each action through `--run_under` |
| `dist ... -- <cmd>` | submit the group launcher as one job |
| `client ... -- <cmd>` | submit the client as one job |
| `train`, `rl`, `eval`, `verify` | submit a job with the matching profile |
| `bench -- <cmd>` | submit a job with profile `t3-bench` |
| `profile` | build, then submit the benchmark as one job |
| `run <profile> -- <cmd>` | submit for a GPU profile; run directly for `t0-cpu` |

`run t0-cpu` stays direct. It needs no GPU. `test --profile` stays direct, and
its first step, the device compile, holds the build lock and no queue: the
emulation engine is CPU-only by design. The builds themselves, the CPU tests,
and the session commands are sandbox.md's subject.

The worker sets `NANOCHAT_GPU_QUEUED=1` for every job. `dist` and `client`
check one variable, `NANOCHAT_GPU_QUEUED`, instead of the two guards
`NANOCHAT_DIST_BROKERED` and `NANOCHAT_CLIENT_BROKERED`. This removes the
two-name decision.

### Worker lifetime

The client starts the worker on demand. The primary path is a detached
process: `setsid` plus a redirect of the worker log. This path works on WSL2
and on a Kaggle Notebook, where systemd is absent.

The workstation also gets an optional systemd user unit,
`nanochat-gpu-queue.service`, with `Restart=on-failure`. The unit is not
required. It gives automatic restart and clean logging. The unit does not take
a lock, because systemd runs one instance.

The worker exits after an idle period, for example 30 minutes with an empty
queue. A later submit starts a new worker. An idle exit keeps the process
count low.

### Observability

- `gpuq list` shows the order, the state, and the submitter of each job.
- `gpuq status` shows the worker identifier, the heartbeat age, the owned
  device pool, the queue depth, and the running job.
- `tools/nanochat doctor --json` reports a `gpu_queue` object: `worker_id`,
  `alive`, `devices`, `depth`, `running_job`, `queued`, `log_files`, and
  `log_bytes`.
- `/tmp/nanochat-gpu.log` holds one line per job event: the job identifier and
  the `queued`, `started`, and `finished` lines. `//python:contract_test` pins
  the line format.

Only local jobs appear here. A remote target is observed through its own
provider, and [the capability matrix](#the-capability-matrix) states which
column says so.

### Limits and safety

- Every job runs under `python/nanochat_cpp/sandbox.py`, so no mode is exempt.
- The worker enforces `timeout` and kills the process group. A job with no
  explicit timeout inherits the profile wall clock.
- The worker reaps job logs older than 14 days at start, and keeps every job
  record. `gpuq prune --keep-days N` applies the same rule by hand.
- The queue directory has mode `0700`. The database and the logs are readable
  only by the user.
- The worker refuses a job when a foreign process owns the device.
- The queue has a maximum length, 64 jobs, and it refuses a new job with a
  clear message when it is full.

## The targets

### The local queue as a target

The target of [the job and the target](#the-job-and-the-target) and of [the
local queue](#the-local-queue). It selects the GPU from the host's pool,
serializes every job, and records each one. It is the only target that states
the fields of [the job and the target](#the-job-and-the-target) in one place.

### Modal

`tools/modal/app.py` deploys one function for each GPU job. `@_job(leg,
timeout)` sets the keywords: the image, `cpu`, `gpu`, `timeout`, and
`max_containers=1`. A function therefore cannot deploy on another GPU, and one
function never runs twice at once.

The legs are records, not flags:

| Leg | GPU | Architecture | Precision | In the chain |
|---|---|---|---|---|
| `h100` | H100 | `sm_90` | bf16 | yes, second |

The container sets `NANOCHAT_SANDBOX_BACKEND` to `none`, so nothing applies a
profile inside it. `tools/nanochat bench` then runs the binary in place. The
provider enforces `cpu`, the timeout, and the image.

A job returns its answer as a string: the command, the exit status, the
report's lines, and the tail of the output. That is a log, and it is not the
report file that [what a remote target must
satisfy](#what-a-remote-target-must-satisfy) asks for.

### Colab

`notebooks/colab_pipeline.ipynb` and `notebooks/colab_setup.py`. The runtime
is chosen in the notebook, the sandbox backend is `none`, and the session is
the schedule: one notebook, one GPU. The artifacts stay in the notebook
filesystem, or they travel to the Hub through `notebooks/hub_checkpoint.py`.

There is no job record, no queue, and no timeout beyond the session's own.

### Kaggle

`notebooks/kaggle_setup.py` and the Kaggle path of
[hosts.md](hosts.md). It has the same shape as Colab. It
is the one remote path where the detached local worker is documented to work,
because the queue is a process and not a systemd unit.

## The capability matrix

This table is the one place that states what each target does. A change to a
target changes a cell here.

| | Local queue | Modal | Colab | Kaggle |
|---|---|---|---|---|
| In the tree | yes | yes | yes | yes |
| Unit of work | a job row | one function call | one notebook session | one notebook session |
| Arbitrates concurrency | one worker, FIFO | `max_containers=1` for one function | the session | the session |
| Chooses the GPU | the host's pool, whole pool today | the leg | the runtime type | the runtime type |
| Enforces a budget | the profile, through `sandbox.py` | `cpu`, the timeout, the image | the provider's | the provider's |
| Cancels | `gpuq cancel`, then SIGTERM and SIGKILL | the provider | the notebook | the notebook |
| Returns a report file | yes, on this host | no: a returned string | the notebook filesystem | the notebook filesystem |
| Appears in `gpuq list` | yes | no | no | no |
| Appears in `/tmp/nanochat-gpu.log` | yes | no | no | no |
| States a device name for the roofline | yes, from the host | no: the leg names the GPU | no | no |

## What a remote target must satisfy

A path becomes a target when it meets five conditions. Until then this
document describes it as an execution path, and the matrix says what it cannot
do.

1. It records the GPU in the roofline spelling, such as `h100`, so a
   report joins the device table of `backends/cuda/caps.json`.
2. It returns the report as a file, not as log text, so `tools/nanochat attain`
   reads a `nanochat.bench.v3` document.
3. It states the wall clock it enforces, and the profile whose budget it
   replaces.
4. It reports a cancellation, so a caller learns that a job stopped.
5. It writes one record that the local log can list, so one command answers
   "what is running on which GPU" across every target.

Conditions 1, 2, and 5 are the work of the remote legs. Condition 3 is a
sentence in each function. Condition 4 is a provider call.

## Decisions

1. Store: SQLite for the records and files for the logs. The fallback is a
   filesystem spool with atomic renames and a reconcile pass.
2. Schema: fifteen columns for `jobs`, five for `workers`. No priority, no
   wrapper, no boot identifier, no duplicate timestamps, no stored log paths.
3. Every job runs under `python/nanochat_cpp/sandbox.py`.
4. The worker owns the devices and assigns them. The client does not name one.
5. Submit mode: blocking by default. `gpuq submit` waits and returns the job
   exit code. `--no-wait` prints the job identifier and exits `0`.
6. Scope: the GPU profiles plus `train`, `eval`, `dist`, and `client`.
   `run t0-cpu` and `test --profile` stay direct.
7. `/tmp/nanochat-gpu.log`: keep the current line and add fields. Add the job
   identifier and the `queued`, `started`, and `finished` lines. Update the
   contract test in the same commit.
8. Wall clock: every profile carries a `runtime`. The scope receives it plus
   60 seconds, and `gpuq submit` uses it as the default job timeout. The value
   is a backstop, so a cold build plus a suite must still fit inside it.
9. Retention: the worker reaps job logs older than 14 days at start, and
   `gpuq prune --keep-days N` applies the same rule by hand. A job record is
   never reaped, because a row is a few hundred bytes and it is the history.
10. The lease is a step-down signal. A worker whose lease write fails, or
    whose row another worker removed, stops after the current job. A client
    retires a stale-lease orphan before it starts a replacement.
11. One target per job. A caller selects the target by the command it runs, and
    no scheduler arbitrates between targets.
12. A remote path is a target only when it meets [what a remote target must satisfy](#what-a-remote-target-must-satisfy). Until then it is an
    execution path, and [the capability matrix](#the-capability-matrix) states what it cannot do.
13. [the capability matrix](#the-capability-matrix) is the one statement of each target's guarantees. No comment in
    the code cites a document, so a change here reaches no source file. A
    comment cites a symbol, a test target, or a `docs/` name.

## Non-goals and the limits of the design

Non-goals:

- A change to the sandbox mechanism or to `tools/sandbox/profiles.json`.
- A change to the fixture format, the C++ guard, or a frozen header.
- A new third-party dependency. SQLite is in the standard library, so it does
  not count.
- One queue for several hosts. Each host owns its queue, and a remote provider
  owns its own.
- A fair-share scheduler. The local order is first-in, first-out.
- Cost arbitration. A caller decides what to spend, and this document records
  no price.

The design carries four limits, in the order that [what a remote target must
satisfy](#what-a-remote-target-must-satisfy) asks for them:

1. No remote target returns a report file, so no remote row joins a baseline.
2. No remote target states the GPU in the roofline spelling.
3. `gpuq list` sees local jobs only.
4. No two targets enforce their budgets alike, so a rate measured on one is not
   a rate on another. Record the device, as `docs/profiling.md` already
   requires.

## See also

- [sandbox.md](sandbox.md) — the budget and the profiles.
- [session-isolation.md](session-isolation.md) — the session boundary, the
  namespace, and the writable set.
- [hosts.md](hosts.md) — the host differences and the
  three-host chain.
- [profiling.md](profiling.md) — how a measured row is recorded.
