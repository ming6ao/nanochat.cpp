# The environment surface

A process in this tree reads one prefix of variables: `NANOCHAT_*`. This
document is the table of them, and the three kinds they come in.

The subject is the environment, and not the build. A `NANOCHAT_` name that the
compiler resolves is a macro and not a variable, so `NANOCHAT_PRECISION` is
[precision.md](precision.md)'s subject and the build configuration table of
[build.md](build.md#build-configurations) carries it. No macro is a row here.

The table is generated from `tools/env_vars.py`, which is data: nothing imports
it at run time. Its test compares it with the reads in the tree in both
directions, so a read the table does not hold and a row that nothing reads both
fail. Add a variable there, then run `python3 tools/doc_facts.py --write`.

## The three kinds

A variable is one of three kinds.

- A **setting** is a value a person or a session file chooses: a backend, a
  profile, a path, a revision.
- A **harness** value is one the tree's own machinery writes for a child
  process. A person does not set it, and a run that shows one in its
  environment took it from the entry point, the queue, the launcher, or the
  test wrapper above it.
- A **knob** selects one arm of one axis for a measurement. Each knob is its
  own name on purpose: a single `NANOCHAT_EXPERIMENT` string would hide a typo
  and make every reader parse.

An **axis** is the subject a variable is about, so a reader can see which ones
move together. The table states one axis per row, and a few recur: the sandbox,
the queue, the launcher, the device, a path, the cache, a prebuilt file, the
provenance of a tree, and the measurement knobs.

## The table

The rows are in the order `tools/env_vars.py` stores them, so one list is the
only ordering rule and a new variable is appended once.

The `Default` column is the value the tree uses when the variable is unset. An
em dash means the module stores no default, so an unset variable leaves the
choice to the reader's own rule: the axis picks its arm, the launcher fills
the path, or the run has no such record at all.

<!-- BEGIN GENERATED: environment-vars -->
| Variable | Axis | Kind | Default | Note |
|---|---|---|---|---|
| `NANOCHAT_ALLOW_UNSANDBOXED` | `sandbox` | `harness` | — | a test that proves the guard refuses an unsandboxed run |
| `NANOCHAT_ATTENTION_LIB` | `knob` | `knob` | — | the attention forward arm |
| `NANOCHAT_BASE_DIR` | `paths` | `setting` | `~/.cache/nanochat_cpp` | the checkpoint root |
| `NANOCHAT_BAZEL_OUTPUT_ROOT` | `cache` | `harness` | — | the output base the prune tool walks |
| `NANOCHAT_BUILD_LOCK` | `cache` | `harness` | — | the one build lock of the entry point |
| `NANOCHAT_BUILD_PRECISION` | `build` | `harness` | — | the build precision a container image declares beside its device row |
| `NANOCHAT_CACHE` | `cache` | `setting` | `~/.cache/nanochat_cpp` | the cache root: `<root>/lib` for the library, `<root>/bazel` for Bazel |
| `NANOCHAT_CLONE_URL` | `provenance` | `setting` | `https://github.com/<repo>` | the clone URL a free host fetches |
| `NANOCHAT_CPP_BACKEND` | `device` | `setting` | `cpu` | the backend the session runs |
| `NANOCHAT_CPP_LIB` | `prebuilt` | `setting` | — | a prebuilt shared library |
| `NANOCHAT_DEST` | `paths` | `setting` | `/kaggle/working/nanochat.cpp` | the clone destination on a free host |
| `NANOCHAT_DTYPE` | `harness` | `harness` | — | the compute type the fixture generator asks the reference for |
| `NANOCHAT_EXPECT_PRECISION` | `harness` | `harness` | — | the precision a test compares its section under |
| `NANOCHAT_GEMM_LIB` | `knob` | `knob` | — | the GEMM library arm |
| `NANOCHAT_GEMM_THREADS` | `knob` | `knob` | — | the thread count of the GEMM gate |
| `NANOCHAT_GPU_DEVICES` | `device` | `setting` | `1` | the device count the session sees |
| `NANOCHAT_GPU_JOB` | `queue` | `harness` | — | the job id of the running queue worker |
| `NANOCHAT_GPU_LOG` | `queue` | `harness` | `/tmp/nanochat-gpu.log` | the queue log |
| `NANOCHAT_GPU_QUEUED` | `queue` | `harness` | — | a job already placed in the queue |
| `NANOCHAT_GPU_QUEUE_DIR` | `queue` | `harness` | `~/.cache/nanochat_cpp/gpuq` | the queue state directory |
| `NANOCHAT_GPU_QUEUE_FORCE` | `queue` | `harness` | — | the queue's override for a blocked device |
| `NANOCHAT_LOCAL_DIR` | `paths` | `setting` | — | the repository-local directory a host writes into |
| `NANOCHAT_LOCAL_RANK` | `launcher` | `harness` | `0` | the rank inside one node |
| `NANOCHAT_MASTER_ADDR` | `launcher` | `harness` | — | the rendezvous address |
| `NANOCHAT_MASTER_PORT` | `launcher` | `harness` | — | the rendezvous port |
| `NANOCHAT_MODAL` | `queue` | `harness` | — | a run hosted by Modal |
| `NANOCHAT_NUM_THREADS` | `sandbox` | `setting` | — | the CPU budget the sandbox applies |
| `NANOCHAT_PLAN_NESTED` | `queue` | `harness` | — | the entry point's own plan trace |
| `NANOCHAT_RANK` | `launcher` | `harness` | `0` | the global rank |
| `NANOCHAT_RDMA_PATH` | `build` | `setting` | — | the RDMA header and library path a build reads |
| `NANOCHAT_SANDBOX_NET` | `sandbox` | `setting` | `host` | the network mode a sandboxed child runs with |
| `NANOCHAT_SESSION_MEM_MAX` | `queue` | `harness` | — | the memory ceiling of a session slice |
| `NANOCHAT_CPP_SOURCE` | `provenance` | `harness` | — | the source tree a container builds from |
| `NANOCHAT_PARITY_INPROCESS` | `queue` | `harness` | — | the entry point runs a parity test in process |
| `NANOCHAT_RL_STEP` | `knob` | `knob` | — | a parity test reads the recorded step |
| `NANOCHAT_SCORE_MAIN` | `knob` | `knob` | — | a parity test reads the score binary |
| `NANOCHAT_STAGE_BASE` | `prebuilt` | `harness` | — | the base stage binary the build wrote |
| `NANOCHAT_STAGE_RL` | `prebuilt` | `harness` | — | the reinforcement stage binary the build wrote |
| `NANOCHAT_STAGE_SFT` | `prebuilt` | `harness` | — | the supervised stage binary the build wrote |
| `NANOCHAT_PROFILE` | `device` | `setting` | — | the declaration row a run answers as; the build derives its precision and architecture from it |
| `NANOCHAT_REFERENCE` | `paths` | `setting` | — | the PyTorch reference checkout a producer reads |
| `NANOCHAT_REPO` | `provenance` | `setting` | — | the model or data repository |
| `NANOCHAT_RL_WORKER` | `prebuilt` | `harness` | — | the reinforcement worker binary the build wrote |
| `NANOCHAT_RUNS_DIR` | `paths` | `setting` | — | the run directory root |
| `NANOCHAT_SANDBOX` | `sandbox` | `harness` | — | the entry point's marker for a sandboxed child |
| `NANOCHAT_SANDBOX_BACKEND` | `sandbox` | `setting` | `systemd` | the sandbox implementation: `systemd` or `none` |
| `NANOCHAT_SANDBOX_PROFILE` | `sandbox` | `setting` | `t0-cpu` | the resource profile |
| `NANOCHAT_SANDBOX_QUIET` | `sandbox` | `setting` | — | silence the per-launch limits line |
| `NANOCHAT_SESSION` | `queue` | `harness` | — | the session id |
| `NANOCHAT_SESSION_DIR` | `queue` | `harness` | — | the session directory |
| `NANOCHAT_SESSION_SLICE` | `queue` | `harness` | — | the session's cgroup slice |
| `NANOCHAT_SFT_MAIN` | `prebuilt` | `harness` | — | the supervised stage binary the build wrote |
| `NANOCHAT_SIM_LOG` | `emulation` | `harness` | — | the interposer's JSON record |
| `NANOCHAT_SOURCE_REVISION` | `provenance` | `setting` | — | the tree revision a run reports |
| `NANOCHAT_SUBMITTER` | `queue` | `harness` | — | the queue submitter's own marker |
| `NANOCHAT_TARGET` | `queue` | `setting` | `local` | the run target: local or modal |
| `NANOCHAT_TEST_DEFINED` | `queue` | `harness` | — | the symbol gate's defined set |
| `NANOCHAT_TEST_NODES` | `queue` | `harness` | — | the symbol gate's node list |
| `NANOCHAT_TEST_UNDEFINED` | `queue` | `harness` | — | the symbol gate's undefined set |
| `NANOCHAT_WGMMA_SPLIT` | `knob` | `knob` | — | the warpgroup split over the contraction axis |
| `NANOCHAT_WORLD_SIZE` | `launcher` | `harness` | `1` | the process count |
<!-- END GENERATED: environment-vars -->

## Where a document keeps its own rule

The table states what a variable is. The document that owns a subject states
what one of the variables does, and the two do not restate each other.

- [sandbox.md](sandbox.md) owns the backend selection, the profile names, and
  the thread budget the sandbox applies.
- [session-isolation.md](session-isolation.md) owns the session scope and the
  ceiling it shares.
- [build.md](build.md) owns the backend a session runs and the declaration row a
  run answers as.
- [distributed.md](distributed.md) and [mesh.md](mesh.md) own the rank
  variables and the rendezvous.
- [gpu-scheduling.md](gpu-scheduling.md) owns the queue variables: the job, the
  log, the state directory, and the session.
- [hosts.md](hosts.md) owns what a free host sets, and [python.md](python.md)
  owns the Python surface the rest are read from: the prebuilt library, the
  stage binary it resolves, and the cache root.
- [profiling.md](profiling.md) owns the measurement knobs and the record a run
  writes.
- [emulation-engine.md](emulation-engine.md) owns the interposer's record.
