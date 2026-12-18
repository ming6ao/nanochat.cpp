"""The environment variables the tree reads, and what each one is.

One table, so a reader can see the surface and a test can hold it. The module is
data: nothing imports it at run time, and no reader goes through it.

Three kinds are worth telling apart. A ``setting`` is a value a person or a
session file chooses. A ``harness`` is a value the tree's own machinery writes
for a child process, and a person never sets it. A ``knob`` selects one arm of
one family for a measurement, and each knob is its own name on purpose: a single
``NANOCHAT_EXPERIMENT`` string would hide a typo and make every reader parse.

An axis says what the variable is about, so a reader can see which ones belong
to one subject. ``tests/env_vars_test.py`` compares the table with the reads in
the tree in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvVar:
    """One environment variable."""

    name: str
    axis: str
    kind: str
    default: str
    note: str


#: Every environment variable the tree reads, in name order.
ENV_VARS = (
    EnvVar("NANOCHAT_ALLOW_UNSANDBOXED", "sandbox", "harness", '',
            "a test that proves the guard refuses an unsandboxed run"),
    EnvVar("NANOCHAT_ATTENTION_LIB", "knob", "knob", '',
            "the attention forward arm"),
    EnvVar("NANOCHAT_BASE_DIR", "paths", "setting", '~/.cache/nanochat_cpp',
            "the checkpoint root"),
    EnvVar("NANOCHAT_BAZEL_OUTPUT_ROOT", "cache", "harness", '',
            "the output base the prune tool walks"),
    EnvVar("NANOCHAT_BUILD_LOCK", "cache", "harness", '',
            "the one build lock of the entry point"),
    EnvVar("NANOCHAT_BUILD_PRECISION", "build", "harness", '',
            "the build precision a container image declares beside its device row"),
    EnvVar("NANOCHAT_CACHE", "cache", "setting", '~/.cache/nanochat_cpp',
            "the cache root: `<root>/lib` for the library, `<root>/bazel` for Bazel"),
    EnvVar("NANOCHAT_CLONE_URL", "provenance", "setting", 'https://github.com/<repo>',
            "the clone URL a free host fetches"),
    EnvVar("NANOCHAT_CPP_BACKEND", "device", "setting", 'cpu',
            "the backend the session runs"),
    EnvVar("NANOCHAT_CPP_LIB", "prebuilt", "setting", '',
            "a prebuilt shared library"),
    EnvVar("NANOCHAT_DEST", "paths", "setting", '/kaggle/working/nanochat.cpp',
            "the clone destination on a free host"),
    EnvVar("NANOCHAT_DTYPE", "harness", "harness", '',
            "the compute type the fixture generator asks the reference for"),
    EnvVar("NANOCHAT_EXPECT_PRECISION", "harness", "harness", '',
            "the precision a test compares its section under"),
    EnvVar("NANOCHAT_GEMM_LIB", "knob", "knob", '',
            "the GEMM library arm"),
    EnvVar("NANOCHAT_GEMM_THREADS", "knob", "knob", '',
            "the thread count of the GEMM gate"),
    EnvVar("NANOCHAT_GPU_DEVICES", "device", "setting", '1',
            "the device count the session sees"),
    EnvVar("NANOCHAT_GPU_JOB", "queue", "harness", '',
            "the job id of the running queue worker"),
    EnvVar("NANOCHAT_GPU_LOG", "queue", "harness", '/tmp/nanochat-gpu.log',
            "the queue log"),
    EnvVar("NANOCHAT_GPU_QUEUED", "queue", "harness", '',
            "a job already placed in the queue"),
    EnvVar("NANOCHAT_GPU_QUEUE_DIR", "queue", "harness", '~/.cache/nanochat_cpp/gpuq',
            "the queue state directory"),
    EnvVar("NANOCHAT_GPU_QUEUE_FORCE", "queue", "harness", '',
            "the queue's override for a blocked device"),
    EnvVar("NANOCHAT_LOCAL_DIR", "paths", "setting", '',
            "the repository-local directory a host writes into"),
    EnvVar("NANOCHAT_LOCAL_RANK", "launcher", "harness", '0',
            "the rank inside one node"),
    EnvVar("NANOCHAT_MASTER_ADDR", "launcher", "harness", '',
            "the rendezvous address"),
    EnvVar("NANOCHAT_MASTER_PORT", "launcher", "harness", '',
            "the rendezvous port"),
    EnvVar("NANOCHAT_MODAL", "queue", "harness", '',
            "a run hosted by Modal"),
    EnvVar("NANOCHAT_NUM_THREADS", "sandbox", "setting", '',
            "the CPU budget the sandbox applies"),
    EnvVar("NANOCHAT_PLAN_NESTED", "queue", "harness", '',
            "the entry point's own plan trace"),
    EnvVar("NANOCHAT_RANK", "launcher", "harness", '0',
            "the global rank"),
    EnvVar("NANOCHAT_RDMA_PATH", "build", "setting", "",
            "the RDMA header and library path a build reads"),
    EnvVar("NANOCHAT_SANDBOX_NET", "sandbox", "setting", "host",
            "the network mode a sandboxed child runs with"),
    EnvVar("NANOCHAT_SESSION_MEM_MAX", "queue", "harness", "",
            "the memory ceiling of a session slice"),
    EnvVar("NANOCHAT_CPP_SOURCE", "provenance", "harness", "",
            "the source tree a container builds from"),
    EnvVar("NANOCHAT_PARITY_INPROCESS", "queue", "harness", "",
            "the entry point runs a parity test in process"),
    EnvVar("NANOCHAT_RL_STEP", "knob", "knob", "",
            "a parity test reads the recorded step"),
    EnvVar("NANOCHAT_SCORE_MAIN", "knob", "knob", "",
            "a parity test reads the score binary"),
    EnvVar("NANOCHAT_STAGE_BASE", "prebuilt", "harness", "",
            "the base stage binary the build wrote"),
    EnvVar("NANOCHAT_STAGE_RL", "prebuilt", "harness", "",
            "the reinforcement stage binary the build wrote"),
    EnvVar("NANOCHAT_STAGE_SFT", "prebuilt", "harness", "",
            "the supervised stage binary the build wrote"),
    EnvVar("NANOCHAT_PROFILE", "device", "setting", '',
            "the declaration row a run answers as; the build derives its precision and architecture from it"),
    EnvVar("NANOCHAT_REFERENCE", "paths", "setting", '',
            "the PyTorch reference checkout a producer reads"),
    EnvVar("NANOCHAT_REPO", "provenance", "setting", '',
            "the model or data repository"),
    EnvVar("NANOCHAT_RL_WORKER", "prebuilt", "harness", '',
            "the reinforcement worker binary the build wrote"),
    EnvVar("NANOCHAT_RUNS_DIR", "paths", "setting", '',
            "the run directory root"),
    EnvVar("NANOCHAT_SANDBOX", "sandbox", "harness", '',
            "the entry point's marker for a sandboxed child"),
    EnvVar("NANOCHAT_SANDBOX_BACKEND", "sandbox", "setting", 'systemd',
            "the sandbox implementation: `systemd` or `none`"),
    EnvVar("NANOCHAT_SANDBOX_PROFILE", "sandbox", "setting", 't0-cpu',
            "the resource profile"),
    EnvVar("NANOCHAT_SANDBOX_QUIET", "sandbox", "setting", '',
            "silence the per-launch limits line"),
    EnvVar("NANOCHAT_SESSION", "queue", "harness", '',
            "the session id"),
    EnvVar("NANOCHAT_SESSION_DIR", "queue", "harness", '',
            "the session directory"),
    EnvVar("NANOCHAT_SESSION_SLICE", "queue", "harness", '',
            "the session's cgroup slice"),
    EnvVar("NANOCHAT_SFT_MAIN", "prebuilt", "harness", '',
            "the supervised stage binary the build wrote"),
    EnvVar("NANOCHAT_SIM_LOG", "emulation", "harness", '',
            "the interposer's JSON record"),
    EnvVar("NANOCHAT_SOURCE_REVISION", "provenance", "setting", '',
            "the tree revision a run reports"),
    EnvVar("NANOCHAT_SUBMITTER", "queue", "harness", '',
            "the queue submitter's own marker"),
    EnvVar("NANOCHAT_TARGET", "queue", "setting", 'local',
            "the run target: local or modal"),
    EnvVar("NANOCHAT_TEST_DEFINED", "queue", "harness", '',
            "the symbol gate's defined set"),
    EnvVar("NANOCHAT_TEST_NODES", "queue", "harness", '',
            "the symbol gate's node list"),
    EnvVar("NANOCHAT_TEST_UNDEFINED", "queue", "harness", '',
            "the symbol gate's undefined set"),
    EnvVar("NANOCHAT_WGMMA_SPLIT", "knob", "knob", '',
            "the warpgroup split over the contraction axis"),
    EnvVar("NANOCHAT_WORLD_SIZE", "launcher", "harness", '1',
            "the process count"),
)

#: The names, for a test or a shell that needs the set.
NAMES = tuple(entry.name for entry in ENV_VARS)
