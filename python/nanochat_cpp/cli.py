"""The ``tools/nanochat`` command line.

``tools/nanochat`` is the Python entry point that starts this module. The
command table,
the argument assembly, the Bazel wiring, the build lock, and the sandbox and
queue routing live here. The resource launcher is
``python/nanochat_cpp/sandbox.py``.

The observable contract is frozen (decision 4 of the plan): the environment
variable names, the two log paths and their line formats, the exit codes, the
two ``--run_under`` strings, the ``NANOCHAT_SANDBOX`` sentinel, the
``doctor --json`` keys, the fixture subcommand names, and the fixture binary
layouts. ``python/tests/contract_test.py`` pins them.

The ``doctor --json`` keys are ``repo``, ``revision``, ``branch``, ``nvcc``,
``bazel``, ``gpu``, ``gpu_procs``, ``sandbox``, ``sandbox_backend``,
``gpu_queue``, ``sim``, ``plan``, ``prerequisites``, and ``cc``, in that order.
The tuple is append-only: a key is added at the end, never renamed, reordered,
or dropped, because both the text printer and the typed client read it in
order.

The ``cc`` value is the host compiler Bazel will use, with the place that named
it: the command line, the environment, an rc file, or the probe. Bazel's C++
rule fetches its toolchain by the single name ``gcc`` or the ``CC`` variable,
and the tracked ``.bazelrc`` names neither, so a host whose compiler is
``gcc-12`` alone failed every command inside a repository fetch.

The ``plan`` value is the device-and-graph plan that ``//src/spec:plan_main`` prints
for the probe spec: the user sees which implementation each composition
resolved to on this host, before a model loads, without reading source. It is
an object with ``available``, ``reason``, ``ok``, ``spec``, ``graph``,
``device_index``, ``choices``, ``gaps``, and ``why_not``. ``choices`` holds one
entry per composition the graph runs - the chosen ``implementation``, whether a
``fused`` family won, and the ``declined`` fallbacks with the reason each one
lost - and ``gaps`` lists the compositions that could not be placed at all when
``ok`` is false. Collection is non-fatal: on a partial build, or when the probe
spec is missing, ``available`` is false and ``reason`` says why, because a
``doctor`` run must not fail on a partial checkout. ``nanochat_cpp.plan`` is
the training-hyperparameter planner, unrelated to this object.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
from dataclasses import dataclass
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# `tools/nanochat` runs this file directly, so `python/` is not on the path.
# A `-m nanochat_cpp.cli` run already has it.
_PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from nanochat_cpp import (  # noqa: E402
    _entry, gpu_queue, image, lint, paths, prune, sandbox, session)

__all__ = ["main"]

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TOOLS = REPO_ROOT / "tools"
ENTRY = TOOLS / "nanochat"
SANDBOX = HERE / "sandbox.py"
BAZEL_BIN = REPO_ROOT / "bazel-bin"

BUILD_LOCK = os.environ.get("NANOCHAT_BUILD_LOCK", "/tmp/nanochat-build.lock")

#: The commands that `--dry-run` covers.
DRY_RUN_COMMANDS = ("build", "test", "check", "run", "bench")

#: The `doctor --json` keys, in output order. Append-only.
DOCTOR_KEYS = ("repo", "revision", "branch", "nvcc", "bazel", "gpu",
               "gpu_procs", "sandbox", "sandbox_backend", "gpu_queue", "sim",
               "plan", "prerequisites", "cc")

#: The host bootstrap, which owns the pins `doctor` reports. The entry point
#: asks it rather than reading the pin file a second time, so one module states
#: a version and one comparison decides whether a host satisfies it.
BOOTSTRAP = REPO_ROOT / "tools" / "bootstrap" / "bootstrap.py"

#: The command that installs the host toolchain without root.
BOOTSTRAP_INSTALL = "python3 tools/bootstrap/bootstrap.py install"

#: The model package the doctor's plan probe asks about. A package name rather
#: than a path, so `plan_main` resolves it the same way `Model::Create` does.
DOCTOR_PLAN_SPEC = "nanochat-default"

#: The graph the doctor's plan probe resolves. Training is the graph a bring-up
#: check looks at first, and it is `plan_main`'s own default.
DOCTOR_PLAN_GRAPH = "train"

#: The sandbox profiles that `run` sends to the queue instead of the launcher.
DIRECT_PROFILE = "t0-cpu"


class Failure(Exception):
    """A command-line error. ``main`` prints it and returns 2."""


def die(message: str) -> None:
    """Raise the command-line error that ``main`` reports."""
    raise Failure(message)


def in_sandbox() -> bool:
    """True inside a sandbox scope or a queued job."""
    return bool(os.environ.get("NANOCHAT_SANDBOX") or
                os.environ.get("NANOCHAT_GPU_QUEUED"))


def sandbox_backend() -> str:
    """The configured backend name, or ``auto`` when unset."""
    return os.environ.get("NANOCHAT_SANDBOX_BACKEND", "auto")


def find_bazel() -> str:
    """The Bazel launcher. Prefer Bazelisk so `.bazelversion` is honored."""
    path = _bazel_or_none()
    if path:
        return path
    die("neither bazelisk nor bazel found on PATH")
    raise AssertionError("unreachable")


def _bazel_or_none() -> str | None:
    """The Bazel launcher, or ``None``. A probe must not fail the command."""
    for name in ("bazelisk", "bazel"):
        path = shutil.which(name)
        if path:
            return path
    return None


#: The compiler the device compile needs. CUDA 12.0 rejects the distribution
#: default gcc 13 for the ``nvcc`` host pass (docs/prerequisites.md).
DEVICE_COMPILER = "gcc-12"

#: The majors a versioned ``gcc`` may carry on a supported host, newest first.
COMPILER_MAJORS = tuple(range(15, 10, -1))

#: The sentence Bazel's ``cc`` autoconfiguration fails with when it finds no
#: compiler. It is the one text that identifies the failure in `command.log`.
NO_COMPILER = "Cannot find gcc or CC"


def _compiler_tokens(tokens: list[str]) -> dict[str, str]:
    """The ``CC`` and ``CXX`` values a list of Bazel arguments states."""
    pairs: dict[str, str] = {}
    for index, token in enumerate(tokens):
        value = ""
        if token.startswith("--repo_env="):
            value = token.split("=", 1)[1]
        if token == "--repo_env" and index + 1 < len(tokens):
            value = tokens[index + 1]
        key, _, tool = value.partition("=")
        if key in ("CC", "CXX"):
            pairs[key] = tool
    return pairs


def _rc_tokens() -> list[str]:
    """Every argument token of the rc files Bazel reads for this repository.

    The comment part of a line is dropped first, because a commented line
    states nothing.
    """
    tokens: list[str] = []
    for path in (REPO_ROOT / ".bazelrc", Path.home() / ".bazelrc",
                 paths.local_dir(REPO_ROOT) / "bazelrc"):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        tokens += [token for line in text.splitlines()
                   for token in line.split("#", 1)[0].split()]
    return tokens


def probe_compiler() -> tuple[str, str]:
    """The compiler this host has: ``(cc, cxx)``, or ``("", "")``.

    The pin is tried first on every host, and not only where ``nvcc`` is
    present. ``docs/prerequisites.md`` pins ``gcc-12`` for the build, and a
    host without ``nvcc`` needs it for a second reason: GCC 13 and newer emit a
    template's function-local ``__shared__`` array as a ``UNIQUE`` symbol
    inside the emulation engine's named section, and ``ld.bfd`` refuses two of
    those in one section, so the emulated kernels do not link. A host without
    the pin falls back to the bare name Bazel looks for, and then to the
    versioned names, newest first.
    """
    names = [DEVICE_COMPILER,
             "gcc", *(f"gcc-{major}" for major in COMPILER_MAJORS)]
    for name in names:
        cc = shutil.which(name) or ""
        if cc:
            return cc, shutil.which(name.replace("gcc", "g++", 1)) or ""
    return "", ""


def compiler_choice(argv: list[str] | None = None) -> tuple[str, str, str]:
    """The compiler Bazel will use: ``(cc, cxx, source)``.

    A statement wins over the probe, in this order: the command line, the
    environment, an rc file, then the probe. The order is not cosmetic. A
    command-line flag beats an rc line, so an unconditional probe would
    silently overrule the pin a host wrote for its own toolkit.
    """
    arguments = list(argv or [])
    environment = {key: os.environ[key]
                   for key in ("CC", "CXX") if os.environ.get(key)}
    for source, pairs in (("the command line", _compiler_tokens(arguments)),
                          ("the environment", environment),
                          ("an rc file", _compiler_tokens(_rc_tokens()))):
        if pairs.get("CC") or pairs.get("CXX"):
            return pairs.get("CC", ""), pairs.get("CXX", ""), source
    if os.environ.get("BAZELRC") or any(
            part.startswith("--bazelrc") for part in arguments):
        return "", "", "an rc file the caller named"
    cc, cxx = probe_compiler()
    return cc, cxx, "the probe" if cc else "not found"


def _with_compiler(argv: list[str]) -> list[str]:
    """Append the host compiler as an explicit repository variable.

    The flags go through ``--repo_env`` because that value is part of the
    repository cache key. A caller that already states one keeps it, and an
    argument list that passes through here twice gains nothing the second
    time.
    """
    cc, cxx, source = compiler_choice(argv)
    if not cc or source != "the probe":
        return argv
    return [*argv, f"--repo_env=CC={cc}",
            *([f"--repo_env=CXX={cxx}"] if cxx else [])]


@contextlib.contextmanager
def build_lock():
    """Hold the build lock.

    The lock lives on a descriptor that Python opens close-on-exec, so the
    detached Bazel server cannot inherit it. That inheritance deadlocked the
    old GPU broker.
    """
    with open(BUILD_LOCK, "a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def with_build_lock(argv: list[str], stdout=None, stderr=None) -> int:
    """Run ``argv`` under the build lock."""
    with build_lock():
        return subprocess.run(argv, check=False, stdout=stdout,
                              stderr=stderr).returncode


def _run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run ``argv`` and never raise on a nonzero status."""
    return subprocess.run(argv, check=False, **kwargs)


def _capture(argv: list[str]) -> str:
    """The trimmed stdout of ``argv``, or ``""`` when it fails."""
    result = _run(argv, capture_output=True, text=True)
    return result.stdout.strip()


def exec_replace(argv: list[str]) -> None:
    """Replace this process with ``argv``."""
    os.execvp(argv[0], argv)


def _compiler_failure(code: int) -> int:
    """Explain a compiler fetch failure, and keep the failed status.

    Bazel reports a missing host compiler as a repository fetch traceback,
    which names neither the cause nor the fix. The log is read only after a
    failure, so a passing run pays nothing for this.
    """
    base = session.output_base(REPO_ROOT)
    if code == 0 or base is None:
        return code
    try:
        text = (base / "command.log").read_text(encoding="utf-8",
                                                errors="replace")
    except OSError:
        return code
    if NO_COMPILER not in text:
        return code
    print("nanochat: Bazel found no host compiler, so it fetched no "
          "toolchain.", file=sys.stderr)
    print(f"nanochat: install gcc, or state the one you have in "
          f"{paths.local_dir(REPO_ROOT)}/bazelrc with --repo_env=CC",
          file=sys.stderr)
    return code


class Context:
    """The shared state of one command run."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run

    def plan(self, layer: str, *argv: str) -> None:
        """Print one ``--dry-run`` line: the layer and the argument list."""
        print(json.dumps({"layer": layer, "argv": [str(a) for a in argv]}))

    def bazel(self, argv: list[str]) -> int:
        """Run Bazel under the lock, or print the plan line in dry-run mode."""
        argv = _with_compiler(argv)
        if self.dry_run:
            self.plan("bazel", "bazel", *argv)
            return 0
        return _compiler_failure(with_build_lock([find_bazel(), *argv]))

    def sandbox(self, profile: str, cmd: list[str]) -> int:
        """Run ``cmd`` under the resource launcher."""
        if self.dry_run:
            self.plan("sandbox", str(SANDBOX), "--profile", profile, "--",
                      *cmd)
            return 0
        return exec_replace([str(SANDBOX), "--profile", profile, "--", *cmd])

    def session_scope(self, name: str, cmd: list[str], net: str) -> int:
        """Run ``cmd`` inside one agent session slice and network."""
        argv = [str(SANDBOX), "--profile", session.BUILD_PROFILE,
                "--session", name, "--net", net, "--", *cmd]
        if self.dry_run:
            self.plan("session", *argv)
            return 0
        return exec_replace(argv)

    def submit(self, profile: str, cmd: list[str]) -> int:
        """Submit one GPU job, or run the command when already inside one."""
        if self.dry_run:
            self.plan("gpuq", str(ENTRY), "gpuq", "submit", "--profile",
                      profile, "--", *cmd)
            return 0
        if in_sandbox():
            return exec_replace(cmd)
        return exec_replace([str(ENTRY), "gpuq", "submit", "--profile",
                             profile, "--", *cmd])


# -- Commands -------------------------------------------------------------

def cmd_help(argv: list[str], ctx: Context) -> int:
    sys.stdout.write(_entry.usage())
    return 0


#: The cache flags a build may state itself. An explicit flag wins, because the
#: caller named it and the appended flags would otherwise be the last word.
_CACHE_FLAGS = ("--disk_cache", "--repository_cache", "--remote_cache")

#: The artefacts a backend build produces. The stage binary runs every stage,
#: the tokenizer trainer writes the tokenizer artifact, and the shared library
#: serves the Python API. The default build names these instead of ``//...``,
#: so a host without the CUDA toolkit analyzes no CUDA target.
BUILD_TARGETS = (
    "//src:nanochat_cli",
    "//src/tokenizer:tok_train_main",
    "//bindings:nanochat_shared",
)

#: The CUDA product adds the label that compiles every device source.
CUDA_BUILD_TARGETS = (*BUILD_TARGETS, "//backends/cuda:device_compile")

#: The backend each named config selects. ``hopper`` is the CUDA backend at
#: bf16 and sm_90, so it states the same backend as ``cuda``.
BACKEND_OF_CONFIG = {
    "cpu": "cpu",
    "cuda": "cuda",
    "hopper": "cuda",
    "cudasim": "cudasim",
}

#: The backend the entry point selects when the caller names none.
DEFAULT_BACKEND = "cpu"

#: The product each backend builds. ``cudasim`` compiles the emulated backend
#: through ``//src:nanochat_cli``: that backend is host code, so the CPU product
#: already builds it.
PRODUCTS = {
    "cpu": BUILD_TARGETS,
    "cuda": CUDA_BUILD_TARGETS,
    "cudasim": BUILD_TARGETS,
}


def _looks_like_target(argument: str) -> bool:
    """Whether a Bazel argument names a target instead of a flag.

    A flag starts with ``-``. A target pattern starts with ``//``, ``@``, or
    ``:``, or is the recursive ``...``. A negative pattern starts with ``-//``,
    ``-@``, or ``-:`` and names a target too. The tree's commands use the label
    form, so a bare package name is not a target here.
    """
    if argument.startswith(("-//", "-@", "-:")):
        return True
    if argument.startswith("-"):
        return False
    return (argument.startswith(("//", "@", ":")) or
            argument == "..." or argument.endswith("/..."))


def _value(arguments: list[str], index: int, flag: str) -> str:
    """The value of a flag written as its own word."""
    if index + 1 >= len(arguments):
        die(f"build: {flag} needs a value")
    return arguments[index + 1]


def _select_build(arguments: list[str]) -> tuple[list[str], list[str]]:
    """The product targets and the flags of one ``build`` command.

    ``--backend`` names the backend, and its config states it. A named config
    states a backend too, so ``--config=hopper`` selects the CUDA product.
    Every statement must agree, and a disagreement is a refusal. ``--all``
    states the target set, so it takes no target and no backend flag. An
    explicit target replaces the product.
    """
    flagged: list[str] = []    # the backends a ``--backend`` names
    defined: list[str] = []    # the backends a ``--define`` names
    configs: list[str] = []    # the named configs, in order
    targets: list[str] = []
    flags: list[str] = []
    all_targets = False
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in ("--backend", "--config", "--define"):
            value = _value(arguments, index, argument)
            if argument == "--backend":
                flagged.append(value)
            elif argument == "--config":
                configs.append(value)
                flags += [argument, value]
            else:
                if value.startswith("backend="):
                    defined.append(value.split("=", 1)[1])
                flags += [argument, value]
            index += 2
        elif argument.startswith("--backend="):
            flagged.append(argument.split("=", 1)[1])
            index += 1
        elif argument == "--all":
            all_targets = True
            index += 1
        elif argument.startswith("--config="):
            configs.append(argument.split("=", 1)[1])
            flags.append(argument)
            index += 1
        elif argument.startswith("--define=backend="):
            defined.append(argument.split("=", 2)[2])
            flags.append(argument)
            index += 1
        else:
            (targets if _looks_like_target(argument) else flags).append(
                argument)
            index += 1
    from_config = [BACKEND_OF_CONFIG[name] for name in configs
                   if name in BACKEND_OF_CONFIG]
    stated = [*flagged, *defined]
    candidates = [*stated, *from_config]
    for backend in candidates:
        if backend not in PRODUCTS:
            die(f"build: unknown backend '{backend}', not one of "
                + " ".join(PRODUCTS))
    if len(set(candidates)) > 1:
        die("build: one backend, not "
            + ", ".join(sorted(set(candidates))))
    if all_targets:
        if targets:
            die("build: --all takes no target")
        if stated:
            die("build: --all builds every backend")
        return ["//..."], flags
    backend = candidates[0] if candidates else DEFAULT_BACKEND
    if not targets:
        targets = list(PRODUCTS[backend])
    # The caller who states no backend gets the default, and the caller who
    # names one with ``--backend`` gets it stated as a config. A caller who
    # states ``--define=backend=`` states no config, so none is added: the CUDA
    # config would also turn the optimization mode on.
    by_default = not stated and not from_config
    if (by_default or flagged) and backend not in from_config:
        flags = [f"--config={backend}", *flags]
    # The emulated backend is a host, not a card, and `--config=sim` is what
    # compiles the pointwise floor out (`.bazelrc`: `build:sim
    # --define=simulator=1`). A cudasim product without it refuses the first
    # model step, because a pass whose narrowest pointwise call moves less than
    # one launch of traffic stops the run
    # (`include/nanochat/pointwise_class.h`). The backend and the simulator are
    # one statement, so the entry point states both.
    if backend == "cudasim" and "sim" not in configs:
        flags = [*flags, "--config=sim"]
    return targets, flags


def _build_argv(argv: list[str]) -> list[str]:
    """The Bazel argument list for ``build``, with the cache flags appended.

    ``NANOCHAT_CACHE`` reached the Python API and the Modal image and not
    a hand-run build, because this command forwards its arguments straight to
    Bazel. Appending the flags from ``nanochat_cpp._build`` gives the flag line
    one home and the variable one meaning.
    """
    from nanochat_cpp import _build  # noqa: PLC0415 - the build path only

    targets, flags = _select_build(list(argv))
    arguments = [*targets, *flags]
    if not [part for part in arguments
            if part.split("=", 1)[0] in _CACHE_FLAGS]:
        arguments = [*arguments, *_build.cache_flags()]
    return ["build", *arguments]


def cmd_build(argv: list[str], ctx: Context) -> int:
    """Build under the lock, inside the session boundary when there is one.

    The Bazel client starts a server and exits, and the server keeps compiling.
    A cgroup keeps that server because membership follows the fork, so the
    build enters the session. A server outside every cgroup exhausted host
    memory on 2026-10-01.
    """
    bazel_argv = _build_argv(argv)
    net, bazel_argv = _take_net_flag(bazel_argv)
    record = _active_session()
    if record is None:
        if net is not None:
            die("--net needs a session; run: tools/nanochat session start")
        return ctx.bazel(bazel_argv)
    return _bazel_in_boundary(bazel_argv, record, ctx,
                              net or record.get("net", session.NET_DENY),
                              "the build had no network")


def _active_session() -> dict | None:
    """The session a command belongs to, or ``None``.

    A command already inside a sandbox, a host with no cgroup v2, and a host with
    no systemd user manager all skip the session. A portable host would
    otherwise fail the placement read-back for a scope it cannot create.
    """
    if in_sandbox() or sandbox_backend() == "none":
        return None
    if not sandbox.systemd_available():
        return None
    record = session.active()
    if record is None or not record.get("id"):
        return None
    return record


def _bazel_in_boundary(bazel_argv: list[str], record: dict, ctx: Context,
                       net: str, hint: str) -> int:
    """Pick the cheapest boundary that honours ``net``, then check it.

    A denied run needs the network namespace the supervisor owns, and only a
    long-lived process can own one. When no supervisor is up this starts it,
    because both alternatives are wrong: a namespace per command pays a server
    start every run, and the host network is what the deny forbids.

    This used to take the host network instead, so a denied build ran there and
    the placement check failed the command afterwards, with the build already
    done. A caller that reads only the exit status saw a failed build.
    """
    ready = None
    if net == session.NET_DENY:
        ready = session.read_ready(record["id"])
        if ready is None:
            if ctx.dry_run:
                ctx.plan("session", "start-supervisor", record["id"])
                ready = {}
            else:
                ready = _start_supervisor(
                    record, _profile_values(),
                    architect=bool(record.get("architect")))
    if ready is not None:
        return _bazel_supervised(bazel_argv, record, ctx, net, ready, hint)
    return _bazel_in_session(bazel_argv, record, ctx, net, hint)


def _bazel_supervised(bazel_argv: list[str], record: dict, ctx: Context,
                      net: str, ready: dict, hint: str) -> int:
    """Run Bazel as a child of the session supervisor.

    The supervisor owns one network namespace for the whole session, so the
    Bazel server stays reachable between commands and no run pays a server
    start. That is the whole reason the supervisor exists.
    """
    name = record["id"]
    want_ns = ready.get("net_ns", "")
    bazel_argv = _with_compiler(bazel_argv)
    if ctx.dry_run:
        ctx.plan("bazel", "bazel", *bazel_argv)
        ctx.plan("supervisor", str(session.SUPERVISOR_PROGRAM), "send",
                 str(session.socket_path(name)), "bazel", *bazel_argv)
        return 0
    _reconcile_server(name, net, want_ns)
    with build_lock():
        try:
            code = session.run_via_supervisor(name, [find_bazel(), *bazel_argv])
        except session.SessionError as failure:
            die(str(failure))
    if code != 0:
        if net == session.NET_DENY:
            print(f"session: {hint}; one run with --net host fetches the "
                  "dependency")
        return _compiler_failure(code)
    return session.check_placement(name, net, want_ns)


def _bazel_in_session(bazel_argv: list[str], record: dict, ctx: Context,
                      net: str, hint: str) -> int:
    """Run one Bazel command in the session slice, on the host network.

    This is the path for ``--net host`` alone. A denied command belongs to the
    supervisor, because only a long-lived process can own a namespace that
    outlives a command, so a denied run here is a logic error and not a
    fallback.
    """
    name = record["id"]
    if net == session.NET_DENY:
        die("a denied run needs the session supervisor, and it did not start; "
            "run: tools/nanochat session start")
    bazel_argv = _with_compiler(bazel_argv)
    launcher = [str(SANDBOX), "--profile", session.BUILD_PROFILE,
                "--session", name, "--", find_bazel(), *bazel_argv]
    if ctx.dry_run:
        ctx.plan("bazel", "bazel", *bazel_argv)
        ctx.plan("session", *launcher)
        return 0
    _reconcile_server(name, net)
    code = with_build_lock(launcher)
    if code != 0:
        if net == session.NET_DENY:
            print(f"session: {hint}; one run with --net host fetches the "
                  "dependency")
        return _compiler_failure(code)
    return session.check_placement(name, net)


def _reconcile_server(name: str, net: str, want_ns: str = "") -> None:
    """Stop a server that cannot serve this command, before the command starts.

    A server outside the session slice, or in a network namespace this command
    cannot reach, cannot serve it. Bazel would kill it and start another, but
    that recovery is a race, so the stop is explicit. The read-back then
    confirms a placement instead of rescuing one.
    """
    pid = session.server_pid()
    if pid is None:
        return
    inside, where = session.placement_of(pid, name)
    good = bool(inside)
    if good and net == session.NET_DENY:
        if want_ns:
            good = session.net_namespace(pid) == want_ns
        else:
            good = session.net_is_private(pid) is True
    elif good:
        good = session.net_is_private(pid) is False
    if good:
        return
    actual = "private" if session.net_is_private(pid) else "host"
    reason = ("outside the session slice" if not inside
              else f"on the {actual} network")
    print(f"session: stopping the build server ({reason}): pid={pid} "
          f"cgroup={where or 'unknown'}")
    try:
        _run([find_bazel(), "shutdown"], capture_output=True, text=True,
             timeout=120)
    except subprocess.SubprocessError:
        die("cannot stop the stale build server; run: tools/nanochat shutdown")


def _test_argv(argv: list[str]) -> list[str]:
    """The Bazel argument list for ``test``.

    ``--profile <name>`` runs the suites as one declared device: it selects the
    reference engine and passes the profile the runner reads. ``--suite <name>``
    names one of the ``//tests:sim_*`` suites, so the membership stays in
    `BUILD` and no list lives here. A suite needs the engine as well, so either
    flag selects it.
    """
    gpu = False
    engine = False
    suite_name: str | None = None
    device: str | None = None
    targets: list[str] = []
    configs: list[str] = []
    config_names: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--gpu":
            gpu = True
            index += 1
        elif argument == "--no-compile":
            # Only `_device_compile_argv` reads this, and the run keeps no
            # trace of it. A host that cannot afford the device compile says so
            # once, on the command line.
            index += 1
        elif argument in ("--profile", "--suite"):
            if index + 1 >= len(argv):
                die(f"{argument} needs a name")
            value, index = argv[index + 1], index + 2
            if argument == "--profile":
                device, engine = value, True
            else:
                engine = True
                suite_name = value
                targets.append(f"//tests:sim_{value}")
        elif argument.startswith("--profile="):
            device, engine = argument.split("=", 1)[1], True
            index += 1
        elif argument.startswith("--suite="):
            engine = True
            suite_name = argument.split("=", 1)[1]
            targets.append(f"//tests:sim_{suite_name}")
            index += 1
        elif argument == "--config":
            if index + 1 >= len(argv):
                die("--config needs a name")
            configs += ["--config", argv[index + 1]]
            config_names.append(argv[index + 1])
            index += 2
        elif argument.startswith("--config="):
            configs.append(argument)
            config_names.append(argument.split("=", 1)[1])
            index += 1
        else:
            targets.append(argument)
            index += 1
    if device is not None:
        declared = declared_device_names()
        if device not in declared:
            die(f"test: unknown device '{device}' ({' '.join(declared)})")
        if gpu or "cuda" in config_names:
            die("test: --profile runs the reference backend, so it takes no "
                "--gpu and no --config=cuda; a GPU run reads the GPU")
    if suite_name == "device":
        if "cudasim" not in config_names:
            configs.append("--config=cudasim")
            config_names.append("cudasim")
        if not any(name in ("fp32", "bf16", "fp8") for name in config_names):
            precision = "bf16"
            if device is not None:
                declared = declared_devices().get(device, {})
                precision = str(declared.get("reference_precision", "bf16"))
            configs.append(f"--config={precision}")
            config_names.append(precision)
    if engine and "sim" not in config_names:
        configs.append("--config=sim")
        config_names.append("sim")
    if not targets:
        if engine:
            # The interposition suites preload the interposer over a binary
            # `nvcc` built, so they are the emulation tier's device leg. A host
            # with no toolkit cannot analyze them, and the rest of the tier is
            # what it can run.
            if shutil.which("nvcc"):
                targets = ["//tests:sim_all"]
            else:
                targets = ["//tests:sim_host"]
                print("nanochat test: no CUDA toolkit, so the profiled target "
                      "set is //tests:sim_host (the emulation suites that "
                      "need no device compile). `--suite api` is the leg that "
                      "does.", file=sys.stderr)
        elif shutil.which("nvcc") or "cuda" in config_names:
            targets = ["//..."]
        else:
            # No toolkit, so `//...` cannot even be analyzed: it names the
            # device packages, whose targets need the vendor headers and the
            # `nvcc` host pass. The root `host_tests` suite is the same walk
            # minus those packages, so the default loop runs the tests this host
            # can build instead of failing before the first one.
            targets = ["//:host_tests"]
            print("nanochat test: no CUDA toolkit, so the default target set is "
                  "//:host_tests (the CPU suites). `//...` and a device config "
                  "need the toolkit.", file=sys.stderr)
    if gpu:
        profile, tag_filter = "t1-gpu", "gpu"
        run_under = f"{ENTRY} gpuq submit --profile={profile} --"
    else:
        profile, tag_filter = "t0-cpu", "-gpu"
        run_under = f"{SANDBOX} --profile={profile} --"
    # The three precisions share one Bazel output tree, so a build of one
    # replaces the other legs' artifacts. State the precision the caller asked
    # for, so a stale artifact fails with a named message instead of comparing
    # the wrong section and passing.
    precision_names = [name for name in config_names
                       if name in ("fp32", "bf16", "fp8")]
    if len(precision_names) > 1:
        die("test: name one precision config, not " + ", ".join(precision_names))
    arguments = [*targets, f"--test_tag_filters={tag_filter}",
                 f"--run_under={run_under}", "--spawn_strategy=local",
                 *configs]
    if precision_names:
        arguments.append(
            f"--test_env=NANOCHAT_EXPECT_PRECISION={precision_names[0]}")
    if device is not None:
        arguments.append(f"--test_env=NANOCHAT_PROFILE={device}")
    if gpu:
        # A GPU run selects the CUDA backend, so the shared workflow
        # (//src:model) links the kernels under test. One action at a time.
        arguments += ["--config=cuda", "--local_test_jobs=1"]
    return ["test", *arguments]


_NET_FLAG = "--net"


def _take_net_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    """Remove ``--net host|deny`` from an argument list."""
    net = None
    kept: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == _NET_FLAG:
            if index + 1 >= len(argv) or argv[index + 1] not in \
                    session.NET_MODES:
                die("--net needs host or deny")
            net = argv[index + 1]
            index += 2
        elif argument.startswith(f"{_NET_FLAG}="):
            value = argument.split("=", 1)[1]
            if value not in session.NET_MODES:
                die("--net needs host or deny")
            net = value
            index += 1
        else:
            kept.append(argument)
            index += 1
    return net, kept


def cmd_test(argv: list[str], ctx: Context) -> int:
    """Run the tests, inside the session slice when there is one.

    A ``--profile`` run answers as one declared GPU, so the device backend is
    compiled for that GPU first: the default build compiles the oldest
    supported architecture, and the instantiation a simulated run answers as
    would otherwise never be built on a host with no GPU. A host with no
    toolkit cannot analyze that build, so the step is skipped and the run says
    so; the profiled target set is the emulation suites that need no device
    compile.

    The build phase of a test run compiles, so it belongs in the same memory
    boundary as a build. The network stays on the host unless ``--net deny`` is
    named, because a denied run enters a fresh network namespace and the Bazel
    server then restarts on every invocation. Measured on 2026-11-11: a warm
    suite costs 0.6 s with the server alive and 21 s with a restart per run.
    """
    net, argv = _take_net_flag(argv)
    compile_argv = _device_compile_argv(argv)
    if compile_argv is None and _profile_of(argv) \
            and "--no-compile" not in argv and shutil.which("nvcc") is None:
        print("nanochat test: no CUDA toolkit, so the device compile is "
              "skipped; the device leg is what tools/image/ builds",
              file=sys.stderr)
    if compile_argv is not None:
        code = _bazel_in_boundary_or_host(compile_argv, ctx, net)
        if code != 0:
            return code
    return _bazel_in_boundary_or_host(_test_argv(argv), ctx, net)


def _bazel_in_boundary_or_host(bazel_argv: list[str], ctx: Context,
                               net: str | None) -> int:
    """Run one Bazel command in the session boundary, or on the host."""
    record = _active_session()
    if record is None:
        if net is not None:
            die("--net needs a session; run: tools/nanochat session start")
        return ctx.bazel(bazel_argv)
    if net is None:
        # A denied run starts the supervisor when none is up, so the session's
        # own network mode always applies. A degrade to the host network here
        # would announce a policy the run does not keep.
        net = record.get("net", session.NET_DENY)
    return _bazel_in_boundary(bazel_argv, record, ctx, net,
                              "the test build had no network")


def _profile_of(argv: list[str]) -> str | None:
    """The device named by ``--profile`` in a raw argument list."""
    for index, argument in enumerate(argv):
        if argument == "--profile" and index + 1 < len(argv):
            return argv[index + 1]
        if argument.startswith("--profile="):
            return argument.split("=", 1)[1]
    return None


def _device_compile_argv(argv: list[str]) -> list[str] | None:
    """The command that compiles the backend for a ``--profile`` device.

    ``None`` when no profile is named. The label links the whole device backend,
    so every kernel compiles for the declared architecture and precision, and a
    broken Hopper-only path fails here instead of on a GPU.
    """
    device = _profile_of(argv)
    if device is None or "--no-compile" in argv:
        return None
    if shutil.which("nvcc") is None:
        # The device packages need the vendor headers at *analysis*, so this
        # host cannot take the step at all; `_test_argv` narrows the profiled
        # target set for the same reason, and `cmd_test` says so.
        return None
    declaration = declared_devices()[device]
    arch = f"sm_{declaration['compute_major']}{declaration['compute_minor']}"
    precision = declaration.get("reference_precision", "fp32")
    return ["build", "--config=cuda",
            f"--@rules_cuda//cuda:archs={arch}",
            f"--define=precision={precision}", DEVICE_COMPILE]


def cmd_check(argv: list[str], ctx: Context) -> int:
    gpu = argv[:1] == ["--gpu"]
    if ctx.dry_run:
        ctx.bazel(_build_argv([]))
        ctx.bazel(_test_argv([]))
        if gpu:
            ctx.bazel(_test_argv(["--gpu"]))
        return 0
    children = [["build"], ["test"]]
    if gpu:
        children.append(["test", "--gpu"])
    for child in children:
        code = _run([str(ENTRY), *child]).returncode
        if code != 0:
            return code
    return 0


def cmd_lint(argv: list[str], ctx: Context) -> int:
    return lint.main(argv)


def cmd_shutdown(argv: list[str], ctx: Context) -> int:
    return exec_replace([find_bazel(), "shutdown"])


def cmd_prune(argv: list[str], ctx: Context) -> int:
    return prune.main(argv)


def cmd_image(argv: list[str], ctx: Context) -> int:
    """The device-build image: build it, report it, or run one command in it."""
    del ctx
    return image.main(argv)


def cmd_gpuq(argv: list[str], ctx: Context) -> int:
    return gpu_queue.main(argv)


def cmd_session(argv: list[str], ctx: Context) -> int:
    """The agent session scope: start, status, stop."""
    if not argv:
        die("session needs an action: start, status, or stop")
    action, rest = argv[0], argv[1:]
    if action == "start":
        return _session_start(rest, ctx)
    if action == "status":
        return _session_status(rest)
    if action == "stop":
        return _session_stop(rest)
    die(f"unknown session action '{action}' (try: start, status, stop)")
    raise AssertionError("unreachable")


def _parse_session_args(
        rest: list[str]) -> tuple[str, str, bool, str, list[str]]:
    """The ``--id``, ``--agent``, ``--json``, ``--net`` options and the command."""
    identifier, agent, net, as_json, architect = "", "", session.NET_DENY, False, False
    index = 0
    while index < len(rest):
        argument = rest[index]
        if argument == "--":
            index += 1
            break
        if argument in ("--id", "--agent", "--net"):
            if index + 1 >= len(rest) or not rest[index + 1]:
                die(f"{argument} needs a value")
            value = rest[index + 1]
            if argument == "--id":
                identifier = value
            elif argument == "--agent":
                agent = value
            else:
                if value not in session.NET_MODES:
                    die("--net needs host or deny")
                net = value
            index += 2
        elif argument.startswith("--id="):
            identifier = argument.split("=", 1)[1]
            index += 1
        elif argument.startswith("--agent="):
            agent = argument.split("=", 1)[1]
            index += 1
        elif argument.startswith("--net="):
            net = argument.split("=", 1)[1]
            if net not in session.NET_MODES:
                die("--net needs host or deny")
            index += 1
        elif argument == "--architect":
            architect = True
            index += 1
        elif argument == "--json":
            as_json = True
            index += 1
        else:
            die(f"unknown session option '{argument}'")
    return identifier, agent, as_json, net, architect, rest[index:]


def _session_name(identifier: str) -> str:
    """The session name: the option, or the worktree directory name."""
    try:
        if identifier:
            return session.normalize_id(identifier)
        return session.default_id(REPO_ROOT)
    except session.SessionError as error:
        die(str(error))
        raise AssertionError("unreachable")


def _session_start(rest: list[str], ctx: Context) -> int:
    """Write the record, then enter the slice with the command, if any."""
    identifier, agent, _, net, architect, command = _parse_session_args(rest)
    name = _session_name(identifier)
    if sandbox_backend() == "none":
        die("session needs cgroup v2; NANOCHAT_SANDBOX_BACKEND=none "
            "turns the session scope off")
    try:
        record = session.start_record(name, REPO_ROOT, agent=agent, net=net,
                                      architect=architect)
    except OSError as error:
        die(f"cannot write the session record: {error}")
    print(f"session: {record['id']} slice={record['slice']} net={record['net']}")
    print(f"session: root={record['root']}")
    if record["net"] == session.NET_DENY:
        ready = _start_supervisor(record, _profile_values(),
                                  architect=architect)
        print(f"session: supervisor pid={ready['pid']} "
              f"net_ns={ready.get('net_ns', '?')}")
        print("session: one namespace for the session, so a denied build "
              "reuses its server")
    if not command:
        print("session: a build in this worktree now runs inside the boundary")
        if record["net"] == session.NET_DENY:
            print("session: the build has no network; use `build --net host` "
                  "for a fetch")
        return 0
    if record["net"] == session.NET_DENY:
        code = 0
        try:
            with build_lock():
                code = session.run_via_supervisor(name, command, REPO_ROOT)
        except session.SessionError as failure:
            die(str(failure))
        return code
    return ctx.session_scope(name, command, net)


def _profile_values() -> dict:
    """The resource values of the session build profile."""
    try:
        profiles = sandbox.load_profiles()
        return sandbox.profile_values(profiles, session.BUILD_PROFILE)
    except (OSError, ValueError, sandbox.UnknownProfile) as failure:
        die(f"cannot read the build profile: {failure}")
        raise AssertionError("unreachable")


def _start_supervisor(record: dict, values: dict,
                      architect: bool = False) -> dict:
    """Start the session supervisor, or report why it did not start."""
    try:
        ready = session.start_supervisor(record["id"], values,
                                         record.get("net", session.NET_DENY),
                                         REPO_ROOT, architect)
    except session.SessionError as failure:
        die(str(failure))
        raise AssertionError("unreachable")
    if ready is None:
        die("the session supervisor did not start")
    return ready


def _session_status(rest: list[str]) -> int:
    """Report the record, the slice, and the build server placement."""
    identifier, _, as_json, _, _, _ = _parse_session_args(rest)
    name = _session_name(identifier)
    if session.read_record(name) is None:
        print(f"session: no record for '{name}' in {session.state_dir()}")
        print("session: run: tools/nanochat session start")
        return 1
    report = session.status(name)
    if as_json:
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0
    print(f"session: id={report['id']} state={report['state']} "
          f"net={report['net']}")
    print(f"session: slice={report['slice']}")
    if not report["cgroup"]:
        print("session: no command runs in the slice; a build creates it")
        return 0
    print(f"session: cgroup={report['cgroup']}")
    if report["supervisor"] == "up":
        print(f"session: supervisor pid={report['supervisor_pid']} "
              f"net_ns={report['net_ns']}")
        for path, claim in report["confinement"].items():
            print(f"session: confine {path} = {claim}")
    else:
        print("session: supervisor down; a build starts a fresh namespace")
    print(f"session: memory.current={report['memory_current']} "
          f"memory.max={report['memory_max']} "
          f"memory.peak={report['memory_peak']}")
    print(f"session: pids.current={report['pids_current']}")
    for scope in report["scopes"]:
        print(f"session: scope {scope['scope']} "
              f"memory.current={scope['memory_current']} "
              f"memory.max={scope['memory_max']} pids.max={scope['pids_max']}")
    print(f"session: bazel server {report['server']}")
    return 0


def _session_stop(rest: list[str]) -> int:
    """Stop the slice, which stops every command and server inside it."""
    identifier, _, _, _, _, _ = _parse_session_args(rest)
    name = _session_name(identifier)
    if session.read_record(name) is None:
        print(f"session: no record for '{name}' in {session.state_dir()}")
        return 1
    return session.stop(name)


def cmd_run(argv: list[str], ctx: Context) -> int:
    if not argv:
        die("run needs a profile")
    profile, rest = argv[0], argv[1:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if not rest:
        die(f"no command given; use: tools/nanochat run {profile} -- <cmd...>")
    if profile == DIRECT_PROFILE:
        return ctx.sandbox(profile, rest)
    return ctx.submit(profile, rest)


def _alias(profile: str):
    """A command that submits its argument list under one profile."""

    def command(argv: list[str], ctx: Context) -> int:
        rest = argv[1:] if argv[:1] == ["--"] else argv
        if not rest:
            die("no command given; use: tools/nanochat -- <cmd...>")
        return ctx.submit(profile, rest)

    return command


def _int(value: str, message: str) -> int:
    """Parse a base-10 integer, or report a command-line error."""
    try:
        return int(value, 10)
    except ValueError:
        die(message)
        raise AssertionError("unreachable")


def cmd_dist(argv: list[str], ctx: Context) -> int:
    nproc = 2
    device = ""
    device_given = False
    profile = "train"
    master = "127.0.0.1"
    port = 29500
    log_dir = ""
    as_json = False
    command: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument in ("--nproc-per-node", "--device", "--profile", "--master",
                        "--port", "--log-dir"):
            if index + 1 >= len(argv):
                die(f"dist: {argument} needs a value")
            value = argv[index + 1]
            if argument == "--nproc-per-node":
                nproc = _int(value, f"dist: --nproc-per-node needs a number, "
                                    f"not '{value}'")
            elif argument == "--device":
                device, device_given = value, True
            elif argument == "--profile":
                profile = value
            elif argument == "--master":
                master = value
            elif argument == "--port":
                port = _int(value, f"dist: --port needs a number, "
                                   f"not '{value}'")
            else:
                log_dir = value
            index += 2
        elif argument == "--architect":
            architect = True
            index += 1
        elif argument == "--json":
            as_json = True
            index += 1
        elif argument == "--":
            command = argv[index + 1:]
            break
        else:
            die(f"dist: unknown option {argument}")
    if not command:
        die("dist: no command given; use: tools/nanochat dist -- <cmd...>")
    if nproc < 1:
        die("dist: --nproc-per-node must be >= 1")
    if not device and os.environ.get("NANOCHAT_GPU_DEVICES"):
        pool = os.environ["NANOCHAT_GPU_DEVICES"].split(",")
        if len(pool) < nproc:
            die(f"dist: the worker assigned {len(pool)} device(s), need {nproc}")
        device = ",".join(pool[:nproc])
    if not device:
        device = ",".join(str(rank) for rank in range(nproc))
    devices = device.split(",")
    if len(devices) != nproc:
        die(f"dist: --device has {len(devices)} entries, need {nproc}")
    if not log_dir:
        log_dir = _tempdir("nanochat-dist.")
    os.makedirs(log_dir, exist_ok=True)

    # One queue job for the whole rank group. Kaggle has no queue, so skip
    # when the backend is `none` or the job is already queued.
    if not in_sandbox() and sandbox_backend() != "none":
        reexec = [str(ENTRY), "dist", "--nproc-per-node", str(nproc),
                  "--profile", profile, "--master", master,
                  "--port", str(port), "--log-dir", log_dir]
        if device_given:
            reexec += ["--device", device]
        if as_json:
            reexec.append("--json")
        return exec_replace([str(ENTRY), "gpuq", "submit", "--profile",
                             profile, "--", *reexec, "--", *command])

    # Inside a queued job the outer scope applies the budget and the affinity.
    launcher: list[str] = []
    if not os.environ.get("NANOCHAT_GPU_QUEUED"):
        launcher = [str(SANDBOX), "--profile", profile, "--"]

    start = time.monotonic()
    processes = []
    stdio_paths = []
    for rank in range(nproc):
        expanded = [value.replace("{rank}", str(rank)) for value in command]
        stdio = Path(log_dir) / f"rank{rank}.stdio.log"
        stdio_paths.append(str(stdio))
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = devices[rank]
        env["NANOCHAT_WORLD_SIZE"] = str(nproc)
        env["NANOCHAT_RANK"] = str(rank)
        env["NANOCHAT_LOCAL_RANK"] = str(rank)
        env["NANOCHAT_MASTER_ADDR"] = master
        env["NANOCHAT_MASTER_PORT"] = str(port)
        handle = open(stdio, "w", encoding="utf-8")
        processes.append(subprocess.Popen([*launcher, *expanded], env=env,
                                          stdout=handle, stderr=handle))
        # Rank 0 binds the rendezvous port; give it a moment before the peers
        # start so the connect does not race the bind.
        if rank == 0 and nproc > 1:
            time.sleep(0.5)

    codes = [process.wait() for process in processes]
    seconds = f"{time.monotonic() - start:.3f}"
    returncode = next((code for code in codes if code != 0), 0)

    if as_json:
        ranks = ",".join(
            json.dumps({"rank": rank, "returncode": codes[rank],
                        "stdio": stdio_paths[rank], "seconds": float(seconds)},
                       separators=(",", ":"))
            for rank in range(nproc))
        print(f'{{"ranks":[{ranks}]}}')
    else:
        for rank in range(nproc):
            print(f"dist: rank {rank} exit {codes[rank]} "
                  f"(stdio {stdio_paths[rank]})")
    return returncode


def cmd_client(argv: list[str], ctx: Context) -> int:
    device = ""
    device_given = False
    profile = "train"
    command: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument in ("--device", "--profile"):
            if index + 1 >= len(argv):
                die(f"client: {argument} needs a value")
            if argument == "--device":
                device, device_given = argv[index + 1], True
            else:
                profile = argv[index + 1]
            index += 2
        elif argument.startswith("--device="):
            device, device_given = argument[len("--device="):], True
            index += 1
        elif argument.startswith("--profile="):
            profile = argument[len("--profile="):]
            index += 1
        elif argument == "--":
            command = argv[index + 1:]
            break
        else:
            die(f"client: unknown option {argument}")
    if not command:
        die("client: no command given; use: tools/nanochat client -- <cmd...>")
    if not device:
        if os.environ.get("NANOCHAT_GPU_DEVICES"):
            device = os.environ["NANOCHAT_GPU_DEVICES"]
        elif shutil.which("nvidia-smi"):
            device = _nvidia_smi_indices()
        else:
            device = "0"
    # One queue job for the whole device set. The worker owns the devices, so
    # the client does not name one.
    if not in_sandbox() and sandbox_backend() != "none":
        reexec = [str(ENTRY), "client", "--profile", profile]
        if device_given:
            reexec += ["--device", device]
        return exec_replace([str(ENTRY), "gpuq", "submit", "--profile",
                             profile, "--", *reexec, "--", *command])
    if os.environ.get("NANOCHAT_GPU_QUEUED"):
        return exec_replace(command)
    return ctx.sandbox(profile, command)


def _nvidia_smi_indices() -> str:
    output = _run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                  capture_output=True, text=True).stdout
    indices = ",".join(line.strip() for line in output.splitlines()
                       if line.strip())
    return indices or "0"


#: One named benchmark: the label, the binary under ``bazel-bin``, the build
#: inputs its target needs, and the GPU it needs. The name is the one
#: ``tools/modal/app.py`` spells in ``GPU_JOBS``, so a local run and a Modal run
#: name a benchmark one way.
@dataclass(frozen=True)
class Benchmark:
    label: str
    binary: str
    #: The precision the target links its arm at, or ``None`` for the session's
    #: own. The attention and GEMM arms are bf16-only sources.
    precision: str | None = None
    #: The architecture the build needs, or ``None`` for the session's own.
    arch: str | None = None
    #: The GPU the rows need, in words, for the message a skip prints.
    gpu: str = "any CUDA GPU"


#: The benchmarks ``tools/nanochat bench`` can name. One entry per binary, and
#: the build inputs of an entry are the ones its target refuses to be built
#: without, so the command is the one place a reader has to name them.
BENCHMARKS = {
    "attention_bench": Benchmark(
        "//backends/cuda/kernels:attention_benchmark",
        "backends/cuda/kernels/attention_benchmark",
        precision="bf16", arch="sm_90",
        gpu="a Hopper GPU: the tile is sm_90a code"),
    "muon_bench": Benchmark(
        "//backends/cuda/kernels:muon_benchmark",
        "backends/cuda/kernels/muon_benchmark"),
    "rms_norm_bench": Benchmark(
        "//backends/cuda/kernels:rms_norm_benchmark",
        "backends/cuda/kernels/rms_norm_benchmark"),
    "grad_norm_bench": Benchmark(
        "//backends/cuda/kernels:grad_norm_benchmark",
        "backends/cuda/kernels/grad_norm_benchmark"),
    "pointwise_bench": Benchmark(
        "//backends/cuda/kernels:pointwise_benchmark",
        "backends/cuda/kernels/pointwise_benchmark"),
    "gemm_bench": Benchmark(
        "//backends/cuda/gemm:gemm_benchmark",
        "backends/cuda/gemm/gemm_benchmark",
        precision="bf16", arch="sm_90", gpu="a GPU with a warpgroup product"),
    "qk_prep_bench": Benchmark(
        "//dev/kernels:qk_prep_bench", "dev/kernels/qk_prep_bench"),
    "step_passes_bench": Benchmark(
        "//dev/kernels:step_passes_bench", "dev/kernels/step_passes_bench"),
    "fp8_bench": Benchmark(
        "//dev/kernels:fp8_linear_bench", "dev/kernels/fp8_linear_bench",
        precision="fp8", arch="sm_90", gpu="a GPU with fp8 tensor cores"),
    # The name is the app's job name; the binary keeps its own file name.
    # `//tools/modal:modal_app_test` refuses a name the app does not hold.
    "decode_bench": Benchmark(
        "//dev/kernels:decode_fused_bench", "dev/kernels/decode_fused_bench"),
}


def _bench_build_argv(name: str, entry: Benchmark) -> list[str]:
    """The ``build`` argument list of one named benchmark."""
    from . import _build  # noqa: PLC0415 - the build path only

    options = _build.BuildOptions.resolve(
        backend="cuda", precision=entry.precision, arch=entry.arch)
    command = _build._build_command(ENTRY, options, (entry.label,))
    del name
    # ``command`` is [`tools/nanochat`, `build`, ...], and the entry point wants
    # the Bazel arguments alone.
    return command[2:]


def _bench_run(name: str, entry: Benchmark, argv: list[str], ctx: Context,
               replace: bool) -> int:
    """Build one named benchmark, then submit it to the queue.

    ``replace`` hands the process to the queue for a single run. A run that
    states several benchmarks keeps the process, because it has to come back for
    the next one and for the merge.
    """
    code = ctx.bazel(_bench_build_argv(name, entry))
    if ctx.dry_run:
        return code
    if code != 0:
        return code
    binary = BAZEL_BIN / entry.binary
    submit = [str(ENTRY), "gpuq", "submit", "--profile", "t3-bench", "--",
              str(binary), *argv]
    if replace:
        return exec_replace(submit)
    return _run(submit).returncode


def _bench_names() -> str:
    return " ".join(sorted(BENCHMARKS))


def cmd_bench(argv: list[str], ctx: Context) -> int:
    """Run one named benchmark, every named benchmark, or a bare binary.

    ``bench -- <binary> ...`` is the pass-through: the binary runs under the
    ``t3-bench`` profile, and the caller names it. ``bench <name>`` builds the
    label the entry states with the inputs its target needs, so the architecture
    and the precision of a bf16-only or sm_90a-only arm are not a reader's
    problem. ``bench all`` runs every entry the GPU can take and says why it
    skipped the others.

    ``--out DIR`` writes one document per binary, and ``--merge PATH`` writes one
    document whose rows name their source. A merge refuses two documents that
    disagree on the GPU or the precision, because a merged document states one
    device and half its rows would not have run on it.
    """
    out_dir = ""
    merge_path = ""
    kept: list[str] = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument in ("--out", "--merge") and index + 1 < len(argv):
            if argument == "--out":
                out_dir = argv[index + 1]
            else:
                merge_path = argv[index + 1]
            index += 2
        elif argument.startswith("--out="):
            out_dir, index = argument.split("=", 1)[1], index + 1
        elif argument.startswith("--merge="):
            merge_path, index = argument.split("=", 1)[1], index + 1
        elif argument == "--":
            # A pass-through run keeps everything after the separator.
            kept += argv[index:]
            index = len(argv)
        else:
            kept.append(argument)
            index += 1

    if kept[:1] == ["--"]:
        # The pass-through form: the caller names the binary.
        return exec_replace([str(ENTRY), "gpuq", "submit", "--profile",
                             "t3-bench", "--", *kept[1:]])

    if not kept:
        die(f"bench: name a benchmark ({_bench_names()}), `all`, or `-- "
            f"<binary> ...`")
    named = kept[0]
    own = kept[1:]
    if named == "all":
        wanted = list(BENCHMARKS)
    elif named in BENCHMARKS:
        wanted = [named]
    else:
        die(f"bench: unknown benchmark '{named}' ({_bench_names()})")

    documents: list[tuple[str, str]] = []
    for name in wanted:
        entry = BENCHMARKS[name]
        run_argv = list(own)
        if out_dir:
            import os  # noqa: PLC0415 - a path operation, not a session one
            os.makedirs(out_dir, exist_ok=True)
            run_argv = ["--json", "--out", f"{out_dir}/{name}.json", *run_argv]
            documents.append((name, f"{out_dir}/{name}.json"))
        replace = len(wanted) == 1 and not merge_path and not out_dir
        code = _bench_run(name, entry, run_argv, ctx, replace)
        if code != 0:
            if len(wanted) == 1:
                return code
            print(f"bench: {name} failed with status {code}", file=sys.stderr)
    if merge_path and documents:
        return _bench_merge(documents, merge_path)
    return 0


def _bench_merge(documents: list[tuple[str, str]], out_path: str) -> int:
    """Merge per-binary documents into one, with the source in every row name.

    The four identity keys are shared by design, so one document cannot tell two
    arms apart by identity alone. The merge therefore prefixes the row name with
    the binary that measured it, and a reader joins on the prefix. A document
    that disagrees with another on the GPU, the precision, or a stated
    denominator is refused instead of merged.
    """
    reports = []
    for name, path in documents:
        try:
            with open(path, encoding="utf-8") as handle:
                report = json.load(handle)
        except (OSError, ValueError) as failure:
            die(f"bench: cannot read {path}: {failure}")
        reports.append((name, report))
    if not reports:
        return 0

    def field(key: str) -> str | float | None:
        values = {round(float(report[key]), 3) if isinstance(report.get(key),
                                                          float)
                  else report.get(key) for _, report in reports
                  if report.get(key) is not None}
        if len(values) > 1:
            die(f"bench: the documents disagree on {key}: "
                f"{sorted(str(value) for value in values)}")
        return next(iter(values)) if values else None

    merged: dict = {"schema": reports[0][1].get("schema",
                                                "nanochat.bench.v3")}
    for key in ("device", "precision", "peak_flops", "peak_bandwidth"):
        value = field(key)
        if value is not None:
            merged[key] = value
    rows = []
    sources = []
    for name, report in reports:
        sources.append(name)
        for row in report.get("rows", []):
            copy = dict(row)
            copy["name"] = f"{name}:{row.get('name', '')}"
            rows.append(copy)
    merged["rows"] = rows
    merged["sources"] = sources
    try:
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, indent=1, sort_keys=False)
            handle.write("\n")
    except OSError as failure:
        die(f"bench: cannot write {out_path}: {failure}")
    print(f"bench: {len(rows)} row(s) from {len(sources)} document(s) "
          f"in {out_path}")
    return 0


def cmd_profile(argv: list[str], ctx: Context) -> int:
    code = ctx.bazel(["build", "//backends/cuda/kernels:attention_benchmark"])
    if ctx.dry_run:
        return code
    if code != 0:
        return code
    binary = BAZEL_BIN / "backends" / "cuda" / "kernels" / "attention_benchmark"
    return exec_replace([str(ENTRY), "gpuq", "submit", "--profile", "t3-bench",
                         "--", str(binary), *argv])


def cmd_roofline(argv: list[str], ctx: Context) -> int:
    code = ctx.bazel(["build", "//src:nanochat_cli"])
    if code != 0:
        return code
    binary = BAZEL_BIN / "src" / "nanochat_cli"
    return exec_replace([str(SANDBOX), "--profile", "t0-cpu", "--",
                         str(binary), "roofline", *argv])


def cmd_attain(argv: list[str], ctx: Context) -> int:
    """Join a bound with a measurement.

    The record is derived, not transcribed: the two reports the model and the
    benchmark already write carry the identity keys a join needs, so this
    command is the only place that puts them side by side.
    """
    from . import attain

    del ctx  # A join is arithmetic over two files; it needs no build.
    return attain.main(argv)


def cmd_devices(argv: list[str], ctx: Context) -> int:
    """Print the declared device names."""
    del ctx
    names = declared_device_names()
    if argv[:1] == ["--json"]:
        print(json.dumps({"devices": names}))
    else:
        print("\n".join(names))
    return 0


def _tempdir(prefix: str) -> str:
    import tempfile
    return tempfile.mkdtemp(prefix=prefix, dir="/tmp")


def cmd_pgo(argv: list[str], ctx: Context) -> int:
    """The profile-guided loop.

    The loop is Python and the host tool is Python, so the command forwards to
    the module instead of starting a process. The Modal SDK is the one thing the
    loop needs that this tool does not, and ``NANOCHAT_MODAL`` names its
    executable when the host keeps it outside ``PATH``.
    """
    from . import pgo
    return pgo.main(argv)


def cmd_doctor(argv: list[str], ctx: Context) -> int:
    as_json = "--json" in argv
    strict = "--strict" in argv
    fix_plan = "--fix-plan" in argv
    values = _doctor_values()
    if as_json:
        print(json.dumps({key: values[key] for key in DOCTOR_KEYS}))
        return 1 if strict and _prerequisite_failures(values) else 0
    _print_doctor(values)
    if fix_plan:
        _print_fix_plan(values)
    if strict and not _prerequisite_failures(values):
        return 0
    if strict:
        return 1
    return 0


def _prerequisite_failures(values: dict) -> list[str]:
    """The names of the pinned entries this host does not satisfy."""
    rows = values.get("prerequisites")
    if not isinstance(rows, dict) or "error" in rows:
        return ["the host bootstrap reported no rows"]
    return [name for name, row in rows.items()
            if row.get("status") != "ok"]


def _prerequisites() -> dict:
    """The four host pins, as the bootstrap reports them.

    The bootstrap owns the pin file and the comparison, so this probe runs it
    instead of reading the file a second time. A missing script, an unreadable
    file, or a report that is not JSON yields one `error` row, so the reason
    travels instead of the command failing.
    """
    interpreter = sys.executable or shutil.which("python3") or "python3"
    if not BOOTSTRAP.is_file():
        return {"error": f"{BOOTSTRAP} is absent, so no pin is readable"}
    result = _run([interpreter, str(BOOTSTRAP), "check", "--json"],
                  capture_output=True, text=True)
    try:
        rows = json.loads(result.stdout)
    except ValueError:
        message = (result.stderr or result.stdout).strip().splitlines()
        return {"error": message[0] if message else "no report"}
    return rows if isinstance(rows, dict) else {"error": "no report"}


def _doctor_values() -> dict:
    """Collect the environment report. Every field is a string or an object."""
    revision = branch = ""
    if _run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True).returncode == 0:
        revision = _capture(["git", "-C", str(REPO_ROOT), "rev-parse",
                             "--short", "HEAD"])
        branch = _capture(["git", "-C", str(REPO_ROOT), "branch",
                           "--show-current"])
    if shutil.which("nvcc"):
        found = re.search(r"release [0-9.]*",
                          _run(["nvcc", "--version"],
                               capture_output=True, text=True).stdout)
        nvcc = found.group(0) if found else ""
    else:
        nvcc = "NOT FOUND"
    bazel = ""
    if shutil.which("bazelisk"):
        bazel = _run(["bazelisk", "version"], capture_output=True,
                     text=True).stdout.splitlines()[:1]
        bazel = bazel[0] if bazel else ""
    if shutil.which("nvidia-smi"):
        gpu = _run(["nvidia-smi", "--query-gpu=name,driver_version,"
                    "memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader"], capture_output=True,
                   text=True).stdout.splitlines()[:1]
        gpu = gpu[0] if gpu else ""
        gpu_procs = _run(["nvidia-smi", "--query-compute-apps=pid,"
                          "process_name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.splitlines()
        gpu_procs = "; ".join(line.strip() for line in gpu_procs
                              if line.strip())
    else:
        gpu, gpu_procs = "nvidia-smi NOT FOUND", ""
    sandbox = " ".join(_run(
        ["systemctl", "--user", "show", "nanochat.slice", "-p",
         "MemoryCurrent", "-p", "MemoryMax", "-p", "CPUQuotaPerSecUSec"],
        capture_output=True, text=True).stdout.splitlines())
    sim = os.environ.get("NANOCHAT_PROFILE", "unset")
    if os.environ.get("NANOCHAT_SANDBOX_BACKEND"):
        backend = os.environ["NANOCHAT_SANDBOX_BACKEND"]
    elif _run(["systemd-run", "--user", "--scope", "--quiet", "true"],
              capture_output=True).returncode == 0:
        backend = "systemd"
    else:
        backend = "none (systemd unavailable)"
    return {
        "repo": str(REPO_ROOT),
        "revision": revision,
        "branch": branch,
        "nvcc": nvcc,
        "bazel": bazel,
        "gpu": gpu,
        "gpu_procs": gpu_procs,
        "sandbox": sandbox,
        "sandbox_backend": backend,
        "gpu_queue": _queue_status(),
        "sim": sim,
        "plan": _plan_status(),
        "prerequisites": _prerequisites(),
        "cc": _compiler_status(),
    }


def _compiler_status() -> str:
    """The compiler Bazel will use, and where that answer came from."""
    cc, cxx, source = compiler_choice()
    tools = " + ".join(tool for tool in (cc, cxx) if tool) or "NOT FOUND"
    line = f"{tools} ({source})"
    # The pin is a requirement of the device compile and of the emulation
    # engine's link, and neither says so when it fails. State the gap here,
    # where a reader looks first.
    if (source == "the probe" and not shutil.which(DEVICE_COMPILER)
            and shutil.which("nvcc")):
        line += (f", and {DEVICE_COMPILER} is absent while nvcc is present: "
                 "the device compile refuses another host compiler")
    return line


def _plan_status() -> dict:
    """The device-and-graph plan for the probe spec, or why there is none.

    `//src/spec:plan_main` prints the plan that `nanochat::BuildPlan` resolves for
    `DOCTOR_PLAN_SPEC` and `DOCTOR_PLAN_GRAPH` (section 9.1 rule 3). The plan
    is pure, so the probe needs no device, no checkpoint, and no tokenizer.

    Non-fatal by design: `doctor` runs on a partial build, so a binary that is
    not built or a spec that is not readable reports the reason instead of
    failing the command. `available` is false in that case and `reason` says
    why; the rest of the object keeps its shape so a reader never has to guess
    which keys exist.

    The probe inherits the environment, so `NANOCHAT_PROFILE` makes it
    resolve against the simulated device, the same reading the ``sim`` key
    reports.
    """
    plan = {
        "available": False,
        "reason": "",
        "ok": False,
        "spec": DOCTOR_PLAN_SPEC,
        "graph": DOCTOR_PLAN_GRAPH,
        "device_index": 0,
        "choices": [],
        "gaps": [],
        "why_not": "",
    }
    binary = BAZEL_BIN / "src" / "plan_main"
    if not binary.exists():
        plan["reason"] = (f"{binary} is not built; "
                          "run: tools/nanochat build //src/spec:plan_main")
        return plan
    # The working directory is the repository root so the binary finds
    # `models/<name>/spec.json` relative to it; a plan is rejected with exit 1
    # and still prints JSON, so only an unparseable report means "unavailable".
    try:
        result = _run([str(binary), f"--spec={DOCTOR_PLAN_SPEC}",
                       f"--graph={DOCTOR_PLAN_GRAPH}", "--json"],
                      capture_output=True, text=True, cwd=str(REPO_ROOT))
    except OSError as error:
        plan["reason"] = f"plan probe could not run {binary}: {error}"
        return plan
    try:
        payload = json.loads(result.stdout or "")
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        detail = " ".join(result.stderr.split())
        plan["reason"] = (f"plan probe failed: {detail}" if detail else
                          f"plan probe exited {result.returncode} "
                          "without a report")
        return plan
    device_index = payload.get("device_index")
    plan.update({
        "available": True,
        "ok": bool(payload.get("ok")),
        "spec": str(payload.get("spec") or DOCTOR_PLAN_SPEC),
        "graph": str(payload.get("graph") or DOCTOR_PLAN_GRAPH),
        "device_index": device_index if isinstance(device_index, int) else 0,
        "choices": _plan_choices(payload.get("choices")),
        "gaps": _plan_gaps(payload.get("gaps")),
        "why_not": str(payload.get("why_not") or ""),
    })
    return plan


def _plan_choices(choices) -> list[dict]:
    """The plan's per-composition decisions, with a fixed shape per entry."""
    out = []
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        declined = []
        for entry in choice.get("declined") or []:
            if not isinstance(entry, dict):
                continue
            declined.append({
                "implementation": str(entry.get("implementation") or ""),
                "reason": str(entry.get("reason") or ""),
            })
        out.append({"composition": str(choice.get("composition") or ""),
                    "implementation": str(choice.get("implementation") or ""),
                    "fused": bool(choice.get("fused")),
                    "declined": declined})
    return out


def _plan_gaps(gaps) -> list[dict]:
    """The compositions the plan could not place, and why."""
    out = []
    for gap in gaps if isinstance(gaps, list) else []:
        if not isinstance(gap, dict):
            continue
        out.append({"composition": str(gap.get("composition") or ""),
                    "reason": str(gap.get("reason") or "")})
    return out


def _queue_status() -> dict:
    """The queue status object, or an empty object when the query fails."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), \
                contextlib.redirect_stderr(io.StringIO()):
            gpu_queue.main(["status", "--json"])
    except SystemExit:
        return {}
    try:
        payload = json.loads(buffer.getvalue() or "{}")
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _print_prerequisites(rows) -> None:
    """The four host pins, one line each."""
    if not isinstance(rows, dict) or not rows:
        return
    if "error" in rows:
        print(f"prerequisites: {rows['error']}")
        return
    print("prerequisites:")
    for name, row in rows.items():
        status = row.get("status", "")
        found = row.get("found", "")
        if status == "ok":
            detail = found or "present"
        else:
            detail = f"{found or 'absent'} (pin {row.get('pin', '')})"
        print(f"  {status:<9} {name:<16} {detail}")


def _print_fix_plan(values: dict) -> None:
    """The bootstrap command, and the step each missing entry needs."""
    rows = values.get("prerequisites")
    print("fix plan:")
    print(f"  {BOOTSTRAP_INSTALL}")
    if not isinstance(rows, dict) or "error" in rows:
        return
    for name, row in rows.items():
        if row.get("status") == "ok":
            continue
        step = row.get("command") or row.get("host") or ""
        if not step:
            continue
        print(f"  {name} {row.get('pin', '')}".rstrip())
        print(f"    {step}")


def _print_doctor(values: dict) -> None:
    print("nanochat.cpp doctor")
    print("====================")
    print(f"repo:      {values['repo']}")
    if values["revision"]:
        print(f"revision:  {values['revision']} "
              f"({values['branch'] or 'detached'})")
    print(f"nvcc:      {values['nvcc']}")
    if values["bazel"]:
        print(f"bazel:     {values['bazel']}")
    print(f"gpu:       {values['gpu']}")
    if values["gpu_procs"]:
        print(f"gpu procs: {values['gpu_procs']}")
    if values["sandbox"]:
        print(f"sandbox:   {values['sandbox']}")
    print(f"sandbox backend: {values['sandbox_backend']}")
    print(f"compiler:  {values['cc']}")
    print(f"sim profile: {values['sim']}")
    _print_prerequisites(values["prerequisites"])
    queue = values["gpu_queue"]
    if queue.get("alive"):
        print(f"gpu queue: worker {queue.get('worker_id', '')} "
              f"devices {queue.get('devices', '')} "
              f"queued {queue.get('queued', 0)} "
              f"running {queue.get('running_job') or '-'}")
    else:
        print("gpu queue: idle (no worker)")
    if queue:
        print(f"gpu logs:  {queue.get('log_files', 0)} files, "
              f"{queue.get('log_bytes', 0)} bytes")
    _print_plan(values["plan"])
    for log in ("/tmp/nanochat-gpu.log", "/tmp/nanochat-sandbox.log"):
        if not os.path.isfile(log):
            continue
        print(f"--- tail {log} ---")
        for line in _tail(log, 5):
            print(line)
    for binary in (BAZEL_BIN / "src" / "nanochat_cli",
                   BAZEL_BIN / "backends" / "cuda" / "kernels"
                   / "attention_benchmark"):
        if not binary.exists():
            continue
        stamp = time.strftime("%Y-%m-%d %H:%M",
                              time.localtime(binary.stat().st_mtime))
        print(f"built:     {binary} ({stamp})")


def _print_plan(plan: dict) -> None:
    """The plan section: the probe, the resolution, then one line per piece.

    It reads like `//src/spec:plan_main`'s own text report, so a user who runs the
    binary by hand sees the same sentences `doctor` prints.
    """
    if not plan["available"]:
        print(f"plan:      unavailable ({plan['reason']})")
        return
    print(f"plan:      {plan['spec']}, graph {plan['graph']}, "
          f"device {plan['device_index']}: "
          f"{'ok' if plan['ok'] else 'rejected'}")
    if not plan["ok"]:
        # The rejection message already names the missing bits and the
        # consequence, so it is printed as the binary wrote it.
        if plan["why_not"]:
            print(plan["why_not"].rstrip())
        for gap in plan["gaps"]:
            print(f"           gap {gap['composition']}: {gap['reason']}")
        return
    for choice in plan["choices"]:
        fused = " (fused)" if choice["fused"] else ""
        print(f"           {choice['composition']}: "
              f"{choice['implementation']}{fused}")
        for declined in choice["declined"]:
            print(f"             declined {declined['implementation']}: "
                  f"{declined['reason']}")


def _tail(path: str, count: int) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [line.rstrip("\n") for line in handle.readlines()[-count:]]


def declared_devices() -> dict:
    """The accelerator declarations, read from `backends/*/caps.json`.

    The declaration is the one source of the device set: a simulated run, a
    roofline report, and a benchmark all name a device this mapping holds.
    Reading it here keeps the command line from carrying a second copy that
    drifts from the declarations, which is what a hard-coded tuple did.
    The mapping keeps the file order, so the `devices` report is stable.
    """
    import json
    found: dict = {}
    for path in sorted(REPO_ROOT.glob("backends/*/caps.json")):
        try:
            with open(path, encoding="utf-8") as handle:
                body = json.load(handle)
        except (OSError, ValueError):
            continue
        for device in body.get("devices", []):
            name = device.get("name")
            if isinstance(name, str) and name and device.get("is_device"):
                found[name] = device
    return found


def declared_device_names() -> list[str]:
    """The device names the tree declares, in declaration order."""
    return list(declared_devices())


#: The label that compiles every device source of the backend for one
#: architecture and precision. It links the backend, so every kernel compiles.
DEVICE_COMPILE = "//backends/cuda:device_compile"


def cmd_gpu(argv: list[str], ctx: Context) -> int:
    if in_sandbox():
        profile = "t1-gpu"
        rest = list(argv)
        while rest:
            argument = rest[0]
            if argument == "--profile":
                if len(rest) < 2:
                    die("--profile needs a name")
                profile, rest = rest[1], rest[2:]
            elif argument.startswith("--profile="):
                profile, rest = argument.split("=", 1)[1], rest[1:]
            elif argument == "--":
                rest = rest[1:]
                break
            else:
                break
        if not rest:
            die("gpu: no command given")
        if os.environ.get("NANOCHAT_GPU_QUEUED"):
            return exec_replace(rest)
        return ctx.sandbox(profile, rest)
    return exec_replace([str(ENTRY), "gpuq", "submit", *argv])


#: The handler for every ``_entry`` row, in the table order. The keys must
#: equal `_entry.names()`; `python/tests/contract_test.py` compares them.
COMMANDS = {
    "build": cmd_build,
    "test": cmd_test,
    "check": cmd_check,
    "lint": cmd_lint,
    "shutdown": cmd_shutdown,
    "prune": cmd_prune,
    "image": cmd_image,
    "gpuq": cmd_gpuq,
    "session": cmd_session,
    "run": cmd_run,
    "dist": cmd_dist,
    "client": cmd_client,
    "train": _alias("train"),
    "rl": _alias("train"),
    "eval": _alias("eval"),
    "bench": cmd_bench,
    "profile": cmd_profile,
    "roofline": cmd_roofline,
    "attain": cmd_attain,
    "devices": cmd_devices,
    "pgo": cmd_pgo,
    "doctor": cmd_doctor,
    "verify": _alias("t2-parity"),
    "gpu": cmd_gpu,
    "help": cmd_help,
}


def _split_dry_run(argv: list[str]) -> tuple[bool, list[str]]:
    """Remove ``--dry-run`` up to the first ``--`` and report whether it ran."""
    dry_run = False
    kept: list[str] = []
    seen_separator = False
    for argument in argv:
        if seen_separator:
            kept.append(argument)
            continue
        if argument == "--dry-run":
            dry_run = True
        elif argument == "--":
            seen_separator = True
            kept.append(argument)
        else:
            kept.append(argument)
    return dry_run, kept


def main(argv: list[str] | None = None) -> int:
    """Run one command and report a command-line error as exit code 2."""
    try:
        return _dispatch(argv)
    except Failure as error:
        sys.stderr.write(f"nanochat: {error}\n")
        return 2


def _dispatch(argv: list[str] | None) -> int:
    """Split the flags, resolve the command, and run it."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    dry_run, kept = _split_dry_run(arguments)
    if not kept:
        sys.stdout.write(_entry.usage())
        return 2
    command, rest = kept[0], kept[1:]
    if command in ("-h", "--help"):
        command, rest = "help", []
    handler = COMMANDS.get(command)
    if handler is None:
        die(f"unknown command '{command}' (try: tools/nanochat help)")
    ctx = Context(dry_run=dry_run)
    if dry_run:
        if command not in DRY_RUN_COMMANDS:
            die("--dry-run covers build, test, check, run, and simulate")
        # A nested invocation (from `check`) prints only its external commands.
        nested = os.environ.get("NANOCHAT_PLAN_NESTED") == "1"
        if not nested:
            ctx.plan("argv", command, *rest)
    return handler(rest, ctx)


if __name__ == "__main__":
    sys.exit(main())
