"""The command table for the host tool.

This module is the single source of truth for the ``tools/nanochat`` command
list and for its help text. ``python/nanochat_cpp/cli.py`` renders the usage
block from :func:`usage` and validates the requested command against
:func:`names`, and :mod:`nanochat_cpp.toolchain` exposes one function per row.
A new subcommand is one row.

The module imports only the Python standard library.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

__all__ = ["Command", "COMMANDS", "command", "names", "usage"]


@dataclasses.dataclass(frozen=True)
class Command:
    """One ``tools/nanochat`` subcommand.

    ``help_lines`` holds the exact lines that the usage block shows for the
    command, including the aligned summary. ``alias`` marks a convenience alias
    of ``run``; the profile is in the handler.
    """

    name: str
    help_lines: tuple[str, ...]
    alias: bool = False


#: The command list, in help order. This tuple is the single source of truth.
COMMANDS = (
    Command("build", (
        "  build [--backend B] [targets...]",
        "                             build one backend product: cpu (default),",
        "                             cuda, or cudasim; --all builds every target;",
        "                             [targets...] replaces the product",
    )),
    Command("test", (
        "  test [--gpu] [--profile NAME] [--suite S] [--config NAME] [targets...]",
        "                             run tests; every test is sandboxed per action,",
        "                             and every GPU action is submitted to the queue",
        "                             `--profile NAME` runs the suites as one",
        "                             `--no-compile` skips the device compile",
        "                             that a profiled run performs first",
        "                             declared device (backends/*/caps.json): it",
        "                             compiles the device backend for that GPU,",
        "                             then selects the reference engine and",
        "                             passes the profile. Suites: api correctness",
        "                             device fp8 gemm graph host kernel profile all",
        "                             (default all, as //tests:sim_all; a host with",
        "                             no toolkit states //tests:sim_host, which is",
        "                             that suite minus the device leg). `graph` is",
        "                             the model on the emulated backend, and it needs",
        "                             `--config=cudasim` with `--config=sim`. A",
        "                             host with no CUDA toolkit runs `//:host_tests`",
        "                             by default, because `//...` cannot be analyzed.",
    )),
    Command("check", (
        "  check [--gpu]              build, then CPU tests (and GPU tests with --gpu)",
    )),
    Command("lint", (
        "  lint [file...]             style gate: clang-format + the text checks",
    )),
    Command("shutdown", (
        "  shutdown                   stop this workspace's Bazel server now",
    )),
    Command("prune", (
        "  prune [--apply] [--worktree DIR]",
        "                             reap orphaned Bazel output bases (dry run by",
        "                             default)",
    )),
    Command("image", (
        "  image <action> [opts]      the device-build image: build, status, run;",
        "                             `run -- <cmd...>` mounts the checkout, the",
        "                             Bazel home, and the build lock, and runs as",
        "                             you, so only the toolchain is the image's;",
        "                             --profile NAME sets the container's limits",
        "                             (default build), --net host|deny its network,",
        "                             and --print prints the command",
    )),
    Command("gpuq", (
        "  gpuq <action> [opts]       the GPU job queue: submit, list, status, wait,",
        "                             logs, cancel, start, stop, prune",
    )),
    Command("session", (
        "  session <action> [opts]    the agent session scope: start, status, stop;",
        "                             options: --id NAME --net host|deny",
        "                             --agent NAME --architect; a build in a",
        "                             session worktree runs inside the boundary",
    )),
    Command("run", (
        "  run <profile> -- <cmd...>  run a command under a sandbox profile; a GPU",
        "                             profile is submitted to the queue",
    )),
    Command("dist", (
        "  dist [opts] -- <cmd...>    one process per rank; one queue job for the",
        "                             group; sets the NANOCHAT_* rank variables and",
        "                             expands a `{rank}` token in the command",
    )),
    Command("client", (
        "  client [opts] -- <cmd...>  one client process; one queue job for the full",
        "                             device set; the client sees all local devices as",
        "                             one mesh",
    )),
    Command("train", (
        "  train -- <cmd...>          alias for: run train -- <cmd...>",
    ), alias=True),
    Command("rl", (
        "  rl    -- <cmd...>          alias for: run train -- <cmd...>",
    ), alias=True),
    Command("eval", (
        "  eval  -- <cmd...>          alias for: run eval  -- <cmd...>",
    ), alias=True),
    Command("bench", (
        "  bench <name>|<all>|-- <cmd...>",
        "                             build and run a named benchmark in the",
        "                             queue; `all` runs every one the GPU takes;",
        "                             `-- <cmd...>` runs a binary the caller",
        "                             names. --out DIR keeps one document per",
        "                             binary, --merge PATH joins them",
    )),
    Command("profile", (
        "  profile [opts]             build + run the attention benchmark in the queue",
    )),
    Command("roofline", (
        "  roofline [opts]            build + run the performance model (roofline bound)",
        "                             CPU only, no GPU queue",
    )),
    Command("attain", (
        "  attain --bench FILE --roofline FILE [--json|--markdown]",
        "                             join a bound with a measurement",
    )),
    Command("devices", (
        "  devices [--json]           list the declared device names",
        "                             (backends/*/caps.json)",
    )),
    Command("pgo", (
        "  pgo <action> [opts]        the profile-guided optimization loop:",
        "                             measure, trace, analyze, compare, status",
    )),
    Command("doctor", (
        "  doctor [--json]            print environment, device, sandbox, and queue state",
    )),
    Command("verify", (
        "  verify -- <cmd...>         alias for: run t2-parity -- <cmd...>",
    ), alias=True),
    Command("gpu", (
        "  gpu [--profile P] -- <cmd> submit one job to the GPU queue",
    )),
    Command("help", (
        "  help                       this message",
    )),
)

#: The usage header and the trailing profile lines.
_HEADER = "tools/nanochat <command> [args...]"

#: The profile file the launcher reads, resolved from this module so that a run
#: from any working directory names the same file. It sits outside the import
#: package, so a run whose tree does not carry it states no profile list rather
#: than failing to print the help text.
_PROFILES = (Path(__file__).resolve().parents[2] / "tools" / "sandbox" /
             "profiles.json")
_BUDGETS = "Profile budgets: tools/sandbox/profiles.json"


def _profile_line() -> tuple[str, ...]:
    """The footer line that lists every declared profile, in file order."""
    try:
        declared = json.loads(_PROFILES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    names = tuple(declared.get("profiles", {}))
    return ("Profiles: " + " ".join(names),) if names else ()


_FOOTER = (*_profile_line(), _BUDGETS)

_BY_NAME = {entry.name: entry for entry in COMMANDS}


def command(name: str) -> Command:
    """The table entry for ``name``. Raise ``KeyError`` for an unknown name."""
    return _BY_NAME[name]


def names() -> tuple[str, ...]:
    """Every command name, in help order."""
    return tuple(entry.name for entry in COMMANDS)


def usage() -> str:
    """The full ``tools/nanochat help`` text."""
    lines = [_HEADER, ""]
    for entry in COMMANDS:
        lines.extend(entry.help_lines)
    lines.append("")
    lines.extend(_FOOTER)
    return "\n".join(lines) + "\n"
