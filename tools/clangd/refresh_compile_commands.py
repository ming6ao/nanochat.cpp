#!/usr/bin/env python3
"""Write ``compile_commands.json`` for the editor from Bazel's own compile lines.

clangd reads its include roots, its ``#define`` values, and its language
standard from a compile database. Bazel writes no such file. Without one, the
language server falls back to a guess: it compiles each source file from that
file's own directory and adds no include root. Every header then reports
``'nanochat/tensor.h' file not found``, because this tree includes its headers as
``nanochat/<name>.h`` from a root that only Bazel declares.

This script asks Bazel for the analysis of every target, reads the command line
of each C++ action, and writes one database entry for each source file. The
Bazel command line already holds the answer: ``-iquote .`` is the source root,
``-Iinclude`` is the public header root, and ``-iquote external/<repo>`` is a
third-party root such as ``external/abseil-cpp+``.

The script then makes every path absolute. A Bazel compile line is relative to
its execution root, and the execution root is a web of symlinks that Bazel
deletes and recreates. An absolute path means the editor keeps working while
Bazel rebuilds.

Run it after a change to a ``BUILD.bazel`` file, a ``.bazelrc`` file, or the
header layout::

    python3 tools/clangd/refresh_compile_commands.py

Bazel's analysis is cheap and cached, so a refresh on an unchanged tree takes
under a second.

Device code needs more than this script. clang reads ``.cu`` files as CUDA, and
it needs a CUDA toolkit for them. This script keeps the ``.cu`` entries and
removes the ``nvcc`` options that clang rejects, so a host with a toolkit gets
include resolution for device code. A host without one still reports an error
for each CUDA intrinsic.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

#: This file lives at <repo>/tools/clangd, so the package is two levels up. The
#: tree owns the directory this tool writes into, and `paths` is its one
#: accessor, so the name appears once in the tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from nanochat_cpp import paths  # noqa: E402

# One flag, or a flag and the token after it. The editor writes no output file
# and no dependency file, and it compiles nothing.
_DROPPED_FLAGS = frozenset(
    {
        "-c",
        "-MD",
        "-MMD",
        "-fno-canonical-system-headers",
        "--serialize-diagnostics",
        # A warning that the host compiler accepts must not fail the editor.
        "-Werror",
        # `nvcc` spells a warning gate as two tokens, `-Werror all-warnings`.
        "all-warnings",
        # nvcc options with no argument.
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--extended-lambda",
        "--resource-usage",
        "-res-usage",
    }
)
_DROPPED_FLAGS_WITH_ARGUMENT = frozenset(
    {
        # The host compiler.
        "-o",
        "-MF",
        "-MT",
        "-MQ",
        # `nvcc` and its forwarding options.
        "-gencode",
        "--generate-code",
        "-arch",
        "-code",
        "-ccbin",
        "--cuda-gpu-arch",
        "--threads",
        "-Xcompiler",
        "-Xptxas",
        "-Xnvlink",
        "-Xlinker",
        "-Xcudafe",
        "-diag-suppress",
        "--fatbin-options",
        "--ptxas-options",
    }
)
_DROPPED_PREFIXES = (
    "-frandom-seed=",
    "-gencode=",
    "--generate-code=",
    "--threads=",
    "--ptxas-options=",
    "--fatbin-options=",
)

# A flag that puts a directory on the include path, in its joined form and in
# its separated form.
_INCLUDE_FLAGS = frozenset({"-I", "-iquote", "-isystem", "-idirafter"})

# A source file that the editor opens. The database holds one entry for each.
_SOURCE_SUFFIXES = (".cc", ".cpp", ".cxx", ".c", ".cu")


def _run(arguments: list[str], cwd: str) -> str:
    """Run a command and return its standard output, or exit with its error."""
    try:
        result = subprocess.run(
            arguments,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        sys.exit(f"error: {arguments[0]} is not installed or not on PATH")
    except subprocess.CalledProcessError as error:
        sys.stderr.write(error.stderr)
        sys.exit(f"error: {' '.join(arguments)} failed")
    return result.stdout


def _bazel_info(bazel: str, directory: str) -> dict[str, str]:
    """Return the workspace, the output base, and the execution root."""
    wanted = ("workspace", "output_base", "execution_root")
    output = _run([bazel, "info", *wanted], directory)
    fields: dict[str, str] = {}
    for line in output.splitlines():
        key, separator, value = line.partition(":")
        if separator and value.strip():
            fields[key.strip()] = value.strip()
    missing = [key for key in wanted if key not in fields]
    if missing:
        sys.exit(f"error: `bazel info` printed no {' and no '.join(missing)}")
    return fields


def _command_lines(analysis: str) -> list[list[str]]:
    """Return one token list for each action of an `aquery --output=text` dump.

    The dump states a command across several lines that end in a backslash. The
    first line opens the command as ``Command Line: (exec <driver> \\``, and the
    last line closes it with ``)``.
    """
    commands: list[list[str]] = []
    lines = analysis.splitlines()
    index = 0
    marker = "  Command Line: (exec "
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.startswith(marker):
            continue
        parts = [line[len(marker) :]]
        while parts[-1].rstrip().endswith("\\"):
            parts[-1] = parts[-1].rstrip()[:-1]
            if index >= len(lines):
                break
            parts.append(lines[index])
            index += 1
        text = " ".join(parts).strip()
        if text.endswith(")"):
            text = text[:-1]
        try:
            commands.append(shlex.split(text))
        except ValueError:
            continue
    return commands


def _source_of(arguments: list[str]) -> str | None:
    """Return the source file of a compile command, or None for another action.

    Only a compile action names its source after ``-c``. An unrelated action
    also carries a ``-c``, because a genrule command runs a shell, and its own
    text holds no path.
    """
    for position, argument in enumerate(arguments):
        if argument != "-c" or position + 1 >= len(arguments):
            continue
        source = arguments[position + 1]
        if not source.endswith(_SOURCE_SUFFIXES):
            continue
        if any(character.isspace() or character == ";" for character in source):
            continue
        return source
    return None


def _absolute(path: str, roots: dict[str, str]) -> str:
    """Return an absolute path for a path of a Bazel compile line.

    A compile line is relative to the execution root. The one directory outside
    it is a repository root: ``external/<repo>`` is a symlink into the output
    base, and the output base survives a rebuild.
    """
    if os.path.isabs(path):
        return path
    parts = path.split("/", 2)
    if parts[0] == "external" and len(parts) > 1:
        tail = parts[2] if len(parts) > 2 else ""
        return os.path.normpath(
            os.path.join(roots["output_base"], "external", parts[1], tail)
        )
    if parts[0] == "bazel-out":
        return os.path.normpath(os.path.join(roots["execution_root"], path))
    return os.path.normpath(os.path.join(roots["workspace"], path))


def _editor_arguments(
    arguments: list[str], roots: dict[str, str], source: str
) -> list[str]:
    """Return a command line that clang accepts, with absolute paths.

    Only two kinds of token hold a path: a directory on the include path, and
    the source file. Every other token stays as Bazel wrote it, because a flag
    such as ``-x cu`` also carries a plain word.
    """
    kept: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        index += 1
        if argument in _DROPPED_FLAGS:
            continue
        if argument in _DROPPED_FLAGS_WITH_ARGUMENT:
            index += 1
            continue
        if argument.startswith(_DROPPED_PREFIXES):
            continue
        if argument in _INCLUDE_FLAGS:
            kept.append(argument)
            if index < len(arguments):
                kept.append(_absolute(arguments[index], roots))
                index += 1
            continue
        joined = [
            flag
            for flag in _INCLUDE_FLAGS
            if argument.startswith(flag) and len(argument) > len(flag)
        ]
        if joined:
            flag = max(joined, key=len)
            kept.append(flag + _absolute(argument[len(flag) :], roots))
            continue
        if argument == source:
            kept.append(_absolute(source, roots))
            continue
        kept.append(argument)
    return kept


def _find_bazel(explicit: str | None) -> str:
    """Return the Bazel launcher. The tree pins its version with Bazelisk."""
    if explicit:
        return explicit
    for candidate in ("bazelisk", "bazel"):
        found = shutil.which(candidate)
        if found:
            return found
    sys.exit("error: neither bazelisk nor bazel is on PATH; pass --bazel PATH")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write compile_commands.json from Bazel's C++ compile lines.",
        epilog=(
            "The default expression is //..., which covers every target. A "
            "narrower expression replaces the whole file, so end a session with "
            "one full run."
        ),
    )
    parser.add_argument(
        "expression",
        nargs="*",
        default=["//..."],
        help="Bazel target patterns to analyse (default: //...).",
    )
    parser.add_argument(
        "--bazel",
        default=None,
        help="Bazel launcher to run (default: bazelisk, then bazel).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path of the database (default: in the local directory).",
    )
    arguments = parser.parse_args()

    bazel = _find_bazel(arguments.bazel)
    roots = _bazel_info(bazel, os.getcwd())
    output = arguments.output or str(
        paths.local_dir(Path(roots["workspace"])) / "compile_commands.json")

    # An analysis names a third-party header only after Bazel fetches that
    # repository. `--nobuild` fetches and analyses, and it compiles nothing.
    _run([bazel, "build", "--nobuild", *arguments.expression], roots["workspace"])
    analysis = _run(
        [bazel, "aquery", "--output=text", *arguments.expression],
        roots["workspace"],
    )

    entries: dict[str, dict[str, object]] = {}
    for command in _command_lines(analysis):
        source = _source_of(command)
        if source is None:
            continue
        absolute = _absolute(source, roots)
        if absolute in entries:
            continue
        entries[absolute] = {
            "directory": roots["workspace"],
            "file": absolute,
            "arguments": _editor_arguments(command, roots, source),
        }

    ordered = [entries[key] for key in sorted(entries)]
    with open(output, "w", encoding="utf-8") as database:
        json.dump(ordered, database, indent=1)
        database.write("\n")

    print(f"wrote {len(ordered)} entries to {os.path.relpath(output, roots['workspace'])}")
    if not ordered:
        sys.exit("error: Bazel analysed no C++ action; is the expression right?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
