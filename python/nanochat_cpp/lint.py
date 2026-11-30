#!/usr/bin/env python3
"""The nanochat.cpp style gate: the Google C++ Style Guide checks.

It runs clang-format in check mode over every tracked C++ source, then the text
checks that clang-format cannot make:

- no using-directive,
- every project include is project-relative,
- no C-style cast,
- no non-ASCII character,
- no preprocessor test of the build precision,
- no Abseil include outside the host sources and their tests,
- no `std::string* error` parameter in a file that has moved to the status
  vocabulary,
- no `gloop` include.

    tools/nanochat lint           # every tracked C++ source
    tools/nanochat lint a.cc b.h  # the named files

`python/nanochat_cpp/cli.py` calls :func:`main` in process. See
CONTRIBUTING.md, .clang-format, and docs/testing.md.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

__all__ = ["main"]

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The include prefixes that resolve from the repository root. `absl/` is the
#: one vendor prefix, and the host sources are its only users.
INCLUDE_PREFIXES = ("nanochat/", "backends/", "src/", "include/", "tools/",
                    "tests/", "dev/", "absl/")

#: The tracked source patterns, in the order ``git ls-files`` receives them.
SOURCE_PATTERNS = ("*.h", "*.cc", "*.cu", "*.cuh")

USING_DIRECTIVE = re.compile(r"using namespace")
BARE_INCLUDE = re.compile(r'^#include "')
C_STYLE_CAST = re.compile(
    r"\((int|float|double|char|unsigned|long|size_t|std::[a-z_0-9]+)\)"
    r"[A-Za-z_0-9(]")

#: The Abseil include of the host layer (docs/dependency-admission.md section
#: 4.4). It is allowed in the host sources and their tests, and nowhere else: a
#: frozen header, the backend seam, a device pass, and the C ABI stay free of a
#: vendor name.
ABSL_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](absl/)')
ABSL_INCLUDE_PREFIXES = ("src/", "tests/")
ABSL_INCLUDE_DEVICE = (".cu", ".cuh")

#: The directory prefixes a tracked path may start with. A canonical spelling
#: keeps the directory, so the include graph can resolve `nanochat/x.h` and
#: `backends/.../y.h` from any working directory.
GRAPH_PREFIXES = ("include/", "backends/", "src/", "tests/", "tools/", "dev/")

#: A quoted project include. The `include` check keeps it repository-relative.
PROJECT_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')

#: The public headers that no device source reaches. It is computed from the
#: include graph on every run, so there is no list to maintain: a public header
#: may name Abseil when no `.cu` or `.cuh` source reaches it, directly or through
#: another header (docs/dependency-admission.md, the boundary rule).
#:
#: The device sources reach `config.h` (through the GEMM class) and `mesh.h`, so
#: those two keep the `bool` shape. They reach neither `model_spec.h` nor
#: `data.h`, so those two name a status. A `backends/` host file reaches
#: `model_spec.h` through `plan.h`, and that is rule 2's business, not this one.


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    """True when `path` sits under one of `prefixes`."""
    normalized = path.replace("\\", "/")
    return any(normalized.startswith(prefix) or f"/{prefix}" in normalized
               for prefix in prefixes)


def _canonical(path: str) -> str:
    """The repository-relative spelling of `path`, for the include graph."""
    normalized = path.replace("\\", "/")
    for prefix in GRAPH_PREFIXES:
        marker = f"/{prefix}"
        if marker in normalized:
            return normalized[normalized.index(marker) + 1:]
        if normalized.startswith(prefix):
            return normalized
    return normalized


def device_reached_headers(files: list[str]) -> frozenset[str]:
    """The canonical paths a `.cu` or `.cuh` source among `files` reaches.

    `files` is the set to walk: the tracked sources under the entry point, or the
    files a test hands in. A header is reached when a device source includes it,
    directly or through any chain of project headers.
    """
    edges: dict[str, set[str]] = {}
    known: set[str] = set()
    for path in files:
        text = read_source(path)
        if text is None:
            continue
        key = _canonical(path)
        known.add(key)
        targets: set[str] = set()
        for line in text.splitlines():
            match = PROJECT_INCLUDE.match(line)
            if match is None:
                continue
            quoted = match.group(1)
            target = ("include/" + quoted if quoted.startswith("nanochat/")
                      else quoted)
            targets.add(target)
        edges[key] = targets
    reached: set[str] = set()
    pending = [key for key in edges if key.endswith(ABSL_INCLUDE_DEVICE)]
    while pending:
        for target in edges.get(pending.pop(), ()):
            if target in known and target not in reached:
                reached.add(target)
                pending.append(target)
    return frozenset(reached)


def _absl_allowed(path: str, reached: frozenset[str]) -> bool:
    """True when `path` may include an Abseil header.

    Three rules, in order. A device source may not name one. No file a device
    source parses may name one either, whatever directory holds it, because the
    device pass parses the whole chain. A host file may name one under `src/` or
    `tests/`, and a public header may when no device source reaches it. Every
    other path keeps the directory rule.
    """
    if path.endswith(ABSL_INCLUDE_DEVICE):
        return False
    if _canonical(path) in reached:
        return False
    if _under(path, ABSL_INCLUDE_PREFIXES):
        return True
    return _under(path, ("include/nanochat/",))

#: The files that have moved to the status vocabulary, and therefore hold no
#: `std::string* error` parameter. The list grows with the migration; a file on
#: it may not go back. `docs/dependency-admission.md` section 4.5 states the
#: order. A file leaves the boolean channel only when its last such parameter
#: goes.
STATUS_MIGRATED = (
    "src/json.h",
    "src/json.cc",
    "src/record_file.h",
    "src/record_file.cc",
    "src/parquet/format.h",
    "src/parquet/format.cc",
    "src/parquet/levels.h",
    "src/parquet/levels.cc",
    "src/rl_fixture.h",
    "src/rl_worker_command.cc",
    "src/rl_step_command.cc",
    "src/sft_shard.h",
    "src/sft_shard.cc",
    "include/nanochat/model_spec.h",
    "src/model_spec.cc",
    "include/nanochat/data.h",
    "src/train.h",
    "src/rl_worker.h",
    "src/rl_worker.cc",
    "src/recipe.h",
    "src/checkpoint_metadata.cc",
    "src/model_factory.h",
    "src/model_factory.cc",
    "src/eval.h",
    "src/eval.cc",
    "src/sft_command.cc",
    "src/score_command.cc",
    "src/train.cc",
    "src/mesh_train.cc",
    "src/eval_command.cc",
    "src/data.cc",
    "src/parquet/reader.h",
    "src/parquet/reader.cc",
    "src/model.cc",
    "include/nanochat/model.h",
    "include/nanochat/dataloader.h",
    "bindings/nanochat_capi.cc",
)

ERROR_PARAM = re.compile(r"std::string\s*\*\s*error\b")

#: A header of the library that stops a build with `#error` unless the compiler
#: is Clang 21 or later. The tree has no clang, and the toolkit pins `gcc-12`
#: (docs/dependency-admission.md section 4.3). Nothing in the pinned Abseil
#: release includes it, and this check stops the day that changes.
GLOOP_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](gloop/)')

#: A directive that tests the build precision. The precision is a property of
#: the configuration, so a whole source is selected in `BUILD.bazel`
#: (`docs/precision.md` section 1.1) or a branch reads `kComputeIsBf16` through
#: `if constexpr`. Only the header that defines the value may test the macro.
PRECISION_GUARD = re.compile(r"^\s*#\s*(?:if|elif)\b.*\bNANOCHAT_PRECISION\b")

#: The one file that may test the macro: it selects the value, validates its
#: range, and maps it to `BuildPrecision`.
PRECISION_GUARD_OWNERS = ("include/nanochat/tensor.h",)

#: The checks, in report order. Each entry pairs the message with its key.
CHECKS = (
    ("using-directive; Google bans 'using namespace'", "using"),
    ("bare project include; use a path from the repository root", "include"),
    ("C-style cast; use static_cast or a brace initialization", "cast"),
    ("non-ASCII character", "ascii"),
    ("precision preprocessor guard; select the source in BUILD.bazel or use "
     "if constexpr (kComputeIsBf16)", "precision"),
    ("Abseil include outside the host sources; it belongs in src/ and tests/ "
     "alone, and in a public header only when no device source reaches it",
     "absl"),
    ("std::string* error in a migrated file; return absl::Status instead",
     "errorparam"),
    ("gloop include; the header stops a build under gcc (docs/dependency-"
     "admission.md section 4.3)", "gloop"),
)


def tracked_sources() -> list[str]:
    """The tracked C++ sources, or an empty list when git fails."""
    result = subprocess.run(["git", "ls-files", *SOURCE_PATTERNS],
                            cwd=REPO_ROOT, capture_output=True, text=True,
                            check=False)
    if result.returncode != 0:
        return []
    return [line for line in result.stdout.splitlines() if line]


def read_source(path: str) -> str | None:
    """The file text, or ``None`` when the read fails."""
    try:
        with open(REPO_ROOT / path, encoding="utf-8",
                  errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def scan(path: str, reached: frozenset[str]) -> dict[str, list[str]]:
    """The violations of one file, keyed by check name.

    `reached` is `device_reached_headers` over the same file set. Each hit is
    ``path:line:text``, the format that ``grep -nH`` prints.
    """
    text = read_source(path)
    if text is None:
        return {}
    hits: dict[str, list[str]] = {key: [] for _, key in CHECKS}
    for number, line in enumerate(text.splitlines(), start=1):
        where = f"{path}:{number}:{line}"
        if USING_DIRECTIVE.search(line):
            hits["using"].append(where)
        if BARE_INCLUDE.match(line):
            quoted = line.split('"', 2)[1]
            if not quoted.startswith(INCLUDE_PREFIXES):
                hits["include"].append(where)
        if C_STYLE_CAST.search(line):
            hits["cast"].append(where)
        if any(ord(character) > 127 for character in line):
            hits["ascii"].append(where)
        if PRECISION_GUARD.search(line) and not path.endswith(
                PRECISION_GUARD_OWNERS):
            hits["precision"].append(where)
        if ABSL_INCLUDE.match(line) and not _absl_allowed(path, reached):
            hits["absl"].append(where)
        if ERROR_PARAM.search(line) and path.endswith(STATUS_MIGRATED):
            hits["errorparam"].append(where)
        if GLOOP_INCLUDE.match(line):
            hits["gloop"].append(where)
    return hits


def report(message: str, hits: list[str]) -> bool:
    """Print one check's hits. True when the check failed."""
    if not hits:
        return False
    print(f"lint: {message}", file=sys.stderr)
    print("\n".join(hits), file=sys.stderr)
    return True


def main(argv: list[str] | None = None) -> int:
    """Check the named files, or every tracked C++ source."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    files = arguments or tracked_sources()
    if not files:
        print("lint: no C++ sources to check", file=sys.stderr)
        return 1
    formatter = shutil.which("clang-format")
    if not formatter:
        print("lint: clang-format is not on PATH", file=sys.stderr)
        return 1
    failed = False
    result = subprocess.run([formatter, "--dry-run", "--Werror", *files],
                            cwd=REPO_ROOT, check=False)
    if result.returncode != 0:
        print("lint: clang-format reported differences", file=sys.stderr)
        failed = True
    reached = device_reached_headers(files)
    scans = {path: scan(path, reached) for path in files}
    for message, key in CHECKS:
        hits = [hit for path in files for hit in scans[path].get(key, [])]
        if report(message, hits):
            failed = True
    if failed:
        print("lint: FAILED", file=sys.stderr)
        return 1
    print(f"lint: OK ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
