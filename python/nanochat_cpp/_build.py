"""Compile the nanochat shared library on demand.

The function ``ensure_library`` is the last step of the library search: the
runfiles tree, the development tree, a library beside the package, and an
installed binary wheel are tried first by ``nanochat_cpp._lib``, and what is
left here is

1. the path in ``NANOCHAT_CPP_LIB`` when the file exists;
2. a cached library when the build key matches;
3. a build of the library through ``tools/nanochat``;
4. a stop with a clear message when no compiler and no prebuilt library exist.

The stage executables use the same shape: :func:`stage_binary` resolves the
environment override, the Bazel runfiles tree, ``bazel-bin/src/nanochat_cli``,
and the installed entry point before it stops, so the library and the one
stage binary are found by one rule (docs/post-training.md B6).

One binary runs every stage: :func:`stage_argv` returns the program and the
subcommand word together, so a caller never has to know which word belongs to
which stage.

The build key is a hash of the source contents, the compiler version, the
optional CUDA architecture, the precision, and the backend (section 3.3). Two
inputs that differ give a different cache entry, so a stale library is never
reused by accident.

The cache is one root with two folders: ``NANOCHAT_CACHE``
names a directory, which becomes the disk cache and the repository cache
together, or a URL, which becomes a remote cache. An image build can reach only
the URL form, because a Modal Volume attaches to a function and never to an
image (docs/python.md, on-demand build). An unset variable builds without a
cache, so a host that names none is unchanged.

This module imports only the Python standard library.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

__all__ = [
    "CACHE_ENV",
    "BuildError",
    "BuildOptions",
    "CLI_NAME",
    "CLI_TARGET",
    "DISK_CACHE_MAX_AGE",
    "DISK_CACHE_MAX_SIZE",
    "STAGE_COMMANDS",
    "STAGE_NAMES",
    "SUPPORTED_PRECISIONS",
    "architecture",
    "backend",
    "bazel_cache",
    "build",
    "build_key",
    "build_stages",
    "cache_dir",
    "cache_flags",
    "cached_library",
    "compiler_version",
    "ensure_library",
    "explicit_library",
    "find_compiler",
    "precision",
    "repo_root",
    "source_hash",
    "stage_argv",
    "stage_binary",
    "stage_target",
]

#: The cache directory name under the user cache home.
CACHE_DIRNAME = "nanochat_cpp"

#: The library name that both the Bazel target and the cache use.
LIBRARY_NAME = "libnanochat_shared.so"

#: The Bazel target that builds the shared library.
SHARED_TARGET = "//bindings:nanochat_shared"

#: The one stage command binary, its Bazel label, and its installed name.
#: Every stage subcommand lives in it (docs/build.md).
CLI_NAME = "nanochat_cli"
CLI_TARGET = "//src:nanochat_cli"

#: The two stages of the chain, in pipeline order (docs/post-training.md B6).
#: A name is the stage identifier and the stem of its environment override; the
#: subcommand it runs is the second table, so a new stage adds one row to each.
STAGE_NAMES = ("sft_main", "rl_worker")

#: The ``nanochat_cli`` subcommand each stage runs.
STAGE_COMMANDS = {"sft_main": "sft", "rl_worker": "rl_worker"}

#: Source directories whose contents change the compiled library.
_SOURCE_DIRS = ("bindings", "src", "include", "backends")

#: Root files whose contents change the compiled library.
_SOURCE_FILES = ("nanochat.bzl", "MODULE.bazel", ".bazelrc", "BUILD.bazel")

#: File suffixes that hold C, C++, or Bazel build input.
_SOURCE_SUFFIXES = (".h", ".hh", ".hpp", ".c", ".cc", ".cpp", ".cu", ".bzl")

#: Compiler programs to look for, in preference order.
_COMPILERS = ("c++", "g++", "clang++", "nvcc")

#: Environment values that mean "true".
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

#: One cache root for both build products: `<root>/lib` holds the compiled
#: library and `<root>/bazel` holds Bazel's own caches.
CACHE_ENV = "NANOCHAT_CACHE"

#: The two folders under the root.
LIBRARY_CACHE_DIRNAME = "lib"
BAZEL_CACHE_DIRNAME = "bazel"

#: The size and the age that bound the local disk cache. Bazel's own garbage
#: collector reads both, so a long session cannot fill its disk.
DISK_CACHE_MAX_SIZE = "20G"
DISK_CACHE_MAX_AGE = "14d"

#: The two caches that live under one directory: the action outputs and the
#: external archives.
_DISK_CACHE_DIRNAME = "disk"
_REPOSITORY_CACHE_DIRNAME = "repo"


class BuildError(RuntimeError):
    """The shared library is absent and no build can supply it."""


def repo_root() -> Path:
    """The repository root that holds ``tools/nanochat``.

    This file is ``<root>/python/nanochat_cpp/_build.py``, so the root is three
    parents up.
    """
    return Path(__file__).resolve().parents[2]


def cache_root() -> Path:
    """The cache root: ``NANOCHAT_CACHE`` or ``~/.cache/nanochat_cpp``."""
    value = os.environ.get(CACHE_ENV, "").strip()
    if value:
        return Path(value).expanduser()
    return Path.home() / ".cache" / CACHE_DIRNAME


def cache_dir() -> Path:
    """The compiled library's cache: `<root>/lib`."""
    return cache_root() / LIBRARY_CACHE_DIRNAME


def _normalize_bazel_cache(value) -> str:
    """One spelling of a cache value: a URL as written, a directory expanded."""
    text = str(value).strip()
    if not text:
        return ""
    if "://" in text:
        return text
    return str(Path(text).expanduser())


def bazel_cache(value: str | None = None) -> str:
    """The Bazel cache, derived from ``NANOCHAT_CACHE``.

    An explicit argument wins, so a caller that resolved a value passes it
    through. With no root the value is empty, which adds no cache flag and keeps
    Bazel's own default. A root with a scheme is a remote cache and is used
    verbatim, because a URL is not a directory and no folder hangs off it. Any
    other root is a directory, and the Bazel caches live under ``bazel/``.
    """
    if value is not None:
        return _normalize_bazel_cache(value)
    root = os.environ.get(CACHE_ENV, "").strip()
    if not root:
        return ""
    if "://" in root:
        return root
    return str(Path(root).expanduser() / BAZEL_CACHE_DIRNAME)


#: The build precisions the tree supports (docs/precision.md).
SUPPORTED_PRECISIONS = ("fp32", "bf16", "fp8")


#: The declaration rows, read once. `backends/<name>/caps.json` is the one home
#: of a device's facts (docs/contract.md), so the builder reads the row
#: rather than a second table of its own.
_ROWS: dict = {}


def declared_row(name: str) -> dict:
    """The `devices[]` entry of `name`, or an empty dict when no file names it."""
    if not _ROWS:
        for backend_name in ("cpu", "cuda"):
            path = repo_root() / "backends" / backend_name / "caps.json"
            if not path.is_file():
                continue
            declaration = json.loads(path.read_text(encoding="utf-8"))
            for entry in declaration.get("devices") or ():
                _ROWS[str(entry.get("name", "")).lower()] = entry
    return _ROWS.get(str(name).strip().lower(), {})


def profile() -> str:
    """The declaration row the run answers as, or an empty string."""
    return os.environ.get("NANOCHAT_PROFILE", "").strip().lower()


def precision() -> str:
    """The build precision: fp32, bf16, or fp8.

    ``NANOCHAT_BUILD_PRECISION`` is the explicit override a container image
    sets when its build precision differs from the declared row's reference
    precision. Without it, the precision is that row's ``reference_precision``.
    """
    override = os.environ.get("NANOCHAT_BUILD_PRECISION", "").strip().lower()
    if override:
        return override
    row = declared_row(profile())
    if row:
        return str(row.get("reference_precision") or "fp32").strip().lower()
    return "fp32"


def backend(override: str | None = None) -> str:
    """The requested backend: ``"cpu"`` by default, or ``"cuda"``.

    ``override`` names the backend directly, so a caller such as ``Model``
    can select the CUDA library without changing the process environment.
    """
    if override is not None:
        return str(override).strip().lower()
    return os.environ.get("NANOCHAT_CPP_BACKEND", "cpu").strip().lower()


def architecture() -> str:
    """The CUDA architecture of the row ``NANOCHAT_PROFILE`` names.

    A row states the compute capability, so `h100` gives ``sm_90``. With no row
    the value is empty and the builder leaves the choice to Bazel.
    """
    row = declared_row(profile())
    major, minor = row.get("compute_major"), row.get("compute_minor")
    if major is None or minor is None or not int(major):
        return ""
    return f"sm_{int(major)}{int(minor)}"


@dataclasses.dataclass(frozen=True)
class BuildOptions:
    """The explicit inputs of one on-demand build.

    ``from_env`` reads the current environment, so ``resolve`` with no
    arguments reproduces the historical behavior. ``resolve`` starts from the
    environment and overrides each field that the caller passes.
    """

    backend: str
    precision: str
    arch: str
    cache: Path
    bazel_cache: str

    @classmethod
    def from_env(cls, backend_name: str | None = None) -> "BuildOptions":
        """Read the build inputs from the current environment."""
        return cls(
            backend=backend(backend_name),
            precision=precision(),
            arch=architecture(),
            cache=cache_dir(),
            bazel_cache=bazel_cache(),
        )

    @classmethod
    def resolve(cls, backend: str | None = None,
                precision: str | None = None, arch: str | None = None,
                cache: Path | None = None,
                bazel_cache: str | None = None,
                backend_name: str | None = None) -> "BuildOptions":
        """Start from the environment and override each supplied field."""
        base = cls.from_env(backend_name)
        return cls(
            backend=str(backend).strip().lower() if backend is not None
            else base.backend,
            precision=str(precision).strip().lower() if precision is not None
            else base.precision,
            arch=str(arch).strip() if arch is not None else base.arch,
            cache=Path(cache).expanduser() if cache is not None else base.cache,
            bazel_cache=_normalize_bazel_cache(bazel_cache)
            if bazel_cache is not None else base.bazel_cache,
        )


def _is_true(value: str) -> bool:
    return value.strip().lower() in _TRUE_VALUES


def prebuilt_only() -> bool:
    """True when ``NANOCHAT_CPP_LIB`` names a library, which forbids a build.

    A named path is a statement that the caller supplied the library, so a
    second name to say "do not build" would be a switch beside a fact.
    """
    return bool(os.environ.get("NANOCHAT_CPP_LIB", "").strip())


def source_files(root: Path | None = None) -> list[Path]:
    """Every source file that can change the compiled library, sorted."""
    root = Path(root) if root is not None else repo_root()
    found: set[Path] = set()
    for name in _SOURCE_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in _SOURCE_SUFFIXES:
                found.add(path)
    for name in _SOURCE_FILES:
        path = root / name
        if path.is_file():
            found.add(path)
    return sorted(found)


def source_hash(root: Path | None = None) -> str:
    """A SHA-256 hex digest over the relative path and the bytes of each source."""
    root = Path(root) if root is not None else repo_root()
    digest = hashlib.sha256()
    for path in source_files(root):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def find_compiler() -> str | None:
    """The first C or C++ compiler on ``PATH``, or None."""
    for name in _COMPILERS:
        path = shutil.which(name)
        if path:
            return path
    return None


def compiler_version() -> str:
    """A short compiler identity string for the build key."""
    compiler = find_compiler()
    if compiler is None:
        return "none"
    try:
        result = subprocess.run([compiler, "--version"], capture_output=True,
                                text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return Path(compiler).name
    lines = (result.stdout or result.stderr).splitlines()
    if lines:
        return lines[0].strip()
    return Path(compiler).name


def build_key(root: Path | None = None,
              backend_name: str | None = None,
              options: BuildOptions | None = None) -> str:
    """A short key that changes when any build input changes."""
    if options is None:
        options = BuildOptions.from_env(backend_name)
    material = "\n".join((
        source_hash(root),
        compiler_version(),
        options.arch,
        options.precision,
        options.backend,
    ))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def explicit_library() -> Path | None:
    """The readable path in ``NANOCHAT_CPP_LIB``, or None."""
    value = os.environ.get("NANOCHAT_CPP_LIB")
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_file() else None


def cached_library(key: str | None = None,
                   directory: Path | None = None) -> Path:
    """The cache path for a build key (the current key by default)."""
    if key is None:
        key = build_key()
    directory = Path(directory) if directory is not None else cache_dir()
    return directory / f"libnanochat_shared_{key}.so"


def _config_flags(options: BuildOptions) -> list[str]:
    """The Bazel configuration flags for the requested backend.

    `.bazelrc` already defaults to the reference CPU backend at fp32, so a CPU
    build states that backend and needs no named config. A CUDA build names
    `--config=cuda`, which sets the backend and nothing else.
    """
    if options.precision not in SUPPORTED_PRECISIONS:
        raise BuildError(
            f"{options.precision} is not a build precision: one of "
            f"{', '.join(SUPPORTED_PRECISIONS)} (docs/precision.md)")
    if options.backend == "cpu":
        return ["--define=backend=cpu"]
    return ["--config=cuda"]


def _cache_flags(options: BuildOptions) -> list[str]:
    """The Bazel cache flags of one build, or none when no cache is named.

    A directory holds two caches, so one variable covers the actions and the
    external archives: ``--disk_cache`` reuses an action output instead of
    compiling it, and ``--repository_cache`` stops a new output base from
    fetching the registry files and the pinned archives again. The two garbage
    collection bounds keep a long session from filling its disk.

    A URL names a remote cache. It is the only transport an image build can
    reach, because a Modal Volume attaches to a function and never to an image
    (docs/python.md, on-demand build).

    A cache is an optimization, so a directory that cannot be written is a
    ``BuildError`` that names the variable. A cache that silently disappears
    turns a one minute build into a ten minute build with no message.
    """
    value = options.bazel_cache
    if not value:
        return []
    if "://" in value:
        return [f"--remote_cache={value}", "--remote_upload_local_results"]
    root = Path(value)
    for name in (_DISK_CACHE_DIRNAME, _REPOSITORY_CACHE_DIRNAME):
        directory = root / name
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".write-probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
        except OSError as error:
            raise BuildError(
                f"the Bazel cache {value} is not a writable directory: "
                f"{error}; unset {CACHE_ENV} to build without a cache"
            ) from error
    return [
        f"--disk_cache={root / _DISK_CACHE_DIRNAME}",
        f"--repository_cache={root / _REPOSITORY_CACHE_DIRNAME}",
        f"--experimental_disk_cache_gc_max_size={DISK_CACHE_MAX_SIZE}",
        f"--experimental_disk_cache_gc_max_age={DISK_CACHE_MAX_AGE}",
    ]


def cache_flags(value: str | None = None) -> list[str]:
    """The Bazel cache flags of the environment, or none when it names none.

    ``tools/nanochat build`` appends these, so a hand-run build names the same
    caches as a build through :func:`build` and through the Modal image. The
    value is resolved the way :class:`BuildOptions` resolves it, so a caller
    reads one precedence: the argument, then the environment.
    """
    return _cache_flags(BuildOptions.resolve(bazel_cache=value))


def _no_library_message(cache: Path) -> str:
    entry = repo_root() / "tools" / "nanochat"
    return (
        "no prebuilt nanochat shared library and no C++ compiler: set "
        f"NANOCHAT_CPP_LIB to a prebuilt {LIBRARY_NAME}, place one in "
        f"{cache}, install c++ or g++, or run "
        f"{entry} build {SHARED_TARGET} by hand"
    )


def _build_command(entry: Path, options: BuildOptions,
                   targets: Sequence[str] = (SHARED_TARGET,)) -> list[str]:
    """The ``tools/nanochat build`` command for one set of options.

    ``targets`` defaults to the shared library. :func:`build_stages` passes the
    library and the two stage executables, so this function stays the one home
    of the command line and of the configuration flags it carries.

    A command-line flag wins over the ``.bazelrc`` value, so an explicit CUDA
    architecture selects the compiled target and not only the cache key. The
    cache flags are appended here, so a cache named in the environment reaches
    the library build, the stage build, and an image build through one line.
    """
    command = [str(entry), "build", *targets, *_config_flags(options)]
    # A command-line flag wins over a value in `.bazelrc`, so the precision is
    # explicit even though `--config=cuda` also sets one (docs/precision.md).
    command.append(f"--define=precision={options.precision}")
    if options.backend == "cuda" and options.arch:
        command.append(f"--@rules_cuda//cuda:archs={options.arch}")
    command.extend(_cache_flags(options))
    return command


def build(key: str | None = None, root: Path | None = None,
          backend_name: str | None = None,
          options: BuildOptions | None = None) -> Path:
    """Build the shared library and return its path.

    A CPU build copies the library into the cache and returns the cached path.
    A CUDA build returns the ``bazel-bin`` path, because the library needs the
    runpath beside it. Raises ``BuildError`` when the entry point is missing or
    the build fails.
    """
    if options is None:
        options = BuildOptions.from_env(backend_name)
    root = Path(root) if root is not None else repo_root()
    entry = root / "tools" / "nanochat"
    if not entry.is_file():
        raise BuildError(
            f"cannot build the shared library: {entry} is missing; set "
            f"NANOCHAT_CPP_LIB to a prebuilt {LIBRARY_NAME}")
    command = _build_command(entry, options)
    try:
        result = subprocess.run(command, cwd=str(root), capture_output=True,
                                text=True)
    except OSError as error:
        raise BuildError(f"cannot run {' '.join(command)}: {error}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise BuildError(
            f"the build command failed ({result.returncode}): "
            f"{' '.join(command)}\n{detail}")
    built = root / "bazel-bin" / "bindings" / LIBRARY_NAME
    if not built.is_file():
        raise BuildError(
            f"the build reported success but {built} is missing")
    if options.backend == "cuda":
        # The CUDA shared library carries a runpath into the Bazel solib tree
        # next to `bazel-bin`. A copy in the cache would lose that runpath and
        # fail to find libcudart and libcublas, so return the built path.
        return built
    directory = options.cache
    directory.mkdir(parents=True, exist_ok=True)
    if key is None:
        key = build_key(root, backend_name, options)
    destination = cached_library(key, directory)
    shutil.copy2(built, destination)
    return destination


def stage_override(name: str) -> str:
    """The environment variable that overrides the stage executable ``name``.

    ``sft_main`` is ``NANOCHAT_SFT_MAIN`` and ``rl_worker`` is
    ``NANOCHAT_RL_WORKER``: the program name upper-cased behind the prefix, so
    a new stage needs no second table (docs/post-training.md B6).
    """
    return "NANOCHAT_" + str(name).upper()


def stage_target(name: str) -> str:
    """The Bazel label that builds the stage ``name``.

    Every stage comes from the one ``nanochat_cli`` binary, so the label does
    not depend on ``name``; the argument stays so a caller reads as it did.
    """
    del name
    return CLI_TARGET


def _stages_command(entry: Path, options: BuildOptions) -> list[str]:
    """The one ``tools/nanochat build`` command of :func:`build_stages`."""
    return _build_command(entry, options, (SHARED_TARGET, CLI_TARGET))


def stage_binary(name: str, options: BuildOptions | None = None,
                 root: Path | None = None) -> Path:
    """Resolve the stage binary, or raise :class:`BuildError`.

    Every stage runs the one ``nanochat_cli`` program, so ``name`` only selects
    the environment override that a container sets. The order is the one B6
    fixes, which is the order of ``nanochat_cpp._lib`` rather than the shorter
    list of ``docs/python.md`` section 3.2:

    1. the ``NANOCHAT_SFT_MAIN`` or ``NANOCHAT_RL_WORKER`` override, which wins
       even when the file is absent, because the caller named it;
    2. the Bazel runfiles tree, so a ``py_test`` or a ``bazel run`` finds the
       executable its data dependencies carry;
    3. ``bazel-bin/src/nanochat_cli``, the development tree;
    4. ``shutil.which("nanochat_cli")``, the entry point of a future wheel;
    5. an error that names the build command, so a tree with no build fails
       with one line a reader can paste.

    A wheel install has no ``bazel-bin``, so a facade that takes a default
    binary fails here with this message and not with a file-not-found from the
    launcher (documents decision D8).

    ``root`` overrides the tree the development build is looked up in, and
    ``options`` only shapes the message, so a test can resolve a fake tree
    without building one.
    """
    override = os.environ.get(stage_override(name), "").strip()
    if override:
        return Path(override).expanduser()

    # The runfiles search lives in ``_lib``, which imports this module, so the
    # import is local: one runfiles implementation for the library and for the
    # stage binary.
    from . import _lib

    runfiles = _lib.find_in_runfiles(f"src/{CLI_NAME}")
    if runfiles is not None:
        return runfiles

    tree = Path(root) if root is not None else repo_root()
    development = tree / "bazel-bin" / "src" / CLI_NAME
    if development.is_file():
        return development

    installed = shutil.which(CLI_NAME)
    if installed:
        return Path(installed)

    if options is None:
        options = BuildOptions.from_env()
    command = _command_text(_stages_command(
        tree / "tools" / "nanochat", options))
    raise BuildError(
        f"cannot find the {name} stage binary: {stage_override(name)} is "
        f"unset, there is no runfiles entry, {development} does not exist, "
        f"and {CLI_NAME} is not on PATH; build it with: {command}")


def stage_argv(name: str, options: BuildOptions | None = None,
               root: Path | None = None) -> list[str]:
    """The program and the subcommand word of the stage ``name``.

    The one binary runs every stage, so a caller that runs a stage needs two
    words, not one. Keeping the pair here means ``sft.run`` and ``rl.run``
    cannot disagree about which word belongs to which stage.
    """
    return [str(stage_binary(name, options, root)), STAGE_COMMANDS[name]]


def _command_text(command: Sequence[str]) -> str:
    """One shell-readable line for a command list."""
    return " ".join(str(part) for part in command)


def build_stages(options: BuildOptions | None = None,
                 root: Path | None = None) -> tuple[Path, Path]:
    """Build the shared library and the stage binary in one call.

    The chain needs the library and the one binary that runs every stage, and
    one ``tools/nanochat build`` command names both, so a host runs one build
    instead of two (docs/post-training.md B6 and D2). ``_build_command`` stays
    the one home of the command line: this function adds the stage target and
    nothing else.

    Returns ``(library, stage_binary)``, resolved the way the rest of the
    package resolves them. Raises :class:`BuildError` when the entry point is
    missing, the build fails, or an output is absent afterwards.
    """
    if options is None:
        options = BuildOptions.from_env()
    root = Path(root) if root is not None else repo_root()
    entry = root / "tools" / "nanochat"
    if not entry.is_file():
        raise BuildError(
            f"cannot build the stage executables: {entry} is missing; a tree "
            f"checkout is the only build route until a binary wheel exists "
            f"(documents decision D8)")
    command = _stages_command(entry, options)
    try:
        result = subprocess.run(command, cwd=str(root), capture_output=True,
                                text=True)
    except OSError as error:
        raise BuildError(
            f"cannot run {_command_text(command)}: {error}") from error
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise BuildError(
            f"the stage build failed ({result.returncode}): "
            f"{_command_text(command)}\n{detail}")
    library = root / "bazel-bin" / "bindings" / LIBRARY_NAME
    development = root / "bazel-bin" / "src" / CLI_NAME
    missing = [str(path) for path in (library, development)
               if not path.is_file()]
    if missing:
        verb = "are" if len(missing) > 1 else "is"
        raise BuildError(
            f"the stage build reported success but {', '.join(missing)} "
            f"{verb} missing; the command was {_command_text(command)}")
    # The library is checked as the built file; the binary is resolved so an
    # environment override still wins.
    return (library, stage_binary(STAGE_NAMES[0], options, root))


def ensure_library(root: Path | None = None,
                   backend_name: str | None = None,
                   options: BuildOptions | None = None) -> Path:
    """Return a usable library path, or raise ``BuildError``.

    The order is the one in docs/python.md section 3.2: the cache, then a
    build. ``nanochat_cpp._lib`` performs the runfiles and development-tree
    search before it calls this function.
    """
    if options is None:
        options = BuildOptions.from_env(backend_name)
    root = Path(root) if root is not None else repo_root()

    explicit = explicit_library()
    if explicit is not None:
        return explicit

    key = build_key(root, backend_name, options)
    directory = options.cache
    cached = cached_library(key, directory)
    if cached.is_file() and options.backend != "cuda":
        return cached

    if prebuilt_only():
        raise BuildError(
            f"NANOCHAT_CPP_LIB names no readable {LIBRARY_NAME}: point it at "
            f"the prebuilt library, or unset it so the tree builds one in "
            f"{directory}")

    if find_compiler() is None:
        raise BuildError(_no_library_message(directory))

    return build(key, root, backend_name, options)
