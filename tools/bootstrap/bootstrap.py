#!/usr/bin/env python3
"""Install the host toolchain a clean machine needs, without root.

usage: python3 tools/bootstrap/bootstrap.py [check|install] [options]

``check`` reports. ``install`` installs. Neither command runs a step that needs
root, and neither names a package manager: an entry this script cannot install
carries a ``host`` description, and the script prints that description for the
caller. The manifest states no distribution and no package manager, so one file
serves every host.

Both commands write into one place: the repository-local directory, which is
``.nanochat`` beside this checkout or the directory ``NANOCHAT_LOCAL_DIR``
names. One parent holds the host toolchain and the log, so no caller edits
``PATH`` and a reader has one directory to look in. Neither command moves a
file a host wrote at the checkout root: the script owns the local directory,
so a person moves what they wrote themselves.

The pins live in ``toolchain.toml`` beside this file, and that file states why
it holds four entries. ``docs/prerequisites.md`` is the document a person reads,
and ``bootstrap_test.py`` holds the three together.

Standard library only: a clean machine has no ``nanochat_cpp`` package, so this
module imports nothing from the tree. It is not a command of
``tools/nanochat``, because a command that installs software has a different
trust model from a command that runs a sandboxed job. See ``AGENTS.md``.

    python3 tools/bootstrap/bootstrap.py check
    python3 tools/bootstrap/bootstrap.py install
    python3 tools/bootstrap/bootstrap.py install --from /media/usb
    python3 tools/bootstrap/bootstrap.py install --dry-run --json

Exit status: 0 when every entry that this host can satisfy is satisfied, 1 when
one is not, 2 for a usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 ships no TOML reader.
    tomllib = None

__all__ = ["main"]

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFEST = HERE / "toolchain.toml"

#: The host file the tracked ``.bazelrc`` imports, inside the local directory.
BAZELRC_NAME = "bazelrc"

#: The artifacts a host may already have written at the checkout root, and
#: where each one belongs. `check` reports one; this script never moves it.
LEGACY = (
    (".bazelrc.local", BAZELRC_NAME),
    ("profiles", "profiles"),
    ("compile_commands.json", "compile_commands.json"),
)

#: The repository-local directory, relative to the checkout root, when the
#: environment names none. ``python/nanochat_cpp/paths.py`` states the same pair
#: and ``bootstrap_test.py`` compares the two, so one directory has one name.
LOCAL_DIR_DEFAULT = ".nanochat"

#: The variable that names that directory instead. It is the repair a host needs
#: when the checkout is read-only or its filesystem is mounted ``noexec``.
LOCAL_DIR_ENV = "NANOCHAT_LOCAL_DIR"


def local_dir() -> Path:
    """The repository-local directory: ``NANOCHAT_LOCAL_DIR`` or `.nanochat`."""
    value = os.environ.get(LOCAL_DIR_ENV, "").strip()
    if not value:
        return REPO_ROOT / LOCAL_DIR_DEFAULT
    named = Path(value).expanduser()
    return named if named.is_absolute() else REPO_ROOT / named


def bazelrc() -> Path:
    """The host file the tracked ``.bazelrc`` imports."""
    return local_dir() / BAZELRC_NAME


def log_path() -> Path:
    """The log file: one per checkout, beside the artifacts it describes."""
    return local_dir() / "bootstrap.log"

#: The entry-point commands a manifest row may name. The test compares this set
#: with the command table of ``python/nanochat_cpp/_entry.py``.
GATES = ("build", "check", "lint", "test")

#: A digest is a sha256, written as hexadecimal.
SHA256 = re.compile(r"^[0-9a-f]{64}$")

#: The one package manager this script prints a command for. Ubuntu is the host
#: this tree supports, so a manifest row names Ubuntu package names, and this
#: name is the only place a manager appears: never in the pin file.
APT = "apt-get"

#: One version, which may have any number of dot-separated parts.
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")


class Failure(Exception):
    """A bootstrap error that ``main`` reports on one line."""


def log(message: str) -> None:
    """Append one line to the log, and create its directory once."""
    path = log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    except OSError:
        return


def say(message: str) -> None:
    """Print one progress line and log it."""
    print(message, flush=True)
    log(message)


def warn(message: str) -> None:
    """Print one problem line and log it."""
    print(message, file=sys.stderr, flush=True)
    log(message)


def expand(text: str) -> Path:
    """A manifest path with ``~`` expanded."""
    return Path(text).expanduser()


def expand_local(text: str) -> Path:
    """A manifest path with ``{local}`` and ``~`` expanded."""
    return expand(text.replace("{local}", str(local_dir())))


def load_manifest(path: Path | None = None) -> list[dict]:
    """Every entry of the manifest, in file order.

    The manifest is a table of entries plus a ``version`` integer, so the order
    a reader sees is the order the file states, which is the report order.
    """
    manifest = Path(path) if path else MANIFEST
    if tomllib is None:
        raise Failure("reading the pin file needs Python 3.11 or newer")
    try:
        with open(manifest, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise Failure(f"no manifest at {manifest}") from None
    except tomllib.TOMLDecodeError as failure:
        raise Failure(f"{manifest}: {failure}") from None
    entries = [value for key, value in data.items() if key != "version"]
    if not entries:
        raise Failure(f"{manifest}: no entries")
    return entries


def version_of(text: str, pattern: str) -> str:
    """The version a probe printed, or ``""`` when the pattern misses."""
    found = re.search(pattern, text)
    return found.group(1) if found else ""


def as_tuple(text: str) -> tuple[int, ...]:
    """A version as a tuple of integers, so ``12.3.0`` compares above ``12``."""
    parts: list[int] = []
    for match in VERSION.finditer(text):
        parts += [int(piece) for piece in match.group(0).split(".")]
    return tuple(parts)


def compare(found: str, entry: dict) -> bool:
    """True when ``found`` satisfies the entry's ``enforce`` rule."""
    rule = entry.get("enforce", "exact")
    pin = str(entry.get("pin", ""))
    if rule == "exact":
        return found == pin
    if rule == "minimum":
        left, right = as_tuple(found), as_tuple(pin)
        return bool(left) and bool(right) and left >= right
    raise Failure(f"{entry.get('name')}: unknown enforce rule '{rule}'")


def installed(entry: dict) -> Path | None:
    """Where this script writes the entry's binary, or None when it writes none."""
    recipe = entry.get("download")
    return expand_local(recipe["dest"]) if recipe else None


def resolve(entry: dict) -> str | None:
    """The binary this host runs: the install directory first, then ``PATH``.

    The destination comes first, because a pinned tool must win over a copy
    another project left on ``PATH``. That order is also what keeps a host from
    editing a shell file: the directory this script installs into is searched
    without help from the environment.
    """
    destination = installed(entry)
    if destination is not None and destination.is_file():
        return str(destination)
    binary = entry.get("detect", {}).get("binary", "")
    return shutil.which(binary) if binary else None


def probe(entry: dict) -> tuple[str, str]:
    """The state of one entry on this host: its status and the version found.

    A status of ``ok`` means the entry is satisfied. ``missing`` means the
    binary is absent. ``mismatch`` means it is present with another version.
    """
    detect = entry.get("detect", {})
    path = resolve(entry)
    if not path:
        return "missing", ""
    arguments = detect.get("args", [])
    pattern = detect.get("pattern", "")
    if not arguments or not pattern:
        return "ok", ""
    result = subprocess.run([path, *arguments], capture_output=True, text=True,
                            check=False)
    found = version_of(result.stdout + result.stderr, pattern)
    if not found:
        return "mismatch", ""
    return ("ok" if compare(found, entry) else "mismatch"), found


def describe(entry: dict, status: str, found: str) -> str:
    """One report line: the state, the name, and the version."""
    name = entry.get("name", "")
    pin = str(entry.get("pin", ""))
    if status == "ok":
        detail = found or "present"
        return f"ok        {name:<16} {detail}"
    if status == "mismatch":
        return f"mismatch  {name:<16} {found or 'unknown'} is not {pin}"
    return f"missing   {name:<16} {entry.get('note', '')}".rstrip()


def digest_of(path: Path) -> str:
    """The sha256 of one file, as hexadecimal."""
    reading = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            reading.update(block)
    return reading.hexdigest()


def fetch(url: str, into: Path, source: Path | None) -> None:
    """Put the artifact at ``url`` into ``into``, or copy it from ``source``."""
    if source is not None:
        if not source.is_file():
            raise Failure(f"{url}: not in the offline directory ({source})")
        shutil.copyfile(source, into)
        return
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            into.write_bytes(response.read())
    except OSError as failure:
        raise Failure(f"{url}: {failure}") from None


def install_binary(entry: dict, offline: Path | None) -> bool:
    """Install one entry into the local directory. True when it wrote one."""
    recipe = entry.get("download")
    if not recipe:
        return False
    url = recipe["url"]
    destination = installed(entry)
    if entry.get("name") and probe(entry)[0] == "ok":
        return False
    name = Path(urllib.parse.urlparse(url).path).name
    source = (offline / name) if offline else None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as failure:
        raise Failure(f"cannot write {destination.parent}: {failure}; "
                      f"set {LOCAL_DIR_ENV} to a writable directory") from None
    # Stage beside the destination: a rename cannot cross a filesystem.
    with tempfile.TemporaryDirectory(prefix=".nanochat_bootstrap_",
                                     dir=destination.parent) as scratch:
        scratch_path = Path(scratch)
        fetched = scratch_path / "artifact"
        say(f"install   {entry.get('name')} {entry.get('pin')} "
            f"-> {destination}")
        fetch(url, fetched, source)
        expected = recipe.get("sha256", "")
        if not SHA256.match(expected):
            raise Failure(f"{url}: the manifest holds no sha256")
        found = digest_of(fetched)
        if found != expected:
            raise Failure(f"{url}: sha256 {found} is not {expected}; "
                          "nothing was installed")
        staged = scratch_path / "staged"
        if recipe.get("unpack") == "zip":
            member = recipe.get("member", "")
            with zipfile.ZipFile(fetched) as archive:
                try:
                    info = archive.getinfo(member)
                except KeyError:
                    raise Failure(f"{url}: no member '{member}'") from None
                staged.write_bytes(archive.read(member))
            mode = (info.external_attr >> 16) & 0o777
        else:
            shutil.copyfile(fetched, staged)
            mode = 0o755
        staged.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP |
                     stat.S_IROTH | stat.S_IXOTH)
        try:
            os.replace(staged, destination)
        except OSError as failure:
            raise Failure(f"cannot write {destination}: {failure}; set "
                          f"{LOCAL_DIR_ENV} to a writable directory") from None
    return True


def offline_directory(value: str | None) -> Path | None:
    """The offline directory a caller named, checked once."""
    if not value:
        return None
    directory = expand(value)
    if not directory.is_dir():
        raise Failure(f"no offline directory at {directory}")
    return directory


def host_block(entries: list[dict]) -> list[str]:
    """The step for each entry this host supplies itself.

    The command when the pin file names packages and this host has ``apt-get``,
    and the entry's own description otherwise.
    """
    lines: list[str] = []
    for entry in entries:
        if probe(entry)[0] == "ok":
            continue
        step = install_command(entry) or str(entry.get("host", ""))
        if not step:
            continue
        lines.append(f"  {entry.get('name')} {entry.get('pin')}")
        lines.append(f"    {step}")
    return lines


def install_command(entry: dict) -> str:
    """The command that installs one entry's packages, or "" when none applies.

    Ubuntu is the host this tree supports, so the pin file names Ubuntu package
    names and this function names the one manager that installs them. The
    command is printed and never run: this script writes only in the local
    directory.
    """
    names = entry.get("packages") or []
    if not names or not shutil.which(APT):
        return ""
    prefix = "" if os.geteuid() == 0 else "sudo "
    return f"{prefix}{APT} install -y {' '.join(names)}"


def write_bazelrc(entries: list[dict]) -> bool:
    """Write the compiler pin to the host file when this host needs one.

    Two cases need the pin. A host with the CUDA toolkit needs it because CUDA
    12.0 rejects the distribution default gcc 13. A host with no unversioned
    ``gcc`` needs it because Bazel's autoconfiguration looks for that one name,
    and an Ubuntu ``apt-get install gcc-12 g++-12`` writes ``gcc-12`` alone.

    The tracked ``.bazelrc`` selects no compiler on purpose, so a host whose
    plain ``gcc`` answers builds unchanged and writes nothing. An existing file
    is left alone, because a host may have stated more than this one choice.
    """
    if bazelrc().exists():
        return False
    compilers = {entry["detect"].get("binary"): entry for entry in entries
                 if entry.get("detect")}
    gcc = next((entry for binary, entry in compilers.items()
                if binary and binary.startswith("gcc")), None)
    toolkit = compilers.get("nvcc")
    if gcc is None or probe(gcc)[0] != "ok":
        return False
    with_toolkit = toolkit is not None and probe(toolkit)[0] == "ok"
    if not with_toolkit and shutil.which("gcc"):
        return False
    cc = resolve(gcc) or shutil.which("gcc-12") or "/usr/bin/gcc-12"
    cxx = shutil.which("g++-12") or cc.replace("gcc", "g++", 1)
    body = (
        "# Written by tools/bootstrap/bootstrap.py.\n"
        "#\n"
        "# CUDA 12.0 rejects the default gcc, so a device build pins this pair.\n"
        "# Bazel also looks for one `gcc` name, and a host with `gcc-12` alone\n"
        "# has none. The tracked `.bazelrc` selects no compiler, and this file\n"
        "# is the host's own statement. It is never tracked.\n"
        "# See docs/prerequisites.md.\n"
        f"build --repo_env=CC={cc}\n"
        f"build --repo_env=CXX={cxx}\n")
    bazelrc().parent.mkdir(parents=True, exist_ok=True)
    bazelrc().write_text(body, encoding="utf-8")
    return True


def legacy() -> list[tuple[Path, Path]]:
    """The artifacts a host left at the checkout root, and where each belongs.

    A host that ran an older bootstrap keeps its compiler pin and its records
    there. This report is the whole answer: the script owns the local
    directory, so it creates and replaces files in that directory only, and a
    person moves what they wrote themselves.
    """
    found: list[tuple[Path, Path]] = []
    for name, target in LEGACY:
        source = REPO_ROOT / name
        destination = local_dir() / target
        if source.exists() and not destination.exists():
            found.append((source, destination))
    return found


def report(entries: list[dict], only_installable: bool = False) -> int:
    """Print the state of every entry. The status the command returns.

    ``check`` returns a failure for every entry that is not satisfied, because
    an honest report is the point of it. ``install`` returns a failure only for
    an entry this script can install, because an entry with no ``download`` is
    the caller's step and not a failure of the install.
    """
    failures = 0
    for entry in entries:
        status, found = probe(entry)
        line = describe(entry, status, found)
        if status == "ok":
            print(line)
        else:
            warn(line)
        if status == "ok":
            continue
        if only_installable and not entry.get("download"):
            continue
        failures += 1
    return 1 if failures else 0


def warm() -> int:
    """Build once through the entry point, which applies the sandbox."""
    entry = REPO_ROOT / "tools" / "nanochat"
    say(f"warm      {entry} build")
    return subprocess.run([str(entry), "build"], check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand. ``check`` is the default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check",
                        choices=("check", "install"))
    parser.add_argument("--manifest", default="",
                        help="the pin file (default: the one beside this)")
    parser.add_argument("--from", dest="offline", default="",
                        help="read the artifacts from a directory, not the "
                             "network")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what install would do, and change nothing")
    parser.add_argument("--write-bazelrc", action="store_true",
                        help="write the compiler pin to the host file, once")
    parser.add_argument("--warm", action="store_true",
                        help="run one build through the entry point afterwards")
    parser.add_argument("--json", action="store_true",
                        help="report the state as one JSON document")
    arguments = parser.parse_args(argv)
    try:
        entries = load_manifest(expand(arguments.manifest)
                                if arguments.manifest else None)
        offline = offline_directory(arguments.offline)
        if arguments.json:
            state = {}
            for entry in entries:
                status, found = probe(entry)
                state[entry.get("name", "")] = {
                    "status": status,
                    "found": found,
                    "pin": str(entry.get("pin", "")),
                    "path": resolve(entry) or "",
                    "command": install_command(entry),
                    "host": str(entry.get("host", "")),
                }
            print(json.dumps(state, indent=2))
            # A leftover at the checkout root is a failure this report carries
            # in its status alone, so one document stays one document.
            if legacy():
                return 1
            return report_silent(state)
        if arguments.action == "install":
            for entry in entries:
                if arguments.dry_run:
                    status, found = probe(entry)
                    if status != "ok":
                        say(describe(entry, status, found))
                    continue
                install_binary(entry, offline)
            if arguments.write_bazelrc and not arguments.dry_run:
                if write_bazelrc(entries):
                    say(f"install   compiler pin written to {bazelrc()}")
        status = report(entries,
                        only_installable=arguments.action == "install")
        for source, destination in legacy():
            warn(f"legacy    {source.name:<16} move it to {destination}")
            status = 1
        block = host_block(entries)
        if block:
            print("\nThis host supplies these itself, and this script runs no "
                  "installer for them:")
            print("\n".join(block))
        if status == 0 and arguments.warm:
            return warm()
        if status == 0:
            print("\nNext: tools/nanochat lint && tools/nanochat test")
        return status
    except Failure as failure:
        warn(f"bootstrap: {failure}")
        return 1
    except KeyboardInterrupt:
        warn("bootstrap: stopped")
        return 1


def report_silent(state: dict) -> int:
    """The exit status for a JSON report: 1 when a required entry is not ok."""
    for value in state.values():
        if value["status"] != "ok":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
