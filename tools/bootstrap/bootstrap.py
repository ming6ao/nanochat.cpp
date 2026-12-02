#!/usr/bin/env python3
"""Install the host toolchain a clean machine needs, without root.

usage: python3 tools/bootstrap/bootstrap.py [check|install|pin] [options]

``check`` reports. ``install`` installs. ``pin`` rewrites the digest table.
Neither of the first two needs root: a package set is downloaded into the local
directory and unpacked there with ``dpkg-deb -x``, which runs no script.
``host_packages.py`` states the mechanism.

An entry this host already satisfies is used as it stands, so a system compiler
and a system toolkit are left alone. An entry with an ``apt`` table is installed
into the local directory when its probe fails. A toolkit set resolves only
where a repository this host can read carries the pinned series; 26.04 is the
release that does not, because NVIDIA's repository for it starts at 13.x and the
pinned 12.9 headers do not compile against its glibc. That host reads the
toolkit entry's ``host`` description, and ``install`` reports it instead of
failing on it. What neither rule reaches carries a ``host`` description, and the
script prints it.

Everything is written into one directory: ``.nanochat`` beside this checkout, or
the directory ``NANOCHAT_LOCAL_DIR`` names. No file a host wrote at the checkout
root is moved, because the script owns the local directory only.

Standard library only: a clean machine has no ``nanochat_cpp`` package, so this
module imports nothing from the tree. It is not a command of ``tools/nanochat``,
because a command that installs software has a different trust model from a
command that runs a sandboxed job. See ``AGENTS.md``.

    python3 tools/bootstrap/bootstrap.py check
    python3 tools/bootstrap/bootstrap.py install
    python3 tools/bootstrap/bootstrap.py install --from /media/usb
    python3 tools/bootstrap/bootstrap.py install --without gcc-12
    python3 tools/bootstrap/bootstrap.py install --dry-run --json
    python3 tools/bootstrap/bootstrap.py pin --release 22.04,24.04,26.04

``--without NAME`` states that this host supplies an entry itself: the entry is
neither installed nor reported, so a host with its own compiler or no device
installs only the pins it lacks. A name the pin file does not hold is a usage
error, because a typo must not silently keep an entry that the run then tries to
install.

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

import host_packages

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 ships no TOML reader.
    tomllib = None

__all__ = ["main"]

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFEST = HERE / "toolchain.toml"

#: The digests of the packages a clean host installs, which ``pin`` writes.
LOCK = HERE / "packages.lock.toml"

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

#: One version, which may have any number of dot-separated parts.
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")


#: The one error type of this directory. ``host_packages`` raises it too, so
#: one failure has one report line.
Failure = host_packages.Failure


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
    binary = entry.get("detect", {}).get("binary", "")
    if not binary:
        return None
    destination = installed(entry)
    if destination is not None and destination.is_file():
        return str(destination)
    local = local_dir() / "toolchain" / "bin" / binary
    if local.is_file():
        return str(local)
    return shutil.which(binary)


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


def host_block(entries: list[dict],
               host: host_packages.Host | None = None) -> list[str]:
    """The step for each entry this host must still supply itself.

    A package set this script can unpack needs no step, and an entry that a
    probe satisfies needs none either. What remains is a host with no package
    manager, a caller who named an offline directory, or a release no repository
    covers: the entry's own description is the answer.
    """
    lines: list[str] = []
    for entry in entries:
        if probe(entry)[0] == "ok":
            continue
        if installable(entry, host):
            continue
        step = str(entry.get("host", ""))
        if not step:
            continue
        lines.append(f"  {entry.get('name')} {entry.get('pin')}")
        lines.append(f"    {step}")
    return lines


def write_bazelrc(entries: list[dict]) -> bool:
    """Write the compiler pin into the host file when this host needs one.

    Two cases need the pin. A host with the CUDA toolkit needs it because CUDA
    12.0 rejects the distribution default gcc 13. A host with no unversioned
    ``gcc`` needs it because Bazel's autoconfiguration looks for that one name,
    and an Ubuntu ``apt-get install gcc-12 g++-12`` writes ``gcc-12`` alone.

    The tracked ``.bazelrc`` selects no compiler on purpose, so a host whose
    plain ``gcc`` answers builds unchanged and writes nothing. A file that
    already states a compiler is left alone, because a host may have stated
    more than this one choice. A file that states anything else keeps it and
    gains these two lines: ``install`` writes the toolkit path into the same
    file first, and one host file is what `.bazelrc` imports.
    """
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
    path = bazelrc()
    rows = path.read_text(encoding="utf-8").splitlines() if path.is_file() \
        else []
    if any(row.startswith("build --repo_env=CC=") for row in rows):
        return False
    cc = resolve(gcc) or shutil.which("gcc-12") or "/usr/bin/gcc-12"
    cxx = shutil.which("g++-12") or cc.replace("gcc", "g++", 1)
    body = [
        "# Written by tools/bootstrap/bootstrap.py.",
        "#",
        "# CUDA 12.0 rejects the default gcc, so a device build pins this pair.",
        "# Bazel also looks for one `gcc` name, and a host with `gcc-12` alone",
        "# has none. The tracked `.bazelrc` selects no compiler, and this file",
        "# is the host's own statement. It is never tracked.",
        "# See docs/prerequisites.md.",
        f"build --repo_env=CC={cc}",
        f"build --repo_env=CXX={cxx}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*rows, *([""] if rows else []), *body]) + "\n",
                    encoding="utf-8")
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


def installable(entry: dict, host: host_packages.Host | None) -> bool:
    """True when this host can install the entry's package set.

    A toolkit repository that serves no series this tree pins makes the entry
    the host's own step, so `install` reports it and does not fail on it.
    """
    table = entry.get("apt") or {}
    return bool(table) and host_packages.can_install(host, table)


def this_host() -> host_packages.Host | None:
    """This host, or None when it is one the package sets cannot serve."""
    try:
        return host_packages.read_host()
    except Failure:
        return None


def report(entries: list[dict], only_installable: bool = False,
           host: host_packages.Host | None = None) -> int:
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
        if only_installable and not (entry.get("download")
                                     or installable(entry, host)):
            continue
        failures += 1
    return 1 if failures else 0


def skip(entries: list[dict], names: list[str]) -> tuple[list[dict], list[str]]:
    """The entries a caller keeps, and the names the pin file does not hold.

    ``--without`` states that this host supplies an entry itself, so the entry
    is neither installed nor reported. The unknown names come back for the
    caller to refuse: a typo must not silently keep an entry that the run then
    tries to install.
    """
    dropped = {name for name in names if name}
    kept = [entry for entry in entries
            if str(entry.get("name", "")) not in dropped]
    known = {str(entry.get("name", "")) for entry in entries}
    return kept, sorted(dropped - known)


def warm() -> int:
    """Build once through the entry point, which applies the sandbox."""
    entry = REPO_ROOT / "tools" / "nanochat"
    say(f"warm      {entry} build")
    return subprocess.run([str(entry), "build"], check=False).returncode


def apt_plan(entry: dict, host: host_packages.Host | None = None) -> dict:
    """The package plan one entry states, for a JSON report.

    The names are the entry's own pinned names, and ``installable`` is this
    host's answer about them.
    """
    table = entry.get("apt") or {}
    if not table:
        return {}
    return {"section": str(table.get("section", "")),
            "packages": host_packages.expand_names(
                [str(name) for name in table.get("packages", [])], table),
            "destination": str(table.get("dest", "")),
            "installable": host_packages.can_install(host, table)}


def write_cuda_path(entry: dict) -> bool:
    """State the unpacked toolkit in the host file. True when it wrote a line.

    ``rules_cuda`` reads ``CUDA_PATH`` from its repository environment, and
    ``--repo_env`` states one. A line this wrote before is replaced, so the
    file keeps one statement.
    """
    table = entry.get("apt") or {}
    if not table:
        return False
    destination = host_packages.expand_path(str(table.get("dest", "")), table,
                                            local_dir())
    if not (destination / "bin/nvcc").is_file():
        return False
    marker = "build --repo_env=CUDA_PATH="
    path = bazelrc()
    rows = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    rows = [row for row in rows if not row.startswith(marker)]
    rows.append(f"{marker}{destination}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return True


def install_packages(entry: dict, host: host_packages.Host,
                     dry_run: bool) -> None:
    """Install one entry's package set into the local directory."""
    table = entry.get("apt") or {}
    lock = host_packages.load_lock(LOCK)
    if not host_packages.install_entry(entry, local_dir(), host, lock, dry_run):
        return
    destination = host_packages.expand_path(str(table.get("dest", "")), table,
                                            local_dir())
    say(f"install   {entry.get('name')} {entry.get('pin')} -> {destination}")
    if str(table.get("section", "")) == "cuda" and write_cuda_path(entry):
        say(f"install   toolkit path written to {bazelrc()}")


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand. ``check`` is the default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check",
                        choices=("check", "install", "pin"))
    parser.add_argument("--manifest", default="",
                        help="the pin file (default: the one beside this)")
    parser.add_argument("--from", dest="offline", default="",
                        help="read the artifacts from a directory, not the "
                             "network")
    parser.add_argument("--release", default="22.04,24.04,26.04",
                        help="the releases `pin` reads (default: all three)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what install would do, and change nothing")
    parser.add_argument("--write-bazelrc", action="store_true",
                        help="write the compiler pin to the host file, once")
    parser.add_argument("--warm", action="store_true",
                        help="run one build through the entry point afterwards")
    parser.add_argument("--json", action="store_true",
                        help="report the state as one JSON document")
    parser.add_argument("--without", action="append", default=[],
                        metavar="NAME",
                        help="skip one entry by name; this host supplies it, "
                             "so it is neither installed nor reported")
    arguments = parser.parse_args(argv)
    try:
        entries = load_manifest(expand(arguments.manifest)
                                if arguments.manifest else None)
        offline = offline_directory(arguments.offline)
        if arguments.action == "pin" and arguments.without:
            parser.error("--without does not apply to `pin`: the lock file "
                         "covers every entry")
        if arguments.action != "pin" and arguments.without:
            names = [item.strip() for value in arguments.without
                     for item in value.split(",") if item.strip()]
            available = [str(entry.get("name", "")) for entry in entries]
            entries, unknown = skip(entries, names)
            if unknown:
                parser.error(f"--without names no entry: "
                             f"{', '.join(unknown)}; the pin file holds "
                             f"{', '.join(available)}")
        if arguments.action == "pin":
            releases = [item.strip() for item in arguments.release.split(",")
                        if item.strip()]
            host_packages.generate(entries, local_dir(), LOCK, releases)
            say(f"pin       {LOCK} written")
            return 0
        host = this_host()
        if arguments.json:
            state = {}
            for entry in entries:
                status, found = probe(entry)
                state[entry.get("name", "")] = {
                    "status": status,
                    "found": found,
                    "pin": str(entry.get("pin", "")),
                    "path": resolve(entry) or "",
                    "apt": apt_plan(entry, host),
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
                if probe(entry)[0] == "ok":
                    continue
                table = entry.get("apt") or {}
                # A host this script cannot read fails here, as it did before,
                # but a host whose repository serves no toolkit does not: the
                # entry is that host's own step, and the report says so.
                usable = bool(table) and offline is None
                if usable and host is None:
                    host = host_packages.read_host()
                if arguments.dry_run:
                    if usable and installable(entry, host):
                        install_packages(entry, host, True)
                    continue
                if entry.get("download"):
                    install_binary(entry, offline)
                elif usable and installable(entry, host):
                    install_packages(entry, host, False)
            if arguments.write_bazelrc and not arguments.dry_run:
                if write_bazelrc(entries):
                    say(f"install   compiler pin written to {bazelrc()}")
        status = report(entries,
                        only_installable=arguments.action == "install",
                        host=host)
        for source, destination in legacy():
            warn(f"legacy    {source.name:<16} move it to {destination}")
            status = 1
        block = host_block(entries, host)
        if block:
            print("\nThis host must supply these itself:")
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
