"""Install a host package set into the repository-local directory, without root.

The script reads the host release, resolves the packages a clean host needs,
downloads them into the local directory, checks each digest against
``packages.lock.toml``, and unpacks them with ``dpkg-deb -x``, which runs no
maintainer script. Nothing here needs root, and nothing is written outside the
local directory.

Standard library only, because a clean machine has no ``nanochat_cpp`` package.
``bootstrap.py`` is the command, and ``docs/prerequisites.md`` is the document.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

__all__ = ["Failure", "Host", "read_host", "install_entry", "generate"]

#: The NVIDIA repository for each host key.
CUDA_REPOSITORIES = {
    "ubuntu2204": "https://developer.download.nvidia.com/compute/cuda/repos/"
                  "ubuntu2204/x86_64/",
    "ubuntu2404": "https://developer.download.nvidia.com/compute/cuda/repos/"
                  "ubuntu2404/x86_64/",
    "wsl-ubuntu": "https://developer.download.nvidia.com/compute/cuda/repos/"
                  "wsl-ubuntu/x86_64/",
    "ubuntu2604": "https://developer.download.nvidia.com/compute/cuda/repos/"
                  "ubuntu2604/x86_64/",
}

#: The NVIDIA repository that carries the toolkit series the pin file names,
#: per host repository. Nearly every host reads its own, and `wsl-ubuntu` is one
#: repository for every WSL2 host. `ubuntu2604` is absent on purpose, for two
#: reasons that point the same way: NVIDIA's `ubuntu2604` repository starts at
#: 13.x, and the pinned 12.9 headers do not compile against 26.04's glibc 2.43,
#: which declares `sinpi`, `cospi`, and `rsqrt` with `noexcept` where CUDA's
#: `math_functions.h` declares them without. A body compiled with `nvcc` 12.9
#: against those headers fails with "exception specification is incompatible".
#: So a 26.04 host is a toolkit-free host until the tree moves to a 13.x
#: series, and the toolkit entry's `host` step is its answer.
TOOLKIT_SOURCES = {
    "ubuntu2204": "ubuntu2204",
    "ubuntu2404": "ubuntu2404",
    "wsl-ubuntu": "wsl-ubuntu",
}

#: The Ubuntu archive, and the release each supported version names.
ARCHIVE = "http://archive.ubuntu.com/ubuntu/"
SUITES = {"22.04": "ubuntu2204", "24.04": "ubuntu2404",
          "26.04": "ubuntu2604"}
CODENAMES = {"22.04": "jammy", "24.04": "noble", "26.04": "resolute"}

#: The archive components. `gcc-12` is in universe.
COMPONENTS = ("main", "universe")

#: The index directories one release may publish. Ubuntu 26.04 adds
#: `amd64v3`, which apt reads on a CPU that supports it, so the lock file
#: names both variants. An older release publishes the plain one only.
ARCHITECTURES = ("binary-amd64", "binary-amd64v3")

#: The package that signs the NVIDIA repository, and the one architecture this
#: tree builds on.
KEYRING = "cuda-keyring_1.1-1_all.deb"
ARCHITECTURE = "x86_64"

#: The top-level names the merged `/usr` layout points into `usr/`.
MERGED = ("bin", "sbin", "lib", "lib64")

#: A digest is a sha256, as hexadecimal.
DIGEST_LENGTH = 64

#: The variable that names another installed set, and the default one.
STATUS_ENV = "NANOCHAT_BOOTSTRAP_STATUS"
STATUS_DEFAULT = Path("/var/lib/dpkg/status")


class Failure(Exception):
    """A bootstrap error that the caller reports on one line."""


class Host:
    """This host: its release, its archive suite, and its CUDA repository."""

    def __init__(self, release: str, base: str, cuda: str, arch: str,
                 wsl: bool) -> None:
        self.release = release
        self.base = base
        self.cuda = cuda
        self.arch = arch
        self.wsl = wsl

    @property
    def key(self) -> str:
        """The lock section that holds this host's compiler packages."""
        return f"compiler.{self.base}"

    @property
    def toolkit(self) -> str:
        """The repository that carries the pinned toolkit series, or ``""``.

        Empty means no repository this host can read serves the series, so the
        toolkit entry's ``host`` step is the answer: 26.04 is that case, because
        the pinned 12.9 headers do not compile against its glibc.
        """
        return TOOLKIT_SOURCES.get(self.cuda, "")

    @property
    def cuda_key(self) -> str:
        """The lock section that holds this host's toolkit packages."""
        return f"cuda.{self.toolkit or self.cuda}"

    @property
    def serves_toolkit(self) -> bool:
        """True when a repository carries the pinned toolkit series."""
        return bool(self.toolkit)

    def __str__(self) -> str:
        where = "WSL2" if self.wsl else "native"
        return f"Ubuntu {self.release} {self.arch} ({where})"


def read_os_release(text: str) -> dict[str, str]:
    """The fields of an ``os-release`` file, with quotes removed."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        name, _, value = line.strip().partition("=")
        if name and not name.startswith("#") and value:
            fields[name] = value.strip().strip('"').strip("'")
    return fields


def read_host(os_release: str | None = None, kernel: str | None = None,
              machine: str | None = None) -> Host:
    """The host this script runs on, or a failure naming what it cannot serve.

    The arguments are the three inputs, so a test states a host instead of
    running on one.
    """
    if os_release is None:
        try:
            os_release = Path("/etc/os-release").read_text(encoding="utf-8")
        except OSError:
            raise Failure("no /etc/os-release: this script serves Ubuntu") \
                from None
    kernel = platform.release() if kernel is None else kernel
    machine = platform.machine() if machine is None else machine
    fields = read_os_release(os_release)
    if fields.get("ID") != "ubuntu":
        raise Failure(f"{fields.get('ID', 'this host')} is not Ubuntu; the "
                      f"tree supports Ubuntu {', '.join(sorted(SUITES))}")
    release = fields.get("VERSION_ID", "")
    if release not in SUITES:
        raise Failure(f"Ubuntu {release or 'unknown'} is not supported; the "
                      f"tree supports {', '.join(sorted(SUITES))}")
    if machine != ARCHITECTURE:
        raise Failure(f"{machine} is not supported; the repositories hold "
                      f"{ARCHITECTURE} packages only")
    wsl = "microsoft" in kernel.lower()
    base = SUITES[release]
    return Host(release, base, "wsl-ubuntu" if wsl else base, machine, wsl)


def installed_status() -> Path:
    """The installed set this run reads."""
    named = os.environ.get(STATUS_ENV, "")
    return Path(named) if named else STATUS_DEFAULT


def load_lock(path: Path) -> dict[str, dict[str, str]]:
    """The digest table: one section per repository, one row per file."""
    try:
        import tomllib
    except ModuleNotFoundError:
        raise Failure("reading the lock file needs Python 3.11 or newer") \
            from None
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError:
        raise Failure(f"no lock file at {path}; run `bootstrap.py pin`") \
            from None
    except tomllib.TOMLDecodeError as failure:
        raise Failure(f"{path}: {failure}") from None
    return {key: value for key, value in data.items() if key != "version"}


def write_lock(path: Path, sections: dict[str, dict[str, str]]) -> None:
    """Write the digest table, sorted, one line per file."""
    lines = [
        "# The digests of the packages a clean host installs.",
        "#",
        "# Generated by `python3 tools/bootstrap/bootstrap.py pin`. `install`",
        "# refuses a file this table does not name, so a row here is the pin",
        "# for one package. `toolchain.toml` states which packages each entry",
        "# needs, and which repository serves them.",
        "version = 1",
        "",
    ]
    for section in sorted(sections):
        lines.append(f'["{section}"]')
        lines.extend(f'"{name}" = "{sections[section][name]}"'
                     for name in sorted(sections[section]))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def known_digests(lock: dict[str, dict[str, str]], host: Host,
                  section: str) -> dict[str, str]:
    """The digests of one section, plus the other section's, for one host.

    A resolution may pull a file the other section names, so both are read.
    """
    wanted = host.key if section == "compiler" else host.cuda_key
    if not lock.get(wanted):
        raise Failure(f"{wanted} is missing from the lock file; this host is "
                      "not pinned, so run `bootstrap.py pin`")
    return {**lock.get(host.key, {}), **lock.get(host.cuda_key, {})}


def series_for(host: Host | None, apt: dict) -> str:
    """The series one package set resolves to on this host, or ``""``.

    A set that names no ``series`` needs none. A toolkit set resolves to the
    series the pin file states when a repository carries it, and to nothing
    when none does, so that host reads the entry's ``host`` step.
    """
    if "series" not in apt:
        return ""
    if host is None or not host.serves_toolkit:
        return ""
    return str(apt["series"])


def can_install(host: Host | None, apt: dict) -> bool:
    """True when this host can resolve the set.

    A set that names no series needs none, and a toolkit set needs the series
    its repository serves.
    """
    return series_for(host, apt) != "" or "series" not in apt


def values(apt: dict, local: Path | None = None,
           series: str | None = None) -> dict[str, str]:
    """The fields an ``apt`` table may name: the series, dotted and dashed."""
    name = str(apt.get("series", "")) if series is None else series
    return {"local": str(local or ""), "v": name,
            "d": name.replace("-", ".")}


def expand_names(names: list[str], apt: dict,
                 series: str | None = None) -> list[str]:
    """The package names with the series filled in, so the pin stays short."""
    return [name.format(**values(apt, None, series)) for name in names]


def expand_path(text: str, apt: dict, local: Path,
                series: str | None = None) -> Path:
    """A destination or strip path, with ``{local}`` and the series filled in."""
    return Path(text.format(**values(apt, local, series))).expanduser()


def split_deb(name: str) -> tuple[str, str]:
    """The package name and version a file name states: ``name_version_arch``."""
    parts = name[:-4].split("_") if name.endswith(".deb") else []
    return (parts[0], parts[1]) if len(parts) >= 3 else (name, "0")


def provides(lock: dict[str, dict[str, str]], host: Host) -> dict[str, str]:
    """The packages this script supplies, as the package manager must see them.

    The toolkit declares a dependency on ``build-essential``, which is the host
    compiler and the C library headers. This script unpacks both, so the
    resolution is told they are there; otherwise a clean host downloads a
    second compiler that no target uses.
    """
    table = dict(split_deb(name) for name in lock.get(host.key, {}))
    table["build-essential"] = "0"
    return table


def installed_names(text: str) -> set[str]:
    """The package names a status file states."""
    return {line.split(":", 1)[1].strip() for line in text.splitlines()
            if line.startswith("Package:")}


def status_with(work: Path, installed: Path | None,
                supplied: dict[str, str]) -> Path:
    """A status file: the host's own set, plus what this script supplies.

    A name the host's own set already holds is kept as the host states it. The
    supplied version is the one the lock file pinned, which is the base suite's
    build, so restating it would tell the resolver that this host runs an older
    library than the one it has: every package the host installed from
    ``-updates`` then depends on a version that is no longer the installed one,
    and the resolution stops with unmet dependencies. The supplied rows are for
    a clean host, which holds none of them.
    """
    text = ""
    if installed is not None and installed.is_file():
        text = installed.read_text(encoding="utf-8", errors="replace")
    text = text.strip("\n")
    present = installed_names(text)
    if text:
        text += "\n\n"
    for name in sorted(supplied):
        if name in present:
            continue
        text += (f"Package: {name}\nStatus: install ok installed\n"
                 f"Version: {supplied[name]}\nArchitecture: amd64\n\n")
    path = work / "status"
    path.write_text(text, encoding="utf-8")
    return path


def fetch(url: str, into: Path) -> None:
    """Download one file into ``into``."""
    into.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            into.write_bytes(response.read())
    except OSError as failure:
        raise Failure(f"{url}: {failure}") from None


def sources(work: Path, host: Host, with_cuda: bool) -> None:
    """Write the private ``sources.list``, and the keyring its CUDA line names."""
    lines = [f"deb {ARCHIVE} {CODENAMES[host.release]} {component}"
             for component in COMPONENTS]
    if with_cuda:
        if not host.serves_toolkit:
            raise Failure(f"{host}: no NVIDIA repository carries the pinned "
                          "toolkit series")
        keyring = work / "keyring"
        fetch(f"{CUDA_REPOSITORIES[host.toolkit]}{KEYRING}", keyring)
        unpack_deb(keyring, work / "keyring-root")
        trusted = work / "keyring-root/usr/share/keyrings/cuda-archive-keyring.gpg"
        if not trusted.is_file():
            raise Failure(f"{KEYRING}: no keyring at {trusted}")
        lines.append(f"deb [signed-by={trusted}] "
                     f"{CUDA_REPOSITORIES[host.toolkit]} /")
    (work / "sources.list").write_text("\n".join(lines) + "\n", encoding="utf-8")


def apt(work: Path, host: Host, arguments: list[str],
        status: Path | None, variants: bool = True) -> str:
    """Run ``apt-get`` against the private state in ``work``. Its output.

    ``variants`` selects the architecture variant the host's CPU supports,
    which is where `amd64v3` comes from, or states the plain architecture so
    the lock file pins both.
    """
    empty = work / "empty"
    for path in (empty, work / "state/lists/partial",
                 work / "cache/archives/partial"):
        path.mkdir(parents=True, exist_ok=True)
    options = ["-o", f"Dir::Etc::sourcelist={work / 'sources.list'}",
               "-o", f"Dir::Etc::sourceparts={empty}",
               "-o", f"Dir::Etc::preferences={empty / 'none'}",
               "-o", f"Dir::Etc::preferencesparts={empty}",
               "-o", f"Dir::State={work / 'state'}",
               "-o", f"Dir::State::status={status or installed_status()}",
               "-o", f"Dir::Cache={work / 'cache'}",
               "-o", f"Dir::Log={empty}",
               "-o", "APT::Get::List-Cleanup=0",
               "-o", "Debug::NoLocking=1"]
    if not variants:
        options += ["-o", "APT::Architecture-Variants="]
    result = subprocess.run(["apt-get", *options, *arguments],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise Failure(f"apt-get {arguments[0]}: "
                      f"{detail[-1] if detail else 'failed'}")
    return result.stdout


def prepare(work: Path, host: Host, with_cuda: bool) -> None:
    """Write the private state and read the indexes into it."""
    sources(work, host, with_cuda)
    apt(work, host, ["update"], None)


def resolve(work: Path, host: Host, packages: list[str],
            status: Path | None,
            variants: bool = True) -> list[tuple[str, int]]:
    """The files a resolution needs: each name and its size in bytes.

    ``--print-uris`` resolves without downloading, so a plan is one index read.
    """
    output = apt(work, host, ["install", "--download-only", "--print-uris",
                              "--no-install-recommends", "--no-upgrade",
                              "-y", *packages], status, variants)
    files: list[tuple[str, int]] = []
    for line in output.splitlines():
        parts = line.split(" ")
        if not line.startswith("'") or len(parts) < 3:
            continue
        path = urllib.parse.urlparse(parts[0].strip("'")).path
        name = Path(urllib.parse.unquote(path)).name
        if name:
            files.append((name, int(parts[2]) if parts[2].isdigit() else 0))
    return files


def resolve_every_variant(work: Path, host: Host, packages: list[str],
                          status: Path | None) -> list[tuple[str, int]]:
    """The files a resolution needs, for the plain architecture and the host's.

    Ubuntu 26.04 publishes `amd64v3` indexes beside `amd64`, and apt reads the
    variant this CPU supports. The lock file holds both, so a host without the
    newer variant installs the same set from its own name.
    """
    files = resolve(work, host, packages, status)
    known = {name for name, _ in files}
    return files + [item for item in
                    resolve(work, host, packages, status, variants=False)
                    if item[0] not in known]


def verify(names: list[str], known: dict[str, str], where: str) -> None:
    """Refuse a file the lock does not name, before any byte moves."""
    missing = sorted(name for name in names if name not in known)
    if missing:
        raise Failure(f"{where}: the lock file names no digest for "
                      f"{', '.join(missing)}; run `bootstrap.py pin`")


def digest_of(path: Path) -> str:
    """The sha256 of one file, as hexadecimal."""
    reading = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            reading.update(block)
    return reading.hexdigest()


def download(work: Path, host: Host, packages: list[str],
             status: Path | None, known: dict[str, str]) -> list[Path]:
    """Fetch the set into the private cache, and check every digest.

    The cache names a file with the epoch its version carries, and the index
    does not, so the check reads the bytes and not the name.
    """
    apt(work, host, ["install", "--download-only", "--no-install-recommends",
                     "--no-upgrade", "-y", *packages], status)
    files = sorted((work / "cache/archives").glob("*.deb"))
    allowed = {digest for digest in known.values()
               if len(digest) == DIGEST_LENGTH}
    for path in files:
        found = digest_of(path)
        if found not in allowed:
            raise Failure(f"{urllib.parse.unquote(path.name)}: sha256 {found} "
                          "is not in the lock file; nothing was installed")
    return files


def unpack_deb(deb: Path, into: Path) -> None:
    """Extract one package with ``dpkg-deb -x``, which runs no script."""
    into.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["dpkg-deb", "-x", str(deb), str(into)],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise Failure(f"{deb.name}: {result.stderr.strip() or 'unpack failed'}")


def unpack(files: list[Path], destination: Path, strip: str) -> None:
    """Unpack the set into ``destination``, keeping the subtree ``strip``.

    A ``strip`` makes one subtree the destination, which is how a toolkit
    becomes its own root. No ``strip`` keeps the whole root, which is what a
    compiler needs: its C library lives in ``lib/`` as well as in ``usr/lib/``.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nanochat_unpack_",
                                     dir=destination.parent) as scratch:
        staging = Path(scratch) / "root"
        for deb in files:
            unpack_deb(deb, staging)
        if destination.exists():
            shutil.rmtree(destination)
        if strip:
            source = staging / strip
            if not source.is_dir():
                raise Failure(f"the packages hold no {strip}/ directory")
            shutil.move(str(source), str(destination))
            return
        destination.mkdir(parents=True)
        for child in sorted(staging.iterdir()):
            shutil.move(str(child), str(destination / child.name))
        # The packages assume the merged `/usr` layout, where `lib` names
        # `usr/lib`. Without those names the linker cannot follow the absolute
        # path inside `libm.so`.
        for name in MERGED:
            target = destination / "usr" / name
            link = destination / name
            if target.exists() and not (link.exists() or link.is_symlink()):
                link.symlink_to(Path("usr") / name)


def wrapper(destination: Path, apt: dict, local: Path,
            series: str | None = None) -> list[Path]:
    """Write one shell script per tool, and return them.

    A script is necessary where a symbolic link is not: a tool reads its own
    directory from ``argv[0]``, so a link that names another directory breaks
    the search path. ``exec`` passes the real path.

    A compiler set names a ``sysroot``, and its libraries are the unpacked ones:
    ``cc1plus`` needs the `libisl`, `libmpfr`, and `libmpc` beside it, which no
    host installs, because the distribution's own `gcc-12` uses its own copies.
    The script therefore states the tree's library directories as well, or a
    bare host cannot run the compiler it just unpacked.
    """
    bindir = str(apt.get("bin", "bin"))
    root = expand_path(str(apt["sysroot"]), apt, local, series) \
        if apt.get("sysroot") else None
    # A sysroot is stated only when the tree holds the C library headers: a
    # host that has them system wide keeps its own.
    sysroot = root is not None and (root / "usr/include/stdio.h").is_file()
    scripts: list[Path] = []
    for tool in (str(name) for name in apt.get("wrapper", [])):
        real = destination / bindir / tool
        if not real.is_file():
            raise Failure(f"{destination}: no {bindir}/{tool}")
        tail = f'exec "{real}" "--sysroot={root}" "$@"' if sysroot \
            else f'exec "{real}" "$@"'
        lines = [
            "#!/bin/sh",
            "# Written by tools/bootstrap/bootstrap.py. `install` replaces it.",
            f'PATH="{real.parent}:$PATH"',
        ]
        if sysroot:
            libs = [real.parent.parent / "lib/x86_64-linux-gnu",
                    real.parent.parent / "lib"]
            lines += [
                f'LD_LIBRARY_PATH="{":".join(str(path) for path in libs)}'
                '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
                "export PATH LD_LIBRARY_PATH",
            ]
        script = local / "toolchain/bin" / tool
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("\n".join([*lines, tail]) + "\n", encoding="utf-8")
        script.chmod(0o755)
        scripts.append(script)
    return scripts


def resolution_status(work: Path, host: Host,
                      lock: dict[str, dict[str, str]], section: str) -> Path:
    """The installed set one section resolves against.

    The compiler set is unpacked into the local directory and is never
    registered with the package manager, so the host's own packages are not its
    context: it resolves against a clean host, which is the set `pin` recorded.
    A host's newer C library otherwise contradicts the pinned `libc6-dev`, and
    apt refuses the pair as broken -- which is what a container image carries,
    and what any host with `-updates` packages has.

    The toolkit resolves against this host, because its dependencies are the
    host's: `build-essential` and the C library the compiler set supplies.
    """
    if section != "cuda":
        return Path("/dev/null")
    return status_with(work, installed_status(), provides(lock, host))


def install_entry(entry: dict, local: Path, host: Host,
                  lock: dict[str, dict[str, str]], dry_run: bool) -> bool:
    """Install one entry's package set. True when it wrote something.

    The lock decides what may be downloaded, so a package the repository adds
    fails here and not on a host that trusted the index.
    """
    table = entry.get("apt") or {}
    section = str(table.get("section", ""))
    series = series_for(host, table)
    packages = expand_names([str(name) for name in table.get("packages", [])],
                            table, series)
    if not section or not packages:
        raise Failure(f"{entry.get('name')}: the apt table is incomplete")
    if not can_install(host, table):
        raise Failure(f"{entry.get('name')}: {host} serves no "
                      f"{table.get('series')} package set; the host supplies "
                      "it")
    known = known_digests(lock, host, section)
    destination = expand_path(str(table.get("dest", "")), table, local, series)
    toolkit = section == "cuda"
    work = local / "apt" / section
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    prepare(work, host, toolkit)
    status = resolution_status(work, host, lock, section)
    files = resolve(work, host, packages, status)
    verify([name for name, _ in files], known, section)
    if dry_run:
        total = sum(size for _, size in files)
        print(f"plan      {entry.get('name')} {entry.get('pin')} -> "
              f"{destination}")
        print(f"          {host}: {len(files)} packages, {total / 1e6:.0f} MB")
        shutil.rmtree(work, ignore_errors=True)
        return False
    fetched = download(work, host, packages, status, known)
    strip = table.get("strip")
    if not fetched:
        print(f"skip      {entry.get('name')}: the installed set already holds "
              f"{' '.join(packages)}")
    else:
        unpack(fetched, destination,
               str(expand_path(str(strip), table, local, series))
               if strip else "")
        wrapper(destination, table, local, series)
    shutil.rmtree(work, ignore_errors=True)
    return bool(fetched)


def publishes_variants(url: str, suite: str) -> bool:
    """True when the release publishes an index per architecture variant."""
    address = (f"{url}dists/{suite}/{COMPONENTS[0]}/{ARCHITECTURES[-1]}/"
               "Packages.gz")
    request = urllib.request.Request(address, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=60):
            return True
    except OSError:
        return False


def index_digests(url: str, suite: str | None) -> dict[str, str]:
    """File name to sha256 for one repository, read from its own index.

    ``suite`` names a distribution repository, whose index sits under
    ``dists/``, once per component and architecture variant that release
    publishes. A flat repository, which is how NVIDIA publishes, keeps its
    index at the root.
    """
    if suite:
        addresses = [f"{url}dists/{suite}/{component}/{architecture}/"
                     "Packages.gz"
                     for component in COMPONENTS
                     for architecture in ARCHITECTURES]
    else:
        addresses = [f"{url}Packages.gz"]
    table: dict[str, str] = {}
    for address in addresses:
        try:
            with urllib.request.urlopen(address, timeout=300) as response:
                body = gzip.decompress(response.read())
        except urllib.error.HTTPError as failure:
            # A release that predates a variant publishes no index for it.
            if failure.code == 404 and address.endswith(
                    f"/{ARCHITECTURES[-1]}/Packages.gz"):
                continue
            raise Failure(f"{address}: {failure}") from None
        except OSError as failure:
            raise Failure(f"{address}: {failure}") from None
        for stanza in body.decode("utf-8", "replace").split("\n\n"):
            name = digest = ""
            for line in stanza.splitlines():
                if line.startswith("Filename: "):
                    name = Path(urllib.parse.unquote(line[10:].strip())).name
                elif line.startswith("SHA256: "):
                    digest = line[8:].strip()
            if name and digest:
                table[name] = digest
    return table


def generate(entries: list[dict], local: Path, path: Path,
             releases: list[str]) -> None:
    """Resolve every section against a clean host, and write the lock file.

    A clean host is ``/dev/null`` as the installed set, so a section holds a row
    for every package a new machine needs. One work directory per host serves
    both sections, and each index is read once. The toolkit section is named by
    the repository that carries the pinned series, so two releases that read
    one repository write one section. A host whose series no repository carries
    writes no section, so the entry is that host's own step.
    """
    for release in releases:
        if release not in SUITES:
            raise Failure(f"{release} is not supported; the tree supports "
                          f"{', '.join(sorted(SUITES))}")
    newest = max(releases)
    hosts = [Host(release, SUITES[release], SUITES[release], ARCHITECTURE,
                  False) for release in releases]
    hosts.append(Host(newest, SUITES[newest], "wsl-ubuntu", ARCHITECTURE, True))
    sections: dict[str, dict[str, str]] = {}
    archive: dict[str, dict[str, str]] = {}
    cuda: dict[str, dict[str, str]] = {}
    for host in hosts:
        work = local / "apt" / f"pin-{host.base}-{host.cuda}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        prepare(work, host, True)
        variants = publishes_variants(ARCHIVE, CODENAMES[host.release])
        if variants:
            # A release that publishes an index per architecture variant needs
            # both, because the lock file names both: apt reads the newer one
            # on a CPU that supports it, and a host without it resolves the
            # plain index that `apt-get update` also fetches here.
            apt(work, host, ["update"], None, variants=False)
        archive.setdefault(host.release,
                           index_digests(ARCHIVE, CODENAMES[host.release]))
        if host.serves_toolkit:
            cuda.setdefault(host.toolkit,
                            index_digests(CUDA_REPOSITORIES[host.toolkit],
                                          None))
        for entry in entries:
            table = entry.get("apt") or {}
            section = str(table.get("section", ""))
            if not section or not can_install(host, table):
                continue
            packages = expand_names(
                [str(name) for name in table.get("packages", [])], table,
                series_for(host, table))
            # The compiler is supplied before the toolkit is resolved, so the
            # toolkit section holds no archive package.
            status = Path("/dev/null") if section == "compiler" \
                else status_with(work, None, provides(sections, host))
            files = resolve_every_variant(work, host, packages, status) \
                if variants else resolve(work, host, packages, status)
            digests = dict(archive[host.release])
            if section == "cuda":
                digests.update(cuda[host.toolkit])
            missing = sorted(name for name, _ in files if name not in digests)
            if missing:
                raise Failure(f"{section}: no digest for {', '.join(missing)}")
            key = host.key if section == "compiler" else host.cuda_key
            sections[key] = {name: digests[name] for name, _ in files}
        shutil.rmtree(work, ignore_errors=True)
    write_lock(path, sections)
