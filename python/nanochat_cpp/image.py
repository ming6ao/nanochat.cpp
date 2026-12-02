"""The device-build image: one pinned toolchain, outside the checkout.

The loop belongs to the host. The CPU tier needs a compiler and three
downloaded tools, and the emulation tier compiles the device sources with that
same compiler, so neither has a toolchain that must agree with itself. The
device compile is the one step that does: ``nvcc``, the CUDA headers, and the C
library headers are one build. A host whose userspace is newer than the pinned
toolkit cannot produce it -- Ubuntu 26.04's glibc 2.43 declares ``sinpi``,
``cospi``, and ``rsqrt`` with ``noexcept`` where CUDA 12.9 declares them
without -- so that compile runs in an image instead of on the host.

The image is a toolchain, not an environment. The checkout, the Bazel home, and
the build lock stay the caller's, and the command runs as the caller's uid. What
the image adds is a ``PATH`` entry and a ``CUDA_PATH`` in the repository
environment: no copy of the tree, no daemon state, no second checkout to keep
in step. ``tools/image/README.md`` states the boundary and ``docs/sandbox.md``
states why the loop keeps the kernel primitives.

The image is built by ``tools/bootstrap/bootstrap.py install`` inside
``ubuntu:24.04``, so the pin file and the digest table stay the only owner of
which bits go in and no version appears twice. Its tag is the digest of those
three inputs, so a pin change changes the tag and ``status`` answers "does this
image still match the pins" the way ``bootstrap.py check`` answers it for the
host.

    tools/nanochat image build
    tools/nanochat image status
    tools/nanochat image run -- tools/nanochat test //tests:sim_api
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pwd
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from . import paths, sandbox

__all__ = ["build_argv", "main", "present", "run_argv", "runtime", "tag"]

#: The container runtimes this host may hold, the preferred one first.
RUNTIMES = ("docker", "podman")

#: Where the image keeps what the bootstrap installed, and the Bazel home whose
#: cache survives a run. ``bootstrap.py`` writes its host file beside them, and
#: that file is the one ``BAZELRC`` names, so `rules_cuda` reads the toolkit the
#: pins chose.
IMAGE_ROOT = "/opt/nanochat"
HOME = f"{IMAGE_ROOT}/home"

#: Where a run mounts the checkout. The mount path is not the caller's, because
#: a path is only guaranteed to be traversable by the host's own groups: a home
#: directory is `0750` on a default Ubuntu, and the runtime creates the missing
#: parents of a mount target as the image's `ubuntu` (1000) with that mode, so
#: the caller's uid cannot open its own tree by an absolute path. A path this
#: module chooses is `0755` and belongs to nobody.
MOUNT = "/work"

#: The base image. It states no toolkit: the pins do, and the bootstrap
#: installs it, so this line cannot drift from `toolchain.toml`.
BASE_IMAGE = "ubuntu:24.04"

#: The image name, and how much of the input digest the tag carries.
PREFIX = "nanochat-device"
TAG_DIGITS = 12

#: The sandbox profile a run gets when the caller names none. The device
#: compile is the step this image exists for, and `build` is that profile.
DEFAULT_PROFILE = "build"

#: The flag a rootless Podman run needs. Its default mapping puts the host user
#: at uid 0 inside the container, so a bind mount of the checkout would be
#: unwritable by the uid the run names; `keep-id` maps the caller's uid to
#: itself and the mount stays the caller's.
KEEP_ID = "--userns=keep-id"

#: The inputs whose digests name the image: the userspace, the installer, and
#: the pins. The installer is copied into the image, so its bytes are content
#: too -- a change there must retag the image, or `status` would answer for a
#: toolchain this image does not hold.
INPUTS = ("tools/image/Dockerfile",
          "tools/bootstrap/bootstrap.py",
          "tools/bootstrap/host_packages.py",
          "tools/bootstrap/toolchain.toml",
          "tools/bootstrap/packages.lock.toml")

USAGE = """tools/nanochat image <action> [options] [-- command...]

  build                      build the image from this checkout's pins
  status                     report the image the pins need, and whether the
                             runtime holds it
  run [options] -- <cmd...>  run one command inside the image

  --profile NAME             the sandbox profile whose memory, CPU, and pid
                             limits the container gets (default: build)
  --net host|deny            the container's network; the default is the
                             runtime's own
  --print                    print the command instead of running it

The image is the device compile's toolchain, not an environment: the checkout,
the Bazel home, and the build lock are the caller's. The GPU queue and the
session remain the host's, so a device job is submitted outside the container.
See tools/image/README.md.
"""


def _path(relative: str, root: Path | None = None) -> Path:
    """One of the image's inputs, from the checkout."""
    return (paths.ROOT if root is None else Path(root)) / relative


def runtime() -> str | None:
    """The container runtime on ``PATH``, or ``None``."""
    for name in RUNTIMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def rootless(engine: str) -> bool:
    """True when the runtime is Podman running without a root daemon.

    The two runtimes name the caller's identity differently. Docker and rootful
    Podman run a process as the uid ``--user`` states. A rootless Podman maps
    the host user to uid 0 inside instead, so the run states ``--userns=keep-id``
    and the mounted checkout stays writable by the caller.
    """
    if Path(engine).name != "podman":
        return False
    result = subprocess.run(
        [engine, "info", "--format", "{{.Host.Security.Rootless}}"],
        capture_output=True, text=True, check=False)
    return result.stdout.strip().lower() == "true"


def tag(root: Path | None = None) -> str:
    """The image tag: the digest of the installer and the pins.

    A pin change, or a change to the installer that consumes it, changes the
    tag, so an image built from older inputs cannot answer for the current ones
    and `status` says so.
    """
    digest = hashlib.sha256()
    for relative in INPUTS:
        digest.update(_path(relative, root).read_bytes())
    return f"{PREFIX}:{digest.hexdigest()[:TAG_DIGITS]}"


def build_argv(engine: str, name: str, root: Path | None = None) -> list[str]:
    """The command that builds the image from the checkout."""
    return [engine, "build", "--tag", name,
            "--file", str(_path(INPUTS[0], root)),
            str(paths.ROOT if root is None else Path(root))]


def _cpus(quota: str) -> str:
    """The CPU cap a quota states, clamped to this machine's count.

    A profile's quota is a budget: systemd reads `CPUQuota=400%` as a share of
    whatever the host has. A container reads `--cpus` as a hard cap and refuses
    a value above the machine's own, so a two-CPU host would fail every run on
    a profile tuned for four.
    """
    wanted = int(quota.rstrip("%")) / 100
    return f"{min(wanted, float(os.cpu_count() or 1)):.2f}"


def _limits(profile: str) -> list[str]:
    """The limits of one sandbox profile, as container flags.

    The container's processes belong to the daemon, not to the session, so the
    host's `nanochat.slice` budget does not reach them. The same numbers go on
    the container, read from the one profile table.
    """
    values = sandbox.profile_values(sandbox.load_profiles(), profile)
    limits = ["--memory", str(values["mem_max"])]
    quota = str(values.get("quota", ""))
    if quota.endswith("%") and quota[:-1].isdigit():
        limits += ["--cpus", _cpus(quota)]
    if values.get("pids"):
        limits += ["--pids-limit", str(values["pids"])]
    return limits


def _user() -> str:
    """The caller's name, for the tools inside that ask for one.

    The image holds no passwd entry for the caller's uid, and Bazel refuses to
    start without `$USER` or one.
    """
    name = os.environ.get("USER", "").strip()
    if name:
        return name
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return str(os.getuid())


def _mounted(root: Path) -> str:
    """The path a run mounts the checkout at."""
    return f"{MOUNT}/{root.name}"


def _workdir(root: Path, mounted: str) -> str:
    """The caller's directory when the checkout holds it, and the root else."""
    here = Path.cwd()
    if here == root:
        return mounted
    if root in here.parents:
        return f"{mounted}/{here.relative_to(root)}"
    return mounted


def _home(root: Path) -> Path:
    """The Bazel home the container mounts, so its cache outlives the run."""
    return paths.local_dir(root) / "image" / "home"


def _lock(environment: dict[str, str]) -> Path:
    """The build lock, which a container build shares with a host build."""
    return Path(environment.get("NANOCHAT_BUILD_LOCK",
                                "/tmp/nanochat-build.lock"))


def _prepare(root: Path, environment: dict[str, str]) -> None:
    """Create the mounts a run needs: the Bazel home and the build lock."""
    _home(root).mkdir(parents=True, exist_ok=True)
    lock = _lock(environment)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch(exist_ok=True)


def run_argv(engine: str, name: str, command: list[str], *,
             profile: str = DEFAULT_PROFILE, net: str | None = None,
             root: Path | None = None,
             environ: dict[str, str] | None = None) -> list[str]:
    """The command that runs ``command`` inside the image.

    The mounts are the caller's own directories and the process runs as the
    caller's uid, so the files it writes belong to the caller. The tree appears
    at :data:`MOUNT`, not at its own path, because a home directory is not
    traversable by anything but the host's own groups. The build lock is mounted
    because one tree has one writer: a container build and a host build must not
    interleave, even though they use separate output bases.
    """
    root = paths.ROOT if root is None else Path(root)
    environment = dict(os.environ if environ is None else environ)
    home = _home(root)
    lock = _lock(environment)
    mounted = _mounted(root)
    argv = [engine, "run", "--rm", "--interactive",
            *([KEEP_ID] if rootless(engine) else []),
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--workdir", _workdir(root, mounted),
            "--volume", f"{root}:{mounted}",
            "--volume", f"{home}:{HOME}",
            "--volume", f"{lock}:{lock}",
            "--env", f"HOME={HOME}",
            "--env", f"USER={_user()}",
            "--env", f"LOGNAME={_user()}",
            "--env", f"NANOCHAT_BUILD_LOCK={lock}",
            # The container is the boundary, so the tree's own launcher must
            # stand aside; `RequireSandboxOrDie` reads this and passes.
            "--env", "NANOCHAT_SANDBOX_BACKEND=none",
            *_limits(profile)]
    if net == "host":
        argv += ["--network", "host"]
    elif net == "deny":
        argv += ["--network", "none"]
    return [*argv, name, *command]


def present(engine: str, name: str) -> bool:
    """True when the runtime holds this image."""
    result = subprocess.run([engine, "image", "inspect", name],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, check=False)
    return result.returncode == 0


def status_lines(root: Path | None = None) -> list[str]:
    """The image the pins need, and whether this host can run it."""
    name = tag(root)
    engine = runtime()
    if engine is None:
        return [f"runtime   none of {' '.join(RUNTIMES)} is on PATH",
                f"needed    {name}"]
    return [f"runtime   {engine}",
            f"needed    {name}",
            f"present   {'yes' if present(engine, name) else 'no'}"]


def _split_command(arguments: list[str]) -> tuple[list[str], list[str]]:
    """The options before ``--`` and the command after it."""
    if "--" not in arguments:
        return arguments, []
    index = arguments.index("--")
    return arguments[:index], arguments[index + 1:]


def _parser(action: str) -> argparse.ArgumentParser:
    """The options every action accepts."""
    parser = argparse.ArgumentParser(
        prog=f"tools/nanochat image {action}", usage=USAGE,
        description="The device-build image.")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--net", default=None, choices=("host", "deny"))
    parser.add_argument("--print", dest="print_only", action="store_true",
                        help="print the command instead of running it")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build the image, report it, or run one command in it."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0 if arguments else 2
    action, rest = arguments[0], arguments[1:]
    if action not in ("build", "status", "run"):
        print(f"image: unknown action '{action}' (try: build, status, run)",
              file=sys.stderr)
        return 2
    kept, command = _split_command(rest)
    try:
        options = _parser(action).parse_args(kept)
    except SystemExit:
        return 2
    if action == "status":
        print("\n".join(status_lines()))
        return 0
    # A printed command is a plan, so it does not need the runtime it names.
    engine = runtime() or (RUNTIMES[0] if options.print_only else None)
    if engine is None:
        print(f"image: no container runtime on PATH ({' '.join(RUNTIMES)}); "
              "install one, or run the device compile on a host whose "
              "userspace matches the pin", file=sys.stderr)
        return 2
    name = tag()
    if action == "build":
        argv_out = build_argv(engine, name)
    else:
        if not command:
            print("image: run needs '-- command'", file=sys.stderr)
            return 2
        try:
            argv_out = run_argv(engine, name, command,
                                profile=options.profile, net=options.net)
        except sandbox.UnknownProfile as failure:
            print(f"image: unknown profile '{failure}'", file=sys.stderr)
            return 2
        if not options.print_only and not present(engine, name):
            print(f"image: {name} is not built; run "
                  "`tools/nanochat image build`", file=sys.stderr)
            return 2
    if options.print_only:
        print(shlex.join(argv_out))
        return 0
    if action == "run":
        _prepare(paths.ROOT, dict(os.environ))
    return subprocess.run(argv_out, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
