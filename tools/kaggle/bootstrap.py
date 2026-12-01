"""Prepare a free Notebook session for nanochat.cpp.

usage: python3 tools/kaggle/bootstrap.py [setup|github]

A Kaggle or Colab container has no Hopper GPU, so the session runs the
emulation tier on the CPU. The tree needs no toolkit and no driver: the device
sources are built by the host compiler and the answer comes from the declaration
row that NANOCHAT_PROFILE names. The host file therefore selects no CUDA
architecture, and the environment file selects the CPU backend.

Standard library only: a fresh container has no ``nanochat_cpp`` package, so
this module imports nothing from the tree.

A Kaggle container has no systemd and no cgroup v2 user manager, so the resource
sandbox stays off. ``python/nanochat_cpp/sandbox.py`` resolves to ``none`` by
itself, and this script also exports ``NANOCHAT_SANDBOX_BACKEND=none``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

#: The Node.js release installed when the image has none that is new enough.
NODE_VERSION = "22.19.0"

#: The GitHub CLI release installed by the ``github`` subcommand.
GH_VERSION = "2.63.2"

#: The declaration row the session answers as. The H100 is the one row.
SIM_PROFILE = "h100"

def log(message: str) -> None:
    print(f"kaggle: {message}", file=sys.stderr)


def have(command: str) -> bool:
    return shutil.which(command) is not None


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    log(" ".join(command))
    return subprocess.run(command, check=True, **kwargs)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# --- The two files a session reads ------------------------------------------


def host_file() -> str:
    """The text of the host file for a free host.

    It states no architecture: the session compiles no device code. The two
    resource lines keep the Bazel server inside a small container.
    """
    return (
        "# Free-host file, written by tools/kaggle/bootstrap.py.\n"
        "# The session runs the emulation tier on the CPU, so it selects no\n"
        "# CUDA architecture and builds no device target.\n"
        "build --jobs=2\n"
        "build --local_resources=memory=2048\n"
        "startup --host_jvm_args=-Xmx1024m\n"
    )


def env_file(environ: dict | None = None) -> str:
    """The text of ``~/.nanochat.env``: the host contract the notebook reads."""
    env = os.environ if environ is None else environ
    cache = env.get("NANOCHAT_CACHE", "$HOME/.cache/nanochat_cpp")
    return (
        f'export NANOCHAT_SANDBOX_BACKEND="{env.get("NANOCHAT_SANDBOX_BACKEND", "none")}"\n'
        'export NANOCHAT_CPP_BACKEND="cpu"\n'
        f'export NANOCHAT_PROFILE="{env.get("NANOCHAT_PROFILE", SIM_PROFILE)}"\n'
        f'export NANOCHAT_TARGET="{env.get("NANOCHAT_TARGET", "local")}"\n'
        f'export NANOCHAT_CACHE="{cache}"\n'
    )


def write_host_file(root: Path) -> Path:
    """The host file, inside the repository-local directory."""
    path = root / ".nanochat" / "bazelrc"
    if path.exists():
        log(f"keep the existing {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(host_file(), encoding="utf-8")
    log(f"wrote {path}")
    return path


def write_env_file(home: Path | None = None) -> Path:
    path = (Path.home() if home is None else home) / ".nanochat.env"
    path.write_text(env_file(), encoding="utf-8")
    log(f"wrote {path}")
    return path


# --- The setup subcommand ---------------------------------------------------


def install_packages() -> None:
    missing = [name for name in ("git", "curl", "tar", "xz", "gcc", "g++", "rg")
               if not have(name)]
    if not missing:
        return
    if not have("apt-get") or os.geteuid() != 0:
        log(f"warning: missing {', '.join(missing)}; install them by hand")
        return
    log(f"install {' '.join(missing)} with apt-get")
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "git", "curl", "ca-certificates",
         "tar", "xz-utils", "ripgrep", "build-essential"],
        env=dict(os.environ, DEBIAN_FRONTEND="noninteractive"))


def install_bazelisk() -> None:
    if have("bazelisk"):
        return
    target = Path.home() / ".local" / "bin" / "bazelisk"
    target.parent.mkdir(parents=True, exist_ok=True)
    log("install bazelisk into ~/.local/bin")
    run(["curl", "-fsSL",
         "https://github.com/bazelbuild/bazelisk/releases/latest/download/"
         "bazelisk-linux-amd64", "-o", str(target)])
    target.chmod(0o755)


def node_ok() -> bool:
    if not have("node"):
        return False
    result = subprocess.run(
        ["node", "-e",
         "const [a, b] = process.versions.node.split('.').map(Number);"
         "process.exit(a > 22 || (a === 22 && b >= 19) ? 0 : 1)"],
        capture_output=True, check=False)
    return result.returncode == 0


def install_node() -> None:
    if node_ok():
        return
    folder = Path.home() / ".local" / "node"
    if (folder / "bin" / "node").exists():
        return
    tarball = f"node-v{NODE_VERSION}-linux-x64"
    log(f"install Node.js {NODE_VERSION} into {folder}")
    (Path.home() / ".local").mkdir(parents=True, exist_ok=True)
    run(["curl", "-fsSL",
         f"https://nodejs.org/dist/v{NODE_VERSION}/{tarball}.tar.xz",
         "-o", str(Path.home() / ".local" / f"{tarball}.tar.xz")])
    run(["tar", "-xJf", str(Path.home() / ".local" / f"{tarball}.tar.xz"),
         "-C", str(Path.home() / ".local")])
    (Path.home() / ".local" / tarball).rename(folder)


def install_pi() -> None:
    if have("pi"):
        return
    log("install pi with npm")
    run(["npm", "install", "-g", "--ignore-scripts",
         "@earendil-works/pi-coding-agent"])


def setup() -> int:
    """Prepare the session and run the doctor."""
    log("prepare the free-host session")
    os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{os.environ['PATH']}"
    install_packages()
    install_bazelisk()
    install_node()
    install_pi()
    root = repo_root()
    write_host_file(root)
    write_env_file()
    os.environ.setdefault("NANOCHAT_SANDBOX_BACKEND", "none")
    log(f"sandbox backend: {os.environ['NANOCHAT_SANDBOX_BACKEND']}")
    log(f"emulation tier answers as: {SIM_PROFILE}")
    return subprocess.run([str(root / "tools" / "nanochat"), "doctor"],
                          check=False).returncode


# --- The github subcommand --------------------------------------------------


def install_gh() -> None:
    if have("gh"):
        return
    target = Path.home() / ".local" / "bin" / "gh"
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"install gh {GH_VERSION} into ~/.local/bin")
    archive = f"gh_{GH_VERSION}_linux_amd64.tar.gz"
    tarball = Path.home() / ".local" / archive
    run(["curl", "-fsSL",
         f"https://github.com/cli/cli/releases/download/v{GH_VERSION}/{archive}",
         "-o", str(tarball)])
    run(["tar", "-xzf", str(tarball), "-C", str(Path.home() / ".local")])
    (Path.home() / ".local" / f"gh_{GH_VERSION}_linux_amd64" / "bin" / "gh").rename(
        target)
    target.chmod(0o755)
    tarball.unlink()


def github() -> int:
    """Authenticate git and gh, then clone or fetch the repository."""
    repo = os.environ.get("NANOCHAT_REPO")
    token = os.environ.get("GH_TOKEN")
    if not repo:
        log("set NANOCHAT_REPO to owner/nanochat.cpp")
        return 2
    if not token:
        log("set GH_TOKEN from a notebook secret")
        return 2
    dest = Path(os.environ.get("NANOCHAT_DEST", "/kaggle/working/nanochat.cpp"))
    url = os.environ.get("NANOCHAT_CLONE_URL", f"https://github.com/{repo}")
    os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{os.environ['PATH']}"
    install_gh()
    run(["gh", "auth", "setup-git"])
    run(["git", "config", "--global", "user.name",
         os.environ.get("GIT_AUTHOR_NAME", "Kaggle Agent")])
    run(["git", "config", "--global", "user.email",
         os.environ.get("GIT_AUTHOR_EMAIL", "kaggle@example.com")])
    if (dest / ".git").is_dir():
        log(f"fetch {dest}")
        run(["git", "-C", str(dest), "fetch", "--all", "--prune"])
    else:
        log(f"clone {url} into {dest}")
        run(["git", "clone", url, str(dest)])
    run(["git", "-C", str(dest), "remote", "set-url", "origin", url])
    run(["gh", "auth", "status"])
    log(f"ready: {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="setup",
                        choices=("setup", "github"))
    arguments = parser.parse_args(argv)
    return setup() if arguments.action == "setup" else github()


if __name__ == "__main__":
    raise SystemExit(main())
