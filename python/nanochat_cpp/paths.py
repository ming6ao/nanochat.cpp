"""The three directory roots the tree reads from the environment.

One accessor per root, so a variable has one reader and one default. The names
stay, because a session, a notebook, and a container all set them.

`NANOCHAT_BASE_DIR` is the cache that holds the tokenizer, the model tags, and
the downloaded sources. `NANOCHAT_RUNS_DIR` is the root that holds one
directory per run. `NANOCHAT_LOCAL_DIR` is the one directory a host writes into
the checkout: the host toolchain, and later the profile artifacts and the
editor database, so the tree gains no second place to look.

The rises are different on purpose. The cache has a default, because a reader
that finds nothing there wants the standard cache rather than an error. The run
root has none: a caller that asked for no root either names one itself or
writes to a temporary directory, and a silent default would put a run beside a
cache that the caller never chose. The local root has a default, because an
empty checkout is the ordinary case and `.nanochat` is the one name a reader
learns.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The cache root, relative to home, when the environment names none.
BASE_DIR_DEFAULT = Path(".cache") / "nanochat"

#: The repository-local directory, relative to the checkout root, when the
#: environment names none.
LOCAL_DIR_DEFAULT = ".nanochat"

#: The host toolchain, inside that directory. `tools/bootstrap/toolchain.toml`
#: states `{local}/toolchain/bin` in each `dest`, and `bootstrap_test.py` holds
#: the two together, so the installer and the entry point name one directory.
TOOLCHAIN = ("toolchain", "bin")

#: The three variable names.
BASE_DIR_ENV = "NANOCHAT_BASE_DIR"
RUNS_DIR_ENV = "NANOCHAT_RUNS_DIR"
LOCAL_DIR_ENV = "NANOCHAT_LOCAL_DIR"

#: The checkout root, from this file's own position: `python/nanochat_cpp`.
ROOT = Path(__file__).resolve().parents[2]


def base_dir() -> Path:
    """The cache root: ``NANOCHAT_BASE_DIR`` or ``~/.cache/nanochat``."""
    value = os.environ.get(BASE_DIR_ENV, "").strip()
    return Path(value).expanduser() if value else Path.home() / BASE_DIR_DEFAULT


def runs_dir() -> Path | None:
    """The run root: ``NANOCHAT_RUNS_DIR``, or ``None`` when it names none."""
    value = os.environ.get(RUNS_DIR_ENV, "").strip()
    return Path(value).expanduser() if value else None


def local_dir(root: Path | None = None) -> Path:
    """The repository-local directory: ``NANOCHAT_LOCAL_DIR`` or ``.nanochat``.

    A host that writes into the tree writes here, so one parent holds every
    host artifact and `git status` stays clean. A relative value resolves
    against ``root``, which is the checkout the caller means; it defaults to
    the one this module lives in.
    """
    base = ROOT if root is None else Path(root)
    value = os.environ.get(LOCAL_DIR_ENV, "").strip()
    if not value:
        return base / LOCAL_DIR_DEFAULT
    named = Path(value).expanduser()
    return named if named.is_absolute() else base / named


def toolchain_bin(root: Path | None = None) -> Path:
    """The host toolchain directory, inside the repository-local directory."""
    return local_dir(root).joinpath(*TOOLCHAIN)
