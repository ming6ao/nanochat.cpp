"""The two directory roots the tree reads from the environment.

One accessor per root, so a variable has one reader and one default. The names
stay, because a session, a notebook, and a container all set them.

`NANOCHAT_BASE_DIR` is the cache that holds the tokenizer, the model tags, and
the downloaded sources. `NANOCHAT_RUNS_DIR` is the root that holds one
directory per run.

The rises are different on purpose. The cache has a default, because a reader
that finds nothing there wants the standard cache rather than an error. The run
root has none: a caller that asked for no root either names one itself or
writes to a temporary directory, and a silent default would put a run beside a
cache that the caller never chose.
"""

from __future__ import annotations

import os
from pathlib import Path

#: The cache root, relative to home, when the environment names none.
BASE_DIR_DEFAULT = Path(".cache") / "nanochat"

#: The two variable names.
BASE_DIR_ENV = "NANOCHAT_BASE_DIR"
RUNS_DIR_ENV = "NANOCHAT_RUNS_DIR"


def base_dir() -> Path:
    """The cache root: ``NANOCHAT_BASE_DIR`` or ``~/.cache/nanochat``."""
    value = os.environ.get(BASE_DIR_ENV, "").strip()
    return Path(value).expanduser() if value else Path.home() / BASE_DIR_DEFAULT


def runs_dir() -> Path | None:
    """The run root: ``NANOCHAT_RUNS_DIR``, or ``None`` when it names none."""
    value = os.environ.get(RUNS_DIR_ENV, "").strip()
    return Path(value).expanduser() if value else None
