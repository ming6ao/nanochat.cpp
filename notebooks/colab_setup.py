"""The Colab session setup: the source tree, the library, and the two stages.

A Colab session that runs the chain builds from the source tree and never from
the installed distribution (documents decision D8), so :func:`setup` calls
:func:`kaggle_setup.setup` with ``prefer_installed=False``. The installed
package would answer with its ``site-packages`` root, and that root carries no
``tools/nanochat`` and no stage executable: the wrapped entry of D10 and the
two children of the chain would then be missing, which is the failure the
default ``prefer_installed=True`` produces on a session that already installed
the wheel.

``setup`` resolves the library only, as its sibling does. The chain also needs
``sft_main`` and ``rl_worker``, so the session makes a second call,
:func:`stages`, which forwards to
:func:`nanochat_cpp._build.build_stages`. Two calls, not one, because the two
questions have two answers: where the tree is, and what the build produces.

:func:`stages` passes the Colab defaults to the builder instead of reading the
environment, because the build cell runs before the environment cell sets
``NANOCHAT_CPP_BACKEND``; an environment read there would compile the CPU
library.

:func:`setup` and :func:`stages` take the architecture from the caller and read
no GPU. A free session runs the emulation tier, which answers as the row
``NANOCHAT_PROFILE`` names, so the architecture is the row's and not the
host's.

``kaggle_setup.py`` keeps its name, because ``notebooks/session.py`` and five
documents name it. This module is additive: it holds the ``/content`` defaults
of Colab and no setup logic of its own.

The Bazel cache is the third ``/content`` default. A Colab session builds from
the tree, and a build with no cache compiles every action again after each
edit. :func:`resolve_bazel_cache` names the cache directory, and both calls
pass it to the builder: ``/content/bazel-cache`` by default, a path in
``NANOCHAT_BAZEL_CACHE`` when the session sets one, and an explicit argument
above both. A session that mounts Drive therefore keeps the cache across
sessions with ``NANOCHAT_BAZEL_CACHE=/content/drive/MyDrive/...``, and a
session that does not keeps it for the session, on the fast local disk.
"""

from __future__ import annotations

import os
import subprocess

import kaggle_setup

__all__ = [
    "CACHE_ENV",
    "COLAB_BAZEL_CACHE",
    "COLAB_DEST",
    "COLAB_URL",
    "DEFAULT_BACKEND",
    "DEFAULT_PRECISION",
    "Host",
    "resolve_bazel_cache",
    "setup",
    "stages",
]

#: The repository a Colab session clones, the same one Kaggle uses.
COLAB_URL = kaggle_setup.DEFAULT_REPO_URL

#: The Colab destination of the clone. ``/content`` is the working directory of
#: a Colab session, where ``/kaggle/working`` is Kaggle's.
COLAB_DEST = "/content/nanochat.cpp"

#: The Bazel cache of a Colab session, on the session's own disk. It is not on
#: Drive by default, because Drive is slow and a session that wants the cache
#: to outlive it sets the variable to a Drive path.
COLAB_BAZEL_CACHE = "/content/bazel-cache"

#: The variable that names the cache root. It is the builder's own name, and a
#: test contracts the two so a rename cannot leave this module behind.
CACHE_ENV = "NANOCHAT_CACHE"

#: The backend of the pinned triple (decision D3): one T4, ``sm_75``, fp32.
DEFAULT_BACKEND = "cuda"
DEFAULT_PRECISION = "fp32"

#: The prepared session, as ``kaggle_setup.setup`` returns it.
Host = kaggle_setup.Host


def resolve_bazel_cache(value: str | None = None) -> str:
    """The Bazel cache of the session: the call, the variable, or ``/content``.

    An explicit argument wins, because the build cell passes the value it
    resolved. ``NANOCHAT_BAZEL_CACHE`` comes next, so a session that mounts
    Drive keeps its cache across sessions without a new call. The default is
    :data:`COLAB_BAZEL_CACHE`, which is local and fast.

    The directory is not created here. The builder creates it when it composes
    the flag line, and it raises with the variable's name when it cannot, so
    one creation point keeps the error in one place.
    """
    if value is not None:
        return str(value).strip()
    from nanochat_cpp import _build  # noqa: PLC0415 - keeps the import lazy

    resolved = _build.bazel_cache()
    return resolved or COLAB_BAZEL_CACHE


def setup(backend: str = DEFAULT_BACKEND, precision: str = DEFAULT_PRECISION,
          arch: str | None = None, *, url: str = COLAB_URL,
          dest: str = COLAB_DEST, ref: str | None = None,
          cache=None, bazel_cache=None, env_path=None,
          prefer_installed: bool = False) -> Host:
    """Prepare the Colab session from the source tree and return the host.

    The clone, ``tools/kaggle/bootstrap.py``, the host contract, and the
    library resolution are :func:`kaggle_setup.setup`'s work; this call fixes
    the ``/content`` destination and the source-tree path. ``arch`` is the caller's, and a
    session that names none takes the build's own default.

    ``prefer_installed`` is accepted so the call site reads the choice the
    plan writes, and ``True`` raises: the install root has no
    ``tools/nanochat`` and no stage executable, so it contradicts D8 and
    breaks D10. The session therefore builds from the tree, which is the only
    route until a binary wheel exists.

    ``bazel_cache`` names the build cache. The resolved value is exported as
    ``NANOCHAT_BAZEL_CACHE`` before the clone and the build, so every later
    build in the session reads the same directory without a second argument,
    and a chain stage that rebuilds reuses what this call compiled. The
    resolution is the one of :func:`resolve_bazel_cache`, so an explicit
    argument wins over a value the session exported, and a session value wins
    over the default.
    """
    if prefer_installed:
        raise ValueError(
            "a Colab session builds from the source tree: the install root "
            "has no tools/nanochat and no stage executable (D8 and D10), so "
            "pass prefer_installed=False")
    os.environ[CACHE_ENV] = resolve_bazel_cache(bazel_cache)
    return kaggle_setup.setup(
        url=url, dest=dest, ref=ref, backend=backend, precision=precision,
        arch=arch, cache=cache, env_path=env_path,
        prefer_installed=False)


def stages(backend: str = DEFAULT_BACKEND,
           precision: str = DEFAULT_PRECISION, arch: str | None = None,
           cache=None, bazel_cache=None, root=None) -> tuple:
    """Build the library and both stage executables, and return their paths.

    The return value is ``(library, sft_main, rl_worker)``, the tuple of
    :func:`nanochat_cpp._build.build_stages`. The options are explicit for the
    reason in the module docstring: this cell runs before the environment cell,
    so a read of ``NANOCHAT_CPP_BACKEND`` here would answer ``cpu`` and build
    the wrong library. ``arch`` is the caller's, and
    ``bazel_cache`` defaults to :func:`resolve_bazel_cache`, which the caller
    also passes explicitly for the same reason.

    The import of the package stays inside the call, as the sibling module's
    imports do, so reading this module costs nothing.
    """
    from nanochat_cpp import _build  # noqa: PLC0415 - keeps the import lazy

    options = _build.BuildOptions.resolve(
        backend=backend, precision=precision,
        arch=arch, cache=cache,
        bazel_cache=resolve_bazel_cache(bazel_cache))
    return _build.build_stages(options=options, root=root)
