# tools/bootstrap/ — the host toolchain, and the pins that describe it

Two modules and two pin files. The script installs the host tools a clean
machine needs, without root, and prints the description of each entry that it
cannot install. One pin file states which version each entry is, and the other
states the digest of every package it may download.

Read `docs/prerequisites.md` first. It is the document; this file is the note a
person editing the directory needs.

## The two files

| File | Subject |
|---|---|
| `toolchain.toml` | The pins: one entry per host tool, with the rule that compares a version, the gate that needs it, and the recipe that satisfies it |
| `packages.lock.toml` | The digests: one section per repository, one row per package file |
| `bootstrap.py` | The installer and the checker, standard library only |
| `host_packages.py` | The host release, the package resolution, and the unpacking |
| `hosts/` | The tracked examples of a host Bazel file |

`toolchain.toml` holds four entries because the rest of the tree owns its pins:
`.bazelversion` holds the Bazel version, `MODULE.bazel.lock` holds the module
graph, and `python/pyproject.toml` holds the Python distribution. A row that
repeats one of those is a defect.

## The entry schema

| Key | Meaning |
|---|---|
| `name` | The name a report and a document use |
| `pin` | The version, as a string |
| `enforce` | `exact` compares for equality; `minimum` accepts that version or later |
| `needed_by` | The `tools/nanochat` command that needs it; the test refuses a name the command table does not hold |
| `detect` | `binary`, resolved on `PATH`; optional `args` and `pattern`, where the first match group is the version |
| `download` | A user-space install: `url`, `sha256`, `dest`, and for an archive `unpack = "zip"` with a `member`. A `dest` states `{local}` for the repository-local directory |
| `host` | A step the host supplies itself, as one description. The script prints it and installs nothing for it |
| `apt` | A package set the script unpacks into the local directory: `section` of the lock file, `packages`, `dest`, and `wrapper`; optional `series`, `strip`, `bin`, and `sysroot` |

Two rules hold the file honest. Every `download` carries a sha256, and every
entry states how this host satisfies it: a `download`, an `apt` table, or a
`host` description. A third rule keeps the file free of commands: no entry names
a package command, so the script owns the mechanism and the pin file owns the
package names. `bootstrap_test.py` checks all three, beside the document and
the command table.

## Run it

```bash
python3 tools/bootstrap/bootstrap.py check
python3 tools/bootstrap/bootstrap.py install
python3 tools/bootstrap/bootstrap.py install --without gcc-12
python3 tools/bootstrap/bootstrap.py install --from /media/usb
python3 tools/bootstrap/bootstrap.py install --dry-run --json
python3 tools/bootstrap/bootstrap.py pin --release 22.04,24.04,26.04
```

`--without NAME` states that this host supplies an entry itself: the entry is
neither installed nor reported, so a host with its own compiler, or a CI runner
with no device, installs only the pins it lacks. A name the pin file does not
hold is a usage error, because a typo must not silently keep an entry that the
run then tries to install.

`--warm` runs one build through `tools/nanochat` afterwards, so the sandbox and
the build lock still apply.

## How a package install works

An entry whose probe fails is installed into the local directory. The script
reads `/etc/os-release`, `/proc/version`, and the machine name, and picks one
repository. Then it writes a private `sources.list` and a private index cache
under the local directory, so the host's own configuration is untouched and no
command needs root. `apt-get install --download-only` resolves the set against
the host's installed packages, the script checks every file against
`packages.lock.toml`, and `dpkg-deb -x` unpacks it. `dpkg-deb -x` runs no
maintainer script, so nothing is registered with the package manager.

An entry that a probe already satisfies is used as it stands. A host with a
system `gcc-12` and a system `nvcc` installs nothing.

`NANOCHAT_BOOTSTRAP_STATUS` names another installed set. A container image and
a test both need it, and a resolution against an empty file is how `pin`
answers for a clean host.

## The releases, and the repositories that serve them

`SUITES` names each supported release and the archive suite it reads, and
`CODENAMES` names that suite's code name. `CUDA_REPOSITORIES` names the NVIDIA
repository of each host key, and `TOOLKIT_SOURCES` names the repository that
carries the toolkit series `toolchain.toml` states. 26.04 has no entry there,
for two reasons that point the same way: NVIDIA's `ubuntu2604` repository starts
at 13.x, and the pinned 12.9 headers do not compile against 26.04's glibc,
whose `sinpi`, `cospi`, and `rsqrt` declarations carry `noexcept`. So a 26.04
host installs the compiler set and reads the toolkit entry's `host`
description; `install` does not fail on it, and `check` still reports it.
`wsl-ubuntu` serves every WSL2 host on any release.

`ARCHITECTURES` names the index directories a release may publish. 26.04
publishes `amd64v3` beside `amd64`, and apt reads the variant the CPU supports,
so `pin` resolves each section twice and the lock file names both. A host
without the newer variant then resolves its own package names, and `install`
still finds a digest for every file it downloads.

`install` resolves a package set against the host's own installed set, so a
name the host already holds keeps the host's version. The supplied rows are the
lock file's, which is the base suite's build; restating one over a host that
installed a newer one from `-updates` makes every package in its set depend on
a version that is no longer installed, and the resolution stops with unmet
dependencies.

Adding a release is one row in `SUITES` and `CODENAMES`, a `cuda.` row in
`CUDA_REPOSITORIES` when it has a repository, a row in `TOOLKIT_SOURCES` when
that repository carries the pinned series, `pin` run over every release, and
a case in `HostDiscoveryTest`.

## The host Bazel file

The tracked `.bazelrc` sets no compiler and no host budget, so a host states its
own in `NANOCHAT_LOCAL_DIR/bazelrc`, which `try-import` reads and git ignores.
`hosts/` holds the tracked examples of that file: a host copies the one that
matches it, then changes what it needs.

```bash
mkdir -p .nanochat
cp tools/bootstrap/hosts/wsl2.bazelrc .nanochat/bazelrc
```

`install --write-bazelrc` writes the same lines from the pins when the host has
the CUDA toolkit, so the copy is only needed when the file states more than the
installer does. A template is data, not a build input: no target compiles it.

## Where an install writes

One directory per checkout: `.nanochat/` at the top of the tree. It holds
`toolchain/bin` and this script's log, and it is where the rest of the host
artifacts live: `bazelrc` for the tracked `.bazelrc`, `profiles/` for the
profiling loop, and `compile_commands.json` for the editor.

A host that ran an older bootstrap keeps those artifacts at the checkout root.
`check` reports each one with the path it belongs at, and `install` fails while
one remains. The script carries the `LEGACY` table and no code that moves a
file: it writes in the local directory only.

`NANOCHAT_LOCAL_DIR` names another directory, which is the repair for a
read-only checkout, a `noexec` mount, or a host that shares one directory
across checkouts. The script installs, then reads that directory before
`PATH`, so a fresh install never reports `missing`.

`tools/nanochat` prepends the same directory to `PATH`, so no caller edits a
shell file. `python/nanochat_cpp/paths.py` states the default and the variable a
second time, because this script imports nothing from the tree;
`bootstrap_test.py` compares the two and fails when they drift.

## Why this is not a `tools/nanochat` command

The entry point runs a tree that already builds. This script runs before Bazel
exists, and it installs software, which is a different trust model. `doctor`
names it in the fix line instead, so a person still finds one command.

## Refreshing a pin

1. Change `pin` and, for a download, `url` and `sha256` in `toolchain.toml`.
2. For a package set, run `pin` and review the diff of `packages.lock.toml`.
3. Change the number in `docs/prerequisites.md`.
4. Run `tools/nanochat lint` and `python3 tools/bootstrap/bootstrap_test.py`.

`pin` reads the index of each repository, so it downloads no package. It
resolves every section against a clean host, so a section holds a row for every
file a new machine needs.

The formatter is the one pin that also appears in code, as
`REQUIRED_CLANG_FORMAT` in `python/nanochat_cpp/lint.py`. Change it there in the
same edit, or the gate fails on the version it was given.
