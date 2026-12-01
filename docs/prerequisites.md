# Prerequisites: what a host installs before it builds

A clean machine needs five things before the first build: Python, git, Bazelisk,
a formatter, and, for device work only, a compiler pair and the CUDA toolkit.
Four of those carry a pin, and this document states the pin, the gate that needs
it, and the one command that installs it.

The pins live in `tools/bootstrap/toolchain.toml`. That file holds four entries
and nothing else, because the tree already owns its other pins.

## The one command

```bash
python3 tools/bootstrap/bootstrap.py check      # report only
python3 tools/bootstrap/bootstrap.py install    # install without root
```

`install` writes only under `~/.local`, verifies every digest, and is safe to
run twice. It never calls a command that needs root. When an entry needs root,
the script prints the recipe as text and stops there.

A host with no network reads the artifacts from a directory instead:

```bash
python3 tools/bootstrap/bootstrap.py install --from /media/usb
```

The directory holds each artifact under the file name its URL ends with, so one
copy of the two downloads serves any machine.

## The four pins

| Entry | Pin | Rule | Needed by |
|---|---|---|---|
| Bazelisk | 1.31.0 | at least | `build`, `test`, `lint` |
| clang-format | 23.1.2 | exactly | `lint` |
| gcc-12 | 12 | exactly | `build` |
| CUDA toolkit | 12.0 | at least | `build` |

Bazelisk reads `.bazelversion`, so the version of Bazel itself is that file's
subject and not this one. The Bazel modules and every fetched archive are
`MODULE.bazel.lock`'s. The Python distribution is `python/pyproject.toml`'s, and
its base dependency list stays empty.

The formatter pin is exact for a reason. A later release reformats files that
nobody touched, so `tools/nanochat lint` reads the same number as a constant and
refuses another version. The failure message names the install command.

## What needs root

Two entries need a package manager, and one of them needs a driver-side install.

- `gcc-12` and `g++-12`, because CUDA 12.0 rejects the distribution default
  gcc 13 for the host pass. The tracked `.bazelrc` selects no compiler on
  purpose; a host file states its own choice, and `.bazelrc.wsl` is the tracked
  example.
- The CUDA toolkit, for the device compile only. A host without it runs every
  correctness gate through the emulation tier, with `--no-compile` on the
  profiled run.

A host that has neither still reaches the style gate, the CPU test loop, and the
emulated device suites. [hosts.md](hosts.md#toolchain) states how each host
chooses its compiler, and [sandbox.md](sandbox.md#profiles) states the budget a
job runs under.

## What a host does not install

The Python surface needs no package. `python/pyproject.toml` declares an empty
base list, and a task installs one extra when it needs one. The bootstrap
installs no importable package: the formatter wheel is unpacked, not installed.

The Bazel output base, the disk cache, and the repository cache are
`NANOCHAT_CACHE`'s subject, which
[environment.md](environment.md#the-table) tabulates. A host that shares a
second machine sets that variable to a remote cache address instead of a
directory.

## Reaching the gates

After the install, the three gates that continuous integration runs are the
three gates a clean machine runs:

```bash
tools/nanochat doctor
tools/nanochat lint
tools/nanochat test
tools/nanochat test --profile h100 --no-compile    # no toolkit needed
```

A host with the toolkit drops `--no-compile`, and the profiled run then compiles
the device backend for `sm_90` before it answers as that device.
`tools/ci/gates.sh` runs these gates in order. A container image that carries
them waits for a second machine or a forge that runs them.
[hosts.md](hosts.md#host-differences) states what each class of host can run.
