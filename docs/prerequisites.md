# Prerequisites: what a host installs before it builds

A clean machine needs six things before the first build: Python, git, Bazelisk,
a formatter, a C++ compiler, and, for device work only, the CUDA toolkit. Four
of them carry a pin, and this document states the pin, the gate that needs it,
and how a host satisfies it.

The pins live in `tools/bootstrap/toolchain.toml`. That file holds four entries
and nothing else, because the tree already owns its other pins.

The script itself needs Python 3.11 or newer, because it reads the pin file
with `tomllib`. That floor is the script's and not the distribution's: the
package in `python/pyproject.toml` imports no TOML reader, so its own floor is
the lower one that file states.

## The one command

```bash
python3 tools/bootstrap/bootstrap.py check      # report only
python3 tools/bootstrap/bootstrap.py install    # install without root
python3 tools/bootstrap/bootstrap.py install --write-bazelrc  # plus the pin
```

`install` verifies every digest. It writes no file outside the checkout.
`--without NAME` states that this host supplies an entry itself, so the entry
is neither installed nor reported: a host with a new-enough compiler, or a host
with no device, names the entries it does not want and the run touches no
package set. A name the pin file does not hold is a usage error.
`--write-bazelrc` writes the compiler pin into the host file when this host
needs one: when it has the CUDA toolkit, or when it has no plain `gcc`.

`install` also unpacks the two package sets that a host may lack: the compiler
pair with the C library headers, and the CUDA toolkit. It downloads them into
the local directory and unpacks them there, so no step needs root and nothing
is registered with the package manager. A host that already answers the probe
keeps what it has, so a system `gcc-12` and a system `nvcc` install nothing.

## Where an install writes

One directory in the checkout, `.nanochat/`, holds everything a host writes
into the tree. Git ignores it, so no host artifact appears in `git status`.

| Path | What writes it |
|---|---|
| `.nanochat/toolchain/bin` | The two binaries this script installs, and one wrapper per unpacked tool |
| `.nanochat/toolchain/gcc` | The compiler set, when this host has no `gcc-12` |
| `.nanochat/toolchain/cuda-12.9` | The toolkit, when this host has no `nvcc` |
| `.nanochat/apt` | The private index cache, which `install` removes when it ends |
| `.nanochat/bootstrap.log` | This script's log |
| `.nanochat/bazelrc` | The host file that `.bazelrc` imports through `try-import` |
| `.nanochat/image/home` | The Bazel home a containerized run mounts, so its cache survives |
| `.nanochat/profiles/` | The profile artifacts of [profiling.md](profiling.md) |
| `.nanochat/compile_commands.json` | The editor database, which `.clangd` names |

A host that ran an older bootstrap keeps those artifacts at the checkout root,
where nothing reads them now. `check` reports each one and names the path it
belongs at, and `install` fails while one remains. The script moves no file: it
writes in the local directory only, so a person moves what they wrote.

A caller never edits `PATH`. `tools/nanochat` puts `.nanochat/toolchain/bin`
first on `PATH` before it runs a command, so every project run and every child
it starts finds the pinned Bazelisk and formatter.

`NANOCHAT_LOCAL_DIR` names another directory. Set it when the checkout is read
only, or when the filesystem that holds it is mounted `noexec`, or to share one
directory across checkouts whose pins agree:

```bash
export NANOCHAT_LOCAL_DIR="$HOME/.cache/nanochat/local"
```

`git clean -xdf` removes `.nanochat/`. Run `install` again to restore it.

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

The two package sets carry a second pin: `tools/bootstrap/packages.lock.toml`
holds the digest of every file `install` may download. The toolkit row names the
package series, which is 12.9, and it applies where NVIDIA publishes that
series. A host with a system toolkit at or above 12.0 keeps it, so the series
applies only to a host that has none.

Bazelisk reads `.bazelversion`, so the version of Bazel itself is that file's
subject and not this one. The Bazel modules and every fetched archive are
`MODULE.bazel.lock`'s. The Python distribution is `python/pyproject.toml`'s, and
its base dependency list stays empty.

The formatter pin is exact for a reason. A later release reformats files that
nobody touched, so `tools/nanochat lint` reads the same number as a constant and
refuses another version. The failure message names the install command.

## What the script installs, and what it cannot

Two entries are package sets, and `install` unpacks both into the local
directory. Ubuntu is the host this tree supports, so the script reads the
release from `/etc/os-release`, takes the NVIDIA repository for that release,
and reads the digests from the lock file. `host_packages.py` states the
mechanism.

The supported releases are 22.04, 24.04, and 26.04. The compiler set resolves
from the Ubuntu archive on all three. The toolkit resolves only where NVIDIA
publishes the pinned 12.9 series, which is `ubuntu2204`, `ubuntu2404`, and
`wsl-ubuntu`, the one repository every WSL2 host reads. 26.04 is the release
that does not, for two reasons that agree: NVIDIA's `ubuntu2604` repository
starts at 13.x, and the pinned 12.9 headers do not compile against 26.04's
glibc 2.43, which declares `sinpi`, `cospi`, and `rsqrt` with `noexcept` where
CUDA's `math_functions.h` declares them without, so `nvcc` reports "exception
specification is incompatible". On 26.04 the toolkit is therefore the host's
own step: `check` reports it, `install` neither installs nor fails on it, and
the toolkit-free suites still run through the emulation tier: a profiled run
skips the device compile, states `//tests:sim_host`, and says so. The
interposition suites (`//tests:sim_api`) are the ones that need the device
compile, because they preload the interposer over a binary `nvcc` built, and
[the device-build image](#the-device-build-image-when-the-host-cannot-compile-device-code)
is where that leg runs.

The lock file holds one `compiler.<base>` section per release, and a
`cuda.<base>` section only where the toolkit is served. 26.04 also publishes
`amd64v3` package indexes beside `amd64`; `pin` records both variants in the
one section, so a host whose CPU lacks the newer variant installs the same set
from its own package names.

- `gcc-12`, because CUDA 12.0 rejects the distribution default gcc 13 for the
  host pass. Any recent compiler builds the CPU gates; the device compile needs
  exactly 12. The tracked `.bazelrc` selects no compiler on purpose; a host
  file states its own choice, and
  `tools/bootstrap/hosts/wsl2.bazelrc` is the tracked example.
  `tools/nanochat` also resolves the compiler itself, so the state below
  builds with no host file at all.
- The CUDA toolkit, for the device compile only. The Ubuntu archive does not
  hold a toolkit, so the packages come from NVIDIA's own repository. A host
  without a toolkit runs the emulation tier's toolkit-free suites, with
  `--no-compile` on the profiled run. On 26.04 the toolkit comes from NVIDIA's
  `ubuntu2604` repository, which carries 13.x, or from the runfile installer;
  the tree's device compile is pinned to 12.x, and 12.x does not accept that
  release's glibc headers, so that leg is untested there and the host states its
  own choice with `CUDA_HOME`.

A host that is not Ubuntu, or that has no `apt-get` and no `dpkg-deb`, gets the
entry's description instead. The same is true of a caller who names an offline
directory: `--from` serves the two pinned downloads, and the package sets stay
online.

## The device-build image, when the host cannot compile device code

The device compile is the one step whose toolchain must agree with itself:
`nvcc`, the CUDA headers, and the C library headers are one build. A host whose
userspace is newer than the pinned toolkit cannot produce it — 26.04 is that
host — so for that step the tree builds the toolchain as an image instead.

```bash
tools/nanochat image build
tools/nanochat image run -- tools/nanochat test //tests:sim_api
tools/nanochat image status
```

The image is built by this script (`tools/bootstrap/bootstrap.py install`)
inside `ubuntu:24.04`, so the pins above stay the only statement of what goes in
and the digest table stays the only statement of what may be downloaded. It is
a toolchain and not an environment: the checkout, the Bazel home, and the build
lock are the caller's, the command runs as the caller, and it carries a sandbox
profile's memory, CPU, and pid limits. The loop, the queue, the session, and the
fixtures never use it.
[sandbox.md](sandbox.md#the-one-image-is-a-toolchain-not-a-boundary) states the
boundary, `tools/image/README.md` the commands, and
[dependency-admission.md](dependency-admission.md#record-3-a-container-runtime-docker-or-podman)
the cost of the runtime.

One of two runtimes must be on `PATH`; the image needs no device and no driver.
Docker is the shorter path on a host that grants `sudo`. A rootless Podman needs
no daemon and no group, and the run states `--userns=keep-id` for it, because
its default mapping puts the host user at uid 0 inside the container.

```bash
# Docker
sudo apt-get install -y docker.io && sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"        # then start a new shell

# Rootless Podman
sudo apt-get install -y podman uidmap slirp4netns
# A host that restricts unprivileged user namespaces (current Ubuntu sets
# kernel.apparmor_restrict_unprivileged_userns=1) needs the restriction lifted.
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
```

`tools/nanochat image status` then reports the runtime it found and the tag the
pins need. The build downloads the base image and the whole pinned toolchain
(about 1.2 GB) and unpacks it into an image of about 4.5 GB; a device build in a
container starts with a separate Bazel cache under
`.nanochat/image/home`, so the first run is cold.

The base image is pinned by digest, and it moves in one commit with the pins:
`ubuntu:24.04` is a rolling tag, and a rebuilt base carries a newer C library
than the digest table recorded. `tools/image/README.md` states the command that
reads a digest and the two failures that mean the pair has drifted.

## The compiler the build gets

Bazel fetches its C++ toolchain by one name, `gcc`, or by the `CC` variable.
`apt-get install gcc-12 g++-12` writes `gcc-12` and no plain `gcc`, so that
install alone fails every command inside a repository fetch. The entry point
prevents this. It resolves one compiler and passes it as `--repo_env=CC`, so
the value is part of the repository cache key.

It takes the first answer it finds, in this order:

1. `--repo_env=CC` in the caller's own argument list.
2. `CC` in the environment.
3. A `--repo_env=CC` line in `.bazelrc`, `~/.bazelrc`, or the host file.
4. The probe: the pinned `gcc-12`, then plain `gcc`, then the newest `gcc-NN`
   on `PATH`.

The probe tries the pin first on every host, and not only where `nvcc` is
present. The pin is the build compiler, and it is also what the emulation
engine's link needs: GCC 13 and newer give a template's function-local
`__shared__` array a `UNIQUE` symbol inside the engine's named section, and
`ld.bfd` refuses two of those in one section, so the emulated kernels fail to
link there. A host whose compiler is newer keeps working, because the emulated
units are also compiled `-fno-gnu-unique`
(`tools/cuda_sim/emu/BUILD.bazel`, `_EMU_LINKAGE_COPTS`); the pin is what makes
the tree's own compiler the one that builds it.

The order is not cosmetic. A command-line flag beats an rc-file line, so an
unconditional probe would overrule the pin a host wrote for its own toolkit.
A run that names its own rc file with `--bazelrc` or `BAZELRC` keeps that file,
and the probe states nothing.

`tools/nanochat doctor` prints the answer on its `compiler` line, with the place
that named it. A failed fetch that reports no compiler gets one explanation
after the failure, which names the host file and the flag that correct it.

`check` prints the command of each of those entries and `install` fails on
neither of them. A host without `apt-get` reads the description instead, and a
host with neither entry still reaches the style gate, the CPU test loop, and the
emulated device suites. [hosts.md](hosts.md#toolchain) states how each host
chooses its compiler. [sandbox.md](sandbox.md#profiles) states the budget a job
runs under.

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

After the install, the per-commit gate runs two commands on a clean machine:

```bash
tools/nanochat doctor
tools/nanochat lint
```

The CPU suite is a separate gate, because it compiles the tree and takes
minutes:

```bash
tools/nanochat test
```

The profiled run is a separate device gate:

```bash
tools/nanochat test --profile h100 --no-compile
```

A host with the toolkit drops `--no-compile`, and the profiled run then compiles
the device backend for `sm_90` before it answers as that device. A host without
the toolkit needs neither: the compile is skipped, the target set is
`//tests:sim_host`, and the run says both.
`tools/ci/gates.sh` runs the two per-commit gates in order. A container image
that carries them waits for a second machine or a forge that runs them.
[hosts.md](hosts.md#host-differences) states what each class of host can run.
