# `tools/image/` — the device compile's toolchain, as one image

The loop runs on the host. The CPU tier needs a compiler and three downloaded
tools, and the emulation tier compiles the device sources with that same
compiler, so neither has a toolchain that must agree with itself. The **device
compile** is the one step that does: `nvcc`, the CUDA headers, and the C library
headers have to be one build. When a host's userspace is newer than the pinned
toolkit, that build cannot happen there — Ubuntu 26.04's glibc 2.43 declares
`sinpi`, `cospi`, and `rsqrt` with `noexcept` where CUDA 12.9 declares them
without — and this image is where it happens instead.

## What it is, and what it is not

It is a **toolchain**, not an environment:

| | |
|---|---|
| Mounted at run time, as the caller | the checkout, the Bazel home under `.nanochat/image/home`, the build lock |
| Runs as | the caller's uid and gid, so written files belong to the caller |
| Added by the image | `/opt/nanochat/toolchain/bin` on `PATH`, `CUDA_PATH` through the `bazelrc` that `BAZELRC` names, and the compiler set the pins chose |
| Not added | a copy of the tree, daemon state, a second checkout, a GPU, or the queue |

The **GPU queue and the session stay on the host**: `tools/nanochat gpuq` owns
the device and `tools/nanochat session` owns the cgroup and the namespaces, so a
device job is submitted outside the container and the container is one command
with a memory, CPU, and pid limit taken from the profile table.

## Building it

`Dockerfile` states the userspace (`ubuntu:24.04`) and runs
`tools/bootstrap/bootstrap.py install` inside it. That is the whole content: the
pin file and the digest table choose the bits, so there is no second list of
versions to keep in step, and a host that runs the installer and a host that
pulls this image get the same toolchain.

```bash
tools/nanochat image build      # build it, tagged by the pins
tools/nanochat image status     # the tag the pins need, and whether it is here
```

The tag is the digest of `Dockerfile`, the two installer modules, and the two
pin files, so a pin change or an installer change changes the tag. An image
built from older inputs cannot answer for the current ones, which is what
`status` reports.

### The base image and the pins move together

`Dockerfile` pins the base by digest. `ubuntu:24.04` is a rolling tag, and a
rebuilt base carries a newer C library than `packages.lock.toml` recorded; the
pinned compiler set then contradicts it. The build says so plainly — `E: Unable
to correct problems, you have held broken packages` while resolving the compiler
set, or `compiler: no digest for libc6-dev_…` when the archive has moved past
the lock — and the answer is to refresh both in one commit:

```bash
python3 tools/bootstrap/bootstrap.py pin        # the archive's current set
docker pull ubuntu:24.04
docker image inspect --format '{{index .RepoDigests 0}}' ubuntu:24.04
# paste that digest into the FROM line of Dockerfile, then:
tools/nanochat image build
```

The inspect line prints the same index digest a `FROM` accepts, so `docker
buildx` is not needed.

No container runtime is required for anything else in the tree: this is the one
command that needs one, and `docs/sandbox.md` states why the loop uses the
kernel primitives instead.

## Running the device legs in it

```bash
tools/nanochat image run -- tools/nanochat test //tests:sim_api
tools/nanochat image run --profile t0-cpu -- tools/nanochat test //tests:sim_api
tools/nanochat image run --net deny -- tools/nanochat build //backends/cuda:all
tools/nanochat image run --print -- tools/nanochat test //tests:sim_api
```

`--profile NAME` picks the memory, CPU, and pid limits the container gets, from
`tools/sandbox/profiles.json`; the default is `build`, because the compile is
what the image exists for. `--net deny` runs with no network, which needs the
Bazel cache warm. `--print` prints the command instead of running it.

A run needs the image: `image run` refuses an unbuilt tag rather than letting
the runtime pull a `latest` that no pin chose.

## What it costs

- **The first build is the whole toolchain.** That is the pinned set the
  installer would unpack on a host, plus the base image.
- **The first run in a container is a cold Bazel build**, because the server
  starts inside the container and dies with it. The cache under
  `.nanochat/image/home` survives, so later runs are warm; the device compile
  itself is unchanged.
- **Two caches, one tree.** The container's Bazel home is its own, so its output
  base is separate from the host's. The build lock is shared, because one tree
  has one writer and a container build must not interleave with a host build.
- **4.5 GB of image, one tag per set of inputs.** Every rebuild from changed
  pins or a changed installer is a new tag, and the layers are shared, so an old
  tag costs only its delta. Remove the ones you no longer run:

  ```bash
  tools/nanochat image status   # the tag the pins need
  docker image ls --format '{{.Repository}}:{{.Tag}}' | grep nanochat-device
  docker image rm <the tags you do not need>
  ```
- **A runtime on the host.** Docker or Podman is a third-party dependency of
  this one command, and `docs/dependency-admission.md` records its cost. Docker
  and rootful Podman run the command as the uid the run names. A rootless
  Podman maps the host user to uid 0 inside the container, so the run states
  `--userns=keep-id` and the mounted checkout stays the caller's.
  `docs/prerequisites.md` states the install line for each.

## When a run does not start

- **`python3: can't open file …: Permission denied`** — the tree is mounted at
  `/work/<name>`, not at its own path, because a home directory is `0750` and the
  runtime creates the missing parents of a mount target as the image's `ubuntu`
  (1000). Read a path inside the container at the mounted one.
- **`Cannot find gcc or CC`** — the image's `BAZELRC` must state the compiler as
  well as the toolkit path, which is why `image build` runs the installer with
  `--write-bazelrc`. `docker run --rm <tag> cat /opt/nanochat/bazelrc` shows
  what it states.
- **`key "ar" not found`** or **`libisl.so.23: cannot open`** — a tool or a
  library the unpacked compiler needs is not reachable. The image installs
  `binutils` for the first and the wrapper states `LD_LIBRARY_PATH` for the
  second.
- **A build that fails right after `PATH` or the compiler changed** — the
  generated `local_config_cc` repository is cached under
  `.nanochat/image/home` and its key does not cover `PATH`. Remove it and run
  again:

  ```bash
  rm -rf .nanochat/image/home/.cache/bazel
  ```

## When not to use it

- **The loop.** `tools/nanochat test` runs the CPU and emulation tiers on the
  host's kernel primitives, with no daemon, no image, and no root.
- **Anything with a device.** The queue owns the GPU: submit the job on the host
  and let it run the binary; the container has no device.
- **A host whose userspace already matches the pin.** `bootstrap.py install`
  gives that host the same toolchain with no runtime at all.

The version script's `.so` nodes follow the pinned series
(`tools/cuda_sim/cuda_sim.map`, held to `toolchain.toml` by
`tools/bootstrap/bootstrap_test.py`), so moving a host to a newer series is a
pin change and one line in that map, not a new image.
