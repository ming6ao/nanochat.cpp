# Build

One Bazel workspace builds every host and every precision. `tools/nanochat`
selects the configuration, applies the sandbox, and runs the command.

```bash
tools/nanochat build                                  # the CPU product, fp32
tools/nanochat build --backend=cuda                   # the CUDA product, fp32
tools/nanochat build --backend=cuda --config=hopper   # bf16, sm_90
tools/nanochat build --backend=cudasim                # the emulated backend
tools/nanochat build --all                            # every target
tools/nanochat test                                   # every non-GPU test
tools/nanochat lint                                   # the style gate
```

## What the build produces

`tools/nanochat build` builds the product of one backend. `--backend` names the
backend: `cpu` is the default, `cuda` adds the device sources, and `cudasim`
links the emulated backend, which is host code. A named config states a backend
too, so `--config=hopper` selects the CUDA product. Every statement must agree,
and a disagreement is a refusal. `--all` keeps the full workspace build,
including the tests. The artefacts a person handles are few.

- **The stage binary.** One command binary with nine subcommands. One dispatch
  path guards each subcommand with the sandbox check, so a handler never
  repeats that check.
- **The shared library.** The same graph behind a small C ABI, which the Python
  distribution loads. It is the only artefact another language links.
- **The tests.** Every gate of the tree is a target, so `--all` compiles what
  `tools/nanochat test` then runs.

The subcommand table, its flag grammar, the entry point, and the exit codes
are in [command-line.md](command-line.md).

Every executable calls the sandbox guard at startup. A binary that starts
outside `tools/nanochat` exits with the corrective command. The guard applies
the CPU, memory, and device budget of the profile, so a test or a short run
cannot take the host from another worker.

## Layers and the one seam

Dependencies point downward, and the tree has one interchangeable seam. The
stack, the host utilities beside it, and what makes the seam a link decision
are in [architecture.md](architecture.md#the-level-stack).

## Dependency invariants

The build graph enforces five rules.

1. **The workflow reaches down only.** Source above the seam includes
   `nanochat/**` and no vendor header, with two named exceptions. One host
   package may include the host-only compression header, and the native parquet
   reader is its only user. A source under `src/` may include the status
   header, and a header under `include/nanochat/` may not, so the public
   surface stays free of a vendor name. The model, the kernels, and the
   training runtime never link a database library.
2. **A backend reaches down only.** Source under `backends/` includes the
   kernel header and the tensor header, and nothing else that carries model
   knowledge. A kernel knows nothing about the model. Two leaf headers are the
   named exception: one declares the simulated capability table, and one
   declares the local device list. A leaf depends on the tensor header alone
   and holds no arithmetic, so the reference backend still computes every
   value. A new edge of that shape needs the same review as any other change
   to this rule. One backend-to-backend edge exists, and it is the emulated
   backend's: `//backends/cudasim` depends on `//backends/cpu:reference`, which is
   the same reference loops compiled a second time under `CpuRef` names. It
   exists because the library policy of that backend delegates every matrix
   multiply to the reference, and it is the only such edge.
3. **The seam holds no vendor type.** A stream is opaque, a buffer is
   `ComputeType*`, and no vendor header is reachable from the seam.
4. **No cross naming.** Nothing above the seam names a model or a device, and
   nothing below it names a graph. The seam names neither.
5. **A bring-up adds a directory.** A model bring-up edits one model directory.
   A device bring-up edits one backend directory. Neither edits a frozen
   header, a shared build file, or another package without a contract
   extension first.

Rules 1 to 3 are load-bearing. They let a backend be replaced as a build and
link decision rather than as a source change, so a stable interface is the
default and cheap by construction. Rules 4 and 5 are the isolation promise:
they keep two workstreams out of each other's files. The evolution rules for a
frozen header are in
[model-bringup.md](model-bringup.md#evolution-rules).

## Build configurations

Architecture, precision, backend, and device answer are build and link
choices, and they are not run-time switches. The default build is the CPU
backend at fp32, for the one architecture the tree declares, with no answer
override. The backends are libraries and not artefacts: the workflow compiles
once and links either one.

A named configuration sets one or more of the four values, and named
configurations are additive, so `--config=cuda --config=bf16` is one build.
The table states what each configuration sets, and a dash means that the
configuration leaves the default value in place. A script generates the table
from the tracked Bazel configuration, so no row drifts from the build.

<!-- BEGIN GENERATED: build-configurations -->
| Configuration | Architecture | Precision | Backend | Simulator |
|---|---|---|---|---|
| _the default build_ | `sm_90` | `fp32` | `cpu` | off |
| `--config=fp32` | — | `fp32` | — | off |
| `--config=bf16` | — | `bf16` | — | off |
| `--config=fp8` | — | `fp8` | — | off |
| `--config=cpu` | — | — | `cpu` | off |
| `--config=cuda` | — | — | `cuda` | off |
| `--config=cudasim` | — | — | `cudasim` | off |
| `--config=sim` | — | — | — | reference |
| `--config=hopper` | `sm_90` | `bf16` | `cuda` | off |
<!-- END GENERATED: build-configurations -->

The `sim` column says what answers for the GPU. `sim` compiles the
capability override, so `GetCaps()` reads the device profile table named by
`NANOCHAT_PROFILE` instead of reading the host. Every value is still
computed by the reference loops, so the engine changes capabilities and never
numerics.

`sim` belongs to the reference backend alone: the override lives in that
backend, and a CUDA build links the GPU instead. So `--config=cuda --config=sim`
reaches no target and changes nothing. The emulated backend is the other case. It
answers as a declared device without the override, so `--config=cudasim
--config=sim` is one build, and there `sim` is what compiles the pointwise floor
out. Device code otherwise runs under the emulator, which
interposes the runtime.

A warning is an error in both compiler passes of every build, so no
configuration selects strictness and the log holds no warning that a reader
learns to skip. A target that compiles against the vendor headers states its
own options, because those headers emit warnings the tree does not own.

The device pass suppresses one diagnostic by number, and it is the only one.
`20012` reports a redundant `__host__ __device__` annotation on a function that
is defaulted at its first declaration. `include/nanochat/tensor.h` states the
pair on the defaulted `Bf16` constructor. The annotation records the intent,
and the device pass ignores it. A newer toolkit reports that fact as a
warning, and `nanochat.bzl` names the number and the reason.

The host pass suppresses two. The deprecation warning for the legacy cuBLAS
enums that `gemm.cu` still names carries no information, because the
interposer reports those enums directly. `-Wno-psabi` removes the GCC 4.6
note that a parameter with 64-byte alignment changed its passing rules. A
kernel that takes a `CUtensorMap` by value passes such a parameter, and
`__grid_constant__` requires that by-value form. One compiler builds both
sides of every call, so the note states nothing.

A device configuration also builds at `-c opt` (`.bazelrc`), because the nvcc
`fastbuild` feature states `-O0` and the shared copts state `-O2`. One value
reaches nvcc, so the device pass reports no conflicting redefinition. `sim`
takes the same mode, because a simulated run compiles device code as well: the
symbol gate holds a device test binary in its runfiles. The mode states
`-DNDEBUG`, so a device build holds no debug parameter check at the kernel
seam.

`cuda` and `hopper` differ in scope, and not in kind. `cuda` selects the
backend alone, so the architecture and the precision stay at their defaults
and the build serves the one GPU the tree declares at fp32. `hopper` is a
complete device build (the backend, `sm_90`, and bf16), and it is the choice
for a check that needs a GPU.

The commands a task usually wants are these.

| Task | Command |
|---|---|
| the CPU product | `tools/nanochat build` |
| the CUDA product | `tools/nanochat build --backend=cuda` |
| a real Hopper GPU | `tools/nanochat build --backend=cuda --config=hopper` |
| the emulated backend, no device | `tools/nanochat build --backend=cudasim` |
| every target, to run the tests | `tools/nanochat build --all` |
| a simulated device, with no GPU | `tools/nanochat test --profile h100` |
| device code, with no GPU | `tools/nanochat test --config=cudasim --config=sim` |

Two things about the table are easy to miss.

- **A precision needs an architecture that has it.** `--config=bf16` alone
  leaves the declared architecture in place, and a bf16 build on a GPU without
  bf16 fails at model creation, with the device name in the message.
- **No configuration selects the collective or the warning level.** The native
  ring is the one implementation and it is the default, and a warning is always
  an error, so `--config=cuda` is the whole backend choice.

The architecture is the one GPU the tree declares. Any other GPU is not a
target, so a binary built here holds no code for one.

`tools/nanochat build` and `tools/nanochat test --profile` answer different
questions. `build` compiles the targets you name, or the product of the backend
you name, with the flags you pass, and stops. A profiled run starts from a
device declaration. It reads the
architecture and the precision of that device, compiles the device code for
it, and then runs a suite under the profile the device names.
`//backends/cuda:device_compile` carries the compile: it links the whole
device backend, so every kernel is built for the declared GPU even on a host
with no GPU. A bf16 device build reaches the hand GEMM's warpgroup body, which
compiles in about twenty seconds, so `--no-compile` no longer saves a long
action.

## Resource bounds

One small host serves several agents, and every worktree is its own workspace
with its own long-lived server. Left unbounded, those servers accumulate, and
each one sizes its action pool to the whole machine. The tracked Bazel
configuration therefore bounds the servers, and `tools/nanochat` serializes
the builds. The tracked file holds the values; this section holds the reason
for each one.

- The server heap is capped.
- An idle server exits instead of lingering for the default three hours.
- The kernel may stop a server under memory pressure.
- One server's action pool and memory hint are bounded.
- `tools/nanochat build` and `tools/nanochat test` take one exclusive lock, so
  at most one worktree compiles at a time. The lock descriptor is closed on the
  client so the detached server cannot inherit it.
- `tools/nanochat shutdown` stops the current workspace's server.

The host budget that these bounds protect is in [sandbox.md](sandbox.md).

### One device compile at a time

A device compile of a large template target holds two to three GiB. Four such
actions at the default action count exceed the host, and the memory hint of
the build is a scheduling hint and not a limit. Two rules follow.

- Build a heavy template target with one action. A local configuration may
  define its own action cap, so the tracked default stays unchanged.
- A stalled build is not a slow build. Read the memory pressure before you
  wait. The kernel reports the share of time that a task stalled on memory.
  The process statistics report the processor time that a compile has used. A
  high stall share beside a low processor time means that the build waits on
  memory. Stop it and restart with one action, because a longer wait does not
  finish it.

### A build inside a session

A session worktree places the build in the session slice and in a private
network namespace. The kernel then stops the compile and not the session. An
external repository that is not already fetched stops a build with no network,
and one command with the host network fetches it. A repeat build reuses the
server. The shared headers stay read-only in a session, and one flag makes
them writable for the workstream that owns them. Outside a session there is no
slice and no namespace, so a long build wants a hand scope.

## Third-party code

The tree has three third-party dependencies, and two of them reach a shipped
binary.

| Dependency | Kind | Cost to the binary |
|---|---|---|
| the CUDA runtime and cuBLAS | linked library | none at build time, and the vendor runtime at run time |
| the host compression library | linked library, host tools only | one link edge in the native parquet reader |
| the status library | header plus library, host side alone | one link edge in each host target that carries a status value |

The CPU build links the math library, the host thread runtime, and the status
library across the host sources. Neither backend links cuDNN or a vendor
collective: the native ring needs no vendor library.

### A new dependency needs a record

A fourth dependency needs a record before review.
[dependency-admission.md](dependency-admission.md#the-rule) states the five facts
a record carries and the three limits that no record can waive.

### The vendor tree is not a dependency

This tree fetches two archives: the ZSTD source that the native parquet reader
compresses with, and the Abseil source that the host layer calls. It also
fetched the NVIDIA CUTLASS headers for the Hopper GEMM mainloop, and that arm
left the tree in this revision (`docs/kernels.md` [The GEMM: the warpgroup
body](kernels.md#the-gemm-the-warpgroup-body) states the removal). The fetch, the `MODULE.bazel` repository rule, and the `@cutlass`
dependency are gone. A device pass therefore compiles no vendor header, and
the heaviest device object is the hand warpgroup body at nineteen seconds.

A Hopper target still names its own architecture. The rule that compiles a
CUDA target takes an architecture list, and that value replaces the
command-line default for that target alone. The warpgroup body needs the
Hopper tensor-core architecture spelling, so its target states it and the
tree's default build stays at the one architecture the tree declares. No
tracked configuration line changes, and no command line gains a flag.

## Backends, precision, and devices

A backend is selected at build and link time.

| Backend | Implements | Notes |
|---|---|---|
| the CPU backend | every function of the seam, with plain loops | the reference, the correctness baseline, and the fixture producer; the math library and the host thread runtime |
| the CUDA backend | every function of the seam; cuBLAS for GEMM | fp32 or bf16, by the build; no cuDNN, no vendor collective |

A backend is also the unit of the **library policy**. The policy names the
seam entries that the backend serves itself. It also names the entries that
the backend delegates to the CPU backend. `Caps::has_cublas` states it.

The design makes the field part of the backend answer. A declaration says what
the silicon can do. A backend says how it serves the call.

The emulation engine is a third implementation of the seam, and
[emulation-engine.md](emulation-engine.md) [The three
backends](emulation-engine.md#the-three-backends) states it as the `cudasim`
backend. `--config=cudasim` selects it: the device sources compiled by the host
compiler, the reference loops beside them for the library policy, and the
engine's host runtime for memory. It needs no toolkit and no GPU, and a run
pairs it with `--config=sim`, because the host is not a card. The document
states what a host can prove and what stays a device gate.

### Precision

One precision exists per build, and no run-time type dispatch occurs. The
build selects the source, or the code reads the build's compute type. No
source tests the numeric define; the one header that defines the value is the
only file that may branch on it.

- The CPU computes in fp32, and so does a default device build.
- A bf16 build computes in bf16 on the one GPU the tree declares.
- The fp8 compute type computes in bf16 and quantizes the eligible matrix
  multiplications.
- The persistent state stays fp32 in every build, so the parameter gradient is
  always a single-precision value even when the compute type is bf16.

The backend reports the type set it supports. A bf16 build on a device without
bf16 fails at model creation, with the device name in the message. The
precision policy, the fp8 tier, and the accuracy bounds are in
[precision.md](precision.md).

### Devices

A GPU is a row of a backend declaration file, and that file is the single
device declaration of the tree. The resolver and the planner both derive their
rows from those files, so a device bring-up adds a file and no header row. The
capability bit names come from the capability vocabulary.

The declaration is the device axis, and a host is a row of it. `cpu` sits
beside the GPUs, and the emulated part is a row of its own rather than a fixed
answer in code.

One GPU serves the tree today: the Hopper training GPU of
`backends/cuda/caps.json`. It has fp32, bf16, and fp8 arithmetic, tensor-core
instructions, and a 232,448-byte shared-memory limit. A device declares only
the precision and the capability bits that its silicon honors, because a
declaration may not grant what the GPU lacks. The planner and the roofline
report refuse a device that has no row, and they name it.

### Adding a backend

A backend is a directory under `backends/` and one configuration value. The
workflow sources and the public headers need no change. The directory provides
every function of the seam, a declaration file for each device it serves, and
the tests that compare its kernels against the reference backend on small
shapes.

A new kernel reaches below the replacement boundary of the seam. It therefore
touches a frozen header, under the evolution rules in
[model-bringup.md](model-bringup.md#evolution-rules).

## The Python distribution

The Python surface is one distribution with two import packages and four
boundaries. A boundary is a promise about imports, and the base install
carries every boundary at no third-party cost.

| Boundary | May import | Counted dependencies |
|---|---|---|
| the C++ core | the C runtime, the vendor runtime, and the status library | three to five libraries |
| the Python core | the standard library, and the C++ core through the C ABI | zero packages |
| the adapters | the standard library, the Python core, and the adapter extras | one to six packages |
| the hosts | any boundary | per host |

The arrow points down. A boundary imports a lower boundary and never a higher
one. Five rules hold this shape.

1. The Python core imports the standard library and nothing else.
2. An adapter module imports its heavy package inside the function that needs
   it, so the module loads with no extra installed and the base install stays
   pure.
3. A host imports either package. A notebook is a host.
4. No package imports a host.
5. A public header names no vendor type. That rule is invariant 3 of the build.

An adapter is the only place that names the reference implementation of the
model. The Python core reaches an adapter by being handed a callable, never by
naming the module.

### The gates that hold the boundaries

Five gates run in the CPU test loop, so a broken boundary fails a build and
not a review.

| Gate | Fails when |
|---|---|
| the standard-library scan | a file of the Python core imports a name outside the standard library, including an import inside a function |
| the isolated import | a fresh interpreter with no site packages cannot import the package and resolve every public name |
| the pure base install | the package description declares a base dependency, or the file is missing |
| the fixture provenance | a fixture record names no producer environment or no producing module |
| the core independence | a file of the Python core mentions the adapter package, even in prose |

### Installing

The base install carries both import packages and no dependency. A task
installs one extra, and the extras name a job rather than a package list.

| Task | Install line |
|---|---|
| read a stage from the Hub | `pip install "nanochat-cpp[hub]"` |
| train on a rented device | `pip install "nanochat-cpp[hub]"` and a binary wheel |
| produce a parity fixture | `pip install "nanochat-cpp[reference,nanochat]"` |
| build SFT data from the Hub | `pip install "nanochat-cpp[reference,nanochat,hfdata]"` |
| develop on a workstation | the source tree and Bazel |

One repository has one Python environment, at the checkout root:

```bash
python3 -m venv .venv
.venv/bin/pip install -e 'python[modal]'
```

A task adds its extra to that environment and nothing else. The base install
carries no dependency, and the isolation gate runs its own `python3 -I -S`
interpreter, so the environment cannot hide a layering break. `.gitignore`,
`.bazelignore`, and `IMAGE_IGNORE` in `tools/modal/app.py` keep git, Bazel,
and the image from reading it, and a host without one builds and tests from
the system `python3`.

### The shared library

A pure wheel cannot carry one shared library for every architecture, so a
binary wheel states its architecture in the package name. The search order of
the loader, the fallback build, and the cache are in
[python.md](python.md#kaggle-delivery). A wrong architecture fails at
initialization with the corrective command.

### A container

A rented container installs the package at image build and fetches the weights
at run start. The weights live in a volume keyed by the stage revision, so a
new checkpoint costs a download and not an image build.

A build cannot run at image build time against a cold cache, because a volume
attaches to a function and not to an image. The image therefore copies the
module graph and the tooling, resolves the external repositories, and the
build runs inside the container against a cache volume. A warm cache makes the
second run cheap, so one warm function pays the first compile.

The toolkit is a layer above the source tree, so a source change rebuilds it.
Keep it out of the image once the binary wheel is the install path.

### A notebook

A notebook cell installs the package and one binary wheel, and it sets the
sandbox backend to none. The cell does no clone and no build. The logic stays
in the notebook package, and a cell holds no logic.

## The parity seam

A comparison with the reference implementation is a file, not an import.

```text
      producer (an adapter, offline)        consumer (the Python core, no torch)
torch, nanochat  -->  fixtures/*.bin  -->  a CPU test
a data library   -->  packed rows     -->  the supervised fine-tuning command
```

The producer runs in an environment that holds the reference checkout and the
adapter extras. It writes the bytes and records that environment. The consumer
reads the committed file with the standard library only, in the CPU loop.

A fixture record names two things beside its hash and its size. The producer
record names the interpreter, the reference library versions, and the
reference revision. The generator record names the module that wrote the
bytes. A gate fails a record that lacks either one, so a parity claim always
names an environment that a reader can rebuild.

One command runs a producer: `tools/nanochat parity produce <kind>`. The tool
resolves the reference environment from the extras of the distribution and
runs the adapter module. No producer runs under `tools/nanochat test`, so the
build lock and the sandbox cover every long job.

The producer lives in the adapter package, and the fixture travels as data. A
new comparison adds a kind to that package and a test that reads the bytes.
The known differences from the reference implementation, with their status,
are in [parity.md](parity.md).

## Logs

A dated record of a real run, newest first. An entry states the command and
what happened. This is a record and not a reference: it holds the measurements
that no other file holds.

### 2026-11-13 — the CUTLASS probe does not compile on this host, and the fix

**Retired.** The probe and the vendor mainloop left the tree on 2026-11-23, so
the commands below name targets that no longer exist. The record stays because
the lesson is about one compiler process per body, and it is the reason the
memory guard of `docs/sandbox.md` holds the values it holds.

**Command.** `tools/nanochat build --jobs=1 //dev/cutlass/...`, three times,
then `tools/nanochat build --jobs=1 //dev/cutlass:cutlass_probe`.

**Observed.** The one source `dev/cutlass/cutlass_probe.cu` held thirteen
Hopper mainloop instantiations. The first run went beside the rest of the
tree. It spent 2,372 s in that action at 3.1 GiB, and the host sat at 78
percent memory pressure with 233 MiB free. The second ran alone. It spent
1,018 s of processor time in 3,100 s, took 282,000 major page faults, and read
1.5 TB back from disk by one compiler process. The third lowered both compiler
passes and ptxas to `-O1`, and ran 1,743 s without leaving the front end. A
profiled run of `//tests:sim_api` reached the bf16 GEMM candidate and held it
for 829 s before it was stopped.

A later run crawled and looked hung. One `cicc` process held 2.88 GiB after
119 s, and it had used 23 s of processor time, so it ran at 20 percent of a
processor. The scope read `memory.high` 3 GiB, `memory.max` 4 GiB, and
`memory.swap.max` 0. The kernel reported 92 percent of the time in full memory
stall. No run finished, and the guard is the memory of the host, not the
flags: the same work at full processor time is minutes.

**Cause.** Two sizes were wrong. One Hopper kernel body needs 3.0 GiB
resident, the same at `-O0`, `-O1`, and `-O2`, so `-O1` never helped: the cost
is template instantiation and PTX generation. The twelve bodies also sat in
one translation unit, so one action held about nine minutes of work. The
`build` profile allowed 3 GiB high, which is less than one body beside the
Bazel server. The scope has no swap, so the compiler made no progress and did
not fail either.

**Fixed.** `dev/cutlass` compiles one entry per action, so one process holds
one body (the probe's README, since retired). The `build` profile carries 4
GiB high and 5 GiB max, which holds one body beside the server and stays under
the 6 GiB aggregate (`docs/sandbox.md`, `## Profiles`).

**Verified.** Each compile runs at 97 percent of a processor. A cold build
takes 603 s at `--jobs=1`, from fourteen actions at about 43 s each, and a
repeat build is one cached action. Two actions at once held 3.8 GiB and ran at
30 percent of a processor each, so the probe's targets are `manual`. A `//...`
wildcard skips the probe, and its label builds it on purpose. The report and
the object are unchanged, and `cuobjdump -sass -arch sm_90a` still counts 12
kernels and the instruction mix the probe's README recorded.

### 2026-11-12 — a stalled build is not a slow build

**Command.** `tools/nanochat build --jobs=4` over two device targets, beside
two editor processes.

**Observed.** The two compiles held 3.5 GiB and the editors held 1.0 GiB, so
the host of 7.8 GiB had 233 MiB free. One compiler process used 29.7 seconds
of processor time in 1122 seconds of wall clock, with no error and no
out-of-memory kill. A restart with one action took the memory pressure from 84
percent to 3 percent and raised the available memory from 1.7 GiB to 5.2 GiB.
A high stall share beside a low processor time means that the build waits on
memory, so stop it and restart with one action.

### 2026-11-10 — the build cache on a rented volume

**Command.** `modal run tools/modal/app.py::warm_cache`, then one build of the
Turing leg inside a container.

**Observed.** The build had 190 actions and read 133 disk cache hits. A warm
volume took 19.1 seconds and the first read after the warm function took 101.9
seconds, beside 3.4 seconds from a local disk. The volume's latency per file
is the cost. One package layer above the source tree cost 215 and 63 seconds
of installation for a profiler that a GPU job never runs.

### 2026-11-08 — three device compiles, and the kernel stopped one

**Command.** `tools/nanochat build --jobs=4` over the Hopper GEMM targets.

**Observed.** Three device compiles ran at once and held 2.3 to 2.9 GiB each.
The kernel ran the out-of-memory killer on one compile. The swap file was
already full, so the host thrashed first. The default action count bounds the
count and not the memory, so one compile of a large template target is the
unit that must fit.
