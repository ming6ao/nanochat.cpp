# Dependency admission

How the tree admits a third-party dependency, and the record of each admitted
dependency. The first record is the Abseil pin. The dependency invariants of
the build are in [build.md](build.md#dependency-invariants). This document
states the admission rule and the cost of each admission.

**Owner.** Architect. The four policy texts this document overrides are
architect-owned: `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, and
[build.md](build.md#third-party-code).

## The rule

A new dependency needs five facts before a reviewer accepts it. A proposal
without one of them is not ready.

| Fact | Where it is recorded |
|---|---|
| An owner, and one record in this file | [record 1: Abseil 20260817.0](#record-1-abseil-202608170) of this document |
| The counted cost to a shipped binary | the table in [build.md](build.md#third-party-code) |
| A boundary rule: the packages that may include its headers | the same record, [the boundary rule](#the-boundary-rule) here |
| A gate: the check that stops an unapproved include | `python/nanochat_cpp/lint.py` |
| A rollback: the number of edits that removes it | the same record, [rollback](#rollback) here |

Three limits apply to every dependency, and no record can waive them.

1. No dependency reaches a frozen header, the kernel seam, or a device pass.
   The reason is dependency invariant 3 in [build.md](build.md).
2. No dependency type crosses the C ABI in `include/nanochat/capi.h`.
3. A program that uses `include/nanochat/**` alone does not need the
   dependency.

## The admitted set

| Dependency | Version | Form | Boundary |
|---|---|---|---|
| CUDA runtime and cuBLAS | CUDA 12.0 toolkit | linked library | `backends/cuda/` |
| ZSTD | 1.5.7 | linked library | `src/parquet/` alone |
| Abseil | 20260817.0 | header plus library | `src/` and `tests/` alone |
| GoogleTest | 1.18.0 | header plus library | the test targets alone |

The CPU build links the math library and the host thread runtime, and nothing
else. The set above is the whole counted cost of the build. GoogleTest is the
one test-only entry: no shipped target links it, so it adds nothing to a
binary that a user runs.

## What a pin means

A pin is the `bazel_dep` line plus the lock file. The lock file is the record
of what the build fetched, so a pin that the lock does not agree with is a
defect. Bazel version selection takes the highest requested version in the
module graph. A pin therefore holds only when no other module requests a
higher version.

## Record 1: Abseil 20260817.0
### The pin

```python
bazel_dep(name = "abseil-cpp", version = "20260817.0")
```

| Fact | Value |
|---|---|
| Registry | Bazel Central Registry, no yanked version |
| Identity | Abseil LTS branch, August 2026 |
| Integrity | `sha256-9+BRed85xFQ0ytQz9Xg4QLs3iOy8yKXb5E4vGtys6EH0=` |
| Language baseline | C++17, so the tree's C++20 pin is compatible |
| Targets the tree uses | `@abseil-cpp//absl/status`, `//absl/status:statusor` |
| Breaking changes | `absl::void_t` deprecated, hashtable iterators tightened. No change to `absl::Status` |

### The graph cost

The pin moves three modules and adds one. The table states the state before
the pin and after it.

| Module | Before | After | Cost |
|---|---|---|---|
| `abseil-cpp` | 20250814.1, reached through `protobuf` | 20260817.0 | one new archive, 2.4 MB |
| `rules_cc` | 0.2.17 | 0.2.22 | every C++ target rebuilds |
| `protobuf` | 33.4 | 35.0 | no target in the tree builds it |
| `gloop` | absent | 20260708.rc1 | one archive, 2.7 MB, and two loaded BUILD files |
| `tcmalloc`, `boringssl` | absent | declared by `gloop` | no archive is fetched |

`protobuf` 35.0 requests `abseil-cpp` 20250512.1, so the pin above wins
version selection. The graph requires no later release of Abseil.

### Why gloop stays

`gloop` is not a visibility artifact. It is a hard build edge, and the tree
cannot remove it without patching vendor metadata.

| Reference | Count | Effect when the module is absent |
|---|---|---|
| a `deps` entry in `absl/strings/BUILD.bazel` | 1 | `no such target` |
| `visibility` entries in nine BUILD files | 61 | the package does not load |

The edge is `@do_not_use_for_gloop_visibility_only//gloop/base:fprint`, and
`//absl/strings:cord` declares it. `//absl/status:status` depends on
`//absl/strings:cord`, so every status user depends on the edge.

Three facts limit the cost. The two gloop targets the tree builds are headers
alone. `gloop/base:fprint` depends on `//gloop:enforce_gloop_support` alone.
So the archives of `tcmalloc` and `boringssl` are never fetched, because the
tree builds no target that needs them.

This section records one landmine. `gloop/enforce_gloop_support.h` stops the
build
with `#error` unless the compiler is Clang 21 or later at C++20. No Abseil
source includes that header in this release, so the diagnostic stays dormant.
A later Abseil release can change that. [the gates](#the-gates) states the
gate.

The tree rejected three options.

| Option | Why it is rejected |
|---|---|
| `single_version_override` with a patch | the patch touches 63 vendor lines and needs a rebase on every Abseil bump |
| `archive_override` with the same patch | same maintenance cost, plus a tar file the tree owns |
| pin `20260526.0` | it holds no gloop, but it gives up the requested version |

### The boundary rule

There is no adapter header. A host source includes Abseil and names the type
directly.

```cpp
#include "absl/status/status.h"
#include "absl/status/statusor.h"

[[nodiscard]] absl::Status ParseRecordFile(const std::vector<std::uint8_t>& bytes);
```

A function returns a status, or `absl::StatusOr<T>` when it also produces a
value. The caller reads `ok()`. A place that keeps `bool` writes the two-line
conversion once, where its boundary is. No helper hides it.

Four rules follow, and [the gates](#the-gates) gates all four.

1. A public header names Abseil only when no device source reaches it.
   `include/nanochat/model_spec.h`, `include/nanochat/data.h`,
   `include/nanochat/config_validate.h`, and `include/nanochat/mesh_validate.h`
   do, and no `.cu` or `.cuh` source reaches any of them.
   `include/nanochat/config.h` and `include/nanochat/mesh.h` stay vendor-free,
   because `backends/cuda/gemm.cu` and `backends/cuda/device.cu` reach them.
2. No file under `backends/` that a device source reaches includes one. The
   schedule's judge sits in `ring_schedule_judge.h`, which no device source
   reaches, so it names a status; `native_sync.cu` reaches `ring_schedule.h`, so
   that header stays vendor-free. This record also holds one
   transitive edge: `backends/cuda/fused_overrides.cc` includes
   `nanochat/plan.h`, and `plan.h` includes `nanochat/model_spec.h`. That file
   is a host source, so the device pass parses no Abseil header.
3. No `.cu` or `.cuh` file includes one, because the device pass parses no
   Abseil header. The gate closes every file a device source reaches, whatever
   directory holds it, so rules 1 and 2 and this rule agree by construction.
4. A caller checks `ok()` first. With exceptions off, `value()` on a not-ok
   status stops the process.

A header earns rule 1 in one way: no `.cu` or `.cuh` source reaches it,
directly or through another header. The `absl` gate computes that graph on every
run, so the rule holds no list and no name to maintain. A `backends/` host source
may reach a header, and that is rule 2's edge, not a device pass.

The gate is stricter than rule 1 alone. No file a device source parses may name
Abseil, whatever directory holds it, so `src/runtime/distributed.h` and
`include/nanochat/config.h` are both closed to it. A source under `backends/`
stays closed too, because rule 2 states the directory.

### The migration

The tree held 140 functions that return `bool` and can fill a `std::string*`
`error`. A header that a device source reaches keeps the `bool` signature, and
its source converts at that boundary. The migration set is therefore the
sources under `src/` and the public headers rule 1 admits.

| Step | Package | Sites | State |
|---|---|---|---|
| 1 | `src/json.{h,cc}` | 6 | done |
| 2 | `src/record_file.{h,cc}` | 14 | done |
| 3 | `src/parquet/format.{h,cc}`, `src/parquet/levels.{h,cc}` | 6 | done |
| 4 | `include/nanochat/model_spec.h`, `src/spec/model_spec.cc` | 26 | done |
| 5 | `include/nanochat/data.h`, `src/data/data.cc` | 10 | done |
| 6 | `src/harness/rl_fixture.h`, `src/rl_{worker,step}_command.cc` | 14 | done |
| 7 | the tail under `src/`, and the handlers of `src/harness/command.h` | about 20 | done |

No function in the tree takes a `std::string* error` any more. A check needs no
file set: the parameter is an error wherever it appears.

Two shapes keep a `bool` or an integer, and neither carries a message pointer.

- A command handler, because `int Run*(int, char**)` is the shape `main` fixes.
  A failure prints `status.message()` and returns the exit code.
- The C ABI, because `include/nanochat/capi.h` reports an integer code and a
  thread-local message. That is its own shape, and it converts once.

The two checks that a device source would otherwise see are free functions in
host headers: `ValidateConfig` in `nanochat/config_validate.h` and
`ValidateMeshSpec` in `nanochat/mesh_validate.h`. No device source reaches either
header, so both name a status.

Every step keeps each message string unchanged, because a fixture and a log
pattern read those strings.

Every step keeps each message string unchanged, because a fixture and a log
pattern read those strings.

Step 6 removed the last `bool` factory in the RL path. `src/harness/rl_fixture.h` and
the two RL commands held four factories that returned a value and filled
`error`, so a failure returned a partial configuration. Each one now returns
`StatusOr<T>`, and the callers read `status()` before they read the value.

Step 4 took the public signature with it. `ParseModelSpec` and `LookupModelSpec`
return `StatusOr<ModelSpec>`, `ValidateModelSpec` returns `Status`, and
`ModelSpecToConfig` returns `StatusOr<Config>`. The out-parameter and its
`std::string* error` are gone, so a caller reads `ok()` before it reads a value,
and a rejected spec leaves no partial object behind.

Step 5 moved the container reader's internals and took the public signature
with it. `Checkpoint::Load` returns `absl::Status`, and the three sections are
read into locals, so a failed read leaves the checkpoint unchanged. The writer
holds the same shape. `Checkpoint::Save` returns `absl::Status`, so both halves
of the container name the reason and the path, and a caller reads `ok()` at
each one.

Step 7 keeps the same shape as step 5. A validator returns a `Status` and writes
through a pointer, which costs one line per field. The private units of `src/`
now return a status: the checkpointer, the evaluator, the model factory, the RL
worker, the recipe rule, and the two command helpers.

The two public headers that no device source reaches followed. `Model::Create`
answers `StatusOr<std::unique_ptr<Model>>`, so a caller reads `ok()` before it
reads the model. `DocumentSource::Next` answers `StatusOr<bool>`, where a
`false` value with an ok status is the end of the input, and
`DocumentSourceFactory` answers `StatusOr<std::unique_ptr<DocumentSource>>`, so
a source that cannot open reports why instead of returning null.

Step 7 took the last groups with it. `Config::Validate` and
`MeshSpec::Validate` left their device-reachable headers for host-side ones, so
a `Config` and a `MeshSpec` are still checked by one function each. The schedule
judge of the collective moved to `ring_schedule_judge.h`, which no device source
reaches. The test scaffolding followed, so `AcceptFixtureVersion`, `ReadFixture`,
and `ReadAll` answer a status too.

These decisions fix the shape of the host layer. A leaf returns `Status`. A
factory that can fail returns `StatusOr<T>`. A validator returns `Status` and
writes through a pointer. A header a device source reaches keeps `bool` and
converts the status at its own edge.

A step lands as one commit that runs the gates of [the gates](#the-gates), and
it adds its files to the migrated list.

### The gates

Three checks join `python/nanochat_cpp/lint.py`, and one test joins the CPU
loop.

| Gate | Rule | Where |
|---|---|---|
| `absl` | an `#include "absl/..."` line in a `.cu` file, in any file a device source reaches, outside `src/` and `tests/`, or outside `include/nanochat/` | `lint.py` |
| `errorparam` | a `std::string* error` parameter anywhere in a tracked source | `lint.py` |
| `gloop` | an include of `gloop/**`, whose header stops a build under gcc | `lint.py` |
| `//src/parquet:levels_test` | an ok status, a failure status, and the message a caller reads | already covered |

The `errorparam` gate held a list while the migration ran. That list is gone.
The parameter is an error in every tracked source, so the check needs no file set
and no count. The `absl` gate walks the include graph for the same reason, so it
holds no list of headers either. `python/tests/lint_test.py` holds one case per
check, so a check that stops working is itself a failure.

### Verification

Run every command through the entry point.

```bash
tools/nanochat build
tools/nanochat check
tools/nanochat lint
```

Four facts come from the first build of the pinned release on the WSL2
guest, at CUDA 12.0 and `gcc-12`.

1. The status targets build under Bazel 9.2.0 with `rules_cc` 0.2.22, in 39
   seconds over 114 actions.
2. `abseil-cpp` reads `20260817.0`, and `rules_cc` reads `0.2.22`, in the lock
   file.
3. The fetched repository set holds `abseil-cpp` and `gloop`, and it holds no
   `tcmalloc` and no `boringssl`. The two are module metadata alone, as
   [the graph cost](#the-graph-cost) states.
4. No file under `absl/` in the fetched tree includes a `gloop/` header, so the
   Clang 21 diagnostic stays dormant.
5. `tools/nanochat check` builds the whole test set and passes 123 tests at this
   revision, with `rules_cc` at 0.2.22.
6. `tools/nanochat lint` passes over 329 sources, including the three checks of
   [the gates](#the-gates).
7. `tools/nanochat build --all` compiles all 329 targets. That includes the
   device targets of `rules_cuda` 0.3.0, so `rules_cc` 0.2.22 does not break
   the CUDA rule set.

The build is also the measurement. The operator records the size of the stage
binary and the time of the heaviest device object in
[baselines.json](baselines.json) when either value is a claim.

### Rollback

Three edits remove the dependency.

1. Delete the `bazel_dep` line, and put the `rules_cc` pin back to `0.2.17`.
2. Remove the `@abseil-cpp` deps from the host targets.
3. Regenerate `MODULE.bazel.lock`.

Two public headers name an Abseil type outside `src/` today:
`include/nanochat/model_spec.h` and `include/nanochat/data.h`. No file under
`backends/` and no device source names one, so the rollback holds no trap
there. Step 7 adds `include/nanochat/model.h` to the rule 1 list. Each header
goes back to `bool` and a message in the same edit that removes its dep.
When only `gloop` causes a problem, a `single_version_override` on
`abseil-cpp` down to `20260526.0` is the narrow move.

## Record 2: GoogleTest 1.18.0

### The pin

```python
bazel_dep(name = "googletest", version = "1.18.0.bcr.1")
```

| Fact | Value |
|---|---|
| Registry | Bazel Central Registry, no yanked version |
| Identity | The googletest release 1.18.0, with the registry's patches |
| Integrity | `sha256-bjGRwUVUaLP8NaQX+1ZcHFBxruG35/heMM9IqY032LU=` |
| Language baseline | C++17, so the tree's C++20 pin is compatible |
| Targets the tree uses | `@googletest//:gtest` alone |
| Breaking changes | Release 1.18 merges the matcher library into `:gtest`, so there is no `:gmock` target to name |

### The boundary

GoogleTest is the test framework: `TEST`, `TEST_F`, `EXPECT_THAT`, and the
matcher library. Four rules hold it to the test targets.

1. Only a `cc_test`, a `cuda_test`, or a test-only binary links it, and
   `gtest_deps()` in `nanochat.bzl` is the one place that names the labels.
   A shipped target therefore gains no GoogleTest symbol.
2. `//tests:test_main` is the one entry point. It runs the sandbox guard and
   then GoogleTest, so a test file holds no `main` and no test can skip the
   guard (`docs/testing.md`, the harness section).
3. No file a device source parses includes a GoogleTest header.
   `backends/cuda/kernels/testing/gpu_test_utils.h` is parsed by
   `attention_hopper_test.cu`, so that header keeps its own typed checks and
   names no GoogleTest type. The device tests that include it keep a `main`
   that returns non-zero when their own failure count is not zero.
4. The Abseil status matchers stay in the abseil-cpp record:
   `@abseil-cpp//absl/status:status_matchers` is a `testonly` target of that
   pin, so `EXPECT_THAT(status, IsOk())` adds no dependency of its own.

### The graph cost

The pin moves one module and adds none. The release requests `abseil-cpp`
`20260526.0`, and the tree's pin is above it, so the higher pin wins and the
Abseil record still states that cost. The release also requests `platforms`
and `re2`, which the module graph already holds.

### Verification

`tools/nanochat check` runs every converted target, and `tools/nanochat lint`
holds the style gate over the same files.

### Rollback

Three edits remove the dependency.

1. Delete the `bazel_dep` line, and regenerate `MODULE.bazel.lock`.
2. Delete `gtest_deps()` from `nanochat.bzl` and from the test targets.
3. Delete `//tests:test_main`, and give each test file its `main` back.

## Host tools, outside the admitted set

A host tool is not part of the build: no target links it, no header reaches the
tree, and a binary a user runs carries nothing of it. `tools/bootstrap/`
installs four of them (Bazelisk, clang-format, gcc-12, the CUDA toolkit), and
their facts are `toolchain.toml`'s: a version, a digest, and the gate that needs
each one. This section records the fifth, because it is the one a person may
ask about.

### Record 3: a container runtime (Docker or Podman)

| Fact | Value |
|---|---|
| Owner | Architect |
| Counted cost to a shipped binary | zero; no target links it and no header reaches the tree |
| Boundary rule | none. It runs one command for `tools/nanochat image`, and the tree reads nothing from it |
| Gate | `//python:image_test`: the image must state the userspace and must restate no pin, and the command line must mount the caller's paths, run as the caller, and carry a profile's limits |
| Rollback | delete `tools/image/`, `python/nanochat_cpp/image.py`, one row of `python/nanochat_cpp/_entry.py`, one handler and its table row in `cli.py`, and `//python:image_test` |

The dependency is optional and dev-only. It exists for one reason: the device
compile needs `nvcc`, the CUDA headers, and the C library headers to be one
build, and a host whose userspace is newer than the pinned toolkit cannot
produce it ([sandbox.md](sandbox.md#the-one-image-is-a-toolchain-not-a-boundary)).
A host whose userspace matches the pin installs the same toolchain with
`tools/bootstrap/bootstrap.py install` and needs no runtime at all, and the
loop, the queue, the session, and the fixtures never use one. The image is
built by that installer, so the runtime adds no second statement of a version.

## Reopening a record

A record closes when its row in [the admitted set](#the-admitted-set) lands.
It reopens for one of three reasons alone.

- A measurement in [baselines.json](baselines.json) shows the cost is wrong.
- A security notice names the pinned version.
- An upstream release makes a gate fail.

A new reason adds a new record. An old record keeps its text.
