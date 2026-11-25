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
3. No example package includes its headers, because an example includes
   `include/nanochat/**` alone ([examples.md](examples.md)).

## The admitted set

| Dependency | Version | Form | Boundary |
|---|---|---|---|
| CUDA runtime and cuBLAS | CUDA 12.0 toolkit | linked library | `backends/cuda/` |
| ZSTD | 1.5.7 | linked library | `src/parquet/` alone |
| Abseil | 20260817.0 | header plus library | `src/` and `tests/` alone |

The CPU build links the math library and the host thread runtime, and nothing
else. The set above is the whole counted cost of the build.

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
value. The caller reads `ok()`. The three places that keep `bool` write the
two-line conversion once, where the boundary is. No helper hides it.

Four rules follow, and [the gates](#the-gates) gates all four.

1. No header under `include/nanochat/` includes an Abseil header. The public
   surface stays vendor-free, and so does every example.
2. No file under `backends/` includes one.
3. No `.cu` or `.cuh` file includes one, because the device pass parses no
   Abseil header.
4. A caller checks `ok()` first. With exceptions off, `value()` on a not-ok
   status stops the process.

### The migration

The tree held 140 functions that return `bool` and can fill a `std::string*`
`error`. Rule 1 keeps a vendor name out of a frozen header, so a frozen or
public header keeps the `bool` signature and the source converts at that
boundary. The migration set is therefore the sources under `src/`.

| Step | Package | Sites | State |
|---|---|---|---|
| 1 | `src/json.{h,cc}` | 6 | done |
| 2 | `src/record_file.{h,cc}` | 14 | done |
| 3 | `src/parquet/format.{h,cc}`, `src/parquet/levels.{h,cc}` | 6 | done |
| 4 | `src/model_spec.cc` internals | 26 | open |
| 5 | `src/data.cc` internals | 9 | open |
| 6 | `src/rl_fixture.h`, `src/rl_{worker,step}_command.cc` | 14 | done |
| 7 | the tail under `src/`, and the handlers of `src/command.h` | about 20 | open |

Three signatures keep the `bool` shape, and each one converts the status at
its own boundary.

- A frozen header, because rule 1 applies to it. `ParseModelSpec` is the
  example: it returns `false` and copies `status.message()` into `*error`.
- A command handler, because `int Run*(int, char**)` is the shape `main` fixes.
  A failure prints `status.message()` and returns the exit code.
- The `DocumentSource` factory shape of `include/nanochat/dataloader.h`, which
  `OpenParquetSource` implements.

Everything else under `src/` returns `Status`, or `StatusOr<T>` when it also
produces a value.

Every step keeps each message string unchanged, because a fixture and a log
pattern read those strings.

Step 6 removed the last `bool` factory in the RL path. `src/rl_fixture.h` and
the two RL commands held four factories that returned a value and filled
`error`, so a failure returned a partial configuration. Each one now returns
`StatusOr<T>`, and the callers read `status()` before they read the value.

Steps 4, 5, and 7 keep the boolean channel, for the reason that follows. There
the parameter is a chain of validators, as in
`WantString(value, where, &out, error)`. A status return there needs three
lines for each of some sixty call sites, and the public signature keeps the
`bool` shape in any case. The stages bridge at that boundary instead.

So the shape of the host layer is settled. A leaf returns `Status`. A factory
that can fail returns `StatusOr<T>`. A chain of validators stays on `bool`
plus the message.

A step lands as one commit that runs the gates of [the gates](#the-gates), and
it adds its files to the migrated list.

### The gates

Three checks join `python/nanochat_cpp/lint.py`, and one test joins the CPU
loop.

| Gate | Rule | Where |
|---|---|---|
| `absl` | an `#include "absl/..."` line outside `src/` and `tests/`, or in a `.cu` file | `lint.py` |
| `errorparam` | a `std::string* error` parameter in a file on the migrated list | `lint.py` |
| `gloop` | an include of `gloop/**`, whose header stops a build under gcc | `lint.py` |
| `//src:parquet:levels_test` | an ok status, a failure status, and the message a caller reads | already covered |

The migrated list starts with `src/json` and grows with each step of section
4.5. It is a list of files that may not go back, so it is a gate from the first
step instead of the last. `python/tests/lint_test.py` holds one case per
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
   `tcmalloc` and no `boringssl`. The two are module metadata alone, as section
   4.3 states.
4. No file under `absl/` in the fetched tree includes a `gloop/` header, so the
   Clang 21 diagnostic stays dormant.
5. `tools/nanochat check` builds the whole tree and passes 123 tests at this
   revision, with `rules_cc` at 0.2.22.
6. `tools/nanochat lint` passes over 329 sources, including the three checks of
   [the gates](#the-gates).
7. `tools/nanochat build` compiles all 329 targets. That includes the device
   targets of `rules_cuda` 0.3.0, so `rules_cc` 0.2.22 does not break the CUDA
   rule set.

The build is also the measurement. The operator records the size of the stage
binary and the time of the heaviest device object in
[baselines.json](baselines.json) when either value is a claim.

### Rollback

Three edits remove the dependency.

1. Delete the `bazel_dep` line, and put the `rules_cc` pin back to `0.2.17`.
2. Remove the `@abseil-cpp` deps from the host targets.
3. Regenerate `MODULE.bazel.lock`.

No file outside `src/` names an Abseil type, so the migration holds no trap.
When only `gloop` causes a problem, a `single_version_override` on
`abseil-cpp` down to `20260526.0` is the narrow move.

## Reopening a record

A record closes when its row in [the admitted set](#the-admitted-set) lands.
It reopens for one of three reasons alone.

- A measurement in [baselines.json](baselines.json) shows the cost is wrong.
- A security notice names the pinned version.
- An upstream release makes a gate fail.

A new reason adds a new record. An old record keeps its text.
