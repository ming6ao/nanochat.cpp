# Model bring-up: the slot, the description, and the checklist

The tree holds one model, and it holds the slot for a second one. This
document states the slot: what a model package contains, what a new model may
edit, and what proves that adding one leaves the first model unchanged.

The device axis is closed. A new backend is not planned, so the one GPU the
tree runs on is the one it will run on. Its declaration is
`backends/*/caps.json`, and the four layers behind it are in
[emulation-engine.md](emulation-engine.md). The tiers of the kernel seam are
in [kernels.md](kernels.md#the-seam-and-its-four-tiers).

## Purpose and scope

A second model must cost one directory and no shared edit. A change for one
model must not affect the other, in source, in build, in test, or at run time.

In scope: the directory contract, the model description format and its
migration from `Config`, the factory selector, the isolation gates, the
conformance matrix row a model owns, and the checklist.

Out of scope: a second model implementation, which this document does not
write; dynamic shapes, because the plan is resolved once when it is built; and
the executable container, the driver interface, and the compiler contract,
which stay below this document.

## The slot and the contract party

| Party | Owns | Varies by |
|---|---|---|
| Model | `models/<name>/**` | architecture, block kinds, dtype policy |
| Contract | `include/nanochat/*.h`, `docs/**`, this document | version numbers and capability bits |

The contract party exists so the model never negotiates with a backend. A
model declares requirements as capability bits. A backend declares support in
its `caps.json`. The contract defines both vocabularies, and the rules of the
resolution are in emulation-engine.md. Neither side names the other.

## The two rules

**Rule 1: no cross naming.** Nothing above the kernel seam may name a specific
model. Nothing below the seam may name a graph. The seam names neither.

**Rule 2: a bring-up adds a directory.** A model bring-up edits only
`models/<name>/**`. It edits no frozen header, no shared build file, no shared
test file, and no other directory.

Rule 2 is the isolation promise in operational form. If a model needs an edit
outside its directory, the contract is incomplete, and the contract owner
extends it once. That extension is additive, under the version rules of
[Contract versioning](#contract-versioning).

One exception is recorded. A bring-up also causes
`tests/data/models/<name>/` to be written, because the Oracle owns the fixture
generator and the payload. The model owner does not edit that directory by
hand: the generator writes it and `tools/isolation_gate.py` diffs it within the
model's `tolerances.json`. The review boundary is unchanged, because the numeric
contract still belongs to the model.

## Why a second model touches the first

| Coupling point | Evidence | Effect on the second model |
|---|---|---|
| `include/nanochat/config.h` | one struct holds the flagship's flags: `window_pattern = "SSSL"`, `value_embedding`, `has_value_embedding()` | the struct becomes the union of every model's quirks, and every model carries every other model's fields |
| `src/graph/model.cc`, `src/graph/model_impl.h` | one class owns the topology, and `TrainModel` builds the graph as a plain sequence of `ops` calls | a second model edits shared graph code, so every user of the first model rebuilds and reruns every gate |

The kernel seam is a third coupling point, and the tier structure of
[kernels.md](kernels.md#the-seam-and-its-four-tiers) is what reduced it: a
backend supplies primitives, and the compositions above the seam serve every
model.

## The model directory contract

```text
models/<name>/
  spec.json                       the architecture description (see [the model description](#the-model-description))
  tolerances.json                 per-fixture tolerances (see [the conformance matrix](#the-conformance-matrix))
  block_kinds/                    optional; a block kind only this model needs
  BUILD.bazel                     exports the package label
```

The fixture payload does not live in this directory. It lives in
`tests/data/models/<name>/`, beside the harness data, with the model name as
the directory name:

```text
tests/data/models/<name>/
  manifest.json                   the derivation record: size, sha256, fnv1a64,
                                  record names, producer, generated_by
  <fixture>.bin                   the committed golden-trace bytes
```

Two reasons fix that home. The Oracle owns the fixture generator and
`tests/data/**`, so the bytes sit with the program that writes them. And the
model owner keeps `tolerances.json`, which is the numeric contract, so the
review that matters, a loosened bound, stays with the model. The directory name
keeps the `(model, file, record)` key, so two models may share every shape and
still mean different arithmetic (`tests/oracle_fixture.h`).

`block_kinds/` is per model by default. A kind shared by two models moves to a
shared package only as a contract change, because
[../AGENTS.md](../AGENTS.md) gives one owner to one file and forbids two model
owners editing one of them.

## The model description

`Config` is the wrong place for model identity, because it is one struct. It
stays the right place for derived dimensions, because `head_dim()`,
`mlp_dim()` and `window_left()` are used everywhere, and `ValidateConfig` in
`nanochat/config_validate.h` is the one check of a `Config`.

The split:

- `ModelSpec` is the description. It is data. A model package ships one.
- `Config` becomes the derived runtime struct. The runtime computes it from a
  `ModelSpec` at load.

`ModelSpec` fields:

| Group | Fields |
|---|---|
| Identity | `spec_version`, `name`, `requires` (capability bits) |
| Dimensions | layers, hidden, heads, kv heads, vocabulary, padded vocabulary, sequence length |
| Blocks | An ordered list. Each entry names a norm kind, an attention kind, an attention variant (full or sliding), a position kind, an MLP kind, a residual kind, and an optional per-block dtype policy |
| Embeddings | Learned or tied. Value embeddings present or absent, and on which layers |
| Head | Softcap constant, weight tying, vocabulary padding rule |
| Loss | Cross-entropy, row weighting, masking rule |
| Policy | Default dtype per region, and the numeric contract version |

The field list is closed. It grows only by a version bump in
`docs/contract.md`, and a new field needs a stated meaning that the existing
blocks cannot express. This is the guard against drift toward the graph
Intermediate Representation that `README.md` What this is not rejects.

The block list is the topological part. A block kind is a named meaning, not a
code path: the kinds table of `docs/contract.md` defines what each kind
computes, and the model package that needs the kind holds the implementation.

### One definition of semantics

The flagship model may keep a hand-written fast path. It must match the
generic path's fixture. State this as a rule and gate it:

> One definition of semantics. N implementations. One golden trace.

Without this rule, model owners silently diverge, and a shared fixture becomes
ambiguous. With it, a fast path is always an optimization of a known
reference.

### The factory needs a selector

`Model::Create(const Config&)` in `include/nanochat/model.h` takes no selector,
so a registry needs one additive sibling overload:

```cpp
[[nodiscard]] static absl::StatusOr<std::unique_ptr<Model>> Create(
    const Config& config, const char* spec_name);
```

A null name selects the built-in default. The two overloads stay apart, because
`Create(config)` reads no spec and `Create(config, nullptr)` reads the default
one.

## Isolation

Isolation has four parts. Each needs a gate, because each is otherwise a
claim.

### Source isolation

A model package exports exactly one symbol: its factory. The runtime never
includes a model header, and a backend never includes one. The build graph
enforces both with visibility rules, the same mechanism that
[build.md](build.md#dependency-invariants) already uses.

### Build and test isolation

Each model package has its own target and its own tests. A diff inside one
package rebuilds and retests only that package's targets, plus its conformance
matrix row. Slow or flagship suites carry `manual`, as the GPU suites do
today.

### Contract versioning

Four independent version numbers, one per contract:

| Contract | Version lives in | Bumped when |
|---|---|---|
| Spec format | `docs/contract.md` and `spec.json` | A field appears or a meaning changes |
| Capability vocabulary | `docs/contract.md` | A bit appears or a bit is retired |
| Kernel seam | `include/nanochat/kernels.h` header comment | An entry point appears, changes, or retires |
| Fixture format | `tests/oracle_fixture.h` | The record layout changes |

Rules: additions are free, removals need one deprecation release, and a
meaning change needs a new name. A version number rises only with a change
that a reader can detect. The `NCHKPT01` policy in
[checkpoint-format.md](checkpoint-format.md) is the model to copy: writers
write the current version and readers accept the current and the previous one.

### Cross-package non-interference

The gate is a regenerate-and-diff check. For a diff that touches
`models/<name>/**` or `tests/data/models/<name>/**`:

1. Regenerate that model's fixtures.
2. Diff them against the committed fixtures within tolerance.
3. Confirm every other model's fixtures are unchanged.

Step 3 is the isolation proof. It costs nothing, because both the fixture
comparison and the reference trace run on the CPU.

A contract extension is the one legitimate exception. When a change moves
every model, the commit declares the affected rows in the matrix and states
the reason. The contract owner reviews it and records it in
`docs/contract.md`. Without the exception the gate either blocks every
contract change or gets ignored.

## The conformance matrix

The matrix is the one place where a model and a device meet. Its tier axis is
the four conformance tiers of
[testing.md](testing.md#the-four-conformance-tiers), and the rule that a tier
is chosen per device and not per model keeps it small.

Four things belong to a model rather than to this document:

- **Its rows.** The generator reads `models/*/spec.json`, so a model that is
  declared has a row.
- **Its graph coverage.** A complete row proves all five graphs of
  [model.md](model.md).
- **Its fixtures and tolerances.** The bytes live under
  `tests/data/models/<name>/` and the bounds live in `tolerances.json`, so the
  numeric contract is the model's and the payload is the Oracle's. A tolerance
  change is a contract-owner review, because a loosened tolerance turns the
  isolation gate into self-certification.
- **Its rendering.** The committed matrix is the generated region below,
  rendered by `python3 tools/gen_matrix.py` and validated by the same program
  with `--check`. `//tests:matrix_gate_test` runs the check in the T0 loop.

`tools/isolation_gate.py` is the companion gate of [cross-package
non-interference](#cross-package-non-interference).

<!-- BEGIN: conformance-matrix -->
Models: nanochat-default.  Flagship (T2): nanochat-default.

| Model | Tier | Device | Graphs | Status |
|---|---|---|---|---|
| nanochat-default | T0 CPU | cpu | train step, prefill, decode, eval, generate | pass |
| nanochat-default | Emulation | h100 | train step, prefill, decode, eval, generate | pass |
| nanochat-default | Emulation | h200 | train step, prefill, decode, eval, generate | pass |
| nanochat-default | T2 GPU parity | gpu | train step, prefill, decode, eval, generate | pending |

Tier rule: T0 CPU for every model; Emulation for a device with no physical sample; T1 GPU correctness on real silicon; T2 GPU parity only for the flagship, at a wave boundary.

A passing row covers at least `train step` and `decode`; a row that skips a graph must say so in the Graphs column.
<!-- END: conformance-matrix -->

## The model checklist

1. Write `models/<name>/spec.json`.
2. Confirm that the required block kinds exist in the kinds table of
   `docs/contract.md`. A missing kind is a contract addition, not a private
   implementation.
3. Generate fixtures through the fixture generator. The generator is
   Oracle-owned, and it writes `tests/data/models/<name>/`, so a model owner
   adds no code to it.
4. Record the bounds in `tolerances.json`.
5. Run the matrix rows for `T0 CPU` and one device tier.
6. Add a fast path only after the composition path agrees.

Definition of done: the new model passes its own matrix rows, and every other
model's fixtures are unchanged.

Step 3 writes outside `models/<name>/`, and that is the one stated exception to
Rule 2. The exception is narrow: the model owner never edits a byte by hand.
The Oracle-owned generator writes the payload and the manifest, and
`tools/isolation_gate.py` diffs the result within the model's own tolerance
contract.

## What a model bring-up may not change

Reject a change under review if it does any of these, without a contract
extension first:

- Edits `include/nanochat/config.h`, `kernels.h`, `tensor.h`, or
  `device_profile.h` for one model.
- Edits `src/graph/model.cc`, `src/graph/model_impl.h`, `src/graph/ops.cc`, `src/optim/optim.cc`, or
  `src/graph/generate.cc` to add a model-specific path.
- Edits another model's directory.
- Adds a field to `Config` that only one model reads.
- Adds a capability as a boolean instead of a named bit.
- Puts a model name in a preprocessor condition.

## Anti-patterns

- A preprocessor condition on a model name.
- One operation enumeration with one large switch in a shared file. Each new
  model edits it, so every user is affected.
- "Just add a field to `Config`."
- A model-specific tuning constant inside a backend.
- A fixture keyed only by shape, when two models share the shape.
- A matrix row added by hand.
- A model owner loosens a tolerance to pass a gate.

## Evolution rules

The public API (`model.h`, `config.h`, `tensor.h`, `kernels.h`) is stable by
default. Prefer an additive change. Keep an edit to a frozen header
architect-owned and local to the seam, as
[../AGENTS.md](../AGENTS.md) requires.

- **Add a model**: add `models/<name>/` that ships a `spec.json`. No layer above
  it changes.
- **Fuse more**: only when the fusion boundary rule of
  [kernels.md](kernels.md) holds and the fused backward is derivable. Develop in
  `dev/kernels/`, prove the change with a benchmark, then promote it.
- **Add a training stage**: reuse the fixed graph and the weighted classifier
  backward. Keep the stage logic in the harness and the Python bridge. No new
  graph topology is needed.
- **Optimize**: profile on native Linux, because CUPTI is unavailable under
  WSL2. Priority order: attention forward and backward, Muon, `QkPrep`, and the
  sparse embedding backward ([profiling.md](profiling.md)).
