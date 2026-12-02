# Architecture

This page is the map of the tree: the product shape, the level stack, the
components, the three seams, the data flow, and the control flow.
[README.md](README.md) is the index of the subject each document owns.

## What the tree is

One command binary runs every stage. One model description drives five fixed
graphs. One kernel header is the only interchangeable seam, and a backend is a
build and link decision, so one binary runs one backend. One checkpoint
container holds the weights, the optimizer state, and the run metadata. One C
ABI is the door for Python.

Nothing else is interchangeable: no runtime kernel registry, no runtime
precision switch, and no graph compiler. The graphs are code, so a backward
pass is a written program.

## The level stack

Dependencies point downward, and the one interchangeable seam is the kernel API
at level 1.

```text
L6  App / CLI        the one binary and its subcommand table
L5  Train driver     the training loop, the checkpointer, the logger, the MFU counter
L4  Optim            AdamW, Muon, the scheduler, the parameter groups
L3  Model / graphs   the model, prefill, decode, and the KV cache
L2  Ops (internal)   the composite operations the graphs call
L1  KERNEL API       <-- THE BACKEND SEAM
L0  Backend          allocation, streams, launch, and the vendor runtime
```

Host utilities sit beside levels 2 to 5 and never above the kernel API. A host
utility needs no device.

Level 1 declares functions. Every name in it takes a pointer to `ComputeType`,
an opaque stream, or a plain scalar. The seam names no vendor type and no
model, so the workflow above it compiles once and links either backend.

The build edges that hold this shape are
[Dependency invariants](build.md#dependency-invariants).

## The components

| Component | Responsibility | Authority |
|---|---|---|
| Contract headers | The names both axes declare against: dtypes, precision tags, capability bits, the seam, the graphs | [The contract versions](contract.md#the-four-contracts) |
| Backend seam | One declaration per kernel entry, with no vendor type | [kernels.md](kernels.md#the-seam-and-its-four-tiers) |
| CPU backend | The reference loops that compute every value | [emulation-engine.md](emulation-engine.md#the-three-backends) |
| CUDA backend | The device bodies, the hand GEMM, cuBLAS, the collectives | [kernels.md](kernels.md#the-gemm-the-warpgroup-body-and-cublas) |
| Capability data | One declaration per device, and the bits a model requires | [The capability bits](contract.md#the-four-places-a-bit-name-appears) |
| Planner | A pure answer: which implementation runs each composition, on this device | [model.md](model.md#the-device-and-graph-plan) |
| Engine | The five graphs, the workspace, and the batched sampler | [model.md](model.md#fixed-graphs) |
| Optimizer | AdamW, Muon, the parameter groups, and the schedule | [model.md](model.md#optimizer) |
| Harness | The one binary, the loop, the checkpointer, the logger, the meter | [command-line.md](command-line.md#the-subcommands) |
| Data path | The parquet reader, the tokenizer, and row packing | [data.md](data.md#architecture-and-file-layout) |
| C ABI | A flat mirror of the engine for another language | [python.md](python.md#the-c-surface) |
| Python surface | Compute, planning, chat evaluation, and orchestration | [python.md](python.md#package-layout) |
| Process boundary | The entry point, the resource budget, and the device queue | [sandbox.md](sandbox.md#entry-point) |
| Simulator | A device answer and a vendor runtime on one CPU | [emulation-engine.md](emulation-engine.md#the-api-interposer) |

`AGENTS.md` names the owner of each component, and this table does not repeat
it.

## The source packages

`src/` is one package per workstream. The two entry binaries stay in `//src`,
because `bazel-bin/src/nanochat_cli` and `bazel-bin/src/plan_main` are command
surfaces a document names, not implementation. Every other file lives in the
package that owns it, so the ownership table in `AGENTS.md` names directories.

```text
//src              the two entry binaries, the test/ABI bundle, and the
                   aggregating test suite
  runtime/         tensor, workspace, the gradient-sync seam and its host
                   implementation, the rendezvous, the device gate, the logger
  spec/            json, capability names, the model spec, the plan, fields,
                   the run metadata, the device table
  data/            the loader, the cursor, the record file, the SFT shard;
                   tokenizer/ and parquet/ sit beside it and keep their own
                   packages
  graph/           ops, the model, the factory, the inference view, generate
  optim/           AdamW and Muon
  dist/            the mesh, the mesh collective, the mesh runtime, the mesh
                   train driver
  harness/         the flag parser, the command table, the loop, eval, the
                   meter, the RL worker
```

The order is forced by three include edges, not chosen for symmetry.

| Edge | Placement |
|---|---|
| The train header includes the gradient-sync seam, and the mesh runtime includes the train header | The seam and its host implementation sit in `runtime`; `dist` sits above `harness`, and `harness` never reaches `dist`. |
| The eval header and the mesh train header include the SFT shard | The shard, the cursor, and the record file sit in `data`, below both. |
| The tokenizer trainer includes the flag parser | The parser sits in `harness`; the trainer is a leaf binary, so the two packages share no target cycle. |

The optimizer includes the graph's ops header, so `optim` sits above `graph`,
and the loop includes the optimizer state, so `harness` sits above `optim`. The
file include graph inside `src/` has no cycle: every strongly connected
component is a single file.

`//src:model` is a bundle with no sources. It names every library above, and
only the tests and the C ABI link it, so it adds no edge between the packages.
A production target names the narrow library it needs.

## The three seams

### The kernel seam

A call passes a pointer to `ComputeType`, an opaque stream, a plain scalar, and
a small parameter struct. Nothing else may cross: no vendor type, no model type,
no graph kind, and no block kind.

The seam holds no error channel. A bad parameter produces a wrong number rather
than a status, so the oracle fixtures and the finite-difference check are the
gate ([testing.md](testing.md#oracle-fixtures)). The choice of backend crosses
no seam, because it is a link decision.

### The C ABI seam

An opaque handle, a plain struct, an element count, and a status code cross. No
C++ type crosses. The name is `nanochat_` plus snake case, so a reader finds the
C++ body from the C name. Three conventions report an error: the status, a
thread-local message, and a negative count.

The header is the authority for the three mirrors that describe it
([python.md](python.md#the-c-surface)).

### The process seam

A command name, a flag list, and a file path cross. The entry point sets a
profile and applies a budget, and the handler sees only its arguments.

Every handler calls the resource guard first, so a binary that starts outside
the entry point exits with the corrective command
([command-line.md](command-line.md#the-sandbox)). A run that needs the device joins the queue, and
one worker owns the device
([gpu-scheduling.md](gpu-scheduling.md#the-local-queue)).

## Data flow

```text
models/<name>/spec.json --> ModelSpec --> Config --> BuildPlan --> Model
                                                       ^            |
                                    backends/*/caps.json           v
                                    (device facts, data)      workspace arena
                                                                   |
   rows --> parquet --> tokenizer --> packed rows --> loader --> graph
                                                                   |
                                                        ops --> kernels.h
                                                                   |
                                                     backend: cpu | cuda | sim
```

The description is data: `spec.json` becomes `ModelSpec`, and
`ModelSpecToConfig` derives the runtime `Config`. The plan then reads the
description, the graph kind, the device index, and the device capabilities. It
allocates nothing and launches nothing, so a caller can print or refuse it
([model.md](model.md#the-device-and-graph-plan)).

A run writes three things. The checkpoint is one versioned container
([checkpoint-format.md](checkpoint-format.md#byte-layout)). The log holds the
step line and the meter. The plan is printed before the model allocates.

## Control flow

### A stage run

```text
tools/nanochat <command> -- <flags>
  -> profile            pick the CPU, memory, and device budget
  -> sandbox            apply the budget, verify it
  -> queue              only when the run needs the device
  -> the binary         one handler per subcommand
  -> the guard          refuse to start outside the entry point
  -> the model          description, plan, allocation
  -> the loop           data, forward, backward, optimizer, log, checkpoint
```

A command lives in one handler with the shape of a `main`, and an old program
name calls the same handler. The grammar and the exit codes are in
[command-line.md](command-line.md#the-grammar).

### A training step

```text
loader        pack rows into tokens, targets, and a mask
forward       embed, then per block: norm, qk prep, attention, mlp, gate
              then final norm, lm head, softcap, cross-entropy
backward      the reverse kernel sequence, reading the saved slots
sync          one gradient reduction, when data parallel
optimizer     AdamW and Muon, then the schedule
bookkeeping   loss, bits per byte, the meter, the checkpoint cadence
```

The forward pass writes each tensor that its backward reads into a named slot,
and the slot set is static ([model.md](model.md#no-autograd-engine)).
Accumulation, evaluation cadence, and save cadence belong to the loop
([post-training.md](post-training.md#the-shared-training-step)).

### A decode loop

```text
prefill       one pass over the prompt, at batch one, fills the cache
clone         the cache becomes one row per sample
decode        one token per row, all rows in lockstep
sample        temperature and top-k, on the device
stop          per row: the stop token, the begin token, or the limit
return        tokens and a provenance mask, with no terminal token
```

The engine never decodes text, so a caller passes the terminal token ids and
decodes the result. The same sampler serves evaluation samples, chat
evaluation, and reinforcement-learning rollouts
([model.md](model.md#batched-generation)).

## What the shape forbids

- **No autograd engine and no graph description.** The graphs are code
  ([model.md](model.md#no-autograd-engine)).
- **No runtime kernel registry.** The backend is a link decision, and one binary
  holds one backend.
- **No run-time precision switch.** Precision is a build and link decision
  ([precision.md](precision.md#the-rule)).
- **No impure plan.** The planner allocates nothing and changes no state
  ([model.md](model.md#purity)).
- **No entry without the guard.** Every handler calls it first
  ([command-line.md](command-line.md#the-sandbox)).
- **No detected fact overridden by a declaration**
  ([the capability bits](contract.md#the-four-places-a-bit-name-appears)).
