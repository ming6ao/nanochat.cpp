# Documentation

Reference and design material for `nanochat.cpp`. Each document states what a
subject is, how it works, and how to use it. A measured claim cites
[baselines.json](baselines.json), not prose.

New here? Start with [../README.md](../README.md) for the quickstart, then
[architecture.md](architecture.md) for the map of the tree, then
[build.md](build.md#dependency-invariants) for the build edges.

## Seams, build, and models

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | The map of the whole system: the product shape, the level stack, the components, the source package layout, the three seams, the data flow, the control flow, and what the shape forbids |
| [command-line.md](command-line.md) | How the tree is invoked: the stage binary's flag grammar, the ten model flags, the sandbox guard, the old program names, the exit codes, and the generated subcommand table, then the entry point's job and the generated table of the commands it takes |
| [build.md](build.md) | What the build produces, the layers and the dependency invariants, the build configurations, the resource bounds, the third-party code, the backends and their precision, the Python distribution, the parity seam, and the log of measured runs |
| [kernels.md](kernels.md) | The backend seam: the kernel inventory, the tier column and the bring-up cost, the fusion boundary rule, the API, `ScalarArg`, and the two kernel designs the tree does not implement. The GEMM section holds the warpgroup body and the record of the vendor mainloop that left the tree |
| [model.md](model.md) | The five graphs, the no-autograd policy, the model description and its block kinds, the device-and-graph plan with its ten compositions, the workspace and recompute, the public API, and the Muon step with its cuBLAS seam |
| [model-bringup.md](model-bringup.md) | The model slot: its directory, its description format, isolation, the checklist, the evolution rules, and the model/device/tier/graph matrix that `tools/gen_matrix.py` generates in place. The device axis is closed |
| [checkpoint-format.md](checkpoint-format.md) | The checkpoint container: the version 1 and version 0 layouts, the run-metadata decisions, the compatibility rules, and the schema in machine-readable form |

## Precision and numerics

| Document | Contents |
|---|---|
| [precision.md](precision.md) | The precision policy: fp32, bf16, and the fp8 tier, with the storage tags, the scale rule, the scaled GEMM, the layer set, and the fp8 backward pass |
| [testing.md](testing.md) | The test tiers, the oracle harness, the finite-difference checks, the parity gates, the correctness gates, and the numerics integration test |
| [emulation-engine.md](emulation-engine.md) | The four device failures a host must answer, the design that answers them, and how to verify it. The four layers of a device answer, the three backends, the engine's vocabulary and its one rule, the coverage ledger, and the limits of what a host can prove. The bf16 and fp8 numerics rest on one shared rounding header |
| [parity.md](parity.md) | Known differences from the PyTorch reference, with status, including supervised fine-tuning reference parity |

## Data, training, and the pipeline

| Document | Contents |
|---|---|
| [data.md](data.md) | The data path: the native parquet reader, the tokenizer, the artifact format, row packing, and the command-line flags, including the parquet reader design |
| [post-training.md](post-training.md) | Supervised fine-tuning and reinforcement learning, RL in a notebook, one chain on three hosts, and the scale-up of that chain. This document owns the chain |
| [distributed.md](distributed.md) | Data-parallel training: the gradient seam, both implementations, sharding, resume, launch, and the Python/C++ seam. The transport is [mesh.md](mesh.md), and the chain itself is [post-training.md](post-training.md#one-chain-on-three-hosts) |
| [mesh.md](mesh.md) | The mesh: the native collectives over NVLink and RDMA, the transport selection, the ring schedule and the watchdog, the peer discovery, and the single-client multi-device runtime that drives one program across every local device |
| [eval.md](eval.md) | Base and chat evaluation, and the forward-only workspace |
| [python.md](python.md) | The single Python surface: the in-process compute API, planning, chat evaluation, checkpoints, and the orchestration layer |

## Performance

| Document | Contents |
|---|---|
| [profiling.md](profiling.md) | The measurement protocol, the benchmark registry and the report schema, the step record and the run record it writes, the profile-guided optimization loop, and the CPU backend procedure |
| [roofline.md](roofline.md) | The analytic bound: the operation counters, the device rates, the roofline report, and the attainment record |
| [attention.md](attention.md) | The attention paths: the forward and the backward, the window saving, the tensor-core decision, the retired bf16 tile and flash kernel, and the Hopper path with its measured reason, decisions, geometry, seam change, forward tile, dispatch, and risks |

`profiling.md` answers what a run measured and how to measure it again.
`roofline.md` answers what the step could reach without a device, and how far a
measured step is from that bound. A row of a benchmark and a row of the bound
meet in the attainment record, which `roofline.md` owns.

## Hosts and tools

| Document | Contents |
|---|---|
| [hosts.md](hosts.md) | The toolchain and the resources of each host, the run book for a Kaggle session, and the procedure the notebooks run |
| [prerequisites.md](prerequisites.md) | What a host installs before it builds: the four host pins, the one command that installs them without root, the device-build image a host whose userspace cannot compile device code uses instead, and the two that need root |
| [h100-run-book.md](h100-run-book.md) | The run book for one depth-24 pretraining run on eight H100 GPUs: the memory plan, the batch plan, the data plan, the launch, the acceptance criteria, and the record to keep |
| [dependency-admission.md](dependency-admission.md) | How the tree admits a third-party dependency: the five facts a proposal needs, the admitted set, and the first record, the Abseil 20260817.0 pin with its graph cost, its boundary rule, its gates, and its rollback |
| [sandbox.md](sandbox.md) | Execution sandbox and host resource governance: the profiles, the entry point, the runtime guard, the Bazel routing, and the one image the tree builds for the device compile |
| [session-isolation.md](session-isolation.md) | The session boundary: the session scope, the supervisor's namespace, the writable set, and the incidents it prevents |
| [environment.md](environment.md) | The environment surface: the three kinds of `NANOCHAT_*` variable, what an axis is, and the generated table of every one, with its default and its rule |
| [gpu-scheduling.md](gpu-scheduling.md) | Which device runs a job: the local queue, the three remote paths, and the capability matrix of each |

## The records

The measured history has two homes. A run that a command and a revision can
reproduce is an entry of [baselines.json](baselines.json). A run that no such
entry holds is an entry of the `Logs` section of the document that owns the
subject, and that section is a record and not a reference for how the tree
behaves today.

| File | Contents |
|---|---|
| [baselines.json](baselines.json) | The measured baselines, and the record names its own entries. Each entry names the command that produced it and the revision. Update an entry only with a real run, and keep `validated_on` naming the device that measured it. A GPU the tree no longer supports contributes no entry |

## The contract vocabulary

One document holds the *vocabulary*: the names the two axes declare against,
and the authority a declaration is reviewed by. It sits here with the rest,
because a reader needs one directory and a generator needs one label. Where a
name matters, another document links to the table instead of copying it, and a
second copy of a closed list is the drift that
[model-bringup.md](model-bringup.md) warns about.

| File | Contents |
|---|---|
| [contract.md](contract.md) | The four closed vocabularies: the capability bits with their meanings, obligations, and one spelling rule; the block kinds with what each computes, the saved slots its backward reads, and the workspace-sharing rule; the pointwise op codes with the declared accuracy bound of each; and the four contract versions with the rules that move them |

Where each is read from: the tier table is [kernels.md](kernels.md), not here;
the block kinds and their slots are
[model.md](model.md) § The model description and
[the kinds table](contract.md#the-kinds); the matrix is
[model-bringup.md](model-bringup.md#the-conformance-matrix).

## What a document states

A document states what a subject is, how it works, and how to use it. It holds
design and contracts. Three things stay out of it.

- **No inventory.** A list of files, a line number, and a count go stale. Name
the authority instead, or generate the list between markers.
- **No history.** A fixed defect and a past decision are not reference
material.
- **No bare label.** A short form that a reader must resolve in another
document is not a reference. Name the subject, and link for depth only.

A dated record of a real run is the exception, and it has two record homes: a
`Logs` entry at the end of the document that owns the subject, or
[baselines.json](baselines.json) when a command and a revision can reproduce it.
A phase table, an ordered backlog, and a migration history are not records, and
they stay out of the set. A `Logs` entry states the command and what happened,
and nothing else.

## How to add a document, and to retire one

Add a document only when a subject has no home. One document covers one
subject. An unimplemented design lives as a clearly marked section of the
document that owns its subject, not in a separate plan file.

Cite a document from another file by its name, or by the heading it names. A
section number breaks on every edit and no gate reads it. The numbers stay
inside the document that owns the subject.

Retire a document when its subject moves:

1. The durable sections move into the owning document under a named heading. A
   reference is a link with a fragment, so a restructure may renumber, and every
   reference is retargeted in the same change. The retired file is deleted.
2. A measurement that a decision rests on moves to the `Logs` section of the
   owning document, or to [baselines.json](baselines.json) when a command and a
   revision can reproduce it. A phase table, an owner list, and an
   open-question list do not move: they are not reference material.
