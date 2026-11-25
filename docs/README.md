# Documentation

Reference and design material for `nanochat.cpp`. Each document states what a
subject is, how it works, and how to use it. A measured claim cites
[baselines.json](baselines.json), not prose.

New here? Start with [../README.md](../README.md) for the quickstart, then
[build.md](build.md#layers-and-the-one-seam) for the shape of the system.

## Seams, build, and models

| Document | Contents |
|---|---|
| [build.md](build.md) | What the build produces, the layers and the dependency invariants, the build configurations, the resource bounds, the third-party code, the backends and their precision, the Python distribution, the parity seam, what is not built yet, and the log of measured runs |
| [kernels.md](kernels.md) | The backend seam: the kernel inventory, the tier column and the bring-up cost, the fusion boundary rule, the compute strategy, the API, `ScalarArg`, and the two kernel designs the tree does not implement. Part 3 is the GEMM: the warpgroup body, the record of the vendor mainloop that left the tree, and the rate backlog |
| [model.md](model.md) | The five graphs, the no-autograd policy, the model description and its block kinds, the workspace and recompute, the public API, and the Muon step with its cuBLAS seam |
| [model-bringup.md](model-bringup.md) | The model slot: its directory, its description format, isolation, the conformance matrix row it owns, the checklist, and the evolution rules. The device axis is closed |
| [conformance-matrix.md](conformance-matrix.md) | The model/device/tier/graph matrix. **Generated** by `tools/gen_matrix.py`; do not edit a row |
| [examples.md](examples.md) | The two smallest examples of the public API: what each one shows, how to run it, the six design decisions, and its line budget |
| [checkpoint-format.md](checkpoint-format.md) | The checkpoint container: the version 1 and version 0 layouts, the run-metadata decisions, the compatibility rules, and the notebook lifecycle |

## Precision and numerics

| Document | Contents |
|---|---|
| [precision.md](precision.md) | The precision policy: fp32, bf16, and the fp8 tier. Part 1 is fp8: the storage tags, the scale rule, the scaled GEMM, the layer set, and the backward pass |
| [testing.md](testing.md) | The test tiers, the oracle harness, the finite-difference checks, and the parity gates. Part 1: the correctness gates. Part 2: the numerics integration test |
| [emulation-engine.md](emulation-engine.md) | The emulation tier, and the layers it rests on: one device declaration, one resolver, the seam, and the library policy. The three backends, the engine's vocabulary and one rule, the status of each part, and the limits. bf16 and fp8 |
| [parity.md](parity.md) | Known differences from the PyTorch reference, with status. Part 1: supervised fine-tuning reference parity |

## Data, training, and the pipeline

| Document | Contents |
|---|---|
| [data.md](data.md) | The data path: the native parquet reader, the tokenizer, the artifact format, row packing, and the command-line flags. Part 1: the reader design |
| [post-training.md](post-training.md) | Supervised fine-tuning and reinforcement learning. Part 1: RL in a notebook. Part 2: one chain on three hosts. Part 3: the scale-up of that chain |
| [distributed.md](distributed.md) | Data-parallel training and the device mesh: the gradient seam, both implementations, sharding, resume, and launch. Part 1: the Python/C++ seam. Part 2: native collectives. Part 3: the single-client runtime |
| [eval.md](eval.md) | Base and chat evaluation, and the forward-only workspace |
| [python.md](python.md) | The single Python surface: the in-process compute API, planning, chat evaluation, checkpoints, and the self-evolution loop |

## Performance

| Document | Contents |
|---|---|
| [performance.md](performance.md) | How to measure, and the debugging interface. Part 1: the profile-guided optimization loop. Part 2: the CPU backend record |
| [performance-model.md](performance-model.md) | The analytic throughput model: the operation counters, the device rates, the roofline, and the prediction record |
| [attention.md](attention.md) | The three attention paths, the window saving, the tensor-core decision, and the bf16 tile with its H100 measurement. Part 8 is the Hopper path, its section 6 holds the phases and gates, its section 9 is the rate backlog, the measured dead ends, and the floor of a block, and its section 10 is the plan of the backward tile |

## Hosts and tools

| Document | Contents |
|---|---|
| [hosts.md](hosts.md) | The toolchain and the resources of each host, with a run book for a Kaggle notebook and for an H100 node |
| [dependency-admission.md](dependency-admission.md) | How the tree admits a third-party dependency: the five facts a proposal needs, the admitted set, and the first record, the Abseil 20260817.0 pin with its graph cost, its boundary rule, its gates, and its rollback |
| [sandbox.md](sandbox.md) | Execution sandbox and host resource governance. The session enclave is its design record |
| [gpu-scheduling.md](gpu-scheduling.md) | Which device runs a job: the local queue, the three remote paths, and the capability matrix of each |

## The records

One file holds the measured history. It is not a reference for how the tree
behaves today.

| File | Contents |
|---|---|
| [baselines.json](baselines.json) | The measured baselines: the attention and GEMM families, `pointwise_bf16`, `cpu_train`, and `cpu_gemm`. Each entry names the command that produced it and the revision. Update an entry only with a real run, and keep `validated_on` naming the device that measured it. A card the tree no longer supports contributes no entry |

## The contract vocabulary, `spec/`

This directory is the architect-owned reference: it says what the tree does.
[`../spec/`](../spec/) beside it holds the *vocabulary* — the names the two axes
declare against, and the authority a declaration is reviewed by. Where a name
matters, the document here links into `spec/` instead of copying the table. A
second copy of a closed list is the drift that
[model-bringup.md](model-bringup.md) warns about.

| File | Contents |
|---|---|
| [../spec/versions.md](../spec/versions.md) | The four contract versions and the rules that move them: additions are free, a removal needs a deprecation release, a meaning change needs a new name |
| [../spec/capability_bits.md](../spec/capability_bits.md) | The fifteen capability bits, their meanings, their obligations, and the one spelling rule |
| [../spec/block_kinds.md](../spec/block_kinds.md) | The block kinds, what each computes, the saved slots its backward reads, and the workspace-sharing rule |
| [../spec/pointwise_ops.md](../spec/pointwise_ops.md) | The pointwise op codes and the declared accuracy bound of each |
| [../spec/decisions.md](../spec/decisions.md) | The nine decision records D-001 to D-009 that the bring-up document cites |
| [../spec/api-surface.md](../spec/api-surface.md) | The API of each component at HEAD, the smaller API proposed for each one, and the review rows `R1` to `R20` that the code and the generators cite |

Where each is read from: the tier table is [kernels.md](kernels.md), not here
and not in `spec/`; the block kinds and their slots are
[model.md](model.md) § The model description and
[../spec/block_kinds.md](../spec/block_kinds.md); the matrix is
[conformance-matrix.md](conformance-matrix.md).

## What a document states

A document states what a subject is, how it works, and how to use it. It holds
design and contracts. Three things stay out of it.

- **No inventory.** A list of files, a line number, and a count go stale. Name
the authority instead, or generate the list between markers.
- **No history.** A fixed defect and a past decision are not reference
material.
- **No bare label.** A short form that a reader must resolve in another
document is not a reference. Name the subject, and link for depth only.

A dated record of a real run is the exception, and it has one home: the `Logs`
section at the end of the document that owns the subject. An entry states the
command and what happened, and nothing else.

## How to add a document, and to retire one

Add a document only when a subject has no home. One document covers one subject.
An unimplemented design lives as a clearly marked section of the document that
owns its subject, not in a separate plan file.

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
