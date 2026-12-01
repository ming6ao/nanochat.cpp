# The H100 run book: a depth-24 pretraining run on eight H100s

This document is the run book for one depth-24 pretraining run on eight
H100 GPUs: the memory plan, the batch plan, the data plan, the launch, the
acceptance criteria, and the record to keep. The toolchain and the resources
of the node are [hosts.md](hosts.md)'s subject, and the designs it depends on
are [precision.md](precision.md), [attention.md](attention.md),
[roofline.md](roofline.md), and [emulation-engine.md](emulation-engine.md).

## Goal

Train one depth-24 model on eight H100 GPUs, and compare the result and the
step time against the reference.

The reference is the nanochat leaderboard entry for commit `a825e63`: a
depth-24 model with fp8 training, a token-to-parameter ratio of 8, and an
average of 1.65 hours over five runs.

## The node

| Item | Value |
|---|---|
| Accelerator | 8 H100 SXM GPUs, 80 GiB each |
| Interconnect | NVLink 4.0 with NVSwitch, one node |
| Host toolkit | CUDA 12.0 or newer; record the exact version |
| Collective | The native ring with the NVLink transport |
| Node count | One |
| Second transport | An RDMA adapter with GPUDirect RDMA, if the native ring is used |

Prerequisites:

1. The native ring selects a transport per peer, and this node's ring has its
   NVLink transport.
2. The bf16 compute path from `docs/precision.md` Stage 2a.
3. The fp8 path from precision.md, if fp8 is used.
4. The acceptance criteria in [the acceptance run](#the-acceptance-run). Agree them before the run starts.

Record the `nvlink` view of the node with `nvidia-smi topo -m`. The
`docs/mesh.md` [The single-client multi-device
runtime](mesh.md#the-single-client-multi-device-runtime) discovery step
owns the probe list.

## The memory plan

Every number below is for depth 24, sequence 2048, batch 16 per GPU, and the
value embeddings on. The source is the model-fit engine, which mirrors
`BuildTrainWorkspace` in `src/graph/model.cc` and `NanochatOptimizer::Build` in
`src/optim/optim.cc`.

| Group | bf16 activations | fp8 activations |
|---|---:|---:|
| Parameters, gradients, and the fp32 master | 12.9 GiB | 11.6 GiB |
| The optimizer state | 7.8 GiB | 7.8 GiB |
| The training arena | 52.2 GiB | 26.1 GiB |
| The dense attention scratch | 4.5 GiB | 2.2 GiB |
| **Total** | **77.4 GiB** | **47.8 GiB** |

Two points are load bearing:

1. **The dense attention scratch is not in the arena.** The cuBLAS attention
   forward allocates a cached `[batch, heads, seq, kv_len]` buffer through
   `Alloc`. At this shape the request is three matrices, which is 4.5 GiB in
   bf16. The arena model does not count it. Size the GPU from the total row.
2. **The bf16 total leaves about 1 GiB of margin.** The GPU budget is 80 GiB
   minus a reserve of about 1.5 GiB for the CUDA context and the library
   workspaces. A bf16 run at batch 16 fits, and only just. Measure the free
   memory after the first step, before a long run.

The fp8 activation path removes the tight margin. It also allows batch 32, at
a total of 76.1 GiB. Prefer batch 32 with fp8 activations over batch 16 with
bf16 activations, if the step time allows it.

The Track 3 preset turns the value embeddings off. That drops the parameter
and optimizer rows to 7.3 GiB and 3.3 GiB. The arena is unchanged. Use the
preset only if the model change is acceptable, because the value embeddings
help the reference result.

## The batch and step plan

| Quantity | Value |
|---|---|
| Sequence length | 2048 |
| Device batch per GPU | 16 |
| GPUs | 8 |
| Tokens per forward | 262,144 |
| Total batch | 1,048,576 |
| Gradient accumulation | 4 |

The total batch follows the reference formula in
`python/nanochat_cpp/plan.py`: `B_REF * (D / D_REF) ** 0.383`, rounded to a
power of two. At depth 24 the result is 1,048,576 for both horizons below.

| Token-to-parameter ratio | Tokens | Optimizer steps | Total arithmetic |
|---|---:|---:|---:|
| 8:1 | 5.84 billion | 5,570 | 2.79 times 10^19 FLOPs |
| 12:1 | 8.76 billion | 8,356 | 4.18 times 10^19 FLOPs |

The arithmetic count comes from `EstimateFlopsPerToken` in
`src/harness/performance_model.cc`, which returns 4.775 billion FLOPs per token for
this configuration.

Use the 8:1 ratio for the GPT-2 comparison. The reference uses ratio 8 for the
same target, and a 12:1 run needs about 50 percent more time.

## The data plan

The run needs 5.84 billion tokens at ratio 8. The reference uses NVIDIA
ClimbMix shards, and it downloads about 150 shards for a GPT-2 capability run.

1. Download the shards with the dataset helper.
2. Train the tokenizer on about 2 billion characters, and write one `NCTOKEN1`
   artifact. The vocabulary size is 32768.
3. Hold one validation shard for the bits-per-byte loop.
4. Measure the token count per shard, and record it. Do not assume the reference
   count.
5. Confirm the sustained input rate.

The input rate is the hard requirement. The reference trains at about 983
thousand tokens per second on the same node. The loader and the tokenizer must
sustain at least that rate across eight reading ranks, or the GPUs idle.

The native parquet reader matches `pyarrow` on real ClimbMix shards. See
[data.md](data.md). Measure the rate before the long run.

## The launch

One process per rank, one queue job for the group:

```bash
tools/nanochat dist --nproc-per-node 8 --profile train \
    --device 0,1,2,3,4,5,6,7 -- <nanochat_cli> train \
    --layers 24 --heads 12 --kv-heads 12 --hidden 1536 --seq 2048 \
    --vocab 32768 --window-pattern SSSL \
    --batch 16 --grad-accum 4 --num-iterations 5570 \
    --train-parquet 'data/*.parquet' --val-parquet 'data/val/*.parquet' \
    --tokenizer tokenizer.nctoken \
    --device 'NVIDIA H100 80GB HBM3' \
    --save-every 1000 --eval-every 500 --log-every 10
```

`tools/nanochat dist` starts one process per rank. It submits one queue job
for the group, applies the `train` sandbox profile, and sets the five rank
variables that `nanochat_cli train` reads. Their names, their flags, and the
order the two resolve in are
[distributed.md](distributed.md#the-environment-contract)'s subject.

Run one step first, then check the free memory, then start the full run.

## The broker and the sandbox on a native host

The sandbox profiles in `tools/sandbox/profiles.json` are host-local. They
were written for a 12 vCPU and 7.8 GiB WSL2 host, and
[sandbox.md](sandbox.md#profiles) carries the profile table and the budget of
each one. The H100 node has a different CPU and memory budget, and its own
numbers are not in that table.

Before the run:

1. Re-derive the `train` profile for the node. The profile bounds the CPU, the
   host memory, the process count, and the wall clock. It does not bound the
   device memory.
2. Confirm the aggregate ceiling in `tools/sandbox/nanochat.slice`.
3. Treat the eight GPUs as one resource. Submit one queue job for the whole
   group, as `tools/nanochat dist` does.
4. Confirm that `tools/nanochat doctor` reports the device, the sandbox, and the
   lock state.

Do not run the training outside the entry point. Every executable calls
`nanochat::RequireSandboxOrDie` at startup, and it exits with a corrective
command.

## The acceptance run

The acceptance run has four criteria. Agree them before the run.

| # | Criterion | Measure |
|---|---|---|
| 1 | The loss curve matches the reference shape | The bits-per-byte curve against the reference curve |
| 2 | The step time reaches the bound | The measured step against the bound in roofline.md |
| 3 | The capability reaches the target | The CORE score against the GPT-2 threshold of 0.256525 |
| 4 | The run is reproducible | Two short runs at the same seed give the same loss |

Criteria 1 and 2 need no capability evaluation, so check them early. Stop the
run if criterion 2 is far above the bound, because a long run at the wrong
rate wastes the node.

Run the pipeline in this order:

1. One step, to check the memory and the launch.
2. Fifty steps, to check the loss trajectory and the step time.
3. The full run.
4. The evaluation.

## The evaluation

| Metric | Tool | Side |
|---|---|---|
| Bits per byte | The validation loop, on the validation shard | The C++ harness |
| CORE | `nanochat_cli score` plus the Python reduction | Split |
| Samples | The generate path | The C++ harness |

The C++ side computes the logits. The Python side owns the task data and the
reduction. See [eval.md](eval.md).

Compare against the reference:

| Metric | Reference value |
|---|---|
| CORE, GPT-2 threshold | 0.256525 |
| CORE, nanochat commit `a825e63` | 0.2626 |
| Validation bits per byte, commit `a825e63` | 0.71800 |

The bits-per-byte value is comparable only on the same dataset and the same
tokenizer. Record both.

## The run record

Record one row per run. The broker log and the sandbox log hold the rest.

| Field | Value |
|---|---|
| Date and revision | |
| Node and driver | |
| Toolkit version | |
| Build configuration | |
| Precision | |
| Token-to-parameter ratio | |
| Tokens and steps | |
| Wall-clock time and step time | |
| Peak device memory | |
| Validation bits per byte | |
| CORE score | |
| Prediction against measurement | |
| Deviations from this book | |

Store the record beside the checkpoint, or in this document. The record is the
only durable evidence of the run.
