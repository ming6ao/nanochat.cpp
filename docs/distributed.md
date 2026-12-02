# Distributed and multi-device training

Two or more devices train one model with data parallelism. The model has one
seam for it, and the seam is small. Every gradient is reachable through
`ParamView`, so a collective needs the `grad` pointer and the `count` field
and no change to a frozen header.

This page states the seam, both implementations, the training-loop
integration, the data sharding, and the resume rule. It also states the two
ways to run a group: one process per rank, or one process with a device mesh.

```bash
# One process per rank.
tools/nanochat dist --nproc-per-node 2 -- nanochat_cli train --preset track3

# One process, two GPUs, one device thread per GPU.
tools/nanochat client --profile train --mesh 2 -- nanochat_cli train --layers 12
```

The first part covers the model, the loop, and the data. [The training seam
between Python and C++](#the-training-seam-between-python-and-c) is the seam
between Python and C++, [native collectives over NVLink and
RDMA](mesh.md#native-collectives-over-nvlink-and-rdma) is the native
collective, and [The single-client multi-device
runtime](mesh.md#the-single-client-multi-device-runtime) is the single-client
runtime.

## Goal

Run the modded-nanogpt Track 3 model on one device group, from two devices to
eight H100 GPUs. The GPUs train one model with data
parallel, in C++ with no Python framework.

This document covers the gradient synchronization seam and the launch. It does
not cover the FineWeb10B data stream.

## Scope

In scope:

- Data parallel training on two devices.
- Document sharding by rank.
- Gradient all-reduce, averaged across ranks.
- A two-process launch on one host.
- The Track 3 model configuration.

Out of scope:

- Exact reproduction of the published 3.28 loss. That work needs FineWeb10B and
  the GPT-2 tokenizer.
- FlashAttention-3.
- Distributed evaluation.
- Tensor parallel and pipeline parallel.
- More than one node.

## The reference and the mean

The PyTorch reference splits one global token batch into contiguous rank
slices. Each rank computes a loss sum over its slice. The ranks sum the
gradients with `all_reduce(SUM)`. Every rank then applies the same optimizer
step. The global batch stays constant, so the number of ranks changes only the
work per rank.

nanochat.cpp computes a mean loss, not a sum. So the equivalent operation is a
mean over the ranks. The harness scales each local backward pass by
`1 / world_size`, and the all-reduce sums the result. The global gradient is
then the mean over the global batch.

## The seam

The model exposes every gradient through `ParamView`. The `grad` pointer and
the `count` field are all the synchronization needs. So the seam is small and
it needs no change to a frozen header.

New header `src/runtime/distributed.h`:

```cpp
namespace nanochat {

struct DistributedConfig {
  int rank = 0;
  int world_size = 1;
  std::string master = "127.0.0.1";
  int port = 29500;
};

class GradientSync {
 public:
  virtual ~GradientSync() = default;
  virtual int rank() const = 0;
  virtual int world_size() const = 0;
  virtual void AllReduceSum(ComputeType* buffer, std::int64_t count) = 0;
};

std::unique_ptr<GradientSync> CreateGradientSync(const DistributedConfig& config);

}  // namespace nanochat
```

Rules:

- `src/runtime/distributed.h` includes only `nanochat/tensor.h` and the standard
  library.
- The host reference lives in `src/runtime/distributed.cc`. The device-specific
  factory lives in the backend, and the build selects it at link time in P3.
- The `src` layer never includes a vendor header.
- The seam method is `AllReduceSum`. The harness supplies the `1 / world_size`
  factor through the backward scale, so the seam stays a standard sum.
- A `world_size` of 1 returns a no-op object.

## Implementations

Two implementations ship. The build selects one, and the selection follows the
backend. There is no host-reference fallback on the CUDA path.

| Implementation | File | Use |
|---|---|---|
| Host reference | `src/runtime/distributed.cc` | The CPU backend and the CPU tests |
| Native ring | `backends/cuda/collective/native_sync.cu` | The CUDA backend, and the only collective |

The native ring runs a ring reduce-scatter + all-gather over
a completion-based `Transport`. The selection is per ring edge
([pairwise transports and the selection
rule](mesh.md#pairwise-transports-and-the-selection-rule) of the native plan):
NVLink when `cudaDeviceCanAccessPeer` passes, RDMA when an adapter reaches the
peer, and host staging otherwise. The 2x T4 pair has no peer access, so it
exercises the host-staged path; the fast path is the 8x H100 node.

The host reference uses a TCP exchange. Rank 0 receives each rank's buffer,
sums the buffers, and broadcasts the result. This parameter server is enough
for a small rank count. The code includes POSIX sockets and the standard
library only. The [dependency invariants](build.md#dependency-invariants)
permit host POSIX headers in `src`; the rule forbids vendor headers.

The seam also has an asynchronous form, `AllReduceSumAsync` and `Wait`. The
host reference treats it as synchronous, so the CPU behavior does not change.
The native ring runs the reduction on a side stream. It synchronizes at
`Wait`, so the pack copy of the next bucket overlaps the reduction of the
current one ([Training loop integration](#training-loop-integration)).

## Training loop integration

`TrainLoop::Run` scales the local backward pass and then reduces the gradients
once per step.

```cpp
const float backward_scale = DistributedBackwardScale(accum, world_size);
// ... for each micro-batch:
model_->BackwardAccumulate(backward_scale);
// ... after the accumulation, pack each bucket and issue the async reduce:
sync_->AllReduceSumAsync(bucket, bucket_elems);
// ... after every bucket:
sync_->Wait();
optimizer_->Step(step);
```

The pack copy of one bucket runs on the main stream while the reduction of the
previous bucket runs on the backend's side stream. The host reference runs the
asynchronous call synchronously, so a CPU run does not change.

The helper is one function:

```cpp
float DistributedBackwardScale(int grad_accum, int world_size) {
  const int accum = grad_accum > 0 ? grad_accum : 1;
  const int world = world_size > 0 ? world_size : 1;
  return 1.0f / static_cast<float>(accum * world);
}
```

Properties:

- The backward scale is `1 / (grad_accum * world_size)`.
- The model's loss is a mean, so the sum over micro-batches and the all-reduce
  sum give the mean over the global batch.
- The reduction runs before the gradient norm. The optimizer clips the global
  norm after the sum. So the clip sees the global mean gradient.
- A `world_size` of 1 leaves the accumulation scale unchanged.
- If `CreateGradientSync` returns null at a `world_size` above 1, the
  constructor stops the process. The run never continues without reduction.

## Data sharding

`TrainConfig` gains `rank` and `world_size`. The document source factory uses
both.

nanochat.cpp shards documents by a stride: rank `r` takes document `i` when
`i % world_size == r`. This rule is deterministic and reproducible.

The stride is not the reference rule. The reference splits one global token
batch into contiguous slices. The stride re-partitions the same document pool.
So a two-rank run and a one-rank run do not produce the same tokens in one
step. The CPU gate pins the mean scale and the equality of the two ranks. The
validation-loss equality on the fixed validation set is the later gate.

The global batch stays 524288 tokens for Track 3. Each rank owns
`524288 / world_size` tokens. `TrainConfig.batch` is the per-rank batch in
sequences. `grad_accum` splits it into microbatches.

Example for two ranks and sequence 1024:

- Global batch: 512 sequences.
- Per-rank batch: 256 sequences.
- `grad_accum` of 4: four microbatches of 64 sequences.

## Model configuration for Track 3

The `Config` maps to the Track 3 baseline as follows.

| Field | Value |
|---|---|
| `num_layers` | 12 |
| `num_heads` | 6 |
| `num_kv_heads` | 6 |
| `hidden_dim` | 768 |
| `seq_len` | 1024 |
| `vocab_size` | 32768 (the native tokenizer) |
| `padded_vocab_size` | 32768 |
| `window_pattern` | `"L"` |
| `value_embedding` | `false` |

The `"L"` pattern gives full context, so the attention is dense. The current
`window_pattern` field already supports this.

The `Config` field is additive:

```cpp
bool value_embedding = true;
```

The default keeps the current model. The Track 3 baseline sets the field to
false. `Config::has_value_embedding` reads the new field. The architect owns
this change.

The native tokenizer has 32768 entries, so the loss target is not 3.28. This
work supports the architecture, not the published number.

The C ABI mirror `nanochat_config` and the Python `Config` expose the field.
`--preset track3`, the C++ API, and
`nanochat_cpp.Config(value_embedding=False)` all select the Track 3 shape.

## Optimizer and schedule mapping

Track 3 uses AdamW plus Muon. `OptimizerConfig` exposes the learning rates,
`adam_eps`, and the weight-decay schedule.

| Group | Rate |
|---|---|
| Embedding | 0.7 |
| Unembedding | 0.004 |
| Scalars | 0.015 |
| Matrices | 0.025 |

AdamW uses betas (0.8, 0.95), epsilon 1e-10, and a weight decay of 0.001. Muon
uses a weight decay of 0.05.

Two values are not representable. `src/optim/optim.cc` hardcodes the AdamW betas and
the AdamW weight decay, and `OptimizerConfig::weight_decay` has no effect. So
the preset sets the learning rates, `adam_eps`, and the schedule, and records
the gap in a comment. A follow-up must express the betas and the AdamW decay,
or the architect must confirm that the difference is acceptable.

The schedule is stable first, then a linear decay over the last 70 percent.
Set `warmdown_ratio` to 0.7 and `final_lr_frac` to 0.0. The `Scheduler`
supports this shape.

Initialization is an open item. The reference zeroes the projection weights
and uses a different normal distribution. nanochat.cpp uses its own xorshift
generator. This difference changes the loss curve.

## Launch

`nanochat_cli train` owns one rank, and the launcher owns the process group.
`tools/nanochat dist` starts the group, applies one sandbox scope, and submits
one queue job, so a multi-GPU host never serializes the ranks.

### The launch command

```text
tools/nanochat dist [--nproc-per-node N] [--device LIST] [--profile P]
                    [--master ADDR] [--port PORT] [--log-dir DIR] [--json]
                    -- <command...>
```

The command does these steps:

1. Select the device set: `0..N-1`, or the first `N` entries of the worker's
   pool when `NANOCHAT_GPU_DEVICES` is set.
2. Submit one queue job for the whole group, and wait for it.
3. Apply one sandbox profile to the group. The `dist` profile covers the group;
   the `train` profile covers one rank and is too small.
4. Set `CUDA_VISIBLE_DEVICES` and the four rank variables for each rank.
5. Start rank 0 first, so the bind wins the port race, and redirect each rank to
   `<log-dir>/rank<i>.stdio.log`.
6. Wait for every rank, kill them all on a signal, and return the first nonzero
   status. `--json` prints one summary object.

The command skips the queue when `NANOCHAT_GPU_QUEUED` is set, because a queue
job already runs it, and when the sandbox backend is `none`, as on Kaggle.

`nanochat_cli train` gains five options: `--preset track3`, `--rank`,
`--world-size`, `--master`, and `--port`. The preset sets the Track 3 model,
optimizer, and scheduler fields, so pass it before the other flags.

### The environment contract

`nanochat_cli train` reads five variables. The resolution order is the flag,
then the `NANOCHAT_*` variable, then the default.

| Variable | Meaning | Flag |
|---|---|---|
| `NANOCHAT_WORLD_SIZE` | the group size | `--world-size` |
| `NANOCHAT_RANK` | the global rank | `--rank` |
| `NANOCHAT_LOCAL_RANK` | the rank on this node | none |
| `NANOCHAT_MASTER_ADDR` | the rank 0 host | `--master` |
| `NANOCHAT_MASTER_PORT` | the rank 0 port | `--port` |

The names follow `torchrun`, so `nanochat_cli train` also runs under
`torchrun`, `mpirun`, or a shell loop. On one node `NANOCHAT_LOCAL_RANK`
equals `NANOCHAT_RANK`; the variable exists for a later multi-node change.
`src/harness/cli.h` holds the two helpers `EnvInt` and `EnvString`.

A C++ launcher would move host tooling into L6 and would run before the
sandbox, so it could not apply the sandbox itself. The project does not add
one ([sandbox.md](sandbox.md) § Entry point).

### The Python wrapper

`python/nanochat_cpp/distributed.py` is an optional notebook wrapper. It never
starts a process: it calls `tools/nanochat dist --json` and parses the
summary.

```python
@dataclasses.dataclass(frozen=True)
class DistributedPlan:
    argv: tuple[str, ...]
    nproc_per_node: int = 2
    device: str | None = None
    master: str = "127.0.0.1"
    port: int = 29500
    profile: str = "dist"
    log_dir: str | None = None

@dataclasses.dataclass(frozen=True)
class DistributedResult:
    ranks: tuple[RankResult, ...]

def launch(plan: DistributedPlan) -> DistributedResult: ...
def parse_log(path) -> list[dict]: ...
def loss_rows(result) -> list[dict]: ...
```

The summary carries the per-rank return code, the log path, the stdio path,
and the seconds. `Logger::Log` in `src/harness/train.cc` writes the log line, and one
fixture test pins the format.

### When to use the mesh instead

The two-GPU notebook uses the single-client multi-device runtime, not this
launch: one process, one `MeshRuntime`, and the in-process collective ([The
single-client multi-device
runtime](mesh.md#the-single-client-multi-device-runtime)). The mesh removes the
rank from the user program, so the notebook opens no port and sets no rank
variable.

The launch stays for the process-isolation case: some drivers forbid two CUDA
contexts in one process, and one bad device then stops one worker only.

## Determinism and resume

The two ranks produce the same parameter update, because the gradient sum is
the same. The optimizer state stays equal on both ranks.

`Checkpointer` saves the model and the optimizer state. A resumed run reads
the same file on both ranks.

The data cursor rides in a sidecar file beside the checkpoint. The sidecar
holds the epoch, the source position, and the encoded, not-yet-packed buffer.
The buffer is part of the cursor. The reference best-fit packing takes the
largest document that fits, so it reorders documents inside the buffer. A
document index alone cannot reproduce it. A snapshot takes the producer gate,
so it never records a read that has not reached the buffer.

A resumed run applies the stored source position on the source the loader's
constructor creates, and the constructor primes the epoch and the buffer from
the sidecar. The packing then continues where it stopped, so the documents
that were packed but not consumed are not skipped. The epochs before the
stored one are never opened, so a resume costs no replay. A `Reset` after that
opens the next epoch, and it starts at position 0. Both drivers resume this
way: the in-process `MeshTrainDriver` and the multi-process `TrainLoop`. The
sidecar keeps the main checkpoint byte-identical across ranks, so the
checkpoint hash check stays valid, and `//src/harness:train_parallel_test` pins the
exact resume.

Both drivers share this rule, and both stay. The mesh driver is the target
runtime, and the multi-process driver is the compatibility path for a host that
allows one CUDA context per process ([the
choice](mesh.md#the-choice)). A resume therefore behaves the same on either
path.

## Tests

| Tier | Test | Gate |
|---|---|---|
| T0 CPU | `//src/runtime:distributed_test` | A two-process sum returns the correct buffer |
| T0 CPU | `//src/harness:train_parallel_test` | The mean scale, two equal ranks, and an exact resume |
| T0 CPU | `//src/data:data_test` | The sharded start and the data cursor round-trip |
| T0 CPU | `//backends/cuda/collective:schedule_test` | The ring at world sizes 1, 2, 4, and 8 |
| T1 GPU | `//backends/cuda/collective:nvlink_test` | The native ring sum matches the host reference |
| T2 GPU | A two-rank run versus one rank | The validation loss matches one rank |

The host reference uses two processes on the CPU backend. This test needs no
GPU. The ring schedule runs on the CPU with the memory transport. The T1 and
T2 gates need a host with two devices, and the WSL2 host has one GPU.

The per-step parameter equality of a two-rank run and a one-rank run needs the
data split of [data sharding](#data-sharding). Until then, the T2 gate is the
validation loss on the fixed validation set.

## The training seam between Python and C++


This section states the boundary between the Python surface and the C++
training driver. [the C++ driver owns the mesh
loop](mesh.md#the-c-driver-owns-the-mesh-loop) extends the boundary to the mesh
training driver.

`post-training.md` stays the design of record for the post-training
features. This document is the authority for the Python and C++ boundary. It
revises [the orchestration of post-training.md](post-training.md#orchestration-and-the-sandbox) on the owner of
the packer.

The companion documents are:

- [python](python.md) for the Python surface.
- post-training for supervised fine-tuning and
  reinforcement learning.
- [eval](eval.md) for the evaluation seam.
- [model](model.md) for the model interface.

### Purpose

[architecture.md](architecture.md#the-level-stack) puts the training driver at
level L5. Level L5 holds `TrainLoop`, `Scheduler`, `Checkpointer`, `Logger`, and
the MFU accounting. The driver is C++ by design.

The Python surface must not rebuild that driver. Today it does.

The compute layer in `python/nanochat_cpp/api.py` exposes `forward_loss`,
`backward`, and `optimizer.step`. A caller therefore writes a training loop in
Python. The `Trainer` class covers pretraining only. A user who wants to
fine-tune writes the loop by hand, as the Kaggle notebook does. That loop
duplicates `TrainLoop`.

The mesh client repeated the same defect. `notebooks/mesh_train.py` owned the
step loop, the metric record, the MFU, the summary, and the job serializer.
The C++ mesh runtime provided one step and no loop, and [the C++ driver owns
the mesh loop](mesh.md#the-c-driver-owns-the-mesh-loop) gives the target.

This document defines the correct split. It then proposes the smallest
interface that removes the duplication.

### The seam rule

The repository already states the rule for evaluation. eval.md
[the seam rule](#the-seam-rule) says "metric in Python, compute in C++."
Python owns the datasets, the prompt rendering, the answer extraction, the
code execution, and the metric reduction. C++ owns the model compute behind a
few primitives.

This document proposes the same shape for training. The proposed rule is:

- C++ owns mechanism. Mechanism is the per-step arithmetic and the state that
  the arithmetic needs.
- Python owns policy and data. Policy is the dataset choice, the chat template,
  the reward, and the task metric.

Mechanism and policy meet at one interface. The interface carries data. It
does not carry the per-step control flow, with one exception for reinforcement
learning, which is a message loop of its own.

### What C++ owns

The step arithmetic already lives in C++ and is correct.

| Item | Location |
|---|---|
| Forward loss with a valid-token mean | `Model::ForwardLoss` (`include/nanochat/model.h`) |
| Hand-written backward | `Model::Backward` |
| Gradient accumulation | `Model::BackwardAccumulate(scale)` |
| Weighted policy-gradient backward | `Model::BackwardWeighted(row_weights, scale)` |
| Forward plus backward plus one optimizer step | `Model::TrainStep` |
| Valid-token normalization | `CountValidTargets` (`src/graph/model.cc`) |
| Batched, tokenizer-agnostic sampling | `GenerateBatch` |
| AdamW and Muon | `src/optim/optim.cc` |
| Learning-rate schedule | `Scheduler` (`include/nanochat/scheduler.h`) |
| Checkpoint container and optimizer state | `Checkpointer`, `Checkpoint` |
| Step loop, logging, evaluation, checkpoint interval | `TrainLoop` (`src/harness/train.cc`) |

The gaps are in the driver, not in the arithmetic. `TrainLoop` reads parquet
documents through `DataLoader` and uses the unweighted path only. The mesh
driver gained a packed `NCSFT001` shard path and a weights-only warm start. The
`TrainLoop` packed-row source and the weighted step remain open.

### What Python owns

Python owns four items. None of them needs tensor math.

1. Data acquisition and mixture. The reference mixes SmolTalk, MMLU, and GSM8K.
2. The chat template and the loss mask. Python turns a conversation into token
   ids and a target list with `-1` at an ignored position.
3. The reward and the answer extraction. GSM8K and HumanEval need text logic.
   HumanEval also runs generated code in a guarded executor.
4. The task metrics. eval.md already grants this to Python.

The planning layer in `python/nanochat_cpp/plan.py` also stays in Python. It
needs two numbers from C and no tensors.

The split of item 2 is precise. Python owns the renderer and the mask. C++
owns the row packing, the padding, and the batching.

### The seam as it stands

The C ABI carries one call per stage, so a Python driver never reimplements
the arithmetic: `nanochat_train_step`, `nanochat_backward_accumulate`, and the
public `render_conversation` in `python/nanochat_cpp/chat.py`. `TrainLoop`
persists the step counter, so a driver owns the schedule and `Optimizer::Step`
stays in C++.

Two gaps remain. `Trainer` still owns gradient accumulation and the epoch
reset in Python, and only a per-step loss fixture gates it against
`src/harness/train.cc`. The supervised and reinforcement-learning stages have no
`SftTrainer` and no `RlTrainer`; post-training.md [a standalone run on a
GPU](post-training.md#a-standalone-run-on-a-gpu) lists what those need.

#### The reinforcement-learning divisor

`Model::BackwardWeighted(row_weights, scale)` takes raw per-row weights, and
post-training.md gives the divisor as the product of the
valid count, the pass count, and the example count per rank. Python would
compute that divisor today, so the normalization would not be the single
source of truth. The divisor moves into C++ with the reinforcement-learning
step.
### Non-goals

- A distributed supervised fine-tuning run. The C++ workflow has no distributed
  mode ([hosts.md](hosts.md)).
- A preference-optimization method such as DPO.
- A native chat template in the C++ model layer. The model stays
  tokenizer-agnostic (post-training.md [Invariants and non-goals](post-training.md#invariants-and-non-goals)).
- A callback from C++ into Python. The C interface carries data only. The
  reinforcement-learning worker uses a message protocol instead.
- Autograd. The graph stays fixed (model.md
  § No autograd engine).

### Invariants

- One step implementation. The C++ driver is the only place that advances the
  optimizer for a training run. The mesh driver is the mesh form of the same
  rule.
- One metric record. The C++ driver writes `metrics.jsonl` and `summary.json`.
  Python reads the files and displays the rows. Python does not compute a
  record. The two files, and the cadence that writes them, are
  [profiling.md](profiling.md#the-step-record)'s subject.
- Valid-token normalization is the single source of truth. The
  reinforcement-learning divisor moves into C++.
- The model layer stays tokenizer-agnostic. The driver layer may use the
  tokenizer, and it already does.
- Data crosses the interface. Control flow does not, except for the
  reinforcement-learning reward, which Python computes for each rollout.
- Python calls one driver function per supervised fine-tuning run. It does not
  call one function per step.
- One mask channel. A target of `-1` marks an ignored position. No second mask
  field exists in the interface.
- The model does not replace its weights between steps. A persistent worker
  holds the model and the optimizer.
