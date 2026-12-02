# The mesh: collectives, discovery, and the single-client runtime

This document states how the devices of one group reach each other. It
holds the native collective over NVLink and RDMA, the peer discovery that
a launch performs, and the runtime that one client program drives across
every local device.

## Native collectives over NVLink and RDMA

This document is the execution plan for a native all-reduce backend. The
backend is the one collective on the CUDA path. this page holds the current
seam design.

The ring schedule, the host-staged transport, the transfer-window pool, and
`NativeGradientSync` are in `backends/cuda/collective/`. The 2x T4 pair has no
peer access, so the ring stages through pinned host memory; the NVLink and
RDMA transports await the H100 node. Phases 3 to 5 remain.

Phase 6 removed the transition machinery: `--define=collective=native` is the
only value, `backends/cuda/nccl_sync.cu`, `third_party/nccl.bzl`, and the
`@nccl` repository are gone, and the NCCL mock and
`//tests:collective_sim_test` went with them.

### Goal and scope

**Goal.** Remove NCCL as a hard dependency of the CUDA build. Provide a native
all-reduce behind the existing `GradientSync` seam. The training loop calls
`AllReduceSumAsync` and later `Wait` on that asynchronous seam. Use NVLink
inside one node. Use remote direct memory access (RDMA) as the second
transport to reach 8 ranks on one H100 node.

**In scope.**

- A backend-private collective under `backends/cuda/collective/`.
- An asynchronous, completion-based transport interface.
- Two transports: NVLink peer copy and RDMA.
- A ring schedule with full-duplex send and receive.
- A single-precision reduction only.
- Support for world sizes 1, 2, 4, and 8.

**Out of scope.**

- Tensor parallel and pipeline parallel.
- Distributed evaluation.
- Elastic rendezvous.
- A replacement for the reserved collectives: `Broadcast`, `AllGather`,
  `ReduceScatter`, `Send`, and `Recv`.

**Assumptions.**

- The 8 H100 GPUs sit in one node with NVLink 4.0 and NVSwitch. This node is the
  fast path.
- RDMA is the second transport. It serves a peer that NVLink cannot reach, or a
  future second node. One schedule runs on both transports.
- The node has at least one RDMA adapter with GPUDirect RDMA. [Determinism and
  resume](distributed.md#determinism-and-resume) records how to confirm this.
- The reduction operand is single precision. The collective does not use fp16.

### Why the transport is completion-based

A CUDA stream does not describe an RDMA transfer. RDMA posts a work request
and polls a completion queue. So the transport must not take a `cudaStream_t`
in its main interface. The interface exposes a completion token instead. The
NVLink transport implements the token with stream events. The RDMA transport
implements the token with a work completion.

This is the most important choice in the plan. A stream-shaped interface would
force the RDMA path into a poor design.

### The private interface

New directory `backends/cuda/collective/`. The interface header is backend
private. It is not part of the frozen seam, so it may include CUDA headers.

The transport is pairwise. One `Transport` connects this rank to one peer. A
group with mixed links holds one instance for each ring neighbor. The next
subsection defines the selection. `Rendezvous` is the control plane. A
`TimePoint` is `std::chrono::steady_clock::time_point`.

```cpp
namespace nanochat {
namespace cuda_backend {

// A completion handle. The transport that issued the token defines the
// encoding. A token names one posted operation: one direction, one slot, and
// one stream or queue pair. The value 0 is invalid. The token is single-use
// and bound to the issuing transport.
struct Token {
  std::uint64_t value = 0;
};

enum class WaitResult { kCompleted, kTimeout, kError };

enum class TransportKind { kNone, kNvlink, kRdma, kHost };

// Moves chunks between this rank and one peer. One implementation per kind.
class Transport {
 public:
  virtual ~Transport() = default;
  virtual int self_rank() const = 0;
  virtual int peer_rank() const = 0;
  // Binds the control plane and opens the data plane to the one peer. Returns
  // false on failure.
  virtual bool Connect(const DistributedConfig& config,
                       Rendezvous* rendezvous) = 0;
  // Publishes the local transfer window to the peer and imports the peer's
  // window. `window` is owned by the adapter. Call once, and again after a
  // growth.
  virtual bool RegisterWindow(void* window, std::size_t bytes) = 0;
  // The number of receive slots for this direction. A ring needs two.
  virtual int SlotCount() const = 0;
  // Posts a send of `bytes` from `local` into the peer's receive slot `slot`.
  // The call returns at once.
  virtual Token Send(int slot, const void* local, std::size_t bytes) = 0;
  // Posts a receive of `bytes` into `local`, the local receive slot `slot`.
  virtual Token Recv(int slot, void* local, std::size_t bytes) = 0;
  // Returns true when the transfer completed. Never blocks.
  virtual bool Done(Token token) = 0;
  // Waits for the transfer until `deadline`. It returns kCompleted, kTimeout,
  // or kError. It never hangs past the deadline.
  virtual WaitResult Wait(Token token, TimePoint deadline) = 0;
  // Frees the receive slot. The transfer must be complete. The call
  // invalidates the token.
  virtual void Release(Token token) = 0;
};

}  // namespace cuda_backend
}  // namespace nanochat
```

The schedule uses only this interface. A memory transport backs the central
processing unit test, and it is
`backends/cuda/collective/memory_transport.cc`: one mailbox for each pair of
ranks and each slot, with no GPU and no broker.

#### Token lifetime and slot ownership

A slot is a receive-side resource. `Recv(slot, ...)` posts into the local
receive slot. `Send(slot, ...)` targets the peer's receive slot with the same
index. One index pairs a send with its matching receive.

Each direction owns its own slots. The NVLink transport keeps two receive
slots for each stream. The RDMA transport keeps two receive slots for each
queue pair. The send side has no slot. The caller owns the send buffer until
completion.

A token has three states.

| State | Allowed operations |
|---|---|
| Issued | `Done`, `Wait` |
| Completed | `Done`, `Wait` again, `Release` |
| Released | none; the token is invalid |

Rules:

- `Done` and `Wait` do not consume the token. The schedule may call either
  more than once.
- `Release` requires completion. It returns the receive slot to the free list.
- A released token is invalid. A later use is a programming error. The debug
  build asserts; the release build returns a failure.
- A token is bound to the transport that issued it. Do not pass a token to
  another transport.
- The schedule must release every issued token exactly once. A leaked receive
  slot stalls the ring.

#### Pairwise transports and the selection rule

The ring needs two peers. The next rank is the send direction. The previous
rank is the receive direction. The group holds one transport for each
neighbor.

```cpp
// Holds the two ring neighbors. It builds the neighbor table at Connect.
class RingTransports {
 public:
  bool Connect(const DistributedConfig& config, Rendezvous* rendezvous);
  Transport* Next();  // the send direction
  Transport* Prev();  // the receive direction
};
```

`RingTransports::Connect` selects the kind for each neighbor, in this order.

1. `cudaDeviceCanAccessPeer` is true for the pair: NVLink.
2. An RDMA adapter reaches the peer: RDMA.
3. Otherwise: host staging.

The selection is per neighbor. So one group can use NVLink on one edge and
RDMA on the other. A mixed group is the normal case at a node boundary.

### The control plane

The socket rendezvous becomes a small, vendor-free helper in
`src/rendezvous.{h,cc}`. It exposes one class.

```cpp
// The control plane. One instance per process. Every call is a collective: all
// ranks call it with the same length and in the same order.
class Rendezvous {
 public:
  static std::unique_ptr<Rendezvous> Create(const DistributedConfig& config);
  // Exchanges `bytes` of opaque data across every rank. Rank 0 gathers and
  // broadcasts. Returns false on failure.
  bool ExchangeBytes(void* data, std::size_t bytes);
};
```

The helper carries both payloads.

- The NVLink payload: the CUDA IPC memory handles and the device identifiers.
- The RDMA payload: the queue pair number, the global identifier or local
  identifier, the remote key, and the buffer addresses.

The helper includes only POSIX sockets. No vendor header reaches it. The
backend links the helper. The host reference in `src/runtime/distributed.cc` uses the
same helper.

### The schedule

Use a ring reduce-scatter, then an all-gather. It is bandwidth-optimal. Each
rank moves about `2 * (N - 1) / N` of the buffer. For 8 ranks that is 1.75
times the buffer.

The schedule is pure host logic. It sends on the `Next` transport and receives
on the `Prev` transport ([pairwise transports and the selection
rule](#pairwise-transports-and-the-selection-rule)). It calls `Send`, `Recv`,
`Done`, `Wait`, `Release`, and one device add. A memory transport exercises it
exactly.

#### Double buffering

Split the bucket into `N` chunks. Each direction keeps two receive slots, so
`SlotCount()` is 2. Slot reuse gives the pipeline. A send has no slot. Its
buffer stays alive until the token completes.

For each ring step `s`:

1. Receive the incoming chunk into local slot `s % 2`. The receive waits until
   the add of step `s - 2` released that slot.
2. Add the received chunk into the local chunk.
3. Send the local chunk to the next rank, into the peer's receive slot
   `s % 2`. The send waits until the add for that chunk completed.

#### Two streams

The NVLink transport uses two streams.

- `recv_stream`: every incoming copy and every add.
- `send_stream`: every outgoing copy.

A receive slot belongs to one direction and one stream, as [token lifetime and
slot ownership](#token-lifetime-and-slot-ownership) states.

The dependency rules:

- Before `Recv(s)` into slot `s % 2`, `recv_stream` waits on the event recorded
  after the add of step `s - 2`.
- The add of step `s` runs on `recv_stream` after `Recv(s)`.
- After the add of step `s`, record an event on `recv_stream`.
- Before `Send(chunk c)`, `send_stream` waits on the event for chunk `c`.

The two streams let the outgoing copy of one chunk overlap the incoming copy
of the next. One stream would serialize them and halve the link use.

The RDMA transport keeps the same schedule. Each direction uses its own queue
pair, so the work requests overlap without stream events. `Done` and `Wait`
poll the completion queue.

#### Small messages

The ring latency is `2 * (N - 1)` steps. For a small bucket, use a direct
exchange or a recursive-doubling schedule. Add this only after the measurement
shows a need. Keep the ring as the default.

#### The registered transfer window

The NVLink transport moves bytes between two processes. A device pointer from
one process is not valid in another process. The transport must export the
memory that a peer writes into and import the peer's memory. This rule applies
to NVLink and to RDMA (`ibv_reg_mr`).

The seam passes an arbitrary bucket pointer to `AllReduceSumAsync` on every
step. The training loop allocates the buckets each step and frees them after.
Per-step registration is too expensive. A per-step `cudaIpcOpenMemHandle` also
leaks a mapping.

So `NativeGradientSync` owns a pool of registered transfer windows.

- Allocate the pool with `kernels::Alloc`. The pool size is the
  `DistributedConfig.max_inflight_reductions` field, default 8.
- Export each window once with `cudaIpcGetMemHandle`.
- Exchange the handle and the device identifier with every rank through
  `Rendezvous::ExchangeBytes`. The transport keeps the entry for its neighbor.
- Import the peer handles once with `cudaIpcOpenMemHandle`, and keep the
  mappings.
- Register the same windows with `ibv_reg_mr` on the RDMA path.
- Pass a pointer inside a local window to `Send` and `Recv`. The transport maps
  it to the same offset in the peer window.

The adapter calls `Transport::RegisterWindow` with each window at connect time
and after a growth.

The pool size matches the harness bucket count. `train.cc` uses four to eight
buckets, so eight windows let every bucket be in flight. A reduction in excess
of the pool drains one completion first. That case is rare.

The window holds one bucket. The adapter copies the caller's bucket into a
free window, runs the ring, and copies the sum back. Both copies are
device-to-device on the local GPU. They cost local bandwidth only.

A window grows when a reduction is larger than the window.

- The growth condition is `count` alone. Every rank sees the same `count` in the
  same order, because the model and the bucket plan are equal. So every rank
  grows on the same call and the handle exchange is symmetric.
- Grow every window in the pool to the next power of two of the new size. So
  the exchange is rare.
- The host-staging transport has no window. It stages through host memory.

#### The GradientSync adapter

`NativeGradientSync` implements `GradientSync` and drives the ring schedule.
The adapter is the bridge between the contiguous seam and the chunked token
schedule.

- `AllReduceSumAsync(buffer, count)`:
  1. Record an event on the main stream. The event fires after the caller
     produced `buffer`.
  2. Take a free window from the pool. If the pool is empty, drain one
     completion first.
  3. Make the adapter stream wait on the event.
  4. Copy `buffer` into the window.
  5. Enqueue the ring reduce-scatter and all-gather for the window.
  6. Append the request to a FIFO queue and return at once.
- `Wait()`:
  1. Drain the FIFO in order. For each request, poll `Done`, then call `Wait`
     with the watchdog deadline ([the watchdog](#the-watchdog)).
  2. After a ring completes, copy its window back into the caller buffer on the
     adapter stream. Return the window to the pool.
  3. Synchronize the adapter streams.

The ring runs on the adapter's streams, so the main stream is free. The pack
copy of the next bucket overlaps the reduction of the current bucket. This is
the overlap the asynchronous seam promises (docs/mesh.md
[single precision only](#single-precision-only)).

The adapter also implements `AllReduceSum` for a synchronous caller. The call
issues `AllReduceSumAsync` and then `Wait`.

#### The watchdog

A rank failure must not hang the group. The seam `Wait()` takes no deadline,
so the adapter enforces one.

- `DistributedConfig` gains a `timeout_ms` field. The default is 600000
  milliseconds. That value gives one bucket ample time.
- `Wait()` computes a deadline as `now + timeout_ms` before it drains the FIFO.
- On `kTimeout`, the adapter prints the rank, the step, the slot, and the peer,
  then calls `Die`. A missing peer is a fatal group error, not a retry.
- The memory transport returns `kTimeout` on demand, so the CPU test covers the
  path. [test matrix](#test-matrix) adds the test.

### Single precision only

The collective reduces single precision only. `ComputeType` is `float`. The
fp16 dtype branch is gone from the collective ([precision.md](precision.md)).

precision.md [The bf16 compute path](precision.md#the-bf16-compute-path)
defines the policy. Stage 1 removed fp16 from the tree, so every reduction is
fp32. The collective needs fp32 only.

A rank group reduces in fp32 on every configuration, because the policy keeps
the persistent state single precision (precision.md). The device
target for this work is `--config=hopper`, which computes in bf16 and adds the
native ring. A simulated run of the same build adds `sim`.

### Broker and launch

The local GPU queue serves one GPU. It is not the broker for an 8x H100
node. Treat the node as one resource.

- One `tools/nanochat dist` invocation holds one lock for the whole rank group.
  this page already defines this. Keep that
  rule. Do not take one lock per rank.
- The lock covers all 8 GPUs. The `nvidia-smi` gate must see all 8 GPUs as
  idle before the group starts.
- Add a node-class sandbox profile to `tools/sandbox/profiles.json`, for example
  `node-train`. Size the memory, the central processing unit quota, and the
  process count for eight ranks on one node. Do not reuse the `train` profile,
  which serves the WSL2 host.
- One rank per GPU. Set `CUDA_VISIBLE_DEVICES` to the rank, as the ring
  already does.
- The T1 and T2 gates run on the node, under the broker. Keep the GPU tiers
  serialized, because [../AGENTS.md](../AGENTS.md) gives the one GPU to one job
  at a time.
- Deploy the broker on the node. Do not point the node at the WSL2 broker
  configuration.

If a scheduler already serializes jobs on the node, do not add a second lock.
Integrate the rank group as one scheduler job. A second lock would deadlock
against the scheduler.

If the node has no broker and no scheduler, run the T1 and T2 gates through a
managed job on the node. Record the result with the commit hash.

### The schedule trace

The two-stream event logic is the largest correctness risk. Build a trace, and
check it on the central processing unit.

The interposer already has the pattern: `tools/cuda_sim/cuda_sim_log.h`
exposes the JSONL record writer and reader the emulator suites use.

Extend the pattern. The schedule emits one record per send, receive, and add.
Each record carries the rank, the direction, the transport kind, the step, the
chunk, the slot, and the event dependencies. A central processing unit test
with the memory transport replays the records and checks four rules.

1. The schedule uses every slot once at a time.
2. The dependency graph has no cycle.
3. Every wait has a matching completion.
4. A peer that never completes returns `kTimeout`, and the adapter stops.

The Simulator workstream owns the trace convention. The oracle agent owns the
test.

### Test matrix

| Tier | Target | What it checks |
|---|---|---|
| T0 CPU | `//backends/cuda/collective:schedule_test` | The ring at world sizes 1, 2, 4, 8; the trace; the missing-peer timeout |
| T0 CPU | `//backends/cuda/collective:transport_select_test` | The per-neighbor selection, including a mixed group |
| T0 CPU | `//src/runtime:distributed_test` | The host reference, unchanged |
| T0 CPU | `//src/harness:train_parallel_test` | The mean scale and the resume, unchanged |
| T1 GPU | `//backends/cuda/collective:nvlink_test` | A two-rank NVLink sum against the host reference |
| T2 GPU | An 8-rank loss curve against 1 rank | The full training parity |

The schedule test is the primary new gate. It carries the algorithm. The
transport tests carry only data movement.

## The single-client multi-device runtime


The tree implements and CPU-tests the C++ mesh runtime, the in-process
collective, the C application binary interface, the mesh training driver, and
the Python `mesh`/`runtime` client. The CUDA thread-local change, the loader
integration, and the compatibility process runtime are later phases. The
kernel seam and the public model API do not change.

The mesh training driver is C++ by decision ([the C++ driver owns the mesh
loop](#the-c-driver-owns-the-mesh-loop)). The driver owns the step loop, the
metric record, the summary, and the resume. Python calls one driver function
per run. Phase 6 delivers the driver, so `notebooks/mesh_train.py` is a thin
launcher over it.

Related: this page,
this page, python.md,
[architecture.md](architecture.md#the-level-stack), and
[model-bringup.md](model-bringup.md).

### Purpose of the runtime

This document gives a design for one client program that controls every local
accelerator. The client sees all devices as one system. The user starts one
program. The user needs no `torchrun`, no rank variable, and no rendezvous
port.

The design keeps two properties:

- **Single point of control.** One client program is the controller.
- **Unified view.** The client treats every local device as one machine.

The reference model is JAX on one host. The API shape follows
`jax.devices()`, `Mesh`, `NamedSharding`, and `PartitionSpec`.

### Scope of the runtime

In scope:

- One host.
- Two to eight local accelerators.
- One client process.
- Data-parallel training.
- Replicated inference and evaluation.
- The current fixed model graph.

Out of scope:

- More than one host.
- Tensor parallel and pipeline parallel.
- A general parallel array library.
- A sharding compiler.
- An autograd engine.
- Dynamic shapes and runtime dtype dispatch.

### The current model and its cost

The project uses a single program, multiple data model today.
`tools/nanochat dist` starts one process per device. The launcher sets
`CUDA_VISIBLE_DEVICES` and the five rank variables of [the environment
surface](environment.md) for each process. `src/harness/train_command.cc` reads those
variables. The gradient-sync seam reduces the gradients.

The user pays a cost for this model:

- The rank is visible in the shape of the run.
- The user must start the group.
- The user must pick a master address and a port.
- The model exists one time per process.
- A checkpoint exists one time per rank.

The client design removes the rank from the user program. The runtime owns the
rank.

### Decision

Two runtimes can give a single control point.

#### Runtime A: one process, one device thread

One process owns every device. One host thread binds to one device. The thread
calls `cudaSetDevice` one time. The CUDA runtime then uses that device for
every later call on that thread. Each thread builds one model replica on its
device. The collective runs between threads in one address space.

#### Runtime B: one process, one device process

One client process owns every device. The client starts one worker process per
device. The workers use the current runtime. The client is a supervisor. The
client sets the device variables for each worker.

#### The choice

The project selects Runtime A as the target. Runtime A gives a true unified
address space. It removes the rendezvous and the rank variables.

Runtime B stays as a compatibility backend behind the same client interface.
Use Runtime B when a driver forbids more than one CUDA context in one process.

The rest of this document describes Runtime A. [the compatibility
runtime](#the-compatibility-runtime) describes Runtime B.

### Programming model

The client exposes four concepts. They match JAX.

#### Device list

`nanochat.devices()` returns every local accelerator. The call does not create
a CUDA context. The runtime reads the device count and the device properties.

```python
devices = nanochat.devices()
```

#### Mesh

`Mesh(devices, axis_names)` binds a named axis to the device list.

```python
mesh = nanochat.Mesh(devices, ("data",))
```

The runtime accepts a rank-1 mesh only. The one axis must have the name
`"data"`. The `MeshSpec` type carries a shape vector and a name vector, so a
rank-N mesh is a later additive change. The runtime rejects a rank-N mesh and
an unknown axis name at construction time. The error names the supported axis.

The project puts tensor parallel and pipeline parallel out of scope
([the scope](#goal-and-scope)). A second axis has no executor, because the
kernel seam has no device argument.
[the mesh has one axis](#the-mesh-has-one-axis) records this decision.

#### Placement

`PartitionSpec` names the sharded axes of one tensor. A value of `None` means
replicated. A name means sharded along that mesh axis.

```python
from nanochat import PartitionSpec as P

params = nanochat.NamedSharding(mesh, P())        # replicated
batch = nanochat.NamedSharding(mesh, P("data"))   # sharded on 'data'
```

#### Supported placements

The project has a fixed graph. It has no sharding compiler. So the runtime
supports a small placement set.

| Object | Placement | Meaning |
|---|---|---|
| Model parameters | `P()` | One full replica per device |
| Optimizer state | `P()` | One full state per device |
| Global batch | `P("data")` | Contiguous slices, one per device |
| Activations | derived | Follow the batch placement |
| Gradients | derived | Follow the parameter placement |

The runtime rejects any other placement at construction time. The error names
the supported set. Parameter sharding is tensor parallel. [scope in the
single-client multi-device
runtime](#scope-of-the-runtime) puts that work out
of scope.

#### The program

A training program mentions no rank.

```python
import nanochat

devices = nanochat.devices()
model = nanochat.Config(num_layers=12, hidden_dim=768)

train = nanochat.MeshTrainConfig(
    model, preset="track3", world_size=len(devices),
    tokenizer="tokenizer.nctoken", train_parquet="shard-*.parquet",
    per_rank_batch=1, grad_accum=4, steps=5000, out_dir="run")
result = train.run()
print(result.mean_loss)
```

The `MeshTrainConfig.run` call returns when the run stops. It writes
`metrics.jsonl`, `summary.json`, and the canonical checkpoint in `out_dir`.
The client never names a rank and never steps the optimizer. [the C++ driver
owns the mesh loop](#the-c-driver-owns-the-mesh-loop) records this decision.

The lower-level `MeshRuntime` stays. `MeshRuntime.train_step()` splits one
global batch across the mesh, reduces the gradients in process, and returns
one loss. A test and a custom loop use it. `MeshRuntime.metrics()` returns the
per-device breakdown and the timing fields. [one loss, with a per-device
breakdown](#one-loss-with-a-per-device-breakdown) records that decision.

### What the model is not

The client is not a general parallel array library.

- There is no `jnp`.
- There is no `jit` over user code. The graph is the code.
- There is no `vmap` or `pmap` over user functions.
- There is no `psum` or `pmean` in user code.

The runtime reduces the gradients itself. The parallel entry points are the
fixed operations: `forward_loss`, `step`, `generate`, and `evaluate`.

### Architecture

The runtime adds one host layer. The layer sits above the per-replica driver.
It never touches the kernel seam.

```text
App / CLI        train.py   (one process, one program)
Runtime (new)    DeviceMesh  DeviceContext  ReplicaGroup  Collective
Train driver     TrainLoop   Checkpointer  Logger      (one per replica)
Optim            AdamW  Muon  Scheduler
Model / graphs   Model  Prefill  Decode  KvCache
Ops
KERNEL API       <-- unchanged seam
Backend          backends/cpu/   backends/cuda/
```

New files:

| File | Purpose | Owner |
|---|---|---|
| `include/nanochat/mesh.h` | `DeviceInfo`, `EnumerateDevices`, `MeshSpec` | Architect |
| `src/dist/mesh.cc` | The mesh validation shared by the runtime and the client | Architect |
| `src/dist/mesh_collective.h`, `src/dist/mesh_collective.cc` | The in-process all-reduce | Collective |
| `src/dist/mesh_runtime.h`, `src/dist/mesh_runtime.cc` | Device threads, replicas, step dispatch | Harness |
| `src/dist/mesh_train.h`, `src/dist/mesh_train.cc` | The mesh training driver: the step loop, the metric record, the summary, and the resume | Harness |
| `capi.h` additions | Device enumeration, the mesh handle, the runtime handle, the driver config struct, and the driver run call | Architect |
| `python/nanochat_cpp/mesh.py` | `devices`, `Mesh`, `NamedSharding`, `PartitionSpec` | Python surface |
| `python/nanochat_cpp/runtime.py` | `MeshRuntime`, and the coarse driver client | Python surface |

The frozen header `kernels.h` does not change. [thread-affine device
selection](#thread-affine-device-selection) explains why.

### Thread-affine device selection

The seam has no device argument. Every kernel call carries a pointer and a
shape. The runtime does not change the seam. The runtime uses one rule
instead: one device thread owns one device.

- The thread calls `cudaSetDevice(index)` one time.
- The CUDA runtime uses that device for every later call on the thread.
- `kernels::Alloc`, `kernels::Gemm`, and the other calls use the calling
  thread's device.
- Each thread builds its own `Model`. The buffers land on the right device.
- Each thread destroys its own model and its own workspace.

This rule keeps the seam frozen.

#### Backend state that is thread-local

The CUDA backend holds process-global state in the first draft. Each item is
thread-local now:

| Item | File |
|---|---|
| cuBLAS handle | `backends/cuda/gemm.cu` |
| Tensor-core flag | `backends/cuda/gemm.cu` |
| Device name buffer | `backends/cuda/device.cu` |
| Muon scratch | `backends/cuda/kernels/muon.cu` |
| Attention scratch | `backends/cuda/kernels/attention.cu` |

The device globals in `backends/cuda/kernels/grad_norm.cu` stay device
globals. Each device has its own copy of the module state. One thread drives
one device, so the order is safe.

#### The seam stays frozen

A thread-local change is invisible above the seam. The `src/**` layer sees no
change. The `kernels.h` contract is unchanged. The evolution rules in
model-bringup.md permit this class
of change.

### The in-process collective

The in-process collective replaces the TCP host reference on one host.

#### Interface

The collective satisfies `GradientSync` in `src/runtime/distributed.h`. The seam does
not change.

#### Structure

One `CollectiveGroup` holds every device thread.

- A barrier synchronizes the group.
- One pinned host buffer holds one slot per device.
- Each device copies its gradient bucket to its slot.
- After the barrier, each device sums every slot in rank order.
- Each device copies the sum back to its bucket.

The sum order is the rank order. Every replica sees the same bytes. So every
optimizer step is identical.

#### Memory

One bucket holds a fixed element count. The staging buffer holds `world_size`
slots. A large gradient needs several buckets. The current harness already
buckets the gradients. The runtime reuses that code.

#### The fast path

When a device pair has peer access, the runtime can copy between devices with
`cudaMemcpyPeerAsync`. The ring schedule in
`backends/cuda/collective/ring_schedule.cc` already exists. A later phase can
reuse it. The host path is correct first.

### One training step

1. The controller reads one global micro-batch from the loader.
2. The controller splits the batch into `world_size` contiguous slices.
3. The controller puts one slice on each device thread queue.
4. Each device thread runs `forward_loss` and `backward_accumulate` with the
   scale `1 / (accum * world_size)`.
5. Each device thread packs its gradient buckets.
6. The collective sums every bucket. [structure](#structure) gives the order.
7. Each device thread runs one optimizer step with the same reduced gradient.
8. The controller collects the per-device losses and returns the global mean.

The global batch stays constant on any device count. Only the work per device
changes. This matches `docs/distributed.md` [The reference and the
mean](distributed.md#the-reference-and-the-mean).

#### The training driver owns the loop

`MeshRuntime::TrainStep` is one step. It is the mechanism. A separate C++
driver owns the run around it. The driver is `src/dist/mesh_train.cc`.

The driver owns five items:

1. The step loop from the resume step to the last step.
2. The metric record of each step, and the write to `metrics.jsonl`.
3. The run summary, and the write to `summary.json`.
4. The checkpoint interval and the final checkpoint.
5. The interrupt path: the driver saves a checkpoint before the error leaves.

The driver owns the loader. It accepts an injected `DocumentSourceFactory`, so
a test supplies documents without parquet. [data and the
loader](#data-and-the-loader) gives the loader rule.

The driver writes one record shape. The shape follows the `LogRecord` fields
in `src/harness/train.cc` and adds one loss entry per device:

```json
{"version": 2, "step": 1, "loss": 4.1, "grad_norm": 0.9,
 "tokens_per_sec": 12000.0, "mfu": 0.31, "step_seconds": 0.2,
 "data_seconds": 0.004, "compute_seconds": 0.19, "seconds": 0.2,
 "device_loss": [4.1, 4.1]}
```

Schema 2 adds `data_seconds` and writes `compute_seconds`, which schema 1
measured and printed only to the human log. The three timing fields split one
step: `step_seconds` is the wall clock between two step starts, `data_seconds`
is the batch load, and `compute_seconds` is the training call. The report
reads them instead of dividing the stage wall clock by the step count, because
that quotient charges the build and the corpus copy to every step.

The summary holds `version`, `checkpoint`, `steps`, `mean_loss`,
`steady_mfu`, and `replica_digests`. The digest proves the replicas agree, so a
run of one rank omits the key rather than stating a number that compares
nothing; a run of more ranks states one entry per rank. The driver owns both
files. Python reads the files and displays the rows. Python does not compute a
record.

The `version` field is one integer. A consumer ignores an unknown field and
rejects an unknown version. [the C++ driver owns the mesh
loop](#the-c-driver-owns-the-mesh-loop) records this decision.

### Data and the loader

The loader yields a global batch. The runtime owns the split. The user does
not see a rank.

The controller reads one global batch and slices it. This path matches the
reference rule in `docs/distributed.md` [architecture](#architecture): one
global token batch splits into contiguous slices. The host batch is small, so
a 524288-token batch needs about 4 MiB for the tokens and the targets.

The per-replica `TrainLoop` accepts an injected batch for this path. Its own
`Run()` reads its own data, so it cannot serve the mesh.

Each device thread may read its own shard through a pinned double buffer. That
change helps the overlap of the data read with the step. It is not necessary
for correctness.

### Checkpoints

One checkpoint is canonical. The runtime writes the checkpoint from replica 0.
The runtime loads a checkpoint into every replica. The replicas stay
byte-identical. The current design already gives this property. The runtime
keeps the sidecar data cursor for an exact resume.

### Inference and evaluation

Replicated inference: every device holds a full copy of the model. The runtime
puts one prompt on each device and fans out the rows. `GenerateBatch` and
`GenerateMultiPrompt` already batch rows.

Evaluation: the runtime splits the validation set across the devices and
reduces the byte-per-byte totals.

These cases need no gradient reduction. They use the barrier and a small
scalar reduction only.

### The entry point and the sandbox

The client is the entry point. The runtime keeps the sandbox rule.

- The client process runs inside one sandbox scope. It takes one queue job for
  the device set.
- `tools/nanochat run train -- python train.py` is the strict form.
- The console script `python -m nanochat_cpp.run train.py` re-enters
  `tools/nanochat client`. The user sees one command.

The `nanochat_init()` sandbox check stays. A run outside the entry point still
fails fast.

The worker owns the full device set, for example `0,1,2,3`. One job covers the
group. A second job on the same set waits.

### The compatibility runtime

Runtime B starts one worker process per device behind the same client
interface.

- `Mesh` and `PartitionSpec` behave the same.
- The client sets `CUDA_VISIBLE_DEVICES` and the rank variables per worker.
- The client uses `tools/nanochat dist` today.
- The reduction uses the native ring.

The user program does not change. The runtime backend is a construction
option.

```python
runtime = nanochat.Runtime(mesh, backend="inproc")     # default
runtime = nanochat.Runtime(mesh, backend="process")    # compatibility
```

Runtime B stays a supported backend. It is not a second API. Three cases need
it:

- Some drivers forbid more than one CUDA context in one process.
- A notebook can prefer process isolation.
- One bad device stops one worker, not the whole client.

Runtime B shares the mesh code and the placement code. So the extra cost is
small. [the compatibility runtime stays](#the-compatibility-runtime-stays)
records this decision.

### Determinism and parity

- The reduction sums the buckets in rank order.
- The gradient is the mean over the global batch.
- Every replica applies the same update. So the replicas stay equal.
- The validation loss of a multi-device run equals the validation loss of a
  one-device run on the fixed set.

[tests in the single-client multi-device
runtime](#tests-of-the-runtime) pins these
properties.

### Tests of the runtime

| Tier | Test | Gate |
|---|---|---|
| T0 CPU | `//src/dist:mesh_test` | Device enumeration and mesh construction |
| T0 CPU | `//src/dist:mesh_runtime_test` | Two CPU devices equal one CPU device |
| T0 CPU | `//src/dist:mesh_train_test` | The driver record, the summary, the resume, the interrupt save, and the data-cursor resume |
| T0 CPU | `//python:mesh_test` | The mesh, the placement, and the rejection of a bad placement |
| T0 CPU | `//python:runtime_test` | The mesh runtime client over the C application binary interface |
| T0 CPU | `//python:mesh_train_test` | The driver client writes the same records as the C++ driver |
| T1 GPU | `//src/dist:runtime_gpu_test` | Two device threads on one GPU |
| T2 GPU | A two-device run versus one device | The validation loss matches one device |

The CPU tests carry the mesh logic. The development host has one GPU, so the
CPU path is the main gate. This matches [kernels.md](kernels.md) [the
primitive tier](kernels.md#the-primitive-tier) and [the device
list](#device-list).

### Resolved decisions

This section answers the questions that the first draft left open. Each answer
gives the decision and the reason.

#### The mesh has one axis

Decision: the runtime accepts a rank-1 mesh. The one axis is named `"data"`. A
rank-N mesh is rejected at construction time.

Reasons:

- Tensor parallel and pipeline parallel stay out of scope ([scope in the single-client multi-device runtime](#scope-of-the-runtime)).
- The kernel seam has no device argument, so a second axis has no executor.
- The current collective reduces one gradient group along one axis.

`MeshSpec` already carries vectors for the shape and the names. So a later
second axis is an additive change. The first axis keeps the name `"data"`.

#### The compatibility runtime stays

Decision: Runtime B stays a supported backend. It is a construction option,
not a second API. The project does not remove it.

Reasons:

- Some drivers forbid more than one CUDA context in one process.
- A notebook can prefer process isolation.
- One bad device stops one worker, not the whole client.

Runtime B shares the mesh code and the placement code. So the cost is small. A
later removal needs a design review.

#### One loss, with a per-device breakdown

Decision: `MeshRuntime.train_step()` returns one global mean loss. A later
`metrics()` accessor returns the per-device split and the timing fields.

Reasons:

- The unified view wants one result for one step.
- The JAX reference returns one value from a jitted function.
- Debugging still needs the per-device split. The harness already collects it.

The runtime computes the global loss with a scalar reduction over the valid
tokens. The delivered client returns one loss, and `MeshRuntime.param_read`
exposes one replica at a time. A later `metrics()` follows the `LogRecord`
fields in `src/harness/train.cc` and adds one loss entry per device.

#### The C++ driver owns the mesh loop

Decision: a C++ driver owns the mesh step loop, the metric record, the
summary, and the resume. Python calls one driver function per run. Python
keeps the data choice, the tokenizer path, the MFU inputs, and the display.

Reasons:

- `docs/mesh.md` [Native collectives over NVLink and RDMA](#native-collectives-over-nvlink-and-rdma), [scope in the single-client multi-device runtime](#scope-of-the-runtime) already fixes the split. C++ owns mechanism.
  Python owns policy and data. [the in-process collective](#the-in-process-collective) of that document states the invariant.
- `notebooks/mesh_train.py` rebuilds the harness layer. It repeats the step
  loop, the MFU, the log format, and the summary.
- The two log formats already differ. `Logger::Log` and `format_row` print
  different fields for the same step.
- `notebooks/mesh_train.py` carried a second config class beside the driver
  config. One field change needed edits in both places.

The driver config mirrors the existing `TrainConfig` and `MeshRuntimeConfig`
fields. Python owns the job file for the child process, so the C interface
carries no serializer. The notebook keeps the child-process launch and the
file polling, because those are process policy.

This decision does not change the seam, the frozen headers, or the runtime
step arithmetic. It moves the loop and the record only.
