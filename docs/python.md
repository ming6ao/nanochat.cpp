# Python API

The package is one Python surface for `nanochat.cpp`. It replaced
`python-bridge.md` and `python-api.md`, which the project removed.

## Purpose

The package supports one Python surface with three layers. Two layers run in
the notebook process. The third layer uses the shell entry point.

| Layer | Module | Task |
|---|---|---|
| Compute | `nanochat_cpp.api` | Train, evaluate, and generate in one process. |
| Planning | `nanochat_cpp.plan` | Derive the model shape, the horizon, the batch size, and the rates. |
| Orchestration | `nanochat_cpp.toolchain` | Call `tools/nanochat` for build, test, lint, and doctor. |

The command-line mirrors (`python -m nanochat_cpp.base_train`, `base_eval`,
and `chat_eval`) are not part of the surface. The `tools/nanochat_cpp` wrapper
is not part of the surface. The shell tool `tools/nanochat` stays the only
process entry point. `AGENTS.md` requires that.

## Package layout

```text
python/nanochat_cpp/
  __init__.py        public names
  api.py             compute layer (unchanged)
  plan.py            planning layer (new)
  chat.py            chat evaluation (new)
  sft_data.py        SFT mixture and packer (new)
  sft.py             the SFT facade: pack then run a stage
  rl.py              the RL facade: rollouts, advantages, the worker
  pipeline.py        the base, SFT, and RL chain of one job file
  toolchain.py       orchestration layer (new)
  _entry.py          the command table for toolchain (new)
  checkpoint.py      reference .pt to the container; metadata read
  data.py            NCTOKEN1 reader and parquet listing (internal)
  tasks.py           ARC, MMLU, GSM8K, HumanEval (internal)
  eval_fixture.py    fixture wire format (test only)
  reference.py       reference checkout lookup (test only)
  _core.py           ctypes declarations (internal)
  _lib.py            library search and load (internal)
  _build.py          on-demand builder (internal)
```

## Compute layer

The compute layer holds `Config`, `Tokenizer`, `Model`,
`Optimizer`, `TokenData`, `Trainer`, `Evaluator`, `no_grad`, and `build`. It
loads the shared library with `ctypes`. It never imports `torch`.

### Sandbox rule

The C entry points call `nanochat::RequireSandboxOrDie`. The shared library
keeps the same guarantee. `nanochat_init` checks two conditions at start:

- The launcher defines `NANOCHAT_SANDBOX`, or
- the launcher records `NANOCHAT_SANDBOX_BACKEND` as `none`.

The second condition serves a wheel that a notebook loads with no launcher.
The library stops with a corrective message when neither holds. A Kaggle
Notebook records the `none` backend. A workstation run goes through
`tools/nanochat`. [sandbox route](#sandbox-route) gives the chat evaluation
route.

The same rule holds one level up, at the facades. A facade that launches a
child from a process that already holds a scope must run that child directly,
because the entry point is not a passthrough and because the entry point
already skips its own scope when a sentinel is set. `Toolchain._dispatch` is
the one statement of that rule: when `NANOCHAT_SANDBOX` or
`NANOCHAT_GPU_QUEUED` is set it runs the child and its arguments as a child of
this process, and otherwise it runs the command through `tools/nanochat`.
`train`, `rl`, `eval`, `bench`, `verify`, `gpu`, and `profile` all call it, so
a stage of the chain keeps the scope it was given (blocker B5 of
`docs/post-training.md`; the comment there holds the two commands that show
why).

### Kaggle delivery

The Kaggle install cell sets the library, the cache, and the sandbox backend:

```python
import os, sys
root = "/kaggle/input/nanochat-cpp"
sys.path.insert(0, f"{root}/python")
os.environ["NANOCHAT_CPP_LIB"] = f"{root}/lib/libnanochat_shared.so"
os.environ["NANOCHAT_CPP_CACHE"] = "/kaggle/working/.nanochat_cpp"
os.environ["NANOCHAT_SANDBOX_BACKEND"] = "none"
import nanochat_cpp as nc
```

`tools/kaggle/` writes the same keys to `~/.nanochat.env` for a
session that builds from source. Source the file in the terminal, or read it
in the notebook.

The library search order is the one `nanochat_cpp._lib.load` implements:

1. the path in `NANOCHAT_CPP_LIB`;
2. the Bazel runfiles tree, so a `py_test` or a `bazel run` finds the library
   its data dependencies carry;
3. the development tree under `bazel-bin/bindings/`;
4. a library bundled beside the package;
5. an installed `nanochat_cpp_cuda_<arch>` wheel, which is how a host that
   installed a binary wheel finds its library without a clone
   (`docs/build.md`, the Python distribution);
6. the cache, or an on-demand build from the sources ([on-demand build](#on-demand-build)).

The two stage executables of the chain follow the same shape, through
`nanochat_cpp._build.stage_binary(name)`, which is the one resolver a facade
calls:

1. the `NANOCHAT_SFT_MAIN` or `NANOCHAT_RL_WORKER` override, which wins even when
   the file is absent, because the caller named it;
2. the Bazel runfiles tree, at `src/<name>`;
3. `bazel-bin/src/<name>`, the development tree;
4. `nanochat-<name>` on `PATH`, the entry point of a future wheel;
5. an error that names the build command, so a tree with no build fails with one
   line a reader can paste.

A wheel install has no `bazel-bin`, so a facade fails at item 5 with that
message and not with a file-not-found from the launcher (the launcher decision).
`_build.build_stages(options)` builds the library and the one stage binary in
one `tools/nanochat build` call, so `_build._build_command` keeps one home for
the command line (B6).

### On-demand build

The compute layer builds the shared library when no prebuilt or cached copy
exists. The function `build` takes explicit options and reads the environment
for the rest:

```python
def build(backend=None, precision=None, arch=None, cache=None) -> Path:
    ...
```

| Argument | Environment | Default |
|---|---|---|
| `backend` | `NANOCHAT_CPP_BACKEND` | `cpu` |
| `precision` | `NANOCHAT_CPP_PRECISION` | `fp32` (`fp32` or `bf16`) |
| `arch` | `NANOCHAT_CUDA_ARCH` | empty (Bazel chooses) |
| `cache` | `NANOCHAT_CPP_CACHE` | `~/.cache/nanochat_cpp` |
| `bazel_cache` | `NANOCHAT_BAZEL_CACHE` | empty (no cache) |

`backend` and `precision` become lowercase, and the call strips whitespace.
`precision` accepts `fp32` and `bf16`; the build passes the precision as an
explicit `--define`, so it does not depend on the order of the named configs
([precision.md](precision.md)).
The call expands `cache` with `expanduser`. An argument left as `None` comes
from the environment. So `nc.build()` keeps the environment behavior.

`arch` sets the CUDA target with `--@rules_cuda//cuda:archs=`, and it also
partitions the cache key. `cache` selects the CPU cache directory. A CUDA
build returns the `bazel-bin` path, because the library needs the runpath
beside it.

`bazel_cache` names the Bazel cache, which is a different thing from `cache`:
it holds the compiler's outputs and the external archives, not the finished
library. A directory becomes `--disk_cache` and `--repository_cache` under it,
and a URL becomes `--remote_cache`. An empty value passes no flag, so a host
that names none builds as it did before the seam existed. The builder creates
the directory and raises with the variable's name when it cannot, because a
cache that disappears without a message turns a one minute build into a ten
minute build.

```python
# A CUDA build for the T4.
library = nc.build(backend="cuda", precision="fp32", arch="sm_75")
# A CPU build copies the result into the cache.
cached = nc.build(backend="cpu", precision="fp32", cache=BASE / "build")
```

The fp32 build trains on the T4. Each parameter keeps one fp32 weight, and the
optimizer updates that weight in place. fp32 covers the gradient range, so the
build needs no loss scaling ([precision.md](precision.md)).

### The stage facades, the model flags, and the load path

Two facades launch a stage executable: `nc.sft.run` and `nc.rl.run`. Each one
takes the model shape as a `Config`, and each one hands it to
`api.model_flags(config)`, which is the one model flag list on the Python side
(blockers B1 and B2 of `docs/post-training.md`):

```python
def model_flags(config: Config | None = None) -> list[str]:
    """`--layers`, `--heads`, `--kv-heads`, `--hidden`, `--seq`, `--vocab`,
    `--padded-vocab`, `--window-pattern`, `--rope-base`, `--value-embedding`."""
```

`nanochat::cli::IsModelFlag` and `nanochat::cli::ApplyModelFlag` (`src/cli.h`)
are the same list on the C++ side, and every binary that prints the model
flags prints `--value-embedding` too, so a stage command line reproduces a
base run with the value embeddings off as well as on (B2). `--seq` is among
the ten flags because a packed shard owns the sequence length: `sft.run`
raises `ValueError` when `config.seq_len` and `seq_len` disagree rather than
letting the driver build a model the rows do not fit. `None` answers an empty
list, so a caller that owns no shape sends no flag and the driver's own
defaults apply.

```python
nc.sft.run(shard, checkpoint, *, config=None, warm_start=None, ...) -> int
nc.rl.run(task, prompts, ..., *, warm_start=None, config=None, ...) -> RlReport
```

`warm_start` is the load path and `checkpoint` is the save path, in both
facades. The SFT driver names them `--warm-start` and `--checkpoint`, and it
rejects a run that names a warm start and a `resume` at once. The RL worker
loads `warm_start` through its `--checkpoint` flag and writes `checkpoint` on
the `save` message. The RL facade used to derive its load from `checkpoint`
when that file existed, so a warm start overwrote its parent; that derivation
is removed, because a save path never becomes a load path. This is the
breaking change a caller of `nc.rl.run` must act on:

| Before | After |
|---|---|
| `nc.rl.run(..., checkpoint="sft.ckpt")` loaded `sft.ckpt` and then saved over it | it loads nothing and saves to `sft.ckpt` |
| a warm start was implicit, from the save path | `nc.rl.run(..., warm_start="sft.ckpt", checkpoint="rl.ckpt")` names both paths |

`checkpoint` remains optional for a run that only reports, and `config`
remains optional for a caller that owns no shape. A stage that warm starts and
saves must pass both arguments, which is what `nanochat_cpp.pipeline` does at
every stage ([post-training.md](post-training.md) [Reinforcement learning in a
notebook](post-training.md#reinforcement-learning-in-a-notebook), [Invariants
and non-goals](post-training.md#invariants-and-non-goals)).

Both facades resolve their child with `_build.stage_binary`, in the order of
[kaggle delivery](#kaggle-delivery), so a tree checkout, a runfiles tree, and
a future wheel are one rule. `binary=` and `worker=` override the resolver,
and `toolchain=` injects the orchestration object, so a test pins the argv
with a fake.

### Tokenizer handles

A tokenizer is a C resource, and the Python object owns one handle. Two doors
produce it: `nanochat_cpp.tokenizer(path)` and `Tokenizer.load(path)`. Both
return a `Tokenizer` that closes itself, and both are fine to use, because
`pipeline` hands out a tokenizer as a path.

The constructor is not a door. It accepts only the handle that
`nanochat_cpp._core` mints, because an opaque pointer is an `int` in Python
and `ctypes` converts a string for a `c_void_p` argument without complaint. A
path in that position reached the encoder as a character pointer and killed
the process with `SIGSEGV`. A plain integer is worse, because two objects
would own one pointer and free it twice. A path, an integer, another object's
handle, and a freed handle all raise `TypeError`, and the message names the
door to use.

`close()` releases the tokenizer and is safe to call twice. `Tokenizer` is
also a context manager. `encode`, `decode`, and the `handle` property raise
`ValueError` after a close, before any C call runs, because a freed address
may already belong to another object.

## Planning layer

The reference plan needs two model-derived numbers:

- the scaling parameter count (`transformer_matrices + lm_head`);
- the FLOP estimate for one token.

The reference computes both in PyTorch. The package must not import PyTorch.
So these two numbers come from C. The rest of the plan is arithmetic with no
torch, so it stays in `plan.py`.

### The C surface

Add one struct and one function to `include/nanochat/capi.h`:

```c
// Model-derived planning inputs (docs/python.md [the C surface](#the-c-surface)). `total` counts
// every allocated parameter, including the token and value embeddings.
// `transformer_matrices` and `lm_head` mirror the reference
// GPT.num_scaling_params().
typedef struct {
  int64_t total;
  int64_t transformer_matrices;
  int64_t lm_head;
  int64_t embeddings;
  int64_t scalars;
  double flops_per_token;
} nanochat_params;

// Fills `out` from `config`. Allocates no model. Returns a status. The shim
// calls CountParams and EstimateFlopsPerToken.
nanochat_status nanochat_params_get(const nanochat_config* config,
                                    nanochat_params* out);
```

The C++ side gains one function. Reuse the existing FLOP estimate.

```c
// include/nanochat/mfu.h, or a new harness header. Defined in src/train.cc.
struct ParamBreakdown {
  int64_t total;
  int64_t transformer_matrices;
  int64_t lm_head;
  int64_t embeddings;
  int64_t scalars;
};

ParamBreakdown CountParams(const Config& config);
// Already declared in include/nanochat/mfu.h:16.
double EstimateFlopsPerToken(const Config& config);
```

The design must state which reference function each count mirrors.
`CountParams` mirrors `GPT.num_scaling_params()`. `NumMatmulParams`
(`src/train.cc`) mirrors `GPT.num_matmul_params()`. The two are different
functions, and they can drift. A fixture pins both.

`CountParams` is a structural count of `Config`. It is not a walk of runtime
parameter names. It lands in harness-owned `src/train.cc`, beside the
file-local `NumMatmulParams`.

### Build wiring

The narrow call keeps the build wiring small.

| File | Change |
|---|---|
| `include/nanochat/capi.h` | Add `nanochat_params` and `nanochat_params_get`. Architect-owned. |
| `bindings/nanochat_capi.cc` | Implement the wrapper over `CountParams` and `EstimateFlopsPerToken`. |
| `bindings/nanochat_capi_test.cc` | Call `nanochat_params_get` in the drift test. |
| `src/train.cc` | Add `CountParams`, beside `NumMatmulParams`. Harness-owned. |
| `include/nanochat/mfu.h` | Declare `CountParams`, or add a new harness header. |
| `python/nanochat_cpp/_core.py` | Declare the struct and the function. |
| `src/BUILD.bazel` | No change when `CountParams` lands in `src/train.cc`. |
| `bindings/BUILD.bazel` | No change. `//bindings:nanochat_shared` already deps `//src:model`. |

### Parameter categories and parity fixture

`CountParams` mirrors the reference `num_scaling_params`. `NumMatmulParams`
mirrors `num_matmul_params`. The two functions use different groups, and they
can drift. `total` counts every allocated parameter. It equals
`embeddings + transformer_matrices + lm_head + scalars`. The reference asserts
this sum against `sum(p.numel() for p in self.parameters())`
(`nanochat/gpt.py`).

The category assignment follows `nanochat/gpt.py`:

| C++ name | Category |
|---|---|
| `transformer.h.N.*` (attention and MLP) | `transformer_matrices` |
| `transformer.h.N.attn.ve_gate.weight` | `transformer_matrices` |
| `lm_head.weight` | `lm_head` |
| `transformer.wte.weight` | `embeddings` |
| `value_embeds.N.weight` | `embeddings` |
| `resid_lambdas`, `x0_lambdas` | `scalars` |
| `smear_gate.weight` | `scalars` |
| `smear_lambda`, `backout_lambda` | `scalars` |

Two traps follow from the reference:

- `ve_gate` sits inside `transformer.h`, so it belongs to
  `transformer_matrices`, not to `scalars`.
- `smear_gate` is a top-level `Linear`. `num_scaling_params` puts it in
  `scalars`, but `num_matmul_params` counts it as a matrix. `CountParams`
  follows `num_scaling_params`.

A new tool `tools/dump_fixtures.py plan` writes `tests/data/plan_fixture.bin`
from the reference. The Oracle workstream owns the tool and the fixture
(`AGENTS.md` [purpose](#purpose)). The test `plan_test.py` compares every
field. The existing `tools/dump_fixtures.py train` holds token and loss data
only, so it cannot pin the plan.

### The Python surface

```python
@dataclasses.dataclass(frozen=True)
class TrainPlan:
    config: Config
    padded_vocab_size: int
    device_batch_size: int
    total_batch_size: int
    grad_accum: int
    num_iterations: int
    target_tokens: int
    scaling_params: int
    flops_per_token: float
    batch_lr_scale: float
    optimizer: Mapping[str, float]   # the five base rates, scaled
    scheduler: Mapping[str, float]   # warmup, warmdown, final fraction

def params(config: Config) -> Params:
    """Call nanochat_params_get and return the two C numbers."""

def compute_plan(depth: int, *, aspect_ratio: int = 64, head_dim: int = 128,
                 seq_len: int = 2048, vocab_size: int,
                 device_batch_size: int, window_pattern: str = "SSSL",
                 num_kv_heads: int | None = None, rope_base: float = 100000.0,
                 total_batch_size: int = -1, num_iterations: int = 0,
                 target_flops: int = 0,
                 target_param_data_ratio: int = 12,
                 **rates) -> TrainPlan:
    """Build the Config, read the two C numbers, and derive the plan."""
```

The Python layer builds `Config` from the arguments. It calls `params` for the
target depth and for depth 12. It keeps the policy constants `B_REF`, the
`0.383` exponent, and the weight-decay formula, because no C++ code uses them.
It does the horizon, batch, learning-rate, and weight-decay arithmetic.

The reference plan forces `n_kv_head = num_heads`. The C++ `Config` carries
`num_kv_heads`. `compute_plan` must pin that difference.

A notebook uses the result:

```python
plan = nc.plan.compute_plan(depth=8, vocab_size=32768, seq_len=512,
                            device_batch_size=8)
model = nc.Model(plan.config)
optimizer = nc.Optimizer(model, **plan.optimizer, **plan.scheduler)
```

`Config` carries a `value_embedding` flag. The default keeps the ResFormer
value embeddings; `Config(value_embedding=False)` matches the Track 3 preset.
`Model.save` writes the self-describing parameter-only checkpoint container,
version 1. `Model.load` accepts that container, either version of it, and the
legacy `NCMDL001` file, so a distributed run's checkpoint loads in process
(`docs/model.md`).

`Model.params()` returns a `ParamView` for each parameter. `ParamView.value`
and `ParamView.grad` are `TensorView` objects that read and write Python
floats through the C surface, and `ParamView.grad` is `None` for a parameter
without a gradient buffer. `Model.dtype` and `TensorView.dtype` report the
build compute type: `bf16` or `fp32` for a value, and always `fp32` for a
gradient ([precision.md](precision.md) [The storage
rule](precision.md#the-storage-rule)). A `bf16` value view decodes and encodes
bfloat16 at the boundary, so a caller never sees a two-byte element.

`Model.bits_per_byte`-style comparisons against a committed reference fixture
are fp32 gates. A bf16 build cannot reproduce an fp32 golden, so the fixture
comparison is skipped in a bf16 build and the leg is recorded in the test
output (precision.md [The bf16 compute
path](precision.md#the-bf16-compute-path)).

## Chat evaluation

The chat evaluation becomes part of the Python API. The Python side owns the
task datasets, the prompt rendering, the answer extraction, and the metric
rules. The C side owns the forward pass. This split is the current behavior of
`chat_eval.py`, moved under the API.

### The Python surface in chat evaluation

```python
class ChatEvaluator:
    def __init__(self, model: Model, *, tokenizer: Tokenizer | None = None):
        ...
    def run(self, tasks: Sequence[str] | None = None, *,
            max_problems: int | None = None, seed: int = 0,
            data_dir: str | None = None) -> ChatReport:
        ...
    def task(self, name: str, **options) -> TaskReport:
        ...

@dataclasses.dataclass(frozen=True)
class TaskReport:
    name: str
    correct: int
    total: int
    accuracy: float
    baseline: float
    skipped: bool = False
    error: str | None = None

@dataclasses.dataclass(frozen=True)
class ChatReport:
    tasks: tuple[TaskReport, ...]
    chat_core: float | None          # mean centered accuracy
    categorical_core: float | None   # the ARC and MMLU subset
```

The default task list is `ARC-Easy`, `ARC-Challenge`, `MMLU`, `GSM8K`, and
`HumanEval`. The baselines are ARC and MMLU `0.25`, and GSM8K and HumanEval
`0.0`. These rules mirror the reference post-training loop.

### The two task paths

| Task type | Tasks | C call |
|---|---|---|
| Categorical | ARC-Easy, ARC-Challenge, MMLU | `Evaluator.score` with a focus set |
| Generative | GSM8K, HumanEval | `Model.generate` |

`nanochat_cpp/tasks.py` stays as the internal module. It holds the datasets,
`render_mc`, `extract_answer`, `extract_program`, and the HumanEval runner.

`nanochat_cpp/sft_data.py` holds the supervised fine-tuning data. It has the
reference mixture (SmolTalk, MMLU, and GSM8K), the deterministic task mixture,
and the BOS-aligned best-fit packer with BOS padding and a `-1` mask. It
reuses `tasks.load_hub_dataset`. See [the SFT data](post-training.md#data).

### HumanEval and failure isolation

HumanEval runs generated code. The runner calls
`nanochat.execution.execute_code` from the reference package. That import is
lazy. [the guarded executor](eval.md) documents it as the vetted guarded executor. A
local runner needs its own sandbox story, so it is a later change (section
12).

The reference checkout can be absent. `reference.find_reference_repo` raises
`SystemExit` at `python/nanochat_cpp/reference.py`. `SystemExit` is not
an `Exception`. The loop at `python/nanochat_cpp/chat_eval.py` has no
per-task handler, so one unavailable task stops the other four.

`ChatEvaluator.run` isolates each task:

- wrap each task in its own handler;
- catch `BaseException`, because `SystemExit` escapes `Exception`;
- re-raise `KeyboardInterrupt` and `GeneratorExit`;
- record a `TaskReport` with `skipped=True` and an `error` string;
- continue to the next task, and return normally.

`chat_core` is a mean over all five tasks (`chat_eval.py`,
`:429-434`). So `chat_core` stays `None` when any task reports a skip.
`categorical_core` stays valid when its three tasks ran. Both stay `None`
rather than averaging over fewer tasks.

The same isolation policy covers the other stop sites: the vocabulary mismatch
at `python/nanochat_cpp/chat_eval.py`, and a library load failure.

### Sandbox route

A workstation evaluation must run under the sandbox. The module
`nanochat_cpp/chat.py` keeps a `main()` entry point for that purpose. The
orchestration layer starts it:

```python
toolchain.run("t2-parity", ["-m", "nanochat_cpp.chat", "--tasks", "ARC-Easy"])
```

An in-process call also obeys the `nanochat_init` rule. So a bare
`ChatEvaluator` on a workstation stops unless a sandbox is active. A Kaggle
Notebook uses the `none` backend and calls `ChatEvaluator` directly.

## Orchestration layer

The host tool has two Python layers, and one command table.

`python/nanochat_cpp/cli.py` is the command line. It owns the dispatch, the
argument assembly, the Bazel wiring, the build lock, and the sandbox and queue
routing. `tools/nanochat` is the Python entry point that starts it, so the
path stays stable for the Bazel `--run_under` strings. The resource launcher
is `python/nanochat_cpp/sandbox.py`. See `docs/python.md` ([the network
(the network rule)](sandbox.md#the-network-s2), decisions 1 and 10) and `docs/sandbox.md`.

`nanochat_cpp.toolchain` is the typed client. It exposes every command as a
Python function, builds the argument list, runs `tools/nanochat` through
`subprocess`, and reads the result. It never calls Bazel, the sandbox, or the
GPU queue directly. `cli.py` is the only place that does.

| Python call | Shell command |
|---|---|
| `build(targets=None)` | `build [targets...]` |
| `test(targets=None, gpu=False)` | `test [--gpu] [targets...]` |
| `check(gpu=False)` | `check [--gpu]` |
| `lint(paths=None)` | `lint [file...]` |
| `shutdown()` | `shutdown` |
| `prune(apply=False, worktree=None)` | `prune [--apply] [--worktree DIR]` |
| `run(profile, argv)` | `run <profile> -- <cmd...>` |
| `train(argv)`, `eval(argv)`, `bench(argv)` | the matching alias |
| `verify(argv)` | `verify -- <cmd...>` |
| `profile(argv=())` | `profile [opts]` |
| `doctor()` | `doctor` |
| `gpu(argv, profile=None)` | `gpu [--profile P] -- <cmd...>` |
| `gpuq(argv)` | `gpuq <action> ...` |
| `session(argv)` | `session <action> ...` |
| `dispatch(name, *args)` | any command, by name |
| `commands()` | the command list |

The command table in `_entry.py` is the single source of truth. It holds the
command list, the help lines, and the summary of each row. `cli.py` renders
the usage block from it and dispatches one handler per row. `toolchain.py`
reads it for `commands()` and `dispatch()`. A new subcommand is one row.

`CommandResult` holds `argv`, `returncode`, `stdout`, `stderr`, and `seconds`.
`ToolError` carries the failing `argv`, the return code, and `stderr`.
`doctor()` returns a `DoctorReport`.

`tools/nanochat doctor --json` emits one JSON object. The typed client parses
it. Both sides share the `_entry` table, so the layer has one code path.

When the process already runs inside a sandbox or a queued job, the layer must
not submit another job. `cli.py` reads `NANOCHAT_SANDBOX` and
`NANOCHAT_GPU_QUEUED`. This rule removed `launcher.py`.

## Checkpoint conversion

`nanochat_cpp/checkpoint.py` stays. It converts a reference `.pt` state
dictionary to the checkpoint container. It imports `torch` on use only. The
tool `tools/convert_checkpoint.py` stays. The compute API does not import it.

The container byte layout lives only in `src/data.cc` and the metadata block
only in `src/fields.cc` and `src/checkpoint_metadata.cc`. The module builds an
in-memory record list and hands it to the `nanochat_checkpoint_*` surface
(`include/nanochat/capi.h`). That surface owns the magic, the version, the
dtype codes, the attribute block, and the record framing. One call writes both
record lists, and one call reads them back. The module keeps the torch-side
work: the name remap, the path resolution, the optimizer reassembly, and the
dtype policy.

### The run metadata read

`read_metadata(path)` returns the run metadata block of the container as one
mapping. It calls `nanochat_checkpoint_metadata_read` and the flat getters
beside it, so the module holds no copy of the field order, the caps, or the
default values: the block has one decoder, in C. The keys are `METADATA_KEYS`,
in order: `format`, `schema`, `stage`, `step`, `world_size`, `precision`,
`config`, `tokenizer_id`, `git_revision`, `created_utc`, and `notes`. `config`
is a decoded `dict`, so a caller reads `metadata["config"]["num_layers"]`
without a second parser, and `stage` and `precision` are the names in
`CHECKPOINT_STAGES` and `CHECKPOINT_PRECISIONS`.

A version 0 file carries no metadata block, so it reports the defaults of
every key, taken from the C values rather than invented here.
`detect_format(path)` answers the one question the C surface does not: it
reads the header prefix (the magic and the version word) and returns
`"version-0"` or `"version-1"`. `parse_checkpoint` keeps its two-element
tuple, so `read_metadata` is additive and no existing caller changes
(`docs/checkpoint-format.md` sections 5.3 and 5.4 for the block itself).

## Removed files

This section is the historical migration record. The project removed the
listed files, and the migration is complete.

| Path | Action |
|---|---|
| `python/nanochat_cpp/base_train.py` | Remove. |
| `python/nanochat_cpp/base_eval.py` | Remove. |
| `python/nanochat_cpp/chat_eval.py` | Remove. |
| `python/nanochat_cpp/config.py` | Remove. `plan.py` replaces its math without torch. |
| `python/nanochat_cpp/launcher.py` | Remove. The orchestration layer replaces it. |
| `python/nanochat_cpp/selftest.py` | Remove. The `py_test` targets replace it. |
| `tools/nanochat_cpp` | Remove. |
| `tools/nanochat_cpp_selftest.sh` | Remove. A `py_test` target replaces it. |
| `docs/python-bridge.md` | Remove. This document replaces it. |
| `docs/python-api.md` | Remove. This document replaces it. |

## Documentation

This document must also carry the content that the removed documents hold
today. [sandbox rule](#sandbox-rule) carries the `nanochat_init` sandbox rule.
[kaggle delivery](#kaggle-delivery) carries the Kaggle install cell and the
library search order. A later edit adds the C ABI contract from
`python-api.md` [planning layer](#planning-layer).

Update these references.

| File | Change |
|---|---|
| `docs/README.md` | Replace the two Python rows with `python.md`. |
| `docs/eval.md` sections 4 and 5 | Point at the `ChatEvaluator` surface. |
| `docs/post-training.md` | Point at `python.md`. |
| `docs/parity.md` | Point at `python.md`. |
| `docs/testing.md` | Point at `python.md`. |
| `docs/performance.md` | Repoint the command examples. |
| `docs/baselines.json` | Repoint the recorded command. |
| `docs/data.md` | Repoint the command. |
| `README.md` | Replace the `tools/nanochat_cpp base_train` quickstart. |
| `tools/check_tokenizer_parity.py` | Point at `python.md`. |
| `tools/convert_checkpoint.py` | Point at `python.md`. |

## Migration

This section is the historical migration record. The steps are complete.

1. Add `nanochat_params` and `nanochat_params_get` to `include/nanochat/capi.h`.
   Add `CountParams` to `src/train.cc` and declare it in
   `include/nanochat/mfu.h` or a new harness header. Implement the wrapper in
   `bindings/nanochat_capi.cc`. Call it in `bindings/nanochat_capi_test.cc`,
   and declare it in `_core.py`.
2. Add `plan.py`, `tools/dump_model_fixtures.py plan`, `tests/data/plan_fixture.bin`,
   and `plan_test.py`.
3. Add `chat.py` and a fixture test.
4. Add `toolchain.py`, `_entry.py`, and `doctor --json`.
5. Write this document. Mark the two old documents as deprecated.
6. Remove the files in [removed files](#removed-files) and their build targets.
7. Delete the two old documents and fix the references in [documentation](#documentation).
8. Run `tools/nanochat check`.

Steps 1 to 4 add the replacement. Steps 6 and 7 remove the old surface.

## Tests

| Test | Task |
|---|---|
| `python/tests/plan_test.py` | `compute_plan` matches the reference fixture. |
| `python/tests/chat_test.py` | `ChatEvaluator` matches the committed chat fixture. |
| `python/tests/sft_data_test.py` | The SFT packer and the task mixture, with a fake tokenizer. |
| `python/tests/sft_test.py` | `sft.run` pins its argv, including `api.model_flags(config)`, with a fake toolchain. |
| `python/tests/rl_test.py` | The RL worker argv and the message protocol, including `warm_start` as the load path. |
| `python/tests/build_test.py` | `_build.stage_binary` over a fake tree, and the one `build_stages` command line. |
| `python/tests/pipeline_test.py` | The base, SFT, and RL chain over the `demo` profile: assertions A1 to A9 of `docs/post-training.md` [One chain on three hosts](post-training.md#one-chain-on-three-hosts), [Checkpoints and optimizer state](post-training.md#checkpoints-and-optimizer-state). |
| `python/tests/toolchain_test.py` | The argv for every command, against a fake entry script. |
| `python/tests/api_test.py` | The tokenizer handle guard, the two doors, and the closed-tokenizer error. |
| `python/tests/core_test.py` | Unchanged. |

### Coverage from the removed self-test

The change removes `selftest.py`. Assign each check to a target:

| Removed check | New target |
|---|---|
| Configuration math | `python/tests/plan_test.py` |
| `NCTOKEN1` reader | `python/tests/data_test.py` |
| Checkpoint name, dtype, container, and path | `python/tests/checkpoint_test.py` |
| `eval_fixture` wire format | `python/tests/eval_fixture_test.py` |
| `tasks` prompt and extraction | `python/tests/chat_test.py` |

Update `python/BUILD.bazel` `test_suite(name = "all")` and `tools/BUILD.bazel`
at when the targets land.

The `toolchain_test.py` target is hermetic. It needs no library, no Bazel, and
no GPU.

## The door for Python

Two doors exist. The compute path loads the shared library in process and calls
the C ABI. The orchestration path calls `tools/nanochat`, so it holds the process
seam. The reinforcement-learning path runs a message loop with the worker.

The C ABI is the long-term door. A server process is a serving framework, and it
stays a non-goal ([../README.md](../README.md#what-this-is-not)). A new Python
feature therefore chooses one of the two existing doors instead of adding a
third.

## Decisions

The design decisions are closed:

1. **The C interface scope.** Use the narrow call. `nanochat_params_get`
   returns the counts and `flops_per_token`. The policy constants stay in
   `plan.py`. Reason: only two functions need torch, and
   `EstimateFlopsPerToken` already exists in C.
2. **HumanEval.** Keep the lazy reference `execute_code`. Add the per-task
   isolation in [humanEval and failure isolation](#humaneval-and-failure-isolation).
3. **Ownership.** `CountParams` lands in harness-owned `src/train.cc`.
   `include/nanochat/*.h` and `capi.h` stay architect-owned.
4. **The parameter categories.** [parameter categories and parity fixture](#parameter-categories-and-parity-fixture) pins `total` and the category for
   every C++ name.

## The self-evolution loop (not implemented)

The loop accepts a goal, reasons with a checkpoint, acts on the tree, measures
the result, and asks for help when it is stuck. It records each help event,
trains on the record, and publishes a new checkpoint. Six jobs follow: accept
a goal; reason and act with a checkpoint; detect a stuck state; record every
transition as training data; train and evaluate a new checkpoint; publish and
fetch through the Hugging Face Hub.

**The layers.** Four layers sit above the L0 to L6 stack of
[architecture.md](architecture.md#the-level-stack), and they do not renumber
it. The top
layer is the human surface: goal intake, approvals, answers, and stop. Below it
is the loop: controller, stuck detector, and safety gate. Then come the
services: teacher gateway, trajectory store, dataset builder, checkpoint
registry, verifier, and code editor. The bottom of the four is the existing
toolchain and API. The dependencies point down.

**The principles.** The checkpoint is the substrate and the controller is only
process. The teacher is a scaffold that the trajectory dataset removes. A
human is the top tier. Every transition is data, a failed step and a human
correction included. Each resource has one writer, and a failed build discards
the edit. Every child job runs under `tools/nanochat`. The controller is the
one exception: it runs for hours and blocks on human input, so it sets
`NANOCHAT_SANDBOX_BACKEND=none` for itself.

| Role | Responsibility | Model |
|---|---|---|
| Controller | owns the loop and the state | deterministic code |
| Policy | reasons and proposes an action | `nanochat` checkpoint |
| Teacher | resolves a stuck step | external strong model |
| Human | sets the goal, approves, and answers | human |
| Verifier | scores an outcome | tests, evals, and rewards |
| Editor | writes code and fixes a build | policy or teacher |

The controller never generates text. It selects an action.

**The control loop.** One iteration is one step through `IDLE`, `PLAN`,
`REASON`, `ACT`, `OBSERVE`, `VERIFY`, `REFLECT`, and then one of `STUCK`,
`ESCALATE`, `WAIT_HUMAN`, `TRAIN`, `DEPLOY`, `DONE`, or `FAILED`. `ACT` runs
the action under the sandbox, `WAIT_HUMAN` blocks durably so that a restart
resumes the goal, and `TRAIN` unloads the reason model first. The controller
enforces a budget of tokens, teacher calls, GPU seconds, and wall clock at
each transition, and a spent budget parks the goal.

**The components.** The controller selects the state, enforces the budget,
calls the safety gate, and writes one trajectory record per transition. The
goal manager persists each goal with its budget and status. The policy has two
backends: `NanochatPolicy` loads a checkpoint through `api.py` on the local
GPU, and `TeacherPolicy` calls one configurable remote model. Either returns a
shell action, a code patch, a question, or a stop, and the executor runs it
through `toolchain.py`, never through Bazel or a binary directly. The stuck
detector fires on a repeated error, a flat verifier score, a step or budget
limit, no valid action, or a repeated action with no state change. The
escalation manager routes the event to the teacher, then to the human, and
blocks the goal durably. The trajectory store is an append-only JSON Lines log
with a SQLite index and a content hash per record, and the dataset builder
renders it with `chat.py` for the template and the loss mask and `sft_data.py`
for the mixture. The verifier treats a build or lint failure as a hard
failure, then scores the `tools/nanochat check` and `tasks.py` pass rates over
a pre-populated cache, so a scored goal needs no network. The code editor
applies a patch, builds and tests it, restores the previous revision on
failure, and records the failed patch as a negative sample. The lifecycle
manager owns the GPU tenure and frees the model with `nanochat_model_free`
before it releases the GPU. The registry holds the version graph, marks one
version current, and restores the parent when a metric does not improve. The
Hub transport publishes the container through the `hf` command line interface.
The safety gate checks every action against a short rule list and a small
denylist, and the observer writes one log line per step.

**The data model.** A trajectory record carries `id` (the content hash),
`goal_id`, `step`, `state` (the chat history and a bounded workspace digest),
`action`, `observation` (exit code, output, and duration), `score`, `stuck`,
the `intervention` or null, `policy`, `checkpoint`, `revision`, and `time`.
The data splits into a positive set, an intervention set of teacher or human
answers, which has the highest value, and a negative set for a later
preference method. A checkpoint version carries `version`, `parent`,
`revision`, `dataset` (the training-set hash), `metrics`, and `hub_path`.

**The teacher exit.** Each intervention is a labeled example, and each
training round distills the teacher into the checkpoint. The loop drops the
online teacher when a checkpoint stays within 5 percent of the teacher pass
rate over 20 consecutive held-out tasks with no escalation. The teacher
returns only for a new task type.

**GPU tenure.** There is one GPU, so the work is serial. Reasoning and
training both hold it, an evaluation holds it briefly, and a teacher call uses
only the network. The reason model and the training job therefore cannot share
the GPU, so the unload step is mandatory.

| Failure | Response |
|---|---|
| A build or a test fails | discard the patch, restore the revision, record a negative sample |
| Training diverges | restore the parent checkpoint |
| The Hub is down | continue with the local cache |
| The teacher returns garbage | retry once, then escalate to the human |
| The human does not answer | park the goal and keep the loop on other goals |
| The GPU is busy | wait in the queue |

**Safety.** The sandbox protects the host, not the goal, so a separate gate
applies. A code edit outside the owned directory, a Hub upload, and a Hub
delete each need human approval. The caps are 200k policy tokens, 10 teacher
calls, one GPU hour, and six hours of wall clock by default. One action writes
one immutable audit record. A stop file is checked at every transition, and
`SIGINT` stops a blocked controller.

**The layout.** One package `python/nanochat_cpp/evolve/` holds the modules
named above, plus one tool, `tools/evolve`. The state lives outside the tree
under `~/.cache/nanochat_cpp/evolve/`, and one goal is active at a time. The
system adds no C++ kernel and no public C function; it reuses `toolchain.py`,
`api.py`, `chat.py`, `sft.py`, `sft_data.py`, `rl.py`, `tasks.py`,
`checkpoint.py`, the C ABI in `include/nanochat/capi.h`, the `tools/nanochat`
entry point, and `notebooks/pi_agent.py`, which is the precedent for the
teacher path.

**The one open risk.** A weak verifier lets the loop drift, so keep held-out
tests against reward hacking. The other risks have a control in the table
above: the teacher spend has a hard cap, an unsafe edit has a rollback gate,
SFT keeps a mixed dataset and a regression suite, and the controller relies on
`nanochat.slice` for its host limit.
