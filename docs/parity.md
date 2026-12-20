# Reference parity: known differences from PyTorch nanochat

`nanochat.cpp` reimplements the architecture and training recipe of the
PyTorch reference (`scripts/base_train.py`, `nanochat/gpt.py`,
`nanochat/optim.py`, `nanochat/dataloader.py`). This document tracks every
known difference between the two. You can then attribute a divergence in a
loss curve, a metric, or a parameter quickly. It is the companion to
[testing.md](testing.md) (how the project gates parity) and
[python.md](python.md) (how the harness drives the reference).

Status values:

| Status | Meaning |
|---|---|
| `closed` | fixed; no remaining difference |
| `equivalent` | a different implementation of the same mathematics, up to floating-point order |
| `open` | a real behavioral difference that can change a loss curve or a metric |
| `out-of-scope` | intentionally not implemented on this host |

## Summary

| ID | Status | Area | Difference |
|---|---|---|---|
| D1 | `closed` | data pipeline | BOS-aligned best-fit packing matches the reference |
| D2 | `equivalent` | attention | fused RMSNorm→RoPE order vs RoPE→RMSNorm |
| D3 | `equivalent` | attention | cuBLAS GEMM + softmax kernels vs SDPA math backend |
| D4 | `equivalent` | initialization | custom xorshift RNG vs the PyTorch RNG |
| D5 | `equivalent` | optimizer | gradient norm computed for logging with `--clip 0` |
| D6 | `open` | scaling | host-reference data parallel is implemented; NCCL and the two-rank validation stay open |
| D7 | `out-of-scope` | runtime | no `torch.compile`; the reference disables it where Triton is missing |
| D8 | `equivalent` | harness | no batch prefetch overlap during backward |
| D9 | `closed` | optimizer | C++ schedule warmdown count matches Python's `round` (half to even) |
| E1 | `open` | evaluation | sampled modes use the C++ RNG, not torch, and derive the stream per row, per prompt, and per step; greedy is bit-identical |
| E3 | `equivalent` | evaluation | reference checkpoints converted torch -> the checkpoint container |
| E4 | `equivalent` | evaluation | CORE and chat scoring use the C++ forward with reference task logic |
| E5 | `out-of-scope` | evaluation | no distributed evaluation |
| P1 | `closed` | post-training | the RL streaming rollout decodes python blocks, evaluates the calculator, and forces the output tokens through the KV cache |
| P2 | `open` | post-training | the file-driven `rl_step` subcommand makes the rollouts lag one optimizer step |
| P3 | `equivalent` | post-training | SFT starts from a converted reference base checkpoint |
| P4 | `closed` | post-training | SFT data: the render ids, the mask, the mixture order, and the packed rows match the reference |
| P5 | `equivalent` | post-training | SFT arithmetic: the loss, gradient, and optimizer trajectory match on the CPU backend, in the floating-point-order sense |
| P6 | `equivalent` | post-training | SFT loop: the driver gate passes at T0 on the CPU backend, and the progress schedule, the rate, and the momentum it computes are pinned |
| P7 | `open` | post-training | SFT validation: the packed bits-per-byte is pinned, and the driver gate reproduces it; ChatCORE is not measured |
| T1 | `equivalent` | tokenizer | native byte pair encoding trainer and encoder vs `rustbpe` + `tiktoken` |
| T2 | `equivalent` | tokenizer | portable `NCTOKEN1` artifact and `int64` pair counts vs the reference pickle and `int32` |
| T3 | `open` | tokenizer | stream decode buffers an incomplete UTF-8 suffix instead of one U+FFFD per token |

## How the project verifies parity

Two data fixtures pin the model and optimizer against the reference:

- `tests/data/models/nanochat-default/debug_state.bin` (forward, backward, and
  a few optimizer steps) via `tools/dump_fixtures.py oracle`.
- `tests/data/models/nanochat-default/train_parity.bin` (a full training
  trajectory: initial parameters, the exact token/target batch at every step,
  and the per-step loss, gradient norm, and parameter norms) via
  `tools/dump_fixtures.py train`.

Both fixtures **share the initial parameters and the exact batches** with the
C++ side. They isolate the model, backward pass, optimizer, and schedules from
the data pipeline. That is deliberate: it means a failure points at the
graph, and it also means D1 is *not* covered by these gates.

```bash
tools/nanochat test //tests:oracle_test //tests:train_parity_test
tools/nanochat test --gpu //tests:oracle_cuda_test //tests:train_parity_cuda_test
```

A third fixture pins the tokenizer. `tests/data/tokenizer_fixture.bin` records
the reference merges, token bytes, split cases, encode cases, and decode cases
from `tools/dump_fixtures.py tokenizer`. The two C++ tests match it on the CPU
and never import Python:

```bash
tools/nanochat test //src/tokenizer:tokenizer_parity_test \
    //src/tokenizer:bpe_trainer_test
```

Five more fixtures pin the supervised-fine-tuning path. One generator run
writes them, and `tests/data/sft_fixtures.txt` records what each file holds:
`tests/data/sft_pack_fixture.bin` (the conversations, the reference render,
the transcribed packer, the mixture order, and the fixture tokenizer),
`tests/data/sft_step_fixture.bin` (an eight-step reference trajectory),
`tests/data/sft_rows_fixture.nchsft` (the packed row shard),
`tests/data/sft_base_fixture.ckpt` (the reference parameters and moments at
step 0), and `tests/data/sft_loop_fixture.bin` (the progress stream and the
loss curve of the same eight steps). The gates are:

```bash
tools/nanochat test //python:sft_data_parity_test //tests:sft_fixture_load_test \
    //tests:sft_step_parity_test //tests:sft_loop_parity_test \
    //tests:sft_parity_test
```

The line is the T0 loop, and it needs no GPU, no torch, and no reference
checkout. `//tests:sft_parity_test` is the whole-driver gate: it runs the real
binary on the CPU reference backend and compares the lines it printed.

## The staged numeric-trace contract (Path A)

[testing.md](testing.md) defines the staged precision
contract of the numeric integration test. That document calls the design Path
A. `//tests:numerics_trace_test` gates the contract against one committed
fixture, `tests/data/models/nanochat-default/numerics_golden_10l.bin`, and its
CPU leg runs the same target under `--config=sim`. The trace's device leg is retired: the pointwise
floor of `include/nanochat/pointwise_class.h` ends a run whose narrowest
pointwise pass moves less than one launch of traffic, and this trace is pinned
to the shape of the fixture, so a device run would need a new golden.
`docs/testing.md` [The numerics integration
test](testing.md#the-numerics-integration-test), [Commands and wall-clock
budget](testing.md#commands-and-wall-clock-budget) states it.

The fixture holds four classes of record. The discrete classes are the exact
class (configuration, inputs, token ids, masks, and valid-target counts) and the
near-tie class (greedy identifiers and argmax). The bounded-mean class is the
training loss of each step, the evaluation bits per byte, the SFT loss, and the
RL loss, and each compares through one relative bound. The fixture carries one
section per precision, and each build compares its own section. The gate
applies the plan as follows:

1. Every leg compares the discrete classes byte for byte, and the near-tie
   class through the tie rule.
2. The GPU leg repeats across two runs and compares the discrete records again,
   because the atomic scatter-adds make the byte order a non-contract.
3. The bounded-mean class is the one place the fixture carries a bound, and
   `tests/numerics_trace.h` states it per record.
4. Every other floating-point contract is a per-stage parity test of
   [testing.md](testing.md), each with one bound and one fixture.
5. Every reported margin must clear the tie rule of [`tests/data/sft_loop_fixture.bin`](#testsdatasft_loop_fixturebin), or the run
   fails and says the fixture is not usable for that section.

The contract does not cover the SFT loop or the RL loop. It covers the SFT
arithmetic and the RL arithmetic only, and it covers them in the parity tests.
The trace records the SFT valid-target and zero-weight counts and the RL
rollout identifiers and valid-target count. The SFT loss and gradient norm,
and the RL reward, advantage, and objective, are floating-point results, so
`//tests:sft_step_parity_test` and `//tests:rl_parity_test` own them. That is
the `P5` evidence.

## Open differences

### D1 — Data loader packing and ordering

**Status:** `closed`. The document-mode `DataLoader` in `src/data/data.cc`
implements the reference packing. `//tests:loader_parity_test` pins the C++
rows against the reference rows on a fixed corpus.

**Reference** (`nanochat/dataloader.py`,
`tokenizing_distributed_data_loader_with_state_bos_bestfit`):

- BOS-aligned best-fit packing: every row starts with BOS; the packer places
  documents largest-first; when nothing fits, the packer crops the shortest
  buffered document to fill the row exactly. Row capacity is `T + 1`, so
  `inputs = row[:-1]` and `targets = row[1:]` are independent per row.
- The loader iterates documents sequentially over parquet row groups, shards
  them across ranks, and cycles epochs.
- Cropping discards roughly 35% of tokens at `T = 2048` (higher at shorter
  `T`), so the loader consumes more unique documents per step.

**nanochat.cpp** (`src/data/data.cc`, `DataLoader`):

- `DataLoader` reads raw documents from a `DocumentSource` and tokenizes them
  with the reference encoder ([data.md](data.md)).
- A producer thread refills a document buffer to `document_buffer`, the
  consumer picks the largest document that fits, and crops the shortest
  document when none fits. Row capacity is `T + 1`.
- The loader iterates documents sequentially over parquet row groups. `Reset`
  re-opens the source, so a training run cycles epochs.

**Impact:** none. The packing is the reference packing.

**Evidence:** `//tests:loader_parity_test` compares the C++ rows to a fixture
that `tools/dump_fixtures.py loader` produced from the reference loader. The
fixture shares the documents, the tokenizer, the buffer size, and the source
batch size with the C++ side.

### E1 — Sampled evaluation RNG

**Status:** `open`. Evaluation runs its generative modes through the C++
`GenerateBatch` primitive ([eval.md](eval.md) [samples](eval.md#samples),
[generative (GSM8K, HumanEval)](eval.md#generative-gsm8k-humaneval)), so they
draw from the xorshift64\* source tracked in D4 rather than from the PyTorch
global RNG the reference uses.

Greedy decoding is bit-identical: it is an argmax with no random
draw, and the generation parity fixture
(`tests/data/models/nanochat-default/generate_parity.bin`,
`//tests:generate_parity_test`) pins it on the CPU and CUDA backends. The
sampled paths are:

- The base-eval sample mode: the unconditioned prompts at temperature 1.0 with
  `num_samples = 8` (the conditioned prompts stay greedy).
- The `ChatEvaluator` generative tasks (GSM8K, HumanEval): the configured
  temperature, top-k, and sample count.

**Impact:** the sampled text differs from the reference, so GSM8K and
HumanEval pass rates and sample outputs are not run-for-run comparable. The
deterministic metrics (bpb, CORE, categorical chat) stay unaffected.

Rollout decode now draws a token on the device through `SampleTokens`
(`include/nanochat/kernels.h`, seam 10). The host computes one uniform quantile
per row from the same seed mix, so a seed reproduces the same tokens on one
backend. The device reduction order differs from the host sampler, so the same
seed can select a different token on the CPU reference and on CUDA. Greedy
decoding remains exact, and no committed fixture pins a sampled token stream.

The sampled stream is derived per row, per prompt, and per step:
`GenerateBatch` mixes the row index and the decode step into the seed before
each decode call, and `GenerateMultiPrompt` mixes the prompt index, so row `r`
of a batch draws the same quantile as row `r` of a one-row run at that seed
and no two rows draw the same one. Every recorded sampled evaluation number
therefore moved once, at that change.

No fixture moved with it.
`tests/data/models/nanochat-default/generate_parity.bin` records greedy output
at temperature 0, which draws no random value, and
`tests/data/models/nanochat-default/rl_parity.bin` replays recorded rows instead
of generating them, so `//tests:generate_parity_test` and
`//tests:rl_parity_test` hold the same bytes they held before the seed mix
landed.

**Evidence:** the generation parity fixture covers greedy decoding only. The
sampled outputs depend on the torch RNG state, so there is no committed
fixture for them. The T2 chat evaluation gate compares per-task accuracy on a
fixed subset, not the sampled text.

**Fix direction:** none required for parity of the deterministic metrics.
Reproducing the reference sampled text exactly would mean reimplementing the
PyTorch RNG and its state layout, which is not worth it. Treat sampled metrics
as nanochat.cpp's own seeded distribution.

### P1 — Calculator tool

**Status:** `closed`. The reference `scripts/chat_rl.py` runs a calculator tool
inside the generation loop. The nanochat.cpp RL bridge now uses the streaming
worker protocol: the worker emits one token column at a time, the Python
bridge decodes a python block between `<|python_start|>` and `<|python_end|>`,
evaluates the expression with `nanochat_cpp.chat.use_calculator`, and sends
the next forced id per row. The worker feeds each forced id through its KV
cache with mask 0, the same way `GenerateBatchWithHook` does. The reward still
reads the final `####` answer.

**Impact:** the RL rollout matches the reference calculator behavior. The
model no longer samples its own python output.

**Evidence:** `//python:rl_test` covers the stream protocol and a forced
calculator result; `//python:rl_emulated_test` drives the real worker through
the streaming path on the selected backend.

**Fix direction:** complete. The remaining post-training parity item is P2.

### P2 — File-driven RL step

**Status:** `open`. The reference `scripts/chat_rl.py` generates a rollout
with the current weights, computes the reward, and steps the optimizer in one
process. The nanochat.cpp correctness gate is the file-driven `rl_step`
subcommand, which consumes a fixture. The run reads a recorded rollout and a
recorded advantage, so the rollout lags the optimizer by one step. The
persistent worker removes the lag.

**Impact:** the RL trajectory can differ from the reference. The policy that
produced the rollout is one step behind the policy that takes the update.

**Evidence:** the RL parity fixture is the gate: `//tests:rl_parity_test`
drives `rl_parity.bin` through the `rl_step` subcommand
([post-training.md](post-training.md#orchestration-and-the-sandbox)).

**Fix direction:** the persistent worker in `post-training.md` [orchestration
and the sandbox](post-training.md#orchestration-and-the-sandbox). The worker
holds the model and the optimizer and exchanges rollout and advantage messages
with the bridge over pipes.

### T3 — Stream decode of an incomplete UTF-8 sequence

**Status:** `open`. `tiktoken` decodes each token by itself. A token that
holds a partial UTF-8 sequence becomes one replacement character, U+FFFD, and
the next token cannot repair it. nanochat.cpp's `Tokenizer::Decode` copies
that behavior exactly, so a per-token consumer is bit-identical.

The generation path uses `TokenStreamDecoder` instead. `Push` holds an
incomplete UTF-8 suffix until the next token completes it. `Flush` emits the
held bytes with replacement at the end of a row. The 32768 vocabulary has 74
merges with this property, for example the two bytes `\xe2\x80`.

**Impact:** the streamed text of a sampled row can differ from the reference
text when a row ends in the middle of a UTF-8 sequence. The deterministic
metrics are unaffected: bits-per-byte tokenizes the bytes, and CORE and
categorical chat scoring use token ids and logits. The sampled text is not a
committed metric, the same position as E1.

**Evidence:** `//src/tokenizer:tokenizer_parity_test` covers both modes. It
checks `Decode` per token against the reference and checks that `Push` repairs
a split sequence. The generate parity fixture is greedy and token-level, so it
does not compare decoded text.

**Fix direction:** none required. Exact stream parity would mean re-emitting
the stray U+FFFD for every partial token. The buffer is the documented local
choice (`docs/data.md` [streaming decode](data.md#streaming-decode)). A
consumer that needs exact reference text calls `Decode` per token.

## Equivalent differences

### D2 — QK-norm and RoPE order

The reference applies RoPE, then RMSNorm over `head_dim`, then a `1.2` scale
(`CausalSelfAttention.forward`). nanochat.cpp fuses the three as
RMSNorm→RoPE→scale in `QkPrepForward` (`src/graph/ops.cc`,
`backends/cuda/kernels/qk_prep.cu`). The two orders are mathematically
identical: RoPE is an orthogonal rotation within `head_dim` and RMSNorm is a
scalar rescale, so `RMSNorm(R x) = R · RMSNorm(x)`. Only floating-point
rounding differs; see [kernels.md](kernels.md).

### D3 — Attention backend

The reference uses the SDPA math backend whenever Flash Attention 3 is
unavailable (`nanochat/flash_attention.py` falls back from it, because Flash
Attention 3 needs SM 80+). nanochat.cpp computes
the scores, the probability-value product, and every backward product as
batched cuBLAS GEMMs, with the softmax and its gradient as custom row kernels
(`backends/cuda/kernels/attention.cu`). Both compute the same causal,
optionally sliding-window, grouped-query softmax attention with the same mask
and the same statistics contract; only the summation order differs. See
[profiling.md](profiling.md).

### D4 — Initialization RNG

The reference initializes with PyTorch's global RNG; nanochat.cpp uses a
xorshift64\* source in `src/graph/model.cc` (`InitWeights`).

The **distributions** are identical (verified against `GPT.init_weights`). The
values are `wte` normal std 0.8, `lm_head`
normal std 0.001, attention projections uniform with standard deviation
`1/sqrt(hidden)`, `c_proj` zero, and `mlp.c_fc` at 0.4× that scale. The
scalar, smear-gate, value-embedding, and value-gate initializations all match.
The
**concrete values** differ, so the same seed does not reproduce the reference
weights; the parity fixtures sidestep this by sharing the initial parameters.

### D5 — Gradient norm during the optimizer step

The reference does no gradient clipping in `scripts/base_train.py` and does
not compute a norm. nanochat.cpp's optimizer computes a global norm every step
(`kernels::GradNorm` with `clip = 0`) so the logger can report it. This is
numerically the identity (the clip scale is 1) and does not change the update;
it does add one device-to-host synchronization per step. It is not a
training-math difference.

### D8 — Batch prefetch overlap

The reference prefetches the next batch while the GPU runs the backward pass
(`x, y, ... = next(train_loader)` inside the accumulation loop). nanochat.cpp
loads the next batch at the top of the next step. This is a throughput
difference only; the sequence of batches presented to the model is the same.

### D9 — Warmdown iteration count rounding

**Status:** `closed`. The reference `scripts/base_train.py` computes the
warmdown length with Python's `round`. Python rounds half to even, so
`round(2.5)` is 2. `Scheduler::WarmdownIters()` in `src/optim/optim.cc` used
`std::lround`, which rounds half away from zero, so `std::lround(2.5)` is 3.
The two forms differ only when `warmdown_ratio * num_iterations` is exactly a
half-integer.

A 5-step `tools/dump_fixtures.py train` run at the
[`tests/data/sft_step_fixture.bin`](#testsdatasft_step_fixturebin) shape uses
the default ratio `0.5`, so the product is `2.5`. The C++ warmdown then
started one step early and changed the learning rate and the Muon momentum at
the last two steps. The loss error was `0.146` and the parameter L2 error was
`0.372` against the PyTorch reference. The fixture is not committed;
regenerate it with `tools/dump_fixtures.py train --steps 5`.

`WarmdownIters()` now uses `std::nearbyint` under the default `FE_TONEAREST`
mode, and it evaluates the product in `double`. This matches Python's `round`.
The regression test is `TestWarmdownRounding` in `src/optim/optim_test.cc`.
Evidence: `//tests:train_parity` at the
[`tests/data/sft_step_fixture.bin`](#testsdatasft_step_fixturebin) shape
passes with a loss error of `9.54e-07`.

### E3 — Reference checkpoint conversion

The reference saves checkpoints as torch `.pt` state dictionaries; the C++
runtime loads only the checkpoint container. `tools/convert_checkpoint.py` and
`python/nanochat_cpp/checkpoint.py` remap the reference parameter names and
apply the dtype policy, so `EvalBpb` and `nanochat_cli score` can load a
released base
or SFT checkpoint. The conversion re-lays the reference weight values into the
container without recomputing them, so the model being evaluated is the
reference model. The only arithmetic difference is the forward-pass rounding
already tracked in D2 and D3; see [eval.md](eval.md) [Checkpoints and the
tokenizer](eval.md#checkpoints-and-the-tokenizer). A converted `d8` checkpoint
reproduces the reference bits-per-byte within the T2 tolerance.

### E4 — CORE and chat scoring

The reference computes CORE (`nanochat.core_eval`) and categorical chat
scoring with the torch forward and keeps every task decision in Python.
nanochat.cpp runs one `ForwardLoss` over a padded batch in `nanochat_cli
score` (`ScoreBatch`) and returns per-position NLL, argmax, and focused
logits.

The bridge reproduces the reference task logic unchanged. The logic includes
the `random.Random(1337)` and `random.Random(1234 + idx)` few-shot sampling,
the jinja rendering and candidate spans, the lowest-mean-NLL argmin and
exact-argmax match, the `(accuracy - 0.01 * baseline) / (1 - 0.01 * baseline)`
centering, and the ChatCORE mean.

Only the forward arithmetic differs, in the same floating-point-order sense as
D2 and D3; each decision is the same function of the logits. See
[eval.md](eval.md) [CORE](eval.md#core) and [pinned
settings](#pinned-settings).

### P3 — SFT base checkpoint provenance

The reference `scripts/chat_sft.py` loads its base model from the reference
`base_checkpoints` directory. A reference-comparable nanochat.cpp SFT run
loads the same base model through the conversion in E3. The conversion re-lays
the reference weights without recomputation, so the SFT start is the reference
start. The optimizer-state section carries the reference moments, so the SFT
warm-start uses the same starting state. The C++ `nanochat_cli train` can also
pretrain a native base checkpoint, and that path is not the parity
prerequisite.

**Impact:** none. The SFT start is the reference start.

**Evidence:** E3 and `//src/optim:optimizer_state_test`. The SFT loop is in the tree
(`src/harness/sft_command.cc`, `post-training.md` [SFT](post-training.md#sft)), and
`P5` pins the warm start against the reference.

### P4 — SFT data parity

**Status:** `closed`. The reference renders each conversation, builds a mask,
and packs the resulting token ids. The packer does best-fit packing with BOS
padding. Every supervised position carries mask 1 and every other position
carries mask 0.

nanochat.cpp owns the same pieces in `python/nanochat_cpp/chat.py` and
`python/nanochat_cpp/sft_data.py`. The gate compares them with the reference
output and every recorded value matches: the renderer produces the same ids
and the same mask for all eight conversations of the fixture, `pack_rows`
makes the same largest-fit choice, the same BOS padding, and the same `-1`
targets, and `TaskMixture` produces the same seed-42 order for the training
set and for the validation set, including the two `stop` values.

**Impact:** none. The rows nanochat.cpp trains on are the reference rows.

**Evidence:** `//python:sft_data_parity_test`, the R1 gate, at T0 CPU, against
`tests/data/sft_pack_fixture.bin`. It loads the fixture, builds a tokenizer
from the `pieces` table alone, and compares the render, the pack, and the two
mixtures. The recorded run passed its nine cases.
`tests/data/sft_fixtures.txt` holds the record layout, the pinned settings,
and the file digest.

**Limit:** the committed mixture order is the synthetic five-task set of the
fixture, not the real hub order. The first risk below says how to verify the
real one.

### P5 — SFT arithmetic parity

**Status:** `equivalent`. Run R2 compares the SFT loss, gradient norm, and
parameter L2 after eight optimizer steps. It uses the reference base
parameters and moments, the packed rows, the pinned optimizer settings, and
the warm start. The C++ path computes the same function in a different
floating-point order, which is the same class as `D2` and `D3`.

The bounds are wider than the pretraining trajectory, and the reason is one
pinned setting: `adam_eps = 1e-10`. It divides a near-zero gradient's moment
by `sqrt(v) + 1e-10`, so the last bits of a gradient that the two sides
accumulate in a different order become a full-size step. The measured maxima
of the recorded run are `9.05e-4` for the loss, `8.4e-3` for the gradient
norm, `1.56e-1` absolute for the parameter L2 (`1.3e-3` relative on a norm of
`1.25e2`), and `5.96e-8` for the schedule. A wrong rate, a wrong epsilon, or a
wrong parameter grouping moves the total parameter L2 by percent, and the same
trajectory at `adam_eps = 1e-4` misses the first step by 5 percent.

**Impact:** none for the CPU backend. A few scalar parameters do differ by
percent-scale relative norms (`x0_lambdas`, `backout_lambda`), because the
reference gradient of those parameters is itself roundoff at this scale. The
bound is the total parameter L2, and the per-parameter norms are diagnostics.
See [testing.md](testing.md) for the table.

**Evidence:** `//tests:sft_step_parity_test` at T0 CPU, the R2 gate, against
`tests/data/sft_step_fixture.bin` and `tests/data/sft_base_fixture.ckpt`. The
recorded run passed. The T1 leg is `//tests:sft_step_parity_gpu_test` and the
T2 leg is `//tests:sft_step_parity`; neither has run on this host, so this row
claims the CPU backend only.

### P6 — SFT loop parity

**Status:** `equivalent`. Run R3 compares the full loss curve and the
checkpoints of the driver against the reference loop. The driver now has what it
needs: the native packed-row reader, `nanochat_cli sft` with a progress schedule
and a warm start, the accumulation of [data and shape](#data-and-shape), and the
evaluation cadence of [evaluation](#evaluation).

What is pinned: the progress stream, the rate multiplier, the Muon momentum, the
epoch counter, and the shape of the loss curve. The gate that runs the real
driver is `//tests:sft_parity_test`, and it runs at T0 on the CPU reference
backend.

**Impact:** an untested driver can apply the right schedule to the wrong step,
epoch, or accumulation count, and the loss curve then diverges from the
reference while every schedule value still matches.

**Evidence:** `//tests:sft_parity_test` passed at T0 against the loop fixture,
with measured maxima of `1.03e-3` for the loss, `3.58e-7` for the schedule,
`1.48e-4` for the bits-per-byte, and `1.51e-1` absolute for the final parameter
L2. `//tests:sft_loop_parity_test` at T0 (the R3 schedule half) passed against
`tests/data/sft_loop_fixture.bin`; the maximum schedule difference is `5.96e-08`.
`tests/data/sft_fixtures.txt` [pinned settings](#pinned-settings) records the
trace both compare against.

**Remaining gap:** the progress tail beyond the eight pinned steps, and the
phase G comparison of [parity.md](parity.md).

### P7 — SFT validation parity

**Status:** `open`. Run R4 compares bits-per-byte and ChatCORE on the packed
validation rows at the evaluation cadence.

Bits-per-byte is pinned. `EvaluatePackedRows` sums `mean_loss * valid_targets`
nats and divides by `ln(2) * total_target_bytes`, and the loop fixture records
the reference value (`0.542344` over the four rows).
`//tests:sft_loop_parity_test` reproduces it from the recorded token-byte
table and the shard.

ChatCORE is not measured by any fixture. The loop fixture carries the sentinel
`-1` at `chatcore/8`, and `config/chatcore_measured` is `0`. The reason is
that ChatCORE needs the chat bundle, a trained tokenizer, and the downloaded
task sets, none of which belong in a hermetic T0 fixture. Only the phase G run
can produce the value, and that run has not happened.

**Impact:** the training loss and the bits-per-byte can be right while the
ChatCORE path is wrong, which is the metric the reference reports.

**Evidence:** the packed bits-per-byte path is pinned at T0 by
`//tests:sft_loop_parity_test` and by `//src/harness:eval_test`. ChatCORE has no SFT
evidence; the chat scoring code itself is `E4`.

**Missing run:** the phase G comparison at T2, which must record the
bits-per-byte and the ChatCORE value of the same run as the driver.

### What the SFT rows do not cover

These are the risks [parity.md](parity.md) records,
next to the rows they qualify.

- **The real hub mixture order.** `P4` is closed against the synthetic
  five-task order of the fixture, not against the hub order. Verify the real
  order once by hand with `python3 tools/dump_fixtures.py sft --real-mixture`,
  which needs a network download and a pinned `datasets` version. It is not
  part of any gate.
- **Tokenizer drift.** A new tokenizer artifact changes the ids and the fixture
  digest, so `P4` and every later row read stale bytes. Regenerate the pack
  fixture, then the step and loop fixtures, in the same change.
- **The progress tail beyond eight steps.** `P6` pins eight steps, and the
  driver follows the running maximum of the progress. A longer run can still
  differ at the tail of the decay. A longer fixture, or the phase G run, is the
  check.
- **The validation-length restart rule.** The evaluator reads one pass and
  requires `eval_steps * device_batch <= validation rows`. [evaluation](#evaluation) of the
  plan forbids the condition for the pinned run; a new shard size needs its own
  pin.
- **GPU budget.** `P5` has a T1 leg, and `P7` needs the T2 run for ChatCORE.
  Schedule them at a wave boundary, not for every commit.
- **The base fixture's metadata block.** `tests/data/sft_base_fixture.ckpt`
  records the container writer's default run config (12 layers) while its
  tensors are the two-layer fixture model, so `Checkpointer::LoadModel` refuses
  it as a direct warm start. `//tests:sft_parity_test` restates the header with
  the shape the tensors have, in its own temporary directory. The two real
  fixes are a fixture that records the tiny config, or a warm-start load that
  skips the recorded-config check.

### T1 — Native tokenizer reimplementation

The reference trains the vocabulary with `rustbpe`. It encodes and decodes
with `tiktoken`. nanochat.cpp reimplements both in C++:
`src/tokenizer/bpe_trainer.cc`, `src/tokenizer/split_pattern.cc`, and
`src/tokenizer/tokenizer.cc`. The two implementations are the same function.

The trainer pops the same pair: the largest count first, the smallest pair on
a tie, and the left id before the right id. The merge index gives the same
token id. The encoder merges the lowest-rank pair. The Unicode tables use
Unicode 16.0.0, the version inside `tiktoken`.

The reference fixture pins the merges rank by rank, the token bytes, the split
cases, the encode cases, and the decode cases. The CPU tests
`//src/tokenizer:tokenizer_parity_test` and `//src/tokenizer:bpe_trainer_test`
match the fixture. The port is equivalent, not merely close.

### T2 — Portable artifact and wider pair counts

The reference saves the tokenizer as a `pickle` plus a `torch` byte-length
tensor. nanochat.cpp defines the little-endian `NCTOKEN1` container
([data.md](data.md) [Artifact format](data.md#artifact-format)). The artifact
needs neither `tiktoken` nor `torch` to load.

The byte content is the same. The loader derives the token bytes from the
ordered merge pairs. The native trainer writes the pairs in the reference rank
order.

The trainer counts pairs with `int64` instead of the reference `int32`. The
wider type changes no result below the `int32` limit. The fixture-scale
corpora stay far below it. This is a container and integer-width difference
only.

### D6 — Distributed data parallel training

**Status:** `open`. The reference shards documents by rank, reduces the
gradients with an all-reduce, and makes the ranks agree on `inf` and `nan`
handling. `nanochat.cpp` runs one process, and the tree trains on one device
group, so data parallel training is in scope. The design is in
[distributed.md](distributed.md).

The tree implements the C++ host reference and the harness integration for
architecture support. The model's loss is a mean, so the harness scales each
local backward pass by `1 / world_size` and the all-reduce sums the result.
The global gradient becomes the mean over the global batch, which matches the
one-rank update.

One difference stays open. `nanochat.cpp` shards documents by a stride, where
[the data sharding of distributed.md](distributed.md#data-sharding) states how
the reference splits its batch. The stride re-partitions the same document
pool, so a two-rank run and a one-rank run do not produce the same tokens in
one step. The CPU gate pins the mean
scale and the equality of the two ranks. The validation-loss equality needs
the P3 and P4 work.

The NCCL path and the Kaggle notebook stay in P3. A resumed run restarts the
epoch until the checkpoint stores the document index (P4).

## Out of scope

### D7 — `torch.compile`

The reference compiles the model and the fused optimizer steps. Where Triton
is missing the project disables it (`TORCH_COMPILE_DISABLE=1`; Triton needs
SM 70+). On a GPU that runs it, it would fuse elementwise work and change host
dispatch cost, not the mathematics, so it is not a parity item here.

### E5 — Distributed evaluation

The reference shards evaluation across ranks (each rank scores a slice of the
token shard or the task set) and reduces the metric. nanochat.cpp evaluates in
a single process, so one device bounds the evaluated token count and the task
count. This is the evaluation-side counterpart of D6 and is out of scope for
the single-GPU target.

## Adding a difference

When you find a divergence, add a row to the summary table and a section with:
the reference location, the nanochat.cpp location, the observed impact, the
evidence (which gate does or does not cover it), and the fix direction. Prefer
`equivalent` only when the two forms are provably the same function; otherwise
mark it `open` until measured.

---

## Supervised fine-tuning reference parity


### What the label requires

This document defines a parity claim. Three items are necessary:

1. A row in the parity table with a status. The status is `closed`,
   `equivalent`, `open`, or `out-of-scope`.
2. A committed fixture that the PyTorch reference produced.
3. A gate that compares one backend against that fixture
   ([testing.md](testing.md)).

The post-training rows are `P4` to `P7`. They cover the SFT data, the SFT
arithmetic, the SFT loop, and the SFT validation. No other row covers those
items.

`//tests:numerics_trace_test` is a cross-target regression guard on the exact
class: configuration, inputs, token ids, masks, greedy identifiers, argmax,
and valid-target counts. Its fixture comes from the C++ emitter, not from
torch. It records no floating-point result, so it gives no reference evidence
for SFT arithmetic. That evidence is `//tests:sft_step_parity_test`.

### The four rungs

| Rung | Claim | Requires | Closeable before the reader and `nanochat_cli sft`? |
|---|---|---|---|
| R1 | SFT data parity. The renderer and the packer match the reference byte for byte. | Reference ids, masks, packed rows, and mixture order. | Yes |
| R2 | SFT arithmetic parity. Loss, gradient, and an N-step optimizer trajectory match. | The embedded base parameters and moments, the packed rows, the optimizer configuration, and the warm start. | Yes |
| R3 | SFT loop parity. Loss curve and checkpoints match. | The native packed-row reader, `nanochat_cli sft`, the progress schedule, and the warm start. | No |
| R4 | SFT validation parity. Bits-per-byte and ChatCORE match. | The packed validation rows, the evaluation cadence, and the chat task logic. | No |

Do not put one label on the whole path before R4. Add one parity row per rung.
The map is one to one: `P4` is R1, `P5` is R2, `P6` is R3, and `P7` is R4.

One dependency order applies. R2 consumes the packed rows that R1 produces.
The warm start leans on entry `P3` and on `LoadOptimizerState`
(`src/optim/optim.cc`). No dependency forces R3 work earlier.

### Pinned settings

The fixture and the loop share these values.

#### Data and shape

- The training mixture: SmolTalk train, MMLU `auxiliary_train` times 3, GSM8K
  `main` train times 4.
- The validation mixture: SmolTalk test, MMLU test with `stop=5200`, GSM8K
  test with `stop=420`.
- The renderer truncates each conversation to 2048 tokens. The reference calls
  `render_conversation` with the default, and `scripts/chat_sft.py` never
  overrides it.
- The packer buffer holds 100 conversations. It refills the buffer before
  each largest-fit search.
- The packer searches the buffer for the largest conversation that fits the
  row. It pads the remainder with BOS tokens when none fits.
- The row capacity is `max_seq_len + 1`. The inputs are the first
  `max_seq_len` positions. The targets are the last `max_seq_len` positions.
- A masked target and a padding target are `-1`.
- The cursor advances by `world_size`, and it wraps with an epoch increment.
  The packer skips a conversation longer than one row at fetch time.
- The stream ends after the batch in which `consumed >= len(conversations)`.
  This is the reference `last_step`. One list of conversations yields about
  one epoch of rows.
- The inherited shape: `max_seq_len`, `device_batch_size`, and
  `total_batch_size` from the base checkpoint.
- The gradient accumulation:
  `total_batch_size / (device_batch_size * max_seq_len * world_size)`.
- The precision: fp32 for the T0 and T1 gates, the build precision for T2.

#### Schedule and rates

- The initial learning-rate fraction: 0.8. Apply it to every group.
- The warmup ratio: 0. The warmdown ratio: 0.5. The final rate fraction: 0.
- The learning rate follows D1 and the reference progress value. The loop takes
  the running maximum of `approx_progress`.
- The Muon momentum: 0.85 to 0.95 over 300 steps, then hold at 0.95.
- The rate scale for the AdamW groups: `(hidden_dim / 768) ** -0.5`.
- The gradient clip: 0.
- The per-group settings, before `init_lr_frac`:

| Group | Rate | Betas | Weight decay |
|---|---|---|---|
| unembedding | 0.004 × scale | (0.8, 0.96) | 0.01 |
| embedding | 0.3 × scale | (0.8, 0.995) | 0.001 |
| value embeddings | 0.15 × scale | (0.8, 0.995) | 0.01 |
| residual lambdas | 0.005 | (0.8, 0.95) | 0.05 |
| x0 lambdas | 0.5 | (0.96, 0.95) | 0.0 |
| smear and backout | 0.2 | (0.8, 0.95) | 0.0 |
| Muon matrices | 0.02 | beta2 0.9, ns_steps 5 | 0.0 |

- The `eps` is `1e-10` for every AdamW group. The `scale` column is the
  `hidden_dim` scale of the third bullet.

#### Warm start and checkpoint

- The warm start follows D5: weights and moments, fresh rates, step 0.
- The checkpoint path is `chatsft_checkpoints/<tag>`. It holds the optimizer
  state and the recipe block (D7).
- The checkpoint stage is `Stage::kSft`.

#### Evaluation

- The evaluation interval: 200 steps.
- The evaluation tokens: `40 * 524288`.
- The ChatCORE interval: 200 steps.
- The ChatCORE categorical cap: -1. The generative cap: 24.
- The validation metric: bits-per-byte on the packed validation rows, per D6.

#### Fixture sizes

Keep every fixture small enough for a fast T0 run. Use one tiny model for the
step, loop, and shard fixtures:

- Model: 2 layers, `hidden_dim=32`, `num_heads=2`, `num_kv_heads=2`,
  `vocab_size=256`, `padded_vocab_size=256`, `seq_len=32`,
  `window_pattern="L"`.
- Pack fixture: 8 conversations, `seq_len=32`, `buffer_size=100`.
- Step fixture: 8 steps, `device_batch_size=1`, `grad_accum=2`, `seq_len=32`.
- Loop fixture: 8 steps, `num_iterations=8`, one evaluation at step 8.

### Fixtures

#### `tests/data/sft_pack_fixture.bin`

The file is `NANCHAT1`, one `uint32` version, and UTF-8 JSON. The object
holds:

- `settings`: `seq_len`, `buffer_size`, `render_max_tokens`, `rank`,
  `world_size`, and `stop_rule`.
- `tokenizer`: the artifact name, its SHA-256, the special-token map, and a
  `pieces` table from every fixture text fragment to its reference token ids.
- `conversations`: 8 conversations. Cover a SmolTalk-like conversation, an
  MMLU multiple-choice question, a GSM8K solution with tool parts, a system
  message, and one conversation above 2048 tokens.
- `render`: the reference `ids` and `mask` for each conversation.
- `pack`: the reference `inputs` and `targets`, one list per row.
- `mixture`: the synthetic task lengths and the reference index order (D8).
- `validation_mixture`: the same for the validation task set.

The reference rows come from a transcription of
`scripts/chat_sft.py`. Run it with the pinned `seq_len`, the pinned
`buffer_size`, `rank=0`, `world_size=1`, and the `last_step` stop rule.

#### `tests/data/sft_step_fixture.bin`

The file uses `fixture_format.FixtureWriter`. The records are:

- `config/*`: layers, heads, kv_heads, embd, seq, vocab, padded_vocab, and
  window pattern.
- `config/opt/*`: the four rates, `init_lr_frac`, `adam_eps`, and `clip`.
- `config/schedule/*`: the warmup ratio, the warmdown ratio, the final
  fraction, and the four Muon momentum fields.
- `data/step/<k>/{tokens,targets}`: the micro-batches of step `k`, shape
  `[grad_accum, device_batch_size, seq]`.
- `step/<k>/{loss,grad_norm,param_l2,lr,momentum}` for `k` = 1 to 8.
- `step/8/param/<name>`: the final parameters.

The test stages the initial parameters and the initial moments from
`tests/data/sft_base_fixture.ckpt`. The fixture records the reference
trajectory as data, so the runtime test never reads torch.

#### `tests/data/sft_loop_fixture.bin`

The file uses `fixture_format.FixtureWriter`. The records are:

- `config/num_iterations`, `config/rows`, and `config/eval_every`.
- `loop/<k>/{step,progress,epoch,lr_multiplier,momentum}` for 8 steps.
- `train/loss/<step>` for 8 steps.
- `val/bpb/8` and `chatcore/8` for the final evaluation.

#### `tests/data/sft_rows_fixture.nchsft` and the base checkpoint

The `sft` kind writes two more files from the same tiny model:

- `tests/data/sft_rows_fixture.nchsft`: the reference packed rows as an
  `NCSFT001` shard, shape `[rows, 32]`. The rows come from the pack fixture
  conversations. The writer is `nanochat_cpp.sft.pack`, so the generator adds
  `python/` to `sys.path`.
- `tests/data/sft_base_fixture.ckpt`: the reference initial parameters and
  optimizer moments in the C++ container, with step 0. Once D7 lands, the
  checkpoint also carries the recipe block.
  Write it through the path of `tools/convert_checkpoint.py`.

The shard and the checkpoint make R2 and R3 hermetic. Both loops consume the
same rows from the same start. The real mixture stays an optional check (D8).
