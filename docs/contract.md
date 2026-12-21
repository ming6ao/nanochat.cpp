# Contract

This document holds the closed vocabularies that the backend seam and the model
description share: the capability bits, the block kinds, the pointwise op codes,
and the four contract versions with the rules that move them. Each vocabulary is
closed, so a name appears here or it does not exist, and a backend, a model
package, and a test declare against these names rather than inventing their own.
A vocabulary changes only under
[the version rules](#the-rules), which say which of the four contracts a change
moves and what a reader of the tree must be able to detect.

## The capability bits

A capability bit is a named promise a device or backend build makes and a
named requirement a model states. The two axes never talk to each other and
never name each other (`docs/model-bringup.md`, Rule 1). They declare against
this vocabulary, and the planner resolves the two claims into one plan
([`primitive_tier_complete`](#primitive_tier_complete) of the same document).

Version: **capability vocabulary 3** (the format is
[the contract versions](#the-contract-versions); the numbers of every contract
live there).

Related material:

- [the contract versions](#the-contract-versions) — the four contract versions
  and the rule that a bit name never changes meaning.
- [the pointwise op codes](#the-pointwise-op-codes) — where the numeric
  obligation of an op code lives, one bound per code.
- [the block kinds](#the-block-kinds) — the kinds a model's block list names, and
  the bits a kind requires.
- [kernels.md](kernels.md) — the entry-point inventory the
  `primitive_tier_complete` bit refers to. This section does not restate it.

## The four places a bit name appears

| Place | Holds | Authority for |
|---|---|---|
| This section | The name, the meaning, the numeric obligation, the owning layer | The **names** |
| `include/nanochat/tensor.h` | `Caps::feature_mask` (`std::uint64_t`) and one named constant for each bit, queried through `Caps::HasFeature(uint64_t)` | The **values** |
| `backends/<name>/caps.json` | Device offers and expected build offers, as strings in `features[]` | The **claim** for one device build |
| `models/<name>/spec.json` | The bits a model requires, in `requires`, as strings | The **requirement** of one model |

`Caps` keeps device facts, `feature_mask`, and `Supports(DType)`. It has no
boolean copy of a feature bit. The dtype query reads `fp32`, `bf16`, and
`fp8_storage`. The scaled GEMM gate reads `fp8_gemm`.

The backend combines device offers with build offers from its seam and override
registrations. The generated `kBackendBuildFeatures` table in
`src/spec/device_profile.cc` holds the build offers. The `features[]` array keeps
`stateful_adamw` and `stateful_muon` as checked claims. The duplicate `stateful`
array is absent. Run `python3 tools/contract_vocabulary.py --write` to regenerate
the table. `--check` compares the table with its source and declaration claims in both directions.

## The naming rule

A bit has exactly one spelling everywhere it appears:

| Form | Spelling | Example |
|---|---|---|
| Vocabulary name, used verbatim as the JSON string in `caps.json` and in `spec.json` `requires` | `lower_snake_case` | `sliding_window` |
| C++ constant in `include/nanochat/tensor.h` | `kFeature` + upper camel case of the same name | `kFeatureSlidingWindow` |

The mapping is mechanical: split the vocabulary name on `_`, upper-case the
first letter of each part, join, prefix `kFeature`. No aliases, no
abbreviations, no second spelling for a bit whose meaning grew. The two
stateful rows use the header's shorter spellings `kFeatureAdamW` and
`kFeatureMuon`, recorded in `HEADER_SPELLINGS`.

This matters more than it looks. A bit name that differs by one character
between this section and `tensor.h` is a compile-time silence — the header's bit
is never set, nobody notices — and a run-time lie: the planner reads a device
that offers a capability as a device that does not, or the reverse. Both
failures are silent and both are diagnosed as "the wrong implementation was
chosen". A review compares the list below against the header constant by
constant, and a name that does not match is a blocker, not a nit.

## The bits

Fifteen bits, in five groups. Every bit is listed once.

| # | Name | Group | One-line meaning | Offered by |
|---|---|---|---|---|
| 1 | `gqa` | Architecture | Attention with fewer key/value heads than query heads | device |
| 2 | `rope` | Architecture | Rotary position embedding on q and k | device |
| 3 | `sliding_window` | Architecture | Causal attention restricted to a left window | device |
| 4 | `value_gate` | Architecture | A gate-scaled value embedding added into the value rows | device |
| 5 | `fp32` | Precision | Arithmetic in single precision | device |
| 6 | `bf16` | Precision | Arithmetic in bfloat16 | device |
| 7 | `fp8_storage` | Precision | One-byte quantization with a tensorwise scale | device |
| 8 | `fp8_gemm` | Precision | Scaled fp8 matmul with an fp32 accumulator | device |
| 9 | `primitive_tier_complete` | Tier | Every required primitive of the tier, at one attention tile size | build |
| 10 | `stateful_adamw` | Stateful | The AdamW update with its moment state | build |
| 11 | `stateful_muon` | Stateful | The Muon update with its factored state | build |
| 12 | `override_rms_norm` | Override | A single-kernel replacement for the `RmsNorm` composition | build |
| 13 | `override_qk_prep` | Override | A single-kernel replacement for the `QkPrep` composition | build |
| 14 | `override_classifier` | Override | A single-kernel replacement for the `Classifier` composition | build |
| 15 | `override_value_gate` | Override | A single-kernel replacement for the `ValueGate` composition | build |

A model states requirements (`requires`). A device declaration records device
offers and the build offers it expects. A model never requires an `override_*`
bit or a stateful bit it does not train with: a model states what its semantics
need, and an implementation choice is not a semantic. The build check compares
backend claims with the linked seam and override registrations.

Every numeric obligation below is stated as a relation over shapes, never as a
constant of the flagship model. The contract does not know the model (Rule 1).

---

### `gqa`

| | |
|---|---|
| **Name** | `gqa` — `Caps::kFeatureGqa` |
| **Meaning** | Attention whose key and value projections carry fewer heads than the query projection, so a group of query heads shares one key/value head. `num_kv_heads == num_heads` is the degenerate 1:1 case and needs no separate bit |
| **Numeric obligation** | `num_heads % num_kv_heads == 0`; query head `h` reads key/value head `h / (num_heads / num_kv_heads)` for both `k` and `v`. The grouping is a mapping and not an average, so the result carries no arithmetic the 1:1 case does not: the attention output matches the committed attention fixture within the model's `tolerances.json` |
| **Owning layer** | Backend — the attention primitive (`AttentionForward`, `AttentionBackward`) |
| **Declared by** | model `requires`; device `caps.json` |

### `rope`

| | |
|---|---|
| **Name** | `rope` — `Caps::kFeatureRope` |
| **Meaning** | Rotary position embedding applied to the query and key rows of one head before attention, with the position taken from the row's index in the sequence |
| **Numeric obligation** | For head width `D` and half width `H = D/2`, the angle of table row `t` and channel `d` is `theta = t * rope_base ** (-2d/D)`, `d` in `[0, H)`. The device reads fp32 `cos`/`sin` tables of shape `[seq, H]` from device memory; the host builds them, so trig precision is above the seam and is not the device's obligation. The device's obligation is the rotation of the half-split pair `(x[d], x[d+H])` to `(x[d]*cos + x[d+H]*sin, -x[d]*sin + x[d+H]*cos)`, followed by the qk scale, at one rounding per output element. The result matches the committed q/k fixture within the model's `tolerances.json` |
| **Owning layer** | Backend arithmetic. The rotate-pair arithmetic runs inside the pointwise entries (see [the pointwise op codes](#the-pointwise-op-codes)); the position block kind that uses it is in [the block kinds](#the-block-kinds). No entry point exists for `rope` alone, and none is added |
| **Declared by** | model `requires`; device `caps.json` |

### `sliding_window`

| | |
|---|---|
| **Name** | `sliding_window` — `Caps::kFeatureSlidingWindow` |
| **Meaning** | Causal attention in which a query row attends only to the `window_left` keys preceding it and to itself. `window_left < 0` means full context and is the other variant of the same kind ([the block kinds](#the-block-kinds)) |
| **Numeric obligation** | Key position `j` is visible to query `i` iff `i - window_left <= j <= i`; the right extent is 0, so the mask is causal and windowed at once. Out-of-window contributions are excluded *before* the softmax normalization, never zeroed after it, so the per-row sum in the saved statistics is the windowed sum. Full and windowed variants must run at one tile size, and the tile size is a device tuning parameter and not a bit. The result matches the committed attention fixture within the model's `tolerances.json` |
| **Owning layer** | Backend — the attention primitive, the same entry points as `gqa`. A device that implements full context only cannot run a model whose spec names a sliding variant, so it is non-conformant and not partially conformant ([the primitive tier](kernels.md#the-primitive-tier)) |
| **Declared by** | model `requires`; device `caps.json` |

### `value_gate`

| | |
|---|---|
| **Name** | `value_gate` — `Caps::kFeatureValueGate` |
| **Meaning** | A gate that scales a per-row value embedding before it is added into the value rows: for each row and key/value head, `gate = m * sigmoid(dot(h[row, :G], gate_w[kvh, :]))` and `v[row, kvh, :] += gate * ve[row, kvh, :]`, where `G` is the leading gate width of the hidden row and `m` is the gate multiplier |
| **Numeric obligation** | The dot runs over the leading `G` channels of the hidden row (`G` is `kVeGateChannels` in `src/graph/ops.h`, 12 in this release) and is a per-segment reduce with a dot combine op, not a host round trip. The sigmoid and the multiply run through `kGateMul` (or `kExp` where the composition forms the sigmoid itself), the gate factor `m` through `kScale`, and the per-head broadcast of the gate over the value rows through `kRowScale`, so the declared bound of each of those codes in [the pointwise op codes](#the-pointwise-op-codes) is the numeric obligation here; the gate itself is saved and read by the backward, so forward and backward cannot drift. The result matches the committed value-gate fixture within the model's `tolerances.json` |
| **Owning layer** | Composition tier (`src/graph/ops.cc`) over the device's primitives; the old override name is deprecated |
| **Declared by** | model `requires`; device `caps.json` |

### `fp32`

| | |
|---|---|
| **Name** | `fp32` — `Caps::kFeatureFp32` |
| **Meaning** | The device computes arithmetic in single precision, which is the `ComputeType` of an `--config=fp32` build |
| **Numeric obligation** | Every fixture in `models/<name>/tolerances.json` passes at the committed fp32 tolerance — the loss-curve groups of `tests/numerics_trace.h` (`kLossRtol = 1e-5`, `kParamL2Rtol = 1e-4`, `kMarginAtol = 1e-5`). Persisted state (norm statistics, optimizer moments, master weights) stays `float` in this build and in every other, so the bit is about arithmetic and not about storage. A build whose precision is fp32 and a `Caps` without this bit is a startup failure, which `Caps::Supports(DType)` already enforces and the mask keeps enforcing |
| **Owning layer** | Backend, plus the build precision selected in `nanochat.bzl` (`--config=fp32`) |
| **Declared by** | device `caps.json`; a model may state it in `requires` when its numeric contract assumes it |

### `bf16`

| | |
|---|---|
| **Name** | `bf16` — `Caps::kFeatureBf16` |
| **Meaning** | The device computes arithmetic in bfloat16, which is the `ComputeType` of an `--config=bf16` build. bfloat16 is always available as a *storage* type in every build, so the bit is about compute |
| **Numeric obligation** | The rounding is the shared one: round-to-nearest-even of the upper 16 bits of the fp32 pattern (`FloatToBf16Bits` in `include/nanochat/tensor.h`), inf and NaN keeping their top bits. A device that rounds differently breaks the shared rule and fails the bf16 leg of the numerics trace, which compares against the committed trace at that leg's tolerance. One precision per build and no runtime dispatch; persistent state stays fp32 |
| **Owning layer** | Backend, plus the build precision (`--config=bf16`) |
| **Declared by** | model `requires` (the common case); device `caps.json` |

### `fp8_storage`

| | |
|---|---|
| **Name** | `fp8_storage` — `Caps::kFeatureFp8Storage` |
| **Meaning** | The device can quantize a tensor to one byte per element with one tensorwise scale and report the dequantization value: `QuantizeFp8` with E4M3 for forward operands and E5M2 for backward operands |
| **Numeric obligation** | The rounding is the shared header `include/nanochat/fp8.h`, so the device and the CPU emulator agree **exactly** and not within a tolerance (`docs/testing.md`, [The shared rounding header](testing.md#the-shared-rounding-header): share the rule, not the implementation). The amax floor applies, because an all-zero tensor would otherwise produce an infinite scale. The declared dequantization value is the reciprocal of the scale the quantizer chose. The quantization bytes match the emulator bit for bit |
| **Owning layer** | Backend — `QuantizeFp8`, the optional half of the fp8 pair |
| **Declared by** | device `caps.json`; model `requires` only when the model's numeric contract is an fp8 contract |

### `fp8_gemm`

| | |
|---|---|
| **Name** | `fp8_gemm` — `Caps::kFeatureFp8Gemm` |
| **Meaning** | A scaled fp8 matrix multiply, `C = alpha * op(A) * op(B) + beta * C`, with one-byte operands, per-operand dequantization values, and an fp32 accumulator |
| **Numeric obligation** | The accumulator is fp32. A device that reduces in lower precision declares it through `fast_accum`, which is forward only, and must then still hold the graph leg at the fp8 tolerance the trace table commits (`docs/testing.md`, [The numerics integration test](testing.md#the-numerics-integration-test): 1e-2 on the loss and gradient leg). `fp8_gemm` implies `fp8_storage`: a device that can multiply fp8 but cannot produce it declares neither bit |
| **Owning layer** | Backend — `GemmScaledFp8` |
| **Declared by** | device `caps.json` |

### `primitive_tier_complete`

| | |
|---|---|
| **Name** | `primitive_tier_complete` — `Caps::kFeaturePrimitiveTierComplete` |
| **Meaning** | The linked backend build supplies every required primitive of [build and test isolation](model-bringup.md#build-and-test-isolation) in `docs/model-bringup.md` — the six utilities, both GEMM entries, both reductions, the pointwise entries with every op code, gather and scatter-add, the smear pair, and causal group-query attention in both the full and the sliding variant at one tile size. The inventory is [docs/kernels.md](kernels.md); this section does not restate it |
| **Numeric obligation** | Every primitive passes its own correctness test at the tier the backend claims (T0 CPU, the simulator, or T1 GPU correctness), and the composition tier built over those primitives passes the five graphs of `docs/model.md`. A backend that omits one required primitive supplies **no** bit of this name: the tier is complete or absent, and there is no partial claim. Its absence is a named plan rejection, because the planner cannot resolve a composition to a primitive the backend lacks |
| **Owning layer** | Backend, and the planner that reads it |
| **Declared by** | backend build; `caps.json` carries the checked claim |

### `stateful_adamw`

| | |
|---|---|
| **Name** | `stateful_adamw` — `Caps::kFeatureAdamW` |
| **Meaning** | The AdamW update, carrying one first-moment and one second-moment buffer per parameter, bias correction from a 1-based step, an optional weight decay, and the gradient clip scale folded into the read |
| **Numeric obligation** | The update is stateful, so it is exact rather than tolerance-gated: for the same inputs it produces the same master weight within one rounding per element, because it contains no transcendental and no order-dependent reduction. The committed optimizer-state fixture pins the bytes, and the graph leg pins the loss. The folded clip scale is 1 when clipping is off or inactive, so an unscaled read stays bit-identical |
| **Owning layer** | Backend — the stateful tier (`AdamWUpdate`), owned by the Optimizer workstream below the seam |
| **Declared by** | backend build; `caps.json` carries the checked claim |

### `stateful_muon`

| | |
|---|---|
| **Name** | `stateful_muon` — `Caps::kFeatureMuon` |
| **Meaning** | The Muon update for stacked matrix parameters: batched GEMM plus the Newton–Schulz iteration, with a momentum buffer and a factored second moment reduced along one axis |
| **Numeric obligation** | The iteration count, the reduction axis (`columns` or `rows`), and the shape of the factored second moment (`[num_params, rows, 1]` for a column reduction, `[num_params, 1, cols]` for a row reduction) are part of the meaning. Newton–Schulz amplifies rounding, so the polar factor is compared against the reference within the committed fp32 tolerance rather than bitwise, and the resulting graph leg within `kLossRtol` |
| **Owning layer** | Backend — the stateful tier (`MuonUpdate`) |
| **Declared by** | backend build; `caps.json` carries the checked claim |

### `override_rms_norm`

| | |
|---|---|
| **Name** | `override_rms_norm` — `Caps::kFeatureOverrideRmsNorm` |
| **Meaning** | The backend build registers a single-kernel implementation of the `RmsNorm` composition, resolvable as a fused override when the planner builds a plan |
| **Numeric obligation** | The composition defines the semantics and the override is an optimization ([the fallback chain](kernels.md#the-fallback-chain) condition 1). The override matches the composition's trace within the model's `tolerances.json` at the `T1 GPU correctness` shapes, and it reads only the saved slots the `rms_norm` kind declares in [the block kinds](#the-block-kinds), so the override and the composition can share one workspace |
| **Owning layer** | The backend that writes it, registered against the composition name and this bit. The composition stays in the tree either way |
| **Declared by** | backend registration; `caps.json` carries the checked claim. A model never requires an override |

### `override_qk_prep`

| | |
|---|---|
| **Name** | `override_qk_prep` — `Caps::kFeatureOverrideQkPrep` |
| **Meaning** | A single-kernel implementation of the `QkPrep` composition (norm on `head_dim`, rotate, scale), resolvable as a fused override |
| **Numeric obligation** | As bit 12: the composition's trace within tolerance at `T1` shapes, and only the saved slots the `rms_norm` and `rope` kinds declare in [the block kinds](#the-block-kinds), which is the union a composition spanning two kinds declares. `QkPrep` is the reference case for the whole override tier, and [the fallback chain](kernels.md#the-fallback-chain) already requires the fused pair and the composition to satisfy the same fixture |
| **Owning layer** | The backend registration that writes it |
| **Declared by** | backend registration; `caps.json` carries the checked claim |

### `override_classifier`

| | |
|---|---|
| **Name** | `override_classifier` — `Caps::kFeatureOverrideClassifier` |
| **Meaning** | A single-kernel implementation of the `Classifier` composition (logit softcap, cross-entropy, unpadded-vocabulary slice, optional row weighting), resolvable as a fused override |
| **Numeric obligation** | As bit 12, with one addition that is the composition's own contract: the backward zeroes every ignored row and the padded vocabulary tail, and applies the per-row weight after the softcap chain rule. The override matches that trace within tolerance, including the padded tail's zeros and every ignored row — a tolerance on the loss does not cover a wrong zero |
| **Owning layer** | The backend registration that writes it |
| **Declared by** | backend registration; `caps.json` carries the checked claim |

### `override_value_gate`

| | |
|---|---|
| **Name** | `override_value_gate` — `Caps::kFeatureOverrideValueGate` |
| **Meaning** | A single-kernel implementation of the `ValueGate` composition (the gate dot over the leading channels, the sigmoid, the gate scale, the add into the value rows, and the gate saved for the backward), resolvable as a fused override. The composition is two operations because the primitive partition splits `ValueGateForward` from `ValueGateApply`; the override is one kernel and needs the value rows it adds into |
| **Numeric obligation** | As bit 12, with two additions this composition states. The gate it saves must be the gate the composition's backward would have computed, because both backwards read the saved gate rather than recomputing it, so a device that saves a gate under a different sigmoid approximation fails the value-gate fixture even when its `v` rows are right. And the value add rounds once: the override multiplies the value rows by the float gate it computed where the composition multiplies by the gate it saved, which is `ComputeType` wide, so the fixture tolerance is what covers the difference |
| **Owning layer** | The backend registration that writes it. The composition stays in the tree either way |
| **Declared by** | backend registration; `caps.json` carries the checked claim. A model never requires an override |

The composition cannot stand in for the family on a device. Its sigmoid and its gate scale move `rows * num_kv_heads` elements, which is below one launch of traffic at every shape this model reaches, so the pointwise rule of `include/nanochat/pointwise_class.h` ends the run there.

## Precision is declared like anything else

A device that offers no fp8 path **declares neither `fp8_storage` nor
`fp8_gemm`** and accepts a named rejection. It does not declare a bit it
cannot honour, it does not declare a "partial" fp8, and nothing in the tree
assumes the pair is present because a neighbouring device has it.

The rejection has a fixed shape (`docs/emulation-engine.md` rule 5):

```text
model requires:  fp32, bf16, fp8_gemm
device offers:   fp32, bf16, fp8_storage
resolution:      rejected — missing fp8_gemm
consequence:     the fp8 layer set has no fp8 matmul on this device; the
                 model declares no dense fallback for it
```

Three things a rejection must always do:

- Name the missing bit by its vocabulary name, so a reader can look it up here.
- Name the consequence in the model's own terms, so the reader learns what will
  not run rather than which device failed.
- Never say "unsupported device". A device that lacks one bit is conformant for
  every other bit, and the sentence hides which promise is missing.

Where the model *does* declare a dense fallback, resolution succeeds and the
plan records the declined path instead of a rejection. The plan is observable
(`tools/nanochat doctor`), so the user sees the same sentence whether the
resolution succeeded or failed.

## What is not a bit

- **A tuning parameter.** Tile size, tile shape, thread count, cache hint. These
  vary per device and per launch and no caller can detect them. A parameter that
  a caller *can* detect belongs in the descriptor that carries it, not in the
  mask.
- **A numeric obligation of an op code.** The declared accuracy bound of
  `kExp`, `kRsqrt`, `kLog`, and the rest lives in
  [the pointwise op codes](#the-pointwise-op-codes), one bound per code. The
  pointwise primitive is one bit (`primitive_tier_complete`), and its codes
  carry one
  obligation each in that section. This split is deliberate: a bound changes far
  more often than a bit does, and a bound is read per code while a bit is read
  per device.
- **A fact about the device.** `total_memory_bytes`, `compute_major`,
  `compute_minor`, `device_name`, `has_cublas`, `has_tensor_cores`. These are
  reported, not promised. A boolean that is a fact stays a boolean.
- **A build precision.** A bit says what the device *can* do; the build says
  what it is *doing*. An `fp32` bit on a bf16 build is correct and expected, so
  no code may infer the running precision from the mask.
- **A model field.** `num_heads`, `window_left`, the softcap constant. A model
  states these in its spec and the planner compares them to the device's bits;
  they are never bits themselves.
- **`grad_norm`, `scalar_dot` and `sum_fp32`.** All three are compositions with
  no override bit in vocabulary 3. `docs/kernels.md`
  partitions `GradNorm`, `ScalarDot` and `SumFp32` as compositions with no fused
  counterpart, so there is nothing to gate. A backend that wants to fuse any of
  them asks for a bit
  through the addition path (a new name here plus the version rise of
  [the contract versions](#the-contract-versions)); it does not register an
  override under a bit that does not exist, because the planner would never
  resolve it and the backend would ship dead code that looks live.

## The declaration rule

`caps.json` does not repeat the utility or primitive symbols that the linker
requires. The linker enforces the whole seam, and the tier table in
[docs/kernels.md](kernels.md) keeps the readable inventory. A backend cannot
claim a partial seam.

## Changing this vocabulary

The vocabulary is closed. A new bit is an addition and costs one deprecation
release only if it later retires; a bit's meaning never changes, because a
meaning change is a new name. Both are recorded in
[the contract versions](#the-contract-versions), which rises the capability
vocabulary version on the change. A bit that is
retired keeps its constant in `tensor.h` for one release, unused, so a stale
`caps.json` in the field is rejected by name rather than silently re-pointed.

## The block kinds

A block kind is a **named meaning**, not a code path. It says what a position
in the model's ordered block list computes. It says nothing about which
function runs there. That distinction is the whole point of the list: the
composition tier, a backend's fused override, and a model package's own
implementation may all serve one kind, and all of them must satisfy the same
golden trace (`docs/model-bringup.md`: one definition of semantics, N
implementations, one golden trace).

This section is the authority for the kind names. The field list that carries
them is `include/nanochat/model_spec.h` ([the model description](model.md#the-model-description)), and the
names are consumed verbatim as strings by `models/<name>/spec.json`.

Related material:

- [the capability bits](#the-capability-bits) — the bits a kind may require.
- [the pointwise op codes](#the-pointwise-op-codes) — the accuracy bound of the
  op codes a kind's composition is built from.
- [model.md](model.md) — the five graphs, the workspace, and
  the slot names as they exist in the tree today.
- [kernels.md](kernels.md) — the primitive inventory. This section
  refers to entry points by their own names and does not restate the inventory.

## The block entry

`ModelSpec`'s block list is ordered, and each entry is a record with one kind
per group:

| Group | Field | What the group decides |
|---|---|---|
| Norm | `norm` | The normalization applied before attention and before the MLP |
| Attention | `attention` | The pairwise operator over the sequence, and its mask: `causal` or `sliding_window` |
| — | `attention_variant` | `mha` or `gqa`: the head mapping of that operator |
| Position | `position` | How position enters q and k |
| MLP | `mlp` | The feed-forward transform |
| Residual | `residual` | How a sublayer's output rejoins the residual stream |

Plus an optional per-block dtype policy. That is the whole entry list. A field
outside it is a spec format change and needs the version rise of
[the contract versions](#the-contract-versions) plus a stated meaning the
existing groups cannot express ([the model description](model.md#the-model-description)).
This is the guard against the block list drifting into a graph intermediate
representation.

The list is closed in both directions: every kind a block may name appears
below, and a kind that does not appear is rejected at spec load with its name
in the error — never defaulted, never rounded to the nearest kind the reader
knows.

## The kinds

Six kind names across five groups. Every kind is listed once.

### Norm

| Kind | Computes | Saved slots its backward reads |
|---|---|---|
| `rms_norm` (a `spec.json` spells it `rms_norm`) | `out[r, c] = x[r, c] * rstd[r] * weight[c]` where `rstd[r] = rsqrt(mean_c(x[r, c]^2) + eps)`. The mean is over the full row width of the block's residual stream | The input rows `x` and the per-row `rstd`. In the tree's workspace these are `xr`/`x_mid` and `rstd1`/`rstd2` (`BlockActivations` in `src/graph/ops.h`). `weight` is a parameter, not a slot |

### Attention

| Kind | Computes | Saved slots its backward reads |
|---|---|---|
| `gqa_self_attention` (a `spec.json` spells it as the pair `attention` = `causal` or `sliding_window` and `attention_variant` = `mha` or `gqa`) | Causal softmax attention over the sequence, with the group-query head mapping of [the capability bits](#the-capability-bits) bit 1, `scale = 1 / sqrt(head_dim)` unless the block overrides it, and the residual-stream rows split into query, key and value heads | `q_final`, `k_final`, `v_final`, and `attn_stats` — the per-query-row `(max, sum_exp)` pair, layout `[batch, num_heads, seq, 2]` (`AttentionStatsCount` in `include/nanochat/kernels.h`). The saved statistics are what let the backward skip a second softmax pass; a kind that does not save them would have to recompute them, so the slot is part of the declaration |

**The mask is the kind, and the head mapping is the variant.** `causal` and
`sliding_window` differ only in the mask: query row `i` sees every key in
`[0, i]`, or every key in `[i - window_left, i]`. The arithmetic, the saved
slots, and the tolerance are identical, so one kind carries both and the
`attention` field decides the mask. `mha` and `gqa` are the two values of the
`attention_variant` field, and they decide the head mapping: a `gqa` block maps
several query heads onto one key and value head. A different *pairwise
pattern* — anything that is not masked softmax attention over the same rows —
is a new kind.

**The prose spelling and the header disagree, and the header wins.** This section
names the attention kind `gqa_self_attention` and the residual kinds
`plain_residual` and `value_gated_residual`.
`include/nanochat/model_spec.h` declares `AttentionKind { kCausal,
kSlidingWindow }`, `AttentionVariant { kMha, kGqa }`, and `ResidualKind {
kPlain, kBlend }`, and `src/spec/model_spec.cc` accepts those spellings alone. A
`spec.json` therefore writes `causal` or `sliding_window` for the attention
kind, `mha` or `gqa` for the variant, and `plain` or `blend` for the residual
kind. The mismatch is a recorded defect of the vocabulary and not a second
contract: `models/nanochat-default/README.md` reports it, and the header is
the field-list authority that the reader implements.

`Attention` is the one primitive with no composition behind it
(`docs/kernels.md`): its iteration space is `T x T`, and no
composition of the other primitives reproduces its tiling without
materializing a `T x T` tensor. So the attention kind is served by the
primitive directly. That is not an exception to "a kind is a meaning, not a
code path": the meaning is fixed and the primitive is one implementation of
it.

### Position

| Kind | Computes | Saved slots its backward reads |
|---|---|---|
| `rope` (a `spec.json` spells it `rope`; `none` is the other value of the field) | Rotates the half-split pair `(q[d], q[d + D/2])` of every query and key row by the angle of the row's sequence index, then applies the qk scale. `D` is the head width and the tables are fp32 `[seq, D/2]` cosine and sine, read from device memory | The pre-rotation rows `q_pre` and `k_pre` (`BlockActivations`), plus the `cos`/`sin` tables. The tables are constants, not slots: they are rebuilt only when the sequence length grows |

### MLP

| Kind | Computes | Saved slots its backward reads |
|---|---|---|
| `relu2_mlp` (a `spec.json` spells it `relu_square`) | `out = (relu(h @ c_fc))^2 @ c_proj`: one expansion to the MLP width, `relu^2` applied elementwise, one projection back | `pre_act`, the pre-activation rows. `d/dx relu(x)^2 = 2 * relu(x) * 1{x > 0}` needs only the sign and the value of the pre-activation, so `act` is derivable from it and is deliberately not a declared slot: a composition may recompute it, and a fused override may keep it |

### Residual

| Kind | Computes | Saved slots its backward reads |
|---|---|---|
| `plain_residual` (a `spec.json` spells it `plain`) | `out = x + f(x)` where `f` is the sublayer's output; the residual stream is the sum of every sublayer output in list order | **None.** An addition's backward is the identity on both branches, so a kind that reads nothing shares a workspace with anything |
| `value_gated_residual` (a `spec.json` spells it `blend`) | As `plain_residual`, with a ResFormer value gate added into the value rows before attention: `gate = m * sigmoid(dot(h[row, :G], gate_w[kvh, :]))`, `v[row, kvh, :] += gate * ve[row, kvh, :]`. Requires the `value_gate` bit | `ve_values` (the per-row value embedding rows), `ve_gate` (the saved gate, `[rows, num_kv_heads]`), and the hidden rows `h` that fed the gate. The backward reads the saved gate rather than recomputing it, so an override that saves a differently-rounded gate fails even when its `v` rows are right |

`value_gated_residual` is a second kind and not a flag on `plain_residual`
because it changes what the block computes: it reads an extra embedding,
writes the value rows, adds a parameter, and saves two slots. Two blocks that
differ in their slot declaration cannot share one kind, because the slot
declaration is what a shared workspace is built from ([saved slots and the
workspace-sharing rule](#saved-slots-and-the-workspace-sharing-rule)).

## Saved slots and the workspace-sharing rule

`docs/kernels.md` condition 1:

> A composition declares its saved slots. The slots are static and named. A
> composition backward reads only its declared slots, so a fused override and a
> composition can share a workspace.

Three consequences bind this section:

1. **The slots column above is the declaration.** A composition's backward reads
   exactly the slots its kinds declare and nothing else. A read outside the
   declaration is a bug even when it produces the right number, because it makes
   the workspace requirement invisible to the allocator and to the override that
   wants to share it.
2. **A composition spanning more than one kind declares the union.** The
   tree's `QkPrep` composition is norm on `head_dim` followed by `rope` and the
   scale, so it declares `rstd` over the head-width rows together with
   `q_pre` and `k_pre`. A composition that declares less than the union cannot
   be replaced by a fused override without the override secretly allocating.
3. **Shrinking a declaration is a contract change.** Dropping a slot because an
   implementation found it derivable is a detectable change: the workspace
   shrinks, and the override that shared the slot may now be reading freed
   memory. It follows the additive-with-a-version-rise rule of
   [the contract versions](#the-contract-versions), and the consuming override
   is re-gated in the same change.

## Where a kind's implementation lives

A kind name does not name an owner:

| Path | Who supplies it | When |
|---|---|---|
| The composition tier, `src/graph/ops.cc` | The Workflow workstream, once, for every device | The default. Every kind has a composition, and the composition is the definition of the semantics |
| A backend's fused override, gated by an `override_*` bit | The backend | When the backend writes a faster single-kernel version of the same meaning |
| `models/<name>/block_kinds/` | The model owner | Only for a kind that has no shared implementation, and only with a README stating why |

The block list names a kind for every block; nothing in the list names a
composition, a kernel, a symbol, or a model-package file. A branch on a model
name, or a shared `switch` that every new model must edit, is the anti-pattern
of `docs/model-bringup.md` and is rejected in review.

## Sharing, divergence, and addition

- **Sharing a kind across models is a contract change.** Two models naming
  `rms_norm` means one implementation serves both, so one owner's edit reaches
  the other model. The ownership map of [../AGENTS.md](../AGENTS.md) gives one
  owner to one file, so a shared kind lives above the model packages (the
  composition tier or a backend override), the sharing is recorded here, and it
  passes the contract owner.
  The default is the model package.
- **A divergence is a new kind.** If two models need `rms_norm` to compute
  different things — a different epsilon rule, a per-channel scale, a norm over a
  different width — they need two kinds. Re-pointing one name at two meanings
  makes every fixture that used the name ambiguous, and the ambiguity surfaces
  as a tolerance argument rather than as a bug. The old name keeps its meaning
  or retires under the deprecation rule.
- **Adding a kind is an addition.** It costs a name here, a version rise of the
  spec format contract in [the contract versions](#the-contract-versions), and
  an implementation on whichever path above owns it. It breaks no reader,
  because an unknown kind is rejected by name.
- **Retiring a kind needs one deprecation release**, and the name is never
  reused.

The list is closed: six kinds today, and a model that needs a seventh asks for
it rather than embedding it in a model package under a private name.

## What is not a block kind

- **A composition that is not a block.** `GradNorm` and `ScalarDot` are
  compositions ([source isolation](model-bringup.md#source-isolation)) but no block list names them;
  they belong to the graph, not to a block. A composition becomes a kind only
  when the block list needs a slot for it.
- **A kind outside the block list.** The embedding lookup, the value-embedding
  lookup, the smear, the backout, the final norm, the logit softcap and the
  cross-entropy are model-level steps: they appear in the `Embeddings`, `Head`,
  and `Loss` groups of `ModelSpec`, not as block entries. They are graph steps
  today (`ops::SmearForward`, `ops::BackoutForward` are called once around the
  block loop in `src/graph/model.cc`). A model that needs one of them *per block* asks
  for a kind here instead of adding a field.
- **A dtype policy.** The optional per-block dtype policy is a field of the
  entry, not a kind. `bf16` and the fp8 pair are precision declarations, and they
  live in [the capability bits](#the-capability-bits).
- **A variant of a kind.** `causal` and `sliding_window` are the two values of
  the attention kind, and they describe a mask over the same meaning. `mha` and
  `gqa` are the two values of the variant field, and they describe a head
  mapping over that same meaning. Any other difference is a new kind.

## The pointwise op codes

`PointwiseOp` is one closed C++ enum, one entry point pair, and one declared
accuracy bound per code. The codes are the legs of the composition tier that
the primitive set cannot express otherwise: without them `RmsNorm`, `QkPrep`,
`Classifier`, and `ValueGate` cannot be written over primitives, and with them
they can (`docs/kernels.md`, and this document).

This section is the authority for the code meanings and for the accuracy bounds.
The code names live in `include/nanochat/kernels.h` and must match this table
name for name; the parameter block lives beside them. The version this table
belongs to is **kernel seam 3** ([the contract versions](#the-contract-versions)).

Related material:

- [the capability bits](#the-capability-bits) — the bit that says a device supplies
  the pointwise entries, and the rule that a bound belongs to a code and not to a
  bit.
- [the block kinds](#the-block-kinds) — the kinds whose compositions are built from
  these codes, and the slots they declare.
- [kernels.md](kernels.md) — the tier the pointwise entries sit in. This
  file does not restate the inventory.

## Why the enum stays closed

One build links the runtime and every backend into one binary, so an op code
cannot skew between the caller and the implementation: the caller's constant
and the backend's `switch` label are the same enumerator. A device that misses
a code fails to **compile**, which is the cheapest safety net available and
the only one that costs no run time.

A stable numeric table would be needed only if a program carrying an op code
could arrive from a different build than the runtime — a serialized kernel
descriptor, an executable format, a plugin boundary. That belongs to the
executable container, which is out of scope (`docs/model-bringup.md`). The
enum's underlying values (0 to 11 in declaration order) are therefore
**not** a contract: no file, fixture, or `caps.json` records one, and a reader
must never compare a stored integer against a code. What is a contract is the
name and the meaning.

The same code drives forward and backward, so the two cannot drift apart
(`docs/model.md` § No autograd engine).

## The parameter block

`PointwiseForward` and `PointwiseBackward` take a `PointwiseParams` block
instead of the scalar argument list they take today. The block is:

| Field | Meaning |
|---|---|
| `op` | The code. Closed enum, above |
| `count` | The number of elements in `a`, `b`, `out`, and in the gradient tensors. One flat count: these codes are elementwise and never see a shape |
| `row_width` | The number of elements per row, for the codes that read a shaped operand. **Read by `kRowScale`** as the width of the dense row, and **by `kRotatePair`** as the width of one head. 0 means "not a shaped call" |
| `alpha` | The first scalar. Its meaning is per code: the multiplier for `kScale`/`kScaleAdd`/`kAffine`/`kRotatePair`, the cap for `kSoftcap`. Unused by the codes that read no scalar |
| `beta` | The second scalar. Its meaning is per code: the second multiplier for `kScaleAdd`, the subtrahend for `kAffine`. Unused elsewhere |
| `cos_table` | The cosine table, read only by `kRotatePair`. A `float` array on every device, so a bf16 build does not narrow it |
| `sin_table` | The sine table, the same shape and the same `float` type |
| `heads` | Read only by `kRotatePair`: the number of head rows that share one table position |
| `seq` | Read only by `kRotatePair`: the number of table positions before the pattern repeats |

The block exists because the argument list had already grown one scalar beyond
its meaning: `kSoftcap` reads its cap from `alpha`, so `alpha` carries three
different jobs across five codes, and the row broadcast needs a width that has
no place in a scalar list. A struct with one documented field per meaning is
the only shape that survives the next four codes.

Rules that apply to every code:

- **No allocation and no host round trip.** Both entry points run entirely on
  the device over the pointers they are given.
- **`out` may alias `a`.** Call sites rely on it: the residual accumulation
  passes the same buffer as input and output, and every composition reuses its
  buffers in place. A backend that stages through a temporary must reproduce the
  aliased answer, not the staged one.
- **`b` may be null** for a code that does not read it, and `da`/`db` may be null
  in the backward, which means "this operand's gradient is not wanted".
- **The backward reads `a` and `b` only.** It never reads `out`, because a
  composition's declared saved slot for a pointwise leg is its input `a`
  ([the block kinds](#the-block-kinds) [the codes](#the-codes)). A backend that
  wants to reconstruct from `out` may, but the declaration stays `a`, so a
  fused override and a composition can share one workspace. A code that is
  linear in `a` reads only `dy`, which is what `kScale` and `kRotatePair` do.

## The codes

The list is closed. Three codes arrived with the seam-3 contract extension.

| Code | Forward | Backward (`da`, `db`) | `PointwiseParams` fields read |
|---|---|---|---|
| `kScale` | `out = alpha * a` | `da = alpha * dy` | `alpha` |
| `kScaleAdd` | `out = alpha * a + beta * b` | `da = alpha * dy`, `db = beta * dy` | `alpha`, `beta` |
| `kGateMul` | `out = sigmoid(a) * b` | `da = dy * b * s * (1 - s)`, `db = dy * s`, with `s = sigmoid(a)` | none |
| `kReluSquare` | `out = relu(a)^2` | `da = dy * 2 * a` when `a > 0`, else 0 | none |
| `kSoftcap` | `out = alpha * tanh(a / alpha)` | `da = dy * (1 - t^2)`, with `t = tanh(a / alpha)` | `alpha` (the cap) |
| `kExp` | `out = exp(a)` | `da = dy * out` (recomputed from `a`, not read from `out`) | none |
| `kRsqrt` | `out = 1 / sqrt(a)`, `a > 0` | `da = -0.5 * dy * out^3` (recomputed from `a`) | none |
| `kLog` | `out = log(a)`, `a > 0` | `da = dy / a` | none |
| `kRowScale` | `out[i] = a[i / row_width] * b[i]` | `da[r] = sum_c dy[r,c] * b[r,c]`, `db[i] = dy[i] * a[i / row_width]` | `row_width` |
| `kAffine` | `out[i] = alpha * (a[i] - beta)` | `da = alpha * dy` | `alpha`, `beta` |
| `kSigmoid` | `out[i] = sigmoid(a[i])` | `da = dy * s * (1 - s)`, with `s = sigmoid(a)` | none |
| `kRotatePair` | The half-split pair rotation, [`kRotatePair`: the half-split pair rotation](#krotatepair-the-half-split-pair-rotation) | The transposed rotation of `dy`, [`kRotatePair`: the half-split pair rotation](#krotatepair-the-half-split-pair-rotation) | `alpha`, `row_width`, `cos_table`, `sin_table`, `heads`, `seq`. It reads no element operand `b` |

`kGateMul` reads no scalar on purpose. The ResFormer value gate multiplies by
a gate factor `m` (`gate = m * sigmoid(dot)`, [the block kinds](#the-block-kinds)
[the parameter block](#the-parameter-block)), and that factor is applied by a
following `kScale` with `alpha = m` rather than by giving `kGateMul` a third
meaning for `alpha`. A code that quietly reads a field for one call site is
how an enum loses its meaning.

### `kRowScale`: the row width, and why a code and not an entry point

**What `row_width` means.** `row_width` is the number of elements in one row
of the dense operand, so for the flat element index `i`:

- the row is `r = i / row_width`,
- the column is `c = i % row_width`,
- `a` holds exactly `count / row_width` values, the per-row scalars in row
  order, and `b` and `out` hold `count` values.

`count % row_width != 0`, a `row_width` of 0 on a `kRowScale` call, or a
`row_width` greater than `count` is a **declared error**: the call rejects
with a message naming the count and the width. It is not rounded, clamped, or
guessed, because a wrong width silently reads the wrong row and every number
downstream still looks plausible.

The code computes `out[r, c] = a[r] * b[r, c]` with no materialized
`rows x width` operand. Two call sites depend on it in this release:

1. **`RmsNorm`.** `out[r, c] = rstd[r] * x[r, c]`, then the per-channel weight.
   Without the broadcast this needs a `rows x dim` copy of `rstd`, which is a
   second buffer, a second pass, and a workspace slot that grows with the
   sequence length — for one line of arithmetic.
2. **`ValueGate`.** The saved gate is `[rows, num_kv_heads]` and the value rows
   are `[rows, num_kv_heads, head_dim]`, so `gate * ve` is the same broadcast
   with `row_width = head_dim`. Without it the gate is expanded by hand, which
   the CPU backend expanded by hand, through a host staging helper, before the
   code existed.

**Why it is an op code and not a new entry point.**

- The access pattern is the one the pointwise entries already implement: one
  elementwise loop over `count` elements, with a shape parameter. A primitive
  tier is
  counted in entry points, and every entry point is a thing every device must
  implement forever (the required bring-up cost is the primitive tier,
  and each new entry point raises it).
- The row broadcast is one multiplicand's index expression. It needs no
  different units, no different accumulation, and no different correctness
  argument, which is the test [the primitive tier](kernels.md#the-primitive-tier) uses to decide that the two reductions are
  *separate* entries. By that same test, this is not a new entry: it is the same
  kernel with one extra shape word.
- A new entry point is a frozen-header change that every backend must satisfy
  before it can link. An op code is one `switch` label in a function the device
  already writes, and the closed enum makes a missing label a compile error
  rather than a link error.
- Its backward is a per-row reduction (`da[r] = sum_c dy[r,c] * b[r,c]`), which
  is the `RowReduce` primitive with a multiply combine op — the same shape the
  `Classifier` composition needs with a vocabulary offset. So the broadcast
  reuses the primitive the tier already gained, and it is a third piece of
  evidence for the descriptor question.

### `kRotatePair`: the half-split pair rotation

The code applies the rotary rotation (`RoPE`) to one tensor of head rows, and
its backward applies the transposed rotation. Its operand and its iteration
space differ from the flat codes in one way each, and both are stated here.

**The layout.** `a`, `out` and `dy` hold head rows of `row_width` elements, in
the order `[batch, seq, heads, row_width]`. `row_width` is even, and `h` is
`row_width / 2`. Rows are grouped `heads` at a time, and the group index
repeats every `seq` rows: for head row `r`, the table position is `t = (r /
heads) % seq`.

**The tables.** `cos_table` and `sin_table` are each `[seq, h]`, one row per
position, so the entry of a pair is `cos_table[t * h + d]` and
`sin_table[t * h + d]` for `d` in `[0, h)`. This is the layout of the model's
own tables, so a caller passes them through and copies nothing. Both are
`float` on every device: a rotary table is a constant of the graph, in the
same class as `rstd` and the master weights, so a bf16 build does not narrow
it and the code does not read them through `b`.

**The iteration space.** The flat pointwise codes run one thread per element.
This code runs **one thread per pair**: the pair `(base + d, base + h + d)` of
row `r = j / h`, column `d = j % h`, with `base = r * row_width`. A pair is
one thread's whole job, and that is what keeps `out` allowed to alias `a`: an
element-flat grid would let one thread overwrite the pair half that another
thread is still reading.

The arithmetic, with every operation rounded separately and no contraction:

| | Forward | Backward |
|---|---|---|
| `[base + d]` | `alpha * (a1*c + a2*s)` | `alpha * (dy1*c - dy2*s)` |
| `[base + h + d]` | `alpha * (-a1*s + a2*c)` | `alpha * (dy1*s + dy2*c)` |

`db` is never written: the tables are constants of the graph and not operands
with a gradient. The rotation is linear, so the backward reads `dy` and never
`a`, exactly as `kScale` does.

The code exists because no combination of the flat codes and the row broadcast
expresses it. A pair rotation reads two elements `h` apart, and its multiplier
varies with the table position and not with the row, so neither `out[i] =
f(a[i])` nor `out[i] = a[i / row_width] * b[i]` can state it. The only other
expression was a host loop, which cost a blocking copy of the whole activation
in each direction (`docs/kernels.md`, which asks for the missing primitive
instead).

**Degenerate and rejected calls.** `row_width < 2`, an odd `row_width`, a
`row_width` larger than `count`, a `count` that is not a multiple of
`row_width`, a `count / row_width` that is not a multiple of `heads`, a
non-positive `heads` or `seq`, or a null `cos_table` or `sin_table` is a
**declared error**.
The call rejects with a message naming the values and writes nothing, as
`kRowScale` does. A wrong `heads` or `seq` reads the wrong table position for
every row and every number downstream still looks plausible.

## The accuracy bounds
Every code carries **one declared absolute bound per element**, asserted over
a stated operand envelope. This is the absolute-per-code form, and every
declared bound is an absolute value per element.

| Code | Declared bound (absolute, per element) | Operand envelope the bound is asserted over |
|---|---|---|
| `kScale` | `8e-6` | `abs(alpha) <= 4`, `abs(a) <= 8` |
| `kScaleAdd` | `2e-5` | the above, plus `abs(beta) <= 4`, `abs(b) <= 8` |
| `kGateMul` | `4e-6` | `abs(a) <= 40`, `abs(b) <= 8` (so the gate is in `(0, 1)`) |
| `kReluSquare` | `6e-5` | `abs(a) <= 16` |
| `kSoftcap` | `8e-6` | `abs(a) <= 64`, `alpha` in `[4, 64]` |
| `kExp` | `3e-7` | `a` in `[-88, 0]`, so the output is in `(0, 1]` |
| `kRsqrt` | `1e-6` | `a` in `[0.25, 4]` |
| `kLog` | `2e-5` | `a` in `[1e-30, 1e6]` |
| `kRowScale` | `8e-6` | `abs(a) <= 4` per row scalar, `abs(b) <= 8` |
| `kAffine` | `8e-6` | `abs(alpha) <= 4`, `abs(a) <= 8`, `abs(beta) <= 8` |
| `kSigmoid` | `4e-6` | `abs(a) <= 40`, so the output is in `(0, 1)` |
| `kRotatePair` | `1e-5` | `abs(c), abs(s) <= 1`, `abs(a) <= 8`, `abs(alpha) <= 4` |

Each bound is roughly two units in the last place at the envelope's largest
magnitude, which is what one correctly rounded arithmetic step costs plus the
allowance for a device that contracts a multiply and an add, or that computes
a transcendental in an approximation rather than in a library call. The
envelope is part of the declaration: an absolute bound with no envelope is
meaningless, because the smallest difference a float can represent scales with
the magnitude, and a bound tight enough to be useful at `1e-3` is impossible
at `1e3`.

Outside the envelope a caller owns the bound, and the rule is `2 ulp` of its
output magnitude. Two of the envelopes are load bearing and worth stating
explicitly:

- **`kExp`.** The bound holds because the compositions that call `kExp` shift by
  the row maximum first (`Classifier`'s log-sum-exp) or feed a negated dot
  (`ValueGate`'s sigmoid), so the operand is non-positive and the output is at
  most one. A caller that passes a positive argument gets an output that can
  exceed one by many orders of magnitude, and no fixed absolute bound covers
  that; the shift is not an optimization, it is what makes the bound
  expressible.
- **`kRsqrt`.** The bound holds on the mean square of a normalized row, which
  sits near one. A mean square far outside `[0.25, 4]` means the norm's input was
  not normalized, which is an upstream bug and not a bound failure; the eps in
  the norm keeps the operand off zero, so the reciprocal square root never sees
  an infinite result.

### How a gate asserts a bound

A test for a code asserts the bound, never bit equality:

```text
for each operand set in the code's envelope, over the committed fixture inputs
and the tier's shapes:
    ref = the CPU backend's evaluation of the code's meaning in double precision
    got = the implementation under test
    assert abs(got - ref) <= the declared bound for that code
```

Bit equality is the wrong gate for a transcendental: a device `expf` and a CPU
`std::exp` are both correct and disagree in the last place. It is the right
gate for the codes that contain no transcendental (`kScale`, `kScaleAdd`,
`kReluSquare`, `kRowScale`, `kAffine` and `kRotatePair` contain only
multiplies and adds), and the table above is loose enough to admit both a
contracted and an uncontracted implementation of them, which is deliberate:
the gate is a numeric contract, not a build flag.

### Why absolute per code, and not units in the last place

The evidence is a loss-curve comparison at the tolerance the tree already
commits: `kLossRtol = 1e-5`, `kParamL2Rtol = 1e-4`, `kMarginAtol = 1e-5` in
`tests/numerics_trace.h`. Substitute one code's device implementation for the
reference one at a time and compare the trace's `train_loss` and
`train_grad_norm` records per step. If every substitution stays inside
`kLossRtol`, the set of per-code bounds is admissible.

That comparison is the reason the form is absolute:

- **A per-code bound has to compose into a graph bound.** The trace compares a
  loss, which is an absolute quantity on a known scale (a few units per token).
  An absolute per-code bound adds up into an absolute graph bound with one
  multiplication per layer. A per-code relative bound does not compose without
  knowing the magnitude of every intermediate, which is exactly what a reviewer
  cannot get from the table.
- **`kLog` decides it.** Near one, `log(1 + e)` has an unbounded *relative*
  error and a tiny absolute one. A units-in-the-last-place bound would either
  pass a catastrophically wrong logarithm or fail a correct one, depending on how
  the last-place unit is defined. The absolute form states the truth: the number
  is right to within `2e-5`, and that is all a downstream sum needs.
- **A device cannot be held to a bit pattern it cannot see.** A last-place bound
  is a relative statement about the reference's rounding, so it silently changes
  meaning when the reference changes; an absolute bound is a statement about the
  value.

The cost of the absolute form is the envelope, which is why each bound names
one. An envelope is a claim about the graph, and a claim about the graph is
checkable: the trace asserts every operand stays inside it, and a violation
fails with the record name rather than quietly widening the bound.

### Moving a bound

A tightening is free and still rises the seam version, because a reader can
detect it: the tighter bound is what will fail a device that used to pass. A
loosening rises the version **and** needs the contract-owner review of
`docs/model-bringup.md`, because a loosened numeric obligation is
how a gate turns into decoration. Both movements are recorded in
[the contract versions](#the-contract-versions), and a bound change never
renames a code: the code's meaning is unchanged, only its numeric promise
moved.

## The contract versions

The contract has four independent version numbers. Each one covers a different
surface, each one moves on its own schedule, and none of them implies another.
A reader who needs to know whether two artifacts agree reads the number of the
contract that governs the thing they disagree about.

This section is the authority for the numbers and for the rules that move them.
The design is
[docs/model-bringup.md](model-bringup.md);
this section records the values and the change log, and it is where a contract
extension is written down.

`docs/` holds prose and data and no code. The entry-point inventory lives in
[docs/kernels.md](kernels.md) and is not restated here or in any other
file in this directory: this directory names contracts, `docs/` describes the
tree.

Related material:

- [the capability bits](#the-capability-bits) — the capability vocabulary (one of
  the four contracts below).
- [the block kinds](#the-block-kinds) — the block kind names, part of the spec
  format contract.
- [the pointwise op codes](#the-pointwise-op-codes) — the op-code table and the
  declared accuracy bounds, part of the kernel seam contract.
- [checkpoint-format.md](checkpoint-format.md) — the
  `NCHKPT01` reader policy this section copies.

## The four contracts

| Contract | The version word lives in | Authority for the values | What it covers |
|---|---|---|---|
| Spec format | `spec_version` in `models/<name>/spec.json`; the field list is [docs/model-bringup.md](model-bringup.md) | this section | The closed `ModelSpec` field list, the block kind names of [the block kinds](#the-block-kinds), and the meaning of each field |
| Capability vocabulary | [the capability bits](#the-capability-bits) (the version row at the top of that section) | this section | The bit names a model requirement or a device/build offer. A declaration's build claims are checked against the seam and registrations. Numeric bit *values* live in `include/nanochat/tensor.h` and are not a contract: a program never carries them across a build |
| Kernel seam | The header comment preamble of `include/nanochat/kernels.h` | this section | The entry points, their parameter blocks, the closed `PointwiseOp` code list, and the declared accuracy bound per code in [the pointwise op codes](#the-pointwise-op-codes) |
| Fixture format | The `version` word of the record header, written through `src/data/record_file.h` and read by `tests/oracle_fixture.h` | this section | The record encoding (name, dtype, shape, payload), the record header layout, and the meaning of a record name. It does not cover the set of magic words: a magic names a container, and the version word describes the bytes inside one container |

The four are independent on purpose. Adding a block kind moves the spec format
and leaves the seam alone. Adding an op code moves the seam and leaves the
spec format alone. A model package pinned at spec format 2 runs on a device
pinned at seam 1 without either side learning the other's number: the two
vocabularies meet only through [the capability bits](#the-capability-bits).

## Current versions

| Contract | Current | Previous | Reader acceptance |
|---|---|---|---|
| Spec format | 1 | — (no earlier number was ever written) | A reader accepts spec format 1 and refuses any other number with a named error. There is no previous version to accept yet, because `models/nanochat-default/spec.json` is the first file in the format |
| Capability vocabulary | 3 | 2 | A backend writes vocabulary 3. A reader accepts vocabulary 3 and the previous vocabulary 2, then rejects any other number by name. Vocabulary 3 defines the bit `override_value_gate` kept a name for |
| Kernel seam | 11 | 10 | A backend accepts seam 11, seam 10, seam 9, seam 8, seam 7, seam 6, seam 5, seam 4, seam 3, seam 2 and seam 1. Seam 11 adds `SmearDecodeForward` and `SmearDecodeParams`: one launch reads the cached previous embedding, writes the mixed embedding and the saved sigmoid, and refreshes the cached row, so a decode column stages no activation through the host. Seam 10 adds `SampleTokens` and the `SampleTokensParams` block: one block per row applies the logit softcap and draws one token from a host quantile on the device, so a rollout column copies one token id per row instead of the full vocabulary row. Greedy rows select the argmax and ignore the quantile. Seam 9 adds `QuantizeFp8Both`, which derives one scale and writes the row-major and transposed k-major operands in one cast pass; `QuantizeFp8` stays unchanged. Seam 8 adds the `Fp8Layout` enum and the `rows`, `cols`, and `layout` fields of `QuantizeFp8Params`: a shaped cast writes the transposed k-major fp8 operand directly, so the linear backward runs no separate staging transpose. A call that leaves the shaped fields at zero keeps the flat row-major result of seam 7. Seam 7 adds `SmearNormBackward` and the `SmearNormBackwardParams` block: the fused backward of the embedding smear and the following RMSNorm. Seam 6 adds `CopyRows`, the row-strided device copy a batched decode cache compacts with, and the `kv_pos_stride`, `kv_batch_stride`, and `score_stride` fields of `AttentionParams`. The two KV strides carry a cache layout to attention without a repack, and `score_stride` aligns the score scratch row for the warpgroup GEMM at every context length. Seam 5 adds `OptimizerStage` and the `AdamWGroupArgs` block it takes. Seam 4 adds `SumFp32` and makes `SmearParams::lambda` a `ScalarArg`. Seam 3 adds the `kAffine`, `kSigmoid` and `kRotatePair` op codes and the `table`, `heads` and `seq` fields of `PointwiseParams`. Seam 2 added the two reductions and the `PointwiseParams` block. Seam 1 is the numbered header before that |
| Fixture format | 1 | — (version 1 is the only number ever written) | A reader accepts fixture format 1. The first bump makes 1 the previous version and the acceptance set becomes {2, 1} |

Each in-tree `caps.json` seam pin matches `kKernelSeamVersion`. The contract
check enforces this rule. An out-of-tree backend may pin any seam version in the
reader's acceptance set.

## The rules

Four rules govern every one of the four contracts. They are the rules of
[docs/model-bringup.md](model-bringup.md)
written out for a reviewer to cite.

### Additions are free

A new field, a new block kind, a new bit, a new entry point, a new op code, or
a new magic word costs no deprecation release and no migration. It costs one
thing: the new name must have a stated meaning that the existing names cannot
express, and a reader must be able to see the name and refuse it by name when
it does not implement it.

An addition raises the version number (rule 4) but breaks nothing, because
forward compatibility is refused on purpose. A reader that meets a spec field
it does not know, a block kind it does not implement, a bit it does not
define, or an op code it does not compile rejects it with the name in the
message. It never drops the unknown field, never rounds the unknown kind to a
default, and never treats an unknown code as the nearest one it has: a silence
is worse than a rejection, because a silence produces a run-time lie.

### A removal needs one deprecation release

To retire a name — a block kind, a bit, an op code, an entry point, a fixture
record, or a field:

1. The release that announces it keeps the name working, marks it deprecated in
   the authority file, names its replacement, and raises the contract version.
2. The next release removes it and raises the version again.

During the announcing release readers accept both the current version and the
previous one (rule 4), so a file, a backend, or a fixture produced before the
announcement still reads. A removal that skips the announcement release is a
breaking change to every model package and every backend at once, and it is
rejected in review for that reason alone.

A retired name is never reused for a different meaning. It stays burnt, like a
retired syscall number.

### A meaning change needs a new name

If the computation behind a name changes, the name changes. A block kind that
computes something else is a new block kind. An op code with a different
arithmetic is a new op code. A capability bit with a different obligation is a
new bit. A field whose units or interpretation change is a new field.

The reason is the golden trace. A fixture, a tolerance, and a plan all name a
meaning. Re-pointing a name at a new meaning silently invalidates every
fixture that used it, and it turns a numeric regression into an argument about
which side is wrong. A new name makes the old fixtures refuse to load rather
than compare against the wrong arithmetic.

The old name then follows rule 3.2 to its retirement, or it stays in place
with its original meaning, which is what a compatibility shim looks like here.

### A version rises only with a change a reader can detect

A version number is not a commit counter. It moves when the input space of a
reader changed in a way the reader can observe, and it does not move
otherwise. A re-worded comment, a typo fix, a reordered table, a file move, or
a new paragraph of prose moves nothing. A new name, a retired name, a changed
shape, a changed meaning, or a changed numeric obligation moves the number of
the contract that owns it.

## What a reader can detect, per contract

| Contract | Rises on | Does not rise on |
|---|---|---|
| Spec format | A field appears; a field retires; a field's meaning or units change (which also needs a new name, rule 3.3); a block kind name appears or retires | A change to the *value* of a field inside one model package, which is that model's data and not the format; a tolerance value, which is the model's numeric contract; a re-wording in [the block kinds](#the-block-kinds) that leaves every meaning identical |
| Capability vocabulary | A bit appears or retires; a bit's obligation changes (new name, rule 3.3) | A bit *value* changing in `tensor.h`, because no program carries a value across a build and the mask is never persisted; a `caps.json` declaring fewer bits than before, which is that device's declaration |
| Kernel seam | An entry point appears, changes its parameter block, or retires; an op code appears or retires; a declared accuracy bound in [the pointwise op codes](#the-pointwise-op-codes) changes | A comment change; a backend's implementation change that honours the same signature and bound; a per-device choice of tile size, which no caller can see |
| Fixture format | The record header layout changes; the record encoding changes; a record name's meaning changes; a magic word's container gains a field | A new magic word for a new container, because the version word describes the bytes inside one container and not the set of containers; new records added to an existing container; a regenerated payload whose values moved inside tolerance |

Two consequences worth stating because reviewers ask:

- A loosening of an accuracy bound or of a tolerance is a detectable change, so
  it rises the version of the contract that owns it, and a tolerance loosening
  additionally needs the contract-owner review of
  [docs/model-bringup.md](model-bringup.md).
  A loosening that moves no version number and cites no review is the
  self-certification the isolation gate exists to prevent.
- A tightening of an accuracy bound is free (rule 3.1) and still rises the
  version, because a reader can detect it: a tighter bound is what will fail a
  device that used to pass, so the number must move for the failure to be
  diagnosable.

## The precedent: `NCHKPT01`

[docs/checkpoint-format.md](checkpoint-format.md) already runs this
policy on a real container, and every one of the four contracts above copies
it:

> One format. Magic `NCHKPT01`. Writers write version 1; readers accept version
> 0 and version 1.

> The `version` word is the only difference between the writers; they all use
> the one container.

> `NCHKPT01` is the only container the project writes, and the `version` word
> says which layout inside it a file carries […] Reads accept both versions.

Three properties carry over unchanged:

- **Writers write the current version and only the current version.** There is
  no compatibility writer and no version-selecting flag. A model package writes
  the current spec format, a backend declares the current vocabulary, and the
  fixture generator writes the current fixture format.
- **Readers accept the current version and the previous one.** The acceptance
  set is written down beside the number, in the row of [current versions](#current-versions), and it shrinks from
  the bottom one release after each bump. This is what makes rule 3.2's
  deprecation window real rather than ceremonial.
- **The number is a word in the data, not in a build setting.** A compiler flag
  cannot tell a reviewer which contract a fixture was produced under. The seam
  version is the one exception, and it is in a comment in the header precisely
  so that it is read by a human and not by a preprocessor.

## Change log

One row per version movement. A row names the contract, the movement, the
change, and the reason the movement was worth stating. A movement with no
reason is a movement that was not reviewed.

| Contract | Movement | Change | Why |
|---|---|---|---|
| Fixture format | — → 1 | The record encoding, its version word, and the four magic words (`NANOORC1`, `NANOEVL1`, `NANOTOK1`, `NANONUM1`) | none: predates this campaign |
| Kernel seam | 0 → 1 | `RowReduce` and `SpanReduce` added; `PointwiseForward`/`PointwiseBackward` take a `PointwiseParams` block instead of a scalar argument list; `kExp`, `kRsqrt`, `kLog`, `kRowScale` added to the closed `PointwiseOp`; the accuracy bound per code becomes a seam obligation | The primitive tier's first shape: two reductions and the pointwise block |
| Capability vocabulary | — → 1 | The fifteen bit names of [the capability bits](#the-capability-bits) replace the ad-hoc booleans on `Caps` | [the capability negotiation](emulation-engine.md#the-device-answer) rules 1 to 3: the mask, the declaration, the named rejection |
| Capability vocabulary | 1 → 2 | The backend build supplies the primitive-tier, stateful, and registered-override bits. `caps.json` keeps checked feature claims, removes the duplicate `stateful` array and precision booleans, and marks `override_value_gate` deprecated for one release | One mask source per fact, with a two-way check between build offers and declaration claims |
| Capability vocabulary | 2 → 3 | `override_value_gate` returns as bit 16 of `include/nanochat/tensor.h`, with a backend registration behind it and `caps.json` carrying the claim. No other name, bit, or order moves | The deprecation release is served and the family it named now exists: the value gate's two pointwise passes are below the traffic floor at every shape of this model, so the primitive composition cannot run on a device at all |
| Spec format | — → 1 | The first `models/nanochat-default/spec.json`: the closed `ModelSpec` field list ([the model description](model.md#the-model-description)) and the block kind names of [the block kinds](#the-block-kinds) | The block kinds, and where a kind's implementation lives |
| Kernel seam | 2 → 3 | `kAffine`, `kSigmoid` and `kRotatePair` added to the closed `PointwiseOp`; `table`, `heads` and `seq` added to `PointwiseParams`; three new accuracy bounds in [the pointwise op codes](#the-pointwise-op-codes) [what a reader can detect, per contract](#what-a-reader-can-detect-per-contract). No entry point moves | [when a composition cannot express its backward](kernels.md#when-a-composition-cannot-express-its-backward) of the design: when a composition needs an operation the primitive set lacks, add the primitive and do not keep a host leg. An addition under [additions are free](#additions-are-free), so no deprecation release and no decision record beyond this row |
| Kernel seam | 6 → 7 | `SmearNormBackward` and its `SmearNormBackwardParams` block added. The old `SmearBackward` and `RmsNormBackward` entries stay | The embedding smear and the following RMSNorm share the same row and the same saved statistic. One fused kernel removes the `de` intermediate and the two serial reductions of the smear backward. An addition under additions are free, so no deprecation release |
| Kernel seam | 7 → 8 | `Fp8Layout` and the `rows`, `cols`, and `layout` fields of `QuantizeFp8Params` added. No entry point moves and no default call changes its bytes | The input-gradient and weight-gradient fp8 operands need a k-major layout. The shaped cast writes the transposed layout in one pass instead of quantizing and then running a separate transpose over the bytes. An addition under additions are free, so no deprecation release |
| Kernel seam | 10 → 11 | `SmearDecodeForward` added with the `SmearDecodeParams` block (`rows`, `hidden`, `channels`, and the `ScalarArg` lambda). It reads the current and cached previous embedding, writes the mixed `x0` and saved `sig`, and refreshes the cached row | The decode graph staged the current embedding, cached embedding, and smear gate through the host and copied the mixed embedding back every token column. One device launch removes all host copies for the smear without changing the training path. An addition under [additions are free](#additions-are-free), so no deprecation release |
| Kernel seam | 9 → 10 | `SampleTokens` added with the `SampleTokensParams` block: `rows`, `vocab_size`, `padded_vocab_size`, `softcap`, `temperature`, and `top_k`; the caller passes one host quantile per row and receives one host token id per row | The decode path copied the whole vocabulary row to the host and ran softcap and softmax on the CPU for every token column. One device block per row removes the copy and the host loop without changing the logits or the training graph. An addition under [additions are free](#additions-are-free), so no deprecation release |
| Kernel seam | 8 → 9 | `QuantizeFp8Both` added with the same `QuantizeFp8Params` descriptor and explicit row-major and transposed destinations. `QuantizeFp8` stays unchanged. No existing entry moves and no default call changes its bytes | The linear forward and backward need both operand layouts. One amax pass and one cast pass write both layouts with one shared scale, so the backward reuses the forward operands and pays no second cast or staging transpose |
| Kernel seam | 5 → 6 | `CopyRows` added, and `AttentionParams` gains `kv_pos_stride`, `kv_batch_stride`, and `score_stride`. No existing entry moves and no pointer changes type | A batched decode cache stores positions and rows in its own layout and compacts a finished row with a row-strided copy; the attention forward reads that layout through the two strides, and the score stride pads the GEMM row to its sixteen-byte boundary so a decode step at any context length runs on the one device GEMM path |
| Kernel seam | 4 → 5 | `OptimizerStage` added, with the `AdamWGroupArgs` block it takes and the `MuonGroupArgs` block it states a Muon half with. `AdamWUpdate` and `MuonUpdate` keep their names, their buffers, and their arithmetic, and the joint entry computes each record as those entries do. No other entry point moves, no pointer changes type, and no fixture byte changes | The optimizer stage issues two halves that share no buffer. AdamW streams about 5.3 GB of traffic at the `anchor_medium` profile and the Muon products reach 0.65 of their compute bound, so a step that issues them one after the other leaves the memory system idle under the products. One call states both, so a backend can run them at the same time, and one call also states the Muon half alone. An addition under [additions are free](#additions-are-free), so no deprecation release |
| Kernel seam | 3 → 4 | `SumFp32` added, and `SmearParams::lambda` becomes a `ScalarArg`. No other entry point moves | The last blocking host traffic of a training step: the per-row loss copy, once per micro-batch, and the scalar readback the optimizer no longer makes. Neither change moves a pointer's type or alters a composition's arithmetic, so a seam-3 backend still resolves |
| Fixture format | 1 (unchanged) | This change alters no fixture byte. If a reader change needs a bump, the Oracle node implements the current-and-previous acceptance and reports the row for [current versions](#current-versions) and [change log](#change-log) rather than editing this directory | — |

The seam row is deliberately one row, not two. [contract versioning](model-bringup.md#contract-versioning) puts one
number on the whole seam, so the reductions and the pointwise change land
under one bump; a second bump for the second half of the same contract change
would tell a backend author to do two migrations where there is one.

## What this file does not do

- It does not list entry points. That inventory is
  [docs/kernels.md](kernels.md); a second copy here is the drift
  [docs/model-bringup.md](model-bringup.md)
  warns about.
- It does not hold the bit meanings. Those are in
  [the capability bits](#the-capability-bits), one table per bit, because a bit's
  obligation is read per bit and not in a version table.
- It does not hold the argument in full. Each movement above states its reason in
  one row, and the document that owns the subject holds the argument.
- It does not name a model or a device. The contract does not know either axis
  (`docs/model-bringup.md`, Rule 1).
