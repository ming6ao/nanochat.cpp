# Precision policy

One build has one compute type. The tree uses fp32 and bf16 only, holds no
fp16 code, and keeps every persistent buffer in fp32. The fp8 tier is opt-in
on Hopper and Ada, and it computes in bf16.

Select the tier with a build configuration:

```bash
tools/nanochat build                                  # fp32 CPU product
tools/nanochat build --backend=cuda                   # fp32 CUDA product
tools/nanochat build --config=bf16                    # bf16 compute, fp32 state
tools/nanochat build --backend=cuda --config=bf16     # bf16 CUDA product
tools/nanochat build --backend=cuda --config=hopper   # sm_90, bf16 compute
tools/nanochat test --config=bf16
tools/nanochat roofline --device h100 --precision bf16 --layers 20
```

## The rule

Use one rule for every device:

1. Use fp32 for the compute on Turing and the central processing unit.
2. Use bf16 for the compute on Ampere and newer.
3. Keep the persistent state in fp32 on every device.
4. Do not use loss scaling. Neither fp32 nor bf16 needs it.

### Where a precision decision lives

The build selects the precision, so a source must not test the numeric define.
Use one of these three forms, and no other:

| Form | Use it for | Example |
|---|---|---|
| `select()` on `srcs` or `deps` | A whole source that only some precisions need | `backends/cuda/gemm/BUILD.bazel` |
| `if constexpr (kComputeIsBf16)` | A branch in a source that compiles in every precision | `TryGemmTile` in `backends/cuda/gemm.cu` |
| `#if` on a compiler fact | `__CUDACC__`, `__CUDA_ARCH__`, or an include guard | `backends/cuda/kernels/attention.cu` |

A precision set is not a boolean. Each package names the precisions its sources
serve in its own `BUILD.bazel`, so a fourth precision changes the packages
that serve it and no other file. `//backends/cuda/kernels:attention` shows the
shape: one key per precision in the `select()`, plus a stand-in source for the
builds where the caller must still link a symbol.

`tools/nanochat lint` rejects a preprocessor test of `NANOCHAT_PRECISION`
outside `include/nanochat/tensor.h`. That header holds the range and the
extension steps for a new value.

## Why fp16 is gone

fp16 is the only format with a small exponent range.

- bf16 has the fp32 exponent range. A tiny gradient does not underflow, so bf16
  needs no loss scaling.
- fp16 has five exponent bits. A tiny gradient underflows, so fp16 needs loss
  scaling and fp32 gradient storage.
- On Turing, fp16 is the only accelerated format and there is no bf16. The fp16
  peak is 65 TFLOP/s against 8.1 TFLOP/s in fp32.

One GPU gains from fp16: the Turing T4. The gain costs a second compute type,
a second storage tag, a loss-scaling project, an emulator header, and a second
test leg. The bf16 path replaces that build and needs no loss scaling. The
PyTorch reference makes the same choice and uses fp32 on pre-Ampere hardware
(`nanochat/common.py`).

## Device capabilities

The rates are per device and dense, and each one is declared in
`backends/<name>/caps.json`: the fp32 CUDA-core rate, the bf16 tensor-core rate
or 0 when the GPU has no bf16, and the fp8 tensor-core rate or 0. [the device
limit table](roofline.md#the-device-limit-table) states the fields of a
declaration and how `src/spec/device_profile.cc` derives one row from it.

The device table carries no fp16 field, and the estimator has no fp16 mode.

## Policy per target

| Target | Arch | Compute | Persistent state | Config |
|---|---|---|---|---|
| Central processing unit and continuous integration | none | fp32 | fp32 | default |
| Kaggle T4 | sm_75 | fp32 | fp32 | `--config=cuda --@rules_cuda//cuda:archs=sm_75` |
| H100 | sm_90 | bf16 | fp32 | `--config=hopper` |

A simulated Hopper build adds the engine to the device build:
`--config=hopper --config=sim`. `--config=bf16` selects the bf16 compute type
on any architecture.

## The storage rule

This rule applies to fp32, bf16, and fp8.

Keep these buffers in fp32:

- the master weights;
- the parameter gradients;
- the optimizer moments;
- the norm statistics and the attention statistics;
- the loss, the softmax, and the row reductions.

Use the compute dtype for the activations, the GEMM operands, and the
key/value cache.

bf16 has seven mantissa bits, and a parameter update needs more precision than
that. bf16 has the fp32 exponent range, so no scale is necessary.

The checkpoint container is a storage format. It stores fp32 or bf16 records,
and the record dtype is separate from the build compute type. Store the
canonical checkpoint in fp32. A bf16 container is a derived compact artifact.
The `DType` codes 0, 1, and 2 stay; code 3 belonged to `kFp16` and stays
reserved.

This rule is stricter than the reference. The reference keeps matrix
parameters in fp32 but casts the embeddings to the compute dtype
(`gpt.py`), so its embedding gradients are bf16. This tree keeps every
parameter gradient in fp32.

A bf16 build needs a mixed GEMM. The weight-gradient GEMM reads bf16 operands
and writes an fp32 result, through `cublasGemmEx` with `Atype = Btype =
CUDA_R_16BF`, `Ctype = CUDA_R_32F`, and `CUBLAS_COMPUTE_32F`.

## The bf16 compute path

The tree has the `Bf16` type, the `DType::kBf16` tag, device-profile bf16
support, and bf16 peak rates. The compute path follows this contract:

- Keep master weights, parameter gradients, optimizer state, loss values, and
  reduction statistics in fp32.
- Store parameter compute copies, activations, activation gradients, GEMM
  operands, and the key/value cache in bf16.
- Accumulate GEMM products and reductions in fp32. Store activation outputs as
  bf16, and store weight-gradient outputs as fp32.
- Accumulate embedding gradients directly into fp32 parameter-gradient buffers.
- Round each stored bf16 value to nearest-even. Do not use loss scaling.

The mechanism:

- `ComputeType` is chosen at build time. `include/nanochat/tensor.h` maps
  `NANOCHAT_PRECISION` to `BuildPrecision`: `float` for fp32, and `Bf16` for
  bf16 and fp8.
- `GradientType` is fp32 in every build, so a parameter gradient is never bf16.
- `Caps::Supports(DType::kBf16)` reads the `bf16` bit in `feature_mask`.
  `Caps::Supports(DType::kFp8E4M3)` reads `fp8_storage`; the arithmetic gate
  reads `fp8_gemm`. `DeviceProfile::supports_fp8` describes the scaled fp8 path.
  `Model::Create` fails fast when the build compute type is not supported.
- The CPU reference stores bf16 where the compute type is bf16 and accumulates
  in fp32 or double, so the CPU records the same rounding the device does.
- `Gemm` uses `cublasGemmEx` with `CUDA_R_16BF` operands and
  `CUBLAS_COMPUTE_32F`. `GemmWgrad` writes an fp32 result.
- `AtomicAddDev` gains a bf16 compare-and-swap form, because a half-word write
  cannot use the native atomic add.
- `AdamWUpdate` and `MuonUpdate` read fp32 gradients, keep fp32 moments, and
  write the bf16 compute copy.
- `CollectModelRecords` reads the master, a load writes the master and rebuilds
  the compute copy, and a load accepts an fp32 or a bf16 record in any build.
- `Model.dtype` and `TensorView.dtype` report the compute type, and the
  parameter view reads and writes Python floats in both builds.

## Testing a bf16 build

A bf16 build cannot reproduce a committed fp32 *trajectory*: each step of a
parity fixture trains from the previous step's parameters, so a build that
rounds differently separates from the record and never returns. The measured
bf16 error is a parameter L2 of `0.552` after the fixture's twenty steps,
against a bound of `1e-3`.

The first step is different in kind, because it starts from the fixture's own
parameters. A bf16 build therefore compares step 0 and the first step of
`//tests:train_parity_test` and `//tests:sft_step_parity_test`, with a bound
twice the measured first-step error, and it states that it does not compare the
final-parameter record. `tests/param_stage.h` states the rule and
`//tests:precision_bf16` runs the legs.

Two schemes give a low-precision build a verdict. The tree uses the cheaper one
wherever it holds.

The first scheme is a reference golden of the same precision. The oracle phase
has one. `debug_state_bf16.bin` is written by `tools/dump_fixtures.py oracle
--precision bf16` from the reference's own bf16 path on the CPU, and
`//tests:oracle_test` and `//src/graph:model_oracle_test` compare it.

The second scheme needs no new bytes. A low-precision build compares the fp32
golden through a measured cross-precision band, and it states what it does not
compare. A trajectory is the part that cannot cross, because each step trains
from the previous step's parameters. A low-precision build therefore compares
step 0 and the first step, and it prints the rest of the record set as recorded
and not compared.

| Phase | Gate | How a bf16 build earns its verdict | Measured |
|---|---|---|---|
| Oracle | `//tests:oracle_test`, `//src/graph:model_oracle_test` | a bf16 golden of its own | forward `1.22e-4`, backward `1.71e-3` |
| Training | `//tests:train_parity_test` | cross-precision band, first step | loss `2.98e-4`, parameter L2 `4.99e-3`, gradient norm `1.1e-3` |
| Evaluation | `//tests:score_parity_test` | cross-precision band | negative-log-likelihood ratio `2.68e-3`, focused-logit ratio `6.8e-3` |
| Generation | `//tests:generate_parity_test` | exact identifiers | identical on every committed step |
| Reinforcement | `//tests:rl_parity_test` | recomputed from the fixture's own integers | loss and gradient norm exact |
| Supervised step | `//tests:sft_step_parity_test` | cross-precision band, first step | loss `3.1e-6`, parameter L2 `4.13e-3`, gradient norm `2.5e-3` |
| Supervised loop | `//tests:sft_loop_parity_test` | recomputed from the fixture's own integers | schedule `5.96e-8` |
| Supervised driver | `//tests:sft_parity_test` | cross-precision band | loss `4.06e-3`, bits per byte `9.73e-5` |

So one golden of the cube exists: five phases compare the fp32 file, and one
phase has a golden of its own. `tools/nanochat test //tests:precision_bf16
--config bf16` runs every row of that table.

fp8 takes no parity golden. The reference converts nothing on the fixture model:
`src/graph/fp8_policy.h` converts a matrix multiply only when both dimensions are
divisible by 16 with the smaller at least 128, and this model is hidden 32 with
vocabulary 64. An fp8 golden would be a byte-for-byte duplicate of a bf16 one,
which is a duplicate and not a case. The fp8 verdict is the fp8 section of the
numeric trace, whose model of hidden 384 and vocabulary 512 has every multiply
eligible. `tools/dump_fixtures.py --precision fp8` refuses, and it names both
facts.

`//tests:sft_parity_test` drives the whole loop through the real binary. A bf16
build compares the loss curve and the bits per byte through the band above, and
it prints that it does not compare the final parameter record. It needs no GPU,
it costs about 40 ms, and it carries no tag, so the T0 loop runs it in every
precision.

The in-build two-path checks run in both builds with a precision-aware bound, so
they need no golden at all.

The integration leg is the chain:
`python/nanochat_cpp/pipeline.py` runs base, SFT, RL, and eval on a bf16
build, and the Modal H100 leg of `tools/modal/app.py` runs that chain on real
Hopper silicon at `sm_90`. The T4 leg is the fp32 control: the same job at
fp32 on `sm_75`, so the two reports differ in precision and in nothing else
the job sets.

## Limits

- **The T4 is the Kaggle target, and Turing has no bf16.** It runs fp32 at 8.1
  TFLOP/s. Do not restore fp16 and do not start a loss-scaling project; reduce
  the model size instead.
- **The attention kernel does not use tensor cores today.** It runs at the fp32
  rate in either build, so the realized T4 loss is below 8 times.
- **The fp32 build stays the correctness gate.** Every fp32 test keeps its
  recorded tolerance. A bf16 build now carries a verdict of its own in every
  phase, and it never skips.
- **The precision is a build decision.** There is no runtime precision switch
  ([../README.md](../README.md) § What this is not).

## The fp8 tier

The fp8 tier is `--config=fp8`. It computes in bf16 with fp8 GEMM operands,
and it requires compute capability 8.9 or 9.0. Hopper reports 9.0 and Ada
reports 8.9. Ampere reports 8.0, and its tensor cores have no fp8 mode.

### Goal and scope

Apply fp8 to the matrix multiplies, keep every other layer in bf16 or fp32,
and keep every persistent value in fp32. The parity target is the reference
`--fp8` path in `nanochat/fp8.py`.

### What the tree holds

`backends/cuda/kernels/fp8.cu` holds the parallel quantize passes, the
dual-layout cast, and the shared rounding rule. `GemmScaledFp8` runs through the
hand warpgroup body in `backends/cuda/gemm.cu`, with the 128-byte swizzle and
the three dense operand forms. `src/graph/fp8_policy.h` decides which operation
is eligible, which weight gradients take the fp8 path, and holds the saved
operand caches. The linear forward calls `QuantizeFp8Both`, and the backward
reuses the saved row-major and transposed operands and the weight cache. A
near-square linear keeps the dense weight gradient and casts only one layout of
its activation and output gradient. The vectorized dual cast owns a 64 by 64
tile and reads the source once per tile. The CPU reference keeps the full fp8
policy of its committed numeric trace. The CPU backend rounds fp8 values
without a GPU, and the H100 and H200 declarations promise the `fp8_storage` and
`fp8_gemm` pair.

### The precision tier

#### The storage tags

`DType` gains `kFp8E4M3` and `kFp8E5M2`, one byte each. The existing tags keep
their values, and `kComputeDType` does not change, so the on-disk contract
does not change. The checkpoint container stays fp32.

| Format | Exponent bits | Mantissa bits | Largest value | Use |
|---|---|---|---|---|
| E4M3 | 4 | 3 | 448 | Forward operands |
| E5M2 | 5 | 2 | 57344 | Backward operands |

Use the finite encoding. The reference calls it `torch.float8_e4m3fn`, and
cuBLAS names it `CUDA_R_8F_E4M3`. This form has no infinity. `E4M3FNUZ` is a
different encoding with a different bias and no negative zero, and the two
must never mix.

#### The rule that keeps the rest in fp32

The rule of [the GEMM seam](#the-gemm-seam) applies unchanged: master weights,
parameter gradients, optimizer moments, and every statistic stay fp32. Use fp8
only for the GEMM operands and the activations that feed them.

An fp8 value carries a scale, and the scale is a separate fp32 device scalar.
Never fold the scale into the loss. The logits tensor takes the compute type,
and the softcap, the softmax, the cross-entropy, and every reduction stay
fp32.

### Scaling

#### The scale rule

fp8 has few mantissa bits, so a raw cast loses most of the range. Apply one
scale to each operand, derived from the largest absolute value of the tensor.

```text
fp8_max = 448        for E4M3
fp8_max = 57344      for E5M2

scale   = fp8_max / max(amax, 1e-12)
scaled  = clamp(value * scale, -fp8_max, fp8_max)
fp8     = cast(scaled)
value  ~= fp8 / scale
```

Three points matter.

1. **The clamp is required.** A cast without the clamp does not saturate. In the
   `E4M3FN` encoding a large value overflows to NaN, so the reference clamps to
   `fp8_max`.
2. **The `1e-12` floor is required.** An all-zero tensor has an amax of zero,
   and the scale would be infinite.
3. **Two names exist for the same number.** The kernel writes the multiplier.
   The `cublasLt` scale pointer is the dequantization value, so it takes
   `1 / scale`.

Use one scale per tensor. This is the tensorwise mode, and it is the reference
default and the only recipe the reference implements. A rowwise scale needs a
kernel of its own and is later work.

The GEMM receives the scale as a pointer, so the tensor core applies it during
the multiply and the host pays for no second pass. Round to nearest with ties
to even, once, in the shared function of `include/nanochat/fp8.h`, so the
central processing unit, the emulator, and the device agree.

#### The amax source: dynamic

The scale comes from the amax of the operand in the same step. The tree keeps
no amax history and no decay:

1. Measure the amax of the tensor on the device.
2. Derive the scale on the device, with the floor above.
3. Cast the tensor with that scale, in the same fused kernel.
4. Keep the fp8 tensor and its scale for the step, and reuse them for every GEMM
   that reads the tensor.

Dynamic scaling is what the reference does, so parity is direct. The estimator
prices the cast at five bytes of traffic per element: measure, then read and
write. There is no persistent state, so a resume reproduces exactly.

The host never reads the amax, so no device synchronization occurs. A delayed
amax history with a decay is the NVIDIA Transformer Engine scheme. It saves
one read of the operand and needs its own parity record.

#### Where the scales live

Store the fp8 operand and its scale in the workspace beside the tensor they
describe. The slot list stays static, with one byte slot per quantized tensor
and one fp32 slot per scale. Each block saves the transposed activation and the
two weight layouts across forward and backward. The weight cache is invalidated
when an optimizer updates a parameter or a checkpoint reloads one. The
checkpoint stores no scale state, because the scale is derived within the step.

### The GEMM seam

#### The new entry point

The existing entry point takes `ComputeType` pointers. A second entry point
carries scaled fp8, so the Turing and CPU backends keep one code path:

```cpp
struct ScaledGemmParams {
  int m, n, k, batch_count;
  float alpha, beta;
  bool transpose_a, transpose_b;
  bool fast_accum;       // reduced-precision reduction; forward only
  const float* scale_a;  // the dequantization value, 1 / scale
  const float* scale_b;
};

void GemmScaledFp8(GemmMode mode, const ScaledGemmParams& params,
                   const std::uint8_t* a, const std::uint8_t* b, float* c);
```

Four design points matter:

1. The accumulator and the output stay fp32. `C` is `float*`.
2. The operand type is `std::uint8_t*`, not `ComputeType*`, so the header holds
   no vendor type ([build.md](build.md#dependency-invariants) rule 3).
3. There is no C scale. The caller passes `beta = 0` for a pure overwrite.
4. `transpose_a` and `transpose_b` describe the logical layout. The backend maps
   them to the `cublasLt` stride triplets.

`include/nanochat/kernels.h` is frozen and architect-owned. This change is
additive, so it follows the evolution rules of
[model-bringup.md](model-bringup.md).

#### The cuBLASLt call

Only `cublasLtMatmul` accepts the scale pointers:

1. Create a matrix layout for A, for B, and for C.
2. Create a matrix multiply descriptor.
3. Set the scale pointers on the descriptor.
4. Ask for a heuristic with `cublasLtMatmulAlgoGetHeuristic`.
5. Call `cublasLtMatmul`.

| Field | Value |
|---|---|
| A type, B type | `CUDA_R_8F_E4M3` in the forward, `CUDA_R_8F_E5M2` in the backward |
| C type | `CUDA_R_32F` |
| Compute type | `CUBLAS_COMPUTE_32F` |
| Scale type | `CUDA_R_32F` |
| Scale attribute | `CUBLASLT_MATMUL_DESC_A_SCALE_POINTER`, `..._B_SCALE_POINTER` |
| Fast accumulation | `CUBLASLT_MATMUL_DESC_FAST_ACCUM`: on in the forward, off in the backward |

Fast accumulation changes the numerics. The reference sets
`use_fast_accum=True` in the forward and `False` in the two backward GEMMs,
and the fp8 parity bounds record the setting. `cublasLt` ships with the CUDA
toolkit, so it is not a new third-party dependency. The backend gains one link
edge, `@cuda//:cublasLt`.

`cublasLtMatmul` needs a workspace for some algorithms. Use the existing
workspace allocator, and size the request from the heuristic.

#### The capability gate

`Caps::Supports(DType::kFp8E4M3)` reads `fp8_storage`. The scaled GEMM gate
reads `fp8_gemm`, and `DeviceProfile::supports_fp8` describes the scaled fp8
path. `Model::Create` checks the build's compute type beside this gate.

A build with fp8 on a device without support must fail when the model is
created. Do not fall back at runtime, because
../README.md § What this is not forbids a runtime precision
branch. The host toolkit must be CUDA 11.8 or newer, and the pinned toolkit is
CUDA 12.0.

### The layer set

#### The rule from the reference

The reference applies `--fp8` through a module filter. A matrix multiply
converts when all three conditions hold:

1. it is a matrix multiply;
2. both dimensions are divisible by 16;
3. the smaller dimension is at least 128.

The first condition excludes the gather, the row kernels, and the optimizer.
The second is a hardware requirement of the fp8 tensor core. The third
excludes the small gate matrices, which lose more than they gain.

The token embedding and the value embeddings are gathers, so they never
convert. The reference casts them to the compute type for the forward and
keeps the fp32 master. `src/graph/fp8_policy.h` implements the rule as the one
assignment.

#### The assignment at depth 24

| Operation | Precision | Reason |
|---|---|---|
| `c_q`, `c_k`, `c_v`, `c_proj` | fp8 | A matrix, and both dimensions are 1536 |
| `mlp.c_fc`, `mlp.c_proj` | fp8 | A matrix, 1536 by 6144 |
| the language-model head | fp8 | A matrix, 1536 by 32768 |
| the logits tensor | the compute type (bf16) | the GEMM writes the compute type |
| the softcap and the softmax | the compute type; the statistics fp32 | a row kernel, and the reduction stays fp32 |
| the loss | fp32 | the loss must stay fp32 |
| `ve_gate` | bf16 | the output width is 12, below 128 |
| `smear_gate` | bf16 | the output width is 24, below 128 |
| the embedding | bf16 | a gather, not a matrix multiply |
| `rms_norm`, rope, `qk_prep` | bf16 | a row kernel |
| the attention | bf16 | the reference attention engine runs the compute type |
| the value residual and the backout | bf16 | a row blend |
| AdamW and Muon | fp32 | the optimizer state stays fp32 |
| the gradient all-reduce | fp32 | the reduction operand stays fp32 |

A weight has three forms: the fp32 master, the fp8 operand, and the fp8 scale.
Keep the fp8 operand and the scale as workspace slots, and rebuild them once
per step. Do not build a separate bf16 copy of an eligible weight.

#### The two costs that come with fp8

1. **The cast.** One kernel per operand measures the amax, computes the scale,
   and writes the fp8 value. A fused single-layout kernel moves about five
   bytes per element. The dual-layout `QuantizeFp8Both` kernel moves about six
   bytes per element and writes both layouts from one amax pass and one cast
   pass. The amax pass reduces each block with one warp-shuffle maximum and
   one barrier, and caps the grid at 1024 blocks. The vectorized fast path
   reads two aligned sixteen-byte source vectors per thread, converts sixteen
   values once, and writes a sixteen-byte vector to each layout. A shape
   outside the 64-byte tile or alignment rule takes the scalar fallback. An
   unfused sequence of calls moves six times that, and it makes fp8 slower than
   bf16. Fuse the amax, the scale, and the cast.
2. **The layout.** The fp8 GEMM engine requires operand A row-major and operand
   B column-major. The forward cast writes both layouts of each weight and, for
   a shape whose weight gradient uses fp8, both layouts of the activation. The
   backward reuses them, so one cast serves all three GEMM forms and no step
   runs a separate staging transpose. A near-square shape casts only the
   requested layout of its activation and output gradient.

#### The evaluation precision

Evaluation and generation run in the compute type, not in fp8. The reference
disables fp8 around every evaluation call, because an fp8 forward changes the
sampled logits. Match it: do not build fp8 operands on the evaluation path. An
`eval` path that runs fp8 needs a new decision and a new parity record.

### The backward pass

The backward pass has two matrix multiplies per weight. Both need fp8 operands
for the rate, and both need an fp32 accumulator.

| Call | Operand A | Operand B | Accumulator | Output |
|---|---|---|---|---|
| Forward | the activation, E4M3 | the weight, E4M3 | fp32 | the compute type |
| Input gradient (dgrad) | the output gradient, E5M2 | the weight, E4M3 | fp32 | the compute type |
| Weight gradient (wgrad) | the output gradient, E5M2 | the activation, E4M3 | fp32 | fp32 |

E5M2 has a wider range, and a gradient has a wider spread than an activation,
so the gradient operand takes E5M2. Both gradient GEMMs share the
output-gradient operand and its scale. The input gradient is an activation for
the next layer, so it takes the compute type; the weight gradient is a
persistent parameter gradient, so it stays fp32.

Four hazards follow:

1. **The layout.** The hand fp8 body accepts only k-major operands, and the
   three GEMMs need the layouts below.

   | GEMM | Operand A | Operand B |
   |---|---|---|
   | Forward | the activation, row-major | the weight transpose, column-major |
   | Input gradient | the output gradient, row-major | the weight, column-major |
   | Weight gradient | the output gradient transpose, row-major | the activation, column-major |

   `QuantizeFp8Both` writes the row-major and transposed k-major layouts from
   one cast pass. The forward uses the row layout, the input gradient uses the
   transposed weight, and the weight gradient uses the transposed activation.
   The backward reuses the saved forward operands and casts only the output
   gradient, once, into both layouts.
2. **The scale direction.** The wgrad operand is an activation that the forward
   pass already quantized. Reuse its scale, and do not compute a second scale
   for the same tensor in one step.
3. **The cast count.** An operand that the forward pass already quantized must
   not be quantized again. Reuse the stored fp8 tensor and its scale.
4. **The shared output gradient.** One output gradient feeds both gradient
   GEMMs of a layer. Quantize it once per layer, and pass the same tensor and
   scale to both.

Set fast accumulation off in both backward GEMMs. Keep the parameter gradient
in fp32 from the moment the fp32 accumulator writes it, and never quantize it.

#### The weight-gradient shape rule

The fp8 weight gradient casts the saved activation and the output gradient into
transposed layouts. Those casts cost more than the dense bf16 weight gradient
saves on a near-square matrix. `Fp8WgradEnabled` in `src/graph/fp8_policy.h`
therefore takes fp8 only when the long axis is at least four times the short
axis. On the production shapes `q+proj` (1280 by 1280) and `kv` (1280 by 640)
keep the dense weight gradient; `fc` (1280 by 5120), `cproj` (5120 by 1280),
and `cls` (1280 by 32768) take fp8. The forward and input gradient remain fp8
on all five shapes. A dense-weight-gradient shape casts only the row layout of
its activation and output gradient. The CPU reference keeps the full fp8 policy
so the committed numeric trace stays valid.

#### Accumulation modes

The weight-gradient GEMM writes the parameter gradient. After `ZeroGrad` the
caller knows the gradient is zero, so `LinearWgrad` uses `beta = 0` and writes
the gradient without reading it. A later micro-batch in the same step uses
`beta = 1` and adds to the stored gradient. The direct-mode epilogue of the
hand warpgroup body stages the existing output tile through a TMA load into the
store region before it adds the `beta` term. Do not read the existing tile one
lane and one scalar at a time.

A safe first implementation uses fp8 in the forward only and bf16 in the
backward, because the backward carries the smaller arithmetic share and the
bf16 path already exists. Add fp8 to the backward after the forward gates
pass, and measure both. [roofline.md](roofline.md) holds the
bound for each option.

### The optimizer and the checkpoint

The optimizer needs no change. The master weight, the moments, and the update
stay fp32, and the fp8 operand is a derived buffer the optimizer never reads.
The reference shares the parameter the same way through
`Float8Linear.from_float`.

The checkpoint needs no addition, because the tree keeps no scale state: a
resume reproduces every scale exactly. An fp8 build writes an fp32 checkpoint,
and `src/harness/train.cc` already converts a non-fp32 compute type to fp32 on save.

### Invariants

1. The loss, the optimizer state, the norms, and the statistics are fp32.
2. No runtime precision switch exists. The precision is a build decision.
3. The fp8 GEMM writes a `float` accumulator.
4. Every fp8 operand has a scale, and no scale is null in a call.
5. The scale is derived from the current operand in the same step, before the
   first GEMM that reads it. The tree keeps no decayed history.
6. The kernel seam holds no vendor type.
7. The API interposer validates every fp8 call shape without a GPU.
8. The scale is a device scalar, and the host does not read the amax in a step.
9. The fp8 cast saturates: a value above `fp8_max` clamps to `fp8_max`.
10. Evaluation and generation run in the compute type.

### Validation

The first six checks need no GPU.

1. The shared fp8 rounding rule, which covers the saturation, the floor, and
   round-to-nearest-even. The CPU backend and the emulation engine share one
   function, so one test proves both. Gate `//tests:fp8_rounding_test`.
2. The emulated scaled GEMM against the CPU fp32 reference, at the shapes in the
   model. Gate `//tests:fp8_gemm_test`, plus the fp8 leg of
   `//tests:kernel_emu_test`.
3. The finite-difference check for the fp8 attention and MLP backward.
4. One fp8 forward and one training step against the reference trajectory,
   through the fp8 section of `tests/data/numerics_golden_10l.bin`.
5. The graph check, `//tests:fp8_graph_test`, which runs the layer set, the
   operand formats, and the fp32 state on the CPU backend.
6. `tools/nanochat test --profile h100 --suite all`, which validates every
   call shape and the `cublasLt` symbols without a GPU.
7. One H100 run of `--config=fp8` on the depth-24 shape, with the step time and
   the loss in [baselines.json](baselines.json).

### Non-goals

- A rowwise scale, which needs a kernel of its own.
- A delayed amax history with a decay.
- fp8 evaluation and generation.
- fp8 for the embeddings, the row kernels, the optimizer, or the gradient
  all-reduce.
- fp8 on Ampere, whose tensor cores have no fp8 mode.

## See also

- [build.md](build.md) — backends and the build configuration.
- [kernels.md](kernels.md) — the backend seam and the GEMM entry points.
- [roofline.md](roofline.md#the-precision-assignment) — the precision assignment in
  the analytic model.
- [hosts.md](hosts.md) — the host and the Kaggle
  procedure.
