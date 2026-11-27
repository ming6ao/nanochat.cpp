# Checkpoint format

Every writer writes version 1, which adds the run metadata block between the
header and the parameter count ([the metadata
section](#the-metadata-section)), and the reader accepts version 0 and version
1. The fp32, bf16, and reserved int8 codes and the attribute block are
unchanged. The C++ writer stores the true tensor shape. The record byte layout
lives only in `src/data.cc`, the metadata block in `src/fields.cc` and
`src/checkpoint_metadata.cc`, and a host tool reaches both through the
`nanochat_checkpoint_*` C surface. The parameter-only read is in the tree: the
flag on `Checkpoint::Load`, the `Checkpointer::LoadModel` choice, the
`nanochat_runtime_load_weights` C entry point, and the Python
`MeshRuntime.load(path, optimizer=)` argument.

The document specifies the checkpoint container: the file layout, the metadata
block, the record layout, the reader modes, the version rules, and the schema in
machine-readable form. The run order of the notebooks is
[notebooks/README.md](../notebooks/README.md).

## Decisions

| Topic | Decision |
|---|---|
| File set | `setup.ipynb`, `pretrain.ipynb`, `eval.ipynb`, `posttrain.ipynb` |
| Name prefix | No `nanochat-cpp-` prefix on any notebook |
| Container | One format. Magic `NCHKPT01`. Writers write version 1; readers accept version 0 and version 1. |
| Run metadata | One visitor block between the header and the parameter count ([the metadata section](#the-metadata-section)), with the drift rules of [compatibility rules](#compatibility-rules) |
| Storage | fp32 for the canonical artifact. bf16 for a compact artifact. |
| File suffix | `.ckpt` |
| Writer | The notebooks save through the training runtime |
| Reader | A parameter-only mode reads the parameter section and stops |
| Repository | One repository for the model family. One folder per stage. |
| Namespace | Derived from `HfApi.whoami()`, with an `HF_USERNAME` override |
| Visibility | Public by default |
| Schema | [The schema in machine-readable form](#the-schema-in-machine-readable-form). The layout lives in `src/data.cc`. |
| Fine-tuning | The post-training notebook runs a one-device `MeshRuntime` loop |

The `.ckpt` suffix names the `NCHKPT01` container. The suffix is cosmetic:
the reader detects the container by the eight magic bytes. `nc.Model.save`
writes a parameter-only `NCHKPT01` file, so every writer uses one format. See
[writers](#writers).

### Run metadata decisions

These eight decisions shaped the run metadata block. Each answer is the one
the implementers took, and the code that carries it is named. The prefix `O`
means open decision, and the code cites an answer by its ID.

| ID | Question | Answer |
|---|---|---|
| O1 | How does `Checkpointer::SaveModel` learn the run facts? | A `CheckpointSaveOptions` struct in `src/train.h`, carrying `stage`, `step`, `world_size`, `precision`, `tokenizer_id`, `git_revision`, and `notes`. The config is not in it: `SaveModel` always records `model.config()`, and a second copy could drift. The three older overloads are thin wrappers over `SaveModel(model, optimizer, options, path, error)`, so no call site changed. |
| O2 | Is `Precision` a new enum? | No. The block records `ComputePrecision` (`include/nanochat/mfu.h`), with `EnumValid` beside it in `src/checkpoint_metadata.cc`. One precision enum stays the source of truth, and the recorded value is informational: it never changes a load decision. |
| O3 | What are the `Stage` values? | `Stage::kBase`, `Stage::kSft`, and `Stage::kRl`, stored as 0, 1, and 2. There is no `kPretrain`. `src/sft_command.cc` records `kSft`, and `RlWorker::SaveCheckpoint` records `kRl`. |
| O4 | Is a `ConfigFields` mirror the right shape? | No mirror. One host-only `VisitConfig(Config&, IFieldsVisitor&)` in `src/checkpoint_metadata.cc`, visited through the `ConfigBlock` wrapper that carries the block's size word. No `Config` field is duplicated, so the drift test is unnecessary. |
| O5 | New magic `NCHKPT02`, or version 1 only? | Version 1 only, with the existing `NCHKPT01` magic. `DetectFormat` reads the magic and then the version word. An unknown version word is the hard error `unsupported checkpoint version`. |
| O6 | How does a 64-bit `step` fit the 32-bit word stream? | Two words, the low 32 bits first and then bits 32-63. The order is part of the contract, and the word-stream comment of `include/nanochat/fields.h` states it. The full range is kept, because a capped step loses a long run that a resume schedule needs. |
| O7 | What does the Python surface return? | `checkpoint.parse_checkpoint` keeps its two-element tuple, and `read_metadata(path)` is added in `python/nanochat_cpp/checkpoint.py`. It returns one mapping keyed by `METADATA_KEYS`, and a version 0 file reports the defaults, so no caller breaks. |
| O8 | How does the release check old-code rejection? | One command against a fixed parent commit, as a release gate. It is not an automated test in this tree. [versioning](#versioning) records it. |

---

## File naming

The canonical name is `checkpoint.ckpt`. The magic is independent of the file
name. A reader detects the container by the eight magic bytes, not by the
suffix.

`NCHKPT01` is the only container the project writes, and the `version` word
says which layout inside it a file carries: 1 for a file this tree writes, and
0 for a file an older build wrote, which the committed fixture
`tests/data/checkpoint_v0.ckpt` pins. Reads accept both versions. They also
still accept the legacy `NCMDL001` container, and no writer produces it.

## Writers

The notebooks save through the training runtime, and every writer writes
version 1, so every file a notebook, a script, or a test produces carries the
metadata block. The `version` word is the only difference between the writers;
they all use the one container.

| Writer | Run metadata | Optimizer section | Step record |
|---|---|---|---|
| `MeshRuntime.save` (`nc.MeshRuntime.save`) | the step and the data-parallel world size, from the runtime | AdamW, Muon | yes |
| `Checkpointer::SaveModel(model, optimizer, options, path)` | every field of `CheckpointSaveOptions`, plus `model.config()` | per the optimizer | when `options.step` is above zero |
| `Checkpointer::SaveModel(model, optimizer, step, path)` | the step, and the defaults elsewhere | per the optimizer | yes |
| `Checkpointer::SaveModel(model, path)` | the defaults: base, step 0, world size 1 | empty count | no |
| `nc.Model.save` (`nanochat_save`) | the defaults | empty count | no |

`Checkpointer::SaveModel` fills the block from `model.config()` and from the
`CheckpointSaveOptions` the caller passes (open decision O1), and validates
the config before the write, so an impossible config fails at the save and at
the load instead of at the first GEMM. `created_utc` stays empty: a save has
to be reproducible, and the field is informational, so a tool that wants a
timestamp writes one. `src/sft_command.cc` records `Stage::kSft` and
`RlWorker::SaveCheckpoint` records `Stage::kRl`, so a reader tells the stages
apart without a side file.

`nc.Model.save` writes the parameters only. The project no longer writes
`NCMDL001`; `Checkpointer::LoadModel` still reads a legacy file. The
pretraining and post-training notebooks call `MeshRuntime.save`. The
post-training loop uses a one-device `MeshRuntime`, so a save has the same
code path as pretraining.

## Byte layout

The container is a flat little-endian byte stream. It uses no pickle, no
language runtime, and no object graph. The writer is `Checkpoint::Save` in
`src/data.cc`.

### Header and sections

Version 0 is the container with no run metadata block. The tree wrote it
before the metadata work, and every artifact that already sits on the Hub is
one.

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 8 | magic | the ASCII bytes `NCHKPT01` |
| 8 | 4 | version | `uint32`, the value 0 |
| 12 | 4 | parameter count | `uint32` |
| 16 | variable | the parameter records | see [record layout](#record-layout) |
| after the parameters | 4 | optimizer count | `uint32` |
| after the count | variable | the optimizer records | see [record layout](#record-layout) |

Version 1 is what every writer in [writers](#writers) produces. It adds the
metadata word count and the metadata words directly after the header, and
nothing below them moves.

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 8 | magic | the ASCII bytes `NCHKPT01`, the same family word in both versions |
| 8 | 4 | version | `uint32`, the value 1 |
| 12 | 4 | metadata word count | `uint32`, above zero and at most `kMaxBlockWords` (64 KiB) |
| 16 | `4 * count` | the metadata words | `uint32` each, see [the metadata section](#the-metadata-section) |
| after the metadata | 4 | parameter count | `uint32` |
| then | variable | the parameter records | byte identical to the version 0 layout above |
| then | 4 | optimizer count | `uint32` |
| then | variable | the optimizer records | byte identical to the version 0 layout above |

The record framing is byte identical in both versions, so `ReadRecord`, the
Python decoder, and the `nanochat_checkpoint_*` surface read either version
without a branch. The metadata sits before the parameter count, so a
parameter-only read keeps its early stop: the optimizer section stays last.

The parameter section is always first. The optimizer section is optional. A
parameter-only file writes an optimizer count of zero.

### Integer encoding

Every integer is little-endian. The helper functions `WriteU16`, `WriteU32`,
`WriteU64`, and `WriteI64` in `src/data.cc` serialize the values by hand. A
`uint32` value is four bytes, least significant byte first. An `int64` value
is the two's-complement form of a `uint64`.

The metadata words are `uint32` values in the same encoding, and each one is
four bytes: the block is a word stream, not a byte stream. [the metadata
section](#the-metadata-section) says how a type that does not fit one word is
carried.

### The metadata section

The block is one `IFields` word stream (`include/nanochat/fields.h`), written
and read by `CheckpointMetadata` (`include/nanochat/checkpoint_metadata.h`).
The container writes the block's word count first, so a reader bounds the
block before it visits a word and rejects an oversized one early. A version 1
file always writes the block, so a word count of zero is a corrupted header
and not a file from an older writer.

The word stream rules (`include/nanochat/fields.h`):

- `uint32`, `int32`, and `float` take one word each. A float travels as its bit
  pattern, so a read never converts a value.
- `uint64` takes two words, the low 32 bits first and then bits 32-63 (open
  decision O6). `step` is the one 64-bit field, and the order is part of the
  contract: a stream written high word first would still decode, to a wrong
  value.
- `bool` and an enum take one word, as the `uint32` value.
- A string takes one length word and then that many words of characters, zero
  padded to the last whole word; the reader trims the trailing nulls.
- A vector takes one count word and then the words of each entry.
- A nested block takes one size word and then its payload, which the size does
  not count. The size prefix is why an older reader can skip a block it does
  not know, and why a newer reader can tell how many words a block it knows
  carried.

`CheckpointMetadata::VisitFields` is the field order, and the order is the
format:

| Order | Field | Type | Stored as |
|---|---|---|---|
| 1 | `schema` | `uint32` | one word, 1 today |
| 2 | `stage` | `Stage` | one word, the enumerator value |
| 3 | `step` | `uint64` | two words, low 32 bits first |
| 4 | `world_size` | `uint32` | one word, 1 or more |
| 5 | `precision` | `ComputePrecision` | one word, the enumerator value |
| 6 | `config` | nested block | one size word, then the config fields |
| 7 | `tokenizer_id` | string | one length word, then the characters |
| 8 | `git_revision` | string | the same |
| 9 | `created_utc` | string | the same |
| 10 | `notes` | vector of strings | one count word, then one string per entry |

The `schema` is the metadata schema version, not the file version. It moves
only when the meaning of a field moves, which the append-only rule forbids, so
it stays 1.

The config block carries the `Config` members in the order
`VisitConfig` writes them (`src/checkpoint_metadata.cc`): `num_layers`,
`num_heads`, `num_kv_heads`, `hidden_dim`, `seq_len`, `vocab_size`,
`padded_vocab_size`, `rope_base`, `window_pattern`, `value_embedding`.
`Config` stays the one declaration of the model shape: there is no mirror
struct, so no field is duplicated and no drift test is needed (open decision
O4). The load validates the recorded config, and a mismatch between the file
config and the runtime config fails with a message instead of at the first
GEMM.

The stage mapping (open decision O3) is the notebook vocabulary. The stored
value is the enumerator, so a new stage is a new field and never an inserted
enumerator:

| Notebook stage | `Stage` | Stored value |
|---|---|---|
| `base` | `Stage::kBase` | 0 |
| `sft` | `Stage::kSft` | 1 |
| `rl` | `Stage::kRl` | 2 |

There is no `kPretrain`: `base` is the pretraining stage.

The `precision` is a `ComputePrecision` from `include/nanochat/mfu.h` (open
decision O2), the enum a report row already names, so the tree keeps one
precision enum. The recorded value is informational: it never changes how a
file loads, and a version 0 file reports `fp32` under every `--config` build.

The caps (rule 3 of the block):

| Item | Cap | On a larger value |
|---|---|---|
| one string | 4096 words, `kMaxStringWords` | hard error |
| one vector | 1024 entries, `kMaxVectorEntries` | hard error |
| the whole block | 64 KiB, `kMaxBlockWords` | hard error before any word is visited |

The block is a few dozen words in practice, beside gigabytes of weights, so
these caps bound a malformed file and not a real one. They are the same kind
of bound as the container's `kMaxAttributes = 64`, and they keep the block
from growing into a second config file.

### Compatibility rules

The rules come from design decisions D5, D6, and D7. Together they are the
reason a checkpoint that already sits on the Hub keeps loading after a field
is added, in both directions.

| Case | Rule | What the reader does |
|---|---|---|
| Trailing metadata words this build does not know (D5) | Accept and count | Reads the block, reports the `extra_u32` count it did not use, and prints one warning per load |
| Metadata fields this build does not know (D6) | Accept and count | Stops at the end of the block and keeps the member initializers; `IFields::ReadResult::missing_fields` counts them for a caller that visits the block directly |
| A version 0 file | Accept | Reads the record stream and reports the metadata defaults |
| A bad value inside the block (D7) | Hard error | `Checkpoint::Load` returns false with the field in `error`, and no partial load |
| A metadata word count of zero, or above the cap (D7) | Hard error | The header is rejected before a word is visited |
| A version word above 1 (D7) | Hard error | `unsupported checkpoint version` |
| An invalid recorded config (D7) | Hard error | The config is validated at the load, so a mismatch fails there |
| A record the build cannot read (D7) | Hard error | The existing record reader already reports the reason, and nothing moved |

The defaults are the member initializers of `CheckpointMetadata`, so an unset
field is always defined: `schema` 1, `stage` base, `step` 0, `world_size` 1,
`precision` fp32, the default `Config`, and empty strings and notes.
`created_utc` and `git_revision` are informational only (rule 4), so no load
decision depends on them.

## Record layout

Every parameter record and every optimizer record uses the same layout.

| Size | Field | Notes |
|---|---|---|
| `uint16` | name length | the byte count, clipped to 65535 |
| variable | name | raw bytes, not null terminated |
| `uint32` | storage dtype code | see [dtype codes](#dtype-codes) |
| `uint32` | ndim | the tensor rank, at most 8 |
| `int64 * ndim` | dimensions | the full, unsharded shape |
| `uint32` | attribute count | zero or more |
| variable | the attribute records | see [attribute records](#attribute-records) |
| `uint64` | payload byte count | |
| variable | payload | little-endian elements |

The name is a length-prefixed byte string. It is not a C string. The reader
rejects an ndim above 8, a negative dimension, an unknown dtype code, and a
truncated payload.

`ndim` is the tensor rank, not a data-parallel rank. The dimensions are the
full shape. FSDP and tensor parallel are out of scope, so the record carries
no shard metadata. The C++ writer stores the true shape: `[rows, cols]` for a
matrix and `[count]` for a vector.

`TensorRecord` in `include/nanochat/data.h` mirrors the record in memory. The
`numel()` method multiplies the dimensions.

### Attribute records

An attribute record is non-recursive. It has no attribute count.

| Size | Field | Notes |
|---|---|---|
| `uint16` | attribute name length | the byte count, clipped to 65535 |
| variable | attribute name | raw bytes, not null terminated |
| `uint32` | storage dtype code | see [dtype codes](#dtype-codes) |
| `uint32` | ndim | the tensor rank, at most 8 |
| `int64 * ndim` | dimensions | each dimension is zero or more |
| `uint64` | payload byte count | |
| variable | payload | little-endian elements |

An fp32 or bf16 record carries an attribute count of zero. An int8 record
carries one attribute, `quant.scale`. A later feature adds an attribute with
no layout change.

## Dtype codes

The record dtype is a storage dtype. It is separate from the build compute
dtype. The writer stores the chosen storage dtype. The reader converts the
stored value to the build compute dtype.

| Code | Name | Element size | State |
|---|---|---|---|
| 0 | fp32 | 4 bytes | in use |
| 1 | bf16 | 2 bytes | in use |
| 2 | int8 | 1 byte | reserved |

There is no fp16 code. The container stores fp32 or bf16 (docs/precision.md).

The C values are `DType::kFp32`, `DType::kBf16`, and `DType::kInt8` in
`include/nanochat/tensor.h`. A host tool enumerates them through
`nanochat_checkpoint_dtype`, so no Python copy of the codes exists.

### Storage dtype policy

Use fp32 for the canonical artifact. An fp32 container is exact and portable.
Use bf16 for a compact artifact. A bf16 container halves the payload.

A bf16 parameter is not exact. The fp32 `master` record in the optimizer
section keeps the exact weights. Therefore an fp32 container is the artifact
for a resume.

An int8 container stores a scale in the `quant.scale` attribute. The scale is
one value for each tensor or one value for each channel. int8 is storage only.
int8 compute is out of scope.

The optimizer step rides in one fp32 record. Its four payload bytes are the
raw little-endian `int32` step. See [optimizer records](#optimizer-records).

## Record names

### Parameter records

The parameter names are the names the model registers. The source of truth is
`TrainModel` in `src/model.cc` and the canonical patterns in
`python/nanochat_cpp/checkpoint.py`.

| Name | Notes |
|---|---|
| `transformer.wte.weight` | token embedding |
| `lm_head.weight` | output projection |
| `resid_lambdas` | per-layer residual scale |
| `x0_lambdas` | per-layer embedding-mix scale |
| `smear_gate.weight`, `smear_lambda`, `backout_lambda` | scalar gates |
| `value_embeds.<layer>.weight` | value embedding, when enabled |
| `transformer.h.<layer>.attn.c_q.weight` | query projection |
| `transformer.h.<layer>.attn.c_k.weight` | key projection |
| `transformer.h.<layer>.attn.c_v.weight` | value projection |
| `transformer.h.<layer>.attn.c_proj.weight` | attention output |
| `transformer.h.<layer>.attn.ve_gate.weight` | value-embedding gate |
| `transformer.h.<layer>.mlp.c_fc.weight` | feed-forward input |
| `transformer.h.<layer>.mlp.c_proj.weight` | feed-forward output |

`<layer>` is a zero-based integer. A load matches a record by its name. The
record order does not matter to a reader. The writer uses the model parameter
order.

### Optimizer records

The optimizer records live in the separate optimizer list. The names do not
collide with a parameter record.

| Name | Content |
|---|---|
| `master` | the concatenated fp32 master weights |
| `adamw.<kind>.m` | AdamW first moment |
| `adamw.<kind>.v` | AdamW second moment |
| `muon.<rows>x<cols>.buf1` | Muon momentum buffer |
| `muon.<rows>x<cols>.buf2` | Muon second-moment buffer |
| `optimizer/step` | the 1-based step, four raw little-endian `int32` bytes |

`<kind>` is one of `lm_head`, `embedding`, `value_embedding`, `resid`, `x0`,
or `smear`. The list is `ADAMW_KINDS` in `python/nanochat_cpp/checkpoint.py`
and `KindName` in `src/optim.cc`.

The step record uses dtype code 0 and shape `[1]`, but its four payload bytes
are an integer, not a float. The reader must not read the step as a float.

## Reader modes

The container has two read modes, and both read either version.

| Mode | Reads | Used by |
|---|---|---|
| Parameter only | the header, the metadata block, and the parameter records | `nc.Model.load`, `MeshRuntime.load(optimizer=False)` |
| Full | the header, the metadata block, the parameter records, and the optimizer section | A resume through `MeshRuntime.load` |

The metadata block is small and every read needs it, so neither mode skips it:
a version 1 file yields its run facts in both modes, and a version 0 file
yields the defaults. The optimizer section stays the only section a mode can
skip.

`Checkpoint::Load` gains one flag:

```cpp
// include/nanochat/data.h
bool Load(const std::string& path, std::string* error = nullptr,
          bool with_optimizer_state = true);
```

When the flag is false, the reader parses the header and the parameter
records, then returns. It does not read, parse, or allocate the optimizer
records. The optimizer section is last, so a stop is cheap.

`Checkpointer::LoadModel` chooses the flag from its arguments:

```cpp
const bool with_optimizer_state = (optimizer != nullptr) || (step != nullptr);
```

A caller that passes no optimizer gets the parameter-only read. Therefore
`nc.Model.load` skips the optimizer state by construction. A step-only caller
also reads the optimizer section, so the step record stays reachable
(`src/optimizer_state_test.cc`).

### The runtime load

`MeshRuntime::Load` always passes the optimizer, because a resumed pretraining
run needs the moments. A fine-tuning warm start must not inherit the
pretraining moments. The supervised fine-tuning reference starts from fresh
optimizer state.

The Python runtime gains one argument:

```python
def load(self, path, optimizer=True) -> None: ...
```

A new C entry point backs it:

```c
// include/nanochat/capi.h
void nanochat_runtime_load_weights(nanochat_runtime* runtime,
                                   const char* path);
```

The function loads the parameters into every replica and leaves the optimizer
state and the step unchanged. The optimizer section is not read. The Python
`MeshRuntime.load(path, optimizer=False)` calls it. The default keeps the full
read.

The change is additive. The bump in `bindings/nanochat_capi.cc` is in the
tree, so the current value is `0.13.0`.

## Versioning

The `version` word names the layout inside the magic's layout family. A reader
accepts the values 0 and 1, and rejects any other value with `unsupported
checkpoint version`, so an old build fails on a new file with a clear message
instead of a misparse.

| Version | Layout | Written by | Read by |
|---|---|---|---|
| 0 | the header, then the parameter and optimizer records, with no metadata block | the tree before the metadata work; pinned by the committed fixture `tests/data/checkpoint_v0.ckpt` | every build from here on |
| 1 | the metadata block between the header and the parameter count, then the version 0 record stream unchanged | every writer in [writers](#writers) | this tree |

Version 0 needs no compatibility branch beyond "read no metadata block, then
report the member initializers", so the load of an old artifact is the same
code path with one skipped section.

The version history is short because the layout changed once:

| Date | Version | Change |
|---|---|---|
| the first container | 0 | the fp32, bf16, and reserved int8 codes, the attribute block, and the optimizer section |
| the metadata work | 1 | the run metadata block after the header; the record stream is byte identical |

A new optimizer buffer becomes one more record, so that addition needs no
version change. A new record attribute needs no version change, because the
attribute block is already present. A new metadata field needs no version
change either, because the block carries its own length and its own drift
counters ([compatibility rules](#compatibility-rules)). A new dtype code needs
a reader branch. A change to the header, to the record layout, or to the
meaning of a metadata field needs a version change.

The magic names the layout family and `version` names the layout inside it, so
a pair that disagrees is a hard error. This tree writes one magic for both
versions (open decision O5), so the check only catches a file that changed
between the two reads. A second magic word protects no in-tree reader, and an
unknown version word already fails early, so the version word is the whole
layout gate.

Old `NCMDL001` files stay readable. `Checkpointer::LoadModel` routes on
`DetectFormat`: `kContainerV0` and `kContainerV1` go to `Checkpoint`, and
`kLegacyModel` goes to the legacy reader. A version word above 1 reads as
`kContainerV1` from `DetectFormat` and is then rejected by the reader, which
is the one hard error the gate needs.

The check that old code rejects a new file is a release gate and not an
automated test in this tree (open decision O8): one build of a fixed parent
commit, one version 1 file, and the error message expected.

## The schema in machine-readable form

The bytes are the contract. The decoded view is one object, and a version 1
file adds the `metadata` member:

```json
{
  "magic": "NCHKPT01",
  "version": 1,
  "metadata": {
    "schema": 1,
    "stage": "base",
    "step": 2000,
    "world_size": 2,
    "precision": "fp32",
    "config": {"num_layers": 12, "num_heads": 12, "hidden_dim": 768},
    "tokenizer_id": "vocab-32768.nctoken",
    "git_revision": "0123456",
    "created_utc": "",
    "notes": []
  },
  "parameters": [
    {"name": "transformer.wte.weight", "dtype": 1, "shape": [32768, 1024],
     "elements": 33554432, "bytes": 67108864, "attributes": []}
  ],
  "optimizer_state": [
    {"name": "optimizer/step", "dtype": 0, "shape": [1], "bytes": 4,
     "attributes": []}
  ]
}
```

The block is illustrative. It shows one bf16 parameter record. Under fp32 the
dtype is 0 and the byte count doubles. The `config` member carries one key per
`Config` member; the three keys above are shown to keep the example short. A
version 0 file decodes to the same object without the `metadata` member, and
`checkpoint.read_metadata` reports the defaults for it.

The constants are the C values. The C surface reports them:
`nanochat_checkpoint_dtype` enumerates each dtype with its name, code, and
element size, and `nanochat_checkpoint_metadata_read` reports the run metadata
block.

| Constant | Source |
|---|---|
| `MAGIC` | `kCheckpointMagic` in `src/data.cc` |
| `VERSION` | the `Checkpoint::Save` header, 1 |
| `METADATA_SCHEMA` | `kMetadataSchema` in `include/nanochat/checkpoint_metadata.h`, 1 |
| `STAGE_BASE`, `STAGE_SFT`, `STAGE_RL` | `Stage::kBase`, `kSft`, `kRl`, stored 0, 1, 2 |
| `DTYPE_FP32`, `DTYPE_BF16`, `DTYPE_INT8` | `DType::kFp32`, `kBf16`, `kInt8` |
| `MAX_NDIM` | the `ReadRecord` limit, 8 |
| `MAX_METADATA_WORDS` | `kMaxBlockWords` in `include/nanochat/fields.h`, 64 KiB |

The C source of truth is `src/data.cc` plus `include/nanochat/data.h`. The C
surface exposes it, so a host tool does not repeat it (`docs/python.md`
[dtype codes](#dtype-codes)).

## Size

The parameter section holds the storage copy of the weights. The storage dtype
sets the size. For a 252 million parameter model, an fp32 parameter section is
about 1.0 GiB, and a bf16 parameter section is about 0.5 GiB. The optimizer
section holds the fp32 master and the moments. That section is larger, because
AdamW keeps two moments and Muon keeps two buffers.

A parameter-only read avoids the optimizer section. That is the reason for the
flag in [reader modes](#reader-modes).

The metadata block is negligible beside the weights: a full one is a few dozen
words, and the cap is 64 KiB. Version 0 has no block at all.

---

## Distributed checkpoints

The container and the runtime support replicated data parallel only. They do
not support a sharded checkpoint. They do not support Fully Sharded Data
Parallel (FSDP).

### The current placement policy

The runtime keeps one full model replica per device. It shards only the batch.
`docs/distributed.md [The single-client multi-device
runtime](distributed.md#the-single-client-multi-device-runtime)`
states the policy:

| Object | Placement |
|---|---|
| Model parameters | replicated, one full copy per device |
| Optimizer state | replicated, one full state per device |
| Global batch | sharded on the `data` axis |

`validate_parameter_sharding` in `python/nanochat_cpp/mesh.py` rejects a
sharded parameter. The runtime requires a full replica per device.
Tensor parallel and pipeline parallel are out of scope by decision.

A save writes one canonical file. `MeshRuntime::Save` in
`src/mesh_runtime.cc` takes `replicas_[0]` and calls
`Checkpointer::SaveModel`. A load copies the same file into every replica.

The multi-process path is the same idea. `DistributedPlan.checkpoint_path`
returns one path, `checkpoint.ckpt`. Only rank 0 writes it. The other ranks
write nothing, because each rank holds a full replica. The file is canonical,
not a sharded checkpoint.

### What the container lacks

An `NCHKPT01` record holds a name, a storage dtype, a shape, a payload, and an
attribute block. The block holds a quantization scale only. It has no shard
metadata. It has no mesh shape. It has no per-tensor placement. It has no
global against local shape. It has no shard index. It has no manifest that
names the shard files.

The Python converter rejects a sharded input. In
`python/nanochat_cpp/checkpoint.py`, `_muon_records` raises "this is a sharded
rank shard, not a single-rank shard". The check runs when
the reference optimizer group stacks a different number of buffers than the
group holds.

### What FSDP would need

1. A shard attribute for each tensor: the global shape, the local shape, the
   shard index, and the mesh axis.
2. Optimizer-state shard metadata. FSDP shards the moments. Each rank then
   holds a slice.
3. A coordinated save. Each rank writes its own shard. A manifest names the
   shards.
4. A coordinated load. Each rank reads its own shard.
5. A reshard step. A load rebuilds the full tensor or a different shard
   layout. The load device count can differ from the save device count.
6. A gather path. Under FSDP, no rank holds the full model. A single-file
   publish must gather first.

### Why the format can accept the change

The record is self-describing. A shard attribute is an additive change,
because the attribute block is already present. The version field gates a
layout change. A load that matches by name already skips a record it does not
find, so a partial record set stays loadable.

### Effect on the publish step

A publish writes one canonical checkpoint from replica 0. That is correct
today, because every device holds a full parameter copy.

The publish step changes when the project adds a sharded mode:

- Tensor parallel: rank 0 holds a partial model. The publish must gather the
  full parameters first.
- FSDP: no rank holds the full model. The publish must store every shard plus a
  manifest, or gather into a full checkpoint before the upload.

The evaluation and post-training stages change too. A load under a sharded mode
must reshard to the target layout.

