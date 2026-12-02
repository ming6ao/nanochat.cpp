# nanochat.cpp

A from-scratch training and inference stack for the nanochat language model, in
C++ and CUDA. It needs no PyTorch, no autograd engine, and no graph compiler.
One model definition runs on a CPU reference backend, a CUDA backend, or a
CPU-only emulator of the device path. The scope follows the small, auditable
[llm.c](https://github.com/karpathy/llm.c) and
[llama.cpp](https://github.com/ggml-org/llama.cpp).

Status: the CPU and CUDA backends run the full training and inference graph, and
the post-training chain (base, then SFT, then RL) runs end to end at demo scale.
[docs/parity.md](docs/parity.md) lists the differences from the reference,
including the post-training rows that are still open.

## What this is

- The nanochat architecture: RMSNorm, rotary position embedding, QK-norm,
  grouped-query attention, a relu-squared multilayer perceptron, sliding-window
  attention, and value residual.
- AdamW and Muon, with a hand-written backward pass and a fixed workspace.
- Three backends behind one kernel header: a CPU reference, a CUDA
  implementation, and a CPU-only emulator of the CUDA path. The backend is a
  build and link decision.
- Base pretraining from parquet with a native tokenizer and on-the-fly
  tokenization, SFT and RL driven by one job file, and batched inference with a
  key-value cache.
- Data-parallel training on one host, behind a gradient-sync seam with a native
  collective.
- Bits-per-byte and chat evaluation, and a Python surface for compute,
  planning, and orchestration.

## What this is not

- A general tensor library, a model framework, or a framework dependency.
- An autograd engine, a graph intermediate representation, or a compiler.
- A runtime precision switch: precision is a build and link decision
  ([docs/precision.md](docs/precision.md)).
- A runtime kernel registry, a virtual dispatch table, or a memory planner.
- A user of a third-party runtime beyond CUDA, cuBLAS, the ZSTD decompressor in
  `src/parquet/`, and the Abseil status library
  ([docs/build.md](docs/build.md#third-party-code)).
- A multi-node trainer: data parallel works inside one host.
- A finished post-training product, an HTTP inference server, or a serving
  framework.

## The lifecycle

One command starts each stage, and one document owns the facts behind it. This
file gives the path, then a walkthrough; it never restates a fact that the
document it links already holds, because a second copy is the one no gate
reads.

| Stage | What starts it | The document |
|---|---|---|
| Install the host toolchain | `python3 tools/bootstrap/bootstrap.py install` | [prerequisites.md](docs/prerequisites.md#the-one-command) |
| Build | `tools/nanochat build` | [build.md](docs/build.md#build-configurations) |
| Check | `tools/nanochat test` | [testing.md](docs/testing.md#test-tiers) |
| Train the tokenizer | `tools/nanochat run t0-cpu -- bazel-bin/src/tokenizer/tok_train_main …` | [data.md](docs/data.md#artifact-format) |
| Pretrain the base model | `tools/nanochat train -- bazel-bin/src/nanochat_cli train …` | [command-line.md](docs/command-line.md#the-model-flags) |
| Post-train base, then SFT, then RL | `PYTHONPATH=python tools/nanochat train -- python3 -m nanochat_cpp.pipeline job.json` | [post-training.md](docs/post-training.md#the-shared-training-step) |
| Generate, and evaluate | `tools/nanochat eval -- bazel-bin/src/nanochat_cli generate …` | [eval.md](docs/eval.md#base-evaluation) |
| Scale out on one host | `tools/nanochat dist --nproc-per-node N -- …` | [distributed.md](docs/distributed.md#launch) |

The sections below walk the same path in order. Each one is the shortest run
that reaches its stage on a CPU, and each names the document to read before
changing what it does.

## Install on a host

Linux, or WSL2 on Windows, and no step needs root. One script installs what the
host lacks, checks every download against a pinned digest, and writes only
inside `.nanochat/`. [prerequisites.md](docs/prerequisites.md#the-one-command)
states the pins, the releases it serves, and the two steps a host must take
itself.

```bash
python3 tools/bootstrap/bootstrap.py install
tools/nanochat doctor
```

## Build and check

```bash
tools/nanochat build     # the CPU backend, the default
tools/nanochat test      # the CPU test tier, sandboxed per action
tools/nanochat lint      # the style gate
```

A device build, the emulator, one named target, and the emulated device a host
without a toolkit can run are all one flag away.
[build.md](docs/build.md#build-configurations) holds the table of
configurations, [testing.md](docs/testing.md#the-four-conformance-tiers) holds
the four tiers and what each one proves, and
[sandbox.md](docs/sandbox.md#profiles) holds the budget every run is placed in.
A binary started outside `tools/nanochat` refuses to run, so the sandbox is not
optional.

## Train a base model

Training reads parquet and tokenizes during the run, so train the tokenizer on
the same corpus first. Keep the model flags: every later command uses them to
rebuild the shape before it loads weights.

```bash
tools/nanochat build //src/tokenizer:tok_train_main //src:nanochat_cli

# Write an NCTOKEN1 tokenizer.
tools/nanochat run t0-cpu -- \
    bazel-bin/src/tokenizer/tok_train_main \
    --parquet 'data/*.parquet' --vocab-size 32768 --out tokenizer.nctoken

# Train the base model.
tools/nanochat train -- \
    bazel-bin/src/nanochat_cli train \
    --train-parquet 'data/*.parquet' --val-parquet 'data/val-*.parquet' \
    --tokenizer tokenizer.nctoken --checkpoint base.ckpt \
    --layers 12 --heads 6 --kv-heads 6 --hidden 768 --seq 2048 \
    --vocab 32768 --padded-vocab 32768 --window-pattern SSSL \
    --batch 8 --grad-accum 4 --num-iterations 1000
```

`--vocab` must match the tokenizer artifact, and
[docs/command-line.md](docs/command-line.md#the-model-flags) holds the ten model
flags. For several ranks on one host, wrap the same command in
`tools/nanochat dist --nproc-per-node N -- ...`, which sets the rank variables
and submits one queue job for the group
([docs/distributed.md](docs/distributed.md#launch)).

## Post-train, then infer and evaluate

One job file runs the chain. Each stage warm-starts from the checkpoint of the
stage before it, and the run ends in `<out_root>/<run_id>/deliver/`:

```bash
cat > /tmp/job.json <<'JSON'
{"run_id": "demo", "profile": "demo",
 "base_steps": 100, "sft_steps": 100, "rl_steps": 5}
JSON

PYTHONPATH=python tools/nanochat train -- \
    python3 -m nanochat_cpp.pipeline /tmp/job.json
```

`demo` keeps the CPU loop short and `standard` uses a larger model; treat `demo`
as a wiring check, not a quality result.
[docs/post-training.md](docs/post-training.md) owns the chain, the report, the
gates, and the parity rows.

Generation and base evaluation are the stage binary, built once with
`tools/nanochat build //src:nanochat_cli`, called with the same model flags:

```bash
tools/nanochat eval -- bazel-bin/src/nanochat_cli generate \
    --model base.ckpt --tokenizer tokenizer.nctoken \
    --prompt "Name a prime number." --max-tokens 64 --temperature 0.8 --top-k 50 \
    --layers 12 --heads 6 --kv-heads 6 --hidden 768 --seq 2048 \
    --vocab 32768 --padded-vocab 32768 --window-pattern SSSL

tools/nanochat eval -- bazel-bin/src/nanochat_cli eval \
    --model base.ckpt --val-parquet 'data/val-*.parquet' \
    --tokenizer tokenizer.nctoken --steps 20 \
    --layers 12 --heads 6 --kv-heads 6 --hidden 768 --seq 2048 \
    --vocab 32768 --padded-vocab 32768 --window-pattern SSSL
```

The Python surface (`PYTHONPATH=python`) reaches the same paths in process:
`nc.Model(config).load(path)` and `model.generate(...)` for generation, and
`python3 -m nanochat_cpp.chat --model ... --tasks arc,gsm8k` for ARC, MMLU,
GSM8K, and ChatCORE. [docs/python.md](docs/python.md#the-python-surface) holds
the API and [docs/eval.md](docs/eval.md#chat-evaluation) the metrics.

The tree ships no HTTP server. The serving surfaces are a batch binary, the
Python API, and a single-client multi-device runtime. The host-side procedures
are in [docs/hosts.md](docs/hosts.md) for Modal and the notebooks, and in
[docs/h100-run-book.md](docs/h100-run-book.md) for one H100 node.

## Models and devices

A model is a package under `models/` described by `spec.json`; a device is a
package under `backends/` declared by `caps.json`. Both declare against the
vocabulary in `docs/`, and the planner resolves them. The flagship model is
`models/nanochat-default/`, the reference device is `backends/cpu/caps.json`,
and the served device is `backends/cuda/caps.json`. A bring-up adds a directory
and edits no frozen header
([docs/model-bringup.md](docs/model-bringup.md#the-model-directory-contract)).

## Documentation

[docs/README.md](docs/README.md) is the full index.
[docs/architecture.md](docs/architecture.md#the-source-packages) maps the tree
and names what each package holds. [CONTRIBUTING.md](CONTRIBUTING.md) holds the
style and the Definition of Done, and [AGENTS.md](AGENTS.md) the multi-agent
coordination rules.
