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

## Requirements

- Linux, or WSL2 on Windows.
- Python 3.11 or newer (the bootstrap reads its pin file with `tomllib`), git,
  and Bazelisk. Bazel 9.2.0 arrives through Bazelisk.
- For the device build only: GCC 12, CUDA 12.0, and an NVIDIA H100. `sm_90` is
  the one device `backends/cuda/caps.json` declares, and the tracked `.bazelrc`
  compiles it. Every other gate runs on the CPU and the emulator.

Install and check the host toolchain. No step needs root. Every download is
checked against a pinned digest, and what the host lacks lands in `.nanochat/`:

```bash
python3 tools/bootstrap/bootstrap.py install
tools/nanochat doctor
```

The script supports Ubuntu 22.04, 24.04, and 26.04. On 26.04 it installs the
compiler set and leaves the CUDA toolkit to the host, because NVIDIA's 26.04
repository starts at 13.x; a host without a toolkit runs every correctness gate
through the emulation tier. [docs/prerequisites.md](docs/prerequisites.md)
states the four pins, the toolkit setup, and the WSL2 rule: install the toolkit
inside the distribution, never the driver.

## Build and test

Use `tools/nanochat` for every build and every run. The binaries refuse to start
outside it, and it applies the resource sandbox and the build lock.
`tools/nanochat help` lists every command.

```bash
tools/nanochat build                    # CPU backend, the default
tools/nanochat build --config=hopper    # CUDA, sm_90 and bf16
tools/nanochat build --backend=cudasim  # the emulator; no toolkit, no device
tools/nanochat build --all              # every target, the CUDA ones included
tools/nanochat build //src:nanochat_cli # one target

tools/nanochat check                    # build, then every CPU test
tools/nanochat test                     # every CPU test
tools/nanochat lint                     # the style gate
tools/nanochat test --gpu //backends/cuda/kernels:rms_norm_gpu_test
tools/nanochat test --profile h100 --no-compile   # the emulated H100, CPU only
```

`--backend` names the product, a named config may state one too, and every
statement must agree; a disagreement is a refusal. The target set follows the
option, and an explicit target replaces the product set. `T0` is the CPU tier
and the inner loop. The GPU tiers run through the one-device queue, and the
emulation tier needs no device. [docs/testing.md](docs/testing.md) gives the
tiers and the gates, and [docs/build.md](docs/build.md#dependency-invariants)
gives the layers.

On a host with no CUDA toolkit, name a suite with `--no-compile`:
`correctness`, `fp8-fast`, `kernel`, `gemm`, or `profile`. `--suite api` and the
default `all` analyze the CUDA targets, so they stop with
`no such target '@@rules_cuda++toolchain+cuda//:cublas'`.
[docs/emulation-engine.md](docs/emulation-engine.md) states what the emulator
proves and what it cannot.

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
[docs/command-line.md](docs/command-line.md) holds the ten model flags. For
several ranks on one host, wrap the same command in
`tools/nanochat dist --nproc-per-node N -- ...`, which sets the rank variables
and submits one queue job for the group
([docs/distributed.md](docs/distributed.md)).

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
GSM8K, and ChatCORE.
[docs/python.md](docs/python.md) and [docs/eval.md](docs/eval.md) hold the API
and the metrics.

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
([docs/model-bringup.md](docs/model-bringup.md)).

## Repository layout

```text
include/nanochat/   public headers and the frozen kernel seam
src/                the entry binaries, then runtime, spec, data, graph,
                    optim, dist, harness, tokenizer, and parquet
backends/cpu/       the reference implementation of every kernel
backends/cuda/      the CUDA kernels, the cuBLAS GEMM, the benchmarks
backends/cudasim/   the emulated backend, served from the device sources
models/             one package per model
bindings/           the C ABI for the Python surface
python/             compute, planning, chat evaluation, orchestration
tests/              oracle fixtures, parity tests, the numeric trace
notebooks/          host setup and the pipeline job
dev/                unpromoted kernel prototypes
tools/              entry point, bootstrap, GPU queue, sandbox, fixtures
docs/               the reference set, indexed by docs/README.md
```

## Documentation

[docs/README.md](docs/README.md) is the full index. Start with
[docs/architecture.md](docs/architecture.md) for the map of the tree and
[docs/build.md](docs/build.md) for what the build produces and the dependency
rules. [docs/hosts.md](docs/hosts.md) states what each host can run.
[CONTRIBUTING.md](CONTRIBUTING.md) holds the style and the Definition of Done,
and [AGENTS.md](AGENTS.md) the multi-agent coordination rules.
