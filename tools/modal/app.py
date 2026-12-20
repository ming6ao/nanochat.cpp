"""The Modal app that runs the two legs of one nanochat.cpp chain.

The image holds the package and the compiled shared library; the weights
Volume holds the weights. That split is section 6.4 of
``docs/build.md``, the Python distribution: a new checkpoint then costs a
download, not an image build.

- ``nanochat-runs`` at ``/runs`` is the run directory the notebook polls.
- ``nanochat-weights`` at ``/weights`` caches one stage per folder,
  ``<repo_id>/<stage>/``, keyed by the stage revision it holds in
  ``.revision``. ``fetch_stage`` downloads a revision it does not hold yet and
  returns the folder, so a warm start is a download and never a rebuild.

Two legs run here, and section 7 of ``docs/post-training.md`` is the
table they follow. A leg is a frozen :class:`Leg` record: a name, a GPU type,
a GPU count, an architecture, a precision, and the flag triple the builder
emits. ``h100`` is an H100 at ``sm_90`` and bf16, and the chain runs it
survives an H100 failure; ``h100`` is an H100 at ``sm_90`` and bf16.
:func:`image_for` returns one image for one leg, and one leg builds one
library, so the architecture and the precision the environment declares are
the facts of the library that ran (P6). A second precision in one image would
need a second build of the same library, and the environment would name one of
the two.

Four functions run here. ``train`` and ``pipeline`` keep the bare names
their names, because ``notebooks/target.py`` resolves ``train`` through
``modal.Function.from_name``; ``train_h100`` and ``pipeline_h100`` are the H100
leg and mirror them. ``train`` runs one stage of a job; ``pipeline`` runs the
whole base, SFT, RL, and eval chain of one job file through
``python -m nanochat_cpp.pipeline``, which is the container entry of design
decision D10 (``docs/post-training.md`` section 6.3). One build per container
produces the library and ``//src:nanochat_cli``, the one program every stage
subcommand and the roofline gate run, so the chain and gate G3 both find a
binary already built (sections 6.4 and B6). The image holds no compiled
artifact: a Modal Volume cannot reach an image build, so each container builds
once against the cache Volume (see :func:`_ensure_build`).

Both legs link the native ring, which is the one collective, and the chain runs
``world_size=1`` so the ring reduces to a no-op. No leg builds a simulator: a
named config could carry the engine or another leg's device values, so the
hardware leg passes the builder's explicit flag triple and never a named config
(section 3, trap 1, and section 7).

The image installs the distribution of ``python/pyproject.toml`` with the
``hub`` extra at build time, so site-packages answers ``import nanochat_cpp``
and ``import nanochat_cpp_bridge``. The repository tree stays baked in as the
fallback, because this campaign publishes no binary wheel: `tools/`,
`notebooks/`, and the Bazel build all need the source tree. ``package_source``
reports which of the two answered, and ``train`` and ``pipeline`` log it at
run start; the worker then runs from that one path, and
``NANOCHAT_CPP_SOURCE`` forces the tree when a run needs it. One commented
line below replaces the tree install with the ``nanochat_cpp_cuda_sm75`` wheel
once D6 publishes it.

Deploy and check it once, from a workstation or a notebook:

    pip install modal && modal setup
    modal deploy tools/modal/app.py
    modal run tools/modal/app.py::doctor
    modal run tools/modal/app.py::run_training_pipeline --job my-job.json
    modal run tools/modal/app.py::gpu_job --name gemm_check

``gpu_job`` is the one entrypoint of the four gates and benchmarks: a name
selects the job, and the answer prints. ``run_training_pipeline`` runs both legs of one
job and prints one document with two keys: ``legs`` (each
leg's report summary), ``comparison`` (the cross-leg step-time ratio and the
recorded MFU), and ``gates`` (G1 to G3 with pass or fail and the numbers each
one read). It exits non-zero when a gate fails, and a leg that fails still
leaves the other leg's summary in the document. Each leg writes its own run
directory on the ``nanochat-runs`` Volume, at ``<run_id>-h100``
``<run_id>-h100``.

The client in ``notebooks/target.py`` uploads the job inputs and spawns
``train`` or ``pipeline``. The run directory arrives on the ``nanochat-runs``
Volume at ``/runs``, so the notebook polls it. A publish also runs here,
beside the checkpoint, so the checkpoint never crosses the notebook. See
``docs/hosts.md``.

Create the Secret once, so a publish can reach the Hub:

    modal secret create huggingface HF_TOKEN=hf_...

The GPU type, the GPU count, and the architecture live in one record, the
:class:`Leg` of the leg the function deploys, because the image compiles for
exactly one architecture. :func:`_check_gpus` reads that leg, so a
container checks ``sm_75`` at fp32 and an H100 container checks ``sm_90`` at
bf16 against the same job, and a mismatched deployment stops before the chain
starts.
"""

from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import modal

#: The app name. It must match ``notebooks/target.APP_NAME``.
APP_NAME = "nanochat"

#: The runs Volume and its mount point. The client uses the same names.
RUNS_VOLUME = "nanochat-runs"
REMOTE_ROOT = "/runs"

#: The weights Volume and its mount point (D8). It caches one stage per folder,
#: ``<repo_id>/<stage>/``, so a new step of a stage is a download.
WEIGHTS_VOLUME = "nanochat-weights"
WEIGHTS_ROOT = "/weights"

#: The Bazel cache Volume and its mount point. An image build cannot reach a
#: Volume and a Volume cannot reach an image build, so the image holds no
#: compiled artifact: each container builds its leg once, against this cache
#: (``docs/build.md``, the Python distribution). One folder per leg, because a leg is one
#: architecture at one precision.
CACHE_VOLUME = "nanochat-build-cache"
CACHE_ROOT = "/cache"

#: The file a cached stage folder carries: the revision it was fetched at.
REVISION_FILE = ".revision"

#: The two answers of :func:`package_source`, and the variable that forces one
#: of them, so a run can fall back to the tree without a new deployment.
SOURCES = ("installed", "repository")
SOURCE_ENV = "NANOCHAT_CPP_SOURCE"

#: The files a warm start reads from a stage. It mirrors ``STAGE_PATTERNS`` of
#: ``docs/checkpoint-format.md`` section 16; the rest is provenance a run does
#: not read.
STAGE_FILES = ("checkpoint.ckpt", "model.json", "tokenizer.nctoken")

#: The Secret that holds ``HF_TOKEN``, for a publish from the container.
SECRET_NAME = "huggingface"

#: The repository inside the image.
REPO_ROOT = "/repo"

#: The shared library that the container build produces.
LIBRARY = f"{REPO_ROOT}/bazel-bin/bindings/libnanochat_shared.so"

#: The one stage command binary the chain launches, beside the library: the
#: Bazel label the container build names (``docs/post-training.md`` B6), so a
#: container needs no second build and the wheel line below stays a later
#: one-line change. One program runs every stage, so the subcommands are a
#: table rather than a target each.
#: The stage names of the chain, in pipeline order. A name is the stage
#: identifier and the stem of its environment override, not a Bazel target:
#: one program runs every stage (``docs/post-training.md`` B6).
STAGE_NAMES = ("sft_main", "rl_worker")

CLI_TARGET = "//src:nanochat_cli"
STAGE_TARGETS = (CLI_TARGET,)

#: The Bazel label of the roofline tool. Gate G3 runs
#: ``tools/nanochat roofline`` inside the container, and the tool must find its
#: binary already built there instead of starting a second build
#: (``docs/post-training.md`` sections 7 and 8). It is not a stage:
#: no stage launches it, and only the gate reads its report.
ROOFLINE_TARGET = CLI_TARGET

#: The Bazel label of the native tokenizer trainer, and the binary it produces.
#: It is not a stage executable either: only :func:`corpus` calls it, to build
#: the ``NCTOKEN1`` artifact a ``files`` corpus needs. It sits in its own
#: directory, so the path is not the ``bazel-bin/src`` one the stage
#: executables take (``docs/post-training.md`` section 9 row 3).
TOKENIZER_TARGET = "//src/tokenizer:tok_train_main"
TOKENIZER_BIN = f"{REPO_ROOT}/bazel-bin/src/tokenizer/tok_train_main"

#: The binary of the single-device trainer: the one program the stage binary
#: names. The chain runs the mesh trainer, which reports one number per step.
#: This one reports the phase split: data, forward, backward, sync, and
#: optimizer. A step that sits far from its roofline bound is attributed with
#: it, on the GPU that ran it, because the split names the phase to fix.
TRAIN_BIN = f"{REPO_ROOT}/bazel-bin/src/nanochat_cli"


def _bazel_bin(target: str) -> str:
    """The path one target label takes inside the container build."""
    return f"{REPO_ROOT}/bazel-bin/{target.removeprefix('//').replace(':', '/')}"

#: The Bazel label of the Muon optimizer benchmark, and its binary. The
#: benchmark times the Polar Express GEMM shapes and one whole optimizer phase,
#: so a GPU that is slow in the optimizer reports its own rate instead of
#: hiding inside a step time. It is not a stage executable: only
#: :func:`bench_h100` runs it.
BENCH_TARGET = "//backends/cuda/kernels:muon_benchmark"
BENCH_BIN = _bazel_bin(BENCH_TARGET)

#: The side-by-side device agreement runner. The same source builds for the
#: local emulated backend and for a Modal GPU image, and each writes a JSON
#: report the comparator reads.
AGREEMENT_TARGET = "//tests:device_agreement"
AGREEMENT_BIN = _bazel_bin(AGREEMENT_TARGET)

#: The Muon family's two device gates. `muon_gpu_test` compares `MuonUpdate`
#: with the host reference over the group shapes, and `muon_fused_gpu_test` does
#: the same for the fused path and both of its drivers. The kernels they gate are
#: the ones a training step runs, and the development host cannot run either: its
#: GPU is below the tree's floor, so the H100 leg is where they happen. Both are
#: in `BUILD_TARGETS`, because the job runs the compiled binaries.
MUON_TEST_TARGET = "//backends/cuda/kernels:muon_gpu_test"
MUON_FUSED_TEST_TARGET = "//backends/cuda/kernels:muon_fused_gpu_test"
MUON_TEST_BIN = _bazel_bin(MUON_TEST_TARGET)
MUON_FUSED_TEST_BIN = _bazel_bin(MUON_FUSED_TEST_TARGET)

#: The attention benchmark and its family test. The H100 leg is the only GPU
#: with tensor cores this repository can reach, so the bf16 tile of
#: ``docs/attention.md`` Part 6 is measured and verified there: one job runs the
#: test binary, and the other reports the rows the promotion gate reads.
ATTENTION_BENCH_TARGET = "//backends/cuda/kernels:attention_benchmark"
ATTENTION_TEST_TARGET = "//backends/cuda/kernels:attention_gpu_test"
ATTENTION_BENCH_BIN = _bazel_bin(ATTENTION_BENCH_TARGET)
ATTENTION_TEST_BIN = _bazel_bin(ATTENTION_TEST_TARGET)

#: The Hopper forward tile of ``docs/attention.md`` Part 8 and its device check.
#: The target states ``archs = ["sm_90a"]`` for itself and the image's own build
#: emits ``sm_90``, so the job builds it inside the container with the tree's
#: builder before it runs it, as the WGMMA probe does.
ATTENTION_HOPPER_TEST_TARGET = "//backends/cuda/kernels:attention_hopper_test"
ATTENTION_HOPPER_TEST_BIN = _bazel_bin(ATTENTION_HOPPER_TEST_TARGET)

#: The hand tensor-core GEMM and its two GPU jobs
#: (``docs/kernels.md`` Part 3 section 5). The body is bf16
#: only, so the H100 leg is the one image that can build it:
#: fp32 and leaves the tile out. One job runs the device gate, which compares
#: the tile with cuBLAS; the other reports the sweep and the fraction of the
#: cuBLAS rate that the promotion gate reads.
GEMM_BENCH_TARGET = "//backends/cuda/gemm:gemm_benchmark"
GEMM_TEST_TARGET = "//backends/cuda/gemm:gemm_gpu_test"
GEMM_BENCH_BIN = _bazel_bin(GEMM_BENCH_TARGET)
GEMM_TEST_BIN = _bazel_bin(GEMM_TEST_TARGET)

#: The pointwise family's rate report (``docs/kernels.md`` Part 4 section 1). A
#: pointwise pass is memory bound, so its row states a byte rate and the share of
#: the GPU's memory peak, beside the class the family's own rule gives it. The
#: recorded entry of ``docs/baselines.json`` quotes those rows.
POINTWISE_BENCH_TARGET = "//backends/cuda/kernels:pointwise_benchmark"
POINTWISE_BENCH_BIN = _bazel_bin(POINTWISE_BENCH_TARGET)

#: The three family benchmarks below the ridge point, and the QkPrep fusion
#: boundary. Each states its rows through the shared protocol, so one job per
#: family is one document of one workload (docs/profiling.md, machine-readable
#: output).
RMS_NORM_BENCH_TARGET = "//backends/cuda/kernels:rms_norm_benchmark"
RMS_NORM_BENCH_BIN = _bazel_bin(RMS_NORM_BENCH_TARGET)
GRAD_NORM_BENCH_TARGET = "//backends/cuda/kernels:grad_norm_benchmark"
GRAD_NORM_BENCH_BIN = _bazel_bin(GRAD_NORM_BENCH_TARGET)
QK_PREP_BENCH_TARGET = "//dev/kernels:qk_prep_bench"
QK_PREP_BENCH_BIN = _bazel_bin(QK_PREP_BENCH_TARGET)
STEP_PASSES_BENCH_TARGET = "//dev/kernels:step_passes_bench"
STEP_PASSES_BENCH_BIN = _bazel_bin(STEP_PASSES_BENCH_TARGET)
FP8_BENCH_TARGET = "//dev/kernels:fp8_linear_bench"
FP8_BENCH_BIN = _bazel_bin(FP8_BENCH_TARGET)
DECODE_BENCH_TARGET = "//dev/kernels:decode_fused_bench"
DECODE_BENCH_BIN = _bazel_bin(DECODE_BENCH_TARGET)

#: Phase 0 of ``docs/kernels.md`` Part 3, Phase H1 of ``docs/attention.md`` Part 8,
#: and the H2 flash prototype in one program, ``dev/kernels/wgmma_bench.cu``.
#: It absorbed the standalone ``dev/kernels/wgmma_probe.cu``, so one job builds
#: and states every row set. It is the one target in the tree that needs
#: ``sm_90a``, and the image's own build emits ``sm_90``, so
#: :func:`bench_wgmma_h100` builds it inside the container with the tree's
#: builder before it runs it. The probe is a device-only prototype: the
#: emulation engine maps no WGMMA, so there is no off-device leg.
WGMMA_BENCH_TARGET = "//dev/kernels:wgmma_bench"
WGMMA_BENCH_BIN = _bazel_bin(WGMMA_BENCH_TARGET)
#: The architecture the probe needs. It is stated by the target
#: ``archs = ["sm_90a"]``, so no build command carries a flag, and the name is
#: kept here only to document what the target asserts.
WGMMA_ARCH = "sm_90a"

#: The labels the one build of an image names: the shared library, the stage
#: binary the chain launches (``docs/post-training.md`` B6 and D2), the
#: tokenizer trainer the corpus function runs, the optimizer benchmark
#: :func:`bench_h100` times, the two attention jobs, and the two hand GEMM jobs.
#: The roofline tool and the trainer are the same program and the same label,
#: so each appears once.
#: The targets every container builds at the leg's own architecture. The
#: attention benchmark is not here: it states `archs = ["sm_90a"]` and `manual`,
#: so `bench_attention_h100` builds it in the container instead of paying for it
#: in every leg's image.
BUILD_TARGETS = ("//bindings:nanochat_shared", *STAGE_TARGETS,
                 TOKENIZER_TARGET, BENCH_TARGET,
                 MUON_TEST_TARGET, MUON_FUSED_TEST_TARGET,
                 ATTENTION_TEST_TARGET, GEMM_BENCH_TARGET, GEMM_TEST_TARGET,
                 POINTWISE_BENCH_TARGET, RMS_NORM_BENCH_TARGET,
                 GRAD_NORM_BENCH_TARGET, QK_PREP_BENCH_TARGET,
                 STEP_PASSES_BENCH_TARGET, FP8_BENCH_TARGET,
                 DECODE_BENCH_TARGET, AGREEMENT_TARGET)

#: The files the module graph reads before it needs a package of the tree. The
#: fetch layer holds these and the tooling, and nothing else, so a source change
#: does not invalidate the fetch (``docs/build.md``, the Python distribution).
MANIFEST_FILES = ("MODULE.bazel", "MODULE.bazel.lock", ".bazelversion",
                  ".bazelrc", ".bazelignore")

#: The two directories of the tree that the module graph and the entry point
#: read: the package behind ``tools/nanochat``, and the two repository rules.
MANIFEST_DIRS = ("python", "third_party")

#: The two files of ``tools/`` the entry point needs: the program, and the
#: profile table that ``nanochat_cpp.sandbox`` reads when it loads.
MANIFEST_TOOL_FILES = ("tools/nanochat", "tools/sandbox/profiles.json")

#: The external labels the fetch layer resolves. They are the two archives this
#: tree downloads, and resolving them walks the whole module graph, so one
#: command fills the output base with every repository the build needs.
FETCH_TARGETS = ("@zstd//:zstd",)

#: The directory of the container build that holds them, and the variables
#: that name them. ``nanochat_cpp._build.stage_binary`` prefers the override, and
#: the image sets it because the installed distribution answers ``import
#: nanochat_cpp`` from site-packages, where ``repo_root()`` is not the image
#: tree (section 6.4). The names follow ``_build.stage_override``: the stage
#: name upper-cased behind the prefix, and both name the one program.
STAGE_BIN = f"{REPO_ROOT}/bazel-bin/src"
STAGE_ENV = {f"NANOCHAT_{name.upper()}": f"{STAGE_BIN}/nanochat_cli"
             for name in STAGE_NAMES}

#: The directory the chain delivers into, the report it writes, and the corpus
#: folder whose tokenizer a stage upload reads. The names mirror
#: ``nanochat_cpp.pipeline`` (``deliver()`` and ``CORPUS_DIRNAME``).
DELIVER_DIRNAME = "deliver"
REPORT_NAME = "pipeline_report.json"
CORPUS_DIRNAME = "corpus"
TOKENIZER_SUFFIX = ".nctoken"

#: The commit-seconds of one live volume commit. A poll of the client sees a
#: metric record only after the container commits the Volume.
COMMIT_SECONDS = 10

#: The longest run the deployment allows, in seconds.
TIMEOUT_SECONDS = 8 * 60 * 60

#: The CPU allocation of every leg, in cores. Modal sizes the CPU by memory
#: when ``cpu=`` is absent, so two legs with different memory would get
#: different host budgets; gate G2 compares step times across the legs, so both
#: legs take this one value (``docs/post-training.md`` section 7).
CPU_CORES = 4.0

#: The gate constants of section 8. G2 is a smoke check: the H100 base step
#: time is the number the chain records for the base stage of one job
#: and the same ``cpu=``. G3 holds the measured step time to a band around the
#: roofline prediction; the band starts wide and row 9 narrows it to twice the
#: measured ratio once a real H100 run records one.
G3_RATIO_BAND = (1.0, 200.0)

#: The local repository this file is deployed from. `modal run` mounts the
#: entry module at `/root/app.py`, so `Path(__file__).parents[2]` raised
#: `IndexError` in the container and the app never started. Resolve the tree
#: instead of assuming where this file sits (`docs/hosts.md` row 10).
def _repo_root() -> Path:
    """The tree this file belongs to, on the host and inside the image.

    Two sources, in order: the nearest ancestor that holds ``MODULE.bazel``
    (the host layout, ``tools/modal/app.py``), and the path the image copies
    the tree to. A layout none of them explain fails here with a message, not
    with an ``IndexError`` from ``Path.parents``.

    The environment does not name the tree: ``NANOCHAT_REPO`` is the
    provenance variable, the model or the data repository.
    """
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "MODULE.bazel").is_file():
            return candidate
    image_tree = Path(REPO_ROOT)
    if image_tree.is_dir():
        return image_tree
    raise RuntimeError(
        f"cannot find the repository: no MODULE.bazel above {here} and "
        f"{REPO_ROOT} is not a directory")


REPO = _repo_root()


def _capability(arch: str) -> str:
    """The compute capability of an architecture name, such as ``7.5``."""
    digits = arch.removeprefix("sm_")
    return f"{digits[0]}.{digits[1:]}"


def gpu_request(kind: str, count: int) -> str:
    """The Modal ``gpu=`` value: a type alone for one GPU, else type:count."""
    return kind if int(count) == 1 else f"{kind}:{int(count)}"


@dataclass(frozen=True)
class Leg:
    """One leg of the two-leg run: one GPU, one architecture, one precision.

    The record is frozen and it is the one home of the triple that used to be
    three module globals. ``gpu_type``, ``count``, and ``arch`` are a pair with
    the image, because the image compiles for exactly one architecture, and
    ``precision`` is the build precision the image sets in the environment, so
    the report's ``host.precision`` and ``host.arch`` are the facts of the
    library that ran (``docs/post-training.md`` P6 and section 7).

    ``build`` is the flag triple the builder emits today
    (``nanochat_cpp._build._build_command``), written out here so a reader sees
    the flags without following the builder. The test contracts the two
    against each other, and the container build reads the leg's precision and
    architecture from the image environment through ``BuildOptions.from_env``,
    so the builder stays the one home of the command line.
    """

    name: str
    gpu_type: str
    count: int
    arch: str
    precision: str
    build: tuple[str, ...]
    #: The declaration row the container answers as, when it is not ``name``.
    #: A benchmark-only leg can build at another precision while it answers as
    #: the one GPU row the backend declares.
    profile: str = ""

    @property
    def capability(self) -> str:
        """The compute capability of the leg's architecture, such as ``7.5``."""
        return _capability(self.arch)

    @property
    def gpu(self) -> str:
        """The Modal ``gpu=`` value of the leg."""
        return gpu_request(self.gpu_type, self.count)

    @property
    def device(self) -> str:
        """The roofline device name of the leg's GPU, such as ``h100``.

        The device limit table is keyed by the GPU in lower case
        (``backends/cuda/caps.json``), so ``H100`` reads ``h100``
        reads ``h100``.
        """
        return self.gpu_type.lower()

    @property
    def runtime_profile(self) -> str:
        """The declared device row the container answers as."""
        return self.profile or self.name


#: The one leg the chain runs. It links the native ring and adds no simulator
#: define and no fp8 build.
H100 = Leg(name="h100", gpu_type="H100", count=1, arch="sm_90", precision="bf16",
           build=("--config=cuda", "--define=precision=bf16",
                  "--@rules_cuda//cuda:archs=sm_90"))

#: The eight-GPU H100 leg for the scaling measurement. It stays outside
#: :data:`LEGS` and :data:`LEG_ORDER` so a chain run never picks it up: only the
#: explicit multi-device benchmark job names it. It carries the same build
#: flags as :data:`H100`, so one source builds one library.
H100X8 = Leg(name="h100x8", gpu_type="H100", count=8, arch="sm_90",
             precision="bf16",
             build=("--config=cuda", "--define=precision=bf16",
                    "--@rules_cuda//cuda:archs=sm_90"))

#: The H200 agreement leg. It shares the Hopper instruction set and build flags
#: of the H100 leg; only the declared device row and the Modal GPU type differ.
H200 = Leg(name="h200", gpu_type="H200", count=1, arch="sm_90", precision="bf16",
           build=H100.build)

#: The fp8 benchmark leg. It builds the fp8 tier and answers as the declared
#: ``h100`` device row, so the runtime device facts and the fp8 build stay
#: separate. It is outside :data:`LEGS` and :data:`LEG_ORDER`, so a training
#: chain never picks it up.
H100_FP8 = Leg(name="h100_fp8", gpu_type="H100", count=1, arch="sm_90",
               precision="fp8", profile="h100",
               build=("--config=cuda", "--define=precision=fp8",
                      "--@rules_cuda//cuda:archs=sm_90"))

#: The leg by name, and the one the chain runs. A leg outside
#: :data:`LEG_ORDER` is an image one GPU job names, so a run never picks it up.
LEGS = {H100.name: H100}
LEG_ORDER = (H100,)

#: The separator between the run id of a two-leg run and the leg name, so both
#: reports stay on the ``nanochat-runs`` Volume and a reviewer names one.
RUN_ID_SEPARATOR = "-"


def leg_run_id(run_id, leg) -> str:
    """The run id of the leg: ``<run_id>-h100``."""
    return f"{run_id}{RUN_ID_SEPARATOR}{leg.name}"


def selected_legs(name: str) -> tuple:
    """The leg a run asks for: ``h100``, and ``both`` for the same leg.

    A name the table does not hold is a ValueError that lists the answers, so a
    typo costs one line here and not a container.
    """
    wanted = str(name or "both").strip().lower()
    if wanted in ("", "both", "all"):
        return tuple(LEG_ORDER)
    if wanted in LEGS:
        return (LEGS[wanted],)
    raise ValueError(
        f"unknown legs {name!r}; the legs are 'both' (the default) and "
        f"'h100'")


app = modal.App(APP_NAME)

runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
build_cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

#: The mounts of a function: the run directory every leg writes, and the
#: weights a train function reads. A function mounts only what it uses.
RUN_VOLUMES = {REMOTE_ROOT: runs}
CHAIN_VOLUMES = {REMOTE_ROOT: runs, WEIGHTS_ROOT: weights}


def _ensure_build() -> str:
    """Build the leg's targets in this container, and return the cache path.

    The image holds no compiled artifact, because a Modal Volume cannot reach an
    image build. Every container therefore builds its leg once, against the
    cache that :data:`CACHE_VOLUME` holds. The leg is not a parameter: the
    image's own environment names the cache folder, the precision, and the
    architecture, and ``BuildOptions.from_env`` reads them, so a container
    builds what it declares.

    The cost is the measurement of the leg on 2026-11-10. Its 190 actions
    read 133 disk cache hits, and the build cost 19.1 seconds on a warm Volume
    and 101.9 seconds on the first read after :func:`warm_cache` wrote the
    cache. The hits are downloads, so the Volume's latency per file is the cost,
    and a local disk cache would read it as 3.4 seconds. A warm container
    therefore pays tens of seconds, and the image build pays nothing.

    The Volume is committed, because a container that exits without a commit
    throws its cache away, and the next container would compile again.

    The output is streamed and not captured. A cold build of a leg takes
    minutes, and a captured one prints nothing until it ends: the container log
    is where an operator reads the failing action. One summary line states the
    cache, the elapsed time, and the exit status, so a run report carries the
    cost of its own build.
    """
    from nanochat_cpp import _build  # noqa: PLC0415 - the image only

    options = _build.BuildOptions.from_env()
    command = _build._build_command(Path("tools/nanochat"), options,
                                    BUILD_TARGETS)
    started = time.monotonic()
    result = subprocess.run(command, cwd=REPO_ROOT, check=False)
    elapsed = time.monotonic() - started
    build_cache.commit()
    print(f"build: {options.bazel_cache} in {elapsed:.1f}s "
          f"(exit {result.returncode})", flush=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"the container build failed ({result.returncode}) after "
            f"{elapsed:.1f}s with the cache at {options.bazel_cache}; the "
            f"output above names the failing action")
    return options.bazel_cache


def _function(**kwargs):
    """``app.function`` with the build cache and the container build.

    One wrapper, so no function can forget either: every container mounts the
    cache Volume, and every container builds its leg before its body runs. A
    function that skipped the build would find no library, and one that skipped
    the mount would compile into its own disk and keep nothing.
    """
    volumes = dict(kwargs.pop("volumes", {}))
    volumes[CACHE_ROOT] = build_cache

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **inner):
            _ensure_build()
            return func(*args, **inner)

        return app.function(volumes=volumes, **kwargs)(wrapper)

    return decorate


def _job(leg: Leg, timeout: int, *, image=None, needs_gpu: bool = True,
         volumes: Mapping | None = None, secrets: bool = False):
    """The ``_function`` keywords of one job on one leg.

    The keywords hold the GPU, the CPU budget, the timeout, and the
    one-container limit. A job therefore cannot deploy on another GPU.
    ``needs_gpu`` False is a job with no device: a build warms a cache, and a
    corpus download compiles nothing.
    """
    keywords = {"image": image_for(leg) if image is None else image,
                "cpu": CPU_CORES, "timeout": int(timeout),
                "max_containers": 1}
    if needs_gpu:
        keywords["gpu"] = leg.gpu
    if volumes:
        keywords["volumes"] = dict(volumes)
    if secrets:
        keywords["secrets"] = _secrets()
    return _function(**keywords)


def image_env(leg: Leg) -> dict:
    """The environment of one leg's image.

    ``NANOCHAT_PROFILE`` names the row, so the library resolves its build
    precision and its architecture from the declaration and the report's
    ``host`` block states the facts of that build (section 7). The stage executables are named where the one build put
    them, because the installed distribution resolves
    ``bazel-bin/src/<name>`` from its own site-packages location, which is not
    the image tree (section 6.4 and B6).
    """
    return {
        "CUDA_HOME": "/usr/local/cuda",
        "NANOCHAT_CPP_BACKEND": "cuda",
        "NANOCHAT_CPP_LIB": LIBRARY,
        **STAGE_ENV,
        "NANOCHAT_PROFILE": leg.runtime_profile,
        "NANOCHAT_BUILD_PRECISION": leg.precision,
        "NANOCHAT_CACHE": f"{CACHE_ROOT}/{leg.name}",
        "NANOCHAT_SANDBOX_BACKEND": "none",
        "NANOCHAT_TARGET": "local",
        "PYTHONPATH": f"{REPO_ROOT}/python:{REPO_ROOT}/notebooks",
    }


def _builder_command(leg: Leg, targets: Sequence[str], flags: Sequence[str],
                     pythonpath: str | None = None,
                     root: str = REPO_ROOT) -> str:
    """The one ``python3 -c`` command that runs the tree's builder in a container.

    One home for the quoting, so the fetch command and the probe command cannot
    drift. ``flags`` is appended to the list that ``_build._build_command``
    returns, so the builder stays the one home of the flag line. The flags are a
    list literal because that function returns a list, and a tuple would raise
    ``TypeError`` inside the container and not here.

    ``pythonpath`` names the tree's ``python/`` directory for a command that
    runs before the install. The fetch layer is such a command: it copies the
    tooling and fetches before the package reaches site-packages, so the import
    resolves from the tree.
    """
    labels = "(" + "".join(f"{label!r}, " for label in targets) + ")"
    extra = "[" + "".join(f"{flag!r}, " for flag in flags) + "]"
    prefix = f"PYTHONPATH={pythonpath} " if pythonpath else ""
    return (
        f"cd {root} && {prefix}python3 -c \""
        "import subprocess; from nanochat_cpp import _build; "
        "_options = _build.BuildOptions.resolve("
        f"backend='cuda', precision='{leg.precision}', arch='{leg.arch}'); "
        "_command = _build._build_command("
        f"'tools/nanochat', _options, {labels}) + {extra}; "
        "subprocess.run(_command, check=True)\"")


def image_fetch_command(leg: Leg, targets: Sequence[str] = FETCH_TARGETS,
                        root: str = REPO_ROOT) -> str:
    """The one fetch command of one leg's image.

    It runs the tree's builder with ``--nobuild``, so the module graph resolves
    and every external repository arrives while no action runs. The container
    that later builds the leg starts from this image, so its output base already
    holds those repositories and it compiles without a fetch. A measured cold
    fetch costs 18 seconds and a fetch against a warm cache 4 seconds.

    No action pool flag is passed: this command runs no action.
    """
    return _builder_command(leg, targets, ("--nobuild",),
                            pythonpath=f"{root}/python", root=root)


def probe_build_command(leg: Leg, target: str, root: str = REPO_ROOT) -> str:
    """The one build command of a prototype.

    The image builds every target of a leg at the leg's architecture, and a
    prototype that needs another one cannot share that: WGMMA is architecture
    conditional, so ``dev/kernels/wgmma_bench.cu`` compiles only at
    ``sm_90a``. The target states that architecture for itself, so this command
    names no flag and the leg's own architecture is the resolved default. The
    command calls the tree's builder, so the flag line stays in
    ``nanochat_cpp._build``. ``docs/build.md`` records the per-target form, and
    the warpgroup body of ``backends/cuda/gemm/BUILD.bazel`` is the precedent.
    """
    return (
        f"cd {root} && python3 -c \""
        "import subprocess; from nanochat_cpp import _build; "
        "_options = _build.BuildOptions.resolve("
        f"backend='cuda', precision='{leg.precision}'); "
        "subprocess.run(_build._build_command("
        f"'tools/nanochat', _options, ({target!r},)), check=True)\"")


#: The patterns that keep local state out of the image. ``add_local_dir``
#: hashes the tree, so a file that changes on every run rebuilds the copy layer
#: and every layer above it, including the layer that runs Bazel. The list is a
#: module constant, so ``tools/modal/modal_app_test.py`` reads the same list
#: that the call passes (``docs/build.md``, the Python distribution).
IMAGE_IGNORE = (
    # The history is not source, and one checkout is tens of megabytes.
    ".git",
    # Bazel's convenience symlinks and output tree of the host.
    "bazel-*",
    # Bytecode of the host interpreter.
    "**/__pycache__",
    # The repository-local directory of ``docs/prerequisites.md``: the host
    # toolchain, the host file of ``docs/hosts.md``, and the profile artifacts
    # of ``docs/profiling.md``. The loop passes its job file as a JSON string,
    # and the image builds with its own toolchain, so the image never reads it.
    # The host file also pins the compiler and the budget of the workstation,
    # such as /usr/bin/gcc-12, which an Ubuntu 22.04 image does not have.
    # The coding agent logs into ``.pi``, and a file that changes under the
    # build fails it.
    ".pi",
    # The state of the agent runner: a SQLite database that it rewrites on
    # every action, and one git worktree per campaign. It is untracked, it
    # changes on every run, and no target reads it, so this entry is the
    # difference between a cached build layer and a full rebuild.
    ".sliceme",
    # The sandbox configuration of the agent runner, which no target reads.
    "sliceme.sandbox.json",
    # Every artifact a host writes into the tree, in one parent.
    ".nanochat",
    # The repository's one Python environment (``docs/build.md``, Installing).
    # ``add_local_dir`` hashes every file it copies, so a site-packages tree of
    # gigabytes would be uploaded and re-hashed on every run, and a change to
    # an installed package would rebuild the layer above it.
    ".venv",
)


def _manifest_layer(image, leg: Leg):
    """Copy the manifest and the tooling, then resolve the external repositories.

    The tree arrives in two layers. This one holds what the module graph reads
    and what the entry point needs, so a source change does not touch it. The
    next layer is the tree itself, and the build above it then reads a warm
    output base: the workspace path is the same, so the external repositories
    of this layer are the ones it uses.

    The command is chmod'ed first, because ``add_local_file`` copies one file
    and the mode of ``tools/nanochat`` is what makes it the entry point.
    """
    for name in MANIFEST_FILES:
        image = image.add_local_file(str(REPO / name),
                                     f"{REPO_ROOT}/{name}", copy=True)
    for name in MANIFEST_DIRS:
        image = image.add_local_dir(str(REPO / name),
                                    f"{REPO_ROOT}/{name}", copy=True,
                                    ignore=["**/__pycache__"])
    for name in MANIFEST_TOOL_FILES:
        image = image.add_local_file(str(REPO / name),
                                     f"{REPO_ROOT}/{name}", copy=True)
    return image.run_commands(f"chmod 0755 {REPO_ROOT}/tools/nanochat",
                              image_fetch_command(leg))


#: The apt packages of every image: ``build-essential`` compiles, ``curl``
#: fetches Bazelisk, and ``git`` lets a run name the revision it ran.
APT_PACKAGES = ("build-essential", "curl", "git")

#: The profiler package of the two profile images. It sits beside
#: :data:`APT_PACKAGES` and below the tree, because a layer above the tree copy
#: is rebuilt by every source change: one file cost 215 and 63 seconds of apt on
#: 2026-11-10, for a profiler that a GPU job never runs.
NSYS_PACKAGE = "nsight-systems-2023.4.4"


def _apt_command(packages: Sequence[str]) -> str:
    """The apt line of an image, with three attempts.

    ``Image.apt_install`` emits a bare ``apt-get update``, and a builder whose
    index fetch fails fails the whole deployment. One attempt on 2026-11-09 read
    "Some index files failed to download" and exited 100, which is the same
    class as the ``504`` this tree records for the GitHub fetch. The loop keeps
    one layer, and a retry costs seconds instead of a run.

    ``--no-install-recommends`` keeps the layer to the packages the build names.
    """
    names = " ".join(packages)
    return (
        "for attempt in 1 2 3; do "
        f"apt-get update && apt-get install -y --no-install-recommends {names} "
        "&& exit 0; "
        'echo "apt attempt ${attempt} failed"; sleep 15; '
        "done; exit 1")


def _toolkit_image(leg: Leg, profile: bool = False):
    """The base of one leg's image: the toolkit, the apt packages, and Bazelisk.

    ``profile`` adds Nsight Systems here, below the tree, and not above it. The
    order is the cost: a layer above the tree copy is rebuilt by every source
    change, and the profiler is a 335 MB apt install that a GPU job never uses.
    """
    image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
        .run_commands(_apt_command(APT_PACKAGES))
    )
    if profile:
        image = image.run_commands(_apt_command((NSYS_PACKAGE,)))
    return image.run_commands(
        "curl -fsSL --retry 3 --retry-all-errors "
        "-o /usr/local/bin/bazelisk "
        "https://github.com/bazelbuild/bazelisk/releases/download/"
        "v1.22.1/bazelisk-linux-amd64",
        "chmod 0755 /usr/local/bin/bazelisk",
    )


def _build_image(leg: Leg, profile: bool = False):
    """The image of one leg, before :func:`image_for` caches it.

    The image holds the toolkit, the tree, the installed package, and the
    external repositories. It holds no compiled artifact: a Modal Volume cannot
    reach an image build, so a cache in the image would be cold on every
    rebuild, and :func:`_ensure_build` builds in the container instead.
    """
    image = _toolkit_image(leg, profile=profile)
    # The manifest, the tooling, and the fetch come before the tree, so a source
    # change rebuilds one layer and not three (docs/build.md, the Python distribution).
    image = _manifest_layer(image, leg)
    return (
        image
        .add_local_dir(str(REPO), remote_path=REPO_ROOT, copy=True,
                       ignore=list(IMAGE_IGNORE))
        # Install the package at image build (section 6.4). The tree install
        # builds the distribution of python/pyproject.toml in place, so both
        # import packages and the `hub` extra - huggingface_hub and
        # safetensors - reach site-packages. D6 publishes one binary wheel per
        # architecture; while it does not exist this line is the working path,
        # and one line replaces it when it does (sections 6.3 and Q5 pin one
        # revision):
        #   .pip_install("nanochat-cpp[hub] @ "
        #                "https://.../nanochat_cpp_cuda_sm75-0.1.0.whl")
        .pip_install(f"{REPO_ROOT}/python[hub]")
        .env(image_env(leg))
        .workdir(REPO_ROOT)
    )


#: The images of the legs, keyed by leg name. One image per leg keeps the
#: architecture and the precision honest (P6); the cache keeps one deployment
#: from building the same image twice.
_IMAGES: dict = {}


def image_for(leg: Leg):
    """The image of one leg: the one home of its build and its environment.

    A caller never names the GPU, the architecture, or the precision here:
    the leg holds all three (section 7). A second precision in one image would
    need a second build of the same library, and the environment would name one
    of the two, so one image belongs to one leg.
    """
    built = _IMAGES.get(leg.name)
    if built is None:
        built = _IMAGES[leg.name] = _build_image(leg)
    return built


#: The probe behind :func:`package_source`. The repository root arrives as
#: ``argv[1]`` and leaves ``sys.path``, so the copy beside the install cannot
#: answer in its place.
_SOURCE_PROBE = (
    "import importlib.util, sys\n"
    "root = sys.argv[1]\n"
    "sys.path[:] = [p for p in sys.path if not p.startswith(root)]\n"
    "spec = importlib.util.find_spec('nanochat_cpp')\n"
    "print(spec.origin if spec and spec.origin else '')\n"
)


def package_source(python=None, root=None, run=None, environ=None) -> str:
    """``installed`` when the distribution answers, else ``repository``.

    The image installs the package at build time and keeps the repository
    tree on ``PYTHONPATH`` for ``tools/`` and ``notebooks/``, so the probe
    leaves the tree out of ``sys.path``: the answer is the installation, not
    the copy beside it. An absent install, a failed probe, and an empty answer
    all mean the repository path runs, which is the fallback of section 6.4.

    ``NANOCHAT_CPP_SOURCE`` forces one of the two, so a run can pick the tree
    without a new deployment.
    """
    environ = os.environ if environ is None else environ
    forced = str(environ.get(SOURCE_ENV, "")).strip().lower()
    if forced in SOURCES:
        return forced
    python = sys.executable if python is None else python
    root = REPO_ROOT if root is None else str(root)
    run = subprocess.run if run is None else run
    try:
        result = run([python, "-c", _SOURCE_PROBE, root],
                     capture_output=True, text=True, check=False)
    except OSError:
        return "repository"
    origin = str(getattr(result, "stdout", "") or "").strip()
    return "installed" if origin else "repository"


def worker_env(source, environ=None) -> dict:
    """The worker environment for one :func:`package_source` answer.

    ``notebooks/`` stays on the path either way, because the worker is a
    notebook module. Under ``installed`` the repository ``python/`` stays off
    the path, so the distribution answers the worker's import; under
    ``repository`` it comes first, exactly as before. The worker is a child
    process, so this is the order it inherits.
    """
    environ = os.environ if environ is None else environ
    env = dict(environ)
    roots = [f"{REPO_ROOT}/notebooks"]
    if source != "installed":
        roots.insert(0, f"{REPO_ROOT}/python")
    inherited = str(env.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(
        roots + ([inherited] if inherited else []))
    return env


def _device_capability() -> str:
    """The compute capability of the GPU, such as ``7.5``."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=True)
    return result.stdout.splitlines()[0].strip()


def _device_count() -> int:
    """The number of GPUs the container sees."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True, check=True)
    return len([line for line in result.stdout.splitlines() if line.strip()])


def _check_gpus(leg: Leg, job_json: str) -> None:
    """Stop unless the container matches the leg and the job.

    The leg names one GPU type, one GPU count, and one architecture, and the
    image compiled for exactly that architecture, so a container for another
    ``sm_75`` at fp32 and an H100 container checks ``sm_90`` at bf16 against
    the same job, and a mismatched deployment stops before the chain starts
    (``docs/post-training.md`` section 7).

    A train job declares one replica per device in ``mesh.count``. A pipeline
    job declares no mesh, because the chain runs one replica of each stage
    (``docs/post-training.md`` B11), so the count the leg declares is the
    answer. A mismatch fails here, before the upload, not inside the driver.
    """
    expected = leg.capability
    actual = _device_capability()
    if actual != expected:
        raise RuntimeError(
            f"the {leg.name} image is built for {leg.arch} ({expected}), but "
            f"the GPU reports {actual}; deploy an image for that "
            f"architecture")
    count = _device_count()
    if count != leg.count:
        raise RuntimeError(
            f"the {leg.name} function asks for {leg.count} GPU(s), but the "
            f"container has {count}; deploy the leg with its own count")
    mesh = json.loads(job_json).get("mesh") or {}
    replicas = int(mesh.get("count", count))
    if replicas != count:
        raise RuntimeError(
            f"the job asks for {replicas} replicas, but the container has "
            f"{count} GPU(s); run the chain at world_size {leg.count}")


def _commit_loop(volume, stop: threading.Event, seconds: float) -> None:
    """Commit the Volume until ``stop`` is set, so a poll sees new records."""
    while not stop.wait(seconds):
        volume.commit()


@contextlib.contextmanager
def _committed(volume):
    """Commit ``volume`` while the body runs, and once at its end.

    A container that exits without a commit throws its records away. Every
    function that writes a Volume runs under this guard.
    """
    stop = threading.Event()
    keeper = threading.Thread(target=_commit_loop,
                              args=(volume, stop, COMMIT_SECONDS), daemon=True)
    keeper.start()
    try:
        yield
    finally:
        stop.set()
        volume.commit()


def _freeze_job(job: dict, run_id) -> tuple[Path, Path]:
    """Write one job document into its run directory and return both paths.

    Every function freezes its job first. The Volume then holds the document
    that the run read, and a reader reproduces the run from it.
    """
    run_dir = Path(REMOTE_ROOT) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    job_path = run_dir / "job.json"
    job_path.write_text(json.dumps(job, sort_keys=True) + "\n",
                        encoding="utf-8")
    return run_dir, job_path


def _log_tail(path, lines: int = 20) -> str:
    """The last lines of one log file, for a failure message."""
    path = Path(path)
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-lines:])


def _run_logged(command, env, log_path, what: str):
    """Run one command into its own log file and raise when it fails.

    The output streams to the file and is not captured, so the operator reads
    a failing action while it runs. ``what`` names the program in the error.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"the {what} exited {result.returncode}:\n{_log_tail(log_path)}")
    return result


def _secrets() -> list:
    """The Secret that holds ``HF_TOKEN``. Absence blocks a publish only."""
    try:
        return [modal.Secret.from_name(SECRET_NAME)]
    except Exception:  # noqa: BLE001 - a run without a publish needs none
        print(f"modal: secret {SECRET_NAME} is absent", file=sys.stderr)
        return []


def stage_dir(repo_id, stage, root=WEIGHTS_ROOT) -> Path:
    """The weights Volume folder of one stage: ``<repo_id>/<stage>/``."""
    return Path(root) / str(repo_id) / str(stage)


def cached_revision(folder) -> str:
    """The revision a cached stage folder holds, or an empty string."""
    marker = Path(folder) / REVISION_FILE
    if not marker.is_file():
        return ""
    return marker.read_text(encoding="utf-8").strip()


def stage_pull():
    """The Hub stage downloader: the bridge package, else the notebook host.

    The installed distribution holds the call (``docs/checkpoint-format.md``
    section 16); the fallback is the notebook module on ``PYTHONPATH``, which
    forwards to the same place.
    """
    try:
        from nanochat_cpp_bridge.hf_hub import pull_stage  # noqa: PLC0415

        return pull_stage
    except Exception:  # noqa: BLE001 - a tree without the install falls back
        import hub_checkpoint  # noqa: PLC0415 - notebooks/ is on the path

        return hub_checkpoint.pull_stage


def fetch_stage(repo_id, stage, *, revision="main", token=None,
                patterns=STAGE_FILES, pull=None, commit=None,
                root=WEIGHTS_ROOT) -> Path:
    """Return the cached stage folder, downloading it when the revision moved.

    The Volume holds ``<repo_id>/<stage>/`` and, in ``.revision``, the revision
    fetched last. A matching revision and a checkpoint on disk cost nothing; a
    new step costs one download. Either way no image build is involved, which
    is the point of D8.
    """
    folder = stage_dir(repo_id, stage, root)
    if (cached_revision(folder) == str(revision)
            and (folder / "checkpoint.ckpt").is_file()):
        return folder
    pull = stage_pull() if pull is None else pull
    folder.parent.mkdir(parents=True, exist_ok=True)
    pulled = Path(pull(str(repo_id), str(stage), folder.parent,
                       revision=str(revision), token=token,
                       patterns=tuple(patterns)))
    marker = folder / REVISION_FILE
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{revision}\n", encoding="utf-8")
    if commit is None:
        commit = weights.commit
    commit()
    return pulled


def _warm_start(job: dict, stage_json: str, *, fetch=None,
                token=None) -> dict:
    """Point one job at the stage the weights Volume holds.

    ``stage_json`` is ``{"repo_id", "stage", "revision"}``; the fetch caches
    ``<repo_id>/<stage>/`` on the Volume, so the same revision costs one
    download and a new step costs another. An empty value keeps the job's own
    warm start, which is what the notebook client sends today.
    """
    if not stage_json:
        return job
    stage = json.loads(stage_json)
    fetch = fetch_stage if fetch is None else fetch
    folder = Path(fetch(str(stage["repo_id"]), str(stage["stage"]),
                        revision=str(stage.get("revision", "main")),
                        token=token))
    checkpoint = folder / "checkpoint.ckpt"
    if not checkpoint.is_file():
        raise RuntimeError(
            f"the stage {stage['stage']!r} of {stage['repo_id']!r} holds no "
            f"{checkpoint.name}; a warm start needs a checkpoint")
    started = dict(job)
    started["warm_start_path"] = str(checkpoint)
    print(f"modal: warm start from {checkpoint}", file=sys.stderr)
    return started


def _build_key(leg: Leg) -> str:
    """The build key of the library in this leg's image, or an empty string."""
    try:
        from nanochat_cpp import _build  # noqa: PLC0415 - image only

        options = _build.BuildOptions.resolve(
            backend="cuda", precision=leg.precision, arch=leg.arch)
        return _build.build_key(options=options)
    except Exception:  # noqa: BLE001 - the key is provenance, not a gate
        return ""


def _publish(job_json: str, run_dir: Path, publish_json: str,
             leg: Leg = H100) -> dict:
    """Write the stage folder beside the checkpoint and push it to the Hub.

    The client sends the metadata it alone can know: the model arguments, the
    job, the Git revision, and the stage name. The image supplies the build
    key and the architecture, because the container holds the library that
    trained the model, and both are the leg's own facts (section 7).
    """
    import hub_checkpoint  # noqa: PLC0415 - resolved inside the image

    meta = json.loads(publish_json)
    job = json.loads(job_json)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            f"a publish needs HF_TOKEN: create the Modal Secret "
            f"{SECRET_NAME} with HF_TOKEN, then deploy again")
    stage = str(meta["stage"])
    tag = str(meta.get("tag", ""))
    record = hub_checkpoint.write_stage(
        run_dir, stage=stage, run_name=meta["run_name"],
        model_json=meta["model_json"], train_json=meta["train_json"],
        tokenizer=job["data"]["tokenizer_path"],
        git_revision=meta.get("revision", ""), build_key=_build_key(leg),
        cuda_arch=leg.arch, step=int(meta.get("step", 0)),
        created_utc=hub_checkpoint.now_utc(),
        description=meta.get("description", ""))
    hub_checkpoint.push_stage(meta["repo_id"], stage, run_dir, token=token,
                              tag=tag)
    return {"repo_id": meta["repo_id"], "stage": stage, "tag": tag,
            "record": record}


@_job(H100, 1800)
def doctor() -> str:
    """Report the device, the architecture, and the sandbox of the worker.

    The timeout matches a GPU job, because the container builds its leg before
    this body runs, and a cold cache makes that build the long part.
    """
    result = subprocess.run(["tools/nanochat", "doctor"],
                            capture_output=True, text=True, check=False)
    return (result.stdout + result.stderr).strip()


#: The longest a warm build may take. A cold cache compiles every target of one
#: leg in a container with four cores, and the first run of a leg pays it. The
#: bound is generous because the call is one-off, and a GPU is not needed to
#: compile: ``nvcc`` crosses the architecture on any host.
WARM_TIMEOUT_SECONDS = 60 * 60


@_job(H100, WARM_TIMEOUT_SECONDS, needs_gpu=False)
def warm_h100() -> str:
    """Build the H100 leg into the cache Volume and return the cache path."""
    return os.environ.get("NANOCHAT_CACHE", "")


#: The warm function of each leg, by leg name.
WARM_FUNCTIONS = {"h100": warm_h100}


def _train_on(leg: Leg, job_json: str, run_id: str, publish_json: str = "",
              stage_json: str = "") -> str:
    """Run one job file on one leg and return the run result.

    ``train`` and ``train_h100`` are thin faces of this function, so the two
    legs cannot drift: the only difference between them is the :class:`Leg`
    they pass, which selects the image, the GPU, the precision, and the
    architecture of the deployment (section 7).

    ``max_containers=1`` keeps one job at a time, which matches the local GPU
    queue rule. A caller that wants a retry sets ``resume`` in the job.

    An empty ``publish_json`` stops after the run. A non-empty value writes the
    stage folder beside the checkpoint and pushes it to the Hub, so the
    checkpoint never leaves the Volume.

    ``stage_json`` names a stage to warm start from on the weights Volume. An
    empty value, which is what the notebook client sends today, keeps the warm
    start the job already carries.

    The return value is one JSON document with ``leg``, ``summary``,
    ``publish``, and ``source``: the section 6.4 answer of which nanochat.cpp
    the worker ran, and the leg it ran on.
    """
    source = package_source()
    print(f"modal: nanochat.cpp runs from the {source} path, on the "
          f"{leg.name} leg", file=sys.stderr)
    job = _warm_start(json.loads(job_json), stage_json,
                      token=os.environ.get("HF_TOKEN"))
    job_json = json.dumps(job, sort_keys=True)
    _check_gpus(leg, job_json)
    run_dir, job_path = _freeze_job(job, run_id)

    with _committed(runs):
        _run_logged(
            ["tools/nanochat", "client", "--profile", "train", "--",
             sys.executable, "notebooks/mesh_worker.py", str(job_path)],
            worker_env(source), run_dir / "worker.log", "worker")

    summary_path = run_dir / "summary.json"
    summary = (json.loads(summary_path.read_text(encoding="utf-8"))
               if summary_path.is_file() else {})
    published = _publish(job_json, run_dir, publish_json, leg) if publish_json \
        else {}
    return json.dumps({"leg": leg.name, "summary": summary,
                       "publish": published, "source": source},
                      sort_keys=True)


@_job(H100, TIMEOUT_SECONDS, volumes=CHAIN_VOLUMES, secrets=True)
def train(job_json: str, run_id: str, publish_json: str = "",
          stage_json: str = "") -> str:
    """Run one job file on the leg and return the run result.

    The name stays bare, because ``notebooks/target.py`` resolves ``train``
    through ``modal.Function.from_name``. :func:`_train_on` is the body.
    """
    return _train_on(H100, job_json, run_id, publish_json, stage_json)


def _run_in_image(command: list, argv_json: str = "[]",
                  row_prefixes: tuple = ()) -> str:
    """Run one in-image command and return its answer as one JSON document.

    ``argv_json`` is a JSON list of extra arguments for the program, so a caller
    selects a shape without a new deployment. ``row_prefixes`` names the output
    lines worth lifting out of the full text. The image sets
    ``NANOCHAT_SANDBOX_BACKEND=none``, so ``tools/nanochat`` runs the program in
    place and needs no queue.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    full = [*command, *argv]
    result = subprocess.run(full, env=worker_env(package_source()),
                            capture_output=True, text=True, check=False)
    rows = [line for line in result.stdout.splitlines()
            if line.startswith(row_prefixes)]
    return json.dumps({"command": full, "status": int(result.returncode),
                       "rows": rows, "stdout": result.stdout.strip(),
                       "tail": process_tail(result, lines=8)},
                      sort_keys=True)


def _hardware_snapshot() -> dict:
    """The GPU and software facts of this container, or an error record.

    The helper lives in ``nanochat_cpp.bench_report`` so the host and the
    container parse the same query. A container whose package import fails
    still records the error and never fails the benchmark.
    """
    try:
        from nanochat_cpp import bench_report  # noqa: PLC0415 - image only
        return bench_report.hardware_snapshot()
    except Exception as error:  # noqa: BLE001 - a missing package is a fact
        return {"gpus": [], "software": {}, "errors": [str(error)],
                "captured_at": ""}


def _run_with_gpu_monitor(full: list, env: dict):
    """Run one command and sample the GPU state until it exits.

    The samples record the peak memory use, the clock range, the power draw,
    and the temperature over the timed window. A host with no ``nvidia-smi``
    produces an empty sample list and never changes the exit status.
    """
    before = _hardware_snapshot()
    process = subprocess.Popen(full, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    samples = []
    stop = threading.Event()

    def poll():
        while not stop.is_set() and process.poll() is None:
            samples.append(_hardware_snapshot())
            stop.wait(0.5)

    monitor = threading.Thread(target=poll, daemon=True)
    monitor.start()
    stdout, stderr = process.communicate()
    stop.set()
    monitor.join(timeout=1.0)
    after = _hardware_snapshot()
    return process.returncode, stdout, stderr, before, samples, after


def _gpu_summary(before: dict, samples: list, after: dict) -> dict:
    """The hardware record of one run: before, samples, after, and peak use."""
    snapshots = [before, *samples, after]
    gpus = []
    for snapshot in snapshots:
        for gpu in snapshot.get("gpus") or ():
            if isinstance(gpu, Mapping):
                gpus.append(gpu)
    peak = None
    total = None
    for gpu in gpus:
        value = gpu.get("memory.used")
        if isinstance(value, (int, float)):
            peak = value if peak is None else max(peak, value)
        value = gpu.get("memory.total")
        if isinstance(value, (int, float)):
            total = value if total is None else max(total, value)
    record = {"before": before, "after": after, "samples": len(samples),
              "gpus": after.get("gpus") or before.get("gpus") or [],
              "software": after.get("software") or before.get("software") or {},
              "peak_memory_used_mib": peak,
              "memory_peak_mib": peak, "memory_total_mib": total}
    if peak is not None and total:
        record["memory_headroom_mib"] = total - peak
        record["memory_utilization"] = peak / total
    for field in ("clocks.current.sm", "power.draw", "temperature.gpu"):
        values = [float(gpu[field]) for gpu in gpus
                  if isinstance(gpu.get(field), (int, float))]
        if values:
            record[f"{field}_min"] = min(values)
            record[f"{field}_max"] = max(values)
    return record


def _run_json_report(command: list, argv_json: str = "[]") -> str:
    """Run one benchmark that writes a JSON document and attach hardware.

    The command runs in place, so the image's built binary answers. The answer
    holds the parsed report, the hardware summary, and the raw output tail.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    full = [*command, *argv]
    code, stdout, stderr, before, samples, after = _run_with_gpu_monitor(
        full, worker_env(package_source()))
    document = _last_json_block(stdout)
    hardware = _gpu_summary(before, samples, after)
    if isinstance(document, dict):
        document = dict(document)
        document["hardware"] = hardware
    return json.dumps({"command": full, "status": int(code),
                       "report": document or {}, "hardware": hardware,
                       "rows": [line for line in stdout.splitlines()
                                if line.startswith("{")],
                       "stdout": stdout.strip(), "tail": (
                           str(stderr).strip().splitlines()[-8:]
                           if stderr else [])},
                      sort_keys=True)


def _device_peak_flops(leg: Leg) -> float:
    """The declared peak rate of the leg's GPU at the leg's precision."""
    try:
        document = json.loads(
            (Path(REPO_ROOT) / "backends" / "cuda" / "caps.json")
            .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    key = {"bf16": "peak_bf16_flops", "fp8": "peak_fp8_flops",
           "fp32": "peak_fp32_flops"}.get(leg.precision, "peak_bf16_flops")
    for device in document.get("devices") or ():
        if isinstance(device, Mapping) and str(device.get("name")) == \
                leg.device:
            value = device.get(key, 0.0)
            return float(value) if isinstance(value, (int, float)) else 0.0
    return 0.0


@_job(H100, TIMEOUT_SECONDS)
def bench_h100(argv_json: str = "[]") -> str:
    """Time the Muon benchmark on the H100 leg and return what it printed.

    The benchmark runs in the H100 image, so the rate belongs to the library
    that image built: sm_90 at bf16, the same build the chain runs. ``argv_json``
    is a JSON list of the benchmark's own arguments, such as
    ``["--profile", "anchor_medium", "--muon"]``, so a caller selects the shape without
    a new deployment.

    It answers one JSON document with the command, the exit status, the
    benchmark's report lines, and the tail of its output. The benchmark needs
    no GPU queue in the container: ``NANOCHAT_SANDBOX_BACKEND`` is ``none``
    there, so ``tools/nanochat bench`` runs the binary in place (section 7).
    """
    return _run_in_image(["tools/nanochat", "bench", "--", BENCH_BIN],
                         argv_json, ("polar:", "muon:", "lane:"))


@_job(H100, 3600)
def check_attention_tile_h100(argv_json: str = "[]") -> str:
    """Run the attention family's device gate on the H100 leg.

    ``--tile bf16`` is the default: the image built the family test binary from
    the same source and flags as the library, so the bf16 tensor-core tile is
    measured against the host reference in place.

    ``--tile hopper`` builds the Hopper forward tile in the container first. Its
    target states ``archs = ["sm_90a"]`` and the image's own build emits
    ``sm_90``, so the build comes first, as the WGMMA probe's job does.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    tile = "bf16"
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--tile" and index + 1 < len(argv):
            tile, index = argv[index + 1], index + 2
        elif argument.startswith("--tile="):
            tile, index = argument.split("=", 1)[1], index + 1
        else:
            raise SystemExit(f"attention_check: unknown argument {argument!r}; "
                             "it takes --tile bf16|hopper")
    if tile == "bf16":
        return _run_in_image(["tools/nanochat", "run", "t1-gpu", "--",
                              ATTENTION_TEST_BIN])
    if tile == "hopper":
        return prototype_probe(ATTENTION_HOPPER_TEST_TARGET,
                               ATTENTION_HOPPER_TEST_BIN)
    raise SystemExit(f"attention_check: unknown tile {tile!r}; "
                     "it takes --tile bf16|hopper")


@_job(H100, 1800)
def bench_attention_h100(argv_json: str = "[]") -> str:
    """Build and run the attention benchmark on the H100 leg.

    One binary states the forward on the Hopper tile and on the cuBLAS
    decomposition, and the backward on the tile's two warpgroup kernels. The
    target states ``archs = ["sm_90a"]`` and compiles only at bf16, and the
    image's own build emits ``sm_90``, so the build comes first and inside the
    container.

    ``argv_json`` is a JSON list of the benchmark's own arguments, such as
    ``["--paths", "tile,cublas", "--json"]``, so a caller selects the arms and
    the shape set without a new deployment.
    """
    return prototype_probe(ATTENTION_BENCH_TARGET, ATTENTION_BENCH_BIN,
                           argv_json)


@_job(H100, 1800)
def check_gemm_h100() -> str:
    """Run the GEMM device gate on the H100 leg.

    The image built the test from the same source and the same flags as the
    libraries, so this measures the warpgroup body of ``backends/cuda/gemm/``
    against cuBLAS on the GPU it targets: the cases of ``docs/kernels.md``
    section 10.5. An sm_75 image would refuse the run, because the body is compiled
    only in a bf16 build.
    """
    return _run_in_image(["tools/nanochat", "run", "t1-gpu", "--",
                          GEMM_TEST_BIN])


@_job(H100, 1800)
def check_muon_h100() -> str:
    """Run the Muon family's two device gates on the H100 leg.

    `muon_gpu_test` is the family's numeric gate: one Muon step on one input and
    one seed, from the shipped multi-launch path, against the host reference.
    `muon_fused_gpu_test` is the fused path's: the same step through both of its
    drivers, the workspace and phase checks, and the forced cooperative refusal
    that has to fall back with one log line.

    Both binaries are compiled by this image from the same source and flags as
    the library, so the gate reads the code a step runs. The development host
    cannot run them: its GPU is below the tree's floor, and the CUDA product
    needs a device at `sm_75` or newer.

    This image builds bf16, and neither binary compares a value in that build:
    `muon_gpu_test` states that its band is against an fp32 reference and
    `muon_fused_gpu_test` states that the fp32 fused schedule is not run. Both
    then run their calls, so the job proves the code path on the device while the
    numeric gates stay `//backends/cudasim:muon_test` at fp32 and the
    model-level parity of `//tests:numerics_trace_test`.
    """
    answers = {}
    status = 0
    for name, binary in (("muon", MUON_TEST_BIN),
                         ("muon_fused", MUON_FUSED_TEST_BIN)):
        run = json.loads(
            _run_in_image(["tools/nanochat", "run", "t1-gpu", "--", binary]))
        answers[name] = run
        # The gate is the worse of the two runs. `_print_answer` fails a job
        # whose document states no zero status, and a document of two runs
        # states none of its own, so the pair states one: a red gate fails the
        # job and a green pair passes it.
        status = max(status, int(run.get("status", 1)))
    return json.dumps({**answers, "status": status}, sort_keys=True)


@_job(H100, 1800)
def bench_gemm_h100(argv_json: str = "[]") -> str:
    """Time every GEMM arm against the roofline bound on the H100 leg.

    The report holds one row per shape of the closed list, once per arm: the
    warpgroup body, the body over the optimizer's products, and the shipped
    seam, each named through the ``NANOCHAT_GEMM_LIB`` switch. A row states its
    arithmetic and its traffic, so ``gflops``, ``bytes``, and ``mfu`` place it
    against the device's declared peak, and the body's correctness is checked
    against the CPU backend's own product rather than against a library.

    ``argv_json`` is a JSON list of the benchmark's own arguments, such as
    ``["--paths", "wgmma,wgmma-batched", "--json"]``, so a caller picks the
    arms without a new deployment.
    """
    return _run_in_image(["tools/nanochat", "bench", "--", GEMM_BENCH_BIN],
                         argv_json, ("gemm:",))


@_job(H100, 1800)
def bench_eval_h100(argv_json: str = "[]") -> str:
    """Time the forward-only evaluation path on the H100 leg.

    The benchmark is a command of the stage binary and not a target of its own,
    so the job names the binary and then the subcommand. It builds a model, runs
    ``ForwardLoss`` under ``NoGradGuard`` on random tokens, and reports the
    per-forward time, the token rate, and the bytes the evaluation arena
    reserves. ``argv_json`` is a JSON list of the benchmark's own arguments, such
    as ``["--batch", "16", "--seq", "1024", "--json"]``, so one call states one
    batch of one shape. A batch sweep is one call a batch.
    """
    return _run_in_image(
        ["tools/nanochat", "bench", "--", TRAIN_BIN, "eval_bench"], argv_json,
        ("eval_forward",))


@_job(H100, 1800)
def bench_step_h100(argv_json: str = "[]") -> str:
    """Time one whole training step, phase by phase, on the H100 leg.

    The step is the stage binary's `step_bench` subcommand: the loop's own
    `RunAccumulatedStep`, which is a gradient reset, a micro-batch fetch, a
    forward, a backward, and the optimizer step. It reads no parquet, writes no
    log, and saves no checkpoint, so the number is the step's own time and not
    the pipeline's. ``argv_json`` is a JSON list of the subcommand's arguments,
    such as ``["--layers","20","--heads","10","--kv-heads","5","--hidden",
    "1280","--seq","1024","--vocab","32768","--batch","16",
    "--window-pattern","SSL","--iters","12","--json"]``.

    The rows carry the phase join key (`<phase>_phase`) and the roofline's shape
    string, so `tools/nanochat attain` states the fraction of the bound for the
    step and for each phase.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    if "--json" not in argv:
        argv.append("--json")
    return _run_json_report(
        ["tools/nanochat", "bench", "--", TRAIN_BIN, "step_bench"],
        json.dumps(argv))


def _job_shape(job: Mapping) -> str:
    """The shape string of a job, in the roofline's spelling, or empty."""
    try:
        from nanochat_cpp import pipeline as chain  # noqa: PLC0415 - image only
        shape = chain.config(chain.Job.from_dict(dict(job)))
        head_dim = int(shape.hidden_dim) // max(1, int(shape.num_heads))
        batch = int(job.get("batch", 1))
        return (f"B={batch} T={shape.seq_len} H={shape.num_heads} "
                f"KV={shape.num_kv_heads} D={head_dim} L={shape.num_layers}")
    except Exception:  # noqa: BLE001 - a shape string is not worth a failed run
        return ""


def _base_run_document(run: Mapping, job: Mapping, leg: Leg,
                       peak_flops: float, roofline: Mapping) -> dict:
    """One base-stage run as a ``nanochat.bench.v3`` document."""
    rates = dict(run.get("rates") or {})
    step_ms = float(rates.get("step_ms") or 0.0)
    if step_ms <= 0.0:
        times = [float(value) for value in (run.get("step_ms") or ())
                 if isinstance(value, (int, float))]
        step_ms = _median(times) if times else 0.0
    compute_ms = float(rates.get("compute_ms") or 0.0)
    data_ms = float(rates.get("data_ms") or 0.0)
    other_ms = float(rates.get("other_ms") or 0.0)
    tokens_per_step = float(rates.get("tokens_per_step") or 0.0)
    tokens_per_second = float(rates.get("tokens_per_sec")
                              or run.get("tokens_per_second") or 0.0)
    mfu = float(rates.get("mfu") or run.get("mfu") or 0.0)
    flops_per_token = (mfu * peak_flops / tokens_per_second
                       if mfu > 0.0 and tokens_per_second > 0.0
                       and peak_flops > 0.0 else 0.0)
    model_flops_per_step = (flops_per_token * tokens_per_step
                            if flops_per_token > 0.0 and tokens_per_step > 0.0
                            else float(roofline.get("step_flops") or 0.0))
    shape = _job_shape(job)
    rows = []
    for name, family, phase, ms, flops in (
            ("step", "step_phase", "step", step_ms, model_flops_per_step),
            ("compute", "compute_phase", "compute", compute_ms, 0.0),
            ("data", "data_phase", "data", data_ms, 0.0),
            ("other", "other_phase", "other", other_ms, 0.0)):
        rows.append({
            "name": f"base_bench:{name}", "shape": shape,
            "family": family, "phase": phase, "precision": leg.precision,
            "ms": ms,
            "gflops": (flops / (ms * 1e-3) / 1e9
                       if flops > 0.0 and ms > 0.0 else 0.0),
            "work_ratio": 0.0, "mfu": 0.0,
        })
    gpus = ((run.get("hardware") or {}).get("gpus") or ())
    device = str(gpus[0].get("name")) if gpus else "NVIDIA H100 80GB HBM3"
    predicted = float(roofline.get("predicted_step_ms") or 0.0)
    weighted_peak = float(roofline.get("weighted_peak_flops") or 0.0)
    weighted_mfu = (tokens_per_second * flops_per_token / weighted_peak
                    if weighted_peak > 0.0 and tokens_per_second > 0.0
                    and flops_per_token > 0.0 else 0.0)
    return {
        "schema": "nanochat.bench.v3",
        "device": device,
        "precision": leg.precision,
        "peak_flops": peak_flops,
        "rows": rows,
        "tokens_per_step": tokens_per_step,
        "tokens_per_second": tokens_per_second,
        "step_ms": step_ms,
        "compute_ms": compute_ms,
        "data_ms": data_ms,
        "other_ms": other_ms,
        "mfu": mfu,
        "flops_per_token": flops_per_token,
        "model_flops_per_step": model_flops_per_step,
        "model_tflops": (model_flops_per_step / (step_ms * 1e-3) / 1e12
                         if step_ms > 0.0 else 0.0),
        "weighted_peak_flops": weighted_peak,
        "precision_weighted_mfu": weighted_mfu,
        "roofline_step_ms": predicted,
        "attainment": (predicted / step_ms
                       if predicted > 0.0 and step_ms > 0.0 else 0.0),
        "window_steps": float(rates.get("window_steps") or 0.0),
        "warmup_steps": float(rates.get("warmup_steps") or 0.0),
    }


def _median(values: Sequence[float]) -> float:
    sample = sorted(float(value) for value in values
                    if isinstance(value, (int, float)))
    if not sample:
        return 0.0
    middle = len(sample) // 2
    if len(sample) % 2:
        return sample[middle]
    return 0.5 * (sample[middle - 1] + sample[middle])


def _base_bench(leg: Leg, argv_json: str) -> str:
    """Measure the base stage over the real corpus and return a report."""
    payload = json.loads(argv_json or "{}")
    job_value = payload.get("job")
    if not isinstance(job_value, Mapping) or not job_value:
        return json.dumps({
            "leg": leg.name, "status": 1, "report": {}, "runs": [],
            "error": "base_bench requires a job mapping in --argv",
        }, sort_keys=True)
    job = dict(job_value)
    steps = int(payload.get("steps", job.get("base_steps", 12)))
    runs = int(payload.get("runs", 2))
    seconds = int(payload.get("seconds", 900))
    tag = str(payload.get("run_id") or
              f"base-bench-{job.get('run_id') or 'default'}")
    before = _hardware_snapshot()
    measured = json.loads(_measure_on(
        leg, "base", json.dumps(job, sort_keys=True), tag, steps, seconds,
        runs))
    after = _hardware_snapshot()
    roofline = measure_roofline(leg, job)
    peak_flops = _device_peak_flops(leg)
    documents = []
    for run in measured.get("runs") or ():
        if isinstance(run, Mapping) and int(run.get("status", 1)) == 0:
            documents.append(_base_run_document(run, job, leg, peak_flops,
                                                roofline))
    try:
        from nanochat_cpp import bench_report  # noqa: PLC0415 - image only
        report = (bench_report.merge_reports(documents)
                  if documents else {})
    except Exception:  # noqa: BLE001 - keep the raw runs when merge fails
        report = documents[0] if documents else {}
    overall_hardware = (measured.get("hardware")
                        or _gpu_summary(before, [], after))
    if report:
        report["hardware"] = overall_hardware
        for key in ("memory_total_mib", "memory_peak_mib",
                    "memory_headroom_mib", "memory_utilization"):
            if overall_hardware.get(key) is not None:
                report[key] = overall_hardware[key]
        report["batch"] = int(job.get("batch", 1))
        report["grad_accum"] = int(job.get("grad_accum", 1))
        report["profile"] = str(job.get("profile") or "")
    status = 0 if documents and len(documents) == len(
        measured.get("runs") or ()) else 1
    return json.dumps({
        "leg": leg.name, "status": status, "report": report,
        "runs": measured.get("runs") or [],
        "hardware": overall_hardware, "roofline": roofline,
    }, sort_keys=True)


@_job(H100, TIMEOUT_SECONDS, volumes=RUN_VOLUMES, secrets=True)
def bench_base_h100(argv_json: str = "{}") -> str:
    """Measure the base training stage over the real corpus on the H100.

    ``argv_json`` is one JSON object with ``job`` (a chain job file as a
    mapping), ``steps``, ``runs``, ``seconds``, and ``run_id``. The report is
    one ``nanochat.bench.v3`` document whose step row joins the roofline, with
    the steady-window split, the run spread, and the hardware facts beside it.
    """
    return _base_bench(H100, argv_json)


@_job(H100, TIMEOUT_SECONDS, volumes=RUN_VOLUMES, secrets=True)
def bench_base_multi_h100(argv_json: str = "{}") -> str:
    """Measure the base stage on the eight-GPU H100 leg and return its report.

    The shape of the work is the same as :func:`bench_base_h100`. The leg has
    eight devices, so the step, the per-device rate, and the aggregate tokens
    per second are the scaling measurement.
    """
    return _base_bench(H100X8, argv_json)


#: The three benchmark anchors: small, medium, and large. Each row keeps
#: head width 128, vocabulary 32768, the SSL window, and value embeddings on,
#: matching the tree defaults. The sweep chooses one sequence and batch pair
#: per anchor; :data:`STEP_BENCH_SHAPES` stores the selected pair.
STEP_BENCH_ANCHORS = {
    "small": {"layers": 8, "heads": 4, "kv_heads": 2, "hidden": 512},
    "medium": {"layers": 20, "heads": 10, "kv_heads": 5, "hidden": 1280},
    "large": {"layers": 24, "heads": 12, "kv_heads": 12, "hidden": 1536},
}

#: The selected finalist of each anchor. Updated from the sweep of the three
#: anchors; the names carry the anchor, sequence, and batch. Small and
#: medium use sequence 2048; large uses sequence 1024 at batch 30, the
#: largest batch inside the 92 percent memory target.
STEP_BENCH_SHAPES = (
    {"name": "small_seq2048_b116",
     "argv": ["--layers", "8", "--heads", "4", "--kv-heads", "2",
              "--hidden", "512", "--seq", "2048", "--vocab", "32768",
              "--window-pattern", "SSL", "--batch", "116", "--grad-accum", "1",
              "--iters", "12", "--warmup", "3"]},
    {"name": "medium_seq2048_b27",
     "argv": ["--layers", "20", "--heads", "10", "--kv-heads", "5",
              "--hidden", "1280", "--seq", "2048", "--vocab", "32768",
              "--window-pattern", "SSL", "--batch", "27", "--grad-accum", "1",
              "--iters", "12", "--warmup", "3"]},
    {"name": "large_seq1024_b30",
     "argv": ["--layers", "24", "--heads", "12", "--kv-heads", "12",
              "--hidden", "1536", "--seq", "1024", "--vocab", "32768",
              "--window-pattern", "SSL", "--batch", "30", "--grad-accum", "1",
              "--iters", "12", "--warmup", "3"]},
)


def anchor_shape_argv(anchor: str, seq: int, batch: int, *,
                      iters: int = 12, warmup: int = 3) -> list[str]:
    """The ``step_bench`` flags of one anchor, sequence, and batch."""
    spec = STEP_BENCH_ANCHORS.get(str(anchor).strip().lower())
    if spec is None:
        raise ValueError(f"unknown anchor {anchor!r}; the anchors are "
                         + ", ".join(sorted(STEP_BENCH_ANCHORS)))
    return [
        "--layers", str(spec["layers"]), "--heads", str(spec["heads"]),
        "--kv-heads", str(spec["kv_heads"]), "--hidden", str(spec["hidden"]),
        "--seq", str(int(seq)), "--vocab", "32768",
        "--window-pattern", "SSL", "--batch", str(int(batch)),
        "--grad-accum", "1", "--iters", str(int(iters)),
        "--warmup", str(int(warmup)),
    ]


@_job(H100, TIMEOUT_SECONDS, volumes=RUN_VOLUMES, secrets=True)
def bench_step_suite_h100(argv_json: str = "{}") -> str:
    """Run the shape ladder of the step benchmark on the H100 leg.

    ``argv_json`` is a JSON object with ``runs`` and ``shapes``. Each shape is
    an object with ``name`` and ``argv``, the arguments of ``step_bench``. A
    shape that states no argv is skipped. The answer holds one merged
    ``nanochat.bench.v3`` report per shape, each with its run spread and
    hardware record.
    """
    spec = json.loads(argv_json or "{}")
    runs = max(1, int(spec.get("runs", 2)))
    sweep = list(spec.get("sweep") or ())
    if sweep:
        shapes = []
        for entry in sweep:
            if not isinstance(entry, Mapping):
                continue
            anchor = str(entry.get("anchor") or "")
            seq = int(entry.get("seq", 0))
            batch = int(entry.get("batch", 0))
            if not anchor or seq <= 0 or batch <= 0:
                continue
            shapes.append({
                "name": str(entry.get("name") or
                            f"{anchor}_seq{seq}_b{batch}"),
                "argv": anchor_shape_argv(
                    anchor, seq, batch,
                    iters=int(entry.get("iters", 12)),
                    warmup=int(entry.get("warmup", 3))),
                "_sweep": {"anchor": anchor, "seq": seq, "batch": batch},
            })
    else:
        shapes = list(spec.get("shapes") or STEP_BENCH_SHAPES)
    max_fraction = float(spec.get("max_memory_fraction", 0.92))
    before = _hardware_snapshot()
    reports = {}
    rejected = {}
    failures = []
    for entry in shapes:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "")
        argv = [str(item) for item in (entry.get("argv") or ())]
        if not name or not argv:
            failures.append({"name": name, "error": "no argv"})
            continue
        documents = []
        peaks = []
        totals = []
        for _ in range(runs):
            command = json.dumps([*argv, "--json"]
                                 if "--json" not in argv else argv)
            answer = json.loads(_run_json_report(
                ["tools/nanochat", "bench", "--", TRAIN_BIN, "step_bench"],
                command))
            if int(answer.get("status", 1)) == 0 and answer.get("report"):
                document = answer["report"]
                documents.append(document)
                gpus = ((document.get("hardware") or {}).get("gpus") or ())
                for gpu in gpus:
                    if isinstance(gpu.get("memory.used"), (int, float)):
                        peaks.append(float(gpu["memory.used"]))
                    if isinstance(gpu.get("memory.total"), (int, float)):
                        totals.append(float(gpu["memory.total"]))
        if not documents:
            failures.append({"name": name, "error": "no report"})
            continue
        peak = max(peaks) if peaks else None
        total = max(totals) if totals else None
        fraction = (peak / total if peak is not None and total else None)
        if fraction is not None and fraction > max_fraction:
            mfu = max(float(document.get("mfu") or 0.0)
                      for document in documents)
            rejected[name] = {
                "name": name, "peak_memory_mib": peak,
                "memory_total_mib": total, "memory_utilization": fraction,
                "mfu": mfu, "target_fraction": max_fraction,
                **(entry.get("_sweep") or {}),
            }
            continue
        try:
            from nanochat_cpp import bench_report  # noqa: PLC0415
            reports[name] = bench_report.merge_reports(documents)
        except Exception:  # noqa: BLE001 - keep the first report
            reports[name] = documents[0]
    after = _hardware_snapshot()
    return json.dumps({
        "leg": H100.name, "status": 0 if reports else 1, "runs": runs,
        "reports": reports, "rejected": rejected, "failures": failures,
        "max_memory_fraction": max_fraction,
        "hardware": _gpu_summary(before, [], after),
    }, sort_keys=True)


@_job(H100, 1800)
def bench_pointwise_h100(argv_json: str = "[]") -> str:
    """Time the pointwise family at the model's own counts on the H100 leg.

    Every row states its milliseconds, its byte rate, its share of the GPU's
    declared memory peak, and the class of ``pointwise_class.h``, which is the
    rule that refuses a pass too small to pay for its own dispatch.
    ``argv_json`` is a JSON list of the benchmark's own arguments, such as
    ``["--json"]``.
    """
    return _run_in_image(["tools/nanochat", "bench", "--", POINTWISE_BENCH_BIN],
                         argv_json, ("pointwise:",))


@_job(H100, 1800)
def bench_rms_norm_h100(argv_json: str = "[]") -> str:
    """Time the row normalisation family on the H100 leg.

    One row per shape, and each row states its byte rate and its share of the
    GPU's memory peak, because the family sits below the ridge point.
    """
    return _run_in_image(["tools/nanochat", "bench", "--", RMS_NORM_BENCH_BIN],
                         argv_json, ("rms_norm:",))


@_job(H100, 1800)
def bench_grad_norm_h100(argv_json: str = "[]") -> str:
    """Time the global gradient-norm clip on the H100 leg."""
    return _run_in_image(["tools/nanochat", "bench", "--", GRAD_NORM_BENCH_BIN],
                         argv_json, ("grad_norm:",))


@_job(H100, 1800)
def bench_decode_h100(argv_json: str = "[]") -> str:
    """Time the two batch-1 decode paths on the H100 leg."""
    return _run_in_image(["tools/nanochat", "bench", "--", DECODE_BENCH_BIN],
                         argv_json, ("decode:",))


@_job(H100, 3600)
def sanitize_decode_h100(argv_json: str = "[]") -> str:
    """Run the batch-1 decode prototype under the memory checker.

    Its graph path faults on this GPU, and a CUDA error is sticky: the call that
    answers with one is not the call that caused it. The checker names the
    instruction and the address instead, which is the only evidence that
    distinguishes a bad pointer from a bad bound. `--tool memcheck` is
    `compute-sanitizer`, which the image already carries for the tile's gate.
    """
    return _run_in_image(["tools/nanochat", "bench", "--", "compute-sanitizer",
                          "--tool", "memcheck", DECODE_BENCH_BIN],
                         argv_json, ("decode_fused_bench:", "========="))


@_job(H100, 1800)
def bench_qk_prep_h100(argv_json: str = "[]") -> str:
    """Time the three QkPrep arms on the H100 leg.

    The decomposed path, the shipped seam, and the combined fusion are rows of
    one shape, so a speedup is the ratio of two rows of one document.
    """
    return _run_in_image(["tools/nanochat", "bench", "--", QK_PREP_BENCH_BIN],
                         argv_json, ("qk_prep:",))


@_job(H100, 1800)
def bench_step_passes_h100(argv_json: str = "[]") -> str:
    """Time the pass families at the selected profile: classifier, embedding, value gate,
    smear, and AdamW."""
    return _run_in_image(["tools/nanochat", "bench", "--", STEP_PASSES_BENCH_BIN],
                         argv_json, ("classifier:", "embedding:", "value_gate:",
                                     "smear:", "optimizer:"))


@_job(H100_FP8, 1800)
def bench_fp8_h100(argv_json: str = "[]") -> str:
    """Time the fp8 linear casts, GEMMs, and graph operations on H100.

    The job takes the recommended protocol controls by default and repeats the
    measured run five times. Each run carries the GPU hardware snapshot, so the
    result states the clock and power range beside the per-row minimum.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    defaults = (("--warmup", "20"), ("--warmup-ms", "50"),
                ("--iters", "20"), ("--rounds", "10"),
                ("--statistic", "both"))
    for flag, value in defaults:
        if flag not in argv:
            argv.extend((flag, value))
    if "--json" not in argv:
        argv.append("--json")
    command = ["tools/nanochat", "bench", "--", FP8_BENCH_BIN]
    runs = []
    for _ in range(5):
        answer = json.loads(_run_json_report(command, json.dumps(argv)))
        runs.append(answer)
    samples = {}
    for answer in runs:
        report = answer.get("report") or {}
        if not isinstance(report, Mapping):
            continue
        for row in report.get("rows") or ():
            if not isinstance(row, Mapping):
                continue
            name = str(row.get("name") or "")
            ms = row.get("ms")
            if name and isinstance(ms, (int, float)):
                samples.setdefault(name, []).append(float(ms))
    merged = {}
    for name in sorted(samples):
        values = sorted(samples[name])
        merged[name] = {
            "ms_min": values[0],
            "ms_median": values[len(values) // 2],
            "ms_max": values[-1],
            "runs": len(values),
        }
    status = max((int(a.get("status", 1)) for a in runs), default=1)
    return json.dumps({
        "command": command,
        "argv": argv,
        "runs": len(runs),
        "status": status,
        "merged_ms": merged,
        "reports": runs,
    }, sort_keys=True)


def prototype_probe(target: str, binary: str, argv_json: str = "[]") -> str:
    """Build one prototype in the container, then run it with the caller's argv.

    A prototype needs an architecture the leg's own build does not emit, so the
    build comes first and inside the container: one build of one target is
    cheaper than a second image. The target states that architecture for itself,
    so the command names no flag.

    The program reports a ``nanochat.bench.v3`` document, so the answer carries
    it in ``stdout`` and no line prefix is lifted. ``argv_json`` is the probe's
    own arguments, such as ``["--rows", "phase0", "--json"]``, so a caller
    selects a row set without a new deployment.
    """
    build = subprocess.run(
        ["bash", "-c", probe_build_command(H100, target)],
        env=worker_env(package_source()), capture_output=True, text=True,
        check=False)
    if build.returncode != 0:
        return json.dumps({"stage": "build",
                           "status": int(build.returncode),
                           "tail": process_tail(build, lines=20)},
                          sort_keys=True)
    return _run_in_image(["tools/nanochat", "run", "t1-gpu", "--", binary],
                         argv_json)


@_job(H100, 3600)
def bench_wgmma_h100(argv_json: str = "[]") -> str:
    """Build and run the WGMMA probe on the H100 leg, every row set.

    One binary answers three questions in one job and one document. The
    ``wgmma:`` rows are Phase 0 of ``docs/kernels.md`` Part 3: how fast one
    warpgroup issues the warpgroup matrix multiply-accumulate from a resident
    shared-memory tile, and what share of its SM that is. The
    ``attention-wgmma:`` rows are Phase H1 of ``docs/attention.md`` Part 8: the
    operand form, the two operand maps, and the rate of a key tile that the copy
    engine stages, over both key widths of the shape space. The
    ``attention-flash:`` rows are the H2 prototype: the whole step, the softmax,
    and the two rings that feed it.

    ``argv_json`` is the probe's own arguments, such as
    ``["--rows", "all", "--json"]``, and ``--rows all`` is the default, so no
    argv states every set.

    The build comes first and it is inside the container, because the image
    built every other target at ``sm_90`` and this probe needs ``sm_90a``.
    """
    return prototype_probe(WGMMA_BENCH_TARGET, WGMMA_BENCH_BIN, argv_json)


def chain_dir(run_root, job) -> Path:
    """The directory the chain writes: ``<out_root>/<job run_id>``.

    ``nanochat_cpp.pipeline`` nests its own ``run_id`` under ``out_root``, so
    the app names the outer directory on the Volume and the job names the inner
    one. The report and the delivered checkpoint sit under it, in ``deliver/``.
    """
    return Path(run_root) / str((job or {}).get("run_id", ""))


def read_report(folder) -> dict:
    """The report the chain delivered, or raise when it delivered none.

    ``deliver()`` writes ``deliver/pipeline_report.json`` beside the delivered
    checkpoint (design decision D6). An absent report used to come back as an
    empty document, so a chain that exited 0 without delivering looked like a
    successful run with no data. The gate must fail instead: a run is reviewed
    by the report, and there is nothing to review.
    """
    path = Path(folder) / DELIVER_DIRNAME / REPORT_NAME
    if not path.is_file():
        raise RuntimeError(
            f"the chain wrote no {DELIVER_DIRNAME}/{REPORT_NAME} under {folder}, "
            f"so there is no report to return")
    return json.loads(path.read_text(encoding="utf-8"))


def stage_tokenizer(report, folder) -> str:
    """The tokenizer path the chain copied, for the stage uploader.

    ``_publish`` reads ``data.tokenizer_path`` from a train job, and a pipeline
    job holds no such field: the chain builds its corpus and copies the
    tokenizer beside it. The report names that path in the base stage's
    ``extra``, and the corpus folder is the fallback.
    """
    for stage in report.get("stages") or ():
        extra = (stage or {}).get("extra") or {}
        value = str(extra.get("tokenizer") or "")
        if value and Path(value).is_file():
            return value
    corpus = Path(folder) / CORPUS_DIRNAME
    found = sorted(corpus.glob(f"*{TOKENIZER_SUFFIX}")) \
        if corpus.is_dir() else []
    return str(found[0]) if found else ""


def publish_job_json(job, tokenizer) -> str:
    """The job document ``_publish`` reads, built from a pipeline job.

    The uploader reads ``data.tokenizer_path`` and nothing else of the job, so
    the app fills that one field from the chain's corpus and keeps the rest.
    """
    document = dict(job)
    data = dict(document.get("data") or {})
    data["tokenizer_path"] = str(tokenizer)
    document["data"] = data
    return json.dumps(document, sort_keys=True)


def shape_of(job: Mapping):
    """The model shape of one job, from the chain's own profile table.

    The shape has one home, ``nanochat_cpp.pipeline.PROFILES`` (P1), so the
    roofline command and the stage commands read the same numbers and neither
    keeps a copy of the shape. The import is inside the call because this file
    is also imported on a workstation that holds only the Modal SDK.
    """
    from nanochat_cpp import pipeline as chain  # noqa: PLC0415 - image only

    return chain.config(chain.Job.from_dict(dict(job)))


def model_flags(shape) -> list:
    """The model flags of one shape, from the one Python home of the list."""
    from nanochat_cpp import api  # noqa: PLC0415 - image only

    return list(api.model_flags(shape))


def base_shape(job) -> tuple:
    """The base stage's batch triple: rows per device, accumulation, devices.

    The three fields have one home, the chain's own
    :class:`nanochat_cpp.pipeline.Job`, so the roofline command models the batch
    the stages ran and never a copy of it. One missing field reads as the job's
    default, which is one row on one device, so an older job file still answers.
    """
    from nanochat_cpp import pipeline as chain  # noqa: PLC0415 - image only

    job = chain.Job.from_dict(dict(job))
    return int(job.batch), int(job.grad_accum), int(job.devices)


def roofline_argv(leg: Leg, job: Mapping) -> list:
    """The ``tools/nanochat roofline`` command gate G3 runs.

    The device is the leg's GPU and the precision is the leg's precision, so
    the prediction is the bound of the hardware that ran: ``--device h100
    --precision bf16`` for the H100 leg (section 8). The model flags come from
    ``nanochat_cpp.api.model_flags``, the one Python home of the model flag
    list, and the batch triple is the chain's own, so the shape the tool models
    is the shape the stages ran.
    """
    batch, grad_accum, devices = base_shape(job)
    return ["tools/nanochat", "roofline",
            "--device", leg.device,
            "--precision", leg.precision,
            "--batch", str(batch),
            "--grad-accum", str(grad_accum),
            "--devices", str(devices),
            *model_flags(shape_of(job)),
            "--json"]


def predicted_step_ms(document: Mapping) -> tuple:
    """The step bound and the binding limit of one roofline JSON document.

    ``step_seconds`` is the sum of the rows plus the gradient sync, and the
    limit of the row with the largest bound is the limit the step time reads.
    Every row of a report at this shape answers ``launch``, so the chain is
    bound by launches and by the host program, not by arithmetic (section 2 of
    ``docs/post-training.md``). The step bound answers ``None`` when
    the document carries no positive ``step_seconds``.
    """
    seconds = document.get("step_seconds")
    rows = [row for row in document.get("rows") or ()
            if isinstance(row, Mapping)]
    worst = max(rows,
                key=lambda row: float(row.get("bound_seconds") or 0.0),
                default={})
    limit = str((worst or {}).get("limit") or "")
    if not isinstance(seconds, (int, float)) or not float(seconds) > 0.0:
        return None, limit
    return 1000.0 * float(seconds), limit


def measure_roofline(leg: Leg, job: Mapping, run=None) -> dict:
    """Run the roofline tool in this container and record its prediction.

    The record is what gate G3 reads: the command, the leg's device and
    precision, the ``predicted_step_ms`` step bound, the binding ``limit``, and
    the ratio band of the gate (section 8). A tool that fails records
    ``error`` and no prediction, and the chain still answers with its report: a
    measurement that did not run is a failed gate and never a lost run.
    """
    argv = roofline_argv(leg, job)
    run = subprocess.run if run is None else run
    record = {"command": argv, "device": leg.device,
              "precision": leg.precision, "band": list(G3_RATIO_BAND)}
    try:
        result = run(argv, capture_output=True, text=True, check=False)
    except OSError as error:
        return dict(record, error=f"the tool did not start: {error}")
    code = int(getattr(result, "returncode", 1))
    if code != 0:
        lines = str(getattr(result, "stderr", "") or "").strip().splitlines()
        return dict(record,
                    error=f"the tool exited {code}: {' | '.join(lines[-3:])}")
    try:
        document = json.loads(str(getattr(result, "stdout", "") or ""))
    except ValueError as error:
        return dict(record, error=f"the tool wrote no JSON: {error}")
    predicted, limit = predicted_step_ms(document)
    if predicted is None:
        return dict(record, limit=limit,
                    error="the tool wrote no positive step_seconds")
    record = dict(record, schema=str(document.get("schema") or ""),
                  limit=limit, predicted_step_ms=predicted,
                  rows=len(document.get("rows") or ()))
    for key in ("tokens_per_step", "tokens_per_second",
                "weighted_peak_flops", "model_mfu", "optim_mfu",
                "optimizer_flops", "step_seconds"):
        if key in document:
            record[key] = document[key]
    for row in document.get("rows") or ():
        if isinstance(row, Mapping) and str(row.get("family") or "") == \
                "step_phase":
            if "flops" in row:
                record["step_flops"] = row["flops"]
            break
    return record


def _pipeline_on(leg: Leg, job_json: str, run_id: str, stage_json: str = "",
                 publish_json: str = "") -> str:
    """Run the whole chain of one job file on one leg and return its report.

    ``pipeline`` and ``pipeline_h100`` are thin faces of this function, so the
    two legs cannot drift: the :class:`Leg` they pass selects the image, the
    GPU, the precision, the architecture, and the roofline device (section 7).

    One job file runs the stages of ``docs/post-training.md`` section 1, and
    the container entry is the one design decision D10 names:
    ``tools/nanochat client --profile train -- python -m
    nanochat_cpp.pipeline <job.json>``. The function mirrors ``train``:
    ``max_containers=1`` keeps one chain at a time, ``_check_gpus`` stops a
    container that does not match the leg, the commit keeper makes the run
    directory visible to a poll, and ``worker.log`` holds the chain's output.

    The app rewrites ``out_root`` to ``/runs/<run_id>``, because the app owns
    the Volume path and one job runs several stages, so no stage owns the
    directory. The chain nests the job's own ``run_id`` under it.

    An empty ``publish_json`` stops after the chain, which has already
    delivered ``deliver/``. A non-empty value reuses :func:`_publish` for the
    Hub push of the final stage, so the chain gains no second uploader. The
    metadata is the same document a train publish sends; the tokenizer comes
    from the corpus the chain built.

    ``stage_json`` is accepted and ignored: the signature carries it so one
    client call shape serves every function, and the chain warm starts each
    stage from the checkpoint of the stage before it, so a Modal stage cache
    has nothing to point at. A non-empty value is noted on the log.

    The return value is one JSON document with ``leg``, ``report``,
    ``roofline``, ``publish``, ``source``, and ``run_dir``: the section 6.4
    answer of which nanochat.cpp the worker ran, the directory the chain wrote
    on the Volume, and the prediction gate G3 compares with the run.
    """
    source = package_source()
    print(f"modal: nanochat.cpp runs from the {source} path, on the "
          f"{leg.name} leg", file=sys.stderr)
    if stage_json:
        print("modal: a pipeline call takes no stage_json; the chain warm "
              "starts each stage from the one before it", file=sys.stderr)
    job = json.loads(job_json)
    job["out_root"] = str(Path(REMOTE_ROOT) / str(run_id))
    _check_gpus(leg, json.dumps(job, sort_keys=True))
    run_dir, job_path = _freeze_job(job, run_id)

    with _committed(runs):
        _run_logged(
            ["tools/nanochat", "client", "--profile", "train", "--",
             sys.executable, "-m", "nanochat_cpp.pipeline", str(job_path)],
            worker_env(source), run_dir / "worker.log", "chain")

    folder = chain_dir(run_dir, job)
    # A missing report raises here, before the publish. A zero exit with no
    # delivery is a failed gate, not an empty success.
    report = read_report(folder)
    # The prediction is measured after the chain, so a tool that fails costs a
    # gate and never the report the chain already delivered.
    roofline = measure_roofline(leg, job)
    published = {}
    if publish_json:
        published = _publish(
            publish_job_json(job, stage_tokenizer(report, folder)),
            folder / "rl", publish_json, leg)
    return json.dumps({"leg": leg.name, "report": report,
                       "roofline": roofline, "publish": published,
                       "source": source, "run_dir": str(folder)},
                      sort_keys=True)


@_job(H100, TIMEOUT_SECONDS, volumes=RUN_VOLUMES, secrets=True)
def pipeline(job_json: str, run_id: str, stage_json: str = "",
             publish_json: str = "") -> str:
    """Run the whole chain on the leg and return its report.

    The name stays bare, because ``notebooks/target.py`` resolves it through
    ``modal.Function.from_name``. :func:`_pipeline_on` is the body.
    """
    return _pipeline_on(H100, job_json, run_id, stage_json, publish_json)


# ---------------------------------------------------------------------------
# The corpus: the download and the tokenizer of the H100 leg
# ---------------------------------------------------------------------------

#: The directory of the runs Volume that holds the corpus of every job. It sits
#: beside a run directory, not inside one, because the corpus outlives one run
#: and a second job reads it again (``docs/post-training.md`` section 9
#: row 3). It is the same word as the run-level name above and a different
#: directory, so it has its own name.
CORPUS_VOLUME_DIRNAME = "corpus"

#: The characters the tokenizer trainer reads by default. A 32768-merge
#: vocabulary needs tens of millions of characters to use its merges, and 200
#: million is a few minutes of one core and a bounded first deploy.
TOKENIZER_CHARS = 200_000_000


#: The document one corpus download writes beside its shards. The chain reads
#: it as the manifest of the directory, so a shard left by an earlier download
#: cannot join a run (``docs/post-training.md`` section 9 row 3).
CORPUS_MANIFEST = "corpus.json"


def corpus_dir_name(urls: Sequence[str], name: str = "h100") -> str:
    """The Volume directory of one URL set: the name and a digest of the URLs.

    Two datasets must never share a directory. The FineWeb-Edu shard and the
    ClimbMix shard were both planned as ``00_<basename>.parquet`` under one
    directory keyed by the profile name, so the loader read the first in name
    order and answered ``only a one-column flat schema is supported`` for the
    other dataset's file. The digest keeps one URL set in one place and makes
    the download cache exact (section 9 row 3).
    """
    digest = hashlib.sha256("\n".join(str(url) for url in urls)
                            .encode("utf-8")).hexdigest()[:12]
    return f"{name}-{digest}"


def corpus_plan(urls: Sequence[str], root) -> dict:
    """The file each URL downloads to, and the tokenizer path beside them.

    The index prefix keeps the download order the order of the list, so the
    loader reads the shards the operator named in the order they named them. A
    URL whose last segment is not a parquet name takes a generated one, so a
    presigned link still lands somewhere sensible.
    """
    root = Path(root)
    files = []
    for index, url in enumerate(urls):
        name = str(url).rstrip("/").rsplit("/", 1)[-1]
        if not name.endswith(".parquet"):
            name = f"shard{index:03d}.parquet"
        files.append(root / f"{index:02d}_{name}")
    return {"dir": str(root),
            "files": [str(path) for path in files],
            "tokenizer": str(root / "tokenizer.nctoken")}


def download_argv(url: str, target) -> list:
    """The ``curl`` line that writes one corpus file.

    ``-f`` turns an HTTP error into a non-zero status, so a wrong URL fails the
    function instead of leaving an empty file that the tokenizer trainer then
    reads. ``-L`` follows the redirect Hugging Face answers with.
    """
    return ["curl", "-f", "-L", "--retry", "3", "--create-dirs",
            "--output", str(target), str(url)]


def tokenizer_argv(files: Sequence[str], out, vocab_size: int,
                   max_chars: int = TOKENIZER_CHARS) -> list:
    """The ``tok_train_main`` line that writes the ``NCTOKEN1`` artifact.

    The trainer runs through ``tools/nanochat``, which applies the sandbox and
    sets the sentinel every executable requires, so the corpus function uses
    the same entry point as the chain.
    """
    return ["tools/nanochat", "run", "t0-cpu", "--", TOKENIZER_BIN,
            "--parquet", ",".join(str(path) for path in files),
            "--text-column", "text",
            "--vocab-size", str(int(vocab_size)),
            "--max-chars", str(int(max_chars)),
            "--out", str(out)]


def tokenizer_ids(path) -> int:
    """The identifier count of an ``NCTOKEN1`` artifact, or 0 when it is absent.

    The count comes from the tree's own reader (``nanochat_cpp.data``), which
    needs no third party, so the corpus function can decide whether a cached
    artifact already matches the vocabulary it was asked for.
    """
    from nanochat_cpp import data  # noqa: PLC0415 - image only

    try:
        return len(data.token_byte_lengths(data.read_nctoken1(path)))
    except (OSError, ValueError):
        return 0


def process_tail(result, lines: int = 5) -> str:
    """The last lines a finished process wrote, for a failure message.

    A child that fails in a container writes its reason to stderr, and that
    stderr is the only place the reason exists. A bare exit status sends the
    operator to the Modal log for it; the tail puts the reason beside the
    status (``docs/post-training.md`` section 9 row 3).
    """
    text = "\n".join(part for part in (getattr(result, "stdout", ""),
                                      getattr(result, "stderr", "")) if part)
    kept = text.strip().splitlines()[-max(1, int(lines)):]
    return " | ".join(kept)


@_job(H100, TIMEOUT_SECONDS, needs_gpu=False, volumes=RUN_VOLUMES, secrets=True)
def corpus(job_json: str, urls_json: str, name: str = "h100",
           vocab_size: int = 0, max_chars: int = TOKENIZER_CHARS) -> str:
    """Download a parquet corpus to the Volume and train its tokenizer.

    The corpus is the input of the H100 leg and it outlives one run, so it
    lives on the ``nanochat-runs`` Volume and a second job reuses it: a file the
    function downloaded before is not fetched again, and a tokenizer whose
    identifier count already matches ``vocab_size`` is not trained again. The
    returned document is what :func:`run_training_pipeline` merges into the job as
    ``corpus_path`` and ``tokenizer_path``.

    ``vocab_size`` 0 reads the job's own profile here, in the container, which
    holds the installed package. The local entry point therefore needs no
    package of its own: the vocabulary, the profile, and the shape have one
    home, and it is the image.

    The parquet must hold one flat column named ``text``. The native reader
    refuses a multi-column schema, so a public dataset that ships its metadata
    beside the text must be reshaped first
    (``docs/data.md``). ``karpathy/climbmix-400b-shuffle`` is the
    corpus the tree already names, and ``shard_00000.parquet`` is 92 MB.

    This function holds no device. It runs on the H100 image because that image
    holds ``curl`` and the tokenizer trainer, and it commits the Volume so the
    answer survives the container.
    """
    urls = [str(url) for url in json.loads(urls_json)]
    if not urls:
        raise ValueError("corpus: give at least one parquet URL")
    if int(vocab_size) <= 0:
        vocab_size = int(shape_of(json.loads(job_json)).vocab_size)
    plan = corpus_plan(urls, Path(REMOTE_ROOT) / CORPUS_VOLUME_DIRNAME
                       / corpus_dir_name(urls, str(name)))
    Path(plan["dir"]).mkdir(parents=True, exist_ok=True)
    for url, target in zip(urls, plan["files"]):
        cached = Path(target)
        if cached.is_file() and cached.stat().st_size > 0:
            print(f"corpus: {cached.name} is on the Volume already",
                  file=sys.stderr)
            continue
        print(f"corpus: downloading {url}", file=sys.stderr)
        result = subprocess.run(download_argv(url, target), check=False,
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"corpus: curl exited {result.returncode} for {url}: "
                f"{process_tail(result)}")
    plan["vocab_size"] = int(vocab_size)
    plan["tokenizer_ids"] = tokenizer_ids(plan["tokenizer"])
    if plan["tokenizer_ids"] != int(vocab_size):
        print(f"corpus: training a {int(vocab_size)}-identifier tokenizer",
              file=sys.stderr)
        argv = tokenizer_argv(plan["files"], plan["tokenizer"], vocab_size,
                              max_chars)
        result = subprocess.run(argv, env=worker_env(package_source()),
                                check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"corpus: the tokenizer trainer exited {result.returncode}: "
                f"{process_tail(result)}")
        plan["tokenizer_ids"] = tokenizer_ids(plan["tokenizer"])
        if plan["tokenizer_ids"] != int(vocab_size):
            raise RuntimeError(
                f"corpus: the trainer wrote {plan['tokenizer_ids']} identifiers "
                f"and the job asks for {int(vocab_size)}; raise --max-chars")
    runs.commit()
    document = Path(plan["dir"]) / CORPUS_MANIFEST
    document.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")
    runs.commit()
    return json.dumps(plan, sort_keys=True)


def step_split_argv(job: Mapping, corpus: Mapping, steps: int = 6) -> list:
    """The ``train_main`` line that reports the phase split of one step.

    The trainer is the single-device one, because it is the only entry point
    that times the phases: ``data_ms``, ``fwd_ms``, ``bwd_ms``, ``sync_ms``, and
    ``opt_ms``. The shape and the batch come from the job, so the split is the
    split of the run being explained and not of a copy of it.
    """
    batch, grad_accum, devices = base_shape(job)
    if int(devices) != 1:
        raise ValueError(
            f"step_split: one device at a time, and the job names {devices}")
    files = [str(name) for name in (corpus or {}).get("files") or ()]
    tokenizer = str((corpus or {}).get("tokenizer") or "")
    if not files or not tokenizer:
        raise ValueError(
            "step_split: the corpus document needs `files` and `tokenizer`")
    return ["tools/nanochat", "train", "--", TRAIN_BIN, "train",
            *model_flags(shape_of(job)),
            "--batch", str(int(batch)),
            "--grad-accum", str(int(grad_accum)),
            "--num-iterations", str(int(steps)),
            "--log-every", "1",
            "--tokenizer", tokenizer,
            "--train-parquet", ",".join(files),
            "--text-column", "text",
            "--device", H100.device,
            "--hw-check", "off",
            "--checkpoint", f"{REMOTE_ROOT}/split/checkpoint.ckpt"]


@_job(H100, TIMEOUT_SECONDS, volumes=RUN_VOLUMES, secrets=True)
def step_split(job_json: str, corpus_json: str, steps: int = 6) -> str:
    """Run one short training on the H100 and return its phase split.

    The chain reports one number per step, so a step far from its roofline bound
    cannot be attributed from the chain's report. This function runs the phase
    timer on the same GPU, at the same shape and batch, and returns the lines.
    It reads the corpus the ``corpus`` function left on the Volume, so it costs
    one container start and a few seconds of training.
    """
    job = json.loads(job_json)
    corpus = json.loads(corpus_json)
    Path(f"{REMOTE_ROOT}/split").mkdir(parents=True, exist_ok=True)
    argv = step_split_argv(job, corpus, steps)
    result = subprocess.run(argv, env=worker_env(package_source()),
                            capture_output=True, text=True, check=False)
    measured = [line for line in result.stdout.splitlines()
                if line.startswith("step ")]
    runs.commit()
    return json.dumps({"command": argv, "status": int(result.returncode),
                       "steps": measured,
                       "tail": process_tail(result, lines=8)}, sort_keys=True)


# ---------------------------------------------------------------------------
# The H100 profile image and Nsight Systems trace helpers
# ---------------------------------------------------------------------------

#: The directory of the trace inside one run directory.
PROFILE_DIRNAME = "profile"

#: The report names the trace is cut into. The two sums are small and the two
#: traces are the timeline: the GPU kernels and the CPU driver API calls. The
#: cuBLAS sum is asked for only when the trace collected that domain, because
#: the library call is where a small GEMM's host time hides.
NSYS_SUM_REPORTS = ("cuda_gpu_kern_sum", "cuda_api_sum", "osrt_sum",
                    "cuda_gpu_mem_time_sum")
NSYS_TRACE_REPORTS = ("cuda_gpu_trace", "cuda_api_trace")

#: The default trace domains and the default sampling mode. The CUDA activity
#: and the OS runtime calls answer a device question. A host question takes the
#: ``cublas`` domain, because a cuBLAS call is not a CUDA runtime call and the
#: time inside it is invisible to every other domain.
NSYS_TRACE_DOMAINS = "cuda,osrt"
NSYS_SAMPLE = "none"

#: The images of the legs with Nsight Systems on top, keyed by leg name. The
#: cache is separate from :data:`_IMAGES`, so a trace costs one layer and the
#: training functions keep the image they already build.
_PROFILE_IMAGES: dict = {}


def profile_image_for(leg: Leg):
    """The image of one leg with Nsight Systems installed.

    The profiler is an apt layer of the toolkit, below the tree copy, so a
    source change does not reinstall it. The trace is still a measurement of the
    library the chain ran, because the container builds that library itself.
    """
    built = _PROFILE_IMAGES.get(leg.name)
    if built is None:
        built = _PROFILE_IMAGES[leg.name] = _build_image(leg, profile=True)
    return built


def nsys_argv(stem, driver: Sequence[str],
              domains: str = NSYS_TRACE_DOMAINS,
              sample: str = NSYS_SAMPLE) -> list:
    """The ``nsys profile`` line that traces one driver command.

    ``domains`` selects the activity collected: the CUDA activity and the OS
    runtime calls by default, and ``cublas`` as well when the question is the
    host time inside a library call. ``sample`` is ``none`` for a device trace
    and ``cpu`` for a host trace; a CPU sample adds the stack of the thread, so
    a host cost inside the trainer's own code is attributed to a function.

    ``--force-overwrite`` lets a second trace of the same run replace the first
    instead of stopping for a question. The application follows the options
    with no ``--`` separator: version 2023.4.4 reads a bare ``--`` as an empty
    long option and rejects the whole line as ambiguous.
    """
    argv = ["nsys", "profile", "--force-overwrite=true",
            f"--output={stem}",
            f"--trace={domains}",
            f"--sample={sample}",
            "--cpuctxsw=none",
            "--cuda-memory-usage=false", "--stats=false"]
    if str(sample).lower() != "none":
        # A stack is what turns a host sample into an attribution. The frame
        # pointer is the cheap method, and a release build keeps enough of it
        # to name the trainer's own function.
        argv.append("--backtrace=fp")
    return [*argv, *driver]


def nsys_export_argv(report, stem) -> list:
    """The ``nsys export`` line that writes the SQLite copy of one trace."""
    return ["nsys", "export", "--force-overwrite=true", "--type=sqlite",
            f"--output={stem}.sqlite", str(report)]


def nsys_stats_argv(report, stem, reports) -> list:
    """The ``nsys stats`` line that writes the CSV reports of one trace.

    ``--force-export`` lets a second report read the same SQLite export the
    first one wrote. Without it, a call that asks for two reports from one
    trace writes the first and refuses the second, because the export is now
    older than the report it came from.
    """
    return ["nsys", "stats", "--force-overwrite=true", "--force-export=true",
            "--format=csv", f"--report={','.join(reports)}",
            f"--output={stem}", str(report)]


def _run_step(argv, env, log) -> int:
    """Run one step of the profile and write its output to ``log``.

    A step that fails is recorded and the profile continues, because a missing
    timeline report costs one fact and never the trace the other steps wrote.
    """
    log.write(f"$ {' '.join(str(item) for item in argv)}\n")
    log.flush()
    try:
        result = subprocess.run(argv, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    except OSError as error:
        log.write(f"modal: {error}\n")
        return 127
    log.write(f"modal: exit {result.returncode}\n")
    log.flush()
    return int(result.returncode)


def _csv_rows(path, limit: int = 25) -> list:
    """The rows of one ``nsys stats`` CSV file, the longest first.

    The two sum reports are sorted by their total time column, so a reader sees
    the cost a kernel or a call owns before the row that is a hundredth of it.
    """
    import csv  # noqa: PLC0415 - one small read of one report

    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)]
    total_key = next((name for name in (
        "Total Time (ns)", "Total Time", "Time (%)", "Total (MB)")
        if rows and name in rows[0]), None)
    if total_key is not None:
        def key(row):
            try:
                return float(str(row.get(total_key, 0)).replace(",", ""))
            except ValueError:
                return 0.0
        rows.sort(key=key, reverse=True)
    return rows[:limit]


#: The reports a kernel-time question reads. The sum report totals each kernel,
#: and the byte-rate report states the traffic of each one beside its launch
#: shape. The copy report keeps the timed copies out of the kernel rows.
NSYS_KERNEL_REPORTS = ("cuda_gpu_kern_sum", "cuda_gpu_kern_gb_sum",
                       "cuda_gpu_mem_time_sum")


def _profile_in_image(command: list, argv_json: str, stem: str,
                      domains: str = NSYS_TRACE_DOMAINS,
                      sample: str = NSYS_SAMPLE) -> str:
    """Trace one in-image command and return the rows of its reports.

    The trace stays in the container, because a kernel-time question needs the
    sums and not the timeline: a benchmark's trace is hundreds of megabytes.
    A split weight gradient runs two kernels a call, and the benchmark's row
    states the sum of the two and not the share of each.
    """
    argv = [str(item) for item in json.loads(argv_json or "[]")]
    full = [*command, *argv]
    trace = Path("/tmp") / stem
    trace.parent.mkdir(parents=True, exist_ok=True)
    report = trace.with_suffix(".nsys-rep")
    log_path = trace.with_suffix(".log")
    env = worker_env(package_source())
    status = {}
    with log_path.open("w", encoding="utf-8") as log:
        status["profile"] = _run_step(nsys_argv(trace, full, domains, sample),
                                       env, log)
        if report.is_file():
            for name in NSYS_KERNEL_REPORTS:
                status[name] = _run_step(
                    nsys_stats_argv(report, trace, (name,)), env, log)
    answer = {
        "command": full,
        "status": int(status.get("profile", 1)),
        "report_bytes": report.stat().st_size if report.is_file() else 0,
        "reports": {name: _csv_rows(trace.parent / f"{trace.name}_{name}.csv",
                                    limit=40)
                    for name in NSYS_KERNEL_REPORTS},
        "log_tail": "\n".join(
            log_path.read_text(encoding="utf-8").splitlines()[-30:]),
    }
    return json.dumps(answer, sort_keys=True)


@_job(H100, 1800, image=profile_image_for(H100))
def profile_muon_h100(argv_json: str = "[]") -> str:
    """Profile the Muon benchmark with Nsight Systems on the H100 leg.

    The kernel sums are the one attribution the benchmark's own rows cannot
    give: a stage row states a whole group or a whole stage, and a pass of it is
    a kernel in this trace.

        modal run tools/modal/app.py::gpu_job --name muon_profile \\
            --argv '["--profile","anchor_medium","--muon","--parts","stage"]'
    """
    return _profile_in_image(["tools/nanochat", "bench", "--", BENCH_BIN],
                             argv_json, "muon_profile")


@_job(H100, 1800, image=profile_image_for(H100))
def profile_gemm_h100(argv_json: str = "[]") -> str:
    """Profile the hand GEMM benchmark with Nsight Systems on the H100 leg.

    The binary is the one the gates read, so the sums belong to the body the seam
    serves. ``--row`` selects one row of the benchmark's set:

        modal run tools/modal/app.py::gpu_job --name gemm_profile \\
            --argv '["--rows","production","--row","linear:wgrad:kv",
            "--arms","wgmma","--rounds","3"]'

    A split shape's reduction pass is the second kernel of the trace, so its
    share of the call is a measurement and not an estimate.
    """
    return _profile_in_image(["tools/nanochat", "bench", "--", GEMM_BENCH_BIN],
                             argv_json, "gemm_profile")


# ---------------------------------------------------------------------------
# The optimization loop: one stage, one device, one trace or one measurement
# ---------------------------------------------------------------------------

#: The stages the loop targets. Three of them train and one only measures, so
#: ``eval`` reports a throughput and no MFU.
PGO_STAGES = ("base", "sft", "rl", "eval")

#: One driver module for all four stages, so a stage costs a branch and not a
#: second file. It runs the chain's own stage function where the chain has one,
#: and it prints one JSON document whatever the stage: the loop reads that
#: document, so a stage that reports nothing is a fault the loop sees at once.
#:
#: A stage that the chain always runs after another one runs here on a fresh
#: model. The trace measures a throughput, and the shapes are the same whether
#: the weights came from a checkpoint or from the initializer.
PGO_DRIVER = (
    '"""Run one stage of one job file for the optimization loop."""\n'
    "import dataclasses, json, sys, time\n"
    "from pathlib import Path\n"
    "from nanochat_cpp import api, pipeline as pl, rl, sft\n"
    "\n"
    "\n"
    "def metric_times(path):\n"
    "    \"\"\"The per-step seconds a driver wrote, in milliseconds.\"\"\"\n"
    "    times = []\n"
    "    if not path or not Path(path).is_file():\n"
    "        return times\n"
    "    for line in Path(path).read_text(encoding='utf-8').splitlines():\n"
    "        line = line.strip()\n"
    "        if not line:\n"
    "            continue\n"
    "        try:\n"
    "            record = json.loads(line)\n"
    "        except ValueError:\n"
    "            continue\n"
    "        value = record.get('step_seconds')\n"
    "        if value:\n"
    "            times.append(1000.0 * float(value))\n"
    "    return times\n"
    "\n"
    "\n"
    "def deltas(marks):\n"
    "    \"\"\"The gap between successive timestamps, in milliseconds.\"\"\"\n"
    "    return [1000.0 * (after - before)\n"
    "            for before, after in zip(marks, marks[1:])]\n"
    "\n"
    "\n"
    "def run(stage, job, steps):\n"
    "    \"\"\"One stage of one job at a step budget.\"\"\"\n"
    "    shape = pl.config(job)\n"
    "    corpus = pl.build_corpus(job)\n"
    "    answer = {'stage': stage, 'steps': int(steps)}\n"
    "    if stage == 'base':\n"
    "        record = pl.stage_base(dataclasses.replace(job, base_steps=steps))\n"
    "        answer['stage_seconds'] = float(record.seconds)\n"
    "        answer['step_ms'] = metric_times(record.extra.get('metrics'))\n"
    "        answer['mfu'] = record.extra.get('mfu')\n"
    "        answer['tokens_per_second'] = record.extra.get('tokens_per_sec')\n"
    "        answer['rates'] = dict(record.extra or {})\n"
    "        return answer\n"
    "    tokenizer = api.Tokenizer.load(corpus['tokenizer'])\n"
    "    if stage == 'sft':\n"
    "        folder = Path(str(pl._run_dir(job))) / 'sft'\n"
    "        folder.mkdir(parents=True, exist_ok=True)\n"
    "        shard = folder / 'pgo_rows.nchsft'\n"
    "        sft.pack(shard, pl._conversations(corpus), tokenizer, shape.seq_len)\n"
    "        started = time.monotonic()\n"
    "        status = sft.run(shard, folder / 'pgo.ckpt', config=shape,\n"
    "                         num_iterations=int(steps), batch=pl.SFT_BATCH,\n"
    "                         seq_len=shape.seq_len, seed=int(job.seed))\n"
    "        answer['stage_seconds'] = time.monotonic() - started\n"
    "        answer['status'] = int(status)\n"
    "        return answer\n"
    "    if stage == 'rl':\n"
    "        prompts = pl._conversations(corpus)[:int(job.num_prompts)]\n"
    "        marks = [time.monotonic()]\n"
    "        phases = {}\n"
    "\n"
    "        def on_phase(name, seconds):\n"
    "            phases[name] = phases.get(name, 0.0) + float(seconds)\n"
    "\n"
    "        def on_step(step, loss, grad_norm, rewards):\n"
    "            marks.append(time.monotonic())\n"
    "\n"
    "        report = rl.run(pl.GradedReward(), prompts,\n"
    "                        num_samples=int(job.num_samples), steps=int(steps),\n"
    "                        config=shape, max_tokens=int(job.max_tokens),\n"
    "                        temperature=float(job.temperature),\n"
    "                        top_k=int(job.top_k), seed=int(job.seed),\n"
    "                        on_step=on_step, on_phase=on_phase,\n"
    "                        save_final=False)\n"
    "        answer['step_ms'] = deltas(marks)\n"
    "        answer['stage_seconds'] = sum(answer['step_ms']) / 1000.0\n"
    "        answer['phase_ms'] = {key: 1000.0 * value\n"
    "                              for key, value in sorted(phases.items())}\n"
    "        answer['phase_ms_mean'] = {key: value / max(1, int(steps))\n"
    "                                   for key, value in answer['phase_ms'].items()}\n"
    "        answer['mean_rewards'] = [float(value)\n"
    "                                  for value in report.mean_rewards]\n"
    "        return answer\n"
    "    model = api.Model(shape)\n"
    "    started = time.monotonic()\n"
    "    report = api.evaluate(model, corpus['parquet'], tokenizer,\n"
    "                          steps=int(steps), batch=pl.EVAL_BATCH,\n"
    "                          seed=int(job.seed))\n"
    "    answer['stage_seconds'] = max(time.monotonic() - started, 1e-9)\n"
    "    answer['samples_per_second'] = float(steps) / answer['stage_seconds']\n"
    "    answer['bpb'] = float(report.bpb)\n"
    "    return answer\n"
    "\n"
    "\n"
    "def main():\n"
    "    stage, job_path, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
    "    job = pl.Job.read(job_path)\n"
    "    print(json.dumps(run(stage, job, steps), sort_keys=True), flush=True)\n"
    "\n"
    "\n"
    "main()\n"
)


def pgo_driver_argv(driver_path, stage, job_path, steps) -> list:
    """The command the container runs for one stage of one job."""
    return [sys.executable, str(driver_path), str(stage), str(job_path),
            str(int(steps))]


def _timeout_run(argv, env, log, seconds: int) -> int:
    """Run one command with a wall-clock cap, and stop it politely.

    Nsight Systems writes its report when the application exits, so the cap
    sends ``SIGINT`` to the process group first. That is the signal the driver
    already handles: it saves its checkpoint and returns. A process still alive
    after the grace period is killed, and the answer says which happened.
    """
    log.write(f"$ {' '.join(str(item) for item in argv)}\n")
    log.flush()
    try:
        started = time.monotonic()
        process = subprocess.Popen(argv, env=env, stdout=log,
                                   stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except OSError as error:
        log.write(f"modal: {error}\n")
        return 127
    try:
        return int(process.wait(timeout=max(30, int(seconds))))
    except subprocess.TimeoutExpired:
        log.write(f"modal: the cap of {seconds} s reached; sending SIGINT\n")
        log.flush()
        for signal_number, grace in ((signal.SIGINT, 60), (signal.SIGKILL, 15)):
            try:
                os.killpg(os.getpgid(process.pid), signal_number)
            except OSError:
                break
            try:
                return int(process.wait(timeout=grace))
            except subprocess.TimeoutExpired:
                continue
        return -int(time.monotonic() - started)


def _pgo_paths(job: dict, run_id: str):
    """The run directory, the job file it froze, and the driver it runs."""
    job["out_root"] = str(Path(REMOTE_ROOT) / str(run_id))
    run_dir, job_path = _freeze_job(job, run_id)
    driver_path = run_dir / "pgo_driver.py"
    driver_path.write_text(PGO_DRIVER, encoding="utf-8")
    return run_dir, job_path, driver_path


#: The names of the CUDA runtime callbacks a CUPTI activity trace records.
CUPTI_API_NAMES = {
    10: "cudaGetLastError",
    17: "cudaGetDevice",
    20: "cudaMalloc",
    22: "cudaFree",
    31: "cudaMemcpy",
    49: "cudaMemset",
    53: "cudaGetSymbolAddress",
    134: "cudaEventCreateWithFlags",
    135: "cudaEventRecord",
    147: "cudaStreamWaitEvent",
    198: "cudaStreamCreateWithFlags",
    200: "cudaDeviceGetAttribute",
    211: "cudaLaunchKernel",
    251: "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
    273: "cudaFuncSetAttribute",
    329: "cudaOccupancyAvailableDynamicSMemPerBlock",
    406: "cudaGetDriverEntryPoint",
    433: "cudaOccupancyMaxActiveClusters",
    440: "cudaGetDeviceProperties",
}

#: The CUPTI preload source, beside this file in the tree.
CUPTI_TRACE_SOURCE = "tools/modal/cupti_trace.cc"


def _cupti_preload_library() -> Path:
    """Compile the CUPTI activity preload library in the container."""
    source = REPO / CUPTI_TRACE_SOURCE
    if not source.is_file():
        raise RuntimeError(f"CUPTI preload source is missing: {source}")
    target = Path("/tmp/libnanochat_cupti_trace.so")
    cuda = Path("/usr/local/cuda")
    result = subprocess.run(
        ["g++", "-O2", "-shared", "-fPIC",
         f"-I{cuda / 'include'}", str(source),
         f"-L{cuda / 'targets' / 'x86_64-linux' / 'lib'}", "-lcupti",
         "-o", str(target)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "the CUPTI preload library failed to compile: "
            + "\n".join((result.stdout + result.stderr).splitlines()[-12:]))
    return target


def _cupti_has_device_records(path: Path) -> bool:
    """True when one CUPTI part file holds a kernel, copy, or memset record."""
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line[:1] in ("K", "M", "S"):
                    return True
    except OSError:
        return False
    return False


def _cupti_write_summary(path: Path, header: Sequence[str], rows) -> None:
    """Write one summary CSV in the shape the report helpers read."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _cupti_convert(trace_dir: Path, stage: str, prefix: Path) -> dict:
    """Merge the CUPTI part files into the CSV reports the loop reads.

    The preload library writes one part file per process. The process that
    uses CUDA is the only one with device records, so a part with no kernel,
    copy, or memset record is skipped. The output has the two timeline CSVs the
    analyzer reads and the summary CSVs the report lists.
    """
    trace_dir = Path(trace_dir)
    parts = sorted(prefix.parent.glob(f"{prefix.name}.*.csv"))
    selected = [path for path in parts if _cupti_has_device_records(path)]
    if not selected:
        raise RuntimeError(
            f"CUPTI wrote no device activity records under {prefix}")
    gpu_path = trace_dir / "timeline_cuda_gpu_trace.csv"
    api_path = trace_dir / "timeline_cuda_api_trace.csv"
    kernels: dict = {}
    copies: dict = {}
    apis: dict = {}
    counts = {"kernels": 0, "copies": 0, "memsets": 0, "apis": 0}
    with gpu_path.open("w", newline="", encoding="utf-8") as gpu_file, \
            api_path.open("w", newline="", encoding="utf-8") as api_file:
        gpu_writer = csv.writer(gpu_file)
        api_writer = csv.writer(api_file)
        gpu_writer.writerow(["Start (ns)", "Duration (ns)", "Name",
                             "Bytes (MB)"])
        api_writer.writerow(["Start (ns)", "Duration (ns)", "Name"])
        for part in selected:
            with part.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    kind = line[0]
                    if kind == "K":
                        fields = line.split(",", 10)
                        if len(fields) < 11:
                            continue
                        name = fields[10]
                        start = int(fields[1])
                        end = int(fields[2])
                        gpu_writer.writerow([start, end - start, name, 0])
                        entry = kernels.setdefault(
                            name, [0, 0, end - start, end - start])
                        entry[0] += 1
                        entry[1] += end - start
                        entry[2] = min(entry[2], end - start)
                        entry[3] = max(entry[3], end - start)
                        counts["kernels"] += 1
                    elif kind == "M":
                        fields = line.split(",", 6)
                        if len(fields) < 7:
                            continue
                        name = fields[6]
                        start = int(fields[1])
                        end = int(fields[2])
                        payload = int(fields[4])
                        gpu_writer.writerow(
                            [start, end - start, name, payload / 1e6])
                        entry = copies.setdefault(name, [0, 0, 0])
                        entry[0] += 1
                        entry[1] += end - start
                        entry[2] += payload
                        counts["copies"] += 1
                    elif kind == "S":
                        fields = line.split(",", 4)
                        if len(fields) < 5:
                            continue
                        start = int(fields[1])
                        end = int(fields[2])
                        payload = int(fields[4])
                        name = "[CUDA memset]"
                        gpu_writer.writerow(
                            [start, end - start, name, payload / 1e6])
                        entry = copies.setdefault(name, [0, 0, 0])
                        entry[0] += 1
                        entry[1] += end - start
                        entry[2] += payload
                        counts["memsets"] += 1
                    elif kind == "A":
                        fields = line.split(",", 3)
                        if len(fields) < 4:
                            continue
                        cbid = int(fields[3])
                        start = int(fields[1])
                        end = int(fields[2])
                        name = CUPTI_API_NAMES.get(
                            cbid, f"runtime:{cbid}")
                        api_writer.writerow([start, end - start, name])
                        entry = apis.setdefault(name, [0, 0])
                        entry[0] += 1
                        entry[1] += end - start
                        counts["apis"] += 1
    total_kernel = sum(entry[1] for entry in kernels.values())
    kernel_rows = [
        [round(100.0 * entry[1] / total_kernel, 1) if total_kernel else 0.0,
         entry[1], entry[0], round(entry[1] / entry[0], 1),
         round(entry[1] / entry[0], 1), entry[2], entry[3], 0, name]
        for name, entry in sorted(
            kernels.items(), key=lambda item: -item[1][1])]
    _cupti_write_summary(
        trace_dir / f"{stage}_cuda_gpu_kern_sum.csv",
        ["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)",
         "Min (ns)", "Max (ns)", "StdDev (ns)", "Name"], kernel_rows)
    total_api = sum(entry[1] for entry in apis.values())
    api_rows = [
        [round(100.0 * entry[1] / total_api, 1) if total_api else 0.0,
         entry[1], entry[0], round(entry[1] / entry[0], 1), name]
        for name, entry in sorted(
            apis.items(), key=lambda item: -item[1][1])]
    _cupti_write_summary(
        trace_dir / f"{stage}_cuda_api_sum.csv",
        ["Time (%)", "Total Time (ns)", "Num Calls", "Avg (ns)", "Name"],
        api_rows)
    total_mem = sum(entry[1] for entry in copies.values())
    mem_rows = [
        [round(100.0 * entry[1] / total_mem, 1) if total_mem else 0.0,
         entry[1], entry[0], round(entry[1] / entry[0], 1),
         round(entry[2] / 1e6, 3), name]
        for name, entry in sorted(
            copies.items(), key=lambda item: -item[1][1])]
    _cupti_write_summary(
        trace_dir / f"{stage}_cuda_gpu_mem_time_sum.csv",
        ["Time (%)", "Total Time (ns)", "Num Calls", "Avg (ns)",
         "Total (MB)", "Name"], mem_rows)
    _cupti_write_summary(trace_dir / f"{stage}_osrt_sum.csv", ["Name"], [])
    for path in parts:
        try:
            path.unlink()
        except OSError:
            pass
    return counts


def _trace_on(leg: Leg, stage: str, job_json: str, run_id: str,
              steps: int, seconds: int, domains: str = NSYS_TRACE_DOMAINS,
              sample: str = NSYS_SAMPLE) -> str:
    """Trace one stage of one job file on one leg and return the artifacts.

    The driver is the chain's own stage function, so the trace belongs to the
    run the report describes. The cap of ``seconds`` arrives as a signal and not
    as a kill, so a run that the cap stops still writes its report.
    """
    if stage not in PGO_STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    source = package_source()
    job = json.loads(job_json)
    _check_gpus(leg, json.dumps(job, sort_keys=True))
    run_dir, job_path, driver_path = _pgo_paths(job, run_id)
    trace_dir = run_dir / PROFILE_DIRNAME
    trace_dir.mkdir(parents=True, exist_ok=True)
    report = trace_dir / f"{stage}.nsys-rep"
    env = worker_env(source)
    # The PGO driver runs the stage directly inside the container, without
    # `tools/nanochat` as a parent, so it states the deliberate unsandboxed
    # sentinel the worker's entry point requires.
    env.setdefault("NANOCHAT_SANDBOX_BACKEND", "none")
    env.setdefault("NANOCHAT_SANDBOX", "off")
    log_path = run_dir / "profile.log"
    status = {}
    sums = list(NSYS_SUM_REPORTS)
    if "cublas" in str(domains):
        sums.append("cublas_api_sum")
    with _committed(runs):
        with log_path.open("w", encoding="utf-8") as log:
            nsys_code = _timeout_run(
                nsys_argv(trace_dir / stage,
                          pgo_driver_argv(driver_path, stage, job_path, steps),
                          domains, sample), env, log, seconds)
            status["profile"] = nsys_code
            if report.is_file():
                status["sqlite"] = _run_step(
                    nsys_export_argv(report, trace_dir / stage), env, log)
                status["sums"] = _run_step(
                    nsys_stats_argv(report, trace_dir / stage, sums), env, log)
                status["traces"] = _run_step(
                    nsys_stats_argv(report, trace_dir / "timeline",
                                    NSYS_TRACE_REPORTS), env, log)
            else:
                log.write(
                    f"modal: nsys wrote no report (exit {nsys_code}); "
                    "collecting a CUPTI activity trace\n")
                log.flush()
                library = _cupti_preload_library()
                cupti_env = dict(env)
                preload = str(library)
                if env.get("LD_PRELOAD"):
                    preload = preload + ":" + str(env["LD_PRELOAD"])
                cupti_env["LD_PRELOAD"] = preload
                prefix = Path("/tmp") / f"{stage}.cupti.part"
                cupti_env["CUPTI_TRACE_OUT"] = str(prefix)
                status["profile"] = _timeout_run(
                    pgo_driver_argv(driver_path, stage, job_path, steps),
                    cupti_env, log, seconds)
                try:
                    converted = _cupti_convert(trace_dir, stage, prefix)
                except Exception as error:  # noqa: BLE001 - report the fault
                    log.write(f"modal: CUPTI conversion failed: {error}\n")
                    status["cupti"] = 1
                else:
                    status["cupti"] = 0
                    log.write("modal: CUPTI activity " +
                              json.dumps(converted, sort_keys=True) + "\n")
    files = [{"name": path.name, "bytes": path.stat().st_size}
             for path in sorted(trace_dir.iterdir())]
    answer = {"leg": leg.name, "stage": stage, "steps": int(steps),
              "seconds": int(seconds), "domains": str(domains),
              "sample": str(sample), "source": source,
              "run_dir": str(run_dir), "trace_dir": str(trace_dir),
              "report": str(report), "status": status, "files": files,
              "kernel_sum": _csv_rows(trace_dir / f"{stage}_cuda_gpu_kern_sum.csv"),
              "api_sum": _csv_rows(trace_dir / f"{stage}_cuda_api_sum.csv"),
              "log_tail": "\n".join(
                  log_path.read_text(encoding="utf-8").splitlines()[-20:])}
    return json.dumps(answer, sort_keys=True)


def _measure_on(leg: Leg, stage: str, job_json: str, run_id: str,
                steps: int, seconds: int, times: int = 2) -> str:
    """Run one stage untraced, ``times`` times, and return what it reported.

    The profiler costs about 28 percent of the step rate, so the loop scores
    this answer and never the trace. Each run gets its own output root, so a
    metric file of one run cannot be read as the metric file of the next.
    """
    if stage not in PGO_STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    source = package_source()
    base_job = json.loads(job_json)
    _check_gpus(leg, json.dumps(base_job, sort_keys=True))
    env = worker_env(source)
    # The PGO driver runs the stage directly inside the container, without
    # `tools/nanochat` as a parent, so it states the deliberate unsandboxed
    # sentinel the worker's entry point requires.
    env.setdefault("NANOCHAT_SANDBOX_BACKEND", "none")
    env.setdefault("NANOCHAT_SANDBOX", "off")
    run_dir = Path(REMOTE_ROOT) / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "measure.log"
    results = []
    all_samples = []
    overall_before = _hardware_snapshot()
    with _committed(runs):
        with log_path.open("w", encoding="utf-8") as log:
            for index in range(max(1, int(times))):
                job = dict(base_job)
                driver_path = run_dir / f"pgo_driver_{index}.py"
                driver_path.write_text(PGO_DRIVER, encoding="utf-8")
                job["out_root"] = str(run_dir / f"run-{index}")
                job_path = run_dir / f"job-{index}.json"
                job_path.write_text(json.dumps(job, sort_keys=True) + "\n",
                                    encoding="utf-8")
                before = _hardware_snapshot()
                samples = []
                stop = threading.Event()

                def poll():
                    while not stop.is_set():
                        samples.append(_hardware_snapshot())
                        stop.wait(0.5)

                monitor = threading.Thread(target=poll, daemon=True)
                monitor.start()
                code = _timeout_run(
                    pgo_driver_argv(driver_path, stage, job_path, steps),
                    env, log, seconds)
                stop.set()
                monitor.join(timeout=1.0)
                after = _hardware_snapshot()
                all_samples.extend(samples)
                answer = _last_json_block(
                    log_path.read_text(encoding="utf-8"))
                results.append({
                    "run": index, "status": int(code),
                    "hardware": _gpu_summary(before, samples, after),
                    **(answer or {})})
    overall_after = _hardware_snapshot()
    document = {"leg": leg.name, "stage": stage, "steps": int(steps),
                "seconds": int(seconds), "source": source,
                "run_dir": str(run_dir), "runs": results,
                "hardware": _gpu_summary(overall_before, all_samples,
                                         overall_after),
                "log_tail": "\n".join(
                    log_path.read_text(encoding="utf-8").splitlines()[-20:])}
    return json.dumps(document, sort_keys=True)


def _last_json_block(text: str):
    """The last JSON object on one or more lines of a log."""
    for line in reversed(str(text or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


@_job(H100, TIMEOUT_SECONDS, image=profile_image_for(H100),
      volumes=RUN_VOLUMES, secrets=True)
def trace_stage_h100(stage: str, job_json: str, run_id: str, steps: int = 50,
                     seconds: int = 180, domains: str = NSYS_TRACE_DOMAINS,
                     sample: str = NSYS_SAMPLE) -> str:
    """Trace one stage of one job file on the H100 leg."""
    return _trace_on(H100, stage, job_json, run_id, steps, seconds, domains,
                     sample)


@_job(H100, TIMEOUT_SECONDS, image=profile_image_for(H100),
      volumes=RUN_VOLUMES, secrets=True)
def measure_stage_h100(stage: str, job_json: str, run_id: str,
                       steps: int = 50, seconds: int = 180,
                       times: int = 2) -> str:
    """Measure one stage of one job file on the H100 leg, untraced.

    It takes the profile image so one iteration builds one image: the tree hash
    decides the build, and a second image would double it for no gain.
    """
    return _measure_on(H100, stage, job_json, run_id, steps, seconds, times)


# ---------------------------------------------------------------------------
# The two-leg document: the summaries, the comparison, and the gates
# ---------------------------------------------------------------------------


def _number(value, default=None):
    """``value`` as a float when it is a number a gate can read."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def stage_facts(report, name: str) -> dict:
    """The record of the stage ``name`` in one report, or an empty document."""
    for stage in (report or {}).get("stages") or ():
        if isinstance(stage, Mapping) and str(stage.get("name")) == name:
            return dict(stage)
    return {}


def base_facts(report) -> dict:
    """The base stage's rates and hardware facts, as numbers a gate can read.

    ``step_ms`` comes from the base stage's ``extra`` block, which row 4 of the
    plan fills from the metrics the driver wrote, so nothing here estimates it.
    ``compute_ms``, ``data_ms``, and ``other_ms`` are the split of that step and
    ``window_steps`` names the steady window it was read over, so a reader of
    the two-leg document sees where the time went instead of one total. A
    report without a base stage answers ``None`` for every number, and a gate
    that reads one fails with a reason instead of comparing a guess.
    """
    extra = dict(stage_facts(report, "base").get("extra") or {})
    return {"step_ms": _number(extra.get("step_ms")),
            "compute_ms": _number(extra.get("compute_ms")),
            "data_ms": _number(extra.get("data_ms")),
            "other_ms": _number(extra.get("other_ms")),
            "window_steps": _number(extra.get("window_steps")),
            "tokens_per_sec": _number(extra.get("tokens_per_sec")),
            "mfu": _number(extra.get("mfu")),
            "hardware": dict(extra.get("hardware") or {})}


def leg_summary(leg: Leg, answer=None, error: str = "") -> dict:
    """The report summary of one leg, for the document's ``legs`` key.

    The summary names the leg and then quotes what the report and the answer
    say: the ``host`` block, the base stage's rates, the RL checkpoint's stage
    and precision, what was delivered, and the leg's own roofline record. A leg
    whose run failed carries ``error`` instead of numbers, and the other leg's
    summary still prints (section 7).
    """
    answer = dict(answer or {})
    report = dict(answer.get("report") or {})
    host = dict(report.get("host") or {})
    rl = stage_facts(report, "rl")
    metadata = dict(rl.get("metadata") or {})
    summary = {
        "leg": leg.name,
        "gpu": leg.gpu_type,
        "arch": leg.arch,
        "precision": leg.precision,
        "run_dir": str(answer.get("run_dir") or ""),
        "source": str(answer.get("source") or ""),
        "host": {"backend": str(host.get("backend") or ""),
                 "arch": str(host.get("arch") or ""),
                 "precision": str(host.get("precision") or ""),
                 "revision": str(host.get("revision") or "")},
        "base": base_facts(report),
        "rl": {"steps": rl.get("steps"),
               "checkpoint": str(rl.get("checkpoint") or ""),
               "sha256": str(rl.get("sha256") or ""),
               "stage": str(metadata.get("stage") or ""),
               "precision": str(metadata.get("precision") or "")},
        "total_seconds": _number(report.get("total_seconds")),
        "delivered": str(report.get("delivered") or ""),
        "report_path": str(report.get("report_path") or ""),
        "publish": dict(answer.get("publish") or {}),
        "roofline": dict(answer.get("roofline") or {}),
    }
    if error:
        summary["error"] = str(error)
    return summary


#: The claims of the two gates, word for word from section 8.
G1_CLAIM = "bf16 ran on the H100"
G3_CLAIM = "the run matches the model"


def _gate(name: str, claim: str, ok: bool, read: Mapping, expects: Mapping,
          reason: str = "") -> dict:
    """One gate record: pass or fail, with the numbers it read."""
    return {"gate": name, "claim": claim,
            "status": "pass" if ok else "fail",
            "read": dict(read), "expects": dict(expects),
            "reason": "" if ok else str(reason)}


def gate_bf16_ran(h100_report, leg: Leg = H100) -> dict:
    """G1: the H100 leg ran bf16, in the report and in the checkpoint.

    Three facts, all of them read: ``host.precision`` is ``bf16``,
    ``host.arch`` is ``sm_90``, and the RL checkpoint metadata records
    ``bf16``. The checkpoint is the file the chain delivered, so the third fact
    says the artifact was written by the bf16 build rather than only that a
    bf16 build ran something (section 8).
    """
    host = dict((h100_report or {}).get("host") or {})
    metadata = dict(stage_facts(h100_report, "rl").get("metadata") or {})
    read = {"host_precision": str(host.get("precision") or ""),
            "host_arch": str(host.get("arch") or ""),
            "checkpoint_precision": str(metadata.get("precision") or "")}
    expects = {"host_precision": leg.precision,
               "host_arch": leg.arch,
               "checkpoint_precision": leg.precision}
    wrong = [key for key in expects if read[key] != expects[key]]
    reason = ""
    if wrong:
        reason = "the H100 report does not say " + "; ".join(
            f"{key} is {expects[key]!r}" for key in wrong)
    return _gate("G1", G1_CLAIM, not wrong, read, expects, reason)


def gate_roofline(h100_report, roofline=None,
                  band: Sequence[float] = G3_RATIO_BAND) -> dict:
    """G3: the measured H100 step time is inside the band of the prediction.

    The H100 container ran ``tools/nanochat roofline --device h100 --precision
    bf16 --json`` for the job shape and recorded ``predicted_step_ms`` and the
    binding ``limit``; this gate divides the measured base step time by the
    prediction. The band starts at ``[1, 200]`` and row 9 narrows it to twice
    the ratio the first two-leg run measures (section 8). A record with no
    prediction, or with an error, fails the gate.
    """
    roofline = dict(roofline or {})
    predicted = _number(roofline.get("predicted_step_ms"))
    measured = base_facts(h100_report)["step_ms"]
    read = {"predicted_step_ms": predicted,
            "measured_step_ms": measured,
            "limit": str(roofline.get("limit") or ""),
            "band": [float(band[0]), float(band[1])]}
    expects = {"ratio_at_least": float(band[0]),
               "ratio_at_most": float(band[1])}
    if predicted is None or not predicted > 0.0:
        error = str(roofline.get("error") or "")
        return _gate("G3", G3_CLAIM, False, read, expects,
                     "the container recorded no roofline prediction"
                     + (f": {error}" if error else ""))
    if measured is None:
        return _gate("G3", G3_CLAIM, False, read, expects,
                     "the report carries no base step_ms to compare")
    ratio = measured / predicted
    read["ratio"] = ratio
    ok = float(band[0]) <= ratio <= float(band[1])
    reason = "" if ok else (
        f"the measured step is {ratio:.3f} times the prediction, outside "
        f"{float(band[0]):.0f} to {float(band[1]):.0f}")
    return _gate("G3", G3_CLAIM, ok, read, expects, reason)


def gates_of(h100_report, roofline=None) -> list:
    """The gates of section 8, in order: G1 and G3.

    G2 bounded the base step time of one leg against another. The chain runs one
    leg, so the comparison retired with the second device.
    """
    return [gate_bf16_ran(h100_report), gate_roofline(h100_report, roofline)]


def gate_failures(document: Mapping) -> list:
    """The names of the gates that did not pass in one printed document."""
    return [str(gate.get("gate"))
            for gate in (document or {}).get("gates") or ()
            if str(gate.get("status")) != "pass"]


def pipeline_document(answers: Mapping, legs=LEG_ORDER) -> dict:
    """The one document the entry point prints: the leg, and the gates.

    A leg whose answer carries ``error`` still contributes its summary. The gates
    read the report and the leg's roofline record, and a missing one is a failure
    with a reason rather than a crash, so the document always has its two keys
    (section 7).
    """
    selected = tuple(legs)
    summaries = {}
    for leg in selected:
        answer = dict((answers or {}).get(leg.name) or {})
        summaries[leg.name] = leg_summary(
            leg, answer, error=str(answer.get("error") or ""))
    answer = dict((answers or {}).get(H100.name) or {})
    report = dict(answer.get("report") or {})
    return {"legs": summaries,
            "gates": gates_of(report, answer.get("roofline"))}


def pipeline_function(leg: Leg):
    """The deployed chain function of the leg."""
    return pipeline


def run_leg(leg: Leg, job_json: str, run_id: str) -> dict:
    """Run one leg's chain on Modal and return its parsed answer document."""
    return json.loads(pipeline_function(leg).remote(job_json, str(run_id)))


def run_legs(job_json: str, run_id: str, runner=None, legs=LEG_ORDER) -> dict:
    """Run the selected legs and return one answer per leg name.

    The run id is ``<run_id>-h100``, so the report stays on the
    ``nanochat-runs`` Volume. A leg that raises answers with ``error``, so one
    container's failure is a line in the document and not a lost run.
    """
    runner = run_leg if runner is None else runner
    answers = {}
    for leg in legs:
        try:
            answers[leg.name] = runner(leg, job_json, leg_run_id(run_id, leg))
        except Exception as error:  # noqa: BLE001 - a leg's failure is a report
            print(f"modal: the {leg.name} leg failed: {error}", file=sys.stderr)
            answers[leg.name] = {"leg": leg.name, "error": str(error)}
    return answers


#: The default Modal run prefix of :func:`run_training_pipeline`. The leg
#: suffix makes the Volume directory ``training-pipeline-h100``.
DEFAULT_PIPELINE_RUN_ID = "training-pipeline"

#: The default job run id when a job file omits the field. It matches the
#: default of ``nanochat_cpp.pipeline.Job``.
DEFAULT_JOB_RUN_ID = "default"

#: The message of a local command called without a job file.
JOB_FILE_REQUIRED = ("modal: a job file is required; pass --job <path>, for "
                     "example notebooks/pipeline_job.json")


def _load_job(job_path: str) -> dict:
    """Read the job file of one local command, or stop when it is absent."""
    if not str(job_path or "").strip():
        raise SystemExit(JOB_FILE_REQUIRED)
    payload = json.loads(Path(job_path).read_text(encoding="utf-8"))
    if not payload.get("run_id"):
        payload["run_id"] = DEFAULT_JOB_RUN_ID
    return payload


def _load_corpus(payload: dict, corpus_urls: str) -> dict:
    """Download a URL corpus and rewrite the job to use it, when one is named."""
    urls = [url.strip() for url in str(corpus_urls).split(",") if url.strip()]
    if not urls:
        return payload
    plan = json.loads(corpus.remote(
        json.dumps(payload, sort_keys=True), json.dumps(urls),
        str(payload.get("profile") or "h100")))
    payload["corpus"] = "files"
    payload["corpus_path"] = plan["dir"]
    payload["tokenizer_path"] = plan["tokenizer"]
    print(f"modal: the corpus is {plan['dir']} and the tokenizer is "
          f"{plan['tokenizer']}", file=sys.stderr)
    return payload


def _print_answer(answer_json: str, what: str) -> None:
    """Print one job's answer, and fail the run when its status is not zero."""
    answer = json.loads(answer_json)
    print(json.dumps(answer, indent=1, sort_keys=True))
    if int(answer.get("status", 1)) != 0:
        print(f"modal: {what} reported a failure", file=sys.stderr)
        raise SystemExit(1)


#: One thing the GPU entrypoint can run: the Modal Function, the message a
#: failure prints, and whether the job reports a JSON document of its own
#: arguments.
@dataclass(frozen=True)
class GpuJob:
    job: object
    what: str
    takes_argv: bool = False


def _agreement_on(leg: Leg, report_path: str) -> str:
    """Run the agreement runner on one leg and return its report document."""
    _check_gpus(leg, json.dumps({"mesh": {"count": leg.count}}))
    result = subprocess.run(
        ["tools/nanochat", "run", "t1-gpu", "--", AGREEMENT_BIN,
         "--report", report_path],
        cwd=REPO_ROOT, env=worker_env(package_source()), capture_output=True,
        text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"agreement runner failed on {leg.name}: "
            f"{result.stderr.strip() or result.stdout.strip()}")
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    return json.dumps({"status": 0, "report": report})


@_job(H100, 1800)
def agreement_h100(report_path: str = "/tmp/agreement-h100.json") -> str:
    """Run the device agreement report on the H100 leg."""
    return _agreement_on(H100, report_path)


@_job(H200, 1800)
def agreement_h200(report_path: str = "/tmp/agreement-h200.json") -> str:
    """Run the device agreement report on the H200 leg."""
    return _agreement_on(H200, report_path)


#: The GPU jobs, by the name a command spells. A name is `<family>_<kind>`:
#:   `_check`  a test target that compares against a reference;
#:   `_bench`  a rate report that states a `nanochat.bench.v3` document and
#:             takes `--argv`;
#:   `_probe`  unused at present, kept for a prototype that reports neither.
#: Each one is the gate or the benchmark of one tensor-core family: the tile's
#: own test against its reference, and the rate report whose rows a promotion
#: gate reads. One job carries every row set of its family, which is why
#: `wgmma_bench` takes `--rows`: `--rows all`, its default, is the whole probe.
GPU_JOBS = {
    "attention_check": GpuJob(check_attention_tile_h100,
                               "the attention family's device gate, with "
                               "--tile bf16|hopper", takes_argv=True),
    "attention_bench": GpuJob(bench_attention_h100, "the attention benchmark",
                               takes_argv=True),
    "gemm_check": GpuJob(check_gemm_h100, "the GEMM device gate"),
    "gemm_bench": GpuJob(bench_gemm_h100, "the GEMM benchmark",
                          takes_argv=True),
    "gemm_profile": GpuJob(profile_gemm_h100,
                            "the hand GEMM kernel-time profile",
                            takes_argv=True),
    "muon_bench": GpuJob(bench_h100,
                          "the Muon optimizer stage and dispatch rows",
                          takes_argv=True),
    "muon_check": GpuJob(check_muon_h100,
                          "the Muon family's two device gates"),
    "muon_profile": GpuJob(profile_muon_h100,
                            "the Muon stage's kernel-time profile",
                            takes_argv=True),
    "eval_bench": GpuJob(bench_eval_h100,
                          "the forward-only evaluation path at one batch",
                          takes_argv=True),
    "step_bench": GpuJob(bench_step_h100,
                          "one training step, phase by phase, against the "
                          "roofline", takes_argv=True),
    "base_bench": GpuJob(bench_base_h100,
                          "the base training stage over the real corpus, "
                          "with rates, spread, and hardware facts",
                          takes_argv=True),
    "step_bench_suite": GpuJob(bench_step_suite_h100,
                          "the shape ladder of the step benchmark",
                          takes_argv=True),
    "base_bench_multi": GpuJob(bench_base_multi_h100,
                           "the base training stage on eight H100 GPUs",
                           takes_argv=True),
    "pointwise_bench": GpuJob(bench_pointwise_h100,
                               "the pointwise family's byte rate and class",
                               takes_argv=True),
    "rms_norm_bench": GpuJob(bench_rms_norm_h100,
                              "the row normalisation family", takes_argv=True),
    "grad_norm_bench": GpuJob(bench_grad_norm_h100,
                               "the global gradient-norm clip",
                               takes_argv=True),
    "qk_prep_bench": GpuJob(bench_qk_prep_h100,
                             "the three QkPrep arms", takes_argv=True),
    "step_passes_bench": GpuJob(bench_step_passes_h100,
                              "the pass families at the selected profile", takes_argv=True),
    "fp8_bench": GpuJob(bench_fp8_h100,
                        "the fp8 linear cast, GEMM, and graph benchmark",
                        takes_argv=True),
    "decode_bench": GpuJob(bench_decode_h100,
                            "the two batch-1 decode paths", takes_argv=True),
    "decode_sanitize": GpuJob(sanitize_decode_h100,
                               "the decode prototype under the memory checker",
                               takes_argv=True),
    "agreement_h100": GpuJob(
        agreement_h100, "the side-by-side device agreement report on H100"),
    "agreement_h200": GpuJob(
        agreement_h200, "the side-by-side device agreement report on H200"),
}


@app.local_entrypoint()
def gpu_job(name: str = "", argv: str = "[]") -> None:
    """Run one GPU job on its leg and print its answer.

        modal run tools/modal/app.py::gpu_job
        modal run tools/modal/app.py::gpu_job --name gemm_check
        modal run tools/modal/app.py::gpu_job --name gemm_bench \\
            --argv '["--rows","production","--json"]'

    One entrypoint serves the gates and benchmarks, because the wrapper is the
    whole point and it is the same for all of them: print the answer and turn a
    non-zero status into a failed run. A ``modal run`` of a Function target does
    neither. ``argv`` is a JSON list of the job's own arguments, for the jobs
    that report a document, and a name the table does not hold is refused with
    the list. Every job runs the bf16 image of the H100 leg.
    """
    if not name:
        print("GPU jobs: " + ", ".join(GPU_JOBS))
        return
    entry = GPU_JOBS.get(name)
    if entry is None:
        print(f"modal: unknown GPU job {name!r}; the jobs are "
              + ", ".join(GPU_JOBS), file=sys.stderr)
        raise SystemExit(2)
    if entry.takes_argv:
        _print_answer(entry.job.remote(argv), entry.what)
        return
    if argv != "[]":
        print(f"modal: {name} takes no --argv", file=sys.stderr)
        raise SystemExit(2)
    _print_answer(entry.job.remote(), entry.what)


@app.local_entrypoint()
def agreement_demo(device: str = "h100", sim_report: str = "",
                   run_id: str = "agreement") -> None:
    """Run the CPU emulator and Modal GPU agreement reports and compare them.

    The local leg is built with the emulated backend at bf16. The Modal leg runs
    the same runner on the requested H100 or H200 function. The comparator reads
    both reports and prints one verdict table.
    """
    python_path = str(REPO / "python")
    if python_path not in sys.path:
        sys.path.insert(0, python_path)
    from nanochat_cpp import agreement  # noqa: PLC0415 - local host path

    if device not in ("h100", "h200"):
        raise SystemExit(f"unknown agreement device {device!r}; use h100 or h200")
    if not sim_report:
        entry = str(REPO / "tools" / "nanochat")
        local_bin = str(REPO / "bazel-bin" / "tests" / "device_agreement")
        build = subprocess.run(
            [entry, "build", "--backend=cudasim", "--config=bf16",
             "--config=sim", AGREEMENT_TARGET],
            cwd=REPO, capture_output=True, text=True, check=False)
        if build.returncode != 0:
            raise SystemExit("local agreement build failed:\n" + build.stderr)
        local_path = f"/tmp/agreement-sim-{device}.json"
        run = subprocess.run(
            [entry, "run", "t0-cpu", "--", "env",
             f"NANOCHAT_PROFILE={device}", local_bin, "--report", local_path],
            cwd=REPO, capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise SystemExit("local agreement run failed:\n" + run.stderr)
        sim = json.loads(Path(local_path).read_text(encoding="utf-8"))
    else:
        sim = json.loads(Path(sim_report).read_text(encoding="utf-8"))

    function = {"h100": agreement_h100, "h200": agreement_h200}[device]
    answer = json.loads(function.remote(f"/tmp/agreement-gpu-{device}.json"))
    gpu = answer.get("report") or {}
    verdict = agreement.compare_reports(sim, gpu)
    document = {"run_id": run_id, "device": device, "verdict": verdict}
    print(json.dumps(document, indent=1, sort_keys=True))
    print(agreement.format_table(verdict))
    if not verdict.get("ok"):
        raise SystemExit(1)


@app.local_entrypoint()
def warm_cache(legs: str = "both") -> None:
    """Build each leg once, so the first real run is not the cold one.

        modal run tools/modal/app.py::warm_cache
        modal run tools/modal/app.py::warm_cache --legs h100

    A container compiles its leg against the cache Volume, and a cold cache
    compiles every target of that leg. The first run of a leg therefore pays
    minutes, and every later run pays seconds. This entry point pays that cost
    once, in a function with an hour to spend, so a GPU job is never the first
    thing to meet a cold cache. A GPU is not needed: ``nvcc`` crosses the
    architecture on any host.
    """
    for leg in selected_legs(legs):
        function = WARM_FUNCTIONS.get(leg.name)
        if function is None:
            raise SystemExit(f"no warm function for the leg {leg.name!r}")
        print(f"{leg.name}: {function.remote()}")


@app.local_entrypoint()
def trace_stage(stage: str = "base", device: str = "h100",
                run_id: str = "", job: str = "", steps: int = 50,
                seconds: int = 180, domains: str = NSYS_TRACE_DOMAINS,
                sample: str = NSYS_SAMPLE, corpus_urls: str = "") -> None:
    """Trace one stage of one job file on one device and print the answer.

        modal run tools/modal/app.py::trace_stage --stage base \\
            --device h100 --job job.json --steps 50 --seconds 180

    One Nsight Systems container writes the report, its SQLite copy, the sum
    CSVs, and the two timeline CSVs to ``/runs/<run_id>/profile``. Copy them
    with ``modal volume get nanochat-runs <run_id>/profile ./trace``, or let
    ``python -m nanochat_cpp.pgo trace`` do it. A named ``corpus_urls`` calls
    :func:`corpus` first and rewrites the job to that corpus.
    """
    payload = _load_corpus(_load_job(job), corpus_urls)
    tag = str(run_id or f"pgo-{stage}-{device}")
    function = {"h100": trace_stage_h100}
    if device not in function:
        raise SystemExit(f"unknown device {device!r}; use h100")
    answer = json.loads(function[device].remote(
        str(stage), json.dumps(payload, sort_keys=True), tag, int(steps),
        int(seconds), str(domains), str(sample)))
    print(json.dumps(answer, indent=1, sort_keys=True))
    if any(code != 0 for code in (answer.get("status") or {}).values()):
        print("modal: one profile step did not finish", file=sys.stderr)
        raise SystemExit(1)


@app.local_entrypoint()
def measure_stage(stage: str = "base", device: str = "h100",
                  run_id: str = "", job: str = "", steps: int = 50,
                  seconds: int = 180, runs: int = 2) -> None:
    """Measure one stage of one job file untraced and print the answer.

        modal run tools/modal/app.py::measure_stage --stage base \\
            --device h100 --job job.json --runs 2

    The answer holds one entry per run. ``nanochat_cpp.pgo measure`` scores the
    better of them, because interference only ever slows a run.
    """
    payload = _load_job(job)
    tag = str(run_id or f"pgo-{stage}-{device}-measure")
    function = {"h100": measure_stage_h100}
    if device not in function:
        raise SystemExit(f"unknown device {device!r}; use h100")
    answer = json.loads(function[device].remote(
        str(stage), json.dumps(payload, sort_keys=True), tag, int(steps),
        int(seconds), int(runs)))
    print(json.dumps(answer, indent=1, sort_keys=True))


@app.local_entrypoint()
def run_training_pipeline(job: str = "", run_id: str = DEFAULT_PIPELINE_RUN_ID,
                          corpus_urls: str = "", profile: str = "",
                          batch: int = 0, legs: str = "both", split_job: str = "",
                          split_corpus: str = "", split_steps: int = 6,
                          bench: str = "") -> None:
    """Run the selected legs, or one phase split, and print the answer.

        modal run tools/modal/app.py::run_training_pipeline \\
            --job notebooks/pipeline_job.json
        modal run tools/modal/app.py::run_training_pipeline --job my-job.json
        modal run tools/modal/app.py::run_training_pipeline --job my-job.json \\
            --profile anchor_medium --batch 27 --legs h100 \\
            --corpus-urls "https://.../shard_00000.parquet"

    A run on a GPU states a batch that clears the pointwise floor of
    ``include/nanochat/pointwise_class.h``: ``rows * hidden`` of 2.51 million. The
    ``h100`` profile therefore needs batch 20 at its 256-token sequence, and the
    ``anchor_medium`` profile clears it at batch 27.
        modal run tools/modal/app.py::run_training_pipeline --split-job '{"profile":...}' \\
            --split-corpus '{"files":[...],"tokenizer":"..."}'
        modal run tools/modal/app.py::run_training_pipeline --bench '["--profile","anchor_medium"]'

    ``job`` names a required job file on this host. ``profile`` and ``batch``
    override that job's shape and its base batch. ``legs`` names the leg:
    ``h100``, and ``both`` for the same leg.
    ``corpus_urls`` is a comma-separated list of parquet URLs: it calls
    :func:`corpus` first, which downloads and tokenizes on the Volume, and the
    paths it returns become the job's ``corpus_path`` and ``tokenizer_path``.
    A second run with the same URLs reuses the download and the tokenizer, so
    the flag costs nothing after the first call.

    ``bench`` switches to the Muon benchmark and returns it: the argument is a
    JSON list of the benchmark's own flags, such as
    ``["--profile", "anchor_medium", "--muon"]``, and :func:`bench_h100` times it on the
    H100 leg. The rows it prints are the optimizer's own rates, so a step that
    is slow in the optimizer is attributed on the GPU that ran it.

    ``split_job`` switches to the phase split and returns it: the single-device
    trainer runs ``split_steps`` steps of that job on the H100 and the answer
    carries ``fwd_ms``, ``bwd_ms``, ``opt_ms``, and ``sync_ms``. The chain
    reports one number per step, so a step far from its roofline bound is
    attributed this way (section 9).

    The document holds ``legs``, ``comparison``, and ``gates``, and the command
    exits non-zero when any gate fails (section 7 and section 8).
    """
    if bench:
        _print_answer(bench_h100.remote(bench), "the benchmark")
        return
    if split_job:
        _print_answer(step_split.remote(split_job, split_corpus,
                                        int(split_steps)), "the trainer")
        return
    payload = _load_job(job)
    if profile:
        payload["profile"] = str(profile)
    if int(batch) > 0:
        payload["batch"] = int(batch)
    payload = _load_corpus(payload, corpus_urls)
    selected = selected_legs(legs)
    answers = run_legs(json.dumps(payload, sort_keys=True), str(run_id),
                       legs=selected)
    document = pipeline_document(answers, legs=selected)
    print(json.dumps(document, indent=1, sort_keys=True))
    failed = gate_failures(document)
    if failed:
        print(f"modal: the run failed {', '.join(failed)}", file=sys.stderr)
        raise SystemExit(1)
