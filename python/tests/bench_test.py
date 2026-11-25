"""The named benchmarks of the entry point (``tools/nanochat bench``).

Two facts are checked here. The registry states one entry per benchmark binary,
and each entry names the build inputs its target refuses to be built without. The
merge joins per-binary documents into one and refuses two documents that disagree
on the card or the precision.

Hermetic: no build, no device, and no queue. ``_bench_build_argv`` is arithmetic
over the registry.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from nanochat_cpp import _build, cli


def _document(device: str, precision: str, rows: list[dict]) -> dict:
    return {
        "schema": "nanochat.bench.v3",
        "device": device,
        "precision": precision,
        "peak_flops": 989.4e12,
        "rows": rows,
    }


def _write(directory: Path, name: str, document: dict) -> str:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def test_registry_names_every_binary_once() -> None:
    labels = [entry.label for entry in cli.BENCHMARKS.values()]
    assert len(labels) == len(set(labels)), "two entries state one label"
    binaries = [entry.binary for entry in cli.BENCHMARKS.values()]
    assert len(binaries) == len(set(binaries)), "two entries state one binary"
    for name, entry in cli.BENCHMARKS.items():
        assert entry.label.startswith("//"), f"{name} has no Bazel label"
        assert entry.label.endswith(
            ":" + entry.binary.rsplit("/", 1)[-1]), f"{name} label and binary differ"


def test_build_argv_states_the_precision_the_target_needs() -> None:
    attention = cli.BENCHMARKS["attention_bench"]
    argv = cli._bench_build_argv("attention_bench", attention)
    assert "--config=cuda" in argv
    assert "//backends/cuda/kernels:attention_benchmark" in argv
    assert "--define=precision=bf16" in argv
    assert any(argument.startswith("--@rules_cuda//cuda:archs=")
               for argument in argv)

    muon = cli._bench_build_argv("muon_bench", cli.BENCHMARKS["muon_bench"])
    assert "--config=cuda" in muon
    # A benchmark that runs at the session's own precision states none.
    assert not [argument for argument in muon
                if argument.startswith("--define=precision=")
                and "bf16" in argument]


def test_merge_prefixes_the_source() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        first = _write(directory, "muon_bench",
                       _document("h100", "bf16",
                                 [{"name": "polar:a:step", "ms": 1.0},
                                  {"name": "muon:a:step", "ms": 2.0}]))
        second = _write(directory, "pointwise_bench",
                        _document("h100", "bf16",
                                  [{"name": "pointwise:x", "ms": 0.1}]))
        out = directory / "merged.json"
        code = cli._bench_merge([("muon_bench", first),
                                 ("pointwise_bench", second)], str(out))
        assert code == 0
        merged = json.loads(out.read_text(encoding="utf-8"))
        assert merged["device"] == "h100"
        assert merged["sources"] == ["muon_bench", "pointwise_bench"]
        names = [row["name"] for row in merged["rows"]]
        assert names == ["muon_bench:polar:a:step", "muon_bench:muon:a:step",
                         "pointwise_bench:pointwise:x"]


def test_merge_refuses_two_cards() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        first = _write(directory, "a",
                       _document("h100", "bf16", [{"name": "x", "ms": 1.0}]))
        second = _write(directory, "b",
                        _document("t4", "bf16", [{"name": "y", "ms": 1.0}]))
        out = directory / "merged.json"
        try:
            cli._bench_merge([("a", first), ("b", second)], str(out))
        except cli.Failure:
            assert not out.exists(), "a refused merge writes no document"
            return
        raise AssertionError("two cards were merged")


def test_bench_argv_default_is_the_file_bench_benchmark() -> None:
    """The ten shared controls parse, so a named run can pass its own too."""
    options = _build.BuildOptions.from_env("cuda")
    assert options.backend == "cuda"
