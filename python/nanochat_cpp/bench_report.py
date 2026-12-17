"""The base-training benchmark record: hardware facts, run spread, and gates.

The C++ benchmarks write a ``nanochat.bench.v3`` document. A base-training
measurement needs three facts beside that document:

* the hardware and software that ran it, so two containers are comparable;
* the spread across repeated runs, not one number;
* a comparison against a stored baseline, so a regression fails a gate.

This module owns those three jobs. It is standard library only, so a host and
the Modal container import it without a third-party package. The Modal app
calls it inside the container; a local caller can run it as::

    python -m nanochat_cpp.bench_report --bench report.json
    python -m nanochat_cpp.bench_report --bench report.json --baseline \\
        docs/baselines.json --name step_bench_reference_anchor
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

BENCH_SCHEMA = "nanochat.bench.v3"

#: The ``nvidia-smi`` fields a measurement records. The names are the query
#: names, so one list serves the query and the report keys.
GPU_FIELDS = (
    "index", "name", "pci.bus_id", "driver_version", "compute_cap",
    "memory.total", "memory.used", "memory.free",
    "clocks.current.sm", "clocks.max.sm",
    "clocks.current.memory", "clocks.max.memory",
    "power.limit", "power.draw", "temperature.gpu", "utilization.gpu",
)

#: The command that prints the software facts. ``nvcc`` is absent in a runtime
#: image, and a missing tool records an empty string and no error.
VERSION_COMMANDS = (
    ("nvcc", ["nvcc", "--version"]),
    ("cuda_runtime", ["nvidia-smi", "--query-gpu=driver_version",
                      "--format=csv,noheader"]),
)


def _number(text: object):
    """A numeric field, or ``None`` for a placeholder such as ``[N/A]``."""
    value = str(text or "").strip()
    if not value or value.lower() in ("n/a", "[n/a]", "[not supported]"):
        return None
    try:
        return float(value)
    except ValueError:
        return value


def parse_gpu_query(text: str) -> list[dict]:
    """Parse one ``nvidia-smi --format=csv,noheader,nounits`` answer."""
    gpus = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        record = {}
        for index, field in enumerate(GPU_FIELDS):
            if index >= len(parts):
                break
            record[field] = _number(parts[index])
        if record:
            gpus.append(record)
    return gpus


def hardware_snapshot(run=None) -> dict:
    """The hardware and software facts of this host, or an error record.

    ``run`` is the subprocess runner, so a test supplies a fake one. A host
    with no ``nvidia-smi`` records an empty device list and the error text
    instead of failing the benchmark.
    """
    runner = subprocess.run if run is None else run
    record = {"captured_at": datetime.now(timezone.utc).isoformat(),
              "gpus": [], "software": {}, "errors": []}
    if shutil.which("nvidia-smi") is None and run is None:
        record["errors"].append("nvidia-smi is not on PATH")
        return record
    query = "nvidia-smi --query-gpu=" + ",".join(GPU_FIELDS) + \
            " --format=csv,noheader,nounits"
    try:
        result = runner(query.split(), capture_output=True, text=True,
                        check=False)
        if int(getattr(result, "returncode", 1)) == 0:
            record["gpus"] = parse_gpu_query(str(getattr(result, "stdout", "")))
        else:
            record["errors"].append(
                "nvidia-smi exited "
                f"{getattr(result, 'returncode', 'unknown')}: "
                f"{str(getattr(result, 'stderr', '')).strip()[:200]}")
    except OSError as error:
        record["errors"].append(f"nvidia-smi did not start: {error}")
    for name, command in VERSION_COMMANDS:
        executable = command[0]
        if run is None and shutil.which(executable) is None:
            record["software"][name] = ""
            continue
        try:
            result = runner(command, capture_output=True, text=True,
                            check=False)
            text = str(getattr(result, "stdout", "") or "").strip()
            record["software"][name] = text.splitlines()[0] if text else ""
        except OSError:
            record["software"][name] = ""
    for key in ("NANOCHAT_REVISION", "NANOCHAT_PRECISION",
                "NANOCHAT_BACKEND"):
        if os.environ.get(key):
            record.setdefault("env", {})[key] = os.environ[key]
    return record


def median(values: Sequence[float]) -> float:
    """The middle of a non-empty sample list, or zero."""
    sample = sorted(float(value) for value in values if value is not None)
    if not sample:
        return 0.0
    middle = len(sample) // 2
    if len(sample) % 2:
        return sample[middle]
    return 0.5 * (sample[middle - 1] + sample[middle])


def spread(values: Sequence[float]) -> dict:
    """The count, range, median, mean, and a simple relative spread."""
    sample = sorted(float(value) for value in values if value is not None)
    if not sample:
        return {"repeats": 0}
    mean = sum(sample) / len(sample)
    result = {
        "min": sample[0],
        "median": median(sample),
        "max": sample[-1],
        "mean": mean,
        "repeats": len(sample),
    }
    if mean > 0.0:
        result["relative_spread"] = (sample[-1] - sample[0]) / mean
    return result


def _row_key(row: Mapping) -> tuple:
    return (str(row.get("name") or ""), str(row.get("shape") or ""),
            str(row.get("family") or ""), str(row.get("phase") or ""),
            str(row.get("precision") or ""))


def merge_reports(documents: Sequence[Mapping]) -> dict:
    """Merge repeated ``nanochat.bench.v3`` documents into one report.

    A row that appears in several runs states the median across runs and its
    range. A scalar extra field aggregates the same way into ``run_spread``,
    and the first run supplies the non-numeric extras and the identity of the
    document. A caller can therefore run one benchmark three times and read
    one document.
    """
    if not documents:
        raise ValueError("no benchmark documents to merge")
    first = dict(documents[0])
    schema = str(first.get("schema", ""))
    if schema != BENCH_SCHEMA:
        raise ValueError(
            f"document states schema {schema!r}, expected {BENCH_SCHEMA!r}")
    device = first.get("device", "")
    precision = first.get("precision", "")
    for document in documents[1:]:
        if str(document.get("schema", "")) != BENCH_SCHEMA:
            raise ValueError("a merged document has a different schema")
        if str(document.get("device", "")) != str(device) or \
                str(document.get("precision", "")) != str(precision):
            raise ValueError(
                "refusing to merge reports from different devices or "
                "precisions")

    grouped: dict[tuple, list[Mapping]] = {}
    order: list[tuple] = []
    for document in documents:
        for row in document.get("rows") or ():
            if not isinstance(row, Mapping):
                continue
            key = _row_key(row)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(row)

    rows = []
    for key in order:
        members = grouped[key]
        base = dict(members[0])
        times = spread([float(row.get("ms", 0.0)) for row in members])
        rates = spread([float(row.get("gflops", 0.0)) for row in members])
        base["ms"] = times.get("median", 0.0)
        base["gflops"] = rates.get("median", 0.0)
        base["ms_min"] = times.get("min", 0.0)
        base["ms_median"] = times.get("median", 0.0)
        base["ms_max"] = times.get("max", 0.0)
        base["ms_mean"] = times.get("mean", 0.0)
        base["repeats"] = times.get("repeats", 0)
        if "relative_spread" in times:
            base["ms_relative_spread"] = times["relative_spread"]
        rows.append(base)

    numeric_keys = []
    for document in documents:
        for key, value in document.items():
            if key in ("rows", "schema", "device", "precision"):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if key not in numeric_keys:
                    numeric_keys.append(key)
    run_spread = {}
    for key in numeric_keys:
        values = [document.get(key) for document in documents
                  if isinstance(document.get(key), (int, float))
                  and not isinstance(document.get(key), bool)]
        if values:
            run_spread[key] = spread(values)

    merged = {key: value for key, value in first.items()
              if key not in ("rows", "run_spread", "run_count")}
    # A scalar top-level field is the median over runs, the same statistic the
    # rows state. The first run supplies only the non-numeric fields and the
    # document identity.
    for key, values in run_spread.items():
        if "median" in values:
            merged[key] = values["median"]
    merged["rows"] = rows
    merged["run_count"] = len(documents)
    merged["run_spread"] = run_spread
    hardware = [document.get("hardware") for document in documents
                if document.get("hardware")]
    if hardware:
        merged["hardware_runs"] = hardware
        merged["hardware"] = hardware[0]
        for key in ("memory_total_mib", "memory_peak_mib",
                    "memory_headroom_mib", "memory_utilization"):
            if merged["hardware"].get(key) is not None:
                merged.setdefault(key, merged["hardware"][key])
    _phase_shares(merged)
    return merged


def _phase_shares(document: dict) -> None:
    """Derive optimizer and model step shares from the phase rows."""
    rows = {str(row.get("name") or ""): row
            for row in document.get("rows") or ()
            if isinstance(row, Mapping)}
    step = next((row for row in rows.values()
                 if str(row.get("family") or "") == "step_phase"), None)
    if step is None or float(step.get("ms", 0.0)) <= 0.0:
        return
    step_ms = float(step.get("ms", 0.0))
    optimizer = next((row for row in rows.values()
                      if str(row.get("family") or "") == "optimizer_phase"),
                     None)
    if optimizer is not None and float(optimizer.get("ms", 0.0)) >= 0.0:
        document["optimizer_share"] = float(optimizer.get("ms", 0.0)) / step_ms
    forward = next((row for row in rows.values()
                    if str(row.get("family") or "") == "forward_phase"), None)
    backward = next((row for row in rows.values()
                     if str(row.get("family") or "") == "backward_phase"), None)
    if forward is not None and backward is not None:
        document["model_step_share"] = (
            float(forward.get("ms", 0.0)) + float(backward.get("ms", 0.0))
        ) / step_ms
        return
    compute = next((row for row in rows.values()
                    if str(row.get("family") or "") == "compute_phase"), None)
    if compute is not None:
        document["model_step_share"] = float(compute.get("ms", 0.0)) / step_ms


def peak_memory_used(gpus: Sequence[Mapping]) -> float | None:
    """The largest ``memory.used`` value across a snapshot list, or None."""
    values = [float(gpu.get("memory.used")) for gpu in gpus
              if isinstance(gpu, Mapping)
              and isinstance(gpu.get("memory.used"), (int, float))]
    return max(values) if values else None


def compare_to_baseline(document: Mapping, entry: Mapping,
                        tolerance: float = 0.05,
                        floor_ms: float = 0.05,
                        min_memory_utilization: float = 0.85,
                        max_memory_utilization: float = 0.92,
                        min_headroom_mib: float = 3072.0) -> dict:
    """Compare one benchmark document with a stored baseline entry.

    Every row of the baseline entry that also appears in the document is
    compared on ``ms``. A row that grew by more than ``tolerance`` fails. A
    document that misses a baseline row also fails, because a shorter report
    is not a faster one. A row whose baseline and measurement are both below
    ``floor_ms`` passes, because a microsecond-scale row is timer noise and not
    a regression. When the document states its memory use, the memory share
    must sit inside the target band and keep the headroom floor.
    """
    baseline_rows = {}
    for row in entry.get("rows") or ():
        if isinstance(row, Mapping):
            baseline_rows[str(row.get("name") or "")] = row
    measured_rows = {}
    for row in document.get("rows") or ():
        if isinstance(row, Mapping):
            measured_rows[str(row.get("name") or "")] = row
    comparisons = []
    failures = []
    for name, baseline in baseline_rows.items():
        measured = measured_rows.get(name)
        if measured is None:
            failures.append({"name": name, "reason": "missing from report"})
            continue
        old_ms = float(baseline.get("ms", 0.0))
        new_ms = float(measured.get("ms", 0.0))
        if old_ms <= 0.0 or new_ms <= 0.0:
            failures.append({"name": name, "reason": "row states no time"})
            continue
        ratio = new_ms / old_ms
        below_floor = old_ms < float(floor_ms) and new_ms < float(floor_ms)
        passed = below_floor or ratio <= 1.0 + float(tolerance)
        record = {"name": name, "baseline_ms": old_ms, "measured_ms": new_ms,
                  "ratio": ratio, "tolerance": float(tolerance),
                  "floor_ms": float(floor_ms),
                  "status": "pass" if passed else "fail"}
        if below_floor:
            record["note"] = "both times are below the timing floor"
        if "ms_max" in measured and "ms_min" in measured:
            record["measured_spread"] = [
                float(measured.get("ms_min", 0.0)),
                float(measured.get("ms_max", 0.0))]
        comparisons.append(record)
        if not passed:
            failures.append({"name": name, "reason": "slower than baseline",
                             "ratio": ratio})
    memory = None
    if document.get("memory_utilization") is not None:
        utilization = float(document.get("memory_utilization", 0.0))
        headroom = document.get("memory_headroom_mib")
        memory = {
            "memory_peak_mib": document.get("memory_peak_mib"),
            "memory_total_mib": document.get("memory_total_mib"),
            "memory_headroom_mib": headroom,
            "memory_utilization": utilization,
            "min_memory_utilization": float(min_memory_utilization),
            "max_memory_utilization": float(max_memory_utilization),
            "min_headroom_mib": float(min_headroom_mib),
        }
        if utilization < float(min_memory_utilization):
            failures.append({"name": "memory",
                             "reason": "memory use is below the target band",
                             "memory_utilization": utilization})
        if utilization > float(max_memory_utilization):
            failures.append({"name": "memory",
                             "reason": "memory use is above the target band",
                             "memory_utilization": utilization})
        if isinstance(headroom, (int, float)) and \
                float(headroom) < float(min_headroom_mib):
            failures.append({"name": "memory",
                             "reason": "memory headroom is below the floor",
                             "memory_headroom_mib": float(headroom)})
    return {
        "name": str(entry.get("name") or entry.get("subject") or ""),
        "status": "pass" if not failures and comparisons else "fail",
        "comparisons": comparisons,
        "memory": memory,
        "failures": failures,
    }


def baseline_entry(document: Mapping, *, measurement: str, note: str,
                   revision: str = "", date: str = "",
                   validated_on: str = "") -> dict:
    """Build one ``docs/baselines.json`` entry from a merged report."""
    hardware = document.get("hardware") or {}
    gpus = hardware.get("gpus") or []
    device = validated_on or str(document.get("device") or "")
    if not device and gpus:
        device = str(gpus[0].get("name") or "")
    entry = {
        "date": date or datetime.now(timezone.utc).date().isoformat(),
        "nanochat_cpp_revision": revision or "working-tree",
        "measurement": measurement,
        "device": device,
        "validated_on": device,
        "precision": str(document.get("precision") or ""),
        "protocol": ("median of repeated runs; each row states its range, "
                     "and the document states run_count and run_spread"),
        "runs": int(document.get("run_count") or 1),
        "hardware": hardware,
        "note": note,
        "rows": list(document.get("rows") or ()),
    }
    for key in ("tokens_per_step", "tokens_per_second", "mfu", "mfu_raw",
                "model_tflops", "optim_tflops", "step_ms", "parameters",
                "flops_per_token", "peak_flops", "weighted_peak_flops",
                "precision_weighted_mfu", "roofline_step_ms", "attainment",
                "batch", "grad_accum", "optimizer_share",
                "model_step_share", "memory_total_mib", "memory_peak_mib",
                "memory_headroom_mib", "memory_utilization"):
        if key in document:
            entry[key] = document[key]
    for key in ("memory_total_mib", "memory_peak_mib",
                "memory_headroom_mib", "memory_utilization"):
        if key not in entry and hardware.get(key) is not None:
            entry[key] = hardware[key]
    if "run_spread" in document:
        entry["run_spread"] = document["run_spread"]
    return entry


def _lookup_named(entry: Mapping, name: str) -> dict:
    """Read one named entry from a baseline document or an entry itself."""
    if name:
        for key in ("baselines", "entries"):
            table = entry.get(key)
            if isinstance(table, Mapping) and isinstance(table.get(name),
                                                         Mapping):
                return dict(table[name], name=name)
        if isinstance(entry.get(name), Mapping):
            return dict(entry[name], name=name)
        raise ValueError(f"baseline entry {name!r} was not found")
    if "rows" in entry:
        return dict(entry, name=str(entry.get("name") or entry.get("subject")
                                    or ""))
    raise ValueError("the baseline file holds many entries; name one")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench_report")
    parser.add_argument("--bench", required=True,
                        help="a nanochat.bench.v3 document")
    parser.add_argument("--baseline", help="docs/baselines.json or an entry")
    parser.add_argument("--name", default="", help="baseline entry name")
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--min-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-memory-utilization", type=float, default=0.92)
    parser.add_argument("--min-headroom-mib", type=float, default=3072.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    with open(args.bench, encoding="utf-8") as handle:
        document = json.load(handle)
    if not args.baseline:
        print(json.dumps(document, indent=1, sort_keys=True))
        return 0
    with open(args.baseline, encoding="utf-8") as handle:
        entry = _lookup_named(json.load(handle), args.name)
    result = compare_to_baseline(
        document, entry, args.tolerance,
        min_memory_utilization=args.min_memory_utilization,
        max_memory_utilization=args.max_memory_utilization,
        min_headroom_mib=args.min_headroom_mib)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print(f"{result['name']}: {result['status']}")
        for row in result["comparisons"]:
            print(f"  {row['name']}: {row['measured_ms']:.4f} ms "
                  f"against {row['baseline_ms']:.4f} ms "
                  f"(ratio {row['ratio']:.3f}, {row['status']})")
        for failure in result["failures"]:
            print(f"  fail {failure['name']}: {failure['reason']}")
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
