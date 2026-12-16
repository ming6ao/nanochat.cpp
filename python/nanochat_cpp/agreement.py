"""Compare the CPU emulator report with the Modal GPU agreement report.

The runner `//tests:device_agreement` writes one JSON report per leg. The CPU
leg runs the emulated device sources; the Modal leg runs the CUDA backend. The
comparator checks the shared manifest, the device identity, each leg's reference
bound, and the simulator-to-GPU difference per case.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

SUITE = "device-agreement-v1"
IDENTITY_KEYS = ("profile", "arch", "precision", "compute_major",
                 "compute_minor")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def compare_reports(simulator, gpu) -> dict:
    """Compare two parsed reports and return one verdict document."""
    errors: list[str] = []
    rows: list[dict] = []

    if not isinstance(simulator, dict) or not isinstance(gpu, dict):
        return {"ok": False, "rows": [], "errors": ["report is not an object"]}
    for name, report in (("simulator", simulator), ("gpu", gpu)):
        if report.get("suite") != SUITE:
            errors.append(f"{name}: suite is not {SUITE}")
    sim_manifest = simulator.get("manifest_hash")
    gpu_manifest = gpu.get("manifest_hash")
    if not sim_manifest or sim_manifest != gpu_manifest:
        errors.append("manifest hash differs")

    sim_leg = simulator.get("leg") or {}
    gpu_leg = gpu.get("leg") or {}
    for key in IDENTITY_KEYS:
        if sim_leg.get(key) != gpu_leg.get(key):
            errors.append(
                f"identity {key} differs: simulator={sim_leg.get(key)!r} "
                f"gpu={gpu_leg.get(key)!r}")
    if not sim_leg.get("is_device") or not gpu_leg.get("is_device"):
        errors.append("one leg is not a device")

    sim_cases = {case.get("id"): case for case in simulator.get("cases") or []
                 if isinstance(case, dict)}
    gpu_cases = {case.get("id"): case for case in gpu.get("cases") or []
                 if isinstance(case, dict)}
    if set(sim_cases) != set(gpu_cases):
        missing = sorted(set(sim_cases) - set(gpu_cases))
        extra = sorted(set(gpu_cases) - set(sim_cases))
        if missing:
            errors.append("gpu report misses cases: " + ", ".join(missing))
        if extra:
            errors.append("gpu report has extra cases: " + ", ".join(extra))

    for case_id in sorted(set(sim_cases) & set(gpu_cases)):
        sim_case = sim_cases[case_id]
        gpu_case = gpu_cases[case_id]
        row = {
            "case": case_id,
            "simulator_pass": bool(sim_case.get("pass")),
            "gpu_pass": bool(gpu_case.get("pass")),
            "max_abs_diff": 0.0,
            "max_scaled_diff": 0.0,
            "pass": False,
        }
        if sim_case.get("input_hash") != gpu_case.get("input_hash"):
            errors.append(f"{case_id}: input hash differs")
        if sim_case.get("tolerance") != gpu_case.get("tolerance"):
            errors.append(f"{case_id}: tolerance differs")
        if not row["simulator_pass"]:
            errors.append(f"{case_id}: simulator failed its reference bound")
        if not row["gpu_pass"]:
            errors.append(f"{case_id}: gpu failed its reference bound")
        sim_values = sim_case.get("values") or []
        gpu_values = gpu_case.get("values") or []
        if len(sim_values) != len(gpu_values):
            errors.append(f"{case_id}: value count differs")
        tolerance = sim_case.get("tolerance")
        if not _finite(tolerance) or float(tolerance) <= 0.0:
            errors.append(f"{case_id}: tolerance is invalid")
            tolerance = 0.0
        max_abs = 0.0
        max_scaled = 0.0
        for left, right in zip(sim_values, gpu_values):
            if not _finite(left) or not _finite(right):
                errors.append(f"{case_id}: non-finite value")
                break
            diff = abs(float(left) - float(right))
            max_abs = max(max_abs, diff)
            if tolerance > 0.0:
                bound = float(tolerance) * (1.0 + max(abs(float(left)),
                                                       abs(float(right))))
                max_scaled = max(max_scaled, diff / bound)
        row["max_abs_diff"] = max_abs
        row["max_scaled_diff"] = max_scaled
        row["pass"] = (row["simulator_pass"] and row["gpu_pass"]
                       and bool(sim_values)
                       and len(sim_values) == len(gpu_values)
                       and tolerance > 0.0 and max_scaled <= 1.0)
        rows.append(row)

    ok = not errors and all(row["pass"] for row in rows) and bool(rows)
    if not rows:
        errors.append("no cases to compare")
    return {"ok": ok, "rows": rows, "errors": errors}


def format_table(verdict: dict) -> str:
    lines = []
    for row in verdict.get("rows") or []:
        lines.append(
            f"{row['case']:<24} abs={row['max_abs_diff']:.4g} "
            f"scaled={row['max_scaled_diff']:.4g} "
            f"{'pass' if row['pass'] else 'FAIL'}")
    for error in verdict.get("errors") or []:
        lines.append("error: " + error)
    lines.append("agreement: " + ("pass" if verdict.get("ok") else "FAIL"))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    arguments = [arg for arg in argv if not arg.startswith("--")]
    as_json = "--json" in argv
    if len(arguments) != 2:
        print("usage: python -m nanochat_cpp.agreement SIMULATOR GPU [--json]",
              file=sys.stderr)
        return 2
    sim = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    gpu = json.loads(Path(arguments[1]).read_text(encoding="utf-8"))
    verdict = compare_reports(sim, gpu)
    if as_json:
        print(json.dumps(verdict, indent=1, sort_keys=True))
    else:
        print(format_table(verdict))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
