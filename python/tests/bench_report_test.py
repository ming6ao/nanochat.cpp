"""T0: the base-training benchmark record (nanochat_cpp.bench_report).

The test pins the parts that decide whether two benchmark numbers are
comparable: the hardware query parser, the merge of repeated runs, the
baseline comparison, and the baseline entry it writes. It is hermetic: a fake
subprocess runner answers the hardware query, and the documents are hand
built.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from nanochat_cpp import bench_report  # noqa: E402


def _document(step_ms=10.0, mfu=0.2):
    return {
        "schema": bench_report.BENCH_SCHEMA,
        "device": "NVIDIA H100 80GB HBM3",
        "precision": "bf16",
        "peak_flops": 9.89e14,
        "tokens_per_second": 16384.0 / (step_ms * 1e-3),
        "mfu": mfu,
        "rows": [
            {"name": "step_bench:step", "shape": "B=16", "family":
             "step_phase", "phase": "step", "precision": "bf16",
             "ms": step_ms, "gflops": 200.0, "mfu": mfu},
            {"name": "step_bench:forward", "shape": "B=16", "family":
             "forward_phase", "phase": "forward", "precision": "bf16",
             "ms": step_ms / 3.0, "gflops": 300.0, "mfu": mfu},
        ],
    }


class BenchReportTest(unittest.TestCase):
    def test_parse_gpu_query(self) -> None:
        fields = ",".join(bench_report.GPU_FIELDS)
        line = ",".join([
            "0", "NVIDIA H100 80GB HBM3", "00000000:01:00.0", "550.54.15",
            "9.0", "81559", "1200", "80359", "1980", "1980", "2619", "2619",
            "700.00", "680.00", "48", "95",
        ])
        gpus = bench_report.parse_gpu_query(line)
        self.assertEqual(len(fields.split(",")), len(bench_report.GPU_FIELDS))
        self.assertEqual(gpus[0]["name"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(gpus[0]["clocks.current.sm"], 1980.0)
        self.assertEqual(gpus[0]["power.draw"], 680.0)

    def test_hardware_snapshot_keeps_placeholders_out_of_numbers(self) -> None:
        calls = []

        def fake_run(argv, **_kwargs):
            calls.append(argv)
            if argv[0] == "nvidia-smi" and "query-gpu" in " ".join(argv):
                return subprocess.CompletedProcess(
                    argv, 0, "0, H100, [N/A], 550.54, 9.0, 81559, 100, 81459,"
                             " 1980, 1980, 2619, 2619, 700, 650, 45, 90\n",
                    "")
            return subprocess.CompletedProcess(argv, 0, "release 12.6\n", "")

        record = bench_report.hardware_snapshot(run=fake_run)
        self.assertEqual(record["gpus"][0]["name"], "H100")
        self.assertIsNone(record["gpus"][0]["pci.bus_id"])
        self.assertEqual(record["software"]["nvcc"], "release 12.6")
        self.assertTrue(calls)

    def test_merge_repeated_runs_states_spread(self) -> None:
        merged = bench_report.merge_reports(
            [_document(10.0), _document(12.0), _document(11.0)])
        self.assertEqual(merged["run_count"], 3)
        row = next(row for row in merged["rows"]
                   if row["name"] == "step_bench:step")
        self.assertAlmostEqual(row["ms"], 11.0)
        self.assertAlmostEqual(row["ms_min"], 10.0)
        self.assertAlmostEqual(row["ms_max"], 12.0)
        self.assertEqual(row["repeats"], 3)
        self.assertIn("tokens_per_second", merged["run_spread"])
        self.assertAlmostEqual(merged["tokens_per_second"], 16384.0 / 0.011)

    def test_merge_refuses_two_devices(self) -> None:
        other = _document()
        other["device"] = "another GPU"
        with self.assertRaises(ValueError):
            bench_report.merge_reports([_document(), other])

    def test_compare_to_baseline_passes_and_fails(self) -> None:
        entry = {
            "name": "step_bench_reference_anchor",
            "rows": [{"name": "step_bench:step", "ms": 10.0},
                     {"name": "step_bench:forward", "ms": 3.4}],
        }
        passed = bench_report.compare_to_baseline(_document(10.2), entry, 0.05)
        self.assertEqual(passed["status"], "pass")
        failed = bench_report.compare_to_baseline(_document(12.0), entry, 0.05)
        self.assertEqual(failed["status"], "fail")
        self.assertTrue(failed["failures"])

    def test_merge_derives_memory_and_phase_shares(self) -> None:
        first = _document(10.0)
        first["hardware"] = {
            "memory_total_mib": 81559.0, "memory_peak_mib": 73000.0,
            "memory_headroom_mib": 8559.0, "memory_utilization": 73000 / 81559,
        }
        first["rows"].append({
            "name": "step_bench:optimizer", "shape": "B=16",
            "family": "optimizer_phase", "phase": "optimizer",
            "precision": "bf16", "ms": 2.0, "gflops": 0.0, "mfu": 0.0,
        })
        first["rows"].append({
            "name": "step_bench:backward", "shape": "B=16",
            "family": "backward_phase", "phase": "backward",
            "precision": "bf16", "ms": 3.0, "gflops": 0.0, "mfu": 0.0,
        })
        merged = bench_report.merge_reports([first, first])
        self.assertEqual(merged["memory_total_mib"], 81559.0)
        self.assertEqual(merged["memory_peak_mib"], 73000.0)
        self.assertAlmostEqual(merged["optimizer_share"], 0.2)
        self.assertAlmostEqual(merged["model_step_share"],
                               (10.0 / 3.0 + 3.0) / 10.0)

    def test_memory_band_is_enforced_when_present(self) -> None:
        entry = {"name": "entry",
                 "rows": [{"name": "step_bench:step", "ms": 10.0}]}
        document = _document(10.0)
        document.update({"memory_utilization": 0.90,
                         "memory_total_mib": 81559.0,
                         "memory_peak_mib": 73396.0,
                         "memory_headroom_mib": 8163.0})
        self.assertEqual(
            bench_report.compare_to_baseline(document, entry)["status"],
            "pass")
        document["memory_utilization"] = 0.95
        failed = bench_report.compare_to_baseline(document, entry)
        self.assertEqual(failed["status"], "fail")
        self.assertTrue(any(f["name"] == "memory"
                            for f in failed["failures"]))
        document["memory_utilization"] = 0.90
        document["memory_headroom_mib"] = 1024.0
        failed = bench_report.compare_to_baseline(document, entry)
        self.assertEqual(failed["status"], "fail")

    def test_baseline_entry_copies_memory_from_hardware(self) -> None:
        document = bench_report.merge_reports([_document()])
        document["hardware"] = {
            "gpus": [], "memory_total_mib": 81559.0,
            "memory_peak_mib": 73000.0, "memory_headroom_mib": 8559.0,
            "memory_utilization": 73000 / 81559,
        }
        entry = bench_report.baseline_entry(
            document, measurement="test", note="test")
        self.assertEqual(entry["memory_total_mib"], 81559.0)
        self.assertAlmostEqual(entry["memory_utilization"], 73000 / 81559)

    def test_a_microsecond_row_is_below_the_timing_floor(self) -> None:
        entry = {"name": "entry",
                 "rows": [{"name": "step_bench:data", "ms": 0.0016}]}
        document = _document()
        document["rows"][0]["name"] = "step_bench:data"
        document["rows"][0]["ms"] = 0.0023
        result = bench_report.compare_to_baseline(document, entry)
        self.assertEqual(result["comparisons"][0]["status"], "pass")
        self.assertIn("floor", result["comparisons"][0]["note"])

    def test_missing_row_fails_the_comparison(self) -> None:
        entry = {"name": "entry", "rows": [{"name": "absent", "ms": 1.0}]}
        result = bench_report.compare_to_baseline(_document(), entry)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["failures"][0]["reason"],
                         "missing from report")

    def test_baseline_entry_carries_hardware_and_protocol(self) -> None:
        document = bench_report.merge_reports([_document(10.0), _document(11.0)])
        document["hardware"] = {"gpus": [{"name": "NVIDIA H100 80GB HBM3"}],
                                "software": {"nvcc": "release 12.6"}}
        entry = bench_report.baseline_entry(
            document, measurement="modal run tools/modal/app.py::gpu_job "
                                  "--name step_bench",
            note="a test", revision="abc123", date="2026-12-03")
        self.assertEqual(entry["runs"], 2)
        self.assertEqual(entry["nanochat_cpp_revision"], "abc123")
        self.assertIn("hardware", entry)
        self.assertIn("run_spread", entry)
        self.assertIn("mfu", entry)

    def test_main_compares_a_named_entry(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            bench = Path(folder) / "report.json"
            baseline = Path(folder) / "baselines.json"
            bench.write_text(json.dumps(_document(10.0)), encoding="utf-8")
            baseline.write_text(json.dumps({"baselines": {
                "probe": {"name": "probe",
                          "rows": [{"name": "step_bench:step",
                                    "ms": 10.0}]}}}),
                encoding="utf-8")
            code = bench_report.main(["--bench", str(bench), "--baseline",
                                      str(baseline), "--name", "probe",
                                      "--json"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
