"""T0: the side-by-side agreement comparator, including its rejection cases."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from nanochat_cpp import agreement


def _report(*, backend="cudasim", profile="h100", values=None):
    if values is None:
        values = [1.0, 2.0, 3.0]
    return {
        "suite": agreement.SUITE,
        "manifest_hash": "abc123",
        "leg": {
            "backend": backend,
            "profile": profile,
            "device_name": profile,
            "arch": "sm_90",
            "precision": "bf16",
            "compute_major": 9,
            "compute_minor": 0,
            "is_device": True,
        },
        "cases": [{
            "id": "attention_forward",
            "shape": "test",
            "input_hash": "deadbeef",
            "tolerance": 0.05,
            "max_abs_error": 0.001,
            "max_relative_error": 0.001,
            "pass": True,
            "values": values,
        }],
    }


class AgreementTest(unittest.TestCase):
    def test_matching_reports_pass(self) -> None:
        sim = _report(backend="cudasim", values=[1.0, 2.0, 3.0])
        gpu = _report(backend="cuda", values=[1.01, 1.99, 3.02])
        verdict = agreement.compare_reports(sim, gpu)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(len(verdict["rows"]), 1)
        self.assertTrue(verdict["rows"][0]["pass"])

    def test_missing_case_fails(self) -> None:
        sim = _report()
        gpu = _report()
        gpu["cases"] = []
        verdict = agreement.compare_reports(sim, gpu)
        self.assertFalse(verdict["ok"])
        self.assertTrue(any("misses cases" in e for e in verdict["errors"]))

    def test_identity_mismatch_fails(self) -> None:
        sim = _report(profile="h100")
        gpu = _report(profile="h200")
        verdict = agreement.compare_reports(sim, gpu)
        self.assertFalse(verdict["ok"])
        self.assertTrue(any("identity profile" in e for e in verdict["errors"]))

    def test_changed_input_or_manifest_fails(self) -> None:
        sim = _report()
        gpu = _report()
        gpu["manifest_hash"] = "other"
        gpu["cases"][0]["input_hash"] = "other"
        verdict = agreement.compare_reports(sim, gpu)
        self.assertFalse(verdict["ok"])
        self.assertTrue(any("manifest hash" in e for e in verdict["errors"]))
        self.assertTrue(any("input hash" in e for e in verdict["errors"]))

    def test_out_of_tolerance_value_fails(self) -> None:
        sim = _report(values=[1.0, 2.0, 3.0])
        gpu = _report(values=[1.0, 2.0, 9.0])
        verdict = agreement.compare_reports(sim, gpu)
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["rows"][0]["pass"])

    def test_failed_reference_bound_fails(self) -> None:
        sim = _report()
        gpu = _report()
        gpu["cases"][0]["pass"] = False
        verdict = agreement.compare_reports(sim, gpu)
        self.assertFalse(verdict["ok"])
        self.assertTrue(any("reference bound" in e for e in verdict["errors"]))

    def test_cli_writes_a_table_and_returns_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim_path = Path(tmp) / "sim.json"
            gpu_path = Path(tmp) / "gpu.json"
            sim_path.write_text(json.dumps(_report()), encoding="utf-8")
            bad = _report(values=[9.0, 2.0, 3.0])
            gpu_path.write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(agreement.main([str(sim_path), str(gpu_path)]), 1)


if __name__ == "__main__":
    unittest.main()
