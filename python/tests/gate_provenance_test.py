"""The fixture provenance gate: every record carries its provenance.

The invariant of ``docs/build.md``, the parity seam: a manifest record names
the environment that produced the bytes
(``producer``) and the module or generator that makes them (``generated_by``).
Without the pair, a parity claim in [parity.md](../docs/parity.md) rests on an
environment the manifest cannot name.

The gate reads every ``tests/data/models/*/manifest.json`` and fails naming the
file and the record when a record has no ``producer`` object or no
``generated_by``. It is standard-library only, and it resolves
``tests/data/models/`` through the runfiles tree under Bazel, so the packaging
node can hand the test ``//tests:model_fixtures`` as data. The fixture bytes
live beside the harness data; the model package keeps the definition and the
tolerance contract.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

#: One manifest, relative to the repo root. Its position finds the fixture
#: root, ``tests/data/models/``.
MANIFEST = "tests/data/models/nanochat-default/manifest.json"

#: Every manifest under the fixture root, relative to it.
PATTERN = "*/manifest.json"


def _runfiles_paths() -> list[Path]:
    """The repository root in the Bazel runfiles tree, if there is one."""
    paths: list[Path] = []
    bases = (os.environ.get("TEST_SRCDIR"), os.environ.get("RUNFILES_DIR"))
    for base in bases:
        if not base:
            continue
        workspace = os.environ.get("TEST_WORKSPACE")
        if workspace:
            paths.append(Path(base) / workspace)
        paths.append(Path(base))
    return paths


def fixtures_root() -> Path:
    """``tests/data/models/``: the runfiles tree under Bazel, else the repo."""
    for root in _runfiles_paths():
        candidate = root / MANIFEST
        if candidate.is_file():
            return candidate.parents[1]
    return Path(__file__).resolve().parents[2] / "tests" / "data" / "models"


def manifests() -> list[Path]:
    """Every model manifest, in name order."""
    return sorted(fixtures_root().glob(PATTERN))


def provenance_violations(path: Path) -> list[str]:
    """The records of ``path`` that carry no provenance, as text."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    reports: list[str] = []
    for record in manifest.get("fixtures") or ():
        name = record.get("file", "<unnamed record>")
        producer = record.get("producer")
        if not isinstance(producer, dict) or not producer:
            reports.append(f"{path}: {name}: no producer object")
        generated_by = record.get("generated_by")
        if not isinstance(generated_by, str) or not generated_by.strip():
            reports.append(f"{path}: {name}: no generated_by")
    return reports


class ProvenanceTest(unittest.TestCase):
    def test_every_record_names_its_producer(self) -> None:
        found = manifests()
        self.assertTrue(
            found,
            f"no manifest under {fixtures_root()}; every model records "
            f"its fixture provenance in tests/data/models/<name>/manifest.json "
            f"(the parity seam)")
        reports: list[str] = []
        for path in found:
            reports.extend(provenance_violations(path))
        self.assertEqual(
            reports, [],
            "a fixture record names no environment; add the producer pair of "
            "the parity seam to each record below:\n" + "\n".join(reports))

    def test_the_scan_notices_a_record_without_a_producer(self) -> None:
        """The gate can fail: a record with neither field is reported twice."""
        manifest = {
            "schema_version": 1,
            "fixtures": [
                {"file": "ok.bin",
                 "producer": {"python": "3.12.4"},
                 "generated_by": "nanochat_cpp_bridge.fixtures.train_parity"},
                {"file": "bare.bin", "sha256": "0" * 64},
            ],
        }
        with tempfile.TemporaryDirectory(prefix="nanochat_g4_") as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            reports = provenance_violations(path)
        self.assertEqual(len(reports), 2, reports)
        self.assertTrue(all("bare.bin" in report
                            for report in reports), reports)
        self.assertTrue(any("producer" in report for report in reports))
        self.assertTrue(any("generated_by" in report for report in reports))


if __name__ == "__main__":
    unittest.main()
