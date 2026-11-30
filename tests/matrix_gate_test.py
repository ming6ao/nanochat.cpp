"""T0: the conformance matrix and the isolation gate, as checks rather than files.

``docs/model-bringup.md`` makes two artifacts *generated*, and this
suite is the gate that keeps them generated:

* the model/device conformance matrix is not a maintained list. It is the
  generated region of ``docs/model-bringup.md``, derived from
  ``models/<name>/spec.json`` and ``backends/<name>/caps.json`` by
  ``tools/gen_matrix.py``, and a hand-added row fails ``--check`` with the
  offending label named;
* the cross-package isolation gate of ``docs/model-bringup.md`` is not a
  checklist. It is ``tools/isolation_gate.py``: the flagship model's fixtures
  are verified against its manifest, and a mutated fixture fails with the
  offending record named, so a log is enough to diagnose the break.

The fixture payload lives in ``tests/data/models/<name>/`` and the definition
and tolerance contract live in ``models/<name>/``. The check therefore copies
both directories into its scratch tree, so a failure names the real path.

Both scripts run in *check* mode and neither writes into ``models/`` or
``tests/``: the matrix region is rendered into the test's temporary directory,
and the mutated model package is a copy. The suite is hermetic and CPU-only -
the standard library, no torch, no GPU, no network - in the style of the other
Python suites in the tree.

The scripts travel in the runfiles of this target through ``//tools:matrix``,
``//tools:isolation_gate``, and ``//docs:markdown``; the model package, the two
capability declarations, and the document the matrix lives in travel with the
data they read, so the test reads exactly the bytes the generator and the gate
read in a build.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

#: The conformance-matrix generator, relative to the repository root.
GEN_MATRIX = "tools/gen_matrix.py"

#: The document that holds the generated region, relative to the same root.
DOCUMENT = "docs/model-bringup.md"

#: The marker pair that fences that region. One document has the pair once.
BEGIN_MARKER = "<!-- BEGIN: conformance-matrix -->"
END_MARKER = "<!-- END: conformance-matrix -->"

#: The cross-package isolation gate, relative to the same root.
ISOLATION_GATE = "tools/isolation_gate.py"

#: The scripts the isolation gate needs beside it: it dispatches the fixture
#: generator, and the generator's shared helpers import the model package
#: selector. The copy in the mutated-package test carries all four, so the
#: copied tree is a working one.
GATE_SCRIPTS = (
    "isolation_gate.py",
    "dump_fixtures.py",
    "fixture_common.py",
    "fixture_format.py",
)

#: The one model package in this release.
MODEL = "nanochat-default"

#: Where the fixture payload of a model lives, relative to the repository root.
FIXTURES = Path("tests") / "data" / "models"

#: The fixture the mutation case edits, and a record near the end of it: the
#: last record's payload byte is an fp32 exponent byte, so flipping it moves the
#: value far outside every bound the model declares and the gate has to name
#: the record rather than "a file changed".
MUTATED_FIXTURE = "debug_state.bin"

#: A hand-edited matrix: one true row and one row for a model the generator
#: cannot derive. Section 15 makes such a row a failure, and the failure must
#: name the label.
HAND_EDITED_MATRIX = """\
| Model | Tier | Device | Graphs | Status |
|---|---|---|---|---|
| nanochat-default | T0 CPU | cpu | train step, prefill, decode, eval, generate | pass |
| nanochat-second | T0 CPU | cpu | train step, decode | pass |
"""

#: A hand-edited matrix whose only fault is a tier the tier rule does not
#: produce. The generator names the row and the tier.
HAND_WRITTEN_TIER_MATRIX = """\
| Model | Tier | Device | Graphs | Status |
|---|---|---|---|---|
| nanochat-default | T0 CPU | cpu | train step, prefill, decode, eval, generate | pass |
| nanochat-default | T3 nightly | h100 | train step, decode | pending |
"""


def _runfiles_root() -> Path:
    """The repository root as this test sees it: runfiles first, source second.

    The runfiles tree keeps the repository layout, so the same relative position
    gives the root in a Bazel test (where ``RUNFILES_DIR`` is set and the test
    file also sits at ``<root>/tests/``) and in a direct run from the checkout.
    The document is part of the requirement: a root without it would let the
    matrix checks read a fallback instead of the bytes the data label carries.
    """
    candidates: list[Path] = []
    runfiles = os.environ.get("RUNFILES_DIR")
    if runfiles:
        workspace = os.environ.get("TEST_WORKSPACE") or "_main"
        candidates.append(Path(runfiles) / workspace)
        candidates.append(Path(runfiles) / "_main")
    candidates.append(Path(__file__).resolve().parents[1])
    for candidate in candidates:
        if ((candidate / GEN_MATRIX).is_file()
                and (candidate / "models").is_dir()
                and (candidate / DOCUMENT).is_file()):
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise AssertionError(
        f"no runfiles root carries {GEN_MATRIX}, models/ and {DOCUMENT}: "
        f"tried {tried}")


class ScriptTest(unittest.TestCase):
    """Runs a repository script the way ``tools/nanochat`` would: as a process."""

    root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _runfiles_root()

    def run_script(self, script: Path, *argv: str,
                   cwd: Path | None = None) -> subprocess.CompletedProcess:
        command = [sys.executable, str(script), *argv]
        return subprocess.run(
            command,
            cwd=str(cwd if cwd is not None else self.root),
            capture_output=True,
            text=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    def run_gen_matrix(self, *argv: str,
                       cwd: Path | None = None) -> subprocess.CompletedProcess:
        return self.run_script(self.root / GEN_MATRIX, *argv, cwd=cwd)

    def run_isolation_gate(self, script: Path, *argv: str,
                           cwd: Path) -> subprocess.CompletedProcess:
        return self.run_script(script, *argv, cwd=cwd)


class MatrixCheckTest(ScriptTest):
    """The matrix is a check over a derivation, not a maintained file."""

    def document_text(self) -> str:
        """The committed document, with the region the generator owns in it."""
        return (self.root / DOCUMENT).read_text(encoding="utf-8")

    def copy_document(self, target: Path) -> Path:
        """The committed document as a mutable copy in a scratch directory."""
        target.write_text(self.document_text(), encoding="utf-8")
        return target

    def test_the_committed_document_agrees_with_the_derivation(self) -> None:
        # The document is named, so the check reads its bytes. With no document
        # at all the generator validates its own rows, and a hand-edited row of
        # the committed document would be invisible to this gate.
        result = self.run_gen_matrix("--check", "--matrix", DOCUMENT,
                                     "--root", str(self.root))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("agree with the matrix document", result.stderr)

    def test_a_missing_document_fails_the_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            missing = Path(tmp) / "model-bringup.md"
            result = self.run_gen_matrix("--check", "--matrix", str(missing),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "a document that cannot be read is a failure")
            self.assertIn("cannot read matrix", result.stderr)
            self.assertNotIn("validated", result.stderr,
                             "a missing document must not fall back to the "
                             "derivation alone")

    def test_the_default_document_without_its_markers_fails(self) -> None:
        # A copy of the tree whose default document carries no region: the
        # check names the missing pair instead of parsing the prose as a table.
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            shutil.copy2(self.root / GEN_MATRIX, root / GEN_MATRIX)
            (root / "docs").mkdir()
            (root / DOCUMENT).write_text("# No matrix region here\n",
                                         encoding="utf-8")
            result = self.run_script(root / GEN_MATRIX, "--check",
                                     "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(BEGIN_MARKER, result.stderr,
                          "the failure names the marker it wants")
            self.assertIn(END_MARKER, result.stderr)

    def test_a_hand_edited_region_row_fails_with_the_label_named(self) -> None:
        # The case the gate exists for: a row added by hand inside the markers
        # of the committed document. The failure names the row and its label.
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = self.copy_document(Path(tmp) / "model-bringup.md")
            text = document.read_text(encoding="utf-8")
            true_row = ("| nanochat-default | T0 CPU | cpu | train step, "
                        "prefill, decode, eval, generate | pass |\n")
            self.assertIn(true_row, text, "the mutation needs the T0 row")
            beside = ("| nanochat-second | T0 CPU | cpu | train step, decode "
                      "| pass |\n")
            document.write_text(text.replace(true_row, true_row + beside, 1),
                                encoding="utf-8")
            result = self.run_gen_matrix("--check", "--matrix", str(document),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "a hand-edited row must not pass the check")
            self.assertIn("row 2 (nanochat-second / T0 CPU / cpu)",
                          result.stderr,
                          "the failure names the row, the model, and the tier")

    def test_a_generated_document_passes_its_own_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "model-bringup.md"
            render = self.run_gen_matrix("--out", str(document),
                                         "--root", str(self.root))
            self.assertEqual(render.returncode, 0, render.stderr)
            self.assertTrue(document.is_file(), "the generator wrote no matrix")
            check = self.run_gen_matrix("--check", "--matrix", str(document),
                                        "--root", str(self.root))
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("agree with the matrix document", check.stderr)

    def test_a_hand_added_row_fails_with_the_label_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "hand-edited.md"
            document.write_text(HAND_EDITED_MATRIX, encoding="utf-8")
            result = self.run_gen_matrix("--check", "--matrix", str(document),
                                         "--root", str(self.root))
            self.assertNotEqual(
                result.returncode, 0,
                "a row for an undeclared model must not pass the check")
            self.assertIn("nanochat-second", result.stderr,
                          "the failure names the offending label")
            self.assertIn("cannot derive", result.stderr)

    def test_a_hand_written_tier_fails_with_the_row_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "hand-written-tier.md"
            document.write_text(HAND_WRITTEN_TIER_MATRIX, encoding="utf-8")
            result = self.run_gen_matrix("--check", "--matrix", str(document),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "a tier the tier rule does not produce must fail")
            self.assertIn("T3 nightly", result.stderr,
                          "the failure names the offending row's tier")

    def test_a_passing_row_that_skips_decode_fails(self) -> None:
        # The minimum for a passing row is the train step *and* decode
        # (docs/model-bringup.md). A row that drops decode is not a passing row.
        document = (
            "| Model | Tier | Device | Graphs | Status |\n"
            "|---|---|---|---|---|\n"
            f"| {MODEL} | T0 CPU | cpu | train step | pass |\n")
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            path = Path(tmp) / "short-row.md"
            path.write_text(document, encoding="utf-8")
            result = self.run_gen_matrix("--check", "--matrix", str(path),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("decode", result.stderr)

    def test_out_refuses_a_document_without_the_markers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "prose.md"
            original = "# A document with no matrix region\n"
            document.write_text(original, encoding="utf-8")
            result = self.run_gen_matrix("--out", str(document),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "a region needs a fenced document")
            self.assertIn(BEGIN_MARKER, result.stderr)
            self.assertEqual(document.read_text(encoding="utf-8"), original,
                             "a refused write must leave the document alone")

    def test_a_second_out_leaves_the_document_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "model-bringup.md"
            first = self.run_gen_matrix("--out", str(document),
                                        "--root", str(self.root))
            self.assertEqual(first.returncode, 0, first.stderr)
            written = document.read_bytes()
            second = self.run_gen_matrix("--out", str(document),
                                         "--root", str(self.root))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(document.read_bytes(), written,
                             "a write is idempotent, byte for byte")

    def test_a_duplicate_marker_pair_fails(self) -> None:
        # A copy of the table below the region would survive every check and
        # every write, so the pair has to be unique.
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = self.copy_document(Path(tmp) / "model-bringup.md")
            text = document.read_text(encoding="utf-8")
            start = text.index(BEGIN_MARKER)
            end = text.index(END_MARKER) + len(END_MARKER)
            document.write_text(text + "\n" + text[start:end] + "\n",
                                encoding="utf-8")
            before = document.read_bytes()
            check = self.run_gen_matrix("--check", "--matrix", str(document),
                                        "--root", str(self.root))
            self.assertNotEqual(check.returncode, 0,
                                "a second copy of the region must fail")
            self.assertIn(str(document), check.stderr,
                          "the failure names the file")
            self.assertIn(f"2 {BEGIN_MARKER}", check.stderr,
                          "the failure names the count")
            write = self.run_gen_matrix("--out", str(document),
                                        "--root", str(self.root))
            self.assertNotEqual(write.returncode, 0,
                                "a write must refuse the duplicate too")
            self.assertEqual(document.read_bytes(), before,
                             "a refused write must leave the copy alone")

    def test_out_refuses_a_symbolic_link(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            target = Path(tmp) / "model-bringup.md"
            link = Path(tmp) / "link.md"
            link.symlink_to(target)  # dangling: the target does not exist
            result = self.run_gen_matrix("--out", str(link),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "a write through a link must be refused")
            self.assertIn(str(link), result.stderr,
                          "the failure names the path")
            self.assertFalse(target.exists(),
                             "the refused write created the link target")

    def test_json_refuses_the_marked_region(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            document = Path(tmp) / "model-bringup.md"
            render = self.run_gen_matrix("--out", str(document),
                                         "--root", str(self.root))
            self.assertEqual(render.returncode, 0, render.stderr)
            written = document.read_bytes()
            result = self.run_gen_matrix("--json", "--out", str(document),
                                         "--root", str(self.root))
            self.assertNotEqual(result.returncode, 0,
                                "--json must not splice a payload into the "
                                "matrix region")
            self.assertIn("--json", result.stderr)
            self.assertEqual(document.read_bytes(), written,
                             "the refused payload left the region alone")

    def test_json_writes_a_raw_payload_beside_the_document(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-matrix-") as tmp:
            payload = Path(tmp) / "conformance-matrix.json"
            result = self.run_gen_matrix("--json", "--out", str(payload),
                                         "--root", str(self.root))
            self.assertEqual(result.returncode, 0, result.stderr)
            parsed = json.loads(payload.read_text(encoding="utf-8"))
            self.assertEqual(parsed["generated_by"], GEN_MATRIX,
                             "a path with no marker pair keeps the raw payload")


class IsolationCheckTest(ScriptTest):
    """The isolation gate passes on the shipped bytes and names a break."""

    def test_the_flagship_package_passes_its_manifest_check(self) -> None:
        result = self.run_isolation_gate(
            self.root / ISOLATION_GATE, "--model", MODEL, "--manifest-only",
            cwd=self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("isolated", result.stderr)

    def test_a_mutated_fixture_fails_with_the_record_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-isolation-") as tmp:
            root = Path(tmp)
            (root / "tools").mkdir()
            for name in GATE_SCRIPTS:
                shutil.copy2(self.root / "tools" / name,
                             root / "tools" / name)
            package = root / "models" / MODEL
            shutil.copytree(self.root / "models" / MODEL, package)
            fixtures = root / FIXTURES / MODEL
            shutil.copytree(self.root / FIXTURES / MODEL, fixtures)
            # The pristine bytes stand in for a regeneration, which is what the
            # gate diffs in its steps 1 and 2.
            regenerated = root / "regenerated"
            shutil.copytree(fixtures, regenerated)

            script = root / ISOLATION_GATE
            clean = self.run_isolation_gate(
                script, "--model", MODEL, "--generated-dir", str(regenerated),
                cwd=root)
            self.assertEqual(
                clean.returncode, 0,
                "the unmodified copy of the package must pass: " + clean.stderr)

            target = fixtures / MUTATED_FIXTURE
            data = bytearray(target.read_bytes())
            # The last two payload bytes are the exponent byte of the final
            # float record, so this is a value change, not a framing change:
            # the gate has to compare a record rather than report a parse error.
            data[-2] ^= 0xFF
            target.write_bytes(bytes(data))

            broken = self.run_isolation_gate(
                script, "--model", MODEL, "--generated-dir", str(regenerated),
                cwd=root)
            self.assertNotEqual(
                broken.returncode, 0,
                "a mutated fixture must not pass the isolation gate")
            self.assertIn(MUTATED_FIXTURE, broken.stderr,
                          "the failure names the offending fixture")
            self.assertIn("record", broken.stderr,
                          "the failure names the offending record")
            # The last record of the fixture, whose exponent byte the mutation
            # moved: the log is enough to diagnose the break without opening
            # the file.
            self.assertIn("value_embeds.1.weight", broken.stderr,
                          "the failure names the record that moved")
            self.assertIn("FAIL:", broken.stderr)

    def test_the_committed_bytes_are_not_touched_by_the_suite(self) -> None:
        # The gate writes only into a temporary directory. Re-running it on the
        # real package leaves the committed bytes alone: the digests the model
        # package pins still hold afterwards.
        fixture = self.root / FIXTURES / MODEL / MUTATED_FIXTURE
        before = fixture.read_bytes()
        result = self.run_isolation_gate(
            self.root / ISOLATION_GATE, "--model", MODEL, "--manifest-only",
            cwd=self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(before, fixture.read_bytes(),
                         "the gate rewrote a committed fixture byte")


if __name__ == "__main__":
    unittest.main()
