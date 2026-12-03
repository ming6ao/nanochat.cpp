"""T0: the capability vocabulary is generated where it is data, checked where
it is prose.

The capability tables split by content, and
``tools/contract_vocabulary.py`` is the one script that does both halves:
``--write`` rewrites the rows that hold nothing but a name, a bit, and a
position, and ``--check`` compares the rows that also carry hand-written prose.

This suite runs ``--check`` against the committed tree, which must agree with
the bits table of ``docs/contract.md`` and ``include/nanochat/tensor.h``, and
then against mutated copies, which must fail with the file and the row named.
The script travels in the runfiles through ``//tools:contract_vocabulary`` and
the files it reads travel as ``data``, so the test compares exactly the bytes a
build reads. Hermetic and CPU-only: the standard library, no torch, no GPU, no
network.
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

#: The script under test, relative to the repository root.
TOOL = "tools/contract_vocabulary.py"

#: The files ``--check`` reads, relative to the same root. The mutation cases
#: copy exactly these, so a copy is a working tree for the check and a write
#: into it cannot reach the checkout.
CHECKED_FILES = (
    "docs/contract.md",
    "include/nanochat/tensor.h",
    "include/nanochat/kernels.h",
    "src/spec/capability_names.h",
    "src/spec/device_profile.cc",
    "src/spec/model_spec.cc",
    "backends/cpu/caps.json",
    "backends/cuda/caps.json",
    "backends/cuda/fused_overrides.cc",
    "tools/contract_vocabulary.py",
)

GENERATED_STUBS = {
    "backends/cpu/caps_names.h": ["kCapabilityNames"],
    "backends/cuda/caps_names.h": ["kCapabilityNames"],
    "backends/cpu/caps_test.cc": [
        "kVocabulary",
        "kReferenceFeatures",
        "kPointwiseCodes",
        "kReduceOps",
    ],
}

BEGIN = "// BEGIN GENERATED (tools/contract_vocabulary.py --write)"
END = "// END GENERATED (tools/contract_vocabulary.py --write)"


def _runfiles_root() -> Path:
    """The root as this test sees it: runfiles first, the source tree second."""
    candidates: list[Path] = []
    runfiles = os.environ.get("RUNFILES_DIR")
    if runfiles:
        workspace = os.environ.get("TEST_WORKSPACE") or "_main"
        candidates.append(Path(runfiles) / workspace)
        candidates.append(Path(runfiles) / "_main")
    candidates.append(Path(__file__).resolve().parents[1])
    for candidate in candidates:
        if ((candidate / TOOL).is_file()
                and (candidate / "docs/contract.md").is_file()):
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise AssertionError(f"no runfiles root carries {TOOL}: tried {tried}")


class ContractVocabularyTest(unittest.TestCase):
    """Runs the script the way ``tools/nanochat`` would: as a process."""

    root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = _runfiles_root()

    def run_tool(self, root: Path, mode: str = "--check") -> subprocess.CompletedProcess:
        tool = root / TOOL
        if not tool.is_file():
            tool = self.root / TOOL
        command = [sys.executable, str(tool), mode, "--root", str(root)]
        return subprocess.run(command, cwd=str(root), capture_output=True,
                              text=True, timeout=180,
                              stdin=subprocess.DEVNULL, check=False)

    def copy_tree(self, target: Path) -> Path:
        """A writable copy of the files the check reads."""
        for relative in CHECKED_FILES:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / relative, destination)
        for relative, symbols in GENERATED_STUBS.items():
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            regions = []
            for symbol in symbols:
                regions.append(f"{BEGIN}\n// {symbol}\n{END}")
            destination.write_text("\n".join(regions) + "\n",
                                   encoding="utf-8")
        return target

    def test_the_committed_rows_agree_with_the_spec(self) -> None:
        result = self.run_tool(self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("agree with", result.stderr)
        # The count rises with every seam addition, so this asserts that the tool
        # reached its last line and classified the whole seam. Pinning the number
        # here would make a seam bump a test edit, and would say nothing about
        # the rows it did not read.
        self.assertIn("symbols are classified", result.stderr)
        # Every bit has a constant in the frozen header, so no row is recorded
        # as absent. A future deprecation reports itself here.
        self.assertNotIn("has no constant", result.stderr)
        # So is the one accepted spelling with no prose row (F17).
        self.assertIn("accepts `none`", result.stderr)

    def test_a_renamed_row_fails_with_the_file_and_row_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "src/spec/capability_names.h"
            text = path.read_text(encoding="utf-8")
            # `sliding_window` is row 3 of the spec's table. Renaming it moves
            # the name and leaves the bit and the position alone, so the check
            # has to compare names and not just the shape of the row.
            mutated = text.replace('{"sliding_window",',
                                   '{"sliding_windowed",', 1)
            self.assertNotEqual(mutated, text, "the mutation did not apply")
            path.write_text(mutated, encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a renamed row must not pass the check")
            self.assertIn("src/spec/capability_names.h:", result.stderr,
                          "the failure names the file and the line")
            self.assertIn("sliding_windowed", result.stderr,
                          "the failure names the spelling it found")

    def test_a_swapped_bit_fails_with_the_row_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "src/spec/capability_names.h"
            text = path.read_text(encoding="utf-8")
            # The header gives `fp32` bit 5 and `bf16` bit 4. Swapping the two
            # constants keeps every name in place and moves the values, which is
            # the failure mode the naming rule of docs/contract.md calls a
            # silent lie.
            mutated = text.replace('{"fp32", kFeatureFp32, "kFeatureFp32",',
                                   '{"fp32", kFeatureBf16, "kFeatureBf16",', 1)
            self.assertNotEqual(mutated, text, "the mutation did not apply")
            path.write_text(mutated, encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a row on the wrong bit must not pass")
            self.assertIn("src/spec/capability_names.h:", result.stderr)
            self.assertIn("kFeatureBf16", result.stderr)

    def test_a_feature_out_of_order_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            features = declaration["devices"][0]["features"]
            features[0], features[1] = features[1], features[0]
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a features[] array out of the spec's order "
                                "must not pass")
            self.assertIn("backends/cpu/caps.json", result.stderr)
            self.assertIn("order", result.stderr)

    def test_an_unknown_feature_name_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cuda/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["devices"][0]["features"].append("not_a_bit")
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a name outside the vocabulary must not pass")
            self.assertIn("backends/cuda/caps.json", result.stderr)
            self.assertIn("not_a_bit", result.stderr)

    def test_seam_pin_must_match_the_header(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["devices"][0]["seam"] = 3
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a stale seam pin must fail")
            self.assertIn("backends/cpu/caps.json (cpu)", result.stderr)
            self.assertIn("seam pin is 3", result.stderr)
            # The version the message names is the header's own constant, which
            # rises with each addition. The assertion is that the message names
            # it at all, so a bump does not also edit this test.
            self.assertIn("kKernelSeamVersion to", result.stderr)

    def test_declaration_must_use_the_current_vocabulary_version(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["capability_vocabulary"] = 1
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a declaration pinned to an old version must fail")
            self.assertIn("capability_vocabulary is 1", result.stderr)
            self.assertIn("docs/contract.md states 3", result.stderr)

    def test_declaration_has_no_duplicate_precision_or_stateful_fields(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["devices"][0]["supports_bf16"] = True
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a duplicate precision field must fail")
            self.assertIn("supports_bf16", result.stderr)
            self.assertIn("duplicates feature data", result.stderr)

    def test_declarations_cannot_repeat_linker_required_arrays(self) -> None:
        for field in ("utilities", "primitives"):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory(
                        prefix="nanochat-vocabulary-") as tmp:
                    root = self.copy_tree(Path(tmp))
                    path = root / "backends/cpu/caps.json"
                    declaration = json.loads(path.read_text(encoding="utf-8"))
                    declaration["devices"][0][field] = []
                    path.write_text(json.dumps(declaration, indent=2),
                                    encoding="utf-8")
                    result = self.run_tool(root)
                    self.assertNotEqual(result.returncode, 0,
                                        f"a {field} array must not return")
                    self.assertIn(field, result.stderr)
                    self.assertIn("linker-required", result.stderr)

    def test_declaration_cannot_claim_an_unregistered_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["devices"][0]["features"].append("override_rms_norm")
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an unregistered override claim must fail")
            self.assertIn("cpu", result.stderr)
            self.assertIn("override_rms_norm", result.stderr)
            self.assertIn("declaration -> build", result.stderr)

    def test_registered_override_must_be_declared(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cuda/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            features = declaration["devices"][0]["features"]
            features.remove("override_qk_prep")
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an unclaimed registered override must fail")
            self.assertIn("cuda", result.stderr)
            self.assertIn("override_qk_prep", result.stderr)
            self.assertIn("build -> declaration", result.stderr)

    def test_stateful_declaration_cannot_outlive_its_build_offer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            self.mutate(root, "include/nanochat/kernels.h",
                        "void AdamWUpdate(", "void MissingAdamWUpdate(")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a stateful claim without a build offer must fail")
            self.assertIn("stateful_adamw", result.stderr)
            self.assertIn("declaration -> build", result.stderr)

    def test_stateful_build_offer_must_be_declared(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            path = root / "backends/cpu/caps.json"
            declaration = json.loads(path.read_text(encoding="utf-8"))
            declaration["devices"][0]["features"].remove("stateful_adamw")
            path.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an undeclared stateful build offer must fail")
            self.assertIn("stateful_adamw", result.stderr)
            self.assertIn("build -> declaration", result.stderr)

    def test_primitive_declaration_cannot_outlive_its_build_offer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            self.mutate(root, "include/nanochat/kernels.h",
                        "void PointwiseForward(",
                        "void MissingPointwiseForward(")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an incomplete primitive tier must fail")
            self.assertIn("primitive_tier_complete", result.stderr)
            self.assertIn("declaration -> build", result.stderr)

    def test_generated_build_feature_table_must_match_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            self.mutate(root, "src/spec/device_profile.cc",
                        '    "override_qk_prep",', "")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a stale build-feature table must fail")
            self.assertIn("src/spec/device_profile.cc (cuda)", result.stderr)
            self.assertIn("override_qk_prep", result.stderr)

    def test_write_repairs_build_feature_table_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            profile_path = root / "src/spec/device_profile.cc"
            original_profile = profile_path.read_text(encoding="utf-8")
            caps_test_path = root / "backends/cpu/caps_test.cc"
            caps_test_path.write_text(
                caps_test_path.read_text(encoding="utf-8") +
                f"{BEGIN}\n// kUtilities\n{END}\n"
                f"{BEGIN}\n// kCompositionFamilies\n{END}\n",
                encoding="utf-8")
            self.mutate(root, "src/spec/device_profile.cc",
                        '    "override_qk_prep",', "")
            checked = self.run_tool(root)
            self.assertNotEqual(checked.returncode, 0,
                                "check must reject the retired regions before write")
            self.assertIn("generated kUtilities remains", checked.stderr)
            self.assertIn("generated kCompositionFamilies remains",
                          checked.stderr)
            written = self.run_tool(root, "--write")
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(profile_path.read_text(encoding="utf-8"),
                             original_profile)
            caps_test_text = caps_test_path.read_text(encoding="utf-8")
            self.assertNotIn("kUtilities", caps_test_text)
            self.assertNotIn("kCompositionFamilies", caps_test_text)
            outputs = [profile_path, caps_test_path] + [root / relative
                                        for relative in GENERATED_STUBS]
            first_write = {path: path.read_bytes() for path in outputs}
            repeated = self.run_tool(root, "--write")
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertEqual({path: path.read_bytes() for path in outputs},
                             first_write)

    def mutate(self, root: Path, relative: str, old: str, new: str) -> None:
        """Replace `old` with `new` once, and refuse to pass on a no-op."""
        path = root / relative
        text = path.read_text(encoding="utf-8")
        mutated = text.replace(old, new, 1)
        self.assertNotEqual(mutated, text, f"the mutation of {relative} "
                                           f"did not apply")
        path.write_text(mutated, encoding="utf-8")

    def test_a_prose_kind_the_reader_rejects_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            # A kind row with no reader spelling and no alias row: the failure a
            # model package hits when it names a kind the spec promised.
            self.mutate(root, "docs/contract.md",
                        "| `relu2_mlp` (a `spec.json` spells it `relu_square`) |",
                        "| `geglu_mlp` (a `spec.json` spells it `relu_square`) |")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a kind the reader does not accept must not "
                                "pass")
            self.assertIn("geglu_mlp", result.stderr)
            self.assertIn("docs/contract.md", result.stderr)

    def test_a_reader_spelling_with_no_prose_row_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            # The reverse direction of F17: the reader accepts a spelling the
            # contract has no row for.
            self.mutate(root, "src/spec/model_spec.cc",
                        '{"relu_square", MlpKind::kReluSquare},',
                        '{"relu_square", MlpKind::kReluSquare},\n'
                        '    {"geglu", MlpKind::kReluSquare},')
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a spelling with no prose row must not pass")
            self.assertIn("kMlpRows", result.stderr,
                          "the failure names the reader table")
            self.assertIn("`geglu`", result.stderr)
            self.assertIn("src/spec/model_spec.cc", result.stderr)

    def test_linker_required_arrays_cannot_return(self) -> None:
        for field in ("utilities", "primitives"):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory(
                        prefix="nanochat-vocabulary-") as tmp:
                    root = self.copy_tree(Path(tmp))
                    path = root / "backends/cpu/caps.json"
                    declaration = json.loads(path.read_text(encoding="utf-8"))
                    declaration["devices"][0][field] = []
                    path.write_text(json.dumps(declaration, indent=2),
                                    encoding="utf-8")
                    result = self.run_tool(root)
                    self.assertNotEqual(result.returncode, 0,
                                        f"a {field} array must fail")
                    self.assertIn(field, result.stderr)
                    self.assertIn("linker-required", result.stderr)

    def test_a_tier_label_outside_the_closed_set_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            self.mutate(root, TOOL,
                        '    "Gemm": ("primitives",',
                        '    "Gemm": ("bogus",')
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an unrecognized tier label must fail")
            self.assertIn("`Gemm`", result.stderr)
            self.assertIn("`bogus`", result.stderr)
            self.assertIn("invalid label", result.stderr)

    def test_a_tier_row_with_no_seam_symbol_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            self.mutate(
                root, TOOL,
                '    "SumFp32": ("composition",',
                '    "FlashAttention": ("composition",')
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "a tier row without a seam symbol must fail")
            self.assertIn("FlashAttention", result.stderr)
            self.assertIn("tier row is stale", result.stderr)

    def test_a_seam_symbol_with_no_tier_row_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nanochat-vocabulary-") as tmp:
            root = self.copy_tree(Path(tmp))
            # A seam symbol nobody classified: the failure that makes a new
            # entry point ask who supplies it before it lands.
            self.mutate(root, "include/nanochat/kernels.h",
                        "void Synchronize();",
                        "void Synchronize();\nvoid FlashAttentionForward();")
            result = self.run_tool(root)
            self.assertNotEqual(result.returncode, 0,
                                "an unclassified seam symbol must not pass")
            self.assertIn("FlashAttentionForward", result.stderr)
            self.assertIn("add a tier row", result.stderr,
                          "the failure says what a repair has to add")


if __name__ == "__main__":
    unittest.main()
