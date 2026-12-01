"""T0: the style gate.

The gate is mostly text checks, so the suite needs no compiler and no real
clang-format. It puts a fake `clang-format` on `PATH` and gives the gate one
file per violation. Hermetic: standard library only.

See docs/testing.md and CONTRIBUTING.md.
"""

from __future__ import annotations

import contextlib
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanochat_cpp import lint

FORMATTER = """#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "clang-format version {version}"
  exit 0
fi
exit {code}
"""


class LintTest(unittest.TestCase):
    """The text checks, the formatter call, and the exit codes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="nanochat_lint_")
        cls.root = Path(cls.tmp.name)
        cls.bin_dir = cls.root / "bin"
        cls.bin_dir.mkdir()
        cls.formatter = cls.bin_dir / "clang-format"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def write_formatter(self, code: int,
                        version: str = lint.REQUIRED_CLANG_FORMAT) -> None:
        self.formatter.write_text(FORMATTER.format(code=code, version=version),
                                  encoding="utf-8")
        self.formatter.chmod(stat.S_IRWXU)

    def write_source(self, name: str, text: str) -> str:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def run_lint(self, *paths: str, code: int = 0, on_path: bool = True,
                 version: str = lint.REQUIRED_CLANG_FORMAT
                 ) -> tuple[int, str, str]:
        self.write_formatter(code, version)
        path = str(self.bin_dir) if on_path else str(self.root / "empty")
        if not on_path:
            (self.root / "empty").mkdir()
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"PATH": path}), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            status = lint.main(list(paths))
        return status, stdout.getvalue(), stderr.getvalue()

    # -- the pass case ----------------------------------------------------

    def test_a_clean_file_passes(self) -> None:
        source = self.write_source("clean.cc", '#include "nanochat/x.h"\n')
        status, out, err = self.run_lint(source)
        self.assertEqual(status, 0, err)
        self.assertEqual(out, "lint: OK (1 files)\n")
        self.assertEqual(err, "")

    def test_a_project_include_is_allowed(self) -> None:
        source = self.write_source(
            "project.cc", '#include "backends/cuda/kernels/x.cuh"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 0, err)

    # -- the four checks --------------------------------------------------

    def test_a_using_directive_fails(self) -> None:
        source = self.write_source("using.cc", "using namespace std;\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("using-directive; Google bans 'using namespace'", err)
        self.assertIn(f"{source}:1:using namespace std;", err)
        self.assertIn("lint: FAILED", err)

    def test_a_bare_project_include_fails(self) -> None:
        source = self.write_source("bare.cc", '#include "tensor.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("bare project include", err)
        self.assertIn('#include "tensor.h"', err)

    def test_a_system_include_is_allowed(self) -> None:
        source = self.write_source("system.cc", "#include <vector>\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 0, err)

    def test_a_c_style_cast_fails(self) -> None:
        source = self.write_source("cast.cc", "int n = (int)value;\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("C-style cast", err)

    def test_a_non_ascii_character_fails(self) -> None:
        source = self.write_source("ascii.cc", "// caf\u00e9\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("non-ASCII character", err)

    def test_a_precision_guard_fails(self) -> None:
        source = self.write_source(
            "guard.cc",
            "#if defined(NANOCHAT_PRECISION) && (NANOCHAT_PRECISION != 0)\n"
            "#endif\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("precision preprocessor guard", err)
        self.assertIn("if constexpr (kComputeIsBf16)", err)
        self.assertIn(f"{source}:1:#if defined(NANOCHAT_PRECISION)", err)

    def test_the_precision_owner_may_test_the_macro(self) -> None:
        source = self.write_source(
            "include/nanochat/tensor.h",
            "#if !defined(NANOCHAT_PRECISION)\n"
            "#error \"no precision\"\n"
            "#endif\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 0, err)

    def test_a_comment_naming_the_macro_passes(self) -> None:
        source = self.write_source(
            "comment.cc",
            "// `NANOCHAT_PRECISION` is selected by the build, not by this file.\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 0, err)

    def test_every_check_reports_in_one_run(self) -> None:
        source = self.write_source(
            "src/spec/json.h",
            'using namespace std;\n#include "tensor.h"\nint n = (int)v;\n'
            "// caf\u00e9\n"
            "#if NANOCHAT_PRECISION != 0\n"
            "#endif\n"
            "bool Parse(const char* text, std::string* error);\n"
            '#include "gloop/base/fprint.h"\n')
        # The Abseil include is legal in `src/`, so the run needs a public header
        # that a device source reaches.
        public_header = self.write_source(
            "include/nanochat/tensor.h", '#include "absl/status/status.h"\n')
        kernel = self.write_source(
            "backends/dev/k.cu", '#include "nanochat/tensor.h"\n')
        status, _, err = self.run_lint(source, public_header, kernel)
        self.assertEqual(status, 1)
        for message, _ in lint.CHECKS:
            self.assertIn(message, err)

    # -- the status vocabulary --------------------------------------------

    def test_a_host_source_may_include_abseil(self) -> None:
        source = self.write_source(
            "src/reader.cc", '#include "absl/status/status.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 0, err)

    def test_a_file_outside_the_host_directories_may_not_include_abseil(
            self) -> None:
        source = self.write_source(
            "bindings/binding.cc", '#include "absl/status/status.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("Abseil include outside the host sources", err)
        self.assertIn(f"{source}:1:", err)

    def test_a_header_no_device_source_reaches_may_include_abseil(self) -> None:
        source = self.write_source(
            "include/nanochat/model_spec.h",
            '#include "absl/status/statusor.h"\n')
        # A host file includes the header, which is not a device pass.
        backend = self.write_source(
            "backends/dev/x.cc", '#include "nanochat/model_spec.h"\n')
        status, _, err = self.run_lint(source, backend)
        self.assertEqual(status, 0, err)

    def test_a_header_a_device_source_reaches_may_not_include_abseil(
            self) -> None:
        source = self.write_source(
            "include/nanochat/tensor.h", '#include "absl/status/status.h"\n')
        kernel = self.write_source(
            "backends/dev/k.cu", '#include "nanochat/tensor.h"\n')
        status, _, err = self.run_lint(source, kernel)
        self.assertEqual(status, 1)
        self.assertIn("Abseil include outside the host sources", err)

    def test_a_transitive_device_include_reaches_a_header(self) -> None:
        source = self.write_source(
            "include/nanochat/config.h", '#include "absl/status/status.h"\n')
        middle = self.write_source(
            "backends/dev/class.h", '#include "nanochat/config.h"\n')
        kernel = self.write_source(
            "backends/dev/k.cu", '#include "backends/dev/class.h"\n')
        status, _, err = self.run_lint(source, middle, kernel)
        self.assertEqual(status, 1)
        self.assertIn("Abseil include outside the host sources", err)

    def test_a_device_source_may_not_include_abseil(self) -> None:
        source = self.write_source(
            "src/kernels/pointwise.cu", '#include "absl/status/status.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("Abseil include outside the host sources", err)

    def test_an_error_parameter_fails_in_a_host_source(self) -> None:
        source = self.write_source(
            "src/spec/json.h", "bool Parse(const char* text, std::string* error);\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("return absl::Status", err)

    def test_an_error_parameter_fails_in_a_public_header(self) -> None:
        source = self.write_source(
            "include/nanochat/model_spec.h",
            "bool Parse(const char* text, std::string* error);\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("return absl::Status", err)

    def test_an_error_parameter_fails_in_a_test(self) -> None:
        source = self.write_source(
            "tests/helper.h",
            "inline bool Load(const char* path, std::string* error);\n")
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("return absl::Status", err)

    def test_a_gloop_include_fails(self) -> None:
        source = self.write_source(
            "src/base.cc", '#include "gloop/enforce_gloop_support.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual(status, 1)
        self.assertIn("gloop include", err)
        self.assertIn(f"{source}:1:", err)

    # -- the formatter ----------------------------------------------------

    def test_a_formatter_failure_fails_the_gate(self) -> None:
        source = self.write_source("formatted.cc", "int a;\n")
        status, _, err = self.run_lint(source, code=1)
        self.assertEqual(status, 1)
        self.assertIn("lint: clang-format reported differences", err)

    def test_a_missing_formatter_fails_the_gate(self) -> None:
        source = self.write_source("nofmt.cc", "int a;\n")
        status, _, err = self.run_lint(source, on_path=False)
        self.assertEqual(status, 1)
        self.assertIn("lint: clang-format is not on PATH", err)

    def test_a_foreign_formatter_version_fails_the_gate(self) -> None:
        source = self.write_source("version.cc", "int a;\n")
        status, _, err = self.run_lint(source, version="23.1.5")
        self.assertEqual(status, 1)
        self.assertIn("lint: clang-format 23.1.5 is not 23.1.2", err)

    def test_the_pinned_formatter_version_passes(self) -> None:
        source = self.write_source("pinned.cc", '#include "nanochat/x.h"\n')
        status, _, err = self.run_lint(source)
        self.assertEqual((status, err), (0, ""))


if __name__ == "__main__":
    unittest.main()
