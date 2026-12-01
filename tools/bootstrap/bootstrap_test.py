"""T0: the host bootstrap, its pins, and the document a person reads.

The suite is hermetic. It reads three files as data — the pin file, the entry
point's command table, and ``docs/prerequisites.md`` — and it exercises the two
install paths, one success and one refusal, against a temporary prefix.

Standard library only. See ``docs/prerequisites.md`` and ``CONTRIBUTING.md``.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import bootstrap

#: The files the checks read, from the workspace root.
MANIFEST = "tools/bootstrap/toolchain.toml"
ENTRY = "python/nanochat_cpp/_entry.py"
DOCUMENT = "docs/prerequisites.md"

#: A digest is a sha256, as hexadecimal.
SHA256 = re.compile(r"^[0-9a-f]{64}$")

#: One row of the entry point's command table.
COMMAND = re.compile(r'Command\(\s*"([a-z0-9-]+)"')


def workspace_root() -> Path:
    """The workspace root, in the runfiles tree under Bazel and on disk."""
    for base in (os.environ.get("TEST_SRCDIR"), os.environ.get("RUNFILES_DIR")):
        if not base:
            continue
        workspace = os.environ.get("TEST_WORKSPACE", "")
        candidate = Path(base) / workspace if workspace else Path(base)
        if (candidate / MANIFEST).is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


ROOT = workspace_root()


class ManifestTest(unittest.TestCase):
    """The pin file, and the files that own the pins it must not repeat."""

    def setUp(self) -> None:
        self.entries = bootstrap.load_manifest(ROOT / MANIFEST)

    def test_every_entry_states_the_five_facts(self) -> None:
        for entry in self.entries:
            for key in ("name", "pin", "enforce", "needed_by", "detect"):
                self.assertIn(key, entry, f"{entry} holds no '{key}'")
            self.assertIn(entry["enforce"], ("exact", "minimum"), entry["name"])

    def test_every_download_states_a_digest(self) -> None:
        for entry in self.entries:
            recipe = entry.get("download")
            if not recipe:
                continue
            self.assertIn("url", recipe, entry["name"])
            self.assertRegex(recipe.get("sha256", ""), SHA256, entry["name"])
            self.assertIn("dest", recipe, entry["name"])

    def test_every_entry_says_how_this_host_satisfies_it(self) -> None:
        for entry in self.entries:
            self.assertTrue(entry.get("download") or entry.get("root"),
                            f"{entry['name']} states no way to satisfy it")

    def test_the_bazel_version_belongs_to_dot_bazelversion(self) -> None:
        binaries = [entry["detect"].get("binary") for entry in self.entries]
        self.assertNotIn("bazel", binaries)
        self.assertNotIn("bazelisk-linux-amd64", binaries)
        self.assertTrue((ROOT / ".bazelversion").is_file())

    def test_every_needed_by_names_a_command_of_the_entry_point(self) -> None:
        text = (ROOT / ENTRY).read_text(encoding="utf-8")
        commands = set(COMMAND.findall(text))
        self.assertTrue(commands, "the command table was not parsed")
        for entry in self.entries:
            for gate in entry["needed_by"]:
                self.assertIn(gate, commands, f"{entry['name']} names '{gate}'")


class DocumentTest(unittest.TestCase):
    """The document states every pin, so a reader never needs the pin file."""

    def setUp(self) -> None:
        self.text = (ROOT / DOCUMENT).read_text(encoding="utf-8")

    def test_the_document_names_every_pin(self) -> None:
        lowered = self.text.lower()
        for entry in bootstrap.load_manifest(ROOT / MANIFEST):
            self.assertIn(entry["pin"], self.text, entry["name"])
            self.assertIn(entry["name"].lower(), lowered, entry["name"])

    def test_the_document_names_the_other_owners(self) -> None:
        for owner in (".bazelversion", "MODULE.bazel.lock",
                      "python/pyproject.toml"):
            self.assertIn(owner, self.text)


class CompareTest(unittest.TestCase):
    """The two rules the manifest uses."""

    def test_an_exact_pin_refuses_a_close_version(self) -> None:
        entry = {"pin": "23.1.2", "enforce": "exact"}
        self.assertTrue(bootstrap.compare("23.1.2", entry))
        self.assertFalse(bootstrap.compare("23.1.5", entry))

    def test_a_minimum_pin_accepts_a_later_version(self) -> None:
        entry = {"pin": "12.0", "enforce": "minimum"}
        self.assertTrue(bootstrap.compare("12.0", entry))
        self.assertTrue(bootstrap.compare("12.2", entry))
        self.assertFalse(bootstrap.compare("11.8", entry))

    def test_a_version_is_a_tuple_of_integers(self) -> None:
        self.assertGreater(bootstrap.as_tuple("12.3.0"),
                           bootstrap.as_tuple("12"))

    def test_a_probe_pattern_yields_the_version(self) -> None:
        text = "nvcc: NVIDIA (R) Cuda compiler\n, release 12.0, V12.0.140\n"
        self.assertEqual(bootstrap.version_of(text, "release ([0-9.]+)"),
                         "12.0")
        self.assertEqual(bootstrap.version_of(text, "nothing ([0-9.]+)"), "")


class ProbeTest(unittest.TestCase):
    """What ``check`` says about a host that has nothing installed."""

    def test_a_missing_binary_is_reported_as_missing(self) -> None:
        entry = {"name": "x", "pin": "1", "detect": {"binary": "no-such-tool"}}
        with mock.patch.dict(os.environ, {"PATH": ""}):
            self.assertEqual(bootstrap.probe(entry), ("missing", ""))

    def test_a_present_binary_without_a_pattern_is_enough(self) -> None:
        entry = {"name": "x", "pin": "1", "detect": {"binary": "sh"}}
        self.assertEqual(bootstrap.probe(entry)[0], "ok")


class InstallTest(unittest.TestCase):
    """The two install paths, against a temporary prefix."""

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_boot_")
        self.root = Path(self.scratch.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.offline = self.root / "offline"
        self.offline.mkdir()
        self.environment = mock.patch.dict(
            os.environ, {"HOME": str(self.home), "PATH": ""})

    def tearDown(self) -> None:
        self.environment.stop()
        self.scratch.cleanup()

    def artifact(self) -> tuple[Path, str, dict]:
        """An archive, its digest, and the entry that installs it."""
        archive = self.offline / "tool-1.0.whl"
        with zipfile.ZipFile(archive, "w") as wheel:
            wheel.writestr("tool/data/bin/tool",
                           "#!/bin/sh\necho 'tool version 1.0'\n")
        entry = {
            "name": "tool",
            "pin": "1.0",
            "enforce": "exact",
            "detect": {"binary": "tool", "args": ["version"],
                       "pattern": "version ([0-9.]+)"},
            "download": {
                "url": "https://example.invalid/tool-1.0.whl",
                "sha256": bootstrap.digest_of(archive),
                "unpack": "zip",
                "member": "tool/data/bin/tool",
                "dest": "~/.local/bin/tool",
            },
        }
        return archive, bootstrap.digest_of(archive), entry

    def prefix_environment(self) -> dict:
        """The environment after one install: the prefix is on PATH."""
        return {"HOME": str(self.home),
                "PATH": str(self.home / ".local" / "bin")}

    def test_an_offline_install_writes_an_executable(self) -> None:
        _, _, entry = self.artifact()
        with self.environment:
            self.assertTrue(bootstrap.install_binary(entry, self.offline))
        installed = self.home / ".local" / "bin" / "tool"
        self.assertTrue(installed.is_file())
        self.assertTrue(os.access(installed, os.X_OK))

    def test_a_second_install_changes_nothing(self) -> None:
        _, _, entry = self.artifact()
        with self.environment:
            self.assertTrue(bootstrap.install_binary(entry, self.offline))
        with mock.patch.dict(os.environ, self.prefix_environment()):
            self.assertFalse(bootstrap.install_binary(entry, self.offline))

    def test_a_digest_mismatch_installs_nothing(self) -> None:
        archive, _, entry = self.artifact()
        entry["download"]["sha256"] = "0" * 64
        stderr = io.StringIO()
        with self.environment, contextlib.redirect_stderr(stderr):
            with self.assertRaises(bootstrap.Failure) as caught:
                bootstrap.install_binary(entry, self.offline)
        self.assertIn("nothing was installed", str(caught.exception))
        self.assertFalse((self.home / ".local" / "bin" / "tool").exists())
        self.assertTrue(archive.is_file())

    def test_an_entry_with_no_recipe_is_left_alone(self) -> None:
        entry = {"name": "gcc", "pin": "12", "detect": {"binary": "gcc"},
                 "root": ["apt-get install -y gcc-12"]}
        with self.environment:
            self.assertFalse(bootstrap.install_binary(entry, None))


class RootTest(unittest.TestCase):
    """What needs root is printed, and never run."""

    def test_a_root_recipe_is_printed_when_the_entry_is_missing(self) -> None:
        entry = {"name": "gcc", "pin": "12",
                 "detect": {"binary": "no-such-gcc"},
                 "root": ["apt-get install -y gcc-12"]}
        with mock.patch.dict(os.environ, {"PATH": ""}):
            lines = bootstrap.root_block([entry])
        self.assertIn("  apt-get install -y gcc-12", lines)
        self.assertIn("  # gcc 12", lines)


if __name__ == "__main__":
    unittest.main()
