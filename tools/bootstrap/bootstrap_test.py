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


def another_filesystem(root: Path) -> Path | None:
    """A directory on a filesystem other than the one that holds ``root``."""
    device = root.stat().st_dev
    for name in ("/dev/shm", "/run/shm"):
        candidate = Path(name)
        if candidate.is_dir() and candidate.stat().st_dev != device:
            return candidate
    return None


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
            self.assertTrue(entry.get("download") or entry.get("host")
                            or entry.get("packages"),
                            f"{entry['name']} states no way to satisfy it")

    def test_every_package_list_holds_names(self) -> None:
        """A package list holds names, so it cannot carry a command."""
        for entry in self.entries:
            for name in entry.get("packages", []):
                self.assertIsInstance(name, str, entry["name"])
                self.assertNotIn(" ", name, entry["name"])

    def test_the_manifest_names_no_package_manager(self) -> None:
        """A pin file that serves every host names no distribution tool."""
        text = (ROOT / MANIFEST).read_text(encoding="utf-8").lower()
        for manager in ("apt", "apt-get", "dpkg", "dnf", "yum", "pacman",
                        "zypper", "apk", "emerge"):
            self.assertNotRegex(text, rf"\b{manager}\b", manager)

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


class LocalDirectoryTest(unittest.TestCase):
    """The repository-local directory: one name, stated twice on purpose.

    This script is standard-library only, so it cannot import the package that
    states the same pair. A text comparison is what keeps the two equal, and
    the destination check keeps the installer and the entry point in one
    directory.
    """

    PACKAGE = "python/nanochat_cpp/paths.py"

    def test_the_installer_and_the_package_state_one_name(self) -> None:
        text = (ROOT / self.PACKAGE).read_text(encoding="utf-8")
        default = re.search(r'LOCAL_DIR_DEFAULT\s*=\s*"([^"]+)"', text)
        variable = re.search(r'LOCAL_DIR_ENV\s*=\s*"([^"]+)"', text)
        self.assertIsNotNone(default, f"{self.PACKAGE} states no default")
        self.assertIsNotNone(variable, f"{self.PACKAGE} states no variable")
        self.assertEqual(default.group(1), bootstrap.LOCAL_DIR_DEFAULT)
        self.assertEqual(variable.group(1), bootstrap.LOCAL_DIR_ENV)

    def test_a_download_writes_into_the_local_toolchain(self) -> None:
        with mock.patch.dict(os.environ, {bootstrap.LOCAL_DIR_ENV: ""}):
            wanted = bootstrap.local_dir() / "toolchain" / "bin"
            for entry in bootstrap.load_manifest(ROOT / MANIFEST):
                destination = bootstrap.installed(entry)
                if destination is None:
                    continue
                self.assertEqual(destination.parent, wanted, entry["name"])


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
    """The install paths, against a temporary local directory."""

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_boot_")
        self.root = Path(self.scratch.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.offline = self.root / "offline"
        self.offline.mkdir()
        self.local = self.root / "local"
        self.environment = mock.patch.dict(
            os.environ, {"HOME": str(self.home), "PATH": "",
                         bootstrap.LOCAL_DIR_ENV: str(self.local)})

    def tearDown(self) -> None:
        self.environment.stop()
        self.scratch.cleanup()

    def installed(self) -> Path:
        """The binary the fixture installs, where the fixture says it lands."""
        return self.local / "toolchain" / "bin" / "tool"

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
                "dest": "{local}/toolchain/bin/tool",
            },
        }
        return archive, bootstrap.digest_of(archive), entry

    def test_an_offline_install_writes_an_executable(self) -> None:
        _, _, entry = self.artifact()
        with self.environment, contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(bootstrap.install_binary(entry, self.offline))
        self.assertTrue(self.installed().is_file())
        self.assertTrue(os.access(self.installed(), os.X_OK))

    def test_a_fresh_install_reports_ok_with_no_path(self) -> None:
        """The defect this removes: a fresh install read ``missing``."""
        _, _, entry = self.artifact()
        with self.environment, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(bootstrap.install_binary(entry, self.offline))
            # The second pass reads the destination, so no `PATH` is needed.
            self.assertFalse(bootstrap.install_binary(entry, self.offline))
            self.assertEqual(bootstrap.probe(entry)[0], "ok")
            self.assertEqual(bootstrap.report([entry], only_installable=True),
                             0)

    def test_a_digest_mismatch_installs_nothing(self) -> None:
        archive, _, entry = self.artifact()
        entry["download"]["sha256"] = "0" * 64
        stderr = io.StringIO()
        with self.environment, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(bootstrap.Failure) as caught:
                bootstrap.install_binary(entry, self.offline)
        self.assertIn("nothing was installed", str(caught.exception))
        self.assertFalse(self.installed().exists())
        self.assertTrue(archive.is_file())

    def test_an_unwritable_directory_names_the_variable(self) -> None:
        _, _, entry = self.artifact()
        blocker = self.root / "blocker"
        blocker.write_text("", encoding="utf-8")
        with mock.patch.dict(os.environ,
                             {bootstrap.LOCAL_DIR_ENV: str(blocker / "x")}), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(bootstrap.Failure) as caught:
                bootstrap.install_binary(entry, self.offline)
        self.assertIn(bootstrap.LOCAL_DIR_ENV, str(caught.exception))

    def test_an_entry_with_no_recipe_is_left_alone(self) -> None:
        entry = {"name": "gcc", "pin": "12", "detect": {"binary": "gcc"},
                 "host": "Install a C++ compiler with this host's own tools."}
        with self.environment:
            self.assertFalse(bootstrap.install_binary(entry, None))

    def test_a_clean_install_needs_one_filesystem(self) -> None:
        """The first install must not raise errno 18 on a clean host."""
        scratch = another_filesystem(self.root)
        if scratch is None:
            self.skipTest("this host has no second filesystem")
        _, _, entry = self.artifact()
        with self.environment, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(tempfile, "tempdir", str(scratch)):
            self.assertTrue(bootstrap.install_binary(entry, self.offline))
        self.assertTrue(os.access(self.installed(), os.X_OK))


class HostStepTest(unittest.TestCase):
    """What the host supplies itself: the command, or the description."""

    DESCRIPTION = "Install a C++ compiler with this host's own tools."

    def only(self, name: str):
        """The path of one tool: the manager, and nothing else."""
        return "/usr/bin/apt-get" if name == bootstrap.APT else None

    def entry(self, packages=None) -> dict:
        entry = {"name": "gcc", "pin": "12",
                 "detect": {"binary": "no-such-gcc"},
                 "host": self.DESCRIPTION}
        if packages is not None:
            entry["packages"] = packages
        return entry

    def test_the_command_names_the_pin_packages(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}), \
                mock.patch.object(bootstrap.shutil, "which",
                                  side_effect=self.only), \
                mock.patch.object(bootstrap.os, "geteuid", return_value=0):
            lines = bootstrap.host_block([self.entry(["gcc-12", "g++-12"])])
        self.assertIn("  gcc 12", lines)
        self.assertIn("    apt-get install -y gcc-12 g++-12", lines)

    def test_a_host_that_is_not_root_sees_sudo(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}), \
                mock.patch.object(bootstrap.shutil, "which",
                                  side_effect=self.only), \
                mock.patch.object(bootstrap.os, "geteuid", return_value=1000):
            lines = bootstrap.host_block([self.entry(["gcc-12"])])
        self.assertIn("    sudo apt-get install -y gcc-12", lines)

    def test_a_host_without_the_manager_keeps_the_description(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}), \
                mock.patch.object(bootstrap.shutil, "which",
                                  return_value=None):
            lines = bootstrap.host_block([self.entry(["gcc-12"])])
        self.assertIn(f"    {self.DESCRIPTION}", lines)

    def test_an_entry_with_no_packages_keeps_the_description(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}), \
                mock.patch.object(bootstrap.shutil, "which",
                                  side_effect=self.only):
            lines = bootstrap.host_block([self.entry()])
        self.assertIn(f"    {self.DESCRIPTION}", lines)

    def manifest(self, body: str) -> Path:
        """Write a pin file and return its path."""
        path = self.root / "toolchain.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def run_main(self, *arguments: str) -> int:
        """Run one subcommand with its output discarded."""
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return bootstrap.main(list(arguments))

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_root_")
        self.root = Path(self.scratch.name)
        # `install` reads the checkout it runs in, and a leftover at its root
        # fails it, so both the checkout and the local directory are temporary.
        self.environment = mock.patch.dict(
            os.environ, {"HOME": str(self.root), "PATH": "",
                         bootstrap.LOCAL_DIR_ENV: str(self.root / "local")})
        self.workspace = mock.patch.object(bootstrap, "REPO_ROOT", self.root)
        self.environment.start()
        self.workspace.start()

    def tearDown(self) -> None:
        self.workspace.stop()
        self.environment.stop()
        self.scratch.cleanup()

    def test_check_fails_when_an_entry_is_missing(self) -> None:
        path = self.manifest(
            "version = 1\n"
            "[gcc]\nname = 'gcc'\npin = '12'\nenforce = 'exact'\n"
            "needed_by = ['build']\ndetect = { binary = 'no-such-gcc' }\n"
            "host = 'Install a compiler with this host tools.'\n")
        self.assertEqual(self.run_main("check", "--manifest", str(path)), 1)

    def test_install_succeeds_when_only_a_host_entry_is_missing(self) -> None:
        path = self.manifest(
            "version = 1\n"
            "[gcc]\nname = 'gcc'\npin = '12'\nenforce = 'exact'\n"
            "needed_by = ['build']\ndetect = { binary = 'no-such-gcc' }\n"
            "host = 'Install a compiler with this host tools.'\n")
        self.assertEqual(self.run_main("install", "--manifest", str(path)), 0)

    def test_install_fails_when_a_download_entry_stays_missing(self) -> None:
        path = self.manifest(
            "version = 1\n"
            "[tool]\nname = 'tool'\npin = '1.0'\nenforce = 'exact'\n"
            "needed_by = ['lint']\ndetect = { binary = 'no-such-tool' }\n"
            "download = { url = 'https://example.invalid/t', "
            "sha256 = 'E', dest = '{local}/toolchain/bin/t' }\n"
            .replace("E", "0" * 64))
        self.assertEqual(self.run_main("install", "--manifest", str(path)), 1)


class HostFileTest(unittest.TestCase):
    """The compiler pin, written once and never overwritten."""

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_bazelrc_")
        self.root = Path(self.scratch.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.local = self.root / "local"
        self.host_file = self.local / bootstrap.BAZELRC_NAME
        for name, text in (("gcc-12", "12"),
                           ("g++-12", "12"),
                           ("nvcc", "release 12.0, V12.0.140")):
            tool = self.bin_dir / name
            tool.write_text(f"#!/bin/sh\necho '{text}'\n", encoding="utf-8")
            tool.chmod(0o755)
        self.entries = [
            {"name": "gcc-12", "pin": "12", "enforce": "exact",
             "detect": {"binary": "gcc-12", "args": ["-dumpversion"],
                        "pattern": "([0-9]+)"}},
            {"name": "CUDA toolkit", "pin": "12.0", "enforce": "minimum",
             "detect": {"binary": "nvcc", "args": ["--version"],
                        "pattern": "release ([0-9.]+)"}},
        ]
        self.environment = mock.patch.dict(
            os.environ, {"PATH": str(self.bin_dir),
                         bootstrap.LOCAL_DIR_ENV: str(self.local)})

    def tearDown(self) -> None:
        self.environment.stop()
        self.scratch.cleanup()

    def test_the_pin_is_written_when_the_toolkit_is_present(self) -> None:
        with self.environment:
            self.assertTrue(bootstrap.write_bazelrc(self.entries))
        body = self.host_file.read_text(encoding="utf-8")
        self.assertIn("build --repo_env=CC=", body)
        self.assertIn("g++-12", body)

    def test_an_existing_host_file_is_left_alone(self) -> None:
        self.local.mkdir()
        self.host_file.write_text("build --jobs=2\n", encoding="utf-8")
        with self.environment:
            self.assertFalse(bootstrap.write_bazelrc(self.entries))
        self.assertEqual(self.host_file.read_text(encoding="utf-8"),
                         "build --jobs=2\n")

    def test_the_pin_is_written_without_the_toolkit(self) -> None:
        """An Ubuntu `gcc-12` pair leaves no `gcc`, and Bazel needs one."""
        with self.environment:
            (self.bin_dir / "nvcc").unlink()
            self.assertTrue(bootstrap.write_bazelrc(self.entries))
            body = self.host_file.read_text(encoding="utf-8")
        self.assertIn("build --repo_env=CC=", body)
        self.assertIn("gcc-12", body)
        self.assertIn("g++-12", body)

    def test_no_pin_is_written_when_a_plain_gcc_answers(self) -> None:
        """A host whose `gcc` answers builds unchanged, so it writes nothing."""
        plain = self.bin_dir / "gcc"
        plain.write_text("#!/bin/sh\necho '13'\n", encoding="utf-8")
        plain.chmod(0o755)
        with self.environment:
            (self.bin_dir / "nvcc").unlink()
            self.assertFalse(bootstrap.write_bazelrc(self.entries))
        self.assertFalse(self.host_file.exists())

    def test_no_pin_is_written_without_a_compiler(self) -> None:
        """Nothing detects, so the file states nothing."""
        with self.environment:
            for name in ("nvcc", "gcc-12", "g++-12"):
                (self.bin_dir / name).unlink()
            self.assertFalse(bootstrap.write_bazelrc(self.entries))
        self.assertFalse(self.host_file.exists())


class LegacyTest(unittest.TestCase):
    """A file a host wrote at the checkout root: reported, never moved."""

    MANIFEST = (
        "version = 1\n"
        "[sh]\nname = 'sh'\npin = '1'\nenforce = 'minimum'\n"
        "needed_by = ['build']\n"
        "detect = { binary = 'sh', args = ['-c', 'echo 1'], "
        "pattern = '([0-9]+)' }\n")

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_legacy_")
        self.root = Path(self.scratch.name)
        self.local = self.root / "local"
        self.manifest = self.root / "toolchain.toml"
        self.manifest.write_text(self.MANIFEST, encoding="utf-8")
        self.environment = mock.patch.dict(
            os.environ, {"HOME": str(self.root), "PATH": "/bin",
                         bootstrap.LOCAL_DIR_ENV: str(self.local)})
        self.workspace = mock.patch.object(bootstrap, "REPO_ROOT", self.root)
        self.environment.start()
        self.workspace.start()

    def tearDown(self) -> None:
        self.workspace.stop()
        self.environment.stop()
        self.scratch.cleanup()

    def run_main(self, *arguments: str) -> tuple[int, str, str]:
        """Run one subcommand and return its status and both streams."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bootstrap.main([*arguments, "--manifest",
                                   str(self.manifest)])
        return code, out.getvalue(), err.getvalue()

    def test_the_pins_alone_report_a_clean_host(self) -> None:
        code, _, err = self.run_main("check")
        self.assertEqual(code, 0, err)

    def test_check_reports_the_leftover_and_leaves_it_alone(self) -> None:
        host_file = self.root / ".bazelrc.local"
        host_file.write_text("build --jobs=2\n", encoding="utf-8")
        code, _, err = self.run_main("check")
        self.assertEqual(code, 1)
        self.assertIn("legacy", err)
        self.assertIn("move it to", err)
        self.assertTrue(host_file.is_file())
        self.assertEqual(host_file.read_text(encoding="utf-8"),
                         "build --jobs=2\n")

    def test_install_refuses_to_work_around_the_leftover(self) -> None:
        host_file = self.root / ".bazelrc.local"
        host_file.write_text("build --jobs=2\n", encoding="utf-8")
        code, _, err = self.run_main("install")
        self.assertEqual(code, 1, err)
        self.assertTrue(host_file.is_file())
        self.assertFalse((self.local / "bazelrc").exists())

    def test_the_json_report_fails_on_the_leftover(self) -> None:
        (self.root / "profiles").mkdir()
        code, out, _ = self.run_main("check", "--json")
        self.assertEqual(code, 1)
        self.assertIn('"status": "ok"', out)

    def test_a_finished_move_is_not_reported(self) -> None:
        self.local.mkdir()
        (self.local / "bazelrc").write_text("", encoding="utf-8")
        (self.root / ".bazelrc.local").write_text("", encoding="utf-8")
        self.assertEqual(bootstrap.legacy(), [])


if __name__ == "__main__":
    unittest.main()
