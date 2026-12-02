"""T0: the host bootstrap, its pins, and the document a person reads.

The suite is hermetic: four files as data, one temporary prefix, and no
compiler. It holds the pin file, the lock file, the document, and the entry
point's command table together.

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
import host_packages

#: The files the checks read, from the workspace root.
MANIFEST = "tools/bootstrap/toolchain.toml"
LOCK = "tools/bootstrap/packages.lock.toml"
MAP = "tools/cuda_sim/cuda_sim.map"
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
                            or entry.get("apt"),
                            f"{entry['name']} states no way to satisfy it")

    def test_every_apt_table_is_complete(self) -> None:
        """A package set states its section, its packages, and its home."""
        for entry in self.entries:
            table = entry.get("apt")
            if not table:
                continue
            for key in ("section", "packages", "dest", "wrapper"):
                self.assertIn(key, table, entry["name"])
            self.assertRegex(table["dest"], r"^\{local\}/", entry["name"])
            if "{v}" in str(table["packages"]):
                self.assertIn("series", table, entry["name"])

    def test_every_package_list_holds_names(self) -> None:
        """A package list holds names, so it cannot carry a command."""
        for entry in self.entries:
            table = entry.get("apt") or {}
            for name in table.get("packages", []):
                self.assertIsInstance(name, str, entry["name"])
                self.assertNotIn(" ", name, entry["name"])

    def test_the_manifest_names_no_package_command(self) -> None:
        """The pin file names packages, never the command that installs them.

        The `apt` key names the mechanism the script owns, so a command here
        would be a second statement of it.
        """
        text = (ROOT / MANIFEST).read_text(encoding="utf-8").lower()
        for command in ("apt-get", "aptitude", "dpkg", "sudo", "dnf", "yum",
                        "pacman", "zypper", "apk", "emerge"):
            self.assertNotRegex(text, rf"\b{command}\b", command)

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

    def test_the_document_states_the_python_the_script_needs(self) -> None:
        """The floor the script refuses to run below is the stated one."""
        script = (ROOT / "tools/bootstrap/bootstrap.py").read_text(
            encoding="utf-8")
        floor = re.search(r"needs Python (?P<version>\d+\.\d+) or newer",
                          script)
        self.assertIsNotNone(floor, "bootstrap.py states no Python floor")
        self.assertIn(f"Python {floor.group('version')}", self.text)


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
    """What is left for the host itself: the description, and nothing else."""

    DESCRIPTION = "Install a C++ compiler with this host's own tools."

    def entry(self, satisfied: bool = False) -> dict:
        entry = {"name": "gcc", "pin": "12", "enforce": "exact",
                 "detect": {"binary": "sh", "args": ["-c", "echo 12"],
                            "pattern": "([0-9]+)"},
                 "host": self.DESCRIPTION}
        if not satisfied:
            entry["detect"] = {"binary": "no-such-gcc"}
        return entry

    def test_an_unsatisfied_entry_prints_its_description(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}):
            lines = bootstrap.host_block([self.entry()])
        self.assertIn("  gcc 12", lines)
        self.assertIn(f"    {self.DESCRIPTION}", lines)

    def test_a_satisfied_entry_prints_nothing(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": "/bin:/usr/bin"}):
            self.assertEqual(bootstrap.host_block([self.entry(True)]), [])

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


class InstallableTest(unittest.TestCase):
    """An entry this host cannot serve is its own step, not a failure."""

    #: 26.04: NVIDIA's repository for it starts at 13.x, and the pinned 12.9
    #: headers do not compile against its glibc.
    HOST = host_packages.Host("26.04", "ubuntu2604", "ubuntu2604", "x86_64",
                              False)

    SERVED = host_packages.Host("24.04", "ubuntu2404", "ubuntu2404",
                                "x86_64", False)

    def entry(self) -> dict:
        return {"name": "CUDA toolkit", "pin": "12.0",
                "enforce": "minimum",
                "detect": {"binary": "no-such-nvcc"},
                "apt": {"section": "cuda", "series": "12-9",
                        "packages": ["cuda-nvcc-{v}"],
                        "dest": "{local}/toolchain/cuda-{d}",
                        "wrapper": ["nvcc"]},
                "host": "Install the toolkit with this host's own tools."}

    def test_install_leaves_it_to_the_host_and_check_reports_it(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": ""}), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bootstrap.report([self.entry()],
                                              only_installable=True,
                                              host=self.HOST), 0)
            self.assertEqual(bootstrap.report([self.entry()],
                                              host=self.HOST), 1)

    def test_a_served_host_installs_the_pinned_series(self) -> None:
        self.assertTrue(bootstrap.installable(self.entry(), self.SERVED))
        self.assertTrue(
            bootstrap.apt_plan(self.entry(), self.SERVED)["installable"])
        self.assertFalse(bootstrap.installable(self.entry(), self.HOST))

    def test_install_still_refuses_a_release_it_cannot_serve(self) -> None:
        """`install` aborts on a release, as it did before this change."""
        scratch = tempfile.TemporaryDirectory(prefix="nanochat_release_")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        manifest = root / "toolchain.toml"
        manifest.write_text(
            "version = 1\n"
            "[toolkit]\nname = 'CUDA toolkit'\npin = '12.0'\n"
            "enforce = 'minimum'\nneeded_by = ['build']\n"
            "detect = { binary = 'no-such-nvcc' }\n"
            "host = 'Install the toolkit with this host tools.'\n"
            "apt = { section = 'cuda', series = '12-9', "
            "packages = ['cuda-nvcc-{v}'], dest = '{local}/cuda', "
            "wrapper = ['nvcc'] }\n", encoding="utf-8")
        refused = host_packages.Failure("Ubuntu 20.04 is not supported")
        stderr = io.StringIO()
        with mock.patch.dict(os.environ,
                             {bootstrap.LOCAL_DIR_ENV: str(root / "local")}), \
                mock.patch.object(bootstrap, "REPO_ROOT", root), \
                mock.patch.object(host_packages, "read_host",
                                  side_effect=refused), \
                mock.patch.object(bootstrap, "this_host", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(stderr):
            code = bootstrap.main(["install", "--manifest", str(manifest)])
        self.assertEqual(code, 1)
        self.assertIn("20.04", stderr.getvalue())

    def test_the_json_plan_states_whether_this_host_can_install_it(self) -> None:
        self.assertEqual(bootstrap.apt_plan(self.entry(), self.HOST),
                         {"section": "cuda", "packages": ["cuda-nvcc-12-9"],
                          "destination": "{local}/toolchain/cuda-{d}",
                          "installable": False})


class MapPinTest(unittest.TestCase):
    """The interposer's version nodes follow the pinned toolkit series.

    `tools/cuda_sim/cuda_sim.map` names the sonames the binary under test asks
    for, and `check_symbols.py` reads them from there. They follow the series
    the pin file states, so a pin bump that forgets the script fails here
    instead of at a link, and moving to the next series is one pin change and
    one line of the script.
    """

    def setUp(self) -> None:
        self.entries = bootstrap.load_manifest(ROOT / MANIFEST)

    def test_the_version_script_names_the_pinned_series(self) -> None:
        table = next(entry["apt"] for entry in self.entries
                     if entry.get("apt", {}).get("section") == "cuda")
        major = str(table["series"]).split("-")[0]
        text = (ROOT / MAP).read_text(encoding="utf-8")
        nodes = sorted(line.split("{", 1)[0].strip()
                       for line in text.splitlines()
                       if line.rstrip().endswith("{"))
        # The interposer's own control node is not a toolkit soname; every
        # statement of one carries the pinned series, which is what a binary
        # under test asks for.
        self.assertEqual(nodes, ["NANOCHAT_SIM_1.0",
                                 f"libcublas.so.{major}",
                                 f"libcublasLt.so.{major}",
                                 f"libcudart.so.{major}"])


class HostDiscoveryTest(unittest.TestCase):
    """Which release this is, and which repository serves it."""

    RELEASE = 'ID=ubuntu\nVERSION_ID="24.04"\n'

    def test_a_native_release_names_its_own_repository(self) -> None:
        host = host_packages.read_host(self.RELEASE, "6.8.0-45-generic",
                                       "x86_64")
        self.assertEqual(host.base, "ubuntu2404")
        self.assertEqual(host.cuda, "ubuntu2404")
        self.assertEqual(host.key, "compiler.ubuntu2404")
        self.assertEqual(host.cuda_key, "cuda.ubuntu2404")
        self.assertFalse(host.wsl)

    def test_a_wsl_kernel_names_the_wsl_repository(self) -> None:
        host = host_packages.read_host(
            self.RELEASE, "5.15.153.1-microsoft-standard-WSL2", "x86_64")
        self.assertEqual(host.cuda, "wsl-ubuntu")
        self.assertEqual(host.cuda_key, "cuda.wsl-ubuntu")
        self.assertEqual(host.key, "compiler.ubuntu2404")
        self.assertTrue(host.wsl)

    def test_the_older_release_names_its_own_suite(self) -> None:
        host = host_packages.read_host('ID=ubuntu\nVERSION_ID="22.04"\n',
                                       "6.2.0-26-generic", "x86_64")
        self.assertEqual(host.base, "ubuntu2204")
        self.assertEqual(host.key, "compiler.ubuntu2204")

    def test_the_newest_release_names_its_own_suite(self) -> None:
        host = host_packages.read_host('ID=ubuntu\nVERSION_ID="26.04"\n',
                                       "7.0.0-14-generic", "x86_64")
        self.assertEqual(host.base, "ubuntu2604")
        self.assertEqual(host.cuda, "ubuntu2604")
        self.assertEqual(host.key, "compiler.ubuntu2604")
        self.assertEqual(host.cuda_key, "cuda.ubuntu2604")

    def test_a_release_whose_repository_serves_the_toolkit(self) -> None:
        host = host_packages.read_host(self.RELEASE, "6.8.0", "x86_64")
        table = {"series": "12-9", "section": "cuda"}
        self.assertTrue(host.serves_toolkit)
        self.assertEqual(host_packages.series_for(host, table), "12-9")
        self.assertTrue(host_packages.can_install(host, table))

    def test_a_release_whose_own_repository_starts_later_is_a_host_step(self) -> None:
        """NVIDIA's `ubuntu2604` repository holds 13.x, not the pinned 12.9.

        The pinned 12.9 headers do not compile against 26.04's glibc either, so
        that host reads the toolkit entry's `host` step.
        """
        host = host_packages.read_host('ID=ubuntu\nVERSION_ID="26.04"\n',
                                       "7.0.0-14-generic", "x86_64")
        table = {"series": "12-9", "section": "cuda"}
        self.assertEqual(host.toolkit, "")
        self.assertFalse(host.serves_toolkit)
        self.assertEqual(host_packages.series_for(host, table), "")
        self.assertFalse(host_packages.can_install(host, table))
        self.assertTrue(host_packages.can_install(host, {"section": "compiler"}))

    def test_a_wsl_host_serves_the_toolkit_on_any_release(self) -> None:
        """One `wsl-ubuntu` repository serves every WSL2 host."""
        host = host_packages.read_host(
            'ID=ubuntu\nVERSION_ID="26.04"\n',
            "6.6.87.2-microsoft-standard-WSL2", "x86_64")
        self.assertEqual(host.cuda, "wsl-ubuntu")
        self.assertTrue(host.serves_toolkit)

    def test_another_distribution_is_refused(self) -> None:
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.read_host('ID=debian\nVERSION_ID="12"\n',
                                    "6.1.0", "x86_64")
        self.assertIn("Ubuntu", str(caught.exception))

    def test_an_unsupported_release_is_refused(self) -> None:
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.read_host('ID=ubuntu\nVERSION_ID="20.04"\n',
                                    "5.4.0", "x86_64")
        self.assertIn("20.04", str(caught.exception))

    def test_another_architecture_is_refused(self) -> None:
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.read_host(self.RELEASE, "6.8.0", "aarch64")
        self.assertIn("aarch64", str(caught.exception))


class PackageSetTest(unittest.TestCase):
    """The parts of a package install that need no network and no root."""

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_set_")
        self.root = Path(self.scratch.name)
        self.local = self.root / "local"

    def tearDown(self) -> None:
        self.scratch.cleanup()

    def test_the_compiler_set_resolves_against_a_clean_host(self) -> None:
        """It is unpacked, not installed, so this host is not its context.

        Resolving it against a host with a newer C library makes apt refuse the
        pinned `libc6-dev` and the installed `libc6` as a broken pair.
        """
        host = host_packages.Host("24.04", "ubuntu2404", "ubuntu2404",
                                  "x86_64", False)
        lock = {"compiler.ubuntu2404": {"gcc-12_12_amd64.deb": "x"},
                "cuda.ubuntu2404": {"cuda-nvcc-12-9_12.9_amd64.deb": "y"}}
        self.assertEqual(
            host_packages.resolution_status(self.root, host, lock, "compiler"),
            Path("/dev/null"))
        installed = self.root / "status"
        installed.write_text(
            "Package: libc6\nStatus: install ok installed\n"
            "Version: 2.39-0ubuntu8.9\n\n", encoding="utf-8")
        with mock.patch.object(host_packages, "installed_status",
                               return_value=installed):
            toolkit = host_packages.resolution_status(self.root, host, lock,
                                                      "cuda")
        body = toolkit.read_text(encoding="utf-8")
        self.assertIn("Version: 2.39-0ubuntu8.9", body, "the host's set wins")
        self.assertIn("Package: build-essential", body)

    def test_a_file_name_states_a_package_and_a_version(self) -> None:
        self.assertEqual(
            host_packages.split_deb("gcc-12_12.4.0-2ubuntu1_amd64.deb"),
            ("gcc-12", "12.4.0-2ubuntu1"))

    def test_the_series_fills_a_package_name(self) -> None:
        table = {"series": "12-9"}
        self.assertEqual(host_packages.expand_names(["cuda-nvcc-{v}"], table),
                         ["cuda-nvcc-12-9"])

    def test_the_series_fills_a_path(self) -> None:
        table = {"series": "12-9"}
        self.assertEqual(
            host_packages.expand_path("{local}/toolchain/cuda-{d}", table,
                                      self.local),
            self.local / "toolchain/cuda-12.9")

    def test_the_compiler_set_supplies_build_essential(self) -> None:
        """The toolkit depends on a host compiler, which this script unpacks."""
        lock = {"compiler.ubuntu2404": {"gcc-12_12.3.0-17ubuntu1_amd64.deb": "x"}}
        host = host_packages.Host("24.04", "ubuntu2404", "ubuntu2404",
                                  "x86_64", False)
        table = host_packages.provides(lock, host)
        self.assertEqual(table["gcc-12"], "12.3.0-17ubuntu1")
        self.assertIn("build-essential", table)

    def test_the_private_sources_name_the_repository_that_carries_the_pin(
            self) -> None:
        host = host_packages.Host("24.04", "ubuntu2404", "ubuntu2404",
                                  "x86_64", False)
        work = self.root / "work"
        work.mkdir()
        fetched: list[str] = []

        def fake_fetch(url: str, into: Path) -> None:
            fetched.append(url)
            into.write_bytes(b"")

        def fake_unpack(deb: Path, root: Path) -> None:
            trusted = root / "usr/share/keyrings/cuda-archive-keyring.gpg"
            trusted.parent.mkdir(parents=True, exist_ok=True)
            trusted.write_bytes(b"")

        with mock.patch.object(host_packages, "fetch", fake_fetch), \
                mock.patch.object(host_packages, "unpack_deb", fake_unpack):
            host_packages.sources(work, host, True)
        self.assertEqual(
            fetched, [host_packages.CUDA_REPOSITORIES["ubuntu2404"]
                      + host_packages.KEYRING])
        body = (work / "sources.list").read_text(encoding="utf-8")
        self.assertIn(host_packages.CUDA_REPOSITORIES["ubuntu2404"] + " /",
                      body)
        self.assertIn("noble", body)

    def test_a_host_that_cannot_reach_the_series_names_no_repository(
            self) -> None:
        host = host_packages.Host("26.04", "ubuntu2604", "ubuntu2604",
                                  "x86_64", False)
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.sources(self.root, host, True)
        self.assertIn("26.04", str(caught.exception))

    def test_a_status_file_keeps_the_host_set_and_adds_ours(self) -> None:
        installed = self.root / "status"
        installed.write_text(
            "Package: coreutils\nStatus: install ok installed\n"
            "Version: 9.4\n\n", encoding="utf-8")
        path = host_packages.status_with(self.root, installed,
                                         {"gcc-12": "12"})
        body = path.read_text(encoding="utf-8")
        self.assertTrue(body.startswith("Package: coreutils"))
        self.assertIn("Package: gcc-12", body)
        self.assertNotIn("\n\n\n", body)

    def test_the_host_set_wins_over_a_supplied_package(self) -> None:
        """The supplied rows are the base suite's build; the host may be newer.

        Restating an installed package at the lock file's version tells the
        resolver that this host runs an older library than it has, and every
        package it installed from `-updates` then stops resolving.
        """
        installed = self.root / "status"
        installed.write_text(
            "Package: zlib1g\nStatus: install ok installed\n"
            "Version: 1:1.3.dfsg+really1.3.1-1ubuntu3.2\n\n",
            encoding="utf-8")
        path = host_packages.status_with(
            self.root, installed,
            {"zlib1g": "1.3.dfsg+really1.3.1-1ubuntu3", "gcc-12": "12"})
        body = path.read_text(encoding="utf-8")
        self.assertEqual(body.count("Package: zlib1g"), 1)
        self.assertIn("Version: 1:1.3.dfsg+really1.3.1-1ubuntu3.2", body)
        self.assertIn("Package: gcc-12", body)

    def test_a_file_the_lock_does_not_name_is_refused(self) -> None:
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.verify(["unknown_1_amd64.deb"], {}, "compiler")
        self.assertIn("unknown_1_amd64.deb", str(caught.exception))

    def test_a_host_with_no_section_is_refused(self) -> None:
        host = host_packages.Host("22.04", "ubuntu2204", "ubuntu2204",
                                  "x86_64", False)
        with self.assertRaises(host_packages.Failure) as caught:
            host_packages.known_digests({}, host, "compiler")
        self.assertIn("compiler.ubuntu2204", str(caught.exception))

    def test_the_lock_file_round_trips(self) -> None:
        path = self.root / "lock.toml"
        host_packages.write_lock(path, {"compiler.ubuntu2404":
                                        {"gcc-12_12_amd64.deb": "0" * 64}})
        lock = host_packages.load_lock(path)
        self.assertEqual(lock["compiler.ubuntu2404"]["gcc-12_12_amd64.deb"],
                         "0" * 64)

    def tool(self, name: str = "gcc-12") -> Path:
        """A stand-in tool inside a stand-in destination."""
        real = self.local / "toolchain/gcc/usr/bin" / name
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text("", encoding="utf-8")
        real.chmod(0o755)
        return real

    def test_the_wrapper_runs_the_real_path(self) -> None:
        real = self.tool()
        table = {"bin": "usr/bin", "dest": "{local}/toolchain/gcc",
                 "sysroot": "{local}/toolchain/gcc", "wrapper": ["gcc-12"]}
        destination = self.local / "toolchain/gcc"
        script = host_packages.wrapper(destination, table, self.local)[0]
        body = script.read_text(encoding="utf-8")
        self.assertIn(f'exec "{real}" "$@"', body)
        self.assertNotIn("--sysroot", body)
        self.assertTrue(os.access(script, os.X_OK))

    def test_the_wrapper_adds_a_sysroot_for_unpacked_headers(self) -> None:
        self.tool()
        headers = self.local / "toolchain/gcc/usr/include"
        headers.mkdir(parents=True)
        (headers / "stdio.h").write_text("", encoding="utf-8")
        table = {"bin": "usr/bin", "dest": "{local}/toolchain/gcc",
                 "sysroot": "{local}/toolchain/gcc", "wrapper": ["gcc-12"]}
        destination = self.local / "toolchain/gcc"
        script = host_packages.wrapper(destination, table, self.local)[0]
        body = script.read_text(encoding="utf-8")
        self.assertIn(f"--sysroot={destination}", body)
        # The unpacked libraries, or `cc1plus` cannot find its own libisl.
        self.assertIn(f"LD_LIBRARY_PATH=\"{destination}/usr/lib/x86_64-linux-gnu:"
                      f"{destination}/usr/lib", body)
        self.assertNotIn("--sysroot", script.read_text(encoding="utf-8")
                         .split("exec", 1)[0])


class LockTest(unittest.TestCase):
    """The digest table: one row per file, one section per repository."""

    def setUp(self) -> None:
        self.lock = host_packages.load_lock(ROOT / LOCK)

    def test_every_row_is_a_digest(self) -> None:
        for section, rows in self.lock.items():
            self.assertTrue(rows, section)
            for name, digest in rows.items():
                self.assertRegex(digest, SHA256, f"{section} {name}")

    def test_every_supported_host_has_a_compiler_section(self) -> None:
        for base in host_packages.SUITES.values():
            self.assertIn(f"compiler.{base}", self.lock)
        self.assertIn("cuda.wsl-ubuntu", self.lock)

    def test_a_toolkit_section_exists_only_where_it_is_served(self) -> None:
        """One section per repository that carries the pin, and no others."""
        sources = set(host_packages.TOOLKIT_SOURCES.values())
        for base in sources:
            self.assertIn(f"cuda.{base}", self.lock)
        for base in host_packages.SUITES.values():
            if base not in sources:
                self.assertNotIn(f"cuda.{base}", self.lock)

    def test_a_toolkit_section_holds_only_the_toolkit(self) -> None:
        """The compiler set supplies the C library, so no row repeats it."""
        for section, rows in self.lock.items():
            if not section.startswith("cuda."):
                continue
            for name in rows:
                self.assertTrue(name.startswith(("cuda-", "libcublas")),
                                f"{section}: {name}")

    def test_a_toolkit_section_names_the_manifest_series(self) -> None:
        entries = bootstrap.load_manifest(ROOT / MANIFEST)
        table = next(entry["apt"] for entry in entries
                     if entry.get("apt", {}).get("section") == "cuda")
        for section, rows in self.lock.items():
            if not section.startswith("cuda."):
                continue
            self.assertTrue(any(table["series"] in name for name in rows),
                            f"{section} names no {table['series']}")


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

    def test_a_stated_compiler_is_left_alone(self) -> None:
        self.local.mkdir()
        self.host_file.write_text("build --repo_env=CC=/usr/bin/gcc-13\n",
                                  encoding="utf-8")
        with self.environment:
            self.assertFalse(bootstrap.write_bazelrc(self.entries))
        self.assertEqual(self.host_file.read_text(encoding="utf-8"),
                         "build --repo_env=CC=/usr/bin/gcc-13\n")

    def test_the_pin_joins_a_file_that_states_something_else(self) -> None:
        """`install` writes the toolkit path into this same file first."""
        self.local.mkdir()
        self.host_file.write_text(
            "build --repo_env=CUDA_PATH=/opt/cuda\n", encoding="utf-8")
        with self.environment:
            self.assertTrue(bootstrap.write_bazelrc(self.entries))
        body = self.host_file.read_text(encoding="utf-8")
        self.assertIn("build --repo_env=CUDA_PATH=/opt/cuda", body)
        self.assertIn("build --repo_env=CC=", body)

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


class WithoutTest(unittest.TestCase):
    """``--without``: the entries this host supplies itself."""

    ENTRIES = [{"name": "compiler"}, {"name": "toolkit"}]

    def test_a_named_entry_is_dropped(self) -> None:
        kept, unknown = bootstrap.skip(self.ENTRIES, ["toolkit"])
        self.assertEqual([entry["name"] for entry in kept], ["compiler"])
        self.assertEqual(unknown, [])

    def test_an_unknown_name_is_returned(self) -> None:
        kept, unknown = bootstrap.skip(self.ENTRIES, ["compiler", "typo"])
        self.assertEqual([entry["name"] for entry in kept], ["toolkit"])
        self.assertEqual(unknown, ["typo"])

    def test_no_name_keeps_every_entry(self) -> None:
        kept, unknown = bootstrap.skip(self.ENTRIES, [])
        self.assertEqual(kept, self.ENTRIES)
        self.assertEqual(unknown, [])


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

    def test_without_skips_a_named_entry(self) -> None:
        """An entry this host supplies itself is neither installed nor read."""
        code, out, err = self.run_main("check", "--without", "sh")
        self.assertEqual(code, 0, err)
        self.assertNotIn("sh", out)

    def test_without_names_an_entry_the_pin_file_lacks(self) -> None:
        """A typo is a usage error, so no entry is silently kept."""
        with self.assertRaises(SystemExit) as caught:
            self.run_main("check", "--without", "typo")
        self.assertEqual(caught.exception.code, 2)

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
