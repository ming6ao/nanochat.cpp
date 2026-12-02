"""T0: the device-build image's command lines, its tag, and its Dockerfile.

The suite is hermetic. A fake container runtime on ``PATH`` records the argv it
is given and answers the one query the module makes, and a temporary checkout
holds the three inputs a tag is computed from, so nothing here needs a daemon,
an image, or a network. The Dockerfile is checked as data: it states the
userspace, and it must not restate a pin the pin file owns.

See ``tools/image/README.md`` and ``docs/sandbox.md``.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from nanochat_cpp import image, paths, sandbox

FAKE_RUNTIME = """#!/bin/sh
# Record one invocation, then answer the image query the module makes.
printf -- '--\\n' >> "$FAKE_CALLS"
for argument in "$@"; do
  printf '%s\\n' "$argument" >> "$FAKE_CALLS"
done
case "$1 $2" in
  "image inspect") exit "${FAKE_INSPECT:-0}" ;;
  "info --format") printf '%s\\n' "${FAKE_ROOTLESS:-false}" ;;
esac
exit 0
"""

#: A line of the call log that separates one invocation from the next.
SEPARATOR = "--"

#: The manifest entry that owns the toolkit, and its section.
CUDA_SECTION = "cuda"

#: The two files the Dockerfile test reads, in the checkout or the runfiles.
DOCKERFILE = Path("tools/image/Dockerfile")
MANIFEST = Path("tools/bootstrap/toolchain.toml")


def workspace_root() -> Path:
    """The checkout, in the runfiles tree under Bazel and on disk otherwise."""
    for base in (os.environ.get("TEST_SRCDIR"), os.environ.get("RUNFILES_DIR")):
        if not base:
            continue
        workspace = os.environ.get("TEST_WORKSPACE", "")
        candidate = Path(base) / workspace if workspace else Path(base)
        if (candidate / DOCKERFILE).is_file():
            return candidate
    return Path(__file__).resolve().parents[2]


def value_of(argv: list[str], flag: str) -> str:
    """The argument that follows one flag."""
    return argv[argv.index(flag) + 1]


def repeated(argv: list[str], flag: str) -> list[str]:
    """Every argument that follows one repeated flag."""
    return [argv[index + 1] for index, argument in enumerate(argv)
            if argument == flag]


class ImageTest(unittest.TestCase):
    """A temporary checkout, a fake runtime, and a call log."""

    def setUp(self) -> None:
        self.scratch = tempfile.TemporaryDirectory(prefix="nanochat_image_")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name) / "tree"
        for relative in image.INPUTS:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{relative}\n", encoding="utf-8")
        self.bin = Path(self.scratch.name) / "bin"
        self.bin.mkdir()
        self.calls = Path(self.scratch.name) / "calls.log"
        self.calls.write_text("", encoding="utf-8")
        self.lock = Path(self.scratch.name) / "build.lock"
        self.environment = mock.patch.dict(os.environ, {
            "PATH": str(self.bin),
            "NANOCHAT_LOCAL_DIR": "",
            "NANOCHAT_BUILD_LOCK": str(self.lock),
            "FAKE_CALLS": str(self.calls),
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.workspace = mock.patch.object(paths, "ROOT", self.root)
        self.workspace.start()
        self.addCleanup(self.workspace.stop)

    def fake(self, name: str = "docker") -> Path:
        """A stand-in container runtime on ``PATH``."""
        script = self.bin / name
        script.write_text(FAKE_RUNTIME, encoding="utf-8")
        script.chmod(0o755)
        return script

    def invocations(self) -> list[list[str]]:
        """The argv of every runtime call, in order."""
        recorded: list[list[str]] = []
        current: list[str] = []
        for line in self.calls.read_text(encoding="utf-8").splitlines():
            if line == SEPARATOR:
                if current:
                    recorded.append(current)
                current = []
            else:
                current.append(line)
        if current:
            recorded.append(current)
        return recorded

    def run_main(self, *arguments: str) -> int:
        """Run one action with its output kept for the assertions."""
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = image.main(list(arguments))
        self.stdout = out.getvalue()
        self.stderr = err.getvalue()
        return code


class RuntimeTest(ImageTest):
    """Which runtime this host has, and the answer when it has none."""

    def test_a_runtime_on_path_is_found(self) -> None:
        script = self.fake()
        self.assertEqual(image.runtime(), str(script))

    def test_a_host_with_no_runtime_answers_none(self) -> None:
        self.assertIsNone(image.runtime())
        self.assertEqual(self.run_main("build"), 2)
        self.assertIn("no container runtime", self.stderr)
        self.assertEqual(self.invocations(), [])


class TagTest(ImageTest):
    """The tag is the digest of the inputs, so a pin change is visible."""

    def test_the_tag_is_a_digest_of_the_three_inputs(self) -> None:
        name = image.tag(self.root)
        self.assertTrue(name.startswith(f"{image.PREFIX}:"), name)
        digest = name.split(":", 1)[1]
        self.assertEqual(len(digest), image.TAG_DIGITS)
        self.assertRegex(digest, r"^[0-9a-f]+$")

    def test_a_pin_change_changes_the_tag(self) -> None:
        before = image.tag(self.root)
        lock = self.root / image.INPUTS[-1]
        lock.write_text("a changed row\n", encoding="utf-8")
        self.assertNotEqual(before, image.tag(self.root))

    def test_the_tag_covers_the_installer(self) -> None:
        """The installer is copied into the image, so its bytes are content."""
        for relative in ("tools/image/Dockerfile",
                         "tools/bootstrap/bootstrap.py",
                         "tools/bootstrap/host_packages.py"):
            self.assertIn(relative, image.INPUTS)

    def test_the_same_inputs_keep_the_tag(self) -> None:
        self.assertEqual(image.tag(self.root), image.tag(self.root))


class BuildTest(ImageTest):
    """The build names the Dockerfile, the tag, and the context."""

    def test_the_command_names_the_dockerfile_the_tag_and_the_context(self) -> None:
        argv = image.build_argv("docker", "nanochat-device:abc123", self.root)
        self.assertEqual(argv[:2], ["docker", "build"])
        self.assertEqual(value_of(argv, "--tag"), "nanochat-device:abc123")
        self.assertEqual(value_of(argv, "--file"),
                         str(self.root / "tools/image/Dockerfile"))
        self.assertEqual(argv[-1], str(self.root))


class RunTest(ImageTest):
    """What a run mounts, what it sets, and what it runs as."""

    def command(self) -> list[str]:
        return ["tools/nanochat", "test", "//tests:sim_api"]

    def test_the_command_mounts_the_callers_paths_and_runs_as_the_caller(
            self) -> None:
        argv = image.run_argv("docker", "nanochat-device:abc123",
                              self.command(), root=self.root)
        self.assertEqual(argv[:3], ["docker", "run", "--rm"])
        self.assertEqual(value_of(argv, "--user"),
                         f"{os.getuid()}:{os.getgid()}")
        volumes = repeated(argv, "--volume")
        home = self.root / ".nanochat/image/home"
        mounted = f"{image.MOUNT}/{self.root.name}"
        self.assertIn(f"{self.root}:{mounted}", volumes)
        self.assertIn(f"{home}:/opt/nanochat/home", volumes)
        self.assertIn(f"{self.lock}:{self.lock}", volumes)
        environment = repeated(argv, "--env")
        self.assertIn("HOME=/opt/nanochat/home", environment)
        self.assertIn(f"USER={image._user()}", environment)
        self.assertIn(f"NANOCHAT_BUILD_LOCK={self.lock}", environment)
        self.assertIn("NANOCHAT_SANDBOX_BACKEND=none", environment)
        self.assertEqual(argv[-len(self.command()):], self.command())
        self.assertIn("nanochat-device:abc123", argv)

    def test_a_profile_supplies_the_container_limits(self) -> None:
        values = sandbox.profile_values(sandbox.load_profiles(), "build")
        argv = image.run_argv("docker", "nanochat-device:abc123",
                              self.command(), profile="build",
                              root=self.root)
        self.assertEqual(value_of(argv, "--memory"), values["mem_max"])
        self.assertEqual(value_of(argv, "--pids-limit"), values["pids"])
        wanted = min(int(values["quota"].rstrip("%")) / 100,
                     float(os.cpu_count() or 1))
        self.assertEqual(value_of(argv, "--cpus"), f"{wanted:.2f}")

    def test_the_cpu_cap_stops_at_this_machine(self) -> None:
        """A quota is a budget, and a container cap cannot exceed the machine."""
        with mock.patch.object(image.os, "cpu_count", return_value=2):
            self.assertEqual(image._cpus("400%"), "2.00")
        with mock.patch.object(image.os, "cpu_count", return_value=16):
            self.assertEqual(image._cpus("400%"), "4.00")

    def test_an_unknown_profile_is_an_error(self) -> None:
        with self.assertRaises(sandbox.UnknownProfile):
            image.run_argv("docker", "nanochat-device:abc123", self.command(),
                           profile="no-such-profile", root=self.root)

    def test_a_rootless_podman_keeps_the_callers_uid(self) -> None:
        """Its default mapping puts the host user at uid 0 inside."""
        engine = self.fake("podman")
        with mock.patch.dict(os.environ, {"FAKE_ROOTLESS": "true"}):
            self.assertTrue(image.rootless(str(engine)))
            argv = image.run_argv(str(engine), "nanochat-device:abc123",
                                  self.command(), root=self.root)
        self.assertEqual(argv[:4], [str(engine), "run", "--rm", "--interactive"])
        self.assertIn(image.KEEP_ID, argv)
        self.assertEqual(value_of(argv, "--user"),
                         f"{os.getuid()}:{os.getgid()}")

    def test_a_rootful_runtime_names_the_uid_alone(self) -> None:
        engine = self.fake("podman")
        with mock.patch.dict(os.environ, {"FAKE_ROOTLESS": "false"}):
            self.assertFalse(image.rootless(str(engine)))
            argv = image.run_argv(str(engine), "nanochat-device:abc123",
                                  self.command(), root=self.root)
        self.assertNotIn(image.KEEP_ID, argv)

    def test_docker_never_states_a_namespace(self) -> None:
        engine = self.fake()
        self.assertFalse(image.rootless(str(engine)))
        argv = image.run_argv(str(engine), "nanochat-device:abc123",
                              self.command(), root=self.root)
        self.assertNotIn(image.KEEP_ID, argv)

    def test_the_network_is_the_callers_choice(self) -> None:
        denied = image.run_argv("docker", "nanochat-device:abc123",
                                self.command(), net="deny", root=self.root)
        hosted = image.run_argv("docker", "nanochat-device:abc123",
                                self.command(), net="host", root=self.root)
        self.assertEqual(value_of(denied, "--network"), "none")
        self.assertEqual(value_of(hosted, "--network"), "host")
        self.assertEqual(repeated(denied, "--network"), ["none"])
        plain = image.run_argv("docker", "nanochat-device:abc123",
                               self.command(), root=self.root)
        self.assertEqual(repeated(plain, "--network"), [])

    def test_the_tree_is_mounted_where_the_caller_can_traverse_it(
            self) -> None:
        """A home directory is 0750, and the runtime creates the parents."""
        cwd = Path.cwd()
        with mock.patch.object(image.Path, "cwd", return_value=self.root):
            argv = image.run_argv("docker", "nanochat-device:abc123",
                                  self.command(), root=self.root)
        mounted = f"{image.MOUNT}/{self.root.name}"
        self.assertEqual(value_of(argv, "--workdir"), mounted)
        with mock.patch.object(image.Path, "cwd",
                               return_value=self.root / "tools"):
            argv = image.run_argv("docker", "nanochat-device:abc123",
                                  self.command(), root=self.root)
        self.assertEqual(value_of(argv, "--workdir"), f"{mounted}/tools")
        self.assertEqual(Path.cwd(), cwd)


class MainTest(ImageTest):
    """The actions, and the refusal of an image the pins did not choose."""

    def test_status_reports_the_tag_and_whether_it_is_present(self) -> None:
        self.fake()
        self.assertEqual(self.run_main("status"), 0)
        self.assertIn("needed", self.stdout)
        self.assertIn(image.tag(), self.stdout)
        self.assertIn("present   yes", self.stdout)

    def test_status_reports_an_image_the_runtime_does_not_hold(self) -> None:
        self.fake()
        with mock.patch.dict(os.environ, {"FAKE_INSPECT": "1"}):
            self.assertEqual(self.run_main("status"), 0)
        self.assertIn("present   no", self.stdout)

    def test_status_answers_without_a_runtime(self) -> None:
        self.assertEqual(self.run_main("status"), 0)
        self.assertIn("none of", self.stdout)
        self.assertIn(image.tag(), self.stdout)

    def test_build_invokes_the_runtime(self) -> None:
        self.fake()
        self.assertEqual(self.run_main("build"), 0)
        # The log holds the arguments: the program name is the shell's `$0`.
        self.assertEqual(self.invocations()[0][:2], ["build", "--tag"])

    def test_print_does_not_invoke_the_runtime(self) -> None:
        self.fake()
        self.assertEqual(self.run_main("build", "--print"), 0)
        self.assertIn("docker build", self.stdout)
        self.assertEqual(self.invocations(), [])

    def test_print_answers_without_a_runtime(self) -> None:
        """A printed command is a plan, so it needs no runtime to be printed."""
        self.assertEqual(self.run_main("run", "--print", "--", "true"), 0)
        self.assertIn(f"{image.RUNTIMES[0]} run", self.stdout)
        self.assertEqual(self.invocations(), [])

    def test_run_refuses_an_image_that_is_not_built(self) -> None:
        self.fake()
        with mock.patch.dict(os.environ, {"FAKE_INSPECT": "1"}):
            self.assertEqual(self.run_main("run", "--", "true"), 2)
        self.assertIn("is not built", self.stderr)
        self.assertFalse(self.lock.exists())

    def test_run_invokes_the_runtime_when_the_image_is_present(self) -> None:
        self.fake()
        self.assertEqual(self.run_main("run", "--", "true"), 0)
        call = self.invocations()[-1]
        self.assertEqual(call[:2], ["run", "--rm"])
        self.assertEqual(call[-1], "true")
        self.assertTrue(self.lock.exists(), "the shared build lock is created")

    def test_run_without_a_command_is_an_error(self) -> None:
        self.fake()
        self.assertEqual(self.run_main("run"), 2)
        self.assertIn("needs '-- command'", self.stderr)

    def test_an_unknown_action_is_an_error(self) -> None:
        self.assertEqual(self.run_main("push"), 2)
        self.assertIn("unknown action", self.stderr)

    def test_no_action_prints_the_usage(self) -> None:
        self.assertEqual(self.run_main(), 2)
        self.assertIn("image <action>", self.stdout)


class DockerfileTest(ImageTest):
    """The image states the userspace, and the pins state the content."""

    def setUp(self) -> None:
        super().setUp()
        # The real files, not the stand-ins the other cases compute a tag from:
        # this suite is about what the image states.
        self.text = (workspace_root() / DOCKERFILE).read_text(encoding="utf-8")
        self.manifest = tomllib.loads(
            (workspace_root() / MANIFEST).read_text(encoding="utf-8"))

    def test_the_image_runs_the_installer(self) -> None:
        self.assertIn("FROM ", self.text)
        self.assertIn("ubuntu:", self.text)
        self.assertIn("bootstrap.py install", self.text)

    def test_the_image_restates_no_pin(self) -> None:
        """A version in this file would be a second statement of the pin."""
        for entry in self.manifest.values():
            if not isinstance(entry, dict) or "pin" not in entry:
                continue
            pin = str(entry["pin"])
            if len(pin) >= 3:
                self.assertNotIn(pin, self.text, entry["name"])
        series = self.manifest["cuda_toolkit"]["apt"]["series"]
        self.assertNotIn(series, self.text, "the toolkit series")

    def test_the_base_image_is_pinned_by_digest(self) -> None:
        """A rolling tag would move the C library under the pinned toolkit."""
        self.assertRegex(
            self.text,
            r"(?m)^FROM ubuntu:24\.04@sha256:[0-9a-f]{64}$")

    def test_the_readme_states_the_boundary(self) -> None:
        """A reader learns what the image is not, beside what it is."""
        readme = (workspace_root() / "tools/image/README.md").read_text(
            encoding="utf-8")
        self.assertIn("queue", readme)
        self.assertIn("tools/nanochat image run", readme)
        self.assertIn("RepoDigests", readme, "the digest command")


if __name__ == "__main__":
    unittest.main()
