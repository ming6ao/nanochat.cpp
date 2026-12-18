"""T0: the on-demand builder key, the library search order, and the two
stage executables of the chain.

The test is hermetic: it never compiles. It checks the build key is stable,
that ``NANOCHAT_CACHE`` selects the cache root, that an explicit
``NANOCHAT_CPP_LIB`` wins, and that naming one forbids a build.
See docs/python.md sections 3.2 and 3.3.

The stage half is the resolver of ``docs/post-training.md`` B6: one function
finds the stage binary in the order the library uses -- the environment
override, the runfiles tree, ``bazel-bin/src/nanochat_cli``, and the installed
entry point of a future wheel -- and one builder builds the library and that
binary with one ``tools/nanochat build`` line. One program runs every stage, so
a stage name selects the override and the subcommand, never a path. Both are
covered over a fake tree: a directory, a runfiles root, a fake
``tools/nanochat`` script, and a temporary ``PATH``, so no Bazel run happens.

The last class is row 1 of ``docs/post-training.md``: the named
``hopper`` config of ``.bazelrc``, asserted beside the ``h100`` stanza so the
hand-run Hopper build and the H100 *simulator* profile cannot be confused
again, and the explicit flag triple the build helper emits instead of either
name.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanochat_cpp import _build, _lib


def tree_file(relative: str) -> Path:
    """One tracked file of the tree, from the runfiles or from the checkout.

    A ``py_test`` reads its data through the runfiles tree, and
    ``//python:build_test`` declares none: the ``.bazelrc`` it asserts on is
    read from the checkout that the runfiles symlinks resolve into -- the same
    path ``nanochat_cpp.sandbox`` reads ``tools/sandbox/profiles.json`` from on
    every test action. The error says what to declare, so a future target that
    hides the tree fails with the fix and not with a ``KeyError``.
    """
    found = _lib.find_in_runfiles(relative)
    if found is not None:
        return found
    candidate = _build.repo_root() / relative
    if candidate.is_file():
        return candidate
    raise AssertionError(
        f"cannot read {relative}: there is no runfiles entry and no checkout "
        f"at {candidate}; declare {relative} as data of this target")


def bazelrc_stanzas(text: str) -> dict:
    """The flags of every named config in ``.bazelrc``, as name -> [flags].

    Only ``build:NAME`` lines count. A comment above a stanza is a comment, so
    the ``h100`` comment that mentions ``simulator`` cannot make ``hopper``
    look as if it set one.
    """
    stanzas: dict = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        words = stripped.split()
        if not words[0].startswith("build:"):
            continue
        name, *flags = words
        stanzas.setdefault(name, []).extend(flags)
    return stanzas


#: A fake ``tools/nanochat``: it records its argv, and on a zero status it
#: creates the three outputs the build would create, relative to the working
#: directory the builder runs it in. ``library`` is the shared library name the
#: package resolves, so the script holds no second copy of it.
FAKE_ENTRY = """#!{python}
import json
import os
import sys

library = {library!r}
argv = sys.argv[1:]
log = os.environ.get("FAKE_BUILD_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\\n")
status = os.environ.get("FAKE_BUILD_STATUS")
if status:
    sys.stderr.write("the fake build failed\\n")
    sys.exit(int(status))
wanted = [
    ("//bindings:nanochat_shared", os.path.join("bazel-bin", "bindings",
                                                library)),
    ("//src:nanochat_cli", os.path.join("bazel-bin", "src", "nanochat_cli")),
]
for target, path in wanted:
    if target in argv:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"")
"""


class BuildKeyTest(unittest.TestCase):
    def test_key_is_stable_and_short(self) -> None:
        key = _build.build_key()
        self.assertEqual(key, _build.build_key())
        self.assertEqual(len(key), 16)
        int(key, 16)  # a hex string

    def test_source_hash_is_stable(self) -> None:
        self.assertEqual(_build.source_hash(), _build.source_hash())

    def test_compiler_version_is_a_string(self) -> None:
        self.assertIsInstance(_build.compiler_version(), str)


class CacheTest(unittest.TestCase):
    def test_cache_dir_honors_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.environ.get("NANOCHAT_CACHE")
            os.environ["NANOCHAT_CACHE"] = directory
            try:
                self.assertEqual(_build.cache_dir(), Path(directory) / "lib")
            finally:
                if previous is None:
                    os.environ.pop("NANOCHAT_CACHE", None)
                else:
                    os.environ["NANOCHAT_CACHE"] = previous

    def test_cached_library_uses_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = _build.cached_library("abc123", Path(directory))
            self.assertEqual(path.name, "libnanochat_shared_abc123.so")
            self.assertEqual(path.parent, Path(directory))


class BuildOptionsTest(unittest.TestCase):
    _NAMES = ("NANOCHAT_CPP_BACKEND", "NANOCHAT_PROFILE",
              "NANOCHAT_BUILD_PRECISION", "NANOCHAT_CACHE")

    def setUp(self) -> None:
        self._previous = {name: os.environ.get(name) for name in self._NAMES}
        for name in self._NAMES:
            os.environ.pop(name, None)

    def tearDown(self) -> None:
        for name, value in self._previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_from_env_reads_the_environment(self) -> None:
        os.environ["NANOCHAT_CPP_BACKEND"] = "cuda"
        os.environ["NANOCHAT_PROFILE"] = "h100"
        options = _build.BuildOptions.from_env()
        self.assertEqual(options.backend, "cuda")
        self.assertEqual(options.precision, "bf16")
        self.assertEqual(options.arch, "sm_90")
        self.assertEqual(options.cache, _build.cache_dir())

    def test_build_precision_overrides_the_profile_row(self) -> None:
        os.environ["NANOCHAT_PROFILE"] = "h100"
        os.environ["NANOCHAT_BUILD_PRECISION"] = "fp8"
        options = _build.BuildOptions.from_env()
        self.assertEqual(options.precision, "fp8")
        self.assertEqual(options.arch, "sm_90")

    def test_key_changes_with_arch(self) -> None:
        sm75 = _build.BuildOptions.resolve(arch="sm_75")
        sm80 = _build.BuildOptions.resolve(arch="sm_80")
        self.assertNotEqual(_build.build_key(options=sm75),
                            _build.build_key(options=sm80))

    def test_explicit_options_override_the_environment(self) -> None:
        os.environ["NANOCHAT_CPP_BACKEND"] = "cpu"
        os.environ["NANOCHAT_PROFILE"] = "h100"
        options = _build.BuildOptions.resolve(
            backend=" CUDA ", precision="FP32", arch="sm_75")
        self.assertEqual(options.backend, "cuda")
        self.assertEqual(options.precision, "fp32")
        self.assertEqual(options.arch, "sm_75")
        self.assertNotEqual(_build.build_key(options=options),
                            _build.build_key(
                                options=_build.BuildOptions.from_env()))

    def test_cache_override_selects_the_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            options = _build.BuildOptions.resolve(cache=directory)
            self.assertEqual(options.cache, Path(directory))
            path = _build.cached_library(_build.build_key(options=options),
                                         options.cache)
            self.assertEqual(path.parent, Path(directory))

    def test_cache_override_expands_the_user(self) -> None:
        options = _build.BuildOptions.resolve(cache="~/nanochat-build")
        self.assertEqual(options.cache, Path.home() / "nanochat-build")

    def test_no_argument_key_equals_the_environment_key(self) -> None:
        os.environ["NANOCHAT_CPP_BACKEND"] = "cuda"
        os.environ["NANOCHAT_PROFILE"] = "h100"
        self.assertEqual(
            _build.build_key(),
            _build.build_key(options=_build.BuildOptions.from_env()))

    def test_no_cache_is_the_default(self) -> None:
        self.assertEqual(_build.bazel_cache(), "")
        self.assertEqual(_build.BuildOptions.from_env().bazel_cache, "")

    def test_the_cache_reads_the_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            os.environ["NANOCHAT_CACHE"] = directory
            self.assertEqual(_build.bazel_cache(), f"{directory}/bazel")
            self.assertEqual(_build.BuildOptions.from_env().bazel_cache,
                             f"{directory}/bazel")

    def test_a_cache_url_keeps_its_scheme(self) -> None:
        # The scheme is what selects the transport, so a URL must not become a
        # path: `Path("https://h/ac")` would flatten the slashes and the build
        # would ask for a disk cache at a nonsense path.
        os.environ["NANOCHAT_CACHE"] = "https://cache.example/ac"
        self.assertEqual(_build.bazel_cache(), "https://cache.example/ac")

    def test_a_cache_path_expands_the_user(self) -> None:
        os.environ["NANOCHAT_CACHE"] = "~/nanochat-bazel-cache"
        self.assertEqual(_build.bazel_cache(),
                         str(Path.home() / "nanochat-bazel-cache" / "bazel"))

    def test_the_cache_override_beats_the_environment(self) -> None:
        os.environ["NANOCHAT_CACHE"] = "/from-the-environment"
        options = _build.BuildOptions.resolve(bazel_cache="/from-the-call")
        self.assertEqual(options.bazel_cache, "/from-the-call")


class BuildCommandTest(unittest.TestCase):
    def test_cuda_arch_reaches_the_command(self) -> None:
        options = _build.BuildOptions.resolve(
            backend="cuda", precision="fp32", arch="sm_75")
        command = _build._build_command(Path("tools/nanochat"), options)
        self.assertIn("--config=cuda", command)
        self.assertIn("--@rules_cuda//cuda:archs=sm_75", command)

    def test_fp16_request_raises(self) -> None:
        options = _build.BuildOptions.resolve(
            backend="cuda", precision="fp16", arch="sm_75")
        with self.assertRaises(_build.BuildError):
            _build._build_command(Path("tools/nanochat"), options)

    def test_cpu_command_has_no_arch_flag(self) -> None:
        options = _build.BuildOptions.resolve(backend="cpu", arch="sm_75")
        command = _build._build_command(Path("tools/nanochat"), options)
        self.assertIn("--define=backend=cpu", command)
        self.assertNotIn("--config=cuda", command)
        self.assertNotIn("--@rules_cuda//cuda:archs=sm_75", command)

    def test_no_arch_leaves_the_choice_to_bazel(self) -> None:
        options = _build.BuildOptions.resolve(backend="cuda", arch="")
        command = _build._build_command(Path("tools/nanochat"), options)
        self.assertFalse(
            [part for part in command if part.startswith("--@rules_cuda")])

    def test_the_leg_triple_and_never_a_named_config(self) -> None:
        """The helper emits the explicit triple, not ``--config=hopper``.

        Row 1 of ``docs/post-training.md`` adds the ``hopper`` name for
        a hand run only; the H100 leg of the Modal app keeps the triple of
        section 7, so a GPU build and its report name the same three flags. A
        helper that started emitting a named config would inherit whatever that
        stanza sets, which is how the simulator config got into a hardware run
        once already (section 3, trap 1).
        """
        options = _build.BuildOptions.resolve(backend="cuda",
                                              precision="bf16",
                                              arch="sm_90")
        command = _build._build_command(Path("tools/nanochat"), options)
        self.assertIn("--config=cuda", command)
        self.assertIn("--define=precision=bf16", command)
        self.assertIn("--@rules_cuda//cuda:archs=sm_90", command)
        for forbidden in ("--config=hopper", "--config=sim"):
            self.assertNotIn(forbidden, command)
        self.assertEqual(
            [part for part in command if part.startswith("--config=")],
            ["--config=cuda"],
            f"the helper named a config of .bazelrc: {command}")


class TestCommandTest(unittest.TestCase):
    """The selection flags of ``test``: a device profile, or a named suite."""

    def test_no_argument_runs_everything_or_the_host_set(self) -> None:
        from nanochat_cpp import cli

        argv = cli._test_argv([])
        # A host with the toolkit walks every target; a host without it states
        # the root host suite, because `//...` cannot be analyzed there: it
        # names the device packages, whose targets need the vendor headers.
        expected = "//..." if shutil.which("nvcc") else "//:host_tests"
        self.assertEqual(argv[:2], ["test", expected])
        self.assertIn("--test_tag_filters=-gpu", argv)

    def test_a_cuda_config_keeps_the_whole_tree(self) -> None:
        # A caller who states a device build states that the toolkit is there,
        # so the absent-toolkit fallback does not apply.
        from nanochat_cpp import cli

        argv = cli._test_argv(["--config=cuda"])
        self.assertEqual(argv[:2], ["test", "//..."])

    def test_profile_selects_the_engine_and_the_variable(self) -> None:
        from nanochat_cpp import cli

        argv = cli._test_argv(["--profile=h100"])
        # The interposition suites preload the interposer over a binary `nvcc`
        # built, so a host without the toolkit states the rest of the tier.
        expected = "//tests:sim_all" if shutil.which("nvcc") \
            else "//tests:sim_host"
        self.assertIn(expected, argv)
        self.assertIn("--config=sim", argv)
        self.assertIn("--test_env=NANOCHAT_PROFILE=h100", argv)

    def test_a_profile_without_the_toolkit_skips_the_device_compile(self) -> None:
        """The device packages need the vendor headers at analysis."""
        from nanochat_cpp import cli

        with mock.patch.object(cli.shutil, "which", return_value=None):
            self.assertIsNone(cli._device_compile_argv(["--profile=h100"]))
            self.assertIn("//tests:sim_host", cli._test_argv(["--profile=h100"]))

    def test_a_profile_with_the_toolkit_states_the_compile(self) -> None:
        from nanochat_cpp import cli

        with mock.patch.object(cli.shutil, "which", return_value="/bin/nvcc"):
            argv = cli._device_compile_argv(["--profile=h100"])
            self.assertIsNotNone(argv)
            self.assertEqual(argv[0], "build")
            self.assertIn("//tests:sim_all", cli._test_argv(["--profile=h100"]))

    def test_suite_selects_its_target(self) -> None:
        from nanochat_cpp import cli

        argv = cli._test_argv(["--suite=correctness"])
        self.assertIn("//tests:sim_correctness", argv)
        self.assertIn("--config=sim", argv)

    def test_profile_keeps_an_explicit_target(self) -> None:
        from nanochat_cpp import cli

        argv = cli._test_argv(["--profile", "h100", "//tests:sim_api"])
        self.assertIn("//tests:sim_api", argv)
        self.assertNotIn("//tests:sim_all", argv)
        self.assertIn("--test_env=NANOCHAT_PROFILE=h100", argv)

    def test_unknown_device_is_a_failure(self) -> None:
        from nanochat_cpp import cli

        with self.assertRaises(cli.Failure):
            cli._test_argv(["--profile=nope"])

    def test_profile_and_gpu_is_a_failure(self) -> None:
        from nanochat_cpp import cli

        with self.assertRaises(cli.Failure):
            cli._test_argv(["--gpu", "--profile=h100"])

    def test_profile_and_cuda_backend_is_a_failure(self) -> None:
        from nanochat_cpp import cli

        with self.assertRaises(cli.Failure):
            cli._test_argv(["--profile=h100", "--config=cuda"])

    def test_no_compile_skips_the_device_step(self) -> None:
        from nanochat_cpp import cli

        self.assertIsNone(cli._device_compile_argv(
            ["--profile=h100", "--no-compile"]))
        argv = cli._test_argv(["--profile=h100", "--no-compile"])
        self.assertNotIn("--no-compile", argv)

    def test_profile_keeps_another_config_and_adds_the_engine(self) -> None:
        from nanochat_cpp import cli

        argv = cli._test_argv(["--profile=h100", "--config=bf16"])
        self.assertIn("--config=bf16", argv)
        self.assertEqual(argv.count("--config=sim"), 1)


class BazelCacheCommandTest(unittest.TestCase):
    """The cache seam: one variable, a directory or a URL.

    The flags reach the command, so a host that sets the variable builds
    incrementally and a host that does not builds as it did. The directory form
    is the one Colab and a workstation use; the URL form is the only one an
    image build can reach, because a Modal Volume never attaches to an image.
    """

    def command(self, **kwargs) -> list:
        options = _build.BuildOptions.resolve(
            backend="cuda", precision="bf16", arch="sm_90", **kwargs)
        return _build._build_command(Path("tools/nanochat"), options)

    def test_no_cache_adds_no_flag(self) -> None:
        command = self.command(bazel_cache="")
        self.assertFalse([part for part in command
                          if "cache" in part and part.startswith("--")])

    def test_a_directory_holds_both_caches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            command = self.command(bazel_cache=directory)
            disk = Path(directory) / "disk"
            repository = Path(directory) / "repo"
            self.assertIn(f"--disk_cache={disk}", command)
            self.assertIn(f"--repository_cache={repository}", command)
            self.assertTrue(disk.is_dir())
            self.assertTrue(repository.is_dir())

    def test_a_directory_is_bounded(self) -> None:
        # A cache with no bound fills the disk of a long session, and the
        # failure arrives as a full disk in the middle of a build.
        with tempfile.TemporaryDirectory() as directory:
            command = self.command(bazel_cache=directory)
            self.assertIn(
                f"--experimental_disk_cache_gc_max_size="
                f"{_build.DISK_CACHE_MAX_SIZE}", command)
            self.assertIn(
                f"--experimental_disk_cache_gc_max_age="
                f"{_build.DISK_CACHE_MAX_AGE}", command)

    def test_a_url_is_a_remote_cache(self) -> None:
        command = self.command(bazel_cache="https://cache.example/ac")
        self.assertIn("--remote_cache=https://cache.example/ac", command)
        self.assertIn("--remote_upload_local_results", command)
        self.assertFalse([part for part in command
                          if part.startswith("--disk_cache=")])

    def test_an_unwritable_cache_names_the_variable(self) -> None:
        # The failure must name the variable: a cache that silently disappears
        # turns a one minute build into a ten minute build with no message. A
        # file at the path is the portable way to make the directory fail.
        with tempfile.TemporaryDirectory() as directory:
            blocker = Path(directory) / "not-a-directory"
            blocker.write_text("", encoding="utf-8")
            with self.assertRaises(_build.BuildError) as caught:
                self.command(bazel_cache=str(blocker))
            self.assertIn(_build.CACHE_ENV, str(caught.exception))

    def test_the_stage_build_carries_the_cache(self) -> None:
        # The Colab cell builds the library and the stage binary in one call, so
        # the cache has to reach `_stages_command` and not only the library.
        with tempfile.TemporaryDirectory() as directory:
            options = _build.BuildOptions.resolve(
                backend="cuda", precision="fp32", arch="sm_75",
                bazel_cache=directory)
            command = _build._stages_command(Path("tools/nanochat"), options)
            self.assertIn(f"--disk_cache={Path(directory) / 'disk'}", command)


class CommandLineCacheTest(unittest.TestCase):
    """``tools/nanochat build`` names the same cache the Python API does.

    The command forwards its arguments straight to Bazel, so without this the
    variable reached the API and the image and not a hand-run build.
    """

    def setUp(self) -> None:
        self.saved = os.environ.pop("NANOCHAT_CACHE", None)

    def tearDown(self) -> None:
        os.environ.pop("NANOCHAT_CACHE", None)
        if self.saved is not None:
            os.environ["NANOCHAT_CACHE"] = self.saved

    def test_the_command_line_build_carries_the_cache(self) -> None:
        from nanochat_cpp import cli

        with tempfile.TemporaryDirectory() as directory:
            os.environ["NANOCHAT_CACHE"] = directory
            argv = cli._build_argv(["//bindings:nanochat_shared"])
            disk = Path(directory) / "bazel" / "disk"
            self.assertTrue(disk.is_dir(), "the flag line creates the cache")
        self.assertEqual(argv[0], "build")
        self.assertIn("//bindings:nanochat_shared", argv)
        self.assertIn(f"--disk_cache={disk}", argv)
        self.assertIn(
            f"--repository_cache={Path(directory) / 'bazel' / 'repo'}", argv)

    def test_an_unset_variable_adds_no_flag(self) -> None:
        from nanochat_cpp import cli

        argv = cli._build_argv(["//bindings:nanochat_shared"])
        self.assertFalse([part for part in argv if "cache" in part], argv)

    def test_a_stated_cache_flag_wins(self) -> None:
        # The appended flags would otherwise be the last word on a cache the
        # caller named itself.
        from nanochat_cpp import cli

        os.environ["NANOCHAT_CACHE"] = "/from-the-environment"
        argv = cli._build_argv(["--disk_cache=/mine", "//x"])
        self.assertEqual(
            [part for part in argv if part.startswith("--disk_cache")],
            ["--disk_cache=/mine"])
        self.assertFalse([part for part in argv
                          if part.startswith("--repository_cache")], argv)

    def test_the_backend_selects_the_product_and_the_config(self) -> None:
        from nanochat_cpp import cli

        cases = (
            ([], "cpu", ["--config=cpu"]),
            (["--backend=cpu"], "cpu", ["--config=cpu"]),
            (["--backend", "cuda"], "cuda", ["--config=cuda"]),
            # The emulated backend answers as a host, so the simulator define
            # is part of using it: `--config=sim` compiles the pointwise floor
            # out, and a cudasim product without it refuses the first model
            # step.
            (["--backend=cudasim"], "cudasim",
             ["--config=cudasim", "--config=sim"]),
            (["--config=cuda"], "cuda", ["--config=cuda"]),
            (["--config=hopper"], "cuda", ["--config=hopper"]),
            (["--config=cudasim"], "cudasim",
             ["--config=cudasim", "--config=sim"]),
            (["--backend=cuda", "--config=hopper"], "cuda",
             ["--config=hopper"]),
        )
        for arguments, backend, configs in cases:
            with self.subTest(arguments=arguments):
                argv = cli._build_argv(arguments)
                self.assertEqual(
                    argv, ["build", *cli.PRODUCTS[backend], *configs])

    def test_a_cudasim_build_states_the_simulator_once(self) -> None:
        # A caller who states both keeps one of each, and the emulated backend
        # is never built without the define that makes it usable.
        from nanochat_cpp import cli

        for arguments in (["--backend=cudasim", "--config=sim"],
                          ["--config=cudasim", "--config=sim"],
                          ["--define=backend=cudasim", "--config=sim"]):
            with self.subTest(arguments=arguments):
                argv = cli._build_argv(arguments)
                self.assertEqual(argv.count("--config=sim"), 1, argv)

    def test_a_define_states_the_backend_and_no_config(self) -> None:
        # The CUDA config turns the optimization mode on, so the entry point
        # adds no config to a caller who states the backend himself.
        from nanochat_cpp import cli

        for arguments in (["--define=backend=cuda"],
                          ["--define", "backend=cuda"]):
            with self.subTest(arguments=arguments):
                self.assertEqual(
                    cli._build_argv(arguments),
                    ["build", *cli.CUDA_BUILD_TARGETS, *arguments])

    def test_all_keeps_the_workspace_build(self) -> None:
        from nanochat_cpp import cli

        self.assertEqual(cli._build_argv(["--all"]), ["build", "//..."])
        self.assertEqual(
            cli._build_argv(["--all", "--config=hopper"]),
            ["build", "//...", "--config=hopper"])

    def test_a_named_target_replaces_the_product(self) -> None:
        from nanochat_cpp import cli

        self.assertEqual(
            cli._build_argv(["--backend=cuda", "//x"]),
            ["build", "//x", "--config=cuda"])

    def test_the_backend_statements_must_agree(self) -> None:
        from nanochat_cpp import cli

        cases = (
            (["--backend=cpu", "--backend=cuda"], "one backend"),
            (["--backend=cpu", "--config=cuda"], "one backend"),
            (["--backend=cuda", "--config=cudasim"], "one backend"),
            (["--backend=cuda", "--define=backend=cpu"], "one backend"),
            (["--backend=metal"], "unknown backend"),
            (["--backend"], "needs a value"),
            (["--all", "//x"], "takes no target"),
            (["--all", "--backend=cuda"], "builds every backend"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(cli.Failure) as raised:
                    cli._build_argv(arguments)
                self.assertIn(message, str(raised.exception))


class BazelConfigTest(unittest.TestCase):
    """The device stanza, and the rule that composes a simulated build.

    ``--config=hopper`` is the hand-run build for a real Hopper GPU, so it must
    not turn the simulator on (``docs/post-training.md`` section 3 trap 1).
    ``--config=sim`` selects the reference engine and nothing else, so the two
    names compose into the simulated device build (``docs/build.md``, the build
    configurations). No stanza selects a collective: the native ring is the one
    implementation and it is the default.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.path = tree_file(".bazelrc")
        cls.text = cls.path.read_text(encoding="utf-8")
        cls.stanzas = bazelrc_stanzas(cls.text)

    def flags(self, name: str) -> list:
        """The flags of one named config, with a readable missing case."""
        self.assertIn(
            name, self.stanzas,
            f"{self.path} has no {name} stanza; it holds "
            f"{sorted(self.stanzas)}")
        return self.stanzas[name]

    def test_the_hopper_stanza_is_the_hand_run_build(self) -> None:
        """sm_90 at bf16 on the CUDA backend, and nothing of the simulator."""
        flags = self.flags("build:hopper")
        self.assertIn("--@rules_cuda//cuda:archs=sm_90", flags)
        self.assertIn("--define=precision=bf16", flags)
        self.assertIn("--define=backend=cuda", flags)
        for forbidden in ("--define=simulator=1", "--define=simulator_gate=1"):
            self.assertNotIn(
                forbidden, flags,
                f"the hopper stanza set {forbidden}, which belongs to the "
                f"simulator and not to a device build: {flags}")
        self.assertFalse(
            [flag for flag in flags if flag.startswith("--define=collective")],
            f"the hopper stanza selects a collective: {flags}")
        for flag in flags:
            self.assertNotIn(
                "simulator", flag,
                f"the hopper stanza mentions a simulator flag: {flag}")

    def test_the_workstation_keeps_its_action_pool(self) -> None:
        # The image build overrides both values on its own command line, so the
        # cap stays for the workstation, where several agent worktrees share
        # 12 vCPU and 7.7 GiB. Raising it here would multiply the pool by the
        # number of worktrees, which is the failure this file records.
        self.assertIn("build --jobs=4", self.text)
        self.assertIn("build --local_resources=memory=3072", self.text)

    def test_the_simulator_stanza_names_the_engine_and_no_device(self) -> None:
        """One define and one mode, so the stanza composes with any device.

        The mode is there because `sim` compiles device code: the symbol gate
        holds a device test binary in its runfiles, and nvcc's `fastbuild`
        feature states `-O0`, which conflicts with the shared `-O2` copts. The
        mode states one value to both compiler passes (`.bazelrc`).
        """
        self.assertEqual(
            ["--compilation_mode=opt", "--define=simulator=1"],
            self.flags("build:sim"))
        composed = sorted(self.flags("build:hopper") + self.flags("build:sim"))
        self.assertIn("--define=simulator=1", composed)
        self.assertIn("--define=backend=cuda", composed)
        self.assertIn("--@rules_cuda//cuda:archs=sm_90", composed)

    def test_no_stanza_selects_a_collective_or_a_profile(self) -> None:
        """The ring is the default, and a profile is a run-time name."""
        self.assertIn("build --define=collective=native", self.text)
        for name, flags in self.stanzas.items():
            for flag in flags:
                self.assertNotIn("collective", flag, f"{name} selects: {flag}")
                self.assertNotIn("PROFILE", flag, f"{name} sets: {flag}")

    def test_the_alias_names_stay_gone(self) -> None:
        """`h100`, `h200`, and `native` named builds that another name already
        named, so the composition replaced them."""
        for name in ("build:h100", "build:h200", "build:native"):
            self.assertNotIn(name, self.stanzas)

class SearchOrderTest(unittest.TestCase):
    def _clear(self, *names: str) -> dict:
        previous = {name: os.environ.get(name) for name in names}
        for name in names:
            os.environ.pop(name, None)
        return previous

    def _restore(self, previous: dict) -> None:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_explicit_library_wins(self) -> None:
        names = ("NANOCHAT_CPP_LIB", "NANOCHAT_CACHE")
        previous = self._clear(*names)
        try:
            with tempfile.TemporaryDirectory() as directory:
                library = Path(directory) / _build.LIBRARY_NAME
                library.write_bytes(b"")
                os.environ["NANOCHAT_CPP_LIB"] = str(library)
                os.environ["NANOCHAT_CACHE"] = directory
                self.assertEqual(_build.ensure_library().resolve(),
                                 library.resolve())
        finally:
            self._restore(previous)

    def test_a_named_library_that_is_absent_raises(self) -> None:
        names = ("NANOCHAT_CPP_LIB", "NANOCHAT_CACHE")
        previous = self._clear(*names)
        try:
            with tempfile.TemporaryDirectory() as directory:
                os.environ["NANOCHAT_CACHE"] = directory
                os.environ["NANOCHAT_CPP_LIB"] = str(
                    Path(directory) / "absent.so")
                with self.assertRaises(_build.BuildError):
                    _build.ensure_library()
        finally:
            self._restore(previous)


class BackendTest(unittest.TestCase):
    def test_build_key_changes_with_the_backend(self) -> None:
        self.assertNotEqual(_build.build_key(backend_name="cpu"),
                            _build.build_key(backend_name="cuda"))

    def test_default_backend_is_the_environment(self) -> None:
        previous = os.environ.get("NANOCHAT_CPP_BACKEND")
        try:
            os.environ.pop("NANOCHAT_CPP_BACKEND", None)
            self.assertIsNone(_lib._wanted_backend(None))
            os.environ["NANOCHAT_CPP_BACKEND"] = "cuda"
            self.assertEqual(_lib._wanted_backend(None), "cuda")
        finally:
            if previous is None:
                os.environ.pop("NANOCHAT_CPP_BACKEND", None)
            else:
                os.environ["NANOCHAT_CPP_BACKEND"] = previous

    def test_device_requests_map_to_a_backend(self) -> None:
        self.assertEqual(_lib._wanted_backend("cpu"), "cpu")
        self.assertEqual(_lib._wanted_backend("cuda"), "cuda")
        self.assertEqual(_lib._wanted_backend("cuda:1"), "cuda")
        self.assertEqual(_lib._wanted_backend(2), "cuda")
        self.assertEqual(_lib._wanted_backend("0"), "cuda")
        with self.assertRaises(ValueError):
            _lib._wanted_backend("metal")


class StageBinaryTest(unittest.TestCase):
    """B6: one resolver finds the stage binary of the chain.

    One program runs every stage, so a stage name selects the environment
    override and the subcommand, and never a path. The order is the order of
    ``nanochat_cpp._lib`` and not the shorter list of ``docs/python.md``
    section 3.2: the environment override, the runfiles tree,
    ``bazel-bin/src/nanochat_cli``, the installed entry point of a future
    wheel, then an error that names the build command. Every case runs over a
    temporary tree, so nothing is built and no real runfiles tree is read.
    """

    NAMES = ("NANOCHAT_SFT_MAIN", "NANOCHAT_RL_WORKER", "RUNFILES_DIR",
             "RUNFILES_MANIFEST_FILE", "TEST_SRCDIR", "TEST_WORKSPACE")

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nanochat_stage_")
        self.root = Path(self.tmp.name)
        self.previous = {name: os.environ.get(name) for name in self.NAMES}
        for name in self.NAMES:
            os.environ.pop(name, None)
        # An empty runfiles root, so a case that does not build one sees a
        # miss and the next step of the order runs.
        self.runfiles = self.root / "runfiles"
        self.runfiles.mkdir()
        os.environ["RUNFILES_DIR"] = str(self.runfiles)

    def tearDown(self) -> None:
        for name, value in self.previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.tmp.cleanup()

    def _executable(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def test_the_stage_names_and_their_labels(self) -> None:
        self.assertEqual(_build.STAGE_NAMES, ("sft_main", "rl_worker"))
        self.assertEqual(_build.stage_override("sft_main"),
                         "NANOCHAT_SFT_MAIN")
        self.assertEqual(_build.stage_override("rl_worker"),
                         "NANOCHAT_RL_WORKER")
        # One binary serves every stage, so both stages name one label.
        self.assertEqual(_build.STAGE_COMMANDS,
                         {"sft_main": "sft", "rl_worker": "rl_worker"})
        self.assertEqual(_build.stage_target("sft_main"), "//src:nanochat_cli")
        self.assertEqual(_build.stage_target("rl_worker"), "//src:nanochat_cli")

    def test_the_stage_argv_pairs_the_program_with_its_subcommand(self) -> None:
        """A caller gets both words, so the two facades cannot disagree."""
        self._executable(self.root / "bazel-bin" / "src" / "nanochat_cli")
        self.assertEqual(
            _build.stage_argv("sft_main", root=self.root),
            [str(self.root / "bazel-bin" / "src" / "nanochat_cli"), "sft"])
        self.assertEqual(
            _build.stage_argv("rl_worker", root=self.root),
            [str(self.root / "bazel-bin" / "src" / "nanochat_cli"),
             "rl_worker"])

    def test_the_environment_override_wins(self) -> None:
        """The caller named the file, so it wins even when it is absent."""
        override = self.root / "named" / "sft_main"
        os.environ["NANOCHAT_SFT_MAIN"] = str(override)
        self._executable(self.runfiles / "src" / "nanochat_cli")
        self.assertEqual(_build.stage_binary("sft_main", root=self.root),
                         override)
        worker = self.root / "named" / "rl_worker"
        os.environ["NANOCHAT_RL_WORKER"] = str(worker)
        self.assertEqual(_build.stage_binary("rl_worker", root=self.root),
                         worker)

    def test_the_runfiles_tree_wins_over_the_development_tree(self) -> None:
        """A ``py_test`` or a ``bazel run`` finds the data dependency."""
        runfiles = self._executable(self.runfiles / "src" / "nanochat_cli")
        development = self._executable(self.root / "bazel-bin" / "src" /
                                       "nanochat_cli")
        self.assertNotEqual(runfiles, development)
        self.assertEqual(_build.stage_binary("sft_main", root=self.root),
                         runfiles)

    def test_a_runfiles_miss_falls_through_to_bazel_bin(self) -> None:
        development = self._executable(self.root / "bazel-bin" / "src" /
                                       "nanochat_cli")
        self.assertEqual(_build.stage_binary("rl_worker", root=self.root),
                         development)

    def test_the_wheel_entry_point_is_the_last_source(self) -> None:
        """A wheel install resolves ``nanochat_cli`` from ``PATH``."""
        bindir = self.root / "bin"
        installed = self._executable(bindir / "nanochat_cli")
        with mock.patch.dict(os.environ,
                             {"PATH": str(bindir)}):
            self.assertEqual(_build.stage_binary("rl_worker", root=self.root),
                             installed)

    def test_the_error_names_the_build_command(self) -> None:
        """A tree with no build fails with one line a reader can paste."""
        with mock.patch.dict(os.environ, {"PATH": str(self.root / "empty")}):
            with self.assertRaises(_build.BuildError) as caught:
                _build.stage_binary("sft_main", root=self.root)
        message = str(caught.exception)
        self.assertIn("NANOCHAT_SFT_MAIN is unset", message)
        self.assertIn("there is no runfiles entry", message)
        self.assertIn(str(self.root / "bazel-bin" / "src" / "nanochat_cli"),
                      message)
        self.assertIn("nanochat_cli is not on PATH", message)
        self.assertIn("build it with:", message)
        for part in ("build", "//bindings:nanochat_shared", "//src:nanochat_cli"):
            self.assertIn(part, message)


class BuildStagesTest(unittest.TestCase):
    """B6: one ``tools/nanochat build`` line builds the library and the stage
    binary.

    ``_build_command`` stays the one home of the command line, so this class
    checks that :func:`nanochat_cpp._build.build_stages` adds the stage target
    and nothing else, and that it reports both outputs.
    """

    NAMES = ("NANOCHAT_SFT_MAIN", "NANOCHAT_RL_WORKER", "RUNFILES_DIR",
             "RUNFILES_MANIFEST_FILE", "TEST_SRCDIR", "TEST_WORKSPACE")

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nanochat_stages_")
        self.root = Path(self.tmp.name)
        self.previous = {name: os.environ.get(name) for name in self.NAMES}
        for name in self.NAMES:
            os.environ.pop(name, None)
        empty = self.root / "runfiles"
        empty.mkdir()
        os.environ["RUNFILES_DIR"] = str(empty)
        self.log = self.root / "build.log"
        os.environ["FAKE_BUILD_LOG"] = str(self.log)
        entry = self.root / "tools" / "nanochat"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text(FAKE_ENTRY.format(python=sys.executable,
                                          library=_build.LIBRARY_NAME),
                         encoding="utf-8")
        entry.chmod(entry.stat().st_mode | stat.S_IEXEC)
        self.options = _build.BuildOptions.resolve(backend="cpu",
                                                   precision="fp32")

    def tearDown(self) -> None:
        for name, value in self.previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.tmp.cleanup()

    def test_one_build_line_names_the_library_and_the_stage(self) -> None:
        library, stage = _build.build_stages(self.options, root=self.root)
        self.assertEqual(library, self.root / "bazel-bin" / "bindings" /
                         _build.LIBRARY_NAME)
        self.assertEqual(stage, self.root / "bazel-bin" / "src" /
                         "nanochat_cli")
        lines = self.log.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1, "the builder ran more than one build")
        argv = json.loads(lines[0])
        self.assertEqual(argv[0], "build")
        for target in ("//bindings:nanochat_shared", "//src:nanochat_cli"):
            self.assertIn(target, argv)
        self.assertIn("--define=backend=cpu", argv)
        self.assertIn("--define=precision=fp32", argv)

    def test_a_failed_build_names_the_command(self) -> None:
        os.environ["FAKE_BUILD_STATUS"] = "3"
        try:
            with self.assertRaises(_build.BuildError) as caught:
                _build.build_stages(self.options, root=self.root)
        finally:
            os.environ.pop("FAKE_BUILD_STATUS", None)
        message = str(caught.exception)
        self.assertIn("the stage build failed (3)", message)
        self.assertIn("//src:nanochat_cli", message)
        self.assertIn("the fake build failed", message)

    def test_a_tree_without_the_entry_point_raises(self) -> None:
        (self.root / "tools" / "nanochat").unlink()
        with self.assertRaises(_build.BuildError) as caught:
            _build.build_stages(self.options, root=self.root)
        self.assertIn("cannot build the stage executables",
                      str(caught.exception))
        self.assertFalse(self.log.exists(), "the builder ran a command")


if __name__ == "__main__":
    unittest.main()
