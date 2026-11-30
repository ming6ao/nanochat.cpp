"""The environment table against the reads in the tree.

Two directions, because either one alone drifts. A read the table does not hold
is a variable a reader cannot find. A row nothing reads is a variable that
outlived its code.

The scan reads the tracked files as text. It looks for the four forms a read
takes: ``getenv``, ``environ[...]``, ``environ.get``, a shell expansion, and the
``--test_env=`` flag of a test action. A build define spelled
``NANOCHAT_PRECISION`` is a macro and not a variable, so the scan does not match
it.
"""

import re
import subprocess
import unittest
from pathlib import Path

import env_vars

ROOT = Path(__file__).resolve().parents[1]

#: The extensions a read can live in.
SCANNED = (".cc", ".h", ".cu", ".cuh", ".py", ".sh", ".bazel", ".bzl")

#: The four forms. A build define is not one of them.
READ = re.compile(
    r'(?:getenv|setenv|unsetenv)\(\s*"(NANOCHAT_[A-Z0-9_]+)"'
    r'|environ(?:\.get)?[\[(]\s*"(NANOCHAT_[A-Z0-9_]+)"'
    r'|\$\{?(NANOCHAT_[A-Z0-9_]+)'
    r'|--test_env=(NANOCHAT_[A-Z0-9_]+)'
    r'|"(NANOCHAT_[A-Z0-9_]+)"'
    r'|Env[A-Za-z]*\("(NANOCHAT_[A-Z0-9_]+)"'
)


def tracked_files():
    """The files the test declares as data, which are the files that read a
    variable today.

    A file that starts to read one joins this list with its first read, and the
    table with the name, so one change carries both.
    """
    import os
    runfiles = os.environ.get("TEST_SRCDIR")
    workspace = os.environ.get("TEST_WORKSPACE", "_main")
    if runfiles:
        root = Path(runfiles) / workspace
        return [path for path in root.rglob("*")
                if path.is_file() and path.name.endswith(SCANNED)
                and "bazel-" not in path.parts]
    listing = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True, check=True)
    return [ROOT / name for name in listing.stdout.split()
            if name.endswith(SCANNED)]


#: The names the scan finds that are not variables. A macro is an identifier the
#: C library exports or the build sets, and it appears as a string because a
#: wrapper table names it. None of them can be set by a session.
NOT_VARIABLES = (
    "NANOCHAT_CUDASIM",
    "NANOCHAT_PRECISION",
    "NANOCHAT_PRECISION_BF16",
    "NANOCHAT_PRECISION_FP32",
    "NANOCHAT_PRECISION_FP8",
    "NANOCHAT_SIMULATOR",
    "NANOCHAT_STATUS_ERROR",
    "NANOCHAT_STATUS_OK",
)


def reads() -> dict:
    """Every environment variable the tree reads, with the files that read it."""
    found = {}
    for path in tracked_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        for match in READ.finditer(text):
            name = next(group for group in match.groups() if group)
            found.setdefault(name, set()).add(path.name)
    return found


class TableTest(unittest.TestCase):
    def test_every_name_is_unique_and_prefixed(self):
        names = env_vars.NAMES
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertTrue(name.startswith("NANOCHAT_"), name)

    def test_every_row_states_an_axis_and_a_kind(self):
        for entry in env_vars.ENV_VARS:
            self.assertIn(entry.kind, ("setting", "harness", "knob"), entry.name)
            self.assertTrue(entry.axis, entry.name)
            self.assertTrue(entry.note, entry.name)


class ReadTest(unittest.TestCase):
    def test_every_read_is_in_the_table(self):
        # The direction that matters: a variable the tree reads and the table
        # does not name is one a reader cannot find.
        missing = sorted(set(reads()) - set(env_vars.NAMES)
                         - set(NOT_VARIABLES))
        self.assertEqual(missing, [], "add these to tools/env_vars.py")

    def test_every_row_is_read(self):
        # The other direction: a row nothing reads is a variable that outlived
        # its code.
        unread = sorted(set(env_vars.NAMES) - set(reads()))
        self.assertEqual(unread, [], "remove these from tools/env_vars.py")


if __name__ == "__main__":
    unittest.main()
