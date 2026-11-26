"""The free-host session files, and the commands this module refuses.

The two files are text a session reads, so the test compares the text and runs
no subprocess. That is the whole reason this module is Python: the shell form
needed a syntax check and a sourced write to reach the same facts.
"""

import io
import unittest
from contextlib import redirect_stderr

import bootstrap


class HostFileTest(unittest.TestCase):
    def test_it_selects_no_cuda_architecture(self) -> None:
        text = bootstrap.host_file()
        self.assertNotIn("archs=", text)
        self.assertNotIn("sm_", text)

    def test_it_keeps_the_container_budget(self) -> None:
        text = bootstrap.host_file()
        self.assertIn("build --jobs=2", text)
        self.assertIn("build --local_resources=memory=2048", text)
        self.assertIn("startup --host_jvm_args=-Xmx1024m", text)


class EnvFileTest(unittest.TestCase):
    def test_it_selects_the_cpu_backend_and_a_declared_row(self) -> None:
        text = bootstrap.env_file({})
        self.assertIn('export NANOCHAT_CPP_BACKEND="cpu"', text)
        self.assertIn('export NANOCHAT_PROFILE="h100"', text)

    def test_it_names_no_architecture_and_no_toolkit(self) -> None:
        text = bootstrap.env_file({})
        self.assertNotIn("NANOCHAT_PRECISION", text)
        self.assertNotIn("CUDA_HOME", text)

    def test_it_keeps_the_keys_a_notebook_reads(self) -> None:
        for key in ("NANOCHAT_SANDBOX_BACKEND",
                    "NANOCHAT_TARGET", "NANOCHAT_CACHE"):
            self.assertIn(f"export {key}=", bootstrap.env_file({}))

    def test_an_exported_row_wins(self) -> None:
        text = bootstrap.env_file({"NANOCHAT_PROFILE": "cpu"})
        self.assertIn('export NANOCHAT_PROFILE="cpu"', text)


class ActionTest(unittest.TestCase):
    def test_github_refuses_without_a_repository(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(bootstrap.main(["github"]), 2)
        self.assertIn("NANOCHAT_REPO", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
