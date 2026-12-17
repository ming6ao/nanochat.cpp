"""The RL worker on the selected backend: bridge, checkpoint, and golden record.

This is the end-to-end RL gate for the emulation tier. The test drives the real
``nanochat_cli rl_worker`` (built with the selected backend) through
``nanochat_cpp.rl.run``. It is hermetic: a fake tokenizer supplies the chat
special ids, a deterministic reward scores the rollouts, and a temporary
checkpoint supplies the warm start.

Run it under the CPU reference and under ``--config=cudasim --config=sim``:
both legs compare against ``tests/data/rl_emulated_golden.json`` and check that
the worker saves and reloads an RL checkpoint at the next step number.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from nanochat_cpp import _build, api, checkpoint, rl

#: The model shape: the demo profile (head width 128, two layers).
CONFIG = api.Config(
    num_layers=2,
    num_heads=1,
    num_kv_heads=1,
    hidden_dim=128,
    seq_len=64,
    vocab_size=487,
    padded_vocab_size=512,
    window_pattern="L",
)

CONVERSATIONS = [
    {"messages": [
        {"role": "user", "content": "what is 2 + 2"},
        {"role": "assistant", "content": "the answer is #### 4"},
    ]},
    {"messages": [
        {"role": "user", "content": "what is 3 + 4"},
        {"role": "assistant", "content": "the answer is #### 7"},
    ]},
]


class _FakeTokenizer:
    """A small stdlib tokenizer with the chat special ids and a text map."""

    special_tokens = {
        "<|bos|>": 1,
        "<|user_start|>": 2,
        "<|user_end|>": 3,
        "<|assistant_start|>": 4,
        "<|assistant_end|>": 5,
        "<|python_start|>": 6,
        "<|python_end|>": 7,
        "<|output_start|>": 8,
        "<|output_end|>": 9,
    }

    def encode(self, text):
        return [10 + (ord(char) % 30) for char in str(text)]

    def decode(self, ids):
        return "".join(chr(33 + (int(value) % 90)) for value in ids)

    def encode_special(self, name):
        return self.special_tokens.get(name, -1)


class _Reward:
    """A deterministic graded reward over the decoded completion."""

    def reward(self, conversation, completion) -> float:
        if not completion:
            return 0.0
        score = sum(ord(ch) % 17 for ch in completion) / max(len(completion), 1)
        return min(1.0, score / 16.0)


def _golden_path() -> Path:
    env = os.environ.get("TEST_SRCDIR")
    workspace = os.environ.get("TEST_WORKSPACE", "_main")
    if env:
        candidate = Path(env) / workspace / "data" / "rl_emulated_golden.json"
        if candidate.is_file():
            return candidate
        candidate = Path(env) / "_main" / "data" / "rl_emulated_golden.json"
        if candidate.is_file():
            return candidate
    return Path(__file__).resolve().parents[2] / "tests" / "data" / "rl_emulated_golden.json"


def _close(got: float, want: float, *, rel: float = 5e-2, absolute: float = 1e-4) -> bool:
    return math.isfinite(got) and abs(got - want) <= absolute + rel * abs(want)


class RlEmulatedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nanochat_rl_emu_")
        self.root = Path(self.tmp.name)
        self.tokenizer = _FakeTokenizer()
        self.worker = _build.stage_binary("rl_worker")
        self.saved = {
            name: os.environ.get(name)
            for name in ("NANOCHAT_SANDBOX_BACKEND", "NANOCHAT_BASE_DIR",
                         "NANOCHAT_RL_WORKER")
        }
        os.environ["NANOCHAT_SANDBOX_BACKEND"] = "none"

    def tearDown(self) -> None:
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.tmp.cleanup()

    def _warm_checkpoint(self) -> Path:
        model = api.Model(CONFIG, seed=20241207)
        path = self.root / "warm.ckpt"
        model.save(str(path))
        return path

    def _run(self, *, warm: Path, target: Path, steps: int, seed: int):
        rewards: list[list[float]] = []

        def on_step(step: int, loss: float, grad_norm: float,
                    step_rewards: list[float]) -> None:
            rewards.append([float(value) for value in step_rewards])

        report = rl.run(
            _Reward(),
            CONVERSATIONS,
            num_samples=2,
            steps=steps,
            checkpoint=target,
            warm_start=warm,
            config=CONFIG,
            tokenizer=self.tokenizer,
            max_tokens=4,
            temperature=1.5,
            top_k=0,
            seed=seed,
            worker=self.worker,
            on_step=on_step,
        )
        return report, rewards

    def test_worker_matches_gpu_golden_and_checkpoints(self) -> None:
        warm = self._warm_checkpoint()
        target = self.root / "rl.ckpt"
        report, rewards = self._run(warm=warm, target=target, steps=2, seed=7)
        self.assertEqual(report.steps, 2)
        self.assertEqual(len(report.losses), 2)
        self.assertEqual(len(report.grad_norms), 2)
        self.assertEqual(len(report.mean_rewards), 2)
        self.assertEqual(len(rewards), 2)
        self.assertEqual(len(rewards[0]), 4)
        self.assertTrue(all(math.isfinite(value) for value in report.mean_rewards))
        self.assertTrue(all(math.isfinite(value) for value in report.losses))
        self.assertTrue(any(value != 0.0 for step in rewards for value in step))
        metadata = checkpoint.read_metadata(target)
        self.assertEqual(metadata["stage"], "rl")
        self.assertEqual(metadata["step"], 2)

        golden_path = _golden_path()
        if os.environ.get("RL_EMULATED_RECORD"):
            Path(os.environ["RL_EMULATED_RECORD"]).write_text(json.dumps({
                "losses": list(report.losses),
                "grad_norms": list(report.grad_norms),
                "mean_rewards": list(report.mean_rewards),
            }), encoding="utf-8")
        if golden_path.is_file() and not os.environ.get("RL_EMULATED_RECORD"):
            golden = json.loads(golden_path.read_text(encoding="utf-8"))
            for name, got, want in (
                ("losses", report.losses, golden["losses"]),
                ("grad_norms", report.grad_norms, golden["grad_norms"]),
                ("mean_rewards", report.mean_rewards, golden["mean_rewards"]),
            ):
                self.assertEqual(len(got), len(want), name)
                for index, (a, b) in enumerate(zip(got, want)):
                    self.assertTrue(_close(float(a), float(b)),
                                    f"{name}[{index}]: {a} vs {b}")

        # Resume from the saved RL checkpoint: the worker restores step 2 and
        # its next step is 3, with the checkpoint metadata naming that step.
        resumed = self.root / "resumed.ckpt"
        second, _ = self._run(warm=target, target=resumed, steps=1, seed=8)
        self.assertEqual(second.steps, 1)
        resumed_metadata = checkpoint.read_metadata(resumed)
        self.assertEqual(resumed_metadata["stage"], "rl")
        self.assertEqual(resumed_metadata["step"], 3)



    def test_worker_stream_accepts_a_forced_id(self) -> None:
        """The real worker writes a forced id with mask 0 through its cache."""
        warm = self._warm_checkpoint()
        argv = rl.worker_argv(self.worker, CONFIG, warm)
        env = dict(os.environ)
        env["NANOCHAT_SANDBOX_BACKEND"] = "none"
        process = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, env=env)
        client = rl._Worker(process)
        try:
            client.stream_begin([10, 20, 30], 3, 1, 1, 2, 0.0, 0, 1,
                                [-1], -1)
            reply = client.stream_step([7])
            self.assertEqual(reply["tokens"], "7")
            self.assertEqual(reply["masks"], "0")
            client.stream_end()
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
