"""T0: the RL bridge renders prompts, speaks the pipe protocol, and reports.

Hermetic: a fake tokenizer, a fake task, and an executable Python stand-in for
the worker replace the C++ library, so the test needs no shared library, no
Bazel, and no GPU. It checks the renderer, the advantage, the worker argv, the
direct start, and the ``tools/nanochat train`` start. The two load-path cases
pin the B3 split of ``docs/post-training.md``: ``warm_start`` is the worker's
``--checkpoint`` load flag and ``checkpoint`` is the save target, so a save path
never becomes a load path. See ``docs/post-training.md`` sections 3 and 4 and
``docs/post-training.md`` section 5.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from nanochat_cpp import _entry, rl, toolchain
from nanochat_cpp.api import Config

# A stand-in for the persistent worker. It speaks the protocol of
# `src/harness/rl_worker.h`, records every request it receives, and records its own
# argument list so a case can pin the load flag the bridge passes it.
FAKE_WORKER = '''#!{python}
import json
import os
import sys

log_path = os.environ.get("FAKE_WORKER_LOG")
log = open(log_path, "a", encoding="utf-8") if log_path else None
argv_path = os.environ.get("FAKE_WORKER_ARGV")
if argv_path:
    with open(argv_path, "w", encoding="utf-8") as handle:
        json.dump(sys.argv[1:], handle)


def emit(line):
    sys.stdout.write(line + "\\n")
    sys.stdout.flush()


def record(line):
    if log is not None:
        log.write(line + "\\n")
        log.flush()


step = 0
stream = None
for raw in sys.stdin:
    line = raw.rstrip("\\n")
    record(line)
    parts = line.split(" ")
    kind = parts[0]
    fields = {{}}
    for token in parts[1:]:
        key, _, value = token.partition("=")
        fields[key] = value
    if kind == "rollout":
        num_prompts = int(fields["num_prompts"])
        prompt_len = int(fields["prompt_len"])
        num_samples = int(fields["num_samples"])
        prompts = [int(value) for value in fields["prompts"].split(",")]
        lengths, masks, tokens = [], [], []
        rows = num_prompts * num_samples
        for row in range(rows):
            start = (row // num_samples) * prompt_len
            prompt = prompts[start:start + prompt_len]
            generated = [7, 8] if row % 2 == 0 else [9]
            lengths.append(prompt_len + len(generated))
            masks.extend([0] * prompt_len + [1] * len(generated))
            tokens.extend(prompt + generated)
        emit("rollout ok=1 num_prompts=%d num_samples=%d rows=%d lengths=%s "
             "masks=%s tokens=%s" % (
                 num_prompts, num_samples, rows,
                 ",".join(str(value) for value in lengths),
                 ",".join(str(value) for value in masks),
                 ",".join(str(value) for value in tokens)))
    elif kind == "stream_begin":
        num_prompts = int(fields["num_prompts"])
        prompt_len = int(fields["prompt_len"])
        num_samples = int(fields["num_samples"])
        max_tokens = int(fields["max_tokens"])
        prompts = [int(value) for value in fields["prompts"].split(",")]
        rows = []
        for row in range(num_prompts * num_samples):
            start = (row // num_samples) * prompt_len
            prompt = prompts[start:start + prompt_len]
            forced_tokens = os.environ.get("FAKE_WORKER_GENERATED")
            if forced_tokens:
                generated = [int(value) for value in forced_tokens.split(",")]
            else:
                generated = [7, 8] if row % 2 == 0 else [9]
            rows.append({{"prompt": prompt, "generated": generated, "pos": 0,
                          "emitted": 0, "active": True}})
        stream = {{"rows": rows, "max_tokens": max_tokens}}
        emit("stream_begin ok=1 rows=%d" % len(rows))
    elif kind == "stream_step":
        if stream is None:
            emit("stream_step ok=0 error=no_stream")
            continue
        forced = [-1] * len(stream["rows"])
        if "forced" in fields and fields["forced"]:
            forced = [int(value) for value in fields["forced"].split(",")]
        tokens, masks, active = [], [], 0
        for row, value in zip(stream["rows"], forced):
            if not row["active"]:
                tokens.append(-1)
                masks.append(0)
                continue
            if value >= 0:
                token = value
                mask = 0
            elif row["pos"] < len(row["generated"]):
                token = row["generated"][row["pos"]]
                row["pos"] += 1
                mask = 1
            else:
                row["active"] = False
                tokens.append(-1)
                masks.append(0)
                continue
            row["emitted"] += 1
            if row["emitted"] >= stream["max_tokens"]:
                row["active"] = False
            tokens.append(token)
            masks.append(mask)
            if row["active"]:
                active += 1
        emit("stream_step ok=1 active=%d tokens=%s masks=%s" % (
            active,
            ",".join(str(value) for value in tokens),
            ",".join(str(value) for value in masks)))
    elif kind == "stream_end":
        stream = None
        emit("stream_end ok=1")
    elif kind == "advantage":
        step += 1
        targets = [int(value) for value in fields["targets"].split(",")]
        valid = sum(1 for value in targets if value != -1)
        emit("advantage ok=1 step=%d loss=%.9g grad_norm=%.9g valid_targets=%d"
             % (step, 0.5 * step, 1.5 * step, valid))
    elif kind == "save":
        with open(fields["path"], "w", encoding="utf-8") as handle:
            handle.write("checkpoint")
        emit("save ok=1")
    elif kind == "ping":
        emit("pong ok=1")
    elif kind == "quit":
        emit("quit ok=1")
        break
    else:
        emit(kind + " ok=0 error=unknown_message")
'''

# A stand-in for `tools/nanochat`: with a `--`, it execs the command after it;
# otherwise it echoes its argument list as JSON (the toolchain argv check).
FAKE_ENTRY = '''#!{python}
import json
import os
import sys

argv = sys.argv[1:]
if "--" in argv:
    index = argv.index("--")
    target = argv[index + 1]
    if os.path.isfile(target):
        os.execv(target, argv[index + 1:])
print(json.dumps(argv))
'''

CONVERSATION = {"messages": [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "answer"}]}


class _FakeTokenizer:
    """A stdlib-only stand-in for the ``NCTOKEN1`` tokenizer."""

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
        return [ord(char) for char in text]

    def decode(self, ids):
        table = {7: "a", 8: "b", 9: "c"}
        return "".join(table.get(int(value), chr(int(value)))
                       for value in ids)

    def encode_special(self, name):
        return self.special_tokens.get(name, -1)


class _Reply:
    """A task whose reward is 1.0 for the even rows and 0.0 for the odd rows."""

    def reward(self, conversation, completion):
        return 1.0 if completion == "ab" else 0.0

    def evaluate(self, conversation, completion):
        return self.reward(conversation, completion)


def _config() -> Config:
    return Config(num_layers=2, num_heads=2, num_kv_heads=1, hidden_dim=32,
                  seq_len=16, vocab_size=64, padded_vocab_size=64,
                  window_pattern="SL")


class RlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nanochat_rl_")
        root = Path(self.tmp.name)
        self.worker = root / "fake_worker"
        self.worker.write_text(FAKE_WORKER.format(python=sys.executable),
                               encoding="utf-8")
        self.worker.chmod(0o755)
        self.entry = root / "fake-nanochat"
        self.entry.write_text(FAKE_ENTRY.format(python=sys.executable),
                              encoding="utf-8")
        self.entry.chmod(0o755)
        self.log = root / "protocol.log"
        self.env = dict(os.environ)
        self.env["NANOCHAT_SANDBOX_BACKEND"] = "none"
        self.env["NANOCHAT_RL_WORKER"] = str(self.worker)
        self.env["FAKE_WORKER_LOG"] = str(self.log)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _toolchain(self, env=None):
        return toolchain.Toolchain(entry=self.entry, repo_root=self.tmp.name,
                                   env=self.env if env is None else env)

    def _worker_argv(self, env: dict) -> list:
        """The argument list the fake worker was started with."""
        path = Path(env["FAKE_WORKER_ARGV"])
        self.assertTrue(path.is_file(), "the fake worker never started")
        return json.loads(path.read_text(encoding="utf-8"))

    def _requests(self, kind: str) -> list:
        """The recorded protocol requests of one kind, in order."""
        lines = self.log.read_text(encoding="utf-8").strip().splitlines()
        found = []
        for line in lines:
            parts = line.split(" ")
            if parts[0] != kind:
                continue
            found.append(
                dict(token.partition("=")[::2] for token in parts[1:]))
        return found

    def test_advantages(self) -> None:
        self.assertEqual(rl.advantages([1.0, 0.0]), [0.5, -0.5])
        self.assertEqual(rl.advantages([2.0]), [0.0])
        self.assertEqual(rl.advantages([]), [])
        self.assertAlmostEqual(sum(rl.advantages([0.2, 0.4, 1.0])), 0.0)

    def test_advantage_batch_shifts_targets_to_sampled_tokens(self) -> None:
        """A target at p is the sampled token at p + 1 (the next-token rule).

        The first sampled token is the target at ``prompt_len - 1``. Prompt
        positions, forced tool outputs, padding, and the final position stay
        ``-1`` with weight zero.
        """
        rows = [[10, 20, 30, 40, 50], [10, 20, 30, 60]]
        masks = [[0, 0, 0, 1, 1], [0, 0, 0, 1]]
        tokens, targets, weights, seq = rl._advantage_batch(
            rows, masks, [0.75, -0.75])
        self.assertEqual(seq, 5)
        self.assertEqual(tokens, [10, 20, 30, 40, 50, 10, 20, 30, 60, 0])
        self.assertEqual(targets, [-1, -1, 40, 50, -1, -1, -1, 60, -1, -1])
        self.assertEqual(weights, [0.0, 0.0, 0.75, 0.75, 0.0,
                                   0.0, 0.0, -0.75, 0.0, 0.0])

    def test_advantage_batch_ignores_forced_tool_outputs(self) -> None:
        """A mask zero in the middle is an ignored target, not a skipped step.

        The sampled token after a forced output is still the target one
        position before it, and the forced token itself carries no target.
        """
        rows = [[10, 20, 30, 40, 50, 60]]
        masks = [[0, 0, 0, 1, 0, 1]]
        tokens, targets, weights, _ = rl._advantage_batch(
            rows, masks, [0.5])
        self.assertEqual(tokens, rows[0])
        self.assertEqual(targets, [-1, -1, 40, -1, 60, -1])
        self.assertEqual(weights, [0.0, 0.0, 0.5, 0.0, 0.5, 0.0])

    def test_render_prompts_drops_the_reference_answer(self) -> None:
        prompts = rl.render_prompts([CONVERSATION], _FakeTokenizer())
        self.assertEqual(len(prompts), 1)
        ids = prompts[0]
        self.assertEqual(ids[0], 1)  # <|bos|>
        self.assertEqual(ids[-1], 4)  # <|assistant_start|>
        self.assertNotIn(5, ids)  # the assistant answer is dropped

    def test_render_prompts_appends_the_marker(self) -> None:
        prompt = {"messages": [{"role": "user", "content": "hi"}]}
        ids = rl.render_prompts([prompt], _FakeTokenizer())[0]
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[-1], 4)

    def test_worker_argv(self) -> None:
        argv = rl.worker_argv("/worker", _config(), "base.nchkpt01")
        self.assertEqual(argv[0], "/worker")
        self.assertEqual(argv[argv.index("--layers") + 1], "2")
        self.assertEqual(argv[argv.index("--heads") + 1], "2")
        self.assertEqual(argv[argv.index("--kv-heads") + 1], "1")
        self.assertEqual(argv[argv.index("--hidden") + 1], "32")
        self.assertEqual(argv[argv.index("--seq") + 1], "16")
        self.assertEqual(argv[argv.index("--padded-vocab") + 1], "64")
        self.assertEqual(argv[argv.index("--window-pattern") + 1], "SL")
        self.assertEqual(argv[argv.index("--checkpoint") + 1],
                         "base.nchkpt01")
        # No load path means no --checkpoint flag.
        self.assertNotIn("--checkpoint", rl.worker_argv("/worker", _config()))

    def test_run_direct_start(self) -> None:
        checkpoint = Path(self.tmp.name) / "out.nchkpt01"
        report = rl.run(
            _Reply(), [CONVERSATION, CONVERSATION], num_samples=2, steps=2,
            checkpoint=str(checkpoint), checkpoint_interval=1,
            config=_config(), tokenizer=_FakeTokenizer(), worker=self.worker,
            env=self.env, seed=0)
        self.assertEqual(report.steps, 2)
        self.assertEqual(report.num_prompts, 2)
        self.assertEqual(report.num_samples, 2)
        self.assertEqual(report.losses, (0.5, 1.0))
        self.assertEqual(report.grad_norms, (1.5, 3.0))
        self.assertEqual(report.mean_rewards, (0.5, 0.5))
        self.assertEqual(report.loss, 1.0)
        self.assertEqual(report.grad_norm, 3.0)
        self.assertTrue(checkpoint.is_file())

    def test_warm_start_reaches_the_worker_as_the_load_flag(self) -> None:
        """``warm_start`` loads and ``checkpoint`` saves, two different paths.

        The worker's load flag is ``--checkpoint``, so the warm start travels
        there while the save target stays the bridge's own ``checkpoint``. The
        save message names the save path, so a stage that warm starts from its
        parent keeps the parent intact (docs/post-training.md B3).
        """
        warm = Path(self.tmp.name) / "sft.nchkpt01"
        warm.write_text("sft", encoding="utf-8")
        checkpoint = Path(self.tmp.name) / "rl.nchkpt01"
        env = dict(self.env)
        env["FAKE_WORKER_ARGV"] = str(Path(self.tmp.name) / "worker.argv")
        report = rl.run(
            _Reply(), [CONVERSATION], num_samples=2, steps=1,
            checkpoint=str(checkpoint), warm_start=str(warm),
            config=_config(), tokenizer=_FakeTokenizer(), worker=self.worker,
            env=env, seed=0)
        argv = self._worker_argv(env)
        self.assertEqual(argv[argv.index("--checkpoint") + 1], str(warm))
        self.assertEqual(argv.count("--checkpoint"), 1)
        self.assertNotIn(str(checkpoint), argv)
        saves = self._requests("save")
        self.assertTrue(saves, "the worker was never asked to save")
        self.assertEqual(saves[-1]["path"], str(checkpoint))
        self.assertEqual(report.checkpoint, str(checkpoint))
        self.assertTrue(checkpoint.is_file())

    def test_checkpoint_alone_sends_no_load_flag(self) -> None:
        """A save path never becomes a load path (B3, the removed derivation).

        The save target exists before the run, which is exactly the case the
        legacy derivation keyed on: it turned an existing ``checkpoint`` into
        the load path. The worker must get no load flag at all.
        """
        checkpoint = Path(self.tmp.name) / "rl.nchkpt01"
        checkpoint.write_text("stale", encoding="utf-8")
        env = dict(self.env)
        env["FAKE_WORKER_ARGV"] = str(Path(self.tmp.name) / "worker.argv")
        rl.run(_Reply(), [CONVERSATION], num_samples=2, steps=1,
               checkpoint=str(checkpoint), config=_config(),
               tokenizer=_FakeTokenizer(), worker=self.worker, env=env,
               seed=0)
        argv = self._worker_argv(env)
        self.assertNotIn("--checkpoint", argv)
        self.assertEqual(
            [request["path"] for request in self._requests("save")],
            [str(checkpoint)])

    def test_run_through_tools_nanochat(self) -> None:
        # Not the `none` backend: the bridge runs `tools/nanochat train --`.
        env = dict(self.env)
        env.pop("NANOCHAT_SANDBOX_BACKEND", None)
        report = rl.run(
            _Reply(), [CONVERSATION], num_samples=2, steps=1,
            config=_config(), tokenizer=_FakeTokenizer(), worker=self.worker,
            toolchain=self._toolchain(), env=env, seed=0)
        self.assertEqual(report.losses, (0.5,))
        self.assertEqual(report.grad_norms, (1.5,))

    def test_pipe_protocol_requests(self) -> None:
        rl.run(_Reply(), [CONVERSATION, CONVERSATION], num_samples=2, steps=1,
               config=_config(), tokenizer=_FakeTokenizer(), worker=self.worker,
               env=self.env, seed=0, tool_forcing=False)
        lines = self.log.read_text(encoding="utf-8").strip().splitlines()
        kinds = [line.split(" ")[0] for line in lines]
        self.assertEqual(kinds[:2], ["rollout", "advantage"])
        self.assertIn("quit", kinds)
        rollout = dict(
            token.partition("=")[::2] for token in lines[0].split(" ")[1:])
        self.assertEqual(rollout["num_prompts"], "2")
        self.assertEqual(rollout["num_samples"], "2")
        self.assertEqual(rollout["max_tokens"], "256")
        self.assertEqual(rollout["stop_id"], "5")
        self.assertEqual(rollout["stop_ids"], "5,5")
        advantage = dict(
            token.partition("=")[::2] for token in lines[1].split(" ")[1:])
        self.assertEqual(advantage["batch"], "4")
        self.assertEqual(advantage["seq"], "8")
        self.assertEqual(advantage["num_passes"], "1")
        self.assertEqual(advantage["examples_per_rank"], "2")
        targets = [int(value) for value in advantage["targets"].split(",")]
        # The even rows sample two ids and the odd rows one, for two prompts.
        self.assertEqual(sum(1 for value in targets if value != -1), 6)
        weights = [float(value) for value in advantage["advantages"].split(",")]
        self.assertEqual(weights.count(0.5), 4)
        self.assertEqual(weights.count(-0.5), 2)
        self.assertEqual(weights.count(0.0), len(weights) - 6)

    def test_stream_protocol_and_tool_forcing(self) -> None:
        env = dict(self.env)
        env["FAKE_WORKER_GENERATED"] = "6,49,43,49,7"
        report = rl.run(
            _Reply(), [CONVERSATION], num_samples=1, steps=1,
            config=_config(), tokenizer=_FakeTokenizer(), worker=self.worker,
            env=env, seed=0)
        self.assertEqual(report.steps, 1)
        lines = self.log.read_text(encoding="utf-8").strip().splitlines()
        kinds = [line.split(" ")[0] for line in lines]
        self.assertEqual(kinds[0], "stream_begin")
        self.assertIn("stream_step", kinds)
        self.assertIn("stream_end", kinds)
        forced_requests = [line for line in lines
                           if line.startswith("stream_step ")]
        forced_values = [line.split("forced=")[1].split()[0]
                         for line in forced_requests]
        self.assertIn("8", forced_values)
        self.assertIn("50", forced_values)
        self.assertIn("9", forced_values)
        self.assertLess(forced_values.index("8"), forced_values.index("50"))
        self.assertLess(forced_values.index("50"), forced_values.index("9"))

    def test_run_rejects_empty_prompts(self) -> None:
        with self.assertRaises(rl.RlError):
            rl.run(_Reply(), [], steps=1, tokenizer=_FakeTokenizer(),
                   worker=self.worker, env=self.env)

    def test_run_rejects_bad_shapes(self) -> None:
        with self.assertRaises(rl.RlError):
            rl.run(_Reply(), [CONVERSATION], steps=0,
                   tokenizer=_FakeTokenizer(), worker=self.worker, env=self.env)
        with self.assertRaises(rl.RlError):
            rl.run(_Reply(), [CONVERSATION], num_samples=0,
                   tokenizer=_FakeTokenizer(), worker=self.worker, env=self.env)

    def test_entry_and_toolchain_alias(self) -> None:
        self.assertIn("rl", _entry.names())


if __name__ == "__main__":
    unittest.main()
