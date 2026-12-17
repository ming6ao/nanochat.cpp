"""The SFT driver on the selected backend: pack, warm start, and save.

The test runs the real ``nanochat_cli sft`` driver with the backend the build
selects. It packs one small shard with a fake tokenizer, warm starts from a
temporary parameter checkpoint, runs one iteration, and checks the saved
checkpoint metadata. ``--config=cudasim --config=sim`` is the emulation leg.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from nanochat_cpp import _build, api, checkpoint, sft

CONFIG = api.Config(
    num_layers=2,
    num_heads=1,
    num_kv_heads=1,
    hidden_dim=128,
    seq_len=32,
    vocab_size=487,
    padded_vocab_size=512,
    window_pattern="L",
)

CONVERSATIONS = [
    {"messages": [
        {"role": "user", "content": "2+2"},
        {"role": "assistant", "content": "4"},
    ]},
    {"messages": [
        {"role": "user", "content": "3+4"},
        {"role": "assistant", "content": "7"},
    ]},
]


class _FakeTokenizer:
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

    def get_bos_token_id(self):
        return self.special_tokens["<|bos|>"]


class SftEmulatedTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nanochat_sft_emu_")
        self.root = Path(self.tmp.name)
        self.saved = {
            name: os.environ.get(name)
            for name in ("NANOCHAT_SANDBOX_BACKEND", "NANOCHAT_BASE_DIR")
        }
        os.environ["NANOCHAT_SANDBOX_BACKEND"] = "none"

    def tearDown(self) -> None:
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.tmp.cleanup()

    def test_sft_driver_packs_and_saves(self) -> None:
        tokenizer = _FakeTokenizer()
        shard = self.root / "rows.nchsft"
        sft.pack(shard, CONVERSATIONS, tokenizer, CONFIG.seq_len)
        self.assertTrue(shard.is_file())
        warm = self.root / "warm.ckpt"
        api.Model(CONFIG, seed=7).save(str(warm))
        target = self.root / "sft.ckpt"
        status = sft.run(
            shard,
            target,
            warm_start=warm,
            config=CONFIG,
            binary=_build.stage_binary("sft_main"),
            num_iterations=1,
            batch=1,
            seq_len=CONFIG.seq_len,
            seed=7,
        )
        self.assertEqual(status, 0)
        metadata = checkpoint.read_metadata(target)
        self.assertEqual(metadata["stage"], "sft")
        self.assertEqual(metadata["step"], 1)
        self.assertNotEqual(warm.read_bytes(), target.read_bytes())


if __name__ == "__main__":
    unittest.main()
