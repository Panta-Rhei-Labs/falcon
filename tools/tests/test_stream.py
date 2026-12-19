"""Replay needs no GPU, checkpoint, network or saved experiments."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baselines.server import generate
from baselines.stream import load


class Response(list):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def events(*items):
    return Response([b"data: " + json.dumps(item).encode() + b"\n" for item in items])


class Streaming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompt = {"ids": [2, 3], "text": "hello", "sha256": "test"}

    def collect(self, response):
        with (
            patch("urllib.request.urlopen", return_value=response),
            patch("baselines.server.time.monotonic", side_effect=[10, 10.25, 11]),
        ):
            return generate(
                "http://127.0.0.1", "vllm", self.root, {}, fixed=self.prompt, limit=3
            )

    def test_preserves_batch_timestamps(self):
        row = self.collect(
            events(
                {
                    "choices": [
                        {"prompt_token_ids": [2, 3], "text": "a", "token_ids": [1]}
                    ]
                },
                {
                    "choices": [
                        {"text": "bc", "token_ids": [2, 3], "finish_reason": "length"}
                    ]
                },
            )
        )
        self.assertEqual(row["ttft_ms"], 250)
        self.assertEqual(row["elapsed_ms"], 1000)
        stream = load(self.root, "test", [2, 3], 3)
        self.assertEqual(stream.counts, [1, 3])
        self.assertEqual(stream.times, [0.25, 1.0])
        self.assertEqual(stream.text, ["a", "abc"])
        with self.assertRaisesRegex(ValueError, "Different prompt"):
            load(self.root, "test", [2, 4], 3)
        with self.assertRaisesRegex(ValueError, "Different prompt"):
            load(self.root, "test", [2, 3], 4)
        (self.root / "stream.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Invalid stream"):
            load(self.root, "test", [2, 3], 3)

    def test_rejects_wrong_prompt(self):
        with self.assertRaisesRegex(ValueError, "Prompt ID mismatch"):
            self.collect(events({"choices": [{"prompt_token_ids": [9]}]}))

    def test_incomplete_stream_is_not_a_fast_result(self):
        with self.assertRaisesRegex(ValueError, "Expected"):
            self.collect(
                events(
                    {
                        "choices": [
                            {"prompt_token_ids": [2, 3], "text": "a", "token_ids": [1]}
                        ]
                    }
                )
            )

    def test_server_error(self):
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.collect(events({"error": "failed"}))
