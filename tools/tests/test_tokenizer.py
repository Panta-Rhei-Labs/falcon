"""Run against the downloaded tokenizer and a release CLI when present."""

import json
import subprocess
import unittest
from pathlib import Path

from tokenizers import Tokenizer

CLI = Path("target/release/run")
MODEL = Path("data/gemma")


@unittest.skipUnless(
    CLI.exists() and (MODEL / "tokenizer.json").exists(),
    "needs release CLI and Gemma tokenizer",
)
class Tokenization(unittest.TestCase):
    def test_matches_original_text_wrapper(self):
        tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        stop = json.loads((MODEL / "generation_config.json").read_text())[
            "eos_token_id"
        ]
        for text in [
            "  Hello!  ",
            "one\ntwo",
            "Кеш и CUDA",
            "コードを生成",
            "9 * 8",
            "naïve café",
        ]:
            with self.subTest(text=text):
                rendered = f"<bos><|turn>user\n{text.strip()}<turn|>\n<|turn>model\n"
                ids = tok.encode(rendered, add_special_tokens=False).ids
                result = json.loads(
                    subprocess.check_output([CLI, "--tokenize-only", "-p", text])
                )
                self.assertEqual(result, {"ids": ids, "stop": stop})

    def test_rejects_invalid_request_before_loading_cuda(self):
        for prompt, limit in [("  ", 1), ("hi", 0), ("hi", 2048)]:
            result = subprocess.run(
                [CLI, "--tokenize-only", "-p", prompt, "--limit", str(limit)],
                check=False,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b"")
