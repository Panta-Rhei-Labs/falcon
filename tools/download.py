"""Fetch and verify the pinned Gemma checkpoints. Use --benchmark for GSM8K."""

import argparse
import hashlib
import subprocess
from pathlib import Path

TARGET = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
ASSISTANT = "8d0031ea8c2109e2b1e86bb9368a4539b537f80a"
DATASET = "3101c7d5072418e28b9008a6636bde82a006892c"

GEMMA = {
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
    "config.json": "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "model.safetensors": "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json": "91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}

ASSISTANT_FILES = {
    "config.json": "13cdf5418e5a89cf951717a953cd11cef4e5c2743c4767e9e5dd72802954f822",
    "generation_config.json": "8e58004dc0e2407b63410b190bb8470efbdcfeb71533f1770e09c20abe193a6f",
    "model.safetensors": "12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16",
    "tokenizer.json": "75a6583c1a418e2bbd79c60d95d28e0f5bf549ad3f2990b5bdb5238c6c2bf70c",
    "tokenizer_config.json": "089594a3924fcfd4cb1c596a7906fbf476193519e5198f780912eed02b177e42",
}

GSM8K = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}


def check(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path} failed SHA-256 verification. Expected {expected}, got {actual}."
        )


def fetch(root: Path, url: str, hashes: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in hashes.items():
        path = root / name
        if path.exists():
            check(path, expected)
        else:
            partial = root / (name + ".partial")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "4",
                    "--continue-at",
                    "-",
                    "--output",
                    partial,
                    f"{url}/{name}",
                ],
                check=True,
            )
            check(partial, expected)
            partial.rename(path)
        print(f"Verified {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    model = "https://huggingface.co/google/gemma-4-E4B-it"
    fetch(Path("data/gemma"), f"{model}/resolve/{TARGET}", GEMMA)
    fetch(
        Path("data/assistant"),
        f"{model}-assistant/resolve/{ASSISTANT}",
        ASSISTANT_FILES,
    )
    if args.benchmark:
        fetch(
            Path("data"),
            f"https://raw.githubusercontent.com/openai/grade-school-math/{DATASET}/grade_school_math/data",
            GSM8K,
        )


if __name__ == "__main__":
    main()
