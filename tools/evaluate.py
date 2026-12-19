"""Score all GSM8K test questions with the builds used in a timing run."""

import argparse
import json
import subprocess
from pathlib import Path

from baselines.server import generate, server
from benchmark import digest, freeze, read

TEST_SHA = "a28914f8a162a804876ced7208ad80ddbb4cf1ae36d7a4414d20f941adcee74f"


def evaluate(root: Path) -> None:
    prompts = Path("data/test.jsonl.prompts")
    if digest(prompts) != TEST_SHA:
        raise ValueError("Expected canonical GSM8K test prompts")
    frozen = read(root / "frozen.json")
    if freeze() != frozen:
        raise ValueError("Benchmark settings, data or binaries changed")
    questions = [json.loads(line) for line in prompts.read_text().splitlines()]
    files = []
    for name in ("vllm", "llama", "rust"):
        if digest("target/release/worker") != frozen["sha256"]["target/release/worker"]:
            raise ValueError("Worker changed during evaluation")
        folder = root / f"gsm8k-{name}"
        path = folder / "predictions.jsonl"
        files.append(path)
        if path.exists():
            continue
        with server(name, folder) as url:
            partial = folder / "predictions.partial"
            with partial.open("x") as output:
                for i, question in enumerate(questions):
                    dest = folder / str(i)
                    dest.mkdir()
                    row = generate(url, name, dest, {}, question=question)
                    print(json.dumps(row), file=output, flush=True)
                    if i % 50 == 0:
                        print(name, i + 1, len(questions), flush=True)
            partial.rename(path)
    scores = subprocess.check_output(
        ["target/release/ultrafast-eval", "score", "data/test.jsonl", *files]
    )
    (root / "score.json").write_bytes(scores)
    print(scores.decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    evaluate(parser.parse_args().comparison)
