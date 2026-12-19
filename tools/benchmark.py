"""Run the six balanced permutations of the warm 512 + 128 workload."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from baselines.server import FLAGS, generate, server

ORDERS = ("vlr", "lrv", "rvl", "rlv", "lvr", "vrl")
ENGINES = {"v": "vllm", "l": "llama", "r": "rust"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def inputs():
    if (
        digest("data/trace.json")
        != "42e7bde81c61035c230a3384ad99b7a27c2c01d2fb18b32a714b31675ae520b4"
        or digest("data/warmup.json")
        != "7ed6199fe74403da818ce5a46ef5ad320644dc18439233bed922ec6e14d2f5e9"
    ):
        raise ValueError("Unexpected benchmark inputs")
    return [read("data/warmup.json"), *read("data/trace.json")]


def freeze():
    from importlib.metadata import version

    files = [
        "target/release/worker",
        "data/llama-bin/llama-server",
        "data/llama-bin/libllama.so",
        "data/llama-bin/libggml-cuda.so",
        "data/trace.json",
        "data/warmup.json",
        "data/gemma/model.safetensors",
        "data/assistant/model.safetensors",
        "data/gemma-bf16.gguf",
        "data/assistant-bf16.gguf",
        "data/gemma/tokenizer.json",
        "data/gemma/generation_config.json",
        "data/gemma/chat_template.jinja",
        "tools/baselines/server.py",
        "tools/baselines/adapter.py",
        "tools/benchmark.py",
    ]
    return {
        "flags": FLAGS,
        "vllm": version("vllm"),
        "sha256": {f: digest(f) for f in files},
    }


def run(root):
    prompts = inputs()
    root.mkdir(parents=True, exist_ok=True)
    identity = freeze()
    frozen = root / "frozen.json"
    if frozen.exists():
        if read(frozen) != identity:
            raise ValueError("Use a fresh directory for a different build or settings")
    else:
        if any(root.iterdir()):
            raise ValueError("Expected an empty directory")
        frozen.write_text(json.dumps(identity, indent=2))
    blocks = []
    for i, key in enumerate("".join(ORDERS), 1):
        name = ENGINES[key]
        folder = root / f"{i:02}-{name}"
        result = folder / "block.json"
        if not result.exists():
            if (
                digest("target/release/worker")
                != identity["sha256"]["target/release/worker"]
            ):
                raise RuntimeError("Worker changed mid-run")
            samples = []
            with server(name, folder) as url:
                for j, prompt in enumerate(prompts, -1):
                    dest = folder / ("warmup" if j == -1 else str(j))
                    dest.mkdir()
                    row = generate(url, name, dest, {}, fixed=prompt)
                    if j >= 0:
                        samples.append(row)
            peak = math.ceil(
                max(x[1] for x in read(folder / "memory.json")["samples"]) / 2**20
            )
            result.write_text(
                json.dumps(
                    {
                        "engine": "llama_cpp" if name == "llama" else name,
                        "peak_mib": peak,
                        "samples": samples,
                    }
                )
            )
        blocks.append(read(result))
        print(
            folder.name,
            statistics.median(x["elapsed_ms"] for x in blocks[-1]["samples"]),
            flush=True,
        )
    rounds = root / "rounds.json"
    rounds.write_text(json.dumps(blocks))
    report = subprocess.check_output(
        ["target/release/ultrafast-eval", "timing", rounds]
    )
    (root / "timing.json").write_bytes(report)
    print(report.decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
