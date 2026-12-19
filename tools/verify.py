"""Audit recorded fixed-work requests and reproduce the timing report on CPU."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from baselines.server import FLAGS, command
from baselines.stream import load
from benchmark import ENGINES, ORDERS, digest, inputs, read


def audit(folder: Path, name: str, prompts: list[dict]) -> dict:
    argv = read(folder / "command.json")
    port = argv[2] if name == "rust" else argv[argv.index("--port") + 1]
    if argv != command(name, int(port), FLAGS[name]):
        raise ValueError(f"Different launch configuration in {folder}")
    block = read(folder / "block.json")
    samples = block["samples"]
    if len(samples) != 32:
        raise ValueError(f"Missing samples in {folder}")
    for i, prompt in enumerate(prompts, -1):
        path = folder / ("warmup" if i < 0 else str(i))
        stream = load(path, name, prompt["ids"], 128)
        answer = read(path / "answer.json")
        if (
            answer["engine"] != name
            or answer["input_sha256"] != prompt["sha256"]
            or answer["input_count"] != 512
            or answer["finish"] not in ("limit", "length")
            or not answer["text"].strip()
        ):
            raise ValueError(f"Unexpected generation in {path}")
        if i >= 0:
            sample = samples[i]
            if (
                sample["id"] != prompt["sha256"]
                or not math.isclose(
                    sample["ttft_ms"], stream.times[0] * 1000, abs_tol=1e-5
                )
                or not math.isclose(
                    sample["elapsed_ms"], stream.times[-1] * 1000, abs_tol=1e-5
                )
            ):
                raise ValueError(f"Timing mismatch in {path}")
    peak = max(row[1] for row in read(folder / "memory.json")["samples"])
    if math.ceil(peak / 2**20) != block["peak_mib"]:
        raise ValueError(f"Wrong memory peak in {folder}")
    return block


def verify(root: Path) -> None:
    frozen = read(root / "frozen.json")
    if frozen["flags"] != FLAGS:
        raise ValueError("Expected the documented engine settings")
    for path in (
        "tools/benchmark.py",
        "tools/baselines/server.py",
        "tools/baselines/adapter.py",
    ):
        # A past run may carry a copy of the exact collector. Only hash it.
        recorded = root / path
        if digest(recorded if recorded.is_file() else path) != frozen["sha256"][path]:
            raise ValueError(f"Changed collector {path}")
    prompts = inputs()
    blocks = []
    for i, key in enumerate("".join(ORDERS), 1):
        name = ENGINES[key]
        blocks.append(audit(root / f"{i:02}-{name}", name, prompts))
    rounds = root / "rounds.json"
    if blocks != read(rounds):
        raise ValueError("Inconsistent rounds")
    report = json.loads(
        subprocess.check_output(["target/release/ultrafast-eval", "timing", rounds])
    )
    if report != read(root / "timing.json"):
        raise ValueError("Inconsistent summary")
    print("Verified 576 measured requests, 18 warmups and all aggregate timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    verify(parser.parse_args().comparison)
