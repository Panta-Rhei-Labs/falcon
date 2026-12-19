"""Prepare the 32 fixed train-derived inputs before running any engine."""

import hashlib
import json
import struct
from pathlib import Path

from tokenizers import Tokenizer

tok = Tokenizer.from_file("data/gemma/tokenizer.json")
rows = [json.loads(line) for line in Path("data/train.jsonl").read_text().splitlines()]
base = json.loads(Path("data/prompt.json").read_text())
prefix = base["text"].split(rows[0]["question"])[0]
suffix = base["text"].split(rows[0]["question"])[1]


def encode(s: str) -> list[int]:
    return tok.encode(s, add_special_tokens=False).ids


def build(i: int) -> dict:
    # Fit a few complete training demonstrations and vary the last one to match length.
    question = "Question: " + rows[i]["question"] + "\nAnswer:" + suffix
    examples = {}
    target = 512 - len(encode(prefix + question))
    for row in rows[100 + i * 200 : 100 + i * 200 + 200]:
        example = "Question: " + row["question"] + "\nAnswer: " + row["answer"] + "\n\n"
        length = len(encode(example))
        for delta in [0, 1, -1, 2, -2]:
            left = examples.get(target - length + delta)
            if left is None:
                continue
            text = prefix + left + example + question
            ids = encode(text)
            if len(ids) == 512 and tok.decode(ids, skip_special_tokens=False) == text:
                digest = hashlib.sha256(struct.pack("<512I", *ids)).hexdigest()
                return {"id": i, "text": text, "ids": ids, "sha256": digest}
        examples[length] = example
    raise ValueError(f"No exact prompt for row {i}")


trace = [build(i) for i in range(32)]
if len({p["sha256"] for p in trace}) != 32:
    raise ValueError("Non-unique trace")
# Separate 512-token warmup for full blocks. Demonstrations use rows
# 6700–6899, outside both the measured trace and the phrase-table pool.
warmup = build(33)
if warmup["sha256"] in {p["sha256"] for p in trace}:
    raise ValueError("Warmup overlaps the measured trace")
Path("data/warmup.json").write_text(json.dumps(warmup))
Path("data/trace.json").write_text(json.dumps(trace))
print(hashlib.sha256(Path("data/trace.json").read_bytes()).hexdigest())
