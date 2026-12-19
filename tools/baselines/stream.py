"""Replay validated token batches at their original arrival times."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Stream:
    name: str
    times: list[float]
    counts: list[int]
    text: list[str]


def load(
    folder: Path, name: str, ids: list[int], limit: int | None, max_tokens: int = 1024
) -> Stream:
    def read(filename):
        return json.loads((folder / filename).read_text())

    request = read("request.json")
    if request["prompt"] != ids or request.get(
        "n_predict", request.get("max_tokens")
    ) != (limit if limit is not None else max_tokens):
        raise ValueError("Different prompt or token budget")
    start = read("clock.json")["prefill"]
    result = Stream(name, [], [], [])
    tokens = []
    text = ""
    for line in (folder / "stream.jsonl").read_text().splitlines():
        row = json.loads(line)
        event = row["event"]
        if "choices" in event:
            if not event["choices"]:
                continue
            choice = event["choices"][0]
            batch = choice.get("token_ids") or []
            text += choice["text"]
        else:
            batch = event["tokens"]
            text += event["content"]
        if batch:
            tokens.extend(batch)
            result.times.append(row["t"] - start)
            result.counts.append(len(tokens))
            result.text.append(text)
    answer = read("answer.json")
    if (
        not tokens
        or (limit is not None and len(tokens) != limit)
        or (limit is None and len(tokens) > max_tokens)
        or tokens != answer["tokens"]
        or text != answer["text"]
        or result.times != sorted(result.times)
        or not 0 < result.times[0] < result.times[-1]
    ):
        raise ValueError(f"Invalid stream for {name}")
    return result
