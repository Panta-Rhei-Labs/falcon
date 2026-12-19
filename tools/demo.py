"""Record the same prompt on three isolated servers and replay the real stream timestamps."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

from baselines.server import generate, server
from benchmark import inputs

PROMPT = (
    "The function f satisfies f(x) + f(y) = f(x + y) - xy - 1 for all real numbers x and y. "
    "If f(1) = 1, find all integers n such that f(n) = n. Enter all such integers, separated by commas. "
    "Reason step by step and put your final answer in a box."
)
NAMES = {"llama": "llama.cpp", "vllm": "vLLM", "rust": "Ultrafast (Rust)"}


def capture(root, question, limit):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("data/gemma/tokenizer.json")
    text = f"<bos><|turn>user\n{question}<turn|>\n<|turn>model\n"
    ids = tok.encode(text, add_special_tokens=False).ids
    if not question.strip() or not (
        1 <= (1900 if limit is None else limit) <= 2048 - len(ids)
    ):
        raise ValueError("Prompt and generation must fit the 2048-token context")
    prompt = {
        "ids": ids,
        "limit": limit,
        "max_tokens": 1900,
        "id": 0,
        "stop": json.loads(Path("data/gemma/generation_config.json").read_text())[
            "eos_token_id"
        ],
        "text": text,
        "sha256": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
    }
    root.mkdir(parents=True, exist_ok=False)
    (root / "prompt.json").write_text(json.dumps(prompt))
    for engine in NAMES:
        out = root / engine
        with server(engine, out) as url:
            (out / "warmup").mkdir()
            generate(url, engine, out / "warmup", {}, fixed=inputs()[0])
            if limit is None:
                result = generate(url, engine, out, {}, question=prompt)
            else:
                result = generate(url, engine, out, {}, fixed=prompt, limit=limit)
            print(engine, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "render"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prompt", default=PROMPT, help="Single user turn to record")
    parser.add_argument(
        "--limit", type=int, help="Force this output length instead of natural stops"
    )
    args = parser.parse_args()
    if args.action == "capture":
        capture(args.folder, args.prompt, args.limit)
    else:
        from baselines.render import render

        render(args.folder, NAMES)


if __name__ == "__main__":
    main()
