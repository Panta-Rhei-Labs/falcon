"""Create an answer-free development prompt and save its canonical token IDs."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

from transformers import AutoTokenizer

root = Path("data/gemma")
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
instruction = (
    "Solve the problem. End with a line containing #### followed by the numeric answer."
)


def make_prompt(question, split, idx):
    messages = [{"role": "user", "content": instruction + "\n\n" + question}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    if ids[0] != 2 or ids.count(2) != 1:
        raise ValueError("Expected one leading BOS")
    prompt = {
        "split": split,
        "id": idx,
        "text": text,
        "ids": ids,
        "stop": json.loads((root / "generation_config.json").read_text())[
            "eos_token_id"
        ],
        "sha256": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        "template_sha256": hashlib.sha256(
            (root / "chat_template.jinja").read_bytes()
        ).hexdigest(),
    }
    if len(ids) > 1024:
        raise ValueError(f"Question {idx} cannot fit the 2048-token budget")
    return prompt


parser = argparse.ArgumentParser()
parser.add_argument("--questions", choices=["dev", "test"])
args = parser.parse_args()
split = "test" if args.questions == "test" else "train"
raw = Path(f"data/{split}.jsonl").read_bytes()
expected = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
if hashlib.sha256(raw).hexdigest() != expected[split]:
    raise ValueError("Unexpected GSM8K split hash")
rows = raw.splitlines()
if args.questions:
    indices = range(1, 7) if args.questions == "dev" else range(len(rows))
    prompts = [make_prompt(json.loads(rows[i])["question"], split, i) for i in indices]
    Path(f"data/{args.questions}.jsonl.prompts").write_text(
        "".join(json.dumps(q) + "\n" for q in prompts)
    )
else:
    prompt = make_prompt(json.loads(rows[0])["question"], split, 0)
    Path("data/prompt.json").write_text(json.dumps(prompt, indent=2) + "\n")
    print(len(prompt["ids"]), prompt["sha256"])
