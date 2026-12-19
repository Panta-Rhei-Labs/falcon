"""Print the README performance table from the one shipped comparison."""

import json
from pathlib import Path


def table(data: dict) -> str:
    rows = [data["engines"][name] for name in ("rust", "llama_cpp", "vllm")]
    lines = [
        "| RTX 5060 Ti · BF16 | Ultrafast | llama.cpp | vLLM |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, field, fmt, unit, best in [
        ("Decode", "median_decode_tokens_per_second", ".1f", " tok/s", max),
        ("First token, median", "median_ttft_ms", ".1f", " ms", min),
        (
            "Completion, median of medians",
            "median_of_round_medians_ms",
            ",.0f",
            " ms",
            min,
        ),
        ("Completion, p95", "p95_ms", ",.0f", " ms", min),
        ("Peak GPU memory", "peak_mib", ",d", " MiB", min),
        ("GSM8K correct, prior build", "gsm8k_correct", ",d", " / 1,319", max),
    ]:
        values = [row[field] for row in rows]
        cells = [f"{v:{fmt}}{unit}" for v in values]
        cells = [
            f"**{cell}**" if v == best(values) else cell
            for cell, v in zip(cells, values, strict=True)
        ]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(json.loads(Path("docs/comparison.json").read_text())))
