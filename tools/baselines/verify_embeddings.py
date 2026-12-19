"""Verify BF16 embedding tables byte for byte without materializing the weights."""

import hashlib
import json
import sys
from pathlib import Path
from typing import BinaryIO

sys.path.insert(0, "data/llama.cpp/gguf-py")
import gguf


def hash_range(stream: BinaryIO, offset: int, size: int) -> str:
    stream.seek(offset)
    h = hashlib.sha256()
    while size:
        block = stream.read(min(size, 8 << 20))
        if not block:
            raise EOFError("Truncated tensor")
        h.update(block)
        size -= len(block)
    return h.hexdigest()


def main() -> None:
    gguf_file = Path("data/gemma-bf16.gguf")
    tables = {t.name: t for t in gguf.GGUFReader(gguf_file).tensors}
    with (
        Path("data/gemma/model.safetensors").open("rb") as src,
        gguf_file.open("rb") as dst,
    ):
        size = int.from_bytes(src.read(8), "little")
        header = json.loads(src.read(size))
        for name, target in [
            ("embed_tokens", "token_embd"),
            ("embed_tokens_per_layer", "per_layer_token_embd"),
        ]:
            item = header[f"model.language_model.{name}.weight"]
            table = tables[target + ".weight"]
            start, end = item["data_offsets"]
            if (
                table.tensor_type.name != item["dtype"]
                or table.n_bytes != end - start
                or list(reversed(table.shape)) != item["shape"]
            ):
                raise ValueError(f"Wrong type, size or shape for {name}")
            sha = hash_range(src, size + 8 + start, end - start)
            if sha != hash_range(dst, table.data_offset, table.n_bytes):
                raise ValueError(f"Embedding data mismatch for {name}")
            print(name, table.n_bytes, sha, flush=True)


if __name__ == "__main__":
    main()
