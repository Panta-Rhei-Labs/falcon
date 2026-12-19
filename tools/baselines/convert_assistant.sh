#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
echo '75a6583c1a418e2bbd79c60d95d28e0f5bf549ad3f2990b5bdb5238c6c2bf70c  data/assistant/tokenizer.json' | sha256sum -c -
if [[ ! -f data/assistant-bf16.gguf ]]; then
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 data/venv/bin/python data/llama.cpp/convert_hf_to_gguf.py data/assistant --outtype bf16 --outfile data/assistant.partial.gguf
    mv data/assistant.partial.gguf data/assistant-bf16.gguf
fi
echo '8ba46437f326c3e386b793eb5f716914ef3feaa8f4cff8771a57f322157ff053  data/assistant-bf16.gguf' | sha256sum -c -
