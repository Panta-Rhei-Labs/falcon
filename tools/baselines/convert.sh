#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ! -d data/llama.cpp ]]; then
    curl -fsSL --retry 3 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/7b923e60af99239b876f33c192b736623ab573cf -o data/llama.tar.gz
    echo 'f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0  data/llama.tar.gz' | sha256sum -c -
    mkdir data/llama.cpp
    tar xzf data/llama.tar.gz --strip-components=1 -C data/llama.cpp
fi
if ! grep -q "The two E4B embedding tables" data/llama.cpp/conversion/base.py; then
    patch -d data/llama.cpp -p0 --batch < tools/baselines/gguf-bf16.patch
fi
if [[ ! -e data/gemma-bf16.gguf ]]; then
    OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 data/venv/bin/python data/llama.cpp/convert_hf_to_gguf.py data/gemma --outtype bf16 --outfile data/tmp-bf16.gguf
    mv data/tmp-bf16.gguf data/gemma-bf16.gguf
fi
echo '87987f76ddbf433e4819cc982584ac4cd8cc1927afb1cf78294018bf0d260b81  data/gemma-bf16.gguf' | sha256sum -c -
