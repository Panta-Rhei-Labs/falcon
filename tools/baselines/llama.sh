#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
fetch_release() {
    if [[ ! -f "data/$1.tar.gz" ]]; then
        curl -fsSL --retry 3 -C - "https://github.com/ggml-org/llama.cpp/releases/download/b13368/$1.tar.gz" -o "data/$1.tar.gz.partial"
        mv "data/$1.tar.gz.partial" "data/$1.tar.gz"
    fi
    echo "$2  data/$1.tar.gz" | sha256sum -c -
    tar xzf "data/$1.tar.gz" -C data/llama-bin --strip-components=1
}
mkdir -p data/llama-bin
fetch_release llama-b13368-bin-ubuntu-cuda-12.8-x64 ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82
fetch_release cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64 c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22
