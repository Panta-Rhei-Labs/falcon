<p align="center">
  <img src="docs/falcon.png" alt="A pixel-art peregrine falcon diving at speed" width="168">
</p>

<h1 align="center">Falcon</h1>

<p align="center"><strong>Local Inference Ultrafast</strong></p>

Falcon is a Rust and CUDA inference engine for [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it) on a single RTX 5060 Ti. It streams one greedy BF16 text response at a time with a 2,048-token context.

## Performance

The comparison and demo use Falcon’s development name, **Ultrafast**.

<!-- comparison -->
| RTX 5060 Ti · BF16 | Ultrafast | llama.cpp | vLLM |
| --- | ---: | ---: | ---: |
| Decode | **147.1 tok/s** | 131.3 tok/s | 111.9 tok/s |
| First token, median | **75.6 ms** | 105.6 ms | 356.1 ms |
| Completion, median of medians | **939 ms** | 1,070 ms | 1,486 ms |
| Completion, p95 | **1,192 ms** | 1,228 ms | 1,896 ms |
| Peak GPU memory | 15,342 MiB | **10,006 MiB** | 16,210 MiB |
| GSM8K correct, prior build | **1,222 / 1,319** | 1,219 / 1,319 | **1,222 / 1,319** |
<!-- /comparison -->

Each engine served the same 32 prompts in six orders on a 16 GB RTX 5060 Ti. Each warm request had 512 input and 128 output tokens. Completion time is the median of six round medians. The [comparison](docs/comparison.json) records the builds and settings.

![Three terminals solve the same math problem with llama.cpp, vLLM, and Ultrafast.](docs/demo.gif)

All three engines found the same two integers, 1 and −2. The demo replays separate warm runs on one GPU, synchronized at request dispatch. Each overlay shows the full response’s decode rate. Answer lengths vary, so these rates differ from the fixed-work table.

## Quickstart

Use Linux, Rust via rustup, CUDA 13.1 with cuBLAS, curl, and uv. The default build targets `sm_120`. Leave about 20 GB free for the weights and build. Run these commands from the repository root with an idle GPU.

```sh
uv run --python 3.12 tools/download.py
cargo build --release --locked -p ultrafast-engine
./target/release/run --prompt "What is 48 plus 24? Reply with just the number."
```

Expect `72`. The CLI streams text to stdout and prints timing to stderr. Use `--limit 512` to change the output budget or `--serial` to disable the draft model. Run `./target/release/run --help` for model paths.

## How it works

The first 24 layers write the KV cache. The last 18 reuse it, so only the final prompt row has to finish prefill. During decoding, a [small assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant) proposes up to ten tokens. Gemma verifies them in one pass.

The default build keeps a 5.25 GiB embedding table on the GPU. To cache only 168 MiB of rows, rebuild with `--features embedding-cache`. Keep the checkpoint file available and unchanged. See the [architecture](docs/ARCHITECTURE.md) for the Rust API, worker protocol, and CUDA implementation.

## Reproduce the comparison

The [benchmark guide](docs/BENCHMARKING.md) covers baseline setup, timing, GSM8K scoring, and demo capture. The inference binaries run without Python.

## Acknowledgments

Inspired by [Baseten Labs’ DeepSeek Ultrafast](https://github.com/basetenlabs/deepseek-ultrafast). The engine uses Google’s Gemma models, Hugging Face Tokenizers, NVIDIA CUDA, and cuBLAS.

## License

[Apache-2.0](LICENSE) covers the project code. Model weights and third-party dependencies retain their own licenses.
