# Compare Ultrafast, llama.cpp, and vLLM

Use one idle RTX 5060 Ti with 16 GB of VRAM. Run commands from the repository root in Bash. The baseline setup needs more disk space than the [CLI](../README.md#quickstart). It stores both checkpoints, BF16 GGUF conversions, CUDA wheels, and two model runtimes. Keep at least 60 GB free for a fresh comparison.

## Prepare the engines

Install rustup, CUDA 13.1, uv, curl, tar, patch, and a C++ toolchain. The [download script](../tools/download.py) checks SHA-256 hashes for the pinned model files and GSM8K splits. The Python environment uses uv pip to select CUDA 13.0 PyTorch wheels compatible with vLLM 0.33.0.

```sh
cargo build --release --locked --workspace
uv run --python 3.12 tools/download.py --benchmark
uv venv --python 3.12 data/venv
py=data/venv/bin/python
uv pip install --python "$py" --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -r tools/baselines/requirements-cu130.txt
uv pip check --python "$py"
bash tools/baselines/llama.sh
bash tools/baselines/convert.sh
bash tools/baselines/convert_assistant.sh
"$py" tools/baselines/verify_embeddings.py
"$py" tools/baselines/prompt.py
"$py" tools/baselines/prompt.py --questions test
"$py" tools/baselines/trace.py
```

The [converter patch](../tools/baselines/gguf-bf16.patch) keeps the two large BF16 embedding tables in their original representation. The converter omits the assistant’s masked embedding shortlist. The verification script compares both target tables with the original weights byte for byte.

| Engine | Configuration |
| --- | --- |
| Ultrafast | Resident embeddings, MTP depth 10, one worker behind a loopback HTTP adapter |
| llama.cpp b13368 | BF16 GGUF, all layers on GPU, MTP depth 6, batch and microbatch 512 |
| vLLM 0.33.0 | BF16, MTP depth 10, eager execution, no prefix caching, 0.25 GiB CPU offload |

The [server launcher](../tools/baselines/server.py) contains the complete argument lists. It locks GPU 0 for one server at a time. Close other GPU workloads first. A small change in available VRAM can prevent vLLM from starting.

## Measure warm latency

Choose an empty output directory outside the checkout. The benchmark takes about 20 minutes on the reference machine. It writes raw streams, memory samples, and local summaries there.

```sh
out=$(mktemp -d)
echo "$out"
"$py" tools/benchmark.py "$out"
"$py" tools/verify.py "$out"
```

Each engine starts fresh in each of the six possible orders. A separate 512-token prompt warms up each server. All engines receive the same sequence of 32 distinct GSM8K training prompts. Each request uses 512 input IDs and forces 128 generated IDs. The 192 measurements per engine repeat those 32 prompts. These inputs were also used during development.

- Start the clock at HTTP dispatch. Measure first token and completion at the first and last token-bearing events. Ignore empty events and stream termination.
- Divide 127 by the seconds between those events to get decode tokens per second. Report the median rate and median first-token latency across all 192 requests.
- Report the median of six round medians for completion time. P95 is the 183rd sorted completion time across all requests.
- Sample device-wide memory every 10 ms from launch through generation. Report the maximum rounded up to MiB. This includes desktop allocations.
- Require faster median completion in every round, lower pooled median time to first token, and lower pooled p95 completion than both baselines.

Only complete blocks can resume. If interrupted, stop the affected server, move its incomplete block directory outside `$out`, and rerun the command with the same output path. Changes to recorded files or launch settings require a new run. The CPU verifier checks launch arguments, prompts, token batches, timings, peak memory, and the final summary.

## Score answers separately

```sh
"$py" tools/evaluate.py "$out"
```

This runs all 1,319 GSM8K test questions for each engine using the frozen timing configuration. Allow several hours. Each answer stops naturally or at 1,024 generated tokens. The [scorer](../crates/eval/src/gsm8k.rs) requires the pinned test split, unique question IDs, and a final integer after `####`. Malformed and capped answers count as wrong. The paired report shows questions gained and lost. A tie in correct counts does not imply identical answers.

Run `uv run tools/table.py` to print the README table. The [published comparison](comparison.json) includes separate measurement dates and worker hashes for timing and quality. The GSM8K row comes from rescoring archived predictions from the earlier resident build. To measure quality on a new build, run the full command above.

## Record the demo

Install FFmpeg with libx264 and the DejaVu Sans Mono and Lato fonts. The capture command warms each engine independently. It feeds each server the same token IDs and saves the arrival time of every batch. The renderer aligns dispatch times and freezes a pane when its stream ends. Each overlay shows the final decode rate for that request. The math demo uses natural stops with a 1,900-token cap. For a longer prompt, select a fixed budget that fits the 2,048-token context.

```sh
demo="$out/demo"
"$py" tools/demo.py capture "$demo"
"$py" tools/demo.py render "$demo"
```

The output directory contains `demo.mp4` and `demo.gif`. For a fixed output budget, add `--prompt "Write a Python LRU cache with tests." --limit 640` to the capture command. A fixed budget can cut off an answer.

## Check a change

Run the Rust tests and Python fixtures without starting a server. The tokenizer parity tests need the release CLI and downloaded tokenizer. The evaluation crate also builds independently on a CPU-only host.

```sh
cargo fmt --all --check
cargo test --locked -p ultrafast-eval
cargo test --locked --workspace
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
PYTHONPATH=tools "$py" -m unittest discover -s tools/tests
```

To compare cached and full inference with Transformers across the sliding-window boundary and the context limit, use a fresh directory on an idle GPU.

```sh
lock=/tmp/local-inference-ultrafast-gpu0.lock
check=$(mktemp -d)
model=data/gemma/model.safetensors
assistant=data/assistant/model.safetensors
flock -n "$lock" env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 "$py" tools/baselines/reference.py "$check/hf"
flock -n "$lock" target/release/worker validate-cache "$model" "$check/hf"
flock -n "$lock" env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 "$py" tools/baselines/reference_assistant.py "$check/hf/cases.json" > "$check/hf.json"
flock -n "$lock" target/release/worker inspect-mtp "$model" "$assistant" "$check/hf/cases.json" > "$check/rust.json"
"$py" -c 'import json, sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' "$check/hf.json" "$check/rust.json"
flock -n "$lock" target/release/worker verify "$model" "$out/03-rust" --mtp "$assistant" 10
```

The last command rechecks the first five measured streams while substituting zeros for future draft tokens. It preserves matrix shapes so BF16 rounding changes do not mask a cache or causality error.
