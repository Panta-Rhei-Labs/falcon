# How one request runs

The engine targets the text path of Gemma 4 E4B IT on one CUDA device. It supports one sequence, greedy decoding, and up to 2,048 positions including output. The model shape and kernels are specialized for this checkpoint.

## Entry points

| Cargo package | Owns |
| --- | --- |
| [ultrafast-engine](../crates/engine/src/lib.rs) | The model, caches, draft policy, CLI, and persistent worker |
| [ultrafast-kernels](../crates/kernels/src/lib.rs) | CUDA allocations, cuBLAS handles, and kernel calls |
| [ultrafast-eval](../crates/eval/src/main.rs) | Timing validation and GSM8K scoring on CPU |

[run](../crates/engine/src/bin/run.rs) renders a single non-thinking user turn, reads stop IDs from the model configuration, and decodes incremental UTF-8 text. It reports dispatch-to-first-ID time, dispatch-to-last-ID time, and the rate after the first ID. The clock excludes model loading and input tokenization. Output includes the cost of streaming earlier tokens. The count includes a generated stop ID when present.

[worker](../crates/engine/src/bin/worker.rs) accepts token IDs. It writes `ready` once and then reads one JSON object per line. For example, this sends two requests to the same model instance.

```sh
./target/release/worker data/gemma/model.safetensors --mtp data/assistant/model.safetensors 10 <<'END'
{"ids":[2,105,2364,107,3689,563,236743,236812,236828,2915,236743,236778,236812,236881,24181,607,1164,506,1548,236761,106,107,105,4368,107],"stop":[1,106,50],"limit":16}
{"ids":[2,105,2364,107,3689,563,236743,236812,236828,2915,236743,236778,236812,236881,24181,607,1164,506,1548,236761,106,107,105,4368,107],"stop":[1,106,50],"limit":16,"serial":true}
END
```

Each output line contains a token ID or the final `finish`, `input_count`, and `lookup` statistics. A malformed request terminates the worker with an error. Use `run --tokenize-only --prompt TEXT` to inspect IDs without loading weights. The [loopback adapter](../tools/baselines/adapter.py) puts the worker behind the same streaming HTTP measurement boundary as the two baselines.

Rust callers can keep an `Engine` loaded. Each call resets the logical sequence position. The callback can return an error to stop generation.

```rust
use ultrafast_engine::{Engine, Prompt};

fn reply(engine: &mut Engine, prompt: &Prompt) -> anyhow::Result<Vec<u32>> {
    let mut ids = Vec::new();
    engine.generate(prompt, 128, false, |token| {
        ids.push(token);
        Ok(())
    })?;
    Ok(ids)
}
```

Construct the engine with `Engine::load(checkpoint, Drafting::Assistant { path, depth: 10 })`. Both paths point to safetensors files. Use `Drafting::Serial` for the target alone or `Drafting::Lookup(None)` for prompt lookup.

## Prefill and cache ownership

[Weight loading](../crates/engine/src/weights.rs) checks the header hash, file size, tensor types, and shapes. The downloader separately checks the full files. The target uses the input embedding weights for its output projection.

[Model execution](../crates/engine/src/model.rs) processes up to 256 positions per chunk. The first 24 layers each write keys and values. Every sixth layer uses global attention. Other layers use a 512-position window. The remaining 18 layers read the most recent cache of the matching attention type. The [routing function](../crates/engine/src/kv_cache.rs) uses zero-based layers 22 and 23.

Early prefill chunks stop after the last cache writer. The final chunk keeps only the last hidden row for the remaining layers. Verification needs predictions for every proposal, so it keeps all verifier rows.

## Speculative decoding

The [assistant](../crates/engine/src/assistant.rs) reads the last committed state and shared caches. It proposes a continuation without modifying the target cache. The [verifier](../crates/engine/src/speculative.rs) accepts the matching prefix, emits a correction or bonus prediction, and rolls back the logical cursor over unused rows. The next pass overwrites those rows. BF16 matrix shapes can affect rounding, so greedy streams can differ across implementations.

## CUDA and memory

The [kernel build](../crates/kernels/build.rs) invokes nvcc for the [CUDA sources](../crates/kernels/cu/) and links cuBLAS and the CUDA runtime. Set `CUDA_HOME` if the toolkit lives outside `/usr/local/cuda`. The default target is `sm_120`. Setting `LIU_CUDA_ARCH` changes the compile target. Only the RTX 5060 Ti has been benchmarked.

The optional [embedding cache](../crates/engine/src/embeddings.rs) keeps 8,192 rows of 10,752 BF16 elements each. It loads misses from the checkpoint, reuses rows across requests, and clears the directory before a chunk could exceed capacity. Storage speed and the OS file cache affect latency.
