mod gsm8k;
mod timing;
use anyhow::{Context, Result, bail};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::fs;

fn json_file<T: DeserializeOwned>(path: &str) -> Result<T> {
    serde_json::from_slice(&fs::read(path).with_context(|| path.to_owned())?)
        .with_context(|| path.to_owned())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let report = match args.as_slice() {
        [cmd] if cmd == "answer" => {
            serde_json::json!(gsm8k::number(&std::io::read_to_string(std::io::stdin())?))
        }
        [cmd, path] if cmd == "timing" => timing::compare(json_file(path)?)?,

        [cmd, gold, vllm, llama, rust] if cmd == "score" => {
            gsm8k::compare(gold, vllm, llama, rust)?
        }
        _ => bail!(
            "usage: ultrafast-eval answer | timing ROUNDS.json | score TEST.jsonl VLLM.jsonl LLAMA.jsonl RUST.jsonl"
        ),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
