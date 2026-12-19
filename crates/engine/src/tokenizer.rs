use crate::{CONTEXT, Prompt};
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tokenizers::Tokenizer;

pub fn load(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(anyhow::Error::from_boxed)
        .context("loading tokenizer.json")
}

pub fn prompt(tok: &Tokenizer, dir: &Path, text: &str, limit: usize) -> Result<Prompt> {
    #[derive(serde::Deserialize)]
    struct Config {
        eos_token_id: Vec<u32>,
    }
    let config: Config = serde_json::from_slice(
        &std::fs::read(dir.join("generation_config.json"))
            .context("reading generation_config.json")?,
    )?;
    let text = text.trim();
    ensure!(!text.is_empty(), "empty prompt");
    let rendered = format!("<bos><|turn>user\n{text}<turn|>\n<|turn>model\n");
    let ids = tok
        .encode(rendered, false)
        .map_err(anyhow::Error::from_boxed)?
        .get_ids()
        .to_vec();
    ensure!(
        (1..=CONTEXT).contains(&limit) && ids.len() <= CONTEXT - limit,
        "{} prompt tokens plus a positive output limit must fit {CONTEXT} tokens",
        ids.len()
    );
    Ok(Prompt {
        ids,
        stop: config.eos_token_id,
    })
}
