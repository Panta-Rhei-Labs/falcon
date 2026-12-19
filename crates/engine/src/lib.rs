//! Single-request BF16 inference on a single CUDA device.
mod assistant;
mod config;
mod decode;
mod embeddings;
mod kv_cache;
mod model;
mod speculative;
pub mod tokenizer;
mod validate;
mod weights;
use anyhow::{Context, Result};
use assistant::Assistant;
use config::*;
use model::{Model, Output};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use speculative::{Draft, Proposer};
use ultrafast_kernels::{Blas, Buffer};
pub use validate::run as validate_cache;
use weights::Weights;
fn json_file<T: serde::de::DeserializeOwned>(path: &str) -> Result<T> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| path.to_owned())?)
        .with_context(|| path.to_owned())
}
#[derive(Deserialize)]
pub struct Prompt {
    pub ids: Vec<u32>,
    pub stop: Vec<u32>,
}
fn top(logits: &[f32]) -> u32 {
    (0..logits.len())
        .rev()
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap() as u32
}

pub enum Drafting<'a> {
    Serial,
    Lookup(Option<&'a str>),
    Assistant { path: &'a str, depth: usize },
}
impl Drafting<'_> {
    fn load(self) -> Result<Option<Proposer>> {
        Ok(match self {
            Self::Serial => None,
            Self::Lookup(path) => Some(Proposer::Lookup(
                path.map(Draft::load).transpose()?.unwrap_or_default(),
            )),
            Self::Assistant { path, depth } => Some(Proposer::mtp(path, depth)?),
        })
    }
}
#[derive(Serialize)]
pub struct Summary {
    pub finish: &'static str,
    pub input_count: usize,
    pub lookup: Option<speculative::Stats>,
}
pub struct Engine {
    model: Model,
    draft: Option<Proposer>,
}
impl Engine {
    pub fn load(path: &str, mode: Drafting<'_>) -> Result<Self> {
        Ok(Self {
            draft: mode.load()?,
            model: Model::load(path)?,
        })
    }
    /// Start a fresh request, retaining allocated buffers between calls.
    pub fn generate(
        &mut self,
        prompt: &Prompt,
        limit: usize,
        serial: bool,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<Summary> {
        let (finish, lookup) = if let Some(draft) = self.draft.as_ref().filter(|_| !serial) {
            let (finish, stats) = speculative::run(&mut self.model, prompt, draft, limit, emit)?;
            (finish, Some(stats))
        } else {
            (decode::decode(&mut self.model, prompt, limit, emit)?, None)
        };
        Ok(Summary {
            finish,
            input_count: prompt.ids.len(),
            lookup,
        })
    }
}
pub fn verify(path: &str, dir: &str, mode: Drafting<'_>) -> Result<Value> {
    speculative::audit(
        path,
        dir,
        &mode
            .load()?
            .context("verification requires a draft source")?,
    )
}
pub fn inspect_mtp(model: &str, assistant: &str, prompts: &str) -> Result<Value> {
    let mut model = Model::load(model)?;
    let assistant = Assistant::load(assistant, 6)?;
    let cases: Vec<Vec<u32>> = crate::json_file(prompts)?;
    anyhow::ensure!(!cases.is_empty(), "expected prompts");
    let mut report = vec![];
    for ids in cases {
        model.pos = 0;
        model.project(&ids)?;
        let first = model.logits.greedy(&model.a)?;
        let guess = assistant.propose(&model, first, 0, 6)?;
        report.push(json!({"length":ids.len(),"first":first,"draft":guess}));
    }
    Ok(json!(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_choose_first_token() {
        assert_eq!(top(&[-1., 3., 3.]), 1);
    }
}
