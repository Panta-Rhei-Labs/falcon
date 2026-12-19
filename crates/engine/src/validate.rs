use super::{CONTEXT, Model, VOCAB, top};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn difference(left: &[f32], right: &[f32]) -> Value {
    let (mut xy, mut xx, mut yy, mut squared, mut peak) = (0., 0., 0., 0., 0.0f64);
    for (&a, &b) in left.iter().zip(right) {
        let (x, y) = (a as f64, b as f64);
        xy += x * y;
        xx += x * x;
        yy += y * y;
        squared += (x - y) * (x - y);
        peak = peak.max((x - y).abs());
    }
    json!({"cosine":xy/(xx*yy).sqrt(),"rms":(squared/left.len() as f64).sqrt(),"max_abs":peak})
}

pub fn run(path: &str, dir: &str) -> Result<Value> {
    let cases: Vec<Vec<u32>> = crate::json_file(&format!("{dir}/cases.json"))?;
    ensure!(
        cases
            .iter()
            .map(Vec::len)
            .eq([63, 511, 512, 513, 514, CONTEXT]),
        "unexpected test lengths"
    );
    ensure!(
        cases.windows(2).all(|pair| pair[1].starts_with(&pair[0])),
        "cases must extend a shared prefix"
    );
    let mut model = Model::load(path)?;
    let mut incremental = Vec::new();
    for ids in &cases {
        let tail = &ids[model.pos..];
        if tail.len() > 1 {
            for chunk in tail[..tail.len() - 1].chunks(super::CHUNK) {
                model.forward(chunk, super::Output::CacheOnly)?;
            }
        }
        incremental.push(model.predict(&tail[tail.len() - 1..])?);
    }
    ensure!(model.predict(&[2]).is_err(), "context overflow accepted");
    let mut rows = vec![];
    for (ids, cached) in cases.iter().zip(incremental) {
        let n = ids.len();
        let bytes = fs::read(Path::new(dir).join(format!("{n}.f32")))?;
        ensure!(bytes.len() == VOCAB * 4, "wrong reference logit count");
        let reference: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        ensure!(reference.iter().all(|x| x.is_finite()), "bad reference");
        model.pos = 0;
        let full = model.predict(ids)?;
        ensure!(
            top(&reference) == top(&full) && top(&cached) == top(&full),
            "next-token mismatch at length {n}"
        );
        ensure!(
            model.logits.greedy(&model.a)? == top(&full),
            "GPU selector mismatch at length {n}"
        );
        rows.push(json!({"length":n,"reference":top(&reference),"full":top(&full),"cached":top(&cached),
            "full_vs_reference":difference(&full,&reference),"cached_vs_full":difference(&cached,&full)}));
    }
    model.pos = 0;
    let first = model.predict(&cases[0])?;
    model.pos = 0;
    let repeat = model.predict(&cases[0])?;
    ensure!(first == repeat, "cache reset changed logits");
    Ok(json!({"cases":rows,"reset_exact":first==repeat}))
}
