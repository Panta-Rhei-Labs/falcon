use crate::digest;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs;

const TEST_SHA: &str = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14";
const COUNT: usize = 1319;

#[derive(Deserialize)]
struct Gold {
    answer: String,
}

#[derive(Deserialize)]
struct Prediction {
    id: usize,
    text: String,
    finish: Finish,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Finish {
    Stop,
    Length,
    Error,
}

pub(crate) fn number(text: &str) -> Option<i64> {
    let last = text
        .trim_end()
        .lines()
        .next_back()?
        .trim_start()
        .strip_prefix("####")?
        .trim();
    let unsigned = last.strip_prefix('-').unwrap_or(last);
    let (whole, fraction) = unsigned
        .split_once('.')
        .map_or((unsigned, None), |(a, b)| (a, Some(b)));
    if fraction.is_some_and(|s| s.is_empty() || !s.bytes().all(|b| b == b'0')) {
        return None;
    }
    let mut parts = whole.split(',');
    let first = parts.next()?;
    if first.is_empty()
        || (whole.contains(',') && first.len() > 3)
        || !first.bytes().all(|b| b.is_ascii_digit())
        || !parts.all(|s| s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    last.split('.').next()?.replace(',', "").parse().ok()
}

struct Run {
    answers: Vec<Option<i64>>,
    correct: Vec<bool>,
    summary: Value,
}

fn read_run(input: &str, gold: &[i64]) -> Result<Run> {
    let mut seen = vec![false; gold.len()];
    let mut answers = vec![None; gold.len()];
    let (mut errors, mut truncated, mut malformed) = (0, 0, 0);
    for (line, row) in input.lines().enumerate() {
        let Prediction { id, text, finish } =
            serde_json::from_str(row).with_context(|| format!("line {}", line + 1))?;
        ensure!(id < seen.len() && !seen[id], "unknown or duplicate ID {id}");
        seen[id] = true;
        match finish {
            Finish::Stop => {
                answers[id] = number(&text);
                malformed += usize::from(answers[id].is_none());
            }
            Finish::Length => truncated += 1,
            Finish::Error => errors += 1,
        }
    }
    ensure!(seen.iter().all(|x| *x), "missing predictions");
    let correct: Vec<_> = answers
        .iter()
        .zip(gold)
        .map(|(&a, &b)| a == Some(b))
        .collect();
    let count = correct.iter().filter(|&&x| x).count();
    let summary = json!({"correct": count, "total": gold.len(), "accuracy_pct": count as f64 * 100.0 / gold.len() as f64,
        "errors": errors, "truncated": truncated, "malformed": malformed});
    Ok(Run {
        answers,
        correct,
        summary,
    })
}

fn paired(candidate: &Run, base: &Run) -> Value {
    let (mut gained, mut lost, mut changed) = (vec![], vec![], vec![]);
    for (id, (&c, &b)) in candidate.correct.iter().zip(&base.correct).enumerate() {
        if candidate.answers[id] != base.answers[id] {
            changed.push(id);
        }
        if c && !b {
            gained.push(id);
        }
        if b && !c {
            lost.push(id);
        }
    }
    json!({"gained_ids": gained, "lost_ids": lost, "changed_answer_ids": changed,
        "no_lower_score": gained.len() >= lost.len()})
}

pub fn compare(test: &str, vllm: &str, llama: &str, rust: &str) -> Result<Value> {
    let data = fs::read_to_string(test)?;
    ensure!(
        digest(data.as_bytes()) == TEST_SHA,
        "expected pinned GSM8K test file"
    );
    let gold = data
        .lines()
        .map(|line| {
            let g: Gold = serde_json::from_str(line)?;
            number(&g.answer).context("invalid gold answer")
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(gold.len() == COUNT, "unexpected test size");
    let load =
        |path: &str| read_run(&fs::read_to_string(path)?, &gold).with_context(|| path.to_owned());
    let (v, l, r) = (load(vllm)?, load(llama)?, load(rust)?);
    let vs_v = paired(&r, &v);
    let vs_l = paired(&r, &l);
    let clean = [&v, &l, &r]
        .iter()
        .all(|run| run.summary["errors"] == 0 && run.correct.contains(&true));
    Ok(
        json!({"vllm": v.summary, "llama_cpp": l.summary, "rust": r.summary,
      "rust_vs_vllm": vs_v, "rust_vs_llama_cpp": vs_l,
      "accuracy_gate_passed": clean && vs_v["no_lower_score"] == true && vs_l["no_lower_score"] == true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_only_final_integer_answers() {
        assert_eq!(number("work\n#### -1,005.00 \n"), Some(-1005));
        for text in [
            "42",
            "#### 3,4",
            "#### 1.2",
            "#### 1\nmore",
            "#### 42 or 6",
            "#### --3",
            "#### 1.",
        ] {
            assert_eq!(number(text), None);
        }
    }

    #[test]
    fn rejects_duplicate_missing_and_out_of_range_ids() {
        let row = r#####"{"id":0,"text":"#### 1","finish":"stop"}"#####;
        assert!(read_run(row, &[1, 2]).is_err());
        assert!(read_run(&format!("{row}\n{row}"), &[1, 2]).is_err());
        assert!(read_run(row, &[]).is_err());
    }

    #[test]
    fn failures_never_receive_credit() {
        let rows = r#####"{"id":1,"text":"#### 2","finish":"length"}
{"id":2,"text":"#### 3","finish":"error"}
{"id":0,"text":"1","finish":"stop"}"#####;
        let r = read_run(rows, &[1, 2, 3]).unwrap();
        assert_eq!(r.correct, [false; 3]);
        for key in ["errors", "malformed", "truncated"] {
            assert_eq!(r.summary[key], 1);
        }
    }

    #[test]
    fn equal_counts_can_hide_regressions() {
        let rows = r#####"{"id":0,"text":"#### 1","finish":"stop"}
{"id":1,"text":"#### 1","finish":"stop"}"#####;
        let a = read_run(rows, &[1, 2]).unwrap();
        let b = read_run(&rows.replace("#### 1", "#### 2"), &[1, 2]).unwrap();
        let p = paired(&a, &b);
        assert_eq!(p["no_lower_score"], true);
        assert_eq!(p["lost_ids"], json!([1]));
        assert_eq!(p["gained_ids"], json!([0]));
    }
}
