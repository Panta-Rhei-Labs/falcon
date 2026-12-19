//! Draft from a prompt, a frozen table or the shared-cache assistant. Gemma verifies every emitted ID.
use super::{H, Model, Prompt, VOCAB};
use anyhow::{Result, ensure};
use serde::Serialize;

pub(super) use ultrafast_kernels::MAX_ROWS as ROWS;
const LOOKUP_DEPTH: usize = 7;

#[derive(Default, Serialize)]
pub struct Stats {
    passes: usize,
    proposed: usize,
    accepted: usize,
}

fn local(history: &[u32], limit: usize) -> (usize, &[u32]) {
    let n = history.len();
    for len in (1..=8.min(n.saturating_sub(1))).rev() {
        let suffix = &history[n - len..];
        if let Some(i) = history[..n - 1].windows(len).rposition(|w| w == suffix) {
            let start = i + len;
            return (len, &history[start..n.min(start + limit)]);
        }
    }
    (0, &[])
}

#[derive(Default)]
pub(crate) struct Draft(std::collections::BTreeMap<Vec<u32>, u32>);

impl Draft {
    pub fn load(path: &str) -> Result<Self> {
        let entries: Vec<(Vec<u32>, u32)> = crate::json_file(path)?;
        let mut table = Self::default();
        for (key, token) in entries {
            ensure!(
                (1..=4).contains(&key.len())
                    && key.iter().chain([&token]).all(|&id| (id as usize) < VOCAB),
                "invalid draft entry"
            );
            ensure!(
                table.0.insert(key, token).is_none(),
                "duplicate draft prefix"
            );
        }
        ensure!(!table.0.is_empty(), "empty draft table");
        Ok(table)
    }

    fn next(&self, h: &[u32]) -> Option<(usize, u32)> {
        (1..=4.min(h.len()))
            .rev()
            .find_map(|k| self.0.get(&h[h.len() - k..]).map(|&id| (k, id)))
    }

    fn propose(&self, history: &[u32], limit: usize) -> Vec<u32> {
        let (matched, copy) = local(history, limit);
        if matched >= 3 || limit == 0 || self.0.is_empty() {
            return copy.to_vec();
        }
        // Prefer the current request on ties. A longer phrase can replace
        // a weak local match. Only the last four tokens index the table.
        let mut tail = history[history.len().saturating_sub(4)..].to_vec();
        let start = tail.len();
        for i in 0..limit {
            match self.next(&tail) {
                Some((k, id)) if i > 0 || k > matched => tail.push(id),
                _ if i == 0 => return copy.to_vec(),
                _ => break,
            }
        }
        tail.split_off(start)
    }
}

pub(crate) enum Proposer {
    Lookup(Draft),
    Neural(Box<super::Assistant>),
}

impl Proposer {
    pub fn mtp(path: &str, depth: usize) -> Result<Self> {
        Ok(Self::Neural(Box::new(super::Assistant::load(path, depth)?)))
    }
    fn propose(
        &self,
        model: &Model,
        history: &[u32],
        row: usize,
        limit: usize,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Lookup(table) => Ok(table.propose(history, limit.min(LOOKUP_DEPTH))),
            Self::Neural(assistant) => {
                assistant.propose(model, history[history.len() - 1], row, limit)
            }
        }
    }
}

// The first mismatch is itself a valid greedy token. Ignore later rows.
fn verified(draft: &[u32], predictions: &[u32]) -> usize {
    debug_assert_eq!(predictions.len(), draft.len() + 1);
    1 + draft
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count()
}

impl Model {
    fn verify(&mut self, input: &[u32]) -> Result<Vec<u32>> {
        let n = input.len();
        ensure!((1..=ROWS).contains(&n), "invalid verification size");
        self.forward(input, super::Output::All)?;
        self.tmp
            .normalize(&self.x, n, H, Some(&self.norm), false, None)?;
        self.blas
            .linear(&self.verification, &self.tmp, &self.head, n, H, VOCAB)?;
        let mut tokens = vec![0; n];
        self.verification.select(&self.a, &mut tokens)?;
        Ok(tokens)
    }
}

pub(super) fn run(
    model: &mut Model,
    p: &Prompt,
    draft: &Proposer,
    limit: usize,
    mut emit: impl FnMut(u32) -> Result<()>,
) -> Result<(&'static str, Stats)> {
    ensure!(
        !p.ids.is_empty()
            && limit > 0
            && limit <= super::CONTEXT
            && p.ids.len() <= super::CONTEXT - limit,
        "invalid request size"
    );
    model.pos = 0;
    let mut stats = Stats::default();
    let mut history = p.ids.clone();
    let mut hidden_row = 0;
    let end = history.len() + limit;
    model.project(&history)?;
    let first = model.logits.greedy(&model.a)?;
    emit(first)?;
    history.push(first);
    if p.stop.contains(&first) {
        return Ok(("stop", stats));
    }
    while history.len() < end {
        debug_assert_eq!(model.pos + 1, history.len());
        let guess = draft.propose(
            model,
            &history,
            hidden_row,
            (end - history.len()).min(ROWS) - 1,
        )?;
        let mut input = vec![history[history.len() - 1]];
        input.extend_from_slice(&guess);
        let predictions = model.verify(&input)?;
        let keep = verified(&guess, &predictions);
        stats.proposed += guess.len();
        stats.passes += 1;
        // KV rows after the accepted prefix are overwritten on the next pass.
        model.pos -= input.len() - keep;
        hidden_row = keep - 1;
        for (i, &token) in predictions[..keep].iter().enumerate() {
            emit(token)?;
            history.push(token);
            stats.accepted += usize::from(i + 1 < keep);
            if p.stop.contains(&token) {
                return Ok(("stop", stats));
            }
        }
    }
    Ok(("length", stats))
}

/// Re-score saved fixed-length outputs without placing any proposed future
/// tokens into the verifier. Preserve matrix shapes to isolate causality from
/// changes in floating point accumulation between cuBLAS kernels.
pub(crate) fn audit(path: &str, dir: &str, draft: &Proposer) -> Result<serde_json::Value> {
    #[derive(serde::Deserialize)]
    struct Request {
        prompt: Vec<u32>,
    }
    #[derive(serde::Deserialize)]
    struct Answer {
        tokens: Vec<u32>,
    }
    let mut model = Model::load(path)?;
    let mut reports = Vec::new();
    for i in 0..5 {
        let Request {
            prompt: mut history,
        } = crate::json_file(&format!("{dir}/{i}/request.json"))?;
        let Answer { tokens } = crate::json_file(&format!("{dir}/{i}/answer.json"))?;
        ensure!(
            history.len() == 512 && tokens.len() == 128,
            "wrong audit workload"
        );
        model.pos = 0;
        model.project(&history)?;
        ensure!(
            model.logits.greedy(&model.a)? == tokens[0],
            "first token differs"
        );
        let mut hidden_row = 0;
        history.push(tokens[0]);
        let mut at = 1;
        let mut discarded = 0;
        let mut accepted = 0;
        while at < tokens.len() {
            let guess = draft.propose(
                &model,
                &history,
                hidden_row,
                (tokens.len() - at).min(ROWS) - 1,
            )?;
            let n = guess.len() + 1;
            let pos = history.len() - 1;
            let mut input = vec![0; n];
            input[0] = history[pos];
            let mut used = 0;
            for row in 0..n {
                model.pos = pos;
                let next = model.verify(&input)?[row];
                ensure!(
                    next == tokens[at + row],
                    "non-causal result or bad cache in request {i} token {}",
                    at + row
                );
                used += 1;
                if guess.get(row) != Some(&next) {
                    break;
                }
                input[row + 1] = next;
            }
            model.pos = pos + used;
            hidden_row = used - 1;
            history.extend_from_slice(&tokens[at..at + used]);
            at += used;
            discarded += n - used;
            accepted += used - 1;
        }
        ensure!(
            discarded > 0 && accepted > 0,
            "audit needs both hits and misses"
        );
        reports.push(
            serde_json::json!({"case":i,"verified":at,"discarded":discarded,"accepted":accepted}),
        );
    }
    Ok(serde_json::json!(reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suffix_search_prefers_longest_then_latest_and_respects_budget() {
        let draft = |h: &[u32], n| Draft::default().propose(h, n);
        assert!(draft(&[4], 7).is_empty());
        assert_eq!(draft(&[4, 5, 8, 4, 5, 9, 4, 5], 1), &[9]);
        assert_eq!(draft(&[4, 5, 8, 5, 9, 4, 5], 2), &[8, 5]);
        assert!(draft(&[4, 4], 0).is_empty());
    }
    #[test]
    fn prior_requires_stronger_match_and_respects_budget() {
        let mut draft = Draft::default();
        draft.0.insert(vec![2, 3], 9);
        draft.0.insert(vec![9], 8);
        assert_eq!(draft.propose(&[3, 5, 2, 3], 2), [9, 8]);
        assert_eq!(draft.propose(&[3, 5, 2, 3], 1), [9]);
        assert_eq!(draft.propose(&[2, 3, 5, 2, 3], 1), [5]);
        assert!(draft.propose(&[2, 3], 0).is_empty());
    }
    #[test]
    fn only_matching_prefix_and_first_target_prediction_survive() {
        assert_eq!(verified(&[], &[7]), 1);
        assert_eq!(verified(&[1, 2], &[9, 2, 3]), 1);
        assert_eq!(verified(&[1, 2], &[1, 9, 3]), 2);
        assert_eq!(verified(&[1, 2], &[1, 2, 3]), 3);
    }
}
