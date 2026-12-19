use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Engine {
    Vllm,
    LlamaCpp,
    Rust,
}

#[derive(Deserialize)]
struct Sample {
    id: String,
    input_tokens: u32,
    output_tokens: u32,
    ttft_ms: f64,
    elapsed_ms: f64,
    ok: bool,
}

#[derive(Deserialize)]
pub struct Block {
    engine: Engine,
    peak_mib: u32,
    samples: Vec<Sample>,
}

#[derive(Default)]
struct Stats {
    rounds: Vec<f64>,
    elapsed: Vec<f64>,
    ttft: Vec<f64>,
    decode: Vec<f64>,
    peak: u32,
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[sorted.len() / 2].midpoint(sorted[(sorted.len() - 1) / 2])
}

impl Stats {
    fn add(&mut self, block: &Block, trace: &[Sample]) -> Result<()> {
        ensure!(
            block.peak_mib > 0 && block.samples.len() == trace.len(),
            "missing memory or incomplete trace"
        );
        let mut times = Vec::new();
        for (s, expected) in block.samples.iter().zip(trace) {
            ensure!(
                s.id == expected.id && s.ok && s.input_tokens == 512 && s.output_tokens == 128,
                "mismatched or failed request {}",
                s.id
            );
            ensure!(
                s.ttft_ms > 0.0 && s.elapsed_ms > s.ttft_ms && s.elapsed_ms.is_finite(),
                "invalid clock values"
            );
            times.push(s.elapsed_ms);
            self.ttft.push(s.ttft_ms);
            self.decode.push(127_000.0 / (s.elapsed_ms - s.ttft_ms));
        }
        self.rounds.push(median(&times));
        self.elapsed.extend(times);
        self.peak = self.peak.max(block.peak_mib);
        Ok(())
    }

    fn p95(&self) -> f64 {
        let mut times = self.elapsed.clone();
        times.sort_unstable_by(f64::total_cmp);
        times[(times.len() * 95).div_ceil(100) - 1]
    }

    fn report(&self) -> Value {
        json!({
            "round_medians_ms": self.rounds,
            "median_of_round_medians_ms": median(&self.rounds),
            "p95_ms": self.p95(), "median_ttft_ms": median(&self.ttft),
            "median_decode_tokens_per_second": median(&self.decode),
            "peak_mib": self.peak, "requests": self.elapsed.len()
        })
    }

    fn beats(&self, baseline: &Self) -> bool {
        median(&self.ttft) < median(&baseline.ttft)
            && self.p95() < baseline.p95()
            && median(&self.rounds) < median(&baseline.rounds)
            && self.rounds.iter().zip(&baseline.rounds).all(|(a, b)| a < b)
    }
}

pub fn compare(blocks: Vec<Block>) -> Result<Value> {
    use Engine::*;
    let orders = [
        [Vllm, LlamaCpp, Rust],
        [LlamaCpp, Rust, Vllm],
        [Rust, Vllm, LlamaCpp],
        [Rust, LlamaCpp, Vllm],
        [LlamaCpp, Vllm, Rust],
        [Vllm, Rust, LlamaCpp],
    ];
    ensure!(blocks.len() == 18, "expected six rounds of three engines");
    let trace = &blocks[0].samples;
    let mut ids = std::collections::HashSet::new();
    ensure!(
        trace.len() == 32
            && trace
                .iter()
                .all(|s| !s.id.trim().is_empty() && ids.insert(&s.id)),
        "expected 32 unique prompt IDs"
    );
    let (mut v, mut l, mut r) = (Stats::default(), Stats::default(), Stats::default());
    for (block, engine) in blocks.iter().zip(orders.into_iter().flatten()) {
        ensure!(
            block.engine == engine,
            "incorrect order, expected {engine:?}"
        );
        let stats = match engine {
            Vllm => &mut v,
            LlamaCpp => &mut l,
            Rust => &mut r,
        };
        stats.add(block, trace)?;
    }
    Ok(json!({"timing_gate_passed": r.beats(&v) && r.beats(&l),
        "vllm": v.report(), "llama_cpp": l.report(), "rust": r.report()}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Vec<Block> {
        "vlrlrvrvlrlvlvrvrl"
            .chars()
            .map(|ch| Block {
                engine: match ch {
                    'v' => Engine::Vllm,
                    'l' => Engine::LlamaCpp,
                    _ => Engine::Rust,
                },
                peak_mib: 14000,
                samples: (0..32)
                    .map(|i| Sample {
                        id: i.to_string(),
                        input_tokens: 512,
                        output_tokens: 128,
                        ok: true,
                        ttft_ms: if ch == 'r' { 50.0 } else { 60.0 },
                        elapsed_ms: if ch == 'r' { 1000.0 } else { 1100.0 },
                    })
                    .collect(),
            })
            .collect()
    }
    #[test]
    fn one_tied_round_prevents_a_win() {
        let result = compare(fixture()).unwrap();
        assert_eq!(result["timing_gate_passed"], true);
        assert_eq!(result["rust"]["requests"], 192);
        let mut blocks = fixture();
        for s in &mut blocks[2].samples {
            s.elapsed_ms = 1100.0;
        }
        assert_eq!(compare(blocks).unwrap()["timing_gate_passed"], false);
    }
    #[test]
    fn median_alone_does_not_win() {
        let mut blocks = fixture();
        for block in blocks.iter_mut().filter(|b| b.engine == Engine::Rust) {
            for sample in &mut block.samples {
                sample.ttft_ms = 60.;
            }
        }
        assert_eq!(compare(blocks).unwrap()["timing_gate_passed"], false);
        let mut blocks = fixture();
        for block in blocks.iter_mut().filter(|b| b.engine == Engine::Rust) {
            for sample in &mut block.samples[..2] {
                sample.elapsed_ms = 1120.;
            }
        }
        assert_eq!(compare(blocks).unwrap()["timing_gate_passed"], false);
    }

    #[test]
    fn rejects_unmatched_work() {
        let mut blocks = fixture();
        blocks[5].samples[1].output_tokens = 1;
        assert!(compare(blocks).is_err());
        let mut blocks = fixture();
        blocks.swap(0, 1);
        assert!(compare(blocks).is_err());
        let mut blocks = fixture();
        blocks[3].samples[2].ok = false;
        assert!(compare(blocks).is_err());
    }
}
