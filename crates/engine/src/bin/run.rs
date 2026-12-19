use anyhow::{Context, Result};
use clap::Parser;
use std::{
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};
use ultrafast_engine::{Drafting, Engine, tokenizer};

/// Stream one greedy answer from Gemma 4 E4B IT.
#[derive(Parser)]
struct Args {
    /// Directory containing the model, tokenizer and generation config.
    #[arg(long, default_value = "data/gemma")]
    model: PathBuf,
    /// Directory containing the MTP assistant.
    #[arg(long, default_value = "data/assistant")]
    assistant: PathBuf,
    /// Disable speculative decoding.
    #[arg(long)]
    serial: bool,
    #[arg(long, default_value_t = 256)]
    limit: usize,
    #[arg(long, short)]
    prompt: String,
    /// Print the rendered token IDs and stop IDs without loading CUDA weights.
    #[arg(long)]
    tokenize_only: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tokenizer = tokenizer::load(&args.model)?;
    let prompt = tokenizer::prompt(&tokenizer, &args.model, &args.prompt, args.limit)?;
    if args.tokenize_only {
        println!(
            "{}",
            serde_json::json!({"ids":prompt.ids,"stop":prompt.stop})
        );
        return Ok(());
    }
    let assistant = args.assistant.join("model.safetensors");
    let mode = if args.serial {
        Drafting::Serial
    } else {
        Drafting::Assistant {
            path: assistant.to_str().context("invalid assistant path")?,
            depth: 10,
        }
    };
    let model = args.model.join("model.safetensors");
    let mut engine = Engine::load(model.to_str().context("invalid model path")?, mode)?;
    let mut stream = tokenizer.decode_stream(true);
    let mut output = std::io::stdout().lock();
    let mut count = 0usize;
    let mut first = None;
    let mut last = Duration::ZERO;
    let start = Instant::now();
    let result = engine.generate(&prompt, args.limit, false, |token| {
        last = start.elapsed();
        first.get_or_insert(last);
        count += 1;
        if let Some(text) = stream.step(token).map_err(anyhow::Error::from_boxed)? {
            write!(output, "{text}")?;
            output.flush()?;
        }
        Ok(())
    })?;
    writeln!(output)?;
    let first = first.context("empty generation")?;
    let rate = if last > first {
        format!(
            "{:.1} tok/s",
            (count - 1) as f64 / (last - first).as_secs_f64()
        )
    } else {
        "n/a".to_owned()
    };
    eprintln!(
        "{count} tokens · {rate} · TTFT {:.1} ms · {:.1} ms · {}",
        first.as_secs_f64() * 1000.,
        last.as_secs_f64() * 1000.,
        result.finish
    );
    Ok(())
}
