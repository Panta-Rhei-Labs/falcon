use anyhow::{Result, bail};
use serde::Deserialize;
use serde_json::json;
use std::io::{BufRead, Write};
use ultrafast_engine::{Drafting, Engine, Prompt, inspect_mtp, validate_cache, verify};

#[derive(Deserialize)]
struct Request {
    #[serde(flatten)]
    prompt: Prompt,
    limit: usize,
    #[serde(default)]
    serial: bool,
}

fn drafting(args: &[String]) -> Result<Drafting<'_>> {
    Ok(match args {
        [] => Drafting::Serial,
        [flag] if flag == "--lookup" => Drafting::Lookup(None),
        [flag, file] if flag == "--lookup" => Drafting::Lookup(Some(file)),
        [flag, path, depth] if flag == "--mtp" => Drafting::Assistant {
            path,
            depth: depth.parse()?,
        },
        _ => bail!("expected --lookup [TABLE] or --mtp ASSISTANT DEPTH"),
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut engine = match args.as_slice() {
        [cmd, path, dir] if cmd == "validate-cache" => {
            println!("{}", validate_cache(path, dir)?);
            return Ok(());
        }
        [cmd, path, assistant, prompts] if cmd == "inspect-mtp" => {
            println!("{}", inspect_mtp(path, assistant, prompts)?);
            return Ok(());
        }
        [cmd, path, dir, rest @ ..] if cmd == "verify" => {
            println!("{}", verify(path, dir, drafting(rest)?)?);
            return Ok(());
        }
        [path, rest @ ..] if !path.starts_with('-') => Engine::load(path, drafting(rest)?)?,
        _ => bail!("usage: worker MODEL [--lookup [TABLE] | --mtp ASSISTANT DEPTH]"),
    };
    let mut out = std::io::stdout().lock();
    writeln!(out, "ready")?;
    out.flush()?;
    for line in std::io::stdin().lock().lines() {
        let r: Request = serde_json::from_str(&line?)?;
        let summary = engine.generate(&r.prompt, r.limit, r.serial, |token| {
            writeln!(out, "{}", json!({"token":token}))?;
            out.flush()?;
            Ok(())
        })?;
        writeln!(out, "{}", serde_json::to_string(&summary)?)?;
        out.flush()?;
    }
    Ok(())
}
