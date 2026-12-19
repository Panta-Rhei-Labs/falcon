use super::{CONTEXT, Model, Prompt};
use anyhow::{Result, ensure};
pub(crate) fn decode(
    model: &mut Model,
    p: &Prompt,
    max: usize,
    mut emit: impl FnMut(u32) -> Result<()>,
) -> Result<&'static str> {
    ensure!(
        !p.ids.is_empty() && (1..=CONTEXT).contains(&max) && p.ids.len() <= CONTEXT - max,
        "invalid request size"
    );
    model.pos = 0;
    let mut last = None;
    for _ in 0..max {
        let input = last.as_ref().map_or(p.ids.as_slice(), std::slice::from_ref);
        model.project(input)?;
        let token = model.logits.greedy(&model.a)?;
        emit(token)?;
        if p.stop.contains(&token) {
            return Ok("stop");
        }
        last = Some(token);
    }
    Ok("length")
}
