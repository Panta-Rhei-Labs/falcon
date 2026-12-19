//! The assistant owns scratch space but never mutates target weights or KV.
use super::{Buffer, H, Model, VOCAB, Weights};
use anyhow::{Context, Result, ensure};
use std::os::unix::fs::FileExt;

const WIDTH: usize = 256;
const INNER: usize = 2048;
const HEADER: &str = "5166d1e132a9e18ad00d463fd5f27227013761a75a55e123e121c4d596836b46";

struct Layer {
    dim: usize,
    norm: Buffer,
    q: Buffer,
    q_norm: Buffer,
    out: Buffer,
    post: Buffer,
    pre_ff: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    post_ff: Buffer,
    scalar: Buffer,
}

impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let dim = if i == 3 { 512 } else { 256 };
        let load = |name: &str, shape: &[u64]| w.load(&format!("model.layers.{i}.{name}"), shape);
        let h = WIDTH as u64;
        let f = INNER as u64;
        let d = dim as u64;
        Ok(Self {
            dim,
            norm: load("input_layernorm.weight", &[h])?,
            q: load("self_attn.q_proj.weight", &[4 * d, h])?,
            q_norm: load("self_attn.q_norm.weight", &[d])?,
            out: load("self_attn.o_proj.weight", &[h, 4 * d])?,
            post: load("post_attention_layernorm.weight", &[h])?,
            pre_ff: load("pre_feedforward_layernorm.weight", &[h])?,
            gate: load("mlp.gate_proj.weight", &[f, h])?,
            up: load("mlp.up_proj.weight", &[f, h])?,
            down: load("mlp.down_proj.weight", &[h, f])?,
            post_ff: load("post_feedforward_layernorm.weight", &[h])?,
            scalar: load("layer_scalar", &[1])?,
        })
    }
}

fn ordering(w: &Weights) -> Result<TokenOrder> {
    let t = w
        .tensors
        .get("masked_embedding.token_ordering")
        .context("missing token order")?;
    ensure!(
        t.dtype == "I64" && t.shape == [VOCAB as u64],
        "invalid token order"
    );
    let mut bytes = vec![0; 8 * VOCAB];
    w.file
        .read_exact_at(&mut bytes, w.start + t.data_offsets[0])?;
    let ids = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&chunk| u32::try_from(u64::from_le_bytes(chunk)))
        .collect::<Result<Vec<_>, _>>()?;
    TokenOrder::new(&ids)
}

pub(crate) struct Assistant {
    pre: Buffer,
    post: Buffer,
    layers: Vec<Layer>,
    norm: Buffer,
    clusters: Buffer,
    head: Buffer,
    order: TokenOrder,
    input: Buffer,
    state: Buffer,
    x: Buffer,
    tmp: Buffer,
    a: Buffer,
    b: Buffer,
    tiles: Buffer,
    partial: Buffer,
    selected: Buffer,
    pub(super) depth: usize,
}

impl Assistant {
    pub(crate) fn load(path: &str, depth: usize) -> Result<Self> {
        ensure!(
            (1..super::speculative::ROWS).contains(&depth),
            "invalid draft depth"
        );
        let w = Weights::pinned(path, HEADER, 159138208, "")?;
        Ok(Self {
            pre: w.load("pre_projection.weight", &[256, 5120])?,
            post: w.load("post_projection.weight", &[2560, 256])?,
            layers: (0..4).map(|i| Layer::load(&w, i)).collect::<Result<_>>()?,
            norm: w.load("model.norm.weight", &[256])?,
            clusters: w.load("masked_embedding.centroids.weight", &[2048, 256])?,
            head: w.load("model.embed_tokens.weight", &[VOCAB as u64, 256])?,
            order: ordering(&w)?,
            input: Buffer::new(2 * H)?,
            state: Buffer::new(H)?,
            x: Buffer::new(WIDTH)?,
            tmp: Buffer::new(WIDTH)?,
            a: Buffer::new(INNER)?,
            b: Buffer::new(INNER)?,
            // Four heads, 64 positions per tile, FP32 vector plus two statistics.
            tiles: Buffer::new(2 * 4 * super::CONTEXT.div_ceil(64) * (512 + 2))?,
            partial: Buffer::new(4096)?,
            selected: Buffer::new(64)?,
            depth,
        })
    }

    fn step(&self, target: &Model, token: u32, hidden: &Buffer, row: usize) -> Result<u32> {
        let linear = |out, input, w, k, n| target.blas.linear(out, input, w, 1, k, n);
        let (x, tmp, a, b) = (&self.x, &self.tmp, &self.a, &self.b);
        self.input.combine(&target.head, token, hidden, row)?;
        linear(x, &self.input, &self.pre, 2 * H, WIDTH)?;
        for l in &self.layers {
            let d = l.dim;
            // Last local and global KV-producing target layers respectively.
            let cache = &target.cache[if d == 256 { 22 } else { 23 }];
            tmp.normalize(x, 1, WIDTH, Some(&l.norm), false, None)?;
            linear(a, tmp, &l.q, WIDTH, 4 * d)?;
            a.normalize(a, 4, d, Some(&l.q_norm), false, None)?;
            b.cross(a, cache, target.pos, &self.tiles)?;
            linear(tmp, b, &l.out, 4 * d, WIDTH)?;
            x.normalize(tmp, 1, WIDTH, Some(&l.post), true, None)?;
            tmp.normalize(x, 1, WIDTH, Some(&l.pre_ff), false, None)?;
            linear(a, tmp, &l.gate, WIDTH, INNER)?;
            linear(b, tmp, &l.up, WIDTH, INNER)?;
            a.gate(b, 1, INNER, INNER, 0)?;
            linear(tmp, a, &l.down, INNER, WIDTH)?;
            x.normalize(tmp, 1, WIDTH, Some(&l.post_ff), true, Some(&l.scalar))?;
        }
        tmp.normalize(x, 1, WIDTH, Some(&self.norm), false, None)?;
        linear(&self.state, tmp, &self.post, WIDTH, H)?;
        linear(a, tmp, &self.clusters, WIDTH, 2048)?;
        tmp.sparse(&self.head, &self.order, a, &self.selected, &self.partial)
    }

    pub(super) fn propose(
        &self,
        target: &Model,
        token: u32,
        row: usize,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let mut result = Vec::with_capacity(self.depth);
        for _ in 0..limit.min(self.depth) {
            let next = match result.last() {
                None => self.step(target, token, &target.tmp, row)?,
                Some(&id) => self.step(target, id, &self.state, 0)?,
            };
            result.push(next);
        }
        Ok(result)
    }
}

use ultrafast_kernels::TokenOrder;
