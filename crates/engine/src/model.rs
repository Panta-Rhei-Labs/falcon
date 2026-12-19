use super::{
    Blas, Buffer, Weights,
    config::*,
    embeddings,
    kv_cache::{Cache, owner},
    speculative,
};
use anyhow::{Result, ensure};
struct Layer {
    input_norm: Buffer,
    q: Buffer,
    q_norm: Buffer,
    kv: Option<(Buffer, Buffer, Buffer)>,
    out: Buffer,
    post_attn: Buffer,
    pre_ff: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    post_ff: Buffer,
    input_gate: Buffer,
    project: Buffer,
    post_ple: Buffer,
    scalar: Buffer,
}

impl Layer {
    fn load(weights: &Weights, i: usize) -> Result<Self> {
        let d = dim(i) as u64;
        let h = H as u64;
        let f = FF as u64;
        let p = PLE as u64;
        let load = |name: &str, shape: &[u64]| weights.load(&format!("layers.{i}.{name}"), shape);
        Ok(Self {
            input_norm: load("input_layernorm.weight", &[h])?,
            q: load("self_attn.q_proj.weight", &[8 * d, h])?,
            q_norm: load("self_attn.q_norm.weight", &[d])?,
            kv: if i < KV_LAYERS {
                Some((
                    load("self_attn.k_proj.weight", &[2 * d, h])?,
                    load("self_attn.v_proj.weight", &[2 * d, h])?,
                    load("self_attn.k_norm.weight", &[d])?,
                ))
            } else {
                None
            },
            out: load("self_attn.o_proj.weight", &[h, 8 * d])?,
            post_attn: load("post_attention_layernorm.weight", &[h])?,
            pre_ff: load("pre_feedforward_layernorm.weight", &[h])?,
            gate: load("mlp.gate_proj.weight", &[f, h])?,
            up: load("mlp.up_proj.weight", &[f, h])?,
            down: load("mlp.down_proj.weight", &[h, f])?,
            post_ff: load("post_feedforward_layernorm.weight", &[h])?,
            input_gate: load("per_layer_input_gate.weight", &[p, h])?,
            project: load("per_layer_projection.weight", &[h, p])?,
            post_ple: load("post_per_layer_input_norm.weight", &[h])?,
            scalar: load("layer_scalar", &[1])?,
        })
    }
}

// The final layers only read KV. The caller decides which hidden rows
// must survive beyond the last cache-producing layer.
#[derive(Clone, Copy)]
pub(crate) enum Output {
    CacheOnly,
    Last,
    All,
}

pub(crate) struct Model {
    pub(crate) blas: Blas,
    lookup: embeddings::Embeddings,
    pub(crate) head: Buffer,
    pub(crate) norm: Buffer,
    projection: Buffer,
    project_norm: Buffer,
    layers: Vec<Layer>,
    pub(crate) cache: Vec<Cache>,
    pub(crate) pos: usize,
    pub(crate) x: Buffer,
    pub(crate) tmp: Buffer,
    pub(crate) a: Buffer,
    b: Buffer,
    q: Buffer,
    ple: Buffer,
    pub(crate) logits: Buffer,
    pub(crate) verification: Buffer,
}

impl Model {
    pub(crate) fn load(path: &str) -> Result<Self> {
        let blas = Blas::new()?;
        let weights = Weights::open(path)?;
        let embeddings = [VOCAB as u64, H as u64];
        Ok(Self {
            blas,
            lookup: embeddings::Embeddings::load(&weights)?,
            head: weights.load("embed_tokens.weight", &embeddings)?,
            norm: weights.load("norm.weight", &[H as u64])?,
            projection: weights.load(
                "per_layer_model_projection.weight",
                &[FEATURES as u64, H as u64],
            )?,
            project_norm: weights.load("per_layer_projection_norm.weight", &[PLE as u64])?,
            layers: (0..LAYERS)
                .map(|i| Layer::load(&weights, i))
                .collect::<Result<_>>()?,
            cache: (0..KV_LAYERS)
                .map(|i| Cache::new(dim(i)))
                .collect::<Result<_>>()?,
            pos: 0,
            x: Buffer::new(CHUNK * H)?,
            tmp: Buffer::new(CHUNK * H)?,
            a: Buffer::new(CHUNK * FEATURES)?,
            b: Buffer::new(CHUNK * FF)?,
            q: Buffer::new(CHUNK * 4096)?,
            ple: Buffer::new(CHUNK * FEATURES)?,
            logits: Buffer::new(VOCAB)?,
            verification: Buffer::new(speculative::ROWS * VOCAB)?,
        })
    }

    pub(crate) fn forward(&mut self, ids: &[u32], output: Output) -> Result<()> {
        let mut rows = ids.len();
        let mut pos = self.pos;
        ensure!(
            (1..=CHUNK).contains(&rows) && rows + self.pos <= CONTEXT,
            "context overflow"
        );
        let (x, tmp, a, b, q, ple) = (&self.x, &self.tmp, &self.a, &self.b, &self.q, &self.ple);
        self.lookup.embed(x, a, &self.head, ids)?;
        self.blas
            .linear(ple, x, &self.projection, rows, H, FEATURES)?;
        ple.scale(rows * FEATURES, 1.0 / (H as f32).sqrt(), None)?;
        ple.normalize(
            ple,
            rows * LAYERS,
            PLE,
            Some(&self.project_norm),
            false,
            None,
        )?;
        ple.scale(rows * FEATURES, std::f32::consts::FRAC_1_SQRT_2, Some(a))?;

        for (i, l) in self.layers.iter().enumerate() {
            // All subsequent layers read earlier KV caches and never append.
            // Only rows needed for logits or draft state must continue.
            if i == KV_LAYERS {
                match output {
                    Output::CacheOnly => break,
                    Output::Last if rows > 1 => {
                        x.keep_row(rows - 1, H)?;
                        ple.keep_row(rows - 1, FEATURES)?;
                        pos += rows - 1;
                        rows = 1;
                    }
                    _ => {}
                }
            }
            let linear = |out, input, w, k, n| self.blas.linear(out, input, w, rows, k, n);
            let d = dim(i);
            let cache = &self.cache[owner(i)];
            tmp.normalize(x, rows, H, Some(&l.input_norm), false, None)?;
            linear(q, tmp, &l.q, H, 8 * d)?;
            q.normalize(q, rows * 8, d, Some(&l.q_norm), false, None)?;
            if let Some((wk, wv, norm)) = &l.kv {
                linear(a, tmp, wk, H, 2 * d)?;
                linear(b, tmp, wv, H, 2 * d)?;
                cache.append(a, b, norm, rows, self.pos)?;
            }
            a.attend(q, cache, rows, pos, &self.blas, b)?;
            linear(tmp, a, &l.out, 8 * d, H)?;
            x.normalize(tmp, rows, H, Some(&l.post_attn), true, None)?;

            tmp.normalize(x, rows, H, Some(&l.pre_ff), false, None)?;
            linear(a, tmp, &l.gate, H, FF)?;
            linear(b, tmp, &l.up, H, FF)?;
            a.gate(b, rows, FF, FF, 0)?;
            linear(tmp, a, &l.down, FF, H)?;
            x.normalize(tmp, rows, H, Some(&l.post_ff), true, None)?;

            linear(a, x, &l.input_gate, H, PLE)?;
            a.gate(ple, rows, PLE, FEATURES, i * PLE)?;
            linear(tmp, a, &l.project, PLE, H)?;
            x.normalize(tmp, rows, H, Some(&l.post_ple), true, Some(&l.scalar))?;
        }
        self.pos += ids.len();
        Ok(())
    }

    pub(crate) fn project(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(
            !ids.is_empty() && self.pos + ids.len() <= CONTEXT,
            "invalid prompt length"
        );
        let mut chunks = ids.chunks(CHUNK);
        let last = chunks.next_back().expect("nonempty prompt");
        for chunk in chunks {
            self.forward(chunk, Output::CacheOnly)?;
        }
        self.forward(last, Output::Last)?;
        self.tmp
            .normalize(&self.x, 1, H, Some(&self.norm), false, None)?;
        self.blas
            .linear(&self.logits, &self.tmp, &self.head, 1, H, VOCAB)?;
        Ok(())
    }

    pub(crate) fn predict(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.project(ids)?;
        let mut logits = Vec::with_capacity(VOCAB);
        for raw in self.logits.download()? {
            let val = f32::from_bits((raw as u32) << 16);
            ensure!(val.is_finite(), "non-finite output");
            logits.push((val / 30.).tanh() * 30.);
        }
        Ok(logits)
    }
}
