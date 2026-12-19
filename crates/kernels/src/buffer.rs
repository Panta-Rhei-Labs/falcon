use super::{Blas, ffi::*};
use anyhow::{Result, ensure};
use std::ptr::{NonNull, null_mut};

/// Immutable validated permutation, used for indirect device reads.
pub struct TokenOrder(Buffer);
impl TokenOrder {
    pub fn new(ids: &[u32]) -> Result<Self> {
        ensure!(ids.len() == super::VOCAB, "wrong vocabulary size");
        let mut seen = vec![false; ids.len()];
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let i = id as usize;
            ensure!(i < ids.len() && !seen[i], "invalid vocabulary permutation");
            seen[i] = true;
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        let order = Buffer::new(ids.len() * 2)?;
        order.upload(0, &bytes)?;
        Ok(Self(order))
    }
}
pub struct Buffer {
    ptr: NonNull<u16>,
    len: usize,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: only Buffer::new owns this allocation.
        unsafe {
            cudaFree(self.ptr.as_ptr());
        }
    }
}

impl Buffer {
    pub fn new(len: usize) -> Result<Self> {
        let mut ptr = null_mut();
        ensure!(
            len > 0 && len <= isize::MAX as usize / 2,
            "invalid BF16 buffer size"
        );
        // SAFETY: len is bounded, cudaMalloc writes a device pointer.
        check(unsafe { cudaMalloc(&mut ptr, len * 2) }, "cudaMalloc")?;
        Ok(Self {
            ptr: NonNull::new(ptr).expect("nonempty CUDA allocation"),
            len,
        })
    }

    pub(crate) fn at(&self, start: usize, count: usize) -> Ptr {
        assert!(
            start <= self.len && count <= self.len - start,
            "device span out of bounds"
        );
        self.ptr.as_ptr().wrapping_add(start)
    }

    pub fn upload(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len().is_multiple_of(2), "unaligned BF16 byte count");
        let dst = self.at(offset, bytes.len() / 2);
        // SAFETY: cudaMemcpy accepts a byte-addressable host source for this synchronous copy.
        check(
            unsafe { cudaMemcpy(dst, bytes.as_ptr().cast(), bytes.len(), 1) },
            "H2D",
        )
    }

    pub fn keep_row(&self, row: usize, width: usize) -> Result<()> {
        ensure!(row > 0 && width > 0, "invalid compacted row");
        let src = self.at(row * width, width);
        let dst = self.at(0, width);
        // SAFETY: distinct checked rows of the same allocation, ordered
        // with the surrounding kernels on the default CUDA stream.
        check(
            unsafe { cudaMemcpy(dst, src, width * 2, 3) },
            "compact last row",
        )
    }

    pub fn embed(
        &self,
        a: &Buffer,
        head: &Buffer,
        lookup: &Buffer,
        ids: &[u32],
        indices: &[u32],
    ) -> Result<()> {
        use super::{FEATURES, H, VOCAB};
        let n = ids.len();
        ensure!(
            (1..=256).contains(&n)
                && n == indices.len()
                && indices
                    .iter()
                    .all(|&i| (i as usize) < lookup.len / FEATURES)
                && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid embedding IDs"
        );
        // SAFETY: checked all source indices and destination spans. The wrapper
        // copies the IDs by value before returning. Table offsets use size_t.
        check(
            unsafe {
                embed(
                    self.at(0, n * H),
                    a.at(0, n * FEATURES),
                    head.at(0, VOCAB * H),
                    lookup.at(0, lookup.len),
                    ids.as_ptr(),
                    indices.as_ptr(),
                    n as i32,
                )
            },
            "embedding lookup",
        )
    }

    pub fn combine(&self, head: &Buffer, token: u32, state: &Buffer, row: usize) -> Result<()> {
        use super::H;
        let embedding = head.at(token as usize * H, H);
        let hidden = state.at(row * H, H);
        let out = self.at(0, 2 * H);
        // SAFETY: two checked 2,560-element inputs, packed into consecutive rows.
        check(
            unsafe { combine(out, embedding, hidden) },
            "assistant inputs",
        )
    }

    pub fn cross(&self, q: &Buffer, cache: &Cache, length: usize, tiles: &Buffer) -> Result<()> {
        assert!((1..=super::CONTEXT).contains(&length));
        let d = cache.dim;
        let query = q.at(0, 4 * d);
        let out = self.at(0, 4 * d);
        let k = cache.k.at(0, 2 * d * length);
        let v = cache.v.at(0, 2 * d * length);
        // SAFETY: four query heads read only committed positions from two KV heads.
        unsafe {
            check(
                rotary(query, 1, 4, d as i32, length as i32),
                "assistant RoPE",
            )?;
            check(
                cross_attention(
                    out,
                    query,
                    k,
                    v,
                    d as i32,
                    length as i32,
                    tiles.at(0, 2 * 4 * length.div_ceil(64) * (d + 2)),
                ),
                "assistant attention",
            )
        }
    }

    pub fn sparse(
        &self,
        head: &Buffer,
        order: &TokenOrder,
        logits: &Buffer,
        clusters: &Buffer,
        partial: &Buffer,
    ) -> Result<u32> {
        let mut id = u32::MAX;
        // SAFETY: order is a validated permutation of the vocabulary. The scratch
        // starts at aligned cudaMalloc bases and holds 32 u32s and 1,024 Winners.
        check(
            unsafe {
                sparse_id(
                    self.at(0, 256),
                    head.at(0, super::VOCAB * 256),
                    order.0.at(0, 2 * super::VOCAB),
                    logits.at(0, 2048),
                    clusters.at(0, 64),
                    partial.at(0, 4096),
                    &mut id,
                )
            },
            "sparse assistant head",
        )?;
        ensure!((id as usize) < super::VOCAB, "invalid assistant token");
        Ok(id)
    }

    pub fn greedy(&self, scratch: &Buffer) -> Result<u32> {
        let mut id = [0];
        self.select(scratch, &mut id)?;
        Ok(id[0])
    }

    pub fn select(&self, scratch: &Buffer, tokens: &mut [u32]) -> Result<()> {
        let n = tokens.len();
        ensure!(
            (1..=super::MAX_ROWS).contains(&n),
            "invalid selection width"
        );
        let scores = self.at(0, n * super::VOCAB);
        // Per row, reserve 1,024 eight-byte partial winners and one u32 ID.
        let tmp = scratch.at(0, n * (4096 + 2));
        // SAFETY: checked BF16 spans, aligned scratch base and synchronous
        // copy into exactly n writable u32s.
        check(
            unsafe { greedy_ids(scores, tmp, tokens.as_mut_ptr(), n as i32) },
            "greedy selection",
        )?;
        ensure!(
            tokens.iter().all(|&t| (t as usize) < super::VOCAB),
            "non-finite logit"
        );
        Ok(())
    }

    pub fn download(&self) -> Result<Vec<u16>> {
        let mut dst = vec![0; self.len];
        // SAFETY: matching buffer sizes, blocking copy waits for prior kernel writes.
        check(
            unsafe { cudaMemcpy(dst.as_mut_ptr(), self.ptr.as_ptr(), self.len * 2, 2) },
            "D2H",
        )?;
        Ok(dst)
    }

    pub fn normalize(
        &self,
        src: &Buffer,
        rows: usize,
        width: usize,
        weight: Option<&Buffer>,
        residual: bool,
        scalar: Option<&Buffer>,
    ) -> Result<()> {
        ensure!(
            (1..=65536).contains(&rows) && (1..=65536).contains(&width),
            "invalid normalization shape"
        );
        let y = self.at(0, rows * width);
        let x = src.at(0, rows * width);
        let w = weight.map_or(null_mut(), |v| v.at(0, width));
        let f = scalar.map_or(null_mut(), |v| v.at(0, 1));
        let res = if residual { y } else { null_mut() };
        // SAFETY: each block reads its row before writing. In-place normalization is supported.
        check(
            unsafe { rms(y, x, w, res, f, rows as i32, width as i32) },
            "rms",
        )
    }

    pub fn scale(&self, n: usize, factor: f32, identity: Option<&Buffer>) -> Result<()> {
        let x = self.at(0, n);
        let id = identity.map_or(null_mut(), |v| v.at(0, n));
        // SAFETY: both arrays contain n elements if present.
        check(unsafe { scale(x, id, factor, n as i32) }, "scale")
    }

    pub fn gate(
        &self,
        up: &Buffer,
        rows: usize,
        width: usize,
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= 2048 && width > 0 && width <= stride && stride <= 65536,
            "invalid gate shape"
        );
        let g = self.at(0, rows * width);
        let u = up.at(offset, (rows - 1) * stride + width);
        // SAFETY: last strided row and all contiguous gate rows are within bounds.
        check(
            unsafe { gate(g, u, rows as i32, width as i32, stride as i32) },
            "gate",
        )
    }

    pub fn attend(
        &self,
        q: &Buffer,
        cache: &Cache,
        rows: usize,
        pos: usize,
        blas: &Blas,
        scratch: &Buffer,
    ) -> Result<()> {
        let d = cache.dim;
        assert!(
            rows > 0
                && rows <= super::CONTEXT
                && pos <= super::CONTEXT
                && pos + rows <= super::CONTEXT
        );
        let out = self.at(0, rows * 8 * d);
        let query = q.at(0, rows * 8 * d);
        let k = cache.k.at(0, (pos + rows) * 2 * d);
        let v = cache.v.at(0, (pos + rows) * 2 * d);
        // SAFETY: eight query heads share two KV heads. The cache prefix was filled by the model.
        unsafe {
            check(
                rotary(query, rows as i32, 8, d as i32, pos as i32),
                "Q rotation",
            )?;
            let length = pos + rows;
            if rows >= 8 && length <= 1024 && (rows <= 16 || length <= 512) {
                let pitch = length.next_multiple_of(16);
                // FP32 scores and packed BF16 output share scratch.
                // Q holds probabilities after QK.
                let scores = scratch.at(0, rows * 8 * d.max(2 * pitch));
                let query = q.at(0, rows * 8 * d.max(pitch));
                return check(
                    matrix_attention(
                        blas.0,
                        out,
                        query,
                        k,
                        v,
                        scores,
                        rows as i32,
                        d as i32,
                        length as i32,
                    ),
                    "matrix attention",
                );
            }
            check(
                attention(out, query, k, v, rows as i32, d as i32, pos as i32),
                "attention",
            )
        }
    }
}

pub struct Cache {
    k: Buffer,
    v: Buffer,
    dim: usize,
}
impl Cache {
    pub fn new(dim: usize) -> Result<Self> {
        assert!(matches!(dim, 256 | 512));
        let n = super::CONTEXT * 2 * dim;
        Ok(Self {
            k: Buffer::new(n)?,
            v: Buffer::new(n)?,
            dim,
        })
    }

    pub fn append(
        &self,
        k: &Buffer,
        v: &Buffer,
        weight: &Buffer,
        rows: usize,
        pos: usize,
    ) -> Result<()> {
        let d = self.dim;
        ensure!(
            rows > 0 && rows <= super::CONTEXT && pos <= super::CONTEXT - rows,
            "invalid cache append"
        );
        let n = rows * 2 * d;
        let kd = self.k.at(pos * 2 * d, n);
        let vd = self.v.at(pos * 2 * d, n);
        let ks = k.at(0, n);
        let vs = v.at(0, n);
        let w = weight.at(0, d);
        // SAFETY: two KV heads per row and disjoint source/destination blocks, sized above.
        unsafe {
            check(
                rms(
                    kd,
                    ks,
                    w,
                    null_mut(),
                    null_mut(),
                    (2 * rows) as i32,
                    d as i32,
                ),
                "K norm",
            )?;
            check(
                rms(
                    vd,
                    vs,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    (2 * rows) as i32,
                    d as i32,
                ),
                "V norm",
            )?;
            check(
                rotary(kd, rows as i32, 2, d as i32, pos as i32),
                "K rotation",
            )
        }
    }
}
