//! Demand-load immutable per-layer embedding rows. Only weights survive a request.
use super::{Buffer, CHUNK, FEATURES, VOCAB, Weights};
use anyhow::{Result, ensure};
use std::{fs::File, os::unix::fs::FileExt};

const CAPACITY: usize = 8192;
const MISSING: u32 = u32::MAX;
const ROW_BYTES: usize = FEATURES * 2;

struct Directory {
    slots: Vec<u32>,
    next: usize,
}

impl Directory {
    fn new() -> Self {
        Self {
            slots: vec![MISSING; VOCAB],
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.slots.fill(MISSING);
        self.next = 0;
    }

    fn resolve(&mut self, ids: &[u32], indices: &mut [u32], misses: &mut Vec<u32>) {
        // Keep every reference in this launch valid, even at capacity.
        if self.next + ids.len() > CAPACITY {
            self.clear();
        }
        misses.clear();
        for (&id, index) in ids.iter().zip(indices) {
            let slot = &mut self.slots[id as usize];
            if *slot == MISSING {
                *slot = self.next as u32;
                self.next += 1;
                misses.push(id);
            }
            *index = *slot;
        }
    }
}

pub(super) struct Embeddings {
    rows: Buffer,
    cache: Option<RowCache>,
}

struct RowCache {
    file: File,
    offset: u64,
    directory: Directory,
    staging: Vec<u8>,
    misses: Vec<u32>,
}

impl Embeddings {
    pub fn load(weights: &Weights) -> Result<Self> {
        let name = "embed_tokens_per_layer.weight";
        let shape = [VOCAB as u64, FEATURES as u64];
        if !cfg!(feature = "embedding-cache") {
            return Ok(Self {
                rows: weights.load(name, &shape)?,
                cache: None,
            });
        }
        Ok(Self {
            rows: Buffer::new(CAPACITY * FEATURES)?,
            cache: Some(RowCache {
                file: weights.file.try_clone()?,
                offset: weights.offset(name, &shape)?,
                directory: Directory::new(),
                staging: vec![0; CHUNK * ROW_BYTES],
                misses: Vec::with_capacity(CHUNK),
            }),
        })
    }

    pub fn embed(&mut self, x: &Buffer, a: &Buffer, head: &Buffer, ids: &[u32]) -> Result<()> {
        let Some(cache) = &mut self.cache else {
            return x.embed(a, head, &self.rows, ids, ids);
        };
        ensure!(
            (1..=CHUNK).contains(&ids.len()) && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid embedding IDs"
        );
        let mut indices = [0; CHUNK];
        cache
            .directory
            .resolve(ids, &mut indices[..ids.len()], &mut cache.misses);
        if !cache.misses.is_empty()
            && let Err(error) = cache.fill(&self.rows)
        {
            cache.directory.clear();
            return Err(error);
        }
        x.embed(a, head, &self.rows, ids, &indices[..ids.len()])
    }
}

impl RowCache {
    fn fill(&mut self, rows: &Buffer) -> Result<()> {
        let bytes = &mut self.staging[..self.misses.len() * ROW_BYTES];
        for (&id, row) in self.misses.iter().zip(bytes.as_chunks_mut::<ROW_BYTES>().0) {
            self.file
                .read_exact_at(row, self.offset + u64::from(id) * ROW_BYTES as u64)?;
        }
        rows.upload((self.directory.next - self.misses.len()) * FEATURES, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_distinct_rows_once_and_reset_before_wrap() {
        let mut dir = Directory::new();
        let mut misses = vec![];
        let mut rows = [0; 3];
        let last = (VOCAB - 1) as u32;
        dir.resolve(&[last, 1, last], &mut rows, &mut misses);
        assert_eq!(rows, [0, 1, 0]);
        assert_eq!(misses, [last, 1]);
        dir.resolve(&[1, last, 2], &mut rows, &mut misses);
        assert_eq!(rows, [1, 0, 2]);
        assert_eq!(misses, [2]);
        dir.next = CAPACITY - 1;
        dir.resolve(&[1, last, 1], &mut rows, &mut misses);
        assert_eq!(rows, [0, 1, 0]);
        assert_eq!(misses, [1, last]);
        assert_eq!(dir.slots[2], MISSING);
    }
}
