use super::{Buffer, HEADER_SHA};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, os::unix::fs::FileExt};
#[derive(Deserialize)]
pub(crate) struct Tensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) data_offsets: [u64; 2],
}

pub(crate) fn read_header(
    file: &mut File,
    expected_sha: &str,
) -> Result<(u64, BTreeMap<String, Tensor>)> {
    let mut length = [0u8; 8];
    file.read_exact(&mut length)?;
    let size = u64::from_le_bytes(length);
    ensure!(
        (2..=100_000_000).contains(&size),
        "invalid safetensors header length"
    );
    let mut bytes = length.to_vec();
    file.take(size).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == size + 8 && format!("{:x}", Sha256::digest(&bytes)) == expected_sha,
        "incomplete or different checkpoint header"
    );
    let mut raw: BTreeMap<String, Value> = serde_json::from_slice(&bytes[8..])?;
    raw.remove("__metadata__");
    let tensors = raw
        .into_iter()
        .map(|(name, value)| Ok((name, serde_json::from_value(value)?)))
        .collect::<Result<_>>()?;
    Ok((size, tensors))
}
pub(crate) struct Weights {
    prefix: &'static str,
    pub(crate) file: File,
    pub(crate) start: u64,
    pub(crate) tensors: BTreeMap<String, Tensor>,
}

impl Weights {
    pub(crate) fn open(path: &str) -> Result<Self> {
        Self::pinned(path, HEADER_SHA, 15992595884, "model.language_model.")
    }
    pub(crate) fn pinned(path: &str, header: &str, len: u64, prefix: &'static str) -> Result<Self> {
        let mut file = File::open(path)?;
        let (size, tensors) = read_header(&mut file, header)?;
        ensure!(file.metadata()?.len() == len, "wrong checkpoint size");
        Ok(Self {
            file,
            start: size + 8,
            prefix,
            tensors,
        })
    }

    pub(crate) fn offset(&self, name: &str, shape: &[u64]) -> Result<u64> {
        let t = self
            .tensors
            .get(&format!("{}{name}", self.prefix))
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dtype == "BF16"
                && t.shape == shape
                && t.data_offsets[1] - t.data_offsets[0] == shape.iter().product::<u64>() * 2,
            "wrong shape for {name}"
        );
        Ok(self.start + t.data_offsets[0])
    }

    pub(crate) fn load(&self, name: &str, shape: &[u64]) -> Result<Buffer> {
        let offset = self.offset(name, shape)?;
        let n = shape.iter().product::<u64>() as usize;
        let out = Buffer::new(n)?;
        let mut block = vec![0; (n * 2).min(8 << 20)];
        for i in (0..n * 2).step_by(block.len()) {
            let len = block.len().min(n * 2 - i);
            self.file
                .read_exact_at(&mut block[..len], offset + i as u64)?;
            out.upload(i / 2, &block[..len])?;
        }
        Ok(out)
    }
}
