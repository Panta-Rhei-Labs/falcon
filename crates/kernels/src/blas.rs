use crate::{Buffer, ffi::*};
use anyhow::{Result, ensure};
use std::ptr::null_mut;
pub struct Blas(pub(crate) Handle);
impl Blas {
    pub fn new() -> Result<Self> {
        let mut h = null_mut();
        // SAFETY: the library initializes the handle on success. It stays on this thread.
        check(unsafe { cublasCreate_v2(&mut h) }, "cublasCreate")?;
        Ok(Self(h))
    }

    pub fn linear(
        &self,
        y: &Buffer,
        x: &Buffer,
        w: &Buffer,
        rows: usize,
        input: usize,
        cols: usize,
    ) -> Result<()> {
        ensure!(
            [rows, input, cols]
                .iter()
                .all(|&n| (1..=262144).contains(&n)),
            "invalid GEMM dimensions"
        );
        let dst = y.at(0, rows * cols);
        let src = x.at(0, rows * input);
        let weight = w.at(0, cols * input);
        // SAFETY: all three matrix extents were checked above. No transposed output aliasing.
        check(
            unsafe {
                gemm(
                    self.0,
                    dst,
                    src,
                    weight,
                    rows as i32,
                    input as i32,
                    cols as i32,
                )
            },
            "cublasGemmEx",
        )
    }
}
impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: a unique live handle is consumed once.
        unsafe {
            cublasDestroy_v2(self.0);
        }
    }
}
