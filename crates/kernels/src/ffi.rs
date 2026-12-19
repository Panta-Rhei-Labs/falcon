use anyhow::{Result, ensure};
use std::ffi::c_void;
pub(crate) type Ptr = *mut u16;
pub(crate) type Handle = *mut c_void;
unsafe extern "C" {
    pub(crate) fn embed(
        x: Ptr,
        a: Ptr,
        head: Ptr,
        lookup: Ptr,
        ids: *const u32,
        indices: *const u32,
        rows: i32,
    ) -> i32;
    pub(crate) fn cross_attention(
        out: Ptr,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        dim: i32,
        length: i32,
        tiles: Ptr,
    ) -> i32;
    pub(crate) fn combine(out: Ptr, embedding: Ptr, state: Ptr) -> i32;
    pub(crate) fn sparse_id(
        x: Ptr,
        w: Ptr,
        order: Ptr,
        logits: Ptr,
        clusters: Ptr,
        partial: Ptr,
        id: *mut u32,
    ) -> i32;
    pub(crate) fn greedy_ids(logits: Ptr, partial: Ptr, ids: *mut u32, rows: i32) -> i32;
    pub(crate) fn cudaMalloc(p: *mut Ptr, bytes: usize) -> i32;
    pub(crate) fn cudaFree(p: Ptr) -> i32;
    pub(crate) fn cudaMemcpy(dst: Ptr, src: *const u16, bytes: usize, kind: i32) -> i32;
    pub(crate) fn cublasCreate_v2(h: *mut Handle) -> i32;
    pub(crate) fn cublasDestroy_v2(h: Handle) -> i32;
    pub(crate) fn gemm(
        h: Handle,
        out: Ptr,
        x: Ptr,
        w: Ptr,
        rows: i32,
        input: i32,
        cols: i32,
    ) -> i32;
    pub(crate) fn rms(
        out: Ptr,
        x: Ptr,
        scale: Ptr,
        res: Ptr,
        scalar: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    pub(crate) fn scale(x: Ptr, identity: Ptr, factor: f32, n: i32) -> i32;
    pub(crate) fn rotary(x: Ptr, rows: i32, heads: i32, dim: i32, pos: i32) -> i32;
    pub(crate) fn matrix_attention(
        handle: Handle,
        out: Ptr,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        scores: Ptr,
        rows: i32,
        dim: i32,
        length: i32,
    ) -> i32;
    pub(crate) fn attention(out: Ptr, q: Ptr, k: Ptr, v: Ptr, rows: i32, dim: i32, pos: i32)
    -> i32;
    pub(crate) fn gate(g: Ptr, up: Ptr, rows: i32, width: i32, stride: i32) -> i32;
}

pub(crate) fn check(code: i32, op: &str) -> Result<()> {
    ensure!(code == 0, "{op} failed with code {code}");
    Ok(())
}
