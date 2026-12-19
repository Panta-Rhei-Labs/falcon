pub use ultrafast_kernels::{CONTEXT, FEATURES, H, VOCAB};
pub(crate) const FF: usize = 10240;
pub(crate) const LAYERS: usize = 42;
pub(crate) const PLE: usize = 256;
pub(crate) const CHUNK: usize = 256;
pub(crate) const KV_LAYERS: usize = 24;
pub(crate) const HEADER_SHA: &str =
    "0e2afcbea913d0136ba0311f469f4ec0e80db5de4d39f95cfe38f9a3521f4f66";

pub(crate) fn global(i: usize) -> bool {
    (i + 1).is_multiple_of(6)
}
pub(crate) fn dim(i: usize) -> usize {
    if global(i) { 512 } else { 256 }
}
const _: () = assert!(FEATURES == LAYERS * PLE);
