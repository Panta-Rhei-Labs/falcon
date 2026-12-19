//! CUDA primitives specialized for the Gemma 4 E4B kernel shapes.
//! All calls enqueue on the default stream of the calling thread.
mod blas;
mod buffer;
mod ffi;
pub use blas::Blas;
pub use buffer::{Buffer, Cache, TokenOrder};

// Fixed in the CUDA source. Callers must use the same layout.
pub const H: usize = 2560;
pub const FEATURES: usize = 10752;
pub const VOCAB: usize = 262144;
pub const CONTEXT: usize = 2048;
pub const MAX_ROWS: usize = 16;
