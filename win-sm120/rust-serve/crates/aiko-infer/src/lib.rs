//! 100% pure-Rust + CUDA standalone inference engine for `NemoChonk-Nano-95B-A7B-Preview`.
//!
//! Zero Python, zero LibTorch, zero PyO3. Calls `aiko_kernels.dll` (linking only
//! `cublasLt64_13.dll`) and `nvcuda.dll` directly from Rust.

pub mod abliteration;
pub mod capture;
pub mod config;
pub mod engine;
pub mod kernels_ffi;
pub mod loader;
pub mod model;
pub mod prefix_cache;
pub mod vision;

pub use config::ModelConfig;
pub use engine::{AikoNativeEngine, EngineTelemetrySnapshot, GenerationChunk};
pub use prefix_cache::PrefixCache;
