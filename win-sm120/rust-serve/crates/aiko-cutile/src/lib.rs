//! Pure-Rust multi-arch CUDA Tile IR compiler, disk cubin cache, and reusable kernels
//! built on NVIDIA's `cutile-ir` (`NVIDIA/cuda-rust`) + `tileiras`.
//!
//! Zero `libclang`, zero LLVM/MLIR, zero Python dependencies.

pub mod compiler;
pub mod kernels;

pub use compiler::{CompiledCubin, TileIrCompiler, TileIrStatus};
pub use cutile_ir::bytecode::BytecodeVersion;
pub use cutile_ir::ir::Module;
