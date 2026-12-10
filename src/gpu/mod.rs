//! The batch stepped on an NVIDIA GPU (feature `gpu`, built by `tools/build.ps1 -Gpu`).
//!
//! The kernels in `gpu_kernels.rs` run the simulator sources compiled for the GPU. The
//! level is compiled here and the device clones it into its own memory; each environment's
//! state lives on the device in a block of its own. Every copy between the two goes through
//! `Clone`, in page-locked memory both can read, so pointers are never rewritten by hand.

/// Calls a driver function and names it in the error.
macro_rules! cu {
    ($gpu:expr, $function:ident($($arg:expr),*)) => {
        $gpu.driver.check(stringify!($function), ($gpu.driver.$function)($($arg),*))
    };
}

mod arena;
mod batch;
mod cuda;
mod ffi;

pub use batch::GpuBatch;
