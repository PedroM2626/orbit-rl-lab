//! What the GPU kernels and the host agree on. Both sides compile this file.

/// Start of each environment's block of device memory: a bump allocator for the heap
/// the state's collections live in. The `State` follows at `STATE_OFFSET`.
#[cfg_attr(not(target_arch = "nvptx64"), allow(dead_code))]
#[repr(C)]
pub struct SlabHeader {
    /// Address of the next free byte.
    pub next: u64,
    /// One past the last byte of the block.
    pub end: u64,
}
/// Where the `State` starts inside a block.
pub const STATE_OFFSET: usize = 64;
/// The device global `MRL_HEAP`: where the blocks are, for the allocator.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Heap {
    pub base: u64,
    pub stride: u64,
    /// When nonzero, the address of each thread's block, in place of `base` and `stride`.
    pub table: u64,
}

/// The device global `MRL_PANIC`: threads that panicked, the line, and the end of the
/// file name as bytes.
pub const PANIC_WORDS: usize = 18;

/// The sizes and offsets that must match between the host and device builds.
pub const LAYOUT_WORDS: usize = 18;

/// Side of the square of pixels one thread rasterizes.
pub const TILE: usize = 8;
/// A projected triangle in the scene buffer: x, y and depth of three corners, then RGB.
pub const TRIANGLE_FLOATS: usize = 12;
/// Floats of `State::avatar_features`.
#[cfg_attr(not(target_arch = "nvptx64"), allow(dead_code))]
pub const AVATAR_DIM: usize = 32;
