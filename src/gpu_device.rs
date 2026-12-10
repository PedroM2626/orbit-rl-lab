//! Root of the GPU build (`gpu/device`): the simulator modules, unchanged, plus the
//! kernels. The CPU library does not include this file.
#![no_std]
#![feature(prelude_import, abi_gpu_kernel, stdarch_nvptx, asm_experimental_arch)]
#![allow(dead_code, unused_imports, internal_features)]

#[macro_use]
extern crate alloc;
#[macro_use]
extern crate std;

#[prelude_import]
#[allow(unused_imports)]
use std::prelude::*;

mod avatar;
mod collision;
mod level;
mod raster;
mod sim;
mod spline;

mod gpu_abi;
mod gpu_kernels;
