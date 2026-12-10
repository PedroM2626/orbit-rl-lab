#![no_std]
#![feature(core_float_math, stdarch_nvptx)]
extern crate alloc;

pub use alloc::{borrow, boxed, fmt, format, rc, string, vec};
pub use core::{any, array, cell, cmp, convert, default, hash, iter, marker, mem, ops, ptr, slice};

pub mod f32 {
    pub use core::f32::consts;
}
pub mod f64 {
    pub use core::f64::consts;
}
pub mod collections {
    pub use alloc::collections::*;
    // Only level validation uses these on the host; the GPU never runs it.
    pub use alloc::collections::BTreeMap as HashMap;
    pub use alloc::collections::BTreeSet as HashSet;
}
pub mod sync {
    pub use alloc::sync::Arc;
    pub use core::sync::atomic;
    /// Never filled on the GPU; only so that host-side types name it.
    pub struct OnceLock<T>(core::cell::OnceCell<T>);
    impl<T> OnceLock<T> {
        pub const fn new() -> Self {
            Self(core::cell::OnceCell::new())
        }
        pub fn get_or_init(&self, f: impl FnOnce() -> T) -> &T {
            self.0.get_or_init(f)
        }
        pub fn get(&self) -> Option<&T> {
            self.0.get()
        }
    }
}
/// The GPU has no files: level loading reports that.
pub mod fs {
    use alloc::string::String;
    pub fn read_to_string<P>(_: P) -> Result<String, &'static str> {
        Err("no files on the GPU")
    }
}
pub mod path {
    pub struct Path;
    impl Path {
        pub fn display(&self) -> &'static str {
            "?"
        }
    }
    impl AsRef<Path> for str {
        fn as_ref(&self) -> &Path {
            &Path
        }
    }
}

/// Threads of one launch that can hold their own copy of a `thread_local!`.
pub const THREADS: usize = 1 << 17;
/// Index of this thread within the launch.
#[inline(always)]
pub fn thread_index() -> usize {
    #[cfg(target_arch = "nvptx64")]
    unsafe {
        use core::arch::nvptx::*;
        (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize
    }
    #[cfg(not(target_arch = "nvptx64"))]
    0
}
pub struct PerThread<T>(pub [T; THREADS]);
unsafe impl<T> Sync for PerThread<T> {}
impl<T> PerThread<T> {
    #[inline(always)]
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        f(&self.0[thread_index() % THREADS])
    }
}
#[macro_export]
macro_rules! thread_local {
    ($($(#[$meta:meta])* static $name:ident: $t:ty = const { $init:expr };)*) => {
        $($(#[$meta])* static $name: $crate::PerThread<$t> =
            $crate::PerThread([const { $init }; $crate::THREADS]);)*
    };
}

/// The float methods `std` adds to `core`.
pub trait Float: Copy {
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn trunc(self) -> Self;
    fn fract(self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn powf(self, n: Self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn hypot(self, y: Self) -> Self;
    fn rem_euclid(self, rhs: Self) -> Self;
}
macro_rules! float {
    ($t:ty, $math:ident,
     $sin:ident, $cos:ident, $tan:ident, $asin:ident, $acos:ident, $atan:ident, $atan2:ident,
     $pow:ident, $exp:ident, $log:ident, $hypot:ident) => {
        const _: () = {
            use core::$math::math as m;
            extern "C" {
                fn $sin(x: $t) -> $t;
                fn $cos(x: $t) -> $t;
                fn $tan(x: $t) -> $t;
                fn $asin(x: $t) -> $t;
                fn $acos(x: $t) -> $t;
                fn $atan(x: $t) -> $t;
                fn $atan2(y: $t, x: $t) -> $t;
                fn $pow(x: $t, y: $t) -> $t;
                fn $exp(x: $t) -> $t;
                fn $log(x: $t) -> $t;
                fn $hypot(x: $t, y: $t) -> $t;
            }
            impl Float for $t {
                #[inline]
                fn sqrt(self) -> Self {
                    m::sqrt(self)
                }
                #[inline]
                fn floor(self) -> Self {
                    m::floor(self)
                }
                #[inline]
                fn ceil(self) -> Self {
                    m::ceil(self)
                }
                #[inline]
                fn round(self) -> Self {
                    m::round(self)
                }
                #[inline]
                fn trunc(self) -> Self {
                    m::trunc(self)
                }
                #[inline]
                fn fract(self) -> Self {
                    self - m::trunc(self)
                }
                #[inline]
                fn sin(self) -> Self {
                    unsafe { $sin(self) }
                }
                #[inline]
                fn cos(self) -> Self {
                    unsafe { $cos(self) }
                }
                #[inline]
                fn tan(self) -> Self {
                    unsafe { $tan(self) }
                }
                #[inline]
                fn asin(self) -> Self {
                    unsafe { $asin(self) }
                }
                #[inline]
                fn acos(self) -> Self {
                    unsafe { $acos(self) }
                }
                #[inline]
                fn atan(self) -> Self {
                    unsafe { $atan(self) }
                }
                #[inline]
                fn atan2(self, x: Self) -> Self {
                    unsafe { $atan2(self, x) }
                }
                #[inline]
                fn sin_cos(self) -> (Self, Self) {
                    unsafe { ($sin(self), $cos(self)) }
                }
                #[inline]
                fn powf(self, n: Self) -> Self {
                    unsafe { $pow(self, n) }
                }
                #[inline]
                fn exp(self) -> Self {
                    unsafe { $exp(self) }
                }
                #[inline]
                fn ln(self) -> Self {
                    unsafe { $log(self) }
                }
                #[inline]
                fn hypot(self, y: Self) -> Self {
                    unsafe { $hypot(self, y) }
                }
                /// The repeated squaring of `compiler-rt`'s `__powisf2`.
                #[inline]
                fn powi(self, n: i32) -> Self {
                    let (mut a, mut b, mut r) = (self, n, 1.0);
                    loop {
                        if b & 1 != 0 {
                            r *= a;
                        }
                        b /= 2;
                        if b == 0 {
                            break;
                        }
                        a *= a;
                    }
                    if n < 0 {
                        1.0 / r
                    } else {
                        r
                    }
                }
                #[inline]
                fn rem_euclid(self, rhs: Self) -> Self {
                    let r = self % rhs;
                    if r < 0.0 {
                        r + rhs.abs()
                    } else {
                        r
                    }
                }
            }
        };
    };
}
float!(f32, f32, sinf, cosf, tanf, asinf, acosf, atanf, atan2f, powf, expf, logf, hypotf);
float!(f64, f64, sin, cos, tan, asin, acos, atan, atan2, pow, exp, log, hypot);

pub mod prelude {
    pub use crate::Float as _;
    pub use alloc::borrow::ToOwned;
    pub use alloc::boxed::Box;
    pub use alloc::string::{String, ToString};
    pub use alloc::vec::Vec;
    pub use core::prelude::rust_2021::*;
}
