#![no_std]
#![feature(core_float_math)]

macro_rules! builtins {
    ($($name:ident($($arg:ident: $t:ty),*) -> $r:ty;)*) => {
        mod symbols { extern "C" { $(pub fn $name($($arg: $t),*) -> $r;)* } }
        $(#[inline] pub fn $name($($arg: $t),*) -> $r { unsafe { symbols::$name($($arg),*) } })*
    };
}
builtins! {
    acos(x: f64) -> f64;
    acosf(x: f32) -> f32;
    asinf(x: f32) -> f32;
    atanf(x: f32) -> f32;
    atan2(y: f64, x: f64) -> f64;
    atan2f(y: f32, x: f32) -> f32;
    exp(x: f64) -> f64;
    expf(x: f32) -> f32;
    exp2(x: f64) -> f64;
    exp2f(x: f32) -> f32;
    log(x: f64) -> f64;
    logf(x: f32) -> f32;
    log2(x: f64) -> f64;
    log2f(x: f32) -> f32;
    pow(x: f64, y: f64) -> f64;
    powf(x: f32, y: f32) -> f32;
    sin(x: f64) -> f64;
    sinf(x: f32) -> f32;
    cos(x: f64) -> f64;
    cosf(x: f32) -> f32;
    tan(x: f64) -> f64;
    tanf(x: f32) -> f32;
    hypot(x: f64, y: f64) -> f64;
    hypotf(x: f32, y: f32) -> f32;
}

#[inline]
pub fn sincos(x: f64) -> (f64, f64) {
    (sin(x), cos(x))
}
#[inline]
pub fn sincosf(x: f32) -> (f32, f32) {
    (sinf(x), cosf(x))
}

// These are single instructions on the GPU.
macro_rules! native {
    ($m:ident, $t:ty, $sqrt:ident, $floor:ident, $ceil:ident, $trunc:ident, $round:ident, $fma:ident, $copysign:ident) => {
        #[inline]
        pub fn $sqrt(x: $t) -> $t {
            $m::sqrt(x)
        }
        #[inline]
        pub fn $floor(x: $t) -> $t {
            $m::floor(x)
        }
        #[inline]
        pub fn $ceil(x: $t) -> $t {
            $m::ceil(x)
        }
        #[inline]
        pub fn $trunc(x: $t) -> $t {
            $m::trunc(x)
        }
        #[inline]
        pub fn $round(x: $t) -> $t {
            $m::round(x)
        }
        #[inline]
        pub fn $fma(x: $t, y: $t, z: $t) -> $t {
            $m::mul_add(x, y, z)
        }
        #[inline]
        pub fn $copysign(x: $t, y: $t) -> $t {
            x.copysign(y)
        }
    };
}
use core::f32::math as m32;
use core::f64::math as m64;
native!(m32, f32, sqrtf, floorf, ceilf, truncf, roundf, fmaf, copysignf);
native!(m64, f64, sqrt, floor, ceil, trunc, round, fma, copysign);
#[inline]
pub fn fabs(x: f64) -> f64 {
    x.abs()
}
#[inline]
pub fn fabsf(x: f32) -> f32 {
    x.abs()
}
