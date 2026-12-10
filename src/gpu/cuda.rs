//! The part of the CUDA driver API the GPU batch uses, loaded from the installed driver
//! so that no CUDA toolkit is needed.
use std::ffi::{c_char, c_void, CStr};

pub type DevicePtr = u64;
pub type Context = *mut c_void;
pub type Module = *mut c_void;
pub type Function = *mut c_void;
pub type Stream = *mut c_void;
pub type Status = i32;

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void};
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub unsafe fn open() -> *mut c_void {
        LoadLibraryA(c"nvcuda.dll".as_ptr())
    }
    pub unsafe fn symbol(library: *mut c_void, name: *const c_char) -> *mut c_void {
        GetProcAddress(library, name)
    }
}
#[cfg(not(windows))]
mod os {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub unsafe fn open() -> *mut c_void {
        dlopen(c"libcuda.so.1".as_ptr(), 2)
    }
    pub unsafe fn symbol(library: *mut c_void, name: *const c_char) -> *mut c_void {
        dlsym(library, name)
    }
}

macro_rules! driver {
    ($($field:ident = $symbol:literal: fn($($arg:ident: $t:ty),*);)*) => {
        pub struct Driver {
            $(pub $field: unsafe extern "system" fn($($t),*) -> Status,)*
        }
        impl Driver {
            pub fn load() -> Result<Self, String> {
                // SAFETY: each symbol is the driver function of the declared signature.
                unsafe {
                    let library = os::open();
                    if library.is_null() {
                        return Err("the NVIDIA driver library was not found".into());
                    }
                    Ok(Self {
                        $($field: {
                            let p = os::symbol(library, concat!($symbol, "\0").as_ptr().cast());
                            if p.is_null() {
                                return Err(concat!("the driver lacks ", $symbol).into());
                            }
                            std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($t),*) -> Status>(p)
                        },)*
                    })
                }
            }
        }
    };
}
driver! {
    init = "cuInit": fn(flags: u32);
    error_name = "cuGetErrorName": fn(status: Status, name: *mut *const c_char);
    device_get = "cuDeviceGet": fn(device: *mut i32, ordinal: i32);
    retain = "cuDevicePrimaryCtxRetain": fn(context: *mut Context, device: i32);
    push = "cuCtxPushCurrent_v2": fn(context: Context);
    pop = "cuCtxPopCurrent_v2": fn(context: *mut Context);
    load_data = "cuModuleLoadDataEx": fn(module: *mut Module, image: *const c_void, count: u32, options: *mut i32, values: *mut *mut c_void);
    get_function = "cuModuleGetFunction": fn(function: *mut Function, module: Module, name: *const c_char);
    get_global = "cuModuleGetGlobal_v2": fn(address: *mut DevicePtr, size: *mut usize, module: Module, name: *const c_char);
    alloc = "cuMemAlloc_v2": fn(address: *mut DevicePtr, size: usize);
    free = "cuMemFree_v2": fn(address: DevicePtr);
    host_alloc = "cuMemHostAlloc": fn(address: *mut *mut c_void, size: usize, flags: u32);
    host_free = "cuMemFreeHost": fn(address: *mut c_void);
    to_device = "cuMemcpyHtoD_v2": fn(to: DevicePtr, from: *const c_void, size: usize);
    to_host = "cuMemcpyDtoH_v2": fn(to: *mut c_void, from: DevicePtr, size: usize);
    launch = "cuLaunchKernel": fn(function: Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: Stream, params: *mut *mut c_void, extra: *mut *mut c_void);
    synchronize = "cuStreamSynchronize": fn(stream: Stream);
    set_limit = "cuCtxSetLimit": fn(limit: i32, value: usize);
    get_limit = "cuCtxGetLimit": fn(value: *mut usize, limit: i32);
    attribute = "cuFuncGetAttribute": fn(value: *mut i32, attribute: i32, function: Function);
}

impl Driver {
    pub fn check(&self, what: &str, status: Status) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        // SAFETY: the driver returns a static string.
        let name = unsafe {
            if (self.error_name)(status, &mut name) == 0 && !name.is_null() {
                CStr::from_ptr(name).to_string_lossy().into_owned()
            } else {
                status.to_string()
            }
        };
        Err(format!("CUDA {what} failed: {name}"))
    }
}
