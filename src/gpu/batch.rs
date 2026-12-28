use super::arena::Arena;
use super::cuda::{Context, DevicePtr, Driver, Function, Module, Status};
use crate::gpu_abi::*;
use crate::level::Level;
use crate::sim::{
    layout_words, Camera, CompiledLevel, RenderScene, State, ACTION_DIM, EXTENDED_ACTION_DIM,
    OBS_DIM,
};
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// The simulator and kernels compiled for the GPU (`tools/build.ps1 -Gpu`).
const PTX: &str = concat!(include_str!(env!("MARIO_RL_PTX")), "\0");
const LEVEL_ARENA: usize = 256 << 20;
/// States cloned by one launch, and host copies fetched at a time.
const COPIES: usize = 4096;
const FETCHED: usize = 256;
/// One launch addresses each environment by its thread index.
const MAX_ENVS: usize = 1 << 17;
/// Device memory for the triangle lists; environments render in groups that fit it.
const SCENE_BYTES: usize = 256 << 20;
/// Stack per GPU thread. Attached meshes are posed recursively, so the driver cannot
/// size the stack itself. The step kernel now also constructs the next state
/// (an additional 2648-byte PTX frame). A 12 KiB limit failed even without
/// a reset on the RTX 4070 Laptop. The movement rules of the Galaxy decompilations deepened the
/// longest chain of PTX frames from 7584 to 9784 bytes, and 16 KiB then failed with an illegal
/// address. Keep headroom for nested mesh poses.
const STACK_BYTES: usize = 24 << 10;

/// The driver, the shared primary context (PyTorch's) and the compiled module.
pub(super) struct Gpu {
    pub(super) driver: Driver,
    context: Context,
    module: Module,
    /// Kernels read the heap description from a module global, so launches take turns.
    turn: Mutex<Option<[u64; 3]>>,
    /// The module globals `MRL_HEAP` and `MRL_PANIC`.
    heap: DevicePtr,
    panics: DevicePtr,
    /// `clone_states`' three arrays.
    copies: Mutex<DevicePtr>,
    /// Snapshots asked for and not yet made, across batches, since a batch may restore
    /// another's.
    pending: Mutex<Vec<Pending>>,
    /// Page-locked memory the host's state copies pass through, kept for the next one.
    staging: Mutex<Option<Box<Arena>>>,
}
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub(super) fn get() -> Result<&'static Gpu, String> {
        static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
        GPU.get_or_init(Gpu::open).as_ref().map_err(Clone::clone)
    }
    fn open() -> Result<Gpu, String> {
        let driver = Driver::load()?;
        // SAFETY: arguments follow the driver's documented signatures.
        unsafe {
            driver.check("init", (driver.init)(0))?;
            let mut device = 0;
            driver.check("device_get", (driver.device_get)(&mut device, 0))?;
            let mut context = std::ptr::null_mut();
            driver.check("retain", (driver.retain)(&mut context, device))?;
            driver.check("push", (driver.push)(context))?;
            let mut log = vec![0u8; 1 << 16];
            let mut info = vec![0u8; 1 << 16];
            // CU_JIT_ERROR_LOG_BUFFER(_SIZE_BYTES), CU_JIT_INFO_LOG_BUFFER(_SIZE_BYTES),
            // CU_JIT_LOG_VERBOSE and CU_JIT_OPTIMIZATION_LEVEL (7). Default opt level 2 keeps
            // first-load ptxas JIT compilation fast on large State::step kernels (override via
            // MARIO_RL_GPU_JIT_OPT=0..4).
            let jit_opt: usize = std::env::var("MARIO_RL_GPU_JIT_OPT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| v <= 4)
                .unwrap_or(2);
            let mut options = [5i32, 6, 3, 4, 12, 7];
            let mut values = [
                log.as_mut_ptr().cast::<c_void>(),
                log.len() as *mut c_void,
                info.as_mut_ptr().cast::<c_void>(),
                info.len() as *mut c_void,
                // Scalar JIT options encode their integer value in the pointer slot.
                std::ptr::without_provenance_mut::<c_void>(1),
                std::ptr::without_provenance_mut::<c_void>(jit_opt),
            ];
            let mut module = std::ptr::null_mut();
            let status: Status = (driver.load_data)(
                &mut module,
                PTX.as_ptr().cast(),
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            );
            let loaded = driver.check("load_data", status).map_err(|e| {
                let end = log.iter().position(|&b| b == 0).unwrap_or(0);
                format!("{e}\n{}", String::from_utf8_lossy(&log[..end]))
            });
            if loaded.is_ok() && std::env::var_os("MARIO_RL_GPU_LOG").is_some() {
                let end = info.iter().position(|&b| b == 0).unwrap_or(0);
                eprintln!("{}", String::from_utf8_lossy(&info[..end]));
                for name in [c"raycast", c"reset", c"restore", c"step_repeat_v2"] {
                    let mut function = std::ptr::null_mut();
                    driver.check(
                        "get_function",
                        (driver.get_function)(&mut function, module, name.as_ptr()),
                    )?;
                    let (mut local, mut registers) = (0, 0);
                    // CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES and CU_FUNC_ATTRIBUTE_NUM_REGS.
                    driver.check("attribute", (driver.attribute)(&mut local, 3, function))?;
                    driver.check("attribute", (driver.attribute)(&mut registers, 4, function))?;
                    eprintln!("{name:?}: {local} bytes of stack per thread, {registers} registers");
                }
            }
            let mut stack = 0;
            // CU_LIMIT_STACK_SIZE, kept if PyTorch or the caller already asked for more.
            driver.check("get_limit", (driver.get_limit)(&mut stack, 0))?;
            let stacked = if stack < STACK_BYTES {
                driver.check("set_limit", (driver.set_limit)(0, STACK_BYTES))
            } else {
                Ok(())
            };
            let mut previous = std::ptr::null_mut();
            driver.check("pop", (driver.pop)(&mut previous))?;
            loaded?;
            stacked?;
            let mut gpu = Gpu {
                driver,
                context,
                module,
                turn: Mutex::new(None),
                heap: 0,
                panics: 0,
                copies: Mutex::new(0),
                pending: Mutex::new(Vec::new()),
                staging: Mutex::new(None),
            };
            let (heap, panics, copies) = gpu.with(|| {
                let panics = gpu.global(c"MRL_PANIC")?;
                gpu.upload(panics, &[0u32; PANIC_WORDS])?;
                Ok((gpu.global(c"MRL_HEAP")?, panics, gpu.alloc(COPIES * 24)?))
            })?;
            (gpu.heap, gpu.panics, gpu.copies) = (heap, panics, Mutex::new(copies));
            Ok(gpu)
        }
    }
    /// Runs `f` with the context current, leaving the thread's own context in place.
    pub(super) fn with<R>(&self, f: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
        // SAFETY: the context stays retained for the process.
        unsafe { cu!(self, push(self.context))? };
        let result = f();
        let mut previous = std::ptr::null_mut();
        // SAFETY: balances the push.
        unsafe { cu!(self, pop(&mut previous))? };
        result
    }
    /// Runs a kernel that may allocate in `heap`, waits for it and reports any panic.
    fn run(
        &self,
        heap: Heap,
        name: &CStr,
        threads: usize,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.run_group(heap, name, || {
            self.launch(self.function(name)?, threads, block, params)
        })
    }
    /// A blocking default-stream read drains queued launches even on callback
    /// errors. Keep the shared heap and panic record locked until then.
    fn run_group(
        &self,
        heap: Heap,
        name: &CStr,
        enqueue: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let mut current = self.turn.lock().map_err(|e| e.to_string())?;
        let key = [heap.base, heap.stride, heap.table];
        if *current != Some(key) {
            *current = None;
            self.upload(self.heap, &[heap])?;
            *current = Some(key);
        }
        let result = enqueue();
        let mut count = [0u32];
        self.download(&mut count, self.panics)
            .map_err(|e| format!("kernel {name:?}: {e}"))?;
        if count[0] != 0 {
            let mut panics = [0u32; PANIC_WORDS];
            self.download(&mut panics, self.panics)?;
            self.upload(self.panics, &[0u32; PANIC_WORDS])?;
            let bytes: Vec<u8> = panics[2..]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            return Err(format!(
                "{} GPU threads of kernel {name:?} stopped on a panic at {}:{}; reset the batch",
                count[0],
                String::from_utf8_lossy(&bytes),
                panics[1]
            ));
        }
        result
    }
    /// Has the device clone states: `(the state, its new block, the block's size)`.
    fn clone_states(&self, copies: &[(u64, DevicePtr, u64)]) -> Result<(), String> {
        let table = self.copies.lock().map_err(|e| e.to_string())?;
        for group in copies.chunks(COPIES) {
            let words: Vec<u64> = (group.iter().map(|c| c.0))
                .chain(group.iter().map(|c| c.2))
                .chain(group.iter().map(|c| c.1))
                .collect();
            self.upload(*table, &words)?;
            let sources = *table;
            let sizes = sources + group.len() as u64 * 8;
            let heap = Heap {
                base: 0,
                stride: 0,
                table: sizes + group.len() as u64 * 8,
            };
            let count = group.len() as u32;
            let mut params = [param(&sources), param(&sizes), param(&count)];
            self.run(heap, c"clone_states", group.len(), 32, &mut params)?;
        }
        Ok(())
    }
    /// Makes the snapshots asked for so far, in one launch. Call before any state changes.
    fn flush(&self) -> Result<(), String> {
        let mut pending = self.pending.lock().map_err(|e| e.to_string())?;
        // A snapshot dropped since it was asked for is not worth making.
        let copies: Vec<_> = pending
            .iter()
            .filter(|p| Arc::strong_count(&p.block) > 1)
            .map(|p| (p.source, p.block.address, p.bytes))
            .collect();
        let made = self.clone_states(&copies);
        pending.clear();
        made
    }
    /// The staging arena, emptied, with room for `bytes`.
    fn staged<'a>(
        &self,
        staging: &'a mut MutexGuard<'_, Option<Box<Arena>>>,
        bytes: usize,
    ) -> Result<&'a mut Arena, String> {
        if staging.as_ref().is_none_or(|a| a.len() < bytes) {
            **staging = None;
            **staging = Some(Arena::pinned(bytes)?);
        }
        let arena = staging.as_mut().ok_or("no staging memory")?;
        arena.clear();
        Ok(arena)
    }
    fn function(&self, name: &CStr) -> Result<Function, String> {
        let mut function = std::ptr::null_mut();
        // SAFETY: the module is loaded and the name is terminated.
        unsafe {
            cu!(
                self,
                get_function(&mut function, self.module, name.as_ptr())
            )?
        };
        Ok(function)
    }
    fn global(&self, name: &CStr) -> Result<DevicePtr, String> {
        let (mut address, mut size) = (0, 0);
        // SAFETY: as above.
        unsafe {
            cu!(
                self,
                get_global(&mut address, &mut size, self.module, name.as_ptr())
            )?
        };
        Ok(address)
    }
    fn alloc(&self, size: usize) -> Result<DevicePtr, String> {
        let mut address = 0;
        // SAFETY: plain allocation request.
        unsafe { cu!(self, alloc(&mut address, size.max(1)))? };
        Ok(address)
    }
    fn upload<T: Copy>(&self, to: DevicePtr, from: &[T]) -> Result<(), String> {
        // SAFETY: the callers size the destination for the slice.
        unsafe {
            cu!(
                self,
                to_device(to, from.as_ptr().cast(), std::mem::size_of_val(from))
            )
        }
    }
    fn download<T: Copy>(&self, to: &mut [T], from: DevicePtr) -> Result<(), String> {
        // SAFETY: as above.
        unsafe {
            cu!(
                self,
                to_host(to.as_mut_ptr().cast(), from, std::mem::size_of_val(to))
            )
        }
    }
    /// Launches on the default stream, which PyTorch also uses, with at least
    /// `threads` threads in blocks of `block`.
    fn launch(
        &self,
        function: Function,
        threads: usize,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let blocks = u32::try_from(threads.div_ceil(block as usize)).map_err(|e| e.to_string())?;
        // SAFETY: each parameter points to a value of the kernel's declared type.
        unsafe {
            cu!(
                self,
                launch(
                    function,
                    blocks,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut()
                )
            )
        }
    }
}

/// A kernel argument: the address of its value.
fn param<T>(value: &T) -> *mut c_void {
    std::ptr::from_ref(value).cast_mut().cast()
}

/// Device memory freed with its last owner.
struct Block {
    address: DevicePtr,
}
impl Drop for Block {
    fn drop(&mut self) {
        if let Ok(gpu) = Gpu::get() {
            // SAFETY: allocated by `snapshot`.
            let _ = gpu.with(|| unsafe { cu!(gpu, free(self.address)) });
        }
    }
}

/// A snapshot the device has yet to make.
struct Pending {
    source: u64,
    block: Arc<Block>,
    bytes: u64,
}

/// A state copied on the device, restorable into any environment of the same batch.
pub struct GpuSnapshot {
    /// A block holding a clone of the state, with its pointers referring to itself.
    block: Arc<Block>,
    stride: usize,
    key: [u8; 32],
}

pub struct GpuBatch {
    gpu: &'static Gpu,
    /// Owns the host copy of the compiled level, which is never dropped by itself.
    arena: Box<Arena>,
    compiled: *const CompiledLevel,
    envs: usize,
    stride: usize,
    /// The device memory holding the level and camera geometry.
    image: DevicePtr,
    /// The `CompiledLevel` inside it.
    level: DevicePtr,
    slabs: DevicePtr,
    directions: DevicePtr,
    cached_directions: Vec<u32>,
    /// Host copies fetched together and not yet asked for, valid until a state changes.
    states: Mutex<HashMap<usize, State>>,
    /// `restore`'s array: per environment, the block of the snapshot to restore.
    sources: DevicePtr,
    /// The `RenderScene` inside the same memory.
    geometry: DevicePtr,
    /// `render`'s scratch: triangle lists, their lengths and each list's room.
    triangles: DevicePtr,
    counts: DevicePtr,
    room: usize,
    slot_characters: Option<Vec<u64>>,
}
unsafe impl Send for GpuBatch {}

/// The compiled level and its camera geometry, built inside an arena of their own.
type LevelBuild = (Box<Arena>, *const CompiledLevel, *const RenderScene);

fn build_level(level: &Level, variant: &str) -> Result<LevelBuild, String> {
    let mut arena = Arena::new(LEVEL_ARENA)?;
    let built = arena
        .enter(|| CompiledLevel::new(level.clone(), variant).map(|c| Box::into_raw(Box::new(c))));
    // An error message lives in the arena; copy it out before the arena goes.
    let compiled: *const CompiledLevel = match built {
        Ok(pointer) => pointer,
        Err(e) => return Err(e.as_str().to_owned()),
    };
    // SAFETY: just built. The camera geometry goes into the same image.
    let geometry: *const RenderScene =
        arena.enter(|| Box::into_raw(Box::new(RenderScene::new(unsafe { &*compiled }))));
    if arena.overflowed() {
        return Err("the compiled level does not fit the GPU arena".into());
    }
    Ok((arena, compiled, geometry))
}

impl GpuBatch {
    /// `stride` is the device memory per environment; 0 picks it from a new state.
    pub fn new(
        level: &Level,
        variant: &str,
        envs: usize,
        seed: u64,
        stride: usize,
    ) -> Result<Self, String> {
        if envs == 0 || envs > MAX_ENVS {
            return Err("num_envs must be in 1..131072".into());
        }
        // Before any arena: the driver's own allocations must not land in one.
        let gpu = Gpu::get()?;
        let (arena, compiled, geometry) = build_level(level, variant)?;
        let stride = if stride > 0 {
            stride.next_multiple_of(4096)
        } else {
            // SAFETY: the level was just built.
            let c = unsafe { &*compiled };
            let mut probe = Arena::new(64 << 20)?;
            probe.enter(|| std::mem::forget(Box::new(State::new(c, seed))));
            (4 * probe.used()).max(64 << 10).next_multiple_of(4096)
        };
        let mut batch = GpuBatch {
            gpu,
            arena,
            compiled,
            envs,
            stride,
            image: 0,
            level: 0,
            slabs: 0,
            directions: 0,
            cached_directions: Vec::new(),
            states: Mutex::new(HashMap::new()),
            sources: 0,
            geometry: 0,
            triangles: 0,
            counts: 0,
            room: 1024,
            slot_characters: None,
        };
        gpu.with(|| {
            batch.slabs = gpu.alloc(envs * stride)?;
            batch.directions = gpu.alloc(1024 * 12)?;
            batch.sources = gpu.alloc(envs * 8)?;
            batch.check_layout()?;
            batch.load_level(geometry)?;
            // Start every environment; these observations are discarded.
            let obs = gpu.alloc(envs * OBS_DIM * 4)?;
            let started = batch.reset_in_context(0, seed, obs);
            started?;
            // SAFETY: allocated just above.
            unsafe { cu!(gpu, free(obs)) }
        })?;
        Ok(batch)
    }
    /// Has the device clone the level and camera geometry into its own memory.
    fn load_level(&mut self, geometry: *const RenderScene) -> Result<(), String> {
        let gpu = self.gpu;
        // The sources of the clone must be where the device can read them. A clone holds
        // no more than what the build left behind.
        let room = self.arena.used() + self.arena.used() / 4 + (64 << 10);
        let mut source = Arena::pinned(room)?;
        // SAFETY: both were built in `self.arena`, which is alive.
        let (level, geometry) = source.enter(|| unsafe {
            (
                Box::into_raw(Box::new((*self.compiled).clone())) as u64,
                Box::into_raw(Box::new((*geometry).clone())) as u64,
            )
        });
        if source.overflowed() {
            return Err("the compiled level does not fit the GPU arena".into());
        }
        let bytes = (source.used() + source.used() / 8 + (64 << 10)).next_multiple_of(4096);
        self.image = gpu.alloc(bytes)?;
        let roots = gpu.alloc(16)?;
        let heap = Heap {
            base: self.image,
            stride: bytes as u64,
            table: 0,
        };
        let mut params = [param(&level), param(&geometry), param(&roots)];
        gpu.run(heap, c"clone_level", 1, 1, &mut params)?;
        let mut built = [0u64; 2];
        gpu.download(&mut built, roots)?;
        [self.level, self.geometry] = built;
        // SAFETY: allocated just above.
        unsafe { cu!(gpu, free(roots)) }
    }
    pub fn len(&self) -> usize {
        self.envs
    }
    pub fn is_empty(&self) -> bool {
        self.envs == 0
    }
    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn level_bytes(&self) -> usize {
        self.arena.used()
    }
    fn compiled(&self) -> &CompiledLevel {
        // SAFETY: built in the arena, which lives as long as the batch.
        unsafe { &*self.compiled }
    }
    /// Whether `other` was compiled from the same level and variant.
    pub fn same_level(&self, other: &CompiledLevel) -> bool {
        self.compiled().snapshot_key == other.snapshot_key
    }
    fn check_layout(&self) -> Result<(), String> {
        let gpu = self.gpu;
        let out = gpu.alloc(LAYOUT_WORDS * 8)?;
        let mut params = [param(&out)];
        gpu.launch(gpu.function(c"layout")?, 1, 1, &mut params)?;
        let mut device = [0u64; LAYOUT_WORDS];
        gpu.download(&mut device, out)?;
        // SAFETY: allocated just above.
        unsafe { cu!(gpu, free(out))? };
        let host = layout_words();
        if device != host {
            return Err(format!(
                "the host and GPU builds lay data out differently: {host:?} != {device:?}"
            ));
        }
        Ok(())
    }
    /// Runs a kernel that may allocate, waits for it and reports any panic.
    fn run(
        &self,
        name: &CStr,
        threads: usize,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.run_from(0, name, threads, block, params)
    }
    /// `run` for a launch whose thread 0 works on environment `first`.
    fn run_from(
        &self,
        first: usize,
        name: &CStr,
        threads: usize,
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let heap = Heap {
            base: self.slabs + (first * self.stride) as u64,
            stride: self.stride as u64,
            table: 0,
        };
        self.gpu.run(heap, name, threads, block, params)
    }
    /// Before any state changes: makes the pending snapshots and forgets fetched copies.
    fn changing(&self) -> Result<(), String> {
        self.gpu.flush()?;
        self.states.lock().map_err(|e| e.to_string())?.clear();
        Ok(())
    }
    fn reset_in_context(&self, mask: DevicePtr, seed: u64, obs: DevicePtr) -> Result<(), String> {
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let mut params = [
            param(&level),
            param(&slabs),
            param(&stride),
            param(&envs),
            param(&mask),
            param(&seed),
            param(&obs),
        ];
        self.run(c"reset", self.envs, 32, &mut params)
    }
    /// As `Batch::reset`. `mask` (envs bytes, or 0 for all) and `obs` are device
    /// addresses.
    pub fn reset(&mut self, mask: DevicePtr, seed: u64, obs: DevicePtr) -> Result<(), String> {
        let chars = self.slot_characters.clone();
        self.gpu.with(|| {
            self.changing()?;
            self.reset_in_context(mask, seed, obs)?;
            if let Some(ref table) = chars {
                self.apply_characters_in_context(table, obs)?;
            }
            Ok(())
        })
    }
    fn apply_characters_in_context(&self, table: &[u64], obs: DevicePtr) -> Result<(), String> {
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let sources = self.sources;
        self.gpu.upload(sources, table)?;
        let mut params = [
            param(&level),
            param(&slabs),
            param(&stride),
            param(&envs),
            param(&sources),
            param(&obs),
        ];
        self.run(c"set_characters", self.envs, 32, &mut params)
    }
    /// Assigns per-slot character IDs (0=Mario, 1=Luigi, 2=Wario, 3=Yoshi) on GPU,
    /// persists them across `reset`, and writes updated observations.
    pub fn set_characters(&mut self, ids: &[u32], obs: DevicePtr) -> Result<(), String> {
        if ids.len() != self.envs {
            return Err("invalid character ID length".into());
        }
        let mut table = Vec::with_capacity(self.envs);
        for &id in ids {
            if id > 3 {
                return Err("unknown character ID".into());
            }
            table.push(id as u64);
        }
        self.slot_characters = Some(table.clone());
        self.gpu.with(|| {
            self.changing()?;
            self.apply_characters_in_context(&table, obs)
        })
    }
    /// As `Batch::step_repeat`, with every buffer on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn step_repeat(
        &mut self,
        first: DevicePtr,
        held: DevicePtr,
        width: usize,
        repeat: u32,
        ground_crouch: bool,
        obs: DevicePtr,
        rewards: DevicePtr,
        terminated: DevicePtr,
        truncated: DevicePtr,
    ) -> Result<(), String> {
        self.step_with_reset(
            first,
            held,
            width,
            repeat,
            ground_crouch,
            obs,
            rewards,
            terminated,
            truncated,
            0,
            0,
            0,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_with_reset(
        &mut self,
        first: DevicePtr,
        held: DevicePtr,
        width: usize,
        repeat: u32,
        ground_crouch: bool,
        obs: DevicePtr,
        rewards: DevicePtr,
        terminated: DevicePtr,
        truncated: DevicePtr,
        terminal_obs: DevicePtr,
        success: DevicePtr,
        reset_seed: u64,
    ) -> Result<(), String> {
        if width != ACTION_DIM && width != EXTENDED_ACTION_DIM {
            return Err("action width must be 5 or 8".into());
        }
        if repeat == 0 || repeat > 1024 {
            return Err("repeat must be in 1..1024".into());
        }
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let (width, crouch) = (width as u32, u32::from(ground_crouch));
        let mut params = [
            param(&level),
            param(&slabs),
            param(&stride),
            param(&envs),
            param(&first),
            param(&held),
            param(&width),
            param(&repeat),
            param(&crouch),
            param(&obs),
            param(&rewards),
            param(&terminated),
            param(&truncated),
            param(&terminal_obs),
            param(&success),
            param(&reset_seed),
        ];
        self.gpu.with(|| {
            self.changing()?;
            self.run(c"step_repeat_v2", self.envs, 32, &mut params)
        })
    }
    /// One synchronous group of vector decisions. The caller supplied the
    /// initial rays via body_ray_distances. Each policy replay runs on the
    /// default stream and writes first/held, without re-entering the simulator.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rollout(
        &mut self,
        steps: u32,
        width: u32,
        repeat: u32,
        seed: u64,
        rays: u32,
        range: f32,
        buffers: [DevicePtr; 9],
        policy: extern "C" fn(u32) -> i32,
    ) -> Result<(), String> {
        if !(1..=4096).contains(&steps)
            || !(1..=1024).contains(&repeat)
            || ![ACTION_DIM, EXTENDED_ACTION_DIM].contains(&(width as usize))
            || rays == 0
            || self.cached_directions.len() != rays as usize * 3
            || !(range > 0. && range <= 10000.)
            || buffers.contains(&0)
        {
            return Err("invalid rollout dimensions, directions or buffers".into());
        }
        let [first, held, obs, rewards, terminated, truncated, terminal_obs, success, distances] =
            buffers;
        let gpu = self.gpu;
        let (level, slabs, stride, envs) =
            (self.level, self.slabs, self.stride as u64, self.envs as u32);
        let heap = Heap {
            base: slabs,
            stride,
            table: 0,
        };
        gpu.with(|| {
            self.changing()?;
            let step = gpu.function(c"step_repeat_v2")?;
            let sense = gpu.function(c"raycast")?;
            let mut sense_args = [
                param(&level),
                param(&slabs),
                param(&stride),
                param(&envs),
                param(&self.directions),
                param(&rays),
                param(&range),
                param(&distances),
            ];
            let crouch = 0u32;
            gpu.run_group(heap, c"rollout", || {
                for i in 0..steps {
                    if policy(i) != 0 {
                        return Err(format!("policy callback failed at decision {i}"));
                    }
                    let reset_seed = seed.wrapping_add(i as u64 * envs as u64);
                    let mut args = [
                        param(&level),
                        param(&slabs),
                        param(&stride),
                        param(&envs),
                        param(&first),
                        param(&held),
                        param(&width),
                        param(&repeat),
                        param(&crouch),
                        param(&obs),
                        param(&rewards),
                        param(&terminated),
                        param(&truncated),
                        param(&terminal_obs),
                        param(&success),
                        param(&reset_seed),
                    ];
                    gpu.launch(step, self.envs, 32, &mut args)?;
                    gpu.launch(sense, self.envs * rays as usize, 256, &mut sense_args)?;
                }
                Ok(())
            })
        })
    }
    /// Pairwise 3D elastic body-to-body collision inside contiguous `group_size` MARL arenas.
    pub fn collide_groups(
        &mut self,
        group_size: usize,
        radius: f32,
        restitution: f32,
        obs: DevicePtr,
    ) -> Result<(), String> {
        if group_size < 2 || !self.envs.is_multiple_of(group_size) {
            return Err("group_size must be >= 2 and divide num_envs".into());
        }
        if !radius.is_finite()
            || radius <= 0.0
            || !restitution.is_finite()
            || !(0.0..=1.0).contains(&restitution)
        {
            return Err("radius must be > 0 and restitution in [0, 1]".into());
        }
        let arenas = (self.envs / group_size) as u32;
        let gsize = group_size as u32;
        let stride = self.stride as u64;
        let level = self.level;
        let slabs = self.slabs;
        let gpu = self.gpu;
        let heap = Heap {
            base: slabs,
            stride,
            table: 0,
        };
        gpu.with(|| {
            self.changing()?;
            let mut args = [
                param(&level),
                param(&slabs),
                param(&stride),
                param(&arenas),
                param(&gsize),
                param(&radius),
                param(&restitution),
                param(&obs),
            ];
            gpu.run(heap, c"collide_groups", arenas as usize, 64, &mut args)
        })
    }

    /// As `Batch::body_ray_distances`; `out` is `envs * rays` floats on the device.
    pub fn body_ray_distances(
        &mut self,
        directions: &[f32],
        range: f32,
        out: DevicePtr,
    ) -> Result<(), String> {
        let count = directions.len() / 3;
        if count == 0
            || count > 1024
            || directions.len() != count * 3
            || !range.is_finite()
            || range <= 0.
            || range > 10000.
        {
            return Err("Use 1..1024 rays per environment and a finite range in (0,10000]".into());
        }
        // A policy typically uses the same rays for every decision. Compare
        // contents, including signed zero, since callers can edit arrays in place.
        let bits = || directions.iter().map(|d| d.to_bits());
        let changed = !bits().eq(self.cached_directions.iter().copied());
        let mut local = Vec::new();
        if changed {
            local.reserve(directions.len());
            for d in directions.as_chunks::<3>().0 {
                let d = glam::Vec3::from_array(*d);
                let length = d.length();
                if !d.is_finite() || !length.is_finite() || length < 1e-6 {
                    return Err("Directions must be finite with nonzero lengths".into());
                }
                local.extend_from_slice(&(d / length).to_array());
            }
        }
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let rays = count as u32;
        let gpu = self.gpu;
        gpu.with(|| {
            if changed {
                self.cached_directions.clear();
                gpu.upload(self.directions, &local)?;
                self.cached_directions.extend(bits());
            }
            let mut params = [
                param(&level),
                param(&slabs),
                param(&stride),
                param(&envs),
                param(&self.directions),
                param(&rays),
                param(&range),
                param(&out),
            ];
            self.run(c"raycast", self.envs * count, 256, &mut params)
        })
    }
    /// `mrl_state_features` (`avatar` false) or `mrl_avatar_features` (true); `out` is
    /// `envs * FEATURE_DIM` or `envs * AVATAR_DIM` device floats.
    pub fn features(&mut self, avatar: bool, out: DevicePtr) -> Result<(), String> {
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let kind = avatar as u32;
        let gpu = self.gpu;
        gpu.with(|| {
            let mut params = [
                param(&level),
                param(&slabs),
                param(&stride),
                param(&envs),
                param(&kind),
                param(&out),
            ];
            self.run(c"features", self.envs, 32, &mut params)
        })
    }
    /// As `Batch::render`; `out` is `envs * height * width * channels` device bytes.
    pub fn render(&mut self, camera: &Camera, out: DevicePtr) -> Result<(), String> {
        camera.validate()?;
        let gpu = self.gpu;
        let focal = camera.focal();
        let (width, height) = (camera.width as u32, camera.height as u32);
        let channels = camera.channels as u32;
        let tiles = camera.width.div_ceil(TILE) * camera.height.div_ceil(TILE);
        gpu.with(|| {
            let mut first = 0;
            while first < self.envs {
                let bytes = self.room * TRIANGLE_FLOATS * 4;
                let group = (SCENE_BYTES / bytes).max(1).min(self.envs);
                if self.triangles == 0 {
                    self.triangles = gpu.alloc(group * bytes)?;
                }
                if self.counts == 0 {
                    self.counts = gpu.alloc(self.envs * 4)?;
                }
                let count = group.min(self.envs - first);
                let slabs = self.slabs + (first * self.stride) as u64;
                let (stride, listed, room) = (self.stride as u64, count as u32, self.room as u32);
                let mut params = [
                    param(&self.level),
                    param(&self.geometry),
                    param(&slabs),
                    param(&stride),
                    param(&listed),
                    param(&width),
                    param(&height),
                    param(&camera.fov),
                    param(&camera.distance),
                    param(&camera.lift),
                    param(&camera.far),
                    param(&focal),
                    param(&room),
                    param(&self.triangles),
                    param(&self.counts),
                ];
                self.run_from(first, c"scene", count, 32, &mut params)?;
                let mut counts = vec![0u32; count];
                gpu.download(&mut counts, self.counts)?;
                let most = counts.iter().copied().max().unwrap_or(0) as usize;
                if most > self.room {
                    self.room = (most + most / 4).next_multiple_of(256);
                    // SAFETY: allocated above; the next pass makes a larger one.
                    unsafe { cu!(gpu, free(self.triangles))? };
                    self.triangles = 0;
                    continue;
                }
                let start = first as u32;
                let mut params = [
                    param(&self.triangles),
                    param(&self.counts),
                    param(&listed),
                    param(&start),
                    param(&room),
                    param(&width),
                    param(&height),
                    param(&channels),
                    param(&camera.far),
                    param(&out),
                ];
                self.run(c"rasterize", count * tiles, 128, &mut params)?;
                first += count;
            }
            Ok(())
        })
    }
    fn block(&self, env: usize) -> Result<DevicePtr, String> {
        if env >= self.envs {
            return Err("environment index out of range".into());
        }
        Ok(self.slabs + (env * self.stride) as u64)
    }
    /// Room for a copy of environment `env`'s block.
    fn copy_bytes(&self, env: usize) -> Result<usize, String> {
        let used = self.used(env)?;
        Ok((used + used / 16 + 1024)
            .next_multiple_of(8)
            .min(self.stride))
    }
    /// Where environment `env`'s `State` is.
    fn state_address(&self, env: usize) -> Result<u64, String> {
        Ok(self.block(env)? + STATE_OFFSET as u64)
    }
    /// Host copies of several environments' states, which the device clones into host
    /// memory in parallel, so that the copies' pointers are host ones.
    fn fetch(&self, envs: &[usize]) -> Result<Vec<State>, String> {
        let sources = envs
            .iter()
            .map(|&env| self.state_address(env))
            .collect::<Result<Vec<_>, _>>()?;
        let (gpu, stride) = (self.gpu, self.stride);
        gpu.with(|| {
            let mut staging = gpu.staging.lock().map_err(|e| e.to_string())?;
            let mut states = Vec::with_capacity(envs.len());
            for group in sources.chunks(FETCHED) {
                let image = gpu.staged(&mut staging, group.len() * stride)?.base();
                let copies: Vec<_> = (group.iter().enumerate())
                    .map(|(i, &source)| (source, image as u64 + (i * stride) as u64, stride as u64))
                    .collect();
                gpu.clone_states(&copies)?;
                for i in 0..group.len() {
                    // SAFETY: block `i` holds a `State` of this build's layout; the clone
                    // owns its own memory.
                    let state = unsafe { &*image.add(i * stride + STATE_OFFSET).cast::<State>() };
                    states.push(state.clone());
                }
            }
            Ok(states)
        })
    }
    /// Fetches the states of `envs` together, for the `download`s that follow.
    pub fn prefetch(&self, envs: &[usize]) -> Result<(), String> {
        let states = self.fetch(envs)?;
        let mut fetched = self.states.lock().map_err(|e| e.to_string())?;
        fetched.extend(envs.iter().copied().zip(states));
        Ok(())
    }
    /// A host copy of one environment's state.
    pub fn download(&self, env: usize) -> Result<State, String> {
        if let Some(state) = self.states.lock().map_err(|e| e.to_string())?.get(&env) {
            return Ok(state.clone());
        }
        self.fetch(&[env])?
            .pop()
            .ok_or_else(|| "no state was fetched".into())
    }
    /// Replaces one environment's state with a host state of the same level.
    pub fn upload(&mut self, env: usize, state: &State) -> Result<(), String> {
        let slab = self.block(env)?;
        let gpu = self.gpu;
        gpu.with(|| {
            self.changing()?;
            let mut staging = gpu.staging.lock().map_err(|e| e.to_string())?;
            let image = gpu.staged(&mut staging, self.stride)?;
            let source = image.enter(|| Box::into_raw(Box::new(state.clone())));
            if image.overflowed() {
                return Err("the state does not fit its block".into());
            }
            gpu.clone_states(&[(source as u64, slab, self.stride as u64)])
        })
    }
    /// Bytes of environment `env`'s block in use.
    pub fn used(&self, env: usize) -> Result<usize, String> {
        let slab = self.block(env)?;
        let mut header = [0u64; 2];
        self.gpu.with(|| self.gpu.download(&mut header, slab))?;
        Ok((header[0] - slab) as usize)
    }
    /// The copy itself is made with the others asked for before the next state change.
    pub fn snapshot(&self, env: usize) -> Result<GpuSnapshot, String> {
        let source = self.state_address(env)?;
        let bytes = self.copy_bytes(env)?;
        let gpu = self.gpu;
        let block = gpu.with(|| {
            Ok(Arc::new(Block {
                address: gpu.alloc(bytes)?,
            }))
        })?;
        gpu.pending
            .lock()
            .map_err(|e| e.to_string())?
            .push(Pending {
                source,
                block: block.clone(),
                bytes: bytes as u64,
            });
        Ok(GpuSnapshot {
            block,
            stride: self.stride,
            key: self.compiled().snapshot_key,
        })
    }
    /// Copies each snapshot into its environment in one launch and writes all
    /// observations. An environment listed twice gets the last one.
    pub fn restore<'a>(
        &mut self,
        pairs: impl IntoIterator<Item = (usize, &'a GpuSnapshot)>,
        obs: DevicePtr,
    ) -> Result<(), String> {
        let mut table = vec![0u64; self.envs];
        for (env, snapshot) in pairs {
            if env >= self.envs {
                return Err("environment index out of range".into());
            }
            if snapshot.key != self.compiled().snapshot_key || snapshot.stride != self.stride {
                return Err("snapshot belongs to a different batch".into());
            }
            table[env] = snapshot.block.address;
        }
        let (level, slabs) = (self.level, self.slabs);
        let (stride, envs) = (self.stride as u64, self.envs as u32);
        let sources = self.sources;
        let gpu = self.gpu;
        gpu.with(|| {
            self.changing()?;
            gpu.upload(sources, &table)?;
            let mut params = [
                param(&level),
                param(&slabs),
                param(&stride),
                param(&envs),
                param(&sources),
                param(&obs),
            ];
            self.run(c"restore", self.envs, 32, &mut params)
        })
    }
}
impl Drop for GpuBatch {
    fn drop(&mut self) {
        let gpu = self.gpu;
        let _ = gpu.with(|| {
            // Pending snapshots may still have to read this batch's states.
            let _ = gpu.flush();
            for address in [
                self.image,
                self.slabs,
                self.directions,
                self.sources,
                self.triangles,
                self.counts,
            ] {
                if address != 0 {
                    // SAFETY: allocated in `new`.
                    unsafe { cu!(gpu, free(address))? };
                }
            }
            Ok(())
        });
    }
}
