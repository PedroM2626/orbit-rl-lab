//! The entry points of the GPU build. One thread works on one environment (or one ray),
//! calling the same methods the CPU batch calls.
use crate::gpu_abi::*;
use crate::raster::{self, Projected, Window};
use crate::sim::{Camera, CompiledLevel, RenderScene, Sink, State, FEATURE_DIM, OBS_DIM};
use core::arch::nvptx::*;
use core::sync::atomic::{AtomicU32, Ordering};

#[no_mangle]
static mut MRL_HEAP: Heap = Heap {
    base: 0,
    stride: 0,
    table: 0,
};
#[no_mangle]
static MRL_PANIC: [AtomicU32; PANIC_WORDS] = [const { AtomicU32::new(0) }; PANIC_WORDS];

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    MRL_PANIC[0].fetch_add(1, Ordering::Relaxed);
    if let Some(at) = info.location() {
        MRL_PANIC[1].store(at.line(), Ordering::Relaxed);
        let name = at.file().as_bytes();
        let name = &name[name.len().saturating_sub((PANIC_WORDS - 2) * 4)..];
        let mut words = [0u32; PANIC_WORDS - 2];
        for (i, &byte) in name.iter().enumerate() {
            words[i / 4] |= (byte as u32) << (8 * (i % 4));
        }
        for (slot, word) in MRL_PANIC[2..].iter().zip(words) {
            slot.store(word, Ordering::Relaxed);
        }
    }
    // Ends this thread alone and leaves the context usable.
    unsafe { core::arch::asm!("exit;", options(noreturn)) }
}

/// Allocates from the block of the environment this thread works on.
struct SlabHeap;
impl SlabHeap {
    /// This thread's block, or null in a kernel that was given none.
    #[inline(always)]
    unsafe fn block() -> *mut SlabHeader {
        let heap = core::ptr::read_volatile(core::ptr::addr_of!(MRL_HEAP));
        let thread = std::thread_index();
        let address = if heap.table != 0 {
            *(heap.table as *const u64).add(thread)
        } else if heap.base != 0 {
            heap.base + thread as u64 * heap.stride
        } else {
            0
        };
        address as *mut SlabHeader
    }
}
unsafe impl core::alloc::GlobalAlloc for SlabHeap {
    unsafe fn alloc(&self, layout: core::alloc::Layout) -> *mut u8 {
        let slab = Self::block();
        if slab.is_null() {
            return core::ptr::null_mut();
        }
        let align = layout.align().max(8) as u64;
        let at = ((*slab).next + align - 1) & !(align - 1);
        let next = at + layout.size() as u64;
        if next > (*slab).end {
            return core::ptr::null_mut();
        }
        (*slab).next = next;
        at as *mut u8
    }
    /// The latest allocation grows where it is. The default would leave every smaller
    /// buffer of a list collected on each step (`clone_positions`) behind it.
    unsafe fn realloc(&self, p: *mut u8, layout: core::alloc::Layout, size: usize) -> *mut u8 {
        let slab = Self::block();
        if p as u64 + layout.size() as u64 == (*slab).next {
            let next = p as u64 + size as u64;
            if next > (*slab).end {
                return core::ptr::null_mut();
            }
            (*slab).next = next;
            return p;
        }
        let to = self.alloc(core::alloc::Layout::from_size_align_unchecked(
            size,
            layout.align(),
        ));
        if !to.is_null() {
            core::ptr::copy_nonoverlapping(p, to, layout.size().min(size));
        }
        to
    }
    /// Only the latest allocation can be given back, which covers temporaries.
    unsafe fn dealloc(&self, p: *mut u8, layout: core::alloc::Layout) {
        let slab = Self::block();
        if p as u64 + layout.size() as u64 == (*slab).next {
            (*slab).next = p as u64;
        }
    }
}
#[global_allocator]
static HEAP: SlabHeap = SlabHeap;

use alloc::boxed::Box;

#[inline(always)]
unsafe fn index() -> usize {
    (_block_idx_x() * _block_dim_x() + _thread_idx_x()) as usize
}

/// Empties the block at `slab` of `stride` bytes: allocations follow the `State`.
unsafe fn start_block(slab: *mut u8, stride: u64) {
    let header = &mut *(slab as *mut SlabHeader);
    header.end = slab as u64 + stride;
    header.next = slab as u64 + (STATE_OFFSET + core::mem::size_of::<State>()) as u64;
}

/// Puts a clone of `source` into the block at `slab`, which must be this thread's heap.
/// `Clone` follows the types, so every pointer of the copy is right.
unsafe fn copy_state(source: *const State, slab: *mut u8, stride: u64) {
    start_block(slab, stride);
    core::ptr::write(slab.add(STATE_OFFSET) as *mut State, (*source).clone());
}

/// Thread `i` clones the state at `sources[i]`, wherever it lives, into the block of
/// `sizes[i]` bytes that is its heap.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn clone_states(sources: *const u64, sizes: *const u64, count: u32) {
    let i = index();
    if i < count as usize {
        let block = SlabHeap::block() as *mut u8;
        copy_state(*sources.add(i) as *const State, block, *sizes.add(i));
    }
}

/// One thread clones the host's level and camera geometry into the block that is the
/// heap, and writes where the two ended up.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn clone_level(
    level: *const CompiledLevel,
    geometry: *const RenderScene,
    out: *mut u64,
) {
    if index() == 0 {
        let heap = core::ptr::read_volatile(core::ptr::addr_of!(MRL_HEAP));
        start_block(heap.base as *mut u8, heap.stride);
        let mut to = Box::<CompiledLevel>::new_uninit();
        (*level).clone_to(to.as_mut_ptr());
        *out = Box::into_raw(to) as u64;
        *out.add(1) = Box::into_raw(Box::new((*geometry).clone())) as u64;
    }
}

#[inline(always)]
unsafe fn state<'a>(slabs: *mut u8, stride: u64, env: usize) -> &'a mut State {
    &mut *(slabs.add(env * stride as usize + STATE_OFFSET) as *mut State)
}

/// Writes the device sizes the host compares with its own.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn layout(out: *mut u64) {
    if index() == 0 {
        for (i, v) in crate::sim::layout_words().iter().enumerate() {
            *out.add(i) = *v;
        }
    }
}

/// `rays` distances per environment, one thread per ray.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn raycast(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    directions: *const f32,
    rays: u32,
    range: f32,
    out: *mut f32,
) {
    let i = index();
    let rays = rays as usize;
    // A queued rollout checks for panics once at the end. Never read a state
    // that an earlier launch on the same stream failed to finish writing.
    if i >= envs as usize * rays || MRL_PANIC[0].load(Ordering::Relaxed) != 0 {
        return;
    }
    // Rays for one environment read the same state concurrently.
    let s = &*slabs
        .add((i / rays) * stride as usize + STATE_OFFSET)
        .cast::<State>();
    let d = directions.add(i % rays * 3);
    let local = glam::Vec3::new(*d, *d.add(1), *d.add(2));
    let frame = s.body_frame();
    *out.add(i) = s.body_ray(&*level, &frame, local, range);
}

/// Starts new episodes where `mask` is nonzero (everywhere when it is null), as
/// `Batch::reset` does, and writes every environment's observation.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn reset(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    mask: *const u8,
    seed: u64,
    obs: *mut f32,
) {
    let i = index();
    if i >= envs as usize {
        return;
    }
    if mask.is_null() || *mask.add(i) != 0 {
        let slab = slabs.add(i * stride as usize);
        start_block(slab, stride);
        // The old state's memory is simply reused, so nothing is dropped.
        core::ptr::write(
            slab.add(STATE_OFFSET) as *mut State,
            State::new(&*level, seed.wrapping_add(i as u64)),
        );
    }
    let out = core::slice::from_raw_parts_mut(obs.add(i * OBS_DIM), OBS_DIM);
    state(slabs, stride, i).observe(&*level, out);
}

/// For each environment with a nonzero `sources` entry, puts in place a clone of the state
/// saved there. Writes every environment's observation.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn restore(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    sources: *const u64,
    obs: *mut f32,
) {
    let i = index();
    if i >= envs as usize {
        return;
    }
    let source = *sources.add(i) as *const u8;
    if !source.is_null() {
        let from = source.add(STATE_OFFSET) as *const State;
        let luck = state(slabs, stride, i).luck();
        copy_state(from, slabs.add(i * stride as usize), stride);
        state(slabs, stride, i).keep_luck(luck);
    }
    let out = core::slice::from_raw_parts_mut(obs.add(i * OBS_DIM), OBS_DIM);
    state(slabs, stride, i).observe(&*level, out);
}

/// One decision per environment, as `Batch::step_repeat`.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn step_repeat_v2(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    first: *const f32,
    held: *const f32,
    width: u32,
    repeat: u32,
    ground_crouch: u32,
    obs: *mut f32,
    rewards: *mut f32,
    terminated: *mut u8,
    truncated: *mut u8,
    terminal_obs: *mut f32,
    success: *mut u8,
    reset_seed: u64,
) {
    let i = index();
    if i >= envs as usize || MRL_PANIC[0].load(Ordering::Relaxed) != 0 {
        return;
    }
    let width = width as usize;
    let s = state(slabs, stride, i);
    let first = core::slice::from_raw_parts(first.add(i * width), width);
    let held = core::slice::from_raw_parts(held.add(i * width), width);
    *rewards.add(i) = s.decide(&*level, first, held, repeat as usize, ground_crouch != 0);
    let out = core::slice::from_raw_parts_mut(obs.add(i * OBS_DIM), OBS_DIM);
    *terminated.add(i) = s.terminated as u8;
    *truncated.add(i) = s.truncated as u8;
    if terminal_obs.is_null() {
        s.observe(&*level, out);
        return;
    }
    // Preserve terminal features before reusing the slab. No host-side
    // done check, second kernel launch or per-episode state download.
    *success.add(i) = s.success as u8;
    let reached = core::slice::from_raw_parts_mut(terminal_obs.add(i * OBS_DIM), OBS_DIM);
    s.observe(&*level, reached);
    if s.terminated || s.truncated {
        let slab = slabs.add(i * stride as usize);
        start_block(slab, stride);
        let slot = slab.add(STATE_OFFSET) as *mut State;
        core::ptr::write(slot, State::new(&*level, reset_seed.wrapping_add(i as u64)));
        (*slot).observe(&*level, out);
    } else {
        out.copy_from_slice(reached);
    }
}

/// Writes the projected triangles of one environment, counting also those that do not fit.
struct SceneSink {
    out: *mut f32,
    capacity: usize,
    count: usize,
    width: usize,
    height: usize,
    focal: f32,
}
impl Sink for SceneSink {
    fn triangle(&mut self, corners: [glam::Vec3; 3], color: glam::Vec3) {
        let (clipped, count) = raster::clip(corners);
        for i in 1..count.saturating_sub(1) {
            let p = Projected::new(
                [clipped[0], clipped[i], clipped[i + 1]],
                self.width,
                self.height,
                self.focal,
            );
            if p.bounds(self.width, self.height).is_none() {
                continue;
            }
            if self.count < self.capacity {
                let values = [
                    p.x[0], p.x[1], p.x[2], p.y[0], p.y[1], p.y[2], p.z[0], p.z[1], p.z[2],
                    color.x, color.y, color.z,
                ];
                // SAFETY: the buffer holds `capacity` triangles for this environment.
                unsafe {
                    let to = self.out.add(self.count * TRIANGLE_FLOATS);
                    for (k, value) in values.into_iter().enumerate() {
                        *to.add(k) = value;
                    }
                }
            }
            self.count += 1;
        }
    }
}

/// The first half of rendering: each thread lists one environment's visible triangles.
/// `slabs` and the heap start at the first environment of this launch.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn scene(
    level: *const CompiledLevel,
    geometry: *const RenderScene,
    slabs: *mut u8,
    stride: u64,
    count: u32,
    width: u32,
    height: u32,
    fov: f32,
    distance: f32,
    lift: f32,
    far: f32,
    focal: f32,
    capacity: u32,
    triangles: *mut f32,
    counts: *mut u32,
) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let camera = Camera {
        width: width as usize,
        height: height as usize,
        fov,
        distance,
        lift,
        far,
        channels: 1,
        pose: None,
    };
    let mut sink = SceneSink {
        out: triangles.add(i * capacity as usize * TRIANGLE_FLOATS),
        capacity: capacity as usize,
        count: 0,
        width: camera.width,
        height: camera.height,
        focal,
    };
    // Rendering only borrows the state, so its temporaries are given back afterwards.
    let header = slabs.add(i * stride as usize) as *mut SlabHeader;
    let mark = (*header).next;
    let s = state(slabs, stride, i);
    crate::sim::emit(&*level, &*geometry, s, &camera, focal, &mut sink);
    (*header).next = mark;
    *counts.add(i) = sink.count as u32;
}

/// The second half: each thread draws one tile of one environment's image.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn rasterize(
    triangles: *const f32,
    counts: *const u32,
    count: u32,
    first: u32,
    capacity: u32,
    width: u32,
    height: u32,
    channels: u32,
    far: f32,
    out: *mut u8,
) {
    let (width, height, channels) = (width as usize, height as usize, channels as usize);
    let across = width.div_ceil(TILE);
    let tiles = across * height.div_ceil(TILE);
    let i = index();
    if i >= count as usize * tiles {
        return;
    }
    let (env, tile) = (i / tiles, i % tiles);
    let window = Window {
        x0: tile % across * TILE,
        y0: tile / across * TILE,
        width: TILE,
        height: TILE,
    };
    let mut depth = [f32::INFINITY; TILE * TILE];
    let mut rgb = [0u8; TILE * TILE * 3];
    for pixel in rgb.as_chunks_mut::<3>().0 {
        *pixel = raster::SKY_BYTES;
    }
    let listed = (*counts.add(env)).min(capacity) as usize;
    let list = triangles.add(env * capacity as usize * TRIANGLE_FLOATS);
    for k in 0..listed {
        let t = list.add(k * TRIANGLE_FLOATS);
        let p = Projected {
            x: [*t, *t.add(1), *t.add(2)],
            y: [*t.add(3), *t.add(4), *t.add(5)],
            z: [*t.add(6), *t.add(7), *t.add(8)],
        };
        let Some(bounds) = p.bounds(width, height) else {
            continue;
        };
        let (x0, x1, y0, y1) = bounds;
        if x1 < window.x0 || x0 >= window.x0 + TILE || y1 < window.y0 || y0 >= window.y0 + TILE {
            continue;
        }
        let color = glam::Vec3::new(*t.add(9), *t.add(10), *t.add(11));
        raster::draw(&p, color, far, bounds, window, &mut rgb, &mut depth);
    }
    let image = out.add((first as usize + env) * width * height * channels);
    for y in window.y0..(window.y0 + TILE).min(height) {
        for x in window.x0..(window.x0 + TILE).min(width) {
            let local = ((y - window.y0) * TILE + (x - window.x0)) * 3;
            let pixel = [rgb[local], rgb[local + 1], rgb[local + 2]];
            let at = image.add((y * width + x) * channels);
            if channels == 3 {
                for (k, value) in pixel.into_iter().enumerate() {
                    *at.add(k) = value;
                }
            } else {
                *at = crate::sim::luma(pixel);
            }
        }
    }
}

/// `State::mechanics_features` (`avatar` 0) or `State::avatar_features` (`avatar` 1) of
/// each environment.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn features(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    avatar: u32,
    out: *mut f32,
) {
    let i = index();
    if i >= envs as usize {
        return;
    }
    let header = slabs.add(i * stride as usize) as *mut SlabHeader;
    let mark = (*header).next;
    let s = state(slabs, stride, i);
    if avatar != 0 {
        let to = core::slice::from_raw_parts_mut(out.add(i * AVATAR_DIM), AVATAR_DIM);
        s.avatar_features(to);
    } else {
        let to = core::slice::from_raw_parts_mut(out.add(i * FEATURE_DIM), FEATURE_DIM);
        to.copy_from_slice(&s.mechanics_features(&*level));
    }
    (*header).next = mark;
}

/// Pairwise 3D elastic body-to-body collision inside contiguous `group_size` MARL arenas on GPU.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn collide_groups(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    arenas: u32,
    group_size: u32,
    radius: f32,
    restitution: f32,
    obs: *mut f32,
) {
    let k = index();
    if k >= arenas as usize {
        return;
    }
    let m = group_size as usize;
    let base = k * m;
    let min_dist = 2.0 * radius;
    let mut any_hit = false;
    for a in 0..m {
        let sa = state(slabs, stride, base + a);
        if sa.done() {
            continue;
        }
        for b in (a + 1)..m {
            let sb = state(slabs, stride, base + b);
            if sb.done() {
                continue;
            }
            let delta = sb.position - sa.position;
            let dist = delta.length();
            if dist < min_dist {
                let normal = if dist > 1e-5 {
                    delta / dist
                } else {
                    glam::Vec3::X
                };
                let half_pen = 0.5 * (min_dist - dist);
                sa.position -= normal * half_pen;
                sb.position += normal * half_pen;
                let rel_vn = (sb.velocity - sa.velocity).dot(normal);
                if rel_vn < 0.0 {
                    let imp = -0.5 * (1.0 + restitution) * rel_vn;
                    sa.velocity = (sa.velocity - normal * imp).clamp_length_max(65.0);
                    sb.velocity = (sb.velocity + normal * imp).clamp_length_max(65.0);
                }
                any_hit = true;
            }
        }
    }
    if any_hit {
        for slot in 0..m {
            let idx = base + slot;
            let s = state(slabs, stride, idx);
            let out = core::slice::from_raw_parts_mut(obs.add(idx * OBS_DIM), OBS_DIM);
            s.observe(&*level, out);
        }
    }
}

/// Assigns per-slot character IDs (0=Mario, 1=Luigi, 2=Wario, 3=Yoshi) on GPU and refreshes obs.
#[no_mangle]
pub unsafe extern "gpu-kernel" fn set_characters(
    level: *const CompiledLevel,
    slabs: *mut u8,
    stride: u64,
    envs: u32,
    char_ids: *const u64,
    obs: *mut f32,
) {
    let i = index();
    if i >= envs as usize {
        return;
    }
    let ch = match *char_ids.add(i) {
        1 => crate::avatar::Character::Luigi,
        2 => crate::avatar::Character::Wario,
        3 => crate::avatar::Character::Yoshi,
        _ => crate::avatar::Character::Mario,
    };
    let s = state(slabs, stride, i);
    s.avatar = crate::avatar::AvatarState::new(ch);
    let out = core::slice::from_raw_parts_mut(obs.add(i * OBS_DIM), OBS_DIM);
    s.observe(&*level, out);
}
