//! C ABI of the GPU batch. Buffers given as integers are device addresses (for example
//! `tensor.data_ptr()` of a CUDA tensor).
use super::batch::GpuSnapshot;
use super::GpuBatch;
use crate::avatar::Character;
use crate::sim::{Batch, Camera};
use crate::{error, load_with_loadout, protect, string};
use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn handle<T>(f: impl FnOnce() -> Result<T, String>) -> *mut T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => Box::into_raw(Box::new(value)),
        Ok(Err(e)) => {
            error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            error("Rust panic caught at FFI boundary");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// UTF-8 NUL-terminated strings. The handle must not be used concurrently.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_create(
    path: *const c_char,
    variant: *const c_char,
    count: usize,
    seed: u64,
    character: u32,
    secondary_nozzle: u32,
) -> *mut GpuBatch {
    handle(|| {
        let variant = if variant.is_null() {
            ""
        } else {
            string(variant)?
        };
        // The IDs of `mrl_create_loadout`; `u32::MAX` keeps the level's own.
        let character = match character {
            0 => Some(Character::Mario),
            1 => Some(Character::Luigi),
            2 => Some(Character::Wario),
            3 => Some(Character::Yoshi),
            u32::MAX => None,
            _ => return Err("unknown character ID".into()),
        };
        let nozzle = match secondary_nozzle {
            0 => Some("hover"),
            1 => Some("rocket"),
            2 => Some("turbo"),
            u32::MAX => None,
            _ => return Err("unknown secondary nozzle ID".into()),
        };
        let level = load_with_loadout(string(path)?, variant, character, nozzle)?;
        GpuBatch::new(&level, variant, count, seed, 0)
    })
}
/// `mrl_state_features` (`avatar` 0) or `mrl_avatar_features` (1) into device memory.
///
/// # Safety
/// A valid handle and a device buffer of `num_envs` rows of that function's width.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_features(batch: *mut GpuBatch, avatar: u8, out: u64) -> i32 {
    protect(|| {
        batch
            .as_mut()
            .ok_or("null batch")?
            .features(avatar != 0, out)
    })
}
/// Camera images of every environment, as `mrl_render`, into device memory.
///
/// # Safety
/// A valid handle and `num_envs * height * width * channels` device bytes.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_render(
    batch: *mut GpuBatch,
    width: usize,
    height: usize,
    channels: usize,
    fov_degrees: f32,
    distance: f32,
    lift: f32,
    far: f32,
    out: u64,
) -> i32 {
    protect(|| {
        let camera = Camera {
            width,
            height,
            fov: fov_degrees,
            distance,
            lift,
            far,
            channels,
            pose: None,
        };
        batch.as_mut().ok_or("null batch")?.render(&camera, out)
    })
}
/// # Safety
/// A handle from `mrl_gpu_create`, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_destroy(batch: *mut GpuBatch) {
    if !batch.is_null() {
        drop(Box::from_raw(batch));
    }
}
/// Writes the bytes of the compiled level and of each environment's block.
///
/// # Safety
/// A valid handle and two writable words.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_sizes(batch: *const GpuBatch, out: *mut u64) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() {
            return Err("null output".into());
        }
        *out = b.level_bytes() as u64;
        *out.add(1) = b.stride() as u64;
        Ok(())
    })
}
/// # Safety
/// A valid handle; device buffers for `num_envs` environments (`obs` 64 floats each),
/// `mask` bytes or 0 for all.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_reset(
    batch: *mut GpuBatch,
    mask: u64,
    seed: u64,
    obs: u64,
) -> i32 {
    protect(|| batch.as_mut().ok_or("null batch")?.reset(mask, seed, obs))
}
/// # Safety
/// A valid handle and device buffers shaped as in `mrl_step_repeat`.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_step_repeat(
    batch: *mut GpuBatch,
    first: u64,
    held: u64,
    width: usize,
    repeat: u32,
    ground_crouch: u8,
    obs: u64,
    rewards: u64,
    terminated: u64,
    truncated: u64,
) -> i32 {
    protect(|| {
        batch.as_mut().ok_or("null batch")?.step_repeat(
            first,
            held,
            width,
            repeat,
            ground_crouch != 0,
            obs,
            rewards,
            terminated,
            truncated,
        )
    })
}
/// Step, record terminal observations and immediately reset finished slots.
///
/// # Safety
/// Same device buffers as mrl_gpu_step_repeat, plus a separate float32
/// [envs, OBS_DIM] terminal observation and one success byte per environment.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_step_autoreset(
    batch: *mut GpuBatch,
    first: u64,
    held: u64,
    width: usize,
    repeat: u32,
    ground_crouch: u8,
    obs: u64,
    rewards: u64,
    terminated: u64,
    truncated: u64,
    terminal_obs: u64,
    success: u64,
    reset_seed: u64,
) -> i32 {
    protect(|| {
        if terminal_obs == 0 || success == 0 {
            return Err("missing device outcome buffer".into());
        }
        batch.as_mut().ok_or("null batch")?.step_with_reset(
            first,
            held,
            width,
            repeat,
            ground_crouch != 0,
            obs,
            rewards,
            terminated,
            truncated,
            terminal_obs,
            success,
            reset_seed,
        )
    })
}
/// # Safety
/// Nine live, contiguous device buffers in the order of step_autoreset
/// plus the float32 ray output. The synchronous callback only queues tensor
/// work on the default stream. It must not call any simulator API.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_rollout(
    batch: *mut GpuBatch,
    steps: u32,
    width: u32,
    repeat: u32,
    seed: u64,
    rays: u32,
    range: f32,
    buffers: *const [u64; 9],
    policy: Option<extern "C" fn(u32) -> i32>,
) -> i32 {
    protect(|| {
        batch.as_mut().ok_or("null batch")?.rollout(
            steps,
            width,
            repeat,
            seed,
            rays,
            range,
            *buffers.as_ref().ok_or("null buffers")?,
            policy.ok_or("null policy")?,
        )
    })
}
/// # Safety
/// A valid handle and `num_envs * OBS_DIM` device floats in `obs`.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_collide_groups(
    batch: *mut GpuBatch,
    group_size: usize,
    radius: f32,
    restitution: f32,
    obs: u64,
) -> i32 {
    protect(|| {
        batch
            .as_mut()
            .ok_or("null batch")?
            .collide_groups(group_size, radius, restitution, obs)
    })
}

/// # Safety
/// A valid handle, `count*3` host floats and `num_envs*count` device floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_body_raycast(
    batch: *mut GpuBatch,
    directions: *const f32,
    count: usize,
    range: f32,
    out: u64,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if directions.is_null() || count == 0 || count > 1024 {
            return Err("Invalid ray directions".into());
        }
        b.body_ray_distances(
            std::slice::from_raw_parts(directions, count * 3),
            range,
            out,
        )
    })
}
/// Copies GPU environment `env` into environment `slot` of a CPU batch of the same level.
///
/// # Safety
/// Valid handles from this library.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_download(
    batch: *const GpuBatch,
    env: usize,
    cpu: *mut Batch,
    slot: usize,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        let cpu = cpu.as_mut().ok_or("null batch")?;
        if !b.same_level(&cpu.compiled) {
            return Err("the batches hold different levels or variants".into());
        }
        let state = b.download(env)?;
        *cpu.states.get_mut(slot).ok_or("slot out of range")? = state;
        Ok(())
    })
}
/// Fetches the states of `count` environments together, for the downloads that follow.
///
/// # Safety
/// A valid handle and `count` readable entries.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_prefetch(
    batch: *const GpuBatch,
    envs: *const usize,
    count: usize,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if envs.is_null() {
            return Err("no environments".into());
        }
        b.prefetch(std::slice::from_raw_parts(envs, count))
    })
}
/// Copies environment `slot` of a CPU batch of the same level into GPU environment `env`.
///
/// # Safety
/// Valid handles from this library.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_upload(
    batch: *mut GpuBatch,
    env: usize,
    cpu: *const Batch,
    slot: usize,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        let cpu = cpu.as_ref().ok_or("null batch")?;
        if !b.same_level(&cpu.compiled) {
            return Err("the batches hold different levels or variants".into());
        }
        b.upload(env, cpu.states.get(slot).ok_or("slot out of range")?)
    })
}
/// # Safety
/// A valid handle. Free the result with `mrl_gpu_snapshot_destroy`.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_snapshot(batch: *const GpuBatch, env: usize) -> *mut GpuSnapshot {
    handle(|| batch.as_ref().ok_or("null batch")?.snapshot(env))
}
/// # Safety
/// A snapshot from `mrl_gpu_snapshot`, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_snapshot_destroy(snapshot: *mut GpuSnapshot) {
    if !snapshot.is_null() {
        drop(Box::from_raw(snapshot));
    }
}
/// Restores `snapshots[k]` into environment `envs[k]` for each of `count` pairs.
///
/// # Safety
/// Valid handles, `count` readable entries in both arrays and a device `obs` buffer.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_restore(
    batch: *mut GpuBatch,
    envs: *const usize,
    snapshots: *const *const GpuSnapshot,
    count: usize,
    obs: u64,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if envs.is_null() || snapshots.is_null() || count == 0 {
            return Err("nothing to restore".into());
        }
        let envs = std::slice::from_raw_parts(envs, count);
        let snapshots = std::slice::from_raw_parts(snapshots, count);
        let mut pairs = Vec::with_capacity(count);
        for (&env, &snapshot) in envs.iter().zip(snapshots) {
            pairs.push((env, snapshot.as_ref().ok_or("null snapshot")?));
        }
        b.restore(pairs, obs)
    })
}
/// Writes the bytes of environment `env`'s block in use.
///
/// # Safety
/// A valid handle and a writable word.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_used(batch: *const GpuBatch, env: usize, out: *mut u64) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() {
            return Err("null output".into());
        }
        *out = b.used(env)? as u64;
        Ok(())
    })
}
/// Assigns per-slot character IDs (0=Mario, 1=Luigi, 2=Wario, 3=Yoshi) on GPU,
/// persists them across resets, and writes updated observations.
///
/// # Safety
/// Valid handle, `ids` of length `num_envs`, and `obs` device buffer of `num_envs * OBS_DIM` floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_gpu_set_characters(
    batch: *mut GpuBatch,
    ids: *const u32,
    obs: u64,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if ids.is_null() {
            return Err("null character ID buffer".into());
        }
        let ids = std::slice::from_raw_parts(ids, b.len());
        b.set_characters(ids, obs)
    })
}
