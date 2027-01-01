pub mod avatar;
pub mod collision;
pub mod explore;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
mod gpu_abi;
pub mod level;
pub mod raster;
pub mod sim;
mod spline;

/// Target triple used to qualify compiler-dependent open-loop recordings.
#[no_mangle]
pub extern "C" fn mrl_build_target() -> *const std::ffi::c_char {
    concat!(env!("MRL_BUILD_TARGET"), "\0").as_ptr().cast()
}

use sim::{Batch, Snapshot, ACTION_DIM, EXTENDED_ACTION_DIM, OBS_DIM};
use std::{
    cell::RefCell,
    ffi::{c_char, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

thread_local! { static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap()); }
pub(crate) fn error(msg: impl ToString) {
    LAST_ERROR
        .with(|e| *e.borrow_mut() = CString::new(msg.to_string().replace('\0', " ")).unwrap());
}
pub(crate) fn protect(f: impl FnOnce() -> Result<(), String>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            error(e);
            -1
        }
        Err(_) => {
            error("Rust panic caught at FFI boundary");
            -1
        }
    }
}
pub(crate) unsafe fn string<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string pointer".into());
    }
    CStr::from_ptr(p).to_str().map_err(|e| e.to_string())
}
#[no_mangle]
pub extern "C" fn mrl_obs_dim() -> usize {
    OBS_DIM
}
#[no_mangle]
pub extern "C" fn mrl_action_dim() -> usize {
    ACTION_DIM
}
#[no_mangle]
pub extern "C" fn mrl_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}
/// # Safety
/// Input buffers contain count*9 / count*3 floats; RGB contains width*height*3
/// writable bytes. Inputs and output must not overlap.
#[no_mangle]
pub unsafe extern "C" fn mrl_rasterize(
    triangles: *const f32,
    colors: *const f32,
    count: usize,
    width: usize,
    height: usize,
    focal: f32,
    far: f32,
    rgb: *mut u8,
) -> i32 {
    protect(|| {
        if triangles.is_null() || colors.is_null() || rgb.is_null() {
            return Err("null raster buffer".into());
        }
        if count > 10_000_000 || width == 0 || height == 0 || width > 4096 || height > 4096 {
            return Err("invalid raster size".into());
        }
        raster::render(
            std::slice::from_raw_parts(triangles, count * 9),
            std::slice::from_raw_parts(colors, count * 3),
            width,
            height,
            focal,
            far,
            std::slice::from_raw_parts_mut(rgb, width * height * 3),
        )
    })
}

/// Renders the chase-camera image of every environment of the batch (parallel, native).
/// `out` holds `n * height * width * channels` bytes; channels is 1 (grayscale) or 3 (RGB).
///
/// # Safety
/// Valid handle and an output buffer of the stated size.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mrl_render(
    batch: *const Batch,
    width: usize,
    height: usize,
    channels: usize,
    fov_degrees: f32,
    distance: f32,
    lift: f32,
    far: f32,
    out: *mut u8,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() {
            return Err("null render buffer".into());
        }
        let camera = sim::Camera {
            width,
            height,
            fov: fov_degrees,
            distance,
            lift,
            far,
            channels,
            pose: None,
        };
        camera.validate()?;
        let len = b.states.len() * width * height * channels;
        b.render(&camera, std::slice::from_raw_parts_mut(out, len))
    })
}

/// The RGB image of environment `index` from a camera placed by the caller, for videos.
///
/// `pose` holds nine f32 values: eye, target and up, in level coordinates.
///
/// # Safety
/// Valid handle, `pose` of nine values and `out` of `height * width * 3` bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mrl_render_from(
    batch: *const Batch,
    index: usize,
    width: usize,
    height: usize,
    fov_degrees: f32,
    far: f32,
    pose: *const f32,
    out: *mut u8,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() || pose.is_null() {
            return Err("null render buffer".into());
        }
        let pose = std::slice::from_raw_parts(pose, 9);
        let camera = sim::Camera {
            width,
            height,
            fov: fov_degrees,
            distance: 1.0,
            lift: 0.0,
            far,
            channels: 3,
            pose: Some([0, 3, 6].map(|k| glam::Vec3::from_slice(&pose[k..k + 3]))),
        };
        camera.validate()?;
        let out = std::slice::from_raw_parts_mut(out, width * height * 3);
        b.render_from(index, &camera, out)
    })
}

/// Exports near-clipped camera-space lit triangles for every environment of the batch.
///
/// `counts` holds `n` u32 entries; `triangles` holds `n * capacity * 9` f32 values; `colors` holds
/// `n * capacity * 3` f32 values. Returns `0` when every environment fit within `capacity`, `2`
/// when any environment exceeded `capacity` (with the required counts written into `counts`), or
/// `-1` on invalid arguments.
///
/// # Safety
/// Valid handle and disjoint output buffers of the stated capacities.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mrl_scene(
    batch: *const Batch,
    width: usize,
    height: usize,
    fov_degrees: f32,
    distance: f32,
    lift: f32,
    far: f32,
    capacity: usize,
    counts: *mut u32,
    triangles: *mut f32,
    colors: *mut f32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        let b = batch.as_ref().ok_or("null batch")?;
        if counts.is_null() || (capacity > 0 && (triangles.is_null() || colors.is_null())) {
            return Err("null scene export buffer".into());
        }
        let camera = sim::Camera {
            width,
            height,
            fov: fov_degrees,
            distance,
            lift,
            far,
            channels: 3,
            pose: None,
        };
        camera.validate()?;
        let n = b.states.len();
        let tri_len = n
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(9))
            .ok_or("scene triangle buffer overflow")?;
        let col_len = n
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(3))
            .ok_or("scene color buffer overflow")?;
        let tri_slice = if tri_len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(triangles, tri_len)
        };
        let col_slice = if col_len == 0 {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(colors, col_len)
        };
        b.scene(
            &camera,
            capacity,
            std::slice::from_raw_parts_mut(counts, n),
            tri_slice,
            col_slice,
        )
    })) {
        Ok(Ok(true)) => 0,
        Ok(Ok(false)) => 2,
        Ok(Err(e)) => {
            error(e);
            -1
        }
        Err(_) => {
            error("Rust panic caught at FFI boundary");
            -1
        }
    }
}

/// Read-only geometric distances in metres, parallel across environments.
/// Rays are world-space `[origin_x,origin_y,origin_z,direction_x,direction_y,direction_z]`.
/// A miss returns `range`; directions are normalized, and containing volumes return zero.
/// This ignores player-specific pass-through flags and excludes non-solid hazards/items/actors.
///
/// # Safety
/// Valid handle, `n*count*6` input floats and `n*count` non-aliasing output floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_raycast(
    batch: *const Batch,
    rays: *const f32,
    count: usize,
    range: f32,
    out: *mut f32,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        let total = b
            .states
            .len()
            .checked_mul(count)
            .ok_or("Ray count overflow")?;
        if rays.is_null() || out.is_null() || count == 0 || count > 1024 || total > 4_194_304 {
            return Err("Invalid ray buffers or bounded ray count".into());
        }
        b.ray_distances(
            std::slice::from_raw_parts(rays, total * 6),
            count,
            range,
            std::slice::from_raw_parts_mut(out, total),
        )
    })
}

/// # Safety
/// Valid handle, `n * OBS_DIM` writable floats in `obs`, optional non-null `contacts_out`.
#[no_mangle]
pub unsafe extern "C" fn mrl_collide_groups(
    batch: *mut Batch,
    group_size: usize,
    radius: f32,
    restitution: f32,
    obs: *mut f32,
    contacts_out: *mut usize,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if obs.is_null() {
            return Err("null obs buffer".into());
        }
        let n = b.states.len();
        let contacts = b.collide_groups(
            group_size,
            radius,
            restitution,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
        )?;
        if !contacts_out.is_null() {
            *contacts_out = contacts;
        }
        Ok(())
    })
}

/// # Safety
/// UTF-8 NUL-terminated strings. The returned unique handle must not be used concurrently.
#[no_mangle]
pub unsafe extern "C" fn mrl_create(
    path: *const c_char,
    variant: *const c_char,
    count: usize,
    seed: u64,
) -> *mut Batch {
    create_with_loadout(path, variant, count, seed, None, None)
}
/// # Safety
/// Same contract as mrl_create. Character IDs: Mario=0, Luigi=1, Wario=2, Yoshi=3.
#[no_mangle]
pub unsafe extern "C" fn mrl_create_character(
    path: *const c_char,
    variant: *const c_char,
    count: usize,
    seed: u64,
    character: u32,
) -> *mut Batch {
    let ch = match character {
        0 => avatar::Character::Mario,
        1 => avatar::Character::Luigi,
        2 => avatar::Character::Wario,
        3 => avatar::Character::Yoshi,
        _ => {
            error("unknown character ID");
            return ptr::null_mut();
        }
    };
    create_with_loadout(path, variant, count, seed, Some(ch), None)
}
/// # Safety
/// Same contract as mrl_create. Character IDs 0..3, or u32::MAX for the level
/// default. Secondary nozzle IDs: hover=0, rocket=1, turbo=2. Does not grant FLUDD
/// to a profile/variant where the level removes it.
#[no_mangle]
pub unsafe extern "C" fn mrl_create_loadout(
    path: *const c_char,
    variant: *const c_char,
    count: usize,
    seed: u64,
    character: u32,
    secondary_nozzle: u32,
) -> *mut Batch {
    let character = match character {
        0 => Some(avatar::Character::Mario),
        1 => Some(avatar::Character::Luigi),
        2 => Some(avatar::Character::Wario),
        3 => Some(avatar::Character::Yoshi),
        u32::MAX => None,
        _ => {
            error("unknown character ID");
            return ptr::null_mut();
        }
    };
    let nozzle = match secondary_nozzle {
        0 => "hover",
        1 => "rocket",
        2 => "turbo",
        _ => {
            error("unknown secondary nozzle ID");
            return ptr::null_mut();
        }
    };
    create_with_loadout(path, variant, count, seed, character, Some(nozzle))
}
fn load_with_loadout(
    path: &str,
    variant: &str,
    character: Option<avatar::Character>,
    secondary_nozzle: Option<&str>,
) -> Result<level::Level, String> {
    let mut level = level::Level::load(path)?;
    if let Some(ch) = character {
        level.character = ch;
        for v in &mut level.variants {
            v.character = None;
        }
    }
    if let Some(nozzle) = secondary_nozzle {
        let selected = if variant.is_empty() {
            level.default_variant.as_str()
        } else {
            variant
        };
        let fludd = level
            .fludd
            .as_mut()
            .filter(|f| {
                level.physics_profile == "sunshine"
                    && (f.variants.is_empty() || f.variants.iter().any(|v| v == selected))
            })
            .ok_or("Secondary nozzle selection requires FLUDD in the selected Sunshine variant")?;
        fludd.nozzle = nozzle.to_owned();
    }
    Ok(level)
}
unsafe fn create_with_loadout(
    path: *const c_char,
    variant: *const c_char,
    count: usize,
    seed: u64,
    character: Option<avatar::Character>,
    secondary_nozzle: Option<&str>,
) -> *mut Batch {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let variant = if variant.is_null() {
            ""
        } else {
            string(variant)?
        };
        let level = load_with_loadout(string(path)?, variant, character, secondary_nozzle)?;
        Batch::new(level, variant, count, seed).map(|b| Box::into_raw(Box::new(b)))
    }));
    match result {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => {
            error(e);
            ptr::null_mut()
        }
        Err(_) => {
            error("panic in mrl_create");
            ptr::null_mut()
        }
    }
}
/// # Safety
/// Handle must originate from mrl_create and be destroyed exactly once.
#[no_mangle]
pub unsafe extern "C" fn mrl_destroy(batch: *mut Batch) {
    if !batch.is_null() {
        drop(Box::from_raw(batch));
    }
}
/// # Safety
/// Valid exclusive batch handle; destroy the returned immutable snapshot once.
#[no_mangle]
pub unsafe extern "C" fn mrl_snapshot(batch: *const Batch, index: usize) -> *mut Snapshot {
    match catch_unwind(AssertUnwindSafe(|| {
        batch
            .as_ref()
            .ok_or("null batch".to_string())?
            .snapshot(index)
    })) {
        Ok(Ok(s)) => Box::into_raw(Box::new(s)),
        Ok(Err(e)) => {
            error(e);
            ptr::null_mut()
        }
        Err(_) => {
            error("panic in snapshot");
            ptr::null_mut()
        }
    }
}
/// # Safety
/// Snapshot must originate from mrl_snapshot and be freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn mrl_snapshot_destroy(snapshot: *mut Snapshot) {
    if !snapshot.is_null() {
        drop(Box::from_raw(snapshot));
    }
}
/// # Safety
/// Valid batch and snapshot. Optional mask has N bytes; output has N*64 floats.
/// Snapshot must remain alive throughout the call. No buffers may overlap.
#[no_mangle]
pub unsafe extern "C" fn mrl_restore(
    batch: *mut Batch,
    snapshot: *const Snapshot,
    mask: *const u8,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        let snapshot = snapshot.as_ref().ok_or("null snapshot")?;
        if obs.is_null() {
            return Err("null observations".into());
        }
        let n = batch.states.len();
        let mask = if mask.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(mask, n))
        };
        batch.restore(
            snapshot,
            mask,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
        )
    })
}
/// Puts `snapshots[k]` in environment `indices[k]` and writes the observations of those only.
/// # Safety
/// Valid batch; `indices` and `snapshots` have `count` entries, all live snapshots, and obs has 64
/// floats for each environment.
#[no_mangle]
pub unsafe extern "C" fn mrl_restore_many(
    batch: *mut Batch,
    indices: *const usize,
    snapshots: *const *const Snapshot,
    count: usize,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if count == 0 {
            return Ok(());
        }
        if indices.is_null() || snapshots.is_null() || obs.is_null() {
            return Err("null restore buffers".into());
        }
        let chosen = std::slice::from_raw_parts(snapshots, count)
            .iter()
            .map(|s| s.as_ref().ok_or("null snapshot"))
            .collect::<Result<Vec<_>, _>>()?;
        let n = batch.states.len();
        batch.restore_many(
            std::slice::from_raw_parts(indices, count),
            &chosen,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
        )
    })
}
/// Puts Mario of environment `index` where another program has him, for a copy that follows a
/// running game. `pose` is position, velocity and up, three floats each, in metres. Everything
/// else, the mechanisms' clock included, stays as it is, and an ended episode goes on.
/// # Safety
/// Valid batch; `pose` has 9 floats and obs has 64 floats for this environment.
#[no_mangle]
pub unsafe extern "C" fn mrl_follow(
    batch: *mut Batch,
    index: usize,
    pose: *const f32,
    grounded: i32,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if pose.is_null() || obs.is_null() {
            return Err("null pose or observations".into());
        }
        let pose = std::slice::from_raw_parts(pose, 9);
        let out = std::slice::from_raw_parts_mut(obs, OBS_DIM);
        batch.follow(index, pose, grounded != 0, out)
    })
}
/// Lowers the health of environment `index` to `health` and observes it again.
/// # Safety
/// Valid batch; obs has 64 floats for this environment.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_health(
    batch: *mut Batch,
    index: usize,
    health: u32,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if obs.is_null() {
            return Err("null observations".into());
        }
        batch.set_health(index, health, std::slice::from_raw_parts_mut(obs, OBS_DIM))
    })
}
/// Puts the player of environment `index` of a `ds_body` level exactly where a running Super Mario 64 DS has him:
/// `player` holds 33 of the game's own integers (see `Batch::follow_ds`).
/// # Safety
/// Valid batch; `player` has 33 integers and obs has 64 floats for this environment.
#[no_mangle]
pub unsafe extern "C" fn mrl_follow_ds(
    batch: *mut Batch,
    index: usize,
    player: *const i32,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if player.is_null() || obs.is_null() {
            return Err("null player or observations".into());
        }
        let player = &*player.cast::<[i32; 33]>();
        batch.follow_ds(index, player, std::slice::from_raw_parts_mut(obs, OBS_DIM))
    })
}
/// Puts the Super Mario 64 DS Thwomps of environment `index` where a running game's stands
/// (see `Batch::set_ds_thwomp`).
/// # Safety
/// Valid batch; `thwomp` has 5 integers.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_ds_thwomp(
    batch: *mut Batch,
    index: usize,
    thwomp: *const i32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if thwomp.is_null() {
            return Err("null Thwomp".into());
        }
        batch.set_ds_thwomp(index, &*thwomp.cast::<[i32; 5]>())
    })
}
/// Puts the Super Mario 64 DS Heave-Ho of environment `index` where a running game's stands
/// (see `Batch::set_ds_thrower`).
/// # Safety
/// Valid batch; `thrower` has 8 integers.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_ds_thrower(
    batch: *mut Batch,
    index: usize,
    thrower: *const i32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if thrower.is_null() {
            return Err("null Heave-Ho".into());
        }
        batch.set_ds_thrower(index, &*thrower.cast::<[i32; 8]>())
    })
}
/// Sets the motion clock of one mesh of environment `index`, in seconds, for a copy that follows
/// a running game. The observation shows it from the next step or `mrl_follow` on.
/// # Safety
/// Valid batch; `id` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_mesh_clock(
    batch: *mut Batch,
    index: usize,
    id: *const c_char,
    seconds: f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if id.is_null() {
            return Err("null mesh id".into());
        }
        let id = CStr::from_ptr(id).to_str().map_err(|e| e.to_string())?;
        batch.set_mesh_clock(index, id, seconds)
    })
}
/// Turns the fire bar `id` of environment `index` to point along `direction`, for a copy that follows
/// a running game. The observation shows it from the next step or `mrl_follow` on.
/// # Safety
/// Valid batch; `id` is a NUL-terminated string and `direction` has 3 floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_fire_bar(
    batch: *mut Batch,
    index: usize,
    id: *const c_char,
    direction: *const f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if id.is_null() || direction.is_null() {
            return Err("null fire bar".into());
        }
        let id = CStr::from_ptr(id).to_str().map_err(|e| e.to_string())?;
        batch.set_fire_bar(
            index,
            id,
            glam::Vec3::from_array(*direction.cast::<[f32; 3]>()),
        )
    })
}
/// Puts the flame jet `id` of environment `index` `seconds` after it began to burn, as `mrl_set_fire_bar` does.
/// # Safety
/// Valid batch; `id` is a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_flame_jet(
    batch: *mut Batch,
    index: usize,
    id: *const c_char,
    seconds: f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if id.is_null() {
            return Err("null flame jet".into());
        }
        let id = CStr::from_ptr(id).to_str().map_err(|e| e.to_string())?;
        batch.set_flame_jet(index, id, seconds)
    })
}
/// Puts the Galaxy enemy `id` of environment `index` where a running game has it, as `mrl_set_fire_bar` does. `pose` is
/// its position in metres and its velocity in the game's units per frame; `there` is 0 while it is not shown.
/// # Safety
/// Valid batch; `id` is a NUL-terminated string and `pose` has 6 floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_galaxy_actor(
    batch: *mut Batch,
    index: usize,
    id: *const c_char,
    pose: *const f32,
    there: u8,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        if id.is_null() || pose.is_null() {
            return Err("null enemy id or pose".into());
        }
        let id = CStr::from_ptr(id).to_str().map_err(|e| e.to_string())?;
        let [position, velocity] = *pose.cast::<[[f32; 3]; 2]>();
        batch.set_galaxy_actor(index, id, position.into(), velocity.into(), there != 0)
    })
}
/// Live reload for editors: copies environment `index` of `snapshot` (taken from a
/// batch built from an earlier version of the level) into `batch`, which is built from
/// the edited level. Kinematics, clock, score and every per-object table whose object
/// count is unchanged carry over; everything else keeps its fresh-episode value.
/// Unlike `mrl_restore`, the level and variant need not match.
/// # Safety
/// Valid batch and snapshot; obs has num_envs*64 floats and receives the new observation.
#[no_mangle]
pub unsafe extern "C" fn mrl_adopt(
    batch: *mut Batch,
    index: usize,
    snapshot: *const Snapshot,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let batch = batch.as_mut().ok_or("null batch")?;
        let snapshot = snapshot.as_ref().ok_or("null snapshot")?;
        if obs.is_null() {
            return Err("null observations".into());
        }
        batch.adopt(index, snapshot)?;
        let out = std::slice::from_raw_parts_mut(obs, batch.states.len() * OBS_DIM);
        for (i, state) in batch.states.iter().enumerate() {
            state.observe(&batch.compiled, &mut out[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
        Ok(())
    })
}
/// # Safety
/// Valid handle and writable float32 buffer of num_envs*64 elements.
#[no_mangle]
pub unsafe extern "C" fn mrl_reset(batch: *mut Batch, seed: u64, obs: *mut f32) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if obs.is_null() {
            return Err("null obs".into());
        }
        b.reset(
            None,
            seed,
            std::slice::from_raw_parts_mut(obs, b.states.len() * OBS_DIM),
        );
        Ok(())
    })
}
/// # Safety
/// Mask has num_envs bytes; observation output has num_envs*64 floats, with no aliasing.
#[no_mangle]
pub unsafe extern "C" fn mrl_reset_done(
    batch: *mut Batch,
    mask: *const u8,
    seed: u64,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if obs.is_null() || mask.is_null() {
            return Err("null reset buffer".into());
        }
        b.reset(
            Some(std::slice::from_raw_parts(mask, b.states.len())),
            seed,
            std::slice::from_raw_parts_mut(obs, b.states.len() * OBS_DIM),
        );
        Ok(())
    })
}
/// # Safety
/// All buffers are contiguous, non-overlapping, have documented lengths and remain valid throughout call.
#[no_mangle]
pub unsafe extern "C" fn mrl_step(
    batch: *mut Batch,
    actions: *const f32,
    obs: *mut f32,
    rewards: *mut f32,
    terminated: *mut u8,
    truncated: *mut u8,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        let n = b.states.len();
        if actions.is_null()
            || obs.is_null()
            || rewards.is_null()
            || terminated.is_null()
            || truncated.is_null()
        {
            return Err("null step buffer".into());
        }
        let a = std::slice::from_raw_parts(actions, n * ACTION_DIM);
        if !a.iter().all(|v| v.is_finite()) {
            return Err("actions must be finite".into());
        }
        b.step(
            a,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
            std::slice::from_raw_parts_mut(rewards, n),
            std::slice::from_raw_parts_mut(terminated, n),
            std::slice::from_raw_parts_mut(truncated, n),
        );
        Ok(())
    })
}
/// Extended controls: move X/Z, jump, crouch, spin/spray, dive, nozzle switch, spray pitch.
/// # Safety
/// As mrl_step, but actions contains num_envs * 8 floats. All buffers are disjoint.
#[no_mangle]
pub unsafe extern "C" fn mrl_step_extended(
    batch: *mut Batch,
    actions: *const f32,
    obs: *mut f32,
    rewards: *mut f32,
    terminated: *mut u8,
    truncated: *mut u8,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        let n = b.states.len();
        if actions.is_null()
            || obs.is_null()
            || rewards.is_null()
            || terminated.is_null()
            || truncated.is_null()
        {
            return Err("null step buffer".into());
        }
        let a = std::slice::from_raw_parts(actions, n * EXTENDED_ACTION_DIM);
        if !a.iter().all(|v| v.is_finite()) {
            return Err("actions must be finite".into());
        }
        b.step(
            a,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
            std::slice::from_raw_parts_mut(rewards, n),
            std::slice::from_raw_parts_mut(terminated, n),
            std::slice::from_raw_parts_mut(truncated, n),
        );
        Ok(())
    })
}
/// One decision of up to `repeat` controls: `first` actions on the first, `held` on the
/// rest, rewards summed until the episode ends. `width` is 5 or 8 floats per environment.
/// A nonzero `ground_crouch` ignores crouch off the ground.
///
/// # Safety
/// `first` and `held` hold num_envs * width floats; the output buffers are as in
/// `mrl_step` and overlap neither each other nor the actions.
#[no_mangle]
pub unsafe extern "C" fn mrl_step_repeat(
    batch: *mut Batch,
    first: *const f32,
    held: *const f32,
    width: usize,
    repeat: u32,
    ground_crouch: u8,
    obs: *mut f32,
    rewards: *mut f32,
    terminated: *mut u8,
    truncated: *mut u8,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        let n = b.states.len();
        if first.is_null()
            || held.is_null()
            || obs.is_null()
            || rewards.is_null()
            || terminated.is_null()
            || truncated.is_null()
        {
            return Err("null step buffer".into());
        }
        if width != ACTION_DIM && width != EXTENDED_ACTION_DIM {
            return Err("action width must be 5 or 8".into());
        }
        if repeat == 0 || repeat > 1024 {
            return Err("repeat must be in 1..1024".into());
        }
        let first = std::slice::from_raw_parts(first, n * width);
        let held = std::slice::from_raw_parts(held, n * width);
        if !first.iter().chain(held).all(|v| v.is_finite()) {
            return Err("actions must be finite".into());
        }
        b.step_repeat(
            first,
            held,
            repeat as usize,
            ground_crouch != 0,
            std::slice::from_raw_parts_mut(obs, n * OBS_DIM),
            std::slice::from_raw_parts_mut(rewards, n),
            std::slice::from_raw_parts_mut(terminated, n),
            std::slice::from_raw_parts_mut(truncated, n),
        );
        Ok(())
    })
}
/// `mrl_raycast` for `count` directions in each environment's own right/up/facing frame,
/// cast from its position.
///
/// # Safety
/// Valid handle, `count*3` input floats and `n*count` non-aliasing output floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_body_raycast(
    batch: *const Batch,
    directions: *const f32,
    count: usize,
    range: f32,
    out: *mut f32,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        let total = b
            .states
            .len()
            .checked_mul(count)
            .ok_or("Ray count overflow")?;
        if directions.is_null() || out.is_null() || count == 0 || count > 1024 || total > 4_194_304
        {
            return Err("Invalid ray buffers or bounded ray count".into());
        }
        b.body_ray_distances(
            std::slice::from_raw_parts(directions, count * 3),
            range,
            std::slice::from_raw_parts_mut(out, total),
        )
    })
}
#[no_mangle]
pub extern "C" fn mrl_features_dim() -> usize {
    sim::FEATURE_DIM
}
#[no_mangle]
pub extern "C" fn mrl_avatar_dim() -> usize {
    32
}
/// # Safety
/// `out` contains num_envs * 32 writable floats, separate from batch memory.
#[no_mangle]
pub unsafe extern "C" fn mrl_avatar_features(batch: *const Batch, out: *mut f32) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() {
            return Err("null avatar feature buffer".into());
        }
        let out = std::slice::from_raw_parts_mut(out, b.states.len() * 32);
        for (state, target) in b.states.iter().zip(out.as_chunks_mut::<32>().0) {
            state.avatar_features(target);
        }
        Ok(())
    })
}
/// # Safety
/// `out` has num_envs * mrl_features_dim() floats and does not alias batch memory.
#[no_mangle]
pub unsafe extern "C" fn mrl_state_features(batch: *const Batch, out: *mut f32) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if out.is_null() {
            return Err("null feature buffer".into());
        }
        let out = std::slice::from_raw_parts_mut(out, b.states.len() * sim::FEATURE_DIM);
        for (state, target) in b
            .states
            .iter()
            .zip(out.as_chunks_mut::<{ sim::FEATURE_DIM }>().0)
        {
            target.copy_from_slice(&state.mechanics_features(&b.compiled));
        }
        Ok(())
    })
}
/// # Safety
/// Valid handle. Returns the number of active moving meshes, zero on error.
#[no_mangle]
pub unsafe extern "C" fn mrl_motion_count(batch: *const Batch) -> usize {
    if let Some(b) = batch.as_ref() {
        b.compiled.moving_mesh_count()
    } else {
        error("null batch");
        0
    }
}
/// # Safety
/// Valid handle and a non-aliasing buffer of `count` uint32 values.
#[no_mangle]
pub unsafe extern "C" fn mrl_motion_indices(
    batch: *const Batch,
    out: *mut u32,
    count: usize,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        if count != b.compiled.moving_mesh_count() || (count > 0 && out.is_null()) {
            return Err("invalid motion index buffer".into());
        }
        if count > 0 {
            for (target, index) in std::slice::from_raw_parts_mut(out, count)
                .iter_mut()
                .zip(b.compiled.moving_mesh_indices())
            {
                *target = u32::try_from(index).map_err(|_| "mesh index exceeds uint32")?;
            }
        }
        Ok(())
    })
}
/// # Safety
/// Valid handle and non-aliasing num_envs * motion_count * 7 float output.
#[no_mangle]
pub unsafe extern "C" fn mrl_motion_poses(batch: *const Batch, out: *mut f32, count: usize) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        let width = b
            .compiled
            .moving_mesh_count()
            .checked_mul(7)
            .ok_or("motion width overflow")?;
        let expected = b
            .states
            .len()
            .checked_mul(width)
            .ok_or("motion size overflow")?;
        if count != expected || (count > 0 && out.is_null()) {
            return Err("invalid motion pose buffer".into());
        }
        if count > 0 {
            let out = std::slice::from_raw_parts_mut(out, count);
            for (state, target) in b.states.iter().zip(out.chunks_exact_mut(width)) {
                state.write_motion_poses(&b.compiled, target);
            }
        }
        Ok(())
    })
}
/// # Safety
/// Valid handle/index and non-aliasing position/output buffers of count * 3 floats.
#[no_mangle]
pub unsafe extern "C" fn mrl_sample_gravity(
    batch: *const Batch,
    index: usize,
    positions: *const f32,
    count: usize,
    out: *mut f32,
) -> i32 {
    protect(|| {
        let b = batch.as_ref().ok_or("null batch")?;
        let state = b.states.get(index).ok_or("state index out of range")?;
        if count > 1_000_000 || (count > 0 && (positions.is_null() || out.is_null())) {
            return Err("invalid gravity sample buffer/count".into());
        }
        if count > 0 {
            let points = std::slice::from_raw_parts(positions, count * 3);
            if !points.iter().all(|x| x.is_finite()) {
                return Err("non-finite gravity sample".into());
            }
            let out = std::slice::from_raw_parts_mut(out, count * 3);
            for (point, target) in points
                .as_chunks::<3>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<3>().0.iter_mut())
            {
                target.copy_from_slice(
                    &state
                        .gravity_here(&b.compiled, glam::Vec3::new(point[0], point[1], point[2]))
                        .to_array(),
                );
            }
        }
        Ok(())
    })
}
/// # Safety
/// Valid handle and index. Pass null output/0 capacity to query required capacity (includes NUL).
#[no_mangle]
pub unsafe extern "C" fn mrl_state_json(
    batch: *mut Batch,
    index: usize,
    out: *mut c_char,
    capacity: usize,
) -> usize {
    match catch_unwind(AssertUnwindSafe(|| -> Result<usize, String> {
        let b = batch.as_ref().ok_or("null batch")?;
        let s = b.states.get(index).ok_or("state index out of range")?;
        let data = serde_json::to_vec(&s.json(&b.compiled)).map_err(|e| e.to_string())?;
        if !out.is_null() && capacity > data.len() {
            ptr::copy_nonoverlapping(data.as_ptr(), out as *mut u8, data.len());
            *out.add(data.len()) = 0;
        }
        Ok(data.len() + 1)
    })) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            error(e);
            0
        }
        Err(_) => {
            error("panic in state_json");
            0
        }
    }
}
/// # Safety
/// Valid handle/index; output follows the mrl_state_json capacity contract.
/// This inspection API is not called by the training step.
#[no_mangle]
pub unsafe extern "C" fn mrl_physics_parameters_json(
    batch: *const Batch,
    index: usize,
    out: *mut c_char,
    capacity: usize,
) -> usize {
    match catch_unwind(AssertUnwindSafe(|| -> Result<usize, String> {
        let b = batch.as_ref().ok_or("null batch")?;
        let state = b.states.get(index).ok_or("state index out of range")?;
        let data = serde_json::to_vec(&state.physics_parameters(&b.compiled))
            .map_err(|e| e.to_string())?;
        if !out.is_null() && capacity > data.len() {
            ptr::copy_nonoverlapping(data.as_ptr(), out as *mut u8, data.len());
            *out.add(data.len()) = 0;
        }
        Ok(data.len() + 1)
    })) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            error(e);
            0
        }
        Err(_) => {
            error("panic in physics_parameters_json");
            0
        }
    }
}
/// Assigns per-slot character IDs (0=Mario, 1=Luigi, 2=Wario, 3=Yoshi) in a CPU batch,
/// persists them across resets, and writes updated observations.
///
/// # Safety
/// Valid batch handle, `ids` of length `num_envs`, and `obs` of length `num_envs * OBS_DIM`.
#[no_mangle]
pub unsafe extern "C" fn mrl_set_characters(
    batch: *mut Batch,
    ids: *const u32,
    obs: *mut f32,
) -> i32 {
    protect(|| {
        let b = batch.as_mut().ok_or("null batch")?;
        if ids.is_null() || obs.is_null() {
            return Err("null set_characters buffer".into());
        }
        let n = b.states.len();
        let ids = std::slice::from_raw_parts(ids, n);
        let obs = std::slice::from_raw_parts_mut(obs, n * OBS_DIM);
        b.set_characters(ids, obs)
    })
}
