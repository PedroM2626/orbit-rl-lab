//! Super Mario Galaxy 2 (`SB4E01`) Cloud Mario (`SpinCloudBlock` and `SpinCloudBlockGroup`) laws,
//! ported from Ghidra decompilation of `smg2_mem1.bin` and verified against 60 Hz Dolphin traces.
//!
//! Key `SB4E01` functions:
//! - `Mario::getJumpPower` (`fn_803B1BA0`): jump type 0 = 24.0 u/frame (14.4 m/s); other jumps unchanged.
//! - `Mario::getJumpGravity` (`fn_8039A810`): descent gravity multiplied by 0.5 (`r2 + 0xcec`).
//! - `MarioActor::updateSwingAction` (`0x803C2D10`): while `cloud_charges > 0`, airborne spin does
//!   not clear `mSwingCooldown` (79 frames = 45 + 34) and clears the per-flight air-spin-used bit
//!   (`Mario+0x10 &= ~0x100000`), allowing up to 3 spins per flight.
//! - `SpinCloudBlockGroup` (`0x8030ACC0`, `0x8030AE10`): pool of 16 clouds, 20-frame spawn cooldown,
//!   spawns on both ground and air spins at `MR::getPlayerPos()` 2 frames after spin start.
//! - `SpinCloudBlock` (`0x80309A70`..`0x8030AAA0`):
//!   - `Transform` (30 frames): rises 0.10 m/frame up to 1.60 m (16 frames); tracks airborne Mario
//!     horizontally at up to 0.10 m/frame (`fn_8000E570`); solid immediately on ground spin and at
//!     step 28 on air spin.
//!   - `Wait` (301 frames): full scale 1.0.
//!   - `Disperse` (61 frames): cosine ease-in scale 1.0 -> 0.1, then expires.
//!   - `SpringValue(0, 0, k=0.03, damp=0.93, 0)` clamped to +/-0.60 m; `receiveOtherMsg` adds
//!     +0.08 m/frame downward velocity on floor touch with a 10-frame bounce cooldown, and kills
//!     the cloud immediately if touched by non-Cloud / non-Bee Mario.

use glam::{Quat, Vec3};

/// Maximum simultaneous active `SpinCloudBlock` instances in `SpinCloudBlockGroup` (`0x10`).
pub(super) const POOL_LIMIT: usize = 16;
/// Cooldown in 60 Hz frames between `SpinCloudBlockGroup::movement` cloud spawns (`0x14`).
pub(super) const GROUP_COOLDOWN_FRAMES: u32 = 20;
/// Cloud Mario ordinary single jump launch speed (`24.0` u/frame = `14.4 m/s`, `fn_803B1BA0`).
pub(super) const CLOUD_SINGLE_JUMP_SPEED: f32 = 14.4;

const SPRING_K: f32 = 0.03;
const SPRING_DAMP: f32 = 0.93;
const SPRING_LIMIT: f32 = 0.60;
const SPRING_LAND_IMPULSE: f32 = 0.08;
const TOUCH_COOLDOWN_FRAMES: u16 = 10;

const PENDING_FRAMES: u16 = 2;
/// Frames more until the cloud of a spin on the ground lifts him: his feet follow its top one frame
/// late, and the spin of the floor is asked for one frame later than that of a flight.
const GROUND_SPIN_LAG: u16 = 2;
const TRANSFORM_FRAMES: u16 = 30;
const AIR_SOLID_STEP: u16 = 26;
const WAIT_FRAMES: u16 = 301;
const DISPERSE_FRAMES: u16 = 61;

const RISE_TOTAL: f32 = 1.60;
const RISE_PER_FRAME: f32 = 0.10;
const TRACK_PER_FRAME: f32 = 0.10;

/// Exact 60 Hz `SpringValue` from `SpinCloudBlock::__ct` (`k=0.03`, `damp=0.93`, limit `0.60 m`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CloudSpring {
    /// Downward displacement along gravity in metres (positive = pressed down).
    pub value: f32,
    /// Downward velocity in metres per 60 Hz frame.
    pub velocity: f32,
    /// Frames until another landing impulse is accepted (`SpinCloudBlock + 0xD0`).
    pub touch_cooldown: u16,
}

impl CloudSpring {
    /// `receiveOtherMsg__14SpinCloudBlock`: adds `+8.0 cm/frame` (`0.08 m/frame`) when cooldown == 0.
    pub(super) fn on_floor_touch(&mut self) {
        if self.touch_cooldown == 0 {
            self.velocity += SPRING_LAND_IMPULSE;
        }
        self.touch_cooldown = TOUCH_COOLDOWN_FRAMES;
    }

    /// `control__14SpinCloudBlock` (`update__11SpringValueFv` + clamp to `60 cm`).
    #[inline(never)]
    pub(super) fn step_frame(&mut self) {
        if self.touch_cooldown > 0 {
            self.touch_cooldown -= 1;
        }
        self.value = (self.value + self.velocity).clamp(-SPRING_LIMIT, SPRING_LIMIT);
        self.velocity = (self.velocity - self.value * SPRING_K) * SPRING_DAMP;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CloudPhase {
    /// 2-frame delay between spin acceptance (`sw = 79`) and `exeTransform` step 1.
    Pending,
    /// `exeTransform` (`fn_8030A130`): 30 frames, rises 1.60 m at 0.10 m/frame.
    Transform,
    /// `exeWait` (`fn_8030A380`): 301 frames at full scale 1.0.
    Wait,
    /// `exeDisperse` (`fn_8030A790`): 61 frames, scale eases 1.0 -> 0.1.
    Disperse,
    /// Expired / killed.
    Dead,
}

/// 60 Hz state machine of one `SpinCloudBlock` actor.
#[derive(Clone, Copy, Debug)]
pub(super) struct SourceCloud {
    pub phase: CloudPhase,
    pub step: u16,
    pub rise_left: f32,
    pub grounded_spawn: bool,
    pub base_size: Vec3,
    pub base_top: Vec3,
    pub spring: CloudSpring,
}

impl SourceCloud {
    pub(super) fn new(feet: Vec3, base_size: Vec3, grounded_spawn: bool) -> Self {
        Self {
            phase: CloudPhase::Pending,
            step: 0,
            rise_left: RISE_TOTAL,
            grounded_spawn,
            base_size,
            base_top: feet,
            spring: CloudSpring::default(),
        }
    }

    fn pending_frames(&self) -> u16 {
        PENDING_FRAMES + GROUND_SPIN_LAG * u16::from(self.grounded_spawn)
    }

    pub(super) fn visible(&self) -> bool {
        !matches!(self.phase, CloudPhase::Pending | CloudPhase::Dead)
    }

    pub(super) fn solid(&self) -> bool {
        match self.phase {
            CloudPhase::Pending | CloudPhase::Dead => false,
            CloudPhase::Transform => self.grounded_spawn || self.step >= AIR_SOLID_STEP,
            CloudPhase::Wait | CloudPhase::Disperse => true,
        }
    }

    pub(super) fn alive(&self) -> bool {
        self.phase != CloudPhase::Dead
    }

    pub(super) fn scale(&self) -> f32 {
        match self.phase {
            CloudPhase::Disperse => {
                let t = (self.step as f32 / (DISPERSE_FRAMES - 1) as f32).clamp(0.0, 1.0);
                0.1 + 0.9 * (t * std::f32::consts::FRAC_PI_2).cos()
            }
            CloudPhase::Dead => 0.0,
            _ => 1.0,
        }
    }

    /// Top surface position (where Mario's feet stand), including the 1-frame spring depression.
    pub(super) fn top_position(&self, up: Vec3) -> Vec3 {
        self.base_top - up * self.spring.value
    }

    /// Box center and size for collision queries, keeping the top surface at `top_position(up)`.
    pub(super) fn box_center_and_size(&self, up: Vec3) -> (Vec3, Vec3) {
        let size = self.base_size * self.scale();
        let center = self.top_position(up) - up * (size.y * 0.5);
        (center, size)
    }

    /// Remaining seconds estimate for telemetry/serialization.
    pub(super) fn seconds_left(&self) -> f32 {
        let frames: u16 = match self.phase {
            CloudPhase::Pending => {
                self.pending_frames().saturating_sub(self.step)
                    + TRANSFORM_FRAMES
                    + WAIT_FRAMES
                    + DISPERSE_FRAMES
            }
            CloudPhase::Transform => {
                TRANSFORM_FRAMES.saturating_sub(self.step) + WAIT_FRAMES + DISPERSE_FRAMES
            }
            CloudPhase::Wait => WAIT_FRAMES.saturating_sub(self.step) + DISPERSE_FRAMES,
            CloudPhase::Disperse => DISPERSE_FRAMES.saturating_sub(self.step),
            CloudPhase::Dead => 0,
        };
        frames as f32 / 60.0
    }

    /// Advance one 60 Hz frame. Returns the world-space delta of the cloud's top surface so a
    /// grounded rider can be carried smoothly with the rising/bouncing/wind-drifting cloud.
    #[inline(never)]
    pub(super) fn step_frame(
        &mut self,
        feet: Vec3,
        up: Vec3,
        player_grounded: bool,
        rider_touching: bool,
        wind: Option<Vec3>,
    ) -> Vec3 {
        let before = self.top_position(up);
        let apply_wind = |base_top: &mut Vec3| {
            if let Some(w) = wind {
                let horiz = w - up * w.dot(up);
                *base_top += horiz / 60.0;
            }
        };
        match self.phase {
            CloudPhase::Pending => {
                self.base_top = feet;
                self.step += 1;
                if self.step >= self.pending_frames() {
                    self.phase = CloudPhase::Transform;
                    self.step = 1;
                    if self.grounded_spawn {
                        self.spring.on_floor_touch();
                    }
                }
            }
            CloudPhase::Transform => {
                if rider_touching {
                    self.spring.on_floor_touch();
                }
                if !player_grounded {
                    let delta = feet - self.base_top;
                    let horiz = delta - up * delta.dot(up);
                    self.base_top += horiz.clamp_length_max(TRACK_PER_FRAME);
                }
                if self.rise_left > 0.0 {
                    let lift = self.rise_left.min(RISE_PER_FRAME);
                    self.rise_left -= lift;
                    self.base_top += up * lift;
                }
                self.spring.step_frame();
                self.step += 1;
                if self.step > TRANSFORM_FRAMES {
                    self.phase = CloudPhase::Wait;
                    self.step = 0;
                }
            }
            CloudPhase::Wait => {
                if rider_touching {
                    self.spring.on_floor_touch();
                }
                apply_wind(&mut self.base_top);
                self.spring.step_frame();
                self.step += 1;
                if self.step >= WAIT_FRAMES {
                    self.phase = CloudPhase::Disperse;
                    self.step = 0;
                }
            }
            CloudPhase::Disperse => {
                if rider_touching {
                    self.spring.on_floor_touch();
                }
                apply_wind(&mut self.base_top);
                self.spring.step_frame();
                self.step += 1;
                if self.step >= DISPERSE_FRAMES {
                    self.phase = CloudPhase::Dead;
                }
            }
            CloudPhase::Dead => {}
        }
        self.top_position(up) - before
    }

    pub(super) fn sync_cloud_box(&self, rotation: Quat, position: &mut Vec3, size: &mut Vec3) {
        let up = rotation * Vec3::Y;
        let (c, s) = self.box_center_and_size(up);
        *position = c;
        *size = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_matches_sb4e01_dolphin_values_to_a_micrometre() {
        // Live 60 Hz Dolphin SB4E01 `air_spin_single` t=56..59 (in cm -> m):
        // 8.0000, 15.2168, 21.5039, 26.7509, 30.8843, 33.8667, 35.6954, 36.4002
        let mut s = CloudSpring::default();
        s.on_floor_touch();
        let mut vals = Vec::new();
        for _ in 0..8 {
            s.step_frame();
            vals.push(s.value * 100.0);
        }
        let expected = [
            8.0, 15.2168, 21.5039, 26.7509, 30.8843, 33.8667, 35.6954, 36.4002,
        ];
        for (i, (got, exp)) in vals.iter().zip(expected).enumerate() {
            assert!(
                (got - exp).abs() < 0.001,
                "frame {i}: got {got:.4} cm, expected {exp:.4} cm"
            );
        }
    }
}
