//! Super Mario 64 slope sliding (`mario_floor_is_slippery`, `update_sliding`,
//! `update_sliding_angle` from `mario.c` and `mario_actions_moving.c`).
//!
//! Enabled via `player_physics.n64_slope_sliding`. Keeps all speeds internally in SM64
//! units/frame (`1 unit/frame = 0.3 m/s`) so thresholds and loss factors match the C source.
use super::{CompiledLevel, State};
use glam::Vec3;

const UNIT_TO_MPS: f32 = 0.3;
const STOP_SPEED: f32 = 4.0;
const MAX_SLIDE_SPEED: f32 = 100.0;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct N64Slide {
    pub active: bool,
    pub vx: f32,
    pub vz: f32,
    pub forward_vel: f32,
}

fn floor_class_params(grip: f32) -> (f32, f32, f32) {
    // Returns (slippery_ny_threshold, accel, base_loss_factor).
    if grip <= 0.15 {
        // SURFACE_CLASS_VERY_SLIPPERY / SURFACE_ICE: cos(10 deg)
        (0.984_807_7, 10.0, 0.98)
    } else if grip <= 0.5 {
        // SURFACE_CLASS_SLIPPERY: cos(20 deg)
        (0.939_692_6, 8.0, 0.96)
    } else {
        // SURFACE_CLASS_DEFAULT: cos(38 deg)
        (0.788_010_8, 7.0, 0.92)
    }
}

impl State {
    pub(super) fn n64_floor_is_slippery(&self, c: &CompiledLevel) -> bool {
        let ny = self.floor_normal.dot(self.up);
        if c.slide && ny < 0.999_847_7 {
            return true;
        }
        let (threshold, _, _) = floor_class_params(self.ground_props.grip);
        ny < threshold
    }

    /// One 30 Hz control of `update_sliding` + `update_sliding_angle`.
    /// Returns `Some(planar_mps)` while Mario is actively sliding on a slope.
    pub(super) fn n64_slope_slide_control(
        &mut self,
        c: &CompiledLevel,
        desired: Vec3,
        planar: Vec3,
    ) -> Option<Vec3> {
        if !self.grounded || self.in_water || self.pole.is_some() || self.air_reaction.is_some() {
            self.n64_slide.active = false;
            return None;
        }
        let slippery = self.n64_floor_is_slippery(c);
        if !self.n64_slide.active {
            if !slippery {
                return None;
            }
            self.n64_slide = N64Slide {
                active: true,
                vx: planar.x / UNIT_TO_MPS,
                vz: planar.z / UNIT_TO_MPS,
                forward_vel: planar.dot(self.facing) / UNIT_TO_MPS,
            };
        }

        let (_, accel, loss_base) = floor_class_params(self.ground_props.grip);
        let mag = desired.length().min(1.0);
        let slide_yaw = self.n64_slide.vx.atan2(self.n64_slide.vz);
        let (mut forward, sideward) = if mag > 1e-6 {
            let intended_yaw = desired.x.atan2(desired.z);
            let dyaw = intended_yaw - slide_yaw;
            (dyaw.cos(), dyaw.sin())
        } else {
            (0.0, 0.0)
        };
        if forward < 0.0 && self.n64_slide.forward_vel >= 0.0 {
            forward *= 0.5 + 0.5 * self.n64_slide.forward_vel / MAX_SLIDE_SPEED;
        }
        let loss_factor = mag * forward * 0.02 + loss_base;

        let old_speed = self.n64_slide.vx.hypot(self.n64_slide.vz);
        self.n64_slide.vx += self.n64_slide.vz * mag * sideward * 0.05;
        self.n64_slide.vz -= self.n64_slide.vx * mag * sideward * 0.05;
        let new_speed = self.n64_slide.vx.hypot(self.n64_slide.vz);
        if old_speed > 0.0 && new_speed > 0.0 {
            let scale = old_speed / new_speed;
            self.n64_slide.vx *= scale;
            self.n64_slide.vz *= scale;
        }

        // `update_sliding_angle`: steepness * (sin(slopeAngle), cos(slopeAngle)) == (nx, nz).
        let n = self
            .slope_plane(c, self.body_radius())
            .unwrap_or(self.floor_normal);
        self.n64_slide.vx += accel * n.x;
        self.n64_slide.vz += accel * n.z;
        self.n64_slide.vx *= loss_factor;
        self.n64_slide.vz *= loss_factor;

        let speed = self.n64_slide.vx.hypot(self.n64_slide.vz);
        if speed > MAX_SLIDE_SPEED {
            let scale = MAX_SLIDE_SPEED / speed;
            self.n64_slide.vx *= scale;
            self.n64_slide.vz *= scale;
        }
        self.n64_slide.forward_vel = self.n64_slide.vx.hypot(self.n64_slide.vz);

        if speed > 1e-4 {
            self.facing = Vec3::new(self.n64_slide.vx / speed, 0.0, self.n64_slide.vz / speed);
        }

        if !slippery && self.n64_slide.forward_vel < STOP_SPEED {
            self.n64_slide = N64Slide::default();
            return Some(Vec3::ZERO);
        }
        Some(Vec3::new(
            self.n64_slide.vx * UNIT_TO_MPS,
            0.0,
            self.n64_slide.vz * UNIT_TO_MPS,
        ))
    }
}
