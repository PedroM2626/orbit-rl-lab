//! TMapObjFloatOnSea + TLeanBlock + TMapObjWave from doldecomp/sms:
//! `src/MoveBG/MapObjFloat.cpp`, `src/MoveBG/MapObjBlock.cpp`, and `src/MoveBG/MapObjWave.cpp`.
//!
//! Each 30 Hz actor frame advances the sea wave phases (`0.02`, `0.03` rad/frame wrapped at
//! `6.28318`), updates the `TLeanBlock` tilt normal under Mario's off-center weight (and self-
//! righting when unoccupied), and applies a damped vertical buoyancy dip when Mario boards.
use crate::level::FloatOnSeaMotion;
use glam::{Quat, Vec3};

const WAVE_RATE: [f32; 2] = [0.02, 0.03];
#[allow(clippy::approx_constant)]
const WAVE_TURN: f32 = 6.28318;

#[derive(Clone, Copy, Default)]
pub(super) struct FloatOnSea {
    wave: [f32; 2],
    /// `TLeanBlock::unk14C` unit tilt normal (starts at `(0, 1, 0)`).
    lean_normal: Vec3,
    /// Vertical landing buoyancy dip offset and velocity in source units (`TMapObjLibWave::push`).
    push_offset: f32,
    push_vel: f32,
    boarded: bool,
    /// Current vertical displacement in meters (`wave + push`).
    pub y_offset: f32,
    /// Current world rotation (`tilt * default_rotation`).
    pub rotation: Quat,
}

impl FloatOnSea {
    pub fn init(&mut self, spec: &FloatOnSeaMotion, default_rotation: Quat) {
        *self = Self {
            wave: spec.wave_phase,
            lean_normal: Vec3::Y,
            push_offset: 0.0,
            push_vel: 0.0,
            boarded: false,
            y_offset: 0.0,
            rotation: default_rotation,
        };
    }

    pub fn tick(
        &mut self,
        spec: &FloatOnSeaMotion,
        origin: Vec3,
        default_rotation: Quat,
        feet: Vec3,
        standing: bool,
    ) {
        // `TMapObjWave::updateTime`
        for (phase, rate) in self.wave.iter_mut().zip(WAVE_RATE) {
            *phase += rate;
            if *phase > WAVE_TURN {
                *phase -= WAVE_TURN;
            }
        }

        // `TMapObjFloatOnSea::touchPlayer` -> `TLeanBlock::touchPlayer` + `unk194->push()`
        if standing && !self.boarded && spec.push_dip > 0.0 {
            self.push_vel -= spec.push_dip * 0.18;
        }
        self.boarded = standing;

        // Damped spring buoyancy dip (`TMapObjLibWave::movement` approximation from param_table).
        let spring = -0.04 * self.push_offset;
        self.push_vel = (self.push_vel + spring) * 0.90;
        self.push_offset = (self.push_offset + self.push_vel).clamp(-spec.push_dip, spec.push_dip);

        // `TMapObjWave::getWaveHeight(mPosition.x, mPosition.z)`
        let src_x = origin.x / spec.unit_scale;
        let src_z = origin.z / spec.unit_scale;
        let wave_h = spec.wave_amplitude[0]
            * (WAVE_RATE[0] * (src_x / WAVE_TURN) + self.wave[0]).sin()
            + spec.wave_amplitude[1] * (WAVE_RATE[1] * (src_z / WAVE_TURN) + self.wave[1]).sin();
        self.y_offset = (wave_h + self.push_offset) * spec.unit_scale;

        // `TLeanBlock::touchPlayer` + `TLeanBlock::calcLeanMtx` (`MapObjBlock.cpp:111-152`)
        if standing && spec.lean_rate > 0.0 {
            let dx = (feet.x - origin.x) / (spec.half_width_x * spec.unit_scale).max(1e-3);
            let dz = (feet.z - origin.z) / (spec.half_width_z * spec.unit_scale).max(1e-3);
            let impulse = Vec3::new(
                spec.lean_rate * dx.clamp(-2.0, 2.0),
                -spec.restore_rate,
                spec.lean_rate * dz.clamp(-2.0, 2.0),
            );
            self.lean_normal = (self.lean_normal + impulse).normalize_or(Vec3::Y);
            if self.lean_normal.y < 0.2 {
                self.lean_normal.y = 0.2;
                self.lean_normal = self.lean_normal.normalize_or(Vec3::Y);
            }
        } else {
            self.lean_normal.y += spec.restore_rate;
            self.lean_normal = self.lean_normal.normalize_or(Vec3::Y);
        }

        // `rotateVecByAxisY(&axis, PI/2)` -> `(z, 0, -x)`
        let horiz = self.lean_normal.x.hypot(self.lean_normal.z);
        if horiz > 1e-5 && spec.max_tilt_rad > 0.0 {
            let axis = Vec3::new(self.lean_normal.z, 0.0, -self.lean_normal.x) / horiz;
            let angle = horiz * spec.max_tilt_rad;
            self.rotation = Quat::from_axis_angle(axis, angle) * default_rotation;
        } else {
            self.rotation = default_rotation;
        }
    }

    pub fn tilt_degrees(&self) -> f32 {
        self.lean_normal
            .x
            .hypot(self.lean_normal.z)
            .asin()
            .to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> FloatOnSeaMotion {
        FloatOnSeaMotion {
            unit_scale: 0.01,
            wave_amplitude: [25.0, 20.0],
            wave_phase: [0.0, 0.0],
            lean_rate: 0.01,
            restore_rate: 0.01,
            max_tilt_rad: 0.5,
            half_width_x: 150.0,
            half_width_z: 400.0,
            push_dip: 40.0,
        }
    }

    #[test]
    fn wave_bobs_and_offcenter_weight_tilts_then_recovers() {
        let s = spec();
        let mut f = FloatOnSea::default();
        f.init(&s, Quat::IDENTITY);
        let origin = Vec3::new(10.0, 0.0, 20.0);
        let offcenter = Vec3::new(11.5, 0.5, 20.0);
        for _ in 0..40 {
            f.tick(&s, origin, Quat::IDENTITY, offcenter, true);
        }
        assert!(
            f.tilt_degrees() > 5.0,
            "expected tilt, got {}",
            f.tilt_degrees()
        );
        assert_ne!(f.rotation, Quat::IDENTITY);
        let dipped = f.y_offset;
        assert!(dipped.is_finite());

        // Step off: geometric self-righting (`y += 0.01; normalize`) returns lean normal toward Vec3::Y.
        for _ in 0..450 {
            f.tick(
                &s,
                origin,
                Quat::IDENTITY,
                Vec3::new(50.0, 0.0, 50.0),
                false,
            );
        }
        assert!(
            f.tilt_degrees() < 1.0,
            "expected self-righting, got {}",
            f.tilt_degrees()
        );
    }
}
