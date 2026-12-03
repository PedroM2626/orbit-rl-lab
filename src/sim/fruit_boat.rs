//! TFruitsBoat from doldecomp/sms src/Enemy/fruitsboat.cpp on a dummy graph, advanced once
//! per actor frame: the hull follows the sea's pitch and rocks when Mario lands on it. The
//! wave heights are TMapObjWave::getWaveHeight (src/MoveBG/MapObjWave.cpp).
use crate::level::FruitBoatMotion;
use glam::{Quat, Vec3};

/// TMapObjWave's angular frequencies; each is also its phase step per frame.
const WAVE_RATE: [f32; 2] = [0.02, 0.03];
/// The source divides and wraps by this literal, not by the exact turn.
#[allow(clippy::approx_constant)]
const WAVE_TURN: f32 = 6.28318;
/// moveObject samples the sea this far ahead of and behind the hull, in source units.
const SAMPLE: f32 = 300.0;
/// setGroundCollision moves the collision while Mario is this close to the actor.
const FOLLOW: f32 = 1000.0;

#[derive(Clone, Copy, Default)]
pub(super) struct Boat {
    wave: [f32; 2],
    /// Degrees about the hull's X axis, easing towards half the wave slope.
    pub pitch: f32,
    /// Horizontal rocking axis (unk164); easing leaves it shorter than one.
    axis: Vec3,
    /// Rocking angle in degrees (unk170) and its change per frame (unk174).
    pub tilt: f32,
    pub spin: f32,
    pub boarded: bool,
    /// Model pose of the last frame; the collision copies it one frame later.
    model: Quat,
    /// Collision pose.
    pub rotation: Quat,
}

impl Boat {
    pub fn init(&mut self, spec: &FruitBoatMotion, yaw: f32) {
        let upright = Quat::from_rotation_y(yaw);
        *self = Self {
            wave: spec.wave_phase,
            axis: Vec3::X,
            model: upright,
            rotation: upright,
            ..Self::default()
        };
    }

    /// `feet` is Mario's position and `standing` whether Mario's ground is this hull.
    pub fn tick(
        &mut self,
        spec: &FruitBoatMotion,
        origin: Vec3,
        yaw: f32,
        feet: Vec3,
        standing: bool,
    ) {
        for (phase, rate) in self.wave.iter_mut().zip(WAVE_RATE) {
            *phase += rate;
            if *phase > WAVE_TURN {
                *phase -= WAVE_TURN;
            }
        }
        let away = (feet - origin) / spec.unit_scale;
        let flat = Vec3::new(away.x, 0.0, away.z);
        let distance = flat.length();

        // Pitch: half the slope between the sea ahead and behind, one degree per frame at most.
        let centre = origin / spec.unit_scale;
        let ahead = Vec3::new(yaw.sin(), 0.0, yaw.cos()) * SAMPLE;
        let height = |at: Vec3| {
            let wave = |axis: usize, along: f32| {
                spec.wave_amplitude[axis]
                    * (WAVE_RATE[axis] * (along / WAVE_TURN) + self.wave[axis]).sin()
            };
            wave(0, at.x) + wave(1, at.z)
        };
        let rise = height(centre + ahead) - height(centre - ahead);
        let slope = (Vec3::new(2.0 * ahead.x, rise, 2.0 * ahead.z))
            .normalize()
            .y;
        let target = -slope.asin().to_degrees() * 0.5;
        self.pitch += (target - self.pitch).clamp(-1.0, 1.0);

        // Landing pushes the side Mario lands on down, harder further from the middle.
        let towards = (distance != 0.0).then(|| Vec3::Y.cross(flat / distance).normalize());
        if !self.boarded {
            if standing {
                if let Some(axis) = towards {
                    self.axis = axis;
                    self.spin += 0.0003 * distance;
                }
                self.boarded = true;
            }
        } else if !standing {
            self.boarded = false;
        }
        if self.boarded {
            if let Some(axis) = towards {
                self.axis += (axis - self.axis) * 0.1;
            }
        }
        self.spin -= 0.01 * self.tilt.to_radians().sin();
        self.tilt += self.spin;
        // The European disc stops the rocking at eight degrees and bounces it back.
        if self.tilt.abs() > 8.0 {
            self.tilt = self.tilt.clamp(-8.0, 8.0);
            self.spin = -self.spin;
        }
        self.spin *= 0.99;

        // The collision copies the model matrix of the previous frame, and only near Mario.
        let near = away.length() < FOLLOW
            || (distance < spec.attack_radius && (0.0..spec.attack_height).contains(&away.y));
        if near {
            self.rotation = self.model;
        }
        let axis = self.axis.try_normalize().unwrap_or(Vec3::X);
        self.model = Quat::from_axis_angle(axis, self.tilt.to_radians())
            * Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(self.pitch.to_radians());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(amplitude: [f32; 2]) -> FruitBoatMotion {
        FruitBoatMotion {
            unit_scale: 0.01,
            wave_amplitude: amplitude,
            wave_phase: [0.0; 2],
            attack_radius: 850.0,
            attack_height: 600.0,
        }
    }

    fn boat(spec: &FruitBoatMotion) -> Boat {
        let mut boat = Boat::default();
        boat.init(spec, 0.0);
        boat
    }

    #[test]
    fn landing_sinks_the_side_mario_lands_on_and_settles() {
        let spec = spec([0.0; 2]);
        let mut boat = boat(&spec);
        let feet = Vec3::new(5.0, 2.0, 0.0);
        boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
        // 500 units out: 0.15 degrees per frame before the damping.
        assert!((boat.spin - 0.15 * 0.99).abs() < 1e-5);
        assert!((boat.tilt - 0.15).abs() < 1e-5);
        // The collision lags the model by one frame.
        assert_eq!(boat.rotation, Quat::IDENTITY);
        boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
        assert!((boat.rotation * feet).y < feet.y);
        let mut peak: f32 = 0.0;
        for _ in 0..3000 {
            boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
            peak = peak.max(boat.tilt.abs());
        }
        assert!(peak > 3.0 && peak <= 8.0, "{peak}");
        assert!(boat.tilt.abs() < 0.05, "{}", boat.tilt);
    }

    #[test]
    fn staying_aboard_pushes_once_and_the_rocking_is_limited() {
        let spec = spec([0.0; 2]);
        let mut boat = boat(&spec);
        let feet = Vec3::new(0.0, 2.0, 80.0);
        boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
        let first = boat.spin;
        boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
        assert!(boat.spin < first);
        for _ in 0..20 {
            boat.tick(&spec, Vec3::ZERO, 0.0, feet, true);
            assert!(boat.tilt <= 8.0);
        }
    }

    #[test]
    fn pitch_follows_half_the_sea_slope_and_far_collision_stays() {
        let spec = spec([30.0, 25.0]);
        let mut boat = boat(&spec);
        let origin = Vec3::new(50.0, 0.0, 89.5);
        let far = Vec3::new(-90.0, 0.0, -50.0);
        let mut peak: f32 = 0.0;
        for _ in 0..600 {
            boat.tick(&spec, origin, 0.0, far, false);
            peak = peak.max(boat.pitch.abs());
        }
        assert!(peak > 1.5 && peak < 2.5, "{peak}");
        assert_eq!(boat.rotation, Quat::IDENTITY);
        boat.tick(&spec, origin, 0.0, origin + Vec3::Y * 3.0, false);
        assert_ne!(boat.rotation, Quat::IDENTITY);
    }
}
