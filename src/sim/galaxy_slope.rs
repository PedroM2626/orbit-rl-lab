//! The slide on steep floors of Galaxy (`player_physics.galaxy_foot.slope`), from Mario::slopeMove
//! in the Petari decompilation. The slide is a velocity of its own beside the run.
use super::State;
use crate::level::GalaxySlope;
use glam::Vec3;

const FRAME: f32 = 1.0 / 60.0;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Slope {
    slides: bool,
    /// How far a run on a steep floor is from slipping, from 0 to 1.
    slipping: f32,
    /// The slide in m/s, and the share of the sideways speed that the stick has reached.
    slide: Vec3,
    side: f32,
    /// Where he was at the start of this frame and of the one before.
    places: [Vec3; 2],
    /// The run that goes on under the slide, and the velocity that the two gave.
    run: Vec3,
    out: Option<Vec3>,
}

impl Slope {
    /// At the start of each frame, on a floor or not.
    pub(super) fn frame_starts(&mut self, position: Vec3, grounded: bool) {
        self.places = [position, self.places[0]];
        if !grounded {
            *self = Self {
                places: self.places,
                ..Self::default()
            };
        }
    }
    /// The run below the slide. What a wall took from the velocity since is lost to the slide.
    pub(super) fn run_below(&mut self, velocity: Vec3) -> Option<Vec3> {
        let out = self.out?;
        if self.slides {
            self.slide += velocity - out;
        }
        self.out = Some(velocity);
        Some(self.run)
    }
    /// The velocity for the rest of the frame.
    pub(super) fn holds(&self) -> Option<Vec3> {
        self.out
    }
}

/// From the direction `a`, `share` of the angle to `b` (MR::vecBlendSphere).
fn nearer(a: Vec3, b: Vec3, share: f32) -> Vec3 {
    let angle = a.dot(b).clamp(-1.0, 1.0).acos();
    if !(1e-3..std::f32::consts::PI - 1e-3).contains(&angle) {
        return a;
    }
    (a * ((1.0 - share) * angle).sin() + b * (share * angle).sin()) / angle.sin()
}

impl State {
    /// One frame on the floor. `run` is the level velocity of the run and `along` the same on the
    /// floor. Returns the velocity that moves him if the floor has a part in it.
    pub(super) fn slope_frame(
        &mut self,
        rule: GalaxySlope,
        run: Vec3,
        along: Vec3,
        stick: Vec3,
    ) -> Option<Vec3> {
        let up = self.up;
        let normal = self.floor_normal;
        let degrees = normal.dot(up).clamp(-1.0, 1.0).acos().to_degrees();
        let down = (normal * normal.dot(up) - up).normalize_or_zero();
        let steep = degrees >= rule.steep;
        let pushed = stick.length_squared() > 1e-4;
        let [here, before] = self.slope.places;
        let slope = &mut self.slope;
        slope.out = None;
        let mut slows = None;
        if steep && !slope.slides {
            let level = (down - up * down.dot(up)).normalize_or_zero();
            let runs_down = stick.dot(level) > 0.0 && self.facing.dot(level) > 0.0;
            let stands = run.length() < rule.stands || !pushed;
            if degrees >= rule.at_once || stands {
                slope.slipping = 1.0;
            } else if !runs_down {
                slope.slipping += rule.slipping * degrees;
            }
            if slope.slipping >= 1.0 {
                let moved = (here - before) / FRAME;
                slope.slides = true;
                slope.slipping = 1.0;
                slope.slide = if moved.dot(down) > 0.0 {
                    moved
                } else {
                    Vec3::ZERO
                };
            } else {
                slows = Some(along - down * along.dot(down).min(0.0) * slope.slipping);
            }
        } else if !steep {
            slope.slipping -= if degrees >= 15.0 {
                rule.recovers
            } else {
                2.0 * rule.recovers
            };
            if slope.slipping <= 0.0 {
                slope.slipping = 0.0;
                slope.slides = false;
            }
        }
        slope.slide -= normal * slope.slide.dot(normal);
        if !slope.slides && slope.slide.length() < 0.01 {
            slope.slide = Vec3::ZERO;
            slope.side = 0.0;
            if let Some(velocity) = slows {
                slope.run = run;
                slope.out = Some(velocity);
            }
            return slows;
        }
        let mut velocity = slope.slide;
        if slope.slides {
            if steep {
                slope.slide += down * (degrees * rule.accel);
            }
            let speed = slope.slide.length();
            if speed > 1e-4 && down != Vec3::ZERO {
                let share = (degrees / 30.0).min(1.0) * rule.assist;
                slope.slide = nearer(slope.slide / speed, down, share) * speed;
            }
            let across = up.cross(normal).normalize_or_zero();
            let push = across.dot(stick);
            slope.side = if push.abs() > 0.2 {
                slope.side + (push - slope.side) * rule.side_gain
            } else {
                slope.side * rule.side_keep
            };
            velocity += across * (slope.side * rule.side_speed);
        } else {
            velocity += slows.unwrap_or(along);
            slope.slide *= if pushed { rule.cancel } else { rule.finish };
        }
        let speed = slope.slide.length();
        let braked = stick.dot(down - up * down.dot(up)) < -0.15;
        let top = if braked { rule.braked } else { rule.fast };
        if speed > top {
            slope.slide *= (0.8 * speed + 0.2 * top) / speed;
        }
        slope.run = run;
        slope.out = Some(velocity);
        Some(velocity)
    }
}
