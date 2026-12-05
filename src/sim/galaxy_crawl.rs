//! Optional horizontal crawl response fitted to controls recorded in Dolphin.
use glam::{Quat, Vec3};

// Measured in Dolphin (Twisty Trials, 5 Dec 2026): turning 90 deg while crawling
// advances at ~4.55 deg per 30 Hz control (~2.275 deg per 60 Hz Wii frame).
const CRAWL_TURN_RAD_PER_CONTROL: f32 = 4.55_f32.to_radians();

#[derive(Clone, Copy, Default)]
pub(super) enum Crawl {
    #[default]
    Idle,
    Starting,
    Moving,
    CoastingFirst,
    Coasting,
    Standing,
    Braking,
}

impl Crawl {
    pub fn control(
        &mut self,
        crouch: bool,
        keep_run: bool,
        velocity: Vec3,
        stick: Vec3,
        speed: f32,
        up: Vec3,
    ) -> Option<Vec3> {
        let pushed = stick.length_squared() > 0.001;
        let (next, motion) = match (*self, crouch, pushed) {
            (_, true, _) if keep_run => (Self::Idle, None),
            (Self::Starting, true, true) => (Self::Moving, Some(stick * (speed * 0.75))),
            (Self::Moving, true, true) => {
                let target = stick.normalize_or_zero();
                let dir = if let Some(current) = velocity.try_normalize() {
                    let angle = up.dot(current.cross(target)).atan2(current.dot(target));
                    if angle.abs() <= CRAWL_TURN_RAD_PER_CONTROL {
                        target
                    } else {
                        let step =
                            angle.clamp(-CRAWL_TURN_RAD_PER_CONTROL, CRAWL_TURN_RAD_PER_CONTROL);
                        (Quat::from_axis_angle(up, step) * current).normalize_or(target)
                    }
                } else {
                    target
                };
                (Self::Moving, Some(dir * (speed * stick.length().min(1.0))))
            }
            (_, true, true) => (Self::Starting, Some(Vec3::ZERO)),
            (Self::Moving, true, false) => (Self::CoastingFirst, Some(velocity)),
            (Self::CoastingFirst, true, false) => (Self::Coasting, Some(velocity * 0.92625)),
            (Self::Coasting, true, false) => (Self::Coasting, Some(velocity * 0.9025)),
            (Self::Moving | Self::CoastingFirst, false, _) => (Self::Standing, Some(velocity)),
            (Self::Coasting, false, _) => (Self::Standing, Some(velocity * 0.9025)),
            (Self::Standing, false, false) => (Self::Braking, Some(velocity * 0.375)),
            (Self::Braking, false, false) => (Self::Braking, Some(velocity * 0.25)),
            _ => (Self::Idle, None),
        };
        *self = next;
        motion.map(|v| {
            if v.length_squared() < 1e-8 {
                Vec3::ZERO
            } else {
                v
            }
        })
    }
}
