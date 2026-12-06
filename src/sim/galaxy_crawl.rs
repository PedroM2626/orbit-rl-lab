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
        speed_range: [f32; 2],
        up: Vec3,
    ) -> Option<Vec3> {
        let magnitude = stick.length().min(1.0);
        let pushed = stick.length_squared() > 0.001;
        let [min_speed, full_speed] = speed_range;
        let speed = min_speed + (full_speed - min_speed) * magnitude;
        let (next, motion) = match (*self, crouch, pushed) {
            (_, true, _) if keep_run => (Self::Idle, None),
            (Self::Starting, true, true) => {
                let launch = if min_speed == 0.0 {
                    stick * (full_speed * 0.75)
                } else {
                    stick.normalize_or_zero() * (speed * 0.75)
                };
                (Self::Moving, Some(launch))
            }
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
                (Self::Moving, Some(dir * speed))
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

#[cfg(test)]
mod tests {
    use super::Crawl;
    use glam::Vec3;

    #[test]
    fn partial_stick_uses_the_measured_crawl_speed_range() {
        for (magnitude, expected) in [(0.267857, 0.988929), (0.616071, 1.260535), (1.0, 1.56)] {
            let mut crawl = Crawl::Moving;
            let stick = Vec3::Z * magnitude;
            let motion = crawl.control(true, false, Vec3::Z, stick, [0.78, 1.56], Vec3::Y);
            assert!((motion.unwrap().z - expected).abs() < 0.00001);

            let mut legacy = Crawl::Moving;
            let motion = legacy.control(true, false, Vec3::Z, stick, [0.0, 1.56], Vec3::Y);
            assert!((motion.unwrap().z - 1.56 * magnitude).abs() < 0.00001);
        }
    }
}
