//! Optional horizontal crawl response fitted to controls recorded in Dolphin.
use glam::Vec3;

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
    ) -> Option<Vec3> {
        let pushed = stick.length_squared() > 0.001;
        let (next, motion) = match (*self, crouch, pushed) {
            (_, true, _) if keep_run => (Self::Idle, None),
            (Self::Starting, true, true) => (Self::Moving, Some(stick * (speed * 0.75))),
            (Self::Moving, true, true) => (Self::Moving, Some(stick * speed)),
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
