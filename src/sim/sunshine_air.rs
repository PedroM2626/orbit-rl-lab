//! Sunshine thinkWaterSurface/incHP/decHP air rules at the 30 Hz control rate.
//! Head depth uses the simulator sphere top, not the original animated head bone.
use super::{CompiledLevel, State};

// European disc mario/swim.prm, also checked by tools/sms_params.py.
const AIR_DEC: f32 = 0.002;
const AIR_INC: f32 = 0.03;
const CAN_BREATHE_DEPTH: f32 = 0.5;

#[derive(Clone)]
pub(super) struct SunshineAir {
    pub remaining: f32,
    pub capacity: f32,
    pub underwater: bool,
}

impl SunshineAir {
    pub fn new(health: u32) -> Self {
        let capacity = health as f32 + 1.0 - 1e-5;
        Self {
            remaining: capacity,
            capacity,
            underwater: false,
        }
    }

    pub fn depleted(&self) -> bool {
        self.remaining < 1.0
    }

    pub fn recover(&mut self, amount: u32) {
        self.remaining = (self.remaining + amount as f32).min(self.capacity);
    }

    pub fn damage(&mut self, amount: u32) {
        self.remaining = (self.remaining - amount as f32).max(0.0);
    }

    fn tick(&mut self) {
        if self.underwater {
            self.remaining -= AIR_DEC;
            if self.depleted() {
                self.remaining = 0.0;
            }
        } else {
            self.remaining = (self.remaining + AIR_INC).min(self.capacity);
        }
    }

    pub fn fraction(&self) -> f32 {
        ((self.remaining - 1.0) / (self.capacity - 1.0)).clamp(0.0, 1.0)
    }
}

impl State {
    pub(super) fn update_sunshine_submersion(&mut self, c: &CompiledLevel) {
        if self.sunshine_air.is_none() {
            return;
        }
        let head = self.position + self.up * self.body_radius();
        let underwater = c
            .water_surface_with(self.position, &self.signals)
            .is_some_and(|surface| head.y < surface - CAN_BREATHE_DEPTH);
        self.sunshine_air.as_mut().unwrap().underwater = underwater;
    }

    pub(super) fn advance_sunshine_air(&mut self, c: &CompiledLevel) -> bool {
        if self.terminated || self.sunshine_air.is_none() || self.sun_driven.is_some() {
            return false;
        }
        self.update_sunshine_submersion(c);
        let air = self.sunshine_air.as_mut().unwrap();
        air.tick();
        if air.depleted() {
            // The original loses through its air meter without subtracting HP.
            // Native episodes end immediately; the source drowning animation is
            // not reproduced by this reference player controller.
            self.terminated = true;
            return self.try_respawn(c);
        }
        false
    }
}
