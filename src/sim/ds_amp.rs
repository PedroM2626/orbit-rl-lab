//! Super Mario 64 DS Amps (`daBrq_c`, BIRIKYU): the orbit, the contact and the shock, at 30 Hz in
//! the game's fixed point. `tools/ds_amp_oracle.py` is a separate port; both are compared with the
//! game (`tools/measure_sm64ds_amp.py`).
//!
//! The game updates an Amp only while its camera sees it; here it always moves. Not ported: being
//! knocked away by a mega character, and the shock under water.
use super::{ds_motion, State, CONTROL_DT};
use crate::level::Level;
use glam::Vec3;

/// The sum of the two cylinders' radii, the Amp's height and how far below its centre its
/// cylinder starts, in game units.
const REACH: f32 = 45.0 + 40.0;
const HEIGHT: f32 = 80.0;
const BELOW: f32 = 40.0;
/// Mario's cylinder, standing and crouched.
const STANDING: f32 = 150.0;
const CROUCHED: f32 = 90.0;
/// One control of gravity from rest: the game places Mario's cylinder before the floor puts him
/// back from it.
const FALLEN: f32 = 4.0;
/// Controls without movement after a shock, and of invulnerability from it.
const SHOCK: u8 = 29;
const SAFE: f32 = 66.0;
/// The controls an Amp takes to recharge after a shock, and those before it can shock at all.
const COOLDOWN: u8 = 60;
const ARMING: u8 = 15;

#[derive(Clone, Copy)]
pub(super) struct Amp {
    /// The enemy of the level it is.
    pub enemy: usize,
    home: Vec3,
    /// Metres per game unit.
    unit: f32,
    /// The record's parameter: bit 0 turns the orbit one way or the other, bit 1 makes it small.
    param: u8,
    pub turn: i32,
    pub yaw: i16,
    pub orbit: i16,
    pub timer: u8,
    /// Circling; otherwise recharging.
    pub active: bool,
    /// From its home, in 20.12 game units.
    pub offset: [i32; 3],
    /// The contact the control began with.
    touching: bool,
}

/// `FX_MUL`, rounded as the game rounds it.
fn fx_mul(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b) + 0x800) >> 12) as i32
}

pub(super) fn all(level: &Level, variant: &str) -> Vec<Amp> {
    level
        .enemies
        .iter()
        .enumerate()
        .filter(|(_, enemy)| {
            enemy.variants.is_empty() || enemy.variants.iter().any(|v| v == variant)
        })
        .filter_map(|(i, enemy)| {
            let spec = enemy.ds_amp.as_ref()?;
            Some(Amp {
                enemy: i,
                home: enemy.position,
                unit: spec.unit_scale,
                param: spec.param,
                turn: 0,
                yaw: 0,
                orbit: 0,
                timer: ARMING,
                active: true,
                offset: [0; 3],
                touching: false,
            })
        })
        .collect()
}

impl Amp {
    pub fn position(&self) -> Vec3 {
        let [x, y, z] = self.offset.map(|v| v as f32 / 4096.0);
        self.home + Vec3::new(x, y, z) * self.unit
    }

    /// Whether the two cylinders overlap: Mario's from his feet, `height` units tall, `fallen`
    /// units below them.
    fn touches(&self, feet: Vec3, height: f32, fallen: f32) -> bool {
        let away = (feet - self.position()) / self.unit;
        let above = away.y - fallen + BELOW;
        let vertical = if above < 0.0 {
            height + above
        } else {
            HEIGHT - above
        };
        vertical > 0.0 && away.x.hypot(away.z) < REACH
    }

    /// One control; whether it would shock Mario on it.
    fn update(&mut self) -> bool {
        if !self.active {
            self.timer = self.timer.saturating_sub(1);
            if self.timer == 0 {
                self.active = true;
                self.timer = ARMING;
                self.turn = 0;
            }
            return false;
        }
        if self.turn < 1000 {
            self.turn = (self.turn + 20).min(1000);
        }
        let turn = self.turn as i16;
        self.yaw = if self.param & 1 != 0 {
            self.yaw.wrapping_add(turn)
        } else {
            self.yaw.wrapping_sub(turn)
        };
        self.orbit = self.orbit.wrapping_add(0xa00);
        let radius = if self.param & 2 != 0 {
            0xb4000
        } else {
            0x168000
        };
        self.offset = [
            fx_mul(radius, ds_motion::sine(i32::from(self.yaw))),
            fx_mul(0x14000, ds_motion::sine(i32::from(self.orbit))),
            fx_mul(radius, ds_motion::cosine(i32::from(self.yaw))),
        ];
        self.timer = self.timer.saturating_sub(1);
        self.timer == 0 && self.touching
    }
}

impl State {
    /// Before Mario moves: the contacts the game's collision pass of the last control left.
    #[inline(never)]
    pub(super) fn ds_amp_contacts(&mut self) {
        let height = if self.ds_crouched() {
            CROUCHED
        } else {
            STANDING
        };
        let fallen = if self.grounded { FALLEN } else { 0.0 };
        let feet = self.position - self.up * self.body_radius();
        for amp in &mut self.ds_amps {
            amp.touching = amp.touches(feet, height, fallen);
        }
    }

    /// After Mario has moved: the Amps move, and one that was touching him shocks him.
    #[inline(never)]
    pub(super) fn advance_ds_amps(&mut self) {
        self.ds_shock = self.ds_shock.saturating_sub(1);
        for i in 0..self.ds_amps.len() {
            // A cap's wearer cannot be hurt.
            let shockable = self.invulnerable <= 0.0
                && self.avatar.power == crate::avatar::PowerUp::None
                && !self.ds_burning()
                && !self.terminated;
            if !(self.ds_amps[i].update() && shockable) {
                continue;
            }
            self.ds_amps[i].active = false;
            self.ds_amps[i].timer = COOLDOWN;
            self.ds_shock = SHOCK;
            self.velocity = Vec3::ZERO;
            self.invulnerable = SAFE * CONTROL_DT - 1e-3;
            self.long_jump = false;
            self.ground_pound = false;
            self.diving = false;
            self.air_reaction = None;
            self.ds_driven = None;
            self.health = self.health.saturating_sub(1);
            if self.health == 0 {
                self.terminated = true;
            }
        }
    }
}
