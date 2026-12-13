//! Optional DS thrower pursuit and grab timing. Collision queries use the simulator's world.
use super::{ds_motion, ds_thwomp::Random, CompiledLevel, State};
use glam::Vec3;

const GRAB_CONTROLS: u8 = 20;
const PAUSE_CONTROLS: u16 = 70;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Wander,
    Chase,
    Grab,
    Pause,
}

#[derive(Clone, Copy)]
pub(super) struct Thrower {
    pub enemy: usize,
    pub position: Vec3,
    home: Vec3,
    unit: f32,
    yaw: i32,
    target: i32,
    turn_rate: i32,
    phase: Phase,
    timer: u16,
    contact: bool,
    caught_player: bool,
    grab_left: u8,
}

pub(super) fn all(c: &CompiledLevel, rng: &mut Random) -> Vec<Thrower> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.ds_throw.as_ref().filter(|spec| spec.mobile)?;
            let mut actor = Thrower {
                enemy,
                position: item.position,
                home: item.position,
                unit: spec.unit_scale,
                yaw: i32::from(spec.yaw),
                target: 0,
                turn_rate: 0,
                phase: Phase::Wander,
                timer: 0,
                contact: false,
                caught_player: false,
                grab_left: 0,
            };
            actor.wander(rng);
            Some(actor)
        })
        .collect()
}

impl Thrower {
    fn angle_to(&self, point: Vec3) -> i32 {
        let offset = (point - self.position) * (4096.0 / self.unit);
        ds_motion::atan2(offset.x.round() as i32, offset.z.round() as i32)
    }

    fn choose_duration(rng: &mut Random) -> u16 {
        170 + ((rng.next() >> 8) & 0x3f) as u16
    }

    fn wander(&mut self, rng: &mut Random) {
        self.phase = Phase::Wander;
        self.target = ((((rng.next() >> 8) & 0xf) << 12) as i16).into();
        self.timer = Self::choose_duration(rng);
    }

    fn pause(&mut self) {
        self.phase = Phase::Pause;
        self.timer = PAUSE_CONTROLS;
        self.caught_player = false;
    }

    /// The actor updates before moving and sees the contact saved by the preceding control.
    fn update(&mut self, player: Vec3, targetable: bool, rng: &mut Random) -> bool {
        self.timer = self.timer.saturating_sub(1);
        match self.phase {
            Phase::Wander => {
                if self.position.distance(self.home) > 500.0 * self.unit {
                    self.target = self.angle_to(self.home);
                    self.timer = self.timer.max(20);
                    self.yaw = ds_motion::approach_turn(self.yaw, self.target, 0x400);
                }
                self.yaw = ds_motion::approach_turn(self.yaw, self.target, 0x100);
                if self.timer == 0 {
                    self.pause();
                } else if targetable && self.home.distance(player) < 1000.0 * self.unit {
                    self.phase = Phase::Chase;
                    self.timer = Self::choose_duration(rng);
                    self.turn_rate = 0;
                }
            }
            Phase::Chase => {
                self.target = self.angle_to(player);
                self.yaw = ds_motion::approach_turn(self.yaw, self.target, self.turn_rate);
                self.turn_rate = (self.turn_rate + 0x100).min(0x600);
                if self.timer == 0 || self.position.distance(self.home) > 1500.0 * self.unit {
                    self.pause();
                }
            }
            Phase::Grab => {
                self.grab_left -= 1;
                let launches = self.caught_player && self.contact && targetable;
                self.caught_player &= !launches;
                if self.grab_left == 0 {
                    self.pause();
                }
                return launches;
            }
            Phase::Pause => {
                if self.timer == 0 {
                    self.wander(rng);
                }
            }
        }
        false
    }

    fn walk(&mut self, world: &State, level: &CompiledLevel) {
        let speed = match self.phase {
            Phase::Wander => 8.0,
            Phase::Chase => 6.0,
            _ => return,
        };
        let direction = Vec3::new(
            ds_motion::sine(self.yaw) as f32,
            0.0,
            ds_motion::cosine(self.yaw) as f32,
        ) / 4096.0;
        let travel = speed * self.unit;
        let origin = self.position + Vec3::Y * (50.0 * self.unit);
        let reach = travel + 100.0 * self.unit;
        if world.ray_distance(level, origin, direction, reach) < reach {
            return;
        }
        let next = origin + direction * travel;
        let depth = 110.0 * self.unit;
        let floor = world.ray_distance(level, next, Vec3::NEG_Y, depth);
        let height = next.y - floor;
        // Use the directional grade and a rounding tolerance for the 0x100 slope limit.
        if floor < depth && (height - self.position.y).abs() <= travel * 0.025 + 0.0001 {
            self.position = Vec3::new(next.x, height, next.z);
        }
    }

    pub(super) fn json(&self) -> serde_json::Value {
        let phase = match self.phase {
            Phase::Wander => "wander",
            Phase::Chase => "chase",
            Phase::Grab => "grab",
            Phase::Pause => "pause",
        };
        serde_json::json!({"position": self.position, "yaw": self.yaw, "target": self.target,
                          "timer": self.timer, "turn_rate": self.turn_rate, "phase": phase})
    }
}

impl State {
    #[cold]
    #[inline(never)]
    pub(super) fn advance_ds_throwers(&mut self, c: &CompiledLevel) {
        for i in 0..self.ds_throwers.len() {
            let mut actor = self.ds_throwers[i];
            if c.water_surface_with(actor.position, &self.signals)
                .is_some()
            {
                actor.position = actor.home;
                actor.contact = false;
                self.ds_throwers[i] = actor;
                continue;
            }
            let targetable = self.ds_throw_target();
            let foot = self.position - self.up * self.body_radius();
            let launches = actor.update(foot, targetable, &mut self.ds_rng);
            actor.walk(self, c);
            if launches {
                self.start_ds_throw(actor.yaw as i16);
            } else if actor.phase != Phase::Grab && actor.contact && targetable {
                actor.phase = Phase::Grab;
                actor.grab_left = GRAB_CONTROLS;
                actor.caught_player = true;
            }
            actor.contact = self.ds_throw_contact(actor.position, actor.yaw as i16, actor.unit);
            self.ds_throwers[i] = actor;
        }
    }
}
