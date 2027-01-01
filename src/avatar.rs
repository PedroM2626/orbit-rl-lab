//! Compact character and power-up state. Visual animation is deliberately absent
//! from the simulator; viewers derive it from position, facing and velocity.
use crate::level::PlayerPhysics;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Character {
    #[default]
    Mario,
    Luigi,
    Wario,
    Yoshi,
}
impl Character {
    pub fn allowed(self, profile: &str) -> bool {
        self == Self::Mario
            || profile == "mario64_ds"
            || (profile == "galaxy" && self == Self::Luigi)
    }
    /// DS ratios are from daPly_c tables 020ff140/020ff170. Galaxy Luigi
    /// multipliers are editable reference assumptions, not a full MarioActor port.
    pub fn physics(self, profile: &str, mut p: PlayerPhysics) -> PlayerPhysics {
        if profile == "mario64_ds" {
            let (vertical, run) = match self {
                Self::Mario => (1.0, 1.0),
                Self::Luigi => (1.0, 0xccc as f32 / 0xe66 as f32),
                Self::Wario => (0xd1e as f32 / 4096.0, 0xc00 as f32 / 0xe66 as f32),
                Self::Yoshi => (0xe66 as f32 / 4096.0, 0xccc as f32 / 0xe66 as f32),
            };
            p.run_speed *= run;
            p.triple_min_speed *= run;
            p.jump_speeds = p.jump_speeds.map(|v| v * vertical);
            p.jump_run_factor *= vertical;
            p.jump_run_factors = p.jump_run_factors.map(|v| v.map(|x| x * vertical));
            if self == Self::Luigi {
                p.backflip_speed *= 76.0 / 62.0;
            }
            if self == Self::Wario {
                p.wall_jump_speed *= 0x2aa00 as f32 / 0x3e000 as f32;
            } else {
                p.wall_jump_speed *= vertical;
            }
        } else if let Some(luigi) = p
            .galaxy_luigi
            .filter(|_| profile == "galaxy" && self == Self::Luigi)
        {
            luigi.apply(&mut p);
        } else if profile == "galaxy" && self == Self::Luigi {
            p.jump_speeds = p.jump_speeds.map(|v| v * 1.08);
            p.backflip_speed *= 1.08;
            p.sideflip_speed *= 1.08;
        }
        p
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum PowerUp {
    #[default]
    None,
    Wing,
    Metal,
    Vanish,
    Balloon,
    Fire,
    Bee,
    Boo,
    Spring,
    Ice,
    Rainbow,
    Flying,
    Rock,
    Drill,
    Mega,
    Dash,
    Blimp,
    Bulb,
    Cloud,
}
impl PowerUp {
    pub fn from_item(kind: &str) -> Option<Self> {
        Some(match kind {
            "wing_cap" => Self::Wing,
            "metal_cap" => Self::Metal,
            "vanish_cap" => Self::Vanish,
            "power_flower" | "feather_flower" => Self::Balloon, // Resolved at contact.
            "fire_flower" => Self::Fire,
            "bee_mushroom" => Self::Bee,
            "boo_mushroom" => Self::Boo,
            "spring_mushroom" => Self::Spring,
            "ice_flower" => Self::Ice,
            "rainbow_star" => Self::Rainbow,
            "red_star" => Self::Flying,
            "rock_mushroom" => Self::Rock,
            "spin_drill" => Self::Drill,
            "mega_mushroom" => Self::Mega,
            "dash_pepper" => Self::Dash,
            "blimp_fruit" => Self::Blimp,
            "bulb_berry" => Self::Bulb,
            _ => return Option::None,
        })
    }
    pub fn item_allowed(kind: &str, profile: &str) -> bool {
        match kind {
            "wing_cap" => matches!(profile, "mario64" | "mario64_ds"),
            "metal_cap" | "vanish_cap" => profile == "mario64",
            "power_flower" | "feather_flower" | "mega_mushroom" | "cap_mario" | "cap_luigi"
            | "cap_wario" => profile == "mario64_ds",
            _ => Self::from_item(kind).is_some() && profile == "galaxy",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PowerConfig {
    /// Seconds per form; missing entries use reference defaults. Zero is permanent.
    pub durations: BTreeMap<PowerUp, f32>,
}
impl PowerConfig {
    pub fn duration(&self, power: PowerUp, profile: &str) -> f32 {
        self.durations.get(&power).copied().unwrap_or(match power {
            PowerUp::Wing => 60.0,
            PowerUp::Vanish if profile == "mario64" => 20.0,
            PowerUp::Fire | PowerUp::Ice => 20.0,
            PowerUp::Bee
            | PowerUp::Boo
            | PowerUp::Spring
            | PowerUp::Rock
            | PowerUp::Drill
            | PowerUp::Cloud => 0.0,
            PowerUp::Rainbow => 10.0,
            PowerUp::Flying => 60.0,
            _ => 20.0,
        })
    }
}

#[derive(Clone, Serialize)]
pub struct Projectile {
    pub position: Vec3,
    pub velocity: Vec3,
    pub seconds_left: f32,
}
#[derive(Clone, Serialize)]
pub struct AvatarState {
    pub character: Character,
    pub base_character: Character,
    pub power: PowerUp,
    pub seconds_left: f32,
    pub energy: f32,
    pub wing_seconds: f32,
    pub metal_seconds: f32,
    pub vanish_seconds: f32,
    pub ability_seconds: f32,
    pub flutter_left: f32,
    pub projectiles: Vec<Projectile>,
    pub mouthful: bool,
    #[serde(skip)]
    pub flutter_used: bool,
    #[serde(skip)]
    pub ability_held: bool,
    #[serde(skip)]
    pub cooldown: f32,
}
impl AvatarState {
    pub fn new(character: Character) -> Self {
        Self {
            character,
            base_character: character,
            power: PowerUp::None,
            seconds_left: 0.0,
            energy: 1.0,
            wing_seconds: 0.0,
            metal_seconds: 0.0,
            vanish_seconds: 0.0,
            ability_seconds: 0.0,
            flutter_left: 0.0,
            projectiles: Vec::new(),
            mouthful: false,
            flutter_used: false,
            ability_held: false,
            cooldown: 0.0,
        }
    }
    pub fn metal(&self) -> bool {
        self.metal_seconds != 0.0 || self.power == PowerUp::Metal
    }
    pub fn vanish(&self) -> bool {
        self.vanish_seconds != 0.0 || matches!(self.power, PowerUp::Vanish | PowerUp::Boo)
    }
    pub fn invincible(&self) -> bool {
        self.metal() || matches!(self.power, PowerUp::Rainbow | PowerUp::Mega)
    }
    /// Contact attacks break enemies but do not protect against environmental damage.
    pub fn contact_attack(&self) -> bool {
        self.invincible()
            || self.power == PowerUp::Dash
            || (matches!(self.power, PowerUp::Rock | PowerUp::Drill) && self.ability_seconds > 0.0)
    }
    pub fn clear_power(&mut self) {
        self.power = PowerUp::None;
        self.seconds_left = 0.0;
        self.wing_seconds = 0.0;
        self.metal_seconds = 0.0;
        self.vanish_seconds = 0.0;
        self.ability_seconds = 0.0;
        self.flutter_left = 0.0;
        self.projectiles.clear();
        self.mouthful = false;
    }
}

/// The constants in which Luigi differs from Mario in Super Mario Galaxy 1 and 2: his own
/// `MarioConstTable`, read from the running games (`tools/check_galaxy_constants.py`). Speeds are
/// in units per 60 Hz frame (0.6 m/s) and gravities in units per frame squared. The defaults are
/// those of Galaxy 1; Galaxy 2 differs in `inertia_slip` (0.95).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyLuigi {
    /// Full run (mWalkSpeed). Air control grows with it; the jump keeps 12.5 units of it.
    pub walk_speed: f32,
    pub inertia_stop: f32,
    pub inertia_max: f32,
    pub inertia_release: f32,
    pub inertia_squat: f32,
    pub inertia_brake: f32,
    /// A stick let go in a run, and the frames it has to come back the other way.
    pub inertia_slip: f32,
    pub ready_frames: u16,
    pub slow_start_frames: u16,
    pub brake_run: f32,
    pub brake_frames: [u16; 2],
    pub third_jump: f32,
    /// Gravity of the jumps, the long jump and the wall jump while they rise.
    pub jump_gravity: f32,
    pub long_jump_gravity: f32,
    pub wall_jump_gravity: f32,
    pub spin_speed: f32,
    pub spin_gravity: f32,
}
impl Default for GalaxyLuigi {
    fn default() -> Self {
        Self {
            walk_speed: 15.0,
            inertia_stop: 0.99,
            inertia_max: 0.92,
            inertia_release: 0.95,
            inertia_squat: 0.97,
            inertia_brake: 0.95,
            inertia_slip: 0.98,
            ready_frames: 20,
            slow_start_frames: 20,
            brake_run: 0.3,
            brake_frames: [60, 60],
            third_jump: 34.71,
            jump_gravity: 1.6,
            long_jump_gravity: 0.9,
            wall_jump_gravity: 2.0,
            spin_speed: 12.35,
            spin_gravity: 0.45,
        }
    }
}
impl GalaxyLuigi {
    /// What Mario becomes on Yoshi in Galaxy 2: the third table of the game (`0x8072ac18`). The
    /// entries that it shares with Mario's are his.
    pub(crate) fn yoshi(mario: &PlayerPhysics) -> Option<PlayerPhysics> {
        let ground = mario.ground_response?;
        let walk = ground.galaxy_walk?;
        let turn = walk.turn?;
        let brake = walk.brake?;
        let jump = mario.galaxy_jump?;
        let table = Self {
            walk_speed: 18.0,
            inertia_stop: walk.inertia_stop,
            inertia_max: walk.inertia_max,
            inertia_release: walk.inertia_release,
            inertia_squat: 0.9,
            inertia_brake: 0.5,
            inertia_slip: 0.95,
            ready_frames: turn.ready_frames,
            slow_start_frames: walk.slow_start_frames,
            brake_run: brake.run,
            brake_frames: [brake.armed_frames, brake.frames],
            third_jump: jump.speeds[2] / 0.6,
            jump_gravity: 1.8,
            long_jump_gravity: 0.95,
            wall_jump_gravity: 2.2,
            spin_speed: 4.0,
            spin_gravity: 0.01,
        };
        let mut physics = *mario;
        table.apply(&mut physics);
        if let Some(walk) = physics
            .ground_response
            .as_mut()
            .and_then(|ground| ground.galaxy_walk.as_mut())
        {
            walk.inertia_start = 0.97;
            if let Some(turn) = &mut walk.turn {
                turn.stop_frames = 10;
                (turn.spin_gain, turn.spin_loss) = (0.97, 0.97);
            }
        }
        Some(physics)
    }
    pub(crate) fn validate(&self) -> bool {
        let share = |x: f32| (0.0..=1.0).contains(&x);
        [
            self.walk_speed,
            self.third_jump,
            self.jump_gravity,
            self.long_jump_gravity,
            self.wall_jump_gravity,
            self.spin_speed,
            self.spin_gravity,
        ]
        .into_iter()
        .all(|x| x.is_finite() && x > 0.0 && x <= 100.0)
            && [
                self.inertia_stop,
                self.inertia_max,
                self.inertia_release,
                self.inertia_squat,
                self.inertia_brake,
                self.inertia_slip,
                self.brake_run,
            ]
            .into_iter()
            .all(share)
            && self.inertia_squat > 0.0
            && self.ready_frames <= 600
            && (1..=600).contains(&self.slow_start_frames)
            && self.brake_frames.into_iter().all(|x| x <= 600)
    }

    /// Turns Mario's measured laws into Luigi's.
    fn apply(&self, p: &mut PlayerPhysics) {
        // Mario's table: his run, and the gravities of his jumps and of his long and wall jumps.
        const RUN: f32 = 13.0;
        const GRAVITY: f32 = 1.8;
        const LONG_GRAVITY: f32 = 0.95;
        const WALL_GRAVITY: f32 = 2.2;
        const UNIT: f32 = 0.6;
        let run = self.walk_speed / RUN;
        let fall = self.jump_gravity / GRAVITY;
        p.run_speed *= run;
        p.air_gravity_scale *= fall;
        p.long_jump_gravity_scale *= self.long_jump_gravity / LONG_GRAVITY;
        for jump in [&mut p.stationary_jump_response, &mut p.double_jump_response]
            .into_iter()
            .flatten()
        {
            jump.gravity_scale *= fall;
        }
        if let Some(jump) = &mut p.running_jump_response {
            jump.vertical.gravity_scale *= fall;
        }
        if let Some(jump) = &mut p.galaxy_jump {
            jump.speeds[2] = self.third_jump * UNIT;
            jump.third_run *= run;
        }
        if let Some(wall) = &mut p.galaxy_wall {
            wall.jump_gravity *= self.wall_jump_gravity / WALL_GRAVITY;
            wall.punch_gravity *= fall;
        }
        if let Some(air) = &mut p.galaxy_air {
            air.frame_drop[0] *= self.long_jump_gravity / LONG_GRAVITY;
            air.frame_drop[1] *= fall;
            if let Some(law) = &mut air.frame_law {
                law.acceleration *= run;
                law.lean *= run;
                law.spin_acceleration *= run;
                // These are speeds in units, whoever runs.
                law.jump_share /= run;
                law.drop_share /= run;
                law.spin_share /= run;
            }
        }
        if let Some(spin) = &mut p.air_spin_response {
            self.spin(spin);
        }
        if let Some(ground) = &mut p.ground_response {
            ground.top_speed = ground.top_speed.map(|speed| speed * run);
            ground.landing_map = ground.landing_map.map(|[share, less]| [share, less * run]);
            ground.undriven_drag = ground
                .undriven_drag
                .map(|_| -60.0 * self.inertia_squat.ln());
            ground.galaxy_crawl_speed = ground.galaxy_crawl_speed.map(|speed| speed * run);
            ground.galaxy_crawl_min_speed = ground.galaxy_crawl_min_speed.map(|speed| speed * run);
            if let Some(spin) = &mut ground.spin {
                spin.speed *= run;
            }
            if let Some(walk) = &mut ground.galaxy_walk {
                walk.top = self.walk_speed * UNIT;
                walk.slow_start_frames = self.slow_start_frames;
                walk.inertia_stop = self.inertia_stop;
                walk.inertia_max = self.inertia_max;
                walk.inertia_release = self.inertia_release;
                walk.inertia_crouch = walk.inertia_crouch.map(|_| self.inertia_squat);
                if let Some(turn) = &mut walk.turn {
                    turn.inertia_slip = self.inertia_slip;
                    turn.ready_frames = self.ready_frames;
                }
                walk.brake = Some(crate::level::GalaxyBrake {
                    run: self.brake_run,
                    armed_frames: self.brake_frames[0],
                    frames: self.brake_frames[1],
                    inertia: self.inertia_brake,
                });
            }
        }
    }

    /// The table of an air spin, two frames a control: it loses `spin_gravity` a frame while it
    /// lifts him, and the gravity of a jump afterwards, half of it once he falls.
    fn spin(&self, spin: &mut crate::level::AirSpinResponse) {
        const UNIT: f32 = 0.6;
        let mut speed = self.spin_speed - 0.5 * self.spin_gravity;
        let mut frame = |lifts: bool| {
            let now = speed;
            speed -= if lifts {
                self.spin_gravity
            } else if now > 0.0 {
                self.jump_gravity
            } else {
                0.5 * self.jump_gravity
            };
            now
        };
        let mut control = |lifts: bool| 0.5 * UNIT * (frame(lifts) + frame(lifts));
        spin.lift_speed = control(true);
        for _ in 1..spin.lift_controls {
            control(true);
        }
        spin.step = 2.0 * UNIT * self.spin_gravity;
        for tail in spin.tail.iter_mut().take(spin.tail_controls as usize) {
            *tail = control(false);
        }
        spin.release_speed = UNIT * speed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marios_own_constants_give_the_spin_measured_with_him() {
        let mut spin = crate::level::AirSpinResponse {
            lift_speed: 0.0,
            step: 0.0,
            lift_controls: 11,
            tail: [0.0; 4],
            tail_controls: 3,
            release_speed: 0.0,
            long_jump_drive: None,
            jump_spin_drive: None,
        };
        let mario = GalaxyLuigi {
            jump_gravity: 1.8,
            spin_speed: 12.0,
            spin_gravity: 0.25,
            ..GalaxyLuigi::default()
        };
        mario.spin(&mut spin);
        let near = |a: f32, b: f32| assert!((a - b).abs() < 0.06, "{a} instead of {b}");
        near(spin.lift_speed, 7.05);
        near(spin.step, 0.3);
        for (tail, measured) in spin.tail.into_iter().zip([3.27, 1.14, -0.78, 0.0]) {
            near(tail, measured);
        }
        near(spin.release_speed, -1.62);
    }
}
