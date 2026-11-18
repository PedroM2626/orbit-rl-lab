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
    #[inline]
    pub fn needs_tick(&self) -> bool {
        !matches!(self.power, PowerUp::None | PowerUp::Cloud)
            || self.character == Character::Yoshi
            || self.wing_seconds != 0.0
            || self.metal_seconds != 0.0
            || self.vanish_seconds != 0.0
            || self.cooldown > 0.0
            || !self.projectiles.is_empty()
    }
    #[inline]
    pub fn needs_motion(&self) -> bool {
        self.character == Character::Yoshi
            || self.wing_seconds != 0.0
            || self.metal()
            || !matches!(
                self.power,
                PowerUp::None
                    | PowerUp::Cloud
                    | PowerUp::Fire
                    | PowerUp::Vanish
                    | PowerUp::Ice
                    | PowerUp::Bulb
            )
    }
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
    pub fn clear_power(&mut self) {
        self.power = PowerUp::None;
        self.seconds_left = 0.0;
        self.wing_seconds = 0.0;
        self.metal_seconds = 0.0;
        self.vanish_seconds = 0.0;
        self.ability_seconds = 0.0;
        self.flutter_left = 0.0;
        self.energy = 1.0;
        self.projectiles.clear();
        self.mouthful = false;
    }
}
