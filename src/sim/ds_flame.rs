//! DS fire emitters and their aimed projectiles at the native control rate.
use super::{ds_motion, CompiledLevel, State};
use glam::Vec3;

const READY: u8 = 115;
const SPIT_AT: u8 = 30;
const SPIT_END: u8 = 71;
const FIRE_LIFE: u8 = 105;
const FIXED: f32 = 4096.0;

#[derive(Clone, Copy)]
pub(super) struct Emitter {
    enemy: usize,
    position: Vec3,
    unit: f32,
    yaw: i32,
    timer: u8,
    spit: Option<u8>,
    following: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Fire {
    pub position: Vec3,
    pub unit: f32,
    yaw: i32,
    timer: u8,
    rise: i32,
    grounded: bool,
}

fn bearing(from: Vec3, to: Vec3, unit: f32) -> i32 {
    let offset = (to - from) * (FIXED / unit);
    ds_motion::atan2(offset.x.round() as i32, offset.z.round() as i32)
}

fn heading(yaw: i32) -> Vec3 {
    Vec3::new(
        ds_motion::sine(yaw) as f32,
        0.0,
        ds_motion::cosine(yaw) as f32,
    ) / FIXED
}

pub(super) fn all(c: &CompiledLevel) -> Vec<Emitter> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.ds_flame.as_ref()?;
            Some(Emitter {
                enemy,
                position: item.position,
                unit: spec.unit_scale,
                yaw: spec.yaw.into(),
                timer: READY,
                spit: None,
                following: false,
            })
        })
        .collect()
}

impl Emitter {
    fn advance(&mut self, player: Option<Vec3>, submerged: bool) -> Option<Fire> {
        // The firing frame uses the last heading. The aim then catches up with the player.
        let mut shot = None;
        if let Some(frame) = self.spit {
            if frame == SPIT_AT {
                shot = Some(Fire {
                    position: self.position
                        + (heading(self.yaw) * 80.0 - Vec3::Y * 41.0) * self.unit,
                    unit: self.unit,
                    yaw: self.yaw,
                    timer: FIRE_LIFE,
                    rise: 0,
                    grounded: false,
                });
            }
            if frame == SPIT_END {
                self.spit = None;
                self.timer = READY;
            } else {
                self.spit = Some(frame + 1);
            }
        } else if !self.following {
            self.timer = READY;
        } else if !submerged {
            self.timer -= 1;
            if self.timer == 0 {
                self.spit = Some(1);
            }
        }
        let target = player.filter(|point| point.distance(self.position) < 700.0 * self.unit);
        self.following = target.is_some();
        if let Some(point) = target {
            let wanted = bearing(self.position, point, self.unit);
            self.yaw = ds_motion::approach_turn(self.yaw, wanted, 0x800);
        }
        shot
    }
}

impl Fire {
    fn advance(&mut self, world: &State, c: &CompiledLevel, player: Option<Vec3>) -> bool {
        self.timer -= 1;
        if self.timer == 0 {
            return false;
        }
        if let Some(point) = player {
            let wanted = bearing(self.position, point, self.unit);
            self.yaw = ds_motion::approach_turn(self.yaw, wanted, 0x180);
        }
        let along = heading(self.yaw);
        let step = 10.0 * self.unit;
        let wall_from = self.position + Vec3::Y * (50.0 * self.unit);
        let wall_reach = step + 50.0 * self.unit;
        if world.ray_distance(c, wall_from, along, wall_reach) < wall_reach {
            return false;
        }

        self.rise = (self.rise - 0x400).max(-0x5000);
        let mut next = self.position + along * step;
        next.y += self.rise as f32 * self.unit / FIXED;
        let probe = Vec3::new(next.x, self.position.y + 30.0 * self.unit, next.z);
        let depth = 80.0 * self.unit;
        let floor = world.ray_distance(c, probe, Vec3::NEG_Y, depth);
        if self.grounded && floor >= depth {
            // A rolling fire keeps its old position at an edge it cannot follow.
            self.rise = -0x8000;
            return true;
        }
        self.grounded = floor < depth && next.y <= probe.y - floor;
        if self.grounded {
            next.y = probe.y - floor;
            self.rise = -0x8000;
        }
        self.position = next;
        true
    }

    fn touches(&self, world: &State, player: Vec3) -> bool {
        let relative = (player - self.position) / self.unit;
        let height = if world.ds_crouched() { 90.0 } else { 150.0 };
        relative.y < 120.0 && relative.y + height > 0.0 && relative.x.hypot(relative.z) < 95.0
    }
}

impl State {
    #[cold]
    #[inline(never)]
    pub(super) fn advance_ds_flames(&mut self, c: &CompiledLevel) {
        let player = (!self.avatar.vanish()).then(|| self.position - self.up * self.body_radius());
        // Projectiles born on this control make their first movement on the next one.
        let mut fires = std::mem::take(&mut self.ds_fires);
        fires.retain_mut(|fire| {
            if !fire.advance(self, c, player) {
                return false;
            }
            if let Some(point) = player.filter(|&point| fire.touches(self, point)) {
                self.damage(Vec3::new(
                    point.x - fire.position.x,
                    0.0,
                    point.z - fire.position.z,
                ));
                return false;
            }
            true
        });
        for emitter in &mut self.ds_flames {
            if let Some(fire) = emitter.advance(player, c.in_water(emitter.position)) {
                fires.push(fire);
            }
        }
        self.ds_fires = fires;
    }

    pub(super) fn ds_flame_json(&self, c: &CompiledLevel, json: &mut serde_json::Value) {
        let emitters: std::collections::BTreeMap<_, _> = self.ds_flames.iter().map(|emitter| {
            (&c.level.enemies[emitter.enemy].id, serde_json::json!({"yaw": emitter.yaw,
                "timer": emitter.timer, "spit_frame": emitter.spit, "following": emitter.following}))
        }).collect();
        let fires: Vec<_> = self
            .ds_fires
            .iter()
            .map(|fire| {
                serde_json::json!({"position": fire.position,
            "yaw": fire.yaw, "timer": fire.timer, "rise_fixed": fire.rise,
            "grounded": fire.grounded})
            })
            .collect();
        json["ds_flames"] = serde_json::json!(emitters);
        json["ds_fires"] = serde_json::json!(fires);
    }
}
