//! Reusable DS enemy tags and their timed Bob-ombs.
use super::{ds_motion, CompiledLevel, State};
use crate::level::DsEnemySpawner;
use glam::Vec3;

const FUSE: u16 = 150;

#[derive(Clone)]
pub(super) struct Spawner {
    pub index: usize,
    hold: u16,
    contact: bool,
    spawned: u32,
    detonated: u32,
    pub bombs: Vec<Bomb>,
}

#[derive(Clone, Copy)]
pub(super) struct Bomb {
    pub position: Vec3,
    yaw: i32,
    speed: u8,
    rise: i32,
    fuse: u16,
}

pub(super) fn all(c: &CompiledLevel) -> Vec<Spawner> {
    c.level
        .ds_enemy_spawners
        .iter()
        .enumerate()
        .filter(|(_, spec)| spec.variants.is_empty() || spec.variants.contains(&c.variant))
        .map(|(index, _)| Spawner {
            index,
            hold: 0,
            contact: false,
            spawned: 0,
            detonated: 0,
            bombs: Vec::new(),
        })
        .collect()
}

impl Bomb {
    fn new(spec: &DsEnemySpawner) -> Self {
        Self {
            position: spec.position,
            yaw: spec.yaw.into(),
            speed: 5,
            rise: 0,
            fuse: FUSE,
        }
    }

    fn walk(&mut self, world: &State, c: &CompiledLevel, player: Vec3, unit: f32) {
        let wanted = ds_motion::bearing_to(player - self.position, unit);
        // At exactly half a turn the Bob-omb turns clockwise.
        self.yaw = if (wanted - self.yaw) as i16 == i16::MIN {
            i32::from((self.yaw + 0x800) as i16)
        } else {
            ds_motion::approach_turn(self.yaw, wanted, 0x800)
        };
        self.speed = (self.speed + 1).min(16);
        self.rise = (self.rise - 0x2000).max(-0x37000);
        let direction = ds_motion::fixed_heading(self.yaw);
        let travel = f32::from(self.speed) * unit;
        let shoulder = self.position + Vec3::Y * (60.0 * unit);
        let wall_reach = travel + 60.0 * unit;
        let mut next = self.position;
        if world.ray_distance(c, shoulder, direction, wall_reach) >= wall_reach {
            next += direction * travel;
        }
        next.y += self.rise as f32 * unit / 4096.0;
        let probe = Vec3::new(next.x, self.position.y + 60.0 * unit, next.z);
        let depth = 120.0 * unit;
        let found = world.ray_distance(c, probe, Vec3::NEG_Y, depth);
        if found < depth && next.y <= probe.y - found {
            next.y = probe.y - found;
            self.rise = -0x8000;
        }
        self.position = next;
    }

    fn blast_touches(&self, player: Vec3, player_height: f32, unit: f32) -> bool {
        let offset = (player - self.position) / unit;
        offset.y < 140.0 && offset.y + player_height > 0.0 && offset.x.hypot(offset.z) < 145.0
    }
}

impl State {
    #[cold]
    #[inline(never)]
    pub(super) fn advance_ds_enemy_spawners(&mut self, c: &CompiledLevel) {
        let player = self.position - self.up * self.body_radius();
        let height = if self.ds_crouched() { 90.0 } else { 150.0 };
        let mut spawners = std::mem::take(&mut self.ds_enemy_spawners);
        for gate in &mut spawners {
            let spec = &c.level.ds_enemy_spawners[gate.index];
            gate.bombs.retain_mut(|bomb| {
                bomb.fuse -= 1;
                if bomb.fuse == 1 {
                    if bomb.blast_touches(player, height, spec.unit_scale) {
                        self.damage(player - bomb.position);
                    }
                    gate.detonated += 1;
                    return false;
                }
                bomb.walk(self, c, player, spec.unit_scale);
                true
            });

            // A latched tag's collider is disabled until its timer reaches zero.
            if gate.hold > 0 {
                gate.hold -= 1;
            } else if gate.contact {
                gate.hold = spec.hold_controls;
                gate.spawned += 1;
                gate.bombs.push(Bomb::new(spec));
            }
            let offset = player - spec.tag_position;
            gate.contact = gate.hold == 0
                && offset.y < spec.tag_height
                && offset.y + height * spec.unit_scale > 0.0
                && offset.x.hypot(offset.z) < spec.tag_radius + 40.0 * spec.unit_scale;
        }
        self.ds_enemy_spawners = spawners;
    }

    pub(super) fn ds_enemy_spawner_json(&self, c: &CompiledLevel, json: &mut serde_json::Value) {
        let gates: std::collections::BTreeMap<_, _> = self
            .ds_enemy_spawners
            .iter()
            .map(|gate| {
                let spec = &c.level.ds_enemy_spawners[gate.index];
                let bombs: Vec<_> = gate
                    .bombs
                    .iter()
                    .map(|bomb| {
                        serde_json::json!({"position": bomb.position,
                "yaw": bomb.yaw, "speed": bomb.speed, "rise_fixed": bomb.rise, "fuse": bomb.fuse})
                    })
                    .collect();
                (
                    &spec.id,
                    serde_json::json!({"hold": gate.hold, "spawned": gate.spawned,
                                          "detonated": gate.detonated, "bombs": bombs}),
                )
            })
            .collect();
        json["ds_enemy_spawners"] = serde_json::json!(gates);
    }
}
