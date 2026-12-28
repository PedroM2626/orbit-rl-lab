//! Super Mario 64 Lethal Lava Land volcano enemies, advanced at 30 Hz:
//! `bhvSmallBully` (`bully.inc.c`) and `bhvBouncingFireball` / `bhvBouncingFireballFlame`
//! (`bouncing_fireball.inc.c`, `behavior_data.c`).
//!
//! All constants come directly from `local_assets/sm64_source` in SM64 units (100 units = 1 m
//! at `unit_scale = 0.01`). Contact with a bully pushes Mario back without health loss
//! (`INTERACT_BULLY`); contact with a bouncing fireball flame applies reference flame damage
//! (`ACT_BURNING_*` is not ported).
use super::{CompiledLevel, State};
use glam::Vec3;

const TAU: f32 = std::f32::consts::TAU;
const PI: f32 = std::f32::consts::PI;

// `sSmallBullyHitbox` and `bhv_small_bully_init` / `bully.inc.c`.
const BULLY_RADIUS: f32 = 73.0;
const BULLY_HEIGHT: f32 = 123.0;
const BULLY_GRAVITY: f32 = 4.0;
const BULLY_FRICTION: f32 = 0.91;
const BULLY_PATROL_SPEED: f32 = 5.0;
const BULLY_CHASE_TURN_SPEED: f32 = 3.0;
const BULLY_CHASE_RUN_SPEED: f32 = 20.0;
const BULLY_CHASE_TURN_RATE: f32 = 0x1000 as f32 * TAU / 65536.0;
const BULLY_KB_TURN_RATE: f32 = 0x500 as f32 * TAU / 65536.0;
const BULLY_WAKE_RADIUS: f32 = 800.0;
const BULLY_HOME_RADIUS: f32 = 1000.0;
const BULLY_BACKUP_FRAMES: u32 = 15;
const BULLY_KB_SPEED: f32 = 36.0;
const BULLY_KB_RECOVER_FRAMES: u32 = 18;
const MARIO_RADIUS: f32 = 37.0;
const MARIO_HEIGHT: f32 = 160.0;

// `bully_spawn_coin` (`bully.inc.c`) & `bhvMovingYellowCoin` (`moving_coin.inc.c`).
const COIN_SPAWN_OFFSET_Y: f32 = 310.0;
const COIN_SPAWN_FWD: f32 = 10.0;
const COIN_SPAWN_VY: f32 = 100.0;
const COIN_GRAVITY: f32 = 3.0;
const COIN_BOUNCE: f32 = 0.5;
const COIN_RADIUS: f32 = 100.0;
const COIN_HEIGHT: f32 = 64.0;
const COIN_INTANGIBLE_FRAMES: u32 = 10;
const COIN_LIFETIME_FRAMES: u32 = 360;

// `bhvBouncingFireball` and `bhvBouncingFireballFlame` (`bouncing_fireball.inc.c`, `behavior_data.c`).
const FIREBALL_WAKE_RADIUS: f32 = 2000.0;
const FIREBALL_SPAWN_FRAMES: u32 = 10;
const FIREBALL_MIN_WAIT: u32 = 100;
const FIREBALL_RAND_WAIT: u32 = 100;
const FIREBALL_RADIUS: f32 = 50.0;
const FIREBALL_HEIGHT: f32 = 25.0;
const FIREBALL_DOWN_OFFSET: f32 = 25.0;
const FIREBALL_GRAVITY: f32 = 4.0;
const FIREBALL_BOUNCE: f32 = 0.70;
const FIREBALL_POP_VY: f32 = 30.0;
const FIREBALL_LAUNCH_VY: f32 = 50.0;
const FIREBALL_LAUNCH_FWD: f32 = 30.0;

fn wrap_angle(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= TAU;
    }
    while angle < -PI {
        angle += TAU;
    }
    angle
}

fn turn_toward(current: f32, target: f32, max_step: f32) -> f32 {
    let diff = wrap_angle(target - current);
    wrap_angle(current + diff.clamp(-max_step, max_step))
}

fn forward_xz(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BullyAction {
    Patrol,
    Chase,
    Knockback,
    BackUp,
    Dead,
}

#[derive(Clone, Copy)]
pub(super) struct SmallBully {
    pub enemy: usize,
    home: Vec3,
    pub position: Vec3,
    unit: f32,
    face_yaw: f32,
    move_yaw: f32,
    collision_yaw: f32,
    forward_vel: f32,
    vel_y: f32,
    action: BullyAction,
    timer: u32,
    kb_timer: u32,
    bump_cooldown: u8,
}

#[derive(Clone, Copy)]
pub(super) struct FireballSpawner {
    position: Vec3,
    yaw: f32,
    unit: f32,
    action: u8,
    timer: u32,
    wait_extra: u32,
}

#[derive(Clone, Copy)]
pub(super) struct BouncingFlame {
    pub position: Vec3,
    yaw: f32,
    unit: f32,
    action: u8,
    timer: u32,
    forward_vel: f32,
    vel_y: f32,
}

#[derive(Clone, Copy)]
pub(super) struct MovingYellowCoin {
    pub position: Vec3,
    yaw: f32,
    unit: f32,
    timer: u32,
    forward_vel: f32,
    vel_y: f32,
}

pub(super) fn all_bullies(c: &CompiledLevel) -> Vec<SmallBully> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sm64_bully.as_ref()?;
            Some(SmallBully {
                enemy,
                home: item.position,
                position: item.position,
                unit: spec.unit_scale,
                face_yaw: spec.yaw,
                move_yaw: spec.yaw,
                collision_yaw: spec.yaw,
                forward_vel: BULLY_PATROL_SPEED,
                vel_y: 0.0,
                action: BullyAction::Patrol,
                timer: 0,
                kb_timer: 0,
                bump_cooldown: 0,
            })
        })
        .collect()
}

pub(super) fn all_fireball_spawners(c: &CompiledLevel) -> Vec<FireballSpawner> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sm64_bouncing_fireball.as_ref()?;
            Some(FireballSpawner {
                position: item.position,
                yaw: spec.yaw,
                unit: spec.unit_scale,
                action: 0,
                timer: 0,
                wait_extra: 0,
            })
        })
        .collect()
}

impl SmallBully {
    fn alive(&self) -> bool {
        self.action != BullyAction::Dead
    }

    fn action_name(&self) -> &'static str {
        match self.action {
            BullyAction::Patrol => "patrol",
            BullyAction::Chase => "chase",
            BullyAction::Knockback => "knockback",
            BullyAction::BackUp => "back_up",
            BullyAction::Dead => "dead",
        }
    }

    fn touches_mario(&self, mario_feet: Vec3) -> bool {
        if !self.alive() {
            return false;
        }
        let d = (mario_feet - self.position) / self.unit;
        let horiz = d.x.hypot(d.z);
        horiz < BULLY_RADIUS + MARIO_RADIUS && d.y < BULLY_HEIGHT && d.y + MARIO_HEIGHT > 0.0
    }
}

impl State {
    #[inline(never)]
    pub(super) fn advance_sm64_enemies(&mut self, c: &CompiledLevel) {
        let mario_feet = self.position - self.up * self.body_radius();
        let mut bullies = std::mem::take(&mut self.sm64_bullies);
        for bully in &mut bullies {
            if !bully.alive() {
                continue;
            }
            if bully.bump_cooldown > 0 {
                bully.bump_cooldown -= 1;
            }
            let prev_x = bully.position.x;
            let prev_z = bully.position.z;

            // `bully_check_mario_collision` (`INTERACT_BULLY`)
            if bully.bump_cooldown == 0 && bully.touches_mario(mario_feet) {
                let away_from_mario = bully.position - mario_feet;
                let push_yaw = if away_from_mario.x.hypot(away_from_mario.z) > 1e-4 {
                    away_from_mario.x.atan2(away_from_mario.z)
                } else {
                    self.facing.x.atan2(self.facing.z)
                };
                bully.action = BullyAction::Knockback;
                bully.timer = 0;
                bully.kb_timer = 0;
                bully.move_yaw = push_yaw;
                bully.collision_yaw = push_yaw;
                bully.forward_vel = BULLY_KB_SPEED;
                bully.bump_cooldown = 10;

                // Push Mario back horizontally without losing health (`INTERACT_BULLY`).
                let mario_away = -forward_xz(push_yaw);
                if !self.n64_struck(mario_away, 0) {
                    let vert = self.up * self.velocity.dot(self.up);
                    self.velocity = mario_away * 6.0 + vert;
                }
            }

            let home_dist_mario = Vec3::new(
                mario_feet.x - bully.home.x,
                mario_feet.y - bully.position.y,
                mario_feet.z - bully.home.z,
            )
            .length()
                / bully.unit;
            let yaw_to_mario =
                (mario_feet.x - bully.position.x).atan2(mario_feet.z - bully.position.z);

            let before = bully.action;
            match bully.action {
                BullyAction::Patrol => {
                    bully.forward_vel = BULLY_PATROL_SPEED;
                    if home_dist_mario < BULLY_WAKE_RADIUS {
                        bully.action = BullyAction::Chase;
                    } else {
                        let home_offset = bully.home - bully.position;
                        if home_offset.x.hypot(home_offset.z) / bully.unit > 200.0 {
                            let home_yaw = home_offset.x.atan2(home_offset.z);
                            bully.face_yaw =
                                turn_toward(bully.face_yaw, home_yaw, BULLY_KB_TURN_RATE);
                            bully.move_yaw = bully.face_yaw;
                        }
                    }
                }
                BullyAction::Chase => {
                    if bully.timer < 10 {
                        bully.forward_vel = BULLY_CHASE_TURN_SPEED;
                        bully.face_yaw =
                            turn_toward(bully.face_yaw, yaw_to_mario, BULLY_CHASE_TURN_RATE);
                        bully.move_yaw = bully.face_yaw;
                    } else {
                        bully.forward_vel = BULLY_CHASE_RUN_SPEED;
                        if bully.timer > 30 {
                            bully.timer = 0;
                        }
                    }
                    if home_dist_mario >= BULLY_HOME_RADIUS {
                        bully.action = BullyAction::Patrol;
                    }
                }
                BullyAction::Knockback => {
                    bully.forward_vel *= BULLY_FRICTION;
                    if bully.forward_vel < 10.0 && bully.vel_y.abs() < 1e-3 {
                        bully.forward_vel = 1.0;
                        bully.kb_timer += 1;
                        bully.face_yaw =
                            turn_toward(bully.face_yaw, yaw_to_mario, BULLY_KB_TURN_RATE);
                        bully.move_yaw = bully.face_yaw;
                    }
                    if bully.kb_timer >= BULLY_KB_RECOVER_FRAMES {
                        bully.action = BullyAction::Chase;
                        bully.kb_timer = 0;
                    }
                }
                BullyAction::BackUp => {
                    if bully.timer == 0 {
                        bully.move_yaw = wrap_angle(bully.face_yaw + PI);
                    }
                    bully.forward_vel = BULLY_PATROL_SPEED;
                    if bully.timer >= BULLY_BACKUP_FRAMES {
                        bully.move_yaw = bully.face_yaw;
                        bully.action = BullyAction::Patrol;
                    }
                }
                BullyAction::Dead => continue,
            }
            bully.timer = if bully.action == before {
                bully.timer.saturating_add(1)
            } else {
                0
            };

            // `bully_step` (`object_step` + `bully_backup_check` + `obj_check_floor_death`)
            let step_dir = forward_xz(bully.move_yaw);
            let step_dist = bully.forward_vel * bully.unit;
            let wall_origin = bully.position + Vec3::Y * (50.0 * bully.unit);
            let wall_reach = step_dist + BULLY_RADIUS * bully.unit;
            let hit_wall = step_dist > 1e-5
                && self.ray_distance(c, wall_origin, step_dir, wall_reach) < wall_reach;

            if hit_wall {
                if bully.action != BullyAction::Knockback {
                    bully.position.x = prev_x;
                    bully.position.z = prev_z;
                    bully.action = BullyAction::BackUp;
                    bully.timer = 0;
                } else {
                    bully.forward_vel = 0.0;
                }
            } else {
                bully.position += step_dir * step_dist;
            }

            let probe = bully.position + Vec3::Y * (80.0 * bully.unit);
            let reach = 200.0 * bully.unit;
            let floor_dist = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
            let has_floor = floor_dist < reach;
            let floor_y = probe.y - floor_dist;

            if has_floor && bully.position.y + bully.vel_y * bully.unit <= floor_y + 1e-3 {
                bully.position.y = floor_y;
                bully.vel_y = 0.0;
                if self.floor_burns(c, probe, reach) {
                    bully.action = BullyAction::Dead;
                    if bully.enemy < self.enemy_health.len() {
                        self.enemy_health[bully.enemy] = 0;
                    }
                    // `bully_spawn_coin` (`bully.inc.c`): yellow coin spurts back toward Mario.
                    let jitter = self.ttc_rng.linear(0, 1024) as f32 * TAU / 65536.0;
                    self.sm64_coins.push(MovingYellowCoin {
                        position: bully.position + Vec3::Y * (COIN_SPAWN_OFFSET_Y * bully.unit),
                        yaw: wrap_angle(bully.collision_yaw + PI + jitter),
                        unit: bully.unit,
                        timer: 0,
                        forward_vel: COIN_SPAWN_FWD,
                        vel_y: COIN_SPAWN_VY,
                    });
                    continue;
                }
            } else {
                // Edge / drop check: non-knockback bully backs up from edges/lava drops.
                let over_lava = self.floor_burns(c, probe, 40.0);
                if (!has_floor || floor_y < bully.position.y - 40.0 * bully.unit || over_lava)
                    && bully.action != BullyAction::Knockback
                {
                    bully.position.x = prev_x;
                    bully.position.z = prev_z;
                    bully.action = BullyAction::BackUp;
                    bully.timer = 0;
                } else {
                    bully.vel_y = (bully.vel_y - BULLY_GRAVITY).max(-75.0);
                    bully.position.y += bully.vel_y * bully.unit;
                    if bully.position.y < c.level.bounds.min.y {
                        bully.action = BullyAction::Dead;
                        if bully.enemy < self.enemy_health.len() {
                            self.enemy_health[bully.enemy] = 0;
                        }
                    }
                }
            }
        }
        self.sm64_bullies = bullies;

        // `bhv_bouncing_fireball_loop`
        let mut spawners = std::mem::take(&mut self.sm64_fireball_spawners);
        let mut flames = std::mem::take(&mut self.sm64_fireballs);
        for spawner in &mut spawners {
            let before = spawner.action;
            match spawner.action {
                0 => {
                    if mario_feet.distance(spawner.position) / spawner.unit < FIREBALL_WAKE_RADIUS {
                        spawner.action = 1;
                    }
                }
                1 => {
                    if spawner.timer == 0 {
                        flames.push(BouncingFlame {
                            position: spawner.position,
                            yaw: spawner.yaw,
                            unit: spawner.unit,
                            action: 0,
                            timer: 0,
                            forward_vel: 0.0,
                            vel_y: 0.0,
                        });
                    }
                    if spawner.timer > FIREBALL_SPAWN_FRAMES {
                        spawner.action = 2;
                    }
                }
                _ => {
                    if spawner.timer == 0 {
                        spawner.wait_extra = self.ttc_rng.linear(0, FIREBALL_RAND_WAIT);
                    }
                    if spawner.timer > FIREBALL_MIN_WAIT + spawner.wait_extra {
                        spawner.action = 0;
                    }
                }
            }
            spawner.timer = if spawner.action == before {
                spawner.timer.saturating_add(1)
            } else {
                0
            };
        }

        // `bhv_bouncing_fireball_flame_loop`
        let mut hit_normal = None;
        flames.retain_mut(|flame| {
            let before = flame.action;
            let step_dir = forward_xz(flame.yaw);
            match flame.action {
                0 => {
                    if flame.timer == 0 {
                        flame.vel_y = FIREBALL_POP_VY;
                        flame.forward_vel = 0.0;
                    }
                }
                _ => {
                    if flame.timer == 0 {
                        flame.vel_y = FIREBALL_LAUNCH_VY;
                        flame.forward_vel = FIREBALL_LAUNCH_FWD;
                    }
                }
            }

            let step_dist = flame.forward_vel * flame.unit;
            if step_dist > 1e-5 {
                let wall_reach = step_dist + 30.0 * flame.unit;
                if self.ray_distance(
                    c,
                    flame.position + Vec3::Y * (25.0 * flame.unit),
                    step_dir,
                    wall_reach,
                ) < wall_reach
                {
                    return false;
                }
            }

            flame.vel_y = (flame.vel_y - FIREBALL_GRAVITY).max(-75.0);
            let next_pos =
                flame.position + step_dir * step_dist + Vec3::Y * (flame.vel_y * flame.unit);
            let probe = Vec3::new(next_pos.x, flame.position.y + 40.0 * flame.unit, next_pos.z);
            let reach = (40.0 + 120.0) * flame.unit;
            let floor_dist = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
            let landed = floor_dist < reach && next_pos.y <= probe.y - floor_dist;

            if landed {
                flame.position = Vec3::new(next_pos.x, probe.y - floor_dist, next_pos.z);
                if flame.action == 0 {
                    flame.action = 1;
                    flame.vel_y = 0.0;
                } else {
                    if flame.timer > 100 {
                        return false;
                    }
                    flame.vel_y = (-flame.vel_y * FIREBALL_BOUNCE).max(0.0);
                }
            } else {
                flame.position = next_pos;
            }

            flame.timer = if flame.action == before {
                flame.timer.saturating_add(1)
            } else {
                0
            };
            if flame.timer > 300 || flame.position.y < c.level.bounds.min.y {
                return false;
            }

            // `INTERACT_FLAME`: hitbox radius 50, height 25, downOffset 25.
            if hit_normal.is_none() {
                let d = (mario_feet - flame.position) / flame.unit;
                let horiz = d.x.hypot(d.z);
                let flame_bottom = -FIREBALL_DOWN_OFFSET;
                let flame_top = flame_bottom + FIREBALL_HEIGHT;
                if horiz < FIREBALL_RADIUS + MARIO_RADIUS
                    && d.y < flame_top
                    && d.y + MARIO_HEIGHT > flame_bottom
                {
                    let n = Vec3::new(d.x, 0.0, d.z).normalize_or_zero();
                    hit_normal = Some(if n.length_squared() > 0.1 {
                        n
                    } else {
                        -self.facing
                    });
                }
            }
            true
        });

        self.sm64_fireball_spawners = spawners;
        self.sm64_fireballs = flames;
        if let Some(normal) = hit_normal {
            self.flame_damage(c, normal);
        }

        // `bhv_moving_yellow_coin_loop` (`moving_coin.inc.c`)
        let mut coins = std::mem::take(&mut self.sm64_coins);
        let mut collected_count = 0u32;
        coins.retain_mut(|coin| {
            let step_dir = forward_xz(coin.yaw);
            let step_dist = coin.forward_vel * coin.unit;
            if step_dist > 1e-5 {
                let wall_reach = step_dist + 30.0 * coin.unit;
                if self.ray_distance(
                    c,
                    coin.position + Vec3::Y * (32.0 * coin.unit),
                    step_dir,
                    wall_reach,
                ) < wall_reach
                {
                    coin.yaw = wrap_angle(coin.yaw + PI);
                } else {
                    coin.position += step_dir * step_dist;
                }
            }

            coin.vel_y = (coin.vel_y - COIN_GRAVITY).max(-75.0);
            let next_y = coin.position.y + coin.vel_y * coin.unit;
            let probe = Vec3::new(
                coin.position.x,
                coin.position.y + 60.0 * coin.unit,
                coin.position.z,
            );
            let reach = 200.0 * coin.unit;
            let floor_dist = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
            let landed = floor_dist < reach && next_y <= probe.y - floor_dist;
            if landed {
                coin.position.y = probe.y - floor_dist;
                if self.floor_burns(c, probe, reach) {
                    return false;
                }
                if coin.vel_y < -4.0 {
                    coin.vel_y = -coin.vel_y * COIN_BOUNCE;
                } else {
                    coin.vel_y = 0.0;
                    coin.forward_vel *= 0.85;
                }
            } else {
                coin.position.y = next_y;
            }

            coin.timer = coin.timer.saturating_add(1);
            if coin.timer > COIN_LIFETIME_FRAMES || coin.position.y < c.level.bounds.min.y {
                return false;
            }

            if coin.timer >= COIN_INTANGIBLE_FRAMES {
                let d = (mario_feet - coin.position) / coin.unit;
                let horiz = d.x.hypot(d.z);
                if horiz < COIN_RADIUS + MARIO_RADIUS
                    && d.y < COIN_HEIGHT
                    && d.y + MARIO_HEIGHT > 0.0
                {
                    collected_count += 1;
                    return false;
                }
            }
            true
        });
        self.sm64_coins = coins;
        for _ in 0..collected_count {
            self.coins += 1;
            self.recover_hp(1);
        }
    }

    pub(super) fn sm64_enemies_json(&self, c: &CompiledLevel, json: &mut serde_json::Value) {
        if !self.sm64_bullies.is_empty() {
            let map: std::collections::BTreeMap<_, _> = self
                .sm64_bullies
                .iter()
                .map(|b| {
                    (
                        c.level.enemies[b.enemy].id.as_str(),
                        serde_json::json!({
                            "position": b.position.to_array(),
                            "action": b.action_name(),
                            "alive": b.alive(),
                            "timer": b.timer,
                        }),
                    )
                })
                .collect();
            json["sm64_bullies"] = serde_json::json!(map);
        }
        if !self.sm64_fireball_spawners.is_empty() {
            json["sm64_fireballs"] = serde_json::json!(self
                .sm64_fireballs
                .iter()
                .map(|f| serde_json::json!({
                    "position": f.position.to_array(),
                    "action": f.action,
                    "timer": f.timer,
                }))
                .collect::<Vec<_>>());
        }
        if !self.sm64_coins.is_empty() {
            json["sm64_coins"] = serde_json::json!(self
                .sm64_coins
                .iter()
                .map(|c| serde_json::json!({
                    "position": c.position.to_array(),
                    "timer": c.timer,
                }))
                .collect::<Vec<_>>());
        }
    }
}
