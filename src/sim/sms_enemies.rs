//! Super Mario Sunshine `THamuKuri` (Strollin' Stu / `HaneHamuKuri`) and
//! `THamuKuriLauncher` / `TLauncher` actors from `doldecomp/sms`:
//! `src/Enemy/hamukuri.cpp` and `src/Enemy/launcher.cpp`, advanced at 30 Hz.
use super::{CompiledLevel, State};
use glam::{EulerRot, Quat, Vec3};

const TAU: f32 = std::f32::consts::TAU;
const PI: f32 = std::f32::consts::PI;

// `THamuKuriSaveLoadParams` & `THaneHamuKuriSaveLoadParams` (`hamukuri.cpp:114-143`)
const HAMU_SEARCH_DIST: f32 = 800.0;
const HAMU_PATROL_SPEED: f32 = 3.5;
const HAMU_CHASE_SPEED: f32 = 6.5;
const HAMU_TURN_RATE: f32 = 0.09;
const HAMU_GRAVITY: f32 = 0.25;
const HAMU_WATER_COEFF: f32 = 6.0;
const HAMU_FIRST_VY: f32 = 5.0;
const HAMU_JITABATA_FRAMES: u32 = 200;
const HAMU_RADIUS: f32 = 55.0;
const HAMU_HEIGHT: f32 = 90.0;
const HANE_FLY_HEIGHT: f32 = 100.0;
const HANE_FLY_AMP: f32 = 50.0;
const HANE_FLY_FREQ: f32 = 100.0;

// `TLauncher` / `TCommonLauncher` (`launcher.cpp:32-64, 161-252`)
const LAUNCHER_DAMAGE_RADIUS: f32 = 100.0;
const LAUNCHER_DAMAGE_HEIGHT: f32 = 100.0;
const LAUNCHER_HIT_COOLDOWN: u32 = 12;

fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

fn turn_toward(current: f32, target: f32, max_step: f32) -> f32 {
    let diff = wrap_angle(target - current);
    wrap_angle(current + diff.clamp(-max_step, max_step))
}

fn forward_xz(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}

fn ray_hits_cylinder(origin: Vec3, end: Vec3, center: Vec3, radius: f32, height: f32) -> bool {
    let seg = end - origin;
    let len_sq = seg.length_squared();
    if len_sq < 1e-8 {
        return false;
    }
    let mid_y = center.y + height * 0.5;
    let target = Vec3::new(center.x, mid_y, center.z);
    let t = ((target - origin).dot(seg) / len_sq).clamp(0.0, 1.0);
    let closest = origin + seg * t;
    let dx = closest.x - center.x;
    let dz = closest.z - center.z;
    dx.hypot(dz) <= radius && closest.y >= center.y - 0.15 && closest.y <= center.y + height + 0.15
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HamuState {
    Patrol,
    Chase,
    Flipped,
    Dead,
}

#[derive(Clone, Copy)]
pub(super) struct SmsHamuKuri {
    /// Index into `level.enemies` if authored, or `None` if spawned by a `SmsLauncher`.
    pub enemy: Option<usize>,
    /// Optional parent launcher index for active-child counting.
    pub launcher: Option<usize>,
    home: Vec3,
    pub position: Vec3,
    velocity: Vec3,
    unit: f32,
    yaw: f32,
    winged: bool,
    state: HamuState,
    timer: u32,
    phase: f32,
}

#[derive(Clone, Copy)]
pub(super) struct SmsLauncher {
    pub enemy: usize,
    pub position: Vec3,
    rotation: Quat,
    unit: f32,
    period: u32,
    cooldown: u32,
    max_active: u32,
    pub hp: u32,
    hit_cooldown: u32,
    pub spawned_total: u32,
}

pub(super) fn all_hamukuris(c: &CompiledLevel) -> Vec<SmsHamuKuri> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_hamukuri.as_ref()?;
            Some(SmsHamuKuri {
                enemy: Some(enemy),
                launcher: None,
                home: item.position,
                position: item.position,
                velocity: Vec3::ZERO,
                unit: spec.unit_scale,
                yaw: spec.yaw,
                winged: spec.winged,
                state: HamuState::Patrol,
                timer: 0,
                phase: 0.0,
            })
        })
        .collect()
}

pub(super) fn all_launchers(c: &CompiledLevel) -> Vec<SmsLauncher> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_launcher.as_ref()?;
            let rot = Quat::from_euler(
                EulerRot::ZXY,
                spec.rotation[2],
                spec.rotation[0],
                spec.rotation[1],
            );
            Some(SmsLauncher {
                enemy,
                position: item.position,
                rotation: rot,
                unit: spec.unit_scale,
                period: spec.launch_period,
                cooldown: spec.launch_period,
                max_active: spec.max_active,
                hp: item.health.max(1),
                hit_cooldown: 0,
                spawned_total: 0,
            })
        })
        .collect()
}

impl SmsHamuKuri {
    pub fn alive(&self) -> bool {
        self.state != HamuState::Dead
    }

    fn state_name(&self) -> &'static str {
        match self.state {
            HamuState::Patrol => "patrol",
            HamuState::Chase => "chase",
            HamuState::Flipped => "flipped",
            HamuState::Dead => "dead",
        }
    }
}

impl State {
    pub(super) fn advance_sms_enemies(&mut self, c: &CompiledLevel) {
        let mario_feet = self.position - self.up * self.body_radius();
        let spraying = self.spraying;
        let spray_origin = self.spray_origin;
        let spray_end = self.spray_end;
        let spray_dir = (spray_end - spray_origin).normalize_or_zero();

        // 1. Advance `THamuKuriLauncher` / `TLauncher` (`launcher.cpp` + `hamukuri.cpp:74-112`)
        let mut launchers = std::mem::take(&mut self.sms_launchers);
        let mut hamus = std::mem::take(&mut self.sms_hamukuris);

        for (li, launcher) in launchers.iter_mut().enumerate() {
            if launcher.hp == 0 {
                continue;
            }
            if launcher.hit_cooldown > 0 {
                launcher.hit_cooldown -= 1;
            } else if spraying
                && ray_hits_cylinder(
                    spray_origin,
                    spray_end,
                    launcher.position,
                    LAUNCHER_DAMAGE_RADIUS * launcher.unit,
                    LAUNCHER_DAMAGE_HEIGHT * launcher.unit,
                )
            {
                launcher.hp = launcher.hp.saturating_sub(1);
                launcher.hit_cooldown = LAUNCHER_HIT_COOLDOWN;
                if launcher.hp == 0 {
                    if launcher.enemy < self.enemy_health.len() {
                        self.enemy_health[launcher.enemy] = 0;
                    }
                    continue;
                }
            }

            if launcher.cooldown > 0 {
                launcher.cooldown -= 1;
            }
            if launcher.cooldown == 0 {
                launcher.cooldown = launcher.period;
                let active_children = hamus
                    .iter()
                    .filter(|h| h.alive() && h.launcher == Some(li))
                    .count() as u32;
                if active_children < launcher.max_active {
                    // `THamuKuriLauncher::stateLaunch`: local velocity `(0, 4, 4)` in source units/frame
                    let launch_v = launcher.rotation * Vec3::new(0.0, 4.0, 4.0);
                    let yaw = launch_v.x.atan2(launch_v.z);
                    hamus.push(SmsHamuKuri {
                        enemy: None,
                        launcher: Some(li),
                        home: launcher.position,
                        position: launcher.position + Vec3::Y * (50.0 * launcher.unit),
                        velocity: launch_v,
                        unit: launcher.unit,
                        yaw,
                        winged: false,
                        state: HamuState::Patrol,
                        timer: 0,
                        phase: 0.0,
                    });
                    launcher.spawned_total += 1;
                }
            }
        }

        // 2. Advance `THamuKuri` / `THaneHamuKuri`
        let mut hurt_mario = false;
        let mut bounce_mario = false;
        for h in &mut hamus {
            if !h.alive() {
                continue;
            }
            h.phase += 1.0;

            // FLUDD water hit flips the Strollin' Stu (`Jitabata` state, 200 frames).
            if spraying
                && ray_hits_cylinder(
                    spray_origin,
                    spray_end,
                    h.position,
                    HAMU_RADIUS * h.unit * 1.35,
                    HAMU_HEIGHT * h.unit * 1.25,
                )
            {
                h.state = HamuState::Flipped;
                h.timer = HAMU_JITABATA_FRAMES;
                let push = Vec3::new(spray_dir.x, 0.0, spray_dir.z).normalize_or_zero();
                h.velocity.x = push.x * HAMU_WATER_COEFF;
                h.velocity.z = push.z * HAMU_WATER_COEFF;
                h.velocity.y = h.velocity.y.max(HAMU_FIRST_VY);
            }

            let to_mario = mario_feet - h.position;
            let dist_units = to_mario.length() / h.unit;
            let yaw_to_mario = to_mario.x.atan2(to_mario.z);

            match h.state {
                HamuState::Patrol => {
                    if dist_units < HAMU_SEARCH_DIST {
                        h.state = HamuState::Chase;
                    } else {
                        let to_home = h.home - h.position;
                        if to_home.x.hypot(to_home.z) / h.unit > 300.0 {
                            h.yaw = turn_toward(h.yaw, to_home.x.atan2(to_home.z), HAMU_TURN_RATE);
                        } else {
                            h.yaw = wrap_angle(h.yaw + 0.02);
                        }
                        let dir = forward_xz(h.yaw);
                        h.velocity.x = h.velocity.x * 0.8 + dir.x * HAMU_PATROL_SPEED * 0.2;
                        h.velocity.z = h.velocity.z * 0.8 + dir.z * HAMU_PATROL_SPEED * 0.2;
                    }
                }
                HamuState::Chase => {
                    if dist_units > HAMU_SEARCH_DIST * 1.35 {
                        h.state = HamuState::Patrol;
                    } else {
                        h.yaw = turn_toward(h.yaw, yaw_to_mario, HAMU_TURN_RATE * 1.4);
                        let dir = forward_xz(h.yaw);
                        h.velocity.x = h.velocity.x * 0.75 + dir.x * HAMU_CHASE_SPEED * 0.25;
                        h.velocity.z = h.velocity.z * 0.75 + dir.z * HAMU_CHASE_SPEED * 0.25;
                    }
                }
                HamuState::Flipped => {
                    h.velocity.x *= 0.90;
                    h.velocity.z *= 0.90;
                    if h.timer > 0 {
                        h.timer -= 1;
                    } else {
                        h.state = HamuState::Patrol;
                    }
                }
                HamuState::Dead => continue,
            }

            // Integrate motion + wall/floor collision
            let step_xz = Vec3::new(h.velocity.x, 0.0, h.velocity.z) * h.unit;
            let step_len = step_xz.length();
            if step_len > 1e-5 {
                let dir = step_xz / step_len;
                let reach = step_len + HAMU_RADIUS * h.unit;
                if self.ray_distance(c, h.position + Vec3::Y * (40.0 * h.unit), dir, reach) < reach
                {
                    h.yaw = wrap_angle(h.yaw + PI * 0.75);
                    h.velocity.x = -h.velocity.x * 0.5;
                    h.velocity.z = -h.velocity.z * 0.5;
                } else {
                    h.position += step_xz;
                }
            }

            if h.winged && h.state != HamuState::Flipped {
                let bob = (h.phase * TAU / HANE_FLY_FREQ).sin() * HANE_FLY_AMP;
                h.position.y = h.home.y + (HANE_FLY_HEIGHT + bob) * h.unit;
                h.velocity.y = 0.0;
            } else {
                h.velocity.y = (h.velocity.y - HAMU_GRAVITY).max(-20.0);
                let next_y = h.position.y + h.velocity.y * h.unit;
                let probe = Vec3::new(h.position.x, h.position.y + 80.0 * h.unit, h.position.z);
                let reach = 240.0 * h.unit;
                let floor_dist = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
                if floor_dist < reach && next_y <= probe.y - floor_dist + 1e-3 {
                    h.position.y = probe.y - floor_dist;
                    h.velocity.y = 0.0;
                } else {
                    h.position.y = next_y;
                }
            }

            if h.position.y < c.level.bounds.min.y {
                h.state = HamuState::Dead;
                if let Some(ei) = h.enemy {
                    if ei < self.enemy_health.len() {
                        self.enemy_health[ei] = 0;
                    }
                }
                continue;
            }

            // Mario contact: stomp from above or kick while flipped defeats it; upright side hit hurts Mario.
            let rel = (mario_feet - h.position) / h.unit;
            let horiz = rel.x.hypot(rel.z);
            if horiz < HAMU_RADIUS + 40.0 && rel.y < HAMU_HEIGHT + 25.0 && rel.y > -80.0 {
                let falling_on_top = rel.y >= HAMU_HEIGHT * 0.45 && self.velocity.y <= 0.5;
                if h.state == HamuState::Flipped || falling_on_top {
                    h.state = HamuState::Dead;
                    if let Some(ei) = h.enemy {
                        if ei < self.enemy_health.len() {
                            self.enemy_health[ei] = 0;
                        }
                    }
                    if falling_on_top {
                        bounce_mario = true;
                    }
                } else {
                    hurt_mario = true;
                }
            }
        }

        // Prune dead spawned (non-level-authored) Strollin' Stus
        hamus.retain(|h| h.enemy.is_some() || h.alive());
        self.sms_launchers = launchers;
        self.sms_hamukuris = hamus;

        if bounce_mario {
            self.velocity.y = self.velocity.y.max(8.0);
            self.grounded = false;
        }
        if hurt_mario && self.invulnerable <= 0.0 {
            self.health = self.health.saturating_sub(1);
            self.invulnerable = 1.5;
            if self.health == 0 {
                self.terminated = true;
            }
        }
    }

    pub(super) fn sms_enemies_json(&self, c: &CompiledLevel, json: &mut serde_json::Value) {
        if !self.sms_hamukuris.is_empty() {
            let list: Vec<_> = self
                .sms_hamukuris
                .iter()
                .map(|h| {
                    serde_json::json!({
                        "id": h.enemy.map(|i| c.level.enemies[i].id.as_str()),
                        "launcher": h.launcher,
                        "position": h.position.to_array(),
                        "state": h.state_name(),
                        "alive": h.alive(),
                        "winged": h.winged,
                        "timer": h.timer,
                    })
                })
                .collect();
            json["sms_hamukuris"] = serde_json::json!(list);
        }
        if !self.sms_launchers.is_empty() {
            let map: std::collections::BTreeMap<_, _> = self
                .sms_launchers
                .iter()
                .map(|l| {
                    (
                        c.level.enemies[l.enemy].id.as_str(),
                        serde_json::json!({
                            "position": l.position.to_array(),
                            "hp": l.hp,
                            "cooldown": l.cooldown,
                            "spawned_total": l.spawned_total,
                        }),
                    )
                })
                .collect();
            json["sms_launchers"] = serde_json::json!(map);
        }
    }
}
