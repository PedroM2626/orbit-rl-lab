//! Super Mario Sunshine `THamuKuri` (Strollin' Stu / `HaneHamuKuri`) and
//! `THamuKuriLauncher` / `TLauncher` actors from `doldecomp/sms`:
//! `src/Enemy/hamukuri.cpp` and `src/Enemy/launcher.cpp`, advanced at 30 Hz.
use super::{sun_motion, CompiledLevel, State};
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

// `TSamboHeadSaveLoadParams` (`hanasambo.cpp:1045-1058`)
const SAMBO_APPEAR_DIST: f32 = 800.0;
const SAMBO_HIDE_DIST: f32 = 1000.0;
const SAMBO_MOVE_DIST: f32 = 100.0;
const SAMBO_MOVE_GRAVITY: f32 = 0.1;
const SAMBO_JUMP_SP: f32 = 10.0;
const SAMBO_JUMP_PREPARE_TIME: u32 = 20;
const SAMBO_HIT_JUMP_SP_XZ: f32 = 12.0;
const SAMBO_HIT_JUMP_SP_Y: f32 = 10.0;
const SAMBO_HIT_JUMP_GRAVITY: f32 = 1.0;
const SAMBO_HIT_JUMP_SP_RATE_XZ: f32 = 0.3;
const SAMBO_RADIUS: f32 = 65.0;
const SAMBO_HEIGHT: f32 = 110.0;

// `TTobiPukuLaunchPad` / `TTobiPuku` (`tobiPuku.cpp:67-90`)
const PUKU_LAUNCH_VY: f32 = 12.0;
const PUKU_FLY_SPEED: f32 = 30.0;
const PUKU_FLY_GRAVITY: f32 = 0.2;
const PUKU_BOUND_NUM: u32 = 3;
const PUKU_BOUND_VAL: f32 = 0.8;
const PUKU_LIFE_TIMER: u32 = 200;
const PUKU_RADIUS: f32 = 65.0;

// `TTabePukuSaveLoadParams` (`TabePuku.cpp:49-58, 199`)
const TABE_MARCH_SPEED: f32 = 0.15;
const TABE_ATTACK_SPEED: f32 = 0.22;
const TABE_WATER_FRIC: f32 = 0.95;
const TABE_TERRITORY_RANGE: f32 = 1000.0;
const TABE_RADIUS: f32 = 130.0;

// `THanaSamboSaveLoadParams` (`hanasambo.cpp:542-550`)
const HANA_ATTACK_DIST: f32 = 200.0;
const HANA_ATTACK_INTERVAL: u32 = 200;
const HANA_APPEAR_DIST: f32 = 800.0;
const HANA_HIDE_DIST: f32 = 1000.0;
const HANA_ATTACKING_TIME: u32 = 30;
const HANA_HEAD_DAMAGE_RADIUS: f32 = 80.0;
const HANA_FREEZE_FRAMES: u32 = 60;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SamboState {
    Hide,
    Attack,
    HitWater,
    Dead,
}

#[derive(Clone, Copy)]
pub(super) struct SmsSamboHead {
    pub enemy: usize,
    pub position: Vec3,
    velocity: Vec3,
    unit: f32,
    yaw: f32,
    airborne: bool,
    state: SamboState,
    prepare_timer: u32,
}

pub(super) fn all_sambo_heads(c: &CompiledLevel) -> Vec<SmsSamboHead> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_sambo_head.as_ref()?;
            Some(SmsSamboHead {
                enemy,
                position: item.position,
                velocity: Vec3::ZERO,
                unit: spec.unit_scale,
                yaw: spec.yaw,
                airborne: false,
                state: SamboState::Hide,
                prepare_timer: 0,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct SmsTobiPukuPad {
    pub enemy: usize,
    pub position: Vec3,
    yaw: f32,
    unit: f32,
    interval: u32,
    cooldown: u32,
    fiery: bool,
    pub launched_total: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SmsTobiPuku {
    pub position: Vec3,
    velocity: Vec3,
    unit: f32,
    bounces: u32,
    life: u32,
    fiery: bool,
    alive: bool,
}

#[derive(Clone, Copy)]
pub(super) struct SmsTabePuku {
    pub enemy: usize,
    home: Vec3,
    pub position: Vec3,
    velocity: Vec3,
    yaw: f32,
    unit: f32,
    chasing: bool,
}

pub(super) fn all_tobi_puku_pads(c: &CompiledLevel) -> Vec<SmsTobiPukuPad> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_tobi_puku_pad.as_ref()?;
            Some(SmsTobiPukuPad {
                enemy,
                position: item.position,
                yaw: spec.yaw,
                unit: spec.unit_scale,
                interval: spec.launch_interval,
                cooldown: spec.launch_interval,
                fiery: spec.fiery,
                launched_total: 0,
            })
        })
        .collect()
}

pub(super) fn all_tabe_pukus(c: &CompiledLevel) -> Vec<SmsTabePuku> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_tabe_puku.as_ref()?;
            Some(SmsTabePuku {
                enemy,
                home: item.position,
                position: item.position,
                velocity: Vec3::ZERO,
                yaw: spec.yaw,
                unit: spec.unit_scale,
                chasing: false,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HanaState {
    Hide,
    Wait,
    Attack,
    Freeze,
    Dead,
}

#[derive(Clone, Copy)]
pub(super) struct SmsHanaSambo {
    pub enemy: usize,
    pub position: Vec3,
    yaw: f32,
    unit: f32,
    state: HanaState,
    timer: u32,
    cooldown: u32,
}

pub(super) fn all_hana_sambos(c: &CompiledLevel) -> Vec<SmsHanaSambo> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let item = &c.level.enemies[enemy];
            let spec = item.sms_hana_sambo.as_ref()?;
            Some(SmsHanaSambo {
                enemy,
                position: item.position,
                yaw: spec.yaw,
                unit: spec.unit_scale,
                state: HanaState::Hide,
                timer: 0,
                cooldown: 0,
            })
        })
        .collect()
}

impl SmsHanaSambo {
    pub fn alive(&self) -> bool {
        self.state != HanaState::Dead
    }
    fn state_name(&self) -> &'static str {
        match self.state {
            HanaState::Hide => "hide",
            HanaState::Wait => "wait",
            HanaState::Attack => "attack",
            HanaState::Freeze => "freeze",
            HanaState::Dead => "dead",
        }
    }
}

impl SmsSamboHead {
    pub fn alive(&self) -> bool {
        self.state != SamboState::Dead
    }

    fn state_name(&self) -> &'static str {
        match self.state {
            SamboState::Hide => "hide",
            SamboState::Attack => "attack",
            SamboState::HitWater => "hit_water",
            SamboState::Dead => "dead",
        }
    }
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
    #[inline(never)]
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
        let mut hurt_mario: Option<(Vec3, sun_motion::Harm)> = None;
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

            // Mario contact: stomp from above, HIP_DROP ground pound, or kick while flipped
            // defeats it (`hamukuri.cpp`); upright side hit hurts Mario (`STU_HARM`).
            let rel = (mario_feet - h.position) / h.unit;
            let horiz = rel.x.hypot(rel.z);
            if horiz < HAMU_RADIUS + 40.0 && rel.y < HAMU_HEIGHT + 25.0 && rel.y > -80.0 {
                let ground_pounding = self.ground_pound && rel.y >= -10.0;
                let falling_on_top = rel.y >= HAMU_HEIGHT * 0.45 && self.velocity.y <= 0.5;
                if h.state == HamuState::Flipped || falling_on_top || ground_pounding {
                    h.state = HamuState::Dead;
                    if let Some(ei) = h.enemy {
                        if ei < self.enemy_health.len() {
                            self.enemy_health[ei] = 0;
                        }
                    }
                    if falling_on_top && !ground_pounding {
                        bounce_mario = true;
                    }
                } else {
                    hurt_mario = Some((h.position, sun_motion::STU_HARM));
                }
            }
        }

        // Prune dead spawned (non-level-authored) Strollin' Stus
        hamus.retain(|h| h.enemy.is_some() || h.alive());
        self.sms_launchers = launchers;
        self.sms_hamukuris = hamus;

        // 3. Advance `TSamboHead` (`hanasambo.cpp:1045-1545`)
        let mut sambos = std::mem::take(&mut self.sms_sambo_heads);
        for s in &mut sambos {
            if !s.alive() {
                continue;
            }
            let to_mario = mario_feet - s.position;
            let dist_xz = to_mario.x.hypot(to_mario.z) / s.unit;

            if s.state == SamboState::Hide {
                if dist_xz < SAMBO_APPEAR_DIST {
                    s.state = SamboState::Attack;
                    s.prepare_timer = 0;
                    s.airborne = false;
                }
                continue;
            }

            // FLUDD water hit (`TSamboHead::behaveToWater`, `hanasambo.cpp:1145-1174`)
            if spraying
                && ray_hits_cylinder(
                    spray_origin,
                    spray_end,
                    s.position,
                    SAMBO_RADIUS * s.unit * 1.4,
                    SAMBO_HEIGHT * s.unit,
                )
            {
                let away = Vec3::new(
                    s.position.x - mario_feet.x,
                    0.0,
                    s.position.z - mario_feet.z,
                )
                .normalize_or(forward_xz(s.yaw));
                let mut jump = away * (SAMBO_HIT_JUMP_SP_XZ * s.unit);
                jump.y = SAMBO_HIT_JUMP_SP_Y * s.unit;
                if s.state == SamboState::HitWater {
                    jump.x += s.velocity.x;
                    jump.z += s.velocity.z;
                } else {
                    s.state = SamboState::HitWater;
                }
                s.velocity = jump;
                s.position.y += 2.0 * s.unit;
                s.airborne = true;
            }

            match s.state {
                SamboState::Attack => {
                    if !s.airborne {
                        if dist_xz > SAMBO_HIDE_DIST {
                            s.state = SamboState::Hide;
                            s.velocity = Vec3::ZERO;
                            continue;
                        }
                        if s.prepare_timer >= SAMBO_JUMP_PREPARE_TIME {
                            s.prepare_timer = 0;
                            let dir = Vec3::new(to_mario.x, 0.0, to_mario.z).normalize_or(Vec3::X);
                            s.yaw = dir.x.atan2(dir.z);
                            // Flight time for flat hop with vy = SAMBO_JUMP_SP, g = SAMBO_MOVE_GRAVITY:
                            // t = 2 * vy / g = 200 frames -> v_xz = SAMBO_MOVE_DIST / t.
                            let flight_frames = (2.0 * SAMBO_JUMP_SP / SAMBO_MOVE_GRAVITY).max(1.0);
                            let v_xz = (SAMBO_MOVE_DIST / flight_frames) * s.unit;
                            s.velocity =
                                Vec3::new(dir.x * v_xz, SAMBO_JUMP_SP * s.unit, dir.z * v_xz);
                            s.position.y += 2.0 * s.unit;
                            s.airborne = true;
                        } else {
                            s.prepare_timer += 1;
                            s.velocity = Vec3::ZERO;
                        }
                    } else {
                        s.velocity.y -= SAMBO_MOVE_GRAVITY * s.unit;
                    }
                }
                SamboState::HitWater => {
                    s.velocity.y -= SAMBO_HIT_JUMP_GRAVITY * s.unit;
                }
                SamboState::Hide | SamboState::Dead => {}
            }

            // Integrate motion + wall crash check (`TNerveSamboHeadHitWall`, `hanasambo.cpp:1454-1463`)
            let prev_pos = s.position;
            let next_xz = Vec3::new(
                s.position.x + s.velocity.x,
                s.position.y,
                s.position.z + s.velocity.z,
            );
            let horiz_step = Vec3::new(s.velocity.x, 0.0, s.velocity.z);
            let mut hit_wall = false;
            if horiz_step.length_squared() > 1e-10 {
                let probe_origin = prev_pos + Vec3::Y * (SAMBO_HEIGHT * 0.4 * s.unit);
                let step_len = horiz_step.length();
                let dir = horiz_step / step_len;
                let probe_dist = step_len + SAMBO_RADIUS * s.unit;
                if self.ray_distance(c, probe_origin, dir, probe_dist) < probe_dist {
                    hit_wall = true;
                }
            }
            if hit_wall && s.state == SamboState::HitWater {
                s.state = SamboState::Dead;
                if s.enemy < self.enemy_health.len() {
                    self.enemy_health[s.enemy] = 0;
                }
                continue;
            }
            if !hit_wall {
                s.position.x = next_xz.x;
                s.position.z = next_xz.z;
            } else {
                s.velocity.x = 0.0;
                s.velocity.z = 0.0;
            }

            if s.airborne {
                let next_y = s.position.y + s.velocity.y;
                let probe = Vec3::new(s.position.x, s.position.y + 80.0 * s.unit, s.position.z);
                let reach = 240.0 * s.unit;
                let floor_dist = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
                if floor_dist < reach
                    && next_y <= probe.y - floor_dist + 1e-3
                    && s.velocity.y <= 0.0
                {
                    s.position.y = probe.y - floor_dist;
                    s.airborne = false;
                    if s.state == SamboState::HitWater {
                        s.velocity.x *= SAMBO_HIT_JUMP_SP_RATE_XZ;
                        s.velocity.z *= SAMBO_HIT_JUMP_SP_RATE_XZ;
                        s.velocity.y = 0.0;
                        s.state = SamboState::Attack;
                        s.prepare_timer = 0;
                    } else {
                        s.velocity = Vec3::ZERO;
                    }
                } else {
                    s.position.y = next_y;
                }
            }

            if s.position.y < c.level.bounds.min.y {
                s.state = SamboState::Dead;
                if s.enemy < self.enemy_health.len() {
                    self.enemy_health[s.enemy] = 0;
                }
                continue;
            }

            // Mario contact (`TSamboHead::attackToMario`, `hanasambo.cpp:1176-1190`)
            let rel = (mario_feet - s.position) / s.unit;
            let horiz = rel.x.hypot(rel.z);
            if horiz < SAMBO_RADIUS + 40.0 && rel.y < SAMBO_HEIGHT + 25.0 && rel.y > -80.0 {
                let falling_on_top = rel.y >= SAMBO_HEIGHT * 0.45 && self.velocity.y <= 0.5;
                if falling_on_top {
                    s.state = SamboState::Dead;
                    if s.enemy < self.enemy_health.len() {
                        self.enemy_health[s.enemy] = 0;
                    }
                    bounce_mario = true;
                } else {
                    hurt_mario = Some((s.position, sun_motion::ENEMY_HARM));
                    if s.airborne {
                        let away = Vec3::new(
                            s.position.x - mario_feet.x,
                            10.0 * s.unit,
                            s.position.z - mario_feet.z,
                        )
                        .normalize_or(Vec3::Y);
                        s.velocity = away * (8.0 * s.unit);
                    }
                }
            }
        }
        self.sms_sambo_heads = sambos;

        // 4. Advance `TTobiPukuLaunchPad` & `TTobiPuku` (`tobiPuku.cpp:75-336`)
        let mut pads = std::mem::take(&mut self.sms_tobi_puku_pads);
        let mut pukus = std::mem::take(&mut self.sms_tobi_pukus);
        for pad in &mut pads {
            if pad.cooldown > 0 {
                pad.cooldown -= 1;
            }
            if pad.cooldown == 0 {
                pad.cooldown = pad.interval;
                let dir = forward_xz(pad.yaw);
                let vel = Vec3::new(
                    dir.x * PUKU_FLY_SPEED * 0.25 * pad.unit,
                    PUKU_LAUNCH_VY * pad.unit,
                    dir.z * PUKU_FLY_SPEED * 0.25 * pad.unit,
                );
                pukus.push(SmsTobiPuku {
                    position: pad.position,
                    velocity: vel,
                    unit: pad.unit,
                    bounces: 0,
                    life: PUKU_LIFE_TIMER,
                    fiery: pad.fiery,
                    alive: true,
                });
                pad.launched_total += 1;
            }
        }
        for p in &mut pukus {
            if !p.alive {
                continue;
            }
            if p.life == 0 {
                p.alive = false;
                continue;
            }
            p.life -= 1;
            p.velocity.y -= PUKU_FLY_GRAVITY * p.unit;
            p.position += p.velocity;
            let probe = Vec3::new(p.position.x, p.position.y + 60.0 * p.unit, p.position.z);
            let reach = 120.0 * p.unit;
            let floor_d = self.ray_distance(c, probe, Vec3::NEG_Y, reach);
            if floor_d < reach && p.position.y <= probe.y - floor_d && p.velocity.y < 0.0 {
                p.position.y = probe.y - floor_d;
                if p.bounces < PUKU_BOUND_NUM {
                    p.velocity.y = -p.velocity.y * PUKU_BOUND_VAL;
                    p.bounces += 1;
                } else {
                    p.alive = false;
                    continue;
                }
            }
            if p.position.y < c.level.bounds.min.y {
                p.alive = false;
                continue;
            }
            if spraying
                && ray_hits_cylinder(
                    spray_origin,
                    spray_end,
                    p.position,
                    PUKU_RADIUS * p.unit * 1.4,
                    PUKU_RADIUS * p.unit * 2.0,
                )
            {
                p.alive = false;
                continue;
            }
            if (mario_feet - p.position).length() < (PUKU_RADIUS + 40.0) * p.unit {
                hurt_mario = Some((p.position, sun_motion::ENEMY_HARM));
                if p.fiery {
                    p.alive = false;
                }
            }
        }
        pukus.retain(|p| p.alive);
        self.sms_tobi_puku_pads = pads;
        self.sms_tobi_pukus = pukus;

        // 5. Advance `TTabePuku` (`TabePuku.cpp:49-530`)
        let mut tabes = std::mem::take(&mut self.sms_tabe_pukus);
        for t in &mut tabes {
            let to_mario = mario_feet - t.position;
            let dist_units = to_mario.length() / t.unit;
            t.chasing = dist_units < TABE_TERRITORY_RANGE;
            let target = if t.chasing { mario_feet } else { t.home };
            let dir = (target - t.position).normalize_or(forward_xz(t.yaw));
            let speed = if t.chasing {
                TABE_ATTACK_SPEED
            } else {
                TABE_MARCH_SPEED
            };
            t.velocity = (t.velocity + dir * (speed * 20.0 * t.unit)) * TABE_WATER_FRIC;
            t.position += t.velocity;
            t.yaw = dir.x.atan2(dir.z);
            if (mario_feet - t.position).length() < (TABE_RADIUS + 35.0) * t.unit {
                hurt_mario = Some((t.position, sun_motion::ENEMY_HARM));
            }
        }
        self.sms_tabe_pukus = tabes;

        // 6. Advance `THanaSambo` (`hanasambo.cpp:542-980`)
        let mut hanas = std::mem::take(&mut self.sms_hana_sambos);
        for h in &mut hanas {
            if !h.alive() {
                continue;
            }
            let to_mario = mario_feet - h.position;
            let dist_xz = to_mario.x.hypot(to_mario.z) / h.unit;
            if h.cooldown > 0 {
                h.cooldown -= 1;
            }
            if h.state != HanaState::Hide
                && spraying
                && ray_hits_cylinder(
                    spray_origin,
                    spray_end,
                    h.position,
                    HANA_HEAD_DAMAGE_RADIUS * h.unit * 1.4,
                    300.0 * h.unit,
                )
            {
                h.state = HanaState::Freeze;
                h.timer = HANA_FREEZE_FRAMES;
            }
            match h.state {
                HanaState::Hide => {
                    if dist_xz < HANA_APPEAR_DIST {
                        h.state = HanaState::Wait;
                        h.timer = 0;
                    }
                    continue;
                }
                HanaState::Wait => {
                    h.yaw = to_mario.x.atan2(to_mario.z);
                    if dist_xz > HANA_HIDE_DIST {
                        h.state = HanaState::Hide;
                        continue;
                    }
                    if dist_xz < HANA_ATTACK_DIST && h.cooldown == 0 {
                        h.state = HanaState::Attack;
                        h.timer = HANA_ATTACKING_TIME;
                        h.cooldown = HANA_ATTACK_INTERVAL;
                    }
                }
                HanaState::Attack => {
                    if h.timer > 0 {
                        h.timer -= 1;
                    } else {
                        h.state = HanaState::Wait;
                    }
                }
                HanaState::Freeze => {
                    if h.timer > 0 {
                        h.timer -= 1;
                    } else {
                        h.state = HanaState::Wait;
                    }
                }
                HanaState::Dead => continue,
            }
            // Head slam / contact check
            let hit_center = if h.state == HanaState::Attack {
                h.position + forward_xz(h.yaw) * (HANA_ATTACK_DIST * 0.6 * h.unit)
            } else {
                h.position
            };
            let rel = (mario_feet - hit_center) / h.unit;
            let horiz = rel.x.hypot(rel.z);
            if horiz < HANA_HEAD_DAMAGE_RADIUS + 35.0 && rel.y < 260.0 && rel.y > -60.0 {
                let ground_pounding = self.ground_pound
                    && (h.state == HanaState::Attack || h.state == HanaState::Freeze)
                    && rel.y >= -10.0;
                let stomp = (h.state == HanaState::Attack || h.state == HanaState::Freeze)
                    && self.velocity.y <= 0.5
                    && rel.y > 20.0;
                if stomp || ground_pounding {
                    h.state = HanaState::Dead;
                    if h.enemy < self.enemy_health.len() {
                        self.enemy_health[h.enemy] = 0;
                    }
                    if !ground_pounding {
                        bounce_mario = true;
                    }
                } else if h.state != HanaState::Freeze {
                    hurt_mario = Some((h.position, sun_motion::ENEMY_HARM));
                }
            }
        }
        self.sms_hana_sambos = hanas;

        if bounce_mario && !self.sun_tramples() {
            self.velocity.y = self.velocity.y.max(8.0);
            self.grounded = false;
        }
        let struck =
            hurt_mario.is_some_and(|(from, harm)| self.sun_struck(from - mario_feet, harm));
        if hurt_mario.is_some() && !struck && self.invulnerable <= 0.0 {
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
        if !self.sms_sambo_heads.is_empty() {
            let list: Vec<_> = self
                .sms_sambo_heads
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "id": c.level.enemies[s.enemy].id.as_str(),
                        "position": s.position.to_array(),
                        "state": s.state_name(),
                        "alive": s.alive(),
                        "airborne": s.airborne,
                    })
                })
                .collect();
            json["sms_sambo_heads"] = serde_json::json!(list);
        }
        if !self.sms_tobi_puku_pads.is_empty() {
            json["sms_tobi_puku_pads"] = serde_json::json!(self
                .sms_tobi_puku_pads
                .iter()
                .map(|p| serde_json::json!({
                    "id": c.level.enemies[p.enemy].id.as_str(),
                    "cooldown": p.cooldown,
                    "launched_total": p.launched_total,
                    "fiery": p.fiery,
                }))
                .collect::<Vec<_>>());
        }
        if !self.sms_tabe_pukus.is_empty() {
            json["sms_tabe_pukus"] = serde_json::json!(self
                .sms_tabe_pukus
                .iter()
                .map(|t| serde_json::json!({
                    "id": c.level.enemies[t.enemy].id.as_str(),
                    "position": t.position.to_array(),
                    "chasing": t.chasing,
                }))
                .collect::<Vec<_>>());
        }
        if !self.sms_hana_sambos.is_empty() {
            json["sms_hana_sambos"] = serde_json::json!(self
                .sms_hana_sambos
                .iter()
                .map(|h| serde_json::json!({
                    "id": c.level.enemies[h.enemy].id.as_str(),
                    "position": h.position.to_array(),
                    "state": h.state_name(),
                    "alive": h.alive(),
                }))
                .collect::<Vec<_>>());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::Level;
    use serde_json::json;

    #[test]
    fn sambo_head_appears_within_8m_hops_and_dies_on_fludd_wall_crash() {
        let level: Level = serde_json::from_value(json!({
            "schema_version": 1,
            "id": "sambo_test",
            "name": "SamboHead test",
            "physics_profile": "sunshine",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-50, -20, -50], "max": [50, 50, 50]},
            "fludd": {
                "nozzle": "hover",
                "water_max": 100.0,
                "switchable": true,
                "start_with_spray": true,
                "nozzles": {"spray": {"drain_fraction_per_second": 0.1}}
            },
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]},
                {"id": "wall", "position": [0, 3.0, 5.0], "size": [10, 8, 1]}
            ],
            "enemies": [
                {
                    "id": "sambo_1",
                    "kind": "sms_sambo_head",
                    "position": [0.0, 0.0, 3.0],
                    "radius": 0.65,
                    "patrol": [],
                    "speed": 0.0,
                    "health": 1,
                    "sms_sambo_head": {"yaw": 0.0, "unit_scale": 0.01}
                }
            ]
        }))
        .unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut state = State::new(&c, 0);
        // Step 1: Mario is 3 m away (< 8 m mSLAppearDist) -> transitions Hide -> Attack
        state.step(&c, &[0.0; 8]);
        assert_eq!(state.sms_sambo_heads[0].state, SamboState::Attack);
        // Step 22 controls: after mSLJumpPrepareTime (20), SamboHead hops toward Mario
        for _ in 0..22 {
            state.step(&c, &[0.0; 8]);
        }
        assert!(state.sms_sambo_heads[0].airborne || state.sms_sambo_heads[0].position.z < 3.0);
        // Spray FLUDD straight at SamboHead (+Z, action[4]=1.0) to knock it into the wall at z = 4.5
        let mut died = false;
        for _ in 0..40 {
            state.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            if !state.sms_sambo_heads[0].alive() {
                died = true;
                break;
            }
        }
        assert!(
            died,
            "SamboHead should die when FLUDD knocks it into a wall"
        );
    }

    #[test]
    fn tobi_puku_pad_launches_bouncing_fish_and_tabe_puku_chases_within_territory() {
        let level: Level = serde_json::from_value(json!({
            "schema_version": 1,
            "id": "puku_test",
            "name": "Puku test",
            "physics_profile": "sunshine",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-50, -20, -50], "max": [50, 50, 50]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}
            ],
            "enemies": [
                {
                    "id": "pad_1",
                    "kind": "sms_tobi_puku_pad",
                    "position": [6.0, 0.0, 0.0],
                    "radius": 0.9,
                    "patrol": [],
                    "speed": 0.0,
                    "health": 1,
                    "sms_tobi_puku_pad": {"yaw": 0.0, "unit_scale": 0.01, "launch_interval": 10, "fiery": false}
                },
                {
                    "id": "tabe_1",
                    "kind": "sms_tabe_puku",
                    "position": [0.0, 0.5, 6.0],
                    "radius": 1.3,
                    "patrol": [],
                    "speed": 0.0,
                    "health": 1,
                    "sms_tabe_puku": {"yaw": 0.0, "unit_scale": 0.01}
                }
            ]
        }))
        .unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        for _ in 0..15 {
            s.step(&c, &[0.0; 8]);
        }
        assert_eq!(s.sms_tobi_puku_pads[0].launched_total, 1);
        assert!(
            !s.sms_tobi_pukus.is_empty(),
            "pad should have launched a TobiPuku"
        );
        assert!(
            s.sms_tabe_pukus[0].chasing,
            "TabePuku within 10 m territory should chase Mario"
        );
        assert!(
            s.sms_tabe_pukus[0].position.z < 5.8,
            "TabePuku should swim toward Mario"
        );
    }

    #[test]
    fn hana_sambo_appears_attacks_within_2m_and_freezes_under_fludd() {
        let level: Level = serde_json::from_value(json!({
            "schema_version": 1,
            "id": "hana_test",
            "name": "HanaSambo test",
            "physics_profile": "sunshine",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-50, -20, -50], "max": [50, 50, 50]},
            "fludd": {
                "nozzle": "hover",
                "water_max": 100.0,
                "switchable": true,
                "start_with_spray": true,
                "nozzles": {"spray": {"drain_fraction_per_second": 0.1}}
            },
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}
            ],
            "enemies": [
                {
                    "id": "hana_1",
                    "kind": "sms_hana_sambo",
                    "position": [0.0, 0.0, 1.8],
                    "radius": 0.8,
                    "patrol": [],
                    "speed": 0.0,
                    "health": 1,
                    "sms_hana_sambo": {"yaw": 0.0, "unit_scale": 0.01}
                }
            ]
        }))
        .unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        // Step 1: within 8 m -> Wait; Step 2: within 2 m -> Attack
        s.step(&c, &[0.0; 8]);
        assert_eq!(s.sms_hana_sambos[0].state, HanaState::Wait);
        s.step(&c, &[0.0; 8]);
        assert_eq!(s.sms_hana_sambos[0].state, HanaState::Attack);
        // Spray FLUDD -> freezes THanaSambo
        s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(s.sms_hana_sambos[0].state, HanaState::Freeze);
    }
}
