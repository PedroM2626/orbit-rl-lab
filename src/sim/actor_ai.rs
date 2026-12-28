//! Deterministic reference behaviours shared by the five game profiles.
//! Velocities in m/s and clocks in simulation seconds. Source-specific actors
//! such as the DS Amp and Sunshine HamuKuri keep their dedicated integrators.
use super::{CompiledLevel, State, DT};
use glam::Vec3;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Idle,
    Patrol,
    Chase,
    Windup,
    Charge,
    Return,
    Stunned,
    Shell,
    Sliding,
    Rise,
    Drop,
    Recover,
    Hidden,
    Lunge,
    Flee,
    Jump,
    Watch,
    Guard,
}
use Mode::*;

#[derive(Debug, Clone, Copy, Default)]
pub struct Brain {
    pub mode: Mode,
    pub timer: f32,
    heading: Vec3,
    anchor: Vec3,
    pub cycle: u32,
}

impl Brain {
    pub(super) fn enter(&mut self, mode: Mode) {
        if self.mode != mode {
            self.mode = mode;
            self.timer = 0.;
            self.cycle = self.cycle.wrapping_add(1);
        }
    }
}

pub const BEHAVIORS: &[&str] = &[
    "goomba",
    "koopa",
    "bobomb",
    "spiny",
    "chuckya",
    "whomp",
    "thwomp",
    "piranha",
    "pokey",
    "chomp",
    "bully",
    "swoop",
    "fly_guy",
    "skeeter",
    "spider",
    "fish",
    "shark",
    "eel",
    "gesso",
    "mole",
    "hopper",
    "rolling",
    "lava_bubble",
    "amp",
    "wiggler",
    "ghost",
    "mimic",
    "boss",
    "turtle_boss",
    "king_bobomb",
    "eyeball",
    "manta",
    "penguin",
    "urchin",
    "karon",
    "punching_kinoko",
    "lakitu",
    "crusher",
    "telesa",
    "kameck",
    "homing_killer",
    "magnum_killer",
    "kuribo",
    "yumbo",
    "surf_geso",
    "lamp_trap",
    "super_dreamer",
    "snowman",
    "fire_spitter",
    "fire_plant",
    "snufit",
    "moneybag",
    "wind",
    "tornado",
    "clam",
    "big_boo",
    "klepto",
    "tox_box",
    "heave_ho",
    "book",
];

pub fn known(name: &str) -> bool {
    BEHAVIORS.contains(&name)
}

pub fn dedicated(name: &str) -> bool {
    matches!(
        name,
        "telesa" | "kameck" | "homing_killer" | "magnum_killer" | "kuribo"
    )
}

#[inline(never)]
pub fn tick(s: &mut State, c: &CompiledLevel, index: usize, spin: bool, pound: bool) -> f32 {
    let actor = &s.galaxy_enemies[index];
    let i = actor.enemy;
    let name = actor.behavior.as_str();
    let home = actor.home;
    let old = actor.position;
    let r = actor.radius;
    let range = actor.detect_radius;
    let patrol = actor.patrol_radius;
    let up = (-s.gravity_here(c, old)).normalize_or(s.up);
    let (x, z) = super::tangent(up);
    let planar = |v: Vec3| v - up * v.dot(up);
    let delta = s.position - old;
    let flat = planar(delta);
    let toward = flat.normalize_or(z);
    let dist = delta.length();
    let mut b = actor.brain;
    let mut p = old;
    let dt = DT;
    let phase = actor.phase + dt;
    let mut solid = true;
    let mut stompable = actor.stompable;
    let mut grounded = false;
    let mut shot = None;
    let mut push = 0.;
    let mut remove = false;
    let mut score = 0.;
    let mut hit = false;
    let close = dist < range;
    let seen = close && (dist < 0.05 || s.ray_distance(c, old, delta, dist) >= dist - 0.02);
    let speed = actor.speed;
    let time = b.timer;
    b.timer += dt;
    let approach = |to: Vec3, rate: f32| to.clamp_length_max(rate * dt);
    let turn = |heading: Vec3, v: Vec3| {
        if heading == Vec3::ZERO {
            v
        } else {
            let angle = up.dot(heading.cross(v)).atan2(heading.dot(v));
            let limit = actor.turn_rate * dt;
            glam::Quat::from_axis_angle(up, angle.clamp(-limit, limit)) * heading
        }
    };
    let target = home + x * (phase * 0.87).sin() * patrol;
    let wet = s.enemy_wet[i] > 0.;
    let hazardous = matches!(
        name,
        "lamp_trap"
            | "wind"
            | "tornado"
            | "tox_box"
            | "fire_spitter"
            | "amp"
            | "urchin"
            | "lava_bubble"
            | "rolling"
            | "thwomp"
            | "crusher"
    );
    if wet && name == "manta" {
        // One hit per recovery, even if the stream remains on target.
        if b.mode != Stunned {
            s.enemy_health[i] = s.enemy_health[i].saturating_sub(1);
            remove = s.enemy_health[i] == 0;
            b.enter(Stunned);
        } else if time > 0.75 {
            b.enter(Flee);
        }
        s.enemy_wet[i] = 0.;
        solid = false;
    } else if wet && name == "super_dreamer" {
        remove = true;
        solid = false;
    } else if wet && !hazardous {
        b.enter(Stunned);
        solid = false;
    } else if b.mode == Stunned {
        solid = false;
        if time > if name == "karon" { 3. } else { 0.55 } {
            b.enter(Idle);
        }
    } else {
        match name {
            // Parameter timings are reference approximations. Yumbo's
            // hiding/appearing/dancing/attack/freeze cycle follows TYumbo.
            "yumbo" | "fire_plant" | "snowman" | "fire_spitter" | "snufit" => {
                let plant = matches!(name, "yumbo" | "fire_plant");
                if name == "snufit" {
                    p = home + up * (phase * 2.).sin() * 0.45;
                }
                if plant && (!seen || dist < 1.2) {
                    b.enter(Hidden);
                    p = home;
                    solid = false;
                } else {
                    match b.mode {
                        Hidden | Idle if plant => b.enter(Rise),
                        Rise => {
                            p += approach(home + up * r - p, speed);
                            if time > 0.4 {
                                b.enter(Watch);
                            }
                        }
                        Windup if time >= if name == "snowman" { 0.85 } else { 0.4 } => {
                            if seen && actor.proj_pos.is_none() {
                                shot = Some((s.position - p).normalize_or(toward) * speed);
                            }
                            b.enter(Recover);
                        }
                        Windup => {}
                        Recover if time > if plant { 1.35 } else { 0.9 } => b.enter(Watch),
                        Recover => {}
                        _ if seen && time > 0.4 => b.enter(Windup),
                        _ => b.enter(Watch),
                    }
                }
            }
            "lamp_trap" => {
                // Telegraphed vertical plunge, then a slow reset overhead.
                match b.mode {
                    Idle if seen && flat.length() < r + 1.0 => {
                        let depth = s.ray_distance(c, home, -up, patrol);
                        b.anchor = home - up * (depth - r).max(0.);
                        b.enter(Windup);
                    }
                    Windup if time > 0.38 => b.enter(Drop),
                    Drop => {
                        p += approach(b.anchor - p, speed * 2.);
                        if p.distance(b.anchor) < 0.02 {
                            b.enter(Recover);
                        }
                    }
                    Recover if time > 1.0 => b.enter(Rise),
                    Rise => {
                        p += approach(home - p, speed * 0.6);
                        if p.distance(home) < 0.02 {
                            b.enter(Idle);
                        }
                    }
                    _ => {}
                }
            }
            "surf_geso" => {
                b.enter(Patrol);
                let t = phase * speed / patrol.max(0.1);
                p = home + (x * t.sin() + z * (0.5 * (2. * t).sin())) * patrol;
                if let Some(h) = c.water_surface_with(p - up * r, &s.signals) {
                    p.y = h + r * 0.35;
                }
            }
            "super_dreamer" | "book" | "klepto" => match b.mode {
                Lunge => {
                    p += approach(b.anchor - p, speed * 1.8);
                    if time > 1.5 || p.distance(b.anchor) < 0.05 {
                        b.enter(Return);
                    }
                }
                Return => {
                    p += approach(home - p, speed);
                    if p.distance(home) < 0.1 {
                        b.enter(Idle);
                    }
                }
                Windup if time > 0.45 => b.enter(Lunge),
                Windup => {}
                _ if seen && time > 1.0 => {
                    b.anchor = s.position;
                    b.enter(Windup);
                }
                _ if name != "book" => {
                    b.enter(Patrol);
                    let t = phase * speed / patrol.max(0.1);
                    p += approach(
                        home + (x * t.cos() + z * t.sin()) * patrol + up * (t * 2.).sin() * 0.5 - p,
                        speed,
                    );
                }
                _ => {}
            },
            "wind" | "tornado" => {
                solid = false;
                if name == "tornado" {
                    p = home + x * patrol * (phase * 0.8).sin();
                }
                if seen {
                    b.enter(Charge);
                    let force = if name == "wind" {
                        toward
                    } else {
                        up + up.cross(toward) * 0.65 - toward * 0.3
                    };
                    s.velocity += force * (dt * speed * (1. - dist / range));
                } else {
                    b.enter(Idle);
                }
            }
            "moneybag" => {
                grounded = true;
                if !seen && b.mode != Flee {
                    b.enter(Hidden);
                    solid = false;
                } else if seen {
                    b.enter(Flee);
                    p -= toward * dt * speed;
                } else {
                    b.enter(Return);
                    p += approach(planar(home - p), speed);
                }
            }
            "clam" => {
                if seen && time > 1.1 && b.mode != Guard {
                    b.enter(Guard);
                } else if b.mode == Guard && time > 0.45 {
                    b.enter(Idle);
                }
                solid = b.mode == Guard;
            }
            "tox_box" => {
                let t = phase * speed / patrol.max(0.1);
                let step = t.floor().rem_euclid(4.);
                let u = (t.fract() * 1.6).min(1.);
                let a = step + u;
                b.enter(if u < 1. { Charge } else { Recover });
                p = home
                    + (x * ((a - 2.).abs() - 1.) + z * ((a + 1.).rem_euclid(4.) - 2.).abs() - z)
                        * patrol
                    + up * (4. * u * (1. - u) * r * 0.42);
            }
            "thwomp" | "crusher" => {
                let lift = patrol.max(2.);
                match b.mode {
                    Idle if time >= 0.65 => b.enter(Rise),
                    Rise => {
                        p += approach(home + up * lift - p, speed);
                        if p.distance(home + up * lift) < 0.01 {
                            b.enter(Watch);
                        }
                    }
                    Watch
                        if (name == "thwomp" && time > 0.83)
                            || (seen && flat.length() < r + 1.2) =>
                    {
                        b.enter(Drop)
                    }
                    Drop => {
                        p = home + up * (lift - 18. * time * time).max(0.);
                        if p == home {
                            b.enter(Recover);
                        }
                    }
                    Recover if time > 0.95 => b.enter(Rise),
                    _ => {}
                }
            }
            "amp" | "urchin" | "rolling" | "lava_bubble" => {
                b.enter(Patrol);
                let t = phase * speed / patrol.max(0.1);
                p = match name {
                    "amp" => home + (x * t.cos() + z * t.sin()) * patrol,
                    "urchin" => home + up * t.sin() * patrol,
                    "lava_bubble" => home + up * (4. * t.fract() * (1. - t.fract()) * patrol),
                    _ => home + x * ((t.rem_euclid(4.) - 2.).abs() - 1.) * patrol,
                };
            }
            "ghost" | "big_boo" | "fish" | "shark" | "gesso" | "manta" | "lakitu" | "fly_guy"
            | "swoop" => {
                let gaze = s.facing.dot(-delta.normalize_or_zero());
                let aerial = matches!(name, "swoop" | "fly_guy");
                let hovering = name == "lakitu";
                if matches!(name, "ghost" | "big_boo") && gaze > 0.25 && close {
                    b.enter(Watch);
                    solid = false;
                } else if aerial && b.mode == Lunge {
                    p += approach(b.anchor - p, speed * 2.);
                    if p.distance(b.anchor) < 0.08 || time > 1.4 {
                        b.enter(Return);
                    }
                } else if aerial && b.mode == Return {
                    p += approach(home - p, speed);
                    if p.distance(home) < 0.15 {
                        b.enter(Idle);
                    }
                } else if aerial && seen && time > 0.55 {
                    b.anchor = s.position;
                    b.enter(Lunge);
                } else if hovering {
                    if seen && actor.proj_pos.is_none() && actor.cooldown <= 0. {
                        shot = Some(delta.normalize_or(toward) * 7.);
                    }
                    b.enter(Patrol);
                    p += approach(
                        home + (x * phase.sin() + z * phase.cos()) * patrol - p,
                        speed,
                    );
                } else if !aerial && seen && p.distance(home) < range * 1.7 {
                    b.enter(Chase);
                    let drive = if name == "gesso" {
                        if phase.fract() < 0.35 {
                            2.3
                        } else {
                            0.12
                        }
                    } else {
                        1.
                    };
                    p += approach(if name == "manta" { flat } else { delta }, speed * drive);
                } else {
                    b.enter(if name == "swoop" { Idle } else { Patrol });
                    let path = if matches!(name, "ghost" | "swoop") {
                        home
                    } else {
                        home + (x * phase.sin() + z * (phase * 0.5).sin()) * patrol
                            + up * (phase * 2.).sin() * 0.28
                    };
                    p += approach(path - p, speed);
                }
            }
            "piranha" | "eel" | "mole" | "mimic" | "chomp" => {
                let hidden = matches!(name, "mole" | "piranha");
                let reach = patrol.max(1.);
                match b.mode {
                    Idle | Hidden => {
                        if hidden {
                            b.enter(Hidden);
                            solid = false;
                        }
                        if seen && time > 0.65 {
                            b.anchor = home
                                + if name == "mole" {
                                    up * r * 2.
                                } else {
                                    (s.position - home).clamp_length_max(reach)
                                };
                            b.enter(Windup);
                        }
                    }
                    Windup if time > 0.32 => b.enter(Lunge),
                    Lunge => {
                        p += approach(b.anchor - p, speed * 2.2);
                        if time > 0.85 || p.distance(b.anchor) < 0.05 {
                            b.enter(Guard);
                        }
                    }
                    Guard if time > 0.45 => {
                        if name == "mole" && seen && actor.proj_pos.is_none() {
                            shot = Some(delta.normalize_or(toward) * 8.);
                        }
                        b.enter(Return);
                    }
                    Return => {
                        p += approach(home - p, speed * 0.7);
                        if p.distance(home) < 0.02 {
                            b.enter(Idle);
                        }
                    }
                    _ => {}
                }
            }
            "hopper" | "spider" | "penguin" => {
                if b.mode == Jump {
                    let t = (time / 0.78).min(1.);
                    p = b.anchor
                        + b.heading * (speed * t * 0.78)
                        + up * (4. * t * (1. - t) * patrol);
                    if t >= 1. {
                        b.enter(Recover);
                    }
                } else if time > 0.48 {
                    b.anchor = p;
                    b.heading = if seen {
                        toward
                    } else {
                        planar(target - p).normalize_or(x)
                    };
                    b.enter(Jump);
                }
            }
            "king_bobomb" => {
                grounded = true;
                match b.mode {
                    Windup if time >= 0.55 => b.enter(Charge),
                    Windup => {}
                    Charge => {
                        p += b.heading * speed * dt * 1.7;
                        push = 15.;
                        if time > 0.48 {
                            b.enter(Recover);
                        }
                    }
                    Recover if time > 1.25 => b.enter(Idle),
                    Recover => {}
                    _ if seen && flat.length() < r + 2. => {
                        b.heading = toward;
                        b.enter(Windup);
                    }
                    _ => {
                        b.enter(if seen { Chase } else { Return });
                        p += approach(if seen { flat } else { planar(home - p) }, speed * 0.55);
                    }
                }
                stompable = b.mode == Recover;
            }
            "whomp" | "bully" | "chuckya" | "heave_ho" | "punching_kinoko" | "boss"
            | "turtle_boss" => {
                grounded = true;
                let boss = matches!(name, "boss" | "turtle_boss");
                let rage = if boss && s.enemy_health[i] == 1 {
                    1.6
                } else {
                    1.
                };
                let slam = name == "whomp";
                match b.mode {
                    Windup if time > 0.55 / rage => b.enter(Charge),
                    Windup => {}
                    Charge => {
                        p += b.heading * (speed * dt * 2.3 * rage);
                        push = if matches!(name, "chuckya" | "heave_ho") {
                            13.
                        } else {
                            8.
                        };
                        if time > if slam { 0.25 } else { 0.74 } {
                            b.enter(Recover);
                        }
                    }
                    Recover if time > if slam { 1.75 } else { 0.95 } => b.enter(Idle),
                    Recover => {}
                    _ if seen && flat.length() < if boss { range * 0.74 } else { 3.8 } => {
                        b.heading = toward;
                        b.enter(Windup);
                    }
                    _ => {
                        b.enter(if seen { Chase } else { Patrol });
                        p += approach(if seen { flat } else { planar(target - p) }, speed * 0.72);
                    }
                }
                if boss || slam {
                    stompable = b.mode == Recover;
                }
            }
            "eyeball" => {
                b.enter(Watch);
                if seen {
                    if b.heading != Vec3::ZERO {
                        b.anchor.x += up.dot(b.heading.cross(toward)).atan2(b.heading.dot(toward));
                        if b.anchor.x.abs() > std::f32::consts::TAU {
                            remove = true;
                        }
                    }
                    b.heading = toward;
                } else {
                    b.anchor.x = 0.;
                }
            }
            "goomba" | "koopa" | "spiny" | "bobomb" | "wiggler" | "pokey" | "skeeter" | "karon" => {
                grounded = true;
                if b.mode == Shell {
                    if time > 4. {
                        b.enter(Idle);
                    }
                } else if b.mode == Sliding {
                    p += b.heading * speed * dt * 3.;
                    if time > 2.5 {
                        b.enter(Shell);
                    }
                } else if name == "bobomb" && b.mode == Windup {
                    if time > 1.25 {
                        hit = seen && dist < 2.6;
                        remove = true;
                    } else {
                        p += approach(flat, speed * 0.68);
                    }
                } else if name == "bobomb" && seen && dist < 2.5 {
                    b.enter(Windup);
                } else {
                    let flee = name == "koopa" && seen;
                    let seek = seen && p.distance(home) < range * 1.5;
                    b.enter(if flee {
                        Flee
                    } else if seek {
                        Chase
                    } else {
                        Patrol
                    });
                    let dir = if flee {
                        -toward
                    } else if seek {
                        toward
                    } else {
                        planar(target - p).normalize_or(x)
                    };
                    b.heading = turn(b.heading, dir);
                    let factor = match name {
                        "wiggler" if s.enemy_health[i] < c.level.enemies[i].health => 1.8,
                        "goomba" if !seek => 1. / 15.,
                        "pokey" => 0.38,
                        "skeeter" if phase.fract() > 0.38 => 0.12,
                        _ if !seek => 0.5,
                        _ => 1.,
                    };
                    p += b.heading * (speed * factor * dt);
                }
            }
            _ => unreachable!("unhandled actor behavior"),
        }
    }

    // Keep patrolling enemies on their own floor. Never use the player's
    // support for this probe. Stop at walls before resolving player contact.
    let travel = p - old;
    if grounded && travel.length_squared() > 1e-9 {
        let reach = r + travel.length();
        let floor = if up.dot(s.up) > 0.9999 {
            s.source_floor_distance(c, p + up * 0.48, r + 1.1)
        } else {
            s.ray_distance(c, p + up * 0.48, -up, r + 1.1)
        };
        if s.ray_distance(c, old, travel, reach) < reach || floor >= r + 1.1 {
            p = old;
            b.heading = -b.heading;
            if b.mode == Charge {
                b.enter(Recover);
            }
        } else {
            p += up * (0.48 + r - floor);
        }
    }
    if b.mode == Sliding {
        // A moving shell can hit other live actors, once per impact.
        for target in &s.galaxy_enemies {
            let j = target.enemy;
            if i != j
                && target.stompable
                && s.enemy_health[j] > 0
                && !matches!(target.brain.mode, Hidden | Stunned)
                && target.position.distance_squared(p) < (r + target.radius).powi(2)
            {
                s.enemy_health[j] -= 1;
                if s.enemy_health[j] == 0 {
                    s.enemy_kills += 1;
                    score += 0.5;
                }
                b.enter(Shell);
                break;
            }
        }
    }
    let offset = s.position - p;
    if solid && offset.length() < s.body_radius() + r && !remove && s.invulnerable <= 0. {
        let stomp = offset.dot(up) > 0.3 * r && s.velocity.dot(up) < -1.;
        if b.mode == Shell {
            b.heading = -toward;
            b.enter(Sliding);
            s.invulnerable = 0.22;
        } else if s.avatar.contact_attack() && !hazardous {
            remove = true;
        } else if stompable && (spin || stomp || pound) {
            if name == "koopa" {
                b.enter(Shell);
            } else if name == "karon" {
                b.enter(Stunned);
            } else {
                s.enemy_health[i] = s.enemy_health[i].saturating_sub(1);
                remove = s.enemy_health[i] == 0;
                b.enter(Stunned);
            }
            s.velocity += up * (9. - s.velocity.dot(up));
            s.invulnerable = 0.25;
        } else if b.mode != Recover
            || !matches!(name, "whomp" | "boss" | "turtle_boss" | "king_bobomb")
        {
            hit = true;
        }
    }
    let vertical_push = if name == "heave_ho" { 1.35 } else { 0.6 };
    let actor = &mut s.galaxy_enemies[index];
    actor.brain = b;
    actor.velocity = (p - old) / dt;
    actor.position = p;
    actor.phase = phase;
    actor.active = solid;
    if let Some(v) = shot {
        actor.proj_pos = Some(p);
        actor.proj_vel = v;
        actor.proj_ttl = 3.2;
        actor.cooldown = 2.4;
    }
    if hit {
        let vulnerable = s.invulnerable <= 0. && !s.avatar.invincible();
        s.damage(offset);
        if vulnerable && push > 0. {
            s.velocity += (toward + up * vertical_push) * push;
        }
    }
    if remove {
        s.enemy_health[i] = 0;
        s.enemy_kills += 1;
        score += 0.5;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::{Enemy, GalaxyEnemySpec, Level};

    fn level_with_ai(behavior: &str, pos: Vec3, health: u32) -> (CompiledLevel, State) {
        let mut lvl = Level::load(std::path::Path::new("levels/tutorial.json")).unwrap();
        lvl.enemies.push(Enemy {
            id: format!("ai_{behavior}"),
            kind: "goomba".into(),
            position: pos,
            radius: 0.65,
            health,
            patrol: Vec::new(),
            speed: 0.0,
            variants: Vec::new(),
            ds_amp: None,
            ds_throw: None,
            ds_flame: None,
            sm64_bully: None,
            sm64_bouncing_fireball: None,
            sms_hamukuri: None,
            sms_launcher: None,
            sms_sambo_head: None,
            sms_tobi_puku_pad: None,
            sms_tabe_puku: None,
            sms_hana_sambo: None,
            galaxy_actor: None,
            galaxy_ai: Some(GalaxyEnemySpec {
                behavior: behavior.into(),
                speed: 4.5,
                detect_radius: 16.0,
                patrol_radius: 2.5,
                turn_rate: 3.0,
                stompable: !matches!(
                    behavior,
                    "amp" | "urchin" | "lava_bubble" | "rolling" | "thwomp" | "crusher" | "spiny"
                ),
            }),
        });
        let c = CompiledLevel::new(lvl, "").unwrap();
        let s = State::new(&c, 0);
        (c, s)
    }

    #[test]
    fn enemy_trigger_tracks_the_named_target_and_only_fires_once() {
        let (template, _) = level_with_ai("goomba", Vec3::new(4., 0.65, 0.), 1);
        let mut level = template.level.clone();
        let mut other = level.enemies[0].clone();
        other.id = "other".to_owned();
        level.enemies.push(other);
        let item: crate::level::Collectible = serde_json::from_value(serde_json::json!({
            "id":"drop","kind":"coin","position":[0,1,0],
            "spawn":{"trigger":"enemy_defeated","source":"ai_goomba","at":"source","offset":[0,1,0]}
        }))
        .unwrap();
        let index = level.collectibles.len();
        level.collectibles.push(item);
        level.validate().unwrap();
        let c = CompiledLevel::new(level.clone(), "").unwrap();
        let mut s = State::new(&c, 1);
        s.enemy_health[1] = 0;
        s.spawn_requirement_collectibles(&c);
        assert!(!s.collectible_spawned[index]);
        let current = Vec3::new(2., 0.65, 1.);
        s.galaxy_enemies[0].position = current;
        s.enemy_health[0] = 0;
        s.spawn_requirement_collectibles(&c);
        assert!(s.collectible_spawned[index]);
        s.galaxy_enemies[0].position += Vec3::X;
        s.spawn_requirement_collectibles(&c);
        assert_eq!(s.collectible_positions[index], current + Vec3::Y);
        level.collectibles[index].spawn.as_mut().unwrap().source = Some("missing".to_owned());
        assert!(level.validate().unwrap_err().contains("enemy_defeated"));
    }

    #[test]
    fn ranged_actors_lose_sight_and_projectiles_stop_at_walls() {
        let (template, _) = level_with_ai("snowman", Vec3::new(5., 1., 0.), 1);
        let mut level = template.level.clone();
        level.platforms.push(
            serde_json::from_value(serde_json::json!({
              "id":"shelter","shape":"box","position":[2.5,1.0,0.0],"size":[0.1,4,8]
            }))
            .unwrap(),
        );
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 1);
        s.position = Vec3::Y;
        s.galaxy_enemies[0].proj_pos = Some(Vec3::new(3., 1., 0.));
        s.galaxy_enemies[0].proj_vel = -Vec3::X * 100.;
        s.galaxy_enemies[0].proj_ttl = 3.;
        for _ in 0..180 {
            super::super::galaxy_enemies::step_all(&mut s, &c, false, false, 0);
        }
        assert!(s.galaxy_enemies[0].proj_pos.is_none());
        assert_eq!(s.galaxy_enemies[0].brain.mode, Watch);
        s.position = Vec3::new(3., 1., 0.);
        for _ in 0..150 {
            super::super::galaxy_enemies::step_all(&mut s, &c, false, false, 0);
            if s.galaxy_enemies[0].proj_pos.is_some() {
                return;
            }
        }
        panic!("no shot after player left cover");
    }

    #[test]
    fn lamp_resets_and_yumbo_hides_and_emerges() {
        let (c, mut s) = level_with_ai("lamp_trap", Vec3::new(0., 3., 0.), 1);
        s.position = Vec3::Y;
        let mut lowest = 3.0_f32;
        for _ in 0..360 {
            tick(&mut s, &c, 0, false, false);
            let p = s.galaxy_enemies[0].position;
            lowest = lowest.min(p.y);
            if p.y < 2. {
                s.position = Vec3::X * 12.;
            }
        }
        assert!(lowest < 2. && s.galaxy_enemies[0].position.y > 2.9);
        let (c, mut s) = level_with_ai("yumbo", Vec3::new(3., 0.65, 0.), 2);
        s.position = Vec3::X * 24.;
        tick(&mut s, &c, 0, false, false);
        assert!(!s.enemy_visible(0));
        s.position = Vec3::Y;
        for _ in 0..180 {
            tick(&mut s, &c, 0, false, false);
        }
        assert!(s.enemy_visible(0));
        assert!(s.galaxy_enemies[0].proj_pos.is_some());
    }

    #[test]
    fn all_behaviors_are_known_and_step_cleanly() {
        for &b in BEHAVIORS {
            assert!(known(b), "behavior {b} should be known");
            let (c, mut s) = level_with_ai(b, Vec3::new(4.0, 0.65, 0.0), 2);
            for _ in 0..20 {
                s.step(&c, &[0.0; 5]);
            }
            let pos = s.galaxy_enemies[0].position;
            assert!(
                pos.is_finite(),
                "behavior {b} produced non-finite position: {pos:?}"
            );
        }
        assert!(!known("unknown_xyz"));
    }

    #[test]
    fn thwomp_rises_watches_drops_and_recovers() {
        let (c, mut s) = level_with_ai("thwomp", Vec3::new(6.0, 0.65, 0.0), 1);
        let mut saw_rise = false;
        let mut saw_drop = false;
        let mut saw_recover = false;
        for _ in 0..180 {
            s.step(&c, &[0.0; 5]);
            match s.galaxy_enemies[0].brain.mode {
                Rise => saw_rise = true,
                Drop => saw_drop = true,
                Recover => saw_recover = true,
                _ => {}
            }
        }
        assert!(
            saw_rise && saw_drop && saw_recover,
            "thwomp cycle incomplete: rise={saw_rise} drop={saw_drop} recover={saw_recover}"
        );
    }

    #[test]
    fn koopa_flees_then_enters_shell_and_slides_on_kick() {
        let (c, mut s) = level_with_ai("koopa", Vec3::new(3.0, 0.65, 0.0), 1);
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Flee);
        // Stomp koopa from above
        let kp = s.galaxy_enemies[0].position;
        s.position = kp + Vec3::new(0.0, 0.6, 0.0);
        s.velocity = Vec3::new(0.0, -4.0, 0.0);
        s.invulnerable = 0.0;
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Shell);
        // Kick shell
        let kp2 = s.galaxy_enemies[0].position;
        s.position = kp2 + Vec3::new(-0.5, 0.0, 0.0);
        s.velocity = Vec3::ZERO;
        s.invulnerable = 0.0;
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Sliding);
    }

    #[test]
    fn eyeball_defeated_by_circling_player() {
        let (c, mut s) = level_with_ai("eyeball", Vec3::new(5.0, 0.65, 0.0), 1);
        let center = Vec3::new(5.0, 0.65, 0.0);
        for k in 0..80 {
            let ang = (k as f32) * 0.14;
            s.position = center + Vec3::new(ang.cos() * 2.5, 0.0, ang.sin() * 2.5);
            s.step(&c, &[0.0; 5]);
            if s.enemy_kills > 0 {
                break;
            }
        }
        assert_eq!(
            s.enemy_kills, 1,
            "eyeball should be defeated after full 2pi circle"
        );
    }

    #[test]
    fn ghost_freezes_when_looked_at_and_chases_when_facing_away() {
        let (c, mut s) = level_with_ai("ghost", Vec3::new(5.0, 1.0, 0.0), 1);
        s.position = Vec3::new(0.0, 1.0, 0.0);
        s.facing = Vec3::new(1.0, 0.0, 0.0); // looking right at ghost
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Watch);
        s.facing = Vec3::new(-1.0, 0.0, 0.0); // facing away
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Chase);
    }

    #[test]
    fn bobomb_winds_up_and_explodes_near_player() {
        let (c, mut s) = level_with_ai("bobomb", Vec3::new(1.5, 0.65, 0.0), 1);
        let mut exploded = false;
        for _ in 0..90 {
            s.step(&c, &[0.0; 5]);
            if s.enemy_kills > 0 {
                exploded = true;
                break;
            }
        }
        assert!(
            exploded,
            "bobomb should wind up and detonate when close to player"
        );
    }

    #[test]
    fn wet_fludd_stuns_non_hazardous_enemy() {
        let (c, mut s) = level_with_ai("goomba", Vec3::new(4.0, 0.65, 0.0), 1);
        let idx = s.galaxy_enemies[0].enemy;
        s.enemy_wet[idx] = 1.0;
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.galaxy_enemies[0].brain.mode, Stunned);
    }

    #[test]
    fn galaxy_health_three_and_life_up_six() {
        let json = serde_json::json!({
            "schema_version": 1,
            "id": "test_galaxy_hp",
            "name": "Test Galaxy HP",
            "physics_profile": "galaxy",
            "spawn": {"position": [0.0, 0.65, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 50.0, 50.0]},
            "player_physics": {"max_health": 3},
            "platforms": [{
                "id": "floor",
                "shape": "box",
                "position": [0.0, -0.5, 0.0],
                "size": [40.0, 1.0, 40.0]
            }],
            "collectibles": [{
                "id": "life_mush",
                "kind": "life_up",
                "position": [6.0, 0.65, 0.0],
                "radius": 1.0
            }]
        });
        let level: crate::level::Level = serde_json::from_value(json).unwrap();
        assert!(level.validate().is_ok());
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        assert_eq!(s.health, 3);
        assert_eq!(s.max_health, 3);

        // Single hit deals 1 HP in 3-HP Galaxy mode
        s.damage(Vec3::X);
        assert_eq!(s.health, 2);
        assert_eq!(s.max_health, 3);
        assert!(!s.terminated);

        // Picking up a Life Mushroom raises meter to 6/6 without counting as a star
        s.invulnerable = 0.0;
        s.position = Vec3::new(6.0, 0.65, 0.0);
        s.velocity = Vec3::ZERO;
        s.step(&c, &[0.0; 5]);
        assert_eq!(s.health, 6);
        assert_eq!(s.max_health, 6);
        assert_eq!(s.stars, 0);
        assert!(!s.success);

        // Losing the 3 bonus segments shrinks max_health back to 3 (authentic SMG1/2 behavior)
        for expected in [5, 4, 3] {
            s.invulnerable = 0.0;
            s.damage(Vec3::X);
            assert_eq!(s.health, expected);
        }
        assert_eq!(s.max_health, 3);
        assert!(!s.terminated);

        // 3 more hits terminate the episode
        for expected in [2, 1, 0] {
            s.invulnerable = 0.0;
            s.damage(Vec3::X);
            assert_eq!(s.health, expected);
        }
        assert!(s.terminated);
    }

    #[test]
    fn rejects_unknown_galaxy_ai_behavior() {
        let json = serde_json::json!({
            "schema_version": 1,
            "id": "test_bad_ai",
            "name": "Test Bad AI",
            "physics_profile": "galaxy",
            "spawn": {"position": [0.0, 0.65, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 50.0, 50.0]},
            "platforms": [{
                "id": "floor",
                "shape": "box",
                "position": [0.0, -0.5, 0.0],
                "size": [40.0, 1.0, 40.0]
            }],
            "enemies": [{
                "id": "bad_enemy",
                "kind": "goomba",
                "position": [3.0, 0.65, 0.0],
                "galaxy_ai": {"behavior": "nonexistent_behavior"}
            }]
        });
        let level: crate::level::Level = serde_json::from_value(json).unwrap();
        let err = level.validate().unwrap_err();
        assert!(err.contains("galaxy_ai"), "unexpected error: {err}");
    }

    #[test]
    fn high_speed_adaptive_substep_prevents_thin_wall_tunneling() {
        let json = serde_json::json!({
            "schema_version": 1,
            "id": "test_ccd",
            "name": "Test CCD",
            "physics_profile": "mario64",
            "spawn": {"position": [0.0, 1.0, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 50.0, 50.0]},
            "platforms": [
                {"id": "floor", "shape": "box", "position": [0.0, -0.5, 0.0], "size": [40.0, 1.0, 40.0]},
                {"id": "thin_wall", "shape": "box", "position": [2.0, 2.0, 0.0], "size": [0.06, 6.0, 10.0]}
            ]
        });
        let level: Level = serde_json::from_value(json).unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        s.velocity = Vec3::new(60.0, 0.0, 0.0);
        for _ in 0..5 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(
            s.position.x < 2.0,
            "high-speed body tunneled through 6 cm wall: x={}",
            s.position.x
        );
    }

    #[test]
    fn dynamic_water_level_warps_and_cannons_work() {
        let json = serde_json::json!({
            "schema_version": 1,
            "id": "test_world_mechanics",
            "name": "Test World Mechanics",
            "physics_profile": "mario64",
            "spawn": {"position": [0.0, 1.0, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50.0, -20.0, -50.0], "max": [80.0, 50.0, 50.0]},
            "platforms": [
                {"id": "floor", "shape": "box", "position": [0.0, -0.5, 0.0], "size": [100.0, 1.0, 40.0]}
            ],
            "switch_areas":[{"id":"sensor","signal":"raise_water","position":[5,1,0],"size":[1,1,1],"mode":"latch"}],
            "water": [{
                "id": "pool",
                "vertices": [[-10.0, 0.5, -10.0], [10.0, 0.5, -10.0], [10.0, 0.5, 10.0], [-10.0, 0.5, 10.0]],
                "triangles": [[0, 1, 2], [0, 2, 3]],
                "depth": 5.0,
                "level_signal": "raise_water",
                "level_offset": 3.0
            }],
            "warps": [{
                "id": "door_1",
                "position": [15.0, 1.0, 0.0],
                "radius": 1.0,
                "destination": [30.0, 1.0, 0.0],
                "yaw": 0.0
            }],
            "cannons": [{
                "id": "cannon_1",
                "position": [40.0, 1.0, 0.0],
                "radius": 1.0,
                "launch_velocity": [12.0, 18.0, 0.0]
            }]
        });
        let level: Level = serde_json::from_value(json).unwrap();
        assert!(level.validate().is_ok());
        let c = CompiledLevel::new(level, "").unwrap();
        let mut s = State::new(&c, 0);
        // Initially at y=1.0, water surface is 0.5 -> not in water
        assert!(c.water_surface_with(s.position, &s.signals).is_none());
        // Activate raise_water signal -> surface rises to 3.5 -> in water!
        s.signals[0] = true;
        assert!((c.water_surface_with(s.position, &s.signals).unwrap() - 3.5).abs() < 1e-4);
        // Touch warp -> teleports to x=30
        s.position = Vec3::new(15.0, 1.0, 0.0);
        s.step(&c, &[0.0; 5]);
        assert!(
            (s.position.x - 30.0).abs() < 1.0,
            "warp failed: x={}",
            s.position.x
        );
        // Touch cannon after cooldown -> launches with high upward velocity
        s.warp_cooldown = 0.0;
        s.position = Vec3::new(40.0, 1.0, 0.0);
        s.step(&c, &[0.0; 5]);
        assert!(s.velocity.y > 10.0, "cannon failed: vy={}", s.velocity.y);
    }
}
