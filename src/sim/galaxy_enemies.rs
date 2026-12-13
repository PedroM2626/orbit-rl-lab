//! Real mobile/projectile AI behaviors for Super Mario Galaxy enemies (`HomingKiller`,
//! `MagnumKiller`, `Telesa` Boo, `Karon` Dry Bones, `PunchingKinoko`, `Kameck` Magikoopa).
//!
//! Opt-in via `Enemy.galaxy_ai` (`tools/import_galaxy.py --active-enemies`) so legacy
//! stationary-marker recordings remain bit-compatible while active-enemy benchmarks exercise
//! real chasing, look-away freezing, local-gravity patrolling, and ranged projectiles.

use super::{CompiledLevel, State, DT};
use crate::level::GalaxyEnemySpec;
use glam::Vec3;

#[derive(Clone, Debug)]
pub struct GalaxyEnemy {
    pub enemy: usize,
    pub behavior: String,
    pub home: Vec3,
    pub position: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub speed: f32,
    pub detect_radius: f32,
    pub patrol_radius: f32,
    pub turn_rate: f32,
    pub stompable: bool,
    pub active: bool,
    pub cooldown: f32,
    pub phase: f32,
    pub proj_pos: Option<Vec3>,
    pub proj_vel: Vec3,
    pub proj_ttl: f32,
    pub brain: super::actor_ai::Brain,
}

impl GalaxyEnemy {
    pub fn from_spec(enemy: usize, home: Vec3, radius: f32, spec: &GalaxyEnemySpec) -> Self {
        Self {
            enemy,
            behavior: spec.behavior.clone(),
            home,
            position: home,
            velocity: Vec3::ZERO,
            radius,
            speed: spec.speed,
            detect_radius: spec.detect_radius,
            patrol_radius: spec.patrol_radius,
            turn_rate: spec.turn_rate,
            stompable: spec.stompable,
            active: false,
            cooldown: 0.0,
            phase: (enemy as f32) * 1.13,
            proj_pos: None,
            proj_vel: Vec3::ZERO,
            proj_ttl: 0.0,
            brain: super::actor_ai::Brain::default(),
        }
    }
}

pub fn all(c: &CompiledLevel) -> Vec<GalaxyEnemy> {
    c.enemies
        .iter()
        .filter_map(|&i| {
            let e = &c.level.enemies[i];
            e.galaxy_ai
                .as_ref()
                .map(|spec| GalaxyEnemy::from_spec(i, e.position, e.radius, spec))
        })
        .collect()
}

pub fn step_all(
    state: &mut State,
    c: &CompiledLevel,
    spin: bool,
    crouch: bool,
    sub: usize,
) -> f32 {
    if state.galaxy_enemies.is_empty() {
        return 0.0;
    }
    let mut reward = 0.0f32;
    let body_r = state.body_radius();
    let player_pos = state.position;
    let player_up = state.up;
    let player_facing = state.facing;

    for idx in 0..state.galaxy_enemies.len() {
        let enemy_id = state.galaxy_enemies[idx].enemy;
        if state.enemy_health[enemy_id] == 0 {
            state.galaxy_enemies[idx].proj_pos = None;
            continue;
        }

        if !super::actor_ai::dedicated(state.galaxy_enemies[idx].behavior.as_str()) {
            let pound = crouch && state.velocity.dot(state.up) < -10.0;
            reward += super::actor_ai::tick(state, c, idx, spin && sub == 0, pound);
            continue;
        }

        let g = &mut state.galaxy_enemies[idx];
        g.phase += DT;
        if g.cooldown > 0.0 {
            g.cooldown = (g.cooldown - DT).max(0.0);
        }

        // Update active ranged projectile (Kameck)
        let mut proj_hit_offset: Option<Vec3> = None;
        if let Some(ppos) = g.proj_pos {
            let next_p = ppos + g.proj_vel * DT;
            g.proj_ttl -= DT;
            let off = player_pos - next_p;
            if off.length() < body_r + 0.45 {
                proj_hit_offset = Some(off);
                g.proj_pos = None;
            } else if g.proj_ttl <= 0.0 {
                g.proj_pos = None;
            } else {
                g.proj_pos = Some(next_p);
            }
        }

        let to_player = player_pos - g.position;
        let dist_player = to_player.length();

        match g.behavior.as_str() {
            "homing_killer" | "magnum_killer" => {
                if !g.active {
                    g.position = g.home;
                    g.velocity = Vec3::ZERO;
                    if g.cooldown <= 0.0 && dist_player < g.detect_radius && dist_player > 1.0 {
                        g.active = true;
                        g.velocity = to_player.normalize() * g.speed;
                    }
                } else {
                    if dist_player > 0.25 {
                        let desired_dir = to_player.normalize();
                        let cur_dir = g.velocity.normalize_or_zero();
                        let alpha = (g.turn_rate * DT).min(1.0);
                        let new_dir =
                            (cur_dir * (1.0 - alpha) + desired_dir * alpha).normalize_or_zero();
                        g.velocity = new_dir * g.speed;
                    }
                    g.position += g.velocity * DT;
                    if g.position.distance(g.home) > g.detect_radius * 1.6 {
                        g.active = false;
                        g.position = g.home;
                        g.velocity = Vec3::ZERO;
                        g.cooldown = 2.5;
                    }
                }
            }
            "telesa" => {
                // Classic Boo: chases when player faces away, freezes when player looks at it.
                if dist_player < g.detect_radius && dist_player > 0.2 {
                    let dir_player_to_boo = (g.position - player_pos).normalize();
                    let looking_at_boo = player_facing.dot(dir_player_to_boo) > 0.25;
                    if !looking_at_boo {
                        g.velocity = to_player.normalize() * g.speed;
                        g.position += g.velocity * DT;
                    } else {
                        g.velocity = Vec3::ZERO;
                    }
                } else {
                    // Drift gently back toward home when player is far
                    let to_home = g.home - g.position;
                    if to_home.length() > 0.5 {
                        g.position += to_home.normalize() * (g.speed * 0.5) * DT;
                    }
                }
            }
            "kameck" => {
                // Magikoopa: hovers in a small local orbit and fires aimed magic bolts.
                let (t1, t2) = super::tangent(player_up);
                let target = g.home
                    + t1 * (g.phase * 1.4).cos() * g.patrol_radius
                    + t2 * (g.phase * 1.4).sin() * g.patrol_radius;
                let diff = target - g.position;
                if diff.length() > 0.05 {
                    g.position += diff.normalize() * g.speed.min(diff.length() / DT) * DT;
                }
                if g.proj_pos.is_none()
                    && g.cooldown <= 0.0
                    && dist_player < g.detect_radius
                    && dist_player > 1.0
                {
                    g.proj_pos = Some(g.position);
                    g.proj_vel = to_player.normalize() * 9.5;
                    g.proj_ttl = 3.2;
                    g.cooldown = 3.5;
                }
            }
            _ => {
                // "karon" / "punching_kinoko": tangent-plane patrol + close-range chase.
                let (t1, t2) = super::tangent(player_up);
                if dist_player < g.detect_radius
                    && g.position.distance(g.home) < g.detect_radius * 1.25
                {
                    let planar = to_player - player_up * to_player.dot(player_up);
                    if planar.length() > 0.1 {
                        g.velocity = planar.normalize() * g.speed;
                        g.position += g.velocity * DT;
                    }
                } else {
                    let target = g.home
                        + t1 * (g.phase * 1.2).cos() * g.patrol_radius
                        + t2 * (g.phase * 1.2).sin() * g.patrol_radius;
                    let diff = target - g.position;
                    if diff.length() > 0.05 {
                        g.velocity = diff.normalize() * (g.speed * 0.65);
                        g.position += g.velocity * DT;
                    }
                }
            }
        }

        let g_radius = g.radius;
        let offset = player_pos - g.position;
        let hit_body = offset.length() < body_r + g_radius;
        let stompable = g.stompable;
        let is_killer = matches!(g.behavior.as_str(), "homing_killer" | "magnum_killer");

        if let Some(poff) = proj_hit_offset {
            state.damage(poff);
        }
        if hit_body {
            let stomp =
                offset.dot(player_up) > g_radius * 0.35 && state.velocity.dot(player_up) < -1.0;
            if state.avatar.contact_attack() {
                state.enemy_health[enemy_id] = 0;
                state.enemy_kills += 1;
                reward += 0.5;
            } else if stompable
                && (stomp
                    || (spin && sub == 0)
                    || (crouch && state.velocity.dot(player_up) < -10.0))
                && state.invulnerable <= 0.0
            {
                state.enemy_health[enemy_id] = state.enemy_health[enemy_id].saturating_sub(1);
                state.velocity += player_up * (10.0 - state.velocity.dot(player_up));
                state.invulnerable = 0.25;
                if state.enemy_health[enemy_id] == 0 {
                    state.enemy_kills += 1;
                    reward += 0.5;
                }
            } else {
                state.damage(offset);
                if is_killer {
                    let g = &mut state.galaxy_enemies[idx];
                    g.active = false;
                    g.position = g.home;
                    g.velocity = Vec3::ZERO;
                    g.cooldown = 3.0;
                }
            }
        }
    }
    reward
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level::{Enemy, Level};

    fn base_level_with_enemy(behavior: &str, pos: Vec3) -> Level {
        let mut lvl = Level::load(std::path::Path::new("levels/tutorial.json")).unwrap();
        lvl.enemies.push(Enemy {
            id: format!("test_{behavior}"),
            kind: "goomba".into(),
            position: pos,
            radius: 0.65,
            health: 1,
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
            galaxy_ai: Some(GalaxyEnemySpec {
                behavior: behavior.into(),
                speed: 6.0,
                detect_radius: 20.0,
                patrol_radius: 2.0,
                turn_rate: 2.0,
                stompable: behavior != "homing_killer" && behavior != "telesa",
            }),
        });
        lvl
    }

    #[test]
    fn homing_killer_chases_player() {
        let lvl = base_level_with_enemy("homing_killer", Vec3::new(10.0, 1.0, 0.0));
        let c = CompiledLevel::new(lvl, "").unwrap();
        let mut s = State::new(&c, 0);
        let start_x = s.galaxy_enemies[0].position.x;
        for _ in 0..15 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(s.galaxy_enemies[0].position.x < start_x - 1.0);
    }

    #[test]
    fn telesa_boo_freezes_when_looked_at_and_chases_when_facing_away() {
        let lvl = base_level_with_enemy("telesa", Vec3::new(0.0, 1.0, 8.0));
        let c = CompiledLevel::new(lvl, "").unwrap();
        let mut s = State::new(&c, 0);
        // Face directly toward Boo (+Z) -> Boo must freeze
        s.facing = Vec3::new(0.0, 0.0, 1.0);
        let z0 = s.galaxy_enemies[0].position.z;
        for _ in 0..10 {
            s.step(&c, &[0.0; 5]);
        }
        assert!((s.galaxy_enemies[0].position.z - z0).abs() < 1e-3);
        // Face away (-Z) -> Boo must approach
        s.facing = Vec3::new(0.0, 0.0, -1.0);
        for _ in 0..15 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(s.galaxy_enemies[0].position.z < z0 - 0.5);
    }

    #[test]
    fn kameck_fires_projectile_within_range() {
        let lvl = base_level_with_enemy("kameck", Vec3::new(10.0, 2.0, 0.0));
        let c = CompiledLevel::new(lvl, "").unwrap();
        let mut s = State::new(&c, 0);
        for _ in 0..5 {
            s.step(&c, &[0.0; 5]);
        }
        assert!(s.galaxy_enemies[0].proj_pos.is_some());
    }
}
