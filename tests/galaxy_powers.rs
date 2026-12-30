//! Super Mario Galaxy 1 & 2 power-up laws (`player_physics.galaxy_powers`), ported from Petari
//! (`MarioConst.cpp:385-480`, `FireMarioBall.cpp`).
use glam::Vec3;
use mario_rl::{
    avatar::PowerUp,
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const REST: [f32; 5] = [0.0; 5];

fn arena(galaxy_powers: bool, with_enemy: bool) -> CompiledLevel {
    let enemies = if with_enemy {
        json!([{"id": "goomba", "kind": "goomba", "position": [8.0, 0.5, 0.0], "radius": 0.6, "health": 1}])
    } else {
        json!([])
    };
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "galaxy_powers_test",
        "name": "Galaxy Powers Test",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-50.0, -50.0, -50.0], "max": [50.0, 50.0, 50.0]},
        "platforms": [
            {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [80.0, 1.0, 80.0]}
        ],
        "enemies": enemies,
        "player_physics": {"galaxy_powers": galaxy_powers}
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

#[test]
fn bee_mario_rises_at_3mps_for_2s_and_glides_at_3mps() {
    let c = arena(true, false);
    let mut s = State::new(&c, 0);
    s.avatar.power = PowerUp::Bee;
    s.position = Vec3::new(0.0, 8.0, 0.0);
    s.grounded = false;
    s.velocity = Vec3::ZERO;
    // Hold A + stick right for 30 controls (1.0 s): energy drops to ~0.5, vy caps at 3.0 m/s, vx <= 4.8 m/s.
    for _ in 0..30 {
        s.step(&c, &[1.0, 0.0, 1.0, 0.0, 0.0]);
    }
    assert!(
        (s.velocity.y - 3.0).abs() < 0.2,
        "expected 3.0 m/s Bee rise, got {}",
        s.velocity.y
    );
    assert!(
        s.velocity.x <= 4.85,
        "expected Bee air speed <= 4.8 m/s, got {}",
        s.velocity.x
    );
    assert!(
        (s.avatar.energy - 0.5).abs() < 0.08,
        "expected ~0.5 Bee meter after 1 s, got {}",
        s.avatar.energy
    );
    // Release A -> free glide descent caps at -3.0 m/s (`mBeeFreeDropMaxSpd`), NOT -21 m/s.
    for _ in 0..45 {
        s.step(&c, &REST);
    }
    assert!(
        s.velocity.y >= -3.15 && s.velocity.y < -1.5,
        "expected gentle Bee glide cap (-3.0 m/s), got {}",
        s.velocity.y
    );
}

#[test]
fn boo_mario_floats_within_6mps_and_vanishes_for_90_frames_on_spin() {
    let c = arena(true, false);
    let mut s = State::new(&c, 0);
    s.avatar.power = PowerUp::Boo;
    s.position = Vec3::new(0.0, 5.0, 0.0);
    s.grounded = false;
    // Press spin -> activates mTeresaWallThroughTime (90 frames = 1.5 s).
    s.step(&c, &[1.0, 0.0, 1.0, 0.0, 1.0]);
    assert!(
        (s.avatar.ability_seconds - 1.5).abs() < 0.1,
        "expected 1.5 s Boo vanish timer, got {}",
        s.avatar.ability_seconds
    );
    for _ in 0..20 {
        s.step(&c, &[1.0, 0.0, 1.0, 0.0, 0.0]);
    }
    assert!(
        s.velocity.x <= 6.05 && s.velocity.x > 5.0,
        "expected Boo horizontal cap 6.0 m/s, got {}",
        s.velocity.x
    );
    assert!(
        s.velocity.y > 1.0,
        "expected Boo upward float, got {}",
        s.velocity.y
    );
}

#[test]
fn fire_mario_throws_bouncing_18mps_fireballs_capped_at_two_that_defeat_enemies() {
    let c = arena(true, true);
    let mut s = State::new(&c, 0);
    s.avatar.power = PowerUp::Fire;
    s.avatar.seconds_left = 20.0;
    s.facing = Vec3::X;
    // Settle on floor, then throw a fireball toward the goomba at x = 8.0.
    for _ in 0..4 {
        s.step(&c, &REST);
    }
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.avatar.projectiles.len(), 1);
    let vx0 = s.avatar.projectiles[0].velocity.x;
    assert!(
        (vx0 - 18.0).abs() < 0.5,
        "expected FireMarioBall 18.0 m/s, got {vx0}"
    );
    // Let fireball bounce along the floor (`cBoundReduction = 0.9`) and kill the goomba at x = 8.0!
    let mut bounced_up = false;
    for _ in 0..25 {
        s.step(&c, &REST);
        if let Some(p) = s.avatar.projectiles.first() {
            if p.velocity.y > 1.0 {
                bounced_up = true;
            }
        }
        if s.enemy_kills > 0 {
            break;
        }
    }
    assert!(
        bounced_up,
        "FireMarioBall must bounce upward off the floor instead of dying"
    );
    assert_eq!(
        s.enemy_kills, 1,
        "bouncing FireMarioBall must defeat enemy at x=8"
    );

    // Verify 2-fireball cap (`FIREBALL_MAX_ACTIVE = 2`).
    for _ in 0..3 {
        s.avatar.cooldown = 0.0;
        s.step(&c, &REST);
        s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    }
    assert!(
        s.avatar.projectiles.len() <= 2,
        "Galaxy Fire Mario must cap active fireballs at 2, got {}",
        s.avatar.projectiles.len()
    );
}

#[test]
fn default_off_preserves_legacy_power_up_speeds() {
    let c = arena(false, false);
    let mut s = State::new(&c, 0);
    s.avatar.power = PowerUp::Fire;
    s.avatar.seconds_left = 20.0;
    s.facing = Vec3::X;
    for _ in 0..4 {
        s.step(&c, &REST);
    }
    s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(s.avatar.projectiles.len(), 1);
    assert!((s.avatar.projectiles[0].velocity.x - 22.0).abs() < 0.5);
}

#[test]
fn spring_mario_auto_hops_at_13_2_and_super_jumps_at_36_0_with_hopper_speed_cap() {
    let c = arena(true, false);
    let mut s = State::new(&c, 0);
    s.avatar.power = PowerUp::Spring;
    s.avatar.seconds_left = 0.0;
    for _ in 0..4 {
        s.step(&c, &REST);
    }
    // Auto-hop without holding A: launches near 13.2 m/s (22.0 u/f) and caps horizontal at 6.0 m/s.
    let mut normal_peak = 0.0f32;
    let mut max_vx = 0.0f32;
    for _ in 0..40 {
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
        normal_peak = normal_peak.max(s.position.y);
        max_vx = max_vx.max(s.velocity.x.abs());
    }
    assert!(
        normal_peak > 2.5 && normal_peak < 5.0,
        "expected normal Spring hop peak ~3.5 m, got {normal_peak}"
    );
    assert!(
        max_vx <= 6.1,
        "expected Spring horizontal cap 6.0 m/s, got {max_vx}"
    );

    // Hold A across landing: super coil jump launches at 36.0 m/s (60.0 u/f) -> much higher peak.
    let mut super_peak = 0.0f32;
    for _ in 0..80 {
        s.step(&c, &[0.0, 0.0, 1.0, 0.0, 0.0]);
        super_peak = super_peak.max(s.position.y);
    }
    assert!(
        super_peak > normal_peak + 8.0,
        "expected Spring super jump >> normal hop ({super_peak} vs {normal_peak})"
    );
}

#[test]
fn ice_and_rainbow_mario_use_petari_durations_and_speeds() {
    let mut level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "ice_rainbow",
        "name": "Ice and Rainbow",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 50.0, 50.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [100.0, 1.0, 100.0]}],
        "collectibles": [
            {"id": "ice", "kind": "ice_flower", "position": [0.0, 0.5, 0.0], "radius": 0.75},
            {"id": "star", "kind": "rainbow_star", "position": [10.0, 0.5, 0.0], "radius": 0.75}
        ],
        "player_physics": {"galaxy_powers": true}
    }))
    .unwrap();
    let c = CompiledLevel::new(level.clone(), "").unwrap();
    let mut s = State::new(&c, 0);
    s.step(&c, &REST);
    assert_eq!(s.avatar.power, PowerUp::Ice);
    assert!(
        (s.avatar.seconds_left - 20.0).abs() < 0.2,
        "expected 20 s Ice timer, got {}",
        s.avatar.seconds_left
    );

    level.collectibles[0].position = Vec3::new(-20.0, 0.5, 0.0);
    level.collectibles[1].position = Vec3::new(0.0, 0.5, 0.0);
    let c2 = CompiledLevel::new(level, "").unwrap();
    let mut s2 = State::new(&c2, 0);
    s2.step(&c2, &REST);
    assert_eq!(s2.avatar.power, PowerUp::Rainbow);
    assert!(
        (s2.avatar.seconds_left - 20.0).abs() < 0.2,
        "expected 20 s Rainbow timer, got {}",
        s2.avatar.seconds_left
    );
    for _ in 0..25 {
        s2.step(&c2, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert!(
        s2.velocity.x > 10.5 && s2.velocity.x <= 11.8,
        "expected Rainbow Mario 1.5x run ~11.7 m/s, got {}",
        s2.velocity.x
    );
}
