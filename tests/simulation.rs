use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, ACTION_DIM, BODY_RADIUS, OBS_DIM},
};
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({
        "schema_version": 1, "id": "test", "name": "Integration fixture",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "max_steps": 3000,
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [100.0, 1.0, 100.0]}]
    })
}

fn compile(value: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value(value).unwrap(), "").unwrap()
}

fn run_batch(batch: &mut Batch, action: [f32; ACTION_DIM]) -> Vec<f32> {
    let n = batch.states.len();
    let actions: Vec<f32> = (0..n).flat_map(|_| action).collect();
    let mut obs = vec![0.0; n * OBS_DIM];
    batch.step(
        &actions,
        &mut obs,
        &mut vec![0.0; n],
        &mut vec![0; n],
        &mut vec![0; n],
    );
    obs
}

#[test]
fn serial_and_parallel_batches_reproduce_trajectories_after_reset() {
    let level: Level = serde_json::from_value(fixture()).unwrap();
    let mut serial = Batch::new(level.clone(), "", 1, 42).unwrap();
    let mut parallel = Batch::new(level, "", 65, 42).unwrap();
    let mut expected = Vec::new();
    for step in 0..100 {
        let action = [0.4, 0.2, if step % 30 == 8 { 1.0 } else { 0.0 }, 0.0, 0.0];
        let one = run_batch(&mut serial, action);
        let many = run_batch(&mut parallel, action);
        assert_eq!(&one, &many[..OBS_DIM]);
        expected.extend(one);
    }
    serial.reset(None, 42, &mut vec![0.0; OBS_DIM]);
    let mut replay = Vec::new();
    for step in 0..100 {
        replay.extend(run_batch(
            &mut serial,
            [0.4, 0.2, if step % 30 == 8 { 1.0 } else { 0.0 }, 0.0, 0.0],
        ));
    }
    assert_eq!(expected, replay);
}

#[test]
fn truncation_does_not_autoreset_and_masked_reset_preserves_other_episodes() {
    let mut value = fixture();
    value["max_steps"] = json!(2);
    let mut batch = Batch::new(serde_json::from_value(value).unwrap(), "", 2, 0).unwrap();
    run_batch(&mut batch, [1.0, 0.0, 0.0, 0.0, 0.0]);
    run_batch(&mut batch, [1.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(batch.states.iter().all(|s| s.truncated && !s.terminated));
    let end = batch.states[0].position;
    let time = batch.states[0].time;
    run_batch(&mut batch, [-1.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(batch.states[0].position, end);
    assert_eq!(batch.states[0].time, time);
    let mut observations = vec![0.0; 2 * OBS_DIM];
    batch.reset(Some(&[1, 0]), 55, &mut observations);
    assert_eq!(batch.states[0].steps, 0);
    assert!(!batch.states[0].truncated);
    assert_eq!(batch.states[1].steps, 2);
    assert!(batch.states[1].truncated);
    assert_eq!(batch.states[1].position, end);
}

#[test]
fn radial_gravity_supports_a_planet_and_jump_follows_local_up() {
    let mut value = fixture();
    value["spawn"]["position"] = json!([5.45, 0.0, 0.0]);
    value["platforms"] =
        json!([{"id": "planet", "shape": "sphere", "position": [0.0, 0.0, 0.0], "radius": 5.0}]);
    value["gravity_fields"] = json!([{
        "id": "planet_gravity", "kind": "point", "center": [0.0, 0.0, 0.0],
        "radius": 30.0, "strength": 28.0
    }]);
    let compiled = compile(value);
    assert!(
        (compiled.gravity_at(Vec3::new(0.0, 10.0, 0.0)) - Vec3::new(0.0, -28.0, 0.0)).length()
            < 1e-5
    );
    let mut state = State::new(&compiled, 0);
    for _ in 0..90 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.grounded);
    assert!((state.position.length() - (5.0 + BODY_RADIUS)).abs() < 0.01);
    assert!(state.up.dot(state.position.normalize()) > 0.999);
    state.step(&compiled, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    assert!(!state.grounded);
    assert!(state.position.x > 5.6);
    assert!(state.velocity.x > 8.0);
}

#[test]
fn red_coin_requirements_keep_a_star_locked_until_collection() {
    let mut value = fixture();
    value["collectibles"] = json!([
        {"id": "goal", "kind": "star", "position": [0.0, 0.5, 0.0], "requires": {"red_coins": 2, "coins": 4}},
        {"id": "red_a", "kind": "red_coin", "position": [3.0, 0.5, 0.0], "value": 2},
        {"id": "red_b", "kind": "red_coin", "position": [6.0, 0.5, 0.0], "value": 2}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.done() && !state.collected[0]);
    state.position = Vec3::new(3.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!((state.red_coins, state.coins), (1, 2));
    state.position = Vec3::new(0.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.collected[0]);
    state.position = Vec3::new(6.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!((state.red_coins, state.coins), (2, 4));
    state.position = Vec3::new(0.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.stars, 1);
    assert!(state.success && state.terminated && !state.truncated);
}

#[test]
fn stomping_an_enemy_bounces_and_side_contact_damages_once() {
    let mut value = fixture();
    value["enemies"] =
        json!([{"id": "goomba", "kind": "goomba", "position": [0.0, 0.5, 0.0], "radius": 0.5}]);
    let compiled = compile(value);
    let mut stomp = State::new(&compiled, 0);
    stomp.position = Vec3::new(0.0, 1.42, 0.0);
    stomp.velocity = Vec3::new(0.0, -5.0, 0.0);
    stomp.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(stomp.enemy_kills, 1);
    assert_eq!(stomp.enemy_health[0], 0);
    assert_eq!(stomp.health, 8);
    assert!(stomp.velocity.y > 8.0);
    let mut side = State::new(&compiled, 0);
    side.position = Vec3::new(0.8, BODY_RADIUS, 0.0);
    side.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(side.health, 6);
    assert_eq!(side.enemy_kills, 0);
    side.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(
        side.health, 6,
        "invulnerability must suppress repeated per-substep damage"
    );
}

#[test]
fn galaxy_spin_defeats_a_nearby_enemy_without_contact() {
    let mut value = fixture();
    value["physics_profile"] = json!("galaxy");
    value["enemies"] =
        json!([{"id": "goomba", "kind": "goomba", "position": [1.5, 0.5, 0.0], "radius": 0.5}]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(state.enemy_kills, 1);
    assert_eq!(state.health, 8);
}

#[test]
fn moving_and_rotating_platforms_carry_a_grounded_player() {
    for motion in [
        json!({"kind": "ping_pong", "axis": [1.0, 0.0, 0.0], "amplitude": 3.0, "speed": 1.0}),
        json!({"kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": 1.0}),
    ] {
        let mut value = fixture();
        value["spawn"]["position"] = json!([2.0, 0.45, 0.0]);
        value["platforms"][0]["size"] = json!([20.0, 1.0, 20.0]);
        value["platforms"][0]["motion"] = motion;
        let compiled = compile(value);
        let mut state = State::new(&compiled, 0);
        for _ in 0..30 {
            state.step(&compiled, &[0.0; ACTION_DIM]);
        }
        assert!(state.grounded);
        assert!((state.position.y - BODY_RADIUS).abs() < 0.01);
        assert!(state.position.distance(Vec3::new(2.0, BODY_RADIUS, 0.0)) > 1.0);
        let (center, rotation) = compiled.level.platforms[0].pose(state.time);
        let local = rotation.conjugate() * (state.position - center);
        assert!((local.x - 2.0).abs() < 0.05);
        assert!(local.z.abs() < 0.05);
    }
}

#[test]
fn tutorial_main_star_is_reachable_with_running_and_three_short_jumps() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/tutorial.json");
    let compiled = CompiledLevel::new(Level::load(path).unwrap(), "main").unwrap();
    let mut state = State::new(&compiled, 0);
    let jump_points = [6.8, 15.0, 22.0];
    let mut next_jump = 0;
    for _ in 0..300 {
        let jump = state.grounded
            && next_jump < jump_points.len()
            && state.position.x >= jump_points[next_jump];
        if jump {
            next_jump += 1;
        }
        state.step(
            &compiled,
            &[1.0, 0.0, if jump { 1.0 } else { 0.0 }, 0.0, 0.0],
        );
        if state.done() {
            break;
        }
    }
    assert!(
        state.success,
        "tutorial route failed at {:?}, jumps={next_jump}, health={}",
        state.position, state.health
    );
    assert_eq!(state.stars, 1);
}

#[test]
fn tutorial_coin_mission_is_reachable_by_recovering_coins_after_each_jump() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/tutorial.json");
    let compiled = CompiledLevel::new(Level::load(path).unwrap(), "coin_route").unwrap();
    let mut state = State::new(&compiled, 42);
    let stages = [
        Some(6.8),
        None,
        Some(11.0),
        Some(15.0),
        None,
        Some(20.0),
        Some(22.0),
        None,
        Some(26.0),
        Some(32.0),
    ];
    let mut stage = 0;
    let mut jump_started = false;
    for _ in 0..1200 {
        if stage >= stages.len() {
            break;
        }
        let mut jump = false;
        let move_x = if let Some(target) = stages[stage] {
            let action =
                (0.6 * (target - state.position.x) - 0.12 * state.velocity.x).clamp(-1.0, 1.0);
            if (target - state.position.x).abs() < 0.18
                && state.velocity.x.abs() < 0.8
                && state.grounded
            {
                stage += 1;
            }
            action
        } else {
            if !jump_started {
                jump = true;
                jump_started = true;
            } else if state.grounded {
                stage += 1;
                jump_started = false;
            }
            1.0
        };
        let move_z = (-0.6 * state.position.z - 0.12 * state.velocity.z).clamp(-1.0, 1.0);
        state.step(
            &compiled,
            &[move_x, move_z, if jump { 1.0 } else { 0.0 }, 0.0, 0.0],
        );
        if state.done() {
            break;
        }
    }
    assert!(
        state.success,
        "coin mission failed at {:?}, stage={stage}, coins={}",
        state.position, state.coins
    );
    assert_eq!(state.coins, 10);
    assert_eq!(state.stars, 1);
}

#[test]
fn ordered_waypoints_gate_rewards_and_unlock_star_requirements() {
    let mut value = fixture();
    value["waypoints"] = json!([
        {"id": "route_1", "position": [2.0, 0.45, 0.0], "radius": 0.5, "reward": 1.0, "ordered": true},
        {"id": "route_2", "position": [4.0, 0.45, 0.0], "radius": 0.5, "reward": 2.0, "ordered": true}
    ]);
    value["collectibles"] = json!([
        {"id": "goal", "kind": "star", "position": [6.0, 0.45, 0.0], "requires": {"waypoints": 2}}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);

    state.position = Vec3::new(4.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.visited_waypoints[1]);
    assert_eq!(state.next_waypoint, 0);

    state.position = Vec3::new(2.0, BODY_RADIUS, 0.0);
    let reward = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(state.visited_waypoints[0]);
    assert_eq!(state.next_waypoint, 1);
    assert!((reward - 0.998).abs() < 1e-4);

    state.position = Vec3::new(6.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.success && !state.collected[0]);

    state.position = Vec3::new(4.0, BODY_RADIUS, 0.0);
    let reward = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(state.visited_waypoints[1]);
    assert_eq!(state.next_waypoint, 2);
    assert!((reward - 1.998).abs() < 1e-4);

    state.position = Vec3::new(6.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(state.success && state.collected[0]);
}

#[test]
fn waypoint_rewards_are_granted_only_once_and_guide_observation() {
    let mut value = fixture();
    value["waypoints"] = json!([
        {"id": "bonus", "position": [2.0, 0.45, 0.0], "radius": 0.5, "reward": 1.5, "ordered": true}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    let mut observation = vec![0.0; OBS_DIM];
    state.observe(&compiled, &mut observation);
    assert!((observation[18] - 2.0 / 50.0).abs() < 1e-5);

    state.position = Vec3::new(2.0, BODY_RADIUS, 0.0);
    let reward = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!((reward - 1.498).abs() < 1e-4);
    let reward = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!((reward + 0.002).abs() < 1e-4);
    assert_eq!(state.json(&compiled)["waypoints"], json!(["bonus"]));
}

#[test]
fn spawn_waypoint_starts_after_completed_route_without_free_rewards() {
    let mut value = fixture();
    value["variants"] = json!([
        {"id": "segment", "spawn_waypoint": "route_2", "goal_star": "goal"}
    ]);
    value["default_variant"] = json!("segment");
    value["waypoints"] = json!([
        {"id": "route_1", "position": [2.0, 0.45, 0.0], "reward": 1.0, "ordered": true},
        {"id": "route_2", "position": [4.0, 0.45, 0.0], "reward": 1.0, "ordered": true, "spawn": true, "respawn": true, "yaw": 1.2},
        {"id": "route_3", "position": [6.0, 0.45, 0.0], "reward": 1.0, "ordered": true}
    ]);
    value["collectibles"] = json!([
        {"id": "goal", "kind": "star", "position": [8.0, 0.45, 0.0], "requires": {"waypoints": 2}}
    ]);
    let compiled = compile(value);
    let state = State::new(&compiled, 42);
    assert_eq!(state.position, Vec3::new(4.0, BODY_RADIUS, 0.0));
    assert_eq!(state.waypoint_count(), 2);
    assert_eq!(state.next_waypoint, 2);
    assert_eq!(state.deaths, 0);
    let snapshot = state.json(&compiled);
    assert_eq!(snapshot["waypoints"], json!(["route_1", "route_2"]));
    assert_eq!(snapshot["next_waypoint"], json!("route_3"));
    assert_eq!(snapshot["respawn_waypoint"], json!("route_2"));
}

#[test]
fn respawn_waypoint_restores_health_and_preserves_route_progress() {
    let mut value = fixture();
    value["waypoints"] = json!([
        {"id": "checkpoint", "position": [2.0, 0.45, 0.0], "reward": 1.0, "ordered": true, "respawn": true}
    ]);
    value["hazards"] = json!([
        {"id": "void", "kind": "kill", "position": [4.0, 0.45, 0.0], "size": [1.0, 2.0, 2.0]}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    state.position = Vec3::new(2.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(state.visited_waypoints[0]);

    state.position = Vec3::new(4.0, BODY_RADIUS, 0.0);
    state.health = 2;
    let reward = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.done());
    assert_eq!(state.health, 8);
    assert_eq!(state.deaths, 1);
    assert_eq!(state.position, Vec3::new(2.0, BODY_RADIUS, 0.0));
    assert!(state.visited_waypoints[0]);
    assert!((reward + 5.002).abs() < 1e-4);

    let mut without_checkpoint = State::new(&compiled, 0);
    without_checkpoint.position = Vec3::new(4.0, BODY_RADIUS, 0.0);
    without_checkpoint.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(without_checkpoint.terminated);
    assert_eq!(without_checkpoint.deaths, 0);
}

#[test]
fn invalid_spawn_waypoint_references_are_rejected() {
    let mut value = fixture();
    value["waypoints"] = json!([
        {"id": "checkpoint", "position": [2.0, 0.45, 0.0], "spawn": true}
    ]);
    value["variants"] = json!([
        {"id": "ambiguous", "spawn": {"position": [0.0, 0.45, 0.0]}, "spawn_waypoint": "checkpoint"}
    ]);
    assert!(serde_json::from_value::<Level>(value.clone())
        .unwrap()
        .validate()
        .is_err());
    value["variants"] = json!([
        {"id": "unknown", "spawn_waypoint": "missing"}
    ]);
    assert!(serde_json::from_value::<Level>(value)
        .unwrap()
        .validate()
        .is_err());
}

fn pound_onto_floor(compiled: &CompiledLevel, state: &mut State, x: f32, z: f32) {
    state.position = Vec3::new(x, 2.0, z);
    state.velocity = Vec3::ZERO;
    state.grounded = false;
    state.step(compiled, &[0.0, 0.0, 0.0, 1.0, 0.0]);
    for _ in 0..60 {
        if state.grounded {
            break;
        }
        state.step(compiled, &[0.0, 0.0, 0.0, 1.0, 0.0]);
    }
}

#[test]
fn ground_pound_switch_spawns_linked_coin_only_after_activation() {
    let mut value = fixture();
    value["switches"] = json!([
        {"id": "blue_switch", "kind": "ground_pound", "position": [0.0, 0.0, 0.0], "radius": 1.0}
    ]);
    value["collectibles"] = json!([
        {"id": "blue_coin", "kind": "coin", "position": [6.0, 0.45, 0.0], "radius": 0.6,
         "spawn": {"trigger": "switch", "source": "blue_switch", "at": "authored", "lifetime_steps": 40}}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    assert!(!state.collectible_spawned[0]);

    // Standing on the coin's authored position does nothing while it is dormant.
    state.position = Vec3::new(6.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.collected[0] && state.coins == 0);

    // Diving through the switch's reach does nothing until the pound lands.
    state.position = Vec3::new(0.0, 1.6, 0.0);
    state.velocity = Vec3::ZERO;
    state.grounded = false;
    state.step(&compiled, &[0.0, 0.0, 0.0, 1.0, 0.0]);
    assert_eq!(state.activated_switches, vec![false]);
    pound_onto_floor(&compiled, &mut state, 0.0, 0.0);
    assert_eq!(state.activated_switches, vec![true]);
    assert!(state.collectible_spawned[0]);
    assert_eq!(state.collectible_positions[0], Vec3::new(6.0, 0.45, 0.0));

    let snapshot = state.json(&compiled);
    assert_eq!(snapshot["activated_switches"], json!(["blue_switch"]));
    assert_eq!(snapshot["spawned_collectibles"], json!(["blue_coin"]));

    // The timer starts at activation and expires an uncollected coin permanently.
    state.position = Vec3::new(-20.0, BODY_RADIUS, 0.0);
    for _ in 0..60 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(!state.collectible_spawned[0] && state.expired_collectibles[0]);
    pound_onto_floor(&compiled, &mut state, 0.0, 0.0);
    assert!(
        !state.collectible_spawned[0],
        "a switch fires only once per episode"
    );

    // Reset clears every dynamic state.
    let fresh = State::new(&compiled, 0);
    assert_eq!(fresh.activated_switches, vec![false]);
    assert!(!fresh.expired_collectibles[0]);
}

#[test]
fn breakable_box_releases_loot_once_at_its_position() {
    let mut value = fixture();
    value["breakables"] = json!([
        {"id": "box", "kind": "box", "position": [3.0, 0.5, 0.0], "size": [1.0, 1.0, 1.0]}
    ]);
    value["collectibles"] = json!([
        {"id": "box_coin", "kind": "coin", "position": [0.0, 0.45, 0.0], "radius": 0.6, "value": 3,
         "spawn": {"trigger": "breakable", "source": "box", "at": "source"}}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    assert!(!state.collectible_spawned[0] && !state.broken_breakables[0]);

    // Walking into a box without a ground pound does not break it.
    state.position = Vec3::new(3.0, 0.5, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(!state.broken_breakables[0]);

    pound_onto_floor(&compiled, &mut state, 3.0, 0.0);
    assert!(state.broken_breakables[0]);
    assert!(state.collectible_spawned[0]);
    assert_eq!(state.collectible_positions[0], Vec3::new(3.0, 0.5, 0.0));
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!(state.collected[0]);
    assert_eq!(state.coins, 3);

    let coins = state.coins;
    pound_onto_floor(&compiled, &mut state, 3.0, 0.0);
    assert_eq!(state.coins, coins, "loot appears only once");
    assert_eq!(state.json(&compiled)["broken_breakables"], json!(["box"]));
}

#[test]
fn requirement_spawn_places_loot_at_player_and_gates_success() {
    let mut value = fixture();
    value["collectibles"] = json!([
        {"id": "coin_a", "kind": "coin", "position": [2.0, 0.45, 0.0], "radius": 0.6, "value": 2},
        {"id": "hundred_star", "kind": "star", "position": [30.0, 0.45, 0.0], "radius": 0.6,
         "requires": {"coins": 2},
         "spawn": {"trigger": "requirements", "at": "player"}}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    assert!(state.collectible_spawned[0] && !state.collectible_spawned[1]);
    state.position = Vec3::new(2.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.coins, 2);
    // The star appears at the player and is collected in the same action.
    assert_eq!(state.collectible_positions[1].x, 2.0);
    assert!(state.collected[1] && state.success);
}

#[test]
fn raised_requirement_star_needs_pickup_and_keeps_its_spawn_anchor() {
    let mut value = fixture();
    value["physics_profile"] = json!("mario64_ds");
    value["collectibles"] = json!([
        {"id": "coins_99", "kind": "coin", "position": [0.0, 0.45, 0.0], "value": 99},
        {"id": "coin_100", "kind": "coin", "position": [3.0, 0.45, 0.0]},
        {"id": "hundred_star", "kind": "star", "position": [30.0, 0.45, 0.0],
         "requires": {"coins": 100},
         "spawn": {"trigger": "requirements", "at": "player", "offset": [0.0, 3.0, 0.0]}}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.coins, 99);
    assert!(!state.collectible_spawned[2] && !state.success);
    state.position = Vec3::new(3.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.coins, 100);
    let star = state.collectible_positions[2];
    assert!((star - state.position - Vec3::Y * 3.0).length() < 1e-5);
    assert!(state.collectible_spawned[2] && !state.collected[2] && !state.success);
    // A live star stays at its one-shot spawn point as the player moves away.
    let mut replay = state.clone();
    state.position.x = 5.0;
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.collectible_positions[2], star);
    state = replay.clone();
    for frame in 0..120 {
        let action = [0.0, 0.0, if frame < 20 { 1.0 } else { 0.0 }, 0.0, 0.0];
        state.step(&compiled, &action);
        replay.step(&compiled, &action);
        assert_eq!(state.json(&compiled), replay.json(&compiled));
        if state.success {
            break;
        }
    }
    assert!(
        state.success && state.collected[2],
        "the player must jump to collect it"
    );
}

#[test]
fn nonfinite_collectible_spawn_offset_is_rejected() {
    let mut value = fixture();
    value["collectibles"] = json!([
        {"id": "star", "kind": "star", "position": [0.0, 0.45, 0.0],
         "spawn": {"trigger": "requirements", "at": "player"}}
    ]);
    let mut level: Level = serde_json::from_value(value).unwrap();
    level.collectibles[0].spawn.as_mut().unwrap().offset.y = f32::INFINITY;
    assert!(level.validate().unwrap_err().contains("spawn offset"));
}

#[test]
fn invalid_dynamic_spawn_references_are_rejected() {
    let mut value = fixture();
    value["collectibles"] = json!([
        {"id": "coin", "kind": "coin", "position": [1.0, 0.45, 0.0],
         "spawn": {"trigger": "switch", "source": "missing"}}
    ]);
    assert!(serde_json::from_value::<Level>(value.clone())
        .unwrap()
        .validate()
        .is_err());
    value["switches"] = json!([
        {"id": "s", "kind": "ground_pound", "position": [0.0, 0.0, 0.0]}
    ]);
    value["collectibles"] = json!([
        {"id": "coin", "kind": "coin", "position": [1.0, 0.45, 0.0],
         "spawn": {"trigger": "switch", "source": "s", "at": "player"}}
    ]);
    assert!(serde_json::from_value::<Level>(value)
        .unwrap()
        .validate()
        .is_err());
}

#[test]
fn purple_coins_count_separately_unlock_a_star_and_variants_limit_time() {
    let mut value = fixture();
    value["variants"] = json!([{"id": "comet", "max_steps": 5, "goal_star": "star"}]);
    value["collectibles"] = json!([
        {"id": "p1", "kind": "purple_coin", "position": [1.0, 0.45, 0.0], "radius": 0.6},
        {"id": "p2", "kind": "purple_coin", "position": [3.0, 0.45, 0.0], "radius": 0.6},
        {"id": "b1", "kind": "blue_coin", "position": [5.0, 0.45, 0.0], "radius": 0.6},
        {"id": "star", "kind": "star", "position": [0.0, 0.45, 3.0], "radius": 0.6,
         "requires": {"purple_coins": 2},
         "spawn": {"trigger": "requirements", "at": "authored"}}
    ]);
    let compiled =
        CompiledLevel::new(serde_json::from_value(value.clone()).unwrap(), "comet").unwrap();
    assert_eq!(compiled.max_steps, 5);
    let mut state = State::new(&compiled, 0);
    assert!(!state.collectible_spawned[3]);
    state.position = Vec3::new(1.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!((state.purple_coins, state.coins), (1, 0));
    assert!(!state.collectible_spawned[3]);
    state.position = Vec3::new(3.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!(state.purple_coins, 2);
    assert!(
        state.collectible_spawned[3],
        "star appears at 2 purple coins"
    );
    assert_eq!(state.json(&compiled)["purple_coins"], json!(2));
    state.position = Vec3::new(5.0, BODY_RADIUS, 0.0);
    state.step(&compiled, &[0.0; ACTION_DIM]);
    assert_eq!((state.blue_coins, state.coins), (1, 0));
    for _ in 0..2 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.truncated, "variant time limit applies");
}

fn route_fixture() -> Value {
    let mut value = fixture();
    value["reward"] =
        json!({"route": {"points": [[0.0, 0.45, 0.0], [30.0, 0.45, 0.0]], "weight": 0.05}});
    value
}

fn run(
    state: &mut State,
    compiled: &CompiledLevel,
    action: [f32; ACTION_DIM],
    steps: usize,
) -> f32 {
    (0..steps).map(|_| state.step(compiled, &action)).sum()
}

#[test]
fn route_reward_pays_new_progress_once_and_only_inside_the_corridor() {
    let compiled = compile(route_fixture());
    let mut state = State::new(&compiled, 0);
    assert_eq!(state.route_progress, 0.0);
    let forward = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 40);
    let coast = run(&mut state, &compiled, [0.0; ACTION_DIM], 60);
    let progress = state.route_progress;
    assert!(progress > 0.1 && progress < 1.0, "progress {progress}");
    // base cost is -0.002 per action; the rest is 0.05 per meter of high-water progress
    let expected = -0.002 * 100.0 + 0.05 * 30.0 * progress;
    assert!(
        (forward + coast - expected).abs() < 1e-3,
        "{} vs {expected}",
        forward + coast
    );
    // going back pays nothing and never lowers the high-water mark
    run(&mut state, &compiled, [-1.0, 0.0, 0.0, 0.0, 0.0], 25);
    assert_eq!(state.route_progress, progress);
}

#[test]
fn route_reward_ignores_positions_outside_the_corridor() {
    let mut value = fixture();
    value["reward"] =
        json!({"route": {"points": [[0.0, 0.45, 20.0], [30.0, 0.45, 20.0]], "corridor": 3.0}});
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    let total = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 40);
    assert_eq!(state.route_progress, 0.0);
    assert!((total - (-0.002 * 40.0)).abs() < 1e-4);
}

#[test]
fn an_anchor_spawn_starts_partway_along_the_route_without_payment() {
    let mut value = route_fixture();
    value["spawn"]["position"] = json!([15.0, 0.45, 0.0]);
    let compiled = compile(value);
    let state = State::new(&compiled, 0);
    assert!((state.route_progress - 0.5).abs() < 1e-3);
}

#[test]
fn novelty_pays_each_new_cell_once_and_respects_the_budget() {
    let mut value = fixture();
    value["reward"] = json!({"novelty": {"cell": 2.0, "bonus": 0.1}});
    let compiled = compile(value.clone());
    let mut state = State::new(&compiled, 0);
    let still = run(&mut state, &compiled, [0.0; ACTION_DIM], 10);
    assert_eq!(state.novelty_cells, 1);
    assert!((still - (-0.02 + 0.1)).abs() < 1e-4, "{still}");
    let mut state = State::new(&compiled, 0);
    let moving = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 60);
    assert!(state.novelty_cells >= 4, "cells {}", state.novelty_cells);
    assert!((moving - (-0.002 * 60.0 + 0.1 * state.novelty_cells as f32)).abs() < 1e-3);
    value["reward"]["novelty"]["budget"] = json!(0.25);
    let capped = compile(value);
    let mut state = State::new(&capped, 0);
    let paid = run(&mut state, &capped, [1.0, 0.0, 0.0, 0.0, 0.0], 60);
    assert!((paid - (-0.002 * 60.0 + 0.25)).abs() < 1e-3, "{paid}");
}

#[test]
fn novelty_revisits_decay_and_a_new_episode_clears_the_cells() {
    let mut value = fixture();
    value["reward"] = json!({"novelty": {"cell": 4.0, "bonus": 0.2, "revisit_decay": 0.5}});
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    let first = state.step(&compiled, &[0.0; ACTION_DIM]);
    let second = state.step(&compiled, &[0.0; ACTION_DIM]);
    assert!((first - (-0.002 + 0.2)).abs() < 1e-5);
    assert!((second - (-0.002 + 0.1)).abs() < 1e-5);
    let fresh = State::new(&compiled, 0);
    assert_eq!(fresh.novelty_cells, 0);
}

fn goal_fixture(reward: Value) -> Value {
    let mut value = fixture();
    value["collectibles"] = json!([{"id": "goal", "kind": "star", "position": [20.0, 0.5, 0.0]}]);
    value["variants"] = json!([{"id": "v", "goal_star": "goal"}]);
    value["default_variant"] = json!("v");
    if !reward.is_null() {
        value["reward"] = reward;
    }
    value
}

#[test]
fn best_mode_goal_progress_pays_only_new_closest_approaches() {
    let compiled = compile(goal_fixture(
        json!({"goal_progress": {"mode": "best", "weight": 0.5}}),
    ));
    let mut state = State::new(&compiled, 0);
    let toward = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 20);
    assert!(toward > 0.5, "approach reward {toward}");
    run(&mut state, &compiled, [-1.0, 0.0, 0.0, 0.0, 0.0], 20);
    let wobble = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 10);
    assert!(
        wobble < 0.0,
        "re-approaching old ground must not pay: {wobble}"
    );
}

#[test]
fn default_reward_is_unchanged_and_the_goal_weight_can_be_turned_off() {
    let plain = compile(goal_fixture(Value::Null));
    let empty = compile(goal_fixture(json!({})));
    let off = compile(goal_fixture(json!({"goal_progress": {"weight": 0.0}})));
    let (mut a, mut b, mut c) = (
        State::new(&plain, 0),
        State::new(&empty, 0),
        State::new(&off, 0),
    );
    let ra = run(&mut a, &plain, [1.0, 0.0, 0.0, 0.0, 0.0], 20);
    let rb = run(&mut b, &empty, [1.0, 0.0, 0.0, 0.0, 0.0], 20);
    let rc = run(&mut c, &off, [1.0, 0.0, 0.0, 0.0, 0.0], 20);
    assert_eq!(ra, rb);
    assert!(ra > rc);
    assert!((rc - (-0.002 * 20.0)).abs() < 1e-4);
}

#[test]
fn an_explicit_target_replaces_the_goal_star_for_approach_reward() {
    let mut value = fixture();
    value["reward"] = json!({"goal_progress": {"weight": 0.1, "target": [15.0, 0.45, 0.0]}});
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    let toward = run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 20);
    assert!(toward > 0.0, "{toward}");
    let mut obs = vec![0.0; OBS_DIM];
    state.observe(&compiled, &mut obs);
    assert!(obs[21] > 0.0, "the target distance is observed");
}

#[test]
fn idle_limit_truncates_only_without_progress() {
    let mut value = fixture();
    value["reward"] = json!({"idle_steps": 20});
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    run(&mut state, &compiled, [0.0; ACTION_DIM], 19);
    assert!(!state.truncated);
    run(&mut state, &compiled, [0.0; ACTION_DIM], 1);
    assert!(state.truncated && !state.terminated);
    let mut value = route_fixture();
    value["reward"]["idle_steps"] = json!(20);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    run(&mut state, &compiled, [1.0, 0.0, 0.0, 0.0, 0.0], 60);
    assert!(!state.truncated, "route progress keeps the episode alive");
}

#[test]
fn variant_reward_overrides_individual_level_keys() {
    let mut value = fixture();
    value["reward"] = json!({"novelty": {"bonus": 0.1}, "idle_steps": 5});
    value["variants"] = json!([
        {"id": "base"},
        {"id": "quiet", "reward": {"novelty": {"bonus": 0.0}}}
    ]);
    value["default_variant"] = json!("base");
    let level: Level = serde_json::from_value(value).unwrap();
    let base = CompiledLevel::new(level.clone(), "base").unwrap();
    let quiet = CompiledLevel::new(level, "quiet").unwrap();
    let (mut a, mut b) = (State::new(&base, 0), State::new(&quiet, 0));
    let ra = a.step(&base, &[0.0; ACTION_DIM]);
    let rb = b.step(&quiet, &[0.0; ACTION_DIM]);
    assert!(ra > rb + 0.09);
    run(&mut b, &quiet, [0.0; ACTION_DIM], 5);
    assert!(
        b.truncated,
        "the level's idle limit still applies to the overriding variant"
    );
}

#[test]
fn invalid_reward_settings_are_rejected() {
    for bad in [
        json!({"route": {"points": [[0.0, 0.0, 0.0]]}}),
        json!({"route": {"points": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}}),
        json!({"route": {"points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "corridor": 0.0}}),
        json!({"novelty": {"cell": 0.0}}),
        json!({"novelty": {"revisit_decay": 1.5}}),
        json!({"goal_progress": {"mode": "sideways"}}),
    ] {
        let mut value = fixture();
        value["reward"] = bad.clone();
        let level: Level = serde_json::from_value(value).unwrap();
        assert!(level.validate().is_err(), "{bad} should be rejected");
    }
}

#[test]
fn slide_terrain_accelerates_down_slopes_while_default_terrain_does_not() {
    let mut value = fixture();
    value["platforms"] = json!([{"id": "ramp", "position": [0.0, 0.0, 0.0], "size": [80.0, 1.0, 30.0],
        "rotation": [0.0, 0.0, 0.5]}]);
    value["spawn"]["position"] = json!([0.0, 3.0, 0.0]);
    value["bounds"]["min"] = json!([-100.0, -100.0, -100.0]);
    let plain = compile(value.clone());
    value["terrain"] = json!("slide");
    let slide = compile(value);
    let (mut a, mut b) = (State::new(&plain, 0), State::new(&slide, 0));
    for _ in 0..100 {
        a.step(&plain, &[0.0; ACTION_DIM]);
        b.step(&slide, &[0.0; ACTION_DIM]);
    }
    assert!(
        a.velocity.length() < 5.0,
        "default terrain speed {}",
        a.velocity.length()
    );
    assert!(
        b.velocity.length() > 12.0,
        "slide speed {}",
        b.velocity.length()
    );
    assert!(
        b.position.x < -10.0,
        "slides down the slope: {}",
        b.position.x
    );
    // steering turns the slide instead of stopping it
    let before = b.velocity.length();
    for _ in 0..15 {
        b.step(&slide, &[0.0, 1.0, 0.0, 0.0, 0.0]);
    }
    assert!(b.velocity.length() > 0.8 * before);
}

fn water_fixture() -> Value {
    let mut value = fixture();
    value["platforms"] =
        json!([{"id": "bed", "position": [0.0, -20.5, 0.0], "size": [100.0, 1.0, 100.0]}]);
    value["spawn"]["position"] = json!([0.0, 5.0, 0.0]);
    value["water"] = json!([{"id": "sea", "depth": 40.0,
        "vertices": [[-50.0, 0.0, -50.0], [50.0, 0.0, -50.0], [0.0, 0.0, 50.0]], "triangles": [[0, 1, 2]]}]);
    value
}

#[test]
fn water_slows_sinking_and_a_jump_press_is_a_swim_stroke() {
    let wet = compile(water_fixture());
    let mut dry_value = water_fixture();
    dry_value.as_object_mut().unwrap().remove("water");
    let dry = compile(dry_value);
    assert!(wet.in_water(Vec3::new(0.0, -1.0, 0.0)));
    assert!(!wet.in_water(Vec3::new(0.0, 1.0, 0.0)));
    assert!(
        !wet.in_water(Vec3::new(0.0, -45.0, 0.0)),
        "deeper than the water depth"
    );
    assert!(
        !wet.in_water(Vec3::new(80.0, -1.0, 0.0)),
        "outside the surface triangle"
    );
    let (mut a, mut b) = (State::new(&wet, 0), State::new(&dry, 0));
    for _ in 0..60 {
        a.step(&wet, &[0.0; ACTION_DIM]);
    }
    for _ in 0..25 {
        b.step(&dry, &[0.0; ACTION_DIM]);
    }
    assert!(a.in_water && !b.in_water);
    assert!(a.velocity.y.abs() < 3.0, "sinks gently: {}", a.velocity.y);
    assert!(b.velocity.y < -15.0, "falls freely: {}", b.velocity.y);
    let before = a.position.y;
    a.step(&wet, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    assert!(a.velocity.y > 4.0, "stroke: {}", a.velocity.y);
    for _ in 0..10 {
        a.step(&wet, &[0.0; ACTION_DIM]);
    }
    assert!(a.position.y > before, "the stroke lifts the swimmer");
    // swimming is slower than running on land
    let mut c = State::new(&wet, 0);
    for _ in 0..90 {
        c.step(&wet, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert!(c.velocity.x.abs() <= 6.5, "swim speed {}", c.velocity.x);
}

#[test]
fn invalid_water_is_rejected() {
    let mut value = water_fixture();
    value["water"][0]["triangles"] = json!([[0, 1, 9]]);
    let level: Level = serde_json::from_value(value).unwrap();
    assert!(level.validate().is_err());
}

fn collapse_fixture(spawn_x: f32) -> Value {
    let mut value = fixture();
    value["platforms"] =
        json!([{"id": "bed", "position": [0.0, -30.5, 0.0], "size": [200.0, 1.0, 200.0]}]);
    value["spawn"]["position"] = json!([spawn_x, 0.6, 0.0]);
    value["meshes"] = json!([{
        "id": "tile", "collapse": {"seconds": 2.0},
        "vertices": [[-5.0, 0.0, -5.0], [5.0, 0.0, 5.0], [5.0, 0.0, -5.0], [-5.0, 0.0, 5.0]],
        "triangles": [[0, 1, 2], [0, 3, 1]]
    }]);
    value
}

#[test]
fn a_collapse_mesh_holds_for_its_time_after_being_stood_on_and_then_vanishes_for_good() {
    let compiled = compile(collapse_fixture(0.0));
    let mut state = State::new(&compiled, 0);
    for _ in 0..40 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(
        state.grounded && state.position.y > 0.3,
        "standing at {}",
        state.position.y
    );
    assert!(state.json(&compiled)["collapsed_meshes"]
        .as_array()
        .unwrap()
        .is_empty());
    for _ in 0..40 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    // 80 actions = 2.67 s since landing: the 2 s timer has run out
    assert!(
        !state.grounded && state.position.y < -0.5,
        "falling at {}",
        state.position.y
    );
    assert_eq!(state.json(&compiled)["collapsed_meshes"][0], "tile");
    for _ in 0..30 {
        state.step(&compiled, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    }
    assert!(
        state.position.y < -2.0,
        "it never comes back: {}",
        state.position.y
    );
}

#[test]
fn a_collapse_mesh_that_nobody_stands_on_stays() {
    let compiled = compile(collapse_fixture(60.0));
    let mut state = State::new(&compiled, 0);
    for _ in 0..200 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.json(&compiled)["collapsed_meshes"]
        .as_array()
        .unwrap()
        .is_empty());
}

fn clone_fixture(kind: &str) -> Value {
    let mut value = fixture();
    value["clones"] = json!([{"id": "echo", "delay_seconds": 1.0, "kind": kind, "radius": 0.5}]);
    value
}

#[test]
fn a_replay_clone_follows_the_players_path_after_its_delay_and_hurts_on_contact() {
    let compiled = compile(clone_fixture("damage"));
    let mut state = State::new(&compiled, 0);
    for _ in 0..20 {
        state.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert!(
        state.json(&compiled)["clone_positions"]
            .as_object()
            .unwrap()
            .is_empty(),
        "no clone yet"
    );
    for _ in 0..30 {
        state.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let clone_x = state.json(&compiled)["clone_positions"]["echo"][0]
        .as_f64()
        .unwrap();
    assert!(
        clone_x > 0.0 && clone_x < f64::from(state.position.x) - 1.0,
        "the clone trails by about a second: {clone_x}"
    );
    assert_eq!(state.health, 8);
    for _ in 0..80 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(
        state.health < 8,
        "the clone catches up with a standing player"
    );
    assert!(!state.terminated);
}

#[test]
fn a_killing_replay_clone_ends_the_episode_on_contact() {
    let compiled = compile(clone_fixture("kill"));
    let mut state = State::new(&compiled, 0);
    for _ in 0..20 {
        state.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    for _ in 0..100 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.terminated && !state.success);
}

#[test]
fn invalid_collapse_and_clone_settings_are_rejected() {
    let mut value = collapse_fixture(0.0);
    value["meshes"][0]["collapse"]["seconds"] = json!(0.0);
    assert!(serde_json::from_value::<Level>(value)
        .unwrap()
        .validate()
        .is_err());
    for bad in [
        json!({"id": "c", "delay_seconds": 0.0}),
        json!({"id": "c", "kind": "eat"}),
        json!({"id": "c", "radius": -1.0}),
    ] {
        let mut value = fixture();
        value["clones"] = json!([bad]);
        assert!(serde_json::from_value::<Level>(value)
            .unwrap()
            .validate()
            .is_err());
    }
}

fn fludd_fixture(nozzle: Option<&str>) -> Value {
    let mut value = fixture();
    value["physics_profile"] = json!("sunshine");
    value["spawn"]["position"] = json!([0.0, 0.45, 0.0]);
    if let Some(nozzle) = nozzle {
        value["fludd"] = json!({"nozzle": nozzle, "water_max": 100.0});
    }
    value
}

const JUMP: [f32; ACTION_DIM] = [0.0, 0.0, 1.0, 0.0, 0.0];
const HOLD: [f32; ACTION_DIM] = [0.0, 0.0, 1.0, 0.0, 1.0];

#[test]
fn hover_slows_the_fall_spends_water_and_is_absent_without_fludd() {
    let with = compile(fludd_fixture(Some("hover")));
    let without = compile(fludd_fixture(None));
    let (mut a, mut b) = (State::new(&with, 0), State::new(&without, 0));
    assert_eq!(a.water, 100.0);
    assert_eq!(b.water, 0.0);
    for _ in 0..5 {
        a.step(&with, &[0.0; ACTION_DIM]);
        b.step(&without, &[0.0; ACTION_DIM]);
    }
    for _ in 0..3 {
        a.step(&with, &JUMP);
        b.step(&without, &JUMP);
    }
    for _ in 0..30 {
        a.step(&with, &HOLD);
        b.step(&without, &HOLD);
    }
    assert!(a.water < 100.0 && a.water > 0.0, "water {}", a.water);
    assert!(
        a.position.y > b.position.y + 1.0,
        "hovering {} vs {}",
        a.position.y,
        b.position.y
    );
    assert_eq!(b.water, 0.0, "no FLUDD: the button does nothing");
    // with an empty tank the hover stops working: the fall is no longer limited
    a.water = 0.0;
    let mut fastest = 0.0_f32;
    for _ in 0..12 {
        a.step(&with, &HOLD);
        fastest = fastest.min(a.velocity.y);
    }
    assert!(
        fastest < -4.0 || a.grounded,
        "falls freely again: {fastest}"
    );
}

#[test]
fn rocket_charges_on_the_ground_then_launches_and_costs_water() {
    let compiled = compile(fludd_fixture(Some("rocket")));
    let mut state = State::new(&compiled, 0);
    for _ in 0..5 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.grounded);
    let mut peak = 0.0_f32;
    for _ in 0..60 {
        state.step(&compiled, &[0.0, 0.0, 0.0, 0.0, 1.0]);
        peak = peak.max(state.position.y);
    }
    assert!(peak > 5.0, "rocket peak {peak}");
    assert!(
        state.water < 70.0,
        "the launch spends water: {}",
        state.water
    );
}

#[test]
fn turbo_runs_faster_and_refills_restore_the_tank() {
    let compiled = compile(fludd_fixture(Some("turbo")));
    let plain = compile(fludd_fixture(None));
    let (mut a, mut b) = (State::new(&compiled, 0), State::new(&plain, 0));
    for _ in 0..40 {
        a.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 1.0]);
        b.step(&plain, &[1.0, 0.0, 0.0, 0.0, 1.0]);
    }
    assert!(
        a.velocity.x > b.velocity.x + 4.0,
        "{} vs {}",
        a.velocity.x,
        b.velocity.x
    );
    assert!(a.water < 100.0);
    let mut value = fludd_fixture(Some("turbo"));
    value["refills"] = json!([{"id": "puddle", "position": [0.0, 0.45, 0.0], "radius": 1.5}]);
    let refill = compile(value);
    let mut state = State::new(&refill, 0);
    state.water = 10.0;
    state.step(&refill, &[0.0; ACTION_DIM]);
    assert_eq!(state.water, 100.0);
}

#[test]
fn invalid_fludd_settings_are_rejected() {
    for bad in [json!({"nozzle": "squirt"}), json!({"water_max": 0.0})] {
        let mut value = fludd_fixture(None);
        value["fludd"] = bad;
        assert!(serde_json::from_value::<Level>(value)
            .unwrap()
            .validate()
            .is_err());
    }
}

fn sunshine_fixture() -> Value {
    let mut value = fixture();
    value["physics_profile"] = json!("sunshine");
    value["gravity"] = json!({"mode": "uniform", "vector": [0.0, -36.0, 0.0]});
    value["bounds"] = json!({"min": [-100.0, -100.0, -100.0], "max": [100.0, 1000.0, 100.0]});
    value
}

fn horizontal_speed(state: &State) -> f32 {
    Vec3::new(state.velocity.x, 0.0, state.velocity.z).length()
}

#[test]
fn sunshine_run_follows_the_games_run_parameters() {
    let compiled = compile(sunshine_fixture());
    let mut state = State::new(&compiled, 0);
    for _ in 0..10 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    for _ in 0..60 {
        state.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    // mMaxSpeed 32 units per update at 0.3 m/s per unit
    assert!(
        (horizontal_speed(&state) - 9.6).abs() < 0.6,
        "full stick {}",
        horizontal_speed(&state)
    );
    let mut half = State::new(&compiled, 0);
    for _ in 0..10 {
        half.step(&compiled, &[0.0; ACTION_DIM]);
    }
    for _ in 0..60 {
        half.step(&compiled, &[0.5, 0.0, 0.0, 0.0, 0.0]);
    }
    // the stick magnitude is quadratic: half the stick is a quarter of the speed
    assert!(
        (horizontal_speed(&half) - 2.4).abs() < 0.6,
        "half stick {}",
        horizontal_speed(&half)
    );
    for _ in 0..12 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(
        horizontal_speed(&state) < 0.5,
        "mDecBrake stops Mario within a few updates"
    );
}

#[test]
fn sunshine_jumps_use_the_games_forces_and_a_terminal_fall_speed() {
    let compiled = compile(sunshine_fixture());
    let mut state = State::new(&compiled, 0);
    for _ in 0..10 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    let floor = state.position.y;
    let mut apex = floor;
    state.step(&compiled, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    for _ in 0..60 {
        state.step(&compiled, &[0.0, 0.0, 1.0, 0.0, 0.0]);
        apex = apex.max(state.position.y);
    }
    // a standing first jump: vy = 42 units = 12.6 m/s under 36 m/s^2
    assert!(
        (apex - floor - 12.6 * 12.6 / 72.0).abs() < 0.3,
        "apex {}",
        apex - floor
    );
    let mut falling = State::new(&compiled, 0);
    falling.position.y = 300.0;
    let mut fastest = 0.0_f32;
    for _ in 0..200 {
        falling.step(&compiled, &[0.0; ACTION_DIM]);
        fastest = fastest.min(falling.velocity.y);
    }
    assert!(
        (fastest + 22.5).abs() < 0.3,
        "terminal fall speed {fastest}"
    );
}

#[test]
fn sunshine_swimming_floats_with_the_feet_below_the_surface() {
    let mut value = sunshine_fixture();
    value["platforms"] =
        json!([{"id": "bed", "position": [0.0, -20.5, 0.0], "size": [100.0, 1.0, 100.0]}]);
    value["spawn"]["position"] = json!([0.0, -0.9, 0.0]);
    value["water"] = json!([{"id": "sea", "depth": 40.0,
        "vertices": [[-50.0, 0.0, -50.0], [50.0, 0.0, -50.0], [0.0, 0.0, 50.0]], "triangles": [[0, 1, 2]]}]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    // below the float zone the net buoyancy lifts Mario only slowly (about 0.13 m/s), up to the feet-depth limit
    for _ in 0..240 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    assert!(state.in_water);
    // buoyancy holds the feet 0.8 m below the surface: the center sits about 0.35 m under it
    assert!(
        state.position.y > -0.5 && state.position.y < -0.2,
        "floats at {}",
        state.position.y
    );
    let before = state.position.x;
    for _ in 0..120 {
        state.step(&compiled, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let speed = (state.position.x - before) / 4.0;
    assert!(
        speed > 1.5 && speed < 4.0,
        "swim speed {speed} m/s (about 2.9)"
    );
}

#[test]
fn sunshine_hover_rises_to_the_hover_height_and_turbo_pins_the_dash_speed() {
    let mut value = sunshine_fixture();
    value["fludd"] = json!({"nozzle": "hover", "water_max": 100.0});
    let compiled = compile(value.clone());
    let mut state = State::new(&compiled, 0);
    for _ in 0..10 {
        state.step(&compiled, &[0.0; ACTION_DIM]);
    }
    state.step(&compiled, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    state.step(&compiled, &[0.0, 0.0, 0.0, 0.0, 1.0]);
    let entry = state.position.y;
    let mut apex = entry;
    for _ in 0..90 {
        state.step(&compiled, &[0.0, 0.0, 0.0, 0.0, 1.0]);
        apex = apex.max(state.position.y);
    }
    // mHHoverHeight 230 units above where the hover started
    assert!(
        apex - entry > 1.6 && apex - entry < 2.6,
        "hover rise {}",
        apex - entry
    );
    assert!(state.water > 0.0 && state.water < 100.0);
    value["fludd"] = json!({"nozzle": "turbo", "water_max": 100.0});
    let turbo = compile(value);
    let mut state = State::new(&turbo, 0);
    for _ in 0..10 {
        state.step(&turbo, &[0.0; ACTION_DIM]);
    }
    for _ in 0..30 {
        state.step(&turbo, &[1.0, 0.0, 0.0, 0.0, 1.0]);
    }
    // mDashMax 80 units
    assert!(
        (horizontal_speed(&state) - 24.0).abs() < 1.0,
        "turbo {}",
        horizontal_speed(&state)
    );
}
