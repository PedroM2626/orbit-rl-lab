use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn ds_policy_without_y_walks_slower_than_the_running_default() {
    fn travel(walking: bool) -> f32 {
        let mut level = flat_arena("mario64_ds");
        level["player_physics"] = json!({"ds_motion": true, "ds_walk_only": walking});
        let c = compile(level);
        let mut s = State::new(&c, 0);
        for _ in 0..10 {
            s.step(&c, &[0.0; 5]);
        }
        for _ in 0..50 {
            s.step(&c, &[0., -1., 0., 0., 0.]);
        }
        -s.position.z
    }
    let (walk, run) = (travel(true), travel(false));
    assert!(walk > 0. && walk < run, "walk={walk} run={run}");
}

fn flat_arena(profile: &str) -> Value {
    json!({
        "schema_version": 1,
        "id": format!("invariant_{profile}"),
        "name": "Physics invariants fixture",
        "physics_profile": profile,
        "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "bounds": {"min": [-50.0, -20.0, -50.0], "max": [50.0, 40.0, 50.0]},
        "platforms": [
            {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}
        ]
    })
}

#[test]
fn non_finite_actions_never_poison_state_across_all_profiles() {
    let malformed: [[f32; 5]; 4] = [
        [f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN],
        [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.0,
            f32::NAN,
        ],
        [1e30, -1e30, 1.0, 1.0, 1.0],
        [0.5, -0.5, 1.0, 0.0, 1.0],
    ];
    for profile in ["mario64", "mario64_ds", "galaxy", "sunshine"] {
        let c = compile(flat_arena(profile));
        let mut s = State::new(&c, 0);
        for step_idx in 0..24 {
            let act = malformed[step_idx % malformed.len()];
            let r = s.step(&c, &act);
            assert!(
                r.is_finite(),
                "{profile}: non-finite reward at step {step_idx}"
            );
            assert!(
                s.position.is_finite(),
                "{profile}: non-finite pos {:?}",
                s.position
            );
            assert!(
                s.velocity.is_finite(),
                "{profile}: non-finite vel {:?}",
                s.velocity
            );
            assert!(s.up.is_finite() && (s.up.length() - 1.0).abs() < 1e-3);
            let mut obs = [0.0_f32; 64];
            s.observe(&c, &mut obs);
            assert!(
                obs.iter().all(|v| v.is_finite()),
                "{profile}: non-finite observation at step {step_idx}"
            );
        }
    }
}

#[test]
fn high_speed_motion_stops_at_thin_wall_without_tunneling() {
    let c = compile(json!({
        "schema_version": 1,
        "id": "thin_wall_sweep",
        "name": "Continuous sweep anti-tunneling check",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 1.0, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "bounds": {"min": [-20.0, -10.0, -20.0], "max": [30.0, 20.0, 20.0]},
        "platforms": [
            {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [40.0, 1.0, 20.0]},
            {"id": "thin_wall", "position": [3.0, 2.0, 0.0], "size": [0.15, 5.0, 10.0]}
        ]
    }));
    let mut s = State::new(&c, 0);
    // Launch directly into the 0.15 m thin wall at high speed (45 m/s -> 0.375 m per 1/120 s substep > 0.45 * radius)
    s.position = Vec3::new(2.0, 1.2, 0.0);
    s.velocity = Vec3::new(45.0, 0.0, 0.0);
    s.grounded = false;
    for _ in 0..8 {
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert!(
        s.position.x < 3.0,
        "character tunneled through thin wall: x={}",
        s.position.x
    );
}

#[test]
fn snapshot_clone_and_determinism_are_bit_exact() {
    let c = compile(flat_arena("galaxy"));
    let mut a = State::new(&c, 42);
    let mut b = State::new(&c, 42);
    let seq: [[f32; 5]; 6] = [
        [1.0, 0.0, 1.0, 0.0, 0.0],
        [0.7, 0.7, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 1.0],
        [0.5, 0.5, 0.0, 1.0, 0.0],
    ];
    for step in 0..18 {
        let act = seq[step % seq.len()];
        let ra = a.step(&c, &act);
        let rb = b.step(&c, &act);
        assert_eq!(ra.to_bits(), rb.to_bits());
        if step == 9 {
            let snap = a.clone();
            // Advance a further, then restore from snapshot and verify bit-exact replay
            for extra in 0..6 {
                a.step(&c, &seq[(step + extra) % seq.len()]);
            }
            a = snap;
        }
    }
    assert_eq!(a.position, b.position);
    assert_eq!(a.velocity, b.velocity);
}

#[test]
fn radial_gravity_keeps_unit_up_and_bounded_speed() {
    let c = compile(json!({
        "schema_version": 1,
        "id": "radial_planet_invariants",
        "name": "Spherical planet gravity invariants",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 11.0, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "gravity_fields": [{
            "id": "planet_g",
            "shape": "sphere",
            "region_center": [0.0, 0.0, 0.0],
            "radius": 30.0,
            "kind": "point",
            "center": [0.0, 0.0, 0.0],
            "strength": 25.0,
            "priority": 10
        }],
        "bounds": {"min": [-40.0, -40.0, -40.0], "max": [40.0, 40.0, 40.0]},
        "platforms": [
            {"id": "planet", "shape": "sphere", "position": [0.0, 0.0, 0.0], "radius": 10.0}
        ]
    }));
    let mut s = State::new(&c, 0);
    for step in 0..90 {
        let act = if step % 15 == 0 {
            [1.0, 0.0, 1.0, 0.0, 0.0]
        } else {
            [1.0, 0.0, 0.0, 0.0, 0.0]
        };
        s.step(&c, &act);
        assert!(s.position.is_finite() && s.velocity.is_finite());
        assert!(
            (s.up.length() - 1.0).abs() < 1e-3,
            "up vector lost unit norm: {:?}",
            s.up
        );
        assert!(
            s.velocity.length() <= 65.01,
            "speed exceeded 65 m/s cap: {}",
            s.velocity.length()
        );
    }
}

#[test]
fn group_body_collision_separates_overlapping_marl_agents_and_exchanges_impulse() {
    use mario_rl::sim::{Batch, OBS_DIM};

    let level: Level = serde_json::from_value(flat_arena("galaxy")).unwrap();
    let mut batch = Batch::new(level, "", 4, 0).unwrap();
    // Two overlapping agents approaching head-on inside arena 0; arena 1 stays separated.
    batch.states[0].position = Vec3::new(0.0, 0.55, 0.0);
    batch.states[0].velocity = Vec3::new(5.0, 0.0, 0.0);
    batch.states[1].position = Vec3::new(0.4, 0.55, 0.0);
    batch.states[1].velocity = Vec3::new(-5.0, 0.0, 0.0);
    batch.states[2].position = Vec3::new(0.0, 0.55, 0.0);
    batch.states[3].position = Vec3::new(5.0, 0.55, 0.0);

    let mut obs = vec![0.0_f32; 4 * OBS_DIM];
    let contacts = batch.collide_groups(2, 0.45, 0.5, &mut obs).unwrap();
    assert_eq!(contacts, 1);
    let sep = (batch.states[1].position - batch.states[0].position).length();
    assert!(
        sep >= 0.899,
        "agents still overlapping after collide_groups: {sep}"
    );
    assert!(
        batch.states[0].velocity.x < 0.0,
        "agent 0 should bounce left"
    );
    assert!(
        batch.states[1].velocity.x > 0.0,
        "agent 1 should bounce right"
    );
}

#[test]
fn heterogeneous_batch_characters_preserve_distinct_physics_across_resets() {
    use mario_rl::sim::{Batch, OBS_DIM};

    let level: Level = serde_json::from_value(flat_arena("mario64_ds")).unwrap();
    let mut batch = Batch::new(level, "", 4, 0).unwrap();
    let mut obs = vec![0.0_f32; 4 * OBS_DIM];
    // Assign Mario(0), Luigi(1), Wario(2), Yoshi(3) in the same batch and reset once.
    batch.set_characters(&[0, 1, 2, 3], &mut obs).unwrap();
    batch.reset(None, 7, &mut obs);
    assert_eq!(
        batch.states[1].avatar.base_character,
        mario_rl::avatar::Character::Luigi
    );
    assert_eq!(
        batch.states[2].avatar.base_character,
        mario_rl::avatar::Character::Wario
    );
    assert_eq!(
        batch.states[3].avatar.base_character,
        mario_rl::avatar::Character::Yoshi
    );

    // Identical jump controls for all 4 slots: Luigi must reach a higher apex than Wario.
    let jump_actions: Vec<f32> = [0.0, 0.0, 1.0, 0.0, 0.0].repeat(4);
    let hold_actions: Vec<f32> = [0.0, 0.0, 0.0, 0.0, 0.0].repeat(4);
    let mut rewards = vec![0.0_f32; 4];
    let mut term = vec![0_u8; 4];
    let mut trunc = vec![0_u8; 4];
    let mut max_y = [0.0_f32; 4];
    for step in 0..32 {
        let act = if step == 4 {
            &jump_actions
        } else {
            &hold_actions
        };
        batch.step(act, &mut obs, &mut rewards, &mut term, &mut trunc);
        for (slot, s) in batch.states.iter().enumerate() {
            max_y[slot] = max_y[slot].max(s.position.y);
        }
    }
    assert!(
        max_y[1] > max_y[2] + 0.1,
        "Luigi apex ({}) should exceed Wario apex ({})",
        max_y[1],
        max_y[2]
    );
}

#[test]
fn galaxy_floor_stick_prevents_artificial_slope_sliding() {
    // Tilted 22-deg ramp: default Galaxy slides downhill; galaxy_floor_stick=true holds still.
    let make = |stick: bool| {
        compile(json!({
            "schema_version": 1,
            "id": "galaxy_slope_stick",
            "name": "Galaxy slope stick test",
            "physics_profile": "galaxy",
            "player_physics": {"galaxy_floor_stick": stick},
            "spawn": {"position": [0.0, 2.0, 0.0]},
            "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
            "bounds": {"min": [-30.0, -20.0, -30.0], "max": [30.0, 30.0, 30.0]},
            "platforms": [
                {"id": "ramp", "position": [0.0, 0.0, 0.0], "size": [20.0, 1.0, 20.0], "rotation": [0.0, 0.0, -0.38]}
            ]
        }))
    };
    let c_off = make(false);
    let c_on = make(true);
    let mut s_off = State::new(&c_off, 0);
    let mut s_on = State::new(&c_on, 0);
    // Settle onto the tilted ramp first, then verify zero subsequent idle downhill drift.
    for _ in 0..20 {
        s_off.step(&c_off, &[0.0; 5]);
        s_on.step(&c_on, &[0.0; 5]);
    }
    let x_on_landed = s_on.position.x;
    let x_off_landed = s_off.position.x;
    for _ in 0..45 {
        s_off.step(&c_off, &[0.0; 5]);
        s_on.step(&c_on, &[0.0; 5]);
    }
    assert!(s_on.grounded, "sticky Galaxy player should remain grounded");
    let drift_on = (s_on.position.x - x_on_landed).abs();
    let drift_off = s_off.position.x - x_off_landed;
    assert!(
        drift_on < 0.005,
        "galaxy_floor_stick should prevent idle downhill drift after landing, got drift={}",
        drift_on
    );
    assert!(
        drift_off > 1.0,
        "legacy default must stay unchanged (drifting downhill), got drift={}",
        drift_off
    );
}

#[test]
fn random_initial_phase_s_diversifies_platform_phase_without_affecting_default() {
    let make = |phase_s: f32| {
        compile(json!({
            "schema_version": 1,
            "id": "phase_dr_test",
            "name": "Initial platform phase DR check",
            "physics_profile": "galaxy",
            "player_physics": {"random_initial_phase_s": phase_s},
            "spawn": {"position": [0.0, 1.0, 0.0]},
            "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
            "bounds": {"min": [-20.0, -20.0, -20.0], "max": [20.0, 20.0, 20.0]},
            "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [20.0, 1.0, 20.0]}]
        }))
    };
    let c0 = make(0.0);
    let c30 = make(30.0);
    assert_eq!(State::new(&c0, 0).time, 0.0);
    assert_eq!(State::new(&c0, 99).time, 0.0);
    let t0 = State::new(&c30, 0).time;
    let t1 = State::new(&c30, 1).time;
    let t2 = State::new(&c30, 2).time;
    assert_eq!(t0, 0.0);
    assert!((0.0..30.0).contains(&t1) && (0.0..30.0).contains(&t2));
    assert_ne!(t1, t2);
    assert_eq!(State::new(&c30, 1).steps, 0);
}

#[test]
fn galaxy_foot_walks_over_a_step_and_stops_at_a_wall() {
    let make = |foot: Value| {
        compile(json!({
            "schema_version": 1,
            "id": "galaxy_foot",
            "name": "Galaxy foot contact",
            "physics_profile": "galaxy",
            "player_physics": foot,
            "spawn": {"position": [0.0, 0.5, 0.0]},
            "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
            "bounds": {"min": [-60.0, -20.0, -30.0], "max": [60.0, 30.0, 30.0]},
            "platforms": [
                {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [40.0, 1.0, 20.0]},
                {"id": "step", "position": [12.0, -0.2, 0.0], "size": [14.0, 1.0, 20.0]},
                {"id": "wall", "position": [18.0, 1.0, 0.0], "size": [2.0, 2.0, 20.0]}
            ]
        }))
    };
    let level = make(json!({"galaxy_floor_stick": true, "galaxy_foot": {}}));
    let mut foot = State::new(&level, 0);
    for _ in 0..20 {
        foot.step(&level, &[0.0; 5]);
    }
    for _ in 0..150 {
        foot.step(&level, &[1.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(foot.grounded, "the foot keeps its floor over the step");
    }
    assert!(
        (foot.position.y - 0.75).abs() < 0.01,
        "the foot stands on the step, got {}",
        foot.position
    );
    assert!(
        (foot.position.x - 16.55).abs() < 0.05,
        "the wall still stops the body, got {}",
        foot.position
    );
}

#[test]
fn galaxy_foot_rides_a_rotating_slab_without_losing_it() {
    let level = compile(json!({
        "schema_version": 1,
        "id": "galaxy_foot_slab",
        "name": "Galaxy foot on a turning slab",
        "physics_profile": "galaxy",
        "player_physics": {"galaxy_floor_stick": true, "galaxy_foot": {}},
        "spawn": {"position": [3.0, 1.0, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-30.0, -20.0, -30.0], "max": [30.0, 30.0, 30.0]},
        "platforms": [
            {"id": "slab", "position": [0.0, 0.0, 0.0], "size": [20.0, 1.0, 20.0],
             "motion": {"kind": "rotate", "axis": [0.0, 0.0, 1.0], "speed": 0.2, "phase": 0.0}}
        ]
    }));
    let mut state = State::new(&level, 0);
    for _ in 0..10 {
        state.step(&level, &[0.0; 5]);
    }
    for _ in 0..60 {
        state.step(&level, &[0.0; 5]);
        assert!(state.grounded, "the slab drops away from under the foot");
    }
    // The point carried by the slab, seen from its centre, keeps its distance.
    let foot = state.position - glam::Vec3::Y * 0.45;
    let expected = (3.0_f32.powi(2) + 0.5_f32.powi(2)).sqrt();
    assert!(
        (foot.length() - expected).abs() < 0.05,
        "the foot slid on the slab: {} against {}",
        foot.length(),
        expected
    );
}

/// A Galaxy arena with the measured flight, a long floor and, past z = -30, the void.
fn galaxy_flight_arena(extra: Value) -> CompiledLevel {
    let mut level = flat_arena("galaxy");
    level["bounds"] = json!({"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]});
    level["platforms"][0]["size"] = json!([60.0, 1.0, 300.0]);
    level["player_physics"] = json!({
        "galaxy_air": {},
        "long_jump_speed": 9.5, "long_jump_forward": 10.0, "long_jump_multiplier": 0.0,
        "long_jump_preserve_speed": true,
        "long_jump_gravity_scale": 17.1 / 25.0, "air_gravity_scale": 32.4 / 25.0,
        "ground_response": {
            "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0, "top_speed": 7.8,
            "crouch_keeps_run_above": 4.0, "undriven_drag": 2.92,
            "activation": {"delay": 0.061, "rise_time": 0.17, "release_controls": 1, "release_drag": 6.4}
        }
    });
    for (key, value) in extra.as_object().unwrap() {
        level[key] = value.clone();
    }
    compile(level)
}

/// Runs to full speed, then long jumps. Returns the level speed and the height speed of every
/// control until he lands or 90 controls have passed, and the state.
fn long_jump(c: &CompiledLevel) -> (Vec<(f32, f32)>, State, f32) {
    let mut s = State::new(c, 0);
    for _ in 0..80 {
        s.step(c, &[0., -1., 0., 0., 0.]);
    }
    for _ in 0..3 {
        s.step(c, &[0., -1., 0., 1., 0.]);
    }
    let run = -s.velocity.z;
    s.step(c, &[0., -1., 1., 1., 0.]);
    assert!(!s.grounded, "the long jump did not start");
    let mut flight = Vec::new();
    while !s.grounded && flight.len() < 90 {
        flight.push((-s.velocity.z, s.velocity.y));
        s.step(c, &[0., -1., 0., 0., 0.]);
    }
    (flight, s, run)
}

#[test]
fn galaxy_flight_leans_at_the_top_and_only_slows_over_a_floor() {
    let floor = long_jump(&galaxy_flight_arena(json!({}))).0;
    let top = floor.iter().position(|step| step.1 <= 0.0).unwrap();
    // The stick adds 0.0765 m/s a frame on the way up, then 1.16 m/s once around the top.
    assert!((floor[5].0 - floor[4].0 - 0.153).abs() < 0.01, "{floor:?}");
    let around = floor[top + 1].0 - floor[top - 3].0;
    assert!((1.0..1.9).contains(&around), "{around} {floor:?}");
    assert!(
        floor.last().unwrap().0 < floor[top + 2].0,
        "a floor below slows him: {floor:?}"
    );
    let void = long_jump(&galaxy_flight_arena(json!({
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 34.0]}]
    })))
    .0;
    let top = void.iter().position(|step| step.1 <= 0.0).unwrap();
    assert!(
        void[top + 20].0 > void[top + 2].0 + 2.0,
        "nothing slows him over the void: {void:?}"
    );
}

#[test]
fn galaxy_landing_goes_on_with_the_run_of_the_takeoff() {
    let c = galaxy_flight_arena(json!({}));
    let (flight, mut s, run) = long_jump(&c);
    assert!(flight.last().unwrap().0 > 10.0);
    for _ in 0..2 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
    }
    let landed = -s.velocity.z;
    assert!(
        landed < run && landed > 0.6 * run,
        "run {run} landed {landed}"
    );
    for _ in 0..40 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
    }
    assert!(-s.velocity.z > 7.3, "he runs again: {}", -s.velocity.z);
}

#[test]
fn galaxy_air_spin_against_a_wall_loses_its_lift() {
    // Runs at a wall, jumps and spins: the peak height and the level velocity after the spin.
    let flight = |wall: bool| {
        let mut platforms =
            vec![json!({"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]})];
        if wall {
            platforms.push(
                json!({"id": "wall", "position": [0.0, 3.0, -1.25], "size": [10.0, 6.0, 1.0]}),
            );
        }
        let c = galaxy_flight_arena(json!({"platforms": platforms}));
        let mut level = c.level.clone();
        let mut physics = serde_json::to_value(level.player_physics).unwrap();
        physics["galaxy_foot"] = json!({});
        physics["galaxy_air"]["spin_wall"] = json!(0.6);
        physics["air_spin_response"] = json!({"lift_speed": 7.05, "step": 0.3, "lift_controls": 11,
            "tail": [3.27, 1.14, -0.78, 0.0], "tail_controls": 3, "release_speed": -1.62});
        level.player_physics = serde_json::from_value(physics).unwrap();
        let c = compile(serde_json::to_value(level).unwrap());
        let mut s = State::new(&c, 0);
        for _ in 0..6 {
            s.step(&c, &[0., -1., 0., 0., 0.]);
        }
        let floor = s.position.y;
        s.step(&c, &[0., -1., 1., 0., 0.]);
        let mut peak = 0.0f32;
        let mut after = Vec3::ZERO;
        for control in 0..60 {
            let spin = if control == 3 { 1.0 } else { 0.0 };
            s.step(&c, &[0., -1., 1., 0., spin]);
            if control == 5 {
                after = s.velocity;
            }
            peak = peak.max(s.position.y - floor);
            if s.grounded {
                break;
            }
        }
        (peak, after)
    };
    let (open, _) = flight(false);
    let (blocked, after) = flight(true);
    assert!(blocked < open - 1.0, "{blocked} {open}");
    // He is thrown back from the wall.
    assert!(after.z > 1.0, "{after}");
}

#[test]
fn galaxy_crouch_pounds_in_a_fall_from_a_ledge_even_with_jump_held() {
    let c = galaxy_flight_arena(json!({
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
        "player_physics": {
            "galaxy_air": {},
            "galaxy_foot": {},
            "galaxy_moves": {"backflip_delay": 1, "backflip_hold": 8, "backflip_decay": 0.961,
                "long_jump_lag": 0.195, "long_jump_lag_forward": 0.082, "long_jump_rise_gain": 0.126,
                "long_jump_fall_loss": 0.108, "pound_press_speed": 5.52, "pound_hang_controls": 7,
                "pound_fall": [3.6, 17.79, 30.27, 40.83, 49.806, 57.4356, 63.9208, 69.4331,
                    74.1187, 78.1014, 81.4867, 84.3642]},
            "ground_response": {
                "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
                "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0, "top_speed": 7.8,
                "crouch_keeps_run_above": 4.0, "undriven_drag": 2.92,
                "activation": {"delay": 0.061, "rise_time": 0.17, "release_controls": 1, "release_drag": 6.4}
            }
        }
    }));
    let run = [0., -1., 0., 0., 0.];
    let both = [0., -1., 1., 1., 0.];
    let mut s = State::new(&c, 0);
    while s.grounded || s.steps < 5 {
        s.step(&c, &run);
        assert!(s.steps < 300, "he never left the floor");
    }
    // Still running on past the ledge: no pound.
    let mut early = s.clone();
    early.step(&c, &[0., -1., 0., 1., 0.]);
    assert!(-early.velocity.z > 5.0, "{}", early.velocity);
    while s.velocity.y >= 0.0 {
        s.step(&c, &run);
        assert!(s.steps < 300, "he never fell");
    }
    s.step(&c, &run);
    let mut plain = s.clone();
    s.step(&c, &both);
    s.step(&c, &[0., -1., 0., 1., 0.]);
    plain.step(&c, &run);
    plain.step(&c, &run);
    assert!(
        s.velocity.length() < 0.5,
        "the pound holds him: {}",
        s.velocity
    );
    assert!(plain.velocity.y < -1.0, "{}", plain.velocity);
}

#[test]
fn galaxy_run_goes_on_past_a_ledge_before_the_fall() {
    let ledge = |extra: Value| {
        let c = galaxy_flight_arena(json!({
            "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [60.0, 1.0, 60.0]}],
            "player_physics": extra
        }));
        let mut s = State::new(&c, 0);
        while s.grounded || s.steps < 5 {
            s.step(&c, &[0., -1., 0., 0., 0.]);
            assert!(s.steps < 300, "he never left the floor");
        }
        (c, s)
    };
    let physics = galaxy_flight_arena(json!({})).level.player_physics;
    let mut physics = serde_json::to_value(physics).unwrap();
    physics["galaxy_foot"] = json!({});
    let (c, mut s) = ledge(physics.clone());
    for _ in 0..2 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
        let run = -s.velocity.z;
        assert!(
            !s.grounded && s.velocity.y == 0.0 && run > 7.5,
            "{}",
            s.velocity
        );
    }
    let mut jump = s.clone();
    jump.step(&c, &[0., -1., 1., 0., 0.]);
    assert!(
        jump.velocity.y > 5.0,
        "he can still jump: {}",
        jump.velocity
    );
    for _ in 0..3 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
    }
    // 0.15 of the run is left, and the stick leans him by 1.16 m/s.
    let left = -s.velocity.z;
    assert!(
        (2.2..2.7).contains(&left) && s.velocity.y < -0.5,
        "{}",
        s.velocity
    );
    // The edge of a floor at rest carries him while it is within reach of his feet.
    let mut edge = physics.clone();
    edge["galaxy_air"]["coast"] = json!(0);
    let (c, mut s) = ledge(edge);
    s.step(&c, &[0., -1., 0., 0., 0.]);
    assert!(s.velocity.y == 0.0, "{}", s.velocity);
    let mut none = physics;
    none["galaxy_air"]["coast"] = json!(0);
    none["galaxy_air"]["ledge"] = json!(0.0);
    let (c, mut s) = ledge(none);
    s.step(&c, &[0., -1., 0., 0., 0.]);
    assert!(s.velocity.y < 0.0, "{}", s.velocity);
}

#[test]
fn running_long_jump_can_finish_one_frame_of_the_ground_turn() {
    let launch = |enabled: bool, turn: bool| {
        let mut physics =
            serde_json::to_value(galaxy_flight_arena(json!({})).level.player_physics).unwrap();
        physics["ground_response"]["turn"] = json!({
            "min_speed": 3.0, "steps": vec![0.1; 12],
            "swing": {"turn_on_long_jump": enabled}
        });
        let c = galaxy_flight_arena(json!({"player_physics": physics}));
        let mut s = State::new(&c, 0);
        for _ in 0..35 {
            s.step(&c, &[0., -1., 0., 0., 0.]);
        }
        if turn {
            for _ in 0..4 {
                s.step(&c, &[1., 0., 0., 0., 0.]);
            }
        }
        s.step(&c, &[0., -1., 1., 1., 0.]);
        assert!(!s.grounded && s.velocity.y > 8.);
        s.velocity
    };
    let normal = launch(false, true);
    let turned = launch(true, true);
    assert!(turned.x > normal.x + 0.5, "{normal} -> {turned}");
    assert_eq!(normal.y, turned.y);
    assert_eq!(launch(true, false), launch(false, false));
}

#[test]
fn extra_drift_requires_a_steep_traverse() {
    let traverse = |angle: f32, gain: f32| {
        let c = galaxy_flight_arena(json!({
            "player_physics": {"galaxy_foot": {"steep_drift_gain": gain}},
            "spawn": {"position": [0., 2., 0.]},
            "platforms": [{"id": "ramp", "position": [0., 0., 0.],
                           "size": [20., 1., 20.], "rotation": [0., 0., -angle]}]
        }));
        let mut s = State::new(&c, 0);
        for _ in 0..20 {
            s.step(&c, &[0.; 5]);
        }
        assert!(s.grounded);
        s.velocity = glam::Vec3::NEG_Z * 5.;
        s.step(&c, &[0., -1., 0., 0., 0.]);
        s.position.x
    };
    assert_eq!(traverse(0.38, 0.), traverse(0.38, 0.8));
    assert!(traverse(0.78, 0.8) > traverse(0.78, 0.) + 0.005);
}

#[test]
fn galaxy_foot_rejects_speed_into_the_floor() {
    let run = |tangent: bool, rise: f32| {
        let c = galaxy_flight_arena(json!({
            "player_physics": {"galaxy_foot": {"tangent_speed": tangent}}
        }));
        let mut s = State::new(&c, 0);
        for _ in 0..10 {
            s.step(&c, &[0.; 5]);
        }
        assert!(s.grounded);
        s.velocity = glam::Vec3::new(0., rise, -4.);
        s.step(&c, &[0., -1., 0., 0., 0.]);
        -s.velocity.z
    };
    assert!((run(true, -12.) - run(true, 0.)).abs() < 1e-4);
    assert!(run(false, -12.) > run(true, -12.) + 1.);
}

#[test]
fn galaxy_foot_landing_reach_is_bounded_and_only_for_descents() {
    let fall = |reach: f32, distance: f32, vertical: f32| {
        let c = galaxy_flight_arena(json!({
            "player_physics": {"galaxy_foot": {"landing_reach": reach}},
            "platforms": [{"id": "floor", "position": [0., -0.5, 0.], "size": [4., 1., 4.]}]
        }));
        let mut s = State::new(&c, 0);
        s.position = glam::Vec3::new(2. + distance, 0.57, 0.);
        s.velocity = glam::Vec3::Y * vertical;
        s.grounded = false;
        s.step(&c, &[0.; 5]);
        s.position.y
    };
    assert!(fall(0.08, 0.04, -5.) > fall(0., 0.04, -5.) + 0.01);
    assert_eq!(fall(0.08, 0.15, -5.), fall(0., 0.15, -5.));
    assert_eq!(fall(0.08, 0.04, 5.), fall(0., 0.04, 5.));
}

#[test]
fn galaxy_spin_at_the_speed_cap_still_turns() {
    let mut physics =
        serde_json::to_value(galaxy_flight_arena(json!({})).level.player_physics).unwrap();
    physics["ground_response"]["turn"] =
        json!({"min_speed": 3.0, "steps": vec![0.1; 12], "swing": {}});
    physics["ground_response"]["spin"] = json!({"speed": 3.93, "controls": 18, "relax": 0.5});
    let c = galaxy_flight_arena(json!({"player_physics": physics}));
    let mut running = State::new(&c, 0);
    for _ in 0..35 {
        running.step(&c, &[0., -1., 0., 0., 0.]);
    }
    running.step(&c, &[1., 0., 0., 0., 1.]);
    let turn = |speed: f32| {
        let mut s = running.clone();
        s.velocity = glam::Vec3::NEG_Z * speed;
        s.step(&c, &[1., 0., 0., 0., 0.]);
        s.velocity
    };
    let cap = 3.93_f32;
    let at_cap = turn(cap);
    assert!(at_cap.x > 0.1, "{at_cap}");
    assert!(at_cap.distance(turn(cap.next_up())) < 1e-5);
    let fast = turn(cap + 0.1);
    assert!(fast.x.abs() < 1e-5 && -fast.z > cap, "{fast}");
}

#[test]
fn galaxy_run_turns_faster_and_faster_until_it_circles() {
    let mut physics =
        serde_json::to_value(galaxy_flight_arena(json!({})).level.player_physics).unwrap();
    physics["ground_response"]["turn"] =
        json!({"min_speed": 3.0, "steps": vec![0.1; 12], "swing": {}});
    let c = galaxy_flight_arena(json!({"player_physics": physics}));
    let mut s = State::new(&c, 0);
    for _ in 0..60 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
    }
    let heading = |s: &State| s.velocity.x.atan2(-s.velocity.z).to_degrees();
    let turn = |s: &mut State, stick: [f32; 2]| {
        let before = heading(s);
        s.step(&c, &[stick[0], stick[1], 0., 0., 0.]);
        (heading(s) - before + 540.0).rem_euclid(360.0) - 180.0
    };
    // Measured in the game: degrees a control for a stick a right angle to the side.
    for expected in [0.0, 5.3, 8.2, 10.3, 12.1, 13.6, 15.0, 16.2] {
        let turned = turn(&mut s, [1.0, 0.0]);
        assert!((turned - expected).abs() < 0.15, "{turned} for {expected}");
    }
    // At full rate a stick far behind starts a circle that ignores it while it stays away.
    for _ in 0..12 {
        let behind = (heading(&s) - 160.0).to_radians();
        turn(&mut s, [behind.sin(), -behind.cos()]);
    }
    for away in [160.0f32, -120.0, 90.0, -60.0] {
        let stick = (heading(&s) + away).to_radians();
        let turned = turn(&mut s, [stick.sin(), -stick.cos()]);
        assert!((turned.abs() - 13.75).abs() < 0.1, "{turned} at {away}");
    }
    let stick = (heading(&s)).to_radians();
    for _ in 0..4 {
        turn(&mut s, [stick.sin(), -stick.cos()]);
    }
    assert!(turn(&mut s, [stick.sin(), -stick.cos()]).abs() < 0.1);
    assert!(
        s.velocity.length() > 7.5,
        "no speed is lost: {}",
        s.velocity
    );
}

#[test]
fn cloud_flower_stops_the_world_while_mario_changes() {
    let c = galaxy_flight_arena(json!({
        "cloud": {"change_controls": 32},
        "collectibles": [
            {"id": "flower", "position": [0.0, 0.6, -4.0], "kind": "cloud_flower", "radius": 0.75}
        ]
    }));
    let mut s = State::new(&c, 0);
    while !s.cloud_form {
        s.step(&c, &[0., -1., 0., 0., 0.]);
        assert!(s.steps < 200, "he never reached the flower");
    }
    let (time, place, steps) = (s.time, s.position, s.steps);
    for _ in 0..32 {
        s.step(&c, &[0., -1., 0., 0., 0.]);
    }
    assert_eq!((s.time, s.position, s.steps), (time, place, steps + 32));
    s.step(&c, &[0., -1., 0., 0., 0.]);
    assert!(s.time > time && s.position != place);
}

#[test]
fn a_copy_follows_a_running_game_and_keeps_its_clock() {
    let level: Level = serde_json::from_value(flat_arena("galaxy")).unwrap();
    let mut batch = mario_rl::sim::Batch::new(level, "", 1, 0).unwrap();
    let mut obs = vec![0.0; mario_rl::sim::OBS_DIM];
    let (mut reward, mut ended, mut cut) = ([0.0], [0], [0]);
    for i in 0..60 {
        let pose = [0.5 * i as f32, -15.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        batch.follow(0, &pose, true, &mut obs).unwrap();
        assert!((obs[0] * 50.0 - 0.5 * i as f32).abs() < 1e-3);
        batch.step(&[0.0; 5], &mut obs, &mut reward, &mut ended, &mut cut);
    }
    assert!((batch.states[0].time - 2.0).abs() < 1e-3);
    let sideways = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
    assert!(batch.follow(0, &sideways, true, &mut obs).is_err());
}
