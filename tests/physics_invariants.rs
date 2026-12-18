use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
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
