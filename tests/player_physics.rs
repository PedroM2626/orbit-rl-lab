use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({"schema_version":1,"id":"ds_jump","name":"ROM jump parameters","physics_profile":"mario64_ds",
        "spawn":{"position":[0,0.45,0]},"gravity":{"mode":"uniform","vector":[0,-36,0]},
        "bounds":{"min":[-1000,-100,-1000],"max":[1000,200,1000]},
        "platforms":[{"id":"ground","position":[0,-0.5,0],"size":[1800,1,1800]}],
        "player_physics":{"run_speed":9.6,"jump_speeds":[12.6,15.6,20.7],"jump_run_factor":0.25,
            "jump_horizontal_factor":0.7998047,"triple_min_speed":6,"combo_min_speed":0,
            "combo_seconds":0.26666667,"combo_from_landing":true,"backflip_speed":18.6,
            "backflip_horizontal":4.8,"wall_jump_speed":18.6,"wall_jump_horizontal":7.2,
            "long_jump_speed":9,"long_jump_forward":18,"long_jump_multiplier":1.5,
            "long_jump_gravity_scale":0.5,"long_jump_preserve_speed":true,"terminal_speed":22.5}})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn running_triple_jump_uses_rom_forces_run_bonus_and_a_landing_based_combo_window() {
    let c = compile(fixture());
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let mut peaks = vec![];
    for _ in 0..3 {
        let floor = s.position.y;
        let mut peak = floor;
        s.step(&c, &[1., 0., 1., 0., 0.]);
        for _ in 0..100 {
            peak = peak.max(s.position.y);
            if s.grounded {
                break;
            }
            s.step(&c, &[1., 0., 1., 0., 0.]);
        }
        assert!(s.grounded);
        peaks.push(peak - floor);
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(peaks[0] > 2.9 && peaks[0] < 3.3, "{peaks:?}");
    assert!(peaks[1] > 4.1 && peaks[1] < 4.7, "{peaks:?}");
    assert!(peaks[2] > 7.0 && peaks[2] < 7.7, "{peaks:?}");
}

#[test]
fn long_jump_preserves_forward_momentum_and_uses_its_lower_gravity() {
    let c = compile(fixture());
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let start = s.position.x;
    s.step(&c, &[1., 0., 1., 1., 0.]);
    let mut clone = s.clone();
    for _ in 0..40 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
        clone.step(&c, &[1., 0., 0., 0., 0.]);
        if s.grounded {
            break;
        }
    }
    assert!(s.grounded && s.position.x - start > 13., "{:?}", s.position);
    assert_eq!(s.json(&c), clone.json(&c));
}

#[test]
fn long_jump_response_drives_steering_and_gravity_at_control_boundaries() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["long_jump_response"] = json!({
        "drive": 13.5, "coast_deceleration": 3.15, "limit_deceleration": 9.0,
        "forward_threshold": 14.4, "reverse_threshold": 4.8, "lateral_speed": 3.0,
    });
    let c = compile(level);
    let mut state = State::new(&c, 0);
    for _ in 0..30 {
        state.step(&c, &[1., 0., 0., 0., 0.]);
    }
    let start = state.position;
    state.step(&c, &[1., 0., 1., 1., 0.]);
    assert!(!state.grounded);
    assert!((state.position.y - start.y - 0.3).abs() < 1e-5);
    assert!((state.velocity.y - 8.4).abs() < 1e-5);
    let takeoff_speed = state.velocity.x;
    let mut clone = state.clone();
    for flight in [&mut state, &mut clone] {
        flight.step(&c, &[0., 0.8, 0., 0., 0.]);
        assert!((flight.velocity.z - 1.92).abs() < 1e-5);
        assert!((flight.velocity.x - (takeoff_speed - 0.105)).abs() < 1e-5);
        flight.step(&c, &[0.; 5]);
        assert!(flight.velocity.z.abs() < 1e-5);
        assert!((flight.velocity.x - (takeoff_speed - 0.21)).abs() < 1e-5);
    }
    assert_eq!(state.json(&c), clone.json(&c));
    let mut flight_controls = 3;
    while !state.grounded && flight_controls < 40 {
        state.step(&c, &[0.; 5]);
        flight_controls += 1;
    }
    assert!(state.grounded && state.velocity.y.abs() < 1e-5);
    assert_eq!(flight_controls, 31);
}

#[test]
fn invalid_player_parameters_are_rejected_before_compilation() {
    for (key, value) in [
        ("run_speed", json!(-1)),
        ("jump_speeds", json!([12, 0, 20])),
        ("long_jump_gravity_scale", json!(0)),
    ] {
        let mut v = fixture();
        v["player_physics"][key] = value;
        assert!(serde_json::from_value::<Level>(v)
            .unwrap()
            .validate()
            .is_err());
    }
}

#[test]
fn n64_jump_cut_applies_after_the_release_control_moves_the_player() {
    let mut v = fixture();
    v["physics_profile"] = json!("mario64");
    v["player_physics"] = json!({"n64_jump_release": true});
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    let floor = s.position.y;
    s.step(&c, &[0., 0., 1., 0., 0.]);
    let before_release = s.clone();
    let mut held = before_release.clone();
    held.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0.; 5]);
    assert!((s.velocity.y - before_release.velocity.y / 4.0).abs() < 1e-5);
    assert!(
        (s.position.y - before_release.position.y - before_release.velocity.y / 30.0).abs() < 1e-5
    );
    assert!(held.velocity.y > s.velocity.y);
    let mut restored = before_release;
    restored.step(&c, &[0.; 5]);
    assert_eq!(s.json(&c), restored.json(&c));
    for _ in 0..60 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded && (s.position.y - floor).abs() < 0.001);
}

#[test]
fn ground_response_applies_once_per_control_and_keeps_the_selected_brake() {
    let mut level = fixture();
    level["physics_profile"] = json!("mario64");
    level["player_physics"]["ground_response"] = json!({
        "start_speed": 2.4, "drive": 9.9, "drag": 0.7,
        "coast_deceleration": 9.0, "brake_deceleration": 36.0, "brake_threshold": 4.8,
        "turn_speed": 6.0,
    });
    let c = compile(level);
    let mut s = State::new(&c, 0);
    for _ in 0..8 {
        s.step(&c, &[0.; 5]);
    }
    let start = s.position;
    let full = [1., 0., 0., 0., 0.];
    s.step(&c, &full);
    assert!((s.velocity.x - 2.674).abs() < 1e-4);
    assert!((s.position.x - start.x - s.velocity.x / 30.0).abs() < 1e-4);
    for _ in 0..15 {
        s.step(&c, &full);
    }
    let pace = s.velocity.x;
    let mut turn = s.clone();
    turn.step(&c, &[0., 1., 0., 0., 0.]);
    assert!((turn.velocity.z.atan2(turn.velocity.x) - 0.2).abs() < 1e-4);
    let mut reverse = s.clone();
    reverse.step(&c, &[-1., 0., 0., 0., 0.]);
    assert!((reverse.velocity.x - (pace - 1.2)).abs() < 1e-4);
    for i in 1..=2 {
        s.step(&c, &[0.; 5]);
        assert!((s.velocity.x - (pace - i as f32 * 1.2)).abs() < 1e-4);
    }
    assert!(s.velocity.x < 4.8);
    let mut restored = s.clone();
    s.step(&c, &[0.; 5]);
    restored.step(&c, &[0.; 5]);
    assert!((s.velocity.x - (pace - 3.6)).abs() < 1e-4);
    assert_eq!(s.json(&c), restored.json(&c));
    for _ in 0..6 {
        s.step(&c, &[0.; 5]);
    }
    assert_eq!(s.velocity.x, 0.0);
    s.step(&c, &[0.5, 0., 0., 0., 0.]);
    assert!((s.velocity.x - 2.4).abs() < 1e-4);
    s.step(&c, &[0.; 5]);
    assert!((s.velocity.x - 2.1).abs() < 1e-4);
}
