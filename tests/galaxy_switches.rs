//! Stage signals, `SwitchArea` and `FireBar` (Galaxy `SW_SLEEP` actors).
use glam::{EulerRot, Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{Batch, CompiledLevel, State, ACTION_DIM, OBS_DIM},
};
use serde_json::{json, Value};
use std::f32::consts::{FRAC_PI_2, PI};

const IDLE: [f32; ACTION_DIM] = [0.0; ACTION_DIM];

fn fixture() -> Value {
    json!({
        "schema_version": 1, "id": "galaxy-switch-test", "name": "Galaxy switch fixture",
        "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.45, 0.0]},
        "bounds": {"min": [-100.0, -50.0, -100.0], "max": [100.0, 100.0, 100.0]},
        "max_steps": 3000,
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [200.0, 1.0, 200.0]}]
    })
}

fn bar(extra: Value) -> Value {
    let mut value = json!({
        "id": "bar", "kind": "fire_bar", "position": [0.0, 0.0, 0.0], "size": [0.6, 0.6, 0.6],
        "sleep_signal": "z:1",
        "fire_bar": {"balls": 5, "angular_speed": 0.0}
    });
    for (key, item) in extra.as_object().unwrap() {
        value[key] = item.clone();
    }
    value
}

fn compile(value: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value(value).unwrap(), "").unwrap()
}

/// A latch area far from the bar that wakes it for good.
fn with_latch_far(mut value: Value) -> Value {
    value["switch_areas"] = json!([
        {"id": "gate", "signal": "z:1", "shape": "box", "position": [40.0, -0.5, 0.0],
         "size": [2.0, 2.0, 2.0], "mode": "latch"}
    ]);
    value
}

/// A latch area under the spawn point that wakes the bar on the first step.
fn with_latch_at_spawn(mut value: Value) -> Value {
    value["switch_areas"] = json!([
        {"id": "gate", "signal": "z:1", "position": [0.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "latch"}
    ]);
    value
}

#[test]
fn grounded_spin_arms_a_screw_switch_and_the_signal_latches_after_its_delay() {
    let mut level = with_latch_at_spawn(fixture());
    level["switch_areas"][0]["ground_only"] = json!(true);
    level["switch_areas"][0]["spin_delay"] = json!(37.0 / 60.0);
    let compiled = compile(level);
    let mut state = State::new(&compiled, 0);
    for _ in 0..25 {
        state.step(&compiled, &IDLE);
        assert_eq!(state.signals, vec![false]);
    }
    let mut spin = IDLE;
    spin[4] = 1.0;
    state.step(&compiled, &spin);
    assert_eq!(state.signals, vec![false]);
    for _ in 0..17 {
        state.step(&compiled, &IDLE);
        assert_eq!(state.signals, vec![false]);
    }
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![true]);
    put(&mut state, Vec3::new(10.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![true]);
}

fn put(state: &mut State, position: Vec3) {
    state.position = position;
    state.velocity = Vec3::ZERO;
}

#[test]
fn sleeping_fire_bar_neither_hurts_nor_rotates_until_the_area_latches() {
    let mut value = with_latch_far(fixture());
    value["hazards"] = json!([bar(json!({"fire_bar": {"balls": 5, "angular_speed": PI}}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    assert_eq!(state.signals, vec![false]);

    // The stick would cover (0, 0.5, 1.4..5.4) at phase 0; asleep it does nothing.
    for _ in 0..30 {
        put(&mut state, Vec3::new(0.0, 0.45, 3.0));
        state.step(&compiled, &IDLE);
    }
    assert_eq!(state.health, 8);
    assert_eq!(state.fire_bar_angle(0), 0.0);
    assert_eq!(state.json(&compiled)["awake_fire_bars"], json!([]));

    // Entering the latch area wakes the bar; it stays awake after leaving.
    put(&mut state, Vec3::new(40.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![true]);
    let snapshot = state.json(&compiled);
    assert_eq!(snapshot["active_signals"], json!(["z:1"]));
    assert_eq!(snapshot["active_switch_areas"], json!(["gate"]));
    assert_eq!(snapshot["awake_fire_bars"], json!(["bar"]));
    put(&mut state, Vec3::new(-30.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![true], "latch stays on");
    assert!(state.fire_bar_angle(0) > 0.0);
}

#[test]
fn awake_fire_bar_rotates_about_its_up_axis_and_hurts_on_the_stick_only() {
    let mut value = with_latch_at_spawn(fixture());
    value["hazards"] = json!([bar(json!({"fire_bar": {"balls": 5, "angular_speed": PI}}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    // 15 control steps at pi rad/s turn the bar a quarter turn: +Z -> +X.
    for _ in 0..15 {
        state.step(&compiled, &IDLE);
    }
    assert!((state.fire_bar_angle(0) - FRAC_PI_2).abs() < 1e-3);
    assert_eq!(
        state.health, 8,
        "the stick starts 1.4 m away from the player"
    );

    put(&mut state, Vec3::new(0.0, 0.45, 3.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.health, 8, "the stick has left the +Z axis");
    put(&mut state, Vec3::new(3.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.health, 6, "the stick now covers +X");

    // Beyond the fifth ball (tip at 5.4 m) the bar is harmless.
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    for _ in 0..15 {
        put(&mut state, Vec3::new(6.9, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert_eq!(state.health, 8);
}

#[test]
fn negative_speed_reverses_and_orientation_uses_the_hazard_rotation() {
    let mut value = with_latch_at_spawn(fixture());
    // Rotate the actor so its local +Y points to world +X.
    let rotation = Quat::from_rotation_z(-FRAC_PI_2);
    let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
    value["hazards"] = json!([bar(json!({
        "rotation": [x, y, z],
        "fire_bar": {"balls": 3, "angular_speed": -PI}}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    for _ in 0..15 {
        state.step(&compiled, &IDLE);
    }
    // Negative speed: the accumulated angle is wrapped into [0, tau).
    assert!((state.fire_bar_angle(0) - (2.0 * PI - FRAC_PI_2)).abs() < 1e-3);
    let up = rotation * Vec3::Y;
    assert!((up - Vec3::X).length() < 1e-5);
    // The bar spins in the plane x == lift (0.5). Rotating +Z by -90 degrees about +X
    // gives +Y, so the stick now covers (0.5, 1.4..3.4, 0); the old +Z arm is empty.
    put(&mut state, Vec3::new(0.5, 0.45, 3.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.health, 8);
    put(&mut state, Vec3::new(0.5, 3.0, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.health, 6);
}

#[test]
fn hold_area_toggles_the_signal_and_freezes_the_bar_while_it_sleeps() {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "pad", "signal": "z:1", "shape": "cylinder", "position": [20.0, -0.5, 0.0],
         "radius": 2.0, "size": [1.0, 2.0, 1.0], "mode": "hold"}
    ]);
    value["hazards"] = json!([bar(json!({"fire_bar": {"balls": 2, "angular_speed": PI}}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    for _ in 0..10 {
        put(&mut state, Vec3::new(20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    let awake_angle = state.fire_bar_angle(0);
    assert!(awake_angle > 0.9 && state.signals == vec![true]);

    for _ in 0..30 {
        put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert_eq!(
        state.signals,
        vec![false],
        "hold drops when the player leaves"
    );
    assert_eq!(
        state.fire_bar_angle(0),
        awake_angle,
        "a sleeping bar is frozen"
    );

    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert!(
        state.fire_bar_angle(0) > awake_angle,
        "rotation resumes where it stopped"
    );
    // Cylinder bounds: just outside the radius is off.
    put(&mut state, Vec3::new(22.2, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![false]);
}

#[test]
fn ground_only_areas_ignore_an_airborne_player() {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "gated", "signal": "z:a", "position": [0.0, -0.5, 0.0],
         "size": [4.0, 10.0, 4.0], "mode": "latch", "ground_only": true}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    put(&mut state, Vec3::new(0.0, 4.0, 0.0));
    state.step(&compiled, &IDLE);
    assert!(!state.grounded);
    assert_eq!(
        state.signals,
        vec![false],
        "airborne: ground_only blocks the update"
    );
    for _ in 0..40 {
        state.step(&compiled, &IDLE);
    }
    assert!(state.grounded);
    assert_eq!(state.signals, vec![true]);
}

#[test]
fn enable_signal_gates_an_area_until_another_signal_is_on() {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "enabler", "signal": "z:b", "position": [20.0, -0.5, 0.0],
         "size": [2.0, 2.0, 2.0], "mode": "hold"},
        {"id": "gated", "signal": "z:a", "position": [0.0, -0.5, 0.0],
         "size": [4.0, 4.0, 4.0], "mode": "latch", "enable_signal": "z:b"},
        {"id": "twin", "signal": "z:c", "position": [20.0, -0.5, 0.0],
         "size": [2.0, 2.0, 2.0], "mode": "latch", "enable_signal": "z:b"}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    for _ in 0..5 {
        state.step(&compiled, &IDLE);
    }
    assert_eq!(
        state.json(&compiled)["active_signals"],
        json!([]),
        "standing in z:a while z:b is off does nothing"
    );
    // Inside the enabler, z:b turns on; `twin` shares the volume and latches on the
    // next substep because it reads the previous substep's z:b.
    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    let active = state.json(&compiled)["active_signals"].clone();
    assert!(
        active == json!(["z:b", "z:c"]) || active == json!(["z:c", "z:b"]),
        "{active}"
    );
    // Leaving drops the hold signal but keeps the latch.
    put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.json(&compiled)["active_signals"], json!(["z:c"]));
    assert_eq!(
        state.json(&compiled)["active_switch_areas"],
        json!(["twin"])
    );
}

#[test]
fn sphere_area_uses_a_strict_radius_around_its_centre() {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "ball", "signal": "z:s", "shape": "sphere", "position": [10.0, 0.0, 0.0],
         "radius": 2.0, "mode": "hold"}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    // Feet at (11.9, ~0, 0): inside; at 12.2: outside.
    put(&mut state, Vec3::new(11.9, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![true]);
    put(&mut state, Vec3::new(12.2, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.signals, vec![false]);
}

#[test]
fn signals_and_bars_reset_by_mask_and_match_between_serial_and_parallel_batches() {
    let mut value = with_latch_far(fixture());
    value["hazards"] = json!([bar(json!({"fire_bar": {"balls": 5, "angular_speed": 2.0}}))]);
    let level: Level = serde_json::from_value(value).unwrap();
    let mut serial = Batch::new(level.clone(), "", 2, 7).unwrap();
    let mut parallel = Batch::new(level, "", 65, 7).unwrap();
    let step = |batch: &mut Batch| {
        let n = batch.states.len();
        let actions = vec![0.0; n * ACTION_DIM];
        batch.step(
            &actions,
            &mut vec![0.0; n * OBS_DIM],
            &mut vec![0.0; n],
            &mut vec![0; n],
            &mut vec![0; n],
        );
    };
    for batch in [&mut serial, &mut parallel] {
        batch.states[0].position = Vec3::new(40.0, 0.45, 0.0);
        batch.states[1].position = Vec3::new(2.5, 0.45, 0.0);
        for _ in 0..20 {
            step(batch);
        }
    }
    assert_eq!(serial.states[0].signals, vec![true]);
    assert_eq!(serial.states[1].signals, vec![false]);
    assert_eq!(serial.states[1].health, 8, "asleep bar cannot hurt state 1");
    assert_eq!(serial.states[0].signals, parallel.states[0].signals);
    assert_eq!(
        serial.states[0].fire_bar_angle(0),
        parallel.states[0].fire_bar_angle(0)
    );
    assert!(serial.states[0].fire_bar_angle(0) > 0.0);

    let mut obs = vec![0.0; 2 * OBS_DIM];
    serial.reset(Some(&[1, 0]), 7, &mut obs);
    assert_eq!(serial.states[0].signals, vec![false]);
    assert_eq!(serial.states[0].fire_bar_angle(0), 0.0);
    assert_eq!(serial.states[0].steps, 0);
    // The unmasked episode keeps stepping from its own state.
    assert_eq!(serial.states[1].steps, 20);
    serial.states[1].position = Vec3::new(40.0, 0.45, 0.0);
    step(&mut serial);
    assert_eq!(serial.states[1].signals, vec![true]);
    assert!(serial.states[1].fire_bar_angle(0) > 0.0);
}

#[test]
fn time_scale_scales_fire_bar_rotation() {
    let mut value = with_latch_at_spawn(fixture());
    value["variants"] = json!([{"id": "slow", "name": "slow", "time_scale": 0.5}]);
    value["default_variant"] = json!("slow");
    value["hazards"] = json!([bar(json!({"fire_bar": {"balls": 5, "angular_speed": PI}}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    for _ in 0..30 {
        state.step(&compiled, &IDLE);
    }
    assert!((state.fire_bar_angle(0) - FRAC_PI_2).abs() < 1e-3);
}

#[test]
fn multi_stick_bars_cover_the_opposite_arm() {
    let mut value = with_latch_at_spawn(fixture());
    value["hazards"] = json!([bar(
        json!({"fire_bar": {"balls": 5, "sticks": 2, "angular_speed": 0.0}})
    )]);
    let compiled = compile(value);
    for z in [3.0, -3.0] {
        let mut state = State::new(&compiled, 0);
        state.step(&compiled, &IDLE);
        put(&mut state, Vec3::new(0.0, 0.45, z));
        state.step(&compiled, &IDLE);
        assert_eq!(state.health, 6, "arm at z={z}");
    }
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    put(&mut state, Vec3::new(3.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(state.health, 8);
}

#[test]
fn invalid_switch_area_and_fire_bar_definitions_are_rejected() {
    let reject = |mutate: &dyn Fn(&mut Value)| {
        let mut value = with_latch_far(fixture());
        value["hazards"] = json!([bar(json!({}))]);
        mutate(&mut value);
        match serde_json::from_value::<Level>(value) {
            Ok(level) => level.validate().is_err(),
            Err(_) => true,
        }
    };
    assert!(!reject(&|_| {}), "the baseline is valid");
    assert!(reject(
        &|v| v["hazards"][0]["sleep_signal"] = json!("missing")
    ));
    assert!(reject(&|v| v["hazards"][0]["fire_bar"] = Value::Null));
    assert!(reject(&|v| v["hazards"][0]["kind"] = json!("lava")));
    assert!(reject(&|v| v["hazards"][0]["fire_bar"]["balls"] = json!(0)));
    assert!(reject(
        &|v| v["hazards"][0]["fire_bar"]["sensor_radius"] = json!(0.0)
    ));
    assert!(reject(&|v| v["switch_areas"][0]["mode"] = json!("toggle")));
    assert!(reject(&|v| v["switch_areas"][0]["shape"] = json!("cone")));
    assert!(
        reject(&|v| v["switch_areas"][0]["shape"] = json!("sphere")),
        "sphere needs a radius"
    );
    assert!(reject(
        &|v| v["switch_areas"][0]["enable_signal"] = json!("z:1")
    ));
    assert!(reject(
        &|v| v["switch_areas"][0]["enable_signal"] = json!("never")
    ));
    assert!(reject(&|v| v["switch_areas"][0]["signal"] = json!("")));
    assert!(
        reject(&|v| v["switch_areas"][0]["id"] = json!("bar")),
        "duplicate ids"
    );
    // Other hazards cannot be gated by a signal.
    assert!(reject(&|v| {
        v["hazards"] = json!([{"id": "lava", "kind": "lava", "position": [0, 0, 0],
                               "size": [1, 1, 1], "sleep_signal": "z:1"}]);
    }));
}

#[test]
fn levels_without_signals_are_unchanged() {
    let compiled = compile(fixture());
    let state = State::new(&compiled, 0);
    assert!(state.signals.is_empty() && compiled.signal_names.is_empty());
    let snapshot = state.json(&compiled);
    assert_eq!(snapshot["active_signals"], json!([]));
    assert_eq!(snapshot["awake_fire_bars"], json!([]));
}

fn center_level() -> Option<Level> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("levels/center_of_the_universe_original.json");
    // The disc import is user-owned data; a clean checkout skips this test.
    let level = Level::load(path).ok()?;
    (!level.switch_areas.is_empty()).then_some(level)
}

fn euler(v: Vec3) -> Quat {
    Quat::from_euler(EulerRot::XYZ, v.x, v.y, v.z)
}

#[test]
fn center_of_the_universe_fire_bars_follow_the_bzone_switch_cube() {
    let Some(level) = center_level() else { return };
    let compiled = CompiledLevel::new(level.clone(), "scenario_1").unwrap();
    let bars: Vec<_> = level
        .hazards
        .iter()
        .filter(|h| h.fire_bar.is_some())
        .collect();
    let gated: Vec<usize> = (0..bars.len())
        .filter(|&k| bars[k].sleep_signal.is_some())
        .collect();
    assert_eq!(bars.len(), 42);
    assert_eq!(
        gated.len(),
        24,
        "24 bars read BZone switch 1; 18 have no SW_SLEEP"
    );
    assert!(bars
        .iter()
        .filter(|h| h.sleep_signal.is_some())
        .all(|h| h.sleep_signal.as_deref() == Some("KoopaBattleVs3BZone:1")));

    // At the start zone only the 18 ungated bars exist and rotate; the gated ones sleep.
    let mut state = State::new(&compiled, 0);
    for _ in 0..5 {
        state.step(&compiled, &IDLE);
    }
    assert_eq!(
        state.json(&compiled)["awake_fire_bars"]
            .as_array()
            .unwrap()
            .len(),
        18
    );
    assert!(gated.iter().all(|&k| state.fire_bar_angle(k) == 0.0));
    assert!((0..bars.len())
        .filter(|k| !gated.contains(k))
        .all(|k| state.fire_bar_angle(k) != 0.0));

    // Standing inside the switch cube wakes all 42 bars.
    let cube = level
        .switch_areas
        .iter()
        .find(|a| a.signal == "KoopaBattleVs3BZone:1")
        .unwrap();
    let cube_q = euler(cube.rotation);
    let inside = |p: Vec3| {
        let l = cube_q.conjugate() * (p - cube.position);
        l.x.abs() < cube.size.x * 0.5
            && l.y >= 0.0
            && l.y < cube.size.y
            && l.z.abs() < cube.size.z * 0.5
    };
    // Find a point on a gated bar's first stick that lies inside the cube.
    let (k, point) = gated
        .iter()
        .find_map(|&k| {
            let h = bars[k];
            let spec = h.fire_bar.as_ref().unwrap();
            let q = euler(h.rotation);
            (0..40).find_map(|i| {
                let d = spec.stick_distance + 0.1 * i as f32;
                let p = h.position + q * Vec3::Z * d + q * Vec3::Y * spec.lift;
                inside(p).then_some((k, p))
            })
        })
        .expect("a gated bar overlaps the switch cube");
    let mut state = State::new(&compiled, 0);
    state.position = point;
    state.step(&compiled, &IDLE);
    let snapshot = state.json(&compiled);
    assert_eq!(snapshot["awake_fire_bars"].as_array().unwrap().len(), 42);
    // The reverse synchronizers of BossZone are on from the start, independently.
    assert!(snapshot["active_signals"]
        .as_array()
        .unwrap()
        .contains(&json!("KoopaBattleVs3BZone:1")));
    assert!(snapshot["active_switch_areas"]
        .as_array()
        .unwrap()
        .iter()
        .any(|id| id == &json!(cube.id)));
    assert!(state.fire_bar_angle(k) > 0.0);
    // The stick passes through the player at the very start of the awake step, so it
    // burns Mario once (damage is not lethal and respects invulnerability).
    assert!(state.health < 8, "health {}", state.health);
}

fn active(state: &State, compiled: &CompiledLevel) -> Vec<String> {
    let mut names: Vec<String> = state.json(compiled)["active_signals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    names.sort();
    names
}

fn logic_fixture(logic: Value) -> Value {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "pad", "signal": "z:b", "position": [20.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "hold"},
        {"id": "far", "signal": "z:s", "position": [-20.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "hold"}
    ]);
    value["signal_logic"] = logic;
    value
}

#[test]
fn reverse_logic_is_on_while_its_input_is_off() {
    let mut value = logic_fixture(json!([
        {"id": "inv", "kind": "reverse", "output": "z:a", "input": "z:b"}
    ]));
    value["hazards"] = json!([bar(json!({"sleep_signal": "z:a"}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    assert_eq!(active(&state, &compiled), ["z:a"]);
    assert_eq!(state.json(&compiled)["awake_fire_bars"], json!(["bar"]));
    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(active(&state, &compiled), ["z:b"]);
    assert_eq!(state.json(&compiled)["awake_fire_bars"], json!([]));
    put(&mut state, Vec3::new(5.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(active(&state, &compiled), ["z:a"]);
}

#[test]
fn follow_logic_mirrors_and_chains_in_file_order() {
    let compiled = compile(logic_fixture(json!([
        {"id": "one", "kind": "follow", "output": "z:c", "input": "z:b"},
        {"id": "two", "kind": "reverse", "output": "z:d", "input": "z:c"}
    ])));
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    assert_eq!(active(&state, &compiled), ["z:d"]);
    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert_eq!(active(&state, &compiled), ["z:b", "z:c"]);
}

#[test]
fn timer_logic_fires_after_its_duration_and_stays_on() {
    let compiled = compile(logic_fixture(json!([
        {"id": "timer", "kind": "timer", "output": "z:done", "input": "z:b", "duration": 0.5,
         "sleep_signal": "z:s"}
    ])));
    let mut state = State::new(&compiled, 0);
    // Frozen while asleep (z:s off): standing on the start pad does not count down.
    for _ in 0..30 {
        put(&mut state, Vec3::new(20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert_eq!(active(&state, &compiled), ["z:b"]);
    // Wake the timer from its own pad? It reads z:b, so use two states in turn:
    // a hold pad for z:s keeps it awake while z:b is latched elsewhere.
    let mut value = logic_fixture(json!([
        {"id": "timer", "kind": "timer", "output": "z:done", "input": "z:l", "duration": 0.5}
    ]));
    value["switch_areas"] = json!([
        {"id": "start", "signal": "z:l", "position": [20.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "latch"}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
    for _ in 0..13 {
        state.step(&compiled, &IDLE);
    }
    assert_eq!(
        active(&state, &compiled),
        ["z:l"],
        "0.5 s has not elapsed yet"
    );
    for _ in 0..4 {
        state.step(&compiled, &IDLE);
    }
    assert_eq!(active(&state, &compiled), ["z:done", "z:l"]);
    for _ in 0..30 {
        state.step(&compiled, &IDLE);
    }
    assert_eq!(
        active(&state, &compiled),
        ["z:done", "z:l"],
        "fired timers stay on"
    );
    // Reset clears the timer.
    let fresh = State::new(&compiled, 0);
    assert!(active(&fresh, &compiled).is_empty());
}

#[test]
fn sleeping_timer_does_not_count_down() {
    let mut value = logic_fixture(json!([
        {"id": "timer", "kind": "timer", "output": "z:done", "input": "z:l", "duration": 0.5,
         "sleep_signal": "z:s"}
    ]));
    value["switch_areas"] = json!([
        {"id": "start", "signal": "z:l", "position": [20.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "latch"},
        {"id": "awake", "signal": "z:s", "position": [-20.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "hold"}
    ]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    put(&mut state, Vec3::new(20.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    for _ in 0..40 {
        put(&mut state, Vec3::new(5.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert_eq!(active(&state, &compiled), ["z:l"], "asleep: no countdown");
    for _ in 0..20 {
        put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert!(active(&state, &compiled).contains(&"z:done".to_owned()));
}

#[test]
fn invalid_signal_logic_is_rejected() {
    let reject = |logic: Value| match serde_json::from_value::<Level>(logic_fixture(logic)) {
        Ok(level) => level.validate().is_err(),
        Err(_) => true,
    };
    let ok =
        json!([{"id": "t", "kind": "timer", "output": "z:o", "input": "z:b", "duration": 1.0}]);
    assert!(!reject(ok));
    assert!(reject(
        json!([{"id": "t", "kind": "timer", "output": "z:o", "input": "z:b"}])
    ));
    assert!(reject(
        json!([{"id": "t", "kind": "reverse", "output": "z:o", "input": "z:b", "duration": 1.0}])
    ));
    assert!(reject(
        json!([{"id": "t", "kind": "reverse", "output": "z:b", "input": "z:b"}])
    ));
    assert!(reject(
        json!([{"id": "t", "kind": "reverse", "output": "z:o", "input": "nobody"}])
    ));
    assert!(reject(
        json!([{"id": "t", "kind": "xor", "output": "z:o", "input": "z:b"}])
    ));
    // A node cannot read a signal that only a later node writes.
    assert!(reject(json!([
        {"id": "late", "kind": "follow", "output": "z:o", "input": "z:p"},
        {"id": "early", "kind": "follow", "output": "z:p", "input": "z:b"}
    ])));
    assert!(reject(
        json!([{"id": "t", "kind": "reverse", "output": "z:o", "input": "z:b", "sleep_signal": "z:s"}])
    ));
}

#[test]
fn center_of_the_universe_reverse_synchronizers_start_on() {
    let Some(level) = center_level() else { return };
    let compiled = CompiledLevel::new(level, "scenario_1").unwrap();
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    // SwitchSynchronizerReverse: BossZone bit 5 = not bit 4 and bit 22 = not bit 12,
    // so both are on until the corresponding switch cubes are entered.
    let names = active(&state, &compiled);
    assert!(
        names.contains(&"KoopaBattleVs3BossZone:5".to_owned()),
        "{names:?}"
    );
    assert!(
        names.contains(&"KoopaBattleVs3BossZone:22".to_owned()),
        "{names:?}"
    );
}

fn field_fixture(field: Value) -> Value {
    let mut value = fixture();
    value["switch_areas"] = json!([
        {"id": "go", "signal": "z:go", "position": [0.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "latch"},
        {"id": "pad", "signal": "z:pad", "position": [0.0, -0.5, 0.0], "size": [2.0, 2.0, 2.0],
         "mode": "hold"}
    ]);
    value["gravity_fields"] = json!([field]);
    value
}

fn point_field(extra: Value) -> Value {
    let mut field = json!({
        "id": "ball", "kind": "point", "center": [5.0, 0.0, 0.0], "radius": 2.0,
        "strength": 28.0, "priority": 10, "region_shape": "sphere", "falloff": "constant"});
    for (key, value) in extra.as_object().unwrap() {
        field[key] = value.clone();
    }
    field
}

#[test]
fn gravity_fields_follow_signal_gates() {
    let probe = Vec3::new(5.0, 0.0, 1.5);
    let toward_centre = Vec3::new(0.0, 0.0, -28.0);
    let default = Vec3::new(0.0, -28.0, 0.0);

    // SW_A: inactive until the signal turns on.
    let compiled = compile(field_fixture(point_field(
        json!({"require_signal": "z:go"}),
    )));
    let mut state = State::new(&compiled, 0);
    assert!(compiled.gravity_at(probe).distance(default) < 1e-3);
    state.step(&compiled, &IDLE);
    assert!(state.gravity_here(&compiled, probe).distance(toward_centre) < 1e-3);

    // SW_B: active until the signal turns on, and only while it stays on.
    let compiled = compile(field_fixture(point_field(json!({"block_signal": "z:pad"}))));
    let mut state = State::new(&compiled, 0);
    assert!(compiled.gravity_at(probe).distance(toward_centre) < 1e-3);
    state.step(&compiled, &IDLE);
    state.step(&compiled, &IDLE);
    assert!(state.gravity_here(&compiled, probe).distance(default) < 1e-3);

    // SW_SLEEP: the field does not exist while the signal is off.
    let compiled = compile(field_fixture(point_field(json!({"sleep_signal": "z:go"}))));
    assert!(compiled.gravity_at(probe).distance(default) < 1e-3);
    let mut state = State::new(&compiled, 0);
    state.step(&compiled, &IDLE);
    assert!(state.gravity_here(&compiled, probe).distance(toward_centre) < 1e-3);
}

#[test]
fn galaxy_retains_player_gravity_when_no_field_applies() {
    let mut value = fixture();
    value["gravity"] = json!({"vector": [0, -28, 0], "retain_direction": true});
    value["platforms"] = json!([]);
    value["gravity_fields"] = json!([point_field(json!({}))]);
    let compiled = compile(value);
    let mut state = State::new(&compiled, 0);
    // No field at spawn: initialize with a usable reference direction.
    assert_eq!(state.up, Vec3::Y);
    assert_eq!(compiled.gravity_at(Vec3::ZERO), Vec3::ZERO);
    state.position = Vec3::new(5.0, 0.0, 1.5);
    state.step(&compiled, &IDLE);
    assert!(state.up.distance(Vec3::Z) < 1e-5);
    // The zero-field spatial query stays honest. Mario uses his previous
    // direction, as MarioActor::updateGravityVec does with _240.
    state.position = Vec3::new(30.0, 30.0, 30.0);
    state.velocity = Vec3::ZERO;
    assert_eq!(state.gravity_here(&compiled, state.position), Vec3::ZERO);
    state.step(&compiled, &IDLE);
    assert!(state.up.distance(Vec3::Z) < 1e-5);
    assert!(state.velocity.z < -0.9 && state.velocity.y.abs() < 1e-5);
    // Returning to another live field still updates the direction.
    state.position = Vec3::new(6.5, 0.0, 0.0);
    state.velocity = Vec3::ZERO;
    state.step(&compiled, &IDLE);
    assert!(state.up.distance(Vec3::X) < 1e-5);
}

#[test]
fn followers_move_only_while_their_run_signal_is_on_and_restart_from_the_origin() {
    let motion = json!({
        "kind": "rotate", "axis": [0.0, 1.0, 0.0], "speed": 0.0,
        "path": [[5.0, 0.0, 0.0], [15.0, 0.0, 0.0]], "path_speed": 2.0});
    let toward_centre = Vec3::new(0.0, 0.0, -28.0);
    let default = Vec3::new(0.0, -28.0, 0.0);
    let compiled = compile(field_fixture(point_field(json!({
        "follow": {"motion": motion, "run_signal": "z:pad"}}))));
    let mut state = State::new(&compiled, 0);
    // The carrier waits for its switch: the field sits at its authored place.
    let at_start = Vec3::new(5.0, 0.0, 1.5);
    let at_five_seconds = Vec3::new(10.0, 0.0, 1.5);
    for _ in 0..30 {
        put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert!(
        state
            .gravity_here(&compiled, at_start)
            .distance(toward_centre)
            < 1e-3
    );
    // While the hold pad is occupied the field travels 2 m/s along +X.
    for _ in 0..75 {
        put(&mut state, Vec3::new(0.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert!(state.gravity_here(&compiled, at_start).distance(default) < 1e-3);
    assert!(
        state
            .gravity_here(&compiled, at_five_seconds)
            .distance(toward_centre)
            < 1.0
    );
    // Leaving freezes it in place...
    for _ in 0..60 {
        put(&mut state, Vec3::new(-20.0, 0.45, 0.0));
        state.step(&compiled, &IDLE);
    }
    assert!(
        state
            .gravity_here(&compiled, at_five_seconds)
            .distance(toward_centre)
            < 1.0
    );
    // ...and the next entry restarts the carrier from its authored position.
    put(&mut state, Vec3::new(0.0, 0.45, 0.0));
    state.step(&compiled, &IDLE);
    assert!(
        state
            .gravity_here(&compiled, at_start)
            .distance(toward_centre)
            < 2.0
    );
    assert!(
        state
            .gravity_here(&compiled, at_five_seconds)
            .distance(default)
            < 1e-3
    );

    // Without a run signal the follower moves from the first step.
    let compiled = compile(field_fixture(point_field(
        json!({"follow": {"motion": motion}}),
    )));
    let mut state = State::new(&compiled, 0);
    for _ in 0..75 {
        state.step(&compiled, &IDLE);
    }
    assert!(
        state
            .gravity_here(&compiled, at_five_seconds)
            .distance(toward_centre)
            < 1.0
    );
}

#[test]
fn invalid_gravity_gates_are_rejected() {
    let reject = |extra: Value| {
        let value = field_fixture(point_field(extra));
        match serde_json::from_value::<Level>(value) {
            Ok(level) => level.validate().is_err(),
            Err(_) => true,
        }
    };
    assert!(!reject(json!({"require_signal": "z:go"})));
    assert!(reject(json!({"require_signal": "nobody"})));
    assert!(reject(json!({"sleep_signal": "nobody"})));
    assert!(reject(
        json!({"follow": {"motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.0}}})
    ));
    assert!(reject(
        json!({"follow": {"run_signal": "nobody", "motion": {
        "kind": "rotate", "axis": [0, 1, 0], "speed": 0.0,
        "path": [[0, 0, 0], [1, 0, 0]], "path_speed": 1.0}}})
    ));
}
