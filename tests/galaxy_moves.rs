//! Short button sequences played in Super Mario Galaxy 2, repeated here without any correction.
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/galaxy_moves.json")).unwrap()
}

fn arena(player_physics: Value) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "moves", "name": "Moves",
        "physics_profile": "galaxy", "spawn": {"position": [0.0, 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0], "retain_direction": true},
        "bounds": {"min": [-200.0, -90.0, -200.0], "max": [200.0, 90.0, 200.0]},
        "platforms": [{"id": "floor", "position": [0.0, -0.5, 0.0], "size": [150.0, 1.0, 150.0]}],
        "player_physics": player_physics
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

/// The controls of a sequence such as `w12 wJ1 -5`.
fn controls(keys: &str) -> Vec<[f32; 5]> {
    let mut all = Vec::new();
    for held in keys.split(' ') {
        let digits = held.find(|c: char| c.is_ascii_digit()).unwrap();
        let on = |key: char| f32::from(held[..digits].contains(key));
        let (x, y) = (on('d') - on('a'), on('s') - on('w'));
        let share = if x != 0.0 && y != 0.0 { HALF } else { 1.0 };
        let control = [x * share, y * share, on('J'), on('C'), on('X')];
        all.extend(std::iter::repeat_n(
            control,
            held[digits..].parse().unwrap(),
        ));
    }
    all
}

/// He stands still for a while first, as in the recordings.
fn standing(c: &CompiledLevel) -> State {
    let mut state = State::new(c, 0);
    state.facing = Vec3::NEG_Z;
    for _ in 0..60 {
        state.step(c, &[0.0; 5]);
    }
    assert!(state.grounded);
    state
}

#[test]
fn the_moves_end_where_the_game_ends_them() {
    const NEAR: f32 = 0.04;
    let fixture = fixture();
    let c = arena(fixture["player_physics"].clone());
    let mut wrong = Vec::new();
    for (name, record) in fixture["moves"].as_object().unwrap() {
        let mut state = standing(&c);
        let from = state.position;
        let feet: Vec<[f32; 4]> = serde_json::from_value(record["feet"].clone()).unwrap();
        let mut feet = feet.iter().peekable();
        let all = controls(record["keys"].as_str().unwrap());
        for (i, control) in all.iter().enumerate() {
            state.step(&c, control);
            if let Some([at, game @ ..]) = feet.next_if(|record| record[0] as usize == i + 1) {
                let far = (state.position - from).distance((*game).into());
                if far > NEAR {
                    wrong.push(format!("{name} after {at}: {far:.3} m"));
                    break;
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_spin_on_the_spot_holds_him_in_the_first_galaxy_only() {
    // Sweet Sweet in Dolphin: a slanted stick pressed with the spin moves him only when it ends.
    let mut physics = fixture()["player_physics"].clone();
    let run = |physics: &Value| {
        let c = arena(physics.clone());
        let mut state = standing(&c);
        let from = state.position;
        state.step(&c, &[-HALF, -HALF, 0.0, 0.0, 1.0]);
        (0..25)
            .map(|_| {
                state.step(&c, &[-HALF, -HALF, 0.0, 0.0, 0.0]);
                state.position.distance(from)
            })
            .collect::<Vec<_>>()
    };
    let second = run(&physics);
    physics["ground_response"]["galaxy_walk"]["turn"]["waits"] = json!(true);
    let first = run(&physics);
    assert!(second[16] > 0.8, "{second:?}");
    assert!(first[16] < 1e-3 && first[24] > 0.05, "{first:?}");
}
