//! Surface labels with gameplay meaning: slippery and icy floors, quicksand, horizontal wind.
use mario_rl::{
    collision::SurfaceProps,
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

fn floor(label: &str) -> CompiledLevel {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1, "id": "surface", "name": "Surface",
        "spawn": {"position": [0, 0.5, 0]}, "bounds": {"min": [-300, -50, -300], "max": [300, 50, 300]},
        "meshes": [{"id": "floor", "vertices": [[-200, 0, -200], [200, 0, -200], [200, 0, 200], [-200, 0, 200]],
            "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": [label, label]}]
    }))
    .unwrap();
    level.validate().unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn run(label: &str, forward_steps: usize, coast_steps: usize) -> (f32, f32, bool) {
    let c = floor(label);
    let mut state = State::new(&c, 0);
    for _ in 0..30 {
        state.step(&c, &[0.0; 5]);
    }
    for _ in 0..forward_steps {
        state.step(&c, &[0.0, 1.0, 0.0, 0.0, 0.0]);
    }
    let speed = state.velocity.length();
    for _ in 0..coast_steps {
        state.step(&c, &[0.0; 5]);
    }
    (speed, state.position.z, state.done())
}

#[test]
fn labels_map_to_surface_properties() {
    let (props, _, lethal) = SurfaceProps::from_label("SURFACE_DEFAULT");
    assert_eq!((props, lethal), (SurfaceProps::default(), false));
    assert_eq!(SurfaceProps::from_label("SURFACE_NOT_SLIPPERY").0.grip, 1.0);
    assert_eq!(SurfaceProps::from_label("SURFACE_SLIPPERY").0.grip, 0.4);
    assert_eq!(
        SurfaceProps::from_label("SURFACE_VERY_SLIPPERY").0.grip,
        0.12
    );
    assert_eq!(SurfaceProps::from_label("SURFACE_ICE").0.grip, 0.12);
    assert_eq!(
        SurfaceProps::from_label("SURFACE_HARD_SLIPPERY").0.grip,
        0.4
    );
    assert!(SurfaceProps::from_label("SURFACE_DEEP_QUICKSAND").2);
    assert!(SurfaceProps::from_label("SURFACE_INSTANT_QUICKSAND").2);
    assert!(!SurfaceProps::from_label("SURFACE_SHALLOW_QUICKSAND").2);
    // The source only slows Mario past a depth that still shallow quicksand never reaches.
    for (label, slow) in [
        ("SURFACE_SHALLOW_QUICKSAND", 1.0),
        ("SURFACE_SHALLOW_MOVING_QUICKSAND@43", 0.5),
        ("SURFACE_QUICKSAND", 0.5),
    ] {
        assert_eq!(SurfaceProps::from_label(label).0.slow, slow, "{label}");
    }
    // parameter 0x2B: angle 43/256 of a turn, speed index 0 (12 units/frame = 3.6 m/s)
    let (_, flow, _) = SurfaceProps::from_label("SURFACE_SHALLOW_MOVING_QUICKSAND@43");
    assert!((flow.length() - 3.6).abs() < 1e-4 && flow.x > 0.0 && flow.z > 0.0);
    let (wind, _, _) = SurfaceProps::from_label("SURFACE_HORIZONTAL_WIND@0");
    assert!(wind.wind.z > 10.0 && wind.wind.x.abs() < 1e-4);
}

#[test]
fn ice_takes_longer_to_speed_up_and_to_stop() {
    let (normal_speed, normal_z, _) = run("SURFACE_DEFAULT", 20, 15);
    let (ice_speed, ice_z, _) = run("SURFACE_ICE", 20, 15);
    assert!(
        ice_speed < normal_speed * 0.8,
        "slower to accelerate: {ice_speed} vs {normal_speed}"
    );
    let (_, long_normal, _) = run("SURFACE_DEFAULT", 20, 90);
    let (_, long_ice, _) = run("SURFACE_ICE", 20, 90);
    assert!(
        long_ice - ice_z > 0.3,
        "still sliding on ice: {ice_z} -> {long_ice}"
    );
    assert!(
        long_normal - normal_z < 0.2,
        "a normal floor has stopped by then"
    );
}

#[test]
fn deep_quicksand_kills_and_quicksand_slows() {
    let (_, _, dead) = run("SURFACE_DEEP_QUICKSAND", 0, 5);
    assert!(dead);
    let (normal, _, _) = run("SURFACE_DEFAULT", 40, 0);
    let (slow, _, dead) = run("SURFACE_QUICKSAND", 40, 0);
    assert!(!dead && slow < normal * 0.7, "{slow} vs {normal}");
    let (shallow, _, dead) = run("SURFACE_SHALLOW_QUICKSAND", 40, 0);
    assert!(!dead && shallow == normal, "{shallow} vs {normal}");
}

#[test]
fn moving_quicksand_carries_and_wind_pushes() {
    // angle 0 = +Z
    let (_, z, _) = run("SURFACE_MOVING_QUICKSAND@0", 0, 60);
    assert!(z > 3.0, "carried along +Z: {z}");
    let (_, z, _) = run("SURFACE_HORIZONTAL_WIND@0", 0, 60);
    assert!(z > 1.0, "pushed along +Z: {z}");
    let (_, z, _) = run("SURFACE_DEFAULT", 0, 60);
    assert!(z.abs() < 0.01);
}
