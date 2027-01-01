//! Fences that turn over, wires, palm leaves and blocks that crush, with Super Mario Sunshine's own Mario. The figures are from the game's PC port.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const START: f32 = 0.45;
const HIP_DROP: u64 = 0x0080_08A9;
const WAIT_ROOF: u64 = 0x0020_0349;
const ROLL_UP: u64 = 0x0020_0345;
const ROLL_DOWN: u64 = 0x0020_0346;
const WIRE_HANGING: u64 = 0x1000_0357;
const FENCE: &str = "SMS_BG_0x010A";

fn square(id: &str, position: [f32; 3], half: f32, surface: &str) -> Value {
    json!({"id":id,"position":position,"vertices":[[-half,0,-half],[half,0,-half],[half,0,half],[-half,0,half]],
        "triangles":[[0,2,1],[0,3,2]],"surfaces":[surface,surface]})
}
fn level(meshes: Value, spawn: [f32; 3]) -> Value {
    json!({"schema_version":1,"id":"fences","name":"Fences","physics_profile":"sunshine",
        "spawn":{"position":spawn,"yaw":0.0},"gravity":{"mode":"uniform","vector":[0,-36,0]},
        "bounds":{"min":[-100,-50,-100],"max":[100,100,100]},"max_steps":100000,
        "meshes":meshes,"player_physics":{"sun_body":true}})
}
fn compile(level: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").unwrap()
}
/// Forward, and the buttons A, L and B.
fn pad(forward: f32, a: bool, l: bool, b: bool) -> [f32; 8] {
    let on = |held: bool| f32::from(u8::from(held));
    [0., forward, on(a), on(l), 0., on(b), 0., 0.]
}
fn mario(s: &State, c: &CompiledLevel) -> Value {
    s.json(c)["sun_mario"].clone()
}
fn status(s: &State, c: &CompiledLevel) -> u64 {
    mario(s, c)["status"].as_u64().unwrap()
}

/// A standing panel in front of him, at z = 2.
fn panel() -> CompiledLevel {
    let meshes = json!([
        square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000"),
        {"id":"panel","position":[0,2.2,2],"vertices":[[2,-2,-0.3],[-2,-2,-0.3],[-2,2,-0.3],[2,2,-0.3],
            [-2,2,0.3],[-2,-2,0.3],[2,-2,0.3],[2,2,0.3]],
         "triangles":[[0,1,2],[2,3,0],[4,5,6],[6,7,4]],"surfaces":[FENCE,FENCE,FENCE,FENCE],
         "motion":{"kind":"rotate","axis":[0,1,0],"speed":0,"sun_part":{"part":"panel","step":4}}}
    ]);
    compile(level(meshes, [0., START, 0.]))
}

#[test]
fn a_punched_panel_takes_him_to_its_other_side() {
    let c = panel();
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 8]);
    }
    for control in 0..40 {
        s.step(&c, &pad(1., control < 8, false, false));
    }
    for _ in 0..25 {
        s.step(&c, &[0.; 8]);
    }
    assert!(status(&s, &c) & 0x1ff == 0x168, "{:x}", status(&s, &c));
    let before = s.position;
    assert!((before.z - 1.2).abs() < 0.01, "{before}");
    for control in 0..40 {
        s.step(&c, &pad(0., false, false, control < 2));
    }
    // Half a turn about the middle of the panel.
    assert!((s.position.z - 2.8).abs() < 0.01, "{}", s.position);
    assert!((s.position.x + before.x).abs() < 0.05, "{}", s.position);
    assert!((s.position.y - before.y).abs() < 0.01, "{}", s.position);
    assert!(s.facing.z < -0.99);
    assert!(status(&s, &c) & 0x1ff == 0x168);
}

#[test]
fn a_hatch_lets_him_down_with_a_pound_and_up_with_a_kick() {
    let roll: Vec<[f32; 2]> = (0..78)
        .map(|k| [k as f32 / 78. * std::f32::consts::TAU, 0.])
        .collect();
    let (half, up) = (2., 6.);
    let meshes = json!([
        square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000"),
        {"id":"hatch","position":[0,up,0],"rotation":[-std::f32::consts::FRAC_PI_2,0,0],
         "vertices":[[half,-half,0],[-half,-half,0],[-half,half,0],[half,half,0]],
         "triangles":[[0,1,2],[2,3,0],[2,1,0],[0,3,2]],"surfaces":[FENCE,FENCE,FENCE,FENCE],
         "motion":{"kind":"rotate","axis":[0,1,0],"speed":0,"sun_part":{"part":"hatch","roll":roll}}}
    ]);
    let c = compile(level(meshes, [0., up + START + 0.2, 0.]));
    let mut s = State::new(&c, 0);
    for _ in 0..30 {
        s.step(&c, &[0.; 8]);
    }
    assert!((s.position.y - START - up).abs() < 0.01, "{}", s.position);
    let mut seen = Vec::new();
    for control in 0..80 {
        s.step(&c, &pad(0., control < 3, (8..11).contains(&control), false));
        seen.push(status(&s, &c));
    }
    assert!(seen.contains(&HIP_DROP) && seen.contains(&ROLL_DOWN));
    assert_eq!(status(&s, &c), WAIT_ROOF);
    assert!(
        (s.position.y - START - up + 1.6).abs() < 0.01,
        "{}",
        s.position
    );
    seen.clear();
    for control in 0..40 {
        s.step(&c, &pad(0., control < 2, false, false));
        seen.push(status(&s, &c));
    }
    assert!(seen.contains(&ROLL_UP));
    assert!(
        s.grounded && (s.position.y - START - up).abs() < 0.01,
        "{}",
        s.position
    );
}

#[test]
fn an_impossible_fence_is_refused() {
    for part in [
        json!({"part":"panel","step":0}),
        json!({"part":"hatch","roll":[[0,0]]}),
    ] {
        let mut mesh = square("panel", [0., 5., 0.], 2., FENCE);
        mesh["motion"] = json!({"kind":"rotate","axis":[0,1,0],"speed":0,"sun_part":part});
        let level = level(
            json!([square("ground", [0., 0., 0.], 9., "SMS_BG_0x0000"), mesh]),
            [0., START, 0.],
        );
        assert!(CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").is_err());
    }
}

#[test]
fn he_lands_on_a_wire_and_swings_under_it() {
    let mut course = level(
        json!([square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000")]),
        [0., 8., 0.],
    );
    course["wires"] = json!([{"id":"wire","position":[0,6,0],"rotation":[0,0,0],"size":[1,3,20]}]);
    let c = compile(course);
    let mut s = State::new(&c, 0);
    for _ in 0..120 {
        s.step(&c, &[0.; 8]);
    }
    let on_wire = |s: &State| (0x150..=0x15c).contains(&(status(s, &c) & 0x1ff));
    assert!(on_wire(&s), "{:x}", status(&s, &c));
    let feet = s.position.y - START;
    // The rope runs along the top of its box, and sags under him.
    assert!((7.3..7.5).contains(&feet), "{feet}");
    // B lets him down to hang by his hands. His position stays at the rope.
    for control in 0..60 {
        s.step(&c, &pad(0., false, false, control < 2));
    }
    assert_eq!(status(&s, &c), WIRE_HANGING);
}

#[test]
fn a_palm_leaf_sags_under_him_and_springs_back() {
    let c = compile(level(
        json!([
            square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000"),
            {"id":"leaf","position":[0,8,0],"vertices":[[-1,0,0],[1,0,0],[1,0,4],[-1,0,4]],"triangles":[[0,2,1],[0,3,2]],
             "surfaces":["SMS_BG_0x0000","SMS_BG_0x0000"],
             "motion":{"kind":"rotate","axis":[1,0,0],"speed":0,"sun_part":{"part":"leaf","touch":0.001,"pound":0.006,
                "stiffness":0.01,"damping":0.97,"foot":[0,0,0],"reach":6,"height":14}}}
        ]),
        [0., 8. + START, 2.],
    ));
    let mut s = State::new(&c, 0);
    let height = |s: &State| f64::from(s.position.y - START);
    for _ in 0..200 {
        s.step(&c, &[0.; 8]);
    }
    // A tenth of a radian, two metres from its joint.
    assert!(
        (height(&s) - (8. - 2. * 0.1_f64.tan())).abs() < 0.02,
        "{}",
        height(&s)
    );
    for control in 0..12 {
        s.step(&c, &pad(0., control < 4, false, false));
    }
    let mut lowest = height(&s);
    for control in 0..60 {
        s.step(&c, &pad(0., false, control == 0, false));
        lowest = lowest.min(height(&s));
    }
    assert!(lowest < 7.7, "a pound pushes it further down: {lowest}");
}

#[test]
fn a_block_crushes_him_against_a_wall() {
    let wall = |id: &str, x: f32, motion: Value| {
        // Faces away from the middle of the level on both sides.
        let mut mesh = json!({"id":id,"position":[x,0,0],
            "vertices":[[-0.5,0,-5],[-0.5,0,5],[-0.5,4,5],[-0.5,4,-5],[0.5,0,-5],[0.5,0,5],[0.5,4,5],[0.5,4,-5]],
            "triangles":[[0,1,2],[0,2,3],[4,6,5],[4,7,6]],"surfaces":vec!["SMS_BG_0x0000"; 4]});
        if !motion.is_null() {
            mesh["motion"] = motion;
        }
        mesh
    };
    let lift = json!({"kind":"ping_pong","axis":[0,1,0],"speed":0,"normal_lift":{"unit_scale":0.01,"nodes":[
        {"position":[6,0,0],"connections":[1],"flags":2048,"pitch":3,"yaw":200,"roll":65535},
        {"position":[0.5,0,0],"connections":[0],"flags":2048,"pitch":6,"yaw":200,"roll":65535}]}});
    for (stands, dies) in [(0.05, true), (-20., false)] {
        let c = compile(level(
            json!([
                square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000"),
                wall("wall", -1., Value::Null),
                wall("block", 6., lift.clone())
            ]),
            [stands, START, 0.],
        ));
        let mut s = State::new(&c, 0);
        for _ in 0..400 {
            s.step(&c, &[0.; 8]);
        }
        assert_eq!(s.terminated, dies, "from x = {stands}: {}", mario(&s, &c));
    }
}

/// A floor with goop on the half ahead of him, from z = 2.
fn goopy(kind: &str) -> CompiledLevel {
    let mut level = level(
        json!([square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000")]),
        [0., START, 0.],
    );
    level["goop"] = json!({
        "layers": [{"kind": kind, "min": [-10.24, 0, 2], "max": [10.24, 22.48], "cell": 0.32, "width": 64, "height": 64,
            "depth": [4096, 0], "amount": [4096, 255]}],
        "clean": [4096, 10], "pollute": [4096, 160]});
    compile(level)
}

#[test]
fn goop_makes_him_slide_burns_him_and_shocks_him() {
    for (kind, seen) in [
        ("slip", 0x0004_045C),
        ("fire", 0x0002_08B7),
        ("electric", 0x0002_0338),
    ] {
        let c = goopy(kind);
        let mut s = State::new(&c, 0);
        let mut met = false;
        for _ in 0..40 {
            s.step(&c, &pad(1., false, false, false));
            if !met && status(&s, &c) == seen {
                met = true;
                assert!(s.position.z > 1.5, "{}", s.position);
            }
        }
        assert!(met, "{kind}");
        let hurt = mario(&s, &c)["health"].as_i64().unwrap() < 8;
        assert_eq!(hurt, kind != "slip", "{kind}");
    }
}

#[test]
fn a_goop_map_that_does_not_fill_its_size_is_refused() {
    let mut level = level(
        json!([square("ground", [0., 0., 0.], 40., "SMS_BG_0x0000")]),
        [0., START, 0.],
    );
    level["goop"] = json!({
        "layers": [{"kind": "slip", "min": [0, 0, 0], "max": [1, 1], "cell": 0.5, "width": 2, "height": 2,
            "depth": [4, 0], "amount": [3, 255]}],
        "clean": [4096, 10], "pollute": [4096, 160]});
    let level = serde_json::from_value::<Level>(level).unwrap();
    assert!(CompiledLevel::new(level, "").is_err());
}

#[test]
fn he_rides_yoshi_flutters_and_jumps_off() {
    let mut course = level(
        json!([square("ground", [0., 0., 0.], 60., "SMS_BG_0x0000")]),
        [0., START, 0.],
    );
    course["sun_yoshi"] = json!({"position":[0,0,1.4],"yaw":90.0});
    let c = compile(course);
    let mut s = State::new(&c, 0);
    // He jumps on the spot once he stands, and comes down within reach of him.
    for control in 0..90 {
        s.step(&c, &pad(0., (30..33).contains(&control), false, false));
    }
    let yoshi = |s: &State| mario(s, &c)["yoshi"]["is"].clone();
    assert_eq!(yoshi(&s), "ridden");
    assert!((s.position.z - 1.4).abs() < 1e-3, "{}", s.position);
    assert!(s.facing.x > 0.99, "{}", s.facing);
    // Held, the button keeps him up longer than it lifts him: 120 updates of a flutter.
    let airborne = |s: &mut State, held: usize| {
        let mut controls = 0;
        loop {
            s.step(&c, &pad(0., controls < held, false, false));
            controls += 1;
            if s.grounded || controls > 200 {
                break controls;
            }
        }
    };
    let short = airborne(&mut s, 3);
    for _ in 0..20 {
        s.step(&c, &[0.; 8]);
    }
    let long = airborne(&mut s, 200);
    assert!(long > short + 25 && long < 120, "{short} {long}");
    for _ in 0..20 {
        s.step(&c, &[0.; 8]);
    }
    let from = s.position;
    for control in 0..60 {
        let mut action = [0.; 8];
        action[6] = f32::from(u8::from(control < 2));
        s.step(&c, &action);
    }
    assert_eq!(yoshi(&s), "waiting");
    assert!(s.grounded && from.x - s.position.x > 1.3, "{}", s.position);
}
