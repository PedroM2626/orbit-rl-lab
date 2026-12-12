use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

fn document() -> Value {
    json!({"schema_version":1,"id":"sunshine_controls","name":"Sunshine controls",
        "physics_profile":"sunshine","spawn":{"position":[0,0.45,0]},
        "bounds":{"min":[-50,-100,-50],"max":[50,100,50]},
        "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[80,1,80]}],
        "fludd":{"nozzle":"hover","water_max":100,"switchable":true,"start_with_spray":true,
            "nozzles":{"spray":{"drain_fraction_per_second":0.1},
                "hover":{"drain_fraction_per_second":0.1,"max_active_seconds":0.5},
                "rocket":{"charge_seconds":0.3,"rocket_cost_fraction":0.2},
                "turbo":{"charge_seconds":0.3,"drain_fraction_per_second":0.1}}}})
}
fn compile(v: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(v).unwrap(), "").unwrap()
}

#[test]
fn equipment_is_scoped_to_the_visit_and_restored_on_reset() {
    let mut v = document();
    v["variants"] =
        json!([{"id":"first","name":"First visit"},{"id":"return","name":"Return visit"}]);
    v["default_variant"] = json!("first");
    v["fludd"]["variants"] = json!(["return"]);
    let level: Level = serde_json::from_value(v.clone()).unwrap();
    let first = CompiledLevel::new(level.clone(), "first").unwrap();
    let revisit = CompiledLevel::new(level, "return").unwrap();
    assert!(first.level.fludd.is_none());
    assert!(revisit.level.fludd.is_some());
    let mut no_gun = State::new(&first, 0);
    let mut gun = State::new(&revisit, 0);
    for _ in 0..10 {
        no_gun.step(&first, &[0., 0., 0., 0., 1.]);
        gun.step(&revisit, &[0., 0., 0., 0., 1.]);
    }
    assert_eq!(no_gun.water, 0.);
    assert!(gun.water > 0. && gun.water < 100.);
    assert_eq!(State::new(&revisit, 0).water, 100.);
    v["fludd"]["variants"] = json!(["missing"]);
    assert!(serde_json::from_value::<Level>(v)
        .unwrap()
        .validate()
        .is_err());
}

/// A 15 degree slope of one surface type, rising along X, with the character just above it.
fn slope(profile: &str, surface: &str) -> CompiledLevel {
    let rise = 20.0 * 15f32.to_radians().tan();
    let mut v = document();
    v["physics_profile"] = json!(profile);
    v.as_object_mut().unwrap().remove("fludd");
    v["platforms"] = json!([]);
    v["spawn"] = json!({"position":[0,0.65,0]});
    v["meshes"] = json!([{"id":"slope",
        "vertices":[[-20,-rise,-20],[20,rise,-20],[20,rise,20],[-20,-rise,20]],
        "triangles":[[0,2,1],[0,3,2]],"surfaces":[surface,surface]}]);
    compile(v)
}

/// Metres moved in ten idle seconds after landing.
fn idle_drift(c: &CompiledLevel) -> f32 {
    let mut s = State::new(c, 0);
    for _ in 0..60 {
        s.step(c, &[0.; 5]);
    }
    let start = s.position;
    for _ in 0..300 {
        s.step(c, &[0.; 5]);
    }
    assert!(s.grounded);
    s.position.distance(start)
}

#[test]
fn a_standing_sunshine_mario_keeps_his_place_on_a_slope_that_is_not_slippery() {
    assert!(idle_drift(&slope("sunshine", "SMS_BG_0x0000")) < 1e-3);
    assert!(idle_drift(&slope("sunshine", "SMS_BG_0x0003")) < 1e-3);
    // The other profiles are unchanged.
    assert!(idle_drift(&slope("mario64", "SURFACE_DEFAULT")) > 1.0);
}

#[test]
fn slip_floors_carry_a_sunshine_mario_down_and_only_the_slider_lets_him_jump() {
    let tilt = 15f32.to_radians().tan();
    let points = [[-200., -200. * tilt], [200., 200. * tilt]];
    for (surface, jumps) in [("SMS_BG_0x0001", false), ("SMS_BG_0xA00C", true)] {
        let c = strip(&points, [0., 0.], surface);
        let mut s = State::new(&c, 0);
        for _ in 0..45 {
            s.step(&c, &[0.; 5]);
        }
        let start = s.position.x;
        for _ in 0..30 {
            s.step(&c, &[0.; 5]);
        }
        assert!(
            s.grounded && start - s.position.x > 4.,
            "{surface} {}",
            s.position
        );
        s.step(&c, &[0., 0., 1., 0., 0.]);
        s.step(&c, &[0., 0., 1., 0., 0.]);
        assert_eq!(!s.grounded, jumps, "{surface}");
    }
}

#[test]
fn a_course_that_holds_sliding_back_lets_him_jump_off_a_slip_floor() {
    let tilt = 15f32.to_radians().tan();
    let mut v = strip_document(
        &[[-200., -200. * tilt], [200., 200. * tilt]],
        [0., 0.],
        "SMS_BG_0x0001",
    );
    v["sunshine_slip"] = json!(false);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..45 {
        s.step(&c, &[0.; 5]);
    }
    let start = s.position.x;
    for _ in 0..30 {
        s.step(&c, &[0.; 5]);
    }
    assert!((start - s.position.x).abs() < 1., "{}", s.position);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    assert!(!s.grounded);
}

#[test]
fn a_sunshine_slide_ends_on_ordinary_ground() {
    let tilt = 30f32.to_radians().tan();
    let mut v: Value = strip_document(
        &[[-200., 0.], [0., 0.], [20., 20. * tilt]],
        [18., 18. * tilt],
        "SMS_BG_0xA00C",
    );
    v["meshes"][0]["surfaces"] = json!([
        "SMS_BG_0x0000",
        "SMS_BG_0x0000",
        "SMS_BG_0xA00C",
        "SMS_BG_0xA00C"
    ]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..150 {
        s.step(&c, &[0.; 5]);
    }
    let resting = s.position;
    for _ in 0..60 {
        s.step(&c, &[0.; 5]);
    }
    assert!(resting.x < -2. && resting.x > -30., "{resting}");
    assert!(s.grounded && s.position.distance(resting) < 1e-3);
}

/// A strip along X through the given (x, y) points, with the character above `start`.
fn strip(points: &[[f32; 2]], start: [f32; 2], surface: &str) -> CompiledLevel {
    compile(strip_document(points, start, surface))
}

fn strip_document(points: &[[f32; 2]], start: [f32; 2], surface: &str) -> Value {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for &[x, y] in points {
        vertices.push([x, y, -20.]);
        vertices.push([x, y, 20.]);
    }
    for a in (0..vertices.len() - 2).step_by(2) {
        triangles.push([a, a + 1, a + 3]);
        triangles.push([a, a + 3, a + 2]);
    }
    let surfaces = vec![surface; triangles.len()];
    let mut v = document();
    v.as_object_mut().unwrap().remove("fludd");
    v["platforms"] = json!([]);
    v["spawn"] = json!({"position":[start[0],start[1] + 0.75,3.]});
    v["meshes"] =
        json!([{"id":"strip","vertices":vertices,"triangles":triangles,"surfaces":surfaces}]);
    v
}

/// Runs along X after settling and returns the metres per second along X over each of the
/// last thirty controls, and whether the character stayed on the floor throughout.
fn run_along(c: &CompiledLevel, stick: f32, controls: usize) -> (Vec<f32>, bool) {
    let mut s = State::new(c, 0);
    for _ in 0..30 {
        s.step(c, &[0.; 5]);
    }
    let mut speeds = Vec::new();
    let mut grounded = true;
    for _ in 0..controls {
        let before = s.position.x;
        s.step(c, &[stick, 0., 0., 0., 0.]);
        speeds.push((s.position.x - before) * 30.);
        grounded &= s.grounded;
    }
    (speeds.split_off(controls - 30), grounded)
}

#[test]
fn a_running_sunshine_mario_keeps_the_speed_shortened_by_the_slope_both_ways() {
    let (flat, _) = run_along(
        &strip(&[[-80., 0.], [80., 0.]], [0., 0.], "SMS_BG_0x0000"),
        1.,
        60,
    );
    let flat: f32 = flat.iter().sum::<f32>() / 30.;
    // Rays onto these wide triangles are less exact the steeper they are.
    for degrees in [15f32, 30., 45., 50.] {
        let rise = 80. * degrees.to_radians().tan();
        let c = strip(&[[-80., -rise], [80., rise]], [0., 0.], "SMS_BG_0x0000");
        for stick in [1., -1.] {
            let (speeds, grounded) = run_along(&c, stick, 60);
            let speed = speeds.iter().sum::<f32>().abs() / 30.;
            // walkProcess: the level speed times the upward part of the normal, uphill or down.
            let expected = flat * degrees.to_radians().cos();
            assert!((speed - expected).abs() < 0.1, "{degrees} {stick} {speed}");
            assert!(grounded, "{degrees} {stick}");
        }
    }
}

#[test]
fn a_running_sunshine_mario_stays_on_the_floor_across_creases() {
    let drop = 60. * 20f32.to_radians().tan();
    for points in [
        [[-60., 0.], [0., 0.], [60., -drop]],
        [[-60., 0.], [0., 0.], [60., drop]],
        [[-60., drop], [0., 0.], [60., 0.]],
    ] {
        let start = if points[0][1] > 0. {
            [-8., drop * 8. / 60.]
        } else {
            [-8., 0.]
        };
        let (speeds, grounded) = run_along(&strip(&points, start, "SMS_BG_0x0000"), 1., 75);
        assert!(grounded, "{points:?}");
        assert!(speeds.iter().all(|&v| v > 8.5), "{points:?} {speeds:?}");
    }
}

#[test]
fn a_standing_sunshine_mario_still_slides_off_a_ledge_under_a_sloped_contact() {
    let mut v = document();
    v.as_object_mut().unwrap().remove("fludd");
    v["platforms"] = json!([{"id":"top","position":[-5,-0.5,0],"size":[10,1,10]}]);
    // The centre is past the edge: only the corner holds the sphere.
    v["spawn"] = json!({"position":[0.2,0.6,0]});
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..300 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.position.y < -1.0, "{}", s.position);
}

#[test]
fn five_controls_and_zero_extended_controls_replay_identically() {
    for profile in ["mario64", "galaxy", "sunshine"] {
        let mut v = document();
        v["physics_profile"] = json!(profile);
        if profile != "sunshine" {
            v.as_object_mut().unwrap().remove("fludd");
        }
        let c = compile(v);
        let mut original = State::new(&c, 17);
        let mut extended = original.clone();
        for k in 0..120 {
            let a = [
                0.6,
                0.2,
                (k % 17 == 0) as u8 as f32,
                0.,
                (k % 9 < 3) as u8 as f32,
            ];
            let b = [a[0], a[1], a[2], a[3], a[4], 0., 0., 0.];
            assert_eq!(original.step(&c, &a), extended.step(&c, &b));
            assert_eq!(original.json(&c), extended.json(&c));
        }
    }
}

#[test]
fn nozzle_switch_is_edge_triggered_and_preserves_tank_fraction() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    s.water = 41.;
    let switch = [0., 0., 0., 0., 0., 0., 1., 0.];
    s.step(&c, &switch);
    assert_eq!(s.nozzle, "hover");
    for _ in 0..8 {
        s.step(&c, &switch);
    }
    assert_eq!(s.nozzle, "hover");
    assert_eq!(s.water, 41.);
    s.step(&c, &[0.; 8]);
    s.step(&c, &switch);
    assert_eq!(s.nozzle, "spray");
    assert_eq!(s.water, 41.);
    let mut copy = s.clone();
    for _ in 0..12 {
        assert_eq!(s.step(&c, &switch), copy.step(&c, &switch));
    }
    assert_eq!(s.json(&c), copy.json(&c));
}

#[test]
fn hover_exhausts_its_burst_before_the_tank_and_turbo_has_a_charge() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    s.nozzle = "hover".into();
    s.position.y = 20.;
    s.grounded = false;
    for _ in 0..25 {
        s.step(&c, &[0., 0., 0., 0., 1.]);
    }
    assert!(s.fludd_active_time >= 0.5);
    assert!(s.water > 94. && s.water < 96.);
    assert_eq!(s.mechanics_features(&c)[3], 0.);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.fludd_active_time, 0.);
    let mut s = State::new(&c, 0);
    s.nozzle = "turbo".into();
    for _ in 0..6 {
        s.step(&c, &[0., 1., 0., 0., 1.]);
    }
    assert_eq!(s.water, 100.);
    for _ in 0..8 {
        s.step(&c, &[0., 1., 0., 0., 1.]);
    }
    assert!(s.water < 100. && s.velocity.z.abs() > 15.);
}

#[test]
fn releasing_the_hover_in_the_air_spends_it_until_the_next_landing() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    s.nozzle = "hover".into();
    s.position.y = 6.;
    s.grounded = false;
    let hover = [0., 0., 0., 0., 1.];
    for _ in 0..4 {
        s.step(&c, &hover);
    }
    assert!(s.velocity.y > 0.);
    s.step(&c, &[0.; 5]);
    let (water, mut falling) = (s.water, s.velocity.y);
    // Pressing again neither lifts nor sprays, and the gauge reads empty.
    for _ in 0..5 {
        s.step(&c, &hover);
        assert!(!s.grounded && s.velocity.y < falling);
        falling = s.velocity.y;
    }
    assert_eq!(s.water, water);
    assert_eq!(s.mechanics_features(&c)[3], 0.);
    // Switching nozzles in the air does not bring it back either.
    for a in [[0., 0., 0., 0., 0., 0., 1., 0.], [0.; 8]] {
        s.step(&c, &a);
        s.step(&c, &a);
    }
    s.nozzle = "hover".into();
    s.step(&c, &hover);
    assert_eq!(s.water, water);
    for _ in 0..90 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.grounded);
    s.step(&c, &[0., 0., 1., 0., 0.]);
    for _ in 0..3 {
        s.step(&c, &[0., 0., 1., 0., 0.]);
    }
    for _ in 0..4 {
        s.step(&c, &hover);
    }
    assert!(s.water < water && s.velocity.y > 0.);
}

#[test]
fn an_airborne_checkpoint_starts_a_fresh_hover() {
    let mut v = document();
    v["waypoints"] = json!([{
        "id": "checkpoint", "position": [0, 6, 0], "radius": 1, "respawn": true
    }]);
    v["hazards"] = json!([{
        "id": "kill", "kind": "kill", "position": [10, 6, 0], "size": [2, 2, 2]
    }]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.nozzle = "hover".into();
    s.position.y = 6.;
    s.grounded = false;
    let hover = [0., 0., 0., 0., 1.];
    s.step(&c, &hover);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.mechanics_features(&c)[3], 0.);

    s.position = Vec3::new(10., 6., 0.);
    s.step(&c, &[0.; 5]);
    assert_eq!(s.deaths, 1);
    assert!(!s.grounded && !s.terminated && s.position.y == 6.);

    let water = s.water;
    s.step(&c, &hover);
    assert!(s.water < water && s.velocity.y > 0.);
}

#[test]
fn water_stuns_and_reveals_only_before_occluding_collision() {
    for wall in [false, true] {
        let mut v = document();
        v["enemies"] = json!([{"id":"stu","kind":"goomba","position":[0,0.7,4],"radius":0.5}]);
        v["breakables"] = json!([{"id":"hidden","kind":"box","attack":"water","position":[0,0.7,5],"size":[1,1,1]}]);
        if wall {
            v["platforms"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id":"wall","position":[0,2,2],"size":[5,4,0.2]}));
        }
        let c = compile(v);
        let mut s = State::new(&c, 0);
        s.facing = Vec3::Z;
        s.step(&c, &[0., 0., 0., 0., 1., 0., 0., 0.]);
        assert!(s.spraying && s.water < 100.);
        assert_eq!(s.broken_breakables[0], !wall);
        assert_eq!(
            s.json(&c)["wet_enemies"].as_array().unwrap().len(),
            (!wall) as usize
        );
        if wall {
            assert!(s.spray_end.z < 2.);
        }
        let mut clone = s.clone();
        for _ in 0..65 {
            s.step(&c, &[0.; 8]);
            clone.step(&c, &[0.; 8]);
        }
        assert_eq!(s.json(&c), clone.json(&c));
        assert_eq!(s.json(&c)["wet_enemies"], json!([]));
    }
}

#[test]
fn nozzle_box_requires_a_descending_stomp_and_excludes_dive() {
    let mut v = document();
    v["breakables"] =
        json!([{"id":"box","kind":"box","attack":"stomp","position":[0,1,0],"size":[2,2,2]}]);
    v["collectibles"] = json!([{"id":"rocket","kind":"nozzle_rocket","position":[0,0.5,0],
        "spawn":{"trigger":"breakable","source":"box","at":"authored"}}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.; 8]);
    assert!(!s.broken_breakables[0]);
    s.position = Vec3::new(0., 2.1, 0.);
    s.velocity = Vec3::new(0., -2., 0.);
    s.grounded = false;
    s.step(&c, &[0., 0., 0., 0., 0., 1., 0., 0.]);
    assert!(s.diving && !s.broken_breakables[0]);
    s = State::new(&c, 0);
    s.water = 23.;
    s.position.y = 2.1;
    s.velocity.y = -2.;
    s.grounded = false;
    s.step(&c, &[0.; 8]);
    assert!(s.broken_breakables[0] && s.collectible_spawned[0]);
    for _ in 0..30 {
        s.step(&c, &[0.; 8]);
    }
    assert_eq!(s.nozzle, "rocket");
    assert_eq!(s.water, 23.);
}

#[test]
fn optional_mechanics_features_are_finite_and_absent_equipment_is_zero() {
    let mut v = document();
    v.as_object_mut().unwrap().remove("fludd");
    let c = compile(v);
    let s = State::new(&c, 0);
    let f = s.mechanics_features(&c);
    assert!(f.iter().all(|x| x.is_finite()));
    assert_eq!(&f[0..4], &[0.; 4]);
}

#[test]
fn descending_wall_slide_is_bounded_and_a_wall_jump_pushes_away() {
    let mut v = document();
    v["platforms"] = json!([{"id":"wall","position":[2,0,0],"size":[0.4,80,20]}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(1.3, 20., 0.);
    s.velocity = Vec3::new(5., -2., 0.);
    s.grounded = false;
    for _ in 0..20 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!(s.wall_sliding && !s.grounded, "{:?}", s.velocity);
    assert!(s.velocity.y >= -9.1);
    let mut clone = s.clone();
    s.step(&c, &[1., 0., 1., 0., 0.]);
    clone.step(&c, &[1., 0., 1., 0., 0.]);
    assert!(s.velocity.y > 10. && s.velocity.x < 0., "{:?}", s.velocity);
    assert_eq!(s.json(&c), clone.json(&c));
}

#[test]
fn no_wall_jump_surfaces_keep_collision_without_wall_slide_or_kick() {
    for dynamic in ["static", "moving", "collapse"] {
        for (label, blocked) in [
            ("SMS_BG_0x0000", false),
            ("SMS_BG_0x0005", true),
            ("SMS_BG_0x8005", true),
            // The source checks two full values, not an arbitrary low-bit mask.
            ("SMS_BG_0x4005", false),
        ] {
            let mut v = document();
            let mut wall = json!({"id":"wall",
                "vertices":[[2,-40,-10],[2,40,-10],[2,40,10],[2,-40,10]],
                "triangles":[[0,1,2],[0,2,3]],"surfaces":[label,label]});
            if dynamic == "moving" {
                wall["motion"] =
                    json!({"kind":"ping_pong","axis":[0,0,1],"amplitude":0.01,"speed":1});
            } else if dynamic == "collapse" {
                wall["collapse"] = json!({"seconds":10});
            }
            v["meshes"] = json!([wall]);
            let c = compile(v);
            let mut s = State::new(&c, 0);
            s.position = Vec3::new(1.3, 20., 0.);
            s.velocity = Vec3::new(5., -2., 0.);
            s.grounded = false;
            for _ in 0..20 {
                s.step(&c, &[1., 0., 0., 0., 0.]);
            }
            assert!(s.position.x < 1.56, "wall collision: {dynamic} {label}");
            assert_eq!(s.wall_sliding, !blocked, "{dynamic} {label}");
            let mut snapshot = s.clone();
            s.step(&c, &[1., 0., 1., 0., 0.]);
            snapshot.step(&c, &[1., 0., 1., 0., 0.]);
            assert_eq!(s.json(&c), snapshot.json(&c));
            if blocked {
                assert!(s.velocity.y < 0., "no wall kick: {dynamic} {label}");
            } else {
                assert!(s.velocity.y > 10. && s.velocity.x < 0., "{dynamic} {label}");
            }
        }
    }
}

#[test]
fn brick_blocks_break_only_to_a_rising_head_hit_and_stop_the_ascent() {
    let mut v = document();
    // A thin brick plate above the spawn: its collision mesh disappears with the breakable.
    v["breakables"] = json!([{"id":"brick","kind":"box","attack":"head_hit","position":[0,2.5,0],
        "size":[4,1,4],"break_signal":"brick_broken"}]);
    v["meshes"] = json!([{"id":"brick_collision","position":[0,2,0],
        "vertices":[[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2]],"triangles":[[0,1,2],[0,2,3]],
        "block_signal":"brick_broken"}]);
    let c = compile(v);
    let mut walking = State::new(&c, 0);
    for _ in 0..20 {
        walking.step(&c, &[0.; 5]);
    }
    assert!(
        !walking.broken_breakables[0],
        "standing below must not break it"
    );

    let mut jumping = State::new(&c, 0);
    for _ in 0..3 {
        jumping.step(&c, &[0.; 5]);
    }
    let mut highest = jumping.position.y;
    for _ in 0..20 {
        jumping.step(&c, &[0., 0., 1., 0., 0.]);
        highest = highest.max(jumping.position.y);
        if jumping.broken_breakables[0] {
            break;
        }
    }
    assert!(jumping.broken_breakables[0]);
    assert!(jumping.velocity.y <= 0.0, "{}", jumping.velocity.y);
    assert!(highest < 2.0, "{highest}");

    let mut from_above = State::new(&c, 0);
    from_above.position = Vec3::new(0.0, 4.0, 0.0);
    for _ in 0..30 {
        from_above.step(&c, &[0.; 5]);
    }
    assert!(
        !from_above.broken_breakables[0],
        "landing on top must not break it"
    );
    assert!(from_above.position.y > 2.0, "{:?}", from_above.position);
}

#[test]
fn a_thrower_holds_the_talking_player_then_launches_and_bounces_him() {
    let mut v = document();
    v["gravity"] = json!({"mode":"uniform","vector":[0,-36,0]});
    v["bounds"] = json!({"min":[-100,-100,-50],"max":[200,100,50]});
    v["platforms"] = json!([{"id":"floor","position":[50,-0.5,0],"size":[200,1,40]}]);
    // Monte Ex0's Pianta at x=-50: speed 105, 50 degrees, facing +X.
    let (speed, angle) = (105.0_f32 * 0.3, 50.0_f32.to_radians());
    v["throwers"] = json!([{"id":"pianta","position":[1.5,0,0],
        "velocity":[speed * angle.cos(), speed * angle.sin(), 0],
        "accept_distance":2.0,"accept_height":1.5,"delay_seconds":1.3333334}]);
    let definition = v.clone();
    let c = compile(v);
    let talk = [0., 0., 0., 0., 1.];
    let mut far = State::new(&c, 0);
    far.position = Vec3::new(-3.0, 0.45, 0.0);
    for _ in 0..5 {
        far.step(&c, &[0.; 5]);
    }
    far.step(&c, &talk);
    assert!(
        far.json(&c)["npc_throw"]["held_by"].is_null(),
        "too far to talk"
    );

    let mut s = State::new(&c, 0);
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    s.step(&c, &talk);
    assert_eq!(s.json(&c)["npc_throw"]["held_by"], "pianta");
    let waiting = s.position;
    // Held Mario ignores the stick and jump.
    for _ in 0..38 {
        s.step(&c, &[1., 0., 1., 0., 0.]);
        assert!((s.position - waiting).length() < 0.05, "{:?}", s.position);
    }
    let mut resumed = s.clone();
    let (mut apex, mut airborne, mut landings, mut was_down) = (0.0_f32, false, 0, true);
    for _ in 0..200 {
        s.step(&c, &[0.; 5]);
        resumed.step(&c, &[0.; 5]);
        apex = apex.max(s.position.y);
        let flying = s.json(&c)["npc_throw"]["flying"].as_bool().unwrap();
        airborne |= flying;
        let down = s.position.y < 0.7 && s.velocity.y <= 0.5;
        if airborne && down && !was_down {
            landings += 1;
        }
        was_down = down;
        if airborne && !flying {
            break;
        }
    }
    assert_eq!(s.json(&c), resumed.json(&c));
    let rise = (speed * angle.sin()).powi(2) / (2.0 * 36.0);
    assert!((apex - (0.45 + rise)).abs() < 0.4, "{apex} {rise}");
    assert!(airborne && !s.json(&c)["npc_throw"]["flying"].as_bool().unwrap());
    assert!(
        landings >= 1 && s.position.x > 25.0,
        "{landings} {:?}",
        s.position
    );

    // A turning NPC throws away from the side the player talked from.
    let mut turning = definition;
    turning["throwers"][0]["turns_to_player"] = json!(true);
    turning["spawn"] = json!({"position":[1.5,0.45,1.2]});
    let c = compile(turning);
    let mut s = State::new(&c, 0);
    for _ in 0..10 {
        s.step(&c, &[0.; 5]);
    }
    s.step(&c, &talk);
    for _ in 0..60 {
        s.step(&c, &[0.; 5]);
    }
    assert!(
        s.position.z < -3.0 && (s.position.x - 1.5).abs() < 0.3,
        "{:?}",
        s.position
    );
}

#[test]
fn sand_blocks_lower_their_rider_vanish_and_return() {
    let mut v = document();
    v["platforms"] = json!([{"id":"floor","position":[0,-8.5,0],"size":[80,1,80]}]);
    v["spawn"] = json!({"position":[2,0.7,0]});
    // The 3 m cube starts offset in X, with its top at y = 0.
    let (a, b) = (-1.5_f32, 1.5_f32);
    v["meshes"] = json!([{"id":"sand","position":[0,-1.5,0],"rotation":[0,0.4,0],
        "vertices":[[a,a,a],[b,a,a],[b,b,a],[a,b,a],[a,a,b],[b,a,b],[b,b,b],[a,b,b]],
        "triangles":[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[1,2,6],[1,6,5],[0,4,7],[0,7,3]],
        "motion":{"kind":"ping_pong","axis":[1,0,0],"speed":0,"amplitude":2,"phase":std::f32::consts::FRAC_PI_2,
            "sand_block":{"initial_scale":1.5,"wait_frames":40,
            "shrink_per_frame":0.0075,"minimum_scale":0.05,"gone_frames":400,"restore_per_frame":0.075}}}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..35 {
        s.step(&c, &[0.; 5]);
    }
    let rest = s.position.y;
    assert!(s.grounded && rest > 0.3, "{:?}", s.position);
    for _ in 0..75 {
        s.step(&c, &[0.; 5]);
    }
    // About 70 falling frames at 0.0075 m of top travel each.
    assert!(rest - s.position.y > 0.35, "{} {}", rest, s.position.y);
    assert!(s.grounded, "the rider stays on the sinking top");
    let (position, rotation) = c.level.meshes[0].pose(0.0);
    let mut pose = [0.; 7];
    s.write_motion_poses(&c, &mut pose);
    assert_eq!(&pose[..3], &position.to_array());
    assert_eq!(&pose[3..], &rotation.to_array());
    let mut resumed = s.clone();
    for _ in 0..150 {
        s.step(&c, &[0.; 5]);
        resumed.step(&c, &[0.; 5]);
    }
    assert_eq!(s.json(&c), resumed.json(&c));
    assert!(
        s.position.y < -6.0,
        "the rider falls once the block is gone: {:?}",
        s.position
    );
    let hidden = &s.json(&c)["non_solid_meshes"];
    assert_eq!(hidden.as_array().unwrap().len(), 1, "{hidden}");
    for _ in 0..420 {
        s.step(&c, &[0.; 5]);
    }
    assert!(s.json(&c)["non_solid_meshes"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn configured_rocket_charge_and_turbo_break_signal_are_applied() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    s.nozzle = "rocket".into();
    for _ in 0..7 {
        s.step(&c, &[0., 0., 0., 0., 1.]);
    }
    assert!(s.grounded && s.water == 100.);
    for _ in 0..5 {
        s.step(&c, &[0., 0., 0., 0., 1.]);
    }
    assert!(!s.grounded && s.velocity.y > 10.);
    assert!((s.water - 80.).abs() < 1e-4);
    let mut v = document();
    v["fludd"]["nozzle"] = json!("turbo");
    v["fludd"]["start_with_spray"] = json!(false);
    v["breakables"] = json!([{"id":"door","kind":"box","attack":"turbo","position":[0,1.5,3],"size":[2,3,2],"break_signal":"door_open"}]);
    v["meshes"] = json!([{"id":"door_collision","position":[0,0,3],"vertices":[[-2,0,0],[-2,4,0],[2,4,0],[2,0,0]],
        "triangles":[[0,1,2],[0,2,3]],"block_signal":"door_open"}]);
    let c = compile(v);
    let mut s = State::new(&c, 0);
    for _ in 0..22 {
        s.step(&c, &[0., 1., 0., 0., 1.]);
    }
    assert!(s.broken_breakables[0]);
    assert!(
        s.signals[c
            .signal_names
            .iter()
            .position(|n| n == "door_open")
            .unwrap()]
    );
    assert!(s.position.z > 4., "{:?}", s.position);
}

/// The name of the source dive state, empty when there is none.
fn dive_state(s: &State, c: &CompiledLevel) -> String {
    match &s.json(c)["sun_dive"] {
        Value::String(name) => name.clone(),
        Value::Object(map) => map.keys().next().cloned().unwrap_or_default(),
        _ => String::new(),
    }
}

/// A long flat floor with the source's dive, and a wall at `wall` along X if one is given.
fn dive_course(wall: Option<f32>) -> CompiledLevel {
    let mut v = strip_document(&[[-80., 0.], [80., 0.]], [0., 0.], "SMS_BG_0x0000");
    v["sunshine_dive"] = json!(true);
    v["gravity"] = json!({"mode":"uniform","vector":[0,-36,0]});
    if let Some(x) = wall {
        v["platforms"] = json!([{"id":"wall","position":[x + 1.,3,0],"size":[2,6,40]}]);
    }
    compile(v)
}

fn settled(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..30 {
        s.step(c, &[0.; 8]);
    }
    s
}

fn running(c: &CompiledLevel, controls: usize) -> State {
    let mut s = settled(c);
    for _ in 0..controls {
        s.step(c, &[1., 0., 0., 0., 0., 0., 0., 0.]);
    }
    s
}

const DIVE: [f32; 8] = [1., 0., 0., 0., 0., 1., 0., 0.];
const JUMP: [f32; 8] = [0., 0., 1., 0., 0., 0., 0., 0.];
const AHEAD: [f32; 8] = [1., 0., 0., 0., 0., 0., 0., 0.];

#[test]
fn a_sunshine_dive_slides_on_the_belly_and_gets_up_before_walking_again() {
    let c = dive_course(None);
    // Standing still, the button does nothing.
    let mut s = settled(&c);
    s.step(&c, &DIVE);
    assert!(s.grounded && !s.diving && dive_state(&s, &c).is_empty());

    let mut s = running(&c, 30);
    let run = s.velocity.x;
    s.step(&c, &DIVE);
    assert_eq!(dive_state(&s, &c), "flight");
    // The run's speed plus 15 units, and 20 units upwards less four updates of gravity.
    assert!(
        (s.velocity.x - (run + 4.5)).abs() < 0.2,
        "{run} {}",
        s.velocity
    );
    assert!((s.velocity.y - (6. - 1.2)).abs() < 0.05, "{}", s.velocity);

    let mut states = Vec::new();
    let mut resting = Vec::new();
    for _ in 0..120 {
        // Held forward only once the slide has stopped: it must not move him yet.
        let action = if dive_state(&s, &c) == "getting_up" {
            AHEAD
        } else {
            [0.; 8]
        };
        s.step(&c, &action);
        let state = dive_state(&s, &c);
        if state == "getting_up" {
            resting.push(s.position.x);
        }
        if states.last() != Some(&state) {
            states.push(state);
        }
        if states.last().is_some_and(String::is_empty) {
            break;
        }
    }
    assert_eq!(states, ["flight", "slide", "getting_up", ""], "{states:?}");
    // 109 updates.
    assert!((26..=28).contains(&resting.len()), "{}", resting.len());
    assert!((resting[resting.len() - 1] - resting[0]).abs() < 1e-3);
    for _ in 0..30 {
        s.step(&c, &AHEAD);
    }
    assert!(s.velocity.x > 8.5, "{}", s.velocity);
}

#[test]
fn a_sunshine_air_dive_flies_at_forty_eight_units() {
    let c = dive_course(None);
    let mut s = settled(&c);
    s.step(&c, &JUMP);
    s.step(&c, &JUMP);
    s.step(&c, &[0., 0., 1., 0., 0., 1., 0., 0.]);
    assert_eq!(dive_state(&s, &c), "flight");
    // 48 units, less what `doJumping` takes from a flight faster than 32 over four updates.
    let speed = s.velocity.x.hypot(s.velocity.z);
    assert!((speed - 14.1).abs() < 0.05, "{}", s.velocity);
}

#[test]
fn a_hovering_sunshine_mario_cannot_dive_until_the_spray_stops() {
    let c = compile(document());
    let mut s = State::new(&c, 0);
    s.nozzle = "hover".into();
    s.position.y = 6.;
    s.grounded = false;
    let hover = [0., 0., 0., 0., 1., 0., 0., 0.];
    for _ in 0..3 {
        s.step(&c, &hover);
    }
    s.step(&c, &[0., 0., 0., 0., 1., 1., 0., 0.]);
    assert!(!s.diving && dive_state(&s, &c).is_empty());
    s.step(&c, &hover);
    s.step(&c, &[0., 0., 0., 0., 0., 1., 0., 0.]);
    assert_eq!(dive_state(&s, &c), "flight");
}

#[test]
fn the_jump_leaves_a_sunshine_dive_slide_with_a_somersault_or_a_hop() {
    let c = dive_course(None);
    for (wait, lift, forward) in [(1, 11.4, 16.5), (12, 9.0, 0.0)] {
        let mut s = running(&c, 30);
        s.step(&c, &DIVE);
        while dive_state(&s, &c) != "slide" {
            s.step(&c, &[0.; 8]);
        }
        for _ in 0..wait {
            s.step(&c, &[0.; 8]);
        }
        assert_eq!(dive_state(&s, &c), "slide");
        let before = s.velocity.x;
        s.step(&c, &JUMP);
        assert_eq!(dive_state(&s, &c), "hop");
        assert!(
            (s.velocity.y - (lift - 1.2)).abs() < 0.05,
            "{wait} {}",
            s.velocity
        );
        if forward > 0. {
            assert!(
                before > 4.5 && (s.velocity.x - forward).abs() < 0.3,
                "{before} {}",
                s.velocity
            );
        } else {
            assert!(before < 4.5 && s.velocity.x <= before, "{before}");
        }
        for _ in 0..60 {
            s.step(&c, &[0.; 8]);
        }
        assert!(s.grounded && dive_state(&s, &c).is_empty());
    }
}

#[test]
fn a_wall_throws_a_diving_sunshine_mario_back_and_knocks_a_sliding_one_down() {
    // The first wall is met in the air, the second after about two metres of the slide.
    let start = running(&dive_course(None), 30).position.x;
    for (gap, first, down) in [(2.5, "knocked", 117u32), (5.8, "down", 157)] {
        let c = dive_course(Some(start + gap));
        let mut s = running(&c, 30);
        s.step(&c, &DIVE);
        let mut states: Vec<String> = Vec::new();
        let mut controls = 0_u32;
        let mut back = 0.0_f32;
        for _ in 0..120 {
            // Nothing the player does shortens a knockdown.
            s.step(
                &c,
                &if controls.is_multiple_of(2) {
                    JUMP
                } else {
                    AHEAD
                },
            );
            let state = dive_state(&s, &c);
            if state == "down" {
                controls += 1;
                back = back.min(s.velocity.x);
                assert!(s.grounded);
            }
            if states.last() != Some(&state) {
                states.push(state.clone());
            }
            if state.is_empty() {
                break;
            }
        }
        assert!(states.iter().any(|x| x == first), "{gap} {states:?}");
        assert_eq!(states[states.len() - 2], "down", "{gap} {states:?}");
        assert!(controls.abs_diff(down / 4) <= 1, "{gap} {controls}");
        assert!(back < -1.0 && s.position.x < start + gap, "{gap} {back}");
    }
}

#[test]
fn a_fast_sunshine_slide_is_knocked_down_by_a_wall_on_ordinary_ground() {
    let tilt = 30f32.to_radians().tan();
    for (knockdown, expected) in [(true, "down"), (false, "")] {
        let mut v = strip_document(
            &[[-40., 0.], [0., 0.], [20., 20. * tilt]],
            [18., 18. * tilt],
            "SMS_BG_0xA00C",
        );
        v["meshes"][0]["surfaces"] = json!([
            "SMS_BG_0x0000",
            "SMS_BG_0x0000",
            "SMS_BG_0xA00C",
            "SMS_BG_0xA00C"
        ]);
        v["platforms"] = json!([{"id":"wall","position":[-4,3,0],"size":[2,6,40]}]);
        v["sunshine_dive"] = json!(knockdown);
        let c = compile(v);
        let mut s = State::new(&c, 0);
        let mut seen = String::new();
        for _ in 0..150 {
            s.step(&c, &[0.; 8]);
            let state = dive_state(&s, &c);
            if !state.is_empty() {
                seen = state;
            }
        }
        assert_eq!(seen, expected);
    }
}

#[test]
fn a_walking_sunshine_mario_steps_down_up_to_a_metre() {
    for (height, down, stays) in [
        (0.8, true, true),
        (0.3, true, true),
        (0.8, false, false),
        (1.6, true, false),
    ] {
        let mut v = strip_document(
            &[[-40., height], [0., height], [0., 0.], [40., 0.]],
            [-6., height],
            "SMS_BG_0x0000",
        );
        v["sunshine_step_down"] = json!(down);
        let c = compile(v);
        let (speeds, grounded) = run_along(&c, 1., 45);
        assert_eq!(grounded, stays, "{height} {down}");
        if stays {
            assert!(speeds.iter().all(|&x| x > 8.5), "{height} {speeds:?}");
        }
    }
}

#[test]
fn a_sunshine_mario_still_climbs_a_low_step_with_the_step_down_on() {
    let mut v = strip_document(
        &[[-40., 0.], [0., 0.], [0., 0.2], [40., 0.2]],
        [-6., 0.],
        "SMS_BG_0x0000",
    );
    v["sunshine_step_down"] = json!(true);
    let c = compile(v);
    let mut s = running(&c, 45);
    for _ in 0..10 {
        s.step(&c, &[0.; 8]);
    }
    assert!(
        s.position.x > 3. && (s.position.y - 0.65).abs() < 0.02,
        "{}",
        s.position
    );
}

#[test]
fn sunshine_pole_climbs_at_source_speed_rotates_and_jumps_off_top() {
    let mut v = document();
    v["sunshine_pole"] = json!(true);
    v["poles"] =
        json!([{"id": "pole_1", "position": [0.0, 0.0, 2.0], "height": 5.0, "radius": 0.25}]);
    v["spawn"] = json!({"position": [0.0, 2.0, 2.0]});
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.grounded = false;
    // Step 1: airborne Mario grabs pole at y = 2.0
    s.step(&c, &[0.0; 8]);
    assert!(s.json(&c)["on_pole"].as_bool() == Some(true) || (s.position.y - 2.0).abs() < 0.2);
    let start_y = s.position.y;
    let start_facing = s.facing;
    // Climb up for 30 controls (1 s) while rotating right (stick_h = 1.0, stick_v = 1.0)
    // mClimbSp = 0.035 -> 128 * 0.035 * 0.01 * 30 = 1.344 m/s
    for _ in 0..30 {
        s.step(&c, &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let climbed = s.position.y - start_y;
    assert!(
        (climbed - 1.344).abs() < 0.12,
        "expected ~1.344 m/s climb rate, got {climbed}"
    );
    assert!(
        s.facing.dot(start_facing) < 0.9,
        "horizontal stick should rotate Mario around the pole"
    );
    // Keep climbing until reaching top (height = 5.0) -> auto-jumps off top (`MARIO_STATUS_JUMP`)
    let mut exited_top = false;
    for _ in 0..90 {
        s.step(&c, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        if s.position.y >= 5.0 && s.velocity.y > 5.0 {
            exited_top = true;
            break;
        }
    }
    assert!(
        exited_top,
        "climbing past pole top should jump off in Sunshine"
    );
}

#[test]
fn sunshine_swim_paddle_stroke_and_surface_jump_follow_source() {
    let mut v = document();
    v["sunshine_swim"] = json!(true);
    v["water"] = json!([{
        "id": "pool",
        "depth": 20.0,
        "vertices": [[-30, 5, -30], [30, 5, -30], [30, 5, 30], [-30, 5, 30]],
        "triangles": [[0, 2, 1], [0, 3, 2]]
    }]);
    // Start 2.5 m below the surface (y = 2.5, surface = 5.0)
    v["spawn"] = json!({"position": [0.0, 2.5, 0.0]});
    let c = compile(v);
    let mut s = State::new(&c, 0);
    s.step(&c, &[0.0; 8]);
    assert!(s.in_water);
    // Underwater paddle stroke (stick forward + A edge) adds forward boost and lift
    let before_z = s.position.z;
    let before_vy = s.velocity.y;
    s.step(&c, &[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(
        s.position.z > before_z,
        "paddle stroke should propel forward"
    );
    assert!(
        s.velocity.y > before_vy,
        "paddle stroke should add upward lift"
    );

    // Near the surface (< 1.0 m depth) with neutral stick, pressing A jumps out of water
    s.position = Vec3::new(0.0, 4.9, 0.0);
    s.velocity = Vec3::ZERO;
    s.step(&c, &[0.0; 8]); // release jump first
    s.step(&c, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(
        s.velocity.y > 8.0,
        "neutral A near surface should jump out of water, got vy={}",
        s.velocity.y
    );
}
