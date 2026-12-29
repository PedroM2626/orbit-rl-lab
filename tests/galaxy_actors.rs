//! Enemies, blows, fire, Thwomps and turning gravities of Super Mario Galaxy, with the figures of
//! the Petari decompilation (`Enemy.galaxy_actor`, `player_physics.galaxy_blow`, `galaxy_gravity`).
use glam::Vec3;
use mario_rl::{
    level::{DropCycle, Level},
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const REST: [f32; 5] = [0.; 5];
const SPIN: [f32; 5] = [0., 0., 0., 0., 1.];

fn block(id: &str, position: [f32; 3], half: [f32; 3]) -> Value {
    let corner = |i: usize| {
        let side = |bit: usize, axis: usize| {
            if i >> bit & 1 == 1 {
                half[axis]
            } else {
                -half[axis]
            }
        };
        json!([side(0, 0), side(1, 1), side(2, 2)])
    };
    json!({"id": id, "position": position, "vertices": (0..8).map(corner).collect::<Vec<_>>(),
        "triangles": [[2,6,7],[2,7,3],[0,1,5],[0,5,4],[4,5,7],[4,7,6],[0,2,3],[0,3,1],[1,3,7],[1,7,5],[0,4,6],[0,6,2]]})
}

fn arena(change: impl FnOnce(&mut Value)) -> CompiledLevel {
    let mut value = json!({
        "schema_version": 1, "id": "actors", "name": "Actors", "physics_profile": "galaxy",
        "spawn": {"position": [0.0, 0.5, 0.0]}, "max_steps": 100000,
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-90.0, -90.0, -90.0], "max": [90.0, 90.0, 90.0]},
        "meshes": [block("floor", [0., -1., 0.], [60., 1., 60.])],
        "player_physics": {
            "galaxy_air": {"frame_law": {}}, "galaxy_shake": true, "galaxy_jump": {},
            "galaxy_wall": {}, "galaxy_shock": {}, "galaxy_blow": {}, "max_health": 3,
            "air_gravity_scale": 32.4 / 28.0
        }
    });
    change(&mut value);
    CompiledLevel::new(serde_json::from_value::<Level>(value).unwrap(), "").unwrap()
}
fn enemy(position: [f32; 3], actor: Value) -> Value {
    json!([{"id": "enemy", "kind": "goomba", "position": position, "galaxy_actor": actor}])
}
fn settled(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..30 {
        s.step(c, &REST);
        if s.grounded {
            break;
        }
    }
    assert!(s.grounded);
    s
}
fn mode(s: &State, c: &CompiledLevel) -> String {
    s.json(c)["galaxy_actors"]["enemy"]["mode"]
        .as_str()
        .unwrap()
        .to_owned()
}
fn place(s: &State, c: &CompiledLevel) -> Vec3 {
    serde_json::from_value(s.json(c)["galaxy_actors"]["enemy"]["position"].clone()).unwrap()
}

/// A cannon 12 m ahead of him that shoots along the floor at him.
fn cannon(distance: f32) -> CompiledLevel {
    arena(|level| {
        level["enemies"] = enemy(
            [0., 0.9, distance],
            json!({"kind": "killer", "front": [0., 0., -1.], "up": [0., 1., 0.]}),
        )
    })
}

#[test]
fn a_bullet_bill_leaves_its_cannon_and_throws_him_on_the_floor() {
    let c = cannon(25.);
    let mut s = settled(&c);
    let first = (0..200).find(|_| {
        s.step(&c, &REST);
        mode(&s, &c) == "flies"
    });
    assert!(first.is_some());
    // 12 units per frame are 24 cm in a control.
    s.step(&c, &REST);
    let before = place(&s, &c);
    s.step(&c, &REST);
    assert!((before.distance(place(&s, &c)) - 0.24).abs() < 1e-3);
    let (mut top, mut fastest) = (0f32, 0f32);
    let hit = (0..200).find(|_| {
        s.step(&c, &REST);
        s.health < s.max_health
    });
    assert!(hit.is_some());
    let from = s.position;
    let mut lies = 0;
    for _ in 0..30 {
        s.step(&c, &[0., 1., 0., 0., 0.]);
        top = top.max(s.position.y - from.y);
        fastest = fastest.max((s.velocity - Vec3::Y * s.velocity.y).length());
        lies += u32::from(s.grounded);
    }
    // MarioDamage: 15 units up and 9 back in each frame, against 1 unit of gravity.
    assert!((1.0..1.3).contains(&top), "{top}");
    assert!((fastest - 5.4).abs() < 0.05, "{fastest}");
    assert!(lies > 5);
    // On his back he does not follow the stick.
    let lying = s.position;
    s.step(&c, &[1., 0., 0., 0., 0.]);
    assert!((s.position - lying).normalize().z < -0.9);
    // The next one bursts on him without harm.
    assert_eq!(s.health, s.max_health - 1);
}

#[test]
fn a_bullet_bill_bursts_on_a_wall() {
    let c = arena(|level| {
        level["enemies"] = enemy(
            [0., 3., 30.],
            json!({"kind": "killer", "front": [0., 0., -1.], "up": [0., 1., 0.], "straight": true}),
        );
        let wall = block("wall", [0., 3., 10.], [5., 3., 1.]);
        level["meshes"].as_array_mut().unwrap().push(wall);
    });
    let mut s = settled(&c);
    let burst = (0..300).find(|_| {
        s.step(&c, &REST);
        mode(&s, &c) == "bursts"
    });
    assert!(burst.is_some());
    assert!((place(&s, &c).z - 11.7).abs() < 0.2, "{}", place(&s, &c));
    assert_eq!(s.health, s.max_health);
}

#[test]
fn a_cannon_shoots_only_while_its_signal_is_on() {
    let c = arena(|level| {
        level["enemies"] = enemy(
            [0., 3., 30.],
            json!({"kind": "killer", "front": [0., 0., -1.], "up": [0., 1., 0.], "appears": "S"}),
        );
        level["mechanisms"] = json!([{"id": "area", "kind": "touch", "position": [20., 0., 0.],
            "size": [2., 4., 2.], "radius": 1., "signal": "S", "value": true}]);
    });
    let mut s = settled(&c);
    for _ in 0..60 {
        s.step(&c, &REST);
    }
    assert_eq!(mode(&s, &c), "gone");
}

fn dry_bones(distance: f32) -> CompiledLevel {
    arena(|level| {
        level["enemies"] = enemy(
            [0., 0., distance],
            json!({"kind": "karon", "front": [0., 0., -1.]}),
        )
    })
}

#[test]
fn a_dry_bones_sees_him_runs_after_him_and_knocks_him_back() {
    let c = dry_bones(6.);
    let mut s = settled(&c);
    let mut seen = vec![];
    for _ in 0..200 {
        s.step(&c, &REST);
        let now = mode(&s, &c);
        if seen.last() != Some(&now) {
            seen.push(now);
        }
        if s.health < s.max_health {
            break;
        }
    }
    assert_eq!(s.health, s.max_health - 1, "{seen:?}");
    assert!(seen.iter().any(|m| m == "looks"), "{seen:?}");
    assert_eq!(seen.last().unwrap(), "recoils", "{seen:?}");
    // MarioFaint: 15 units per frame, 90 % of them left after each, on his feet.
    let from = s.position;
    for _ in 0..12 {
        s.step(&c, &REST);
        assert!(s.grounded);
    }
    let back = from.z - s.position.z;
    assert!((0.8..1.5).contains(&back), "{back}");
}

#[test]
fn far_from_him_it_stays_near_its_place() {
    let c = dry_bones(20.);
    let mut s = settled(&c);
    let mut far = 0f32;
    for _ in 0..1200 {
        s.step(&c, &REST);
        far = far.max((place(&s, &c) - Vec3::new(0., 0., 20.)).length());
    }
    assert!((1.0..6.0).contains(&far), "{far}");
}

#[test]
fn a_spin_breaks_it_and_stops_him_for_five_frames() {
    let c = dry_bones(1.9);
    let mut s = settled(&c);
    s.step(&c, &SPIN);
    let broken = (0..6).find(|_| {
        s.step(&c, &REST);
        mode(&s, &c) == "broken"
    });
    assert!(broken.is_some());
    assert_eq!(s.health, s.max_health);
    // It lies in pieces for 300 frames and rises for 90.
    let controls = (0..400).find(|_| {
        s.step(&c, &REST);
        mode(&s, &c) != "broken"
    });
    assert!((148..=152).contains(&controls.unwrap()), "{controls:?}");
}

/// The rise that he gets off it, falling on its head.
fn stomp(c: &CompiledLevel, jump: f32) -> f32 {
    let mut s = settled(c);
    s.position = Vec3::new(0., 5., 10.);
    s.velocity = Vec3::ZERO;
    s.grounded = false;
    let mut top = 0f32;
    let mut off = false;
    for _ in 0..90 {
        s.step(c, &[0., 0., jump, 0., 0.]);
        off |= mode(&s, c) == "broken";
        if off {
            top = top.max(s.velocity.y);
        }
    }
    assert!(off);
    assert_eq!(s.health, s.max_health);
    top
}
#[test]
fn he_jumps_off_its_head_and_higher_with_the_button_held() {
    let c = dry_bones(10.);
    let (free, held) = (stomp(&c, 0.), stomp(&c, 1.));
    // 19 units per frame, 23 held; the first control already falls for one or two frames.
    assert!((10.2..11.41).contains(&free), "{free}");
    assert!((held - free - 2.4).abs() < 0.3, "{free} {held}");
}

#[test]
fn a_spin_in_a_fall_lifts_him_off_what_it_hits() {
    let c = dry_bones(1.8);
    let mut s = settled(&c);
    s.position = Vec3::new(0., 4., 0.);
    s.grounded = false;
    let mut rises = vec![];
    for control in 0..40 {
        let action = if control >= 10 { SPIN } else { REST };
        s.step(&c, &action);
        if mode(&s, &c) == "broken" {
            rises.push(s.velocity.y);
        }
        if rises.len() == 6 {
            break;
        }
    }
    assert_eq!(rises.len(), 6);
    // Still for five frames, then up at 15 units per frame.
    assert!(rises.iter().any(|v| v.abs() < 1e-3), "{rises:?}");
    assert!(rises.iter().any(|v| (7.5..9.01).contains(v)), "{rises:?}");
}

#[test]
fn a_lava_floor_throws_him_up_burning() {
    let c = arena(|level| {
        level["meshes"] = json!([block("floor", [0., -1., 0.], [60., 1., 60.])]);
        level["meshes"][0]["surfaces"] = json!(vec!["SURFACE_BURNING"; 12]);
        level["player_physics"]["galaxy_foot"] = json!({"wall_radius": 0.6});
    });
    let mut s = State::new(&c, 0);
    let mut top = 0f32;
    let mut fastest = 0f32;
    for _ in 0..35 {
        s.step(&c, &REST);
        fastest = fastest.max(s.velocity.y);
        top = top.max(s.position.y);
    }
    assert_eq!(s.health, s.max_health - 1);
    // Mario::doFireDance: 40 units per frame.
    assert!((22.0..24.01).contains(&fastest), "{fastest}");
    assert!((7.0..11.0).contains(&top), "{top}");
}

const CYCLE: DropCycle = DropCycle {
    travel: 6.,
    above_frames: 102,
    fall_frames: 21,
    ground_frames: 121,
    rise_frames: 61,
    start_frames: 0,
};
#[test]
fn a_thwomp_keeps_the_times_of_its_code() {
    let at = |frame: u32| CYCLE.height(frame as f32 / 60.);
    assert_eq!(at(0), 6.);
    assert_eq!(at(101), 6.);
    assert!(at(103) < 6. && at(103) > 5.9);
    assert!(at(122) > 0.);
    assert_eq!(at(124), 0.);
    assert_eq!(at(243), 0.);
    assert!((at(102 + 21 + 121 + 30) - 2.9).abs() < 0.2);
    assert!((at(305) - 6.).abs() < 1e-3);
    assert_eq!(
        DropCycle {
            start_frames: 130,
            ..CYCLE
        }
        .height(0.),
        0.
    );
}

fn thwomp(place: [f32; 3]) -> CompiledLevel {
    arena(|level| {
        let mut mesh = block("thwomp", place, [1.5, 1.5, 1.5]);
        mesh["motion"] =
            json!({"kind": "ping_pong", "axis": [0., 1., 0.], "speed": 0., "drop_cycle": CYCLE});
        level["meshes"].as_array_mut().unwrap().push(mesh);
    })
}
#[test]
fn a_thwomp_presses_him_flat_for_four_seconds() {
    let c = thwomp([0., 1.5, 0.]);
    let mut s = settled(&c);
    let hit = (0..120).find(|_| {
        s.step(&c, &REST);
        s.health < s.max_health
    });
    assert!(hit.is_some());
    let from = s.position;
    // MarioDamage's press lasts 240 frames; the stick does nothing in them.
    for _ in 0..110 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!((s.position - from).length() < 0.4, "{}", s.position - from);
    for _ in 0..60 {
        s.step(&c, &[1., 0., 0., 0., 0.]);
    }
    assert!((s.position - from).length() > 1., "{}", s.position - from);
    assert_eq!(s.health, s.max_health - 1);
}
#[test]
fn a_fatal_thwomp_press_kills_immediately() {
    let c = arena(|level| {
        let mut mesh = block("thwomp", [0., 1.5, 0.], [1.5, 1.5, 1.5]);
        mesh["motion"] =
            json!({"kind": "ping_pong", "axis": [0., 1., 0.], "speed": 0., "drop_cycle": CYCLE});
        level["meshes"].as_array_mut().unwrap().push(mesh);
        level["player_physics"]["galaxy_blow"]["press_fatal"] = json!(true);
    });
    let mut s = settled(&c);
    let killed = (0..120).find(|_| {
        s.step(&c, &REST);
        s.terminated
    });
    assert!(killed.is_some());
    assert_eq!(s.health, 0);
}
#[test]
fn beside_a_thwomp_nothing_happens() {
    let c = thwomp([4., 1.5, 0.]);
    let mut s = settled(&c);
    for _ in 0..320 {
        s.step(&c, &REST);
    }
    assert_eq!(s.health, s.max_health);
}

/// Down on one side of x = 5, towards +x on the other.
fn corner() -> CompiledLevel {
    arena(|level| {
        level["meshes"] = json!([
            block("floor", [0., -1., 0.], [30., 1., 30.]),
            block("side", [31., 10., 0.], [1., 30., 30.])
        ]);
        level["gravity_fields"] = json!([{"id": "pull", "kind": "uniform", "center": [15., 0., 0.],
            "vector": [28., 0., 0.], "strength": 28., "priority": 1, "radius": 1.,
            "region_shape": "box", "region_center": [15., 0., 0.], "half_extents": [10., 30., 30.]}]);
        level["spawn"]["position"] = json!([0., 20., 0.]);
        level["player_physics"]["galaxy_gravity"] = json!({});
    })
}
#[test]
fn a_sudden_turn_of_gravity_takes_his_fall_and_half_his_speed() {
    let c = corner();
    let mut s = State::new(&c, 0);
    for _ in 0..10 {
        s.step(&c, &REST);
    }
    assert!(!s.grounded && s.velocity.y < -6., "{}", s.velocity);
    s.position.x = 4.7;
    s.velocity.x = 6.;
    let mut turned = false;
    for _ in 0..12 {
        let fell = s.velocity.y;
        s.step(&c, &REST);
        if s.up.x < -0.9 && !turned {
            turned = true;
            assert!(fell <= -3., "{fell}");
            assert!(s.velocity.y.abs() < 0.1, "{}", s.velocity);
            assert!((2.0..4.2).contains(&s.velocity.x), "{}", s.velocity);
        }
    }
    assert!(turned);
}
#[test]
fn both_points_of_his_body_must_be_in_the_new_gravity() {
    // It pulls towards +x below y = 10, where his feet arrive first.
    let height = |centre: f32| {
        let c = arena(|level| {
            level["gravity_fields"] = json!([{"id": "pull", "kind": "uniform", "center": [0., 0., 0.],
                "vector": [28., 0., 0.], "strength": 28., "priority": 1, "radius": 1.,
                "region_shape": "box", "region_center": [0., 6., 0.], "half_extents": [30., 4., 30.]}]);
            level["spawn"]["position"] = json!([0., 10.8, 0.]);
            level["player_physics"]["galaxy_gravity"] = json!({"centre": centre});
        });
        let mut s = State::new(&c, 0);
        let turned = (0..40).find(|_| {
            s.step(&c, &REST);
            s.up.x < -0.9
        });
        assert!(turned.is_some());
        s.position.y
    };
    let (low, high) = (height(0.), height(0.6));
    assert!((9.7..10.5).contains(&low), "{low}");
    assert!((low - high - 0.6).abs() < 0.2, "{low} {high}");
}

/// A run across a tilted floor, which the direction of the camera turns.
fn across(camera: impl FnOnce(&mut Value)) -> Vec3 {
    let c = arena(|level| {
        level["meshes"][0]["rotation"] = json!([0.35, 0., 0.]);
        level["spawn"]["position"] = json!([0., 1., 0.]);
        level["player_physics"]["galaxy_foot"] =
            json!({"wall_radius": 0.6, "stance": {}, "slope": {}, "view": [0., 0., 1.]});
        level["player_physics"]["ground_response"] = json!({
            "start_speed": 0.0, "drive": 22.0, "drag": 2.6, "coast_deceleration": 9.0,
            "brake_deceleration": 36.0, "brake_threshold": 4.8, "turn_speed": 6.0,
            "top_speed": 7.8, "undriven_drag": 2.92,
            "galaxy_walk": {
                "top": 7.8, "slow_start_frames": 10, "inertia_stop": 0.94, "inertia_max": 0.9,
                "inertia_start": 0.95, "inertia_release": 0.85, "inertia_after_jump": 0.8,
                "inertia_over_speed": 0.8, "after_jump_frames": 30,
                "targets": [0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0],
                "raise": [0.15, 0.3, 0.45, 0.6, 0.7, 0.85, 0.99],
                "lower": [0.02, 0.2, 0.4, 0.5, 0.65, 0.75, 0.98], "stick_delay_frames": 1,
                "turn": {}
            }
        });
        camera(level);
    });
    let mut s = settled(&c);
    for _ in 0..20 {
        s.step(&c, &[0.6, 0.8, 0., 0., 0.]);
    }
    s.position
}
#[test]
fn the_nearest_point_of_the_course_says_where_the_camera_looks() {
    let aside = json!([0.6, -0.8, 0.]);
    let ahead = across(|_| ());
    let turned = across(|level| level["player_physics"]["galaxy_foot"]["view"] = aside.clone());
    assert!(ahead.distance(turned) > 0.01, "{ahead} {turned}");
    let path = |near: &Value, far: &Value| json!([{"position": [0., 0., 0.], "look": near}, {"position": [80., 0., 0.], "look": far}]);
    let front = json!([0., 0., 1.]);
    assert_eq!(
        across(|level| level["camera_path"] = path(&front, &aside)),
        ahead
    );
    assert_eq!(
        across(|level| level["camera_path"] = path(&aside, &front)),
        turned
    );
}

#[test]
fn bad_settings_are_refused() {
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut value = serde_json::to_value(&dry_bones(5.).level).unwrap();
        change(&mut value);
        serde_json::from_value::<Level>(value)
            .map_err(|e| e.to_string())
            .and_then(|level| {
                CompiledLevel::new(level, "")
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            })
            .is_err()
    };
    assert!(!refused(&|_| ()));
    assert!(refused(
        &|v| v["enemies"][0]["galaxy_actor"]["front"] = json!([0., 0., -2.])
    ));
    assert!(refused(
        &|v| v["enemies"][0]["galaxy_actor"]["rail"] = json!([[0., 0., 0.]])
    ));
    assert!(refused(
        &|v| v["player_physics"]["galaxy_blow"]["slide_keep"] = json!(2.)
    ));
    assert!(refused(
        &|v| v["player_physics"]["galaxy_wall"] = Value::Null
    ));
    assert!(refused(
        &|v| v["player_physics"]["galaxy_gravity"] = json!({"turn_degrees": 0.})
    ));
}
