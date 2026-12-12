use glam::{Quat, Vec3};
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

#[test]
fn triangle_mesh_pose_and_motion_carry_a_grounded_character() {
    for motion in [
        json!({"kind":"ping_pong","axis":[1,0,0],"speed":1,"amplitude":3}),
        json!({"kind":"rotate","axis":[0,1,0],"speed":1}),
        json!({"kind":"rotate","axis":[0,1,0],"speed":1,"path":[[3,0,0],[13,0,0]],"path_speed":3}),
        json!({"kind":"swing","axis":[0,1,0],"speed":1,"amplitude":1}),
    ] {
        let level:Level=serde_json::from_value(json!({
            "schema_version":1,"id":"moving_mesh","name":"Moving triangles",
            "spawn":{"position":[5,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
            "meshes":[{"id":"floor","position":[3,0,0],"vertices":[[-10,0,-10],[10,0,-10],[10,0,10],[-10,0,10]],"triangles":[[0,2,1],[0,3,2]],"motion":motion}]
        })).unwrap();
        let c = CompiledLevel::new(level, "").unwrap();
        assert_eq!(c.moving_meshes.len(), 1);
        let mut state = State::new(&c, 0);
        for _ in 0..30 {
            state.step(&c, &[0.0; 5]);
        }
        assert!(state.grounded && !state.done());
        assert!(state.position.distance(Vec3::new(5.0, 0.45, 0.0)) > 1.0);
        let (p, q) = c.level.meshes[0].pose(state.time);
        let local = q.conjugate() * (state.position - p);
        assert!((local.x - 2.0).abs() < 0.05 && local.z.abs() < 0.05);
    }
}

#[test]
fn walking_off_a_rotating_mesh_loses_ground_contact() {
    let level: Level = serde_json::from_value(json!({
        "schema_version":1,"id":"rotating_edge","name":"Rotating edge",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-20,-10,-20],"max":[20,10,20]},
        "meshes":[{
            "id":"floor","vertices":[[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]],
            "triangles":[[0,2,1],[0,3,2]],"motion":{"kind":"rotate","axis":[0,1,0],"speed":0.1}
        }]
    }))
    .unwrap();
    let course = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&course, 0);
    state.step(&course, &[0.0; 5]);
    assert!(state.grounded);
    for _ in 0..30 {
        state.step(&course, &[1.0, 0.0, 0.0, 0.0, 0.0]);
        if state.position.x > 1.5 {
            assert!(!state.grounded, "ground contact outside the rotating mesh");
            return;
        }
    }
    panic!("the character did not reach the edge");
}

#[test]
fn sampled_rotation_holds_each_angle_and_carries_the_grounded_rider() {
    let level: Level = serde_json::from_value(json!({
        "schema_version":1,"id":"sampled_mesh","name":"Sampled rotation",
        "spawn":{"position":[2,0.45,0]},"bounds":{"min":[-20,-10,-20],"max":[20,10,20]},
        "meshes":[{
            "id":"floor","position":[0,0,0],
            "vertices":[[-8,0,-8],[8,0,-8],[8,0,8],[-8,0,8]],"triangles":[[0,2,1],[0,3,2]],
            "motion":{"kind":"rotate","axis":[0,1,0],"speed":0,
                      "sampled_rotation":{"angles":[0,0,0.1,0.2,0.2],"cycle_start":1,"cycle_advance":0.25}}
        }]
    }))
    .unwrap();
    let compiled = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&compiled, 0);
    for (frame, angle) in [0.0, 0.0, 0.1, 0.2, 0.2, 0.25, 0.35, 0.45, 0.45]
        .into_iter()
        .enumerate()
    {
        let mut pose = [0.0; 7];
        state.write_motion_poses(&compiled, &mut pose);
        let actual = Quat::from_array(pose[3..].try_into().unwrap());
        let reference = Quat::from_rotation_y(angle);
        assert!(actual.dot(reference).abs() > 1.0 - 1e-6, "frame {frame}");
        if frame > 0 {
            let expected = reference * Vec3::new(2.0, 0.45, 0.0);
            assert!(state.grounded && state.position.distance(expected) < 0.01);
        }
        let mut snapshot = state.clone();
        state.step(&compiled, &[0.0; 5]);
        snapshot.step(&compiled, &[0.0; 5]);
        assert_eq!(snapshot.position, state.position);
    }
}

#[test]
fn oriented_gravity_regions_and_variant_filters_select_local_field() {
    let level:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"regions","name":"Regional gravity",
        "spawn":{"position":[0,1,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "default_variant":"a","variants":[{"id":"a"},{"id":"b"}],
        "gravity_fields":[
            {"id":"box","kind":"uniform","vector":[-20,0,0],"center":[0,0,0],"radius":2,"priority":1,"region_shape":"box","half_extents":[4,1,1],"rotation":[0,0,1.5707964],"variants":["a"]},
            {"id":"segment","kind":"segment","center":[0,0,0],"end":[0,10,0],"radius":20,"priority":0,"strength":28,"inverse":true}
        ]
    })).unwrap();
    let c = CompiledLevel::new(level.clone(), "a").unwrap();
    assert_eq!(
        c.gravity_at(Vec3::new(0.0, 3.0, 0.0)),
        Vec3::new(-20.0, 0.0, 0.0)
    );
    let other = CompiledLevel::new(level, "b").unwrap();
    assert!(
        (other.gravity_at(Vec3::new(2.0, 3.0, 0.0)) - Vec3::new(28.0, 0.0, 0.0)).length() < 0.001
    );
}

#[test]
fn conveyor_floor_transports_without_changing_its_geometry() {
    let level:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"conveyor","name":"Conveyor",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[{"id":"floor","vertices":[[-10,0,-10],[10,0,-10],[10,0,10],[-10,0,10]],"triangles":[[0,2,1],[0,3,2]],"surface_velocity":[2,0,0]}]
    })).unwrap();
    let c = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&c, 0);
    for _ in 0..30 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(state.grounded);
    assert!(state.position.x > 1.9 && state.position.x < 2.1);
    assert!(state.velocity.x.abs() < 0.01);
}

#[test]
fn open_loop_rail_wrap_does_not_teleport_rider() {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "rail_wrap",
        "name": "Open loop rail wrap",
        "spawn": {"position": [0, 0.45, -0.5]},
        "bounds": {"min": [-120, -30, -120], "max": [120, 50, 120]},
        "meshes": [
            {
                "id": "conveyor",
                "position": [0, 0, 0],
                "vertices": [[-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4]],
                "triangles": [[0, 2, 1], [0, 3, 2]],
                "motion": {
                    "kind": "ping_pong",
                    "axis": [0, 0, 1],
                    "speed": 0,
                    "amplitude": 0,
                    "path": [[0, 0, -96], [0, 0, 0]],
                    "path_speed": 4.8,
                    "path_phase": 95.5,
                    "path_loop": true
                }
            }
        ]
    }))
    .unwrap();
    let compiled = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&compiled, 0);
    // Step across the end-of-rail wrap (~0.104 s = ~3 controls at 4.8 m/s).
    let mut carried_before_wrap = false;
    for _ in 0..10 {
        state.step(&compiled, &[0.0; 5]);
        if state.grounded && state.position.z > -0.45 {
            carried_before_wrap = true;
        }
        assert!(
            state.position.z > -5.0,
            "rider was teleported across open path_loop wrap to z={}",
            state.position.z
        );
    }
    assert!(
        carried_before_wrap,
        "rider should be carried before the rail wraps"
    );
    assert!(
        !state.grounded,
        "rider should lose support once the sole platform wraps away"
    );
}

#[test]
fn same_priority_gravity_blends_inverse_square_weights() {
    let level:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"blend","name":"Gravity blend",
        "spawn":{"position":[0,0,0]},"bounds":{"min":[-10,-10,-10],"max":[10,10,10]},
        "gravity_fields":[
            {"id":"left","kind":"point","center":[-1,0,0],"radius":10,"strength":28,"falloff":"inverse_square"},
            {"id":"below","kind":"point","center":[0,-2,0],"radius":10,"strength":28,"falloff":"inverse_square"}
        ]
    })).unwrap();
    let c = CompiledLevel::new(level, "").unwrap();
    let expected = Vec3::new(-1.0, -0.25, 0.0).normalize() * 28.0;
    assert!(c.gravity_at(Vec3::ZERO).distance(expected) < 0.001);
}

#[test]
fn damaging_triangle_bounces_and_preserves_invulnerability() {
    let level:Level=serde_json::from_value(json!({
        "schema_version":1,"id":"damage","name":"Hot floor",
        "spawn":{"position":[0,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[{"id":"floor","vertices":[[-10,0,-10],[10,0,-10],[10,0,10],[-10,0,10]],"triangles":[[0,2,1],[0,3,2]],"surfaces":["SURFACE_BURNING","SURFACE_BURNING"]}]
    })).unwrap();
    let c = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&c, 0);
    state.step(&c, &[0.0; 5]);
    assert_eq!(state.health, 6);
    assert!(!state.done());
    assert!(state.velocity.y > 1.0);
    for _ in 0..5 {
        state.step(&c, &[0.0; 5]);
    }
    assert_eq!(state.health, 6);
}

fn triggered_level(spawn_x: f32) -> Level {
    serde_json::from_value(json!({
        "schema_version":1,"id":"triggered","name":"Triggered carpet",
        "spawn":{"position":[spawn_x,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[{"id":"carpet","vertices":[[-3,0,-3],[3,0,-3],[3,0,3],[-3,0,3]],"triangles":[[0,2,1],[0,3,2]],
            "motion":{"kind":"rotate","axis":[0,1,0],"speed":0,"path":[[0,0,0],[20,0,0]],"path_speed":4,"path_once":true,"trigger_delay":0.5}}]
    })).unwrap()
}

#[test]
fn a_triggered_mesh_waits_for_the_character_then_travels_once_and_stays_at_the_end() {
    let c = CompiledLevel::new(triggered_level(0.0), "").unwrap();
    let mut state = State::new(&c, 0);
    for _ in 0..10 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(
        state.grounded && state.position.x.abs() < 0.2,
        "still waiting at {}",
        state.position.x
    );
    for _ in 0..60 {
        state.step(&c, &[0.0; 5]);
    }
    // 2.33 s elapsed, 0.5 s standing delay: the carpet has covered about 4 m/s * 1.8 s
    assert!(
        state.grounded && state.position.x > 5.0 && state.position.x < 9.5,
        "moving at {}",
        state.position.x
    );
    for _ in 0..200 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(
        state.grounded && (state.position.x - 20.0).abs() < 0.3,
        "parked at {}",
        state.position.x
    );
}

#[test]
fn a_triggered_mesh_nobody_stands_on_never_moves() {
    let c = CompiledLevel::new(triggered_level(8.0), "").unwrap();
    let mut state = State::new(&c, 0);
    for _ in 0..60 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(!state.grounded && state.position.y < 0.0);
}

#[test]
fn invalid_triggered_motion_is_rejected() {
    for motion in [
        json!({"kind":"rotate","axis":[0,1,0],"speed":0,"trigger_delay":-1}),
        json!({"kind":"rotate","axis":[0,1,0],"speed":0,"path":[[0,0,0],[1,0,0]],"path_speed":1,"path_once":true,"path_loop":true}),
    ] {
        let mut level = triggered_level(0.0);
        level.meshes[0].motion = Some(serde_json::from_value(motion).unwrap());
        assert!(level.validate().is_err());
    }
}

fn gated_level(spawn_x: f32) -> Level {
    // A switch pad at the spawn writes `pressed`; a bridge to the east only exists while it is on.
    serde_json::from_value(json!({
        "schema_version":1,"id":"gated","name":"Gated mesh",
        "spawn":{"position":[spawn_x,0.45,0]},"bounds":{"min":[-50,-30,-50],"max":[50,50,50]},
        "meshes":[
            {"id":"pad","vertices":[[-3,0,-3],[3,0,-3],[3,0,3],[-3,0,3]],"triangles":[[0,2,1],[0,3,2]]},
            {"id":"bridge","position":[10,0,0],"vertices":[[-3,0,-3],[3,0,-3],[3,0,3],[-3,0,3]],"triangles":[[0,2,1],[0,3,2]],"require_signal":"pressed"}
        ],
        "switch_areas":[{"id":"pad_area","signal":"pressed","shape":"box","position":[0,0,0],"size":[2,1,2],"mode":"latch","ground_only":true}]
    })).unwrap()
}

#[test]
fn a_signal_gated_mesh_is_solid_only_while_its_signal_is_on() {
    let c = CompiledLevel::new(gated_level(0.0), "").unwrap();
    let mut state = State::new(&c, 0);
    for _ in 0..10 {
        state.step(&c, &[0.0; 5]);
    }
    assert!(
        state.signals.iter().any(|&on| on),
        "the pad turned the signal on"
    );
    let mut on_bridge = State::new(&c, 0);
    on_bridge.position = Vec3::new(10.0, 0.45, 0.0);
    for _ in 0..10 {
        on_bridge.step(&c, &[0.0; 5]);
    }
    // the latch is still off in this fresh state, so the bridge is absent and the body falls
    assert!(!on_bridge.grounded && on_bridge.position.y < 0.0);
    // walking from the pad onto the bridge after the latch fired: the bridge holds
    for _ in 0..90 {
        state.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert!(state.position.x > 6.0, "crossed to {}", state.position.x);
}

#[test]
fn a_mesh_signal_nobody_writes_is_rejected() {
    let mut level = gated_level(0.0);
    level.meshes[1].require_signal = Some("ghost".into());
    assert!(level.validate().is_err());
}
