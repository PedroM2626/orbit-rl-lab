//! Super Mario Galaxy 1 & 2 ledge hang (`player_physics.galaxy_foot.hang`), ported from
//! `MarioHang.cpp` (Petari) and verified against SMG2 (`SB4E01 0x803ecb50..0x803ed650`).
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::json;

const REST: [f32; 5] = [0.0; 5];

fn hang_level(hang: bool, ledge_height: f32, ceiling_y: Option<f32>) -> CompiledLevel {
    let mut platforms = vec![
        json!({"id": "ground", "position": [0.0, -0.5, 0.0], "size": [30.0, 1.0, 30.0]}),
        // Tall ledge block whose front wall sits at x = 2.0 and top sits at y = ledge_height.
        json!({
            "id": "ledge",
            "position": [5.0, ledge_height * 0.5, 0.0],
            "size": [6.0, ledge_height, 8.0]
        }),
    ];
    if let Some(cy) = ceiling_y {
        platforms.push(json!({
            "id": "ceiling",
            "position": [2.0, cy + 0.5, 0.0],
            "size": [6.0, 1.0, 8.0]
        }));
    }
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "galaxy_hang_test",
        "name": "Galaxy Hang Test",
        "physics_profile": "galaxy",
        "spawn": {"position": [1.55, ledge_height - 0.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-50.0, -50.0, -50.0], "max": [50.0, 50.0, 50.0]},
        "platforms": platforms,
        "player_physics": {
            "galaxy_wall": {},
            "galaxy_foot": {
                "stance": {},
                "hang": hang
            },
            "galaxy_air": {"frame_law": {}}
        }
    }))
    .unwrap();
    CompiledLevel::new(level, "").unwrap()
}

fn falling_at_ledge(c: &CompiledLevel, ledge_height: f32, from_jump: bool) -> State {
    let mut s = State::new(c, 0);
    // Position Mario falling right beside the front wall (x = 2.0), feet ~0.9 m below ledge top.
    s.position = Vec3::new(1.52, ledge_height - 0.90 + 0.45, 0.0);
    s.velocity = Vec3::new(0.0, -1.5, 0.0);
    s.facing = Vec3::X;
    s.grounded = false;
    if from_jump {
        // Trigger a short jump start so `airborne_from_jump` is set cleanly.
        let mut jump_state = State::new(c, 0);
        jump_state.position = Vec3::new(1.52, 0.45, 0.0);
        jump_state.grounded = true;
        jump_state.facing = Vec3::X;
        jump_state.step(c, &[0.0, 0.0, 1.0, 0.0, 0.0]);
        jump_state.position = Vec3::new(1.52, ledge_height - 0.90 + 0.45, 0.0);
        jump_state.velocity = Vec3::new(0.0, -1.5, 0.0);
        jump_state.facing = Vec3::X;
        jump_state.grounded = false;
        return jump_state;
    }
    s
}

#[test]
fn grabs_tall_front_ledge_while_falling_and_holds_zero_velocity() {
    let c = hang_level(true, 4.0, None);
    let mut s = falling_at_ledge(&c, 4.0, false);
    s.step(&c, &REST);
    let j = s.json(&c);
    assert_eq!(j["galaxy_hang"]["hanging"], json!(true), "{j}");
    assert!(
        s.velocity.length() < 1e-4,
        "expected zero velocity while hanging, got {}",
        s.velocity
    );
    let pos0 = s.position;
    for _ in 0..8 {
        s.step(&c, &REST);
    }
    assert!(
        s.position.distance(pos0) < 0.02,
        "hanging Mario drifted: {} -> {}",
        pos0,
        s.position
    );
}

#[test]
fn refuses_ledge_lower_than_wall_hang_gr_height() {
    // 1.8 m < mWallHangGrHeight (2.25 m): must NOT grab.
    let c = hang_level(true, 1.8, None);
    let mut s = falling_at_ledge(&c, 1.8, false);
    s.step(&c, &REST);
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(false));
    assert!(s.velocity.y < -0.5, "should keep falling: {}", s.velocity);
}

#[test]
fn refuses_ledge_grab_while_rising() {
    let c = hang_level(true, 4.0, None);
    let mut s = falling_at_ledge(&c, 4.0, false);
    s.velocity = Vec3::new(0.0, 8.0, 0.0);
    s.step(&c, &REST);
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(false));
}

#[test]
fn forward_stick_climbs_onto_ledge_after_18_frames() {
    let c = hang_level(true, 4.0, None);
    let mut s = falling_at_ledge(&c, 4.0, false);
    // Grab + wait > 18 frames (10 controls = 20 frames)
    for _ in 0..11 {
        s.step(&c, &REST);
    }
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(true));
    // Hold stick full forward (+x) to climb onto the ledge.
    for _ in 0..16 {
        s.step(&c, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(false));
    assert!(
        s.grounded,
        "expected Mario grounded on top of ledge, pos={}",
        s.position
    );
    assert!(
        s.position.x > 2.05 && (s.position.y - 4.45).abs() < 0.25,
        "expected Mario standing on top of 4.0 m ledge, got {}",
        s.position
    );
}

#[test]
fn jump_grab_a_press_triggers_fast_slip_up_launch() {
    let c = hang_level(true, 4.0, None);
    let mut s = falling_at_ledge(&c, 4.0, true);
    s.step(&c, &REST);
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(true));
    // Press A within the 30-frame window -> 5-frame windup -> tryHangSlipUp (7.2 m/s up, 3.0 m/s forward).
    s.step(&c, &[0.0, 0.0, 1.0, 0.0, 0.0]);
    let mut max_vy = 0.0_f32;
    let mut max_vx = 0.0_f32;
    for _ in 0..6 {
        s.step(&c, &REST);
        max_vy = max_vy.max(s.velocity.y);
        max_vx = max_vx.max(s.velocity.x);
    }
    assert!(
        max_vy > 5.5 && max_vx > 2.0,
        "expected tryHangSlipUp launch (~7.2 up, ~3.0 fwd), got vy={max_vy} vx={max_vx}"
    );
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(false));
}

#[test]
fn back_stick_drops_mario_and_sets_120_frame_cooldown() {
    let c = hang_level(true, 4.0, None);
    let mut s = falling_at_ledge(&c, 4.0, false);
    for _ in 0..12 {
        s.step(&c, &REST);
    }
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(true));
    let x_hang = s.position.x;
    // Pull stick full backward (-x) to drop.
    s.step(&c, &[-1.0, 0.0, 0.0, 0.0, 0.0]);
    let j = s.json(&c);
    assert_eq!(j["galaxy_hang"]["hanging"], json!(false));
    assert!(
        s.position.x < x_hang - 0.8,
        "expected ~1.0 m pushback on drop: {x_hang} -> {}",
        s.position.x
    );
    let cooldown = j["galaxy_hang"]["cooldown"].as_u64().unwrap_or(0);
    assert!(
        cooldown >= 115,
        "expected ~120-frame mHangTimer cooldown, got {cooldown}"
    );
}

#[test]
fn ceiling_blocks_climb_and_default_off_never_hangs() {
    // Low ceiling 1.2 m above ledge (< 1.60 m CLIMB_CEIL_MIN) blocks climb.
    let blocked = hang_level(true, 4.0, Some(5.2));
    let mut s = falling_at_ledge(&blocked, 4.0, false);
    for _ in 0..12 {
        s.step(&blocked, &REST);
    }
    assert_eq!(s.json(&blocked)["galaxy_hang"]["hanging"], json!(true));
    for _ in 0..6 {
        s.step(&blocked, &[1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    assert_eq!(
        s.json(&blocked)["galaxy_hang"]["hanging"],
        json!(true),
        "expected ceiling < 1.6 m to block climb"
    );

    // Default-off (`hang: false`) never grabs ledges.
    let off = hang_level(false, 4.0, None);
    let mut s_off = falling_at_ledge(&off, 4.0, false);
    s_off.step(&off, &REST);
    assert!(s_off.json(&off).get("galaxy_hang").is_none());
    assert!(s_off.velocity.y < -0.5);
}

#[test]
fn back_hang_and_side_hang_catch_cliff_edge_when_stepping_off_slowly() {
    // Tall cliff at x = 2.0 (top at y = 4.0). Mario starts standing near the left edge (x = 2.15)
    // and slowly steps off toward -x (back-hang) or sideways along -z (side-hang) -> catches edge
    // facing back onto the cliff (+x).
    let c = hang_level(true, 4.0, None);
    let mut s_back = State::new(&c, 0);
    s_back.position = Vec3::new(2.15, 4.45, 0.0);
    s_back.facing = Vec3::NEG_X;
    s_back.grounded = true;
    // Record last_ground via 1 grounded step, then place Mario just past the cliff facing away (-X).
    s_back.step(&c, &REST);
    assert!(s_back.grounded);
    s_back.position = Vec3::new(1.55, 3.60, 0.0);
    s_back.velocity = Vec3::new(-1.0, -1.0, 0.0);
    s_back.facing = Vec3::NEG_X;
    s_back.grounded = false;
    s_back.step(&c, &REST);
    assert_eq!(
        s_back.json(&c)["galaxy_hang"]["hanging"],
        json!(true),
        "back-hang should grab cliff"
    );
    assert!(
        s_back.facing.x > 0.9,
        "back-hang must face back into cliff (+x), got {}",
        s_back.facing
    );

    // Side-hang: facing +Z parallel to cliff edge, stepping off to -X catches cliff facing +X.
    let mut s_side = State::new(&c, 0);
    s_side.position = Vec3::new(2.15, 4.45, 0.0);
    s_side.facing = Vec3::Z;
    s_side.grounded = true;
    s_side.step(&c, &REST);
    s_side.position = Vec3::new(1.55, 3.60, 0.0);
    s_side.velocity = Vec3::new(-1.0, -1.0, 0.0);
    s_side.facing = Vec3::Z;
    s_side.grounded = false;
    s_side.step(&c, &REST);
    assert_eq!(
        s_side.json(&c)["galaxy_hang"]["hanging"],
        json!(true),
        "side-hang should grab cliff"
    );
    assert!(
        s_side.facing.x > 0.9,
        "side-hang must face back into cliff (+x), got {}",
        s_side.facing
    );
}

#[test]
fn hanging_on_moving_platform_tracks_platform_motion() {
    let level: Level = serde_json::from_value(json!({
        "schema_version": 1,
        "id": "moving_hang",
        "name": "Moving Hang",
        "physics_profile": "galaxy",
        "spawn": {"position": [1.52, 3.55, 0.0]},
        "gravity": {"mode": "uniform", "vector": [0.0, -28.0, 0.0]},
        "bounds": {"min": [-50.0, -50.0, -50.0], "max": [50.0, 50.0, 50.0]},
        "platforms": [
            {"id": "ground", "position": [0.0, -0.5, 0.0], "size": [40.0, 1.0, 40.0]},
            {
                "id": "mover",
                "position": [5.0, 2.0, 0.0],
                "size": [6.0, 4.0, 8.0],
                "motion": {"kind": "ping_pong", "axis": [0.0, 0.0, 1.0], "amplitude": 4.0, "speed": 2.0}
            }
        ],
        "player_physics": {
            "galaxy_wall": {},
            "galaxy_foot": {"stance": {}, "hang": true},
            "galaxy_air": {"frame_law": {}}
        }
    }))
    .unwrap();
    let c = CompiledLevel::new(level, "").unwrap();
    let mut s = State::new(&c, 0);
    s.position = Vec3::new(1.52, 3.55, 0.0);
    s.velocity = Vec3::new(0.0, -1.5, 0.0);
    s.facing = Vec3::X;
    s.grounded = false;
    s.step(&c, &REST);
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(true));
    let z0 = s.position.z;
    for _ in 0..10 {
        s.step(&c, &REST);
    }
    assert_eq!(s.json(&c)["galaxy_hang"]["hanging"], json!(true));
    assert!(
        (s.position.z - z0).abs() > 1.5,
        "hanging Mario must ride moving wall along Z: {z0} -> {}",
        s.position.z
    );
}
