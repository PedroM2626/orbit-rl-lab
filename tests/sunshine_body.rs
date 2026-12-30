//! Super Mario Sunshine's own Mario (`player_physics.sun_body`), with figures from the running game.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde_json::{json, Value};

const START: f32 = 0.45;

/// A box of whole units, seen from outside.
fn block(id: &str, position: [f32; 3], half: [f32; 3], surface: &str) -> Value {
    let corner = |i: usize| {
        let side = |axis: usize| half[axis] * if i >> axis & 1 == 1 { 1. } else { -1. };
        json!([side(0), side(1), side(2)])
    };
    json!({"id":id,"position":position,"vertices":(0..8).map(corner).collect::<Vec<_>>(),
        "triangles":[[2,6,7],[2,7,3],[0,1,5],[0,5,4],[4,5,7],[4,7,6],[0,2,3],[0,3,1],[1,3,7],[1,7,5],[0,4,6],[0,6,2]],
        "surfaces":vec![surface;12]})
}
fn fixture() -> Value {
    json!({"schema_version":1,"id":"sun","name":"Sunshine","physics_profile":"sunshine",
        "spawn":{"position":[0,START,0]},"gravity":{"mode":"uniform","vector":[0,-36,0]},
        "bounds":{"min":[-100,-50,-100],"max":[100,100,100]},"max_steps":100000,
        "meshes":[block("ground",[0.,-1.,0.],[60.,1.,60.],"SMS_BG_0x0000")],
        "player_physics":{"sun_body":true}})
}
fn compile(level: Value) -> CompiledLevel {
    CompiledLevel::new(serde_json::from_value::<Level>(level).unwrap(), "").unwrap()
}
fn settled(c: &CompiledLevel) -> State {
    let mut s = State::new(c, 0);
    for _ in 0..60 {
        s.step(c, &[0.; 8]);
    }
    assert!(s.grounded);
    s
}

#[test]
fn jumps_rise_and_land_as_in_the_game() {
    let c = compile(fixture());
    let rest = settled(&c);
    assert!((rest.position.y - START).abs() < 1e-4);
    // Recorded in the game: 0.966 m for a tap and 2.255 m for a held button.
    for (held, rise, landing) in [(1, 0.966, 13), (30, 2.255, 22)] {
        let mut s = rest.clone();
        let (mut apex, mut controls) = (0f32, 0);
        while controls == 0 || !s.grounded && controls < 60 {
            s.step(
                &c,
                &[
                    0.,
                    0.,
                    if controls < held { 1. } else { 0. },
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                ],
            );
            apex = apex.max(s.position.y - rest.position.y);
            controls += 1;
        }
        assert!((apex - rise).abs() < 1e-3, "{held}: {apex}");
        assert_eq!(controls, landing, "{held}");
    }
}

#[test]
fn a_run_passes_thirty_two_units_and_falls_back() {
    let c = compile(fixture());
    let mut s = settled(&c);
    let mut fastest = 0f32;
    let mut slowest = f32::MAX;
    for control in 0..90 {
        s.step(&c, &[1., 0., 0., 0., 0., 0., 0., 0.]);
        let speed = s.velocity.x / 0.3;
        fastest = fastest.max(speed);
        if control > 20 {
            slowest = slowest.min(speed);
        }
    }
    // The game's run sways between 26 and 32.3 units on level ground.
    assert!(fastest > 32.0 && fastest < 32.4, "{fastest}");
    assert!(slowest > 25.5 && slowest < 26.5, "{slowest}");
}

#[test]
fn a_ceiling_a_little_below_his_head_stops_him() {
    let mut level = fixture();
    level["meshes"] = json!([
        block("near", [0., -1., 0.], [2., 1., 2.], "SMS_BG_0x0000"),
        // Its underside is 1.599 m over the near block, just under his head as he walks off the edge.
        block("deep", [0., -8., 0.], [60., 1., 60.], "SMS_BG_0x0000"),
        block("low", [4., 2.099, 0.], [2., 0.5, 2.], "SMS_BG_0x0000")
    ]);
    let c = compile(level);
    let mut s = settled(&c);
    for _ in 0..60 {
        s.step(&c, &[1., 0., 0., 0., 0., 0., 0., 0.]);
        // His head does not pass through it: he goes under only after falling below 1.6 m.
        let feet = s.position.y - START;
        assert!(
            s.position.x < 2.1 || s.position.x > 6. || feet <= 0.0,
            "{:?}",
            s.position
        );
    }
    assert!(s.position.y < START - 6.);
}

#[test]
fn a_sand_block_gives_way_only_within_its_reach() {
    let sand = |x: f32, z: f32| {
        let mut level = fixture();
        level["spawn"] = json!({"position":[x,START + 3.15,z]});
        let mut mesh = block("sand", [0., 1.5, 0.], [2., 1.5, 2.], "SMS_BG_0x0000");
        mesh["motion"] = json!({"kind":"ping_pong","axis":[0,1,0],"speed":0,"sand_block":{
            "initial_scale":1.5,"wait_frames":40,"shrink_per_frame":0.0075,
            "minimum_scale":0.05,"gone_frames":400,"restore_per_frame":0.075}});
        level["meshes"].as_array_mut().unwrap().push(mesh);
        let c = compile(level);
        let mut s = State::new(&c, 0);
        for _ in 0..30 {
            s.step(&c, &[0.; 8]);
        }
        s.position.y - START
    };
    // The reach is a circle as wide as the block, and 0.42 m more for him.
    assert!((sand(1.9, 1.9) - 3.15).abs() < 1e-3);
    assert!(sand(1.5, 1.5) < 2.9);
}

#[test]
fn sun_body_fludd_spray_flips_hamukuri_and_kick_defeats_it() {
    let mut level = fixture();
    level["fludd"] = json!({
        "nozzle": "hover",
        "water_max": 100.0,
        "switchable": true,
        "start_with_spray": true,
        "spray_range": 9.0,
        "nozzles": {"spray": {"drain_fraction_per_second": 0.05}}
    });
    level["enemies"] = json!([{
        "id": "stu_1",
        "kind": "sms_hamukuri",
        "position": [0.0, 0.0, 6.0],
        "radius": 0.55,
        "patrol": [],
        "speed": 0.0,
        "health": 1,
        "sms_hamukuri": {"yaw": 0.0, "unit_scale": 0.01, "winged": false}
    }]);
    let c = compile(level);
    let mut s = State::new(&c, 0);
    for _ in 0..3 {
        s.step(&c, &[0.0; 8]);
    }
    assert!(s.grounded);
    let hp_before = s.health;
    // Face +Z and fire FLUDD spray (`action[4] = 1.0`).
    let mut flipped = false;
    for _ in 0..12 {
        s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        if s.json(&c)["sms_hamukuris"][0]["state"] == "flipped" {
            flipped = true;
            break;
        }
    }
    assert!(
        flipped,
        "sun_body FLUDD spray must flip THamuKuri: {}",
        s.json(&c)["sms_hamukuris"]
    );
    // Run forward (+Z) to kick and defeat the flipped Strollin' Stu without taking damage.
    let mut defeated = false;
    for _ in 0..60 {
        s.step(&c, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        if s.json(&c)["sms_hamukuris"][0]["alive"] == false {
            defeated = true;
            break;
        }
    }
    assert!(
        defeated,
        "kicking flipped THamuKuri under sun_body must defeat it"
    );
    assert_eq!(
        s.health, hp_before,
        "kicking flipped THamuKuri must not hurt Mario"
    );
}

#[test]
fn sun_body_stomp_and_hip_drop_defeat_hamukuri_lockstep() {
    // 1. Aerial stomp under sun_body: lock-step 1:1 enemy ticks catch Mario in the stomp window
    //    without 4-frame tunneling and bounce him cleanly via `sun_tramples()`.
    let mut level = fixture();
    level["spawn"] = json!({"position": [0.0, START + 2.2, 0.0]});
    level["enemies"] = json!([{
        "id": "stu_stomp",
        "kind": "sms_hamukuri",
        "position": [0.0, 0.0, 0.0],
        "radius": 0.55,
        "patrol": [],
        "speed": 0.0,
        "health": 1,
        "sms_hamukuri": {"yaw": 0.0, "unit_scale": 0.01, "winged": false}
    }]);
    let c = compile(level.clone());
    let mut s = State::new(&c, 0);
    let hp_before = s.health;
    let mut bounced = false;
    for _ in 0..15 {
        s.step(&c, &[0.0; 8]);
        if s.velocity.y > 4.0 {
            bounced = true;
        }
        if s.json(&c)["sms_hamukuris"][0]["alive"] == false {
            break;
        }
    }
    assert_eq!(
        s.json(&c)["sms_hamukuris"][0]["alive"],
        json!(false),
        "lock-step stomp under sun_body must defeat THamuKuri"
    );
    assert!(
        bounced,
        "normal stomp under sun_body must trigger sun_tramples bounce"
    );
    assert_eq!(s.health, hp_before, "clean stomp must not hurt Mario");

    // 2. Ground pound (`HIP_DROP`, action[3] = L button midair) crushes THamuKuri without hurt.
    let mut s_pound = State::new(&c, 0);
    s_pound.position.y = START + 3.0;
    let hp_pound = s_pound.health;
    for step in 0..20 {
        // Press L (`action[3]`) on step 0 while airborne to enter HIP_DROP.
        let l = if step == 0 { 1.0 } else { 0.0 };
        s_pound.step(&c, &[0.0, 0.0, 0.0, l, 0.0, 0.0, 0.0, 0.0]);
        if s_pound.json(&c)["sms_hamukuris"][0]["alive"] == false {
            break;
        }
    }
    assert_eq!(
        s_pound.json(&c)["sms_hamukuris"][0]["alive"],
        json!(false),
        "HIP_DROP under sun_body must crush THamuKuri"
    );
    assert_eq!(
        s_pound.health, hp_pound,
        "HIP_DROP crush must not hurt Mario"
    );
}

#[test]
fn sun_body_fludd_knocks_sambo_head_into_wall_and_freezes_hana_sambo() {
    let mut level = fixture();
    level["fludd"] = json!({
        "nozzle": "hover",
        "water_max": 100.0,
        "switchable": true,
        "start_with_spray": true,
        "spray_range": 9.0,
        "nozzles": {"spray": {"drain_fraction_per_second": 0.05}}
    });
    level["meshes"].as_array_mut().unwrap().push(block(
        "wall",
        [0.0, 2.0, 5.2],
        [6.0, 3.0, 0.5],
        "SMS_BG_0x0000",
    ));
    level["enemies"] = json!([
        {
            "id": "sambo_1",
            "kind": "sms_sambo_head",
            "position": [0.0, 0.0, 3.0],
            "radius": 0.65,
            "patrol": [],
            "speed": 0.0,
            "health": 1,
            "sms_sambo_head": {"yaw": 0.0, "unit_scale": 0.01}
        },
        {
            "id": "hana_1",
            "kind": "sms_hana_sambo",
            "position": [0.0, 0.0, 2.2],
            "radius": 0.8,
            "patrol": [],
            "speed": 0.0,
            "health": 1,
            "sms_hana_sambo": {"yaw": 0.0, "unit_scale": 0.01}
        }
    ]);
    let c = compile(level);
    let mut s = settled(&c);
    let mut sambo_died = false;
    let mut hana_froze = false;
    for _ in 0..25 {
        s.step(&c, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let j = s.json(&c);
        if j["sms_sambo_heads"][0]["alive"] == false {
            sambo_died = true;
        }
        if j["sms_hana_sambos"][0]["state"] == "freeze" {
            hana_froze = true;
        }
    }
    assert!(hana_froze, "sun_body FLUDD spray must freeze THanaSambo");
    assert!(
        sambo_died,
        "sun_body FLUDD spray must knock TSamboHead into wall to kill it"
    );
}
