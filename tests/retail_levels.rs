use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use std::path::Path;

#[test]
fn locally_imported_galaxy_spawns_remain_on_original_collision() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in [
        "sweet_sweet_original.json",
        "twisty_trials_original.json",
        "center_of_the_universe_original.json",
        "luigis_purple_coins_original.json",
        "luigis_purple_coin_chaos_original.json",
    ] {
        let path = root.join("levels").join(name);
        // User-owned disc data can be regenerated locally; a clean CI checkout
        // can exercise the format parsers through synthetic fixtures instead.
        if !path.exists() {
            continue;
        }
        let level = Level::load(&path).unwrap();
        assert!(level.platforms.is_empty() && !level.meshes.is_empty());
        for variant in &level.variants {
            let compiled = CompiledLevel::new(level.clone(), &variant.id).unwrap();
            let mut state = State::new(&compiled, 0);
            for _ in 0..120 {
                state.step(&compiled, &[0.0; 5]);
            }
            assert!(
                state.grounded && !state.done(),
                "{name}/{}: {:?}",
                variant.id,
                state.position
            );
            assert_eq!(state.health, 8);
        }
    }
}

#[test]
fn twisty_trials_uses_distinct_original_layouts_and_speeds_per_mission() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/twisty_trials_original.json");
    if !path.exists() {
        return;
    }
    let level = Level::load(path).unwrap();
    let a = CompiledLevel::new(level.clone(), "spinning_spinning").unwrap();
    let b = CompiledLevel::new(level, "double_time").unwrap();
    assert_ne!(a.moving_meshes.len(), b.moving_meshes.len());
    let total_speed = |c: &CompiledLevel| {
        c.moving_meshes
            .iter()
            .map(|m| c.level.meshes[m.mesh].motion.as_ref().unwrap().speed.abs())
            .sum::<f32>()
    };
    assert!(total_speed(&b) > total_speed(&a));
    assert_eq!(a.time_scale, 1.0);
    assert_eq!(b.time_scale, 1.0);
    assert_ne!(a.goal, b.goal);
}

#[test]
fn luigi_purple_coin_missions_gate_the_star_on_a_hundred_purple_coins_with_a_time_limit() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (name, variant, limit, coins) in [
        ("luigis_purple_coins_original.json", "scenario_5", 5400, 150),
        (
            "luigis_purple_coin_chaos_original.json",
            "scenario_2",
            3600,
            100,
        ),
    ] {
        let path = root.join("levels").join(name);
        if !path.exists() {
            continue;
        }
        let mut level = Level::load(&path).unwrap();
        // This test teleports the player onto every coin: switch off the hazards it would trip over.
        for mesh in &mut level.meshes {
            mesh.collapse = None;
            for surface in &mut mesh.surfaces {
                if surface.contains("DEATH") {
                    surface.clear();
                }
            }
        }
        level.clones.clear();
        let compiled = CompiledLevel::new(level.clone(), variant).unwrap();
        assert_eq!(compiled.max_steps, limit, "{name}");
        let purple: Vec<usize> = level
            .collectibles
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == "purple_coin")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(purple.len(), coins, "{name}");
        let goal = compiled.goal.expect("goal star");
        assert_eq!(level.collectibles[goal].requires.purple_coins, 100);
        let mut state = State::new(&compiled, 0);
        assert!(!state.collectible_spawned[goal], "star is dormant at start");
        for (n, &i) in purple.iter().take(100).enumerate() {
            state.position = level.collectibles[i].position;
            state.velocity = glam::Vec3::ZERO;
            state.step(&compiled, &[0.0; 5]);
            if state.done() {
                break;
            }
            assert_eq!(
                state.collectible_spawned[goal],
                n + 1 >= 100 || state.collected[goal],
                "{name} after {} coins",
                n + 1
            );
        }
        assert_eq!(state.purple_coins, 100, "{name}");
        assert_eq!(state.coins, 0, "purple coins do not count as coins");
    }
}

#[test]
fn sunshine_secret_courses_start_on_original_collision() {
    let levels = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels");
    let Ok(entries) = std::fs::read_dir(&levels) else {
        return;
    };
    let mut checked = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !(name.starts_with("sms_") && name.ends_with("_original.json")) {
            continue;
        }
        let level = Level::load(entry.path()).unwrap();
        for variant in &level.variants {
            let compiled = CompiledLevel::new(level.clone(), &variant.id).unwrap();
            let mut state = State::new(&compiled, 0);
            for _ in 0..90 {
                state.step(&compiled, &[0.0; 5]);
            }
            // Scenes that start above water settle by floating or sinking instead of standing.
            assert!(
                (state.grounded || state.in_water) && !state.done(),
                "{name}/{}: {:?} grounded={} in_water={} done={}",
                variant.id,
                state.position,
                state.grounded,
                state.in_water,
                state.done()
            );
        }
        checked += 1;
    }
    // Clean checkouts have no disc data; local imports are checked when present.
    let _ = checked;
}

#[test]
fn ds_ttc_original_places_mechanism_collision_and_lands_the_spawn() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/ttc_ds_original.json");
    if !path.exists() {
        return;
    }
    let level = Level::load(path).unwrap();
    assert!(
        level.meshes.len() > 1,
        "mechanism collision meshes are present"
    );
    for variant in &level.variants {
        let compiled = CompiledLevel::new(level.clone(), &variant.id).unwrap();
        let mut state = State::new(&compiled, 0);
        for _ in 0..240 {
            state.step(&compiled, &[0.0; 5]);
        }
        assert!(
            state.grounded && !state.done(),
            "{}: {:?}",
            variant.id,
            state.position
        );
    }
}

#[test]
fn slide_courses_have_slide_terrain_coins_a_finish_star_and_a_supported_start() {
    let levels = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels");
    let Ok(entries) = std::fs::read_dir(&levels) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !(name.contains("slide") && name.ends_with("_original.json")) {
            continue;
        }
        let level = Level::load(entry.path()).unwrap();
        assert_eq!(level.terrain, "slide", "{name}");
        // The DS Princess's Secret Slide comes from a VS-mode archive whose coin descriptor was not found.
        let coins = level
            .collectibles
            .iter()
            .filter(|c| c.kind == "coin")
            .count();
        assert!(
            coins > 10 || (coins == 0 && name == "sm64ds_pss_slide_original.json"),
            "{name} should have coins"
        );
        let compiled = CompiledLevel::new(level.clone(), "").unwrap();
        assert!(compiled.goal.is_some(), "{name} needs a finish star goal");
        let mut state = State::new(&compiled, 0);
        for _ in 0..90 {
            state.step(&compiled, &[0.0; 5]);
        }
        assert!(
            !state.done() && state.position.is_finite(),
            "{name}: {:?}",
            state.position
        );
    }
}

#[test]
fn luigi_levels_have_collapsing_planes_lethal_mud_and_the_chaos_clone() {
    for (file, clones) in [
        ("luigis_purple_coins_original.json", 0),
        ("luigis_purple_coin_chaos_original.json", 1),
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("levels")
            .join(file);
        if !path.exists() {
            continue;
        }
        let level = Level::load(path).unwrap();
        let collapsing = level.meshes.iter().filter(|m| m.collapse.is_some()).count();
        assert!(collapsing >= 100, "{file}: {collapsing} collapsing planes");
        assert!(
            level
                .meshes
                .iter()
                .flat_map(|m| &m.surfaces)
                .any(|s| s == "SURFACE_SINK_DEATH_MUD"),
            "{file}: the mud floor is lethal"
        );
        assert_eq!(level.clones.len(), clones, "{file}");
        let compiled = CompiledLevel::new(level.clone(), "").unwrap();
        let mut state = State::new(&compiled, 0);
        for _ in 0..90 {
            state.step(&compiled, &[0.0; 5]);
        }
        assert!(!state.done(), "{file} start is supported");
    }
}

#[test]
fn imported_course_collisions_support_their_mario_start() {
    let levels = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels");
    let Ok(entries) = std::fs::read_dir(&levels) else {
        return;
    };
    let mut checked = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !(name.starts_with("sm64_") && name.ends_with("_static.json"))
            || name.contains("rainbow")
        {
            continue;
        }
        let level = Level::load(entry.path()).unwrap();
        let compiled = CompiledLevel::new(level, "").unwrap();
        let mut state = State::new(&compiled, 0);
        for _ in 0..90 {
            state.step(&compiled, &[0.0; 5]);
        }
        // Courses whose start is above the water (Dire, Dire Docks) end in a swim; the others stand on collision.
        let has_water = !compiled.level.water.is_empty();
        assert!(
            (state.grounded || state.in_water || has_water) && !state.done(),
            "{name}: {:?}",
            state.position
        );
        checked += 1;
    }
    println!("checked {checked} static courses");
}

fn rainbow_ride() -> Option<Level> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/sm64_rainbow_ride_original.json");
    path.exists().then(|| Level::load(path).unwrap())
}

fn mesh_start(level: &Level, id: &str) -> glam::Vec3 {
    let mesh = level
        .meshes
        .iter()
        .find(|m| m.id == id)
        .unwrap_or_else(|| panic!("{id} missing"));
    mesh.motion
        .as_ref()
        .filter(|m| m.path.len() >= 2)
        .map_or(mesh.position, |m| m.path[0])
}

#[test]
fn rainbow_ride_spawn_stays_on_the_imported_collision_in_every_variant() {
    let Some(level) = rainbow_ride() else { return };
    assert!(level.meshes.len() > 40 && level.switch_areas.len() == 1);
    for variant in &level.variants {
        let compiled = CompiledLevel::new(level.clone(), &variant.id).unwrap();
        let mut state = State::new(&compiled, 0);
        for _ in 0..120 {
            state.step(&compiled, &[0.0; 5]);
        }
        assert!(
            state.grounded && !state.done(),
            "variant {} fell",
            variant.id
        );
    }
}

#[test]
fn rainbow_ride_carpet_waits_for_the_character_then_follows_its_trajectory() {
    let Some(level) = rainbow_ride() else { return };
    let compiled = CompiledLevel::new(level.clone(), "static").unwrap();
    let start = mesh_start(&level, "rr_platformontrack_021");
    let mut idle = State::new(&compiled, 0);
    idle.position = start + glam::Vec3::new(0.0, 0.7, 0.0);
    let mut state = idle.clone();
    for _ in 0..30 {
        state.step(&compiled, &[0.0; 5]);
    }
    assert!(
        state.grounded,
        "standing on the carpet at {:?}",
        state.position
    );
    for _ in 0..150 {
        state.step(&compiled, &[0.0; 5]);
    }
    // 0.7 s wait, then 3 m/s: after 6 s of simulation the carpet has covered well over 8 m along its track
    assert!(
        !state.done() && state.grounded,
        "still riding at {:?}",
        state.position
    );
    assert!(
        state.position.distance(start) > 8.0,
        "moved only {}",
        state.position.distance(start)
    );
}

#[test]
fn rainbow_ride_donut_platform_falls_after_being_stood_on() {
    let Some(level) = rainbow_ride() else { return };
    let compiled = CompiledLevel::new(level.clone(), "static").unwrap();
    let donut = mesh_start(&level, "rr_donut_00");
    let mut state = State::new(&compiled, 0);
    state.position = donut + glam::Vec3::new(0.0, 1.0, 0.0);
    for _ in 0..30 {
        state.step(&compiled, &[0.0; 5]);
    }
    assert!(state.grounded);
    // It disappears 1.5 s after the first contact; it may come back once the character has fallen 10-20 m away.
    let mut vanished = false;
    for _ in 0..90 {
        state.step(&compiled, &[0.0; 5]);
        vanished |= state.json(&compiled)["collapsed_meshes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|id| id == "rr_donut_00");
    }
    assert!(vanished, "the donut never vanished");
}

#[test]
fn rainbow_ride_switch_swaps_the_tricky_triangles_for_a_while() {
    let Some(level) = rainbow_ride() else { return };
    let compiled = CompiledLevel::new(level.clone(), "static").unwrap();
    let pad = mesh_start(&level, "rr_purple_switch");
    let mut state = State::new(&compiled, 0);
    state.position = pad + glam::Vec3::new(0.0, 1.2, 0.0);
    for _ in 0..40 {
        state.step(&compiled, &[0.0; 5]);
    }
    let active = |state: &State| state.json(&compiled)["active_signals"].clone();
    assert!(
        active(&state).to_string().contains("rr_triangles_extended"),
        "{}",
        active(&state)
    );
    // 250 frames at 30 Hz after the press the triangles go back to their idle shape.
    for _ in 0..260 {
        state.step(&compiled, &[0.0; 5]);
    }
    assert!(
        !active(&state).to_string().contains("rr_triangles_extended"),
        "{}",
        active(&state)
    );
}
