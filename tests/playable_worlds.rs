//! Local, private imports. Check contact rules separately from route reachability.
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};

#[test]
#[ignore = "requires the 23 local worlds from tools/build_playable_worlds.py"]
fn world_spawns_and_goal_events() {
    let mut worlds = 0;
    let mut variants = 0;
    let mut goals = 0;
    let mut gated = 0;
    for file in std::fs::read_dir("levels/playable").unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let level = Level::load(&path).unwrap();
        worlds += 1;
        for variant in &level.variants {
            let label = format!("{} / {}", level.id, variant.id);
            let c = CompiledLevel::new(level.clone(), &variant.id).unwrap();
            let mut s = State::new(&c, 0);
            variants += 1;
            for _ in 0..90 {
                s.step(&c, &[0.; 5]);
                assert!(!s.terminated && !s.truncated && s.deaths == 0, "{label}");
                assert!(s.position.is_finite() && s.velocity.is_finite(), "{label}");
            }
            let Some(i) = c.goal else { continue };
            goals += 1;
            let goal = &c.level.collectibles[i];
            if variant.id.starts_with("practice_") {
                assert!(
                    s.grounded && s.position.distance(goal.position) < goal.radius,
                    "return pad away from landing in {label}"
                );
            }
            let mut event = State::new(&c, 0);
            if let Some(rule) = &goal.spawn {
                assert!(!event.collectible_spawned[i], "{label}");
                if rule.trigger == "switch" {
                    let source = rule.source.as_ref().unwrap();
                    let switch = c.level.switches.iter().find(|s| &s.id == source).unwrap();
                    event.position = switch.position + glam::Vec3::Y * 0.45;
                    for _ in 0..30 {
                        event.step(&c, &[0.; 5]);
                        if event.collectible_spawned[i] {
                            break;
                        }
                    }
                    assert!(
                        event.collectible_spawned[i],
                        "switch {label}: {:?}",
                        event.position
                    );
                } else {
                    assert_eq!(rule.trigger, "requirements");
                    gated += 1;
                    event.step(&c, &[0.; 5]);
                    assert!(!event.collectible_spawned[i], "{label}");
                    let r = &goal.requires;
                    event.coins = r.coins;
                    event.red_coins = r.red_coins;
                    event.blue_coins = r.blue_coins;
                    event.stars = r.stars;
                    event.enemy_kills = r.enemy_kills;
                }
            }
            // Inject a contact at the decoded goal, never count this as a route.
            event.position = goal.position;
            event.step(&c, &[0.; 5]);
            assert!(
                event.success,
                "goal contact at {label}: {:?}",
                event.position
            );
        }
    }
    println!("{worlds} worlds, {variants} variants, {goals} goals, {gated} requirement events");
    assert_eq!(worlds, 23);
    assert!(goals >= 100 && gated >= 42);
}
