use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State, BODY_RADIUS},
};

#[test]
fn imported_ttc_triangles_support_original_spawn_without_primitive_platforms() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("levels/ttc_sm64_static.json");
    if !path.exists() {
        return;
    }
    let level = Level::load(path).expect("bundled static TTC import must validate");
    assert!(level.platforms.is_empty());
    assert_eq!(level.meshes.len(), 1);
    assert!(level.meshes[0].triangles.len() > 1000);
    let compiled = CompiledLevel::new(level, "").unwrap();
    let mut state = State::new(&compiled, 0);
    for _ in 0..120 {
        state.step(&compiled, &[0.0; 5]);
    }
    assert!(
        state.grounded,
        "imported spawn fell through its triangle floor"
    );
    assert!(!state.done());
    assert_eq!(state.health, 8);
    assert!((state.position.x - 14.17).abs() < 0.01);
    assert!((state.position.z + 5.48).abs() < 0.01);
    // Original MARIO_POS feet height -4822, scaled .01; center rests one radius up.
    assert!((state.position.y - (-48.22 + BODY_RADIUS)).abs() < 0.01);
}
