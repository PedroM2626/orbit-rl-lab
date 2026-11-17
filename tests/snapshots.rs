use mario_rl::{
    level::Level,
    sim::{Batch, OBS_DIM},
};
use serde_json::json;

fn level() -> Level {
    serde_json::from_value(json!({
    "schema_version":1,"id":"snapshot","name":"Snapshot fixture",
    "spawn":{"position":[0,0.55,0]},"bounds":{"min":[-100,-20,-100],"max":[100,100,100]},
    "platforms":[{"id":"floor","position":[0,-0.5,0],"size":[100,1,100],"motion":{"kind":"ping_pong","axis":[1,0,0],"speed":1,"amplitude":2}}],
    "collectibles":[{"id":"coin","kind":"coin","position":[1,0.6,0]}],
    "reward":{"novelty":{"weight":0.1,"cell_size":1}}
})).unwrap()
}
fn step(b: &mut Batch, a: [f32; 5]) -> (Vec<f32>, Vec<f32>, Vec<u8>, Vec<u8>) {
    let n = b.states.len();
    let mut obs = vec![0.; n * OBS_DIM];
    let mut r = vec![0.; n];
    let mut t = vec![0; n];
    let mut tr = t.clone();
    b.step(&a.repeat(n), &mut obs, &mut r, &mut t, &mut tr);
    (obs, r, t, tr)
}
#[test]
fn exact_hidden_state_survives_branching_and_cross_batch_restore() {
    let mut source = Batch::new(level(), "", 1, 42).unwrap();
    for _ in 0..20 {
        step(&mut source, [1., 0., 0., 0., 0.]);
    }
    let snapshot = source.snapshot(0).unwrap();
    let actions = [
        [0., 0., 1., 0., 0.],
        [1., 0., 1., 0., 0.],
        [-1., 0., 0., 0., 0.],
        [0., 0., 0., 1., 0.],
    ];
    let expected: Vec<_> = actions.iter().map(|&a| step(&mut source, a)).collect();
    let end = source.states[0].json(&source.compiled);
    let mut branch = Batch::new(level(), "", 65, 999).unwrap();
    branch
        .restore(&snapshot, None, &mut vec![0.; 65 * OBS_DIM])
        .unwrap();
    for (a, want) in actions.into_iter().zip(expected) {
        let (obs, r, t, tr) = step(&mut branch, a);
        for i in 0..65 {
            assert_eq!(&obs[i * OBS_DIM..(i + 1) * OBS_DIM], &want.0);
            assert_eq!(r[i], want.1[0]);
            assert_eq!(t[i], want.2[0]);
            assert_eq!(tr[i], want.3[0]);
        }
    }
    assert_eq!(branch.states[0].json(&branch.compiled), end);
}
#[test]
fn mask_restore_preserves_other_slots_and_rejects_incompatible_levels_atomically() {
    let mut b = Batch::new(level(), "", 2, 42).unwrap();
    let s = b.snapshot(0).unwrap();
    step(&mut b, [1., 0., 0., 0., 0.]);
    let other = b.states[1].position;
    b.restore(&s, Some(&[1, 0]), &mut vec![0.; 2 * OBS_DIM])
        .unwrap();
    assert_eq!(b.states[0].steps, 0);
    assert_eq!(b.states[1].position, other);
    let mut changed = level();
    changed.gravity.vector.y = -10.;
    let mut wrong = Batch::new(changed, "", 1, 0).unwrap();
    assert!(wrong.restore(&s, None, &mut vec![0.; OBS_DIM]).is_err());
    assert_eq!(wrong.states[0].steps, 0);
}
