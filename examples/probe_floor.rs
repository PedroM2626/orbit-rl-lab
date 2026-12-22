//! Distance from a recorded player's feet to the simulator's floor, along the route.
//!
//! stdin: the samples of `probe_dynamics`. The state follows the recorded pose at every
//! control, with the mechanism clocks running. Output: one JSON array per control that
//! starts on a floor: the index and the height of the feet over the floor straight below
//! them (negative inside it), or null when there is none within a metre.
use glam::Vec3;
use mario_rl::{level::Level, sim::Batch};
use serde::Deserialize;
use std::io;

const BODY_RADIUS: f32 = 0.45;
const ABOVE: f32 = 0.6;
const REACH: f32 = 1.6;

#[derive(Deserialize)]
struct Sample {
    feet: Vec3,
    velocity: Vec3,
    up: Vec3,
    grounded: bool,
    action: [f32; 5],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, level, variant, preroll] = args.as_slice() else {
        return Err("usage: LEVEL VARIANT PREROLL".into());
    };
    let mut batch = Batch::new(Level::load(level)?, variant, 1, 0)?;
    let samples: Vec<Sample> = serde_json::from_reader(io::stdin().lock())?;
    let first = samples.first().ok_or("no samples")?;
    let waits = (0..preroll.parse::<usize>()?).map(|_| (first, [0.0; 5]));
    let steps = waits.map(|(s, a)| (None, s, a)).chain(
        samples
            .iter()
            .enumerate()
            .map(|(i, s)| (Some(i), s, s.action)),
    );
    let level = batch.compiled.clone();
    for (index, sample, action) in steps {
        let state = &mut batch.states[0];
        state.position = sample.feet + sample.up * BODY_RADIUS;
        state.velocity = sample.velocity;
        state.up = sample.up;
        state.grounded = sample.grounded;
        state.terminated = false;
        state.truncated = false;
        state.health = state.max_health;
        if let Some(index) = index.filter(|_| sample.grounded) {
            let from = sample.feet + sample.up * ABOVE;
            let ray = [from.to_array(), (-sample.up).to_array()].concat();
            let mut distance = [0.0];
            batch.ray_distances(&ray, 1, REACH, &mut distance)?;
            let gap = (distance[0] < REACH).then_some(distance[0] - ABOVE);
            println!("{}", serde_json::json!([index, gap]));
        }
        batch.states[0].step(&level, &action);
    }
    Ok(())
}
