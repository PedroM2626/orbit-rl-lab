//! Measure simulator error along a recorded emulator route.
//!
//! stdin: one JSON array of samples, one per control step. `feet` is in metres.
//! The main state follows the recorded pose at every step and keeps the jump, spin
//! and mechanism clocks that the recorded controls produce. Every `stride` steps a
//! copy runs freely for the longest horizon. Output: one JSON object per copy with
//! the position and velocity error at each horizon.
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde::Deserialize;
use std::io::{self, Write};

const BODY_RADIUS: f32 = 0.45;

#[derive(Deserialize)]
struct Sample {
    feet: Vec3,
    velocity: Vec3,
    up: Vec3,
    grounded: Option<bool>,
    action: [f32; 5],
    /// Health in the game. Without it, hits that only the simulator gives add up along the route.
    #[serde(default)]
    health: Option<u32>,
    /// DS Y button, independent of the five shared controls.
    #[serde(default)]
    ds_run: bool,
    /// Scripted motion in the game, such as a cutscene. Copies do not cross it.
    #[serde(default)]
    skip: bool,
    #[serde(default)]
    alternatives: Vec<[f32; 5]>,
}

fn centre(sample: &Sample) -> Vec3 {
    sample.feet + sample.up * BODY_RADIUS
}

fn follow(state: &mut State, sample: &Sample) {
    state.position = centre(sample);
    state.velocity = sample.velocity;
    state.up = sample.up;
    if let Some(grounded) = sample.grounded {
        state.grounded = grounded;
    }
    if let Some(health) = sample.health {
        state.health = health.max(1);
        state.max_health = state.max_health.max(health);
    }
    state.follow_hits();
    state.terminated = false;
    state.truncated = false;
}

/// Branch off the reference with a short wrong-direction input. Evaluate
/// corrective actions against the future reference without snapping back.
fn train_branch(
    level: &CompiledLevel,
    state: &State,
    w: &[Sample],
    index: usize,
) -> Option<serde_json::Value> {
    if w.len() < 6 || w[2].alternatives.is_empty() || w[..6].iter().any(|s| s.skip) {
        return None;
    }
    let mut deviated = state.clone();
    let mut disturbance = w[0].action;
    let side = if index.is_multiple_of(2) { 1. } else { -1. };
    disturbance[0] = side * w[0].action[1];
    disturbance[1] = -side * w[0].action[0];
    for _ in 0..2 {
        deviated.step(level, &disturbance);
    }
    if deviated.terminated || deviated.position.distance(centre(&w[2])) > 2. {
        return None;
    }
    let mut costs = Vec::new();
    for action in &w[2].alternatives {
        let mut predicted = deviated.clone();
        let mut cost = 0.;
        for j in 0..3 {
            predicted.step(level, if j == 0 { action } else { &w[j + 2].action });
            let goal = &w[j + 3];
            cost += predicted.position.distance_squared(centre(goal))
                + 0.01 * predicted.velocity.distance_squared(goal.velocity);
            if predicted.terminated && !predicted.success {
                cost += 100.;
                break;
            }
        }
        costs.push(cost);
    }
    Some(serde_json::json!({
        "feet": deviated.position - deviated.up * BODY_RADIUS,
        "velocity": deviated.velocity, "grounded": deviated.grounded, "costs": costs
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        return Err("usage: LEVEL VARIANT PREROLL STRIDE HORIZON...".into());
    }
    let level = CompiledLevel::new(Level::load(&args[1])?, &args[2])?;
    let preroll: usize = args[3].parse()?;
    let stride: usize = args[4].parse()?;
    let horizons: Vec<usize> = args[5..]
        .iter()
        .map(|v| v.parse())
        .collect::<Result<_, _>>()?;
    let longest = *horizons.iter().max().ok_or("no horizon")?;
    let samples: Vec<Sample> = serde_json::from_reader(io::stdin().lock())?;
    let running = if samples.iter().any(|s| s.ds_run) {
        let mut alternate = Level::load(&args[1])?;
        let config = alternate
            .player_physics
            .as_mut()
            .ok_or("Missing DS physics")?;
        if !config.ds_motion || !config.ds_walk_only {
            return Err("DS run samples require a walk-only DS base level".into());
        }
        config.ds_walk_only = false;
        Some(CompiledLevel::new(alternate, &args[2])?)
    } else {
        None
    };
    let physics = |sample: &Sample| {
        if sample.ds_run {
            running.as_ref().unwrap()
        } else {
            &level
        }
    };
    let mut state = State::new(&level, 0);
    for _ in 0..preroll {
        // Only the mechanisms run on: a Mario who dies while waiting would stop their clock.
        if let Some(first) = samples.first() {
            follow(&mut state, first);
            state.health = state.max_health;
        }
        state.step(&level, &[0.0; 5]);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    // samples[i].action leads from pose i to pose i + 1.
    for i in 0..samples.len().saturating_sub(1) {
        follow(&mut state, &samples[i]);
        let window = &samples[i..samples.len().min(i + longest + 1)];
        if i % stride == 0 && window.len() > longest && !window.iter().any(|s| s.skip) {
            let mut copy = state.clone();
            let mut errors = Vec::new();
            for (k, pair) in window.windows(2).enumerate() {
                copy.step(physics(&pair[0]), &pair[0].action);
                if horizons.contains(&(k + 1)) {
                    let target = &pair[1];
                    errors.push(serde_json::json!({
                        "steps": k + 1,
                        "position": copy.position - centre(target),
                        "velocity": copy.velocity - target.velocity,
                        "simulated": copy.velocity,
                        "health": copy.health,
                        "grounded": copy.grounded,
                        "dead": copy.terminated && !copy.success,
                    }));
                }
            }
            let mut record = serde_json::json!({"index": i, "errors": errors});
            if let Some(branch) = train_branch(&level, &state, &samples[i..], i) {
                record["branch"] = branch;
            }
            writeln!(out, "{record}")?;
        }
        state.step(physics(&samples[i]), &samples[i].action);
    }
    Ok(())
}
