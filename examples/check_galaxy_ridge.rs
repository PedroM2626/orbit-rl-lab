//! Diagnose and benchmark Twisty Trials prism ridge errors and Galaxy 1/2 move gaps
//! against recorded Dolphin traces.
use glam::Vec3;
use mario_rl::{
    level::Level,
    sim::{CompiledLevel, State},
};
use serde::Deserialize;
use std::{env, fs};

const BODY_RADIUS: f32 = 0.45;

#[derive(Deserialize)]
struct Sample {
    feet: Vec3,
    velocity: Vec3,
    up: Vec3,
    grounded: Option<bool>,
    action: [f32; 5],
    #[serde(default)]
    skip: bool,
}

fn centre(s: &Sample) -> Vec3 {
    s.feet + s.up * BODY_RADIUS
}

fn follow(state: &mut State, s: &Sample) {
    state.position = centre(s);
    state.velocity = s.velocity;
    state.up = s.up;
    if let Some(g) = s.grounded {
        state.grounded = g;
    }
    state.follow_hits();
    state.terminated = false;
    state.truncated = false;
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: LEVEL VARIANT PREROLL START END < samples.json");
        std::process::exit(2);
    }
    let level = CompiledLevel::new(Level::load(&args[1])?, &args[2])?;
    let preroll: usize = args[3].parse()?;
    let start_idx: usize = args[4].parse()?;
    let end_idx: usize = args[5].parse()?;
    let samples: Vec<Sample> = serde_json::from_reader(std::io::stdin().lock())?;

    let mut state = State::new(&level, 0);
    for _ in 0..preroll {
        if let Some(first) = samples.first() {
            follow(&mut state, first);
            state.health = state.max_health;
        }
        state.step(&level, &[0.0; 5]);
    }
    for i in 0..samples.len().saturating_sub(1) {
        follow(&mut state, &samples[i]);
        if i >= start_idx && i <= end_idx && !samples[i].skip {
            let mut copy = state.clone();
            let before_feet = copy.position - copy.up * BODY_RADIUS;
            copy.step(&level, &samples[i].action);
            let after_feet = copy.position - copy.up * BODY_RADIUS;
            let target_feet = samples[i + 1].feet;
            let err = after_feet - target_feet;
            let j1 = copy.json(&level);
            let dv = copy.velocity - samples[i + 1].velocity;
            let slides = j1["slope"]["slides"].as_bool().unwrap_or(false) as u8;
            let slipping = j1["slope"]["slipping"].as_f64().unwrap_or(0.0);
            let shoved = j1["slope"]["shoved"].as_u64().unwrap_or(0);
            let dashes = j1["slope"]["dashes"].as_u64().unwrap_or(0);
            println!(
                "i={i:4} err=({:+.3},{:+.3},{:+.3}) |e|={:.3} dy_sim={:+.3} dy_game={:+.3} g={}->{}/{} sl={slides} slip={slipping:.2} shv={shoved:2} dsh={dashes:2} dv=({:+.2},{:+.2},{:+.2})",
                err.x,
                err.y,
                err.z,
                err.length(),
                after_feet.y - before_feet.y,
                target_feet.y - before_feet.y,
                samples[i].grounded.unwrap_or(false) as u8,
                copy.grounded as u8,
                samples[i + 1].grounded.unwrap_or(false) as u8,
                dv.x,
                dv.y,
                dv.z,
            );
        }
        state.step(&level, &samples[i].action);
        let _ = fs::metadata(&args[1]);
    }
    Ok(())
}
