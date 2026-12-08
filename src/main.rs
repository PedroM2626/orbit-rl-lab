use clap::{Parser, Subcommand};
use mario_rl::{
    level::Level,
    sim::{Batch, ACTION_DIM, OBS_DIM},
};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(
    name = "mario-rl",
    version,
    about = "Batched headless 3D platforming RL simulator"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Validate level semantics and print variants/entity counts.
    Validate { files: Vec<PathBuf> },
    /// Benchmark physics AND observations (includes resets); excludes loading/rendering.
    Bench {
        level: PathBuf,
        #[arg(long, default_value = "")]
        variant: String,
        #[arg(long, default_value_t = 256)]
        envs: usize,
        #[arg(long, default_value_t = 1000)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Run deterministic random actions, optionally record state snapshots as JSONL.
    Rollout {
        level: PathBuf,
        #[arg(long, default_value = "")]
        variant: String,
        #[arg(long, default_value_t = 900)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Edit a value using a JSON Pointer, validate, then save atomically.
    Set {
        level: PathBuf,
        pointer: String,
        value: String,
    },
    /// Append an entity (JSON value) to a root array, validate and save.
    Add {
        level: PathBuf,
        collection: String,
        value: String,
    },
    /// Reformat a valid level JSON without dropping metadata.
    Format { level: PathBuf },
    /// Native Rayon-parallel Go-Explore/RRT frontier explorer (zero human route).
    Explore {
        level: PathBuf,
        #[arg(long, default_value = "")]
        variant: String,
        #[arg(long, default_value_t = 256)]
        envs: usize,
        #[arg(long, default_value_t = 10_000_000)]
        transitions: u64,
        #[arg(long, default_value_t = 24_000)]
        max_cells: usize,
        #[arg(long, default_value_t = 2.5)]
        cell_m: f32,
        #[arg(long, default_value_t = 50)]
        segment_steps: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        report: Option<PathBuf>,
    },
}
fn random(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / ((1u32 << 24) - 1) as f32
}
fn atomic_save(path: &PathBuf, value: &serde_json::Value) -> Result<(), String> {
    let candidate: Level = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    candidate.validate()?;
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, serde_json::to_string_pretty(value).unwrap() + "\n")
        .map_err(|e| e.to_string())?;
    std::fs::rename(&temp, path).map_err(|e| e.to_string())
}
fn run() -> Result<(), String> {
    match Args::parse().command {
        Command::Validate { files } => {
            let files = if files.is_empty() {
                std::fs::read_dir("levels")
                    .map_err(|e| e.to_string())?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "json"))
                    .collect()
            } else {
                files
            };
            if files.is_empty() {
                return Err("no level files found".into());
            }
            for path in files {
                let l = Level::load(&path)?;
                println!(
                    "{}: OK | {} platforms, {} meshes, {} collectibles, {} enemies, {} variants",
                    path.display(),
                    l.platforms.len(),
                    l.meshes.len(),
                    l.collectibles.len(),
                    l.enemies.len(),
                    l.variants.len()
                );
                for v in &l.variants {
                    println!("  {}: {} (time_scale={})", v.id, v.name, v.time_scale);
                }
            }
        }
        Command::Bench {
            level,
            variant,
            envs,
            steps,
            seed,
            json,
        } => {
            if steps == 0 {
                return Err("steps must be positive".into());
            }
            let mut b = Batch::new(Level::load(&level)?, &variant, envs, seed)?;
            let mut obs = vec![0.0; envs * OBS_DIM];
            let mut rewards = vec![0.0; envs];
            let mut term = vec![0; envs];
            let mut trunc = term.clone();
            let mut actions = vec![0.0; envs * ACTION_DIM];
            let mut rng = seed.max(1);
            b.reset(None, seed, &mut obs);
            for chunk in actions.chunks_mut(ACTION_DIM) {
                chunk[0] = random(&mut rng) * 2.0 - 1.0;
                chunk[1] = random(&mut rng) * 2.0 - 1.0;
            }
            for _ in 0..20 {
                b.step(&actions, &mut obs, &mut rewards, &mut term, &mut trunc);
            }
            b.reset(None, seed, &mut obs);
            let start = Instant::now();
            let mut episodes = 0u64;
            let mut checksum = 0.0f64;
            for tick in 0..steps {
                if tick % 15 == 0 {
                    for a in actions.chunks_mut(ACTION_DIM) {
                        a[0] = random(&mut rng) * 2.0 - 1.0;
                        a[1] = random(&mut rng) * 2.0 - 1.0;
                        a[2] = (random(&mut rng) > 0.65) as u8 as f32;
                        a[3] = (random(&mut rng) > 0.9) as u8 as f32;
                        a[4] = (random(&mut rng) > 0.8) as u8 as f32;
                    }
                }
                b.step(&actions, &mut obs, &mut rewards, &mut term, &mut trunc);
                checksum += rewards.iter().map(|&v| v as f64).sum::<f64>();
                for i in 0..envs {
                    term[i] |= trunc[i];
                    episodes += term[i] as u64;
                }
                if term.contains(&1) {
                    b.reset(Some(&term), seed.wrapping_add(tick as u64), &mut obs);
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            let transitions = envs as f64 * steps as f64;
            let report = serde_json::json!({"level":b.compiled.level.id,"variant":b.compiled.variant,"num_envs":envs,"batch_steps":steps,"transitions":transitions,"seconds":seconds,"transitions_per_second":transitions/seconds,"physics_substeps_per_second":transitions*4.0/seconds,"threads":rayon::current_num_threads(),"episode_resets":episodes,"reward_checksum":checksum,"includes_observations":true,"includes_resets":true,"rendering":false,"build":if cfg!(debug_assertions){"debug"}else{"release"}});
            if json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                println!(
                    "{:.0} transitions/s ({envs} envs, {} threads, {:.3}s, {episodes} resets)",
                    transitions / seconds,
                    rayon::current_num_threads(),
                    seconds
                );
                println!("4 physics substeps + 64 observation floats per transition; no rendering; checksum {checksum:.3}");
            }
        }
        Command::Rollout {
            level,
            variant,
            steps,
            seed,
            output,
        } => {
            use std::io::Write;
            let mut b = Batch::new(Level::load(level)?, &variant, 1, seed)?;
            let mut rng = seed.max(1);
            let mut obs = vec![0.0; OBS_DIM];
            let mut rewards = [0.0];
            let mut term = [0];
            let mut trunc = [0];
            let mut total = 0.0;
            let mut writer = output
                .map(std::fs::File::create)
                .transpose()
                .map_err(|e| e.to_string())?;
            let mut action = [0.0; ACTION_DIM];
            for tick in 0..steps {
                if tick % 10 == 0 {
                    action = [
                        random(&mut rng) * 2.0 - 1.0,
                        random(&mut rng) * 2.0 - 1.0,
                        (random(&mut rng) > 0.65) as u8 as f32,
                        0.0,
                        0.0,
                    ];
                }
                b.step(&action, &mut obs, &mut rewards, &mut term, &mut trunc);
                total += rewards[0];
                if let Some(w) = &mut writer {
                    writeln!(w,"{}",serde_json::json!({"action":action,"reward":rewards[0],"state":b.states[0].json(&b.compiled)})).map_err(|e|e.to_string())?;
                }
                if term[0] != 0 || trunc[0] != 0 {
                    break;
                }
            }
            println!(
                "{}",
                serde_json::json!({"return":total,"state":b.states[0].json(&b.compiled)})
            );
        }
        Command::Set {
            level,
            pointer,
            value,
        } => {
            let mut v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&level).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let new = serde_json::from_str(&value).map_err(|e| e.to_string())?;
            *v.pointer_mut(&pointer)
                .ok_or("JSON pointer does not exist")? = new;
            atomic_save(&level, &v)?;
            println!("Saved {}", level.display());
        }
        Command::Add {
            level,
            collection,
            value,
        } => {
            let mut v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&level).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            v.get_mut(&collection)
                .and_then(|a| a.as_array_mut())
                .ok_or("collection must be a root array")?
                .push(serde_json::from_str(&value).map_err(|e| e.to_string())?);
            atomic_save(&level, &v)?;
            println!("Saved {}", level.display());
        }
        Command::Format { level } => {
            let v =
                serde_json::from_str(&std::fs::read_to_string(&level).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            atomic_save(&level, &v)?;
        }
        Command::Explore {
            level,
            variant,
            envs,
            transitions,
            max_cells,
            cell_m,
            segment_steps,
            seed,
            output,
            report,
        } => {
            let summary = mario_rl::explore::run_native_explore(
                &level,
                &variant,
                envs,
                transitions,
                max_cells,
                cell_m,
                segment_steps,
                seed,
                output.as_deref(),
            )?;
            if let Some(rp) = report {
                if let Some(parent) = rp.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&rp, serde_json::to_string_pretty(&summary).unwrap())
                    .map_err(|e| e.to_string())?;
            }
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
