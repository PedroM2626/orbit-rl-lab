//! Native Rayon-parallel Go-Explore / RRT frontier explorer (zero human route, zero FFI/Python overhead).
//!
//! Uses `platformer54` discrete actions matching `python/mario_rl/rl_task.py`, skips observation
//! assembly during exploration, and indexes cells by `(ix, iy, iz, grounded, special_transit)`
//! while prioritizing `active_signal_count`, upper altitude `y`, 3D goal distance, and novelty.

use crate::{
    level::Level,
    sim::{Batch, State},
};
use rayon::prelude::*;
use std::{collections::HashMap, path::Path, sync::Arc, time::Instant};

const S: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Exact `platformer54` action table matching `python/mario_rl/rl_task.py`.
pub const PLATFORMER54: [[f32; 5]; 54] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [S, S, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [S, -S, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0, 0.0],
    [-S, -S, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0, 0.0],
    [-S, S, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 0.0, 0.0],
    [S, S, 1.0, 0.0, 0.0],
    [1.0, 0.0, 1.0, 0.0, 0.0],
    [S, -S, 1.0, 0.0, 0.0],
    [0.0, -1.0, 1.0, 0.0, 0.0],
    [-S, -S, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 1.0, 0.0, 0.0],
    [-S, S, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0, 1.0, 0.0],
    [S, S, 1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0, 1.0, 0.0],
    [S, -S, 1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0, 1.0, 0.0],
    [-S, -S, 1.0, 1.0, 0.0],
    [-1.0, 0.0, 1.0, 1.0, 0.0],
    [-S, S, 1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 1.0],
    [S, S, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.0, 1.0],
    [S, -S, 0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0, 0.0, 1.0],
    [-S, -S, 0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0, 0.0, 1.0],
    [-S, S, 0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0, 0.0, 1.0],
    [S, S, 1.0, 0.0, 1.0],
    [1.0, 0.0, 1.0, 0.0, 1.0],
    [S, -S, 1.0, 0.0, 1.0],
    [0.0, -1.0, 1.0, 0.0, 1.0],
    [-S, -S, 1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0, 0.0, 1.0],
    [-S, S, 1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0, 0.0],
    [S, S, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 1.0, 0.0],
    [S, -S, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 1.0, 0.0],
    [-S, -S, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 1.0, 0.0],
    [-S, S, 0.0, 1.0, 0.0],
];

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

type CellKey = (i32, i32, i32, bool, u8, u16);

struct Cell {
    state: State,
    actions: Vec<u8>,
    dist: f32,
    y: f32,
    progress: u32,
    red_coins: u32,
    purple_coins: u32,
    signals: u32,
    hp: u32,
    chosen: u32,
}

#[inline]
fn cell_progress(st: &State, req_red: u32, req_purple: u32) -> u32 {
    let mut p = st.active_signal_count();
    if req_red > 0 {
        p += st.red_coins * 4;
    }
    if req_purple > 0 {
        p += st.purple_coins;
    }
    p
}

#[inline]
fn cell_coin_bucket(st: &State, req_red: u32, req_purple: u32) -> u16 {
    let r = if req_red > 0 {
        st.red_coins.min(15) as u16
    } else {
        0
    };
    let p = if req_purple > 0 {
        st.purple_coins.min(255) as u16
    } else {
        0
    };
    r | (p << 4)
}

fn pick_weighted(rng: &mut XorShift64, indices: &[usize], weights: &[f64]) -> usize {
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || indices.is_empty() {
        return indices[rng.usize(indices.len())];
    }
    let mut r = rng.next_f64() * total;
    for (&idx, &w) in indices.iter().zip(weights.iter()) {
        r -= w;
        if r <= 0.0 {
            return idx;
        }
    }
    *indices.last().unwrap()
}

// Keep the library entry point compatible with existing callers of the CLI backend.
#[allow(clippy::too_many_arguments)]
pub fn run_native_explore(
    level_path: &Path,
    variant: &str,
    num_envs: usize,
    max_transitions: u64,
    max_cells: usize,
    cell_m: f32,
    segment_steps: usize,
    seed: u64,
    output_traj: Option<&Path>,
) -> Result<serde_json::Value, String> {
    let level = Level::load(level_path)?;
    let active_goal_id: Option<String> = if !variant.is_empty() {
        level
            .variants
            .iter()
            .find(|v| v.id == variant)
            .and_then(|v| v.goal_star.clone())
    } else {
        None
    };
    let (req_red, req_purple) = active_goal_id
        .as_deref()
        .and_then(|gid| level.collectibles.iter().find(|c| c.id == gid))
        .or_else(|| {
            level
                .collectibles
                .iter()
                .find(|c| c.requires.red_coins > 0 || c.requires.purple_coins > 0)
        })
        .map(|c| (c.requires.red_coins, c.requires.purple_coins))
        .unwrap_or((0, 0));
    let has_moving_platforms = level.meshes.iter().any(|m| m.motion.is_some())
        || level.platforms.iter().any(|p| p.motion.is_some());
    let batch = Batch::new(level, variant, 1, seed)?;
    let compiled = Arc::clone(&batch.compiled);
    let goal = batch.goal_position();
    let step_cap = batch.max_steps_limit().saturating_sub(40) as usize;

    let init_state = batch.states[0].clone();
    let init_dist = init_state.position.distance(goal);
    let init_y = init_state.position.y;
    let descending = goal.y < init_y - 10.0;

    let mut archive: HashMap<CellKey, Cell> = HashMap::new();
    let key0: CellKey = (
        (init_state.position.x / cell_m).floor() as i32,
        (init_state.position.y / cell_m).floor() as i32,
        (init_state.position.z / cell_m).floor() as i32,
        init_state.grounded,
        init_state.in_special_transit() as u8,
        cell_coin_bucket(&init_state, req_red, req_purple),
    );
    archive.insert(
        key0,
        Cell {
            progress: cell_progress(&init_state, req_red, req_purple),
            red_coins: init_state.red_coins,
            purple_coins: init_state.purple_coins,
            signals: init_state.active_signal_count(),
            hp: init_state.health,
            dist: init_dist,
            y: init_y,
            state: init_state,
            actions: Vec::new(),
            chosen: 0,
        },
    );

    let jump_indices: Vec<u8> = PLATFORMER54
        .iter()
        .enumerate()
        .filter(|(_, a)| a[2] > 0.5 || a[4] > 0.5)
        .map(|(i, _)| i as u8)
        .collect();

    let mut rng = XorShift64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1));
    let t0 = Instant::now();
    let mut transitions: u64 = 0;
    let mut next_log: u64 = 500_000;
    let mut found_actions: Option<Vec<u8>> = None;

    println!(
        "[Native Rust Explore] level={} variant={} | init_dist={:.1}m init_y={:.1}m | envs={} cell={:.1}m seg={}",
        level_path.display(),
        variant,
        init_dist,
        init_y,
        num_envs,
        cell_m,
        segment_steps
    );

    while transitions < max_transitions && found_actions.is_none() {
        let keys: Vec<CellKey> = archive.keys().copied().collect();
        let n_cells = keys.len();
        let mut min_d = f32::INFINITY;
        let mut best_y = if descending {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
        let mut max_prog = 0u32;
        let mut max_pace = f32::NEG_INFINITY;
        let pace_rate = if req_purple > 0 && step_cap > 0 {
            (req_purple as f32 / step_cap as f32) * 0.75
        } else {
            0.0
        };
        for k in &keys {
            let c = &archive[k];
            if c.dist < min_d {
                min_d = c.dist;
            }
            if (descending && c.y < best_y) || (!descending && c.y > best_y) {
                best_y = c.y;
            }
            if c.progress > max_prog {
                max_prog = c.progress;
            }
            if req_purple > 0 {
                let pace = c.purple_coins as f32 - (c.actions.len() as f32) * pace_rate;
                if pace > max_pace {
                    max_pace = pace;
                }
            }
        }

        let mut sig_band = Vec::new();
        let mut sig_w = Vec::new();
        let mut y_band = Vec::new();
        let mut y_w = Vec::new();
        let mut d_band = Vec::new();
        let mut d_w = Vec::new();
        let mut all_idx = Vec::with_capacity(n_cells);
        let mut all_w = Vec::with_capacity(n_cells);

        for (i, k) in keys.iter().enumerate() {
            let c = &archive[k];
            let ch = 1.0 + c.chosen as f64;
            let w2 = 1.0 / (ch * ch);
            let w3 = 1.0 / (ch * ch * ch);
            all_idx.push(i);
            all_w.push(w3);
            if req_purple > 0 {
                let pace = c.purple_coins as f32 - (c.actions.len() as f32) * pace_rate;
                if pace >= max_pace - 4.0 || c.progress + 3 >= max_prog {
                    sig_band.push(i);
                    sig_w.push(w2);
                }
            } else if c.progress + 3 >= max_prog {
                sig_band.push(i);
                sig_w.push(w2);
            }
            if (descending && c.y <= best_y + 12.0) || (!descending && c.y >= best_y - 12.0) {
                y_band.push(i);
                y_w.push(w2);
            }
            if c.dist <= min_d + 25.0 {
                d_band.push(i);
                d_w.push(w2);
            }
        }

        let mut picked_keys = Vec::with_capacity(num_envs);
        let coin_goal_active = (req_red > 0 && archive.values().all(|c| c.red_coins < req_red))
            || (req_purple > 0 && archive.values().all(|c| c.purple_coins < req_purple));
        let has_prog = max_prog > 0;
        let n_sig = if coin_goal_active {
            (num_envs * 80) / 100
        } else if has_prog {
            (num_envs * 45) / 100
        } else {
            (num_envs * 25) / 100
        };
        let n_y = if coin_goal_active {
            (num_envs * 5) / 100
        } else if has_prog {
            (num_envs * 20) / 100
        } else {
            (num_envs * 35) / 100
        };
        let n_d = if coin_goal_active {
            (num_envs * 5) / 100
        } else {
            (num_envs * 25) / 100
        };
        for slot in 0..num_envs {
            let idx = if !coin_goal_active
                && ((!has_prog && min_d < 10.0) || req_red > 0 || req_purple > 0)
                && slot < (num_envs * 70) / 100
            {
                pick_weighted(&mut rng, &d_band, &d_w)
            } else if slot < n_sig {
                pick_weighted(&mut rng, &sig_band, &sig_w)
            } else if slot < n_sig + n_y {
                pick_weighted(&mut rng, &y_band, &y_w)
            } else if slot < n_sig + n_y + n_d {
                pick_weighted(&mut rng, &d_band, &d_w)
            } else {
                pick_weighted(&mut rng, &all_idx, &all_w)
            };
            let k = keys[idx];
            if let Some(cell) = archive.get_mut(&k) {
                cell.chosen = cell.chosen.saturating_add(1);
            }
            picked_keys.push(k);
        }

        let wave_seeds: Vec<u64> = (0..num_envs).map(|_| rng.next_u64().max(1)).collect();
        let parents: Vec<(State, Vec<u8>)> = picked_keys
            .iter()
            .map(|k| {
                let c = &archive[k];
                (c.state.clone(), c.actions.clone())
            })
            .collect();

        type WaveResult = (u64, Option<Vec<u8>>, Vec<(CellKey, Cell)>);
        let results: Vec<WaveResult> = parents
            .into_par_iter()
            .zip(wave_seeds.into_par_iter())
            .map(|((mut st, prefix), wseed)| {
                let mut wrng = XorShift64(wseed);
                let mut seg_acts: Vec<u8> = Vec::with_capacity(segment_steps);
                let mut cur_act: u8 = 0;
                let mut hold_left: i32 = 0;
                let ride_mode = has_moving_platforms && req_purple == 0 && wrng.next_f64() < 0.22;
                let mut wait_left: i32 = if ride_mode {
                    segment_steps as i32
                } else if wrng.next_f64() < 0.15 {
                    5 + wrng.usize(20) as i32
                } else {
                    0
                };
                let mut local_offers: Vec<(CellKey, Cell)> = Vec::new();
                let mut steps_done: u64 = 0;

                for step_i in 0..segment_steps {
                    if wait_left <= 0 && hold_left <= 0 {
                        if wrng.next_f64() < 0.55 {
                            cur_act = jump_indices[wrng.usize(jump_indices.len())];
                        } else {
                            cur_act = wrng.usize(PLATFORMER54.len()) as u8;
                        }
                        hold_left = 4 + wrng.usize(11) as i32;
                    }
                    let act_idx = if ride_mode && wrng.next_f64() < 0.04 {
                        1 // occasional jump-in-place while riding a moving platform
                    } else if wait_left > 0 {
                        0
                    } else {
                        cur_act
                    };
                    if wait_left > 0 {
                        wait_left -= 1;
                    } else {
                        hold_left -= 1;
                    }
                    st.step(&compiled, &PLATFORMER54[act_idx as usize]);
                    seg_acts.push(act_idx);
                    steps_done += 1;

                    if st.success {
                        let mut full = prefix.clone();
                        full.extend_from_slice(&seg_acts);
                        return (steps_done, Some(full), local_offers);
                    }
                    if st.terminated || st.truncated {
                        break;
                    }
                    if (step_i + 1) % 10 == 0 && prefix.len() + seg_acts.len() < step_cap {
                        let key: CellKey = (
                            (st.position.x / cell_m).floor() as i32,
                            (st.position.y / cell_m).floor() as i32,
                            (st.position.z / cell_m).floor() as i32,
                            st.grounded,
                            st.in_special_transit() as u8,
                            cell_coin_bucket(&st, req_red, req_purple),
                        );
                        let mut full = prefix.clone();
                        full.extend_from_slice(&seg_acts);
                        local_offers.push((
                            key,
                            Cell {
                                dist: st.position.distance(goal),
                                y: st.position.y,
                                progress: cell_progress(&st, req_red, req_purple),
                                red_coins: st.red_coins,
                                purple_coins: st.purple_coins,
                                signals: st.active_signal_count(),
                                hp: st.health,
                                state: st.clone(),
                                actions: full,
                                chosen: 0,
                            },
                        ));
                    }
                }
                (steps_done, None, local_offers)
            })
            .collect();

        for (steps_done, solved, offers) in results {
            transitions += steps_done;
            if let Some(acts) = solved {
                found_actions = Some(acts);
                break;
            }
            for (k, cell) in offers {
                match archive.get(&k) {
                    Some(old) => {
                        if cell.progress > old.progress
                            || (cell.progress == old.progress && cell.hp > old.hp)
                            || (cell.progress == old.progress
                                && cell.hp == old.hp
                                && cell.actions.len() < old.actions.len())
                        {
                            archive.insert(k, cell);
                        }
                    }
                    None => {
                        archive.insert(k, cell);
                    }
                }
            }
        }

        if archive.len() > max_cells {
            let target_len = (max_cells * 85) / 100;
            let drop_n = archive.len().saturating_sub(target_len);
            let mut cur_min_d = f32::INFINITY;
            let mut cur_best_y = if descending {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
            let mut cur_max_prog = 0u32;
            for ac in archive.values() {
                if ac.dist < cur_min_d {
                    cur_min_d = ac.dist;
                }
                if (descending && ac.y < cur_best_y) || (!descending && ac.y > cur_best_y) {
                    cur_best_y = ac.y;
                }
                if ac.progress > cur_max_prog {
                    cur_max_prog = ac.progress;
                }
            }
            let mut ranked: Vec<(CellKey, u8, f32, u32)> = archive
                .iter()
                .map(|(&ak, ac)| {
                    let is_frontier = (ac.dist <= cur_min_d + 10.0)
                        || ((descending && ac.y <= cur_best_y + 8.0)
                            || (!descending && ac.y >= cur_best_y - 8.0))
                        || (cur_max_prog > 0 && ac.progress + 2 >= cur_max_prog);
                    (ak, if is_frontier { 1 } else { 0 }, ac.dist, ac.chosen)
                })
                .collect();
            // Drop non-frontier cells first (farthest / most chosen); if still over cap, drop farthest/most-chosen frontier cells
            ranked.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.3.cmp(&a.3))
            });
            for (dk, _, _, _) in ranked.into_iter().take(drop_n) {
                archive.remove(&dk);
            }
        }

        if transitions >= next_log {
            let dt = t0.elapsed().as_secs_f64();
            let sps = transitions as f64 / dt.max(1e-6);
            let mut best_d = f32::INFINITY;
            let mut best_y = f32::NEG_INFINITY;
            let mut best_sig = 0u32;
            let mut best_red = 0u32;
            let mut best_purp = 0u32;
            for c in archive.values() {
                if c.dist < best_d {
                    best_d = c.dist;
                }
                if c.y > best_y {
                    best_y = c.y;
                }
                if c.signals > best_sig {
                    best_sig = c.signals;
                }
                if c.red_coins > best_red {
                    best_red = c.red_coins;
                }
                if c.purple_coins > best_purp {
                    best_purp = c.purple_coins;
                }
            }
            println!(
                "[Native Rust Explore] {}/{} ({:.1}s, {:.0} sps) | cells={} | min_dist={:.1}m | max_y={:.1}m | sigs={} red={} purp={}",
                transitions, max_transitions, dt, sps, archive.len(), best_d, best_y, best_sig, best_red, best_purp
            );
            next_log += 500_000;
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let sps = transitions as f64 / dt.max(1e-6);
    let mut best_d = f32::INFINITY;
    let mut best_y = f32::NEG_INFINITY;
    let mut best_sig = 0u32;
    let mut best_red = 0u32;
    let mut best_purp = 0u32;
    for c in archive.values() {
        if c.dist < best_d {
            best_d = c.dist;
        }
        if c.y > best_y {
            best_y = c.y;
        }
        if c.signals > best_sig {
            best_sig = c.signals;
        }
        if c.red_coins > best_red {
            best_red = c.red_coins;
        }
        if c.purple_coins > best_purp {
            best_purp = c.purple_coins;
        }
    }

    if let (Some(acts), Some(out_p)) = (&found_actions, output_traj) {
        if let Some(parent) = out_p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let payload = serde_json::json!({
            "root_seed": seed,
            "action_preset": "platformer54",
            "steps": acts.len(),
            "actions": acts,
        });
        std::fs::write(out_p, serde_json::to_string(&payload).unwrap())
            .map_err(|e| e.to_string())?;
    }

    Ok(serde_json::json!({
        "level": level_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "variant": variant,
        "discovered_star": found_actions.is_some(),
        "discovered_steps": found_actions.as_ref().map(|a| a.len()),
        "transitions": transitions,
        "wall_seconds": (dt * 100.0).round() / 100.0,
        "sps": (sps * 10.0).round() / 10.0,
        "archive_cells": archive.len(),
        "min_dist_m": (best_d * 100.0).round() / 100.0,
        "max_y_m": (best_y * 100.0).round() / 100.0,
        "max_signals": best_sig,
        "max_red_coins": best_red,
        "max_purple_coins": best_purp,
    }))
}
