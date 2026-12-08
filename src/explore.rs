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
use std::{
    collections::HashMap,
    path::Path,
    sync::Arc,
    time::Instant,
};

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

type CellKey = (i32, i32, i32, bool, u8);

struct Cell {
    state: State,
    actions: Vec<u8>,
    dist: f32,
    y: f32,
    signals: u32,
    hp: u32,
    chosen: u32,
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
    );
    archive.insert(
        key0,
        Cell {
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
        let mut best_y = if descending { f32::INFINITY } else { f32::NEG_INFINITY };
        let mut max_sig = 0u32;
        for k in &keys {
            let c = &archive[k];
            if c.dist < min_d {
                min_d = c.dist;
            }
            if (descending && c.y < best_y) || (!descending && c.y > best_y) {
                best_y = c.y;
            }
            if c.signals > max_sig {
                max_sig = c.signals;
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
            if c.signals >= max_sig.saturating_sub(1) {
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
        let n_sig = (num_envs * 30) / 100;
        let n_y = (num_envs * 30) / 100;
        let n_d = (num_envs * 25) / 100;
        for slot in 0..num_envs {
            let idx = if min_d < 10.0 && slot < (num_envs * 70) / 100 {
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

        let results: Vec<(u64, Option<Vec<u8>>, Vec<(CellKey, Cell)>)> = parents
            .into_par_iter()
            .zip(wave_seeds.into_par_iter())
            .map(|((mut st, prefix), wseed)| {
                let mut wrng = XorShift64(wseed);
                let mut seg_acts: Vec<u8> = Vec::with_capacity(segment_steps);
                let mut cur_act: u8 = 0;
                let mut hold_left: i32 = 0;
                let mut wait_left: i32 = if wrng.next_f64() < 0.15 {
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
                    let act_idx = if wait_left > 0 { 0 } else { cur_act };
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
                        );
                        let mut full = prefix.clone();
                        full.extend_from_slice(&seg_acts);
                        local_offers.push((
                            key,
                            Cell {
                                dist: st.position.distance(goal),
                                y: st.position.y,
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
                        if cell.hp > old.hp
                            || (cell.hp == old.hp && cell.actions.len() < old.actions.len())
                        {
                            archive.insert(k, cell);
                        }
                    }
                    None => {
                        if archive.len() >= max_cells {
                            let drop_n = (max_cells * 15) / 100;
                            let mut cur_min_d = f32::INFINITY;
                            let mut cur_best_y = if descending { f32::INFINITY } else { f32::NEG_INFINITY };
                            let mut cur_max_sig = 0u32;
                            for ac in archive.values() {
                                if ac.dist < cur_min_d {
                                    cur_min_d = ac.dist;
                                }
                                if (descending && ac.y < cur_best_y) || (!descending && ac.y > cur_best_y) {
                                    cur_best_y = ac.y;
                                }
                                if ac.signals > cur_max_sig {
                                    cur_max_sig = ac.signals;
                                }
                            }
                            let mut candidates: Vec<(CellKey, u32, f32)> = archive
                                .iter()
                                .filter(|(_, ac)| {
                                    let near_d = ac.dist <= cur_min_d + 15.0;
                                    let near_y = (descending && ac.y <= cur_best_y + 10.0)
                                        || (!descending && ac.y >= cur_best_y - 10.0);
                                    let top_sig = cur_max_sig > 0 && ac.signals >= cur_max_sig;
                                    !(near_d || near_y || top_sig)
                                })
                                .map(|(&ak, ac)| (ak, ac.chosen, ac.dist))
                                .collect();
                            candidates.sort_by(|a, b| {
                                b.2.partial_cmp(&a.2)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| b.1.cmp(&a.1))
                            });
                            for (dk, _, _) in candidates.into_iter().take(drop_n.max(1)) {
                                archive.remove(&dk);
                            }
                        }
                        archive.insert(k, cell);
                    }
                }
            }
        }

        if transitions >= next_log {
            let dt = t0.elapsed().as_secs_f64();
            let sps = transitions as f64 / dt.max(1e-6);
            let mut best_d = f32::INFINITY;
            let mut best_y = f32::NEG_INFINITY;
            let mut best_sig = 0u32;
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
            }
            println!(
                "[Native Rust Explore] {}/{} ({:.1}s, {:.0} sps) | cells={} | min_dist={:.1}m | max_y={:.1}m | max_sigs={}",
                transitions, max_transitions, dt, sps, archive.len(), best_d, best_y, best_sig
            );
            next_log += 500_000;
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let sps = transitions as f64 / dt.max(1e-6);
    let mut best_d = f32::INFINITY;
    let mut best_y = f32::NEG_INFINITY;
    let mut best_sig = 0u32;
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
    }))
}
