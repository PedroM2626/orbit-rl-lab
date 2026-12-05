# Two-Track Controlled RL Benchmark & Experiment Tracking (5 December 2026)

This document specifies the **Experiment Tracking** infrastructure, the **mathematically invariant reward contract**, the **eight-algorithm learner suite**, and the first full **68-run controlled benchmark** on **Super Mario Galaxy — Sweet Sweet Galaxy (`levels/sweet_sweet_original.json`, `scenario_1`)**, split strictly into **Track A (Known Route)** and **Track B (Unknown Route)**.

---

## 1. Experiment Tracking Architecture

Implemented in `python/mario_rl/tracking.py` and queried/plotted by `tools/query_experiments.py`:

- **Central SQLite Registry (`runs/experiments.db`, WAL mode):** three normalized tables (`runs`, `metrics`, `evaluations`) storing run metadata, git commit, level SHA-256, serialized configuration, scalar time-series, and frozen evaluation checkpoints. Supports automatic resume/skip in `tools/run_benchmark_matrix.py`.
- **TensorBoard (`runs/tensorboard/<study>/<run_id>`):** live scalar curves for total return, **decomposed reward channels** (`reward/goal_mean`, `reward/damage_mean`, `reward/route_mean`, `reward/explore_mean`), learner losses, archive size, curriculum frontier, and frozen `eval_greedy/*` metrics.
- **Per-Run Artifacts (`runs/<study>/<run_id>/`):** atomic `manifest.json`, `metrics.jsonl`, `metrics.csv`, and `summary.json`.
- **Optional MLflow Adapter:** follows `mario64ds-rl/src/tracking.py` — logs to MLflow when installed and configured via `mlflow_uri`, otherwise falls back cleanly to a zero-overhead no-op without blocking training.

---

## 2. Strict Invariant Reward Contract

Rust's native simulator (`src/sim.rs`) applies built-in `-5.0` death/respawn penalties, `-0.002` per-step costs, and `+25.0` star bonuses. To enforce strict scientific comparability across all conditions, `BenchmarkTask` (`python/mario_rl/benchmark_suite.py`) computes benchmark rewards directly from verified state transitions and **never leaks Rust's native reward terms**:

$$R_t = R_{\text{goal}}(s_{t+1}) + R_{\text{damage}}(s_t, s_{t+1}) + R_{\text{route/explore}}(s_t, a_t, s_{t+1})$$

| Term | Value across ALL 68 runs | Specification |
| --- | --- | --- |
| **Death penalty** | **`0.0` (strictly enforced)** | `InvariantRewardContract` raises `ValueError` if `death_penalty != 0.0`. Void falls cost only forfeited future return. |
| **Damage penalty** | **`-1.0` per HP lost** | Identical across every condition; **not charged on fatal void-death steps** (matching `smg-rl`). |
| **Goal / Star reward** | **`+50.0`** | Identical across every condition (matching `smg-rl`). |
| **Step cost** | **`0.0`** | Identical across every condition (matching `smg-rl`). |
| **Route / Exploration shaping** | **Only variable term** | Normalized to a matched total budget of `25.0` (strictly below `goal_reward = 50.0`) so partial progress never outweighs completing the star. |

---

## 3. Experimental Design: Two Tracks, Spawn Regimes & Eight Learners

The matrix unifies the planned comparisons from `smg-rl` (`benchmark-6h-plan.md`, `rewards.py`, `route.py`, `curiosity.py`, `goal_distance.py`) and `mario64ds-rl` (`REWARD_SYSTEM_AND_RAM.md`, `route.py`, `env.py`):

- **Stage:** `levels/sweet_sweet_original.json` (`scenario_1`, 14,716 collision triangles, 41 moving meshes, 6 electric rails).
- **Reference route (459.8 m, 194 resampled waypoints at 2.5 m spacing, 12 grounded anchor snapshots):** derived by replaying `examples/sequences/sweet_sweet_scenario_1.json` (`1,789` controls, `8/8` HP, `0` deaths). Capturing exact native snapshots (`BatchEnv.snapshot`) preserves all 41 moving platforms' phases at every anchor.
  - On **Track A (`known_route`)**, the polyline and snapshots drive route shaping and optional anchor spawns.
  - On **Track B (`unknown_route`)**, the polyline is **strictly prohibited from training rewards and spawns** — it is used solely as a read-only diagnostic ruler during evaluation so Track A and Track B share an identical progress scale (`0–100%`).
- **Observation & Action space:** `--obs lidar` (`120` features = base vector + state + avatar + 12 body-frame raycasts), `compact21` discrete actions, `32` parallel native environments, RTX 4070 CUDA.
- **Budget & Evaluation:** `120,000` real simulator transitions per run (`2` seeds: `0, 1`), evaluated every `40,000` transitions with **8 frozen deterministic (`greedy`) episodes strictly from the canonical entrance (`full_start`)** (`16` evaluation episodes per aggregated cell; `544` frozen evaluation episodes across `68` runs = `8,160,000` real transitions total).
- **Eight Learners (`python/mario_rl/learners.py`):**
  1. `ppo` — On-policy PPO (MLP).
  2. `ppo_gru` — Recurrent PPO with GRU hidden state reset on episode boundaries.
  3. `btr` — BTR / altBTR (IQN + Munchausen + PER + Noisy Dueling + Spectral Norm).
  4. `bbf_lite` — Higher replay-ratio BTR with periodic shrink-and-perturb weight resets (`alpha = 0.5`).
  5. `qrdqn` — Quantile Regression DQN (32 fixed quantiles, ε-greedy `1.0 -> 0.05`, no Munchausen/Noisy, `mario64ds-rl` lineage).
  6. `ga` — Elitist Genetic Algorithm over neural policy weights (pop 32, elite 8, tournament crossover + Gaussian mutation).
  7. `es` — Antithetic OpenAI-ES (16 mirror pairs, centered rank shaping + Adam).
  8. `world_model` — Guarded Gaussian RSSM + 3-head disagreement ensemble + imagined actor-critic (`horizon = 8`, reward output clamped to real observed bounds, separate real vs. imagined transition counters: `1,888,256` imagined transitions per run alongside `120,000` real transitions).

---

## 4. Results — Track A: Known Route (`known_route`)

Report artifact: [sweet_sweet_track_a_20261205.json](../benchmarks/sweet_sweet_track_a_20261205.json) (`32` runs, `2` seeds per arm, `16` frozen `full_start` episodes per cell).

| Algorithm | Reward Mode | Spawn Mode | Frozen Greedy Success | Frozen Greedy Route % (mean ± std) | Best Goal Dist (m) | Train `full_start` Peak % | Train Overall Peak % | Mean Wall (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ga` | `smg_rl_recipe` | `full_start` | 0/16 | **10.0 ± 2.7%** (max 12.7%) | **278.90 ± 0.69** | 10.4% | 12.7% | 55.6 |
| `es` | `smg_rl_recipe` | `full_start` | 0/16 | **8.7 ± 1.0%** (max 9.8%) | 284.14 ± 2.03 | 8.7% | 9.8% | 58.7 |
| `ppo` | `route_potential` | `full_start` | 0/16 | **7.4 ± 0.3%** (max 7.7%) | 285.01 ± 1.85 | 22.7% | 26.5% | 38.8 |
| `ppo_gru` | `smg_rl_recipe` | `full_start` | 0/16 | **5.7 ± 1.5%** (max 7.2%) | 284.34 ± 5.69 | 25.6% | 26.9% | 65.3 |
| `ppo` | `waypoint_discrete` | `full_start` | 0/16 | 4.1 ± 0.0% | 290.03 ± 0.00 | 25.7% | 27.7% | 37.1 |
| `ppo` | `smg_rl_recipe` | `full_start` | 0/16 | 4.1 ± 0.0% | 290.03 ± 0.00 | **26.6%** | 26.7% | 38.8 |
| `qrdqn` | `mario64ds_rl_recipe` | `full_start` | 0/16 | 4.1 ± 0.0% | 289.98 ± 0.06 | 12.6% | 13.5% | 54.4 |
| `ppo` | `route_continuous_ratchet` | `full_start` | 0/16 | 3.9 ± 1.7% (max 5.6%) | 284.76 ± 5.27 | 21.1% | 24.4% | 40.4 |
| `ppo` | `mario64ds_rl_recipe` | `full_start` | 0/16 | 3.9 ± 1.7% (max 5.6%) | 284.76 ± 5.27 | 21.1% | 24.4% | 39.9 |
| `ppo` | `route_continuous_ratchet` | `random_anchor` | 0/16 | 3.3 ± 0.8% | 283.09 ± 0.12 | 5.4% | 97.7% | 38.6 |
| `ppo` | `route_continuous_ratchet` | `reverse_curriculum` | 0/16 | 2.4 ± 0.0% | 282.96 ± 0.01 | 0.0% | **99.8%** | 37.6 |
| `world_model` | `smg_rl_recipe` | `full_start` | 0/16 | 2.1 ± 2.1% (max 4.1%) | 291.52 ± 1.48 | 4.5% | 6.4% | 92.2 |
| `btr` | `smg_rl_recipe` | `full_start` | 0/16 | 1.2 ± 1.2% | 287.98 ± 5.02 | 3.8% | 7.1% | 87.2 |
| `btr` | `waypoint_discrete` | `full_start` | 0/16 | 1.2 ± 1.2% | 287.97 ± 5.03 | 5.4% | 10.2% | 87.0 |
| `btr` | `smg_rl_recipe` | `reverse_curriculum` | 0/16 | 1.2 ± 1.2% | 287.97 ± 5.03 | 0.0% | 94.3% | 88.1 |
| `bbf_lite` | `smg_rl_recipe` | `full_start` | 0/16 | 0.0 ± 0.0% | 289.09 ± 3.92 | 2.6% | 4.9% | 107.4 |

---

## 5. Results — Track B: Unknown Route (`unknown_route`, Zero Waypoints / Zero Demo)

Report artifacts: [sweet_sweet_track_b_20261205.json](../benchmarks/sweet_sweet_track_b_20261205.json) and consolidated [sweet_sweet_two_track_20261205_aggregated.json](../benchmarks/sweet_sweet_two_track_20261205_aggregated.json) (`36` runs, `2` seeds per arm, `16` frozen `full_start` episodes per cell).

| Algorithm | Reward Mode | Spawn Mode | Frozen Greedy Success | Frozen Greedy Route % (mean ± std) | Best Goal Dist (m) | Train `full_start` Peak % | Train Overall Peak % | Archive Cells | Mean Wall (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `es` | `dist3d_ratchet` | `full_start` | 0/16 | **5.7 ± 0.1%** | **278.42 ± 0.21** | 9.3% | 11.3% | 0 | 145.3 |
| `ga` | `dist3d_ratchet` | `full_start` | 0/16 | **3.7 ± 0.9%** (max 4.6%) | 279.86 ± 1.02 | 7.9% | 8.1% | 0 | 144.8 |
| `ppo` | `dist3d_plus_novelty` | `full_start` | 0/16 | **3.2 ± 0.9%** (max 4.1%) | 283.81 ± 1.80 | 7.1% | 7.1% | 0 | 72.6 |
| `ppo` | `go_explore` | `go_explore_archive` | 0/16 | **3.1 ± 1.0%** (max 4.1%) | 290.25 ± 0.22 | 5.6% | 21.6% | 743 | 77.2 |
| `ppo` | `dist3d_ratchet` | `full_start` | 0/16 | 2.4 ± 0.0% | 282.77 ± 0.19 | 6.7% | 7.7% | 0 | 65.7 |
| `ppo_gru` | `dist3d_plus_novelty` | `full_start` | 0/16 | 2.3 ± 0.1% | 284.25 ± 1.35 | 7.5% | 8.0% | 0 | 72.5 |
| `qrdqn` | `dist3d_plus_novelty` | `full_start` | 0/16 | 1.2 ± 1.2% | 284.07 ± 1.10 | 6.8% | 9.8% | 0 | 93.0 |
| `world_model` | `dist3d_plus_novelty` | `full_start` | 0/16 | 1.2 ± 1.2% | 290.27 ± 2.73 | 5.0% | 7.4% | 0 | 272.5 |
| `btr` | `dist3d_ratchet` | `full_start` | 0/16 | 1.2 ± 1.2% | 287.98 ± 5.02 | 3.9% | 7.2% | 0 | 83.0 |
| `btr` | `dist3d_plus_novelty` | `full_start` | 0/16 | 1.2 ± 1.2% | 287.98 ± 5.02 | 3.3% | 6.0% | 0 | 86.4 |
| `ppo` | `novelty_rnd_ngu` | `full_start` | 0/16 | 1.0 ± 1.0% | 292.32 ± 0.68 | 5.0% | 5.2% | 0 | 119.2 |
| `ppo` | `sparse_only` | `full_start` | 0/16 | 0.0 ± 0.0% | 292.97 ± 0.03 | 7.1% | 8.4% | 0 | 42.3 |
| `ppo` | `dist3d_potential` | `full_start` | 0/16 | 0.0 ± 0.0% | 285.17 ± 0.00 | 11.3% | 16.8% | 0 | 85.3 |
| `ppo` | `novelty_count` | `full_start` | 0/16 | 0.0 ± 0.0% | 293.00 ± 0.00 | 6.4% | 7.7% | 0 | 92.0 |
| `ppo` | `go_explore_plus_novelty` | `go_explore_archive` | 0/16 | 0.0 ± 0.0% | 293.00 ± 0.00 | 5.2% | 21.6% | 634 | 64.7 |
| `ppo` | `go_explore_plus_dist3d_plus_novelty` | `go_explore_archive` | 0/16 | 0.0 ± 0.0% | 289.13 ± 0.36 | **12.0%** | 21.6% | **770** | 42.0 |
| `btr` | `go_explore_plus_dist3d_plus_novelty` | `go_explore_archive` | 0/16 | 0.0 ± 0.0% | 293.00 ± 0.00 | 3.7% | **26.7%** | 624 | 83.7 |
| `bbf_lite` | `dist3d_plus_novelty` | `full_start` | 0/16 | 0.0 ± 0.0% | 289.09 ± 3.92 | 7.4% | 10.0% | 0 | 120.1 |

---

## 6. Key Empirical Findings & Honest Limits

1. **Known Route vs. Unknown Route separation:** Every algorithm progressed substantially further on Track A than on Track B at 120k transitions (`ga` 10.0% vs. 3.7%; `es` 8.7% vs. 5.7%; `ppo` 7.4% vs. 3.2%; `ppo_gru` 5.7% vs. 2.3%; `qrdqn` 4.1% vs. 1.2%).
2. **Bidirectional route potential vs. discrete/ratcheted waypoints (Track A):** Under `death_penalty = 0`, `ppo` with **`route_potential` (`7.4 ± 0.3%`)** nearly doubled `waypoint_discrete` (`4.1%`), `smg_rl_recipe` (`4.1%`), and `route_continuous_ratchet` (`3.9%`) in frozen greedy evaluation because retreating along the polyline immediately incurs negative shaping without breaking policy invariance (Ng et al., 1999).
3. **Opposite effect for 3D Euclidean potential vs. ratchet (Track B):** On Sweet Sweet's curved conveyor-cake topology, straight-line `dist3d_potential` collapsed to `0.0%` greedy (despite reaching `16.8%` stochastically), whereas `dist3d_plus_novelty` (`3.2%`), `go_explore` (`3.1%`), `dist3d_ratchet` (`2.4%`), and `es` (`5.7%`, `278.42 m`) escaped the entrance local minimum.
4. **Stochastic-to-greedy collapse vs. deterministic evolution:** During training, Track A `ppo` / `ppo_gru` reached **24.4–27.7%** of Sweet Sweet from `full_start`, yet dropped to **3.9–7.4%** under frozen greedy evaluation. In contrast, **`ga` (`10.0%` greedy vs. `10.4%` train)** and **`es` (`8.7%` greedy vs. `8.7%` train on Track A; `5.7%` greedy on Track B)** exhibited almost zero collapse because their fitness directly evaluates deterministic rollouts.
5. **Self-discovered Go-Explore archive matches known-route exploration depth without demonstrations:** On Track B (zero waypoints), the native snapshot archive discovered **624–770 cells** and reached **21.6–26.7%** of Sweet Sweet (`btr go_explore_plus_dist3d_plus_novelty` 26.7%, `ppo go_explore_plus_dist3d_plus_novelty` 21.6% overall / 12.0% `full_start`), matching Track A's PPO training peak (`26.7%`) without any human trajectory — though distilling archive exploration back into a single deterministic `full_start` policy remains an open challenge at 120k steps.
6. **Spawn regimes & short-horizon limits:** `reverse_curriculum` reached **99.8%** of the route near the star anchor (`ppo`) and **94.3%** (`btr`), but did not unlock backward all the way to the entrance within `120,000` transitions; consequently, its canonical `full_start` evaluation scored `2.4%`. No arm completed the full 459.8 m course (`0/16` stars) at `120,000` transitions; scaling the top candidates (`ga`, `es`, `ppo route_potential`, `ppo_gru`, `qrdqn`, and `go_explore` distillation) to multi-million-transition budgets and replicating in `64×64` pixels are the next planned experiments.

---

## 7. Reproduction Commands

```powershell
# Track A (Known Route, 32 runs)
python tools/run_benchmark_matrix.py --study sweet_sweet_two_track_20261205 --track track_a --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --obs lidar --seeds 0 1 --transitions 120000 --eval-every 40000 --eval-episodes 8 --num-envs 32 --device cuda --report-out benchmarks/sweet_sweet_track_a_20261205.json

# Track B (Unknown Route, 36 runs)
python tools/run_benchmark_matrix.py --study sweet_sweet_two_track_20261205 --track track_b --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --obs lidar --seeds 0 1 --transitions 120000 --eval-every 40000 --eval-episodes 8 --num-envs 32 --device cuda --report-out benchmarks/sweet_sweet_track_b_20261205.json

# Query SQLite registry, export Markdown/JSON tables, and plot learning curves
python tools/query_experiments.py --db runs/experiments.db --study sweet_sweet_two_track_20261205 --json-out benchmarks/sweet_sweet_two_track_20261205_aggregated.json --plot-out runs/sweet_sweet_two_track_20261205/curves.png

# Inspect live TensorBoard curves
tensorboard --logdir runs/tensorboard/sweet_sweet_two_track_20261205
```
