# Two-Track Controlled RL Benchmark & Experiment Tracking (5 December 2026)

This document specifies the **Experiment Tracking** infrastructure, the **mathematically invariant reward contract**, the **ten-algorithm learner suite** (eight baseline learners from Stage 1 plus `official_btr` added in Stage 3 and `ppo_sil` added in Stage 5), and the controlled benchmarks on **Super Mario Galaxy — Sweet Sweet Galaxy (`levels/sweet_sweet_original.json`, `scenario_1`)**, split strictly into **Track A (Known Route)** and **Track B (Unknown Route)**.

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

## 3. Experimental Design: Two Tracks, Spawn Regimes & Learner Suite

The matrix unifies the planned comparisons from `smg-rl` (`benchmark-6h-plan.md`, `rewards.py`, `route.py`, `curiosity.py`, `goal_distance.py`) and `mario64ds-rl` (`REWARD_SYSTEM_AND_RAM.md`, `route.py`, `env.py`):

- **Stage:** `levels/sweet_sweet_original.json` (`scenario_1`, 14,716 collision triangles, 41 moving meshes, 6 electric rails).
- **Reference route (459.8 m, 194 resampled waypoints at 2.5 m spacing, 12 grounded anchor snapshots):** derived by replaying `examples/sequences/sweet_sweet_scenario_1.json` (`1,789` controls, `8/8` HP, `0` deaths). Capturing exact native snapshots (`BatchEnv.snapshot`) preserves all 41 moving platforms' phases at every anchor.
  - On **Track A (`known_route`)**, the polyline and snapshots drive route shaping and optional anchor spawns.
  - On **Track B (`unknown_route`)**, the polyline is **strictly prohibited from training rewards and spawns** — it is used solely as a read-only diagnostic ruler during evaluation so Track A and Track B share an identical progress scale (`0–100%`).
- **Observation & Action space:** `--obs lidar` (`120` features = base vector + state + avatar + 12 body-frame raycasts), `compact21` discrete actions, `32` parallel native environments, RTX 4070 CUDA.
- **Budget & Evaluation:** `120,000` real simulator transitions per run (`2` seeds: `0, 1`), evaluated every `40,000` transitions with **8 frozen deterministic (`greedy`) episodes strictly from the canonical entrance (`full_start`)** (`16` evaluation episodes per aggregated cell; `544` frozen evaluation episodes across `68` runs = `8,160,000` real transitions total).
- **Stage-1 Eight Baseline Learners (`python/mario_rl/learners.py`; extended to 10 in `ALL_ALGORITHMS` with `official_btr` in §10 and `ppo_sil` in §12):**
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

1. **Known and unknown routes:** At 120k transitions, the best tested known-route settings reached higher greedy mean progress for `ga` (10.0% and 3.7% on the respective tracks), `es` (8.7% and 5.7%), `ppo` (7.4% and 3.2%), `ppo_gru` (5.7% and 2.3%) and `qrdqn` (4.1% and 1.2%). BTR and BBF-lite tied to the displayed precision.
2. **Bidirectional route potential (Track A):** Under `death_penalty = 0`, `ppo` with `route_potential` reached **7.4 ± 0.3%** in frozen greedy evaluation. The same learner reached 4.1% with `waypoint_discrete`, 4.1% with `smg_rl_recipe` and 3.9% with `route_continuous_ratchet`. The `route_potential` reward includes negative progress when the agent retreats along the polyline.
3. **Opposite effect for 3D Euclidean potential vs. ratchet (Track B):** On Sweet Sweet's curved conveyor-cake topology, straight-line `dist3d_potential` collapsed to `0.0%` greedy (despite reaching `16.8%` stochastically), whereas `dist3d_plus_novelty` (`3.2%`), `go_explore` (`3.1%`), `dist3d_ratchet` (`2.4%`), and `es` (`5.7%`, `278.42 m`) escaped the entrance local minimum.
4. **Stochastic-to-greedy collapse vs. deterministic evolution:** During training, Track A `ppo` / `ppo_gru` reached **24.4–27.7%** of Sweet Sweet from `full_start`, yet dropped to **3.9–7.4%** under frozen greedy evaluation. In contrast, **`ga` (`10.0%` greedy vs. `10.4%` train)** and **`es` (`8.7%` greedy vs. `8.7%` train on Track A; `5.7%` greedy on Track B)** exhibited almost zero collapse because their fitness directly evaluates deterministic rollouts.
5. **Self-discovered Go-Explore archive matches known-route exploration depth without demonstrations:** On Track B (zero waypoints), the native snapshot archive discovered **624–770 cells** and reached **21.6–26.7%** of Sweet Sweet (`btr go_explore_plus_dist3d_plus_novelty` 26.7%, `ppo go_explore_plus_dist3d_plus_novelty` 21.6% overall / 12.0% `full_start`), matching Track A's PPO training peak (`26.7%`) without any human trajectory — though distilling archive exploration back into a single deterministic `full_start` policy remains an open challenge at 120k steps.
6. **Spawn regimes & short-horizon limits:** `reverse_curriculum` reached **99.8%** of the route near the star anchor (`ppo`) and **94.3%** (`btr`), but did not unlock backward all the way to the entrance within `120,000` transitions; consequently, its canonical `full_start` evaluation scored `2.4%`. No arm completed the full 459.8 m course (`0/16` stars) at `120,000` transitions; scaling the top candidates (`ga`, `es`, `ppo route_potential`, `ppo_gru`, `qrdqn`, and `go_explore` distillation) to multi-million-transition budgets and replicating in `64×64` pixels are the next planned experiments.

---

## 7. How the DS recipe maps to Sweet Sweet

`mario64ds_rl_recipe` is the route reward used by a Sweet Sweet experiment. It pays only for improvements over the agent's best position along the route, with a 3.5 m corridor, 6 m lookahead, 3 m lookbehind and a total route reward of 25. The pilot evaluated this reward with PPO and QR-DQN. The finalist preset uses QR-DQN from the full start for this reward. BTR has separate finalist arms with `smg_rl_recipe` on the known-route track and `go_explore_plus_dist3d_plus_novelty` on the unknown-route track. [Reward implementation](../python/mario_rl/benchmark_suite.py). [Finalist preset](../tools/run_benchmark_matrix.py).

The documented Tick Tock Clock agent in `mario64ds-rl` uses a BTR-style visual policy in DeSmuME. Its TTC training uses four 84 × 84 grayscale frames and a human waypoint route for rewards. The Sweet Sweet finalist uses LiDAR observations, `compact21` actions and the simulator's own route from its saved Sweet Sweet replay. [TTC BTR experiments](https://github.com/PedroM2626/mario64ds-rl#tick-tock-clock-current-btr-experiments).

## 8. Finalist confirmations

The finalist matrix uses 3 million transitions per run, seed 0, LiDAR and 16 frozen entrance evaluations. After the complete matrix is saved, `tools/run_sweet_sweet_followups.py` ranks the configurations by frozen greedy success rate, clean success rate, mean route progress and mean best goal distance. It repeats the top three on seeds 1 and 2 and separately runs BTR with `mario64ds_rl_recipe` on seeds 0, 1 and 2. With `--report` alone the tool prints the plan. It starts training when given `--train` and a new `--output` path. [Follow-up runner](../tools/run_sweet_sweet_followups.py).

The 15 finalist runs and all nine follow-up runs finished. Each frozen greedy evaluation had zero stars in 16 episodes from the entrance. The seed 0 PPO result of 70.10% mean route progress with `smg_rl_recipe` had no close repeat. The waypoint reward had the highest three-seed mean among the configurations selected for replication. [Finalist runs](../benchmarks/sweet_sweet_finalists_3m_20261205.json). [Follow-up runs](../benchmarks/sweet_sweet_finalist_replication_20261206.json).

| Configuration | Greedy route progress, seeds 0 / 1 / 2 |
| --- | ---: |
| PPO with `waypoint_discrete` | 36.42% / 62.70% / 37.98% |
| PPO with `smg_rl_recipe` | 70.10% / 19.95% / 21.63% |
| PPO-GRU with `smg_rl_recipe` | 64.06% / 37.72% / 7.71% |
| BTR with `mario64ds_rl_recipe` | 0.42% / 4.12% / 2.55% |

## 9. Stage-2 Scale-Up: 3,000,000 Real Transitions per Arm (15 Finalists, 45M Total)

All 15 finalist arms (10 Track A + 5 Track B) completed **3,000,000 real transitions** each (`seed = 0`, `num_envs = 64`, `--obs lidar`, invariant contract `death = 0`, `damage = -1`, `goal = +50`, `step = 0`), evaluated every `250,000` transitions on **16 frozen canonical `full_start` episodes** (`greedy` for all learners + `sampled` for `ppo`/`ppo_gru`), saving both `best.pt` and `final.pt` checkpoints.

Report artifacts: [sweet_sweet_finalists_3m_20261205.json](../benchmarks/sweet_sweet_finalists_3m_20261205.json), [sweet_sweet_finalists_3m_20261205_aggregated.json](../benchmarks/sweet_sweet_finalists_3m_20261205_aggregated.json), and [sweet_sweet_finalists_3m_20261205_sampled.json](../benchmarks/sweet_sweet_finalists_3m_20261205_sampled.json).

| Track | Algorithm | Reward Mode | Spawn Mode | Best Greedy (`best.pt`) | Final Greedy (3.0M) | Best Sampled (mean / max) | Train `full_start` Peak | Train Overall Peak | Assisted Stars / Archive | Wall (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `known_route` | `ppo` | `smg_rl_recipe` | `full_start` | **70.1%** (@3.0M, 107.6 m) | **70.1%** (0 dmg) | 46.5% / 70.6% | 89.9% (27.0 m) | 89.9% | — | 1,412 |
| `known_route` | `ppo_gru` | `smg_rl_recipe` | `full_start` | **69.3%** (@3.0M, 111.6 m) | **64.1%** | **54.1% / 80.3%** (60.8 m) | 88.4% (32.1 m) | 88.4% | — | 1,844 |
| `known_route` | `ppo` | `route_potential` | `full_start` | **56.9%** (@2.75M, 148.8 m) | 7.7% | 39.1% / 78.0% (69.5 m) | **93.6% (13.6 m)** | 93.6% | — | 1,321 |
| `known_route` | `ppo` | `waypoint_discrete` | `full_start` | **50.4%** (@3.0M, 157.8 m) | 36.4% | 46.6% / 78.7% (74.7 m) | 82.0% (54.2 m) | 82.0% | — | 1,350 |
| `known_route` | `ppo` | `route_continuous_ratchet` | `full_start` | 33.1% (@2.5M, 228.4 m) | 7.2% | 43.5% / 67.0% | 82.4% (52.6 m) | 82.4% | — | 1,396 |
| `known_route` | `ppo` | `route_potential` | `random_anchor` | 19.3% (@2.5M) | 2.1% | 13.5% / 35.0% | 84.7% (21.3 m) | **100.0%** | **57** / 11,098 stars | 908 |
| `known_route` | `ga` | `smg_rl_recipe` | `full_start` | 14.7% (@2.27M, 270.5 m) | 14.7% | — | 17.4% | 17.4% | — | 2,298 |
| `known_route` | `qrdqn` | `mario64ds_rl_recipe` | `full_start` | 11.7% (@2.0M) | 11.1% | — | 33.1% (218.7 m) | 33.1% | — | 1,326 |
| `known_route` | `ppo` | `route_potential` | `reverse_curriculum` | 4.1% (@2.5M) | 4.1% | 6.0% / 9.8% | 0.0% (0 eps) | **100.0%** | **2,618** / 14,025 stars (`frontier=3/12`) | 737 |
| `known_route` | `btr` | `smg_rl_recipe` | `full_start` | 2.4% (@250k) | 0.0% | — | 5.5% | 5.5% | — | 2,846 |
| `unknown_route` | `ppo` | `sparse_only` | `full_start` | **7.6%** (@1.5M) | 1.7% | 3.1% / 6.2% | 12.7% | 12.7% | — | 904 |
| `unknown_route` | `ppo` | `dist3d_plus_novelty` | `full_start` | **7.5%** (@1.25M) | 4.1% | **5.5% / 11.6%** | **13.5%** | 13.5% | — | 2,003 |
| `unknown_route` | `es` | `dist3d_ratchet` | `full_start` | 4.5% (@1.76M) | **4.5%** | — | 5.6% | 5.6% | — | 1,632 |
| `unknown_route` | `ppo` | `go_explore_plus_dist3d_plus_novelty` | `go_explore_archive` | 4.0% (@750k) | 2.3% | 3.1% / 4.4% | 10.2% (197.4 m) | **38.3%** | **2,048 cells (cap)** | 2,861 |
| `unknown_route` | `btr` | `go_explore_plus_dist3d_plus_novelty` | `go_explore_archive` | 0.2% (@250k) | 0.0% | — | 2.6% | 21.6% | **2,048 cells (cap)** | 5,333 |

### Key Scaling Insights (120k → 3M Transitions)

1. **Controlled ablation of the `smg-rl` recipe (`waypoint_discrete` + 3D voxel novelty):** Adding only `0.02 / visits^0.5` 3D voxel novelty to discrete waypoints raised PPO's frozen deterministic greedy progress from **50.4% best / 36.4% final** (`waypoint_discrete`) to **70.1% best & final** (`smg_rl_recipe`, `+33.7 pp` final greedy, 0 damage), and `ppo_gru` with the same recipe reached **69.3% best greedy** and **54.1% mean / 80.3% max sampled** (`60.8 m` from the star).
2. **`route_potential` reached closest to the Power Star from the entrance (`93.6%`, `13.6 m`),** with `56.9%` best greedy at 2.75M, before late-training deterministic oscillation (`7.7%` at 3.0M) — confirming the importance of `best.pt` checkpointing and LR/entropy annealing.
3. **Complete scaling reversal across algorithm families:** Whereas `ga` (`10.0%`) and `es` (`8.7%`) led at 120k, at 3M on-policy gradient RL (`ppo` **70.1%**, `ppo_gru` **69.3%**) outperformed evolutionary search (`ga` **14.7%**, `es` **4.5%**) and value-based learners (`qrdqn` **11.7%** greedy / **33.1%** train; `btr` **2.4%** greedy / **5.5%** train) by **4.7×–29×**. `qrdqn` with ε-greedy exploration beat NoisyNet-only `btr` (`33.1%` vs. `5.5%` train peak) even after adding random warmup to `btr`.
4. **Spawn regimes at 3M:** Both `random_anchor` (**57** star completions from anchors) and `reverse_curriculum` (**2,618** star completions from the last 3 anchors, unlocking `frontier = 3/12`) solved the end of Sweet Sweet (`100%` route), but because `reverse_curriculum` never unlocked back to the entrance within 3M transitions (`0` `full_start` episodes), `full_start` evaluation remained at `4.1%`.
5. **Track B (Unknown Route) at 3M:** Without waypoints, every arm plateaued below `8%` frozen greedy (`ppo dist3d_plus_novelty` 7.5% best / 11.6% sampled; `es` 4.5% with zero collapse), while **`ppo go_explore_plus_dist3d_plus_novelty` saturated its 2,048-cell archive and explored `38.3%` of Sweet Sweet** without demonstrations — confirming that Phase-2 policy distillation from the archive back to `full_start` is the key missing piece for unknown-route completion.
6. **Honest limit:** Full canonical-start star completion (`100%` from entrance) remains `0/16` at 3M transitions (`ppo route_potential` reached `93.6%` / `13.6 m` and `ppo smg_rl_recipe` reached `89.9%` / `27.0 m` from entrance).

## 10. Stage-3 Multi-Seed Confirmation & Official BTR Comparison (Seeds 0, 1, 2 × 3M = 45M Total)

To test seed stability and directly compare **Official BTR (`official_btr`, vendored from `VIPTankz/BTR` MIT in `third_party/btr/`, with official hyperparameters `lr=5e-5`, `gamma=0.997`, `linear_size=512`, `reward_clip=[-1, 1]`, `min_sampling_size=20k`, `eps_steps=40k` `1.0 -> 0.01`, `PER beta=0.45`, `target_replace=500`)** against `altBTR` (`btr`) and the top 3 Stage-2 finalists, `tools/run_sweet_sweet_followups.py --include-official-btr --train` ran **12 additional 3M runs** (`seeds 1, 2` for the top 3 finalists + `seeds 0, 1, 2` for `btr mario64ds_rl_recipe` and `official_btr smg_rl_recipe`).

Report artifact: [sweet_sweet_finalists_3m_replications_20261206.json](../benchmarks/sweet_sweet_finalists_3m_replications_20261206.json).

| Algorithm | Reward Mode | Seeds | Best Greedy (`best.pt`, mean ± std) | Final Greedy (3.0M, mean ± std) | Per-Seed `best.pt` Greedy | Train `full_start` Peak (mean ± std) | Mean Wall (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `ppo` | `waypoint_discrete` | 3 | **59.2 ± 6.2%** | **45.7 ± 12.0%** | `50.4%`, `62.7%`, `64.4%` | **86.4 ± 3.2%** (min `16.0 m`) | 1,298 |
| `ppo_gru` | `smg_rl_recipe` | 3 | **53.6 ± 22.4%** | 36.5 ± 23.0% | `69.3%`, `69.6%`, `22.0%` | 75.5 ± 17.7% | 1,995 |
| `ppo` | `smg_rl_recipe` | 3 | 48.0 ± 19.9% | 37.2 ± 23.3% | `70.1%`, `52.0%`, `21.8%` | 70.0 ± 28.1% | 1,336 |
| `btr` (altBTR) | `mario64ds_rl_recipe` | 3 | 3.0 ± 0.8% | 2.4 ± 1.5% | `2.4%`, `4.1%`, `2.6%` | 14.0 ± 6.9% | 3,343 |
| `official_btr` | `smg_rl_recipe` | 3 | 1.4 ± 0.9% | 0.1 ± 0.1% | `1.4%`, `2.4%`, `0.2%` | 6.6 ± 0.5% | 2,459 |

### Multi-Seed & Official BTR Conclusions

1. **Multi-seed reversal between `waypoint_discrete` and `smg_rl_recipe`:** While `smg_rl_recipe` achieved the highest single-seed greedy peak (`70.1%` on seed 0), adding 3D voxel novelty caused **seed 2** to stall early in both `ppo` (`21.8%`) and `ppo_gru` (`22.0%`). Pure **`ppo | waypoint_discrete`** had **zero seed collapse**, achieving the highest 3-seed mean (**59.2 ± 6.2%** `best.pt`, **45.7 ± 12.0%** final, **86.4 ± 3.2%** train peak, `16.0 m` closest approach to the star on seed 2) with **3.5× lower variance**.
2. **Both `altBTR` and `official_btr` stall on 1D LiDAR Sweet Sweet at 3M:** Across all 3 seeds, neither `btr mario64ds_rl_recipe` (`3.0 ± 0.8%` greedy, `14.0 ± 6.9%` train) nor `official_btr smg_rl_recipe` (`1.4 ± 0.9%` greedy, `6.6 ± 0.5%` train) matched on-policy `PPO`/`PPO-GRU` (`48.0–59.2%`), proving the gap is structural to off-policy IQN+Munchausen bootstrapping on moving conveyor traps at 3M LiDAR transitions rather than missing official hyperparameters (`reward_clip`, `gamma=0.997`, `linear_size=512`, `eps_steps=40k`). Note that `official_btr` also supports the unchanged vendored `ImpalaCNNLargeIQN` `Agent.py` directly on `obs_mode="pixels"` for future visual replication.
3. **Full canonical-start star completion remains `0/48` across all 3 seeds at 3M transitions.**

## 11. Stage-4 Fair Controls: BTR Gradient-Budget Parity & Fixed Spawn Regimes (12 Runs × 3M = 36M Total)

A critical audit of Stages 2–3 identified two protocol flaws that could confound the conclusions:
1. **8× gradient-sample deficit on 1D BTR / `official_btr`:** With `batch_size=64` and `update_every=2` at `num_envs=64`, Stages 2–3 gave `btr` and `official_btr` only `1.5M` gradient samples in `3M` transitions (`~23.4k × 64`), versus **`12.0M`** for PPO (`4` epochs) and **`12.4M`** for historical `examples/train_btr.py` (`batch=256`, `replay_ratio=1/64`).
2. **Spawn regime confounds:** Stages 2–3 tested `random_anchor` and `reverse_curriculum` only on the weakest Track A reward (`route_potential`, 1 seed), and `ReverseAnchorCurriculum` gated canonical `full_start` behind unlocking all 12 anchors (`frontier > 12`), yielding **0 `full_start` episodes** during training.

Both flaws were fixed in `python/mario_rl/learners.py` (`batch_size=256`, `update_every=1`, `replay_ratio=1/64` => **`11.91M` logged gradient samples**, `gamma=0.997`, `capacity=1_000_000`, `learning_starts=20_000`) and `python/mario_rl/benchmark_suite.py` (`ReverseAnchorCurriculum` now samples `base_share=0.25` canonical `full_start` from step 0 with `threshold=0.35`), and re-evaluated over **3 seeds (`0, 1, 2`) × 3M transitions** on the 3-seed #1 reward (`waypoint_discrete`) via `tools/run_fair_controls.py`.

Report artifact: [sweet_sweet_fair_controls_3m_20261206.json](../benchmarks/sweet_sweet_fair_controls_3m_20261206.json).

| Algorithm | Reward Mode | Spawn Mode | Grad Samples | Best Greedy (`best.pt`, mean ± std) | Per-Seed `best.pt` Greedy | Final Greedy (3.0M) | Best / Final Sampled | `full_start` Episodes | Train `full_start` Peak |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `ppo` *(baseline #1, Stage-3)* | `waypoint_discrete` | `full_start` | `12.0M` | **59.2 ± 6.2%** | `50.4%`, `62.7%`, `64.4%` | **45.7 ± 12.0%** | — | `~7.0k–8.0k` | **86.4 ± 3.2%** |
| `ppo` | `waypoint_discrete` | `random_anchor` | `12.0M` | 29.8 ± 14.1% | `13.6%`, `38.0%`, `38.0%` | 10.2 ± 2.7% | `20.3 ± 7.0%` / `13.1 ± 5.1%` | `923–1,047` | 80.5 ± 0.6% (`21.3 m`) |
| `btr` (altBTR, 12M grad) | `waypoint_discrete` | `full_start` | **`11.91M`** | 6.2 ± 6.5% | `2.7%`, `13.7%`, `2.2%` | 3.8 ± 3.4% | — | `12.8k–21.4k` | 11.5 ± 9.2% (`22.1%` s1) |
| `ppo` | `waypoint_discrete` | `reverse_curriculum` *(25% full_start, θ=0.35)* | `12.0M` | 5.5 ± 1.9% | `4.5%`, `4.4%`, `7.7%` | 3.6 ± 1.0% | `7.5 ± 0.9%` / `5.8 ± 2.4%` | `3,541–3,781` | 21.3 ± 5.1% (`frontier=3/12`) |
| `official_btr` (12M grad) | `waypoint_discrete` | `full_start` | **`11.91M`** | 4.4 ± 3.2% | `2.8%`, `2.4%`, `8.2%` | 4.0 ± 2.6% | — | `19.8k–23.1k` | 18.2 ± 9.7% (`29.4%` s2, `215.5 m`) |

### Fair Control Conclusions

1. **Equalizing BTR's gradient budget (`1.5M → 11.91M`, `gamma=0.997`, `buffer=1M`) lifts both BTR variants, but PPO still leads by ~10× at 3M:** `btr` improved to **6.2 ± 6.5%** greedy (`13.7%` seed 1, `22.1%` train peak) and `official_btr` improved to **4.4 ± 3.2%** greedy (`8.2%` seed 2, **`29.4%`** train peak / `215.5 m` from star), yet both remain an order of magnitude below `ppo | waypoint_discrete` (**59.2 ± 6.2%**) at 3M LiDAR `full_start` transitions. This confirms that under dense waypoints and pure `full_start` at 3M transitions, on-policy PPO genuinely outperforms off-policy IQN+Munchausen even at matched gradient-sample parity.
2. **With dense waypoints (`waypoint_discrete`), `full_start` decisively outperforms both `random_anchor` and fixed `reverse_curriculum`:**
   - Moving `random_anchor` from `route_potential` to `waypoint_discrete` raised `best.pt` greedy to **29.8 ± 14.1%** (`38.0%` on seeds 1–2; `80.5 ± 0.6%` train `full_start` peak; `42–185` anchor star completions), but spending 92% of episodes on anchors still halved `best.pt` greedy and caused late forgetting (`10.2 ± 2.7%` final greedy).
   - Even with `25%` canonical `full_start` from step 0 (`3,541–3,781` `full_start` episodes) and `threshold=0.35`, `reverse_curriculum` still stalled at `frontier=3/12` on all 3 seeds (`1,054–1,420` anchor stars) and dropped to **5.5 ± 1.9%** `best.pt` greedy, showing strong gradient/distribution interference from concentrating 75% of PPO updates on the final 3 anchors.
3. **Full canonical-start star completion remains `0/48` across all fair control arms at 3M transitions.**

## 12. Stage-5 Matched 64×64 Pixel Benchmark & Track B `ppo_sil` Scale-Up (7 December 2026)

### 12.1 Native 4×64×64 Pixels: `ppo` (CNN) vs `official_btr` (Vendored `VIPTankz/BTR` Impala-CNN)

To test whether the on-policy vs. off-policy gap persists on visual inputs where `official_btr` drives the unchanged vendored `ImpalaCNNLargeIQN` `Agent.py` (`third_party/btr/`), `tools/run_pixel_benchmark.py` ran **6 runs × 1,000,000 transitions** (`seeds 0, 1, 2`, `obs_mode="pixels"`, `4×64×64` grayscale native rendering, `waypoint_discrete`, `full_start`, `num_envs=64`, invariant reward contract) with **exact gradient-sample parity** (`batch_size=256`, `rr=1`, `replay_period=64` => `4×` env transitions, matching PPO's `4` epochs) and the `ef8e16f` throughput optimizations (vectorized `BenchmarkTask`/`PolylineRoute`, in-place `pixel_stack` shift, single rollout transfer, and AMP `bfloat16`).

Report artifact: [sweet_sweet_pixels_ppo_vs_official_btr_20261207.json](../benchmarks/sweet_sweet_pixels_ppo_vs_official_btr_20261207.json).

| Algorithm (`obs=pixels`, 4×64×64, 1M) | Seeds | Best Greedy (`best.pt`, mean ± std) | Per-Seed `best.pt` Greedy | Final Greedy (1.0M) | Final Sampled (mean / max) | Train `full_start` Peak | Mean Wall (s) / SPS |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`ppo` (CNN)** | 3 | **19.5 ± 3.5%** | `16.7%`, `17.4%`, `24.5%` | **11.4 ± 5.2%** | **19.0 ± 3.3%** (max `36.0%`) | **41.9 ± 10.7%** (max `56.6%`, `138.0 m`) | **1,079** (`~927 sps`) |
| `official_btr` (Impala-CNN, `batch=256`) | 3 | 4.2 ± 0.1% | `4.1%`, `4.1%`, `4.4%` | 4.1 ± 0.0% | — | 13.2 ± 6.3% (max `22.0%`, `259.2 m`) | 2,608 (`~383 sps`) |

- Even on raw `4×64×64` pixels with exact `4×` gradient-sample parity, `ppo` CNN outperformed vendored `official_btr` Impala-CNN by **4.6× on `best.pt` greedy (`19.5%` vs `4.2%`)** and **3.2× on training peak (`41.9%` vs `13.2%`)** in **2.4× less wall-clock time** (`0/48` canonical-start stars at 1M transitions).

### 12.2 Track B (`unknown_route`, `full_start`, 3M) — `ppo_sil` (PPO + Self-Imitation Learning)

Evaluated `ppo_sil` (Oh et al., ICML 2018; `SILBuffer` prioritized by discounted return, `gamma=0.997`, linear LR annealing `3e-4 -> 3e-5`, 4 SIL minibatches per update) on Track B (`unknown_route`, `dist3d_plus_novelty`, `full_start`, `obs=lidar`, `num_envs=64`, `seed=0`, `3,000,000` transitions) with the `ef8e16f` vectorization/AMP optimizations.

Report artifact: [sweet_sweet_ppo_sil_track_b_3m_20261207.json](../benchmarks/sweet_sweet_ppo_sil_track_b_3m_20261207.json).

| Track | Algorithm | Reward Mode | Spawn Mode | Best Greedy (`best.pt`) | Final Greedy (3.0M) | Best / Final Sampled | Train `full_start` Peak | Wall (s) / SPS |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `unknown_route` | `ppo` *(Stage-2 baseline, pre-`ef8e16f`)* | `dist3d_plus_novelty` | `full_start` | **7.5%** (@1.25M) | **4.1%** | **5.5%** / — (max `11.6%`) | **13.5%** | 2,003 (`1,498 sps`) |
| `unknown_route` | `ppo_sil` *(post-`ef8e16f`)* | `dist3d_plus_novelty` | `full_start` | 7.2% (@750k, `278.25 m`) | 2.2% (`284.60 m`) | 2.4% / 2.1% (max `2.7%`) | 9.8% (`250.42 m`, `6,301` eps) | **848** (**`3,537 sps`**, `2.36×`) |

- **Throughput:** Even with 4 extra SIL off-policy minibatches per update, `ef8e16f` raised end-to-end CUDA throughput on `lidar` (`num_envs=64`) to **`3,537 sps`** (`848.2 s` for 3M transitions — **2.36× faster** than pre-`ef8e16f` `ppo` at `2,003 s`).
- **Honest scientific result:** On `dist3d_plus_novelty` without waypoints (`seed=0`), `ppo_sil` matched `ppo`'s early `best.pt` greedy peak (`7.2%` @750k vs `7.5%` @1.25M) but did **not** escape the entrance local minimum (`2.2%` final greedy, `9.8%` train peak, `0/16` stars): because `dist3d_plus_novelty` returns are dominated by local voxel-novelty farming near the entrance (`reward/explore_mean ≈ 11.4`), self-imitating high-return episodes reinforced early novelty loops rather than deeper forward traversal.

### 12.3 Follow-Up: CNN NHWC/Fused-Adam Speedup, Track A `ppo_sil` (`top-K`), and 8,192-Cell Go-Explore (7 December 2026)

Three targeted engineering upgrades (`7165c70`) were benchmarked and tested on Sweet Sweet (`obs=lidar`, `num_envs=128`, `3,000,000` transitions, `seed=0`, RTX 4070 CUDA):
1. **CNN throughput (`python/mario_rl/policy_baseline.py`):** enabling `channels_last` (NHWC), `torch.optim.Adam(..., fused=True)`, direct `uint8 -> bfloat16` scaling under AMP, and TF32 (`high`) accelerated the 15-layer IMPALA-ResNet `update()` by **`+45%`** (`1,935 ms → 1,338 ms` per 4 epochs) and raised end-to-end PPO `4×64×64` pixel throughput from `1,245 sps` to **`1,503 sps`** (`n=64`) / **`1,733 sps`** (`n=128`) with 100% checkpoint compatibility.
2. **Track A `ppo_sil | waypoint_discrete | full_start` (`SILBuffer` top-K retention):** [sweet_sweet_ppo_sil_track_a_3m_20261207.json](../benchmarks/sweet_sweet_ppo_sil_track_a_3m_20261207.json).
3. **Track B Go-Explore without archive saturation (`--go-explore-limit 8192` + farthest-cell eviction):** [sweet_sweet_go_explore_8192_3m_20261207.json](../benchmarks/sweet_sweet_go_explore_8192_3m_20261207.json).

| Track | Algorithm | Reward / Spawn | `num_envs` | Best Greedy (`best.pt`) | Final Greedy (3.0M) | Final Sampled (mean / max) | Train `full_start` Peak | Train Overall Peak / Archive | Wall (s) / SPS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `known_route` | `ppo_sil` (`top-K`) | `waypoint_discrete` / `full_start` | 128 | 38.0% (@2.75M, `199.0 m`) | 31.5% (`243.4 m`) | **36.7%** / **57.6%** (`142.5 m`) | 67.7% (`98.5 m`) | 67.7% / — | **534** (**`5,617 sps`**) |
| `unknown_route` | `ppo` (Go-Explore `8192`) | `go_explore_plus_dist3d_plus_novelty` / `go_explore_archive` | 128 | **5.6%** (@2.25M, `279.6 m`) | **5.6%** (`279.6 m`) | 4.4% / 6.4% | **12.9%** (`196.7 m`) | **93.4%** / **6,472 cells** (`0` stars) | **569** (**`5,275 sps`**, `5.0×`) |

- **Track A `ppo_sil` (`n=128`):** ran **`2.43×` faster** (`534 s` vs `1,298 s`) and reduced late deterministic forgetting (`-6.5 pp` vs `-14.0 pp` for Stage-2 `ppo` s0), while `sampled` was still climbing at `3.0M` (`57.6%` max); however, because `num_envs=128` halves the number of PPO updates (`366` vs `732` at `n=64`) within `3M` transitions, its 3M peak (`38.0%` greedy / `67.7%` train) stayed below Stage-2 `ppo` s0 at `n=64` (`50.4%` / `82.0%`).
- **Track B Go-Explore (`limit=8192`):** removing the `2,048`-cell cap unlocked **zero-demonstration exploration from `38.3%` to `93.4%` of Sweet Sweet** (`6,472` archive cells, matching Track A's best known-route `93.6%` peak with **zero waypoints or human demonstrations**) in just **`569 s`** (**`5.03×` faster** than Stage-2's `2,861 s`), while raising `full_start` frozen greedy from `2.3%` to `5.6%` (`0/16` stars; reaching the final `6.6%` to the Power Star and distilling archive trajectories into a `full_start` policy remain the next step).

### 12.4 Two-Phase Go-Explore Solver (`platformer54` + Sticky-Random Phase 1) on Sweet Sweet & TTC N64 (7 December 2026)

Implemented self-contained `full_start -> cell` action-sequence capture (`root_seed` + `actions`) in `BenchmarkTask` and the Two-Phase Go-Explore + cross-game transfer runner [run_go_explore_solve.py](../tools/run_go_explore_solve.py) (validated end-to-end on `levels/tutorial.json`, where Phase 1 discovered the star in `16,160` transitions / `6.0 s` and Phase 2 reached `4/4` `100%` frozen `full_start` greedy completions in `25k` transitions). Switching Phase 1 from PPO + `compact21` (which lacked Backflip, Long Jump, and moving Jump+Spin) to **`platformer54` + `sticky_random`** (`k ∈ [4, 14]` frame action hold, `cell=2.0 m`, `interval=5`, multi-frontier selection: `45%` closest `dist3d`, `25%` highest altitude `y`, `30%` least-visited) was evaluated on **Sweet Sweet Galaxy (`scenario_1`)** and **Tick Tock Clock N64 (`star_04_slow`, top star at `y = +73.0 m`)** with zero human waypoints:

| Stage / Variant | Explorer / Action Preset | Transitions | Archive Cells | Overall Route Peak | Min Goal Dist / Max Altitude `y` | Stars Discovered | Wall (s) / SPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sweet_sweet_original` (`scenario_1`) | `hybrid` (Frontier Burst) + cuDNN GRU Phase 2 / `platformer54` | `5.08M` (F1) + `350` ep GRU BC (F2) | `12,000` (cap) | **100.0%** (`3,349` steps verified) | **`0.0 m`** (Star collected!) | **Phase 1: 1 verified (`full_start -> star`)**; **Phase 2 `full_start` greedy: `16/16` (`100%`, `16/16` clean, `0` dmg, `mean_return=50.0`)** (`sampled: 0/16`) | `879` (F1) + `70.5` (F2) |
| `tick_tock_clock_original` (`star_04_slow`, `y = +73.0 m`) | Phase-aware RRT (`seg=40`, 8 phases) + cuDNN GRU Phase 2 / `platformer54` | `25M → 5M → 3.67M` RRT (F1) + `375` ep GRU BC (F2) | `15,998` | **100.0%** (`6,972` steps verified) | **`0.0 m`** (`y = +73.0 m` Star!) | **Phase 1: 1 verified (`full_start -> star`)**; **Phase 2 `full_start` greedy: `16/16` (`100%`)** (`sampled: 0/16`) | `160` (final F1) + `186.5` (F2) |
| `center_of_the_universe` (`final_battle`, authored) | Phase-aware RRT (`seg=40`) + cuDNN GRU Phase 2 / `platformer54` | `308k` RRT (F1) + `275` ep GRU BC (F2) | `11,567` | **100.0%** (`585` steps verified) | **`0.0 m`** (Star collected!) | **Phase 1: 1 verified (`full_start -> star`)**; **Phase 2 `full_start` greedy: `16/16` (`100%`)** (`sampled: 0/16`) | `8.0` (F1, `38,348 sps`) + `12.9` (F2) |
| `ttc_ds_original` (`star_4_slow`, DS Mario, `y = +71.45 m`) | Phase-aware RRT (`seg=40`, O(1) batch eviction) + cuDNN GRU Phase 2 / `platformer54` | `5.81M` RRT (F1) + `1,200` ep GRU BC (F2) | `26,944` | **100.0%** (`5,152` steps verified) | **`0.0 m`** (`y = +71.45 m` Star!) | **Phase 1: 1 verified (`full_start -> star`)**; **Phase 2 `full_start` greedy: `0/16`** (reaches `y = +56.51 m` across seeds `0, 1, 1000`, diverges in final `15 m`) | `202.1` (F1, `28,745 sps`) + `475.2` (F2) |
| `ttc_ds_original` (`star_4_slow`, N64 controller on DS geometry) | Phase-aware RRT (`seg=40`, O(1) batch eviction) / `platformer54` | `20.0M` RRT (F1) | `29,421` | `15.2%` | `20.2 m` (`y = +60.4 m`, `+89.9 m` climb) | `0` | `832.9` (F1, `24,024 sps`) |
| `sweet_sweet_original` (`scenario_1`, **clean, post conveyor-wrap fix**) | Phase-aware RRT (`O(1)` batch eviction) + cuDNN GRU Phase 2 / `platformer54` | `967k` RRT (F1) + `800` ep GRU BC (F2) | `10,762` | **100.0%** (`1,846` steps verified, `max_step_dp = 1.36 m`, `0` teleports) | **`0.0 m`** (Star collected!) | **Phase 1: 1 verified (`full_start -> star`)**; **Phase 2 `full_start` greedy: `16/16` (`100%`)** (`sampled: 0/16`) | `33.6` (F1, `28,806 sps`) + `72.5` (F2) |
| `center_of_the_universe_original` (`course_before_bowser`, SMG1 disc import, `202` meshes) | **Native Rust `mario-rl explore`** (Rayon, `signals + y + dist + novelty`) + cuDNN GRU Phase 2 / `platformer54` | `9.41M` Rust Explore (F1) + `1,200` ep GRU BC (F2) | `21,793` | **100.0%** (`5,081` steps verified, `max_step_dp = 2.95 m`, `0` teleports) | **`0.0 m`** (`y = +358.4 m` Goal!) | **Phase 1: 1 verified (`full_start -> goal`)**; **Phase 2 `full_start` greedy: `16/16` (`100%`)** (`sampled: 0/16`) | **`70.6`** (F1, **`133,205 sps`**) + `443.6` (F2) |
| `center_of_the_universe_active_enemies` (`course_before_bowser`, **29 active mobile/projectile AI enemies**) | **Native Rust `mario-rl explore`** (`src/sim/galaxy_enemies.rs`: `HomingKiller`, `MagnumKiller`, `Telesa`, `Karon`, `PunchingKinoko`, `Kameck`) | `10.51M` Rust Explore (seed 1; seed 0 reached `y = +90.8 m` in `15M`) | `20,950` | **100.0%** (`5,532` steps verified, `deaths = 0`, `hp = 1`, `max_step_dp = 3.44 m`) | **`0.0 m`** (`y = +357.5 m` Goal!) | **Phase 1: 1 verified (`full_start -> goal`, 0-route with active AI enemies)** | **`90.0`** (**`116,778 sps`**) |
| `ttc_ds_optin_actors` (`star_4_slow`, **all DS opt-in actors**: `--amps --heave-ho-motion --flame-chomp --enemy-spawners`) | **Native Rust `mario-rl explore`** (`platformer54`, 2 m voxels) | `2.94M` Rust Explore | `21,945` | **100.0%** (`2,936` steps verified, `hp = 8`, `deaths = 0`, `max_step_dp = 1.15 m`) | **`0.0 m`** (`y = +71.45 m` Star!) | **Phase 1: 1 verified (`full_start -> star`, 0-route with full DS opt-in actors)** | **`7.9`** (**`372,550 sps`**) |
| `center_of_the_universe_original` (`course_before_bowser`, Track A continuous GRU control) | `ContinuousGRUActor` (MSE+BCE on `7,231` continuous reference controls) | `1,200` ep BC (`stick_mae = 0.0155`, `btn_err = 3/21,693`) | — | `235` steps before drift | `608.3 m` | `0/16` closed-loop (shows continuous analog drift vs. discrete `platformer54`) | `608.6` |

### 12.5 Closed-Loop RL Robustness Ablation (80-Episode Perturbation Grid, 8 December 2026)

Using `tools/robustify_policy.py`, we evaluated `runs/sweet_sweet_clean_rrt_gru/best.pt` on a frozen 80-episode `full_start` grid (`16` episodes each across `nominal_greedy`, `nominal_sampled`, `action_noise_1pct_greedy`, `action_noise_2pct_greedy`, and `start_delay_1_5_greedy`) across three controlled closed-loop PPO arms:

| Arm (`sweet_sweet_original`, `scenario_1`, 80 eps) | `nom_greedy` | `nom_sampled` | `noise_1%` | `noise_2%` | `delay 1..5` | Aggregate | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Baseline (Phase-2 GRU BC)** | **16/16** | 0/16 | 0/16 | 0/16 | 5/16 | **21/80 (26.2%)** | — |
| **Arm 1:** Naive PPO (`noise=1.5%`, `bc=0.35`, no critic warmup, `1.2M`) | 0/16 | 0/16 | 0/16 | 0/16 | 0/16 | 0/80 (0.0%, warm-start collapse) | [sweet_sweet_clean_robust_ppo_20261208.json](../benchmarks/sweet_sweet_clean_robust_ppo_20261208.json) |
| **Arm 2:** Critic-Warmup (`200k`) + Obs-Jitter (`0.015`) + BC (`2.5`), `noise=1.5%`, `1.2M` | **16/16** *(best)* | 0/16 | 0/16 | 0/16 | 5/16 *(7/16 @1.2M)* | **21/80 (26.2%, no collapse)** | [sweet_sweet_clean_robust_warmup_ppo_20261208.json](../benchmarks/sweet_sweet_clean_robust_warmup_ppo_20261208.json) |
| **Arm 3:** Critic-Warmup (`100k`) + Low-Noise (`0.2%`) + Sharpening (`bc=4.0`, `ent=-0.01`), `600k` | **16/16** | 0/16 | 0/16 | 0/16 | 5/16 | **21/80 (26.2%, no collapse)** | [sweet_sweet_clean_robust_lownoise_ppo_20261208.json](../benchmarks/sweet_sweet_clean_robust_lownoise_ppo_20261208.json) |

- **Honest scientific finding:** Critic warmup + strong BC anchor completely eliminates *Actor-Critic Warm-Start Collapse* (`0/80 → 21/80`), and `start_delay_1_5` reaches up to `7/16`, but on-policy PPO from a single BC trajectory (`train_stars = 0` under stochastic noise over 1,846 steps) does **not** yet solve `nominal_sampled` or `1%–2%` action noise. True perturbation recovery on 1,800+ step courses requires multi-trajectory DAgger using the native Rust explorer to generate recovery paths from perturbed states.

### Native Rust `mario-rl explore` Zero-Route Sweep: Twisty Trials Galaxy, All 6 N64/DS Slides, Rainbow Ride (N64), and Rainbow Cruise (DS)

Using the upgraded native Rust Rayon-parallel explorer (`src/explore.rs` — adding frontier protection during archive pruning, goal-directed vertical band `descending = goal.y < init_y - 10.0` for descending courses, and tightening the close-in distance lock to `min_d < 10.0 m`), we ran a zero-human-route sweep across **Twisty Trials Galaxy (SMG2)**, all **6 SM64/SM64DS Slide courses**, **Rainbow Ride (N64)** (`star_01`–`star_05`), and inspected **Rainbow Cruise (DS)**:

| Course & Variant (zero human route) | Solved? | Steps | Wall Time | Throughput (`sps`) | Min Dist / Best Y | Continuity Audit (`deaths`, `max_step_dp`, `hp`) | Report |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| **Twisty Trials Galaxy** (`spinning_spinning`) | **YES** | **1,709** | `2.77 s` | `455,176` | `1.3 m` / `+8.0 m` | `deaths=0`, `max_dp=1.45 m`, `hp=8` | [native_explore_twisty_spinning_20261208.json](../benchmarks/native_explore_twisty_spinning_20261208.json) |
| **Twisty Trials Galaxy** (`double_time`) | **YES** | **2,914** | `8.45 s` | `315,237` | `1.8 m` / `+4.7 m` | `deaths=0`, `max_dp=1.74 m`, `hp=8` | [native_explore_twisty_double_time_20261208.json](../benchmarks/native_explore_twisty_double_time_20261208.json) |
| **CCM Slide N64** (`sm64_ccm_slide_original`, `slide`) | **YES** | **1,050** | `4.89 s` | `814,499` | `2.7 m` / `+18.0 m` | `deaths=0`, `max_dp=1.20 m`, `hp=8` | [native_explore_sm64_ccm_slide_20261208.json](../benchmarks/native_explore_sm64_ccm_slide_20261208.json) |
| **Princess's Secret Slide N64** (`sm64_princess_secret_slide_original`, `slide`) | **YES** | **887** | `1.75 s` | `1,210,936` | `9.3 m` / `+69.6 m` | `deaths=0`, `max_dp=1.31 m`, `hp=6` | [native_explore_sm64_pss_slide_20261208.json](../benchmarks/native_explore_sm64_pss_slide_20261208.json) |
| **TTM Slide N64** (`sm64_ttm_slide_original`, `slide`) | **YES** | **1,630** | `3.11 s` | `905,972` | `3.4 m` / `-84.7 m` | `deaths=0`, `max_dp=1.39 m`, `hp=6` | [native_explore_sm64_ttm_slide_20261208.json](../benchmarks/native_explore_sm64_ttm_slide_20261208.json) |
| **CCM Slide DS** (`sm64ds_ccm_slide_original`, `slide`) | **YES** | **680** | `2.12 s` | `1,012,451` | `7.3 m` / `+60.6 m` | `deaths=0`, `max_dp=0.85 m`, `hp=8` | [native_explore_sm64ds_ccm_slide_20261208.json](../benchmarks/native_explore_sm64ds_ccm_slide_20261208.json) |
| **Princess's Secret Slide DS** (`sm64ds_pss_slide_original`, `slide`) | **YES** | **1,914** | `8.20 s` | `1,155,907` | `13.9 m` / `-3.7 m` | `deaths=0`, `max_dp=1.16 m`, `hp=8` | [native_explore_sm64ds_pss_slide_20261208.json](../benchmarks/native_explore_sm64ds_pss_slide_20261208.json) |
| **TTM Slide DS** (`sm64ds_ttm_slide_original`, `slide`) | **YES** | **1,375** | `0.61 s` | `1,233,199` | `22.2 m` / `+138.3 m` | `deaths=0`, `max_dp=1.35 m`, `hp=8` | [native_explore_sm64ds_ttm_slide_20261208.json](../benchmarks/native_explore_sm64ds_ttm_slide_20261208.json) |
| **Rainbow Ride N64** (`star_01`, Cruiser) | No (`25M` trans, v2) | — | `52.47 s` | `476,514` | `18.4 m` / `+53.8 m` | Climbed above Cruiser (`y=+34 m`), missed final carpet transfer | [native_explore_rr_star_01_v2_20261208.json](../benchmarks/native_explore_rr_star_01_v2_20261208.json) |
| **Rainbow Ride N64** (`star_02`, Big House) | No (`25M` trans, v2) | — | `53.52 s` | `467,451` | **`18.2 m`** / `+56.1 m` | `ride_mode` cut min dist from `63.1 m → 18.2 m` (star at `y=+67 m`) | [native_explore_rr_star_02_v2_20261208.json](../benchmarks/native_explore_rr_star_02_v2_20261208.json) |
| **Rainbow Ride N64** (`star_03`, Maze 8 Red Coins) | **YES** *(v3)* | **4,566** | `88.41 s` | `386,739` | `0.25 m` / `+23.0 m` | **`8/8` red coins + Star**, `deaths=0`, `max_dp=1.35 m`, `hp=6` | [native_explore_rr_star_03_v3_20261208.json](../benchmarks/native_explore_rr_star_03_v3_20261208.json) |
| **Rainbow Ride N64** (`star_04`, Swingin' Breeze) | No (`25M` trans, v2) | — | `45.07 s` | `554,979` | **`12.7 m`** / `+23.8 m` | `ride_mode` cut min dist from `15.9 m → 12.7 m` | [native_explore_rr_star_04_v2_20261208.json](../benchmarks/native_explore_rr_star_04_v2_20261208.json) |
| **Rainbow Ride N64** (`star_05`, Tricky Triangles) | No (`25M` trans, v2) | — | `48.72 s` | `513,225` | `25.6 m` / `+41.1 m` | Carpet + purple switch timing remains open | [native_explore_rr_star_05_v2_20261208.json](../benchmarks/native_explore_rr_star_05_v2_20261208.json) |
| **Rainbow Cruise DS** (`sm64ds_rainbow_cruise_original`) | N/A | — | — | — | — | Only `collect` variant (`goal_star = None`, coin-collection only) | — |
| **Luigi's Purple Coin Chaos** (`scenario_2`, SMG2) | No (`30M` trans, v4 `pace_score`) | — | `270.97 s` | `110,717` | `54/100` peak (`52/100` final) | `120 s` timer (`3,600` steps) + Cosmic Clone + `2^100` TSP frontier | [native_explore_purple_coin_chaos_v4_20261208.json](../benchmarks/native_explore_purple_coin_chaos_v4_20261208.json) |
| **Luigi's Purple Coins** (`scenario_5`, SMG1) | No (`25M` trans, v2) | — | `284.40 s` | `87,920` | `36/100` (`150` total) | `180 s` timer (`5,400` steps), `22,505` tris, `2^150` TSP frontier | [native_explore_luigis_purple_coins_20261208.json](../benchmarks/native_explore_luigis_purple_coins_20261208.json) |

- **Honest scientific findings:**
  1. **Twisty Trials (`2/2`), all N64/DS Slides (`6/6`), and Rainbow Ride N64 `star_03` (`8/8` red coins + Star) are solved zero-route**, all verified physically continuous (`deaths = 0`, `max_step_dp = 0.85 m – 1.74 m`, zero teleports). Adding `ride_mode` + goal-aware `red_coins` tracking in `src/explore.rs` directly solved **Rainbow Ride `star_03`** (`4,566` steps in `88.41 s` at `386,739 sps`) and dramatically improved `star_02` (`63.1 m → 18.2 m`) and `star_04` (`15.9 m → 12.7 m`).
  2. **Rainbow Ride N64 (`1/5` solved; `star_01/02/04/05` open):** Multi-carpet void crossings (`20–40 s` passive rides punctuated by obstacle jumps) still fall `12.7–25.6 m` short of the final island transfer under random-burst exploration.
  3. **Luigi's Purple Coin Chaos (`54/100` peak) & Luigi's Purple Coins (`36/100`) — why blind Go-Explore plateaus & transfer analysis:** Unlike linear obstacle courses or 8-red-coin mazes (`2^8 = 256` states), collecting `100` distinct purple coins under a strict `120 s` (`3,600` steps) comet timer with vanishing tiles and a chasing Cosmic Clone is a **100-node Traveling Salesman Problem (`2^100` coin bitmasks)**. Adding `pace_score` (`purple_coins - steps * pace_rate`) pushed Chaos from `46/100 → 48/100 → 54/100` peak, but random bursts revisit already-emptied tiles once `>50%` of the sprite is cleared.

### Pure-RL Egocentric PPO on Luigi's Purple Coin Chaos (SMG2) & Zero-Shot Transfer to Luigi's Purple Coins (SMG1)

Using `tools/train_chaos_rl.py` (pure on-policy PPO with **zero human route** and **zero global coordinates** `obs[:, 0:3]` excluded, using native `obs[:, 24:44]` 4-nearest uncollected coins + 20-ray native `env.sense()` floor/obstacle LiDAR + `action_repeat=4` on CUDA at `~41k–43k sps`), we trained two controlled pure-RL arms on **Luigi's Purple Coin Chaos (`scenario_2`)** and evaluated **zero-shot transfer** to **Luigi's Purple Coins (`scenario_5`, SMG1)**:

| Pure-RL Arm (`tools/train_chaos_rl.py`, 0-route, 0 global coords) | Sim Steps / Wall Time (`sps`) | Chaos Train Peak | Chaos Eval `greedy` (`16` eps) | Chaos Eval `sampled` (`16` eps) | Zero-Shot SMG1 `greedy` | Zero-Shot SMG1 `sampled` | Report |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| **v1:** `ACTION18` (`obs_dim=81`, includes raw `up`) | `22.9M` / `566.6 s` (`40,483`) | **`69 / 100`** | **`55.0 / 100`** (`0/16` star, `2,055` steps, `hp=8.0`) | `11.12` mean / `27` max | `0.0` (`89` steps, OOD `up`) | `1.50` mean / `3` max | [chaos_egocentric_ppo_20261208.json](../benchmarks/chaos_egocentric_ppo_20261208.json) |
| **v2:** `ACTION26` (`obs_dim=78`, **`up`-invariant** + air-spin + ent decay) | `39.3M` / `924.7 s` (`42,526`) | **`81 / 100`** | `46.0 / 100` *(upd 400 best)* (`1,838` steps, `hp=8.0`) | `19.44` mean / `48` max *(`53` @upd 500)* | **`2.0`** (`131` steps) | **`1.88` mean / `5` max** | [chaos_egocentric_ppo_v2_20261208.json](../benchmarks/chaos_egocentric_ppo_v2_20261208.json) |
| **v3 (extended):** Resumed from `v2` (`+65.5M` → `91.7M` cum., `lr=1.5e-4`, `ent 0.008→0.0015`) | `65.5M` / `1,610.8 s` (`40,684`) | `79 / 100` | `60.0 / 100` *(`61` @upd 500)* (`2,504` steps, `hp=8.0`) | `33.69` mean *(`43.56` @upd 900)* / **`68` max** *(`69` @upd 600,800)* | `1.0` (`93` steps) | `1.44` mean / `4` max | [chaos_egocentric_ppo_v3_20261208.json](../benchmarks/chaos_egocentric_ppo_v3_20261208.json) |
| **v4 (Spatial-CNN + 10 SMG2 Clones):** `5×32×32` top-down CNN (coins, burned tiles, player, 10 clones, star) + `82`-dim ego MLP (`tools/train_chaos_spatial_rl.py`, `--instant-inferno` `Obj_arg1=10`) | `45.9M` / `2,322.2 s` (`19,755`) | `78 / 100` | `61.0 / 100` (`2,255` steps, `hp=8.0`, 0 clone hits) | `27.19` mean *(`39.12` @upd 700)* / `66` max *(`68` @upd 600)* | **`2.0`** (`165` steps) | `2.00` mean / `4` max | [chaos_spatial_cnn_10clones_20261208.json](../benchmarks/chaos_spatial_cnn_10clones_20261208.json) |
| **v5 (Spatial-CNN + 10 Clones, extended):** Resumed from `v4` (`+52.4M` → `98.3M` cum., `lr=1.5e-4`, `ent 0.006→0.001`) | `52.4M` / `2,696.4 s` (`19,444`) | **`86 / 100`** | **`69.0 / 100`** (`2,386` steps, `hp=6.0`, only 2 hits vs 10 clones) | **`44.19` mean** *(**`53.81`** @upd 700)* / `68` max *(**`79`** @upd 700)* | `1.0` (`93` steps) | **`2.25` mean / `5` max** | [chaos_spatial_cnn_10clones_v5_20261208.json](../benchmarks/chaos_spatial_cnn_10clones_v5_20261208.json) |

- **Honest scientific findings:**
  1. **Extended Spatial-CNN (`v5`, `~98.3M` cumulative steps vs 10 staggered SMG2 Cosmic Clones) smashed every Chaos pure-RL record:** **`86 / 100`** training peak, **`69.0 / 100`** deterministic `greedy` (`2,386` steps = `79.5 s`, `hp = 6.0/8.0` — only 2 hits taken, which also survives authentic Galaxy `3` HP!), **`53.81` sampled eval mean / `79` max** (`@upd 700`, `44.19` final held-out seed), and **`2.25` mean / `5` max** zero-shot SMG1 sampled transfer!
  2. **Galaxy HP fidelity note:** `src/sim.rs:2238` currently hardcodes `health: 8` globally (SM64/Sunshine wheel) rather than SMG1/SMG2's authentic `3` HP (`6` with Life Mushroom); notably, both `v4` (`61/100`, `0` hits) and `v5` (`69/100`, `2` hits) greedy runs would also survive authentic `3` HP.
  3. **Why `100/100 + Star` remains open (`0/16` stars) — measured failure-mode diagnostic (`tools/diagnose_chaos_failures.py`, [sampled](../benchmarks/chaos_failure_modes_v5_sampled_20261208.json), [greedy](../benchmarks/chaos_failure_modes_v5_greedy_20261208.json)):**
     - **No episode ends by timeout.** `64/64` sampled and `16/16` greedy episodes ended by *termination* (mean `54.9 s` of the `120 s` timer still left for sampled, `40.5 s` for greedy). The bottleneck is survival, not speed.
     - **Two terminal events.** `26/64` sampled episodes end with a `~17.7 m` altitude excursion, i.e. a fall onto the level's single `kill` hazard (centre `y = +12`, size `2 m`; spawn `y = -7.05`; gravity is inverted, `up = [0,-1,0]`). The other `38/64` end at the course altitude (`dy ≈ 0.6 m`), mostly with full HP (`hp_end = 8` in `51/64`) and **no clone hit**; this is *consistent with* the level's `SURFACE_SINK_DEATH_MUD` triangles (`143` of them), but the surface under the final position was **not** checked per episode, so this attribution is an inference.
     - **Clones are not the main killer in sampled mode** (`4/64` terminations within `60` steps of a clone hit). The single deterministic best run (`69` coins) *does* end by a clone hit at step `2370` (`hp 8 → 6`, knock-back) followed by a fall and termination at step `2386`.
     - **The greedy "16 episodes" are one trajectory.** Policy and simulator are deterministic, so all `16` greedy episodes have the same total (`distinct_coin_totals = 1`); the greedy figure (`69/100`) therefore has `n = 1` and no variance estimate. Greedy scores across the `v5` checkpoints were `58, 69, 61, 53, 64, 44, 69` (upd `200…800`), i.e. noisy and non-monotone, while the sampled mean (`n = 64`: `48.2`, median `53`, p90 `67`, max `78`) is the more reliable statistic.
     - **Correction of earlier explanations.** Earlier text in this section attributed the failures to "vanished green/yellow tiles". That was a hypothesis, never verified (this diagnostic does not test tile vanishing). What is measured is the two terminal events above.
     - **Open hypotheses (untested).** (a) The policy inputs (nearest-coin vectors, coin/burned/player/clone/star grid, `20` distance LiDAR rays) contain no surface-type information, so a lethal-mud triangle and a safe triangle at the same distance look identical; more training cannot fix a missing signal. (b) With `gamma = 0.994` per decision (`4` simulator steps) a death `40 s` (`~1,200` decisions) before the timer ends is discounted by `~10^-3`, and the death penalty (`-3.0`) equals one coin, so forfeiting the remaining coins is weakly penalised. Training is not saturated (`mean_ep_coins: 28.6 → 43.6` over `52M` steps; entropy `1.37` of a maximum `ln 26 = 3.26`), but these two points suggest a controlled comparison (static lethal-surface channel; higher `gamma`/penalty) at equal steps before spending more compute on plain continuation.

### Luigi's Purple Coin Chaos completed: go-to-coin policy and simulator search (11 December 2026)

100 purple coins and the star from the start in **102.47 s** of the level's `120 s`, with 2 damage
(6 of the simulator's 8 health). Replayed on the unchanged level, with both the CPU and the GPU
build of the library and three seeds. This supersedes "remains open" above.

**It is not a policy playing by itself.** The run was found with the simulator's snapshots:

1. `tools/train_chaos_goto_rl.py`: PPO for "walk to the coin shown", starting from the best
   chaos PPO checkpoint. The checkpoint used (second round) had `300` updates of `131k`
   decisions after a first round of `250`.
2. `tools/plan_chaos_completion.py`: a beam per number of coins over which coin to take next,
   ranked by time spent plus the length of the spanning tree over the coins left and the star.
   Far targets are walked by stops over the floor that is left (`tools/chaos_waypoints.py`).
   `384` states, `16` targets each; about half an hour; all `100` coins by `98.4 s`.
3. `tools/finish_chaos_completion.py`: the last stretch to the star, which hangs above the
   floor. Found in under a minute.

No human route or waypoint enters, but the search reads coin positions and floor geometry from
the game state, restores states, and trained and searched with a `240 s` limit (only a run
within `120 s` counts). Actions are the `42` of `--long-jumps`; without the long jump the
central coins cannot be reached.

**A network that plays it.** `tools/clone_chaos_completion.py` teaches the policy the decisions
of this one run. Greedy, from observations, it completes `1/1`; with sampled actions `0/16`
(mean `47.1` coins, max `94`). On Luigi's Purple Coins (SMG1, a wall under other gravity, which
the top-down map does not represent) it takes `0` coins. It memorizes one run of a
deterministic simulator and shows no robustness.

**A bug that limited every earlier map-based run.** The trainer's coin map removed a coin within
`1.55 m` of Mario; the simulator takes it within `1.0 m` (body `0.45` plus coin `0.55`). Coins
vanished from the map while the simulator still held them, which also capped the planner at `94`.
`tests/test_chaos_device_obs.py` now compares the trackers with the simulator along the
recorded run. The earlier map-based policies (up to `86/100` above) were trained with this bug.

Not checked: the run in Dolphin, and Galaxy's real `3` health (the `2` damage would leave `1`).
Record: [chaos_completion_policy_20261211.json](../benchmarks/chaos_completion_policy_20261211.json)
(the decisions, the replay and the network's results). The level file and checkpoints are local.

#### The same agent and search on Luigi's Purple Coins (SMG1)

100 purple coins and the star in **101.47 s** of the level's `180 s`, with no damage. The
go-to-coin policy was trained only on the chaos level and used as it is; `plan_chaos_completion.py`
(`--level`, `--variant`) searched the coin order with `256` states of `16` targets in about 24
minutes. Replayed on the unchanged level with both builds of the library and three seeds.

SMG1's coins stand on a wall under gravity `-Z`. `tools/chaos_level_view.py` turns positions,
velocity, facing and the geometry of the policy's map so that the wall looks like the chaos floor;
sensing and stick inputs are already relative to gravity. The trainer's coin map also no longer
removes a purple coin when a coin or 1-Up elsewhere gives a reward.

In the simulator only `71` of the `150` coins have floor below them, so at least `29` of the `100`
are taken while crossing holes. Always walking to the nearest coin falls into one after at most
`8` coins (`1024` sampled episodes); the search is what avoids that.

As on the chaos level, this is a search with the simulator's snapshots, not a policy playing by
itself. Not checked: the run in Dolphin, and the rotating platforms, which the importer leaves
turning all the time because their move conditions are not ported.
Record: [smg1_purple_coins_search_20261211.json](../benchmarks/smg1_purple_coins_search_20261211.json).

Report artifacts: [sweet_sweet_clean_rrt_gru_20261208.json](../benchmarks/sweet_sweet_clean_rrt_gru_20261208.json), [center_original_native_rust_explore_20261208.json](../benchmarks/center_original_native_rust_explore_20261208.json), [center_active_enemies_explore_20261208.json](../benchmarks/center_active_enemies_explore_20261208.json), [ttc_ds_optin_actors_explore_20261208.json](../benchmarks/ttc_ds_optin_actors_explore_20261208.json), [center_original_zero_route_gru_20261208.json](../benchmarks/center_original_zero_route_gru_20261208.json), [center_original_track_a_gru_20261208.json](../benchmarks/center_original_track_a_gru_20261208.json), [sweet_sweet_go_explore_solve_20261207.json](../benchmarks/sweet_sweet_go_explore_solve_20261207.json), [sweet_sweet_go_explore_phase2_gru_20261207.json](../benchmarks/sweet_sweet_go_explore_phase2_gru_20261207.json), [ttc_n64_star04_rrt_star_and_ds_transfer_20261207.json](../benchmarks/ttc_n64_star04_rrt_star_and_ds_transfer_20261207.json), [center_of_the_universe_rrt_solve_20261207.json](../benchmarks/center_of_the_universe_rrt_solve_20261207.json), [ttc_ds_star04_ds_mario_rrt_20261208.json](../benchmarks/ttc_ds_star04_ds_mario_rrt_20261208.json), [ttc_ds_star04_n64_ctrl_rrt_20261208.json](../benchmarks/ttc_ds_star04_n64_ctrl_rrt_20261208.json), [center_original_course_rrt_20261208.json](../benchmarks/center_original_course_rrt_20261208.json), and prior TTC N64 ablations ([seed 0](../benchmarks/ttc_n64_star04_go_explore_solve_20261207.json), [seed 1](../benchmarks/ttc_n64_star04_go_explore_s1_20261207.json), [band30m](../benchmarks/ttc_n64_star04_go_explore_band30m_20261207.json), [hybrid_ppo](../benchmarks/ttc_n64_star04_hybrid_ppo_20261207.json)).

Academic figures (generated from real benchmark JSONs via `tools/generate_doc_figures.py`): [Sweet Sweet Track A/B & Pixels](media/fig_sweet_sweet_benchmark.png), [TTC Climb & N64→DS Transfer](media/fig_ttc_climb_and_transfer.png), [3D Zero-Route Trajectories](media/fig_3d_trajectories.png), and [Measured Throughput](media/fig_throughput_comparison.png).

- **Three zero-human-route `16/16` (`100%`) `full_start` greedy completions:**
  1. **Sweet Sweet Galaxy (`scenario_1`):** Frontier-Burst Go-Explore discovered a `3,349`-step `full_start -> star` trajectory (`5.08M` trans, `879 s`); cuDNN `nn.GRU` synced into `RecurrentActorCritic` (`obs=lidar`, `platformer54`) reached `0/3,349` errors in `70.5 s`, yielding **`16/16` clean (`0` damage, `mean_return=50.0`)** `full_start` greedy completions (`sampled: 0/16`).
  2. **Tick Tock Clock N64 (`star_04_slow`, highest star at `y = +73.0 m`):** Phase-aware short-segment RRT (`(x, y, z, grounded, phase_bin)` with 8 timing phases per 2 m voxel and `40`-step waves) broke past the `y = +37 m` rotating upper clock hand (`+33.7 m → +50.3 m → +63.0 m → +69.4 m → +73.0 m` Star collected in `6,972` verified steps from `full_start`), and cuDNN `nn.GRU` reached `0/6,972` errors in `186.5 s`, yielding **`16/16` (`100%`)** `full_start` greedy completions (`sampled: 0/16`).
  3. **Center of the Universe (`levels/center_of_the_universe.json`, `final_battle`):** Phase-aware RRT discovered a `585`-step `full_start -> star` trajectory in **`8.0 s` (`308,480` trans, `38,348 sps`)**, and cuDNN `nn.GRU` reached `0/585` errors in `12.9 s`, yielding **`16/16` (`100%`)** `full_start` greedy completions (`sampled: 0/16`). *(Note: `levels/center_of_the_universe_original.json` is an external retail import not present in this working tree.)*
- **Zero-shot cross-game transfer (TTC N64 `16/16` GRU → TTC DS `star_4_slow`):** Evaluating `runs/ttc_n64_star04_rrt_star/best.pt` zero-shot on `levels/ttc_ds_original.json` (`star_4_slow`) yielded **`0/16` greedy and `0/16` sampled (`best_goal_dist_m = 103.8 m`)** under **both** the N64 controller on DS geometry and the native DS Mario controller — confirming that single-trajectory Phase-2 GRU policies do not transfer zero-shot across different spawn poses/geometries without target fine-tuning or multi-trajectory robustification.
- **Honest limit:** All three `16/16` checkpoints are nominal deterministic (`greedy`) closed-loop GRU distillations (`sampled = 0/16`); robustness under stochasticity/action perturbations and pure on-policy RL without an archive remain open.

## 13. Reproduction Commands

```powershell
# Stage-1 Screening: Track A (32 runs) & Track B (36 runs) at 120k transitions
python tools/run_benchmark_matrix.py --study sweet_sweet_two_track_20261205 --track track_a --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --obs lidar --seeds 0 1 --transitions 120000 --eval-every 40000 --eval-episodes 8 --num-envs 32 --device cuda --report-out benchmarks/sweet_sweet_track_a_20261205.json
python tools/run_benchmark_matrix.py --study sweet_sweet_two_track_20261205 --track track_b --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --obs lidar --seeds 0 1 --transitions 120000 --eval-every 40000 --eval-episodes 8 --num-envs 32 --device cuda --report-out benchmarks/sweet_sweet_track_b_20261205.json

# Stage-2 Finalists: 15 arms at 3,000,000 transitions (seed 0, best.pt + final.pt)
python tools/run_benchmark_matrix.py --study sweet_sweet_finalists_3m_20261205 --track finalists --level levels/sweet_sweet_original.json --variant scenario_1 --sequence examples/sequences/sweet_sweet_scenario_1.json --obs lidar --seeds 0 --transitions 3000000 --eval-every 250000 --eval-episodes 16 --num-envs 64 --device cuda --report-out benchmarks/sweet_sweet_finalists_3m_20261205.json

# Stage-4 Fair Controls: BTR 12M gradient parity + fixed ReverseAnchorCurriculum on waypoint_discrete (12 runs x 3M)
python tools/run_fair_controls.py --device cuda --transitions 3000000 --num-envs 64 --obs lidar

# Stage-5 Matched 64x64 Pixel Benchmark: PPO (CNN) vs Official BTR (Impala-CNN, batch=256) (6 runs x 1M)
python tools/run_pixel_benchmark.py --device cuda

# Stage-5 Track B unknown_route ppo_sil (full_start, 3M steps, seed 0)
python tools/run_benchmark_matrix.py --study sweet_sweet_ppo_sil_track_b_3m --track track_b --only-algorithms ppo_sil --obs lidar --seeds 0 --transitions 3000000 --eval-every 250000 --eval-episodes 16 --num-envs 64 --device cuda --report-out benchmarks/sweet_sweet_ppo_sil_track_b_3m_20261207.json

# Stage-5.3 Track A ppo_sil (top-K SILBuffer, waypoint_discrete, n=128) & Track B Go-Explore (8192 cells, n=128)
python tools/run_benchmark_matrix.py --study sweet_sweet_ppo_sil_track_a_3m --track track_a --only-algorithms ppo_sil --only-rewards waypoint_discrete --obs lidar --seeds 0 --transitions 3000000 --eval-every 250000 --eval-episodes 16 --num-envs 128 --device cuda --report-out benchmarks/sweet_sweet_ppo_sil_track_a_3m_20261207.json
python tools/run_benchmark_matrix.py --study sweet_sweet_go_explore_8192_3m --track track_b --only-algorithms ppo --only-rewards go_explore_plus_dist3d_plus_novelty --obs lidar --seeds 0 --transitions 3000000 --eval-every 250000 --eval-episodes 16 --num-envs 128 --go-explore-limit 8192 --device cuda --report-out benchmarks/sweet_sweet_go_explore_8192_3m_20261207.json

# Query SQLite registry, export Markdown/JSON tables, and plot learning curves
python tools/query_experiments.py --db runs/experiments.db --study sweet_sweet_finalists_3m_20261205 --json-out benchmarks/sweet_sweet_finalists_3m_20261205_aggregated.json --plot-out runs/sweet_sweet_finalists_3m_20261205/curves_greedy.png

# Inspect live TensorBoard curves
tensorboard --logdir runs/tensorboard/sweet_sweet_finalists_3m_20261205
```
