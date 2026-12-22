# Cross-Repository Benchmarks on Genuine Super Mario Galaxy Retail Stages

**Runners:** [`tools/benchmark_sciml_3d_pinn_mpc.py`](../tools/benchmark_sciml_3d_pinn_mpc.py) · [`tools/benchmark_rlops_and_lab_galaxy.py`](../tools/benchmark_rlops_and_lab_galaxy.py) · [`tools/benchmark_offline_rl_galaxy.py`](../tools/benchmark_offline_rl_galaxy.py)  
**Tests:** [`tests/test_cross_repo_benchmarks.py`](../tests/test_cross_repo_benchmarks.py)  
**Reports:** [`sciml_3d_pinn_mpc_galaxy_20261217.json`](../benchmarks/sciml_3d_pinn_mpc_galaxy_20261217.json) · [`rlops_lab_galaxy_20261217.json`](../benchmarks/rlops_lab_galaxy_20261217.json) · [`offline_rl_galaxy_20261217.json`](../benchmarks/offline_rl_galaxy_20261217.json)

All experiments on this page were executed on **genuine Super Mario Galaxy 1 retail disc imports** (`levels/sweet_sweet_original.json` — `BeltConveyerExGalaxy`, 14,716 triangles, 41 moving meshes; and `levels/center_of_the_universe_original.json` — `KoopaBattleVs3Galaxy`, 16,995 triangles, 32 local/radial 3D gravity fields) extracted locally from the user's disc image (`retail_local_only: true`; level JSONs are gitignored and never versioned). Hardware: **NVIDIA GeForce RTX 4070 Laptop GPU**.

![Cross-Repository Galaxy Benchmarks: 3D SciML PINN, PPO Single-Delta Ablations, Cross-Paradigm & Offline RL](media/fig_cross_repo_galaxy_benchmarks_20261217.png)

---

## 1. Package A (`smw-sciml` + `nsmbds-rl`): 3D Hard Residual PINN vs Soft PINN vs MLP vs GRU & CEM-MPC

Following [`PedroM2626/smw-sciml`](https://github.com/PedroM2626/smw-sciml) Section 8 and [`PedroM2626/nsmbds-rl`](https://github.com/PedroM2626/nsmbds-rl), we collected genuine 30 Hz simulator transitions (zero synthetic data, strict episode-level 70/30 train/test split) and compared four dynamics models:
- **`HardResidualPINN3D`**: translation-invariant residual acceleration network enforcing exact semi-implicit Euler kinematics ($\hat{\mathbf{v}}_{t+1} = \mathbf{v}_t + (\mathbf{a}_{\text{grav}}(\mathbf{u}_t) + f_\theta)\Delta t$, $\hat{\mathbf{p}}_{t+1} = \mathbf{p}_t + \hat{\mathbf{v}}_{t+1}\Delta t$).
- **`SoftConstrainedPINN3D`**: unconstrained MLP with soft kinematic consistency loss penalty ($\lambda = 10$).
- **`StatisticalMLP3D`**: black-box MLP with matched hidden width (`160`).
- **`StatisticalGRU3D`**: recurrent GRU over 8-step windows.

### 1.1 Predictive Accuracy, Kinematic Consistency & Multi-Step Rollout Drift

| Genuine Retail Course | Model | Params | Test 1-Step MSE | 3D Kinematic Residual | Rollout Err @ 30 steps | Rollout Err @ 120 steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `center_of_the_universe_original.json` (`course_before_bowser`) | **`HardResidualPINN3D`** | **28,323** | **1.5407** | **`0.00e+00`** | **651.06 m** | **659.68 m** |
| `center_of_the_universe_original.json` | `SoftConstrainedPINN3D` | 29,286 | 2.5643 | `1.78e-02` | 1,748.91 m | 1,751.57 m |
| `center_of_the_universe_original.json` | `StatisticalMLP3D` | 29,286 | 2.3868 | `2.11e-01` | 1,748.91 m | 1,751.57 m |
| `center_of_the_universe_original.json` | `StatisticalGRU3D` | 56,454 | 1.7069 | `3.61e-01` | 650.64 m | — |
| `sweet_sweet_original.json` (`scenario_1`) | **`HardResidualPINN3D`** | **28,323** | **2.3908** | **`0.00e+00`** | 3.66 m | **18.06 m** |
| `sweet_sweet_original.json` | `SoftConstrainedPINN3D` | 29,286 | 3.1575 | `9.84e-03` | **2.97 m** | 128.63 m |
| `sweet_sweet_original.json` | `StatisticalMLP3D` | 29,286 | 2.8939 | `2.15e-01` | 4.72 m | 111.83 m |
| `sweet_sweet_original.json` | `StatisticalGRU3D` | 56,454 | 3.1980 | `3.78e-01` | 5.39 m | — |

### 1.2 Sample-Efficiency Curve ($N \in \{200, 500, 1000, \text{full}\}$)

| Genuine Retail Course | $N = 200$ (`HardPINN` vs `MLP`) | $N = 500$ (`HardPINN` vs `MLP`) | $N = 1,000$ (`HardPINN` vs `MLP`) | Full (`HardPINN` vs `MLP`) |
| --- | --- | --- | --- | --- |
| `center_of_the_universe_original.json` | **1.843** vs 33,522.1 (**18,187× lower**) | **2.229** vs 10,698.5 (**4,800× lower**) | **1.600** vs 2.414 | **1.540** vs 2.387 |
| `sweet_sweet_original.json` | **65.431** vs 114.594 | **2.593** vs 135.695 (**52.3× lower**) | **2.465** vs 7.356 | **2.417** vs 2.964 |

### 1.3 Closed-Loop Model-Based CEM-MPC (`HardResidualPINN3D + CEM-MPC` on `sweet_sweet_original.json`)

| Controller (`12` episodes, `180` decisions) | Start Dist (m) | Closest Mean (m) | Closest Best (m) | Net Progress Mean (m) | Controls/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_floor` | 293.00 | 291.10 | 282.95 | 1.90 m | 39,221.6 |
| **`pinn_cem_mpc`** (zero policy training) | 293.00 | **274.04** | **269.91** | **18.96 m (10.0× random)** | 117.7 |

---

## 2. Package B (`rlops-experiments` + `RL-Experiments-Lab`): PPO Single-Delta Factorial Ablation, Observation Audit & Cross-Paradigm Study

All runs used `levels/sweet_sweet_original.json` (`scenario_1`), identical 95-float lidar+clock observations, identical `Progress` reward contract, and exact `1,048,576` controls/seed on `GpuBatchEnv`.

### 2.1 Single-Delta PPO Ablations (5 Seeds `42..46`) with Mann-Whitney U, Levene & Bonferroni

| Arm (Single Delta vs Baseline) | Controls/s | Net Progress Mean (IQM) | Bootstrap 95% CI | Obs Flip Rate | Norm Entropy | Mann-Whitney U (`p` / Bonf. `p`) | Levene F |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `baseline_ppo_factorized` | 40,578 | 20.77 m (22.16 m) | [14.97, 25.80] | 0.644 | 0.310 | — | — |
| **`delta_no_trunc_bootstrap`** | **46,868** | **8.92 m (7.53 m)** | [6.96, 12.31] | 0.939 | 0.507 | **U=1.0 (`p=0.0216` / 0.0863)** | 1.330 |
| `delta_no_value_clip` | 41,339 | 19.81 m (17.75 m) | [16.65, 24.77] | 0.676 | 0.308 | U=10.0 (`p=0.676` / 1.0) | 0.317 |
| `delta_no_lr_anneal` | 40,292 | 15.52 m (15.47 m) | [12.68, 18.40] | 0.960 | 0.413 | U=7.0 (`p=0.296` / 1.0) | 0.800 |
| `delta_flat_compact21` | 39,622 | **26.37 m (26.84 m)** | [17.41, 34.46] | 0.688 | 0.392 | U=8.0 (`p=0.403` / 1.0) | 0.609 |
| `random_floor` (32 eps) | — | 1.29 m | — | — | — | — | — |

**Key findings:**
1. Removing **truncation bootstrapping** (`delta_no_trunc_bootstrap`) was the single largest mechanical driver, slashing net progress by **-57%** (`20.77 m → 8.92 m`, `U = 1.0`, `p = 0.0216`).
2. **Observation-sensitivity audit:** all trained policies achieved `obs_sensitivity_flip_rate = 0.64–0.96`, confirming genuine state-dependent control (no blind open-loop collapse).
3. On genuine Sweet Sweet's 293 m sparse corridor at `1.05M` controls, `flat:compact21` progressed slightly further on average (`26.37 m`, higher variance `std = 9.68 m`) than `factorized` (`20.77 m`, `std = 6.53 m`), though the difference is not statistically significant at 5 seeds (`p = 0.403`).

### 2.2 Thought-by-Thought 3D Agent Dashboard (`RL-Experiments-Lab`)

* [Genuine SMG1 `sweet_sweet_original.json` Thought-by-Thought 3D Dashboard (native Rust z-buffer + top-6 actions + live `V(s)` trace) — GIF](media/sweet_sweet_original_dashboard.gif) | [Final Snapshot](screenshots/sweet_sweet_original_dashboard.png)

### 2.3 Cross-Paradigm Matched-Budget Comparison (`1,048,576` Controls/Seed, 3 Seeds `42..44`, Genuine `sweet_sweet_original.json`)

| Paradigm / Arm | Online Controls / Seed | Controls/s (mean) | Unseen-Seed Net Progress Mean (m) | Best Train Dist (m) |
| --- | ---: | ---: | ---: | ---: |
| **`ppo:compact21`** (on-policy GPU) | 1,048,576 | 39,140.7 | **29.53 m** | **224.85 m** |
| **`ppo:factorized`** (on-policy GPU) | 1,048,576 | **40,473.2** | 22.12 m | 256.36 m |
| **`pinn_cem_mpc`** (Model-Based, `smw-sciml`/`nsmbds-rl`) | 0 policy ctrl | 117.7 | 18.96 m | — |
| **`openai_es:factorized`** (Neuroevolution, `rlops-experiments`) | 1,048,576 | 18,136.1 | 17.21 m | 265.59 m |
| **`btr:compact21`** (off-policy CUDA) | 1,048,576 | 8,132.5 | 7.81 m | 275.02 m |
| `random_floor` | 0 | — | 1.29 m | — |

---

## 3. Package C (`mujoco-walker` Phase 4): Offline RL (`BC` vs `Discrete CQL` vs `Offline-to-Online PPO`)

Trained on a fixed dataset of **32,768 genuine mixed-quality transitions** (50% behavioral teacher at `16.55 m` progress + 50% exploratory perturbations) collected on genuine `levels/sweet_sweet_original.json` (`scenario_1`), evaluated across **3 seeds (`42, 43, 44`)** on unseen seeds (`seed + 1000`, `32` episodes):

| Method | Offline Dataset | Online Controls / Seed | Unseen-Seed Net Progress Mean (m) | Per-Seed Progress (m) | Best Closest Dist (m) |
| --- | ---: | ---: | ---: | --- | ---: |
| **`offline_cql_discrete`** (CQL, $\alpha = 0.5$) | 32,768 | **0** | **27.18 m (+64.2% vs teacher)** | `30.26`, `28.71`, `22.56` | **248.10 m** |
| **`o2o_bc_to_ppo_524k`** (BC → PPO) | 32,768 | 524,288 | **26.23 m (+53.4% vs scratch)** | `28.84`, `22.56`, `27.30` | 253.78 m |
| **`offline_bc`** (Behavioral Cloning) | 32,768 | **0** | 20.88 m | `23.45`, `22.41`, `16.79` | 257.33 m |
| `scratch_ppo_524k` (online from scratch) | 0 | 524,288 | 17.10 m | `17.16`, `17.06`, `17.07` | 267.97 m |
| Behavioral Teacher (data collector) | — | 1,048,576 | 16.55 m | — | — |
| `random_floor` | 0 | 0 | 1.29 m | — | 281.02 m |

**Key takeaway:** On genuine SMG1 Sweet Sweet, **Conservative Q-Learning (`offline_cql_discrete`)** achieved **`27.18 m`** with **zero online interactions** — beating both Behavioral Cloning (`20.88 m`) and the behavioral teacher (`16.55 m`) via conservative offline trajectory stitching — while **Offline-to-Online (`o2o_bc_to_ppo_524k`)** beat from-scratch online PPO by **+53.4%** (`26.23 m` vs `17.10 m`) at the exact same `524k`-control online budget.

---

## 4. Extended Galaxy Retail Suite (`galaxy_hybrid_backbones_merging_20261217.json` & `marl_retail_galaxy_20261217.json`)

![Hybrid Continuous Action Heads, Policy Backbones, and Multi-Course MoE Gating on Genuine SMG1/SMG2](media/fig_hybrid_backbones_and_merging_20261217.png)

### 4.1 Hybrid Continuous+Discrete Stick (`hybrid_continuous`) vs Factorized vs Flat (3 Seeds, `1,048,576` Controls/Seed)

`ActionHeadPolicy(..., head_type="hybrid_continuous")` in [`python/mario_rl/action_heads.py`](../python/mario_rl/action_heads.py) outputs a `tanh`-squashed Diagonal Gaussian over continuous analog stick `[stick_x, stick_y]` paired with independent Bernoulli heads for `[jump, crouch, spin]` (with exact change-of-variables log-prob verified in [`tests/test_action_heads.py`](../tests/test_action_heads.py)):

| Genuine Retail Course | Action Head | Controls/s | Net Progress Mean (IQM) | Per-Seed Progress (m) | Obs Flip Rate |
| --- | --- | ---: | ---: | --- | ---: |
| `twisty_trials_original.json` (`spinning_spinning`) | **`hybrid_continuous`** | 53,633 | **32.86 m (39.90 m)** | `39.90`, `13.36`, **`45.32`** | 1.000 |
| `twisty_trials_original.json` | `flat:compact21` | **58,282** | 27.79 m (32.45 m) | `32.45`, `10.04`, `40.88` | 0.913 |
| `twisty_trials_original.json` | `factorized` | 57,851 | 20.47 m (16.23 m) | `16.23`, `34.85`, `10.34` | 0.867 |
| `sweet_sweet_original.json` (`scenario_1`) | `flat:compact21` | **41,191** | **17.30 m (16.39 m)** | `16.39`, `35.51`, `0.00` | 0.643 |
| `sweet_sweet_original.json` | `factorized` | 40,552 | 16.04 m (16.59 m) | `10.73`, `20.79`, `16.59` | 0.807 |
| `sweet_sweet_original.json` | `hybrid_continuous` | 40,691 | 14.16 m (12.40 m) | `12.40`, `10.21`, `19.88` (lowest variance) | 1.000 |

### 4.2 Backbone Architecture Benchmark (`RL-Experiments-Lab`, Genuine `sweet_sweet_original.json`, 3 Seeds)

| Backbone | Observation | Controls / Seed | Controls/s | Net Progress Mean (IQM) | Best Train Dist (m) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`residual_ln_attn_1m`** | 95-float vector+lidar | 1,048,576 | 40,862 | **22.90 m (26.07 m)** | **244.8 m** |
| `mlp_vector_1m` | 95-float vector+lidar | 1,048,576 | 41,191 | 17.30 m (16.39 m) | 252.9 m |
| **`impala_cnn_pixels_262k`** | Native 3D Rust 64×64 RGB | 262,144 | 6,923 | **13.49 m (13.67 m)** | 278.0 m |
| `gru_recurrent_1m` | 95-float vector+lidar | 1,048,576 | **49,540** | 8.48 m (8.14 m) | 278.6 m |

### 4.3 Zero-Shot Transfer + Model Merging / MoE Gating (`mujoco-walker` Phase 3)

- **Zero-shot 1× → 2× transfer (`twisty_trials_original.json`):** `specialist_twisty_1x` retained **`67.4%`** of its progress zero-shot on `double_time` (`10.04 m → 6.77 m`).
- **Multi-course consolidation (`sweet_sweet_original` + `twisty_trials_original`):**

| Controller | Progress on `sweet_sweet_original` | Progress on `twisty_trials_original` | Notes |
| --- | ---: | ---: | --- |
| Specialists (Oracle) | 28.01 m | 10.04 m | Separate models trained from shared init $\theta_0$ |
| **`moe_gated`** (Learned MoE Gate, `100%` domain acc) | **31.47 m** | **10.04 m** | Preserves 100%+ of both specialists simultaneously |
| `linear_merge_50_50` (`0.5 A + 0.5 B`) | 7.81 m | 0.01 m | Weight-space interference across disjoint 3D worlds |
| `task_arithmetic_075` ($\theta_0 + 0.75(\Delta A + \Delta B)$) | 4.96 m | 0.01 m | Weight-space interference across disjoint 3D worlds |

### 4.4 True-3D Retail Galaxy MARL (`Mario` vs `Luigi`, `body_collision=True`, `marl_retail_galaxy_20261217.json`)

- **`sweet_sweet_original.json` (`coin_hoard`, 4 colliding `Mario/Luigi` agents, 14,716 retail triangles):** `IPPO` (`40,755 ctrl/s`), `MAPPO` (`37,265 ctrl/s`), `CommMAPPO` (`35,866 ctrl/s`); Elo ratings remained tied near `1000` (`MAPPO 1008.02`, `IPPO/CommMAPPO 1000.00`, `Random 991.98`) at `737k` controls due to sparse 293 m coin spacing.
- **`twisty_trials_original.json` (`race`, 4 colliding `Mario/Luigi` agents):** `IPPO` (`54,296 ctrl/s`), `CommMAPPO` (`48,612 ctrl/s`), `0/320` scratch wins without reverse curriculum.
- **Native 3D Retail MARL Visual:** [4-Agent `Mario` vs `Luigi` on genuine SMG1 `sweet_sweet_original.json` (`coin_hoard`, `body_collision=True`) — GIF](media/marl_sweet_sweet_retail_mario_luigi.gif) | [Final Snapshot](screenshots/marl_sweet_sweet_retail_mario_luigi.png)

---

## 5. Completion-Focused Experiments & Live Dolphin Continuous Analog PWM (`a1_a2_twisty_completion_20261217.json` & `dolphin_analog_pwm_probe_20261217.json`)

### 5.1 A1 & A2 on Genuine SMG2 `twisty_trials_original.json` (`spinning_spinning`, 378.2 m)

Using a fresh route-free `2,142`-step star-winning trajectory discovered by `mario-rl explore` in `13.89 s` (`286,985 sps`, [`twisty_explore_20261217.json`](../benchmarks/twisty_explore_20261217.json)):
- **A1 (`ResidualLNAttnHybridPolicy` + 5-stage GPU Snapshot Reverse Curriculum, `983,040` controls):** reached `best_d = 77.4 m` (stage 0, `tick=1800`), `140.3 m` (stage 1), `192.5 m` (stage 2), `276.4 m` (stage 3), and `4.82 m` net progress at full start (`0/16` wins) — demonstrating that 5 coarse stages spaced 450 ticks apart require denser reverse-curriculum staging or BC/DAgger warmstart on narrow rotating beams.
- **A2 (Winning-Trajectory Offline RL, `N = 6,284` genuine transitions, 3 seeds `42..44`, full-start unseen-seed eval):**
  - **`offline_bc_weighted`**: **`84.2 m`** mean full-start progress (`90.7`, `73.9`, `88.1 m`; best `287.5 m`, **2.6×** higher than the best online PPO `hybrid_continuous` `32.86 m`; `0/48` full completions due to compounding covariate shift over 2,142 steps).
  - **`offline_cql_discrete`**: **`50.3 m`** mean progress (`74.0`, `38.2`, `38.6 m`; `0/48` wins) — complementing Package C by showing that weighted BC beats CQL on high-precision expert demos while CQL beats BC on low-quality mixed datasets.

### 5.2 A3 — Live Patched Dolphin SMG1 Continuous Analog Bridge (`SigmaDeltaAnalogBridge`, `--pwm-analog`)

[`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py) now includes a 2D first-order Sigma-Delta PWM modulator (`SigmaDeltaAnalogBridge`, verified in [`tests/test_cross_repo_benchmarks.py`](../tests/test_cross_repo_benchmarks.py) to track `-4.63°` sub-degree camera yaw to `< 0.5°` over the 7-bit WASD shared-memory IPC). Live closed-loop trials in genuine **Super Mario Galaxy 1 (`BeltConveyerExGalaxy`, `RMGE01.s01`, 35 decisions)** ([`dolphin_analog_pwm_probe_20261217.json`](../benchmarks/dolphin_analog_pwm_probe_20261217.json)):

| Live Dolphin Trial | Yaw Offset | Mode | End Pos (m) | Measured Heading | Distinct WASD Key Sets |
| --- | ---: | --- | --- | ---: | ---: |
| `digital_8way_yaw0` | `0.00°` | Digital 8-way | `[-0.423, -0.630, 12.877]` | `+0.330°` | 1 |
| `digital_8way_yaw_neg4.63` | `-4.63°` | Digital 8-way | `[-0.423, -0.630, 12.877]` (**bit-identical!**) | `+0.330°` | 1 |
| **`sigma_delta_pwm_yaw_neg4.63`** | `-4.63°` | **2D Sigma-Delta PWM** | `[-0.281, -0.630, 12.859]` | **`+0.937°`** (`+0.61°` real shift) | **2** |
| **`sigma_delta_pwm_yaw_pos15.0`** | `+15.00°` | **2D Sigma-Delta PWM** | `[-0.573, +0.450, 11.342]` (stayed on upper deck) | **`-0.351°`** | **4** |

---

## 6. World Models Comparison, Auxiliary Learning Ablation, DAgger Twisty Completion & Live Dolphin DR+PWM Transfer (17 December 2026)

![World Models, Auxiliary Learning, Twisty DAgger, and Live Dolphin DR+PWM Transfer](media/fig_world_models_and_aux_20261217.png)

### 6.1 Direct 4-Family World Model Comparison (`world_models_comparison_20261217.json`)

Matched real-transition budget (`32,768` genuine 30 Hz transitions/seed across 4 iterative online rounds, `compact21`, 3 seeds `42..44`, strict unseen-seed full-start eval `16 x 400`) on genuine SMG1 `sweet_sweet_original.json` and SMG2 `twisty_trials_original.json`:

| World Model Family | Paradigm | `sweet_sweet_original` Mean (Best) | `twisty_trials_original` Mean (Best) | Plan/Infer Latency | Train Wall / Seed |
| --- | --- | ---: | ---: | ---: | ---: |
| **`pinn_cem_mpc`** | Explicit 3D physics-informed Euler kinematics + CEM-MPC | **`17.91 ± 11.87 m`** (`31.46 m`) | `19.27 ± 11.54 m` (`30.68 m`) | `0.78 ms/env` | `12.7 s` |
| **`tdmpc2_lite`** | Implicit latent dynamics (EMA consistency, zero obs recon) + twin Q + MPPI | `7.59 ± 4.33 m` (`29.61 m`) | **`24.55 ± 0.35 m`** (`31.29 m`) | `0.57 ms/env` | `15.3 s` |
| **`rssm_dreamer`** | `CompactRSSM` Gaussian latent + imagined actor-critic | `17.43 ± 13.50 m` (**`33.10 m`**) | `11.51 ± 12.47 m` (`29.14 m`) | **`0.072 ms/env`** | `48.8 s` |
| **`mlp_cem_mpc`** | Unconstrained black-box MLP dynamics + CEM-MPC | `7.40 ± 6.98 m` (`23.59 m`) | `24.40 ± 1.78 m` (`29.88 m`) | `0.70 ms/env` | `12.1 s` |
| `random_floor` | Uniform `compact21` baseline | `3.24 m` | `9.04 m` | — | `0.0 s` |

- **Key finding:** No single world model dominates both courses: `pinn_cem_mpc` leads `sweet_sweet_original` (`2.4×` above unconstrained `mlp_cem_mpc`), `tdmpc2_lite` leads `twisty_trials_original` with ultra-low cross-seed variance (`±0.35 m`), and `rssm_dreamer` amortizes planning into `~10×` faster inference (`0.072 ms/env`) with the highest single-seed peak on Sweet Sweet (`33.10 m`) at the cost of higher variance and `3.5×` longer training.

### 6.2 Controlled Auxiliary Learning Ablation: Pixels vs. Vector (`auxiliary_learning_ablation_20261217.json`)

Matched GPU PPO budgets on genuine `sweet_sweet_original.json` across 3 seeds (`42..44`):

| Modality & Arm | Controls / Seed | Mean Progress ± Std | Best Ep | Delta vs. Base |
| --- | ---: | ---: | ---: | ---: |
| Pixels (`64×64` RGB) `impala_pixels_base` | `262,144` | `21.80 ± 10.42 m` | `33.20 m` | — |
| **Pixels (`64×64` RGB) `impala_pixels_drq_aux_spr`** (`DrQ ±4px + Aux(vel/grd/rew) + SPR EMA`) | `262,144` | **`34.23 ± 1.80 m`** | **`36.77 m`** | **`+12.44 m` (`+57.1%`, `5.8×` lower std)** |
| Vector (`Residual+LN+Attn`) `residual_ln_attn_base` | `524,288` | `18.70 ± 8.43 m` | `28.94 m` | — |
| **Vector (`Residual+LN+Attn`) `residual_ln_attn_aux_dyn`** (`Aux(fwd + inv + rew)`) | `524,288` | **`22.41 ± 4.91 m`** | **`29.27 m`** | **`+3.71 m` (`+19.8%`)** |

- **Empirical verdict:** Auxiliary representation learning is **transformative for 3D pixels** (`+12.44 m`, eliminating seed collapse with `< 3 s` overhead) and **modestly stabilizing for compact vector state** (`+3.71 m`).

### 6.3 Iterative DAgger + KL-Anchored O2O PPO on Genuine SMG2 `twisty_trials_original.json` (`twisty_pure_policy_completion_20261217.json`)

Using a `hidden=512` `ResidualLNAttnDiscretePolicy` (`platformer54`, `sun.Featurizer`) over 3 seeds (`42..44`, 48 strict full-start unseen-seed episodes):
- **`bc_only_det`**: `85.33 m` mean (best `97.58 m`, `0/48` wins).
- **`dagger_det`** (6 iterative DAgger rounds from spawn + 22 dense checkpoints): **`129.24 m`** mean (**`+51.4%`** over BC-only, **3.9×** above online PPO `32.86 m`, best **`206.94 m`** on seed 42 — more than halfway down the 377 m course; `0/48` wins because the open-loop `explore` tape acts as an approximate rather than closed-loop recovery oracle at `> 0.5 m` drift).
- **`o2o_ppo_det`** (50 spawn-start PPO updates with `0.15` KL anchor): regressed to `32.58 m` (`0/48` wins), documenting classic **O2O critic cold-start degradation** when fine-tuning from spawn without critic pretraining (`IQL`/`Cal-QL`).

### 6.4 Live Patched Dolphin Sim-to-Real Transfer: Domain Randomization + `--pwm-analog` (`dolphin_dr_pwm_transfer_20261217.json`)

Two matched `1,048,576`-control `mask_obs=True` GPU PPO policies (`nominal_ppo` vs ramped-DR `dr_ppo`: `±6°` yaw jitter, calibrated RAM position/velocity noise, `5%` sticky actions) evaluated **live in patched `Dolphin.exe`** on genuine **Super Mario Galaxy (USA) (`BeltConveyerExGalaxy`, `RMGE01.s01`)**:

| Live Dolphin Trial | Sim Eval (`yaw=0 / -4.63°`) | Live Decisions Survived | Live Goal Progress | End 3D Disp | Max `z` (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nominal_digital_yaw0` (`1.05M` ctrl) | `0.00 / 0.00 m` | `38` | `0.00 m` | `18.36 m` | `-0.50 m` |
| `nominal_pwm_yaw_neg4.63` (`1.05M` ctrl) | `0.00 / 0.00 m` | `68` (**+79%**) | `0.00 m` | `29.51 m` | `-0.50 m` |
| `dr_digital_yaw0` (`1.05M` ctrl) | `12.74 / 14.05 m` | `71` | **`11.24 m`** | `27.53 m` | `-0.17 m` |
| **`dr_pwm_yaw_neg4.63`** (`1.05M` ctrl) | `12.74 / 14.05 m` | **`97`** (new record; beats `strict_rnd_b` `88` @ `400M`) | **`9.29 m`** | **`29.26 m`** | **`+9.41 m`** |

---

## 7. Paired SMG1/SMG2 Dolphin Physics Calibration & First Live SMG2 Closed-Loop Transfer (17 December 2026)

### 7.1 Paired Physics Calibration in `src/level.rs` & `src/sim.rs` (`galaxy_dolphin_paired_calibration_before_20261217.json` vs `galaxy_dolphin_paired_calibration_after_20261217.json`)

Live 30-decision paired maneuvers in patched `Dolphin.exe` revealed three exact horizontal discrepancies: (1) normal jump + air spin (`M3`) lacked horizontal braking (`8.83 m/s` sim vs `2.79 m/s` game), (2) `long_jump_drive` (`DirectionalSpin`) was unset on the imported Galaxy levels (`M4` overshot by `7.8–10.2 m`), and (3) walking off a ledge accelerated to `10.0 m/s` vs `3.99 m/s` in SMG1. Adding opt-in `AirSpinResponse.jump_spin_drive` and `PlayerPhysics.air_fall_max_speed` in `src/level.rs` / `src/sim.rs` (default `None` so all `126/126` existing recordings remain bit-identical) produced:

| Course & Maneuver (30 decisions) | Before `mean_err_3d` (xz) | After `mean_err_3d` (xz) | Reduction |
| --- | ---: | ---: | ---: |
| SMG1 `sweet-sweet` `M1_forward_walk` | `1.366 m` (`1.292 m`) | `1.123 m` (`0.421 m`) | `-17.8%` (`-67.4%` xz) |
| SMG1 `sweet-sweet` `M2_running_jump` | `1.172 m` (`0.842 m`) | `1.081 m` (`0.425 m`) | `-7.8%` (`-49.5%` xz) |
| **SMG1 `sweet-sweet` `M3_jump_air_spin`** | `1.808 m` (`1.778 m`) | **`0.303 m`** (`0.237 m`) | **`-83.2%` (`6.0×` lower)** |
| **SMG1 `sweet-sweet` `M4_long_jump_spin`** | `2.259 m` (`2.208 m`) | **`0.318 m`** (`0.260 m`) | **`-85.9%` (`7.1×` lower)** |
| **SMG2 `twisty` `M3_jump_air_spin`** | `3.853 m` (`3.788 m`) | **`2.345 m`** (`2.275 m`) | **`-39.1%`** |
| **SMG2 `twisty` `M4_long_jump_spin`** | `3.915 m` (`3.841 m`) | **`1.582 m`** (`1.505 m`) | **`-59.6%`** |

#### Calibration v2: `airborne_from_jump` Distinction, Savestate Intro-Lockout Warmup & 4-Course Sweep (`galaxy_dolphin_paired_calibration_v2_calibrated_20261217.json`)

Tick-by-tick inspection revealed two further exact sources of residual discrepancy: (a) `air_fall_max_speed` was also clamping descending running jumps (`M2`), resolved by adding a 1-bit `airborne_from_jump` flag in `src/sim.rs` so the cap applies strictly to ledge walk-offs (`M1`); and (b) retail Dolphin savestates carry per-course intro input lockout (`SB4E01.s01`/`s03`: `5` decisions; `RMGE01.s03`: `2` decisions) and camera yaw (`RMGE01.s03` `Center`: `223.8°`), plus static spawn clearance settling. Added `COURSE_CALIBRATION` and `--warmup-decisions` to [`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py):

| Retail Course & Savestate (30 decisions, v2) | `M1_walk` | `M2_run_jump` | `M3_air_spin` (`y` err) | `M4_lj_spin` (`y` err) | 4-Maneuver Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SMG1 `sweet-sweet` (`RMGE01.s01`, yaw `-4.63°`)** | `0.796 m` | `0.931 m` | **`0.151 m`** (`0.006 m`, **-91.6%**) | **`0.353 m`** (`0.026 m`, **-84.4%**) | **`0.558 m`** (**-66.2%**) |
| **SMG2 `twisty` (`SB4E01.s01`, warmup `5`)** | `1.001 m` | **`0.336 m`** | **`0.149 m`** (`0.023 m`, **-96.1%**) | **`0.224 m`** (`0.039 m`, **-94.3%**) | **`0.428 m`** (**-85.9%**) |
| **SMG2 `double-time` (`SB4E01.s03`, warmup `5`)** | `0.954 m` | **`0.389 m`** | **`0.121 m`** (`0.012 m`) | **`0.217 m`** (`0.035 m`) | **`0.420 m`** |
| **SMG1 `center` (`RMGE01.s03`, yaw `223.8°`, warmup `2`)** | `4.088 m` | `2.979 m` | `1.744 m` (`0.006 m`) | `1.265 m` (`0.051 m`, **-72.5%**) | `2.519 m` (dynamic bridge cam) |

### 7.2 First Live Closed-Loop SMG2 Dolphin Transfer (`SB4E01.s01` & `SB4E01.s03`, `dolphin_smg2_live_transfer_20261217.json`)

Extended [`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py) with `--course {sweet-sweet,twisty,double-time,center}`, `--calibrated-galaxy-air`, and SMG2 RAM `health/max_health` null-safety, then evaluated a `1.05M`-control `mask_obs=True` DR PPO policy (`24.17 m` sim) **live in patched `Dolphin.exe`** on genuine **Super Mario Galaxy 2 (USA)**:

| Live Dolphin Trial | Course / Savestate | Mode | Decisions Survived | Live Goal Progress | End 3D Disp |
| --- | --- | --- | ---: | ---: | ---: |
| `smg1_sweet_dr_pwm_calibrated` | SMG1 `RMGE01.s01` | `--pwm-analog -4.63° + cal` | **`98`** (dead@97; err halved `13.39 → 6.60 m`) | `9.29 m` | `28.86 m` |
| `smg2_twisty_s01_digital` | SMG2 `SB4E01.s01` | Digital 8-way + cal | `121` (dead@120) | `12.17 m` | `26.74 m` |
| **`smg2_twisty_s01_pwm`** | **SMG2 `SB4E01.s01`** | **`--pwm-analog` + cal** | **`180 / 180` (0 deaths, limit)** | **`22.71 m`** (**94% of sim!**) | **`22.92 m`** |
| **`smg2_double_time_s03_pwm_zeroshot`** | **SMG2 `SB4E01.s03` (2×)** | **`--pwm-analog` + cal (zero-shot)** | **`131`** (dead@130) | **`11.34 m`** | **`25.46 m`** |

### 7.3 Extended `6.29M`-Control Calibrated DR Training & Long-Horizon Live Dolphin Transfer with `DynamicCameraYawTracker` (`dolphin_calibrated_6m_live_transfer_20261217.json`)

Added an online grounded-velocity camera-yaw tracker (`DynamicCameraYawTracker`, `--dynamic-camera-yaw`) to [`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py), trained `sweet_cal_dr_6m.pt` (`20.82 m` sim) and `twisty_cal_dr_6m.pt` (**`111.91 m`** sim nominal / `110.85 m` at `-4.63°` yaw — **3.4×** above prior online PPO on Twisty with zero demonstrations) directly under the calibrated Galaxy physics + `mask_obs=True` + ramped DR (`6,291,456` controls/stage), and ran up to `1,000` live closed-loop decisions in patched `Dolphin.exe`:

| Live Dolphin Trial (`1,000` max decisions) | Course / Savestate | Decisions Survived | Live Goal Progress | End 3D Disp | Tracked Yaw (`init → final`, updates) |
| --- | --- | ---: | ---: | ---: | --- |
| **`smg1_sweet_6m_live_dyn_yaw`** | SMG1 `RMGE01.s01` | **`1,000 / 1,000`** (0 deaths) | `8.45 m` | `8.49 m` | `-4.63° → -2.48°` (`1`) |
| **`smg2_twisty_6m_live_dyn_yaw`** | **SMG2 `SB4E01.s01`** | **`515`** (dead@514) | **`40.43 m`** (new live record!) | **`46.92 m`** | `0.00° → +15.77°` (`47`) |
| **`smg2_double_time_6m_live_zeroshot`** | SMG2 `SB4E01.s03` (2×) | **`1,000 / 1,000`** (0 deaths) | `7.44 m` | `9.34 m` | `0.00° → +8.00°` (`1`) |
| `smg1_center_live_dyn_yaw_probe` | SMG1 `RMGE01.s03` | `40` (dead@39) | `1.60 m` | `18.24 m` | `223.8° → 223.8°` (`0`) |

- **Honest status:** `completed_star = False` on all 4 live runs; full retail-game completion still requires moving-platform clock phase synchronization against Dolphin RAM and policies that reliably solve the full 293–378 m course under `mask_obs=True` + calibrated physics.

### 7.4 Pure-Policy Full-Start Star Completions on Calibrated SMG2 `Twisty Trials` & Idle-Mirror Fix (`twisty_revcur_dolphin_completion_20261217.json`, `sweet_revcur_dolphin_completion_20261217.json`)

- **First pure-policy full-start star completions on genuine SMG2 `twisty_trials_original.json` (calibrated physics + `mask_obs=True` + DR, zero search, zero restores at evaluation):** [`tools/train_galaxy_reverse_curriculum_dolphin.py`](../tools/train_galaxy_reverse_curriculum_dolphin.py) reached **`376.6 m / 378.2 m`** deterministic (`1.6 m` from the star) and **`2/16` stochastic full-start star completions** (`308.5 m` mean across 16 unseen-seed episodes) after `36.7M` total GPU controls.
- **Live Dolphin `obs_mirror` freeze fix in [`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py):** previously, when the simulator mirror fell into the void (e.g., at decision `95`), its moving platforms and stage clock (`raw[:, 17]`) froze while real Dolphin Mario was still alive. Separating `mirror` (stepped with `idle_row` at spawn so moving platforms and clock never freeze) from `diag_mirror` lifted live SMG2 `SB4E01.s01` progress from `26.38 m → 38.55 m` (`40.55 m` best), while exposing two exact remaining blockers to live Dolphin star completion:
  1. `GpuReverseCurriculum._build_anchors` captured only `7/40` anchors on `twisty_trials_cal.json` and `3/36` on `sweet_sweet_cal.json` because `src/gpu_kernels.rs` does not yet mirror `jump_spin_drive` / `air_fall_max_speed`, causing CPU `mario-rl explore` routes to diverge early on GPU.
  2. In live SMG2 `SB4E01.s01`, Mario still dies around `z = -29..-34 m` (decisions `120–131`) due to a `~2.1 m` lateral carry/phase mismatch on the first rotating green gear (`z = -17.5 m`).

#### GPU PTX Rebuild & 36-Anchor Sweet Sweet Reverse Curriculum (`sweet_revcur_36a_dolphin_20261217.json`)

Rebuilding the CUDA PTX device kernel via `tools/build.ps1 -Gpu` restored bit-exact CPU-vs-GPU parity across both calibrated Galaxy courses (`sweet_sweet_cal.json`: `2,869/2,869` steps, **`max_pos_diff = 0.000000 m`, `won = True`**; `twisty_trials_cal.json`: `2,883/2,883` steps, **`max_pos_diff = 0.000985 m`, `won = True`**), enabling all **36/36** GPU reverse-curriculum anchors (`8.8 m → 293.0 m`). Adding per-stage decision budgets and a 64-episode sliding-window advancement gate in `tools/train_galaxy_reverse_curriculum_dolphin.py` lifted `sweet_sweet_cal.json` from `0` stage advances (`215` train wins) to **6 stage advances (`stage 35 → 29`, `45.8 m` from star, `5,590` real star completions in `32.77M` controls / `36.3 min`)**, while exposing that the Python-stepped training loop (`~15k ctrl/s`) should be moved into `--native-rollout --graphs --bf16` (`~300k ctrl/s`) to finish backing up all 36–60 stages across `Sweet Sweet`, `Twisty Trials`, and `Center of the Universe`.

#### Porting Reverse Curriculum to `--native-rollout --graphs --precision bf16`: 100% Pure-Policy Full-Start Completions on SMG1 Sweet Sweet & SMG2 Twisty Trials (`native_revcur_galaxy_100pct_20261217.json`)

Upgraded [`python/mario_rl/gpu_explore.py`](../python/mario_rl/gpu_explore.py) (`GpuReverseCurriculum`: 128-episode sliding-window advancement, per-stage `stage_decision_limit`, and raw 5D `controls` sequence replay) and enabled `--explore-route` inside [`tools/train_accelerated_ppo.py`](../tools/train_accelerated_ppo.py) with `--native-rollout --graphs --precision bf16` (`2,048` GPU envs, one vectorized `restore_many` per update, preserving CUDA Graph capture with `0` non-finite gradient norms and `134.7 MiB` peak VRAM):

| Genuine Retail Course (Calibrated) | Throughput (`ctrl/s`) | Wall Time | Final Stage | Spawn Train Wins | CPU Full-Start Greedy (16 eps) | CPU Full-Start Sampled (16 eps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SMG1 `sweet_sweet_cal.json`** (`scenario_1`, 36 anchors) | **`153k–213k`** (`14.2×` speedup) | `11.0 min` (`118.0M` ctrl) | **`0 / 36`** | `19,052 / 28,014` | **`100.0%` (`16/16`, `0%` deaths, `715` dec)** | **`100.0%` (`16/16`, `0%` deaths, `706.6` dec)** |
| **SMG2 `twisty_trials_cal.json`** (`spinning_spinning`, 40 anchors) | **`315,177`** (`21.0×` speedup) | **`5.5 min`** (`104.9M` ctrl) | **`0 / 40`** | `35,253 / 56,319` | **`100.0%` (`16/16`, `0%` deaths, `803` dec)** | **`100.0%` (`16/16`, `0%` deaths, `808.9` dec)** |
| SMG1 `center_of_the_universe_original.json` (`course_before_bowser`, 48 anchors) | `153,343` | `14.2 min` (`131.1M` ctrl) | `47 / 48` (`513.7 m`) | `0 / 162,566` | `0.0%` *(final anchor still `513.7 m` from switch goal due to replay hold cadence)* | `0.0%` |

- **`--mask-obs` inside `--native-rollout --graphs --precision bf16` & live 36-action Dolphin loading (`native_revcur_mask_dolphin_20261217.json`):** added `--mask-obs` to [`tools/train_accelerated_ppo.py`](../tools/train_accelerated_ppo.py) (captured directly inside `NativeRollout` CUDA Graphs, reaching **`337,972 ctrl/s`** on SMG2 `Twisty` `stage 39 → 12` and **`174,196 ctrl/s`** on SMG1 `Sweet Sweet` `closest = 68.3 m` / `224.7 m` progress) and enabled 36-action checkpoint loading (`[:, :5]`) in [`tools/dolphin_closed_loop.py`](../tools/dolphin_closed_loop.py). Live Dolphin runs (`err = None`) reached a new zero-shot SMG2 `Double Time` (`SB4E01.s03`) record of **`21.95 m`** (`95` dec), `19.47 m` (`129` dec) on `Twisty`, and `8.65 m` (`55` dec) on `Sweet Sweet` — confirming empirically that non-DR `100%` simulator policies still diverge earlier in live Dolphin (`7–22 m`) than DR-trained policies (`40.55 m` / `515` dec on SMG2, `1,000` zero-death dec on SMG1).
- **CUDA-Graphed Domain Randomization (`--obs-noise`, `--yaw-dr-deg` in [`python/mario_rl/rollout.py`](../python/mario_rl/rollout.py)) & `Center of the Universe` `--idle-steps 6000` unlock (`native_revcur_cuda_dr_dolphin_20261217.json`):**
  - Setting `--idle-steps 6000` fixed the Launch-Star truncation during `Center` anchor capture (`stage 47` dropped from `513.7 m → 10.505 m`), backing up **10 stages (`stage 47 → 37`, `222.4 m` from goal, `3,521` real completions)** at `77,517 ctrl/s`.
  - Injecting RAM position/velocity noise (`--obs-noise 1.0`) and per-env stick yaw rotation (`--yaw-dr-deg 5.0`) directly inside `NativeRollout` CUDA Graphs achieved **`341,816 ctrl/s`** on SMG2 `Twisty` (`46,848` train wins, `stage 39 → 10`, **`12.5%` (`2/16`) full-start sampled star completions** even before reaching `stage 0`) and **`230,142 ctrl/s`** on SMG1 `Sweet Sweet` (`11,774` train wins), lifting live Dolphin SMG1 survival **6×** over non-DR `sweet_mask_v1_live` (`55 → 332` decisions survived).
  - Resuming SMG2 `Twisty --mask-obs + CUDA-DR` from `stage 10 → 0` (`900 → 1,600` updates in `5.2 min` at **`292,721 ctrl/s`**, `24,465/36,300` full-start training wins, [`native_revcur_cuda_dr_v2_dolphin_20261217.json`](../benchmarks/native_revcur_cuda_dr_v2_dolphin_20261217.json)) achieved **`100.0%` greedy (`16/16`, `0%` deaths, `1,264` dec) and `31.25%` sampled (`5/16`) full-start star completions** under `--mask-obs` + DR, lifting live Dolphin `SB4E01.s01` progress from `19.33 m → 32.38 m` (`+67.5%`; `SB4E01.s03` zero-shot `19.89 m`, `RMGE01.s01` `327` dec / `8.39 m`).
  - **18 December 2026 follow-up (`Center` v5, `Sweet Sweet --mask-obs + CUDA-DR` v3, and `SB4E01.s01` rotating-gear mirror phase calibration; [`dolphin_gear_phase_calibration_20261218.json`](../benchmarks/dolphin_gear_phase_calibration_20261218.json)):**
    - `Center of the Universe` v5 (`1,200 → 4,200` updates, `550.5M` transitions, `74.2k ctrl/s`) remained blocked at `stage 37/48` (`step 4,378`, `222.35 m` from goal, `closest_landing_m = 193.82 m`, `0%` window win rate at the Launch Star inter-planetoid transition).
    - `Sweet Sweet --mask-obs + CUDA-DR` v3 (`2,100 → 3,500` updates, `458.8M` transitions, milder `--yaw-dr-deg 2.5 --obs-noise 0.5 --explore-advance-rate 0.25`) reduced `closest_landing_m` at `stage 26/36` from `49.33 m → 39.96 m` but stayed at `0%` window win rate across the moving cake gap.
    - Added `--mirror-phase-steps` and `--sync-mirror-scene-frame` to `tools/dolphin_closed_loop.py` and swept 16 live Dolphin trials across the `RotateCrossStep` 90°-symmetry period (`225` simulator steps at `0.20944 rad/s`). On `SB4E01.s01` (`initial_scene_frame = 128`), `phase = 0` set a new live SMG2 progress record of **`45.90 m` sampled** (`109` dec, `best_goal = 332.29 m`) and **`42.58 m` greedy** (`95` dec), outperforming all nonzero mirror phase shifts (`phase = 10 → 31.17 m`, `phase = 45 → 34.16 m`, `phase = 64 → 28.50 m`, `phase = 90..675 → 17.53..19.89 m`) because stepping `mirror` also shifts the policy's `sin/cos` episode-clock features out of distribution; on SMG1 `RMGE01.s01` (`initial_scene_frame = 1,323`), `--sync-mirror-scene-frame` lifted `Sweet Sweet` `--mask-obs + CUDA-DR` v3 live progress to **`13.65 m`** (`197` dec, `+62.7%` over v2 `8.39 m`).
    - **360° initial moving-platform phase DR (`--phase-dr-s 30.0`, [`dolphin_phase_dr30_twisty_20261218.json`](../benchmarks/dolphin_phase_dr30_twisty_20261218.json)):** implemented opt-in `PlayerPhysics.random_initial_phase_s` (`src/level.rs`, `src/sim.rs`, `physics_invariants` `8/8`) and `--phase-dr-s` in `tools/train_accelerated_ppo.py` (`306,121 ctrl/s`, `7.3 min`, `89–95%` live training win rate). **Correction, 21 December 2026:** the option moved only the clock and box platforms; the rotating prisms of Twisty and the belts of Sweet Sweet always started at angle zero, so the runs described here never saw other phases. Fine-tuning `Twisty` `best.pt` maintained **`100.0%` greedy (`16/16`, `0%` deaths, `782` dec)**, lifted CPU **sampled full-start completions `4.5×` (`12.5% → 56.25%`, `9/16`, `closest_goal_m_mean = 78.0 m`)**, and set a new live Dolphin `SB4E01.s01` **sampled** record of **`48.99 m`** (`130` dec; `phase = 135` `43.97 m`, `phase = 180` `42.59 m`, `completed_star = False`).
    - **Automatic `best.pt` checkpointing & `50.00 m` live Dolphin milestone ([`dolphin_stick_bestpt_twisty_20261218.json`](../benchmarks/dolphin_stick_bestpt_twisty_20261218.json)):** added periodic `best.pt` saving in `tools/train_accelerated_ppo.py` and trained `runs/native_revcur_twisty_stick_mask_clock_dr_v2` (`325,548 ctrl/s`, `8.2 min`), capturing **`100.0%` greedy (`16/16`, `0%` deaths, `790` dec) `best.pt` at update `1,000`**. Live in `Dolphin.exe` (`CENTER_OFFSET_Y = 0.45`), `best.pt` set a new all-time SMG2 `SB4E01.s01` record of **`50.00 m` greedy** (`--mirror-phase-steps 135`, `119` dec, `best_goal = 328.20 m`; `phase = 0` `46.11 m` with `mean_sim_err = 8.81 m`, sampled `43.38 m` with `7.23 m` err), while live star completion remains `False`.
    - **Retrained `galaxy_floor_stick = true` + `--mask-obs --mask-clock + CUDA-DR` ([`dolphin_stick_mask_clock_twisty_20261218.json`](../benchmarks/dolphin_stick_mask_clock_twisty_20261218.json)):** after rebuilding GPU PTX and re-solving `twisty_cal_explore.json` in `5.8 s` (`429k sps`), `runs/native_revcur_twisty_stick_mask_clock_dr_v1` (`316,118 ctrl/s`, `11.2 min`, `73,810 / 116,312` spawn wins) achieved **`100.0%` greedy full-start completions (`16/16`, `0%` deaths, `886` dec) at update `800`** and `89.06%` sliding-window win rate at update `1,600`. Live in `Dolphin.exe` (`CENTER_OFFSET_Y = 0.45`), greedy `SB4E01.s01` set a new all-time live SMG2 record of **`46.74 m`** (`127` dec, `--sync-mirror-scene-frame` `43.76 m`, `Double-Time` `mean_sim_err = 4.01 m`), with live star completion still `False`.
    - **Dolphin `CENTER_OFFSET_Y` (`0.60 → 0.45 m`) & SMG1 conveyor verification ([`dolphin_center_offset_and_conveyor_cal_20261218.json`](../benchmarks/dolphin_center_offset_and_conveyor_cal_20261218.json)):** paired probing on `RMGE01.s01` verified exact SMG1 conveyor speed (`4.800 m/s` Dolphin vs `4.800 m/s` simulator) and isolated a `+150 mm` vertical offset in `tools/dolphin_closed_loop.py` (`CENTER_OFFSET_Y = 0.60` instead of `body_radius = 0.45 m`). Correcting `CENTER_OFFSET_Y = 0.45` dropped vertical parity error across standing, running, and jump apex from `149.9 mm → 0.1 mm`, reduced settled SMG2 `Twisty` run error at `t = 27` from `15.51 cm → 3.98 cm`, and increased live survival of existing policies (`Twisty` greedy `95 → 130` dec, `Sweet Sweet` `197 → 288` dec, `mean_sim_err = 7.91 m`).
    - **Paired SMG2 rotating-prism adhesion calibration (`galaxy_floor_stick`, [`galaxy_rotating_prism_adhesion_dolphin_20261218.json`](../benchmarks/galaxy_rotating_prism_adhesion_dolphin_20261218.json)):** live Dolphin probing on `SB4E01.s01` (`RotatePrismStepB`, `0.2082 rad/s` measured vs `0.2094 rad/s` imported) revealed that Galaxy mode lacked grounded floor-normal gravity projection, causing a `5×` artificial downhill slide (`3.947 m/s` vs Dolphin `0.785 m/s`, falling off after `29/60` idle steps). Opt-in `PlayerPhysics.galaxy_floor_stick = true` (`src/level.rs`, `src/sim.rs`, `tools/dolphin_closed_loop.py --calibrated-galaxy-air`, `physics_invariants` `7/7`) dropped idle tangential speed to `0.946 m/s`, cut 60-step idle mean 3D error **`-61.6%`** (`5.550 → 2.132 m`) and final 3D error **`-87.4%`** (`16.703 → 2.108 m`, flat across 2 s of rotation), and improved grounded retention from `29/60 → 56/60` without altering legacy `126/126` recordings.
    - **Clock-invariant `--mask-obs --mask-clock + CUDA-DR` ([`dolphin_mask_clock_twisty_20261218.json`](../benchmarks/dolphin_mask_clock_twisty_20261218.json)):** added `--mask-clock` (zeroing slot `17` and the 11-dim `sin/cos` + `seconds/60` clock tail in `Featurizer` and `tools/dolphin_closed_loop.py`) and trained SMG2 `Twisty` (`1,600` updates, `209.7M` transitions, `125k ctrl/s`) to **`stage 0/40`** with **`89.84%` sliding-window full-start win rate** (`56,573 / 108,756` spawn wins; `18.75%` sampled CPU eval at update `800`, `12.5%` at `1,600`) using geometry/raycast + state alone. In 11 live Dolphin trials, removing the clock eliminated the OOD phase-shift degradation: `phase = 135` greedy jumped from `19.74 m → 42.57 m` (**`+115.6%`**, beating `phase = 0` `31.08 m` by `+37.0%`, `mean_sim_err = 12.96 m` vs `18.25 m`), `--sync-mirror-scene-frame` (`phase = 64`) sampled jumped from `28.50 m / 67 dec → 42.08 m / 246 dec` (**`3.67×`** survival), and `SB4E01.s03` zero-shot improved with `--sync-mirror-scene-frame` (`20.02 m` vs `19.30 m`). Live Dolphin star completion remains `False` (`42–46 m` rotating-gear crossing bottleneck).
