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
