# Action-Space Parameterizations & Cross-Project Benchmark Protocols

**Modules:** [`python/mario_rl/action_heads.py`](../python/mario_rl/action_heads.py) · [`python/mario_rl/cross_project_protocol.py`](../python/mario_rl/cross_project_protocol.py)  
**Runners:** [`tools/benchmark_action_spaces.py`](../tools/benchmark_action_spaces.py) · [`tools/run_cross_project_benchmark.py`](../tools/run_cross_project_benchmark.py) · [`tools/benchmark_ppo_vs_btr_fair.py`](../tools/benchmark_ppo_vs_btr_fair.py)  
**Tests:** [`tests/test_action_heads.py`](../tests/test_action_heads.py) · [`tests/test_cross_project_protocol.py`](../tests/test_cross_project_protocol.py)  
**Reports:** [`benchmarks/action_space_gpu_20261216.json`](../benchmarks/action_space_gpu_20261216.json) · [`benchmarks/cross_project_protocol_20261216.json`](../benchmarks/cross_project_protocol_20261216.json) · [`benchmarks/ppo_vs_btr_fair_20261216.json`](../benchmarks/ppo_vs_btr_fair_20261216.json)

---

## 1. Discrete Action-Space Factorizations

Orbit maps every policy action to the 5-float simulator control contract `[stick_x, stick_y, jump, crouch, spin]` (with tap semantics on `jump`/`spin` via `controls_to_held` over `repeat = 2`). Direction indices align directly with [`mario_rl.wrappers.DIRECTIONS`](../python/mario_rl/wrappers.py) with **zero level-specific coordinate rotation**:

| Arm | Parameterization | Output Logits | Joint Combinations | Notes |
| --- | --- | ---: | ---: | --- |
| `flat:compact21` | Monolithic `Categorical(21)` | 21 | 21 | Orbit default vector preset (`idle`, 8 run, 8 jump+run, jump, crouch, spin, fwd+spin). |
| `flat:platformer54` | Monolithic `Categorical(54)` | 54 | 54 | Expanded preset adding crouch+jump, directional spin, jump+spin, directional crouch. |
| `factorized` | `MultiDiscrete([9, 2, 2, 2])` | **15** (9 + 2 + 2 + 2) | **72** | Independent direction (`0=neutral, 1..8=DIRECTIONS`) and binary `jump`, `crouch`, `spin` Bernoulli heads. Exact factorized log-prob & entropy sums. |
| `hierarchical` | Autoregressive `(macro_7, dir_9)` | 16 (7 + 9) | 55 | Samples macro mode (`idle`, `move`, `jump`, `crouch`, `spin`, `jump+crouch`, `jump+spin`) then direction conditioned on a 32-d macro embedding; `dir` log-prob and entropy are strictly masked when `macro == idle`. |

### Exact Truncation-Aware GAE (`compute_gae_truncated`)

Time-limit or idle truncations are separated from physical deaths/goal terminations (`advantages_with_truncation` / `compute_gae_truncated`):
- On true termination (`terminated[t] == True`): bootstrap $V(s_{t+1})$ is zeroed and eligibility trace resets.
- On timeout/idle truncation (`truncated[t] == True` and `terminated[t] == False`): $V(s_{t+1})$ is evaluated on the **pre-reset observation** (`GpuBatchEnv.step_autoreset`'s `reached` buffer) and bootstrapped with $\gamma$, while `trace_continue = ~(terminated | truncated)` still cuts the GAE recursion cleanly at episode boundaries.

---

## 2. Controlled Multi-Seed GPU Benchmark (`action_space_gpu_20261216.json`)

All arms used identical GPU PPO settings on an **NVIDIA GeForce RTX 4070 Laptop GPU**: 95-feature input (64 native floats + 20 body-frame lidar rays `12.0 m` + 10 clock harmonics + elapsed time), `RunningStat` observation normalization, `2,048` parallel `GpuBatchEnv` instances, `32` decisions/update × `50` updates (`6,553,600` controls/seed), `minibatch = 8,192`, `hidden = 256`, and strict native `success` evaluation over `32` unseen-seed (`seed + 1000`) episodes per evaluation mode.

### 2.1 Authored Levels (5 Seeds: `42..46`)

| Level | Arm | Logits / Card | Controls/s (mean) | Train Native Wins (total) | Best Train Dist (m) | Det Eval Success (mean / IQM) | Mean Det Norm Entropy (Collapsed Seeds) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tutorial.json` (`main`) | `flat:compact21` | 21 / 21 | **701,217** | 0 | 4.54 | 0.0% / 0.0% | 0.597 (0/5) |
| `tutorial.json` (`main`) | `flat:platformer54` | 54 / 54 | 665,120 | 54 | **1.00** | 0.0% / 0.0% | 0.411 (0/5) |
| `tutorial.json` (`main`) | **`factorized`** | **15 / 72** | 531,130 | **8,908** | **1.00** | **20.0%** / 0.0% | 0.473 (1/5) |
| `tutorial.json` (`main`) | `hierarchical` | 16 / 55 | 601,124 | 11 | 1.08 | 0.0% / 0.0% | 0.199 (4/5) |
| `twisty_trials.json` (`spinning_spinning`) | `flat:compact21` | 21 / 21 | **481,251** | 0 | **65.54** | 0.0% / 0.0% | 0.746 (0/5) |
| `twisty_trials.json` (`spinning_spinning`) | `flat:platformer54` | 54 / 54 | 459,827 | 0 | 74.32 | 0.0% / 0.0% | 0.697 (0/5) |
| `twisty_trials.json` (`spinning_spinning`) | `factorized` | 15 / 72 | 410,318 | 0 | 73.80 | 0.0% / 0.0% | 0.780 (0/5) |
| `twisty_trials.json` (`spinning_spinning`) | `hierarchical` | 16 / 55 | 440,893 | 0 | 74.43 | 0.0% / 0.0% | 0.693 (0/5) |

### 2.2 Local Retail Course Comparison (`twisty_trials_original.json`, 3 Seeds: `42..44`, Local-Only Level JSON)

*Provenance note: the retail SMG2 file was referenced externally from a local disc import (`retail_local_only: true`) and is not versioned in this repository.*

| Arm | Controls/s (mean) | Train Native Wins | Best Train Dist (m) | Det Eval Success | Mean Det Norm Entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flat:compact21` | 381,581 | 0 | 320.79 | 0.0% | 0.682 (0/3 collapsed) |
| `flat:platformer54` | **433,875** | 0 | 306.45 | 0.0% | 0.615 (0/3 collapsed) |
| `factorized` | 382,155 | 0 | 305.76 | 0.0% | 0.658 (0/3 collapsed) |
| `hierarchical` | 382,039 | 0 | **299.22** | 0.0% | 0.697 (0/3 collapsed) |

**Analysis:**
1. On short-to-medium platforming (`tutorial.json`), `factorized` (`MultiDiscrete([9,2,2,2])`) learns dramatically faster than monolithic heads (`8,908` training star collections across 5 seeds vs `54` for `platformer54` and `0` for `compact21`) because independent action heads assign credit cleanly per button without paying the logit overhead of a 54-way softmax. By contrast, `hierarchical` suffered greedy mode collapse on `4/5` seeds (`mean normalized entropy = 0.199`).
2. On long sparse courses (`twisty_trials.json` and ~340 m `twisty_trials_original.json`), changing only the action head yields **0 wins** under spawn-only PPO (`closest ≈ 65–74 m` / `299–321 m`). Solving long sparse stages requires Orbit's state-based exploration and reverse curriculum (`--gpu-explore` / `--explore-route` in [GPU](GPU.md#gpu-native-exploration-archive-and-reverse-curriculum-13-december-2026)).

---

## 3. Cross-Project Protocol Harmonization (`cross_project_protocol_20261216.json`)

![GPU Action Heads, MARL Race Elo Tournament & CTDE Coop/Tag Study](media/fig_action_heads_and_marl_20261216.png)

### Coupling `--action-head factorized` with `--gpu-explore` in `tools/train_accelerated_ppo.py`

`tools/train_accelerated_ppo.py` exposes `--action-head {flat,factorized,hierarchical}` directly alongside `--gpu-explore` and `--explore-route` (using `ActionHeadPolicy` + truncation-aware `compute_gae_truncated` on `GpuBatchEnv`). Short 15-update GPU verification on `levels/twisty_trials.json` (`512` envs, `491,520` controls, [`accelerated_ppo_factorized_gpu_explore_20261216.json`](../benchmarks/accelerated_ppo_factorized_gpu_explore_20261216.json)):

| Arm (`--gpu-explore`) | Controls/s | Closest Landing (m) | Successes |
| --- | ---: | ---: | ---: |
| `--action-head flat` | 117,429 | 23.608 | 0 |
| `--action-head factorized` | 101,704 | 57.401 | 0 |

| Track | Source Protocol | Metrics Implemented in [`cross_project_protocol.py`](../python/mario_rl/cross_project_protocol.py) | Measured Highlight |
| --- | --- | --- | --- |
| **Track 1** | `RL-Experiments-Lab` | Multi-seed IQM, 95% percentile bootstrap CI, dual unseen-seed `stochastic`/`deterministic` eval, `action_collapse_metrics` | Quantified `hierarchical` greedy collapse (`4/5` seeds, `H_norm = 0.199`) vs healthy `factorized` entropy (`0.473`) and `0` collapsed seeds in `twisty_trials`. |
| **Track 2** | `mario64ds-rl` | `strict_completion_summary` (timeout survival never counts as goal completion), matched-budget value vs policy parity | At an exact `655,360`-control budget (`num_envs=256, updates=40` on `tutorial.json`, `seed=42`), `ppo:factorized` reached **`100.0%` det / `100.0%` stoch** (`+37.25` return, `83,492` ctrl/s) vs **`0.0%`** for both `ppo:flat:compact21` (`-4.20`, `116,851` ctrl/s) and CPU `iqn_munchausen:compact21` (`-3.05`, `3,321` ctrl/s). |
| **Track 3** | `rl-multi_marl-competition` | `payoff_matrix_summary`, `wilson_ci`, exact `two_sided_binomial_p`, order-invariant `bradley_terry_elo` | Slot-swapped `race` tournament Elo: `IPPO (1479.69)` > `MAPPO (1144.42)` ≈ `COMM_MAPPO (1106.06)` >> `Random (269.84)`. |

---

## 4. Fair Matched-Budget Multi-Seed PPO vs BTR Comparison (`ppo_vs_btr_fair_20261216.json`)

To eliminate the single-seed CPU-throttled bias of the earlier Track 2 probe, [`tools/benchmark_ppo_vs_btr_fair.py`](../tools/benchmark_ppo_vs_btr_fair.py) compares on-policy GPU PPO (`ppo:compact21`, `ppo:factorized`) against properly configured CUDA off-policy **BTR** (`btr:compact21` — `ValueAgent`: IQN + Munchausen + 3-step PER + `NoisyLinear` + spectral normalization, `batch_size = 256`, `lr = 1.5e-4`, `target_interval = 250`) under **strictly identical contracts**:
- **Exact physical budget:** `1,048,576` controls (`524,288` decisions at `step_repeat = 2`) per seed across **3 seeds (`42, 43, 44`)** on `levels/tutorial.json` (`main`), RTX 4070 Laptop GPU.
- **Identical observations & reward:** 95-float lidar + clock vector (`sun.Featurizer`) and Orbit's exact `Progress` reward contract.
- **Strict unseen-seed evaluation:** `32` episodes at `seed + 1000` for both deterministic and stochastic policies (timeout survival never counts as goal completion).

![Fair PPO vs BTR Comparison and 3D MARL Collision Study](media/fig_ppo_vs_btr_fair_20261216.png)

| Arm (Family) | Budget / Seed | Grad Updates / Seed | Throughput (ctrl/s) | Wall Time / Seed | Train Native Wins (3 seeds) | Det Eval Success (mean / IQM) | Stoch Eval Success (mean / IQM) | Det Mean Return (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`btr:compact21`** (off-policy CUDA) | 1,048,576 | **4,079** | 4,852.5 | 216.3 s | **9,073** (`1952`, `5519`, `1602`) | **100.0% / 100.0%** (`3/3` seeds) | **100.0% / 100.0%** (`3/3` seeds) | **+36.38** [`+35.91`, `+37.12`] |
| **`ppo:factorized`** (on-policy GPU) | 1,048,576 | 768 | 85,018.3 | 12.3 s | 4,052 (`4017`, `2`, `33`) | 33.3% / 16.7% (`1/3` seeds) | 33.3% / 16.7% (`1/3` seeds) | +9.46 [`-4.69`, `+37.24`] |
| **`ppo:compact21`** (on-policy GPU) | 1,048,576 | 768 | **114,618.7** | **9.2 s** | 0 (`0`, `0`, `0`) | 0.0% / 0.0% (`0/3` seeds) | 0.0% / 0.0% (`0/3` seeds) | -12.86 [`-24.86`, `-4.21`] |

**Key empirical conclusion:**
1. **Sample efficiency (matched environment controls):** CUDA **BTR (`compact21`)** decisively outperforms both PPO arms — solving **`3/3` seeds (`100.0%` deterministic and `100.0%` stochastic, `96/96` episodes in `50–52` decisions)** even with the monolithic `compact21` head, because prioritized 3-step replay reuses trajectories for **5.3× more gradient updates** (`4,079` vs `768`) per identical physical budget.
2. **Wall-clock / compute efficiency:** GPU PPO runs **17.5×–23.6× faster** in wall-clock time (`9.2–12.3 s/seed` vs `216.3 s/seed`), confirming the classical on-policy vs off-policy frontier: use **BTR** when environment steps are expensive/scarce, and **factorized GPU PPO** when massive parallel simulation throughput dominates wall-clock time.
3. **Vectorized PER replay optimization (`Replay.add_batch` + `NStep.append_batch`):** Replacing per-transition segment-tree updates with contiguous batched insertion in [`python/mario_rl/value_learning.py`](../python/mario_rl/value_learning.py) accelerated CUDA BTR on seed 42 (`1,048,576` controls, authored `tutorial.json`) from **`5,074.8 ctrl/s` (`206.6 s`) to `9,451.0 ctrl/s` (`110.9 s`, `1.86×` speedup)** while preserving **`100.0%` det / `100.0%` stoch** completion ([`marl_heterogeneous_curriculum_and_btr_speedup_20261216.json`](../benchmarks/marl_heterogeneous_curriculum_and_btr_speedup_20261216.json)).
4. **BTR that stays on the card (24 December):** [`python/mario_rl/value_tensor.py`](../python/mario_rl/value_tensor.py) keeps the n-step queues, the prioritized replay and the updates in tensors, and launches the updates as one captured graph. An update of 256 transitions with 256 units went from 37.5 to 1.6 ms, and storing one step of 4,096 environments from 80 to 4.6 ms. With 1,024 units the arithmetic itself is the limit: 44 ms became 30 ms, or 12 ms in `bf16`. The whole loop went from about 3,100 to 13,500 controls per second, both measured while another training used the computer. With 256 environments and the same 1,048,576 controls it finishes `tutorial.json` in **`3/3` seeds (100% deterministic and stochastic)**, like the reference. With 1,024 environments it runs faster but only `2/3` seeds finish in that budget, and `3/3` with three times the controls ([`btr_on_card_20261224.json`](../benchmarks/btr_on_card_20261224.json)). Run it with `--arms btr_card:compact21 --card-envs 256`.
