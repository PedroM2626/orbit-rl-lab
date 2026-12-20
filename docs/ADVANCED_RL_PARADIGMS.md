# Advanced RL Paradigms, Geometric Deep Learning, MARL Value Decomposition & Symbolic Control

Updated on 20 December 2026. All experiments use genuine simulator rollouts (`levels/sweet_sweet_original.json` for single-agent SMG1 benchmarks and `levels/tutorial.json` for 4-agent `MarlBatchEnv` benchmarks) with zero synthetic datasets.

![Advanced RL Paradigms Benchmark Summary](media/fig_advanced_rl_paradigms_20261220.png)

## 1. Implemented Modules & Verified Mathematical Invariants

All 12 paradigms are implemented as modular, self-contained components in `python/mario_rl/` and verified by `tests/test_advanced_paradigms.py` (**7/7 PASS**):

| Module | Paradigms | Verified Mathematical Invariant |
| --- | --- | --- |
| [`python/mario_rl/geometric_gnn.py`](../python/mario_rl/geometric_gnn.py) | `EntityGNNPolicy` (MPNN), `EntityAttentionPolicy` (Object Tokens), `EGNNPolicy` (Geometric Deep Learning, Satorras et al. 2021) | Exact 3D SE(3) invariance (`max_logit_diff = 5.59e-9`, `max_value_diff = 6.56e-7`) and SO(3) steering equivariance (`7.65e-7`) |
| [`python/mario_rl/marl_value_decomp.py`](../python/mario_rl/marl_value_decomp.py) | `IDQN`, `VDN`, `QMIX`, `QPLEX`, `COMA` | QMIX strict monotonicity (`dQ_tot / dQ_i >= 0`), QPLEX exact IGM (`Q_tot(argmax Q_i) >= Q_tot(u)`), COMA zero-mean counterfactual baseline (`E_pi[A^a] = 0`) |
| [`python/mario_rl/dreamer_full.py`](../python/mario_rl/dreamer_full.py) | `FullDreamerAgent` (Categorical RSSM + Latent Imagination Actor-Critic) | Straight-through discrete latents, KL balancing (`0.8 / 0.2`) + `free_bits = 1.0`, symlog targets, `H`-step imagination `V_lambda` returns |
| [`python/mario_rl/offline_bql.py`](../python/mario_rl/offline_bql.py) | `BQLLearner` (Thompson & UCB), `BCLearner`, `DiscreteCQLLearner`, `IQLLearner`, `DiscreteBCQLearner` | BQL non-zero epistemic posterior std via frozen randomized priors, IQL exact expectile asymmetry (`L_pos / L_neg = 4.0` at `tau = 0.8`), BCQ non-empty support masking |
| [`python/mario_rl/evolution_symbolic.py`](../python/mario_rl/evolution_symbolic.py) | `NEATEvolver`, `CMAESOptimizer`, `SymbolicGPEvolver` | NEAT innovation-tracked add-node/add-conn mutations & speciation, CMA-ES 6D sphere convergence (`< 0.15`), SymbolicGP finite tree evaluation & formula export |

---

## 2. Offline RL & Perturbation Benchmark Matrix ([`offline_rl_matrix_20261220.json`](../benchmarks/offline_rl_matrix_20261220.json))

Five genuine dataset regimes (`16,384` transitions each on SMG1 `sweet_sweet_original.json`, 3 seeds, 400 gradient steps, frozen greedy eval):

| Dataset Regime | BC (m) | CQL (m) | IQL (m) | BCQ (m) |
| --- | ---: | ---: | ---: | ---: |
| **Random** | `0.02 ± 0.03` | `2.21 ± 3.11` | `2.91 ± 4.11` | **`15.95 ± 5.54`** |
| **Suboptimal** | `15.37 ± 0.00` | `15.37 ± 0.00` | `15.37 ± 0.00` | **`20.18 ± 3.52`** |
| **Expert** (single narrow route) | `4.95 ± 0.01` | `4.96 ± 0.00` | `4.96 ± 0.00` | `4.96 ± 0.00` |
| **Mixed** (50% subopt + 50% expert) | `18.44 ± 1.11` | `20.21 ± 3.46` | **`21.98 ± 0.00`** | `17.61 ± 1.38` |

**Perturbed Regime** (`obs_noise_std = 0.05`, `action_slip_prob = 0.10`, evaluated under matching perturbations):

| Method | Mean Progress (m) | Peak Progress (m) |
| --- | ---: | ---: |
| **DAgger** (interactive teacher relabeling) | **`21.29 ± 0.44`** | `22.70` |
| **IQL** (offline expectile + AWR) | `20.70 ± 0.47` | `22.70` |
| **O2O** (IQL offline → online fine-tuning) | `20.58 ± 0.20` | `21.98` |

**Key findings:**
- Support-constrained **BCQ** dominates low-quality datasets (**Random** `15.95 m` vs BC `0.02 m`; **Suboptimal** `20.18 m`), while **IQL** achieves the highest zero-variance stitching on **Mixed** (`21.98 ± 0.00 m`).
- Single-trajectory **Expert** replays suffer severe covariate shift (`4.96 m` across all 4 offline learners) because narrow demonstrations contain zero recovery states; mixing suboptimal coverage recovers **`+343%`** (`4.96 → 21.98 m`).
- Under observation noise and action slips, interactive **DAgger** leads (`21.29 m`), with offline **IQL** closely trailing (`20.70 m`) and **O2O** delivering the lowest cross-seed variance (`±0.20 m`).

---

## 3. Representations & Geometric Deep Learning ([`representations_gdl_20261220.json`](../benchmarks/representations_gdl_20261220.json))

Five representation families trained with matched PPO on genuine SMG1 `sweet_sweet_original.json` (3 seeds):

| Representation | Input Modality | Mean Progress (m) | Peak (m) | Params | Mean Train Time |
| --- | --- | ---: | ---: | ---: | ---: |
| **MLP** | Vector + 12-ray LiDAR | **`20.37 ± 3.30`** | `26.55` | `29,462` | `14.5 s` |
| **CNN** | Native 3D 64×64 RGB | `17.47 ± 4.28` | `22.90` | `94,182` | `10.5 s` |
| **GNN** (`EntityGNNPolicy`) | 14-node 3D object graph | `16.99 ± 2.04` | `21.28` | `134,806` | `33.3 s` |
| **Attention** (`EntityAttentionPolicy`) | 3D object tokens | `15.81 ± 0.62` | `16.84` | `153,622` | `32.6 s` |
| **Equivariant GNN** (`EGNNPolicy`) | 3D geometric E(3) graph | `15.79 ± 0.60` | `17.16` | `153,048` | `37.0 s` |

**Key findings:**
- At short budgets (`46k` transitions), compact **MLP (Vector + LiDAR)** converges fastest (`20.37 m`), whereas **Equivariant GNN** and **Object-Token Attention** cut cross-seed variance by **`5.5×`** (`±0.60 m` vs `±3.30 m` MLP and `±4.28 m` CNN).
- The SE(3) symmetry audit confirms `EGNNPolicy` is mathematically rotation/translation invariant (`5.59e-9` max logit diff, `6.56e-7` max value diff, `7.65e-7` 3D steering equivariance error).

---

## 4. MARL Value Decomposition & Counterfactuals ([`marl_value_decomp_20261220.json`](../benchmarks/marl_value_decomp_20261220.json))

Five multi-agent learners evaluated on `MarlBatchEnv` (`levels/tutorial.json`, `16` arenas × `4` agents, 3 seeds):

| Algorithm | `coop_switch` Team Return | `race` Team Return | `race` Win Rate |
| --- | ---: | ---: | ---: |
| **IDQN** | **`14.71 ± 10.19`** | `2.71 ± 0.67` | `0.0%` |
| **QMIX** | `14.27 ± 9.50` | `0.79 ± 0.09` | `0.0%` |
| **QPLEX** | `10.85 ± 11.02` | `0.90 ± 0.68` | `0.0%` |
| **VDN** | `6.64 ± 5.37` | **`9.58 ± 9.62`** | **`33.3%`** |
| **COMA** | `1.83 ± 0.20` | `0.36 ± 0.51` | `0.0%` |

**Key findings:**
- In cooperative `coop_switch`, **IDQN** (`14.71`) and monotonic **QMIX** (`14.27`) lead ahead of **QPLEX** (`10.85`), while on-policy **COMA** suffers from high variance at short sample budgets (`1.83`).
- In `race`, additive **VDN** (`9.58`, `33.3%` full-arena win rate) outperforms heavier hypernetwork mixers (`QMIX`/`QPLEX`) due to faster credit assignment with fewer mixing parameters.

---

## 5. FullDreamer, Bayesian Q-Learning, Neuroevolution & Symbolic GP ([`dreamer_bql_evo_symbolic_20261220.json`](../benchmarks/dreamer_bql_evo_symbolic_20261220.json))

Six paradigms evaluated on genuine SMG1 `sweet_sweet_original.json` (3 seeds):

| Paradigm | Mean Progress (m) | Peak (m) | Wall Time (3 seeds) | Notable Structural Metric |
| --- | ---: | ---: | ---: | --- |
| **SymbolicGP** | **`23.73 ± 1.13`** | **`24.92`** | `71.5 s` | Only `15` AST nodes (closed-form formula) |
| **CMA-ES** | `21.87 ± 1.03` | `23.08` | **`8.9 s`** | `33`-param linear-tanh controller |
| **NEAT** | `21.31 ± 1.40` | `23.16` | `154.5 s` | `0.7` hidden nodes, `85.3` enabled conns |
| **BQL (Thompson)** | `15.87 ± 0.50` | `16.55` | `22.9 s` | `K = 5` heads + randomized priors |
| **FullDreamer** | `8.19 ± 7.49` | `19.81` | `108.3 s` | Categorical RSSM + `H = 10` imagination |
| **BQL (UCB)** | `0.00 ± 0.00` | `0.00` | `29.7 s` | Optimistic cliff over-exploration collapse |

**Discovered closed-form Symbolic GP control law (`24.92 m` peak, `15` AST nodes):**
```text
stick_x = tanh(dx)
stick_z = tanh(pdiv(vy, vy) - 1.30)
jump    = (if(tanh(gdist) < dz ? 1.96 : (fz + tanh(fx))) > 0)
```

**Key findings:**
- Compact black-box/symbolic policies (**SymbolicGP** `23.73 m`, **CMA-ES** `21.87 m` in `8.9 s`, **NEAT** `21.31 m`) excel on short-horizon 3D platforming without gradient instability.
- **BQL Thompson Sampling** (`15.87 ± 0.50 m`) vastly outperforms **BQL UCB** (`0.00 m`), illustrating that optimistic UCB (`mean + std`) systematically drives agents off lethal platform edges into high-uncertainty void regions, whereas temporally consistent Thompson Sampling explores safely.
- **FullDreamer** reaches `19.81 m` peak from only `7,168` real transitions via latent imagination rollouts, though its 3-seed variance (`±7.49 m`) remains high at tiny data budgets.

## Reproduction

```powershell
python -m unittest tests/test_advanced_paradigms.py -v
python tools/benchmark_offline_matrix.py
python tools/benchmark_representations_gdl.py
python tools/benchmark_marl_decomp.py
python tools/benchmark_dreamer_bql_evo.py
```
