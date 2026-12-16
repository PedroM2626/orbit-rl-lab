# Multi-Agent Reinforcement Learning (MARL)

**Module:** [`python/mario_rl/marl.py`](../python/mario_rl/marl.py) · **Trainer:** [`tools/train_marl.py`](../tools/train_marl.py) · **Tests:** [`tests/test_marl.py`](../tests/test_marl.py) · **Report:** [`benchmarks/marl_benchmark_20261216.json`](../benchmarks/marl_benchmark_20261216.json)

Orbit provides a batched Markov Game / Dec-POMDP runtime (`MarlBatchEnv`) that runs `K` independent physical arenas of `M` concurrent bodies (`K × M` total slots) on either CPU Rayon (`BatchEnv`) or CUDA (`GpuBatchEnv`).

---

## 1. Interaction Modes

| Mode | Agent Roles | Shared Arena State | Termination & Reward Structure |
| --- | --- | --- | --- |
| **`race`** | `M` homogeneous competitors | Shared goal star & episode clock | Dense grounded approach shaping (`0.08 × gain`), `-2.0` fall/death penalty (individual slot respawns), `+20.0` goal bonus; arena ends when any agent collects the goal (`winners` marks winning slot) or hits `max_steps`. |
| **`coin_hoard`** | `M` resource competitors | Shared coin bitmask `coins_remaining[K, C]` | Nearest valid agent claims uncollected coins within `coin_radius = 1.6 m` (`+5.0` claimer reward, marks coin unavailable to rivals); `+10.0` arena winner bonus on episode end when all coins are claimed or on timeout. |
| **`tag`** | Agent `0` **Pursuer** vs Agents `1..M-1` **Runners** | Alive runner bitmask `agent_alive[K, 1..M-1]`, `tag_grace_steps = 10` | After grace warmup, captures within `tag_radius = 1.75 m` pay `+15.0` to Pursuer and `-15.0` to tagged Runner; uncaptured Runners earn `+0.02/step` survival + goal escape (`+15.0` runner / `-10.0` pursuer). Arena ends on full capture, escape, or timeout. |
| **`coop_switch`** | `M` cooperative teammates | Switch bitmask `switches_active[K, S]`, `goal_unlocked[K]` | Touching each unactivated switch (`switch_radius = 2.0 m`) pays `+3.0` shared discovery bonus; activating all `S` switches unlocks the goal (`+5.0` shared bonus); reaching the unlocked goal pays `+20.0` equally to all `M` agents. |

### Observation & Centralized State Spaces

- **Local observation $o_i$** (`local_obs_dim` per agent):
  1. Native 64-float physics vector (`obs[0:64]`),
  2. Body-frame 12-ray lidar normalized to `[0, 1]` (`12` floats, `12.0 m` range),
  3. Mode self features (`13` floats: episode fraction, pursuer role flag, alive flag, goal-unlock flag, normalized score, target delta/distance, goal delta/distance),
  4. Distance-sorted relative kinematics of the $M - 1$ other agents in the same arena (`10` floats per neighbor: $\Delta x, \Delta y, \Delta z, \Delta v_x, \Delta v_y, \Delta v_z, d, \text{role}, \text{alive}, \Delta \text{score}$),
  5. Agent slot one-hot identity ($M$ floats).
- **Centralized global state $s_{\text{global}}$** (`global_state_dim` per arena):
  Concatenation of all $M$ agents' kinematics, health, goal displacements, roles, alive flags, and scores (`16 × M` floats) plus `10` arena-wide summary scalars (time fraction, goal unlock, coins/switches remaining, alive fraction, max/mean scores, min/max goal distances).

Pre-reset terminal/truncated states (`next_obs`, `next_global_state`) are captured *before* synchronous arena reset so truncated episodes bootstrap $V(s_{t+1})$ accurately via [`compute_gae_truncated`](../python/mario_rl/action_heads.py).

---

## 2. Architectures (`IPPO`, `MAPPO`, `CommMAPPO`)

Following the architectural taxonomy of [`rl-multi_marl-competition`](ACTION_SPACES_AND_PROTOCOLS.md#3-cross-project-protocol-harmonization-cross_project_protocol_20261216json):

1. **`IPPOPolicy`**: Decentralized actor $\pi(a_i \mid o_i)$ and decentralized critic $V(o_i)$. Homogeneous modes use parameter sharing; `tag` trains separate Pursuer and Runner networks.
2. **`MAPPOPolicy` (CTDE)**: Decentralized actor $\pi(a_i \mid o_i)$ paired with a centralized critic $V(s_{\text{global}}, \text{id}_i)$ during training.
3. **`CommMAPPOPolicy` (CTDE + Mean-Field Comm)**: Local encoder $h_i = \text{enc}(o_i)$ generates latent messages $u_j = W_{\text{msg}}(h_j)$ aggregated into a strictly permutation-invariant mean-field message excluding self:
   $$m_i = \frac{1}{\max(M - 1, 1)} \sum_{j \neq i} u_j$$
   The actor conditions on $[h_i, m_i]$ while the critic remains centralized $V(s_{\text{global}}, \text{id}_i)$. Permutation invariance with respect to opponent ordering is directly asserted in [`test_comm_mappo_permutation_invariance`](../tests/test_marl.py).

---

## 3. Empirical Results (16 December 2026)

All measurements below were run on an **NVIDIA GeForce RTX 4070 Laptop GPU** (`tutorial.json`, `64` arenas × `4` agents = `256` bodies, `step_repeat = 2`, `32` steps/update × `60` updates = `983,040` controls per seed, [`benchmarks/marl_benchmark_20261216.json`](../benchmarks/marl_benchmark_20261216.json)).

### 3.1 Competitive `race` Training Comparison (Seeds 42, 43, 44)

| Algorithm | Controls/s (mean) | Arena Completion Rate (mean) | Arena Completion IQM | Bootstrap 95% CI | Final Step Reward (mean) |
| --- | ---: | ---: | ---: | --- | ---: |
| **`IPPO`** | **70,363.9** | **90.4%** | **90.6%** | [88.0%, 92.5%] | **0.2394** |
| **`MAPPO` (CTDE)** | 67,274.9 | 81.2% | 85.1% | [65.1%, 89.6%] | 0.1081 |
| **`CommMAPPO` (Comm + CTDE)** | 63,537.4 | 84.3% | — | — | 0.1282 |

*(Note: Individual `CommMAPPO` seed win rates were `647/808`, `896/1015`, `905/1046` across seeds 42–44.)*

### 3.2 Slot-Swapped Pairwise Tournament (`48` Matches per Pair, `evaluate_marl_tournament`)

To remove spawn-slot bias, each pair competes in the same arenas with `even` vs `odd` slots swapped halfway through (`24 + 24` matches). Order-invariant **Bradley-Terry MLE Elo** ratings (anchored around mean `1000.0`) and **Wilson 95% CIs**:

| Policy | Bradley-Terry Elo | vs `Random` | vs `IPPO` | vs `MAPPO` | vs `COMM_MAPPO` |
| --- | ---: | --- | --- | --- | --- |
| **`IPPO`** | **1479.69** | `48-0-0` (100.0%, $p=7.1\times 10^{-15}$) | — | `40-5-3` (86.5%, [74.1%, 93.5%], $p=7.9\times 10^{-8}$) | `42-2-4` (91.7%, [80.4%, 96.7%], $p=1.1\times 10^{-10}$) |
| **`MAPPO`** | 1144.42 | `48-0-0` (100.0%, $p=7.1\times 10^{-15}$) | `5-40-3` (13.5%) | — | `23-19-6` (54.2%, [40.3%, 67.4%], $p=0.644$) |
| **`COMM_MAPPO`** | 1106.06 | `48-0-0` (100.0%, $p=7.1\times 10^{-15}$) | `2-42-4` (8.3%) | `19-23-6` (45.8%, $p=0.644$) | — |
| **`Random`** | 269.84 | — | `0-48-0` (0.0%) | `0-48-0` (0.0%) | `0-48-0` (0.0%) |

**Key empirical takeaway:** On symmetric individual-reward `race` under a short `983k`-control budget, decentralized `IPPO` adapts fastest and beats both CTDE variants (`MAPPO` and `CommMAPPO`) cleanly (`p < 10^-7`), whereas `MAPPO` and `CommMAPPO` are statistically tied (`p = 0.644`) and all three defeat `Random` `48-0-0`.

### 3.3 Validation Across All Four MARL Modes (`CommMAPPO`, Seed 42, 983,040 Controls)

| Mode | Controls/s | Episodes Completed | Outcome Summary | Final Step Reward |
| --- | ---: | ---: | --- | ---: |
| `race` | 64,329 | 808 | 647 goal finishes | 0.1267 |
| `coin_hoard` | 50,048 | 1,477 | 1,477 arenas resolved by exclusive coin counts | 0.3662 |
| `tag` (Pursuer vs Runners) | 37,704 | 976 | **512 Pursuer wins** vs **350 Runner wins** (114 timeouts) | 0.0096 |
| `coop_switch` | 56,096 | 590 | **455/590 (77.1%) cooperative switch unlocks + team goals** | 0.3260 |

### 3.4 Multi-Seed CTDE & Communication Study on `coop_switch` and `tag` (Seeds 42, 43, 44)

Recorded in [`benchmarks/marl_ctde_modes_20261216.json`](../benchmarks/marl_ctde_modes_20261216.json) (`64` arenas × `4` agents, `983,040` controls/seed on RTX 4070 Laptop GPU):

| Mode | Algorithm | Controls/s (mean) | Primary Metric (mean across 3 seeds) | Secondary Metric | Final Reward (mean) |
| --- | --- | ---: | --- | --- | ---: |
| `coop_switch` | `IPPO` | **66,149** | **86.9%** team completions (`719/815`, `626/736`, `713/816`) | — | **0.4477** |
| `coop_switch` | `MAPPO` (CTDE) | 61,258 | 72.0% team completions (`286/469`, `436/580`, `460/577`) | — | 0.2688 |
| `coop_switch` | `CommMAPPO` (Comm + CTDE) | 59,966 | **79.4%** team completions (`455/590`, `524/651`, `501/622`) | **+7.4 pp over MAPPO**, lower seed variance | 0.3461 |
| `tag` | `IPPO` | **43,152** | Pursuer **58.9%** win rate | Runner 35.1% | 0.0197 |
| `tag` | `MAPPO` (CTDE) | 40,768 | Pursuer 54.8% win rate | Runner 33.4% | 0.0130 |
| `tag` | `CommMAPPO` (Comm + CTDE) | 38,660 | Pursuer 41.0% win rate | **Runner 52.0%** (up to 75.3% on seed 44) | 0.0173 |

Adding permutation-invariant mean-field communication (`CommMAPPO`) boosted CTDE team completion on `coop_switch` by **+7.4 percentage points** over plain `MAPPO` (`72.0% → 79.4%`) and enabled coordinated Runner evasion on `tag`, while `IPPO` remained fastest to converge under a 60-update budget.

### 3.5 Live-Simulated Multi-Agent Visuals (`tools/render_marl_video.py`)

* [4-Agent Competitive Race (`IPPO`, `WINNER: A1`) — GIF](media/marl_race_4agents.gif) | [Final Snapshot](screenshots/marl_race_4agents.png)
* [4-Agent Cooperative Switch Unlock (`CommMAPPO`, `WINNER: A0,A1,A2,A3`) — GIF](media/marl_coop_switch.gif) | [Final Snapshot](screenshots/marl_coop_switch.png)

---

## 4. Usage

```powershell
# Full multi-seed comparative benchmark + round-robin Elo tournament + 4-mode validation
.\.venv\Scripts\python.exe tools\train_marl.py --benchmark-suite --level levels\tutorial.json --out benchmarks\marl_benchmark_20261216.json

# Single mode training (e.g., asymmetric tag or cooperative switch unlocking)
.\.venv\Scripts\python.exe tools\train_marl.py --mode coop_switch --algo comm_mappo --num-arenas 64 --num-agents 4 --updates 60 --out runs\marl_coop.json
.\.venv\Scripts\python.exe tools\train_marl.py --mode tag --algo mappo --num-arenas 64 --num-agents 4 --updates 60 --out runs\marl_tag.json

# Render a live multi-agent GIF + final snapshot
.\.venv\Scripts\python.exe tools\render_marl_video.py --level levels\tutorial.json --mode coop_switch --algo comm_mappo --out docs\media\marl_coop_switch.gif
```
