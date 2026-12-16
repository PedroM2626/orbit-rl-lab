# Multi-Agent Reinforcement Learning (MARL)

**Module:** [`python/mario_rl/marl.py`](../python/mario_rl/marl.py) · **Trainer:** [`tools/train_marl.py`](../tools/train_marl.py) · **3D Renderer:** [`tools/render_marl_video.py`](../tools/render_marl_video.py) · **Tests:** [`tests/test_marl.py`](../tests/test_marl.py) · **Reports:** [`benchmarks/marl_benchmark_20261216.json`](../benchmarks/marl_benchmark_20261216.json), [`benchmarks/marl_ctde_modes_20261216.json`](../benchmarks/marl_ctde_modes_20261216.json), [`benchmarks/marl_3d_factorized_collision_20261216.json`](../benchmarks/marl_3d_factorized_collision_20261216.json)

Orbit provides a batched Markov Game / Dec-POMDP runtime (`MarlBatchEnv`) that runs `K` independent physical arenas of `M` concurrent bodies (`K × M` total slots) on either CPU Rayon (`BatchEnv`) or CUDA (`GpuBatchEnv`), with optional **native 3D agent-to-agent physical body collision** (`mrl_collide_groups` / `mrl_gpu_collide_groups`) and **flat (`Discrete(21)`) or factorized (`MultiDiscrete([9,2,2,2])`) policy heads**.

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

### Native 3D Agent-to-Agent Physical Body Collision (`collide_groups`)

When `MarlConfig.body_collision = True` (CLI `--body-collision`), `MarlBatchEnv.step()` invokes the native Rust/CUDA pairwise collision kernel (`Batch::collide_groups` in [`src/sim.rs`](../src/sim.rs), C ABI `mrl_collide_groups` in [`src/lib.rs`](../src/lib.rs), CUDA kernel `collide_groups` in [`src/gpu_kernels.rs`](../src/gpu_kernels.rs)) after each physics substep:
- For every arena of $M$ concurrent agents, overlapping bodies within sphere distance $2 r$ (default $r = 0.45\,\text{m}$) receive symmetric positional separation along the 3D contact normal plus an elastic velocity impulse with configurable restitution $e$ (default $e = 0.35$).
- Dead/inactive bodies are excluded; all affected slots refresh their native 64-float observation buffers immediately.
- Verified directly by the Rust physics invariant test `group_body_collision_separates_overlapping_marl_agents_and_exchanges_impulse` in [`tests/physics_invariants.rs`](../tests/physics_invariants.rs) and Python integration test `test_marl_factorized_head_and_native_body_collision` in [`tests/test_marl.py`](../tests/test_marl.py).

### Heterogeneous Per-Slot Characters (`--characters`) & Geometric Reverse Curriculum (`--reverse-curriculum`)

- **Heterogeneous avatars in the same arena:** `Batch::set_characters` (`mrl_set_characters`) and `GpuBatch::set_characters` (`mrl_gpu_set_characters`) assign per-slot character IDs (`0=Mario, 1=Luigi, 2=Wario, 3=Yoshi`) inside the same arena and persist them across `reset` / `reset_done`, using the engine's precomputed `character_physics[4]` table (verified in Rust `heterogeneous_batch_characters_preserve_distinct_physics_across_resets` and Python `test_heterogeneous_characters_and_reverse_curriculum`).
- **Geometric reverse curriculum:** `extract_reverse_curriculum_spawns` sorts platform tops by distance to the goal (with zero route hints) and `train_marl_reverse_curriculum` advances policy weights backward from near-goal anchors to full start.

### Factorized MARL Action Heads (`--action-head factorized`)

All three MARL architectures (`IPPOPolicy`, `MAPPOPolicy`, `CommMAPPOPolicy`) support both monolithic `flat` (`Discrete(21)`) and factorized `MultiDiscrete([9, 2, 2, 2])` (`dir_9 × jump_2 × crouch_2 × spin_2`, 15 logits instead of 21) action heads, with mixed-head head-to-head evaluation supported directly in `evaluate_marl_tournament`.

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

### 3.5 Native 3D Body Collision, Factorized MARL Heads, and Vertical 3D Stages (`marl_3d_factorized_collision_20261216.json`)

Measured with `body_collision = True` (`r = 0.45 m`, `e = 0.35`), `64` arenas × `4` agents, `50` updates × `32` steps = `819,200` controls per run on RTX 4070 Laptop GPU:

| Stage | Policy (`action_head`) | Controls/s | Episodes | Race Wins | Bradley-Terry Elo (`32` matches/pair) |
| --- | --- | ---: | ---: | ---: | ---: |
| `tutorial.json` | **`ippo_factorized`** (`[9,2,2,2]`) | 53,459 | 1,328 | **1,246 (93.8%)** | **1849.69** (`32-0` vs `ippo_flat`, `27-5` vs `comm_mappo_factorized`) |
| `tutorial.json` | **`comm_mappo_factorized`** (`[9,2,2,2]`) | 49,273 | 964 | **892 (92.5%)** | **1581.90** (`32-0` vs `ippo_flat`, `32-0` vs `comm_mappo_flat`) |
| `tutorial.json` | `ippo_flat` (`compact21`) | **70,454** | 870 | 752 (86.4%) | 1002.76 (`30-1-1` vs `comm_mappo_flat`, `32-0` vs `Random`) |
| `tutorial.json` | `comm_mappo_flat` (`compact21`) | 64,667 | 513 | 351 (68.4%) | 591.02 (`32-0` vs `Random`) |
| `tutorial.json` | `Random` | — | — | — | -25.37 |
| `tick_tock_clock.json` (authored N64-inspired proxy, not retail ROM) | `ippo_flat` / `ippo_factorized` | 38,979 / 32,450 | 256 / 256 | 0 / 0 | — (pure scratch 819k budget; requires curriculum/exploration seeding) |
| `twisty_trials.json` (authored SMG2-inspired proxy, not retail disc) | `ippo_flat` / `ippo_factorized` | 63,959 / 52,225 | 256 / 256 | 0 / 0 | — (pure scratch 819k budget; requires curriculum/exploration seeding) |

**Key empirical takeaway:** Under native 3D agent-to-agent physical body collisions, replacing the monolithic `Discrete(21)` head with a factorized `MultiDiscrete([9,2,2,2])` head produced a **32–0 sweep** (`p = 4.66 × 10^-10`) for both `IPPO` (**+847 Elo**) and `CommMAPPO` (**+991 Elo**) over their flat counterparts at identical physical budgets. Full vertical 3D stages (`tick_tock_clock.json`, `twisty_trials.json`) execute cleanly at `32k–64k ctrl/s` with 4 colliding agents, but remain unsolved from pure scratch at `819k` controls without reverse-curriculum or exploration seeding.

### 3.6 Heterogeneous Characters & Geometric Reverse Curriculum (`marl_heterogeneous_curriculum_and_btr_speedup_20261216.json`)

All levels in this section are **authored curriculum courses/proxies** (NOT retail ROM/ISO imports), run on RTX 4070 Laptop GPU with `body_collision = True` and `action_head = "factorized"` (`IPPO`, `64` arenas × `4` agents):

| Study / Authored Course | Characters | Controls/s | Stage Wins / Episodes |
| --- | --- | ---: | --- |
| `tutorial.json` (authored course, 50 upd) | `mario, luigi, wario, yoshi` | **50,545** | **1,538 / 1,613 (95.4%)** |
| `tick_tock_clock_ds.json` (authored DS-inspired proxy, 4-stage RC) | `mario, luigi, wario, yoshi` | 29,352 | Stage 0: `216/289` · Stage 1: `25/133` · Stage 2: `247/328` · **Full start (Stage 3): `5/128` (3.9%)** |
| `twisty_trials.json` (authored SMG2-inspired proxy, 4-stage RC) | `mario, luigi, mario, luigi` | 44,532 | Stage 0: `2,553/2,553` (100%) · Stages 1–3: `0/128` each (4 stages too coarse for full-start bridge) |

### 3.7 True 3D Native Rust Z-Buffer Multi-Agent Visuals (`tools/render_marl_video.py`)

All MARL animations are rendered in **true 3D perspective RGB (`512×320`)** through Orbit's native Rust z-buffer rasterizer (`mrl_rasterize` via `PixelRenderer(backend="native")`), showing full 3D platform geometry, vertical elevation (`maxY`), explicit `[proxy]` provenance tags in the HUD for authored approximations, color-coded 3D agents, coins, cooperative switches, and live HUD overlays:

* [4-Agent Competitive 3D Race on authored `tutorial.json` (`IPPO` factorized + body collision, `WINNER: A0`) — GIF](media/marl_race_4agents.gif) | [Final Snapshot](screenshots/marl_race_4agents.png)
* [4-Character Heterogeneous 3D Race (`Mario/Luigi/Wario/Yoshi`) on authored `tutorial.json` (`IPPO` factorized + body collision, `WINNER: A3`) — GIF](media/marl_ds_4chars_race.gif) | [Final Snapshot](screenshots/marl_ds_4chars_race.png)
* [4-Agent Cooperative 3D Switch Unlock on authored `tutorial.json` (`CommMAPPO` factorized + body collision, `WINNER: A0,A1,A2,A3`) — GIF](media/marl_coop_switch.gif) | [Final Snapshot](screenshots/marl_coop_switch.png)
* [4-Agent Vertical 3D Race on authored proxy `tick_tock_clock.json` (`IPPO` factorized + body collision, N64-inspired curriculum, not retail ROM) — GIF](media/marl_ttc_3d_race.gif) | [Final Snapshot](screenshots/marl_ttc_3d_race.png)

---

## 4. Usage

```powershell
# Full multi-seed comparative benchmark + round-robin Elo tournament + 4-mode validation
.\.venv\Scripts\python.exe tools\train_marl.py --benchmark-suite --level levels\tutorial.json --out benchmarks\marl_benchmark_20261216.json

# Factorized MARL with native 3D agent-to-agent physical body collision
.\.venv\Scripts\python.exe tools\train_marl.py --mode race --algo ippo --action-head factorized --body-collision --num-arenas 64 --num-agents 4 --updates 60 --out runs\marl_3d_race.json
.\.venv\Scripts\python.exe tools\train_marl.py --mode coop_switch --algo comm_mappo --action-head factorized --body-collision --num-arenas 64 --num-agents 4 --updates 60 --out runs\marl_coop.json

# Render a true 3D native Rust z-buffer multi-agent GIF + final snapshot
.\.venv\Scripts\python.exe tools\render_marl_video.py --level levels\tick_tock_clock.json --mode race --algo ippo --action-head factorized --body-collision --out docs\media\marl_ttc_3d_race.gif
```
