# Pure-RL Evaluation on SMG2 *Twisty Trials* and the 4-Stage *Supreme Challenge* (Zero Human Route, Zero External Planner)

This report documents our Pure-RL experiments extending the route-free, planner-free Sunshine Secret Course methodology (`tools/train_sunshine_secret_pure_rl.py` and `tools/train_accelerated_ppo.py`) to genuine Super Mario Galaxy 2 geometry (`levels/twisty_trials_original.json`, variant `spinning_spinning`) and the four-stage, `2,655.7 m` stitched mega-course (`levels/supreme_challenge_original.json`, variant `main`).

All raw numbers in this document are verified directly from on-disk logs and saved evaluation outputs in [pure_rl_twisty_and_supreme_20261221.json](../benchmarks/pure_rl_twisty_and_supreme_20261221.json). No human routes, demonstrations, waypoints, or external tree-search planners (`mario-rl explore`) were used at any point.

---

## 1. Methodology & Backward-Compatible Algorithmic Additions

The Sunshine Pure-RL pipeline operates in two strictly self-generated phases:

1. **Phase 1 (Autonomous Discovery):** GPU-accelerated PPO augmented with Random Network Distillation (`--rnd`) and a count-based spatial cell archive (`CountArchive`) restarts rollouts from exact simulator snapshots of cells reached solely by the policy's own sampled actions until an episode reaches the native Star. The resulting action sequence (the *lineage*) is deterministically replayed from the canonical spawn (`replay_ok == True`).
2. **Phase 2 (Self-Anchored Backward Consolidation):** The policy is trained exclusively by PPO from snapshots receding along its own self-discovered lineage toward canonical spawn, then evaluated independently on the **unmodified** original level JSON from canonical spawn via `tools/evaluate_sunshine_secret_pure_rl.py`.

Applying this paradigm to Galaxy Launch Stars and multi-stage stitched worlds exposed two structural limitations that we addressed via two strictly opt-in, 100%-backward-compatible CLI flags in `tools/train_sunshine_secret_pure_rl.py` (unit-tested in `tests/test_pure_rl_galaxy_flags.py`):

| Flag | Default | Purpose |
|---|---|---|
| `--spin-actions` | `False` | Appends 8 directional `run+spin` controls `[x, z, 0, 0, 1, 0, 0, 0]` (spin tapped on first control, released on held controls) **after** all existing action indices. `load_weights()` and `--resume-archive` warm-start cleanly by cloning the matching directional run heads with a `-0.5` logit bias offset. Unlocks Galaxy Launch Star activation (`src/sim/launch.rs` requires `spin` inside `radius + 0.45 m`) without breaking any legacy Sunshine indices or lineages. |
| `--frontier-exp <float>` | `4.0` | Controls the sharpness exponent on `(1 - rank)` in `CountArchive.choose_many()`. Under the legacy exponent `4.0`, once Stage 1 populates `1,000+` archive cells, newly unlocked Stage 2 cells (`~30` cells) receive `< 15%` of GPU rollouts. Raising `--frontier-exp` to `24.0` concentrates exploration onto the active multi-stage frontier (`> 2x` frontier enrichment; verified in `tests/test_pure_rl_galaxy_flags.py`). |

---

## 2. Step 1 Result: SMG2 *Twisty Trials* Solved 100% Pure RL

On `levels/twisty_trials_original.json` (`spinning_spinning`, 0 waypoints, native Galaxy physics), the unmodified two-phase Pure-RL pipeline discovered a `442`-snapshot lineage and consolidated back to `frontier = 0` (canonical spawn) in **`16.9 minutes`** (`1,120` updates, `146.80M` transitions at `145,164 ctrl/s`).

Independent evaluation on the unmodified level (`tools/evaluate_sunshine_secret_pure_rl.py --level levels/twisty_trials_original.json --variant spinning_spinning --checkpoint runs/pure_rl_galaxy/twisty_no_planner/best.pt --episodes 100 --seed 12345 --device cuda`):

| Evaluation Mode | Episodes | Success | Deaths | Timeouts | Mean Controls on Success | Mean Clear Time | Best / Mean Closest Goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Greedy (`argmax`)** | 100 | **100 (100.0%)** | 0 | 0 | `1,740.0` | `58.00 s` | `1.1 m` / `1.1 m` |
| **Sampled (stochastic)** | 100 | **90 (90.0%)** | 10 | 0 | `1,747.8` | `58.26 s` | `1.1 m` / `25.3 m` |

This establishes a verified retail-geometry SMG2 Pure-RL baseline with zero human routing and zero external planning.

---

## 3. Step 2 Result: *Supreme Challenge* (`2,655.7 m`, 4 Stitched Mega-Stages)

`levels/supreme_challenge_original.json` (`variant = main`, `max_steps = 108,000`, `345` collision meshes, `74` collectibles, `34` enemies, `71` hazards, `0` waypoints) stitches four full courses into a single `2,655.7 m` gauntlet linked by four Launch Stars:

1. **Stage 1 — *Sweet Sweet Galaxy*** (`[253.1, 0, 0]`) $\rightarrow$ `link_1_to_center` (`[520.4, 11.55, -119.38]`, `2,388.9 m` from goal)
2. **Stage 2 — *Center of the Universe*** (`[1267.8, 1.5, 0]`) $\rightarrow$ `superspindriver` (`[1526.9, 328.8, 178.4]`) $\rightarrow$ `link_2_to_ttc_n64_fast` (`[1722.4, 394.6, 149.5]`)
3. **Stage 3 — *Tick Tock Clock N64 Fast*** (`[2653.6, 1.5, 0]`) $\rightarrow$ `link_3_to_rico_ex1` (`[2661.4, 120.7, 27.6]`)
4. **Stage 4 — *Sunshine Rico Ex1*** $\rightarrow$ `supreme_star` (`[2906.4, 102.45, -45.0]`)

### 3.1 Phase 1 Autonomous Discovery (Solved & Deterministically Verified)

Chaining three `--resume-archive` passes isolates the exact causal impact of each algorithmic addition:

| Pass | Key Flags | Updates | Transitions | Elapsed | Archive Cells | Best Dist to Goal | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| Pass 1 (`supreme_no_planner`) | `--hold-jump --talk --rnd --frontier-exp 4` | 134 | `8.78M` | `9.3 min` | 1,030 | `2,374.6 m` | Stalled on Stage 1 rim; `1/54` idle-only spin never activated `link_1_to_center`. |
| Pass 2 (`supreme_no_planner_v3`) | `--resume-archive` + `--spin-actions` | 243 | `15.93M` | `22.9 min` | 1,131 | `1,627.7 m` | `--spin-actions` immediately activated `link_1_to_center` into Stage 2, but `1,095` Stage 1 cells starved `36` Stage 2 cells under `(1 - rank)^4`. |
| Pass 3 (`supreme_no_planner_v4`) | `--resume-archive` + `--spin-actions --frontier-exp 24 --goal-bias 40` | 1,045 | `68.49M` (first star at `62.06M`) | `90.0 min` | cleared | **`1.6 m` (STAR)** | **Solved all 4 mega-stages to `supreme_star`!** Highest landing `351.69 m`; verified `5,909`-decision (`11,818`-control = `393.9 s`) lineage (`replay_ok = True`, GPU `--verify-explore-finish` PASS). |

### 3.2 Emergent Physics Exploit Analysis (Specification Gaming)

Full kinematic replay inspection of the verified `11,818`-control self-discovered lineage revealed a striking emergent physics exploit inside `levels/supreme_challenge_original.json`:

- **Stage 1 $\rightarrow$ Stage 2 (`controls 0–1,800`):** Mario legitimately traverses *Sweet Sweet Galaxy*, activates `link_1_to_center` with a directional spin, and lands on *Center of the Universe*.
- **Stage 2 $\rightarrow$ Stage 3 (`controls 7,200–7,600`, `1,100 m` skip):** After climbing *Center of the Universe* to `y = 268 m`, the agent steps off a tilted-gravity planet carrying a near-horizontal gravity up-vector **`up = [-0.9589, +0.2335, +0.1610]`** (pointing toward `-X`, so downward gravity accelerates Mario toward `+X`). Because *Tick Tock Clock* and *Sunshine Rico Ex1* contain no `[0, 1, 0]` gravity-reset volumes, executing a mid-air **ground pound** (`crouch` in air) launches Mario horizontally along `-up` at terminal velocity **`[+62.3, -15.2, -10.5] m/s` (`65 m/s`)**, flying **`1,100 m`** across empty void directly into *Tick Tock Clock N64 Fast* (`[2623.0, 11.7, 19.1]`), completely bypassing `superspindriver` and `link_2_to_ttc_n64_fast`.
- **Stage 3 $\rightarrow$ Stage 4 (`controls 11,352–11,495`, `212 m` skip):** Retaining `up = [-0.9589, +0.2335, +0.1610]`, Mario walks vertically up the interior cylindrical wall of *Tick Tock Clock* (`x = 2659.7`, `y = 13.5 -> 118.6 m`), executes a wall-kick (`control 11,352`), mid-air spin (`11,366`), and a second **`65 m/s` sideways ground pound** (`11,380`) through a ~`1 m` clearance window at `[2653.3, 118.6, 13.0]`, slamming `212 m` across the void directly into *Sunshine Rico Ex1* (`[2865.8, 68.7, -22.6]`, bypassing `link_3_to_rico_ex1`) and climbing straight to `supreme_star` (`[2905.5, 103.3, -45.5]`).

### 3.3 Phase 2 Backward Consolidation Ablations & Root Cause of the Consolidation Bottleneck

We ran six controlled Phase 2 experiments attempting to consolidate a single neural policy backward from `supreme_star` to canonical spawn using only the self-discovered `11,818`-control lineage:

| Run | Configuration | Throughput | Transitions | Furthest Stage Reached | Max Window Win Rate at Bottleneck | Empirical Finding |
|---|---|---:|---:|---|---:|---|
| `backward_v1` | Python loop (`1024` envs, `stride = 4`, `1,478` snapshots) | `17.8k sps` | `13.37M` | `frontier 1429 / 1478` | — | Per-slot Python `env.restore` bottleneck (`3.1x` slower than GPU-native); oscillated `1426–1439`. |
| `accel_v1` | GPU-native `--native-rollout --graphs --precision bf16`, `2048` envs, `T=32`, `--standing-anchors 2` (`111` anchors) | `53.4k sps` | `21.10M` | `stage 110 / 111` (`step 11624`, `63.86 m`) | `0.78%` | `--standing-anchors 2` discarded the final `194` airborne controls, placing the first anchor `63.86 m` from the star. |
| `accel_v2` | Same GPU-native, `--standing-anchors 0`, `240` anchors (`~1.63 s` spacing) | `56.7k sps` | `69.99M` | **`stage 230 / 240` (`step 11334`, `253.41 m`)** | `0.78%` | **Cleared 100% of Stage 4 (*Rico Ex1*) + post-ground-pound flight in `6.5 min` (`stages 239 -> 231`).** Stalled at `stage 230` (`50`-control gap spanning wall-kick + spin + sideways ground-pound). |
| `accel_v3` | Warm-start from `v2` at `stage 230` + `--rnd --overlap` | `52.2k sps` | `15.60M` | `stage 230 / 240` (`step 11334`) | `0.00%` | RND prevented entropy collapse (`H = 3.89`, `P(crouch) = 0.36`), proving the stall was not simple wall-slide collapse. |
| `accel_v4` | Warm-start from `v2` at `stage 579` + `--rnd --overlap`, `600` dense anchors (`~0.66 s` spacing) | `53.6k sps` | `27.92M` | `stage 578 / 600` (`step 11365`, `257.92 m`) | `1.56%` | `stage 579` (`11385`) cleared in `10 s`. `stage 578` (`0.5 s` before sideways ground pound) achieved isolated wins while keeping Stage 4 rehearsals strong, but could not cross the `45%` promotion threshold. |
| `accel_v5` | Warm-start from `v2` at `stage 578` + `--rnd --overlap`, `512` envs, **`T = 256` (`17.1 s` rollout)** | `16.2k sps` | `2.88M` | `stage 578 / 600` (`step 11365`) | `3.03%` | Eliminated the 7-rollout GAE bootstrap delay (reaching first wins in `4x` fewer transitions), confirming that the ~`1 m` / `0.27°` / `±1`-frame sideways ground-pound sniper window is fundamentally too razor-thin for stochastic single-policy PPO consolidation. |

**Status on *Supreme Challenge* when this section was written** (on 31 December a network won 101 of 128 attempts from the start: [measurements](../benchmarks/supreme_first_wins_20261231.json)):
- **Canonical spawn policy success rate:** `0.0%` (not yet consolidated from Stage 1 spawn to `supreme_star`).
- **Stage 4 (*Sunshine Rico Ex1*) consolidation:** Solved cleanly in `6.5 min` (`56.7k sps`).
- **Phase 1 Pure-RL discovery (zero human route, zero external planner):** **Solved end-to-end (`11,818` controls, `replay_ok = True`)**, exposing a genuine cross-stage gravity-leak physics exploit.

---

## 4. Completability & Gravity Fixes in `tools/build_supreme_challenge.py` and Verified 4-Launch-Star Pure-RL Discovery

Diagnosing the cross-stage gravity leak and testing the intended 4-Launch-Star path uncovered **four genuine engineering bugs** in `tools/build_supreme_challenge.py` (whose header previously warned *"Nothing here was checked for being completable"*):

1. **Untranslated `gravity_fields` world coordinates:** `move(o, offset)` only shifted `position` and `center`, leaving `region_center` and `end` at *Center of the Universe*'s raw untranslated coordinates (`> 1,100 m` outside Stage 2). Fixed in `move()` (unit-tested in `tests/test_pure_rl_galaxy_flags.py`).
2. **Missing downward gravity boxes on flat-gravity stages:** Global `"retain_direction": True` permanently carried *Center of the Universe*'s tilted planet gravity across Stages 3 and 4. Fixed by emitting non-overlapping uniform `[0, -28, 0]` box gravity fields (`pad_x = 35 m < GAP/2 = 40 m`) for every section without native `gravity_fields` (`sweet_sweet`, `ttc_n64_fast`, `rico_ex1`).
3. **Unrideable N64 TTC Star-4 Thwomp:** `tick_tock_clock_original.json` imports Star 4 (*"Stomp on the Thwomp"*) as a non-solid `0.55 m` enemy sphere (`script_enemy_000`). A 500-trial backflip+wall-kick+spin probe from the top platform (`y = 110.03 m`) proved Galaxy Mario tops out at `116.19 m` (`2.01 m` below the `118.2 m` alcove and `6.24 m` away from `link_3_to_rico_ex1`'s `2.95 m` trigger radius). Fixed by replacing `script_enemy_000` with a solid, deterministic `ping_pong` Thwomp block (`ttc_star04_thwomp_block`) matching retail SM64/DS dimensions (`3.68 x 4.09 x 2.90 m`, `4.0 m` rise).
4. **Underpowered fallback wall-jump velocity:** `center_of_the_universe_original.json` omits `wall_jump_speed`, falling back to Orbit's `12.0 m/s` placeholder (`2.22 m` under Galaxy's `1.157x` air gravity), which a 300-trial probe proved left *Sunshine Rico Ex1*'s `11.0 m` wall-kick shaft unclimbable (`max_y = 16.46 m` vs `22.4 m`). Fixed by setting `wall_jump_speed = 20.0`, `wall_jump_horizontal = 7.2` (`6.17 m` wall-kick height under Galaxy gravity, matching SM64's `6.18 m` and below Sunshine's `6.76 m`). An isolated Galaxy-physics verification run on *Rico Ex1* (`runs/pure_rl_galaxy/rico_galaxy_check/run1..run2`) immediately reached the Shine in `3.9 min` (`1,648` decisions, `42,287 / 60,554 = 69.8%` backward win rate).

### 4.1 Verified Zero-Exploit 4-Launch-Star Pure-RL Discovery (Phase 1 Solved!)

Re-running Pure-RL Phase 1 on the rebuilt `levels/supreme_challenge_original.json` (`346` meshes, `32` aligned gravity fields) solved the entire `2,655.7 m` gauntlet in **`58.92M` transitions (`82.6 min` across 3 frontier-focused passes)** with **zero human routes, zero external planners, and zero gravity exploits**:

| Pass | Scope | Transitions | Elapsed | Peak Height / Best Dist | Milestone |
|---|---|---:|---:|---:|---|
| `supreme_clean_v1` | Stage 1 (*Sweet Sweet*) $\rightarrow$ `link_1` $\rightarrow$ Stage 2 (*Center*) $\rightarrow$ `superspindriver` $\rightarrow$ `link_2` $\rightarrow$ Stage 3 (*TTC*) | `40.83M` | `51.3 min` | `395.37 m` / `262.0 m` | Cleared Stages 1 & 2 cleanly; `276` TTC cells (`y = 36 m`). |
| `supreme_clean_v2` | Stage 3 (*TTC*) via `ttc_star04_thwomp_block` $\rightarrow$ `link_3` $\rightarrow$ Stage 4 (*Rico Ex1*) | `10.22M` | `22.6 min` | `118.63 m` / `92.5 m` | Climbed all of TTC legitimately, rode Thwomp, fired `link_3_to_rico_ex1` (`57` Rico Ex1 cells). |
| `supreme_clean_v3` | Stage 4 (*Rico Ex1*) $\rightarrow$ `supreme_star` | `7.86M` | `8.7 min` | `101.39 m` / **`2.6 m` (STAR)** | **`12` autonomous wins**; wrote verified `lineage_decisions.json` (`replay_ok = True`). |

Exact deterministic replay verification of `runs/pure_rl_galaxy/supreme_clean_v3/lineage_decisions.json` (`7,773` decisions / `15,545` controls = `518.2 s`, `success = True`):
- `control 1,380`: **`link_1_to_center`** (`[539.9, 14.7, -116.3]`, `up = [0, 1, 0]`)
- `control 7,680`: **`superspindriver_3c33b45347b9`** (`[1524.5, 352.0, 176.2]`, genuine 3D Center gravity)
- `control 8,430`: **`link_2_to_ttc_n64_fast`** (`[1726.3, 395.1, 148.9]`, `up = [0, 1, 0]` restored on TTC landing)
- `control 12,360`: **`link_3_to_rico_ex1`** (`[2686.9, 132.0, 25.0]`, `up = [0, 1, 0]` on Rico Ex1 landing)
- `control 15,544`: **`supreme_star`** (`[2905.1, 102.8, -44.9]`, **`success = True`**)

### 4.2 GPU-Native Phase 2 Consolidation Status (`supreme_clean_accel_v1`)

GPU-native reverse curriculum (`train_accelerated_ppo.py --native-rollout --graphs --precision bf16 --rnd --overlap`, `2048` envs, `320` anchors, `--verify-explore-finish`) validated all `15,545` controls on GPU, ran at **`62,635 sps`** uncontended, and smoothly consolidated **`stages 319 -> 310 / 320` (`12.4 m -> 76.0 m`, up to `134` wins/update)** in `12.6 min`. Training was cleanly paused at `update 321` (checkpoint saved at `runs/pure_rl_galaxy/supreme_clean_accel_v1/latest.pt`, `update 300`, `stage 311`) when two concurrent retail transfer jobs (`sim-twisty-h`, `sim-sweet-h`) filled `7.1 / 8.2 GiB` VRAM and throttled throughput to `1,317 sps`.

Once the GPU is uncontended, resume consolidation from `stage 310 -> 0` (canonical spawn) at full `~62k sps`:

```powershell
python -u tools/train_accelerated_ppo.py `
  --level levels/supreme_challenge_original.json --variant main `
  --out runs/pure_rl_galaxy/supreme_clean_accel_v2 `
  --init-policy runs/pure_rl_galaxy/supreme_clean_accel_v1/latest.pt `
  --num-envs 2048 --steps 32 --minibatch 16384 --updates 8000 `
  --precision bf16 --graphs --native-rollout --rnd --overlap `
  --hold-jump --spin-actions --idle-steps 108000 `
  --explore-route runs/pure_rl_galaxy/supreme_clean_v3/lineage_decisions.json `
  --explore-anchors 320 --standing-anchors 0 --explore-start-stage 310 `
  --explore-reset-prob 0.92 --explore-advance-rate 0.50 --explore-rehearsal-prob 0.25 `
  --verify-explore-finish --checkpoint-every 50 --eval-every 400 --eval-episodes 8 --seed 113
```

---

## 5. Reproduction Commands

```powershell
# 1. Verify unit tests for --spin-actions and --frontier-exp
python -m unittest tests/test_pure_rl_galaxy_flags.py -v

# 2. Independent 100-episode evaluation of the solved Twisty Trials Pure-RL checkpoint
python tools/evaluate_sunshine_secret_pure_rl.py `
  --checkpoint runs/pure_rl_galaxy/twisty_no_planner/best.pt `
  --level levels/twisty_trials_original.json `
  --variant spinning_spinning --episodes 100 --seed 12345 --device cuda

# 3. GPU-native Phase 2 consolidation anchored on the Phase 1 self-discovered Supreme Challenge lineage
python tools/train_accelerated_ppo.py `
  --level levels/supreme_challenge_original.json --variant main `
  --out runs/pure_rl_galaxy/supreme_no_planner_accel_v2 `
  --num-envs 2048 --steps 32 --minibatch 16384 --updates 5000 `
  --precision bf16 --graphs --native-rollout --hold-jump --spin-actions --idle-steps 108000 `
  --explore-route runs/pure_rl_galaxy/supreme_no_planner_v4/lineage_decisions.json `
  --explore-anchors 240 --standing-anchors 0 --explore-reset-prob 0.90 `
  --explore-advance-rate 0.50 --explore-rehearsal-prob 0.25 --verify-explore-finish
```
