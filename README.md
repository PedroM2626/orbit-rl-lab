# Mario RL 3D

Train agents on 3D Mario courses, edit the courses in the browser and test the trained networks in the original games.

The simulator is written in **Rust**, runs thousands of copies at once on the processor or on an NVIDIA card, and has a Python/Gymnasium interface with PPO and BTR examples. It follows the movement of Super Mario 64, 64 DS, Sunshine and Galaxy 1 and 2 closely enough for three networks trained only here to finish courses of the real games:

![Finished runs in the original games: Sweet Sweet Galaxy 32 of 32, Twisty Trials Galaxy 30 of 32, Tick Tock Clock DS 30 of 32](docs/media/fig_original_games_20261224.png)

Each network was frozen before its set, and every run waited a start delay never used before. They read the position, speed and camera of the player from the memory of the game, never write to it, and train from starts along a route that the simulator found ([all runs and limits](docs/EMULATOR_COMPLETIONS.md)).

![The level editor with an authored course open](docs/screenshots/editor.png)

**No game data is included.** The repository has its own small courses to train on. Courses of the games are made on your computer by the [importers](docs/IMPORT.md), from copies of the games that you own.

**What it is not.** Complete equivalence with the original games has not been shown. Some objects, cameras and mission scripts are simplified or missing, and the Bowser fight is outside the simulator. A completion in the simulator does not show one in the game. See the [content and fidelity matrix](docs/STATUS.md) and the [pending work](docs/PENDING_WORK.md).

An optional second backend runs the Super Mario 64 controller of the decompilation, compiled locally, with your own US ROM ([SM64 reference](docs/SM64_REFERENCE.md)). Playable characters and power-ups are in [characters and powers](docs/AVATARS.md).

## Run

Windows / PowerShell, from the project root:

```powershell
.\tools\setup.ps1 -Train -Test
.\.venv\Scripts\python.exe editor/server.py
```

Later commands using `python` assume this virtual environment is activated with
`.\.venv\Scripts\Activate.ps1`. You can instead use
`.\.venv\Scripts\python.exe` explicitly, especially when the system Python is
older than the supported 3.10 minimum. After moving the project to another
computer, rerun setup to create/repair the local environment; a copied virtual
environment can retain paths and native dependencies from the previous host.

Setup creates a Python 3.10+ virtual environment, installs Gymnasium and the RVZ
import dependency, and verifies a native smoke run. `-Train` adds PyTorch. GNU
builds use Rust 1.100.0, compatible bundled runtime libraries and a checksum-checked
portable binutils download when needed; no global Rust default is changed.
For an external drive, `-TargetDir C:\path\to\build-cache` keeps compilation on
the local SSD and publishes the resulting DLL back to this checkout.

Open [the local editor](http://127.0.0.1:8765). The editor ships Three.js in the repository and works without a CDN. Click **Play** to control the same Rust physics used for training; **Pause**, **Step** and **Stop** work like a game engine, and every edit applies live to the running simulation. Pick a render style (Headless, Training, Standard, Detailed) and view mode (shaded, wireframe, x-ray, collision, normals) in the viewport bar; the optional textured pack for Detailed is generated on demand with `python tools/visual_pack.py build` and is never required ([guide](docs/EDITOR.md)). **File / Generate course…** makes candidate courses with a [measured difficulty](docs/PROCEDURAL.md#measured-difficulty-toolscourse_difficultypy), and **Can it be finished?** searches the open level for a route to its star. WASD moves, Space jumps, Shift crouches and E spins in the Galaxy profile.

`tools/build.ps1` uses a configured MSVC environment; otherwise it selects Rust GNU and requires binutils from setup or `-GnuBin <folder>`. On Linux/macOS, or in a configured MSVC terminal:

```sh
cargo build --release
cargo test
python -m pip install -e 'python[train]'
```

The editor alone needs only Python. Interactive simulation needs the compiled Rust library. The basic training interface needs NumPy; Gymnasium and PyTorch are extras.

## Levels

Courses that the importers make from your own copies of the games. None of these files is included:

| File | Imported content |
| --- | --- |
| `levels/tick_tock_clock_original.json` | Original static and moving collision, stars, coins/packs and clock variants with reference motions |
| `levels/ttc_ds_static.json` | 1,102 genuine DS triangles; an inspection level without the mission objects |
| `levels/ttc_ds_original.json` | DS Tick Tock Clock with entrance, objects, CLPS and clock mechanisms (collision and motion read from the ROM; some approximated), 21 star × clock variants plus 21 corresponding 100-coin objectives |
| `levels/twisty_trials_original.json` | Both missions with their own placements, rotations and rails; 2,290 triangles |
| `levels/sweet_sweet_original.json` | Collision, placement, rails, coins and star; 14,716 triangles |
| `levels/center_of_the_universe_original.json` | 16,995 triangles, 32 gravity fields, objects, enemies and Grand Star; Bowser scripts incomplete |
| `levels/luigis_purple_coins_original.json` | Toy Time Galaxy, scenario 5: 150 purple coins (100 open the star) and a 180 s limit (a wiki value, not from the disc) |
| `levels/luigis_purple_coin_chaos_original.json` | Mario Squared Galaxy, scenario 2: 100 purple coins and a 120 s limit read from the disc; vanishing planes and a lethal mud floor, an approximated chasing clone; `SuperDreamer` and `LuigiOnMarioParts` not ported. `--instant-inferno` writes `luigis_purple_coin_chaos_smg2_clones.json`, with 10 staggered clones, the level of the [chaos results](docs/TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026) |
| `levels/sm64_{ccm_slide,princess_secret_slide,ttm_slide}_original.json`, `levels/sm64ds_{ccm,ttm,pss}_slide_original.json` | Slide courses (original collision, entrances and coins, slide terrain, finish star; DS Princess's Secret Slide decodes Overlay 37 in `ARCHIVE/vs3.narc` with 50 coins); see [IMPORT_SLIDES](docs/IMPORT_SLIDES.md) |
| `levels/sm64_<course>_static.json` (20 files) | 20 more N64 courses: collision with working slippery/ice/quicksand/wind surfaces, water, generic moving platforms, poles, flamethrowers, hearts, coin formations, enemy markers and 1-ups, star and coin placements; course-specific machinery and enemy AI are not simulated; the imported N64 courses, slides and Rainbow Ride ship with the source player figures and the Mario 64 responses; see [IMPORT_COURSES](docs/IMPORT_COURSES.md) |
| `levels/sm64_rainbow_ride_original.json` | Rainbow Ride with its moving platforms (carpets, octagons, lifts, pendulums, seesaws, donuts, the switch-driven triangles), poles, flamethrowers and hearts as reference behavior; no Chuckya, Lakitus, Fly Guy, 1-ups or boxes; see [IMPORT_RAINBOW_RIDE](docs/IMPORT_RAINBOW_RIDE.md) |
| `levels/sm64_lll_volcano_original.json` | Inside Lethal Lava Land's volcano, acts 5 and 6: collision, turning checkerboard platforms, falling wall, fire bar block, flamethrowers, poles and lava boost; full-start routes verified 8/8 on GNU/MSVC both without (`star_05` 1,175 controls, `star_06` 1,266 controls) and with `--enemies` (`star_05` 1,151 controls, `star_06` 1,266 controls; bullies drop collectible yellow coins on lava death via `bully_spawn_coin`) plus opt-in `n64_hurt_counter` / `n64_flame_burn` / `n64_slope_sliding`; see [IMPORT_COURSES](docs/IMPORT_COURSES.md#inside-the-volcano-of-lethal-lava-land-4-december-2026) |
| `levels/sm64_rainbow_ride_static.json`, `levels/sm64ds_rainbow_cruise_original.json` | Rainbow Ride's static collision only (the older partial import) and Rainbow Cruise (DS, 78 coins plus 52 imported ROM dynamic platform/carpet meshes with reference motion adapters; exact actor behaviors and mission stars unported) |
| `levels/sm64ds_<course>_static.json` (14 files) | 14 remaining main SM64DS courses imported by `tools/import_sm64ds_stages.py` (which discovers all 47 loose ROM stages): genuine KCL collision, CLPS floor/surface classes, entrances, coins, switches, poles and hearts; stage-specific dynamic actors and mission scripts remain unported; see [IMPORT_DS](docs/IMPORT_DS.md) |
| `levels/sms_<scene>_original.json` (20 files) | Sunshine secret courses: collision, coins, switches, Shines, water and a source-parameter movement adapter with inferred unit conversion. The 42 variants include 32 with FLUDD and 10 first visits without it. All 20 scenes have at least one FLUDD-enabled visit. Reference motion covers 87 NormalLift adapters, including 52 wood/Yoshi blocks, plus 38 RailBlock and 32 TRollBlock actors. Opt-in `--extra-actors` adds source-ported 30 Hz `MapObjFloatOnSea` (`TLeanBlock` + `TMapObjWave`), `HamuKuri`/`HaneHamuKuri`, and `HamukuriLauncher` (`doldecomp/sms`), plus reference markers for `SamboHead`, `Yumbo`, `TabePuku` and Puku launch pads. The importer's `--game-body` writes separate levels with [the game's own Mario](docs/IMPORT_SUNSHINE.md#the-games-own-mario-23-december-2026), measured against the running game; no network uses them yet. Other actors remain incomplete. See [IMPORT_SUNSHINE](docs/IMPORT_SUNSHINE.md). |
| `levels/sunshine_<scene>_main.json` (9 files) | Main Sunshine hub/course scenes (`dolpic0`, `bianco0`, `ricco0`, `mamma0`, `pinnaBeach0`, `pinnaParco0`, `sirena0`, `mare0`, `monte0`) imported via `tools/import_sunshine.py --main-courses`: original collision, water, coins, Shines and reference adapters; story/boss events and full enemy AI remain unported; see [IMPORT_SUNSHINE](docs/IMPORT_SUNSHINE.md) |
| `levels/playable/{sm64ds,sunshine}_*_play.json` (23 local files) | Playable versions of the 14 main DS courses and 9 main Sunshine worlds generated by `tools/build_playable_worlds.py`: 62 stage objectives, 42 practice challenges, **143/143 active enemies** (`124` via 42-behavior cross-game `src/sim/actor_ai.rs` + `19` dedicated integrators), and **8/23** verified full-start zero-death routes; see [PLAYABLE_WORLDS](docs/PLAYABLE_WORLDS.md) |
| `levels/sweet_sweet_human_route.json` | Sweet Sweet with a recorded human route as waypoints, used only to measure coverage and by older studies; see [ROUTES](docs/ROUTES.md) |
| `levels/ttc_sm64_static.json` | Original static TTC collision imported from the public decompilation: 730 vertices and 1,150 triangles; dynamic mechanisms still missing |

The importers write them to `levels/`, and git ignores them.

These courses were made for this project and are included:

| File | Variants and mechanics |
| --- | --- |
| `levels/tick_tock_clock.json` | 6 missions + 100 coins; tower, pendulums, hands, elevators and spinning blocks |
| `levels/tick_tock_clock_ds.json` | 8 missions, including the silver star collection; simplified DS characters |
| `levels/twisty_trials.json` | Spinning and Spinning and Double Time; rotating platforms |
| `levels/sweet_sweet.json` | Rocky Road and Speedster; platforms, spikes, coins and enemies |
| `levels/center_of_the_universe.json` | A course with planets, local/radial gravity and a simplified boss |
| `levels/tutorial.json` | Two short missions for integration and curricula |
| `levels/avatar_{galaxy,mario64,mario64_ds}_lab.json` | Sandboxes for the characters and power-ups; see [AVATARS](docs/AVATARS.md) |

Each file keeps its data and provenance; imported ones include reports of the records not yet converted. The games in `roms/` and the extraction in `local_assets/` are excluded from version control. Game-derived data keeps its provenance and is not covered by the MIT license of the new code. See [the level format](docs/LEVELS.md), [the editor](docs/EDITOR.md) and [the technical references](docs/REFERENCES.md).

To prepare the levels again from the `roms` folder, keeping existing levels:

```powershell
python tools/import_roms.py --roms roms --dolphin-tool C:\path\to\Dolphin-x64\DolphinTool.exe
```

Use `--dry-run` to see the commands and `--force` to explicitly regenerate the files. The Sunshine image (ISO or RVZ) is read directly, without DolphinTool; Galaxy 1/2 still need it. On a fresh install, the N64 import requires a local checkout of `n64decomp/sm64` in `local_assets/sm64_source` or `--sm64-source <folder>`. The importers never modify the ROMs. There are specific instructions for [static SM64](docs/IMPORT.md), [TTC with mechanisms](docs/IMPORT_SM64_DYNAMIC.md), [DS](docs/IMPORT_DS.md), [Galaxy 1/2](docs/IMPORT_GALAXY.md) (including Luigi's Purple Coins and Chaos), the [Sunshine secret courses](docs/IMPORT_SUNSHINE.md) and the [slide courses](docs/IMPORT_SLIDES.md), [Rainbow Ride](docs/IMPORT_RAINBOW_RIDE.md) and the [other N64 courses](docs/IMPORT_COURSES.md). Learning tools (discrete actions, extra features, pixels, a reverse curriculum, a level sweep and a route search, with a table of steps per second by observation) are in [LEARNING](docs/LEARNING.md); the Sweet Sweet Galaxy attempt, what worked and what did not, is in [SWEET_SWEET_AGENT](docs/SWEET_SWEET_AGENT.md). Recorded human routes can validate the imported levels and become waypoints: see [ROUTES](docs/ROUTES.md).

The [slow-clock DS red-coin proof](benchmarks/ds_redcoin_slow_completion_20261125.json)
collects all eight coins and the actual star in 1,207 controls. The same input
passes eight full-start seeds on both recorded Windows GNU/MSVC runtimes, with
full health and no deaths. This is offline simulator reachability, not learned
RL or original-game completion. The subsequent [fast-clock proof](benchmarks/ds_redcoin_fast_completion_20261125.json)
finishes in 4,315 controls on GNU. Its identical raw input fails on MSVC; the
existing bounded-feedback controller completes on both recorded Windows runtimes.
Both successes and failures are preserved. The red-coin Shine in Dolpic Ex2
finishes in 2,239 controls on both tested Windows runtimes. Mam Ex0 and Coro Ex5
were [re-recorded on 28 November](benchmarks/sunshine_mam_ex0_sand_20261129.json)
with crumbling sand; Mam Ex0's red coins finish in 1,726 controls on Windows GNU
and Linux GNU.
Coro Ex1, Coro Ex4 and Sirena Ex1 were [re-recorded on 28 November](benchmarks/sunshine_wood_block_replays_20261128.json)
after their rail-driven wood blocks started moving; all their recordings pass on
Windows GNU and Linux GNU, and were not re-verified on MSVC. Bia Ex1 finishes in
7,527 controls and Coro Ex2's first and return visits finish in 2,930 and 2,739.
Each passes all eight seeds on the tested Windows runtimes. Sirena Ex0's return
visit finishes in 1,836 controls and its red-coin mission finishes in 1,944 on
the same Windows runtimes and on Linux.
The [local Linux run](benchmarks/sunshine_linux_replay_portability_20261126.json)
also completes five earlier recordings with raw inputs and two with bounded
feedback. Luigi completes the Silver Star mission with all three clock settings.
The fast route takes 5,390 controls on Windows GNU and 5,720 with separate
recorded inputs on Linux GNU. All 21 DS 100-coin variants pass eight full-start
replays on each of the three tested runtimes. The slow and fast routes use
bounded feedback on Linux. All 42 TTC DS objectives have simulator evidence,
including the stopped Thwomp with separate timings for eight seeds. The core
inventory has 102 fixed recordings and ten objectives with separate seed plans;
none of the 112 terminal objectives is left without simulator evidence. On 28 November the importer adopted the game's actor
rotation order, and [20 recordings in seven scenes](benchmarks/sunshine_rotation_order_20261129.json)
were redone or revalidated; their targets supersede the older figures above. All three Sunshine collection-only variants meet their
all-active-coins criterion. [Completion ledger](docs/LEVEL_COMPLETION_PROGRESS.md).

## Current results

All in this simulator, on 13 December 2026, unless a row says otherwise. A completion here does not show completion in the game.

| What | Result | How |
| --- | --- | --- |
| Core course inventory | 126 of 126 terminal objectives have replay evidence | searched control sequences, not policies; part of the DS Tick Tock Clock evidence predates its solid bricks and has to be recorded again ([PENDING_WORK](docs/PENDING_WORK.md), [ledger](docs/LEVEL_COMPLETION_PROGRESS.md)) |
| Sunshine secret courses without FLUDD | all 10 completed by a policy that found the path itself; three are fragile with sampled actions | pure PPO that restores states while training; one seed per course ([record](docs/SUNSHINE_SECRET_PURE_RL.md)) |
| Sweet Sweet Galaxy | completed from spawn after 400 million controls, one seed | PPO + RND without state restores; does not carry over to Dolphin ([record](docs/SWEET_SWEET_PURE_RL.md)) |
| Twisty Trials and Sweet Sweet in the real games | stars in 30 of 32 and 32 of 32 starts in Dolphin, all from start delays never used before (23 December) | PPO only in this simulator, starting along a route it found itself; no help while playing ([record](docs/EMULATOR_COMPLETIONS.md#networks-trained-with-the-corrected-simulator-23-december-2026)) |
| Tick Tock Clock in the real Super Mario 64 DS | star 4 in 30 of 32 starts in DeSmuME, all from start delays never used before (24 December) | PPO only in this simulator, starting along a route recorded from an earlier network of the same training; no help while playing | [starts and limits](docs/EMULATOR_COMPLETIONS.md#tick-tock-clock-in-super-mario-64-ds-24-december-2026) |
| Supreme Challenge: Sweet Sweet, Center of the Universe, Tick Tock Clock and `rico_ex1` in one course | star in 101 of 128 sampled attempts from the start (31 December), and in 93 of 128 with the 3 health of Super Mario Galaxy | PPO only in this simulator, with Galaxy movement in all four as it was before the calibration of 22 December, and with ten hazards out of their place; starting along a route it found itself; no help while playing ([measurements](benchmarks/supreme_first_wins_20261231.json)) |
| The same course with the calibrated movement and every hazard in its place | star in 205 of 256 attempts from the start, and in 94 of 128 with the movement added on 1 January: not reliable yet | one network, in this simulator only, with 3 health; merged from three networks and then trained by PPO along a route whose clock and Rico parts came from a search program; no help while playing; it takes its preferred action more often than in training, without that it wins 146 of 256 ([measurements](benchmarks/supreme_calibrated_sharp_20270102.json)) |
| Luigi's Purple Coin Chaos, 10 clones | 100 coins and the star in 102.47 s of 120 s, 2 damage | go-to-coin policy plus search over simulator snapshots ([record](docs/TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026)) |
| Luigi's Purple Coins (SMG1) | 100 coins and the star in 101.47 s of 180 s, no damage | the same policy, not retrained, plus the search ([record](docs/TWO_TRACK_BENCHMARK.md#the-same-agent-and-search-on-luigis-purple-coins-smg1)) |
| Procedural coin and star courses | 97% of the coins and the star in 55 of 64 episodes on unseen generated courses with moving platforms, vanishing blocks and clones | one go-to-coin PPO agent, one seed; with a search over snapshots, the variant specialised on Chaos completes Chaos (94.5 s of 120 s) and SMG1 (98.4 s of 180 s) ([record](docs/PROCEDURAL.md)) |
| Cross-game enemy AI & 23 playable worlds | 42 behaviors in `src/sim/actor_ai.rs` (CPU + CUDA GPU), **143/143** active enemies across 23 playable worlds, **8/23** zero-death full-start routes verified | `tools/build_playable_worlds.py` + native `mario-rl explore` ([PLAYABLE_WORLDS](docs/PLAYABLE_WORLDS.md), [report](benchmarks/playable_worlds_explore_20261213.json)) |
| Authentic Galaxy HP, pose/camera calibration & GPU parity | Opt-in 3/6 HP (`--galaxy-health` + `life_up`), `air_time`/`walk_phase` pose sync, `0.0000 m` camera distance error & `0.0000 rad` pitch error vs binary records; bit-exact CPU vs GPU parity with `game_visuals` on (`max_abs_rgb_diff = 0.0`) | `src/sim/pose.rs`, `src/sim/sensors.rs`, `python/mario_rl/game_visuals.py` ([report](benchmarks/pose_camera_calibration_20261213.json)) |
| GPU-native exploration & reverse curriculum in PPO | Device-resident Go-Explore archive (`--gpu-explore`) and route-anchored reverse curriculum (`--explore-route`) via `GpuSnapshot`/`restore_many` inside `tools/train_accelerated_ppo.py` | `python/mario_rl/gpu_explore.py` ([GPU](docs/GPU.md#gpu-native-exploration-archive-and-reverse-curriculum-13-december-2026), [report](benchmarks/gpu_explore_ppo_20261213.json)) |

Open: policies that complete the long courses by themselves and withstand perturbations, and
transfer to the original games.

## Train

```powershell
python examples/train_ppo.py --level levels/tutorial.json --num-envs 128
python examples/train_ppo.py --level levels/twisty_trials_original.json --variant double_time --num-envs 256
python examples/evaluate.py --checkpoint runs/ppo.pt --episodes 10
python examples/scripted_tutorial.py --variant both
```

`--gpu` runs the training environments of these examples on an NVIDIA GPU after
`tools/build.ps1 -Gpu` ([GPU simulation](docs/GPU.md)). The longer studies have their own trainers,
with their commands in their records:

| Trainer | Task |
| --- | --- |
| `tools/train_accelerated_ppo.py` | device-resident GPU PPO (vector or native camera) with `--gpu-explore` and `--explore-route` ([GPU](docs/GPU.md)) |
| `tools/train_sunshine_secret_pure_rl.py` | one Sunshine secret course ([record](docs/SUNSHINE_SECRET_PURE_RL.md#reproduce)) |
| `tools/train_sweet_pure_rl.py` | Sweet Sweet with RND/ICM/NGU bonuses ([record](docs/SWEET_SWEET_PURE_RL.md#reproduce)) |
| `tools/train_chaos_spatial_rl.py`, `tools/train_chaos_goto_rl.py`, `tools/plan_chaos_completion.py` | the Purple Coin levels ([steps](docs/LEARNING.md#purple-coin-pipeline-11-december-2026)) |

PPO saves metrics and checkpoints. `--normalize-obs` and `--normalize-reward` enable running-statistics normalization; observation statistics are stored in checkpoints and restored at evaluation. Historical runs reported about 99% training success and 50/50 deterministic evaluations on the short `segment_landing` tutorial, with normalization. Those deterministic episodes repeat the same conditions; they do not establish robustness, and the checkpoints have not been reevaluated on the replacement computer/current build. The historical recipe is `python examples/train_ppo.py --level levels/tutorial.json --variant segment_landing --updates 800 --normalize-obs --normalize-reward --log-std-init 0 --entropy 0.02 --lr 1e-4 --gamma 0.995 --seed 1`. A [23 November pure-RL PPO pilot](benchmarks/tutorial_pure_rl_20261123.json) now completes the full authored tutorial from spawn: `main` has 16/16 nominal greedy completions without deaths; `coin_route` has 16/16 with three native checkpoint respawns per episode. The original-level perturbation grid has 288/288 and 195/288 completions respectively, with one training seed per task; stability under perturbations remains open. A [paired target-field check](benchmarks/tutorial_goal_contract_20261123.json) reproduces those raw observations/results and evaluates an explicit final-goal adapter matching the frozen training task: both nominal greedy missions then finish in 98 controls without deaths. The same policy weights are used, and sampled/noisy failures remain. The original-course recording counts describe offline planner inputs; separate learned-policy evidence is identified explicitly. See [learning tools](docs/LEARNING.md) and [historical Sweet Sweet experiments](docs/SWEET_SWEET_AGENT.md).

A [three-training-seed follow-up](benchmarks/tutorial_training_seeds_20261123.json) adds four runs and 2,304 evaluation episodes, retaining every final checkpoint. With explicit-goal inputs, all three `coin_route` seeds finish the nominal greedy condition without deaths; `main` seed 2 requires nine respawns per episode. Training-seed sensitivity and failures under perturbations remain.

A pure-RL pilot on imported Sunshine Rico Ex0 trained three PPO models from the original entrance using full starts and no demonstrations. On the archived level, the final sampled policies finish 141/144 nominal episodes, all successful episodes without deaths. Greedy policies finish 48/144, and untrained sampled baselines finish 21/144. All seeds and failures are retained. These counts cover a short scene with a nearby goal. [25 November PPO study](benchmarks/sunshine_rico_pure_rl_20261125.json).

The active Rico Ex0 revision corrects one rolling block's orientation and axis. It reproduced the archived outcomes in all 540 canonical evaluation conditions, including ones using untrained policies. [Rico Ex0 revision evidence](benchmarks/rico_ex0_rotation_candidate_20261128.json).

The [matched BTR-style controls](benchmarks/sunshine_rico_btr_pure_rl_20261125.json) have 0/144 nominal greedy completions on Rico Ex0. A [separate seeded NoisyNet evaluation](benchmarks/sunshine_rico_btr_noisy_eval_20261125.json), with frozen weights and no uniform exploration epsilon, gives 54/144 versus an untrained 16/144. All three training seeds are retained; one still fails. The evaluator now supports this explicit stochastic BTR mode, while greedy remains the default.

An opt-in `--action-history requested` now appends the policy's own previous command to vector inputs, with reset/successor handling and automatic checkpoint restoration. The [six-run parameter-matched study](benchmarks/rico_action_history_20261125.json) retains all outcomes: sampled nominal 143/144 with history versus 141/144 for zero channels, but greedy 48/144 versus 96/144. The default input layout remains unchanged; this does not resolve deterministic stability or long-course learning.

Structured **Experiment Tracking** (`python/mario_rl/tracking.py`: SQLite `runs/experiments.db`, TensorBoard `runs/tensorboard/`, JSONL/CSV, and optional MLflow; queried via `tools/query_experiments.py`) and the **Two-Track Controlled Benchmark Suite** (`python/mario_rl/benchmark_suite.py`, `python/mario_rl/learners.py`, `tools/run_benchmark_matrix.py`) enforce a strict invariant base reward contract (`death_penalty = 0.0`, fixed `damage_penalty = 1.0`, fixed `goal_reward = 50.0`, `step_cost = 0.0`) while varying only route/exploration shaping across **Track A (Known Route)** and **Track B (Unknown Route)** and eight algorithm families (`ppo`, `ppo_gru`, `btr`, `official_btr`, `bbf_lite`, `qrdqn`, `ga`, `es`, `world_model`, including vendored official `VIPTankz/BTR` MIT in `third_party/btr/`). See the full 68-run 120k screening, 15-arm 3M scale-up, and 3-seed confirmation (`ppo waypoint_discrete` **59.2 ± 6.2%** `best.pt`, `ppo_gru smg_rl_recipe` **53.6 ± 22.4%**, `ppo smg_rl_recipe` **48.0 ± 19.9%**, `btr` **3.0 ± 0.8%**, `official_btr` **1.4 ± 0.9%**) in [TWO_TRACK_BENCHMARK](docs/TWO_TRACK_BENCHMARK.md).

To use the original SM64 controller, build the optional dependency and select the `sm64` backend with one instance. The backend shares native global state and its observations differ from the Rust ones; checkpoints keep the backend identification.

```powershell
python tools/build_libsm64.py --fetch
python examples/train_ppo.py --backend sm64 --num-envs 1 --level levels/ttc_sm64_static.json --rom roms/baserom.us.z64
```

See [the SM64 backend contract](docs/SM64_REFERENCE.md). It requires the supported US ROM and does not implement Galaxy or DS physics.

`scripted_tutorial.py` is a deterministic verification controller that completes both tutorial missions with ten coins and a star. It reads snapshots to test the physics and objective completion; it is not a learned agent.

Waypoints can grant one-time rewards, form ordered routes, unlock stars through `requires.waypoints`, define respawn checkpoints and serve as the start of a variant through `spawn_waypoint`. The tutorial includes `segment_landing` to train from the middle of the course; rewards before the spawn are not granted. The editor creates and configures these points visually. See [the format and rules](docs/LEVELS.md).

Rewards beyond the base ones are configurable per level or variant and combine freely: a continuous route reward, a 3D approach-to-target reward, a count-based novelty bonus, waypoint scaling and an idle limit. See [Reward configuration](docs/LEVELS.md#reward-configuration).

Collectibles can also stay dormant until an event: `switches` (ground pound) and `breakables` (boxes) release coins — including with a lifetime, like the blue coins of Tick Tock Clock — and a star can appear at the player's position once its `requires` are met (the 100-coin star). The TTC importer already emits these rules; see [Dynamic events](docs/LEVELS.md#dynamic-events).

```python
import numpy as np
from mario_rl import BatchEnv

with BatchEnv("levels/tick_tock_clock.json", num_envs=256) as env:
    obs, info = env.reset(seed=42)
    actions = np.zeros((256, 5), dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(actions)
    # The arrays are reused: copy them before storing them in a rollout.
    done = terminated | truncated
    if done.any():
        obs, info = env.reset_done(done, seed=43)
```

There is no autoreset. After an episode ends, `step` keeps the state and returns zero reward until reset. Seeds control the imported N64 TTC random-clock mechanisms; full-game RNG ordering is not reproduced. General domain randomization is not implemented. Repeating the same seed and actions produces the same states on the same build/platform.

The five actions are `[move_x, move_z, jump, crouch, spin]`. Buttons activate above 0.5; jumping depends on the rising edge. With local gravity, the movement axes are projected onto the tangent plane. Simplified running, air control, consecutive jumps, long jump, backflip, side flip, wall jump, ground pound and the Galaxy spin are included. See [the simulation contract](docs/SIMULATION.md) and [the Python interface](python/README.md).

## Clips and figures

| Sweet Sweet Galaxy | Twisty Trials Galaxy |
| --- | --- |
| ![Mario crosses the last part of Sweet Sweet Galaxy to the star](docs/media/sweet_mario_20261227.gif) | ![Mario crosses the last prisms of Twisty Trials Galaxy to the star](docs/media/twisty_mario_20261227.gif) |

The last 20 seconds of two complete runs, from the start of the course to the star, drawn by the simulator. They are routes found by its own explorer, not the networks playing.

The figures come from the reports in `benchmarks/` (`tools/generate_doc_figures.py`) and the clips from runs of the simulator (`tools/render_video.py`).

<details>
<summary>Learners compared on Galaxy courses, December 2026</summary>

Progress towards the star within a fixed budget, not completions. The reports are in [cross-repository benchmarks](docs/CROSS_REPO_GALAXY_BENCHMARKS.md) and [benchmarks](docs/BENCHMARKS.md).

![Eleven learners over one million transitions on Twisty Trials and Center of the Universe](docs/media/fig_scaled_gpu_1m_twisty_center.png)

![World models, distributional learners and memory networks on Sweet Sweet](docs/media/fig_world_distrl_pomdp_ssms_20261220.png)

![Offline learning, network shapes, multi-agent learners and symbolic search](docs/media/fig_advanced_rl_paradigms_20261220.png)

</details>

<details>
<summary>Earlier clips and figures, 5 to 17 December 2026</summary>

The clips of this section were made before the renderer had a figure for the player, who appears as a red marker.

* **Zero-route Go-Explore + GRU completions (native Rust renderer + HUD, continuous 30 fps MP4 + fluid highlight GIF, `0` teleports verified):**
  * [Sweet Sweet Galaxy (`scenario_1`, 0-route clean after conveyor-wrap fix, `16/16` `full_start` greedy, `1,846` steps, `max_step_dp = 1.36 m`, `0` teleports) — GIF](docs/media/sweet_sweet_go_explore.gif) | [MP4](docs/media/sweet_sweet_go_explore.mp4) | [Star Snapshot](docs/screenshots/sweet_sweet_go_explore_star.png)
  * [Tick Tock Clock N64 (`star_04_slow`, `y = +73.0 m`, 0-route, `16/16` `full_start` greedy, `6,972` steps, `max_step_dp = 2.02 m`, `0` teleports) — GIF](docs/media/ttc_n64_star04_rrt.gif) | [MP4](docs/media/ttc_n64_star04_rrt.mp4) | [Star Snapshot](docs/screenshots/ttc_n64_star04_rrt_star.png)
  * [Tick Tock Clock DS (`star_4_slow`, DS Mario, `y = +71.45 m`, 0-route verified `5,152` steps, `max_step_dp = 0.82 m`, `0` teleports) — GIF](docs/media/ttc_ds_star04_ds_mario_rrt.gif) | [MP4](docs/media/ttc_ds_star04_ds_mario_rrt.mp4) | [Star Snapshot](docs/screenshots/ttc_ds_star04_ds_mario_star.png)
  * [Center of the Universe Original (`course_before_bowser`, SMG1 disc import, `202` meshes, 0-route via native Rust `mario-rl explore` in `70.6 s` at `133,205 sps`, `16/16` `full_start` greedy GRU, `5,081` steps, `max_step_dp = 2.95 m`, `0` teleports) — GIF](docs/media/center_original_zero_route.gif) | [MP4](docs/media/center_original_zero_route.mp4) | [Star Snapshot](docs/screenshots/center_original_zero_route_star.png)
  * [Twisty Trials Galaxy (`spinning_spinning`, SMG2 disc import, 0-route in `2.77 s` at `455,176 sps`, `1,709` steps, `max_step_dp = 1.45 m`, `0` teleports) — GIF](docs/media/twisty_spinning_zero_route.gif) | [MP4](docs/media/twisty_spinning_zero_route.mp4) | [Star Snapshot](docs/screenshots/twisty_spinning_star.png)
  * [Twisty Trials Galaxy (`double_time`, SMG2 disc import, 0-route in `8.45 s` at `315,237 sps`, `2,914` steps, `max_step_dp = 1.74 m`, `0` teleports) — GIF](docs/media/twisty_double_time_zero_route.gif) | [MP4](docs/media/twisty_double_time_zero_route.mp4) | [Star Snapshot](docs/screenshots/twisty_double_time_star.png)
  * [Tall, Tall Mountain Slide N64 (`slide`, 0-route in `3.11 s` at `905,972 sps`, `1,630` steps, `max_step_dp = 1.39 m`, `0` teleports; all 6/6 N64+DS Slides solved) — GIF](docs/media/sm64_ttm_slide_zero_route.gif) | [MP4](docs/media/sm64_ttm_slide_zero_route.mp4) | [Finish Snapshot](docs/screenshots/sm64_ttm_slide_finish.png)
  * [Rainbow Ride N64 (`star_03`, 8 Red Coins in the Maze + Star, 0-route in `88.41 s` at `386,739 sps`, `4,566` steps, `deaths = 0`, `max_step_dp = 1.35 m`, `0` teleports) — GIF](docs/media/rr_star_03_zero_route.gif) | [MP4](docs/media/rr_star_03_zero_route.mp4) | [Star Snapshot](docs/screenshots/rr_star_03_star.png)
  * [Luigi's Purple Coin Chaos, an 8 December policy before the completion (`scenario_2`, pure-RL Hybrid Spatial-CNN `5×32×32` + 10 staggered SMG2 `InstantInferno` Cosmic Clones, `~98.3M` cum. steps: **`86/100`** train peak, **`69/100`** deterministic greedy in `2,386` steps, **`53.8` mean / `79` max** sampled @upd 700, `0` teleports; `0/16` full star) — GIF](docs/media/chaos_spatial_cnn_10clones_69coins.gif) | [MP4](docs/media/chaos_spatial_cnn_10clones_69coins.mp4) | [Snapshot](docs/screenshots/chaos_spatial_cnn_10clones_69coins.png)

![Live Native Rust Renderer Showcase](docs/media/fig_native_game_visuals_showcase.png)

![GPU-Native Exploration, Reverse Curriculum & Camera Calibration](docs/media/fig_gpu_explore_and_calibration.png)

![Playable Worlds Enemy AI Coverage & Route-Free Explore Sweep](docs/media/fig_playable_worlds_coverage.png)

![Verified Project Coverage & Flat-Lab GPU Timing](docs/media/fig_project_progress_20261213.png)

![GPU Action Heads, MARL Race Elo Tournament & CTDE Coop/Tag Study](docs/media/fig_action_heads_and_marl_20261216.png)

![Fair Matched-Budget PPO vs BTR & 3D MARL Collision Study](docs/media/fig_ppo_vs_btr_fair_20261216.png)

![Cross-Repository Galaxy Benchmarks (3D SciML PINN, PPO Single-Delta Ablations, Cross-Paradigm & Offline RL on Genuine SMG1)](docs/media/fig_cross_repo_galaxy_benchmarks_20261217.png)

![Hybrid Continuous Action Heads, Policy Backbones, and Multi-Course MoE Gating on Genuine SMG1/SMG2](docs/media/fig_hybrid_backbones_and_merging_20261217.png)

* **Genuine SMG1 `sweet_sweet_original.json` Visuals (retail disc import, local-only):**
  * [SMG1 Retail Sweet Sweet Thought-by-Thought 3D Policy Dashboard (Chase Camera + Top-6 Actions + Live `V(s)`) — GIF](docs/media/sweet_sweet_original_dashboard.gif) | [Snapshot](docs/screenshots/sweet_sweet_original_dashboard.png)
  * [SMG1 Retail Sweet Sweet 4-Agent `Mario` vs `Luigi` 3D MARL (`coin_hoard`, `body_collision=True`) — GIF](docs/media/marl_sweet_sweet_retail_mario_luigi.gif) | [Snapshot](docs/screenshots/marl_sweet_sweet_retail_mario_luigi.png)

* **True-3D Multi-Agent RL simulations (native Rust z-buffer `mrl_rasterize`, `tools/render_marl_video.py`, with `body_collision` + factorized heads; all on authored curriculum levels, NOT retail ROM/ISO imports):**
  * [4-Agent Competitive 3D Race on authored `tutorial.json` (`IPPO` factorized, `WINNER: A0`) — GIF](docs/media/marl_race_4agents.gif) | [Snapshot](docs/screenshots/marl_race_4agents.png)
  * [4-Character Heterogeneous 3D Race (`Mario/Luigi/Wario/Yoshi`) on authored `tutorial.json` (`IPPO` factorized, `WINNER: A3`) — GIF](docs/media/marl_ds_4chars_race.gif) | [Snapshot](docs/screenshots/marl_ds_4chars_race.png)
  * [4-Agent Cooperative 3D Switch Unlock on authored `tutorial.json` (`CommMAPPO` factorized, `WINNER: A0,A1,A2,A3`) — GIF](docs/media/marl_coop_switch.gif) | [Snapshot](docs/screenshots/marl_coop_switch.png)
  * [4-Agent Vertical 3D Race on authored proxy `tick_tock_clock.json` (`IPPO` factorized, N64-inspired curriculum, not retail ROM) — GIF](docs/media/marl_ttc_3d_race.gif) | [Snapshot](docs/screenshots/marl_ttc_3d_race.png)

</details>

## Video

`tools/render_video.py` runs any level in the real Rust simulator and exports **MP4** (`libx264`, `yuv420p`), compact palette-quantized **GIF**, and **PNG/JPG snapshots** (`--snapshot`). It supports two backends:

* **Native Rust z-buffer RGB renderer (`--trajectory` / `--policy-checkpoint`):** renders directly via `BatchEnv.render(..., channels=3)` with real depth buffering, moving meshes, hazards, coins, stars, and a Pillow telemetry HUD (step, altitude `Y`, 3D distance to star, HP, progress bar, and `STAR COLLECTED!` banner), plus `--stride N` temporal subsampling and configurable indoor/outdoor chase camera (`--distance`, `--lift`, `--fov`).
* **3D Matplotlib chase camera (demo / `--idle` / `--spawn`):** includes exponential camera smoothing (EMA), recent trajectory trail, analytic platforms, and goal-star rendering.

```powershell
# Replay a Go-Explore / RRT zero-route trajectory as GIF + highlight snapshot:
python tools/render_video.py --level levels/sweet_sweet_original.json --variant scenario_1 `
    --trajectory runs/sweet_sweet_go_explore_phase2_gru/discovered_trajectory.json `
    --stride 10 --fps 20 --output docs/media/sweet_sweet_go_explore.gif `
    --snapshot docs/screenshots/sweet_sweet_go_explore_star.png

# Roll out a trained PolicyAgent (GRU/MLP) checkpoint deterministically:
python tools/render_video.py --level levels/tick_tock_clock_original.json --variant star_04_slow `
    --policy-checkpoint runs/ttc_n64_star04_rrt_star/best.pt --stride 5 --distance 2.8 --lift 1.2 `
    --output docs/media/ttc_n64_star04_rrt.mp4

# Legacy 3D matplotlib demo patrol:
python tools/render_video.py --level levels/twisty_trials_original.json --variant spinning_spinning --seconds 10 --azimuth 0 --elevation 28 --output docs/media/twisty_trials_demo.mp4
```

`docs/media/twisty_trials_demo.mp4` and `docs/media/rainbow_ride_carpet.mp4` remain as legacy 3D matplotlib demos. It needs NumPy, Pillow, matplotlib, imageio, imageio-ffmpeg, and the compiled Rust library.

## Terminal and performance

```powershell
.\target\release\mario-rl.exe validate
.\target\release\mario-rl.exe bench levels/tick_tock_clock.json --envs 256 --steps 1000 --json
python tools/benchmark.py --threads 1 4 8 16 --repeats 3
.\target\release\mario-rl.exe rollout levels/tutorial.json --steps 600 --output runs/rollout.jsonl
.\target\release\mario-rl.exe set levels/tutorial.json /spawn/position '[0,0.55,1]'
.\target\release\mario-rl.exe add levels/tutorial.json platforms '{"id":"new_box","position":[40,-0.5,0],"size":[4,1,4]}'
```

`validate` checks references, IDs, dimensions and parameters. `set` uses a JSON Pointer; `add` adds an entity. Both validate before replacing the file. The editor can also save/export JSON, add objects, adjust rotation/motion and visualize gravity fields. The generator `python tools/generate_levels.py` recreates the examples and **overwrites** the corresponding files; keep copies of edited maps.

The core uses `f32`, a fixed step, four substeps per action, a BVH for static and mesh collision, geometry shared between instances and contiguous buffers reused at the C/Python boundary. Level JSON parsing and rendering are separate from the native `step` loop; runtime entities such as player-created clouds can grow dynamic storage. Batches of 64 or more instances use Rayon. Set `RAYON_NUM_THREADS` before starting the process to measure the effect on your CPU.

The benchmark includes physics, state observations and resets; it does not include the neural network or rendering. Rust/CPU was chosen for this implementation of collisions and heterogeneous mechanisms. There is no evidence here that it is faster than every JAX backend, and the simulator is not differentiable. The same sources can also run on an NVIDIA GPU, built with `tools/build.ps1 -Gpu`: see [GPU simulation](docs/GPU.md). In the examples, `--device cuda` alone moves only the policy to the GPU; `--gpu` moves the environments.

Measurements from the replacement computer and the separate historical results are in [benchmarks](docs/BENCHMARKS.md). `benchmarks/latest.json` is a preserved historical report, despite its filename. With an isolated `-TargetDir`, the CLI stays in that build directory; pass its full path with `tools/benchmark.py --binary <path>`. Setup publishes the DLL to this checkout, not the CLI. The harness rejects a CLI older than the Rust sources by default and records its hash; file times alone do not prove a source/binary match.

The [documentation audit](docs/DOCUMENTATION_AUDIT.md) records corrected claims, checked evidence and the remaining verification limits. Historical training speeds have not been reproduced on this computer. Selected historical checkpoints were reevaluated separately, and new training studies retain their own source/build context.
The complete known-work inventory is [PENDING_WORK](docs/PENDING_WORK.md): it names
every unverified objective, separates inspection/collection scenes and lists
remaining mechanics, learning, transfer and optional additions. Its generated
coverage is checked in CI; missing replay evidence is not proof of impossibility.

## Layout

```text
src/           schema, collision/BVH, physics, batching, C ABI and CLI
levels/        self-contained level files
python/        ctypes interface and Gymnasium adapter
examples/      smoke test and PPO
editor/        Three.js editor + local Python server
tools/         build, importers, trainers, searches, audits and measurements
tests/         simulation, importer, learner and editor tests
benchmarks/    JSON reports behind the claims in the documents
gpu/           device crate of the GPU build and its std stand-ins
include/       C header of the native library
third_party/   vendored BTR (MIT)
.github/       CI and SDK packaging
docs/          contracts, references, format and limits
```

## Documentation

| Topic | Documents |
| --- | --- |
| State of the project | [STATUS](docs/STATUS.md), [ROADMAP](docs/ROADMAP.md), [PENDING_WORK](docs/PENDING_WORK.md), [completion ledger](docs/LEVEL_COMPLETION_PROGRESS.md), [documentation audit](docs/DOCUMENTATION_AUDIT.md) |
| Simulator | [SIMULATION](docs/SIMULATION.md), [LEVELS](docs/LEVELS.md), [AVATARS](docs/AVATARS.md), [PLAYABLE_WORLDS](docs/PLAYABLE_WORLDS.md), [GPU](docs/GPU.md), [REACHABILITY](docs/REACHABILITY.md), [SM64 reference](docs/SM64_REFERENCE.md), [Reverse engineering](docs/REVERSE_ENGINEERING.md), [REFERENCES](docs/REFERENCES.md) |
| Importing courses | [SM64 static](docs/IMPORT.md), [SM64 dynamic](docs/IMPORT_SM64_DYNAMIC.md), [other N64](docs/IMPORT_COURSES.md), [Rainbow Ride](docs/IMPORT_RAINBOW_RIDE.md), [slides](docs/IMPORT_SLIDES.md), [DS](docs/IMPORT_DS.md), [Galaxy](docs/IMPORT_GALAXY.md), [Sunshine](docs/IMPORT_SUNSHINE.md) |
| Learning | [LEARNING](docs/LEARNING.md), [MARL](docs/MARL.md), [action spaces & protocols](docs/ACTION_SPACES_AND_PROTOCOLS.md), [cross-repo Galaxy benchmarks](docs/CROSS_REPO_GALAXY_BENCHMARKS.md), [Python interface](python/README.md), [learner comparison](docs/LEARNER_COMPARISON.md), [two-track benchmark](docs/TWO_TRACK_BENCHMARK.md), [Sunshine pure RL](docs/SUNSHINE_SECRET_PURE_RL.md), [Sweet Sweet pure RL](docs/SWEET_SWEET_PURE_RL.md), [procedural courses](docs/PROCEDURAL.md), [Sweet Sweet history](docs/SWEET_SWEET_AGENT.md), [independent RL audit](docs/INDEPENDENT_RL_AUDIT.md) |
| Tools around it | [editor](docs/EDITOR.md), [routes](docs/ROUTES.md), [CI](docs/CI.md), [SDK packaging](docs/SDK_PACKAGING.md), [SDK preview 0.1.0](docs/SDK_PREVIEW_0_1_0.md) |
| Sister projects | [mario-level-editor](https://github.com/PedroM2626/mario-level-editor) edits stages and plays them in the original games; **Join stages** here [reads the stages saved with it](docs/EDITOR.md#stages-saved-by-the-level-editor), [mario64ds-rl](https://github.com/PedroM2626/mario64ds-rl), [smg-rl](https://github.com/PedroM2626/smg-rl) |
| Measurements and history | [BENCHMARKS](docs/BENCHMARKS.md), [report index](benchmarks/README.md), [17 November continuation](docs/CONTINUATION_2026-11-17.md) |
