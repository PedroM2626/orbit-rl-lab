# Pending work and possible additions

Updated on 13 December 2026. All work stays on the sole `main` branch.
The user now requests the former optional additions as well, except the original
Bowser fight. The original course counts below remain a separate evidence scope;
they do not cover the expanded imports, renderer or editor work.
The [completion ledger](LEVEL_COMPLETION_PROGRESS.md) and [PENDING_WORK](PENDING_WORK.md)
record **126/126 verified terminal objectives** (`unverified_terminal_objectives: 0`):
**102 fixed course/mission recordings** passing 8/8 full-start native replays, plus
**24 seed-plan cohorts** (all 7 N64 random-clock objectives, all 3 DS fixed-clock
Thwomp objectives, and all 14 DS random-clock objectives, including the 5 final DS
random-clock Luigi cohorts verified 8/8 on Windows GNU/MSVC on 5 December 2026).
This is offline simulator reachability; robust learned policies and game transfer
remain open. On 10 December the evidence of six routes was renewed on the current
local imports
([details](PENDING_WORK.md#recording-state-on-the-main-machine-on-10-december)).
See [STATUS](STATUS.md) for implemented content and
[the documentation audit](DOCUMENTATION_AUDIT.md) for evidence and limits.
The exhaustive known-work list is [PENDING_WORK](PENDING_WORK.md), with each
unverified objective and a generated inventory of every level file. Its coverage
counts distinguish terminal objectives, inspection variants and collection scenes
without a placed Shine. Raw importer warnings are inventoried without assuming
they all represent unimplemented gameplay requirements.

## Priority order

1. Keep origin-to-goal evidence current for the 126 objectives in the core
   inventory. Validate added objectives and visits from their original spawn.
   Preserve level, native-build and control fingerprints and distinguish one
   fixed recording from per-seed replanning.
2. Compare original-game trajectories against the adapters before describing
   movement as calibrated. Source constants alone do not establish matching
   collision, steering, timing or player state.
3. Run matched **pure-RL** PPO/BTR experiments with equal transition budgets,
   several seeds and frozen full-start policy evaluation. Archive discovery
   success, policy success and robustness must be reported separately.
4. Extend the existing isolated Dolphin probe into a validated observation and
   camera/control adapter, then test transfer. A successful native recording
   does not establish original-game completion. Done for Twisty Trials and Sweet Sweet
   on 23 December 2026 ([30 and 32 of 32 starts](EMULATOR_COMPLETIONS.md#networks-trained-with-the-corrected-simulator-23-december-2026));
   Tick Tock Clock DS followed on 24 December ([30 of 32 starts](EMULATOR_COMPLETIONS.md#tick-tock-clock-in-super-mario-64-ds-24-december-2026)).
   Center of the Universe is next.
5. Repeat performance tests on an idle computer before selecting production
   thread counts or estimating training time. The [new measurements](BENCHMARKS.md)
   include concurrent workload; historical learning speeds were not rerun.

## Planned course: supreme challenge

One course that chains the hardest stages, requested on 10 December 2026 as the final test for an
agent: Sweet Sweet Galaxy, Center of the Universe, Tick Tock Clock N64 with the fast clock, and
Sunshine's `rico_ex1`, in that order. The order is an estimate of increasing difficulty.

A first draft exists: [build_supreme_challenge.py](../tools/build_supreme_challenge.py) writes
`levels/supreme_challenge_original.json` from the local imports (game data, not committed). The
sections stand side by side, a launch star at the end of each one leads to the next, and a Shine
at the end of `rico_ex1` is the goal. Checked in the simulator: the level loads, Mario stands at
the start of each section, the three links arrive, and touching the final Shine ends the episode.

Open before it counts as a course:

1. Train a policy that completes it. Exploration found a route to the star, now without hits, but no
   network finishes from the start ([open work](PENDING_WORK.md#10-composite-stage-supreme-challenge)).
2. Decide the physics. A level has one profile, so the draft uses the Galaxy Mario and a gravity
   of 28 m/s² everywhere, which changes Tick Tock Clock (36 m/s²) and `rico_ex1`.
3. Check what depends on the original profiles, such as the poles of `rico_ex1`, and the movement
   of the clock mechanisms.
4. Train on it only after an agent completes each section alone. `rico_ex1` is completed by
   pure RL in 68 of 100 sampled episodes (see [the Sunshine pure-RL record](SUNSHINE_SECRET_PURE_RL.md)).

## Known gaps in levels and mechanics

| Area | Remaining work |
| --- | --- |
| Galaxy 1/2 | Center's requested course through the final stairs is verified (7,231 controls); the original Bowser fight is outside scope. `Cloud Mario` / `SpinCloudBlock` (`cloud.source_laws`, including wind drift and enemy destruction), `Yoshi` (`yoshi.source_laws`: closed-form `SB4E01` 60 Hz flutter, `MarioConstTable[2]` `10.8 m/s`, Dash Pepper `1.8×`, 2-jump cap, midair dismount jump), `MarioHang` front/back/side ledge hang & moving-wall tracking (`galaxy_foot.hang`), `Bee`/`Boo`/`Fire` (`FireMarioBall`)/`Spring`/`Ice`/`Rainbow` power-ups (`player_physics.galaxy_powers`), SMG1 post-ground-pound double jump (`pound_jump_double`), `LavaProminence`, `ElectricRail`, slide-exit walk zeroing (`stops_walk`), `world_pad_down`, `calcDistToCeil` non-press check, and gravity-turn head-pivot push (`head_pivot`) are ported and compiled into both CPU and CUDA GPU PTX (`tools/build.ps1 -Gpu`, [REVERSE_ENGINEERING](REVERSE_ENGINEERING.md)). Remaining gaps: bound-launch steering/cameras, exact matrix blending, original visuals/effects/fade, exact wire curves, faithful clone AI, `CollapsePlane` star-pointer pause, and Galaxy 2 actors absent from Garigari. |
| Sunshine | See the [verified Shine visits](LEVEL_COMPLETION_PROGRESS.md) and [open objectives](PENDING_WORK.md). All three collection-only scenes meet the all-active-coins criterion in eight seeds. Nine main hub/course scenes (`levels/sunshine_*_main.json`) and opt-in `--extra-actors` port 30 Hz `MapObjFloatOnSea`, `HamuKuri`/`HaneHamuKuri`, `HamukuriLauncher`, `SamboHead`, `HanaSambo`, `TobiPukuLaunchPad`/`TobiPuku`, and `TabePuku` from `doldecomp/sms` (now lock-stepped 1:1 with `sun_body` per-tick FLUDD spray and `HIP_DROP` crushes). Remaining enemy AI (`Yumbo` full AI), lamp traps, arbitrary rail branches/splines, water-particle physics, remaining player states, swim strokes, helmet/drowning animations and Dolphin trajectory calibration remain incomplete. |
| Sunshine calibration | With `--game-body` (`sun_body`), Mario, his nozzles, moving objects, and all six ported Sunshine enemy classes now step 1:1 lock-step with per-tick FLUDD spray rays ([measurements and gaps](IMPORT_SUNSHINE.md#lock-step-sun_body-enemy-interactions-25-december-2026)); paired Dolphin recordings for enemy trajectories remain open (no local Sunshine savestates). For the older adapter of the committed levels, the 120 Hz unit conversion is inferred. Water-particle clipping/count, rocket thrust, recoil, refill, jump-chain window, wall-slide timing, dive constants and TRollBlock culling/animation remain unverified against original-game recordings. |
| TTC DS | All 42 fixed-clock and all 14 random-clock objectives (56/56) have simulator evidence on Windows GNU/MSVC (nine random-clock cohorts still diverge on Linux GNU). Amps (`--amps`), Flame Chomp + slope burn (`--flame-chomp`, DeSmuME-verified), Enemy Switch/Spawner (`--enemy-spawners`), Heave-Ho (`--heave-ho-motion`), Sign (`--signs`), `ds_motion` (32,480 recorded controls), the game's own collision (`--game-body`, [compared over the course](IMPORT_DS.md#the-games-own-collision-22-december-2026) with all four characters), low ceiling and moving floor classes are ported as opt-in flags; a paired 21-route audit (`benchmarks/ds_ttc_optin_actors_audit_20261205.json`) confirms 18/18 `--enemy-spawners`, 17/18 `--flame-chomp`, 1/18 `--signs`, and 0/18 under `ds_motion` (`--amps`/`--heave-ho-motion`). Pole headstands, full cap/block/Power Flower states, Yoshi/Mega interactions, camera clipping, remaining CLPS effects, remaining enemy AI and single cross-seed random-clock policies remain open. |
| TTC N64 | All 21 fixed objective/clock combinations and all seven eight-seed random-clock cohorts are verified. Roll into the Cage also passes eight fresh seeds using one recording with feedback and bounded wait retries. `n64_body` (`--game-body`) matches `libsm64` within `1 cm` on 873/874 TTC runs and now routes `SmallBully` (`INTERACT_BULLY`) zero-damage knockback through `n64_struck(away, 0)` (`tests/n64_body.rs`). Airborne horizontal wind (`check_horizontal_wind`), `n64_hurt_counter` (`0/16` mismatches vs `libsm64`), `n64_flame_burn` (`ACT_BURNING_*`), `n64_slope_sliding` (`9.1 mm` max diff on 15° `SURFACE_VERY_SLIPPERY`), and `SmallBully` lava-death coin drops (`bully_spawn_coin`) are implemented. Remaining work includes single-attempt generalization, RNG actor ordering/culling and remaining enemy actors. |
| Other N64/DS courses | LLL Volcano `star_05` and `star_06` have verified 8/8 full-start routes both without and with `--enemies` (`star_05` 1,151 controls, `star_06` 1,266 controls, full HP, 0 deaths). Rainbow Ride has reference platforms/poles/flames/hearts but missing actors; only star 3 has a searched full route (8 December). DS Princess's Secret Slide now decodes Overlay 37 (`ARCHIVE/vs3.narc`) with genuine entrance and 50 coins; DS Rainbow Cruise imports 52 ROM dynamic platform meshes/paths; `tools/import_sm64ds_stages.py` discovers all 47 loose ROM stages and imported the 14 remaining main DS courses (`levels/sm64ds_*_static.json`). Stage-specific machinery, doors, warps, enemy AI and slide physics calibration remain open. |
| Editor | Basic collision-mesh modeling (vertices/faces, extrusion, scale, selection and undo), articulated skinned characters, mounts, contact shadows, surface materials, calibrated chase camera (`0.0 m` open-space distance error vs binary records), and genuine Nintendo locomotion & compound aerial clips across all four game families (Galaxy 1/2, Sunshine, and SM64 N64/DS from `roms/baserom.us.z64`) are implemented. Original retail 3D models/shaders remain excluded by design. |

## Learning evidence and remaining experiments

Results of 7 to 11 December 2026, all in the simulator:

- Procedural courses ([PROCEDURAL](PROCEDURAL.md)): training one go-to-coin agent on generated
  courses with moving platforms, vanishing blocks, clones and a star raised the held-out share of
  coins from 80% to 97%, but did not help Chaos or SMG1 (about 14 of 100 and 5 of 150 coins).
  With a search over snapshots, the agent specialised on variations of Chaos completes both
  stages with the star: Chaos in 94.5 s of 120 s and SMG1 in 98.4 s of 180 s (12 December).
  Open: repeats with more search seeds, a policy that needs no search, and the Dolphin transfer of
  the physics-jittered agent.
- Generated courses have a [measured difficulty](PROCEDURAL.md#measured-difficulty-toolscourse_difficultypy)
  (29 December). Open: train on the measured archive, preferring courses the agent wins only sometimes, and
  test it on real stages as well as generated ones.
- Luigi's Purple Coin Chaos is completed in 102.47 s and SMG1's Purple Coins in 101.47 s, by a
  go-to-coin policy plus a search over simulator snapshots
  ([record](TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026)).
  A policy that completes either one by itself is open.

- Pure PPO with no human route completes all 10 Sunshine secret courses without FLUDD from the
  entrance, each with a path the policy found itself. Three are
  fragile with sampled actions ([record](SUNSHINE_SECRET_PURE_RL.md)).
- PPO with RND and no state restores completed Sweet Sweet from the spawn after 400 million
  controls, in one seed. It does not get far in Dolphin
  ([record](SWEET_SWEET_PURE_RL.md)).
- The native explorer found routes for both Twisty Trials courses, all six slides and
  Rainbow Ride star 3. These are searches, not learned policies.

The items below are the earlier record.

The [25 November Rico Ex0 pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json)
adds learned PPO completions on one short imported Sunshine scene from its
original entrance: three final models give 141/144 nominal sampled successes
and 48/144 greedy successes, all successful episodes without deaths. Their
untrained sampled baselines give 21/144. All training seeds, failed/capped
evaluations and noisy conditions are retained. The goal is close to the entrance;
this does not resolve the long-course policy or robustness requirements.

The [matched BTR follow-up](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json)
adds three final controls at the same budget, with 0/144 nominal greedy successes.
The [separate frozen NoisyNet mode](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json)
gives 54/144 versus an untrained 16/144, without weight updates or uniform
exploration epsilon. One training seed still fails; long-course and cross-seed
robustness remain open. Explicit seeded NoisyNet evaluation is now supported.

The [parameter-matched own-command-history study](../benchmarks/rico_action_history_20261125.json)
adds six PPO runs and an opt-in vector observation suffix. On the original short
scene, requested history gives 143/144 sampled nominal successes versus 141/144
for identically sized zero inputs, but greedy is worse: 48/144 versus 96/144.
All initial parameter pairs match; the full 432-cell grid is retained. History
is supported and measured, while deterministic stability remains unresolved.

The [new Twisty comparison](../benchmarks/twisty_matched_20261122.json) completed
six million pure-RL transitions across six runs, with no full-start completions.
Its [81-cell robustness evaluation](../benchmarks/twisty_robustness_20261122.json)
also has no successes. Selected historical vector/pixel checkpoints were
[reevaluated on the new machine](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation),
with missing original-training hashes and one unreadable pixel checkpoint stated
explicitly. The older training numbers below remain historical, not new training.

The [23 November tutorial pilots](../benchmarks/tutorial_pure_rl_20261123.json) add pure-RL PPO completions from spawn: nominal greedy `main` is 16/16 without deaths, and `coin_route` is 16/16 with three native checkpoint respawns each. The original-level grid has 288/288 and 195/288 completions. One training seed per task, repeated nominal conditions and finite perturbations limit the conclusion; imported-game policies and stable death-free behavior under perturbations remain open. A [paired goal-field audit](../benchmarks/tutorial_goal_contract_20261123.json) reproduces that raw baseline and supplies the final-goal target expected by the frozen policies: both nominal greedy missions then finish in 98 controls without deaths. This opt-in adapter changes only target fields; stochastic/noisy failures remain.

The [training-seed extension](../benchmarks/tutorial_training_seeds_20261123.json)
now includes three seeds per tutorial task, with all four additional final
checkpoints evaluated in 144 new cells. Explicit-goal nominal `coin_route`
completions are death-free in all three seeds, while `main` seed 2 requires nine
respawns per episode in that condition. The finite seed extension is complete;
stable death-free behavior across seeds/perturbations remains open.

- PPO reported 50/50 deterministic evaluations on tutorial `segment_landing`;
  full `main` and `coin_route` tutorial policies remain unsolved by those runs.
  Repeated deterministic episodes do not measure generalization.
- Earlier Sweet Sweet pure-RL PPO/archive and BTR runs found the star through exploration
  but reported 0/64 full-start policy completions. BTR's self-discovered backward
  path curriculum reached about 51% of the course (59 M transitions, 210 minutes).
  That path curriculum **was run**; the separate generic `AnchorCurriculum`
  wrapper has only implementation tests, without demonstrated training benefit.
- Historical Sweet Sweet imitation reached 8/8 deterministic evaluations and
  succeeded 0/8 under 1% random action replacement. It remains in
  [the experiment history](SWEET_SWEET_AGENT.md), outside the current pure-RL plan.
- Default observations have 64 floats. Native mechanics add 12 (`features` = 76);
  avatar features add another 32 (`avatar` = 108); the twelve body-frame distance
  sensors produce `lidar` = 120. The legacy JSON `StateFeatures`
  wrapper instead adds 10, optionally three cloud and two Yoshi values.
- Native batched CPU rendering and native `mrl_scene` + CUDA `GpuBatchRenderer`
  (`--pixel-backend cuda`, `11.6×–57.3×` faster than legacy JSON `cuda-reference`,
  plus opt-in `--avatar-visuals` facing chevron) exist. Historical pixel PPO solved only the
  short tutorial variant (32/32 sampled, 0/32 greedy), not a full course.
  Game cameras/textures/shadows and successful full-course pixel learning remain requested work. Recurrent PPO
  and per-episode visual randomization have implementation tests and
  [finite full-spawn pilots](../benchmarks/recurrent_pixel_pilots_20261122.json),
  with zero completions in their frozen evaluations.
- Structured Experiment Tracking (`python/mario_rl/tracking.py`: SQLite + TensorBoard +
  JSONL/CSV + optional MLflow) and the Two-Track Benchmark Suite (`python/mario_rl/benchmark_suite.py`,
  `python/mario_rl/learners.py`, `tools/run_benchmark_matrix.py`) are implemented and verified
  (`tests/test_benchmark_suite.py`). A 68-run (`8.16M` real transitions, `obs=lidar`, 2 seeds/arm)
  Sweet Sweet original benchmark across 8 algorithm families (`ppo`, `ppo_gru`, `btr`, `bbf_lite`,
  `qrdqn`, `ga`, `es`, `world_model`), Track A (Known Route) vs. Track B (Unknown Route), 4 spawn
  regimes, and a strict invariant base reward contract (`death=0`, fixed `damage=-1`, fixed `goal=+50`)
  plus a 15-arm Stage-2 scale-up at `3,000,000` real transitions per arm (`45M` total: `ppo smg_rl_recipe`
  **70.1%** frozen greedy, `ppo_gru` **69.3%** best greedy / **80.3%** max sampled, `ppo route_potential`
  **93.6%** `full_start` peak at `13.6 m` from star; Track B `go_explore` **38.3%** archive peak, `0/16`
  full stars from entrance) are documented in [TWO_TRACK_BENCHMARK](TWO_TRACK_BENCHMARK.md).
- Larger-budget (`1M–5M+` transitions), recurrent, sensor and full-course pixel training experiments
  remain open. The completed finite comparisons and failed frozen evaluations
  remain separate from exploration-archive statistics and original-game evidence.

## Engineering and verification limits

- Basic collision-mesh modeling now supports primitives, vertex/face editing,
  extrusion, scaling, selection and per-object undo. Native collision and browser
  save/reload were checked. Original models, textures and rigging/animation remain
  outside this implementation; see [editor controls](EDITOR.md).
- Some tests need local ROMs/discs and skip when those assets are absent.
  Synthetic tests do not establish all source behavior.
- Several source checks use one ROM/disc revision or one human route.
  Broader revision support and recorded original-game trajectories would improve
  confidence.
- Game-derived data retains its original rights and provenance; it is not covered
  by the new code's MIT license. SDK packages exclude these assets.
- Local link/anchor checks and selected evidence counts now run in CI. They do
  not prove every sentence, external website or original-game equivalence.
- Linux, Windows MSVC and Windows GNU verification and Linux/Windows SDK delivery
  passed hosted CI up to 5 December 2026; manual SDK verification also passed on macOS.
  Hosted runs have not passed since ([CI](CI.md#hosted-runs-since-5-december-2026)).
  The [versioned SDK preview](SDK_PREVIEW_0_1_0.md) is published with the repository,
  public since 27 December 2026. See [CI](CI.md).

## GPU simulation

The whole simulator runs on an NVIDIA GPU since 10 December 2026, compiled from the same Rust
sources as the CPU library, and the CPU stays the reference ([GPU simulation](GPU.md)). What is
left:

- The PPO update and the Python loop now take most of the training time, so training is about
  2.5 to 3 times faster, much less than the simulator alone.
- GPU and CPU round differently over many controls: replay a route found on the GPU on the CPU
  before recording it.
- Time to solve a task with many environments has not been measured.
- NVIDIA only.
