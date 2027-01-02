# Implemented content and fidelity limits

## 31 December 2026

- **Calibrated Supreme Challenge finished from the start for the first time (1 January 2027)**, in the simulator: one network wins 3 of 256
  sampled attempts, and 1 of 128 with the movement added the same day ([measurements](../benchmarks/supreme_calibrated_first_wins_20270101.json)). On 2 January a merge of three networks raised this to 35 of 256, and 11 of 128 with the newer movement ([measurements](../benchmarks/supreme_calibrated_merged_20270102.json)). More training, with each attempt ended at the decision of a fall, raised it again the same day to 93 of 256, and 49 of 128 with the newer movement ([measurements](../benchmarks/supreme_calibrated_endfalls_20270102.json)); 600 more updates gave 129 of 256 and 59 of 128 ([measurements](../benchmarks/supreme_calibrated_half_20270102.json)), and more practice where attempts ended 146 of 256 and 67 of 128 ([measurements](../benchmarks/supreme_calibrated_practice_20270102.json)). The same network wins 205 of 256, and 94 of 128 with the newer movement, when it takes its preferred action more often than in training ([measurements](../benchmarks/supreme_calibrated_sharp_20270102.json)). Most of the remaining losses are in Rico and Center. The clock and Rico parts of its training route came from a search program. Training goes on to make it reliable.
- **Supreme Challenge finished from the start by a network for the first time**, in the simulator: 57 of 128 sampled
  attempts, and 101 of 128 after 107 more minutes of training ([measurements](../benchmarks/supreme_first_wins_20261231.json)). This is the first version of the course: its movement is older than the calibration of 22 December, and six electric rails and four lava prominences lie away from the course. With the calibrated movement the same network wins 0 of 64; the calibrated course (`tools/build_supreme_challenge.py --calibrated`) needed new training, above. Three changes led there: rewards scaled by 0.125, shortcuts of up to
  48 places accepted by the route tracker, and the coin and star counters hidden (`--mask-counters`), which the network had
  used to tell where it was.

## 29 December 2026

- **Center of the Universe (`KoopaBattleVs3Galaxy`, `course_before_bowser`) COMPLETED live in `Dolphin.exe`**
  ([completion report](EMULATOR_COMPLETIONS.md#center-of-the-universe-in-super-mario-galaxy-29-december-2026),
  [completion JSON](../benchmarks/center_dolphin_completion_20261229.json)):
  - `runs/retail/roll-a.32/latest.pt` via `dolphin_policies:CenterSimulatorPolicy` finished delay `56`
    (`noise = 0.0`, `seed = 0`, `6,828` decisions, `2/3 HP`, `0` errors, `0` assists), clearing all three
    `CenterCourse` gates (`t = 6508`, `6664`, `6828`) and reaching the final boss entrance switch
    (`[606.09, 353.97, 1299.50]`). Local video recorded to `runs/live/center_completion.mp4` (`146,287,352` bytes,
    kept out of the repository).
  - **Attribution:** pure neural `roll-a.32` drove from spawn through the mid-course, 2D `PlaneModeCube` shaft,
    `dossun_615`, spiral tower, final Launch Star (`t = 5451`), and stair landing; `tools/center_course.py:StairClimb`
    was used strictly for the preview dialogue acknowledgement and final straight stairs. Without `StairClimb`,
    pure neural `roll-a.32` still dismissed the dialogue via the frozen-clock guard and climbed autonomously past
    Gate 1 (`[555.09, 339.86, 1299.63]`).
  - **Fidelity fixes verified in Dolphin:**
    - Opt-in `GalaxyBlow.press_fatal: bool` (default `false`) in `src/level.rs` / `src/sim/galaxy_blow.rs`
      (`tests/galaxy_actors.rs` `17/17` passing; `target/see8/release/mario_rl.dll` rebuilt, SHA256
      `83d952c05fa43a66e4c413f5a2d8ecc32acb1a9901bbb980936e0731b298c47f`), driving live `dossun_615` survival from
      `1/8` (`12.5%`) to `70/70` (`100.0%`) across `roll-a.25/27/29/30/31`
      ([ablation JSON](../benchmarks/center_dossun_press_fatal_20261228.json)).
    - `LavaGeyser` `full_seconds` fix in `tools/import_galaxy.py` (`(59 + keep) / 60.0 = 119/60 s`, `+59` frames
      matching Dolphin) and `LavaSteam` exact `LavaSteam.cpp` shaft+tip geometry in `center_plane.json`
      ([calibration JSON](../benchmarks/center_jets_calibration_20261228.json)).
- **Supreme Challenge (`levels/supreme_challenge_original.json`, variant `main`):** next active RL target,
  paused at `runs/pure_rl_galaxy/supreme_route_v33_noclk/` (update `446`, `467,664,896` transitions,
  `route_rate_mean = 0.681`, `spawn_reach_best = 0.420`, `spawn_successes = 0 / 65,920`).

## 26 December 2026

- **Center of the Universe (`KoopaBattleVs3Galaxy`, `course_before_bowser`) live Dolphin progression:**
  - Added live `Dossun` (Thwomp) phase sync in `tools/dolphin_policies.py` (`Turning.show` reading
    `state["moving"]` → `mirror.set_mesh_clock(mid, frame / 60.0)`) and updated all four
    `LavaGeyser` hazards in `center_plane.json` to exact `LavaGeyser.arc` measurements
    (`range = 10.442 m`, `grow_seconds = shrink_seconds = 59/60`).
  - Best live `Dolphin.exe` run to date (`runs/retail/roll-a.14/latest.pt`, `3/36` trials clearing
    the entire `PlaneModeCube` 2D wall-jump shaft + all three FireBar clusters hitless): `d3`
    reached **`progress = 364.28`** (`[384.86, 231.96, 1356.40]`, `y = 232 m`, two jumps below the
    final Launch Star), `d13` `320.01`, `d32` `319.44` (`0/36` full completions yet).
  - Follow-up fine-tuning (`roll-a.20` `772` simulator spawn wins; `roll-a.20-b0` / `roll-a.20-b12`
    specialists + `roll-a.21` reintegration) eliminated the `[276.4, 98.0, 1381.5]` FireBar death
    in live Dolphin (`9/24 → 0/24` in `roll-a21-u150`), though `0/24` full completions so far.
- **Supreme Challenge (`levels/supreme_challenge_original.json`, variant `main`, `15,545`-control lineage):**
  - Added per-part `"lead_library"` support to `RouteStarts._replay` (`python/mario_rl/route_training.py`)
    so the `15,545`-control lineage route replays bit-exactly via `target/release/mario_rl.dll`
    while training on `target/see8/release/mario_rl.dll`, and resolved the control `3054` truncation
    by passing `--idle-steps 20000`.
  - Identified that `supreme_challenge_original.json` uses `physics_profile = "galaxy"` where channel
    `4` (Spin / Launch Star activation / air-spin lift) is used on `8.5%` (`1,318/15,545`) of
    controls; enabling `--spin-actions --hold-jump` plus specialists pushed
    `supreme_route_v6 → v15` (`hidden = 512`) to **`route_rate_mean = 0.617`** (bucket `22`
    `0.63`, bucket `23` `0.42`, `spawn_reach = 0.387`, `spawn_reach_best = 0.432`,
    `closest_landing_m = 2.55 m`). After identifying capacity interference between buckets at
    `hidden = 512`, expanded `v15` via exact function-preserving Net2WiderNet (`512 → 1024`,
    `max |logit diff| = 0.0`, `max |value diff| = 0.0`) into `supreme_route_v16_h1024` →
    `v20_h1024`, reaching **`route_rate_mean = 0.678`** (`24/24` buckets `0.21–0.91`, `22/24`
    at `0.43–0.91`, Sub-course 4 `rico_ex1` `[0.86, 0.69, 0.78, 0.70]`). Clean 128-env
    spawn-only eval of `v20_h1024` cleared Sub-course 1 `Sweet Sweet` **`128/128` (`100%`)**
    and exposed the exact spawn wall at `[1529.0, 265.5, 193.9]` (`dec ≈ 2844`, `47.7%`).
    Death-cause telemetry on `v22_h1024` (`128/128` past Sweet Sweet, `route_own = 154`) and
    `v23_clean` (`route_rate_mean = 0.640` hitless across `23/24` buckets, `hp = 8.0`) proved
    that `lineage_decisions.json` itself takes two `-2 HP` hits inside bucket `11` (`steps 7226`
    and `7474`), making strict `--route-clean` infeasible on bucket `11` while zero `--hit-cost`
    left `v22` arriving with `hp = 1.0`. `supreme_route_v24_hp` now trains from `v23_clean` with
    `--hit-cost 6.0 --heal-pay 2.0` (no `--route-clean`) so Mario arrives with `hp = 6–8` and
    survives bucket `11` into `Tick Tock Clock` and `rico_ex1`.

## 25 December 2026

- **SMG2 Cloud Mario & `SpinCloudBlock`** ([details](REVERSE_ENGINEERING.md#cloud-mario-and-spincloudblock-sb4e01-25-december-2026),
  `cloud.source_laws`, `src/sim/galaxy_cloud.rs`, [benchmark](../benchmarks/galaxy2_cloud_mario_20261225.json)):
  ported from Ghidra decompilation of `SB4E01` (`46` functions) and verified against live 60 Hz
  Dolphin traces in Twisty Trials. Mean vertical error over uncorrected `2–7.4 s` cloud-spin
  branches fell from `1.38–5.73 m` to `0.048–0.069 m` (`0.384 m` under rapid mashing); `SpringValue`
  matches Dolphin to `< 0.001 cm`.
- **SMG2 Yoshi (`yoshi.source_laws`), SMG1/2 Ledge Hang (`galaxy_foot.hang`), Slope-Exit/Roof, Center Gravity-Turn & Sunshine `sun_body` Enemies**
  ([details](REVERSE_ENGINEERING.md#yoshi-sb4e01-ledge-hang-mariohang-slope-exit-ceiling-and-gravity-turn-refinements-25-december-2026),
  [Sunshine details](IMPORT_SUNSHINE.md#lock-step-sun_body-enemy-interactions-25-december-2026)):
  - **Yoshi (`src/sim/galaxy_yoshi.rs`, [benchmark](../benchmarks/galaxy2_yoshi_source_20261225.json)):**
    closed-form `SB4E01` 60 Hz flutter (`0x803b12b0`, `max_err = 0.00050 / 0.00054 u/frame` vs.
    Dolphin `FLUTTER_HELD` / `FLUTTER_REPRESS`), `MarioConstTable[2]` (`10.8 m/s` walk), Dash
    Pepper `1.8×` (`19.44 m/s`, `0.9` inertia), 2-jump combo cap (`13.2 / 15.6 m/s`), and midair
    dismount jump (`15.6 m/s` up, `2.1 m/s` lateral).
  - **SMG1/2 Ledge Hang (`src/sim/galaxy_hang.rs`, `tests/galaxy_hang.rs` `9/9`):** front-, back-,
    and side-wall ledge grabs (`2.25 m` ground height, `1.50 m` grab height), moving-wall pose
    tracking, normal climb (`18`-frame wait, `3.6 m/s`), A-press fast slip-up (`5`-frame windup →
    `7.2 m/s` up + `3.0 m/s` forward), back-stick `-1.0 m` drop, and `120`-frame `mHangTimer` cooldown.
  - **SMG1/2 Power-ups (`player_physics.galaxy_powers`), SMG1 post-pound jump (`pound_jump_double`),
    Cloud wind/enemy hits & CUDA GPU PTX parity (`src/sim/galaxy_powers.rs`, `src/sim/galaxy_cloud.rs`,
    `tests/galaxy_powers.rs` `6/6`, `tests/galaxy_jump.rs` `9/9`, `tests/cloud.rs` `13/13`):**
    opt-in `galaxy_powers` ports Petari Bee Mario (`3.0 m/s` rise, `2.0 s` meter, `-3.0 m/s` glide),
    Boo Mario (`6.0 m/s` float, `90`-frame spin vanish), Fire Mario (`18.0 m/s` bouncing
    `FireMarioBall`, max `2` active, `20.0 s`), Spring Mario (`13.2 m/s` auto-hop, `36.0 m/s` super
    jump, `6.0 m/s` cap), Ice Mario (`20.0 s`, water-freeze + ice inertia), and Rainbow Mario
    (`20.0 s`, `1.5×` speed = `11.7 m/s`); `galaxy_moves.pound_jump_double` ports SMG1's `26.0 u/f`
    (`15.6 m/s`) jump out of a ground-pound landing (`MarioJump.cpp:1776-1785`); `SpinCloudBlock`
    adds optional `cloud.wind` drift carrying grounded riders and enemy-overlap destruction. All
    new opt-in laws are compiled into `mario_rl_device.ptx` and `target/gpu/release/mario_rl.dll`
    via `tools/build.ps1 -Gpu`.
  - **Slide-exit, roof & Center gravity-turn ([slope benchmark](../benchmarks/galaxy_slope_ridge_20261225.json),
    [center benchmark](../benchmarks/center_gravity_fire_20261225.json)):** opt-in `stops_walk`
    (`MarioMove.cpp:23-28`, `-59.5%` error at `d654` `i = 1272`), `world_pad_down` (`MarioSlip.cpp:146-152`),
    `calcDistToCeil` non-press below-feet ignore (`src/sim/galaxy_roof.rs`), and opt-in `head_pivot`
    (`MarioActorGravity.cpp:339-348`, `-54.1%` vertical error at Center `d21` `i = 858`).
  - **Sunshine `sun_body` & SM64 `n64_body` enemy interactions (`src/sim/sun_body.rs`, `src/sim/sms_enemies.rs`,
    `src/sim/sm64_enemies.rs`, `tests/sunshine_body.rs` `7/7`, `tests/n64_body.rs` `7/7`):**
    1:1 lock-step `TMario::tick()` / `advance_sms_enemies` stepping, per-tick FLUDD `update_spray_ray`,
    `HIP_DROP` ground-pound crushes without stomp tunneling, and `n64_body` `SmallBully` (`INTERACT_BULLY`)
    zero-damage knockback via `n64_struck(away, 0)`.
  - **Center of the Universe `PlaneModeCube` (`PlaneArea`) & `AssemblyBlock` `1.40 m` spin-rebound
    (`src/level.rs`, `src/sim.rs`, `tools/import_galaxy.py`, `tests/galaxy_jump.rs` `10/10`):**
    ported the 2D plane constraint (`PlaneModeCube` / `PlaneModeArea`) with Dolphin-measured
    `0.60 m/s` (`1.0 cm/frame`) linear pull toward `loc_z = 0.0` outside Launch Star flight, plus
    `SPIN_REACH = 1.40 m` for overhead `AssemblyBlock` ground spin-rebounds (`1.28 m` gap). In
    live Dolphin (`RMGE01`), this broke the long-standing `x = 281.5 m` bridge stall: `8/24`
    `roll-a.12` runs climbed the entire 2D `KoopaBattleVs3BZone` wall-jump shaft to
    `[296.96, 86.51, 1370.58]` (`0/24` full completions so far; `--route-clean` fine-tuning
    `roll-a.14` in progress).
  All new Galaxy rules remain opt-in (`false` by default) so committed levels stay bit-identical.

## 24 December 2026

A network trained only in the simulator [finishes Tick Tock Clock in the real Super Mario 64 DS](EMULATOR_COMPLETIONS.md#tick-tock-clock-in-super-mario-64-ds-24-december-2026):
30 of 32 starts in DeSmuME, from start delays never used before. Two rules made the difference: the falling Thwomp now crushes, and the Heave-Ho wakes as in the game.

Center of the Universe is simulated twice as fast on the processor as the day before, with the same results bit for bit: over 729,280 controls along its whole
route and away from it, no observation, reward or ending differed. Gravity is looked up from the strongest field down, idle Bullet Bill launchers skip it, and the parts of floors that
assemble themselves float only where someone looks. No network finishes that course yet.

## 23 December 2026

[Two networks trained only in the simulator](EMULATOR_COMPLETIONS.md#networks-trained-with-the-corrected-simulator-23-december-2026)
finish the real games in Dolphin from start delays never used before: 30 of 32 starts on Twisty Trials and 32 of 32 on
Sweet Sweet. Before the retraining the simulator got the game's landings on steep floors, and the belts of Sweet Sweet moved
onto their rails: 11 pieces had been up to 0.41 m out of place.

The N64 levels can now run the [game's own Mario](SM64_REFERENCE.md#the-games-own-mario-23-december-2026)
(`--game-body`, `player_physics.n64_body`): his actions, animations' timing and collision searches,
ported from the decompilation. On random buttons he stayed within 1 cm of libsm64 for two seconds in
873 of 874 runs over all four clocks of Tick Tock Clock, and within 10 cm for up to 15 seconds in all 200 runs
of five other courses. The older rules did that in 173 of 377 clock runs. Committed levels
keep the older rules until routes and networks exist for the new ones.

Sunshine's secret courses can now run the [game's own Mario](IMPORT_SUNSHINE.md#the-games-own-mario-23-december-2026)
(`--game-body`, `player_physics.sun_body`), with moving objects at the 120 updates a second counted in the running game.
After about five seconds of random buttons from each moving object of eleven secret courses, he ended
a median of 3 mm from a native PC build of the decompiled game, and within 5 cm in 232 of 256 runs. Against
recordings from Dolphin in Delfino Plaza the median was 2.0 cm, within 5 cm in 120 of 170
([results](../benchmarks/sunshine_body_20261223.json)). Since 1 January 2027 it also has wires, fences, palm leaves, goop and Yoshi; wires, palms and
Yoshi mostly end within 5 cm of the game, goop and fences do not
([table](IMPORT_SUNSHINE.md#wires-fences-palms-goop-and-yoshi-1-january-2027)). Enemies are not calibrated yet, and nothing has been trained with it.

[Center of the Universe](REVERSE_ENGINEERING.md#gravities-ramps-enemies-and-hits-of-center-of-the-universe-23-december-2026)
now has the game's ramps, changing gravities, Dry Bones, Bullet Bills, Thwomps, hits, fire and camera direction.
The median error of 60 button sequences from its start fell from 0.079 to 0.028 m, and half a second of a whole recorded run ends
within 0.109 m half of the time, down from 0.139 m. `tools/center_profile.py` writes the level. No network has been trained on it.

## 22 December 2026

[Two networks trained only in the simulator](EMULATOR_COMPLETIONS.md#networks-trained-only-in-the-simulator-22-december-2026)
finish the real games in Dolphin most of the time: 27 of 32 starts on Twisty Trials and
29 of 32 on Sweet Sweet, 12 and 13 of 16 from start delays never used before. The best earlier counts were 4 and 7 of 8.
Between them came the [last calibration round](REVERSE_ENGINEERING.md#rules-found-by-testing-trained-policies-22-december-2026)
against 60 short button sequences in both games, the reach of items, which had let the
copy of the simulator miss a Cloud Flower, and more training. Center of the Universe and Tick Tock Clock DS have no such finish yet.

Tick Tock Clock DS can now be imported with the
[game's own collision](IMPORT_DS.md#the-games-own-collision-22-december-2026)
(`--game-body`, `player_physics.ds_body`) for Mario, Luigi, Wario and Yoshi:
their sphere, floors, ledges, poles, ground pound, falls and the way each
mechanism carries them. On random buttons recorded in DeSmuME after the last
change, 41 of 16,769 controls ended over half a centimetre from the game, and
one second without correction ended a median of 0.12 to 0.15 mm away.
Committed levels keep it off, and no policy has been trained with it yet.

## 21 December 2026

[Physics and transfer checks](EMULATOR_COMPLETIONS.md) found lower mean
one-second position errors on both Wii star courses, with worse outliers
on Twisty. The fitted profiles remain optional. None of the 36 additional
simulator-only starts finished in Dolphin or DeSmuME.
Most of these runs died after a ground pound the simulator did not have.
The networks pressed crouch with jump while falling, which pounds in the
game. In the simulator it did nothing. The pound now follows the game, and
[training with it and with varied ledge physics](EMULATOR_COMPLETIONS.md#where-the-twisty-network-falls-21-december-2026)
continues for Twisty and Sweet Sweet. An intermediate Twisty network still
finished none of eight Dolphin starts, but it got up to 206 m closer to the
star. The best earlier simulator-only run got about 105 m closer.
Center training restarted on the fixed pound, with starting points along
a new 8,388-control route that is replayed on the CPU.

The [next transfer checks](../benchmarks/transfer_20261221.json) recorded
zero finishes in 16 Sweet Sweet and two Center starts in Dolphin, plus
three DS starts in DeSmuME. Center training reached update 6,000 with
no win from spawn. A tolerance at the ground spin speed cap changed the
route. Both CPU and GPU finished a fresh 7,802-control discovery and
the 2,664-control clock replay. The long-jump turn option improved the
opening jump on Sweet Sweet and remains off by default.

The [walk speed from the Petari decompilation](EMULATOR_COMPLETIONS.md#walk-speed-from-the-decompilation-21-december-2026)
matched every checked frame of a Sweet Sweet and a Twisty trace exactly. As
the optional `ground_response.galaxy_walk`, it lowered the one-second error
on Twisty and Sweet Sweet and raised it slightly on Center.
Ghidra now decompiles the Galaxy 2 executable by name
([reverse engineering](REVERSE_ENGINEERING.md)): its walk code is Galaxy 1's
with the same constants, plus a Yoshi dash and a forced-speed case. The jump gravity of
both games matched 244 of 245 checked airborne frames; the game's fall cap of 21 m/s
lowered the Twisty long-jump error from 4.7 to 4.0 m after one second.
The air control matched 1,450 of 1,459 checked frames. As the optional `galaxy_air.frame_law`
it lowered the median level error in flight by 25 to 42% after half a second.
The vertical error came mostly from which presses become a spin or a jump. The optional
[spin request and jump sequence](REVERSE_ENGINEERING.md#spin-request-and-jump-sequence-21-december-2026)
of the game lowered its median from 0.61 to 0.19 m on Twisty, 0.23 to 0.11 m on Sweet Sweet and
0.27 to 0.18 m on Center. With the walk speed and the fall cap too, the one-second error
falls from 2.13 to 1.94 m on Twisty and from 2.76 to 2.52 m on Sweet Sweet; Center stays at 1.33 m.
The rest of the large causes followed: walls, the stance on an edge, landings, the turn of a run,
the slide on steep floors and
[Luigi's own constants](REVERSE_ENGINEERING.md#walls-stance-landings-turn-slide-and-luigi-21-december-2026).
On 18 Dolphin runs recorded after the last change, the one-second error against the calibrated
physics falls from 3.07 to 2.29 m on Twisty, 3.08 to 2.13 m on Sweet Sweet and 3.79 to 0.90 m on
Center, whose runs mostly repeat one part. The target of 0.05 to 0.5 m is not met, and no network was trained with these rules.
[Luigi was then recorded in motion](REVERSE_ENGINEERING.md#luigi-in-motion-21-december-2026). His frames follow
the game's laws, and he exposed four defects that Mario shared. On scripted runs the one-second error of both fell to
0.14-0.20 m on the two flat courses. On new policy runs of Luigi it is 2.07 m on Twisty and 1.22 m on Center, slightly better than
before, and 1.76 m on Sweet Sweet, 0.20 m worse.

## 20 December 2026

[Transfer trials](EMULATOR_COMPLETIONS.md) recorded finishes on all four
courses with decision trees trained on demonstrations and simulation.
Center ends at the entrance following the climb. Under injected errors the
DS controller needed planner assistance for three successful runs.
[Simulator-only PPO](../benchmarks/ppo_transfer_20261220.json) still failed
in both emulators despite high native success on the two Wii star courses.

[Controller validation](EMULATOR_COMPLETIONS.md) now uses the course before Bowser.
CenterRunner passed both delayed entries. ClockTracker collected DS star 4 on three
delayed starts and two of three repeats with injected button holds. The DS8 state
uses the fast clock. See the [measurements](../benchmarks/emulator_recovery_20261220.json).

## 19 December 2026

[Retail policy results](EMULATOR_COMPLETIONS.md) include an entry-to-Grand-Star Dolphin
completion, two other Wii stars and DS star 4. The measurements distinguish fixed-start
imitation, visual agents and controller tests under delayed starts. The native physics
comparison uses short rollouts along the four successful routes.

The list of pending work and requested additions is in [ROADMAP](ROADMAP.md).
This page keeps the earlier entries below as they were written; the newest results come first.

## 18 December 2026

- **`Center` v5, `Sweet Sweet --mask-obs + CUDA-DR` v3, and live Dolphin rotating-gear mirror phase calibration ([`dolphin_gear_phase_calibration_20261218.json`](../benchmarks/dolphin_gear_phase_calibration_20261218.json)):**
  - Added `--mirror-phase-steps` and `--sync-mirror-scene-frame` to `tools/dolphin_closed_loop.py` and ran a 16-trial live Dolphin sweep across `SB4E01.s01`, `SB4E01.s03`, and `RMGE01.s01`: `Twisty --mask-obs + CUDA-DR` v2 (`phase = 0`) set a new live SMG2 `SB4E01.s01` progress record of **`45.90 m` sampled** (`109` dec) and **`42.58 m` greedy** (`95` dec), while `--sync-mirror-scene-frame` (`phase = 661`) lifted SMG1 `Sweet Sweet` v3 live progress to **`13.65 m`** (`197` dec, `+62.7%`). Nonzero mirror phase shifts on `SB4E01.s01` degraded progress (`17.53–34.16 m`) because they also shift the policy's episode-clock `sin/cos` features out of distribution.
  - `Center` v5 (`4,200` updates, `550.5M` transitions) stayed at `stage 37/48` (`closest_landing_m = 193.82 m`, Launch Star transition bottleneck), and `Sweet Sweet --mask-obs + CUDA-DR` v3 (`3,500` updates, `--yaw-dr-deg 2.5`) improved `closest_landing_m` from `49.33 m → 39.96 m` at `stage 26/36` without clearing the moving cake gap.
  - **360° initial moving-platform phase randomization (`PlayerPhysics.random_initial_phase_s`, `--phase-dr-s 30.0`, [`dolphin_phase_dr30_twisty_20261218.json`](../benchmarks/dolphin_phase_dr30_twisty_20261218.json)):** added opt-in `random_initial_phase_s` in `src/level.rs`/`src/sim.rs` (`physics_invariants` `8/8`, zero impact on legacy `126/126` recordings or `seed=0` anchor replay; **Correction, 21 December 2026:** the option moved only the clock and box platforms; the rotating prisms of Twisty and the belts of Sweet Sweet always started at angle zero, so the runs described here never saw other phases.) and wired `--phase-dr-s` into `tools/train_accelerated_ppo.py` (`306k ctrl/s`, `7.3 min`). Fine-tuning `Twisty` `best.pt` across all 360° of random rotating-gear initial phases (`89–95%` live training wins) preserved **`100.0%` greedy (`16/16`, `0%` deaths, `782` dec)** while boosting CPU **sampled full-start completions `4.5×` (`12.5% → 56.25%`, `9/16`, `closest_goal_m_mean = 78.0 m`)** and setting a new live Dolphin `SB4E01.s01` **sampled** record of **`48.99 m`** (`130` dec; `phase = 135` `43.97 m`, `phase = 180` `42.59 m`, `completed_star = False`).
  - **Automatic `best.pt` checkpointing (`tools/train_accelerated_ppo.py`) & `50.00 m` live Dolphin milestone ([`dolphin_stick_bestpt_twisty_20261218.json`](../benchmarks/dolphin_stick_bestpt_twisty_20261218.json)):** added automatic `best.pt` saving ranked by periodic CPU `(greedy_success, sampled_success, -closest_goal_m)` in `tools/train_accelerated_ppo.py`. Training SMG2 `Twisty` (`galaxy_floor_stick = true`, `--mask-obs --mask-clock + CUDA-DR`, `325.5k ctrl/s`, `8.2 min`) captured a **`100.0%` greedy (`16/16`, `0%` deaths, `790` dec) `best.pt` at update `1,000`**, which broke the **50-meter mark live in `Dolphin.exe`** (**`50.00 m` greedy** on `SB4E01.s01` at `--mirror-phase-steps 135`, `119` dec; `46.11 m` at `phase = 0` with `mean_sim_err = 8.81 m`, `43.38 m` sampled with `7.23 m` err; live `completed_star = False`).
  - **Retrained SMG2 `Twisty` with `galaxy_floor_stick = true` + `--mask-obs --mask-clock + CUDA-DR` ([`dolphin_stick_mask_clock_twisty_20261218.json`](../benchmarks/dolphin_stick_mask_clock_twisty_20261218.json)):** after rebuilding GPU PTX (`tools/build.ps1 -Gpu`) and re-solving `twisty_cal_explore.json` in `5.8 s` (`429k sps`), accelerated PPO (`316k ctrl/s`, `11.2 min`, `73,810 / 116,312` spawn wins) hit **`100.0%` greedy full-start star completions (`16/16`, `0%` deaths, `886` dec) at update `800`** (`89.06%` sliding-window win rate at update `1,600`). Evaluated live in `Dolphin.exe` with `CENTER_OFFSET_Y = 0.45`, greedy `SB4E01.s01` set a new all-time live SMG2 progress record of **`46.74 m`** (`127` dec, `--sync-mirror-scene-frame` `43.76 m`, `Double-Time` `mean_sim_err = 4.01 m`), clearing the first rotating prism (`z = -18 m`) while live star completion remains `False`.
  - **Dolphin `CENTER_OFFSET_Y` (`0.60 → 0.45 m`) & SMG1 conveyor parity verification ([`dolphin_center_offset_and_conveyor_cal_20261218.json`](../benchmarks/dolphin_center_offset_and_conveyor_cal_20261218.json)):** paired probes confirmed SMG1 `Sweet Sweet` conveyor carry matches Dolphin to 3 decimal places (`4.800 m/s` vs `4.800 m/s`) and exposed a `+150 mm` vertical bias in `tools/dolphin_closed_loop.py` (`CENTER_OFFSET_Y = 0.60` vs simulator `body_radius = 0.45 m`). Fixing `CENTER_OFFSET_Y = 0.45` reduced standing/running/jump-apex vertical parity error from `149.9 mm → 0.1 mm` (`1,500×`), cut settled SMG2 `Twisty` run error at `t = 27` from `15.51 cm → 3.98 cm`, and extended live closed-loop survival of existing pre-`galaxy_floor_stick` policies (`Twisty` greedy `95 → 130` dec, `Sweet Sweet` `197 → 288` dec, `mean_sim_err = 7.91 m`).
  - **Paired SMG2 Dolphin rotating-prism adhesion calibration (`PlayerPhysics.galaxy_floor_stick`, [`galaxy_rotating_prism_adhesion_dolphin_20261218.json`](../benchmarks/galaxy_rotating_prism_adhesion_dolphin_20261218.json)):** paired live-Dolphin measurement on `SB4E01.s01` (`RotatePrismStepB`, measured `0.2082 rad/s` vs imported `0.2094 rad/s`) exposed an artificial downhill gravity slide in Galaxy mode (`3.947 m/s` vs real Dolphin `0.785 m/s`, throwing Mario off the cylinder after `29/60` idle steps). Adding opt-in `PlayerPhysics.galaxy_floor_stick` (projecting grounded gravity along `floor_normal` on walkable slopes, matching Sunshine/DS/N64 ground adhesion while keeping all `126/126` legacy recordings bit-identical; `physics_invariants` `7/7`) reduced idle tangential speed to `0.946 m/s`, cut 60-step idle mean 3D error **`-61.6%`** (`5.550 → 2.132 m`) and final 3D error **`-87.4%`** (`16.703 → 2.108 m`, flat drift `2.097 → 2.108 m`), and raised grounded stability from `29/60 → 56/60`.
  - **Full-HD CI regression fix (`src/sim.rs`, `12/12 PASS`, `661/661` Python tests):** restricted the `029e3ad` thin-wall anti-tunneling ray sweep from total displacement (`disp > 0.45 * body_radius`, which falsely triggered on normal vertical falls and broke 9 Sunshine + 1 DS legacy replays) to extreme horizontal displacement (`horiz_disp > 0.55 * body_radius`), preserving `physics_invariants` `6/6` while restoring **10/10** broken replays and **12/12 local CI PASS (`all_passed=True`)** across all 69 local retail levels (`126/126` objectives verified).
  - **Clock-invariant `--mask-obs --mask-clock + CUDA-DR` ([`dolphin_mask_clock_twisty_20261218.json`](../benchmarks/dolphin_mask_clock_twisty_20261218.json)):** zeroing slot `17` and the 11-dim `sin/cos` + `seconds/60` clock tail trained SMG2 `Twisty` to `stage 0/40` (`89.84%` sliding-window win rate, `56,573 / 108,756` spawn wins) purely from geometry/raycast + state, eliminating the live Dolphin OOD phase-shift penalty (`phase = 135` greedy `19.74 m → 42.57 m`, `+115.6%`; `--sync-mirror-scene-frame` sampled `67 → 246` dec / `42.08 m`). **No policy has completed a star live in `Dolphin.exe` yet (`completed_star = False`).**

## 17 December 2026

- **Cross-repository benchmarks on genuine SMG1 retail stages (`sweet_sweet_original.json` & `center_of_the_universe_original.json`, local disc imports, gitignored; [CROSS_REPO_GALAXY_BENCHMARKS](CROSS_REPO_GALAXY_BENCHMARKS.md)):**
  - **Package A (`smw-sciml` + `nsmbds-rl`, [`sciml_3d_pinn_mpc_galaxy_20261217.json`](../benchmarks/sciml_3d_pinn_mpc_galaxy_20261217.json)):** `HardResidualPINN3D` achieved exact zero kinematic residual (`0.00e+00`) and lowest test MSE on both `center_of_the_universe_original.json` (`1.5407` vs `2.3868` MLP; `18,187x` lower error at `N=200`) and `sweet_sweet_original.json` (`2.3908` vs `2.8939` MLP; 120-step rollout drift `18.06 m` vs `111.83 m` MLP), and drove closed-loop **CEM-MPC** to `18.96 m` mean progress (`10.0x` over `random_floor` `1.90 m`).
  - **Package B (`rlops-experiments` + `RL-Experiments-Lab`, [`rlops_lab_galaxy_20261217.json`](../benchmarks/rlops_lab_galaxy_20261217.json)):** 5-seed single-delta PPO ablation on `sweet_sweet_original.json` isolated **truncation bootstrapping** as the primary mechanical driver (`20.77 m → 8.92 m`, `-57%`, Mann-Whitney `U=1.0`, `p=0.0216`); observation-sensitivity flip rates (`0.64–0.96`) confirmed genuine state reading; matched `1.05M`-control cross-paradigm ranking: `ppo:compact21` (`29.53 m`) > `ppo:factorized` (`22.12 m`) > `pinn_cem_mpc` (`18.96 m`) > `openai_es` (`17.21 m`) > `btr:compact21` (`7.81 m`) >> `random_floor` (`1.29 m`); rendered live thought-by-thought 3D dashboard GIF (`docs/media/sweet_sweet_original_dashboard.gif`).
  - **Package C (`mujoco-walker` Phase 4, [`offline_rl_galaxy_20261217.json`](../benchmarks/offline_rl_galaxy_20261217.json)):** on `32,768` genuine mixed transitions from `sweet_sweet_original.json` (3 seeds), `offline_cql_discrete` reached **`27.18 m`** with zero online steps (**+64.2%** over the `16.55 m` teacher and beating `offline_bc` `20.88 m`), while `o2o_bc_to_ppo_524k` reached **`26.23 m`** (**+53.4%** over `scratch_ppo_524k` `17.10 m`).
  - **Extended Galaxy Retail Suite (Options 1–5, [`galaxy_hybrid_backbones_merging_20261217.json`](../benchmarks/galaxy_hybrid_backbones_merging_20261217.json), [`marl_retail_galaxy_20261217.json`](../benchmarks/marl_retail_galaxy_20261217.json), [`center_explore_reverify_20261217.json`](../benchmarks/center_explore_reverify_20261217.json)):**
    - Added `hybrid_continuous` (`tanh`-squashed Gaussian stick + Bernoulli buttons) to `ActionHeadPolicy` (`tests/test_action_heads.py` `6/6`): outperformed discrete heads on genuine SMG2 `twisty_trials_original.json` (**`32.86 m`** vs `27.79 m` `flat` and `20.47 m` `factorized`) and achieved lowest variance on `sweet_sweet_original.json` (`14.16 m`).
    - Backbone benchmark on genuine `sweet_sweet_original.json`: **`residual_ln_attn_1m` (`22.90 m`)** > `mlp_vector_1m` (`17.30 m`) > `impala_cnn_pixels_262k` (`13.49 m`, native 3D 64×64 RGB) > `gru_recurrent_1m` (`8.48 m`).
    - Zero-shot transfer & MoE merging (`mujoco-walker` Phase 3): `twisty_trials_original` 1× → 2× retained `67.4%` (`10.04 m → 6.77 m`); **`moe_gated`** preserved `100%+` of both specialists (`31.47 m` / `10.04 m`) while weight-space merging collapsed (`7.81 m / 0.01 m`).
    - True-3D retail MARL (`Mario` vs `Luigi`, `body_collision=True`) ran at `36k–54k ctrl/s` on `sweet_sweet_original.json` and `twisty_trials_original.json` with native 3D GIF `docs/media/marl_sweet_sweet_retail_mario_luigi.gif`.
    - Re-solved `center_of_the_universe_original.json` (`course_before_bowser`) route-free via `mario-rl explore` in `49.98 s` (`5,601` controls, `130,332 sps`) and refreshed `examples/sequences/center_course_before_bowser.json` (**8/8 PASS** raw replay without `.npz` feedback).
  - **Completion-Focused A1/A2 & Live Dolphin Analog PWM A3 ([`a1_a2_twisty_completion_20261217.json`](../benchmarks/a1_a2_twisty_completion_20261217.json), [`dolphin_analog_pwm_probe_20261217.json`](../benchmarks/dolphin_analog_pwm_probe_20261217.json)):**
    - On genuine SMG2 `twisty_trials_original.json` (`mario-rl explore` solved in `13.89 s`, `2,142` steps), weighted expert-demo BC reached **`84.2 m`** mean full-start progress (2.6× above online PPO `hybrid_continuous`, `0/48` wins due to covariate shift), while `offline_cql_discrete` reached `50.3 m` and 5-stage GPU snapshot reverse-curriculum `ResidualLNAttnHybridPolicy` reached `77.4 m` at stage 0 (`4.82 m` full-start).
    - Added 2D Sigma-Delta continuous analog PWM (`SigmaDeltaAnalogBridge`, `--pwm-analog`) to `tools/dolphin_closed_loop.py` and verified live in patched `Dolphin.exe` on genuine SMG1 `BeltConveyerExGalaxy` (`RMGE01.s01`): digital 8-way quantization erased `-4.63°` yaw completely (bit-identical `[-0.423, -0.630, 12.877]`), whereas `--pwm-analog` produced genuine sub-degree lateral steering (`+0.330° → +0.937°` at `-4.63°`, `-0.351°` at `+15.0°`).
  - **World Models, Auxiliary Learning, Twisty DAgger & Live Dolphin DR+PWM Transfer ([`world_models_comparison_20261217.json`](../benchmarks/world_models_comparison_20261217.json), [`auxiliary_learning_ablation_20261217.json`](../benchmarks/auxiliary_learning_ablation_20261217.json), [`twisty_pure_policy_completion_20261217.json`](../benchmarks/twisty_pure_policy_completion_20261217.json), [`dolphin_dr_pwm_transfer_20261217.json`](../benchmarks/dolphin_dr_pwm_transfer_20261217.json)):**
    - Direct 4-family World Model comparison (`32,768` real transitions/seed, 3 seeds): `pinn_cem_mpc` led `sweet_sweet_original.json` (**`17.91 m`** vs `rssm_dreamer` `17.43 m` at `11×` lower latency `0.072 ms/env`, `tdmpc2_lite` `7.59 m`, `mlp_cem_mpc` `7.40 m`), while `tdmpc2_lite` led `twisty_trials_original.json` (**`24.55 ± 0.35 m`** vs `mlp_cem_mpc` `24.40 m`, `pinn_cem_mpc` `19.27 m`, `rssm_dreamer` `11.51 m`).
    - Controlled Auxiliary Learning ablation on `sweet_sweet_original.json` (3 seeds): `DrQ + Aux(vel/grd/rew) + SPR` lifted 3D pixel PPO (`ImpalaAuxPolicy`) by **`+12.44 m` (`+57.1%`, `21.80 ± 10.42 m → 34.23 ± 1.80 m`, `5.8×` lower std)**, while forward/inverse/reward auxiliary losses gave a smaller **`+3.71 m`** gain on vector `Residual+LN+Attn` (`18.70 → 22.41 m`).
    - Iterative DAgger (`hidden=512`, 6 rounds) lifted `twisty_trials_original.json` full-start progress to **`129.24 m`** mean (**`+51.4%`** over BC `85.33 m`, peak **`206.94 m`**, `0/48` wins), while spawn-start O2O PPO regressed to `32.58 m` due to critic cold-start degradation.
    - Ramped Domain Randomization + `--pwm-analog --camera-yaw-deg -4.63` (`1.05M` controls, `mask_obs=True`) survived **`97` decisions live in patched `Dolphin.exe`** on genuine SMG1 `BeltConveyerExGalaxy` (`RMGE01.s01`, `9.29 m` goal progress, `dr_digital_yaw0` `11.24 m` / `71` decisions), surpassing the previous `400M`-control `strict_rnd_b` live record (`88` decisions).
  - **Paired SMG1/SMG2 Dolphin Physics Calibration & First Live SMG2 Closed-Loop Transfer ([`galaxy_dolphin_paired_calibration_before_20261217.json`](../benchmarks/galaxy_dolphin_paired_calibration_before_20261217.json), [`galaxy_dolphin_paired_calibration_after_20261217.json`](../benchmarks/galaxy_dolphin_paired_calibration_after_20261217.json), [`dolphin_smg2_live_transfer_20261217.json`](../benchmarks/dolphin_smg2_live_transfer_20261217.json)):**
    - Added opt-in `AirSpinResponse.jump_spin_drive` and `PlayerPhysics.air_fall_max_speed` (guarded by `airborne_from_jump` in `src/sim.rs`) plus per-course `COURSE_CALIBRATION` (`warmup_decisions` & `camera_yaw_deg`) in `tools/dolphin_closed_loop.py` (zero impact on legacy `126/126` recordings): across 4 retail Dolphin courses ([`galaxy_dolphin_paired_calibration_v2_calibrated_20261217.json`](../benchmarks/galaxy_dolphin_paired_calibration_v2_calibrated_20261217.json)), 4-maneuver mean 3D error dropped **-66.2%** on SMG1 `sweet-sweet` (`1.651 → 0.558 m`, `M3 = 0.151 m` / `6 mm` vertical) and **-85.9%** on SMG2 `twisty` (`3.031 → 0.428 m`, `M3 = 0.149 m`, `M4 = 0.224 m`), with SMG2 `double-time` at `0.420 m` (`M3 = 0.121 m`) and SMG1 `center` vertical error at `6 mm` (`M4` `4.60 → 1.27 m`); live SMG1 closed-loop `mean_sim_vs_game_err_m` halved (`13.39 m → 6.60 m`, `98` decisions survived).
    - Extended `tools/dolphin_closed_loop.py` to genuine SMG2 (`--course twisty / double-time`, `--calibrated-galaxy-air`, `--dynamic-camera-yaw`, RAM null-safety, and separate idle `obs_mirror` so moving platforms and stage clock never freeze): `twisty_dr_ppo` (`1.05M` ctrl) survived `180/180` decisions (`22.71 m`), `6.29M`-control calibrated DR policies ([`dolphin_calibrated_6m_live_transfer_20261217.json`](../benchmarks/dolphin_calibrated_6m_live_transfer_20261217.json)) reached `111.91 m` in sim / `40.43 m` (`515` dec) live in SMG2 `SB4E01.s01` plus `1,000/1,000` zero-death live decisions on SMG1 `RMGE01.s01` & SMG2 `SB4E01.s03`, and `tools/train_galaxy_reverse_curriculum_dolphin.py` achieved the **first pure-policy full-start star completions on genuine SMG2 `twisty_trials_original.json` (`2/16` stochastic wins, `308.5 m` mean, `376.6 m / 378.2 m` det; [`twisty_revcur_dolphin_completion_20261217.json`](../benchmarks/twisty_revcur_dolphin_completion_20261217.json))**; live Dolphin star completion remains open (`40.55 m` best on SMG2, blocked by `src/gpu_kernels.rs` parity for GPU anchor capture and rotating-gear carry/phase alignment).
    - Rebuilt CUDA PTX via `tools/build.ps1 -Gpu`, restoring **`0.000000 m`** CPU-vs-GPU parity on calibrated `sweet_sweet_cal.json` (`2,869/2,869` steps) and **`0.000985 m`** on `twisty_trials_cal.json` (`2,883/2,883` steps), and ported sliding-window + per-stage-timeout `GpuReverseCurriculum` + `--mask-obs` + CUDA-graphed DR (`--obs-noise`, `--yaw-dr-deg` in `python/mario_rl/rollout.py`) into `tools/train_accelerated_ppo.py --native-rollout --graphs --precision bf16` (`153k–342k ctrl/s`, `14–22×` faster than Python rollouts): achieved **100.0% greedy (`16/16`, `0%` deaths) AND 100.0% sampled (`16/16`, `0%` deaths) pure-policy full-start star completions** on both calibrated **SMG1 `Sweet Sweet`** (`11.0 min`, `715` dec) and **SMG2 `Twisty Trials`** (`5.5 min`, `315k ctrl/s`, `803` dec; [`native_revcur_galaxy_100pct_20261217.json`](../benchmarks/native_revcur_galaxy_100pct_20261217.json)), **100.0% greedy (`16/16`) + `31.25%` sampled full-start completions on SMG2 `Twisty` under `--mask-obs + CUDA-DR`** (`293k ctrl/s`, `32.38 m` live in `SB4E01.s01`, [`native_revcur_cuda_dr_v2_dolphin_20261217.json`](../benchmarks/native_revcur_cuda_dr_v2_dolphin_20261217.json)), and unlocked **`Center of the Universe`** with `--idle-steps 6000` (`stage 47 → 37`, `3,521` train wins). Full `Center` spawn completion and live `Dolphin.exe` star completion (`completed_star == True`) remain open.
    - Verified via `gh api` that hosted GitHub Actions runs fail at `0` steps solely due to the account billing/spending-limit block; guarded `torch`-dependent tests in `tests/test_cross_repo_benchmarks.py` so Windows CI jobs without `torch` pass cleanly once billing is lifted.

## 16 December 2026

- **Factorized & hierarchical action spaces + truncation-aware GAE (`python/mario_rl/action_heads.py`, `tools/benchmark_action_spaces.py`):**
  implemented exact `MultiDiscrete([9,2,2,2])` (`15` logits, `72` joint combinations) and masked conditional `hierarchical` (`7` macros × `9` directions, `16` logits) policy heads alongside `compute_gae_truncated` / `advantages_with_truncation` (`tests/test_action_heads.py`, `8/8` passing). Across 5 GPU seeds (`6.55M` controls/seed on an RTX 4070 Laptop GPU, [`action_space_gpu_20261216.json`](../benchmarks/action_space_gpu_20261216.json)), `factorized` reached `8,908` training star completions and `20.0%` unseen-seed deterministic eval on `tutorial.json` (`531k` ctrl/s) vs `54` (`flat:platformer54`), `11` (`hierarchical`, `4/5` collapsed seeds), and `0` (`flat:compact21`), while spawn-only PPO scored `0` wins across all arms on `twisty_trials.json` and local-only `twisty_trials_original.json` without Go-Explore/curriculum ([ACTION_SPACES_AND_PROTOCOLS](ACTION_SPACES_AND_PROTOCOLS.md)).
- **Multi-Agent RL framework (`python/mario_rl/marl.py`, `tools/train_marl.py`):** added batched CPU/GPU `MarlBatchEnv` across four interaction modes (`race`, `coin_hoard`, `tag`, `coop_switch`), three algorithms (`IPPOPolicy`, `MAPPOPolicy`, permutation-invariant `CommMAPPOPolicy`), and slot-swapped Bradley-Terry Elo tournaments (`tests/test_marl.py`, `12/12` passing). On `tutorial.json` (`64 arenas × 4 agents`), all three trained policies beat `Random` `48-0-0`, with `IPPO` leading the symmetric `race` Elo tournament (`1479.69` vs `MAPPO 1144.42`, `COMM_MAPPO 1106.06`, `Random 269.84`; `coin_hoard` `1,477` episodes, `tag` `512` Pursuer / `350` Runner wins, `coop_switch` `455/590` unlocks; [MARL](MARL.md), [`marl_benchmark_20261216.json`](../benchmarks/marl_benchmark_20261216.json)).
- **Cross-project benchmark protocol harness (`python/mario_rl/cross_project_protocol.py`, `tools/run_cross_project_benchmark.py`):** unified evaluation statistics (`RL-Experiments-Lab` IQM/bootstrap/action-collapse, `mario64ds-rl` strict native completion without timeout-survival inflation, and `rl-multi_marl-competition` Wilson CIs + Bradley-Terry Elo; `tests/test_cross_project_protocol.py`, `5/5` passing). At a matched `655,360`-control budget on `tutorial.json`, GPU `ppo:factorized` reached `100.0%` det/stoch vs `0.0%` for both `ppo:flat:compact21` and `iqn_munchausen:compact21` ([`cross_project_protocol_20261216.json`](../benchmarks/cross_project_protocol_20261216.json)).
- **Engineering, physics & CI parity hardening:** added non-finite (`NaN`/`±inf`) action sanitization in `src/sim.rs` (`State::step`), Rust physics invariant suite `tests/physics_invariants.rs` (5/5 passing), fixed moving-lift frontier boarding (`minimum_survival=12` in `tools/plan_course.py`, `30/30` in `tests/test_navigation.py`), added `tests/retail_guard.py` so clean checkouts pass `python -m unittest discover` with zero false `FileNotFoundError`s, coupled `--action-head {flat,factorized,hierarchical}` into `tools/train_accelerated_ppo.py` ([report](../benchmarks/accelerated_ppo_factorized_gpu_explore_20261216.json)), ran multi-seed MARL CTDE studies on `coop_switch`/`tag` ([report](../benchmarks/marl_ctde_modes_20261216.json)), and created `tools/verify_ci_local.py` ([local CI report](../benchmarks/ci_local_verification_20261216.json)).
- **True 3D MARL rendering, native CPU/GPU body collision (`collide_groups`), factorized MARL heads, and fair matched-budget PPO vs BTR:**
  - Upgraded `tools/render_marl_video.py` from 2D top-down Matplotlib to **native Rust z-buffer 3D perspective RGB (`mrl_rasterize`, 512×320)**, regenerating `docs/media/marl_race_4agents.gif`, `docs/media/marl_coop_switch.gif`, and adding vertical 3D `docs/media/marl_ttc_3d_race.gif`.
  - Implemented native 3D pairwise agent-to-agent body collision (`Batch::collide_groups` in `src/sim.rs`, C ABI `mrl_collide_groups`, CUDA kernel `collide_groups` in `src/gpu_kernels.rs`, `BatchEnv`/`GpuBatchEnv`/`MarlBatchEnv` integration) and `MultiDiscrete([9,2,2,2])` factorized heads inside `IPPO`/`MAPPO`/`CommMAPPO` (`tests/physics_invariants.rs` `5/5`, `tests/test_marl.py` `8/8`). Under body collision on authored `tutorial.json` ([`marl_3d_factorized_collision_20261216.json`](../benchmarks/marl_3d_factorized_collision_20261216.json)), `ippo_factorized` (`1849.69` Elo) and `comm_mappo_factorized` (`1581.90` Elo) swept both flat policies `32-0` (`p = 4.66e-10`), while authored vertical 3D curriculum proxies `tick_tock_clock.json` (`32k–39k ctrl/s`) and `twisty_trials.json` (`52k–64k ctrl/s`) — not retail ROM/ISO imports — ran cleanly with `0/256` scratch wins at 819k controls.
  - Ran a fair 3-seed (`42..44`) matched-budget (`1,048,576` controls/seed) PPO vs CUDA BTR study (`tools/benchmark_ppo_vs_btr_fair.py`, [`ppo_vs_btr_fair_20261216.json`](../benchmarks/ppo_vs_btr_fair_20261216.json)): off-policy CUDA `btr:compact21` achieved **`100.0%` det / `100.0%` stoch (`3/3` seeds, `9,073` train wins, `4,853 ctrl/s`, `216.3 s/seed`)** vs **`33.3%` (`1/3` seeds, `4,052` wins, `85,018 ctrl/s`, `12.3 s/seed`)** for `ppo:factorized` and **`0.0%` (`0/3` seeds, `114,619 ctrl/s`, `9.2 s/seed`)** for `ppo:compact21` ([ACTION_SPACES_AND_PROTOCOLS](ACTION_SPACES_AND_PROTOCOLS.md#4-fair-matched-budget-multi-seed-ppo-vs-btr-comparison-ppo_vs_btr_fair_20261216json)).
  - Added **heterogeneous per-slot MARL characters** (`Batch::set_characters` / `GpuBatch::set_characters`, `Mario/Luigi/Wario/Yoshi` in the same arena, `tests/physics_invariants.rs` `6/6`, `tests/test_marl.py` `10/10`), **MARL geometric reverse curriculum** (`--reverse-curriculum`: `5/128` full-start wins on authored DS-inspired proxy `tick_tock_clock_ds.json` up from `0/256` scratch, and `1,538/1,613` = `95.4%` wins on authored `tutorial.json` with 4 distinct characters), **explicit `[proxy]` HUD/doc provenance labeling**, and **vectorized BTR PER replay (`Replay.add_batch` + `NStep.append_batch`)**, delivering a **`1.86×` speedup** (`5,075 → 9,451 ctrl/s`, `206.6 s → 110.9 s` on seed 42 while preserving `100.0%` det/stoch; [`marl_heterogeneous_curriculum_and_btr_speedup_20261216.json`](../benchmarks/marl_heterogeneous_curriculum_and_btr_speedup_20261216.json)).

## 13 December 2026

- **Cross-game enemy AI (`src/sim/actor_ai.rs`):** expanded to **59 deterministic enemy
  behaviors** (`909` enemy placements across `69` imported stages, `18` boss practice
  challenges, `32` DS animation clips for Mario/Luigi/Wario/Yoshi, live AI editor controls
  and per-state visual animations in `editor/app.js`;
  [active actors report](../benchmarks/active_actors_20261213.json)). Route-free
  `mario-rl explore` + `BatchEnv` replay verified **59/59 `levels/actor_lab.json` variants**
  and **8/18 boss practice challenges** across SM64 N64, SM64DS, and Sunshine with zero deaths
  ([actor challenges report](../benchmarks/actor_challenges_20261213.json)).
- **World mechanics & continuous collision (`src/level.rs`, `src/sim.rs`):** added adaptive
  continuous collision sweep for high-speed motion (`disp > 0.45 * body_radius`, preventing
  thin-wall tunneling while keeping normal-speed routes bit-identical), signal-driven dynamic
  water levels (`Water.level_signal` + `level_offset`), subarea warps/doors (`Level.warps`),
  and stage cannons (`Level.cannons`).
- **23 playable worlds (`levels/playable/`):** regenerated with **143/143 active enemies**
  (`124` via `actor_ai` + `19` dedicated integrators) and expanded from 5 to **8 verified
  full-start zero-death routes** via route-free `mario-rl explore` (`sm64ds_desert_land_play`
  `star_2`, `sm64ds_snow_mt_play` `star_6`, `sm64ds_water_city_play` `star_4`;
  [PLAYABLE_WORLDS](PLAYABLE_WORLDS.md), [report](../benchmarks/playable_worlds_explore_20261213.json)).
- **Opt-in authentic Galaxy HP (`3/6` HP):** `PlayerPhysics.max_health: Option<u32>` and
  `tools/import_galaxy.py --galaxy-health` implement `3` starting HP, `-1` dmg per hit,
  `6/6` HP on `life_up` (Life Mushroom), and automatic cap return to `3` HP when bonus
  segments are lost, while preserving default `8` HP for legacy recordings.
- **Frame-accurate pose & chase-camera calibration + bit-exact GPU parity:** `tools/calibrate_motion.py`
  extracts genuine Nintendo animations across all four game families into `local_assets/motion_profiles.json`:
  9 J3D `.bck` clips per Galaxy 1/2 character, 8 per Sunshine Mario, and 9 SM64 N64 clips
  extracted directly from the US ROM DMA table (`0x004EC000`, also used by `mario64_ds`).
  `src/sim/pose.rs` dispatches each aerial trick to its own calibrated clip with `air_time / clip.ticks`
  and steps the legs at the rate of each game since 1 January 2027 ([rules](PLAYABLE_WORLDS.md)); `src/sim/sensors.rs` fixes the `-0.25 m` open-space camera
  bias (`0.0000 m` distance error, `0.0000 rad` pitch error across all 5 binary camera records), with
  bit-exact CPU vs GPU parity under `game_visuals` (`max_obs_diff = 0.0`, `max_rew_diff = 0.0`,
  `max_abs_rgb_diff = 0.0`; [report](../benchmarks/pose_camera_calibration_20261213.json)).
- **Live Dolphin closed-loop transfer diagnostics:** `tools/dolphin_closed_loop.py` was upgraded with
  60 Hz `scene_frame` `dt`, RAM-velocity-derived `facing`, `--camera-yaw-deg` stick rotation, and
  per-decision `sim_vs_game_err_m` telemetry. Live runs of `strict_rnd_b/best.pt` on Sweet Sweet
  extended survival from 54 to 88 decisions (+63%), while diagnosing both residual jump/fall/conveyor
  drift (`0.356 m` at decision 10 → `1.724 m` at decision 25) and the `-4.63°` real camera yaw
  offset that cannot be compensated under the current 8-direction digital keyboard bridge
  ([report](../benchmarks/dolphin_closed_loop_20261213.json)).
- **GPU-native exploration & reverse curriculum in accelerated PPO:** `python/mario_rl/gpu_explore.py`
  couples `--gpu-explore` (`GpuExplorationArchive`) and `--explore-route` (`GpuReverseCurriculum`)
  directly into `tools/train_accelerated_ppo.py` via `GpuSnapshot` / `restore_many`
  ([GPU](GPU.md#gpu-native-exploration-archive-and-reverse-curriculum-13-december-2026),
  [report](../benchmarks/gpu_explore_ppo_20261213.json)).
- **Full English repository:** all documentation and `tools/pending_work.py` unified in English
  (`docs/PENDING_WORK.md`, `docs/PLAYABLE_WORLDS.md`).

## 12 December 2026

- The Sunshine goal was made explicit: the policy has to find the path itself and be robust,
  with no separate search. By that rule all **10/10** courses are done since 13 December;
  three are fragile with sampled actions.
- `sirena_ex1` was the last: 100/100 wins using the most likely action and 84/100 with sampled
  actions. [How](SUNSHINE_SECRET_PURE_RL.md#sirena_ex1).
- `rico_ex1` was completed that way: 100/100 wins using the most likely action and 68/100 with sampled
  actions. [How](SUNSHINE_SECRET_PURE_RL.md#rico_ex1).
- `coro_ex4` was completed that way, with 100/100 wins using the most likely action and 92/100 with
  sampled actions. [How](SUNSHINE_SECRET_PURE_RL.md#coro_ex4).
- [Sunshine](SUNSHINE_SECRET_PURE_RL.md) reached **9/10** by policy completions later in the day. The early
  held-jump trials did not win from spawn. A later policy completed `rico_ex1` from the
  entrance, 100/100 with the most likely action but only 14/100 with sampled actions.
  `coro_ex4` was still open then.
- The [mixed training pilot](PROCEDURAL.md#mixed-training-pilot) did not improve mean
  coin counts on the two fixed courses. The previous models remain in place.
- Restoring 256 environments in 16 groups took a median of 14.31 ms, down from 77.84 ms
  on CPU. This measures snapshot restoration alone. See the [measurements and run settings](../benchmarks/training_review_20261212.json).
- In six [GPU training trials](GPU.md#training-performance-on-12-december-2026) on
  `coro_ex4`, median throughput rose from 263,031 to 304,192 controls/s with 4,096
  environments. Peak PyTorch allocations fell from 856.2 to 246.1 MiB. The
  [monitor](GPU.md#diagnosing-a-training-crash) can serialize training launches.
- The [editor](EDITOR.md#training-and-route-inspection) follows training logs and can show
  time in an area, speed and events along a recorded route.

## 7 to 11 December 2026

All in the simulator.

- **Procedural coin and star courses:** a generator of courses with moving platforms, vanishing
  blocks, clones and a star, and a go-to-coin agent trained on many of them. On seeds never
  trained on it takes 97% of the coins of the full courses and the star in 55 of 64 episodes. It
  does not complete Purple Coin Chaos or SMG1 and takes fewer coins on Chaos than the agent
  trained on that stage. With a search over snapshots, the agent specialised on variations of Chaos
  completes that stage in 94.5 s of 120 s and SMG1's Purple Coins in 98.4 s of 180 s. [Record](PROCEDURAL.md).
- **Purple Coin Chaos and SMG1's Purple Coins completed** from the start: 102.47 s of 120 s and
  101.47 s of 180 s, by a go-to-coin policy plus a search over simulator snapshots, not by a
  policy alone. [Record](TWO_TRACK_BENCHMARK.md#luigis-purple-coin-chaos-completed-go-to-coin-policy-and-simulator-search-11-december-2026).
- **Sunshine secret courses without FLUDD:** pure PPO completes all 10, each with a path the
  policy found itself. [Record](SUNSHINE_SECRET_PURE_RL.md).
- **Sweet Sweet:** PPO with RND and no state restores completes it from the spawn after 400 million
  controls, in one seed; it does not carry over to Dolphin. [Record](SWEET_SWEET_PURE_RL.md).
- **Routes by the native explorer** (searches, not policies): both Twisty Trials courses, the six
  slides, Rainbow Ride star 3 and the original Center course.
  [Record](TWO_TRACK_BENCHMARK.md#native-rust-mario-rl-explore-zero-route-sweep-twisty-trials-galaxy-all-6-n64ds-slides-rainbow-ride-n64-and-rainbow-cruise-ds).
- **Simulator on the GPU**, from the same Rust sources as the CPU build. [GPU](GPU.md).
- **Editor** rebuilt: run, pause and live edits, render styles and recorded routes. Since 29 December it also
  generates candidate courses, measures their difficulty and searches a level for a route. [Editor](EDITOR.md).
- A first draft of the [composed "supreme challenge" course](ROADMAP.md#planned-course-supreme-challenge)
  loads; nobody has completed it.
- Hosted CI has not passed since 5 December ([CI](CI.md#hosted-runs-since-5-december-2026)).

## Earlier record

The Center experiments of late November reached 20/32 sampled finishes after training
on a start near the final stairs. A recorded prefix followed by that sampled
policy finished 7/32 from the course entrance. Spawn-only training recorded
zero full-course finishes. Roll into the Cage passed eight new TTC N64 seeds
using one trace with feedback and bounded wait retries.
[Center evaluations](LEARNER_COMPARISON.md#center-of-the-universe-and-long-course-ppo-on-28-november-2026),
[TTC seed evidence](../benchmarks/ttc_n64_random_cage_held_out_20261128.json).

The next Center experiments trained the approach to the final launcher
and a separate landing-to-goal policy. The pair reached 16/16 from control
8,600, before launch, and 9/16 from control 8,425. The separate spawn-only
evaluations still had no full-course finishes.
[Exact-state curriculum evidence](LEARNER_COMPARISON.md#center-from-before-the-final-launch).

On 2 December 2026 the ported N64 walk gained the source's floor classes: flat ice and
slippery floors now match libsm64 exactly on pads. The Thwomp random-seed-2 route of
Tick Tock Clock N64 was searched again because of it.

On 2 December 2026 the DS Tick Tock Clock level also gained Mario's measured ground
pound, and its slow and fast hand, cubes, pendulums and plungers now run the
source state machines instead of mean rates and sinusoids. The Mario routes and the
Luigi routes of the slow and fast clocks were searched again.
[Pound](IMPORT_DS.md#ground-pound-2-december-2026),
[routes](IMPORT_DS.md#routes-after-the-pound-and-the-source-clocks).

Also on 1 December 2026, Mario's walk, run and jumps were recorded from Super
Mario 64 DS in an emulator, and the simulator can now reproduce them as optional
responses (heights exact, speeds within 0.13 units for running jumps). The imported
Tick Tock Clock DS level has them on; its 20 Mario routes were searched again and the
43 Luigi routes replay unchanged. The DS slides, Rainbow Cruise and the static Tick Tock
Clock got the same DS player physics.
[Measurements](IMPORT_DS.md#movement-measured-in-the-game-1-december-2026) and
[the options](IMPORT_DS.md#ported-as-optional-responses-1-december-2026).

Since 1 December 2026 the imported Galaxy courses ship with the measured walk,
standing jump and running jump. On 2 December they gained, from Dolphin captures,
the walk's real top speed, the air and ground spins, the double jump, the running
jump's apex and landing, the backflip, long jump, ground pound and the turn at a
run. The two Twisty Trials routes, Sweet Sweet and the Center course route (7,231
controls) were recorded again. The Center and Sweet Sweet training results used
the earlier controller and were not repeated. [Scope](IMPORT_GALAXY.md#measured-responses-in-the-imported-courses-1-december-2026).

DS Silver Stars now have a nominal dry bounce and pickup delay, with a bounded
[source-method/native comparison](../benchmarks/ds_silver_star_20261125.json).
Contacts and special states remain adaptations or unported. Luigi has
full-start replays for all five Silver Stars and the final star at all three
clock settings. Fast-clock Windows GNU and Linux GNU use separate recordings.
[Runtime scope](IMPORT_DS.md#silver-star-runtime-adapter) and
[fast-clock replay evidence](../benchmarks/ttc_ds_luigi_star_7_fast_20261126.json).
All 21 fixed-clock 100-coin variants pass from spawn on Windows GNU, archived Windows
MSVC and Linux GNU. The slow and fast routes use bounded feedback on Linux.
The stopped Thwomp uses separate inputs per seed on all three tested builds.
All 42 fixed-clock objectives and all 14 random-clock objectives of TTC DS now
have simulator replay evidence (all 126/126 terminal objectives in the main
scope are verified, with zero unverified objectives remaining in the
[current inventory](PENDING_WORK.md#1-objectives-and-evidence-still-missing);
the five DS random-clock star cohorts added on 5 December 2026 use seed-specific
Luigi plans verified 8/8 on Windows GNU and MSVC, not yet tested on Linux GNU).
On 5 December 2026 full-start routes for both Lethal Lava Land volcano stars
(`star_05` and `star_06`) were also verified 8/8 on Windows GNU and MSVC
([volcano routes](../benchmarks/sm64_lll_volcano_routes_20261205.json)),
alongside DeSmuME verifications of DS low ceiling, slope burn and moving floor
classes ([DS capture](../benchmarks/ds_slope_burn_ceiling_moving_20261205.json)),
`libsm64` verifications of N64 airborne horizontal wind, lava wall boosts,
12-frame `n64_hurt_counter` (`0/16` raw/wedge mismatches) and 15° `n64_slope_sliding`
(`0.0091 m` max downhill diff over 30 aligned controls on `SURFACE_VERY_SLIPPERY`)
([wind](../benchmarks/n64_horizontal_wind_20261205.json),
[lava wall](../benchmarks/n64_volcano_lava_wall_20261205.json),
[slopes & hurtCounter](../benchmarks/n64_slopes_and_hurt_20261205.json)), opt-in
`n64_flame_burn` (`ACT_BURNING_*`) and `--enemies` volcano bullies/bouncing fireballs.
The same wave resolved DS `peach_slider`'s Overlay 37 (`ARCHIVE/vs3.narc`, genuine entrance
and 50 coins), imported 52 moving platform meshes and paths for DS `rainbow_cruise`,
generalized DS loose-stage import across all 47 ROM stages (importing and grounding all
14 remaining main DS courses), expanded Sunshine to 9 main hub/course scenes plus opt-in
`--extra-actors`, wired `--pixel-backend cuda` into PPO/BTR collectors (measuring why
native Rust CPU stays ~90–140× faster while scene extraction remains on CPU/JSON,
[throughput](../benchmarks/cuda_collector_throughput_20261205.json)), completed
three matched 3-seed pure-RL studies for `--obs lidar`, `AnchorCurriculum`, and
pure-vision pixel PPO with visual randomization
([lidar](../benchmarks/lidar_ablation_20261205.json),
[curriculum](../benchmarks/anchor_curriculum_eval_20261205.json),
[pixels](../benchmarks/pixel_ppo_visual_rand_20261205.json)), and ported Galaxy 1/2
`LavaProminenceTriple`, `ElectricRail` inactive-post push (`--electric-post-push`) +
`Shadow` gravity fallback, calibrated crouch-walk turning (`4.55 deg/control`, 90° turn
Dolphin error `158.27 -> 4.88 cm`,
[crawl transitions](../benchmarks/galaxy_crawl_transitions_dolphin_20261205.json)), and
paired 5-branch strong-fire Dolphin comparisons
([fire paired](../benchmarks/galaxy_fire_paired_20261205.json)).
A follow-up wave on 5 December 2026 added native `mrl_scene` C ABI export + size-binned
CUDA `GpuBatchRenderer` (`11.6×–57.3×` faster than the legacy JSON `cuda-reference`,
reaching `5,654–11,556 fps` at `n=256`, while multi-threaded Rust CPU `native` stays
fastest at `35,690–68,970 fps`, [GPU raster benchmark](../benchmarks/gpu_scene_raster_20261205.json)),
exposed opt-in `--avatar-visuals` (raised chase-camera facing chevron in `src/sim/render.rs`),
ported `SmallBully` lava-death coin drops (`bully_spawn_coin` / `bhvMovingYellowCoin`) and
verified 8/8 full-start LLL Volcano routes with `--enemies` for both `star_05` (1,151 controls)
and `star_06` (1,266 controls) ([LLL enemies routes](../benchmarks/sm64_lll_volcano_enemies_routes_20261205.json)),
ported Sunshine `TMapObjFloatOnSea` (`TLeanBlock` + `TMapObjWave`, 11-model `param_table[]`),
`THamuKuri`/`THaneHamuKuri`, and `THamuKuriLauncher` from `doldecomp/sms` (`src/sim/float_on_sea.rs`,
`src/sim/sms_enemies.rs`, `tests/sunshine_actors.rs`), measured Galaxy 2 Backflip / Long Jump+Spin /
Triple Jump in live Dolphin ([Galaxy acrobatics](../benchmarks/galaxy_acrobatics_dolphin_20261205.json)),
and audited all 21 fixed-clock SM64DS TTC canonical routes across opt-in DS actors
([DS opt-in audit](../benchmarks/ds_ttc_optin_actors_audit_20261205.json)).
A subsequent RL infrastructure milestone on 5 December 2026 added unified Experiment Tracking
(`python/mario_rl/tracking.py`: SQLite + TensorBoard + JSONL/CSV + optional MLflow, queried via
`tools/query_experiments.py`), a strict invariant-reward Two-Track Benchmark Suite
(`death_penalty = 0`, fixed `damage_penalty = 1.0`, fixed `goal_reward = 50.0`;
`python/mario_rl/benchmark_suite.py`, `python/mario_rl/learners.py`), and completed a 68-run
(`8.16M` real transitions, `obs=lidar`, 2 seeds per arm) Sweet Sweet original benchmark across
8 algorithm families (`ppo`, `ppo_gru`, `btr`, `bbf_lite`, `qrdqn`, `ga`, `es`, `world_model`),
5 Track A (Known Route) and 9 Track B (Unknown Route) reward formulations, and 4 spawn regimes
([TWO_TRACK_BENCHMARK](TWO_TRACK_BENCHMARK.md),
[Track A](../benchmarks/sweet_sweet_track_a_20261205.json),
[Track B](../benchmarks/sweet_sweet_track_b_20261205.json)).
A Stage-2 scale-up (`sweet_sweet_finalists_3m_20261205`, 15 finalist arms × `3,000,000` real
transitions = `45M` total transitions, `seed=0`, saving `best.pt`/`final.pt`) reached **70.1%**
frozen deterministic greedy route progress (`ppo smg_rl_recipe`, 0 damage, `89.9%` train peak),
**69.3%** best greedy / **80.3%** max sampled (`ppo_gru smg_rl_recipe`), and **93.6%** canonical
`full_start` training peak (`13.6 m` from the star, `ppo route_potential`, `56.9%` best greedy),
while Track B `ppo go_explore_plus_dist3d_plus_novelty` explored **38.3%** (`2,048` archive cells)
without any human route (`0/16` canonical-start stars at 3M;
[3M finalists](../benchmarks/sweet_sweet_finalists_3m_20261205.json)).
A 3-seed Stage-3 confirmation on 6 December 2026 (`seeds 0, 1, 2` × 3M, also vendoring
official `VIPTankz/BTR` MIT in `third_party/btr/` as `official_btr`) showed `ppo waypoint_discrete`
had the highest 3-seed stability (**59.2 ± 6.2%** `best.pt`, **45.7 ± 12.0%** final, **86.4 ± 3.2%**
train peak, zero seed collapse), ahead of `ppo_gru smg_rl_recipe` (**53.6 ± 22.4%** `best.pt`),
`ppo smg_rl_recipe` (**48.0 ± 19.9%**), `btr mario64ds_rl_recipe` (**3.0 ± 0.8%**), and
`official_btr smg_rl_recipe` (**1.4 ± 0.9%**; `0/48` canonical-start stars across 3 seeds,
[3-seed confirmations](../benchmarks/sweet_sweet_finalists_3m_replications_20261206.json)).
A Stage-4 fair-control study on 6 December 2026 (`12` runs × 3M = `36M` transitions on
`waypoint_discrete`) equalized 1D `btr`/`official_btr` gradient samples with PPO
(`batch=256`, `replay_ratio=1/64` => `11.91M` gradient samples, `gamma=0.997`, `buffer=1M`)
and fixed `ReverseAnchorCurriculum` (`25%` `full_start` from step 0, `threshold=0.35`):
`ppo random_anchor` reached **29.8 ± 14.1%** `best.pt` greedy (`80.5 ± 0.6%` train peak),
`btr` reached **6.2 ± 6.5%** (`13.7%` s1), `ppo reverse_curriculum` **5.5 ± 1.9%**
(`frontier=3/12`, `3.5k–3.8k` `full_start` eps), and `official_btr` **4.4 ± 3.2%**
(`29.4%` train peak s2) — confirming `ppo waypoint_discrete full_start` (**59.2 ± 6.2%**)
still leads by ~2× over `random_anchor` and ~10× over gradient-matched BTR at 3M LiDAR
transitions (`0/48` canonical-start stars,
[fair controls](../benchmarks/sweet_sweet_fair_controls_3m_20261206.json)).
A Stage-5 visual and Track-B follow-up on 7 December 2026 ran a 3-seed matched `4×64×64` pixel
benchmark (`tools/run_pixel_benchmark.py`, `6` runs × 1M, `waypoint_discrete`, `full_start`,
exact `4×` gradient-sample parity `batch=256` on vendored `official_btr` Impala-CNN) where
`ppo` CNN reached **19.5 ± 3.5%** `best.pt` greedy (`11.4 ± 5.2%` final, **41.9 ± 10.7%**
train peak, `~927 sps`) versus `official_btr` Impala-CNN at **4.2 ± 0.1%** `best.pt` greedy
(`13.2 ± 6.3%` train peak, `~383 sps`, `0/48` stars,
[pixel benchmark](../benchmarks/sweet_sweet_pixels_ppo_vs_official_btr_20261207.json)), and
evaluated `ppo_sil` on Track B (`unknown_route`, `dist3d_plus_novelty`, `full_start`, `3M`,
`seed=0`, `--obs lidar`) at **`3,537 sps`** (`848 s`, `2.36×` faster post-`ef8e16f`), reaching
`7.2%` `best.pt` greedy (`@750k`), `2.2%` final greedy, and `9.8%` train peak (`0/16` stars,
[ppo_sil Track B](../benchmarks/sweet_sweet_ppo_sil_track_b_3m_20261207.json)). A same-day
follow-up (`7165c70`) accelerated IMPALA-ResNet pixel updates by `+45%` (`channels_last` NHWC +
fused CUDA Adam + direct `bfloat16`, `1,503–1,733 sps`), evaluated top-K `ppo_sil` on Track A
`waypoint_discrete` (`num_envs=128`, `5,617 sps`, `38.0%` `best.pt` / `31.5%` final / `67.7%`
train peak, [ppo_sil Track A](../benchmarks/sweet_sweet_ppo_sil_track_a_3m_20261207.json)), and
raised the Track B Go-Explore archive limit to `8,192` cells with frontier eviction, reaching
**`93.4%` of Sweet Sweet (`6,472` cells) without any human route** in `569 s` (`5,275 sps`,
`5.6%` `full_start` greedy, `0/16` stars,
[Go-Explore 8192](../benchmarks/sweet_sweet_go_explore_8192_3m_20261207.json)). A Two-Phase
Go-Explore solver (`tools/run_go_explore_solve.py`, `platformer54` + `hybrid` Frontier-Burst Phase 1
with cuDNN `nn.GRU` Phase-2 distillation and cross-game N64→DS transfer harness) solved `tutorial.json`
to `4/4` `full_start` greedy, achieved the **first zero-human-route `16/16` (`100%` clean, `0` damage)
frozen canonical `full_start` greedy Power Star completion on Sweet Sweet Galaxy** (`5.08M` steps / `879 s`
Phase 1 -> `3,349` steps verified; `70.5 s` / `350` epochs cuDNN GRU Phase 2 -> `0/3,349` errors,
`16/16` greedy / `0/16` sampled,
[Sweet Sweet Go-Explore](../benchmarks/sweet_sweet_go_explore_solve_20261207.json),
[Phase-2 GRU 16/16](../benchmarks/sweet_sweet_go_explore_phase2_gru_20261207.json)), and
climbed to and **completed `16/16` (`100%`) frozen `full_start` greedy** on **TTC N64
`star_04_slow` (`y = +73.0 m`, highest star)** via phase-aware short-segment RRT (`6,972` verified
steps from `full_start`, `0/6,972` GRU errors in `186.5 s`, `sampled: 0/16`; zero-shot transfer to
TTC DS `star_4_slow` scored `0/16` / `103.8 m` under both N64 and native DS controllers,
[TTC N64 16/16 + DS transfer](../benchmarks/ttc_n64_star04_rrt_star_and_ds_transfer_20261207.json))
and **completed `16/16` (`100%`) frozen `full_start` greedy** on authored `center_of_the_universe.json`
(`final_battle`, `8.0 s` / `308k` trans RRT -> `585` steps, `12.9 s` GRU, `sampled: 0/16`,
[Center 16/16](../benchmarks/center_of_the_universe_rrt_solve_20261207.json)); stochastic/perturbation
robustness (`sampled` completions) and cross-game fine-tuning remain open.
[100-coin replays](IMPORT_DS.md#objectives-and-mission-filters) and
[stopped Thwomp seed plans](../benchmarks/ttc_ds_thwomp_stopped_seed_plans_20261126.json).
The Windows GNU adapter build passed 400 Python tests without skips and 229
Rust tests. The matching current Linux source also passed 229 local Rust tests.
Hosted verification resumed in early December and has not passed since the 5th. [CI status](CI.md#hosted-runs-since-5-december-2026).
All four nonterminal TTC N64 inspection variants pass native spawn, support-ray
and clock-pose checks in eight seeds on each tested runtime. [Inspection evidence](../benchmarks/nonterminal_inspections.json).
Recurrent PPO (GRU), seeded frozen-policy perturbation evaluation and per-episode
pixel randomization have implementation/integration tests. Their full-course
learning and transfer results remain unverified; see [learner controls](LEARNER_COMPARISON.md).
The completed three-seed Twisty Trials PPO/BTR comparison used six million transitions without
full-start completions. Native body-frame range sensors (`--obs lidar`, 120 values) were evaluated
against `vector` in a 3-seed `sms_rico_ex0_original` ablation
([lidar ablation](../benchmarks/lidar_ablation_20261205.json): `0/48` vs `16/48` greedy, `27/48` vs
`29/48` sampled) and served as the primary observation across Stages 1–5 of the Sweet Sweet
Two-Track Benchmark ([TWO_TRACK_BENCHMARK](TWO_TRACK_BENCHMARK.md)); a direct matched
`vector` vs `lidar` ablation on long courses remains unmeasured.

## Fidelity to the original games

**Full equivalence is not implemented or established.** Known differences include
the reference player/collision controller, approximate machinery and water
interactions, missing enemy/character states, cameras, animations and mission
scripts. Original geometry, placements and decoded parameters do not establish
matching trajectories or interactions. The detailed family-specific limits are
listed below and in [PENDING_WORK](PENDING_WORK.md).

The optional N64 responses now reproduce the sampled flat backflip height
and reduce the TTC entrance wall-rebound error. The Galaxy ground option
improves measured straight stick pulses at four scenario starts across both Wii
titles. Center's recorded paths also have an ordered geometric comparison
through the pre-launch gate. A further optional N64 response applies the source
rules to single, double, triple and side-flip jumps, and another moves Mario
through a ground turnaround. A third ends a calibrated jump where it lands, and
a fourth follows the original's landing recovery.
A fifth option walks, brakes and restarts as the original does on flat ground.
[Walking measurements](SM64_REFERENCE.md#walking-on-flat-ground),
[Landing measurements](SM64_REFERENCE.md#landing-recovery),
[Touchdown measurements](SM64_REFERENCE.md#touchdown),
[Turnaround measurements](SM64_REFERENCE.md#turnaround-movement),
[Ordinary-jump measurements](SM64_REFERENCE.md#ordinary-jumps),
[N64 measurements](SM64_REFERENCE.md#backflip-and-wall-rebound),
[Galaxy measurements](IMPORT_GALAXY.md#walking-and-braking-at-30-hz),
[Center route evidence](../benchmarks/center_route_geometry_20261129.json).
The optional standing jump also matches the apex and touchdown control across
seven captures from both Galaxy titles. [Stationary jumps](IMPORT_GALAXY.md#stationary-jump-at-60-hz).
Forward running jumps now have an optional response. The seven captures
matched vertical flight before first contact, and five matched the timing of
sustained ground support. [Running jumps](IMPORT_GALAXY.md#forward-running-jumps).

Native unit tests, seeded full-start completions and GNU/MSVC replays check the
recorded simulator's mechanics and consistency. They do not certify original-game
equivalence. Source-method oracles and the isolated Dolphin comparison provide
limited evidence for their measured conditions; they are not a comprehensive
validation of entire courses or learned-policy transfer. No overall fidelity
percentage or guarantee follows from the completion counts.

Closing that gap requires paired original-game/simulator observations using
identified ROM/disc revisions, matched initial states, inputs and timing. Position,
velocity, contacts, actor phases and mission events need predefined tolerances,
recorded comparisons and retained failures. Until the relevant comparisons pass,
each feature keeps its declared adaptation or unverified status.

## Verified evidence summary

Generated from the committed levels and replay reports by `python tools/audit_docs.py --update-summary`.
CI checks this generated summary; narrative claims are reviewed manually and are
not proved by the structural check.

<!-- verified-summary:start -->
- **102 fixed simulator recordings**, each with 8 verified full-start replay episodes; 168 separate random-clock plans and 24 separate DS Thwomp-seed plans. These are offline searches, not learned policies.
- **3 nonterminal collection recordings**, with 24 accepted full-start episodes; no Shine or terminal success asserted.
- Sunshine: **20 scenes / 42 variants**, FLUDD enabled in 32 variants, 87 moving NormalLift and 38 RailBlock adapters; 11 source-backed nominal red-coin timers.
- TTC DS: **56 objective/clock variants and 51 collectibles**.
- ElectricRail initial-gravity capture and fixed endpoint layers: 2 authored before/after cases, 5 unchanged owned-disc imports; original-game equivalence remains unverified.
- CollapsePlane local-X/Z shrinking: 218 imported tiles and 2 authored before/after cases; exact original trigger/frame timing and star-pointer interaction remain unverified.
- LavaProminence state sequence, rails and hidden body sensor: 4 imported actors and 2 authored before/after cases; clipping, original visuals/damage response and precise sensor/frame ordering remain unverified.
- Authored tutorial pure-RL pilot, default waypoint targets: `main` 16/16 nominal greedy completions (16 without deaths); `coin_route` 16/16 (0 without deaths). One training seed per task.
- Explicit final-goal target adapter, same frozen tutorial policies: `main` 16/16 nominal greedy completions (16 without deaths); `coin_route` 16/16 (16 without deaths). Perturbation failures remain.
- Tutorial training-seed follow-up: 3 seeds per task, with 144 new evaluation cells / 2304 episodes; all final checkpoints are included in the [separate report](../benchmarks/tutorial_training_seeds_20261123.json).
- Matched tutorial training action corruption: 6 new final models, 324 cells / 5184 episodes; no uniform robustness benefit in the [complete finite study](../benchmarks/tutorial_action_noise_20261124.json).
- Short imported Sunshine Rico Ex0 `main`, 3 PPO training seeds: nominal sampled 141/144, greedy 48/144 on the unchanged original level; every successful episode is death-free. All final models and failures are retained in the [finite pilot](../benchmarks/sunshine_rico_pure_rl_20261125.json).
- Matched Rico Ex0 BTR-style controls: nominal greedy 0/144; frozen seeded NoisyNet policy 54/144. All three training seeds and their failures remain in the [greedy report](../benchmarks/sunshine_rico_btr_pure_rl_20261125.json) and [NoisyNet extension](../benchmarks/sunshine_rico_btr_noisy_eval_20261125.json).
- Parameter-matched Rico Ex0 own-command-history study: requested-history nominal sampled 143/144 versus zero-input 141/144; greedy 48/144 versus 96/144. The [six-model finite ablation](../benchmarks/rico_action_history_20261125.json) does not establish a uniform benefit; default inputs remain unchanged.
- Full original-game equivalence, robust pure-RL policies for long imported courses and transfer to the games remain unverified.
<!-- verified-summary:end -->

The project provides an executable RL simulator, training/evaluation, level
files and an editor. The imported original data and the game behavior are
distinct layers: preserving a mesh or a position is not the same as porting the
actor that moves it, its events or the mission logic.

## Levels with original data

| File | Original data included | Available behavior and limits |
| --- | --- | --- |
| `tick_tock_clock_original.json` | Static collision and 58 moving-collision placements, star/object positions and coin presets | Four settings (slow, fast, stopped, seeded random), 32 variants. Nine source-frame mechanism families at 30 Hz replace averaged motion. Blue-coin switch, breakable coin packs and the 100-coin star are reference interactions. All 21 fixed mission/clock combinations and all seven eight-seed random-clock cohorts are verified in the [ledger](LEVEL_COMPLETION_PROGRESS.md). Player/collision physics and full-game RNG ordering are not original. |
| `ttc_ds_static.json` | 1,102 triangles of static collision extracted from the DS ROM | Mesh inspection only, without objects. The mission content is in `ttc_ds_original.json`. |
| `ttc_ds_original.json` | Static collision, original entrance, 51 collectibles, 200 mechanism meshes (50 mechanisms × 4 clock settings), one additional Thwomp mesh, CLPS and the overlay tables | 28 variants `star_N_<clock>` (N = 1–7; slow, fast, stopped, random) and 28 corresponding `hundred_coins_star_N_<clock>` objectives, with a star goal, switches, blocks and enemies. Gears, platforms, conveyors and elevators use the exact ROM values; the hand, cubes, pendulums and plungers are declared approximations. Thwomp uses its own collision and a source-based nominal untriggered cycle; its remaining interactions and global RNG ordering are incomplete. The five Goombas and one Bob-omb remain stationary reference enemies. The random clock runs each mechanism's source state machine at 30 Hz with a per-episode RNG stream, checked against an independent oracle ([IMPORT_DS](IMPORT_DS.md#random-clock-2-december-2026)); it has no route recordings yet. Amps, Flame Chomp, Heave-Ho and signs remain unported. Source-sized poles/hearts, Power Flower/1-up blocks, valid Wario caps and the Wario-only brick have reference interactions; death/burning/vanish CLPS types are mapped. Other CLPS effects and original cap/block state machines remain incomplete. DS character selection and powers are detailed in [AVATARS](AVATARS.md). Details in [IMPORT_DS](IMPORT_DS.md). |
| `twisty_trials_original.json` | 2,290 triangles, placements, scenario masks, stars and motion parameters | Distinct layouts/speeds for both missions. Source cage switches release the Yoshi egg. Reference Cloud Mario and Yoshi mount/flutter/dismount mechanics work. Searched sequences finish Spinning Spinning in 1,810 control steps and Double Time in 2,594 (8/8 seeded full-start replays each); these are planner results, not learned policies. Original Yoshi AI/tongue and calibrated power-up physics remain pending. |
| `sweet_sweet_original.json` | 14,716 triangles, 42 meshes, rails/positions and the goal | Rail transport and collisions work. All 6 `ElectricRail` paths now damage with crouch protection on wires and separate endpoint sensors. Sleep/disappearance switches are supported; sampled curves and generic electric damage remain approximations. There are no FireBars in this level; they are in Center. |
| `center_of_the_universe_original.json` | 16,995 solid triangles, 202 meshes, 32 gravity fields, objects, enemies and the Grand Star | Regions, priority, field blending, inversion, radial/segment/wire gravity, rails and damage are simulated. **Switch areas (35), signal logic (2 reverses and 1 timer), 10 `GravityLightA` follower gravity fields and FireBars (42)** have a runtime: the 24 BZone bars sleep until the player enters the switch 1 area; the other 18 always spin, with an approximate absolute phase because the game does not update culled actors. The 93 `AssemblyBlock` parts use linked NamePos homes (90 linked, three default), idle rotation/bobbing, orientation interpolation and assembly by proximity (search distance, timer, return and the BZone `SW_SLEEP` signal; see [LEVELS](LEVELS.md#assembly-parts)). The 3 BossZone gravity fields tied to the battle, the real Bowser fight sequence (15 states, demos), transitions/scenes and effects are not ported yet. Five automatic tractor beams import source acceleration, capture, switch release and timeout; outside gravity fields Mario retains his last gravity direction. A bound final launch-star adapter imports the parabola and flight time. The derived `course_before_bowser` variant ends at the original boss-entrance switch placement after the final stairs, without awarding a star. Its complete course now passes 8/8 seeded full-start native replays in 10,688 controls, with zero stars; this is a searched sequence, not a learned policy. The normal scenario retains the stomp-based boss stand-in. |

Center now also maps four LavaProminence bodies, with source-based rail phases,
switches and a sensor that stays active while the model is hidden. The previous
recording failed after this addition; the [replacement and failed search cases](../benchmarks/lava_prominence_20261124.json)
are preserved, and the current recording again passes 8/8 raw seeded replays.
Clipping resets, original visuals/fire response and precise sensor/frame ordering
remain open. The original Bowser fight remains outside the requested scope.

Each JSON keeps provenance, files/hashes, variants and the source records needed
to extend the import. Galaxy also keeps the BCSV placement, path and scenario
tables and a report of unmapped actors. Extracted data and ROMs stay local in
`local_assets/` and `roms/`.

## Luigi's Purple Coins, Chaos and the Sunshine secret courses

`luigis_purple_coins_original.json` (Toy Time, scenario 5), `luigis_purple_coin_chaos_original.json` (Mario Squared, scenario 2) and 20 Sunshine secret-course levels use original collision and placement data. See [Galaxy](IMPORT_GALAXY.md#luigis-purple-coins-and-luigis-purple-coin-chaos) and [Sunshine](IMPORT_SUNSHINE.md). Toy Time and Chaos have 109 vanishing planes each, with source-based local-X/Z shrinking, and a lethal mud floor. Exact collapse frame/trigger timing, star-pointer interaction and original animations remain unverified. Chaos has an approximated chasing clone; `--instant-inferno` writes a second file with 10 staggered clones, whose delays are assumptions. `SuperDreamer` and `LuigiOnMarioParts` behavior remains unported.

Sunshine's movement adapter uses source parameter tables with an inferred 120 Hz unit conversion. Trajectory calibration against the game remains open. Its 42 variants include 32 with FLUDD and 10 first visits without it. Water, nozzle switching, aimed occluded spray, reference dive/wall slide, nozzle boxes, turbo doors and water-hidden 1-ups are supported. Sunshine air consumption, recovery and drowning run at the native 30 Hz control rate, using the collision sphere top as a head-depth proxy. The original helmet modes, head bone and drowning animation remain absent. Reference motion covers 87 moving NormalLift adapters (35 lifts and 52 wood/Yoshi blocks), 38 RailBlock state machines and 32 TRollBlock rotations. The 32 DummyRail records remain static. Arbitrary rail branches and splines, original culling and animation, other actors, enemy AI and water-particle behavior remain incomplete. [Verified Sunshine visits](LEVEL_COMPLETION_PROGRESS.md) and [open work](PENDING_WORK.md).

The Sunshine cloud adapter covers 25 RideCloud actors, eight moving on linear
or curved rails. Water growth, cushion, one-way rising collision, snapshots and
scaled rendering are implemented. Arbitrary branches/splines remain unsupported
for the other lift/block families. Water particles, original culling/animation
and player/trajectory calibration remain incomplete. See [Sunshine](IMPORT_SUNSHINE.md).

## Slide courses

`sm64_ccm_slide_original.json`, `sm64_princess_secret_slide_original.json`, `sm64_ttm_slide_original.json` (original collision and coins from the local decompilation checkout) and `sm64ds_ccm_slide_original.json`, `sm64ds_ttm_slide_original.json` (collision, entrance and coins from the local DS ROM) use `terrain: "slide"`, coin rewards and a finish star; see [IMPORT_SLIDES](IMPORT_SLIDES.md). The slide movement is an approximation; the DS finish positions come from the author's emulator project; the DS Princess's Secret Slide (`sm64ds_pss_slide_original.json`) comes from the stage in `ARCHIVE/vs3.narc` with an inferred spawn, no coins and the author's finish. `sm64_rainbow_ride_original.json` (Rainbow Ride with moving platforms, see [IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md)), `sm64_rainbow_ride_static.json` (static, 5 stars) and `sm64ds_rainbow_cruise_original.json` (coins only) are partial levels. The N64 original-data file includes moving platforms and reference motion; the static file and DS file do not. Actor logic and overall reachability remain incomplete.

## Other N64 courses

`sm64_<course>_static.json` (20 courses) have collision (with slippery, icy, quicksand and wind surfaces), water, generic moving platforms, poles, flamethrowers, hearts, coin formations, stationary enemy markers, 1-ups and the star placements; course-specific machinery and enemy behavior are not simulated; see [IMPORT_COURSES](IMPORT_COURSES.md). Since 1 December 2026 these courses, the N64 slides and Rainbow Ride ship with the source player figures, gravity and the Mario 64 responses; ice, quicksand depth, ground wind and water remain approximations, and none has recorded routes. [Per-course comparison](IMPORT_COURSES.md#source-player-physics-1-december-2026).

## Curriculum maps

The files without the `_original` suffix (`tick_tock_clock.json`,
`tick_tock_clock_ds.json`, `twisty_trials.json`, `sweet_sweet.json` and
`center_of_the_universe.json`) are authored courses with analytic geometry,
inspired by the requested mechanics. They serve as curricula and editable
examples, not as geometric reconstructions of the games. `tutorial.json` is an
original level whose completion was verified by a deterministic controller.

## Physics

The Rust backend uses its own Mario-inspired physics with a fixed step, sphere
collision, meshes, local gravity and platform motion. It is the fast batched
backend. There is no validation that its trajectories are equivalent to any of
the games.

The optional `sm64` backend, based on a local libsm64 build, runs the controller
ported from the Mario 64 decompilation with the user's US ROM. It uses one world
per process, serialized calls and its own observations. The collection rules of
the Python adapter are simplified; this is also not a full execution of the
original game. See [the SM64 reference](SM64_REFERENCE.md).

## What was verified

There are tests for collision, moving meshes, conveyor transport, paths, regional
gravity and blending, damage, conditional collection, mask reset, determinism on
the same build and episode end. The four starts of the original Galaxy missions
remain supported by the collisions after 120 no-op actions. The tutorial was
completed in both missions. The libsm64 controller ran real rest, jump and
landing trajectories using the local ROM.

Recorded human routes from the author's emulator projects confirm the scale and axes of the DS and Galaxy 1 imports and, for DS, the yaw convention ([ROUTES](ROUTES.md)). The new mechanics (reward terms, slide terrain, water, collapsing planes, replay clones, FLUDD) have Rust tests; their numbers are approximations unless stated otherwise in [LEVELS](LEVELS.md).

The PPO loop produces finite gradients, metrics and checkpoints, and evaluation reloads policies. Historical runs reported 50/50 deterministic tutorial `segment_landing` evaluations, and an imitation policy reported 8/8 Sweet Sweet evaluations but 0/8 with 1% random action replacement. Historical pure-RL PPO/archive and BTR experiments discovered the star during exploration without completing Sweet Sweet from the spawn. Selected Sweet Sweet weights were later [reevaluated](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) on this computer, without a completion; those inference checks do not reproduce historical training speeds. No robust full-course pure-RL policy or game transfer is established. Current work prioritizes pure RL; imitation results are retained as history. See [SWEET_SWEET_AGENT](SWEET_SWEET_AGENT.md).
