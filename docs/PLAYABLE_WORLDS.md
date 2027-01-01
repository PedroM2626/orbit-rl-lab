# Playable Worlds and Editor Camera

## Expanded actor profiles, 13 December

For a quick test, run `python tools/build_actor_lab.py`, open **Active / Actor lab**
and select a behavior under **Variant**. The lab is an original test arena using the
Galaxy control profile. Use the wall for cover and the far marker to end an episode.
The lab presets share one test environment. Some interactions, such as FLUDD, need
the appropriate game's physics profile in an imported world.

The editor lists private imports from `levels/active/` under **Active**. Open
**Active / DS / Bob-omb Battlefield / Playable**, select a practice boss in
**Variant**, then select a live enemy in the hierarchy. The inspector shows the
behavior, sight and patrol radii, speed, turn rate, current state, timer and HP.
A behavior change loads that preset's defaults. Select **Level patrol** to remove
the preset. Dedicated integrators retain their own controls.

The [active actor audit](../benchmarks/active_actors_20261213.json) covers 69 files
and 423 variants. Each variant ran 30 controls, saved a snapshot, ran one more
control, restored and repeated it. Each platform reproduced its own state. Comparing
Windows GNU and Linux GNU at the last frame gave matching player positions, health,
actor sets and modes. The maximum enemy position difference was 2.39e-7 m.
Long playthroughs, original-game traces and full mission solutions require separate tests.

| Profile | Files | Enemy placements | Boss practice | Coverage |
|---|---:|---:|---:|---|
| N64 | 21 | 299 | 7 | Course scripts, macros and Rainbow Ride |
| DS | 14 | 410 | 7 | Matched object and actor IDs, with star filters |
| Sunshine | 29 | 143 | 4 | Main and secret scenes |
| Galaxy | 3 | 57 | 0 | Selected scenarios, with local gravity |
| Galaxy 2 | 2 | 0 | 0 | 11 replay clone tracks counted separately |

Of 909 placements, 75 use dedicated integrators and 834 use 51 of the 59 available
reference behaviors. Shared movement and contact rules are approximations.
Placements can repeat across filters or represent a spawner. Unmapped records,
additional scenarios, original boss scripts, loot tables, camera cuts, precise
timing and enemy animation remain open. The 18 named-target challenges are authored
practice tasks. Their completion and reachability have not been established.

### Rebuilding private imports

Run these commands at the repository root with the game files available locally
and a current native build. Use a fresh destination or explicitly add `--force`
to replace generated files. The DS label table comes from
[SM64DSe object metadata](https://github.com/Gota7/SM64DSe-Ultimate/blob/master/assets/objectdb.xml).
The importer checks each actor ID against the local ROM before adding it.

```powershell
$dst = 'levels/active'
$nds = (Get-ChildItem roms/*.nds).FullName
$sms = (Get-ChildItem roms/*Sunshine*.rvz).FullName
python tools/import_sm64_courses.py --source local_assets/sm64_source --active-enemies --output-dir $dst
python tools/import_sm64_rr.py --source local_assets/sm64_source --active-enemies --output "$dst/sm64_rainbow_ride_active.json"
python tools/import_sunshine.py --image $sms --main-courses --expanded-actors --output-dir runs/act_main
python tools/import_sunshine.py --image $sms --all-secret --expanded-actors --output-dir $dst
python tools/build_playable_worlds.py --ds-rom $nds --sunshine-dir runs/act_main --expanded-actors --output $dst
python tools/import_galaxy.py --root local_assets/smg1 --galaxy BeltConveyerExGalaxy --active-enemies --galaxy-health --output "$dst/sweet_sweet.json"
python tools/import_galaxy.py --root local_assets/smg1 --galaxy KoopaBattleVs3Galaxy --active-enemies --galaxy-health --output "$dst/center_of_the_universe.json"
python tools/import_galaxy.py --root local_assets/smg1 --galaxy FactoryGalaxy --active-enemies --galaxy-health --output "$dst/luigis_purple_coins.json"
python tools/import_galaxy.py --root local_assets/smg2 --galaxy SecretAthleticGalaxy --active-enemies --galaxy-health --output "$dst/twisty_trials.json"
python tools/import_galaxy.py --root local_assets/smg2 --galaxy MarioOnMarioGalaxy --active-enemies --galaxy-health --instant-inferno --output "$dst/luigis_purple_coin_chaos.json"
python tools/calibrate_motion.py
python tools/audit_active_actors.py --out runs/actors.json --trace runs/actors_trace.json
```

On a second platform replace `--trace` with `--compare runs/actors_trace.json`.
Add `--visual-comparison` on a CUDA host to compare observations, rewards, terminal
flags and RGB pixels. The recorded run used two environments and 90 controls per
profile on five imports. CPU and GPU matched across all 40 sampled frames at
96 × 80. This checks consistency between the two implementations. It makes no
claim about pixel similarity to the source games.

Keep all exported data, traces, prepared levels and extracted profiles private.
Only the aggregate audit is versioned.

When `local_assets/sm64ds/ARCHIVE/arc0.narc` is present, calibration reads the
four BMD hierarchies and BCA tracks for Mario, Luigi, Wario and Yoshi. Each rig
uses its own idle, walk and run and the five shared aerial clips. The neutral
height is fitted to the procedural rig. DS frame times assume 30 Hz. Older
profiles fall back to the N64 rig. Camera distance, pitch and field of view for
DS are still estimates. Pixel PPO evaluation restores the visual selection,
checks the prepared level hash on the same source and keeps the source intact.

## How to try it

Run `python editor/server.py` and open the editor at the address printed by the server.
Under **Level**, look for **DS / … / Playable** or **Sunshine / … / Playable**.
Use **Detailed** and **Follow** to view materials, shadows, articulated characters,
and the chase camera. Visual changes apply to the editor; training images continue
to use the rasterizer selected by the experiment.

In **Avatar lab · galaxy**, select **Yoshi / Tongue and fruit**. Press **E** next to
the egg, release, and press **E** again to reach the first enemy. The tongue uses the
empty-shot capture phases. The reach of up to 3.6 m, the forward cone, and collecting
one visible target per action are approximations. The tongue reaches stomp-vulnerable
`goomba` enemies, regular and purple coins, and the three fruits. Walls and moving
platforms can block collection. The pepper grants dash speed, the blue fruit enables
climbing, and the yellow fruit reveals floors marked `BULB`. Dismounting ends these
powers. Use **Shift + Space** to dismount. The lab enables the measured jump and
post-damage panic escape.

The camera follows local gravity, anticipates running direction, and casts three rays
against the current collision geometry. Distance shrinks immediately in front of
obstacles. Contact shadows use the floor below the character. Texture projection
follows the mesh during motion. Setting `path_ease: true` smooths acceleration and
braking at waypoints along a path while preserving arrival times; this option requires
a path with positive speed and no pauses.

## What was verified on 12 December 2026

| Maps | Variants | Stage objectives | Training challenges |
|---|---:|---:|---:|
| 14 DS | 121 | 42 | 23 |
| 9 Sunshine | 41 | 20 | 19 |

Filters without a supported objective remain available for exploration. **Practice**
challenges require collecting items or defeating enemies and returning to the first
landing spot. Return points are computed inside the simulator. Goals using red coins
and silver stars count objects decoded in the map; in maps with missing subareas, the
count can differ from the original mission.

Tests cover 90 neutral steps per variant, 104 terminal contacts, 57 counter-triggered
events, and seven switches. To isolate the logic, the contact test places the character
on the goal or switch and populates the required counters. The five routes below were
validated separately from spawn with seed zero and zero deaths.

| File in `levels/playable` | Variant | Steps |
|---|---|---:|
| `sm64ds_bombhei_map_play.json` | star_7 | 386 |
| `sm64ds_fire_land_play.json` | star_4 | 563 |
| `sm64ds_kaizoku_irie_play.json` | star_4 | 360 |
| `sm64ds_snow_land_play.json` | star_3 | 942 |
| `sunshine_sirena0_main_play.json` | main | 195 |

On this machine, the replay files are stored in `runs/playable_routes`. Select the
corresponding level and use **Load route** with the JSONL file. Controls came from a
guided search for each goal; completion by a learned RL policy remains unproven.

The 116 terrain patrols use height samples and can pass through narrow obstacles.
Motion for 37 additional Sunshine mechanisms uses estimated axes and periods; the 13
meshes that already carried motion keep their imported configuration. Boss and story
scripts, inter-area transitions, some actors, dynamic water-level changes, and
verification of the remaining routes are still missing. Editor materials and models
are standalone representations.

## Local reproduction

With the native library built, the nine `levels/sunshine_*_main.json` files, and the
local DS ROM, generate the copies under `levels/playable`. The generator refuses to
overwrite files by default; pass `--force` only to recreate generated copies without
edits that need to be preserved.

```powershell
python tools/build_playable_worlds.py --ds-rom (Get-ChildItem roms/*.nds).FullName --sunshine-dir levels
cargo test --test playable_worlds -- --ignored --nocapture
python tools/visual_pack.py verify
```

If the visual pack is missing, build it with `python tools/visual_pack.py build`.
Game-derived files and the generated pack remain local.

## DS clock parity

Angle multiplication remains single precision. Computing the sine and cosine of the
half-rotation on CPU now uses double precision before converting to the single-precision
rotation, eliminating rounding differences between the tested GNU libraries. The GPU
keeps the single-precision path.

Run the first command on Windows and the second on Linux with their respective built
libraries, sharing the first JSON with the second machine:

```text
python tools/ds_route_audit.py runs/windows.json
python tools/ds_route_audit.py runs/linux.json --library target/release/libmario_rl.so --compare runs/windows.json
```

The test deduplicates `(file, seed)` pairs and compares the terminal step and a hash of
normalized position and velocity after each control. It covered 112 random-clock routes
and 24 fixed-clock routes on Windows GNU and Ubuntu 24.04 via WSL. These results do not
establish parity for MSVC, other courses, or GPU. See the
[report](../benchmarks/worlds_and_clock_20261212.json).

## 13 December 2026 update: cross-game enemy AI, GPU training visuals, and calibration

- **42 enemy behaviors (`src/sim/actor_ai.rs` + `src/sim/galaxy_enemies.rs`):**
  integrated on both CPU and CUDA GPU (`tools/enemy_ai_catalog.py`), covering
  patrol/chase with ledge and wall detection, `koopa` (flee, shell, and slide),
  `thwomp`/`crusher`, `whomp`/bosses, `bobomb`, `piranha`/`mole`/`chomp`, `ghost`
  (freezes when looked at), `eyeball` (`2π` circling defeat), FLUDD water stun
  (`enemy_wet`), and the 4 dedicated actors (`telesa`, `kameck`, `homing_killer`,
  `magnum_killer`), while keeping source-specific integrators intact (`ds_amp`,
  `ds_throw`, `ds_flame`, `sm64_bully`, `sms_hamukuri`, etc.). Validated with unit
  tests in `actor_ai` and `cargo test --lib`.
- **23 playable worlds regenerated with active AI:** `tools/build_playable_worlds.py`
  now attaches `actor_ai` to every enemy without a dedicated integrator (**143/143
  active enemies** across the 23 worlds: `124` via `actor_ai` — `98` goomba, `18`
  bobomb, `6` pokey, `2` fish — and `19` dedicated integrators — `11` ds_flame, `5`
  ds_amp, `3` ds_throw). `cargo test --test playable_worlds -- --ignored` passed.
  `tools/import_sm64_courses.py` and `tools/import_galaxy.py` also expose
  `--active-enemies`.
- **Bit-exact CPU vs GPU parity with `game_visuals` enabled:** after rebuilding PTX,
  CUDA DLL, and CPU DLL, comparing `levels/avatar_galaxy_lab.json` (`8` envs × `120`
  steps, `game_visuals.enable(..., textures=True)`) confirmed:
  - Exact physics invariance (`game_visuals` on vs off): `max_obs_diff = 0`, `max_rew_diff = 0`.
  - Active visual effect (off vs on): `mean_abs_rgb_diff = 5.66 / 255`.
  - CPU vs GPU parity with `game_visuals` on: **`mean_abs_rgb_diff = 0.0 / 255`,
    `max_abs_rgb_diff = 0.0 / 255`**, with `tests/test_gpu_batch.py` (`16/16`) passing.
- **Expanded zero-death full-start routes (5 → 8 playable worlds):** using
  `mario-rl explore` (zero human route, `256` parallel envs, seed `0`) with independent
  `BatchEnv` replay verification, **3 additional full-start zero-death routes** with
  physical continuity (`max_step_dp <= 0.91 m`) were verified beyond the original 5:

| File in `levels/playable` | Variant | Steps | Final HP | `max_step_dp` | Search time |
|---|---|---:|---:|---:|---:|
| `sm64ds_desert_land_play.json` | `star_2` | 595 | 8/8 | 0.7502 m | 1.9 s |
| `sm64ds_snow_mt_play.json` | `star_6` | 825 | 8/8 | 0.9054 m | 3.4 s |
| `sm64ds_water_city_play.json` | `star_4` | 594 | 8/8 | 0.8067 m | 0.9 s |

  All attempts (including unsolved ones within the 5M–20M transition budget, such as
  `sm64ds_battan_king_map_play.json` `star_3` at `2.38 m`, `sm64ds_cave_play.json`
  `star_3` at `3.77 m`, and `sunshine_mamma0_main_play.json` `main` at `1.73 m`, plus
  the diagnosis that `sm64ds_high_mt_play.json` `star_3` and `sm64ds_snow_mt_play.json`
  `star_4` require red coins before spawning the star) are recorded in
  [playable_worlds_explore_20261213.json](../benchmarks/playable_worlds_explore_20261213.json).
  Verified routes are stored locally in `runs/playable_routes/*_explore.json`; these
  are deterministic route-free search solutions, not learned RL policies.
- **Authentic Super Mario Galaxy HP (`3/6` HP opt-in) and `actor_ai` schema validation:**
  `PlayerPhysics.max_health: Option<u32>` (opt-in via `tools/import_galaxy.py --galaxy-health`,
  preserving default `8` HP / `-2` dmg for SM64/DS/Sunshine and legacy recordings)
  implements `3` starting HP, `-1` dmg per hit, temporary `6/6` HP on collecting
  `life_up` (Life Mushroom — fixing the previous fallback that counted it as a star),
  and automatic cap shrink back to `3` HP once the 3 bonus segments are lost.
  `Level::validate()` now also validates `enemy.galaxy_ai.behavior` against
  `sim::actor_ai::known`, eliminating all Rust compiler warnings (`0` warnings across
  `cargo test`, `cargo build --release`, and `.\tools\build.ps1 -Gpu`).
- **Frame-accurate pose (`src/sim/pose.rs`) and chase-camera (`src/sim/sensors.rs`) calibration:**
  - `tools/calibrate_motion.py` now extracts genuine Nintendo animation clips across all four game families into `local_assets/motion_profiles.json` with SHA-256 provenance: **10 J3D `.bck` clips per Galaxy 1/2 character** (`wait`, `soft_walk`, `walk`, `run`, `jump`, `double_jump`, `triple_jump`, `backflip`, `long_jump`, `spin`), **8 clips for Sunshine Mario**, and **9 SM64 N64 clips** extracted directly from `roms/baserom.us.z64` (`0x004EC000`, also mapped to `mario64_ds` in `python/mario_rl/game_visuals.py`).
  - `State::sampled_pose` dispatches each aerial state (`air_spin_index`, `backflip_air`, `long_jump`, `jump_combo == 3`, `jump_combo == 2`, default `jump`) to its own calibrated clip synchronized frame by frame with `air_time * 60.0 / clip.ticks`, and steps the legs as each game does (see below).
  - **The legs (1 January 2027).** Until then a cycle of two steps covered 8.5 m in a run, which was not measured in any game, so the legs moved
    about three times too slowly. `Gait` now has the rule of each game: Galaxy blends three clips by the speed, with cycles of 2.4 m (soft walk),
    3.0 m (walk) and 2.6 m (run) (`Mario::decideWalkAnimation`); Super Mario 64 has 2.88 m in the run and 3.08 m in the walk
    (`anim_and_audio_for_walk`); Super Mario 64 DS, counted in the running game, 2.4 m in the walk and 2.5 cycles a second in the run at any speed;
    Sunshine 1 + 0.055 times the speed in units, in cycles a second (`doRunningAnimation`). Luigi plays his own clips in Galaxy.
    Not in yet: the legs that spin faster at a start and up a slope, braking, and the poses of turns, slides, wall jumps, swimming and Yoshi.
    The clips in the air were not compared with the games frame by frame.
  - `State::chase_frame` fixed the systematic `-0.25 m` open-space distance bias
    (keeping the `0.25 m` pull-in margin only when one of the 3 rays hits an obstacle),
    reproducing with **0.000000 m distance error and 0.000000 rad pitch error** all 5
    binary camera records in `local_assets/motion_profiles.json` (`sweet_sweet`,
    `center_of_the_universe`, `luigis_purple_coins`, `twisty_trials`,
    `luigis_purple_coin_chaos`), and added documented camera profiles for `sunshine`
    and `mario64_ds` in `python/mario_rl/game_visuals.py`.
  - Verified with bit-exact CPU vs GPU parity with `game_visuals` enabled (`8` envs ×
    `120` steps including jumps: `max_obs_diff = 0.0`, `max_rew_diff = 0.0`,
    `mean_abs_rgb_diff = 0.0`, `max_abs_rgb_diff = 0.0`;
    [report](../benchmarks/pose_camera_calibration_20261213.json)).
  - **World mechanics, 59-behavior actor AI & verified actor/boss challenges:** `src/level.rs` +
    `src/sim.rs` support adaptive continuous collision sweep (`disp > 0.45 * body_radius`),
    signal-driven dynamic water levels (`Water.level_signal` + `level_offset`), subarea
    warps/doors (`Level.warps`), cannons (`Level.cannons`), **59 cross-game enemy behaviors**
    in `src/sim/actor_ai.rs` (`909` enemy placements across `69` imported stages, `32` genuine
    DS animation clips for Mario/Luigi/Wario/Yoshi in `tools/ds_motion_clips.py`, `18` boss
    practice challenges, and live AI state animations in `editor/app.js`;
    [active actors audit](../benchmarks/active_actors_20261213.json)). Route-free
    `mario-rl explore` + independent `BatchEnv` replay verified **59/59 `levels/actor_lab.json`
    variants** (`100%`, zero deaths) and **8/18 boss practice challenges** (`practice_boss_*`
    across SM64 N64, SM64DS, and Sunshine: Ghost Hunt Big Boo, Balcony Big Boo, Big Bully,
    Big Chill Bully, DS Big Bully, DS Big Chill Bully, Boss Dango HamuKuri, and Boss Manta;
    [actor & boss challenges report](../benchmarks/actor_challenges_20261213.json)).
