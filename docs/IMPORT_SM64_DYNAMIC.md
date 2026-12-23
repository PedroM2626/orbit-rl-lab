# Tick Tock Clock: original collision and source-frame mechanisms

```powershell
python tools/import_sm64_dynamic.py `
  --source local_assets/sm64_source `
  --output levels/tick_tock_clock_original.json `
  --rom roms/baserom.us.z64 `
  --force
```

The importer reads a local checkout of `n64decomp/sm64`. It reuses the parser of
`tools/import_sm64.py` for the `COL_VERTEX` / `COL_TRI` arrays, script positions
and macro objects; it does not run C or game code and does not download
resources. The optional `--rom` argument records name, size and SHA-256 for
traceability. The geometry comes from the checkout, and the match between the ROM
and that checkout is not validated by this importer. No ROM is needed for
training.

`--output` also accepts the alias `--out`. `--force` atomically replaces an
existing file. Without it, publication refuses to overwrite. `--scale` is the
conversion from SM64 units to meters, with a default of `0.01`.

`--base-level path.json` allows adding the dynamic geometry to an already-imported
static TTC, preserving additional fields of the document. Without this argument,
the static part and the selected positions are imported again from the local
files. `--origin-url` adds source links to the file records; use a URL prefix
pinned to a commit, for example the prefix
`https://github.com/n64decomp/sm64/blob/<commit>`.

## What is original

The document preserves vertices, triangle indices and surface labels of the
`levels/ttc/*/collision.inc.c` files, in meters, and the positions, yaw,
parameters and lines of `levels/ttc/areas/1/macro.inc.c`. Each mesh records these
fields in `source`. The origin includes the SHA-256 of the files read and the
local Git commit, when available.

The initial local reference used in development was commit `9921382`. The importer
does not depend on that specific commit and records the revision that was actually
read. The list of models / behaviors can be checked in
`include/macro_presets.inc.c`; the mechanisms' parameters come from
`src/game/behaviors/ttc_*.inc.c`, `include/object_constants.h` and
`src/game/obj_behaviors_2.c`.

In the reference checkout, the result contains 58 object positions with collision,
12 dynamic collision models, the static terrain and six stars selected from the
script, plus a reference star for 100 coins. There are four conditional copies per
clock for each position: 233 meshes and 32 variants in the complete file. Only the
meshes of the chosen variant take part in the compiled environment. The copies
allow different rates per mechanism on the fast clock, without depending on a
single global time factor.

The small / large 2D gears are purely visual: their collision files are empty and
the behavior only loads collision for the hand. The importer records these
omissions, without fabricating surfaces for them.

## Mechanism runtime and limits

`motion.ttc` selects Rust state machines (`src/sim/ttc.rs`), updated at 30 Hz.
`motion_reference.classification` is `ported_mechanism`:

| Family | Runtime |
| --- | --- |
| Rotating cube/prism | Initial wait, dip, stepped 90/120-degree turns and pauses |
| Pendulum | Constant angular acceleration, reversals and random pauses |
| Conveyor | Shared master-treadmill speed and source random changes |
| Moving bar | Extension/retraction, acceleration, overshoot and waits |
| Cog/spinner | Angular-unit updates, parameter direction and random reversals |
| Pit block/elevator | Original endpoints, asymmetric speeds and pauses |
| Clock hand | Target-angle increments and bounded angle approach |

The stopped state retains the source initial offset/angle. Nearby-mechanism
observations report the current rate rather than the old averaged `motion.speed`.
Snapshot cloning preserves every mechanism timer and the shared 16-bit RNG.
The RNG was checked against eight outputs of the original compiled C function.
Only ported mechanisms consume this stream; full-game actor ordering, culling
and other RNG consumers are not reproduced. Random mode is not a ROM replay.
Platform contact/carry and player movement use the simulator's own physics.

## Clocks and missions

Each mission has `*_slow`, `*_fast`, `*_stopped` and `*_random` variants.
`--clock` accepts any one of these settings, or `all` (default). The meshes use
variant masks; star IDs and requirements remain stable. The default mission
uses the first requested clock setting. These settings add runtime support,
not a proof that every mission is traversable with the reference controller.

## Coins and the 100-coin goal

The file contains 33 coin entities with a total available value of 126. Eight red
coins and two yellow coins come directly from the static importer; the remaining
adaptations are recorded individually in `source`.

| Original preset | Representation in the environment |
| --- | --- |
| `macro_blue_coin_switch` | A `switches` entity (`ground_pound`) at the original position; a trigger region, without the model's solid collision |
| `macro_hidden_blue_coin` | A value-5 coin at the original position, dormant until the nearest switch receives a ground pound; it expires 240 steps later (`blue_coin.inc.c`: 200 frames + 20 blinks of 2 frames, at 30 FPS) |
| `macro_box_three_coins` / `macro_box_ten_coins` | A `breakables` entity with the original hitbox (radius 40, height 30) and a value-3 / 10 coin released at the box position when it is broken by ground pound; the individual coins and their physics are not run |
| `macro_coin_line_horizontal` | Five coins with exact local offsets of −320, −160, 0, 160 and 320 units on the Z axis, oriented by the yaw; the height uses a reference projection onto the static terrain |

The formation offsets come from `src/game/behaviors/coin.inc.c`, and the relative
transform is defined in `src/game/object_helpers.c`. The projection does not run
the floor loading of all the original actors and may differ from the complete
game's initialization.

Each clock has the `hundred_coins_*` variant. Its goal is a star with
`requires.coins = 100` and `spawn = {"trigger": "requirements", "at": "player"}`:
it only exists on reaching 100 coins and appears where the player was, as in the
game (`interact_coin` → `bhv_spawn_star_no_level_exit`). The star's jump
animation is not modeled. The value in `position` is only the schema's fallback
and is unused when `at` is `player`.

Ported events: switch → timed blue coins, box → coins and the 100-coin star at the
player (see [LEVELS](LEVELS.md#dynamic-events)). The summary is in
`import_report.dynamic_event_entities`. Enemy loot, punch/dive to break boxes,
poles, camera and enemy behaviors remain partial. Having the original collision
does not guarantee that all routes and missions are completable with the
approximate physics. Inspect the records and validate traversal before using a
mission as an evaluation of fidelity to the game.

## Source player responses (1 December 2026)

The importer now turns on the eight optional Mario 64 player responses that the
libsm64 comparisons measured: `ground_response`, `jump_response`,
`long_jump_response`, `backflip_response`, `n64_turnaround_motion`,
`n64_touchdown_stop`, `n64_landing_recovery` and `n64_walking`, with the values
in `tools/sm64_responses.py`. [What each one does](LEVELS.md#dynamic-events) is
described with the level format, and [the measurements](SM64_REFERENCE.md) with
the reference comparisons. The comparison and benchmark tools take the course's
physics without them and state which they turn on.
`--game-body` replaces them with [the game's own Mario](SM64_REFERENCE.md#the-games-own-mario-23-december-2026).

All 77 recorded routes failed once the responses were on, with or without their
bounded feedback, so each was searched again from the spawn. Every new route
finishes without damage or a death, and passes the whole replay corpus. A
mission needs its own star, and the red-coin star also the eight coins; some
earlier routes picked up other stars on the way, which the new ones do not.
Together the new routes take 226,016 controls against 249,085 before. The
100-coin star takes 6% longer: six of its eleven routes need more than the
earlier limit of 7,200 controls, up to 7,881, so its four variants now allow
9,000. The original game times no mission; the limit is this environment's own.

The search used privileged native snapshots, with each earlier route, and later
the new ones, as guides. In the climb to the blue-coin switch the earlier routes
relied on a wall kick chain that the source's walls do not allow, and the way up
found for the Thwomp star replaced it. These routes show that the missions can
be finished; they are neither a learned policy nor the original game's replay.
The Windows GNU build replays all 77 as recorded. The MSVC build needs the
bounded feedback on 2 of them and the Linux GNU build on 23; with it, all pass
on the three.

[Roll into the Cage seed plans](../benchmarks/ttc_n64_random_cage_seed_plans_20261201.json).
[Get a Hand seed plans](../benchmarks/ttc_n64_random_hand_seed_plans_20261201.json).
[Red-coin seed plans](../benchmarks/ttc_n64_random_red_seed_plans_20261201.json).
[Pit and the Pendulums seed plans](../benchmarks/ttc_n64_random_pit_seed_plans_20261201.json).
[Moving Bars seed plans](../benchmarks/ttc_n64_random_bars_seed_plans_20261201.json).
[Thwomp seed plans](../benchmarks/ttc_n64_random_thwomp_seed_plans_20261201.json).
[100-coin seed plans](../benchmarks/ttc_n64_random_hundred_seed_plans_20261201.json).

The sections below record the routes and limits of the earlier physics.

## Source launch parameters and verified traversal (18 November 2026)

The TTC importer reads Mario's launch constants from the local `mario.c`,
checks the ordinary/long-jump gravity and landing-window rules, and records
source hashes. At the default 0.01 m/unit scale, running caps at 9.6 m/s and
ordinary gravity is 36 m/s². N64's triple jump has no run-speed bonus, unlike DS;
its combo window is five source frames after landing. Long jumps multiply
forward speed by 1.5 (cap 48 units/frame) and use half ordinary gravity.
This parameter adapter retains native collision and reference steering/button
release/state rules. It is not a port of the full original Mario controller.

Roll into the Cage with the stopped clock has a saved 3,321-control full-start
sequence, verified in eight of eight seeded native replays:
`examples/sequences/ttc_n64_roll_into_the_cage_stopped.json`. This is searched
reachability evidence. The [current ledger](LEVEL_COMPLETION_PROGRESS.md) now
records fifteen fixed combinations across stopped, slow and fast clocks for
Cage, Get a Hand, Stop Time for Red Coins, The Pit and the Pendulums and Timed
Jumps on Moving Bars. Each also has eight separately planned random-clock seeds.
Six more fixed recordings cover the three fixed-clock Thwomp variants and
the 100-coin objective on all three fixed clocks.
Each fixed recording passes 8/8 full-start replays. The Get a Hand and Stop
Time for Red Coins plans pass raw on both Windows builds. On the local
Linux GNU build, three Get a Hand seeds and seven red-coin seeds require
bounded feedback. Other objectives and settings still need traversal checks.
[Get a Hand seed plans](../benchmarks/ttc_n64_random_hand_seed_plans_20261126.json).
[Red-coin seed plans](../benchmarks/ttc_n64_random_red_seed_plans_20261126.json).
[Fixed-clock Pit replays](../benchmarks/ttc_n64_pit_fixed_clocks_20261126.json).
[Random-clock Pit plans](../benchmarks/ttc_n64_random_pit_seed_plans_20261126.json).
[Fixed-clock Moving Bars replays](../benchmarks/ttc_n64_moving_bars_fixed_clocks_20261126.json).
[Random-clock Moving Bars plans](../benchmarks/ttc_n64_random_bars_seed_plans_20261126.json).
[Slow 100-coin replays](../benchmarks/ttc_n64_hundred_coins_slow_20261126.json).
[Fast 100-coin replays](../benchmarks/ttc_n64_hundred_coins_fast_20261126.json).
[Stopped 100-coin replays](../benchmarks/ttc_n64_hundred_coins_stopped_20261126.json).
[Slow and fast Thwomp routes](../benchmarks/ttc_n64_thwomp_slow_fast_20261126.json).
[Stopped Thwomp route](../benchmarks/ttc_n64_thwomp_stopped_20261126.json).
[Random-clock Thwomp plans](../benchmarks/ttc_n64_random_thwomp_seed_plans_20261126.json).
[Random-clock 100-coin plans](../benchmarks/ttc_n64_random_hundred_seed_plans_20261128.json).

For Roll into the Cage, the seed-0 recording alone finished 0/8 new seeds
(8–15). Feedback using the same trace and a fixed zero wait finished 4/8.
The fixed controls with a wait sweep still finished 0/8. Feedback retries
with different waits recovered the other four seeds. The same preset wait
grid then passed the native acceptance criteria on all eight seeds 16–23,
using 15 attempts from freshly reset environments. Accepted waits were
0–60 controls. This is a bounded restart procedure for one mission.
[Held-out recordings and attempts](../benchmarks/ttc_n64_random_cage_held_out_20261128.json).

The same feedback and wait schedule also passed all eight new seeds
24–31 on The Pit and the Pendulums. Timed Jumps on Moving Bars needed
further planning. A fixed portfolio of eight earlier recordings and
25 waits produced zero accepted courses on seeds 32–39. A single route
projection then guided a new bounded search for seed 24. The resulting
1,880 controls replayed from the entrance with both stars, full health
and no deaths. [Cross-mission transfer results](../benchmarks/ttc_n64_transfer_variants_20261128.json).

The first guided sweep could reach the goal with one star. Preserving the
recording's two mandatory collection events raised verified completion from
1/8 to 4/8 on seeds 24–31 using the same seed-0 recording. The seed-27 route
now collects both stars in 2,185 controls. Every accepted sequence was
replayed from the target seed's native entrance.
[Required-event planner](LEVEL_COMPLETION_PROGRESS.md#projected-routes-and-seeded-random-clock-planning).

The remaining three seeds with the same early missed landing (25, 30
and 31) passed after a 15-control wait on an earlier grounded state and
a new guided search. Seed 28 passed using feedback on the original
recording with a 15-control wait at the entrance. Across the procedures,
all eight seeds 24–31 have a fresh full-start replay with both stars,
full health and zero deaths. Coverage is limited to this tested cohort.
[Per-seed verification](../benchmarks/ttc_n64_transfer_variants_20261128.json).

```powershell
python tools/evaluate_replay_start_delays.py --sequence examples/sequences/ttc_n64_roll_into_the_cage_random_seed0.json --library target/release/mario_rl.dll --seeds 16 17 18 19 20 21 22 23 --delays 0 15 30 60 90 120 150 180 240 300 360 --output runs/ttc_cage_start_delays.json
```

The simulator's random-clock Moving Bars routes collect the optional Pit star
before the terminal Moving Bars star. In Stomp on the Thwomp the imported
Thwomp is a stationary reference enemy. The fixed-clock routes reach the star
using wall kicks and the upper catwalk. All eight random-clock Thwomp plans
reach the same ledge by riding the upper clock hand. The random 100-coin
setting has eight seed-specific routes under the 7,200-control limit, some with
little time to spare.
