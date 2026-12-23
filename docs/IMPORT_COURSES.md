# The other Super Mario 64 courses

`tools/import_sm64_courses.py` imports 20 courses of the N64 game from a local [n64decomp/sm64](https://github.com/n64decomp/sm64) checkout as `levels/sm64_<course>_static.json`: Bob-omb Battlefield, Whomp's Fortress, Jolly Roger Bay, Cool, Cool Mountain, Big Boo's Haunt, Hazy Maze Cave, Lethal Lava Land, Shifting Sand Land, Dire, Dire Docks, Snowman's Land, Wet-Dry World, Tall Tall Mountain, Tiny-Huge Island, Secret Aquarium, Bowser in the Dark World / Fire Sea / Sky, Wing Mario over the Rainbow, Vanish Cap under the Moat and Cavern of the Metal Cap (area 1 of each, US version).

```powershell
python tools/import_sm64_courses.py --source local_assets/sm64_source --output-dir levels --force
```

The checkout needs `levels/<course>/script.c`, `levels/<course>/areas/<n>/{collision,macro}.inc.c`, the object collisions (`levels/*/*/collision.inc.c`, `actors/*/collision.inc.c`), the trajectories (`levels/*/areas/*/trajectory.inc.c`, `levels/*/trajectory.inc.c`) and `src/game/behaviors`; `git sparse-checkout add '/levels/*/areas/*/collision.inc.c' '/levels/*/areas/*/macro.inc.c' '/levels/*/script.c' '/levels/*/*/collision.inc.c' '/levels/*/areas/*/trajectory.inc.c' '/levels/*/trajectory.inc.c' '/actors/*/collision.inc.c' '/src/game/behaviors/'` fetches them (on Git Bash set `MSYS_NO_PATHCONV=1`). `tools/import_roms.py` runs the importer when those files are present.

## What a file contains

The output of `import_sm64.py` ([IMPORT](IMPORT.md)) plus the generic object layer `tools/import_sm64_objects.py`:

- the collision triangles with their surface labels (slippery, icy, quicksand and wind labels now act, see [LEVELS](LEVELS.md#surface-labels)), the star, yellow-coin and red-coin placements, the Mario start;
- **water**: every `COL_WATER_BOX` with an id below 10 becomes a `water` body (the box has no bottom in the game; the depth is the distance to the lowest collision vertex, at most 250 m). The toxic haze and mist boxes of Hazy Maze Cave are reported, not simulated;
- **moving platforms** from the generic behaviors, with collision models and trajectories read from the behavior tables: `bhvPlatformOnTrack` (carpets, ski lifts, checkered and grate platforms, triggered by standing on them, falling or resetting at the end), `bhvOctagonalPlatformRotating`, `bhvSlidingPlatform2` (vertical and horizontal) and `bhvSeesawPlatform` (tilting);
- **poles**, **flamethrowers** (`flame_jet`), **recovery hearts**, **coin formations** (lines and rings, ground-projected on the static collision) and the **blue-coin switch** with its hidden coins;
- **enemy markers**: the Bob-ombs and Goombas of the static import plus Scuttlebugs, Spindrifts, Snufits, Mr. I, Swoops, Fly Guys, Chuckyas, Lakitus, Bullies, amps, fire spitters and others as stationary stompable markers (`kind: "goomba"`, with the original preset in `source`). Their behavior and AI are **not** simulated;
- **1-up mushrooms** as `one_up` collectibles (the count is `one_ups` in the snapshot; lives do not exist).

Each star is one variant (`star_01`, ...) whose goal it is. Only the stars the course script places as `bhvStar` or red-coin stars are imported; stars that come from bosses, boxes, cannons or other objects are in the report as unsupported, which is why some courses show fewer than six (the Bowser courses, Dire, Dire Docks and Tiny-Huge Island show none). `metadata.import_report.generic_objects` counts what was added.

## Inside the volcano of Lethal Lava Land (4 December 2026)

`tools/import_sm64_lll.py` writes `levels/sm64_lll_volcano_original.json`, area 2
of Lethal Lava Land, with the acts 5 and 6 as the variants `star_05`
("Hot-Foot-It into the Volcano") and `star_06` ("Elevator Tour in the Volcano").
Mario starts in the air where the warp into the volcano drops him.

    python tools/import_sm64_lll.py --source local_assets/sm64_source --force

On top of the course importers' collision, stars, coins, six poles and heart it
reads from the decompiled behaviors the two checkerboard platforms (drawn twice
as tall; they turn and roll along their tracks, fall at the end and start over),
the falling wall, the rotating block with its two rows of fire, the three
flamethrowers with their slower flames, and the lava
([rules](LEVELS.md#super-mario-64-lava-and-actors)).

The [static lava comparison](../benchmarks/n64_volcano_lava_20261204.json)
uses neutral controls over the lava and aligns each of the first two flights
at lift-off. Both backends rise 11.448 m and return to the floor 54 controls
after lift-off. The largest airborne height difference is 0.014 mm.
Four 24-control steering trials after lift-off cover full and half forward
stick, sideways and diagonal. Their largest horizontal difference is 4.3 mm.
The libsm64 spawn animation delays the first launch by 16 controls. At contact
libsm64 already reports the next launch velocity. It drains health across
multiple controls, while the simulator applies three wedges at launch.

    python tools/compare_sm64_lava.py --output runs/volcano_lava_local.json

The comparison uses a local N64 ROM, a libsm64 build and the native simulator
library. Use `--rom`, `--reference-library` and `--native-library` to select
specific files.

On 5 December 2026:

- **Full-start routes for both stars** were searched and verified 8/8 open-loop
  on Windows GNU and 8/8 with zero adjusted controls on Windows MSVC, with full
  health (8/8) and zero deaths
  ([report](../benchmarks/sm64_lll_volcano_routes_20261205.json)):
  `star_05` ("Hot-Foot-It into the Volcano", `examples/sequences/sm64_lll_volcano_star_05.json`,
  1,175 controls, climbing all four poles `lll_pole_096..099`) and `star_06`
  ("Elevator Tour in the Volcano", `examples/sequences/sm64_lll_volcano_star_06.json`,
  1,266 controls, riding both checkerboard elevators `lll_platformontrack_107`
  and `108`, climbing `lll_pole_100..101` and crossing the rotating fire-bar
  block).
- **Lava wall boost (`lava_boost_on_wall`)** was compared against `libsm64` on a
  vertical `SURFACE_BURNING` wall at `z = 3.0 m` across `idle_after`,
  `away_after` and `into_after` steering
  ([comparison](../benchmarks/n64_volcano_lava_wall_20261205.json),
  [tool](../tools/compare_sm64_wind_and_lava_wall.py)). Fixing `f32` `0.3`-step
  accumulation at the 32 units/frame (`9.6 m/s`) brake threshold in
  `src/sim/lava_boost.rs` reduced the maximum 3D airborne error to 0.000013 m
  (13 µm) over all 45 paired airborne controls in all three cases. Both backends
  end with 5/8 health; `libsm64` drains `hurtCounter = 12` at `0x40` raw health
  per control over 12 controls while the simulator deducts 3 wedges at launch.
- **Optional volcano enemies (`--enemies`)** were added to `tools/import_sm64_lll.py`
  and `src/sim/sm64_enemies.rs`, importing the two `bhvSmallBully` actors
  (patrol, chase, back-up, knockback without Mario health loss and lava death;
  coin drop omitted) and two `bhvBouncingFireball` spawners (wake radius,
  deterministic cooldown, tangible bouncing flame with 0.70 restitution and
  reference flame damage). The option is disabled by default so
  `levels/sm64_lll_volcano_original.json` and both star routes remain unchanged.

Mario catching fire (`ACT_BURNING_*`), bully coin drops, multi-frame
`hurtCounter` draining, the warp from outside, very slippery slope sliding,
full-course comparison with active actors, and routes with `--enemies` enabled
remain open.

## Source player physics (1 December 2026)

The 20 courses here, the three N64 slides and both Rainbow Ride files now ship
with the player figures that the importers read from the source checkout, its
gravity of 36 m/s² (they had 25 m/s² and the simulator's default player) and the
eight [source player responses](IMPORT_SM64_DYNAMIC.md#source-player-responses-1-december-2026)
that Tick Tock Clock already had. `sm64_rainbow_ride_static.json` comes from the
generic importer, which adds them with `--source-player`.
With `--game-body` the importers write [the game's own Mario](SM64_REFERENCE.md#the-games-own-mario-23-december-2026)
instead of these responses. No committed course uses it yet.
`ttc_sm64_static.json`, the base of the comparison tools, and the authored
courses keep their physics.

`tools/compare_sm64_courses.py` measures how long the simulator stays with
libsm64 on each of these 25 files: 40 seeded sets of 450 controls from the start,
on collision only, with water removed, seesaws held still, the surface force
parameter kept and the slides marked as slide terrain on the original side.
Dire, Dire Docks starts on the floor, as its entrance is 77 m up in the water.

| Controls followed, of 450,000 | Default player | As shipped |
| --- | ---: | ---: |
| Within 0.1 m | 10,420 | 131,748 |
| Within 0.5 m | 14,634 | 143,179 |
| Within 2 m | 30,805 | 180,001 |

At 0.5 m, 24 of the 25 files are followed longer with all 40 sets. Snowman's
Land is the exception: 21 sets last longer and 19 shorter, and its total still
doubles. The three slides and Snowman's Land gain least, 2.0 to 2.2 times.
[Per-course figures](../benchmarks/n64_courses_physics_20261201.json).

This is a measure of the player on the collision near each start. It is not a
measure of a whole course: the other side has no water, objects or warps, and
most runs still part from the original within a few seconds. Known gaps:

- **Ice and slippery floors, flat:** since 2 December 2026 the ported walk knows the
  source's floor classes (`mario_get_floor_class`). A release brakes at 0.7 or 0.2
  times the default step, and a walk on a very slippery floor starts with no
  speed. On flat pads of slippery, very slippery and ice floors, walking, turning
  and a running jump match libsm64 exactly over 100 controls (they were up to 12 m
  off). Snowman's Land is followed 3.1 times longer (1670 to 5139 controls of
  the 40 sets, all 40 now longer); the other ice courses move by 1% or less.
  Slipping down slopes, and the slide terrain's own movement, are not ported.
- **Quicksand:** the walk does not run on quicksand that slows. Without that
  rule, a flat pad drifted up to 11 m from the original, and with it up to 5 m.
  Still shallow quicksand no longer slows, as in the source, and then walking on
  it matches the pad exactly. The sinking depth is not ported. The seeded runs
  above did not reach sand, so only the pads measure this.
- **Wind:** on the ground, wind follows the source for the ported walk since 2
  December 2026: a standing Mario is pushed 3.2 plus the frame counter mod 4
  units/frame, a walker by half its speed times the cosine to the wind, and none
  of it is speed he keeps. On 5 December 2026 airborne `check_horizontal_wind`
  (`mario_actions_airborne.c:149-184`) was also ported for `n64_walking`
  (`src/sim/sensors.rs::floor_wind` and `src/sim.rs`, fast-gated by
  `CompiledLevel::has_wind`): jumping off horizontal wind preserves pre-jump
  horizontal velocity, each airborne control adds 1.2 units/frame (0.36 m/s)
  along `pushAngle` up to 48 units/frame (14.4 m/s) while skipping ordinary air
  steering, and touchdown projects `min(speed, 32)` onto `forwardVel`. On
  `SURFACE_HORIZONTAL_WIND@64`, `walk_and_stop` and `walk_and_turn` stay within
  0.31 m over 100/100 controls, and `running_jump` drops from 4.82 m (32/90
  controls within 0.5 m) to 0.47 m (90/90 controls within 0.5 m)
  ([comparison](../benchmarks/n64_horizontal_wind_20261205.json)). Water and
  swimming remain as before.
- None of these courses has recorded routes. Whether each star can still be
  collected is not established; [REACHABILITY](REACHABILITY.md) has the
  search results.

The new physics costs speed: the median file runs 32% fewer steps per second on
one core, and the range is from no change to 42% fewer.
[Measurement](BENCHMARKS.md#n64-courses-with-the-source-player-physics-on-1-december-2026).
A speed pass later that day changed no result and brought the median file to 0.97
times its speed before the new physics, from 0.77 to 1.08.
[Speed pass](BENCHMARKS.md#collision-tree-and-nearby-shape-lists-on-1-december-2026).

## What is not simulated

Everything in each file's `metadata.import_report.unsupported_records`: the course-specific objects (Whomp's Fortress platforms and elevators, the Bowser machinery, rotating cubes, doors, warps, switches other than the blue-coin one, cannons, signposts, breakable boxes, cap boxes, Monty Moles, Boos and the other enemies' real behavior), the toxic haze, lava volumes that are not surface labels, vertical wind and flowing water, camera and warps. Complete original missions are not implemented for all courses; [REACHABILITY](REACHABILITY.md) says which stars a search could and could not reach. The Rainbow Ride, Tick Tock Clock and slide courses have richer importers ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md), [IMPORT_SM64_DYNAMIC](IMPORT_SM64_DYNAMIC.md), [IMPORT_SLIDES](IMPORT_SLIDES.md)). The Tower of the Wing Cap is left out because its Mario start is not over any collision triangle (its floor is made of special surfaces).

## Verification

`tests/retail_levels.rs` loads every `sm64_*_static.json` and checks that the character settles on the imported collision from the Mario start; `tests/test_import_sm64_courses.py` and `tests/test_import_sm64_objects.py` check the importers (water boxes, behavior tables, the force parameter of wind and moving sand, and two real courses when the checkout is present).

### N64 `hurtCounter`, `ACT_BURNING_*`, and slope sliding (5 December 2026)

Three opt-in `PlayerPhysics` flags (all default `false` so existing replays remain unchanged) implement additional SM64 player rules from `local_assets/sm64_source`:

- `n64_hurt_counter`: tracks SM64 raw health (`0x880` = 8 wedges) and `hurtCounter` (`+= 12` on lava burn, draining `0x40` raw health per 30 Hz control over 12 controls while syncing upward healing from coins/hearts). Compared against `libsm64` on a vertical `SURFACE_BURNING` wall ([comparison](../benchmarks/n64_slopes_and_hurt_20261205.json), [script](../tools/compare_sm64_slopes_and_hurt.py)), the aligned 16-control window matches with **0/16** raw-health mismatches (`2112 -> 1408`) and **0/16** health-wedge mismatches.
- `n64_flame_burn`: ports `ACT_BURNING_JUMP` (`vel_y = 9.45 m/s`, `forwardVel = 2.4 m/s`), `ACT_BURNING_FALL`, and `ACT_BURNING_GROUND` (`timer += 2` until `> 160`, speed `[2.4, 14.4]` approaching `9.6 m/s`, turn rate `0x600`, `-10` raw health/control, jump back to `ACT_BURNING_JUMP`, water extinguishes) for fire bars, flame jets, and bouncing fireballs (`src/sim/lava_boost.rs`, `src/sim/sm64_enemies.rs`, tested in `tests/lll_volcano.rs`).
- `n64_slope_sliding`: ports `mario_floor_is_slippery` (`cos(10°/20°/38°/1°)`) and `update_sliding` / `update_sliding_angle` (`src/sim/n64_slope.rs`). Against `libsm64` on a 15° ramp ([comparison](../benchmarks/n64_slopes_and_hurt_20261205.json)), `SURFACE_DEFAULT` remains planted (`0.0331 m` vs `0.0100 m` over 55 controls), and `SURFACE_VERY_SLIPPERY` slides `9.4356 m` vs `9.4447 m` across 30 aligned controls after `libsm64`'s 16-frame spawn animation (`max_downhill_diff_m = 0.0091 m`).

With LLL Volcano `--enemies` active, `SmallBully` lava death now spawns a collectible `bhvMovingYellowCoin` (`bully_spawn_coin` from `bully.inc.c`/`moving_coin.inc.c`, giving +1 coin and +1 health, tested in `tests/lll_volcano.rs`). Full-start routes with `--enemies` enabled are now verified **8/8 seeds** (full health 8/8, 0 deaths) for both `star_05` (1,151 controls, `examples/sequences/sm64_lll_volcano_star_05_enemies.json`) and `star_06` (1,266 controls, `examples/sequences/sm64_lll_volcano_star_06.json`), recorded in [sm64_lll_volcano_enemies_routes_20261205.json](../benchmarks/sm64_lll_volcano_enemies_routes_20261205.json). Whole-course moving-actor comparison against the original game remains open.
