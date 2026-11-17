# Super Mario Sunshine secret courses

The importer reads **your** copy of the game (GCM ISO or Dolphin RVZ; tested with
the European edition as RVZ), without modifying it, and produces one level per
secret scene. There is no DolphinTool: `tools/gc_image.py` reads RVZ (zstd) and
the GCM file system directly; "junk" regions that Dolphin regenerates from a PRNG
come back as zeros, since they only occur outside file data. RVZ needs
`pip install zstandard`.

```powershell
python tools/gc_image.py "roms/Super Mario Sunshine (...).rvz" --list scene
python tools/import_sunshine.py --image "roms/Super Mario Sunshine (...).rvz" --all-secret --output-dir levels --force
python tools/import_sunshine.py --image IMAGE --scene dolpic_ex0 --output levels/sms_dolpic_ex0_original.json
```

`tools/import_roms.py` also detects the image and produces the 20 levels.

## Rails, lifts, enemies and 1-ups

`scene.ral` (the rail file of each scene) is parsed by `parse_rails`: 12-byte table entries (node count, name offset, data offset) and 0x44-byte nodes with three s16 coordinates, a flags word at 0x8 and the node speed `mSpeed` at 0x12 (`TRailNode` in the [Sunshine decompilation](https://github.com/doldecomp/sms)). `NormalLift`, `RailBlockB` and `RailBlockR` objects name their rail right after their key; their collision comes from the map-object tables (`tools/data/sms_mapobj_collisions.json`, extracted from the decompilation's `MapObjInit.cpp`, because e.g. `NormalLift` uses `NormalBlock.col` and the rail blocks `AllPurposeBoard.col`). They move back and forth along the rail (`ping_pong` path) at the speed of the first node that sets one (`mSpeed`, hundredths of a unit per frame) or at the class default (1 unit per frame for lifts, 2 for rail blocks), converted with 0.3 m/s per unit like the Mario parameters. The rail flags (stops, falling), the lifts' state machines and the rotating blocks are **not** ported. 45 lifts and blocks move across the 20 courses.

`HamuKuri`, `HaneHamuKuri` and `HaneHamuKuri2` (Strollin' Stu) become stationary stompable markers and `Mushroom1up` objects become `one_up` collectibles. Other enemies (fish, the Piantas' pets, Pokeys...), the lamp traps, rolling blocks and other moving objects are listed in `import_report.unmapped_actor_counts`.

## Scenes

The secret courses are the 20 `*_ex*.szs` scenes (Yaz0 + RARC): `bia_ex1`,
`coro_ex0/1/2/4/5/6`, `dolpic_ex0…4`, `mam_ex0/1`, `mare_ex0`, `monte_ex0`,
`rico_ex0/1`, `sirena_ex0/1`. Each produces `levels/sms_<scene>_original.json`.
The prefix suggests the world of origin (`bia`, `coro`, `dolpic`, `mam`, `mare`,
`monte`, `rico`, `sirena`); that association comes only from the scene name and
was not verified, and the English mission names are not assigned, since the disc
only stores the codes.

## Formats read

- **`map/map.col`**: the header is `vertices, offset, groups, offset`; each group
  (24 bytes) has a `u16` type, a `u16` count and the offsets of the indices
  (3 × `u16` per triangle). The types follow `BGTypeBits` from the [Sunshine decomp](https://github.com/doldecomp/sms/blob/main/include/Map/MapData.hpp): water (0x100–0x103) becomes a `water` volume instead of collision (see below), and the types only Mario passes through (0x400, 0x201, 0x203) do **not** become collision; 0x800/0x801 become `SURFACE_DEATH_PLANE`; the rest become `SMS_BG_0xNNNN`, with no effect.
- **`map/scene.bin`** (JDrama): nodes are located through the header (size, hash, class name, hash, name). Objects have position, rotation (degrees), scale, label and model key.
- **`mapobj/*.col`**: objects with their own collision (blocks, platforms) are instantiated at the placement pose with the scale applied. The scale is 0.01 m per unit.

## Ported rules

| Source | Representation |
| --- | --- |
| `Mario` | `spawn` (position + 0.55 m, yaw = Y rotation) |
| `Coin` / `CoinRed` (value 2) | `coin` / `red_coin` |
| `CoinBlue` | `blue_coin` with its own counter; does **not** count toward the 100-coin Shine ([wiki](https://www.mariowiki.com/Blue_Coin)) |
| `RedCoinSwitch` | `switches` (ground pound): the red coins stay dormant and appear when activated, with a lifetime from the first `u32` after the model key. The raw values on the disc are 720, 1080 and 1440; they match exactly the 1:00, 1:30 and 2:00 limits that the [wiki](https://www.mariowiki.com/Red_Coin) lists for the secret red-coin courses, so they are read as **12 units per second** (`lifetime_steps = value × 30 / 12`). This calibration is an inference from the wiki, not read from game code; the switch also records `timer_raw` and `timer_seconds`. The wiki confirms the switch, the timer and the 8 coins |
| `Shine` | one variant per object name: `main` (ordinary/event Shine), `red_coins` (`赤コイン用`, requires all red coins) and `hundred_coins` (`１００枚コイン用`, requires 100 coins). The 100-coin Shine is omitted when the scene offers fewer than 100 coins |

Variants generated for the tested European image (a Shine of the same type repeated in a scene gets the suffix `_2`):

| Scene | Variants |
| --- | --- |
| `bia_ex1`, `dolpic_ex1` | `main` |
| `coro_ex0/1/2/4/5`, `mam_ex0`, `monte_ex0`, `rico_ex1`, `sirena_ex0/1` | `main`, `red_coins` |
| `dolpic_ex0` | `red_coins`, `hundred_coins` |
| `dolpic_ex2/4`, `mare_ex0` | `red_coins` |
| `rico_ex0` | `main`, `main_2` |
| `coro_ex6`, `dolpic_ex3`, `mam_ex1` | `collect` (no usable Shine: `coro_ex6` places none; in `dolpic_ex3` and `mam_ex1` the placed red-coin and 100-coin Shines are omitted because the scene has too few coins) |

Scenes with no usable `Shine` (for example `coro_ex6`, a blue-coin course) get the
`collect` variant, with no goal: the Shine of that kind appears through game code
that is not imported.

## Water

Five secret courses have water surfaces in their collision (`coro_ex6`, `dolpic_ex0`, `dolpic_ex4`, `mare_ex0` and `rico_ex0`). Their triangles become a `water` body of the level (40 m deep, an assumption: the game gives only the surface), so the character floats, sinks gently and can swim and stroke upwards ([LEVELS](LEVELS.md#water)). Scenes that start above the water (`mare_ex0`) settle by falling into it. There is no air meter, drowning, currents or FLUDD.

## Movement and FLUDD

The courses use the `sunshine` physics profile, calibrated against the game's own parameter tables. `data/params.szs` on the disc holds them as `.prm` files with the parameter names stored inline; `tools/sms_params.py` reads them (`python tools/sms_params.py IMAGE mario/run.prm`), and the importer copies the main tables into each level's `provenance.movement_parameters` and checks that the constants the simulator uses match the disc (`mismatches`, empty on the tested European disc: 23 of 23).

**What is taken from the game** (parameter and formula from the decompilation, [doldecomp/sms](https://github.com/doldecomp/sms): `MarioRun.cpp`, `MarioPhysics.cpp`, `MarioMove.cpp`, `MarioSwim.cpp`, `MarioJump.cpp`):

| Part | Rule in the simulator | Source |
| --- | --- | --- |
| Running | target speed `32 · stick²`; below it `v += 1.1 − 0.023256·v`, above it `v −= 5` (then held at the target instead of oscillating); cap 80 | `run.prm` `mMaxSpeed`, `mAddBase`, `mAddVelDiv`, `mDecBrake`; `newmario.prm` `mRunningMax`; `doRunning()` |
| Gravity and falling | 1.0 unit per update², terminal speed 75 | `jump.prm` `mGravity`; `fallProcess()` |
| Jumps | first `0.25·v + 42`, second `0.25·v + 52`, triple `0.15·v + 75` (needs run speed 25); horizontal speed ×0.8, ×0.8, ×1 | `setStatusToJumping()`; `jump.prm` `mSecJumpForce`, `mUltraJumpForce`, `mTriJumpEnableSp` and the multipliers |
| Swimming | forward `v = (v + 0.3·32·stick²/32)·0.97`; vertical: gravity 0.05, buoyancy `clamp(depth/80)·2.0` (still) or `·1.8` (moving), brake 0.6, then the jump gravity; the feet stay at least 0.8 m below the surface; holding jump adds 8 per update, crouching subtracts 8 | `swim.prm`; `doSwimming()`, `swimMain()` |
| Hover | the target is 2.3 m above where the hover started (`mHHoverHeight` 230); `vy = 0.02·(target − y)`; forward speed ×0.985 per update plus stick steering; entry kick 10 | `watergun.prm`, `hhover.prm`, `diving.prm`; `rocketing()`, `setStatusToJumping()` |
| Turbo | forward speed pinned to 80 while it sprays | `mario.prm` `mDashMax`; `running()` |

**The unit conversion is an inference.** The tables are in game units per Mario update. The integrator moves a quarter of the velocity per call, and the decompilation does not say how often it is called. Assuming 120 calls per second (4 per 30 Hz frame) gives 0.3 m/s per unit; the results then fit the game's feel (running at 9.6 m/s, a standing jump of 2.2 m under 36 m/s², with the 36 coming from the same conversion), and the earlier hand-tuned constants were close to them. If the real rate is different, all speeds and accelerations scale; `provenance.movement_parameters.units_to_m_s` records the assumption.

**Not taken from the game.** The FLUDD water economy (how long hover, rocket and turbo last on a tank, the rocket's launch speed and cost, the refill rates): the decompilation shows the tank and rates are set by nozzle tables whose semantics (`mAmountMax`, `mDecRate`, the spray pressure) were not resolved, so those rates are gameplay-based approximations. Also approximated: the water-entry depth (`mSwimDepth`), the jump-chain window, and the dive, wall slide and swim strokes' timing. Not ported: the nozzle spray, the water-gun aiming, drowning (the air meter has no code in the decompilation read here) and Sunshine's other states.

**Which courses have FLUDD.** A course counts as having FLUDD when its `scene.bin` contains FLUDD-only objects (`WaterRecoverObj`, `NozzleBox`, `TurboNozzleDoor`, `MapObjWaterSpray`, `WaterHitHideObj`, `WaterHitPictureHideObj`). That gives four courses with it and sixteen without (Mario without FLUDD: the button does nothing):

| Course | FLUDD | Nozzle and why |
| --- | --- | --- |
| `bia_ex1` | yes | hover (default; only `WaterRecoverObj`: 7 refills) |
| `coro_ex6` | yes | rocket (`NozzleBox` item `rocket_nozzle_item`; 24 refills) |
| `dolpic_ex0` | yes | turbo (`TurboNozzleDoor`; the boxes hold the normal and back nozzles) |
| `rico_ex1` | yes | hover (default; `WaterHitHideObj`) |
| the other 16 | no | no FLUDD-only object |

`WaterRecoverObj` objects become `refills` (1.5 m radius, an assumption). The nozzle choice is an inference from those objects, not a decoded game setting, and one nozzle per course is modeled: nozzle boxes that give other nozzles are not.

## Limits

enemies, moving blocks (elevators, rails, rotation), wind, the
camera and Sunshine's Mario physics are **not** simulated; moving objects stay in
their initial pose (`movement_not_ported` in the report). Classes without their
own collision are listed in `import_report.unmapped_actor_counts`. The physics
profile is the framework's (`mario64`). The tests confirm that the start of every
variant of the 20 scenes lands on the original collision; this does not prove
that the Shine is reachable with the approximate physics.
