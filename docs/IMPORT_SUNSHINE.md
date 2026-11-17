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

The courses use the `sunshine` physics profile: the framework's ground controller with Sunshine's gravity, plus FLUDD on the fifth action ([LEVELS](LEVELS.md#fludd)). Sunshine's own controller (wall slides, the dive and swim states, the exact jump and run curves) is **not** ported.

**Which courses have FLUDD.** A course counts as having FLUDD when its `scene.bin` contains FLUDD-only objects (`WaterRecoverObj`, `NozzleBox`, `TurboNozzleDoor`, `MapObjWaterSpray`, `WaterHitHideObj`, `WaterHitPictureHideObj`). That gives four courses with it and sixteen without (Mario without FLUDD: the button does nothing):

| Course | FLUDD | Nozzle and why |
| --- | --- | --- |
| `bia_ex1` | yes | hover (default; only `WaterRecoverObj`: 7 refills) |
| `coro_ex6` | yes | rocket (`NozzleBox` item `rocket_nozzle_item`; 24 refills) |
| `dolpic_ex0` | yes | turbo (`TurboNozzleDoor`; the boxes hold the normal and back nozzles) |
| `rico_ex1` | yes | hover (default; `WaterHitHideObj`) |
| the other 16 | no | no FLUDD-only object |

`WaterRecoverObj` objects become `refills` (1.5 m radius, an assumption). The nozzle choice is an inference from those objects, not a decoded game setting, and one nozzle per course is modeled: nozzle boxes that give other nozzles are not.

**What the disc offers.** `data/params.szs` holds the game's own parameter tables (`mario/run.prm`, `jump.prm`, `swim.prm`, `hhover.prm`, `watergun.prm` and the `watergun/nozzle*.prm` files, for example run `mMaxSpeed` 32, swim `mGravity` 0.05, rocket `mAmountMax` 2100 and `mDecRate` 35), with the parameter names stored inline. They are **not** used by the simulator: the units and the way the game's controller applies them are not verified here, and the FLUDD rates in [LEVELS](LEVELS.md#fludd) are gameplay-based approximations. They are the obvious source for a calibrated port.

## Limits

enemies, moving blocks (elevators, rails, rotation), wind, the
camera and Sunshine's Mario physics are **not** simulated; moving objects stay in
their initial pose (`movement_not_ported` in the report). Classes without their
own collision are listed in `import_report.unmapped_actor_counts`. The physics
profile is the framework's (`mario64`). The tests confirm that the start of every
variant of the 20 scenes lands on the original collision; this does not prove
that the Shine is reachable with the approximate physics.
