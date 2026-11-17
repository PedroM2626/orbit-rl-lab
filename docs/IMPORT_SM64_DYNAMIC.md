# Tick Tock Clock: original collision and reference motion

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
script, plus a reference star for 100 coins. There are three conditional copies per
clock for each position: 175 meshes and 24 variants in the complete file. Only the
meshes of the chosen variant take part in the compiled environment. The copies
allow different rates per mechanism on the fast clock, without depending on a
single global time factor.

The small / large 2D gears are purely visual: their collision files are empty and
the behavior only loads collision for the hand. The importer records these
omissions, without fabricating surfaces for them.

## What is approximated

All the motion adapters are marked `reference_approximation` in
`motion_reference`. This distinguishes the collision data from the state machines
that are not executed.

| Mechanism | Reference used |
| --- | --- |
| Rotating cube / prism | Average continuous spin on the local roll axis; the intervals, the dive and the stepwise rotations are approximated |
| Pendulum | Sinusoidal angular oscillation, original initial amplitude and a period approximated from the original acceleration |
| Conveyor | Still mesh and constant `surface_velocity`: 1.26 m/s slow, 2.52 m/s fast, zero stopped, oriented by the yaw |
| Bar that comes out of the wall | Uniform rail between the origin and the 250-unit advance; retraction, acceleration, overshoot and delays are approximated |
| Hexagon / triangle | Yaw rotation with 200 / 400 angular units per frame slow / fast |
| Pit block | A 330-unit rail, with an average period including the wait times; the stopped clock starts at the top |
| Elevator | Rail between the origin and the peak defined by the macro parameter, at 6 / 10 units per frame |
| Hand | Average clockwise rotation; the increments and the yaw approach are preserved as reference parameters |
| Spinner | Pitch rotation with 200 / 600 angular units per frame slow / fast |

The angular conversions use 65,536 units per turn and the game's reference of 30
frames per second. The agent's physics remains the framework's physics. Contact,
transport by platforms and conveyors use the Rust simulator, without running the
SM64 behaviors.

## Clocks and missions

By default, each mission of the static importer gets `*_slow`, `*_fast` and
`*_stopped` variants. `--clock slow`, `--clock fast` or `--clock stopped`
generates only the requested setting. The meshes use `variants` masks and the
stars keep their existing IDs / requirements. The default variant is the static
document's default mission on the first requested clock.

There is no variant that claims to run `TTC_SPEED_RANDOM`: the synchronized RNG,
random delays and reversals of the original state machines were not ported. These
absences appear in `metadata.import_report`.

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
