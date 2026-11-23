# External human routes

Historical training results retain their recorded code and hardware context. Selected Sweet Sweet checkpoints were reevaluated on the replacement computer; [current evaluations](LEARNER_COMPARISON.md#historical-checkpoint-reevaluation) record that separate evidence and its limits. Current implementation/course evidence: [STATUS](STATUS.md) and [completion ledger](LEVEL_COMPLETION_PROGRESS.md); performance: [BENCHMARKS](BENCHMARKS.md). Historical imitation remains outside the current pure-RL plan.

The author's emulator projects ([`mario64ds-rl`](https://github.com/PedroM2626/mario64ds-rl) and
[`smg-rl`](https://github.com/PedroM2626/smg-rl)) keep human routes: ordered `[x, y, z]` points of the
character's feet in game units, read from emulator RAM. They are useful here for two things.

## 1. Validating the imported levels

`tools/check_route.py` places a route on a level's collision and reports, for every point, how far it is
above the nearest floor (meshes at their initial pose, scale 0.01 m per game unit, no axis swap):

```powershell
python tools/check_route.py --level levels/ttc_ds_original.json --route ttc_human_v1.json
```

Results on the routes available when this was written (one recorded playthrough each; a point is "on
floor" when it is between 0.6 m below and 1.2 m above a triangle that contains it horizontally):

| Route | Level | Points | Under a triangle | On floor | Median distance to floor |
| --- | --- | ---: | ---: | ---: | --- |
| `ttc_human_v1.json` (DS Tick Tock Clock, `ds8`) | `ttc_ds_original.json` | 371 | 371 | 246 | 0.06 m |
| `smg1-human-landing-v2.json` (Sweet Sweet) | `sweet_sweet_original.json` | 47 | 37 | 37 | â‰ˆ 0 |
| `smg2-spinning-human-full-candidate-v1.json` | `twisty_trials_original.json` | 61 | 61 | 43 | 0.48 m |
| `smg2-double-time-human-full-candidate-v1.json` | `twisty_trials_original.json` | 109 | 109 | 59 | 0.66 m |
| `smg1-center-projection-v1.json` | `center_of_the_universe_original.json` | 274 | 230 | 84 | 1.97 m |

What this establishes:

- **The checked routes support the imported coordinates, scale and axes.** This is limited evidence, not validation of every triangle or actor. The DS start (1470, âˆ’4710, 128)
  is the original entrance column; its other points sit on the imported floor with a median offset of
  6 cm, and every point is under some triangle. Sweet Sweet points that fall on geometry sit on it
  exactly. The Twisty Trials points match the initial pose of the rotating platforms only partly, as
  expected.
- **The Center route is not a clean test.** It runs over small planets where gravity is radial, so
  "the floor below along âˆ’Y" is the wrong question there.
- Points that miss are mostly on moving parts at other times than the initial pose, or in the air.
- **The DS yaw convention is supported by the route's heading.** Comparing the mechanism meshes with the route cannot decide it (flipping the sign changes the count by 2 of 371), but the route's direction can: after 3, 6 and 10 points the walk heads along `(sin yaw, cos yaw)` of the entrance yaw (âˆ’140Â°) with cosines of 0.99, 1.00 and 1.00, against 0.07, 0.16 and 0.12 for the mirrored sign. `tools/check_route.py --level ... --route ... --entrance-yaw -140` prints this. It assumes the player starts out walking forward and rests on one recorded run.

## 2. Using a route as waypoints

`tools/import_routes.py` writes a **new** level file with the route added as ordered waypoints (the
source level is never changed):

```powershell
python tools/import_routes.py --level levels/sweet_sweet_original.json --route smg1-human-landing-v2.json `
    --anchor-every 8 --output levels/sweet_sweet_human_route.json
python tools/import_routes.py --level levels/ttc_ds_original.json --route ttc_human_v1.json `
    --variant star_1_slow --anchor-every 20 --output levels/ttc_ds_human_route.json
```

Waypoint centers are one body radius (0.45 m) above the recorded feet, the radius is 1 m, yaw points to
the next point, and every `--anchor-every`-th waypoint is marked `spawn: true` so a variant can start
there with `spawn_waypoint` (the anchor curriculum). The default reward keeps the total below the star
value (0.1 per waypoint, lower for long routes). The route is added to one variant (`--variant`,
default: the level's default); `metadata.human_route` records the source file, its SHA-256, the scale
and the reward.

Limits: the recording is not time-aligned with this simulator's mechanisms, and its physics is the
emulator's, so a waypoint on a moving part, or one that needs a jump the approximate physics cannot make,
may be unreachable. A route is a shaping aid, not proof that the level is completable.
