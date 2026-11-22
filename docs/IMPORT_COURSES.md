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

## What is not simulated

Everything in each file's `metadata.import_report.unsupported_records`: the course-specific objects (Whomp's Fortress platforms and elevators, the Bowser machinery, rotating cubes, doors, warps, switches other than the blue-coin one, cannons, signposts, breakable boxes, cap boxes, Monty Moles, Boos and the other enemies' real behavior), the toxic haze, lava volumes that are not surface labels, vertical wind and flowing water, camera and warps. Complete original missions are not implemented for all courses; [REACHABILITY](REACHABILITY.md) says which stars a search could and could not reach. The Rainbow Ride, Tick Tock Clock and slide courses have richer importers ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md), [IMPORT_SM64_DYNAMIC](IMPORT_SM64_DYNAMIC.md), [IMPORT_SLIDES](IMPORT_SLIDES.md)). The Tower of the Wing Cap is left out because its Mario start is not over any collision triangle (its floor is made of special surfaces).

## Verification

`tests/retail_levels.rs` loads every `sm64_*_static.json` and checks that the character settles on the imported collision from the Mario start; `tests/test_import_sm64_courses.py` and `tests/test_import_sm64_objects.py` check the importers (water boxes, behavior tables, the force parameter of wind and moving sand, and two real courses when the checkout is present).
