# The other Super Mario 64 courses (static)

`tools/import_sm64_courses.py` imports 20 courses of the N64 game from a local [n64decomp/sm64](https://github.com/n64decomp/sm64) checkout as `levels/sm64_<course>_static.json`: Bob-omb Battlefield, Whomp's Fortress, Jolly Roger Bay, Cool, Cool Mountain, Big Boo's Haunt, Hazy Maze Cave, Lethal Lava Land, Shifting Sand Land, Dire, Dire Docks, Snowman's Land, Wet-Dry World, Tall Tall Mountain, Tiny-Huge Island, Secret Aquarium, Bowser in the Dark World / Fire Sea / Sky, Wing Mario over the Rainbow, Vanish Cap under the Moat and Cavern of the Metal Cap (area 1 of each, US version).

```powershell
python tools/import_sm64_courses.py --source local_assets/sm64_source --output-dir levels --force
```

The checkout needs `levels/<course>/script.c` and `levels/<course>/areas/<n>/{collision,macro}.inc.c`; `git sparse-checkout add '/levels/*/areas/*/collision.inc.c' '/levels/*/areas/*/macro.inc.c' '/levels/*/script.c'` fetches them (on Git Bash set `MSYS_NO_PATHCONV=1`). `tools/import_roms.py` runs the importer when those files are present.

## What a file contains

The output of `import_sm64.py` ([IMPORT](IMPORT.md)): the collision triangles with their surface labels, the star, yellow-coin and red-coin placements from the script and macro lists, the simplified Bob-omb / Goomba / Thwomp markers, and the Mario start. Each star is one variant (`star_01`, ...) whose goal it is. Only the number of stars the course script places as `bhvStar` or red-coin stars is imported: stars that come from bosses, boxes, cannons or other objects are in the report as unsupported, which is why some courses show fewer than six (the Bowser courses, Dire, Dire Docks and Tiny-Huge Island show none).

## What is not simulated

Everything in each file's `metadata.import_report.unsupported_records`: water and lava volumes (Jolly Roger Bay, Dire, Dire Docks, Wet-Dry World, Secret Aquarium and the lava of the fire levels are special surfaces or volumes that the importer lists but does not turn into `water` bodies), quicksand and other special triangles, every moving object (platforms, elevators, the Bowser-course machinery), enemies, switches, doors, warps and the camera. Several courses are not completable as imported; `docs/REACHABILITY.md` says which stars a search could and could not reach. The Rainbow Ride, Tick Tock Clock and slide courses have richer importers ([IMPORT_RAINBOW_RIDE](IMPORT_RAINBOW_RIDE.md), [IMPORT_SM64_DYNAMIC](IMPORT_SM64_DYNAMIC.md), [IMPORT_SLIDES](IMPORT_SLIDES.md)). The Tower of the Wing Cap is left out because its Mario start is not over any collision triangle (its floor is made of special surfaces).

## Verification

`tests/retail_levels.rs` loads every `sm64_*_static.json` and checks that the character settles on the imported collision from the Mario start; `tests/test_import_sm64_courses.py` checks the importer's refusal of missing files and its naming.
