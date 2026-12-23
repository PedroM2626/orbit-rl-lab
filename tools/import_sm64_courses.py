"""Import the static collision, stars and coins of the Super Mario 64 courses from a local decompilation checkout.

    python tools/import_sm64_courses.py --source local_assets/sm64_source --output-dir levels --force

One level per course (area 1 unless noted), written as `sm64_<course>_static.json` by `import_sm64.py` (US version
conditionals): the collision triangles with their surface labels, the OBJECT / macro placements of stars, yellow
and red coins and the simplified Bob-omb, Goomba and Thwomp markers, and the Mario start. Everything else in the
courses (water and lava volumes, moving objects, enemies, switches, doors and warps) is listed in each file's
`metadata.import_report` and is **not** simulated. Rainbow Ride, Tick Tock Clock and the slides have their own,
richer importers; they are skipped here, as are the Tower of the Wing Cap and the castle.

The checkout needs `levels/<course>/script.c` and `levels/<course>/areas/<n>/{collision,macro}.inc.c`
(see docs/IMPORT.md for the sparse checkout).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64 as static  # noqa: E402
import import_sm64_objects as objects  # noqa: E402
from sm64_responses import add_game_body, add_source_player  # noqa: E402

COURSES = {
    "bob": "Bob-omb Battlefield", "wf": "Whomp's Fortress", "jrb": "Jolly Roger Bay", "ccm": "Cool, Cool Mountain",
    "bbh": "Big Boo's Haunt", "hmc": "Hazy Maze Cave", "lll": "Lethal Lava Land", "ssl": "Shifting Sand Land",
    "ddd": "Dire, Dire Docks", "sl": "Snowman's Land", "wdw": "Wet-Dry World", "ttm": "Tall Tall Mountain",
    "thi": "Tiny-Huge Island", "sa": "Secret Aquarium", "bitdw": "Bowser in the Dark World", "bitfs": "Bowser in the Fire Sea",
    "bits": "Bowser in the Sky", "wmotr": "Wing Mario over the Rainbow",
    "vcutm": "Vanish Cap under the Moat", "cotmc": "Cavern of the Metal Cap",
}  # Tower of the Wing Cap is left out: its start is not over any collision triangle (its floor is made of special surfaces)


def import_course(source, folder, area=1, scale=0.01, version="us"):
    level = Path(source) / "levels" / folder
    collision = level / "areas" / str(area) / "collision.inc.c"
    if not collision.is_file():
        raise static.ImportFailure(f"{collision} is missing from the checkout")
    document = static.import_level(collision=collision, source=Path(source), level=folder, area=area, scale=scale,
                                   script=level / "script.c", macro=level / "areas" / str(area) / "macro.inc.c", version=version)
    objects.add_course_objects(document, source, folder, area, scale, version)
    add_source_player(document, source, scale)
    document["id"] = f"sm64_{folder}_static"
    document["name"] = f"{COURSES.get(folder, folder.upper())} (area {area}) - static collision"
    document["description"] = ("Static collision, star/coin placements and the Mario start of the original course. Water, lava, moving objects, "
                               "enemies, switches, doors and warps are not simulated; see metadata.import_report.")
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("levels"))
    parser.add_argument("--only", nargs="+", choices=sorted(COURSES))
    parser.add_argument("--version", default="us", choices=sorted(static.VERSIONS))
    parser.add_argument("--active-enemies", action="store_true", help="Attach cross-game actor_ai behaviors to imported enemies")
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player as the game does (player_physics.n64_body) instead of with the approximations")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.active_enemies:
        from enemy_ai_catalog import add_n64_actors
    failures = 0
    for folder in args.only or sorted(COURSES):
        try:
            document = import_course(args.source, folder, version=args.version)
            if args.game_body:
                add_game_body(document)
            if args.active_enemies:
                add_n64_actors(document)
            target = args.output_dir / f"sm64_{folder}_static.json"
            static.write_atomic(target, document, force=args.force)
            stars = sum(1 for c in document["collectibles"] if c["kind"] == "star")
            print(f"{target}: {len(document['meshes'][0]['triangles'])} triangles, {stars} stars, "
                  f"{len(document['collectibles']) - stars} coins/collectibles, {len(document['metadata']['import_report']['unsupported_records'])} unsupported records")
        except (static.ImportFailure, OSError, ValueError) as exc:
            failures += 1
            print(f"{folder}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
