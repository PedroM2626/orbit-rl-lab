"""Prepare local level files from games in roms/, preserving the source games.

Existing level files are preserved unless --force is explicitly provided.
Disc extraction is reused from local_assets/. No game data is uploaded.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def detect_games(folder):
    found = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".iso", ".z64", ".nds", ".rvz"):
            continue
        with path.open("rb") as stream:
            header = stream.read(0x100)
        if header[:4] == b"RVZ":
            # Dolphin RVZ keeps the first 128 bytes of the disc header at 0x58.
            if header[0x58:0x5B] == b"GMS":
                found.setdefault("sunshine", path)
            continue
        if header[:3] == b"GMS":
            found.setdefault("sunshine", path)
        elif header[:3] == b"RMG":
            found.setdefault("galaxy1", path)
        elif header[:3] == b"SB4":
            found.setdefault("galaxy2", path)
        elif header[:4] == b"\x80\x37\x12\x40" and header[32:52].startswith(b"SUPER MARIO 64"):
            found.setdefault("n64", path)
        elif header[12:15] == b"ASM":
            found.setdefault("ds", path)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roms", type=Path, default=ROOT / "roms")
    parser.add_argument("--assets", type=Path, default=ROOT / "local_assets")
    parser.add_argument("--levels", type=Path, default=ROOT / "levels")
    parser.add_argument("--dolphin-tool", type=Path)
    parser.add_argument("--sm64-source", type=Path)
    parser.add_argument("--only", choices=["n64", "ds", "galaxy1", "galaxy2", "sunshine"], nargs="+")
    parser.add_argument("--force", action="store_true", help="Replace previously generated level files")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.roms, args.assets, args.levels = (p.resolve() for p in (args.roms, args.assets, args.levels))
    if not args.roms.is_dir():
        parser.error(f"ROM directory does not exist: {args.roms}")
    games = detect_games(args.roms)
    if args.only:
        missing = set(args.only) - games.keys()
        if missing:
            parser.error("Missing games: " + ", ".join(sorted(missing)))
        games = {key: value for key, value in games.items() if key in args.only}
    if not games:
        parser.error("No supported N64, DS, GameCube (Sunshine ISO/RVZ) or raw/NKit Wii images identified")
    tool = args.dolphin_tool or os.environ.get("DOLPHIN_TOOL") or shutil.which("DolphinTool") or shutil.which("dolphin-tool")
    source = (args.sm64_source or args.assets / "sm64_source").resolve()
    plan, skipped = [], []

    def command(script, *parts):
        return [sys.executable, str(ROOT / "tools" / script), *map(str, parts)]

    def level_job(path, cmd):
        if path.exists() and not args.force:
            skipped.append(str(path))
        else:
            plan.append(cmd)

    if "n64" in games:
        out = args.levels / "tick_tock_clock_original.json"
        if (args.force or not out.exists()) and not (source / "levels/ttc/script.c").is_file():
            parser.error(f"A local n64decomp/sm64 checkout is needed: {source}. See docs/IMPORT.md.")
        level_job(out, command("import_sm64_dynamic.py", "--source", source, "--rom", games["n64"], "--output", out, *(["--force"] if args.force else [])))
        slide = args.levels / "sm64_ccm_slide_original.json"
        if (args.force or not slide.exists()) and not (source / "levels/pss/script.c").is_file():
            skipped.append(f"{slide} (slides need levels/ccm, pss and ttm in the sm64 checkout; see docs/IMPORT_SLIDES.md)")
        else:
            level_job(slide, command("import_sm64_slides.py", "--source", source, "--output-dir", args.levels, *(["--force"] if args.force else [])))
        rainbow = args.levels / "sm64_rainbow_ride_static.json"
        if (args.force or not rainbow.exists()) and (source / "levels/rr/script.c").is_file():
            level_job(rainbow, command("import_sm64.py", "--source", source, "--level", "rr", "--area", "1", "--version", "us", "--output", rainbow,
                                       *(["--force"] if args.force else [])))
        courses = args.levels / "sm64_bob_static.json"
        if (args.force or not courses.exists()) and (source / "levels/bob/areas/1/collision.inc.c").is_file():
            level_job(courses, command("import_sm64_courses.py", "--source", source, "--output-dir", args.levels,
                                       *(["--force"] if args.force else [])))
        rainbow_dynamic = args.levels / "sm64_rainbow_ride_original.json"
        if (args.force or not rainbow_dynamic.exists()) and (source / "levels/rr/areas/1/trajectory.inc.c").is_file()                 and (source / "actors/purple_switch/collision.inc.c").is_file():
            level_job(rainbow_dynamic, command("import_sm64_rr.py", "--source", source, "--output", rainbow_dynamic,
                                               *(["--force"] if args.force else [])))
    if "ds" in games:
        out = args.levels / "ttc_ds_static.json"
        level_job(out, command("import_sm64ds.py", "--rom", games["ds"], "--output", out,
                               "--extract-dir", args.assets / "sm64ds", "--extract-all", *(["--force"] if args.force else [])))
        level_job(args.levels / "ttc_ds_original.json",
                  command("import_sm64ds.py", "--rom", games["ds"], "--output", args.levels / "ttc_ds_original.json",
                          "--mode", "original", "--random-clock", "--source-actors", "approximated",
                          *(["--force"] if args.force else [])))
        level_job(args.levels / "sm64ds_ccm_slide_original.json",
                  command("import_sm64ds_slides.py", "--rom", games["ds"], "--output-dir", args.levels, *(["--force"] if args.force else [])))
    for key, game_folder, galaxies in [
        ("galaxy1", "smg1", [("BeltConveyerExGalaxy", "sweet_sweet_original.json"), ("KoopaBattleVs3Galaxy", "center_of_the_universe_original.json"),
                            ("FactoryGalaxy", "luigis_purple_coins_original.json")]),
        ("galaxy2", "smg2", [("SecretAthleticGalaxy", "twisty_trials_original.json"),
                             ("MarioOnMarioGalaxy", "luigis_purple_coin_chaos_original.json")]),
    ]:
        if key not in games:
            continue
        pending = [(galaxy, args.levels / filename) for galaxy, filename in galaxies if args.force or not (args.levels / filename).exists()]
        for _, filename in galaxies:
            if (args.levels / filename).exists() and not args.force:
                skipped.append(str(args.levels / filename))
        if not pending:
            continue
        if not tool or not Path(tool).is_file():
            parser.error("Specify --dolphin-tool or DOLPHIN_TOOL for Galaxy extraction")
        extracted = args.assets / game_folder
        plan.append(command("extract_galaxy.py", "--iso", games[key], "--output", extracted, "--dolphin-tool", tool, "--reuse"))
        for galaxy, out in pending:
            plan.append(command("import_galaxy.py", "--root", extracted, "--galaxy", galaxy, "--output", out, *(["--force"] if args.force else [])))
    if "sunshine" in games:
        marker = args.levels / "sms_dolpic_ex0_original.json"
        if marker.exists() and not args.force:
            skipped.append(str(marker) + " (and the other Sunshine secret courses)")
        else:
            plan.append(command("import_sunshine.py", "--image", games["sunshine"], "--all-secret", "--output-dir", args.levels,
                                *(["--force"] if args.force else [])))
    print(json.dumps({"games": {k: str(v) for k, v in games.items()}, "preserved_existing_levels": skipped, "commands": plan}, indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    for cmd in plan:
        subprocess.run(cmd, cwd=ROOT, check=True)
    print("Local import finished; source game files were opened read-only.")


if __name__ == "__main__":
    main()
