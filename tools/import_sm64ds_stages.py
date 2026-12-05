"""Generalized read-only importer for Super Mario 64 DS loose ROM stages.

Reads the user's local USA Rev 1 Nintendo DS ROM without modifying or executing
it. For each stage, locates its unique LVL_Overlay descriptor through Overlay 0's
internal file table (model, KCL, and minimap IDs), decodes the genuine fixed-point
KCL mesh, maps CLPS surface attributes (including floor classes for slopes and
slippery/burning/death surfaces), enriches all object records from Overlay 2's
actor table, and imports the stage's entrance, coins, red/blue coins, switches,
stars, poles, and hearts.

Stage-specific dynamic actors (enemies, moving platforms, lifts, water levels,
and scripted mission triggers) are explicitly left unported and documented in
each exported file's ``import_report`` and ``metadata.limitations``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from galaxy_formats import FormatError
import import_sm64ds as ds
from import_sm64 import write_atomic
import sm64ds_level_data as level_data

SCALE = 10.0

MAIN_COURSES = [
    ("bombhei_map", "Bob-omb Battlefield"),
    ("battan_king_map", "Whomp's Fortress"),
    ("kaizoku_irie", "Jolly Roger Bay"),
    ("snow_mt", "Cool, Cool Mountain"),
    ("teresa_house", "Big Boo's Haunt"),
    ("cave", "Hazy Maze Cave"),
    ("fire_land", "Lethal Lava Land"),
    ("desert_land", "Shifting Sand Land"),
    ("water_land", "Dire, Dire Docks"),
    ("snow_land", "Snowman's Land"),
    ("water_city", "Wet-Dry World"),
    ("high_mt", "Tall, Tall Mountain"),
    ("tibi_deka_d", "Tiny-Huge Island (Huge)"),
    ("tibi_deka_t", "Tiny-Huge Island (Tiny)"),
]


def load_rom_context(rom_path):
    """Parse NitroFS, decompress all ARM9 overlays once, and locate Overlay 0/2 tables."""
    rom = Path(rom_path).read_bytes()
    files = ds.nitrofs_files(rom)
    overlays = level_data.parse_overlay_table(rom)
    decoded_overlays, stored_overlays = {}, {}
    for overlay in overlays:
        stored_overlays[overlay.overlay_id], decoded_overlays[overlay.overlay_id] = level_data.overlay_bytes(rom, overlay)
    table = level_data.find_internal_file_table(decoded_overlays[0], overlays[0].ram_address)
    internal_ids = {}
    for number, path in enumerate(table["paths"]):
        internal_ids.setdefault(path, number)
    actor_table = None
    if len(overlays) > 2:
        anchors = {object_id: values[0] for object_id, values in ds.OBJECT_REFERENCE.items()}
        try:
            actor_table = level_data.locate_object_actor_table(decoded_overlays[2], overlays[2].ram_address, anchors)
            actor_table["overlay_id"] = overlays[2].overlay_id
            actor_table["overlay_stored_sha256"] = level_data.sha256(stored_overlays[2])
        except FormatError:
            actor_table = None
    return {
        "rom": rom,
        "rom_sha256": hashlib.sha256(rom).hexdigest(),
        "game_code": rom[12:16].decode("ascii", errors="replace"),
        "revision": rom[0x1E],
        "files": files,
        "overlays": overlays,
        "decoded_overlays": decoded_overlays,
        "stored_overlays": stored_overlays,
        "internal_ids": internal_ids,
        "actor_table": actor_table,
    }


def list_loose_stages(ctx):
    """Return every loose stage name in NitroFS that has all 4 descriptor files in Overlay 0."""
    stages = []
    for path in sorted(ctx["files"]):
        if not path.startswith("data/stage/") or not path.endswith(".kcl"):
            continue
        parts = path.split("/")
        if len(parts) != 4:
            continue
        stage = parts[2]
        if parts[3] != f"{stage}.kcl":
            continue
        desc = stage_descriptor_files(stage)
        if all(p in ctx["internal_ids"] and p in ctx["files"] for p in desc):
            stages.append(stage)
    return stages


def stage_descriptor_files(stage):
    prefix = f"data/stage/{stage}/{stage}"
    return [f"{prefix}_all.bmd", f"{prefix}.kcl", f"{prefix}_icg.bin", f"{prefix}_icl.bin"]


def read_stage_overlay(ctx, stage):
    desc = stage_descriptor_files(stage)
    ids = [ctx["internal_ids"][p] for p in desc]
    matches = []
    for overlay in ctx["overlays"]:
        data = ctx["decoded_overlays"][overlay.overlay_id]
        for offset in level_data.find_level_descriptor(data, overlay.ram_address, ids):
            matches.append((overlay, offset))
    if len(matches) != 1:
        raise FormatError(f"{stage}: expected 1 LVL_Overlay descriptor, found {len(matches)}")
    overlay, offset = matches[0]
    parsed = level_data.parse_level_overlay(ctx["decoded_overlays"][overlay.overlay_id], overlay.ram_address, offset)
    ds.enrich_object_records(parsed, ctx["actor_table"])
    return parsed, overlay, offset, desc


def _rename_prefix(value, old, new):
    if isinstance(value, str):
        return new + value[len(old):] if value.startswith(old) else value
    if isinstance(value, list):
        return [_rename_prefix(item, old, new) for item in value]
    if isinstance(value, dict):
        return {k: _rename_prefix(v, old, new) for k, v in value.items()}
    return value


def _fallback_entrance(parsed, scale):
    """Pick entrance 0 (or lowest index entrance) if PLAYER entrance was not in area -1."""
    candidates = []
    for table in parsed["object_tables"]:
        for sub in table["sub_tables"]:
            if sub["category_name"] != "entrance":
                continue
            for record in sub["records"]:
                candidates.append((table["area"] >= 0, sub["star_filter"], record["index"], record))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    rec = candidates[0][3]
    pos = [round(v / 1000 * scale, 6) for v in rec["position"]]
    return {
        "position": [pos[0], round(pos[1] + 0.55, 6), pos[2]],
        "yaw": math.radians(rec["rotation_degrees"][1]),
        "entrance_position": pos,
    }


def _strip_variant_filters(items):
    """Keep all star-0/shared entities visible in the static inspection variant."""
    cleaned = []
    for item in items:
        copy = dict(item)
        copy.pop("variants", None)
        cleaned.append(copy)
    return cleaned


def build_stage(ctx, stage, *, display_name=None, scale=SCALE):
    files = ctx["files"]
    rom = ctx["rom"]
    kcl_path = f"data/stage/{stage}/{stage}.kcl"
    kcl = files[kcl_path]
    raw_kcl = rom[kcl.offset:kcl.offset + kcl.size]
    mesh = ds.parse_ds_kcl(raw_kcl, scale=scale, skip_degenerate=True)
    mesh["id"] = f"{stage}_collision"

    parsed, overlay, offset, desc = read_stage_overlay(ctx, stage)
    floor_classes = ds.apply_clps_runtime(mesh, parsed["clps"], prefix=f"SM64DS_{stage.upper()}")

    entities = ds.build_playable_entities(parsed, scale)
    entities = _rename_prefix(entities, "ds_ttc_", f"ds_{stage}_")

    spawn_info = entities["spawn"] or _fallback_entrance(parsed, scale)
    if spawn_info is None:
        fallback = ds._fallback_spawn(mesh)
        spawn = {"position": fallback["position"], "yaw": fallback["yaw"]}
        spawn_source = "fallback_geometry_centroid"
    else:
        spawn = {"position": spawn_info["position"], "yaw": spawn_info["yaw"]}
        spawn_source = "entrance 0 plus 0.55 m from LVL_Overlay"

    # Keep only non-star collectibles, switches, poles, hearts, and breakables for the
    # static inspection variant (mission stars depend on unported stage-specific actors).
    collectibles = [
        item for item in _strip_variant_filters(entities["collectibles"])
        if item.get("kind") != "star"
    ]
    switches = _strip_variant_filters(entities["switches"])
    poles = _strip_variant_filters(entities["poles"])
    hearts = _strip_variant_filters(entities["hearts"])

    # Drop any collectible whose `requires` references a removed item.
    valid_ids = {item["id"] for item in collectibles} | {s["id"] for s in switches}
    for item in collectibles:
        if "requires" in item:
            req = [r for r in item["requires"] if r in valid_ids]
            if req:
                item["requires"] = req
            else:
                item.pop("requires", None)
        if "spawn" in item and item["spawn"].get("switch") not in valid_ids:
            item.pop("spawn", None)

    points = list(mesh["vertices"]) + [spawn["position"]] + [c["position"] for c in collectibles]
    bounds = {
        "min": [min(p[0] for p in points) - 10.0, min(p[1] for p in points) - 10.0, min(p[2] for p in points) - 10.0],
        "max": [max(p[0] for p in points) + 10.0, max(p[1] for p in points) + 10.0, max(p[2] for p in points) + 10.0],
    }

    unmapped_counts = Counter()
    for rec in entities["unsupported"]:
        label = rec.get("internal_name") or rec.get("category") or f"object_{rec.get('object_id')}"
        unmapped_counts[str(label)] += 1

    title = display_name or stage.replace("_", " ").title()
    level = {
        "schema_version": 1,
        "id": f"sm64ds_{stage}_static",
        "name": f"SM64DS {title} (static collision + CLPS)",
        "game": "Super Mario 64 DS",
        "physics_profile": "mario64_ds",
        "description": (
            f"Super Mario 64 DS stage '{stage}' imported from the local ROM: "
            "original fixed-point KCL collision, CLPS surface/floor-class mapping, "
            "decoded entrance, coins, switches, poles, and hearts; dynamic actors unported."
        ),
        "spawn": spawn,
        "bounds": bounds,
        "max_steps": 3600,
        "default_variant": "inspect",
        "variants": [{"id": "inspect", "name": "Static stage inspection (no mission star)", "time_scale": 1.0}],
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "gravity_fields": [],
        "platforms": [],
        "meshes": [mesh],
        "collectibles": collectibles,
        "switches": switches,
        "poles": poles,
        "hearts": hearts,
        "enemies": [],
        "hazards": [],
        "reward": {"idle_steps": 600},
        "provenance": {
            "kind": "imported_from_local_rom",
            "fidelity": "static_collision_clps_entities_dynamic_actors_unported",
            "source_rom": {
                "sha256": ctx["rom_sha256"],
                "game_code": ctx["game_code"],
                "revision": ctx["revision"],
            },
            "source_files": {
                "kcl": {
                    "path": kcl.path,
                    "file_id": kcl.file_id,
                    "sha256": hashlib.sha256(raw_kcl).hexdigest(),
                }
            },
            "level_overlay": {
                "overlay_id": overlay.overlay_id,
                "descriptor_offset": offset,
                "descriptor_files": desc,
            },
            "rights_notice": "Nintendo game-derived data, outside the framework MIT license. Only the user's local ROM was read.",
        },
        "metadata": {
            "units": "approximate meters",
            "scale": scale,
            "stage": stage,
            "spawn_source": spawn_source,
            "triangles": len(mesh["triangles"]),
            "clps_entries": len(parsed["clps"]["entries"]),
            "coins": sum(1 for c in collectibles if c["kind"] in ("coin", "red_coin", "blue_coin")),
            "skipped_degenerate_prisms": mesh["metadata"].get("skipped_degenerate_prisms", 0),
            "import_report": {
                "counts": {
                    "mapped": len(entities["mapped"]),
                    "unsupported": len(entities["unsupported"]),
                    "collectibles": len(collectibles),
                    "switches": len(switches),
                    "poles": len(poles),
                    "hearts": len(hearts),
                },
                "unmapped_actor_counts": dict(sorted(unmapped_counts.items())),
            },
            "limitations": [
                "Static stage collision, CLPS floor/surface classes, entrance, coins, switches, poles, and hearts come from the local ROM.",
                "Stage-specific dynamic actors (enemies, lifts, water planes, cannons, bosses, and mission star triggers) are not ported.",
            ],
        },
    }
    ds.add_ds_player(level, rom, files, scale)
    if floor_classes:
        level.setdefault("player_physics", {})["ds_floor_classes"] = floor_classes
    return level


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("levels"))
    parser.add_argument("--only", nargs="+", help="Specific stage folder names to import")
    parser.add_argument("--all-stages", action="store_true", help="Import all 47 loose ROM stages instead of only the 14 main courses")
    parser.add_argument("--list", action="store_true", help="List available loose stages in the ROM and exit")
    parser.add_argument("--force", action="store_true", help="Overwrite existing JSON files")
    args = parser.parse_args(argv)

    ctx = load_rom_context(args.rom)
    available = list_loose_stages(ctx)
    if args.list:
        for stage in available:
            print(stage)
        return 0

    name_map = dict(MAIN_COURSES)
    if args.only:
        targets = args.only
    elif args.all_stages:
        targets = available
    else:
        targets = [stage for stage, _ in MAIN_COURSES]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stage in targets:
        if stage not in available:
            raise FormatError(f"Unknown or incomplete loose stage: {stage}")
        level = build_stage(ctx, stage, display_name=name_map.get(stage))
        target = args.output_dir / f"sm64ds_{stage}_static.json"
        write_atomic(target, level, force=args.force)
        print(
            f"{target}: {level['metadata']['triangles']} triangles, "
            f"{level['metadata']['clps_entries']} CLPS, {level['metadata']['coins']} coins"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
