"""Import Super Mario 64 DS slide courses (and Rainbow Cruise) from the user's local ROM.

    snow_slider     Cool, Cool Mountain slide
    high_slider     Tall Tall Mountain slide
    rainbow_cruise  Rainbow Cruise: static collision, entrance and coins only (no finish: the moving carpets
                    and platforms are not ported, so it is a collection level, not a completable course)

Each stage's KCL collision, its entrance (spawn) and its coins come from the ROM (the level overlay is
located by content, as for Tick Tock Clock). The finish and the lowest allowed height come from the
author's emulator project (`TRACK_GOALS` in PedroM2626/mario64ds-rl, `src/ram_state.py`), because the
ROM's finish logic is not decoded here. The levels use `terrain: "slide"`, coins (+0.1 each) and a
finish star (+10, +25 on success).

    python tools/import_sm64ds_slides.py --rom "roms/Super Mario 64 DS (USA) (Rev 1).nds" --output-dir levels --force
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_sm64ds as ds  # noqa: E402
import sm64ds_level_data as level_data  # noqa: E402

SCALE = 10.0  # KCL editor units -> approximate meters (object s16 / 1000 * SCALE)
COIN_OBJECT_ID = 37  # 'COIN' (Yellow Coin)
FINISH_RADIUS = 6.0
FINISH_SOURCE = "https://github.com/PedroM2626/mario64ds-rl (src/ram_state.py, TRACK_GOALS)"
SLIDES = [
    {"id": "ccm_slide", "stage": "snow_slider", "name": "Cool, Cool Mountain slide (DS)",
     "finish_units": (-6342.00, -5700.00, -6625.27), "kill_y_units": -6500, "max_steps": 2400},
    {"id": "ttm_slide", "stage": "high_slider", "name": "Tall Tall Mountain slide (DS)",
     "finish_units": (-514.75, -13645.99, -11697.84), "kill_y_units": -14500, "max_steps": 3000},
    {"id": "pss_slide", "stage": "peach_slider", "name": "Princess's Secret Slide (DS)", "archive": "ARCHIVE/vs3.narc",
     "finish_units": (-6240.00, -4480.00, 4510.00), "kill_y_units": None, "max_steps": 3000},
    {"id": "rainbow_cruise", "stage": "rainbow_cruise", "name": "Rainbow Cruise (DS)", "terrain": "",
     "finish_units": None, "kill_y_units": None, "max_steps": 3600},
]


def narc_children(rom, entry):
    """Files inside a NARC archive stored in NitroFS, as `NitroFile`s with absolute ROM offsets.

    The Princess's Secret Slide stage is not a loose NitroFS file: `ARCHIVE/vs3.narc` holds
    `data/stage/peach_slider/*`. The archive is a NARC (BTAF allocation table, BTNF name table, GMIF data).
    """
    data = rom[entry.offset:entry.offset + entry.size]
    if data[:4] != b"NARC":
        raise ds.FormatError(f"{entry.path} is not a NARC archive")
    sections, cursor = {}, 16
    while cursor + 8 <= len(data):
        tag, size = data[cursor:cursor + 4], struct.unpack_from("<I", data, cursor + 4)[0]
        sections[tag] = (cursor + 8, size)
        if size < 8:
            raise ds.FormatError("NARC section with an invalid size")
        cursor += size
    table, _ = sections[b"BTAF"]
    count = struct.unpack_from("<H", data, table)[0]
    base = sections[b"GMIF"][0]
    spans = [struct.unpack_from("<II", data, table + 4 + i * 8) for i in range(count)]
    names, _ = sections[b"BTNF"]
    result = {}

    def walk(directory_offset, prefix, file_id, depth=0):
        if depth > 16:
            raise ds.FormatError("NARC directory nesting is too deep")
        cursor = names + directory_offset
        while True:
            kind = data[cursor]
            cursor += 1
            if kind == 0:
                return
            name = data[cursor:cursor + (kind & 0x7F)].decode("ascii")
            cursor += kind & 0x7F
            if kind & 0x80:
                child = struct.unpack_from("<H", data, cursor)[0] & 0xFFF
                cursor += 2
                offset, first, _ = struct.unpack_from("<IHH", data, names + child * 8)
                walk(offset, prefix + name + "/", first, depth + 1)
            else:
                start, end = spans[file_id]
                path = prefix + name
                result[path] = ds.NitroFile(file_id=file_id, path=path, offset=entry.offset + base + start, size=end - start)
                file_id += 1

    root_offset, root_first, _ = struct.unpack_from("<IHH", data, names)
    walk(root_offset, "", root_first)
    return result


def stage_descriptor_files(stage):
    return [f"data/stage/{stage}/{stage}{suffix}" for suffix in ("_all.bmd", ".kcl", "_icg.bin", "_icl.bin")]


def read_stage_overlay(rom, files, stage, archive=None):
    """Locate and decode a stage's level overlay descriptor by its four internal or archive file ids."""
    overlays = level_data.parse_overlay_table(rom)
    decoded = {}
    for overlay in overlays:
        _, decoded[overlay.overlay_id] = level_data.overlay_bytes(rom, overlay)
    paths = stage_descriptor_files(stage)
    if archive is not None:
        missing = [p for p in paths if p not in files]
        if missing:
            raise ds.FormatError(f"{stage}: archive files missing from {archive}: {missing}")
        # Archive-resident stages encode NARC-local file IDs with the 0xC000 flag set.
        ids = [0xC000 | files[p].file_id for p in paths]
    else:
        table = level_data.find_internal_file_table(decoded[0], overlays[0].ram_address)
        internal = {}
        for number, path in enumerate(table["paths"]):
            internal.setdefault(path, number)
        missing = [p for p in paths if p not in internal or p not in files]
        if missing:
            raise ds.FormatError(f"{stage}: files missing from the internal table or NitroFS: {missing}")
        ids = [internal[p] for p in paths]
    matches = [(o, off) for o in overlays for off in level_data.find_level_descriptor(decoded[o.overlay_id], o.ram_address, ids)]
    if len(matches) != 1:
        raise ds.FormatError(f"{stage}: expected exactly one LVL_Overlay descriptor, found {len(matches)}")
    overlay, offset = matches[0]
    parsed = level_data.parse_level_overlay(decoded[overlay.overlay_id], overlay.ram_address, offset)
    return parsed, overlay.overlay_id


def records(parsed, category, object_id=None, filters=(0,)):
    for table in parsed["object_tables"]:
        for sub in table["sub_tables"]:
            if sub["category_name"] != category or sub["star_filter"] not in filters:
                continue
            for record in sub["records"]:
                if object_id is None or record.get("object_id") == object_id:
                    yield table["area"], record


RC_OBJECT_KCLS = {
    276: ("rc_carpet", "data/special_obj/rc_carpet/rc_carpet.kcl", "carpet"),
    109: ("rc_rift02", "data/special_obj/rc_rift02/rc_rift02.kcl", "slide"),
    110: ("rc_rift01", "data/special_obj/rc_rift01/rc_rift01.kcl", "lift"),
    111: ("rc_tikuwa", "data/special_obj/rc_tikuwa/rc_tikuwa.kcl", "donut"),
    112: ("rc_buranko", "data/special_obj/rc_buranko/rc_buranko.kcl", "swing"),
    113: ("rc_shiso", "data/special_obj/rc_shiso/rc_shiso.kcl", "seesaw"),
    114: ("rc_kaiten", "data/special_obj/rc_kaiten/rc_kaiten.kcl", "rotate"),
    115: ("rc_guruguru", "data/special_obj/rc_guruguru/rc_guruguru.kcl", "bridge"),
}


def rainbow_cruise_platforms(parsed, rom, files):
    """Import Rainbow Cruise DS moving platforms and flying carpets from ROM KCL + paths."""
    nodes = [meters(r["position"]) for _, r in records(parsed, "path_node", filters=(0,))]
    paths = []
    for _, r in records(parsed, "path", filters=(0,)):
        start, count = r["start_node"], r["node_count"]
        paths.append(nodes[start:start + count])
    kcl_cache = {}
    meshes = []
    for idx, (_, rec) in enumerate(records(parsed, "standard", filters=(0,))):
        oid = rec.get("object_id")
        if oid not in RC_OBJECT_KCLS:
            continue
        tag, kcl_path, kind = RC_OBJECT_KCLS[oid]
        if kcl_path not in files:
            continue
        if kcl_path not in kcl_cache:
            entry = files[kcl_path]
            kcl_cache[kcl_path] = ds.parse_ds_kcl(rom[entry.offset:entry.offset + entry.size], SCALE, skip_degenerate=True)
        base = kcl_cache[kcl_path]
        pos = meters(rec["position"])
        yaw = math.radians(rec["rotation_degrees"][1])
        mesh_entry = {
            "id": f"ds_rc_{tag}_{idx:03d}",
            "vertices": [list(v) for v in base["vertices"]],
            "triangles": [list(t) for t in base["triangles"]],
            "surfaces": list(base.get("surfaces", ["SURFACE_DEFAULT"] * len(base["triangles"]))),
            "position": pos,
            "rotation": [0.0, yaw, 0.0],
            "source": {"object_id": oid, "kcl": kcl_path, "param": rec["param"], "overlay_offset": rec["overlay_offset"]},
        }
        if kind == "carpet":
            path_idx = rec["param"] & 0xFF
            if path_idx < len(paths) and len(paths[path_idx]) >= 2:
                mesh_entry["motion"] = {
                    "kind": "rotate", "axis": [0, 1, 0], "speed": 0.0,
                    "path": paths[path_idx], "path_speed": 3.0, "path_once": True,
                    "trigger_delay": 0.7, "reset_seconds": 5.0,
                }
        elif kind == "donut":
            mesh_entry["collapse"] = {"seconds": 0.8, "respawn": [10.0, 20.0]}
        elif kind in ("rotate", "bridge"):
            mesh_entry["motion"] = {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.35 if kind == "rotate" else -0.25}
        elif kind == "swing":
            mesh_entry["motion"] = {"kind": "swing", "axis": [0, 0, 1], "speed": 1.2, "amplitude": 0.45}
        elif kind == "seesaw":
            mesh_entry["motion"] = {"kind": "seesaw", "axis": [1, 0, 0], "speed": 1.0, "amplitude": 0.22}
        elif kind in ("slide", "lift"):
            axis = [0, 1, 0] if kind == "lift" else [math.sin(yaw), 0.0, math.cos(yaw)]
            mesh_entry["motion"] = {"kind": "ping_pong", "axis": axis, "speed": 0.9, "amplitude": 3.0}
        meshes.append(mesh_entry)
    return meshes


def meters(position):
    return [value / 1000 * SCALE for value in position]


def inferred_ends(mesh):
    """Start and end of a slide from its geometry alone: centroids of the single highest and lowest upward-facing triangles.

    Used only when the stage's level overlay could not be decoded; the result is an inference, not ROM data.
    """
    vertices, upward = mesh["vertices"], []
    for a, b, c in mesh["triangles"]:
        p, q, r = vertices[a], vertices[b], vertices[c]
        normal_y = (q[2] - p[2]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[2] - p[2])
        if abs(normal_y) > 1e-6:
            upward.append(([(p[i] + q[i] + r[i]) / 3 for i in range(3)], normal_y > 0))
    floors = [centre for centre, up in upward if up] or [centre for centre, _ in upward]
    return max(floors, key=lambda c: c[1]), min(floors, key=lambda c: c[1])


def build_slide(spec, rom, files):
    stage = spec["stage"]
    kcl = files[f"data/stage/{stage}/{stage}.kcl"]
    raw_kcl = rom[kcl.offset:kcl.offset + kcl.size]
    mesh = ds.parse_ds_kcl(raw_kcl, SCALE, skip_degenerate=True)
    mesh["id"] = f"{stage}_collision"
    coins, extra_meshes = [], []
    parsed, overlay_id = read_stage_overlay(rom, files, stage, archive=spec.get("archive"))
    entrances = [r for _, r in records(parsed, "entrance", filters=(0,))]
    if not entrances:
        raise ds.FormatError(f"{stage}: no entrance record")
    entrance = min(entrances, key=lambda r: r["index"])
    position = meters(entrance["position"])
    spawn = {"position": [position[0], position[1] + 0.55, position[2]], "yaw": math.radians(entrance["rotation_degrees"][1])}
    coin_filters = (0, 1) if spec.get("archive") else (0,)
    for area, record in records(parsed, "simple", COIN_OBJECT_ID, filters=coin_filters):
        coins.append({"id": f"slide_coin_{len(coins):03d}", "kind": "coin", "position": meters(record["position"]), "radius": 0.34, "value": 1,
                      "source": {"object": "COIN", "overlay_offset": record["overlay_offset"], "sha256": record["sha256"], "param": record["param"]}})
    if stage == "rainbow_cruise":
        extra_meshes = rainbow_cruise_platforms(parsed, rom, files)
    finish_inferred = False
    inferred = False
    items = list(coins)
    if spec["finish_units"] is not None:
        finish = meters(spec["finish_units"])
        items.append({"id": "slide_finish", "kind": "star", "position": [finish[0], finish[1] + 0.9, finish[2]], "radius": FINISH_RADIUS, "value": 1,
                      "source": ({"finish": "inferred from the geometry (lowest upward-facing triangles); not ROM data", "target_units": list(spec["finish_units"])} if finish_inferred else
                                 {"finish": "TRACK_GOALS target of the author's project", "url": FINISH_SOURCE, "target_units": list(spec["finish_units"]),
                                  "notice": "A sphere of radius 6 m stands in for the project's horizontal radius with a thin vertical band."})})
    points = mesh["vertices"] + [spawn["position"]] + [c["position"] for c in items]
    kill_y = spec["kill_y_units"] / 100.0 if spec["kill_y_units"] is not None else min(p[1] for p in points) - 10
    bounds = {"min": [min(p[0] for p in points) - 10, kill_y, min(p[2] for p in points) - 10],
              "max": [max(p[0] for p in points) + 10, max(p[1] for p in points) + 10, max(p[2] for p in points) + 10]}
    is_slide = spec.get("terrain", "slide") == "slide"
    variant = ({"id": "slide", "name": "Reach the end, collecting coins", "time_scale": 1, "goal_star": "slide_finish"} if spec["finish_units"] is not None
               else {"id": "collect", "name": "Collect the coins (no goal)", "time_scale": 1})
    return {
        "schema_version": 1, "id": f"sm64ds_{spec['id']}_original", "name": f"{spec['name']} (original collision)",
        "game": "Super Mario 64 DS", "physics_profile": "mario64_ds", **({"terrain": "slide"} if is_slide else {}),
        "description": ("DS slide course read from the local ROM: original collision, entrance and coins, slide terrain, finish star at the end."
                        if is_slide else "DS stage read from the local ROM: original collision, entrance, coins, and imported Rainbow Cruise platform meshes/paths; reference motion adapters."),
        "spawn": spawn, "bounds": bounds, "max_steps": spec["max_steps"],
        "default_variant": variant["id"], "variants": [variant],
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]}, "gravity_fields": [],
        "platforms": [], "meshes": [mesh, *extra_meshes], "collectibles": items, "enemies": [], "hazards": [],
        "reward": {"idle_steps": 600},
        **({"goals": [{"id": "slide_goal", "star_id": "slide_finish", "description": "Reach the end of the slide"}]} if spec["finish_units"] is not None else {}),
        "provenance": {"kind": "imported_from_local_rom", "fidelity": "static_collision_entrance_coins_slide_terrain_approximated",
                       "source_rom": {"sha256": hashlib.sha256(rom).hexdigest(), "game_code": rom[12:16].decode("ascii", errors="replace"), "revision": rom[0x1E]},
                       "source_files": {"kcl": {"path": kcl.path, "file_id": kcl.file_id, "sha256": hashlib.sha256(raw_kcl).hexdigest()}},
                       **({"level_overlay": {"overlay_id": overlay_id, "descriptor_files": stage_descriptor_files(stage),
                                             **({"archive": spec["archive"]} if spec.get("archive") else {})}} if not inferred else
                          {"level_overlay": None, "archive": spec["archive"]}),
                       **({"finish_source": FINISH_SOURCE} if spec["finish_units"] is not None and not finish_inferred else {}),
                       "rights_notice": "Nintendo game-derived data, outside the framework MIT license. Only the user's local ROM was read."},
        "metadata": {"units": "approximate meters", "coins": len(coins), "scale": SCALE,
                     "spawn_source": "entrance 0 plus 0.55 m (rotation sign convention not verified)",
                     "moving_meshes": len(extra_meshes),
                     "skipped_degenerate_prisms": mesh["metadata"].get("skipped_degenerate_prisms", 0),
                     "limitations": ["Slide terrain approximates the game's slide movement; the DS movement machine is not reproduced." if is_slide
                                     else "Rainbow Cruise carpets, donuts, lifts and rotating/swinging platforms use original ROM KCL and decoded paths with reference motion adapters; exact actor behaviors and mission stars remain unported.",
                                     "The finish position and the lowest height come from the author's emulator project, not from decoded ROM logic." if spec["finish_units"] is not None
                                     else "There is no goal: the stage's stars are not imported.",
                                     "Only yellow coins are imported; other objects, CLPS surface effects and the Silver Stars are not."]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("levels"))
    parser.add_argument("--only", nargs="+", choices=[s["id"] for s in SLIDES])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        rom = args.rom.read_bytes()
        files = ds.nitrofs_files(rom)
        for spec in SLIDES:
            if args.only and spec["id"] not in args.only:
                continue
            stage_files = files
            if spec.get("archive"):
                stage_files = {**files, **narc_children(rom, files[spec["archive"]])}
            level = build_slide(spec, rom, stage_files)
            ds.add_ds_player(level, rom, files, SCALE)
            target = args.output_dir / f"sm64ds_{spec['id']}_original.json"
            import_json_write(target, level, args.force)
            print(f"{target}: {len(level['meshes'][0]['triangles'])} triangles, {level['metadata']['coins']} coins")
    except (ds.FormatError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def import_json_write(path, level, force):
    import json
    import os
    import tempfile
    path = Path(path)
    if path.exists() and not force:
        raise ds.FormatError(f"Output exists: {path}; use --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf8") as stream:
            json.dump(level, stream, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


if __name__ == "__main__":
    sys.exit(main())
