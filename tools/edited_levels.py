"""Bring stages saved by the level editor (the mario-level-editor project) in as levels of this one.

The level editor writes a saved stage as the game's own data with the edits in it (its `stage-data.js`), and the
importers of this project read that data as they read the original. Nothing else is needed to edit a stage there and
join it with others here.

    python tools/edited_levels.py --list
    python tools/edited_levels.py galaxy/my-stage.json

The editor's folder is the MARIO_LEVEL_EDITOR variable, or `mario-level-editor` beside this project or in Downloads. The levels go to
levels/edited/, which Git ignores: they hold game data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
GAMES = {"galaxy": "galaxy", "sunshine": "sunshine", "sm64": "mario64", "sm64ds": "mario64_ds"}  # there: here
FOLDERS = {"bowser1": "bowser_1", "bowser2": "bowser_2", "bowser3": "bowser_3", "grounds": "castle_grounds",
           "castle": "castle_inside", "courtyard": "castle_courtyard"}  # the editor's name: the decompilation's
SM64_SCALE = 0.01


def editor_folder():
    """The level editor's folder, or None."""
    named = os.environ.get("MARIO_LEVEL_EDITOR")
    places = [Path(named)] if named else [ROOT.parent / "mario-level-editor", Path.home() / "Downloads/mario-level-editor"]
    return next((p for p in places if (p / "stage-data.js").is_file()), None)


def saved_file(editor, name):
    root = (Path(editor) / ".local/levels").resolve()
    path = (root / str(name)).resolve()
    if path.parent.parent != root or path.parent.name not in GAMES or path.suffix != ".json" or not path.is_file():
        raise ValueError("That stage is not in the level editor's folder")
    return path


def listing(editor):
    """What the editor has saved, newest first: file, name, game."""
    out = []
    for path in (Path(editor) / ".local/levels").glob("*/*.json") if editor else []:
        if path.parent.name not in GAMES:
            continue
        try:
            level = json.loads(path.read_text(encoding="utf-8"))
            out.append((path.stat().st_mtime, {"file": f"{path.parent.name}/{path.name}", "name": str(level["name"]),
                                               "game": GAMES[path.parent.name]}))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [item for _, item in sorted(out, key=lambda x: -x[0])]


# --- Galaxy -----------------------------------------------------------------------------------------------------------
def import_galaxy(data, folder):
    import import_galaxy as galaxy
    from galaxy_formats import rarc_files

    stage = data["stage"]
    # Named as the importer looks for them: StageData/<archive>.arc.
    edited = {Path(name).name.lower(): folder / name for name in data["files"]}

    class Edited(galaxy.GalaxyImporter):
        def _find(self, basename, category, required=False):
            if category == "stagedata" and basename.lower() in edited:
                return edited[basename.lower()]
            found = super()._find(basename, category)
            if not found and category == "objectdata" and other:  # an object of the other Galaxy game
                found = next((p for p in Path(other).glob(f"**/ObjectData/{basename}")), None)
            return found or super()._find(basename, category, required)

        def _archive(self, path):
            if path.is_relative_to(self.root):
                return super()._archive(path)
            if str(path) not in self.archives:
                content = path.read_bytes()
                self.archives[str(path)] = rarc_files(content)
                kind = "edited" if path in edited.values() else "other game"
                self.archive_manifest[str(path)] = {"path": f"{kind}/{path.name}", "bytes": len(content),
                                                    "sha256": hashlib.sha256(content).hexdigest()}
            return self.archives[str(path)]

    root, other = (data["sources"][k] for k in (("galaxy2", "galaxy") if stage["game"] == 2 else ("galaxy", "galaxy2")))
    if not root:
        raise ValueError("The level editor has no Galaxy files set")
    if not next(Path(root).rglob(f"{stage['galaxy']}Scenario.arc"), None):
        raise ValueError(f"{stage['galaxy']} is a zone, a part of a galaxy: edit it in the galaxy it belongs to")
    options = {"source_sweet_belt_rails": stage["galaxy"] == "BeltConveyerExGalaxy"}
    scenarios = None
    while True:
        importer = Edited(root, stage["galaxy"], scenarios=scenarios, **options)
        try:
            return importer.build()
        except galaxy.ImportFailure as error:  # a mission that starts in another way is left out, not the whole galaxy
            number = re.search(r"no active Mario StartInfo for scenario_(\d+)", str(error))
            scenarios = [int(row.get("ScenarioNo", 0)) for row in importer.selected]
            if not number or int(number[1]) not in scenarios or len(scenarios) < 2:
                raise
            scenarios.remove(int(number[1]))
            data["notes"].append(f"mission {number[1]} left out: it has no start of its own")


# --- Sunshine ---------------------------------------------------------------------------------------------------------
def import_sunshine(data, folder):
    import import_sunshine as sunshine
    import sms_equipment

    name = data["stage"]["scene"]
    scene = (folder / data["files"][0]).read_bytes()
    with sunshine.Image(Path(data["sources"]["sunshine"])) as image:
        files = sunshine.FileSystem(image)
        archive = files.read("data/stageArc.bin")
        info = {"source_image": {"game_id": files.game_id, "region_file": Path(data["sources"]["sunshine"]).name},
                "stage_contexts": sms_equipment.stage_archives(archive, sunshine.scan_nodes).get(name, []),
                "stage_archive_sha256": hashlib.sha256(archive).hexdigest(),
                "source_file": {"path": f"edited/{name}.szs", "bytes": len(scene), "sha256": hashlib.sha256(scene).hexdigest()}}
    main = "_ex" not in name
    return sunshine.build_level(name, scene, info, extra_actors=main, main_course=main)


# --- Mario 64 DS ------------------------------------------------------------------------------------------------------
def add_stars(level, collectibles):
    """Gives a stage read without its stars the ones in its data, each a mission; they are there from the start."""
    stars = [c for c in collectibles if c["kind"] == "star" and (c.get("source") or {}).get("star_id")]
    if not stars:
        return
    variants = []
    for star in sorted(stars, key=lambda c: c["source"]["star_id"]):
        name = f"star_{star['source']['star_id']}"
        if any(v["id"] == name for v in variants):
            name = f"{name}_{len(variants)}"
        level["collectibles"].append({"id": star["id"], "kind": "star", "position": star["position"], "radius": star["radius"],
                                      "value": 1, "variants": [name], "source": star["source"]})
        variants.append({"id": name, "name": f"Star {star['source']['star_id']}", "time_scale": 1.0, "goal_star": star["id"]})
    level["variants"] = variants
    level["default_variant"] = variants[0]["id"]


def import_ds(data, folder):
    import import_sm64ds as ds
    import import_sm64ds_slides as slides
    import import_sm64ds_stages as stages

    rom_path, overlay = folder / data["files"][0], data["stage"]["overlay"]
    ctx = stages.load_rom_context(rom_path)
    descriptor = ctx["decoded_overlays"][overlay], ctx["overlays"][overlay].ram_address
    name = next((s for s in stages.list_loose_stages(ctx) if list(stages.level_data.find_level_descriptor(
        *descriptor, [ctx["internal_ids"][p] for p in stages.stage_descriptor_files(s)]))), None)
    if name == "clock_tower":
        return ds.import_original_rom(rom_path, random_clock=True, source_actors="approximated")[0]
    spec = next((s for s in slides.SLIDES if s["stage"] == name or name is None and s.get("archive") and data["stage"]["number"] == 29), None)
    if spec is None and name is None:
        raise ValueError("The importers do not read the Versus stages and the Thwomp test map yet")
    if spec is None:
        level = stages.build_stage(ctx, name, display_name=dict(stages.MAIN_COURSES).get(name))
    else:
        files = ctx["files"]
        inside = {**files, **slides.narc_children(ctx["rom"], files[spec["archive"]])} if spec.get("archive") else files
        level = slides.build_slide(spec, ctx["rom"], inside)
        ds.add_ds_player(level, ctx["rom"], files, slides.SCALE)
    if name and not any(c["kind"] == "star" for c in level["collectibles"]):
        parsed = stages.read_stage_overlay(ctx, name)[0]
        found = ds.build_playable_entities(parsed, stages.SCALE)["collectibles"]
        add_stars(level, stages._rename_prefix(found, "ds_ttc_", f"ds_{name}_"))
    return level


# --- Mario 64 ---------------------------------------------------------------------------------------------------------
MACROS = {"mac": ("MACRO_OBJECT", "MACRO_OBJECT_WITH_BHV_PARAM"),
          "spc": ("SPECIAL_OBJECT", "SPECIAL_OBJECT_WITH_YAW", "SPECIAL_OBJECT_WITH_YAW_AND_PARAM")}


def plain_conditions(text):
    """`#if defined(VERSION_A) || defined(VERSION_B)` as the plain `#ifdef` that says the same of the American version."""
    def plain(match):
        return f"#{'ifdef' if 'VERSION_US' in re.findall(r'VERSION_[A-Z]+', match[0]) else 'ifndef'} VERSION_US"
    one = r"defined\s*\(\s*VERSION_[A-Z]+\s*\)"
    return re.sub(rf"^[ \t]*#[ \t]*if[ \t]+{one}(?:[ \t]*\|\|[ \t]*{one})*[ \t]*$", plain, text, flags=re.MULTILINE)


class CourseText:
    """The text files of one course's area, whose lines are changed as the edits say."""

    def __init__(self, source, level, area):
        import import_sm64 as base
        self.base, self.folder = base, FOLDERS.get(level, level)
        course = Path(source) / "levels" / self.folder
        area_folder = course / "areas" / str(area)
        self.files = {"obj": course / "script.c", "mac": area_folder / "macro.inc.c", "spc": area_folder / "collision.inc.c"}
        self.area, self.lines, self.calls, self.new = area, {}, {}, {"obj": [], "mac": [], "spc": []}
        self.constants = base.IntegerConstants("")
        for kind, path in self.files.items():
            text = base.resolve_conditionals(plain_conditions(path.read_text(encoding="utf-8-sig")), "us") if path.is_file() else ""
            self.lines[kind] = text.split("\n")
            if kind == "obj":
                self.calls[kind], self.start, _ = base.select_script_objects(text, self.folder, area)
            else:
                self.calls[kind] = [c for c in base.calls(text) if c.name in MACROS[kind]] if text else []

    def place(self, kind, call):
        first = 2 if kind == "mac" else 1
        return [self.constants.value(a) for a in call.args[first:first + 3]]

    def find(self, record):
        """The call of a record, by its number in the list; its place shows that both read the same list."""
        calls = self.calls[record["kind"]]
        call = calls[record["index"]] if record["index"] < len(calls) else None
        if call is None or self.place(record["kind"], call) != record["was"]:
            raise ValueError(f"{record['behaviour']} is not where the Mario 64 source of {self.folder} has it")
        return call

    def written(self, kind, call, to):
        """The call with the new place, turn, parameter and stars."""
        name, args = call.name, list(call.args)
        first = 2 if kind == "mac" else 1
        args[first:first + 3] = [str(v) for v in to["position"]]
        turn = to.get("turn")
        if kind == "obj":
            if turn:
                args[4:7] = [str(v) for v in turn]
            if "param" in to:
                args[7] = " | ".join(f"BPARAM{4 - i}({to['param'] >> 8 * i & 255})" for i in (3, 2, 1, 0) if to["param"] >> 8 * i & 255) or "0"
            if "acts" in to:
                name, args = "OBJECT_WITH_ACTS", args[:9] + [" | ".join(f"ACT_{n + 1}" for n in range(6) if to["acts"] >> n & 1) or "0"]
                if to["acts"] == 0x1F:
                    args[9] = "ALL_ACTS"
        elif kind == "mac":
            if turn:
                args[1] = str(turn[1] % 360)
            if "param" in to:
                name, args = "MACRO_OBJECT_WITH_BHV_PARAM", args[:5] + [str(to["param"])]
        else:
            if turn and len(args) > 4:
                args[4] = str(round(turn[1] % 360 * 256 / 360) & 255)
            if "param" in to and len(args) > 5:
                args[5] = str(to["param"])
        return self.base.Call(name, args, call.line)

    def put(self, kind, line, call):
        text = self.lines[kind][line - 1]
        # One object to a line, whatever comes before or after it stays.
        found = re.search(r"\b(?:MACRO_|SPECIAL_)?OBJECT\w*\s*\(", text)
        end = self.base.balanced_end(text, found.end() - 1) + 1 if found else 0
        if not found:
            raise ValueError(f"line {line} of the Mario 64 source of {self.folder} is not one object")
        rest = text[end:]
        self.lines[kind][line - 1] = text[:found.start()] + (f"{call.name}({', '.join(call.args)}){rest}" if call else rest.lstrip().removeprefix(","))

    def change(self, record):
        call = self.find(record)
        new = record["to"] and self.written(record["kind"], call, record["to"])
        self.put(record["kind"], call.line, new)
        return new

    def add(self, kind, call):
        self.new[kind].append(f"    {call.name}({', '.join(call.args)}),")

    def write(self):
        # New objects go in after the last lines that belong to the area.
        ends = {"obj": self.area_end, "mac": lambda: self.line_of("mac", r"\bMACRO_OBJECT_END\s*\("), "spc": lambda: self.line_of("spc", r"\bCOL_END\s*\(")}
        for kind, new in self.new.items():
            if new:
                at = ends[kind]()
                self.lines[kind][at:at] = new
        for kind, path in self.files.items():
            if path.is_file():
                path.write_text("\n".join(self.lines[kind]), encoding="utf-8")

    def line_of(self, kind, pattern, start=0):
        found = next((i for i in range(start, len(self.lines[kind])) if re.search(pattern, self.lines[kind][i])), None)
        if found is None:
            raise ValueError(f"The Mario 64 source of {self.folder} has no list to add this object to")
        return found

    def area_end(self):
        return self.line_of("obj", r"\bEND_AREA\s*\(", self.line_of("obj", rf"\bAREA\s*\(\s*(?:/\*.*?\*/)?\s*{self.area}\s*,"))


def edit_course(source, stage):
    """Applies the edits to the text files under `source`; returns the calls that were changed or added."""
    text, touched, others = CourseText(source, stage["level"], stage["area"]), [], {}
    copies = []
    for add in stage["added"]:  # read before anything moves
        like = add["like"]
        key = like["level"], like["area"]
        origin = text if key == (stage["level"], stage["area"]) else others.setdefault(key, CourseText(source, *key))
        copies.append((like["kind"], origin.written(like["kind"], origin.find(like), add["to"])))
    for record in stage["records"]:
        text.find(record)
        if "to" in record:
            touched.append(text.change(record))
    for kind, call in copies:
        text.add(kind, call)
        touched.append(call)
    text.write()
    return [call for call in touched if call]


def import_sm64(data, folder):
    import import_sm64_courses as courses
    import import_sm64_dynamic as clock
    import import_sm64_lll as volcano
    import import_sm64_rr as ride
    import import_sm64_slides as slides
    from sm64_responses import add_source_player

    stage, original = data["stage"], data["sources"]["sm64"]
    if not original or not Path(original).is_dir():
        raise ValueError("The level editor has no Mario 64 source set (sm64Source)")
    source = folder / "source"
    shutil.copytree(original, source, ignore=shutil.ignore_patterns(".git", "*.png", "*.aiff", "*.m64"))
    touched = edit_course(source, stage)
    level_name, area, offset = FOLDERS.get(stage["level"], stage["level"]), stage["area"], (0, 0, 0)
    slide = next((s for s in slides.SLIDES if s["level"] == level_name and area in s["areas"]), None)
    if slide:
        level = add_source_player(slides.build_slide(slide, source), source, SM64_SCALE)
        offset = slides.area_offsets(slide)[area]
    elif (level_name, area) == ("rr", 1):
        level = add_source_player(ride.import_rr(source), source, SM64_SCALE)
    elif (level_name, area) == ("ttc", 1):
        level = clock.import_ttc(source)
    elif (level_name, area) == ("lll", 2):
        level = volcano.import_lll_volcano(source)
    else:
        level = courses.import_course(source, level_name, area)
    if stage["start"]:
        x, y, z = (a + b for a, b in zip(stage["start"]["position"], offset))
        level["spawn"] = {"position": [x * SM64_SCALE, y * SM64_SCALE + 0.55, z * SM64_SCALE], "yaw": math.radians(stage["start"]["yaw"])}
        for variant in level.get("variants", []):
            variant.pop("spawn", None)
    unread = [r.get("args") for r in level["metadata"].get("import_report", {}).get("unsupported_records", [])]
    data["not_simulated"] = sorted({c.args[0 if c.name.startswith(("MACRO", "SPECIAL")) else 8] for c in touched if c.args in unread})
    return level


# --- All of them ------------------------------------------------------------------------------------------------------
IMPORTERS = {"galaxy": import_galaxy, "sunshine": import_sunshine, "sm64": import_sm64, "sm64ds": import_ds}


def not_simulated(data, level):
    """Objects the edits changed or added that this project's importers do not read."""
    if "not_simulated" in data:
        return data["not_simulated"]
    report = level.get("import_report") or level.get("metadata", {}).get("import_report", {})
    unread = report.get("unmapped_actor_counts", {})
    return sorted({c["name"] for c in data["changes"] if c["how"] != "removed" and c["name"] in unread})


@contextmanager
def stage_data(editor, saved):
    """The edited stage as the level editor writes it, in a folder that is gone afterwards."""
    with tempfile.TemporaryDirectory(prefix="edited-stage-") as name:
        folder = Path(name).resolve()
        try:
            run = subprocess.run(["node", str(Path(editor) / "stage-data.js"), str(saved), str(folder)], check=False, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=300)
        except FileNotFoundError as error:
            raise ValueError("Node.js is needed to read the level editor's stages") from error
        except subprocess.TimeoutExpired as error:
            raise ValueError("The level editor took too long") from error
        if run.returncode:
            raise ValueError(f"The level editor could not write this stage: {(run.stderr.strip() or 'no reason given').splitlines()[-1]}")
        yield json.loads((folder / "level.json").read_text(encoding="utf-8")), folder


def apply_player_physics(level, summary):
    """Apply aggregate gravityScale/jumpScale/runScale from stage-data.js onto Orbit's player_physics."""
    if not summary or not isinstance(summary, dict):
        return []
    notes = []
    pp = dict(level.get("player_physics") or {})
    grav = summary.get("gravityScale")
    jump = summary.get("jumpScale")
    run = summary.get("runScale")

    if isinstance(grav, (int, float)) and grav > 0 and grav != 1:
        pp["air_gravity_scale"] = round(float(pp.get("air_gravity_scale", 1.0)) * float(grav), 4)
        pp["long_jump_gravity_scale"] = round(float(pp.get("long_jump_gravity_scale", 1.0)) * float(grav), 4)
        for key in ("stationary_jump_response", "running_jump_response", "double_jump_response", "air_spin_response", "jump_response", "air_jump_response", "side_flip_response", "backflip_response"):
            resp = pp.get(key)
            if isinstance(resp, dict):
                resp = dict(resp)
                if isinstance(resp.get("gravity_scale"), (int, float)):
                    resp["gravity_scale"] = round(float(resp["gravity_scale"]) * float(grav), 4)
                elif isinstance(resp.get("vertical"), dict) and isinstance(resp["vertical"].get("gravity_scale"), (int, float)):
                    vert = dict(resp["vertical"])
                    vert["gravity_scale"] = round(float(vert["gravity_scale"]) * float(grav), 4)
                    resp["vertical"] = vert
                pp[key] = resp
        notes.append(f"gravityScale={grav} applied to player_physics")

    if isinstance(jump, (int, float)) and jump > 0 and jump != 1:
        speeds = pp.get("jump_speeds", [11.5, 13.0, 16.0])
        if isinstance(speeds, list) and len(speeds) == 3:
            pp["jump_speeds"] = [round(float(v) * float(jump), 4) for v in speeds]
        if any(isinstance(pp.get(k), dict) for k in ("stationary_jump_response", "running_jump_response", "jump_response", "air_jump_response")):
            notes.append(f"jumpScale={jump} applied to jump_speeds (measured jump response structs kept intact)")
        else:
            notes.append(f"jumpScale={jump} applied to jump_speeds")

    if isinstance(run, (int, float)) and run > 0 and run != 1:
        pp["run_speed"] = round(float(pp.get("run_speed", 10.0)) * float(run), 4)
        notes.append(f"runScale={run} applied to run_speed")

    if notes:
        level["player_physics"] = pp
    return notes


def convert(levels, name, editor=None, *, project_path=None, destination=None):
    """Imports the saved stage `name` (game/file.json) or an explicit `project_path` into levels/edited/."""
    editor = editor or editor_folder()
    if editor is None:
        raise ValueError("The level editor was not found: set MARIO_LEVEL_EDITOR to its folder")
    saved = Path(project_path).resolve() if project_path is not None else saved_file(editor, name)
    with stage_data(editor, saved) as (data, folder):
        try:
            level = IMPORTERS[data["game"]](data, folder)
        except (KeyError, IndexError, StopIteration, TypeError, OSError, OverflowError) as error:
            raise ValueError(f"{data['base']} cannot be imported: {type(error).__name__} {error}") from error
    stem = f"{data['game']}_{re.sub(r'[^a-z0-9]+', '_', saved.stem.lower()).strip('_')}"
    level.update(id=f"edited_{stem}", name=data["name"])
    notes = [*data["notes"], *apply_player_physics(level, data.get("playerPhysics"))]
    if left := not_simulated(data, level):
        notes.append("not simulated here: " + ", ".join(left))
    if not any(c["kind"] in ("star", "grand_star", "finish") for c in level.get("collectibles", [])):
        notes.append("it has no star to end at: add one in the level editor to join it")
    level["edited"] = {"base": data["base"], "changes": data["changes"], "notes": notes,
                       **({"playerPhysics": data["playerPhysics"]} if data.get("playerPhysics") else {})}
    from join_stages import write
    target = Path(destination).resolve() if destination is not None else Path(levels).resolve() / "edited" / f"{stem}_original.json"
    write(level, target)
    return target.relative_to(Path(levels).resolve()).as_posix(), notes


def import_batch(levels, manifest_or_dir, editor=None):
    """Imports an mle-rl-batch manifest (from mario-level-editor's batch.js) into levels/edited/<batch>/."""
    editor = editor or editor_folder()
    if editor is None:
        raise ValueError("The level editor was not found: set MARIO_LEVEL_EDITOR to its folder")
    target = Path(manifest_or_dir).resolve()
    manifest_path = target / "manifest.json" if target.is_dir() else target
    if not manifest_path.is_file():
        raise ValueError(f"Batch manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "mle-rl-batch":
        raise ValueError(f"Not an mle-rl-batch manifest: {manifest_path}")

    batch_root = manifest_path.parent
    batch_name = re.sub(r"[^a-z0-9_-]+", "_", batch_root.name.lower()).strip("_") or "batch"
    out_dir = Path(levels).resolve() / "edited" / batch_name
    out_dir.mkdir(parents=True, exist_ok=True)
    imported, failed = [], []
    for variant in manifest.get("variants", []):
        vid = variant.get("id", "variant")
        proj = batch_root / variant["projectFile"]
        dest = out_dir / f"{vid}_original.json"
        try:
            rel, notes = convert(levels, f"{manifest.get('game', 'galaxy')}/{vid}.json", editor=editor, project_path=proj, destination=dest)
            imported.append({"id": vid, "level": rel, "params": variant.get("params", {}), "notes": notes})
        except (ValueError, OSError, KeyError) as error:
            failed.append({"id": vid, "error": str(error)})

    out_manifest = {
        "format": "orbit-edited-batch",
        "version": 1,
        "source_manifest": str(manifest_path),
        "game": manifest.get("game"),
        "base": manifest.get("base"),
        "kind": manifest.get("kind"),
        "count": len(imported),
        "variants": imported,
        "failed": failed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    return out_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="GAME/FILE.json", help="stages saved by the level editor")
    parser.add_argument("--list", action="store_true", help="show the saved stages")
    parser.add_argument("--batch", metavar="PATH", help="import an mle-rl-batch manifest.json or folder")
    parser.add_argument("--levels", type=Path, default=ROOT / "levels")
    args = parser.parse_args()
    if args.batch:
        try:
            result = import_batch(args.levels, args.batch)
            print(f"Imported {result['count']} variant(s) ({len(result['failed'])} failed) -> {args.levels / 'edited'}")
            for err in result["failed"]:
                print(f"  FAILED {err['id']}: {err['error']}", file=sys.stderr)
            return 1 if result["failed"] and not result["count"] else 0
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 1
    if args.list or not args.stages:
        for item in listing(editor_folder()):
            print(f"{item['file']}  {item['name']}")
        return 0
    failed = 0
    for name in args.stages:
        try:
            file, notes = convert(args.levels, name)
            print(f"{args.levels / file}", *notes, sep="\n  ")
        except ValueError as error:
            failed = 1
            print(f"{name}: {error}", file=sys.stderr)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
