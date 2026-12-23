"""Enemies of Super Mario Galaxy that follow the rules of their own code (`Enemy.galaxy_actor`)."""
from pathlib import Path

from galaxy_formats import parse_kcl, rarc_files
from import_galaxy import add, apply, compose, flatten_rail, mul, rotation, signal_key, unit, vector

CLASSES = ("Karon", "HomingKiller", "MagnumKiller")
OBJECTS = Path(__file__).resolve().parents[1] / "local_assets" / "smg1" / "ObjectData" / "DATA" / "files" / "ObjectData"


def argument(record, index, default):
    value = int(record.get(f"Obj_arg{index}", -1))
    return default if value == -1 else value


def switch(obj, key):
    number = int(obj["record"].get(key, -1))
    return signal_key(obj["zone"], number) if number >= 0 else None


def actor(obj, rail=None, closed=False, scale=0.01):
    """The simulator's record of a placed enemy; `rail` is its way in the level's coordinates."""
    record = obj["record"]
    # The columns of its rotation are its right, up and front.
    up, front = (unit([row[axis] for row in obj["rotation"]]) for axis in (1, 2))
    entry = {"position": list(mul(obj["position"], scale)), "health": 1,
             "source": {"class": obj["name"], "classification": "source_rules",
                        "notice": "Moves by the rules of its own code (Petari), checked in Dolphin."}}
    if obj["name"] == "Karon":
        spec = {"kind": "karon", "front": list(front)}
        if rail:
            spec["rail"] = [list(point) for point in rail]
            if closed:
                spec["rail_loop"] = True
        if waits := switch(obj, "SW_A"):
            spec["waits"] = waits
        return {**entry, "kind": "goomba", "radius": 0.9, "galaxy_actor": spec}
    spec = {"kind": "killer", "front": list(front), "up": list(up),
            "start_distance": argument(record, 0, 2000) * scale, "turn": 1 - argument(record, 1, 3) * 1e-4}
    for key, index in (("straight", 2), ("wide", 3)):
        if argument(record, index, 0):
            spec[key] = True
    if obj["name"] == "MagnumKiller":
        spec["magnum"] = True
    if (size := float(record.get("scale_x", 1) or 1)) != 1:
        spec["scale"] = size
    if appears := switch(obj, "SW_APPEAR"):
        spec["appears"] = appears
    return {**entry, "kind": "bobomb", "radius": 0.7 * size, "galaxy_actor": spec}


def stored_rail(level, obj, scale=0.01):
    """The rail of an enemy of an imported level, from the tables that the import keeps."""
    number = int(obj["record"].get("CommonPath_ID", -1))
    tables = {table["path"].lower().split("/")[-1]: table["records"] for table in level["source_tables"][obj["zone"]]
              if table["category"] == "path"}
    info = next((row for row in tables.get("commonpathinfo", []) if int(row.get("l_id", -1)) == number), None)
    if number < 0 or info is None:
        return None, False
    # The placement gives back the rotation and the place of its zone.
    own = rotation(vector(obj["record"], "dir"))
    turn = compose(obj["rotation"], list(zip(*own)))
    moved = [a - b for a, b in zip(obj["position"], apply(turn, vector(obj["record"], "pos")))]
    closed = str(info.get("closed", "OPEN")).upper() in ("CLOSE", "CLOSED")
    points = tables.get(f"commonpathpointinfo.{int(info.get('no', number))}", [])
    return [mul(add(moved, apply(turn, point)), scale) for point in flatten_rail(points, closed)], closed


def thwomp(obj, shape, scale=0.01):
    """Dossun: a solid block that hangs above its place, falls, waits and rises (Petari's Dossun.cpp).

    Its warning animation takes 25 frames, and every part one frame more than its count, as recorded."""
    record = obj["record"]
    size = [float(record.get(f"scale_{axis}", 1) or 1) for axis in "xyz"]
    travel = argument(record, 0, 1000)
    warning = 25
    return {"id": f"{obj['id']}_collision_0", "variants": obj["variants"], "position": list(mul(obj["position"], scale)),
            "rotation": [0, 0, 0], "triangles": shape["triangles"],
            "vertices": [list(mul(apply(obj["rotation"], [a * b for a, b in zip(vertex, size)]), scale)) for vertex in shape["vertices"]],
            "surfaces": [f"KCL_GROUP_{group}" for group in shape["groups"]],
            "motion": {"kind": "ping_pong", "axis": list(unit([row[1] for row in obj["rotation"]])), "speed": 0.0,
                       "drop_cycle": {"travel": travel * scale, "above_frames": max(0, argument(record, 1, 180) - warning + 1) + 1 + warning,
                                      "fall_frames": travel // 30 + 1, "ground_frames": 121, "rise_frames": travel // 10 + 1}},
            "source": {"class": "Dossun", "classification": "source_rules",
                       "notice": "Cycle of its own code, checked in Dolphin. The game stops it while the camera does not see it."}}


def upgrade(level, objects=OBJECTS):
    """Give the enemies of an imported level their own rules in place of the markers."""
    blocks = [o for o in level.get("source_objects", []) if o.get("name") == "Dossun"]
    archive = Path(objects) / "Dossun.arc"
    if blocks and archive.is_file():
        shape = next(parse_kcl(data) for name, data in rarc_files(archive.read_bytes()).items() if name.lower().endswith(".kcl"))
        ids = {o["id"] for o in blocks}
        variants = {enemy["id"]: enemy["variants"] for enemy in level.get("enemies", [])}
        level["enemies"] = [enemy for enemy in level.get("enemies", []) if enemy["id"] not in ids]
        solid = {f"{i}_collision_0" for i in ids}
        level["meshes"] = [mesh for mesh in level.get("meshes", []) if mesh["id"] not in solid]
        level["meshes"] += [thwomp({**o, "variants": variants.get(o["id"], o["variants"])}, shape) for o in blocks]
    placed = {o["id"]: o for o in level.get("source_objects", []) if o.get("name") in CLASSES}
    for index, enemy in enumerate(level.get("enemies", [])):
        obj = placed.get(enemy["id"])
        if obj is not None:
            rail, closed = stored_rail(level, obj)
            level["enemies"][index] = {**{k: enemy[k] for k in ("id", "variants") if k in enemy}, **actor(obj, rail, closed)}
