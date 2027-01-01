"""Import local Super Mario Galaxy 1/2 collision geometry and placement tables.

This imports original data, not the original game runtime. Unsupported actor,
switch, animation and mission semantics remain explicitly listed in the report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from galaxy_formats import FormatError, parse_bck_turn, parse_bcsv, parse_kcl, rarc_files
from galaxy_rail import clipping_center, prominence_rail_frames
from galaxy_responses import (
    GALAXY_CRAWL_SPEED, GALAXY_POUND_TIMING, TWISTY_LONG_JUMP_SPIN, TWISTY_PARTIAL_WALK,
    add_measured_responses,
)

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ZERO = (0.0, 0.0, 0.0)
KNOWN = {
    "BeltConveyerExGalaxy": ("sweet_sweet_original", "Sweet Sweet Galaxy", [1]),
    "SecretAthleticGalaxy": ("twisty_trials_original", "Twisty Trials Galaxy", [1, 2]),
    "KoopaBattleVs3Galaxy": ("center_of_the_universe_original", "Bowser's Galaxy Reactor / Center of the Universe", [1]),
    "FactoryGalaxy": ("luigis_purple_coins_original", "Toy Time Galaxy - Luigi's Purple Coins", [5]),
    "MarioOnMarioGalaxy": ("luigis_purple_coin_chaos_original", "Mario Squared Galaxy - Luigi's Purple Coin Chaos", [2]),
}
# Purple Comet rules. The star of a purple-coin mission appears once this many
# coins are collected (PurpleCoinHolder::declarePowerStarCoin100 in Petari).
PURPLE_COIN_STAR_COUNT = 100
# Galaxy 1 stores no comet time limit in ScenarioData; these come from the Super
# Mario Wiki (external, not read from the disc). Galaxy 2 provides CometLimitTimer.
EXTERNAL_COMET_LIMIT_SECONDS = {("FactoryGalaxy", 5): 180}
CONTROL_HZ = 30
# Seconds the moving lights have run when Mario's entry state begins, as measured in the game.
CARRIER_START = {"KoopaBattleVs3Galaxy": 380 / 60}
# LiveActorUtil registers these resources in separate collision keepers.
# MarioCollision / Collision::checkStrikeBallToMap queries keeper 0 only.
AUXILIARY_COLLISION_CATEGORIES = {"sunshade": 1, "watersurface": 2, "movelimit": 3}
COLLAPSE_FRAMES = 140  # CollapsePlane::sDefaultCollapseTime (Petari), counted in 60 Hz frames
GROUND_ON_MOVE = {"LavaBreakRockB", "LavaBreakRockC", "LavaBreakRockD"}  # NameObjFactory: AnmModelGroundOnMove
CLONE_DELAY_SECONDS = 5.0  # assumption: the original delay of the chasing clones is not known
PETARI_SOURCE = "https://github.com/SMGCommunity/Petari/blob/b135d455de9bb5ed32ceaa80ee49dfcbed0526c0/src/Game/"
FIELD_NAMES = [
    "ScenarioName", "PowerStarType", "AppearPowerStarObj", "Comet", "MarioNo",
    "ShapeModelNo", "RotateSpeed", "RotateAxis", "RotateAngle", "RotateAccelType",
    "RotateStopTime", "RotateType", "MoveConditionType", "SignMotionType", "no",
    "closed", "type", "Floor_code", "Wall_code", "Sound_code", "Camera_id",
    *[f"path_arg{i}" for i in range(8)], *[f"point_arg{i}" for i in range(8)],
    *[f"pnt{i}_{axis}" for i in range(3) for axis in "xyz"],
    "PosName", "MapParts_ID", "Obj_ID", "ChildObjId",
]


class ImportFailure(ValueError):
    pass


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def mul(v, s):
    return tuple(x * s for x in v)


def apply(matrix, vector):
    return tuple(sum(matrix[i][j] * vector[j] for j in range(3)) for i in range(3))


def compose(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def rotation(degrees):
    """Nintendo SRT convention: apply X, then Y, then Z to column vectors."""
    x, y, z = map(math.radians, degrees)
    sx, cx, sy, cy, sz, cz = math.sin(x), math.cos(x), math.sin(y), math.cos(y), math.sin(z), math.cos(z)
    rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    return compose(rz, compose(ry, rx))


def euler_xyz(matrix):
    """Convert a rotation matrix to the runtime's intrinsic XYZ Euler angles."""
    y = math.asin(max(-1.0, min(1.0, matrix[0][2])))
    if abs(math.cos(y)) > 1e-7:
        return [math.atan2(-matrix[1][2], matrix[2][2]), y, math.atan2(-matrix[0][1], matrix[0][0])]
    return [math.atan2(matrix[2][1], matrix[1][1]), y, 0.0]


def vector(record, prefix, default=0.0):
    return tuple(float(record.get(f"{prefix}_{axis}", default)) for axis in "xyz")


def unit(vector_):
    norm = math.sqrt(sum(v * v for v in vector_))
    return mul(vector_, 1 / norm) if norm > 1e-10 else ZERO


def active_layer(layer, mask):
    layer = layer.lower()
    if layer == "common":
        return True
    return len(layer) == 6 and layer.startswith("layer") and "a" <= layer[-1] <= "p" and bool(int(mask) & (1 << (ord(layer[-1]) - ord("a"))))


def slug(name):
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(name)).strip("_").lower()


def parabolic_flight(start, end, maximum, samples=128):
    """Petari ParabolicPath::initFromMaxHeight / MathUtil's quadratic parameters."""
    delta=add(end,mul(start,-1));up=add(maximum,mul(end,-1))
    length=math.sqrt(sum(x*x for x in up))
    if length<1e-8:
        raise ImportFailure("Launch-star parabola has no up direction")
    up=mul(up,1/length)
    height=sum(a*b for a,b in zip(up,add(maximum,mul(start,-1))))
    final=sum(a*b for a,b in zip(up,delta))
    horizontal=add(delta,mul(up,-final))
    discriminant=height*(height-final)
    if discriminant<=0:
        acceleration,velocity=-height,final+height
    elif abs(final)<.0001:
        acceleration,velocity=-4*height,4*height
    else:
        root=math.sqrt(discriminant)
        t=next((r for r in ((height+root)/final,(height-root)/final) if 0<=r<=1),1)
        acceleration=-height/(t*t);velocity=-2*t*acceleration
    return [add(start,add(mul(horizontal,t/samples),mul(up,(t/samples)*(velocity+acceleration*t/samples)))) for t in range(samples+1)]


def variant_id(galaxy, number):
    if galaxy == "SecretAthleticGalaxy" and number in (1, 2):
        return "spinning_spinning" if number == 1 else "double_time"
    return f"scenario_{number}"


def signal_key(zone, number):
    """Galaxy stage-switch scope: ids below 1000 are per zone, 1000+ are global (id - 1000)."""
    number = int(number)
    return f"global:{number - 1000}" if number >= 1000 else f"{zone}:{number}"


def optional_arg(record, index, default):
    """Mirror JMapUtil getJMapInfoArgNNoInit: a missing or -1 argument keeps the default."""
    value = record.get(f"Obj_arg{index}", -1)
    return default if value is None or int(value) == -1 else int(value)


def angular_speed(record):
    raw = float(record.get("RotateSpeed", 0))
    angle = float(record.get("RotateAngle", 0))
    if raw == -1 or angle < 0:
        return 0.0
    if int(record.get("RotateAccelType", 0)) == 2:
        return math.radians(angle / raw) * 60 if raw else 0.0
    return math.radians(raw * 0.01) * 60.0


def rail_controls(points, closed=False):
    if len(points) < 2:
        return []
    ordered = sorted(points, key=lambda row: int(row.get("id", 0)))
    pairs = list(zip(ordered, ordered[1:]))
    if closed:
        pairs.append((ordered[-1], ordered[0]))
    return [(vector(first, "pnt0"), vector(first, "pnt2"), vector(second, "pnt1"), vector(second, "pnt0"))
            for first, second in pairs]


def flatten_rail(points, closed=False, steps=16):
    """Sample source cubic handles; return native-unit points in zone space."""
    controls = rail_controls(points, closed)
    if not controls:
        return []
    output = [controls[0][0]]
    for a, b, c, d in controls:
        for step in range(1, steps + 1):
            t = step / steps
            weights = ((1 - t)**3, 3 * (1 - t)**2 * t, 3 * (1 - t) * t * t, t**3)
            point = tuple(sum(weight * control[i] for weight, control in zip(weights, (a, b, c, d))) for i in range(3))
            if math.dist(point, output[-1]) > 1e-8:
                output.append(point)
    return output


def rail_endpoint_directions(points, closed=False):
    """RailPart/BezierRail endpoint derivatives and their 0.01-parameter fallback."""
    controls = rail_controls(points, closed)
    if not controls:
        raise ImportFailure("rail needs at least two points")
    def endpoint(control, end):
        a, b, c, d = control
        linear = all(abs(x-y) <= 0.1 for x, y in zip(a, b)) and all(abs(x-y) <= 0.1 for x, y in zip(c, d))
        delta = add(d, mul(a, -1)) if linear else mul(add(d, mul(c, -1)) if end else add(b, mul(a, -1)), 3)
        if not linear and all(abs(x) <= 0.001 for x in delta):
            def at(t):
                weights = ((1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t*t, t**3)
                return tuple(sum(w*p[i] for w, p in zip(weights, (a,b,c,d))) for i in range(3))
            delta = add(at(1 if end else .01), mul(at(.99 if end else 0), -1))
        length = math.sqrt(sum(x*x for x in delta))
        if length <= 1e-10:
            raise ImportFailure("degenerate rail endpoint direction")
        return mul(delta, 1/length)
    start = endpoint(controls[0], False)
    # BezierRail normalizes the closed rail's total length back to coordinate zero.
    return start, start if closed else endpoint(controls[-1], True)


def project_rail(points, position):
    best, phase, traversed = None, 0.0, 0.0
    for first, second in zip(points, points[1:]):
        delta = tuple(b - a for a, b in zip(first, second))
        length2 = sum(v * v for v in delta)
        if length2 < 1e-12:
            continue
        t = max(0.0, min(1.0, sum((p - a) * v for p, a, v in zip(position, first, delta)) / length2))
        projected = add(first, mul(delta, t))
        distance = math.dist(projected, position)
        if best is None or distance < best[0]:
            best = (distance, projected)
            phase = traversed + t * math.sqrt(length2)
        traversed += math.sqrt(length2)
    if best is None:
        raise ImportFailure("rail has no non-degenerate segments")
    return phase, tuple(p - q for p, q in zip(position, best[1])), traversed


def _evaluate_gravity_fields(fields, point):
    """Evaluate highest-priority active static gravity unit vector at ``point``, or None."""
    best_priority = None
    total = [0.0, 0.0, 0.0]
    px, py, pz = point
    for field in fields:
        shape = field.get("region_shape", "sphere")
        center = field.get("region_center") or field.get("center", [0.0, 0.0, 0.0])
        dx, dy, dz = px - center[0], py - center[1], pz - center[2]
        if shape == "sphere":
            r = float(field.get("radius", 0.0))
            if dx * dx + dy * dy + dz * dz > r * r:
                continue
        elif shape == "box":
            rx, ry, rz = field.get("rotation", [0.0, 0.0, 0.0])
            cx, sx = math.cos(-rx), math.sin(-rx)
            cy, sy = math.cos(-ry), math.sin(-ry)
            cz, sz = math.cos(-rz), math.sin(-rz)
            # Inverse of Rx*Ry*Rz is Rz(-rz)*Ry(-ry)*Rx(-rx)
            ly = cx * dy - sx * dz
            lz = sx * dy + cx * dz
            lx = cy * dx + sy * lz
            lz2 = -sy * dx + cy * lz
            lx2 = cz * lx - sz * ly
            ly2 = sz * lx + cz * ly
            hx, hy, hz = field.get("half_extents", [1.0, 1.0, 1.0])
            if abs(lx2) > hx or abs(ly2) > hy or abs(lz2) > hz:
                continue
        elif shape == "cylinder":
            r = float(field.get("radius", 0.0))
            hy = float(field.get("half_extents", [r, r, r])[1])
            if dx * dx + dz * dz > r * r or abs(dy) > hy:
                continue
        kind = field.get("kind", "uniform")
        if kind == "uniform":
            vec = list(field.get("vector", [0.0, -1.0, 0.0]))
        elif kind == "point":
            c = field.get("center", [0.0, 0.0, 0.0])
            vec = [c[0] - px, c[1] - py, c[2] - pz]
            if field.get("inverse"):
                vec = [-v for v in vec]
        else:
            vec = list(field.get("vector", [0.0, -1.0, 0.0]))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm < 1e-9:
            continue
        unit = [v / norm for v in vec]
        prio = int(field.get("priority", 0))
        if best_priority is None or prio > best_priority:
            best_priority = prio
            total = unit
        elif prio == best_priority:
            total = [a + b for a, b in zip(total, unit)]
    if best_priority is None:
        return None
    norm = math.sqrt(sum(v * v for v in total))
    return [v / norm for v in total] if norm > 1e-9 else None


class GalaxyImporter:
    def __init__(self, root, galaxy, *, scale=0.01, scenarios=None, all_scenarios=False,
                 source_lava_rail=False, source_lava_fire=False, electric_post_push=False,
                 source_cloud_footprint=False, source_screw_switches=False, measured_cloud_timing=False,
                 source_sweet_entrance_rail=False, source_flip_panels=False, active_enemies=False,
                 instant_inferno=False, source_sweet_belt_rails=False):
        self.root = Path(root).resolve()
        self.galaxy = galaxy
        self.source_lava_rail = source_lava_rail
        self.source_lava_fire = source_lava_fire
        self.electric_post_push = electric_post_push
        self.source_cloud_footprint = source_cloud_footprint
        self.source_screw_switches = source_screw_switches
        self.measured_cloud_timing = measured_cloud_timing
        self.source_sweet_entrance_rail = source_sweet_entrance_rail
        self.source_sweet_belt_rails = source_sweet_belt_rails
        self.source_flip_panels = source_flip_panels
        self.active_enemies = active_enemies
        self.instant_inferno = instant_inferno
        self.shadow_gravity_fields = []
        self.scale = float(scale)
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ImportFailure("scale must be finite and positive")
        if not self.root.is_dir():
            raise ImportFailure(f"extracted filesystem does not exist: {self.root}")
        self.index = {}
        for path in self.root.rglob("*"):
            if path.is_file() and path.suffix.lower() == ".arc":
                self.index.setdefault(path.name.lower(), []).append(path)
        self.archives = {}
        self.archive_manifest = {}
        self.zone_tables = {}
        self.instances = {}
        self.warnings = []
        self.unsupported = Counter()
        self.mesh_sources = []
        self.auxiliary_collision_sources = []
        self.field_extras = {}
        self.asset_cache = {}
        self.game = 2 if self._find(f"{galaxy}Map.arc", "stagedata") else 1
        if source_lava_fire and self.game != 1:
            raise ImportFailure("--source-lava-fire currently requires a Galaxy 1 extraction")
        scenario_path = self._find(f"{galaxy}Scenario.arc", "stagedata", required=True)
        archive = self._archive(scenario_path)
        zone_data = self._suffix(archive, "zonelist.bcsv")
        self.zones = [str(row["ZoneName"]) for row in parse_bcsv(zone_data)]
        self.scenarios = parse_bcsv(self._suffix(archive, "scenariodata.bcsv"), [*FIELD_NAMES, *self.zones])
        if not self.scenarios:
            raise ImportFailure("ScenarioData is empty")
        desired = scenarios
        if desired is None and not all_scenarios and galaxy in KNOWN:
            desired = KNOWN[galaxy][2]
        available = {int(row.get("ScenarioNo", i + 1)) for i, row in enumerate(self.scenarios)}
        if desired is not None and not set(desired) <= available:
            raise ImportFailure(f"unknown scenario numbers: {sorted(set(desired) - available)}")
        self.selected = [row for i, row in enumerate(self.scenarios) if desired is None or int(row.get("ScenarioNo", i + 1)) in desired]

    def _find(self, basename, category, required=False):
        candidates = [p for p in self.index.get(basename.lower(), []) if category in [part.lower() for part in p.parts]]
        if not candidates and required:
            raise ImportFailure(f"missing {category}/{basename} under {self.root}")
        if len(candidates) > 1:
            raise ImportFailure(f"ambiguous {basename}: {candidates}")
        return candidates[0] if candidates else None

    def _archive(self, path):
        key = str(path)
        if key not in self.archives:
            data = path.read_bytes()
            self.archives[key] = rarc_files(data)
            self.archive_manifest[key] = {
                "path": str(path.relative_to(self.root)).replace("\\", "/"),
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            }
        return self.archives[key]

    @staticmethod
    def _suffix(archive, suffix):
        matches = [data for name, data in archive.items() if name.lower().endswith(suffix.lower())]
        if len(matches) != 1:
            raise ImportFailure(f"expected one archive member ending with {suffix}, found {len(matches)}")
        return matches[0]

    def _tables(self, zone):
        if zone in self.zone_tables:
            return self.zone_tables[zone]
        main = self._find(f"{zone}Map.arc", "stagedata") or self._find(f"{zone}.arc", "stagedata", required=True)
        paths = [main]
        if self.game == 2:
            paths += [p for suffix in ("Design", "Sound", "Demo") if (p := self._find(f"{zone}{suffix}.arc", "stagedata"))]
        tables = []
        for path in paths:
            for name, data in self._archive(path).items():
                parts = name.replace("\\", "/").split("/")
                if "jmp" not in [part.lower() for part in parts]:
                    continue
                j = next(i for i, part in enumerate(parts) if part.lower() == "jmp")
                parts = parts[j + 1:]
                if len(parts) < 2:
                    continue
                category = parts[0].lower()
                layer = parts[1].lower() if len(parts) >= 3 else "common"
                try:
                    rows = parse_bcsv(data, [*FIELD_NAMES, *self.zones])
                except FormatError as exc:
                    raise ImportFailure(f"{path.name}:{name}: {exc}") from exc
                tables.append({"archive": path.name, "path": name, "category": category,
                               "layer": layer, "type": parts[-1].lower().split(".")[0], "records": rows})
        self.zone_tables[zone] = tables
        return tables

    def _walk(self, zone, scenario, parent_r=IDENTITY, parent_t=ZERO, instance="root", ancestry=()):
        if zone in ancestry:
            raise ImportFailure(f"cyclic zone placement: {' -> '.join((*ancestry, zone))}")
        mask = int(scenario.get(zone, 0))
        number = int(scenario["ScenarioNo"])
        variant = variant_id(self.galaxy, number)
        for table in self._tables(zone):
            if not active_layer(table["layer"], mask):
                continue
            for index, row in enumerate(table["records"]):
                if not all(f"pos_{axis}" in row for axis in "xyz"):
                    continue
                local_position = vector(row, "pos")
                world_position = add(parent_t, apply(parent_r, local_position))
                world_rotation = compose(parent_r, rotation(vector(row, "dir")))
                context = f"{instance}/{zone}/{table['archive']}/{table['path']}/{index}"
                if table["type"] == "stageobjinfo":
                    child = str(row.get("name", ""))
                    if child not in self.zones:
                        raise ImportFailure(f"unregistered child zone: {child}")
                    self._walk(child, scenario, world_rotation, world_position, context, (*ancestry, zone))
                    continue
                if context not in self.instances:
                    name = str(row.get("name", table["type"]))
                    identifier = slug(name) + "_" + hashlib.sha1(context.encode()).hexdigest()[:12]
                    self.instances[context] = {
                        "id": identifier, "name": name, "zone": zone, "table": table["path"],
                        "archive": table["archive"], "table_type": table["type"], "index": index,
                        "variants": [], "position": world_position, "rotation": world_rotation,
                        "zone_rotation": parent_r, "zone_translation": parent_t, "record": row,
                    }
                self.instances[context]["variants"].append(variant)

    def _assembly_home(self, obj):
        """NamePosHolder/JMapLinkInfo: match zone instance, link table and l_id."""
        for candidate in self.instances.values():
            row = candidate["record"]
            if candidate["table_type"] != "generalposinfo" or row.get("PosName") != "\u5408\u4f53\u30d6\u30ed\u30c3\u30af\u6545\u90f7\u70b9":
                continue
            links = [(key,kind) for key,kind in (("MapParts_ID","mappartsinfo"),("Obj_ID","objinfo"),("ChildObjId","childobjinfo")) if int(row.get(key,-1)) >= 0]
            if links:
                key,kind=links[0]
                if (obj["table_type"] != kind or int(obj["record"].get("l_id",-1)) != int(row[key])
                    or obj["zone"] != candidate["zone"] or obj["zone_translation"] != candidate["zone_translation"]
                    or obj["zone_rotation"] != candidate["zone_rotation"]):
                    continue
            return candidate
        return None

    def _collision(self, obj):
        name = obj["name"]
        shape = int(obj["record"].get("ShapeModelNo", -1))
        candidates = ([f"{name}{shape:02d}"] if shape >= 0 else []) + [name]
        archive_path = next((p for candidate in candidates if (p := self._find(candidate + ".arc", "objectdata"))), None)
        if archive_path is None:
            return []
        cache_key = str(archive_path)
        if cache_key not in self.asset_cache:
            archive = self._archive(archive_path)
            parts = []
            for filename, data in archive.items():
                if not filename.lower().endswith(".kcl"):
                    continue
                try:
                    parsed = parse_kcl(data)
                except FormatError as exc:
                    raise ImportFailure(f"{archive_path.name}:{filename}: {exc}") from exc
                pa_suffix = str(Path(filename).with_suffix(".pa")).replace("\\", "/").lower()
                pa = next((value for key, value in archive.items() if key.lower() == pa_suffix), None)
                attributes = parse_bcsv(pa, FIELD_NAMES) if pa is not None else []
                parts.append((filename, parsed, attributes))
            self.asset_cache[cache_key] = parts
        result = []
        object_scale = vector(obj["record"], "scale", 1.0)
        for part_index, (filename, parsed, attributes) in enumerate(self.asset_cache[cache_key]):
            category = AUXILIARY_COLLISION_CATEGORIES.get(Path(filename).stem.lower(), 0)
            if category:
                self.auxiliary_collision_sources.append({
                    "object_id": obj["id"], "archive": archive_path.name, "member": filename,
                    "category": category, "triangles": len(parsed["triangles"]),
                    "notice": "Separate source collision keeper; excluded from Mario's solid map collision.",
                })
                continue
            vertices = [mul(apply(obj["rotation"], tuple(a * b for a, b in zip(vertex, object_scale))), self.scale) for vertex in parsed["vertices"]]
            triangles = parsed["triangles"]
            if math.prod(object_scale) < 0:
                triangles = [[tri[0], tri[2], tri[1]] for tri in triangles]
            surfaces = []
            for group in parsed["groups"]:
                attribute = attributes[group] if 0 <= group < len(attributes) else {}
                floor = attribute.get("Floor_code", 0)
                if floor in (1, "Death"):
                    surface = "SURFACE_DEATH_PLANE"
                elif floor in (4, "DamageNormal"):
                    surface = "SURFACE_DAMAGE_NORMAL"
                elif floor in (10, "DamageFire"):
                    surface = "SURFACE_BURNING"
                elif floor in (12, "FireDance"):
                    surface = "SURFACE_DAMAGE_FIRE_DANCE"
                    self.warnings.append(f"{obj['id']}: PA FireDance uses generic damage; original fire reaction is not ported")
                elif floor in (15, "DamageElectric"):
                    surface = "SURFACE_DAMAGE_ELECTRIC"
                elif floor in (24, "Needle"):
                    surface = "SURFACE_NEEDLE"
                elif floor in (25, "SinkDeath"):
                    surface = "SURFACE_SINK_DEATH"
                elif floor in (31, "SinkDeathMud"):
                    surface = "SURFACE_SINK_DEATH_MUD"
                elif floor in (18, "SinkPoison"):
                    surface = "SURFACE_SINK_DEATH_POISON"
                    self.warnings.append(f"{obj['id']}: PA SinkPoison is lethal on contact, following the description of Galaxy 2's poison floor; "
                                         "Galaxy 1's poison swamp may behave differently")
                else:
                    # Wall codes NotWallJump and NoAction (Petari CollisionCode.cpp).
                    bare = attribute.get("Wall_code", 0) in (1, 8, "NotWallJump", "NoAction")
                    surface = f"KCL_NO_WALL_JUMP_{group}" if bare else f"KCL_GROUP_{group}"
                surfaces.append(surface)
            mesh = {"id": f"{obj['id']}_collision_{part_index}", "vertices": vertices,
                    "triangles": triangles, "surfaces": surfaces, "variants": obj["variants"],
                    "position": mul(obj["position"], self.scale), "rotation": [0, 0, 0]}
            motion = self._motion(obj) or self._rolls(obj)
            if motion:
                mesh["motion"] = motion
            elif name.startswith("AssemblyBlock"):
                # Petari AssemblyBlock.cpp: waits at a home point (the linked name position, by default +1000 units in Y and Z),
                # assembles in 10 frames when Mario is within Obj_arg0 units (default: twice the model's bounding radius), and
                # either vanishes Obj_arg1 frames later (default 300) when Obj_arg7 == 0 or flies back once Mario is 50 units farther.
                row = obj["record"]
                radius = max((math.sqrt(sum(c * c for c in v)) for v in vertices), default=1.0)
                search = optional_arg(row, 0, -1)
                named = self._assembly_home(obj)
                home = named["position"] if named else add(obj["position"],(0.0,1000.0,1000.0))
                home_rotation = named["rotation"] if named else IDENTITY
                relative = compose(home_rotation, tuple(zip(*obj["rotation"])))
                assembly = {"home_offset": mul(add(home,mul(obj["position"],-1)),self.scale),
                            "home_rotation": euler_xyz(relative), "float_speed": math.radians(0.1*60),
                            "float_axis": [0,-1,0], "float_unit": self.scale,
                            "search_distance": search * self.scale if search > 0 else 2.0 * radius,
                            "source": {"class": name, "obj_arg0": search, "obj_arg1": optional_arg(row, 1, 300),
                                       "obj_arg7": optional_arg(row, 7, -1),
                                       "home_source": named["id"] if named else "default_world_offset",
                                       "notice": "Linked GeneralPos/JMapLinkInfo home and orientation; local XYZ float rotation and accumulated sin-degree bob. Rotation sign is seeded per simulator part, not the complete game's RNG."}}
                if optional_arg(row, 7, -1) == 0:
                    assembly["timer_seconds"] = optional_arg(row, 1, 300) / 60.0
                if int(row.get("SW_SLEEP", -1)) >= 0:
                    assembly["sleep_signal"] = signal_key(obj["zone"], row["SW_SLEEP"])
                mesh["assembly"] = assembly
            elif name == "CollapsePlane":
                # Petari CollapsePlane.cpp: Obj_arg0 frames (default 140) after the player stands on it, at 60 Hz; it never returns.
                frames = optional_arg(obj["record"], 0, COLLAPSE_FRAMES)
                # Keep the actor axes for joint-plane X/Z shrinking; other actors
                # retain their existing pre-rotated collision representation.
                mesh["vertices"] = [mul(tuple(a * b for a, b in zip(vertex, object_scale)), self.scale) for vertex in parsed["vertices"]]
                mesh["rotation"] = euler_xyz(obj["rotation"])
                mesh["collapse"] = {"seconds": frames / 60.0, "shrink_to": 0.3,
                                    "source": {"class": "CollapsePlane", "frames": frames,
                                               "rules": [PETARI_SOURCE + "MapObj/CollapsePlane.cpp"],
                                               "notice": "Source local X/Z scale 1 - 0.7 * elapsed / duration, with permanent collision removal. Native substep timing; star-pointer pause, AnimScaleController and effects are not ported."}}
            result.append(mesh)
            self.mesh_sources.append({"mesh_id": mesh["id"], "object_id": obj["id"],
                                      "archive": archive_path.name, "member": filename,
                                      "groups": parsed["groups"], "attributes": attributes,
                                      "metadata": parsed["metadata"]})
        return result

    def _rolls(self, obj):
        """Rocks that play their Move.bck once Mario stands on them (Petari AnmModelGroundOnMove)."""
        name = obj["name"]
        if name not in GROUND_ON_MOVE:
            return None
        archive = self._archive(self._find(f"{name}.arc", "objectdata", required=True))
        try:
            axis, angles = parse_bck_turn(self._suffix(archive, "Move.bck"))
        except FormatError as exc:
            self.warnings.append(f"{obj['id']}: stays at its place, its Move.bck is not ported ({exc})")
            return None
        # Measured in Dolphin: the first angle still holds three 60 Hz frames after the control in which he lands.
        last = len(angles) - 1
        turned = [math.radians(angles[min(max(frame, 0), last)]) for frame in range(-3, last + 2, 2)]
        return {"kind": "rotate", "speed": 0.0, "phase": 0.0,
                "axis": apply(obj["rotation"], tuple(1.0 if i == axis else 0.0 for i in range(3))),
                "sampled_rotation": {"angles": turned, "cycle_start": len(turned) - 1, "on_contact": True}}

    def _motion(self, obj, handled=()):
        row = obj["record"]
        if obj["table_type"] != "mappartsinfo":
            return None
        if obj["name"].startswith("LavaFloatingStep"):
            # These do not use the generic rotation fields. They sink under Mario (src/sim/lava_step.rs).
            return {"kind": "rotate", "axis": apply(obj["rotation"], (0.0, -1.0, 0.0)), "speed": 0.0,
                    "phase": 0.0, "lava_step": True}
        speed = angular_speed(row)
        path = self._rail(obj)
        if speed == 0 and path is None:
            return None
        axis_no = int(row.get("RotateAxis", 0))
        axis_no = axis_no if 0 <= axis_no <= 2 else 0
        axis = apply(obj["rotation"], tuple(1.0 if i == axis_no else 0.0 for i in range(3)))
        unported = []
        if float(row.get("RotateAngle", 0)) > 0:
            unported.append("RotateAngle stop state machine")
        if int(row.get("MoveConditionType", 0)) != 0:
            unported.append("MoveConditionType")
        if int(row.get("SignMotionType", 0)) != 0:
            unported.append("SignMotionType")
        motion = {"kind": "rotate", "axis": axis, "speed": speed, "phase": 0.0}
        if path is not None:
            info, points, curve = path
            speeds = [float(p.get("point_arg0", -1)) for p in points]
            usable = [s for s in speeds if s > 0]
            if usable:
                path_speed = usable[0] * self.scale * 60.0
                if int(points[0].get("point_arg7", 0)) == 1:
                    path_speed = sum(math.dist(a, b) for a, b in zip(curve, curve[1:])) / (usable[0] / 60.0)
                phase, offset, length = project_rail(curve, mul(obj["position"], self.scale))
                # The belt pieces move to the rail itself (MapPartsRailMover::moveToInitPos). Those of
                # the first belt are placed 20 source units off it, those of the last up to 41.
                on_rail = self.source_sweet_belt_rails or (
                    self.source_sweet_entrance_rail and int(row.get("CommonPath_ID", -1)) == 0)
                if (on_rail and obj["zone"] == "BeltConveyerExGalaxy"
                        and obj["name"].startswith("HoleBeltConveyerParts")):
                    offset = (0.0, 0.0, 0.0)
                loop = str(info.get("closed", "OPEN")).upper() in ("CLOSE", "CLOSED") or int(info.get("path_arg1", -1)) == 2
                motion.update(path=curve, path_speed=path_speed, path_phase=min(phase, max(0, length - 1e-6)) if loop else phase,
                              path_loop=loop, path_offset=offset)
                unported += self._rail_extras(obj, info, points, curve, motion, speeds, handled)
            else:
                self.warnings.append(f"{obj['id']}: source rail has no explicit positive speed; retained without invented translation")
        if unported:
            self.warnings.append(f"{obj['id']}: {', '.join(unported)} present in the source record but not ported; "
                                 "the platform moves continuously")
        return motion

    def _rail_extras(self, obj, info, points, curve, motion, speeds, handled=()):
        """Port MapPartsRailMover stop times; return the rail features that remain unported."""
        row, unported = obj["record"], []
        if len({s for s in speeds if s > 0}) > 1:
            unported.append("per-point rail speeds")
        if any(int(p.get("point_arg1", -1)) > 0 for p in points):
            unported.append("rail acceleration time")
        if int(info.get("path_arg1", -1)) in (0, 3):
            unported.append(f"MoveStopType {int(info['path_arg1'])}")
        if int(info.get("path_arg4", -1)) not in (-1, 0):
            unported.append("RailInitPosType")
        for key in ("SW_A", "SW_B", "SW_APPEAR", "SW_DEAD", "SW_SLEEP"):
            if int(row.get(key, -1)) >= 0 and key not in handled:
                unported.append(f"{key} start/appear switch")
        stops = [(k, int(p.get("point_arg5", -1))) for k, p in enumerate(sorted(points, key=lambda r: int(r.get("id", 0))))]
        stops = [(k, frames) for k, frames in stops if frames > 0]
        if stops:
            if motion["path_loop"]:
                unported.append("stop times on a looping rail")
            else:
                ordered = sorted(points, key=lambda r: int(r.get("id", 0)))
                pauses = []
                for k, frames in stops:
                    if k in (0, len(ordered) - 1):
                        # At an end the mover stops on arrival and again as it leaves. The lights of
                        # Bowser's Galaxy Generator stand there twice the rail's time and two frames.
                        frames = 2 * frames + 2
                    position = mul(add(obj["zone_translation"], apply(obj["zone_rotation"], vector(ordered[k], "pnt0"))), self.scale)
                    pauses.append({"distance": project_rail(curve, position)[0], "seconds": frames / 60.0})
                if all(k in (0, len(ordered) - 1) for k, _ in stops):
                    # The last step of a leg ends at the stop, so a leg takes whole frames.
                    leg = sum(math.dist(a, b) for a, b in zip(curve, curve[1:])) / motion["path_speed"] * 60
                    for pause in pauses:
                        pause["seconds"] += max(0.0, math.ceil(leg - 1e-3) - leg) / 60
                motion["path_pauses"] = pauses
        return unported

    def _world_rail_point(self, obj, point):
        return mul(add(obj["zone_translation"], apply(obj["zone_rotation"], point)), self.scale)

    def _rail(self, obj):
        path_id = int(obj["record"].get("CommonPath_ID", -1))
        if path_id < 0:
            return None
        tables = self._tables(obj["zone"])
        info = next((row for table in tables if table["category"] == "path" and table["path"].lower().split("/")[-1] == "commonpathinfo"
                     for row in table["records"] if int(row.get("l_id", -1)) == path_id), None)
        if info is None:
            self.warnings.append(f"{obj['id']}: referenced rail {path_id} is missing")
            return None
        point_suffix = f"commonpathpointinfo.{int(info.get('no', path_id))}"
        points = next((table["records"] for table in tables if table["path"].lower().endswith(point_suffix)), [])
        closed = str(info.get("closed", "OPEN")).upper() in ("CLOSE", "CLOSED")
        curve = flatten_rail(points, closed)
        curve = [self._world_rail_point(obj, point) for point in curve]
        return (info, points, curve) if len(curve) >= 2 else None

    def _gravity(self, obj, *, allow_shadow=False):
        name, row, r = obj["name"], obj["record"], obj["rotation"]
        if not name.startswith("Global") or "Gravity" not in name:
            return None
        gtype = row.get("Gravity_type", "Normal")
        if gtype not in ("Normal", ""):
            if allow_shadow and gtype == "Shadow":
                pass
            else:
                if gtype == "Shadow":
                    shadow_field = self._gravity(obj, allow_shadow=True)
                    if shadow_field is not None:
                        self.shadow_gravity_fields.append(shadow_field)
                self.unsupported[f"non_player_gravity:{name}"] += 1
                return None
        position = mul(obj["position"], self.scale)
        up = apply(r, (0, 1, 0))
        dimensions = mul(vector(row, "scale", 1), 500 * self.scale)
        range_ = float(row.get("Range", -1))
        field = {"id": obj["id"], "kind": "uniform", "center": position,
                 "vector": mul(up, -28.0), "strength": 28.0, "priority": int(row.get("Priority", 0)),
                 "radius": max(range_ * self.scale, 0.01), "region_shape": "unlimited" if range_ < 0 else "sphere",
                 "inverse": int(row.get("Inverse", -1)) > 0, "variants": obj["variants"],
                 "falloff": "inverse_square", "distance_offset": float(row.get("Distant", 0)) * self.scale,
                 "reference_distance": 20.0, "distance_mode": "constant"}
        base_distance = float(row.get("Obj_arg0", -1))
        if base_distance >= 0:
            field["reference_distance"] = max(0.01, base_distance * self.scale)
        if name == "GlobalPointGravity":
            field["kind"] = "point"
            field["radius"] = max((range_ + float(row.get("Distant", 0))) * self.scale, 0.01)
        elif name == "GlobalPlaneGravityInBox":
            field.update(region_shape="box", region_center=add(position, mul(up, dimensions[1])),
                         half_extents=dimensions, rotation=euler_xyz(r))
            distance_axis = int(row.get("Obj_arg1", -1))
            if distance_axis in (0, 1, 2):
                field["distance_mode"] = f"local_{'xyz'[distance_axis]}"
        elif name == "GlobalPlaneGravityInCylinder":
            half_height = dimensions[1] * 0.5
            field.update(region_shape="cylinder", region_center=add(position, mul(up, half_height)),
                         half_extents=[dimensions[0], half_height, dimensions[0]], rotation=euler_xyz(r),
                         radius=dimensions[0], distance_mode="radial")
        elif name == "GlobalSegmentGravity":
            field["kind"] = "segment"
            field["end"] = add(position, mul(up, dimensions[1] * 2))
        elif name == "GlobalWireGravity":
            rail = self._rail(obj)
            if rail is None:
                self.unsupported[f"gravity:{name}:missing_rail"] += 1
                return None
            field.update(kind="wire", path=rail[2])
            field["radius"] = max((range_ + float(row.get("Distant", 0))) * self.scale, 0.01)
            self.warnings.append(f"{obj['id']}: wire gravity uses a sampled source Bezier rail")
        elif name != "GlobalPlaneGravity":
            self.unsupported[f"gravity:{name}"] += 1
            return None
        gates = {name: signal_key(obj["zone"], row[key]) for key, name in
                 (("SW_A", "require_signal"), ("SW_B", "block_signal"), ("SW_SLEEP", "sleep_signal")) if int(row.get(key, -1)) >= 0}
        carrier = None
        if int(row.get("MapParts_ID", -1)) >= 0:
            carrier = next((other for other in self.instances.values() if other["table_type"] == "mappartsinfo"
                            and other["zone"] == obj["zone"] and int(other["record"].get("l_id", -2)) == int(row["MapParts_ID"])), None)
        unhandled = [key for key in ("SW_APPEAR", "FollowId", "Obj_ID") if int(row.get(key, -1)) >= 0]
        if int(row.get("MapParts_ID", -1)) >= 0 and carrier is None:
            unhandled.append("MapParts_ID carrier not found")
        if gates or carrier is not None or unhandled:
            self.field_extras[obj["id"]] = {"gates": gates, "carrier": carrier, "unhandled": unhandled}
        return field

    def _switch_area(self, obj):
        """Map SwitchCube/SwitchCylinder/SwitchSphere (Petari SwitchArea, AreaForm*)."""
        name, row, zone = obj["name"], obj["record"], obj["zone"]
        if int(row.get("SW_A", -1)) < 0:
            self.unsupported[f"{name}:without_SW_A"] += 1
            return None
        arg0, arg1, arg2 = (int(row.get(f"Obj_arg{i}", -1)) for i in range(3))
        if arg1 != -1:
            self.unsupported[f"{name}:Obj_arg1_clear_mode"] += 1
            return None
        scale = vector(row, "scale", 1.0)
        area = {"id": obj["id"], "signal": signal_key(zone, row["SW_A"]),
                "position": mul(obj["position"], self.scale), "rotation": euler_xyz(obj["rotation"]),
                "mode": "hold" if arg0 != -1 else "latch", "ground_only": arg2 != -1,
                "variants": obj["variants"]}
        if int(row.get("SW_B", -1)) >= 0:
            area["enable_signal"] = signal_key(zone, row["SW_B"])
        if name == "SwitchCube":  # base-origin cube: x/z centred, y from 0 to 1000*scale
            area.update(shape="box", size=mul(scale, 1000 * self.scale))
        elif name == "SwitchCylinder":  # AreaFormCylinder: radius 500*scale_x, height 500*scale_y
            area.update(shape="cylinder", radius=scale[0] * 500 * self.scale, size=[1.0, scale[1] * 500 * self.scale, 1.0])
        else:  # SwitchSphere: radius 500*scale_x
            area.update(shape="sphere", radius=scale[0] * 500 * self.scale)
        return area

    def _screw_switch(self, obj):
        name, row, zone = obj["name"], obj["record"], obj["zone"]
        if int(row.get("SW_A", -1)) < 0:
            return None
        arc_name = f"{name}.arc"
        bck_name = f"{name}On.bck"
        archive = self._archive(self._find(arc_name, "objectdata", required=True))
        bck = self._suffix(archive, bck_name)
        if len(bck) < 44 or bck[:8] != b"J3D1bck1" or bck[32:36] != b"ANK1":
            raise ImportFailure(f"Invalid {bck_name} animation header")
        frames = int.from_bytes(bck[42:44], "big")
        if not frames:
            raise ImportFailure(f"{bck_name} animation has no duration")
        spec = {
            "id": obj["id"], "signal": signal_key(zone, row["SW_A"]),
            "position": mul(obj["position"], self.scale), "rotation": euler_xyz(obj["rotation"]),
            "mode": "latch", "ground_only": True, "variants": obj["variants"],
            "shape": "cylinder", "radius": 150 * self.scale, "size": [1.0, 300 * self.scale, 1.0],
            "spin_delay": (3 + frames) / 60.0,
        }
        if int(row.get("SW_SLEEP", -1)) >= 0:
            spec["enable_signal"] = signal_key(zone, row["SW_SLEEP"])
        return spec

    def _signal_logic(self, obj):
        """Map SwitchSynchronizerReverse (A = not B) and TimerSwitch (B on -> A on after Obj_arg0 frames)."""
        name, row, zone = obj["name"], obj["record"], obj["zone"]
        out, source = int(row.get("SW_A", -1)), int(row.get("SW_B", -1))
        if out < 0 or source < 0:
            self.unsupported[f"{name}:missing_SW_A_or_SW_B"] += 1
            return None
        node = {"id": obj["id"], "kind": "reverse", "output": signal_key(zone, out),
                "input": signal_key(zone, source), "variants": obj["variants"]}
        if name == "TimerSwitch":
            frames = optional_arg(row, 0, -1)
            if frames <= 0:  # TimerSwitch::control never fires with a non-positive limit
                self.unsupported["TimerSwitch:never_fires"] += 1
                return None
            node.update(kind="timer", duration=frames / 60.0)
            if int(row.get("SW_SLEEP", -1)) >= 0:
                node["sleep_signal"] = signal_key(zone, row["SW_SLEEP"])
        return node

    def _fire_bar(self, obj):
        """Map FireBar with Petari FireBar.cpp semantics (speed 0.1*Obj_arg1 deg/frame at 60 Hz)."""
        row = obj["record"]
        balls, sticks = optional_arg(row, 0, 5), optional_arg(row, 7, 1)
        if balls < 1 or sticks < 1:
            self.unsupported["FireBar:invalid_counts"] += 1
            return None
        speed = optional_arg(row, 1, -1)
        bar = {"id": obj["id"], "kind": "fire_bar", "position": mul(obj["position"], self.scale),
               "size": [1.0, 1.0, 1.0], "rotation": euler_xyz(obj["rotation"]), "variants": obj["variants"],
               "fire_bar": {"balls": balls, "sticks": sticks,
                            "angular_speed": math.radians(0.1 * speed * 60.0),
                            "stick_distance": optional_arg(row, 5, 140) * self.scale,
                            "ball_spacing": 100 * self.scale, "lift": 50 * self.scale,
                            "sensor_radius": 30 * self.scale, "phase": 0.0}}
        if any(int(row.get(key, -1)) >= 0 for key in ("SW_APPEAR", "SW_DEAD", "SW_A", "SW_B")):
            self.warnings.append(f"{obj['id']}: FireBar switches other than SW_SLEEP are retained as metadata only")
        return bar

    def build(self, level_id=None):
        for scenario in self.selected:
            self._walk(self.galaxy, scenario)
        variants = []
        for row in self.selected:
            number = int(row["ScenarioNo"])
            name = "Spinning and Spinning and Spinning" if self.galaxy == "SecretAthleticGalaxy" and number == 1 else "Turning Turning Double Time" if self.galaxy == "SecretAthleticGalaxy" and number == 2 else str(row.get("ScenarioName", f"Scenario {number}"))
            variants.append({"id": variant_id(self.galaxy, number), "name": name, "time_scale": 1.0})
        if getattr(self, "active_enemies", False):
            from enemy_ai_catalog import GALAXY_ACTORS, reference_enemy
        meshes, collectibles, enemies, hazards, gravity_fields = [], [], [], [], []
        switch_areas, plane_areas, fire_bars, logic_nodes, clones, hearts = [], [], [], [], [], []
        breakables = []
        yoshi_eggs = []
        launchers = []
        gravity_roads = []
        electric_rails = []
        lava_prominences = []
        lava_prominence_triples = []
        spawns = {}
        source_stars = []
        mapped = Counter()
        for obj in self.instances.values():
            name, row = obj["name"], obj["record"]
            position = mul(obj["position"], self.scale)
            up = apply(obj["rotation"], (0, 1, 0))
            base = {"id": obj["id"], "position": position, "variants": obj["variants"]}
            if obj["table_type"] == "startinfo" and name == "Mario":
                forward = apply(obj["rotation"], (0, 0, 1))
                spawn = {"position": add(position, mul(up, 0.55)), "yaw": math.atan2(forward[0], forward[2])}
                for variant in obj["variants"]:
                    priority = 0 if int(row.get("MarioNo", -1)) == 0 else 1
                    if variant not in spawns or priority < spawns[variant][0]:
                        spawns[variant] = (priority, spawn)
                mapped["spawns"] += 1
                continue
            gravity = self._gravity(obj)
            if gravity is not None:
                gravity_fields.append(gravity); mapped["gravity_fields"] += 1
                continue
            if obj["table_type"] not in ("objinfo", "mappartsinfo", "areaobjinfo", "childobjinfo"):
                continue
            if name == "PurpleCoin":
                collectibles.append({**base, "kind": "purple_coin", "position": add(position, mul(up, 0.7)), "radius": 0.55, "value": 1})
                mapped["purple_coins"] += 1
                continue
            if name == "Coin":
                collectibles.append({**base, "kind": "coin", "position": add(position, mul(up, 0.7)), "radius": 0.55, "value": 1})
                mapped["coins"] += 1
                continue
            if name == "SpinCloudItem":
                respawn_steps = 117 if self.measured_cloud_timing else 600
                collectibles.append({**base,"kind":"cloud_flower","radius":0.75,"value":1,"respawn_steps":respawn_steps})
                mapped["cloud_flowers"]+=1
                footprint = "source collision bounds as a box" if self.source_cloud_footprint else "reference box dimensions"
                timing = ("measured Twisty cloud lifetime and return to item_wait"
                          if self.measured_cloud_timing else "reference 10s lifetime and 20s item regeneration")
                gravity = ("measured stationary jump and descent" if self.measured_cloud_timing
                           else "a reference gravity scale")
                self.warnings.append(f"{obj['id']}: Cloud Flower uses {footprint}, {timing} and {gravity}")
                continue
            if name == "YoshiEgg":
                yoshi_eggs.append((obj, base))
                continue
            if name == "GravityLightRoad":
                gravity_roads.append({**base, "axis": up, "length": 2500 * float(row.get("scale_y", 1)) * self.scale,
                    "radius": 250 * self.scale, "unit_scale": self.scale,
                    **({"disappear_signal": signal_key(obj["zone"], row["SW_A"])} if int(row.get("SW_A", -1)) >= 0 else {}),
                    "source": {"class": name, "actor_hz": 60, "acceleration_units": 2,
                        "speed_limit_units": 20, "centering_units": 2, "timeout_frames": 1800,
                        "reference": "Petari src/Game/MapObj/GravityLightRoad.cpp",
                        "notice": "Source prior-binder capsule, automatic transport and switch/timeout release. Model bounding-box restriction, animation and matrix blending are not ported."}})
                mapped["gravity_roads"] += 1
                continue
            if name == "SuperSpinDriver":
                rail=self._rail(obj)
                if rail is None or any(int(row.get(k,-1))>=0 for k in ("SW_APPEAR","SW_A","SW_B")):
                    self.unsupported["SuperSpinDriver:missing_path_or_unported_gate"]+=1
                    continue
                _,points,curve=rail
                parabolic=len(points)<=2
                path=parabolic_flight(position,curve[-1],curve[0]) if parabolic else curve
                flight=optional_arg(row,0,300)/60.0
                if flight<=0:
                    self.unsupported["SuperSpinDriver:invalid_flight_time"]+=1;continue
                launchers.append({**base,"radius":300*self.scale,"path":path,"uniform_parameter":parabolic,
                                  "flight_seconds":flight,"charge_seconds":15/60,
                                  "source":{"class":name,"rail_points":len(points),"flight_frames":round(flight*60),
                                            "notice":"Imported sampled flight path, source flight/charge duration; no operate-ring steering, binding animation or cinematic camera."}})
                mapped["launch_stars"]+=1
                continue
            if name in ("LavaProminence", "LavaProminenceWithoutShadow"):
                rail = self._rail(obj)
                if rail is None:
                    self.unsupported[f"{name}:missing_path"] += 1
                    continue
                info, points, curve = rail
                speed, wait = optional_arg(row, 1, 20), optional_arg(row, 0, 180)
                closed = str(info.get("closed", "OPEN")).upper() in ("CLOSE", "CLOSED")
                if speed <= 0 or wait < 0:
                    self.unsupported[f"{name}:invalid_speed_or_wait"] += 1
                    continue
                try:
                    start, end = rail_endpoint_directions(points, closed)
                except ImportFailure:
                    self.unsupported[f"{name}:degenerate_endpoint"] += 1
                    continue
                spec = {
                    "path": curve, "unit_scale": self.scale, "speed": speed, "wait_frames": wait,
                    "end_offset": optional_arg(row, 3, 0),
                    "start_direction": apply(obj["zone_rotation"], start), "end_direction": apply(obj["zone_rotation"], end),
                }
                rail_description = "Sampled rail arc length"
                if self.source_lava_rail:
                    spec["rail_frames"] = prominence_rail_frames(
                        rail_controls(points, closed), speed, spec["end_offset"],
                        lambda point: self._world_rail_point(obj, point),
                    )
                    rail_description = "Source rail coordinates sampled at each 60 Hz motion update"
                rules = [PETARI_SOURCE + "MapObj/LavaProminence.cpp", PETARI_SOURCE + "Map/BezierRail.cpp",
                         PETARI_SOURCE + "Map/RailPart.cpp"]
                fire_description = "reference player/fire damage"
                if self.source_lava_fire:
                    spec["source_fire"] = True
                    rules.extend(PETARI_SOURCE + f"Player/{file}" for file in ("MarioDamage.cpp", "MarioConst.cpp"))
                    fire_description = "Galaxy 1 strong-fire movement with simulator collision"
                hazard = {**base, "kind": "lava_prominence", "lava_prominence": spec,
                          "source": {"class": name, "rules": rules,
                                     "notice": "60 Hz source state sequence and 120-unit body sensor, active even while the model is hidden. "
                                               f"{rail_description}, {fire_description}, no clipping reset or original model/effects/sound."}}
                lava_prominences.append((hazard, int(row.get("SW_A", -1)), obj["zone"]))
                continue
            if name == "LavaProminenceTriple":
                scale_y = float(row.get("scale_y", 1.0) or 1.0)
                if not math.isfinite(scale_y) or scale_y <= 0:
                    self.unsupported["LavaProminenceTriple:invalid_scale"] += 1
                    continue
                rotate_vel = float(optional_arg(row, 0, 100))
                appear_time = max(0, int(optional_arg(row, 1, 0)))
                spec = {
                    "unit_scale": self.scale,
                    "scale_y": scale_y,
                    "rotate_vel": rotate_vel,
                    "appear_time": appear_time,
                }
                rules = [PETARI_SOURCE + "MapObj/LavaProminenceTriple.cpp"]
                fire_description = "reference fire damage"
                if self.source_lava_fire:
                    spec["source_fire"] = True
                    rules.extend(PETARI_SOURCE + f"Player/{file}" for file in ("MarioDamage.cpp", "MarioConst.cpp"))
                    fire_description = "Galaxy 1 strong-fire movement with simulator collision"
                hazard = {
                    **base,
                    "kind": "lava_prominence_triple",
                    "rotation": euler_xyz(obj["rotation"]),
                    "lava_prominence_triple": spec,
                    "source": {
                        "class": name,
                        "rules": rules,
                        "notice": f"Petari 3-arc angular sensor (sNoSensorTable, ring 1900*scale_y, sphere 80*scale_y, 60 Hz rotation); {fire_description}.",
                    },
                }
                lava_prominence_triples.append((hazard, int(row.get("SW_APPEAR", -1)), obj["zone"]))
                continue
            if name == "ElectricRail":
                rail = self._rail(obj)
                if rail is None:
                    self.unsupported["ElectricRail:missing_path"] += 1
                    continue
                info, points, curve = rail
                posts = [self._world_rail_point(obj, vector(p, "pnt0"))
                         for p in points if int(p.get("point_arg0", -1)) == -1]
                rail_spec = {
                    "path": curve, "posts": posts, "layers": optional_arg(row, 0, 1), "radius": 30 * self.scale,
                    **({"inactive_post_push": True} if self.electric_post_push else {}),
                }
                hazard = {**base, "kind": "electric_rail", "electric_rail": rail_spec}
                if optional_arg(row, 4, 0):
                    closed = str(info.get("closed", "OPEN")).upper() in ("CLOSE", "CLOSED")
                    origin = clipping_center(
                        rail_controls(points, closed), 100, lambda point: self._world_rail_point(obj, point))
                    hazard["electric_rail"]["gravity_origin"] = origin
                    hazard["source"] = {"class": name, "obj_arg4": optional_arg(row, 4, 0),
                                        "gravity_origin": "source-coordinate rail clipping-box centre",
                                        "rules": [PETARI_SOURCE + "MapObj/ElectricRail.cpp", PETARI_SOURCE + "Util/RailUtil.cpp"],
                                        "notice": "Initial native normal-gravity direction is frozen at the clipping centre (falling back to Shadow-only gravity fields when outside Normal fields). The wire collider still uses a sampled curve; original rendering is not ported."}
                electric_rails.append((hazard, int(row.get("SW_SLEEP", -1)), int(row.get("SW_A", -1)), obj["zone"]))
                continue
            if name in ("PowerStar", "GrandStar", "GreenStar"):
                active = list(obj["variants"])
                if self.game == 2:
                    active = [v for v in active if next(row_ for row_ in self.selected if variant_id(self.galaxy, int(row_["ScenarioNo"])) == v).get("PowerStarType", "Normal") == ("Green" if name == "GreenStar" else "Normal")]
                if active:
                    collectible = {**base, "variants": active, "kind": "grand_star" if name == "GrandStar" else "star", "radius": 0.75, "value": 1}
                    if name == "GrandStar" and self.galaxy == "KoopaBattleVs3Galaxy":
                        collectible["requires"] = {"enemy_kills": 1}
                        self.warnings.append(f"{obj['id']}: Grand Star appearance approximated by one boss kill; original Bowser battle and cutscene state machine is not ported")
                    collectibles.append(collectible)
                    source_stars.append((collectible, int(row.get("Obj_arg0", -1))))
                    mapped["stars"] += 1
                continue
            if name in ("BenefitItemOneUp", "BenefitItemLifeUp"):
                if name == "BenefitItemOneUp":
                    collectibles.append({**base, "kind": "one_up", "position": add(position, mul(up, 0.7)), "radius": 0.6, "value": 1,
                                         "source": {"class": name}})
                    mapped["one_ups"] += 1
                else:  # the Life Up Mushroom restores health (and raises the meter in the game)
                    hearts.append({**base, "position": add(position, mul(up, 0.7)), "radius": 0.6, "source": {"class": name}})
                    mapped["life_ups"] += 1
                continue
            if name == "NeedlePlant":
                # Petari NeedlePlant.cpp: attack sensor radius 70 * scale at 150 * scale above the plant (a spiky solid that hurts on contact).
                scale_x = float(row.get("scale_x", 1.0) or 1.0)
                half, top = 0.7 * scale_x, 1.5 * scale_x
                centre = add(position, mul(up, top / 2))
                vertices = [[x * half, y * top / 2, z * half] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                triangles = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
                meshes.append({**base, "position": centre, "rotation": euler_xyz(obj["rotation"]), "vertices": vertices, "triangles": triangles,
                               "surfaces": ["SURFACE_NEEDLE"] * 12, "source": {"class": name, "classification": "reference_approximation",
                               "notice": "A damaging box with NeedlePlant's sensor size; its shake animation is not simulated."}})
                mapped["needle_plants"] += 1
                continue
            if name == "LavaGeyser":
                # Petari LavaGeyser.cpp + LavaGeyser.arc (JNT1 Top = 1144.2 cm, sensor margin -100 cm -> 10.442 m;
                # LavaGeyserAppear.bck = 59 frames, LavaGeyserDisappear.bck = 59 frames; Obj_arg0 wait + 90-frame sign).
                wait = optional_arg(row, 0, 180)
                keep = optional_arg(row, 1, 180)
                scale_y = float(row.get("scale_y", 1.0) or 1.0)
                hazards.append({**base, "kind": "flame_jet", "size": [1.0, 1.0, 1.0], "rotation": euler_xyz(obj["rotation"]),
                                "flame_jet": {"range": 10.442 * scale_y, "radius": 1.0 * scale_y, "trigger_distance": 60.0,
                                              "grow_seconds": 59.0 / 60.0, "full_seconds": (59 + keep) / 60.0,
                                              "shrink_seconds": 59.0 / 60.0, "rest_seconds": (wait + 90) / 60.0,
                                              "angular_speed": 0.0, "direction": [0.0, 1.0, 0.0]},
                                "source": {"class": name, "classification": "source_timing_and_bck_height",
                                           "notice": "Timings from Petari LavaGeyser.cpp and exact Top joint height (11.442 m - 1.0 m margin) and 59-frame appear/disappear from LavaGeyser.arc."}})
                mapped["lava_geysers"] += 1
                continue
            if name == "LavaSteam":
                # Petari LavaSteam.cpp, 60 Hz: 120 frames of sign, 90 of steam and 90 of rest.
                # Exact contact geometry: 3.3 m shaft (r = 0.10 m) + detached 0.70 m sphere at 4.0 m.
                hazards.append({**base, "kind": "flame_jet", "size": [1.0, 1.0, 1.0], "rotation": euler_xyz(obj["rotation"]),
                                "flame_jet": {"range": 3.3, "radius": 0.10, "tip_offset": 4.0, "tip_radius": 0.70,
                                              "trigger_distance": 40.0, "grow_seconds": 0.03,
                                              "full_seconds": 1.47, "shrink_seconds": 0.03, "rest_seconds": 3.5,
                                              "angular_speed": 0.0, "direction": [0.0, 1.0, 0.0]},
                                "source": {"class": name, "classification": "source_timing_and_geometry",
                                           "notice": "Timings and shaft+tip geometry (3.3 m r=0.10 m + 0.70 m sphere at 4.0 m) from Petari LavaSteam.cpp; cycle starts when the character comes near."}})
                mapped["lava_steams"] += 1
                continue
            if getattr(self, "active_enemies", False) and name in GALAXY_ACTORS:
                radius = 1.2 if name == "OnimasuPivot" else 0.65
                enemies.append({**base, **reference_enemy(base["id"], add(position, mul(up,radius)),
                    GALAXY_ACTORS[name], {"class": name}, radius=radius, variants=base.get("variants"))})
                mapped["enemies"] += 1
                continue
            if name in ("PunchingKinoko", "Karon", "HomingKiller", "MagnumKiller", "Kameck", "Telesa", "Kuribo"):
                if getattr(self, "active_enemies", False):
                    ai_map = {
                        "HomingKiller": {"behavior": "homing_killer", "speed": 7.5, "detect_radius": 22.0, "patrol_radius": 0.0, "turn_rate": 1.6, "stompable": False},
                        "MagnumKiller": {"behavior": "magnum_killer", "speed": 6.5, "detect_radius": 28.0, "patrol_radius": 0.0, "turn_rate": 1.1, "stompable": False},
                        "Telesa": {"behavior": "telesa", "speed": 4.2, "detect_radius": 18.0, "patrol_radius": 0.0, "turn_rate": 2.0, "stompable": False},
                        "Karon": {"behavior": "karon", "speed": 3.8, "detect_radius": 11.0, "patrol_radius": 2.5, "turn_rate": 2.0, "stompable": True},
                        "PunchingKinoko": {"behavior": "punching_kinoko", "speed": 3.2, "detect_radius": 10.0, "patrol_radius": 2.0, "turn_rate": 2.0, "stompable": True},
                        "Kameck": {"behavior": "kameck", "speed": 2.6, "detect_radius": 20.0, "patrol_radius": 2.2, "turn_rate": 2.0, "stompable": True},
                        "Kuribo": {"behavior": "kuribo", "speed": 3.9, "detect_radius": 12.0, "patrol_radius": 2.5, "turn_rate": 2.0, "stompable": True},
                    }
                    enemies.append({**base, "kind": "goomba", "position": add(position, mul(up, 0.65)), "radius": 0.65, "health": 1,
                                    "galaxy_ai": ai_map[name],
                                    "source": {"class": name, "classification": "active_ai_reference",
                                               "notice": "Active mobile/projectile AI enabled via --active-enemies."}})
                else:
                    enemies.append({**base, "kind": "goomba", "position": add(position, mul(up, 0.65)), "radius": 0.65, "health": 1,
                                    "source": {"class": name, "classification": "simplified_marker",
                                               "notice": "A stationary stompable marker; the real behavior is not simulated."}})
                mapped["enemy_markers"] += 1
                continue
            enemy_type = {"Kuribo": "goomba", "KuriboMini": "goomba", "BomHei": "bobomb", "Dossun": "thwomp", "DossunBig": "thwomp", "KoopaVs3": "boss"}.get(name)
            if enemy_type:
                radius = 2.0 if enemy_type == "boss" else 0.65
                entry = {**base, "kind": enemy_type, "position": add(position, mul(up, radius)), "radius": radius, "health": 3 if enemy_type == "boss" else 1}
                if getattr(self, "active_enemies", False):
                    ai_basic = {
                        "goomba": {"behavior": "goomba", "speed": 3.2, "detect_radius": 14.0, "patrol_radius": 2.5, "turn_rate": 3.0, "stompable": True},
                        "bobomb": {"behavior": "bobomb", "speed": 3.5, "detect_radius": 14.0, "patrol_radius": 2.5, "turn_rate": 3.0, "stompable": True},
                        "thwomp": {"behavior": "thwomp", "speed": 3.5, "detect_radius": 12.0, "patrol_radius": 3.2, "turn_rate": 1.0, "stompable": False},
                        "boss": {"behavior": "turtle_boss", "speed": 4.2, "detect_radius": 22.0, "patrol_radius": 4.0, "turn_rate": 2.5, "stompable": False},
                    }[enemy_type]
                    entry["galaxy_ai"] = ai_basic
                else:
                    self.warnings.append(f"{obj['id']}: {name} uses simplified native {enemy_type} behavior")
                enemies.append(entry)
                mapped["enemies"] += 1
                continue
            if name == "InstantInferno" and getattr(self, "instant_inferno", False):
                # SMG2 Cosmic Clone spawner (InfernoMarioGenerator): Obj_arg1 is the max clone cap (10 in MarioOnMarioGalaxy).
                # Spawns clones progressively at staggered path delays (3s, 5s, 7s, ..., up to the cap).
                cap = optional_arg(row, 1, 8)
                if cap < 1:
                    cap = 8
                for k in range(cap):
                    delay_s = 3.0 + k * 2.0
                    clones.append({
                        "id": f"{obj['id']}_clone_{k:02d}",
                        "delay_seconds": delay_s,
                        "radius": 0.5,
                        "kind": "damage",
                        "variants": obj["variants"],
                        "source": {
                            "class": name,
                            "obj_arg1": cap,
                            "clone_index": k,
                            "notice": "SMG2 InstantInferno staggered Cosmic Clone chain (Obj_arg1 cap read from disc; 3s + 2s*k stagger approximation).",
                        },
                    })
                    mapped["clones"] += 1
                continue
            if name == "GhostAttackGhost" and not getattr(self, "instant_inferno", False):
                # Cosmic-clone-like chaser: no decompiled source exists, so this is an approximation by name and wiki description.
                clones.append({"id": obj["id"], "delay_seconds": CLONE_DELAY_SECONDS, "radius": 0.5, "kind": "damage", "variants": obj["variants"],
                               "source": {"class": name, "notice": "Approximation: replays the player's path with a fixed delay; the original behavior is not decompiled."}})
                mapped["clones"] += 1
                self.warnings.append(f"{obj['id']}: {name} approximated as a path-replay clone ({CLONE_DELAY_SECONDS:.0f} s delay, damage on contact); delay and effect are assumptions")
                continue
            if name == "DeathCube" or name == "DeathArea":
                half = mul(vector(row, "scale", 1), 500 * self.scale)
                hazards.append({**base, "kind": "kill", "position": add(position, mul(up, half[1])),
                                "size": mul(half, 2), "rotation": euler_xyz(obj["rotation"])})
                mapped["death_areas"] += 1
                continue
            if name in ("PlaneModeCube", "PlaneModeArea"):
                # Petari PlaneModeCube / AreaFormCube (base-origin): local x/z in [-500*s, +500*s], y in [0, 1000*s].
                half = mul(vector(row, "scale", 1), 500 * self.scale)
                rot = obj["rotation"]
                axis_x = [rot[0][0], rot[1][0], rot[2][0]]
                axis_y = [rot[0][1], rot[1][1], rot[2][1]]
                axis_z = [rot[0][2], rot[1][2], rot[2][2]]
                plane_areas.append({
                    "center": list(add(position, mul(up, half[1]))),
                    "half_extents": list(half),
                    "axis_x": axis_x,
                    "axis_y": axis_y,
                    "axis_z": axis_z,
                })
                mapped["plane_areas"] += 1
                continue
            if name in ("SwitchCube", "SwitchCylinder", "SwitchSphere"):
                area = self._switch_area(obj)
                if area is not None:
                    switch_areas.append(area); mapped["switch_areas"] += 1
                continue
            if name in ("SwitchSynchronizerReverse", "TimerSwitch"):
                node = self._signal_logic(obj)
                if node is not None:
                    logic_nodes.append(node)
                continue
            if name == "FireBar":
                bar = self._fire_bar(obj)
                if bar is not None:
                    fire_bars.append((bar, int(row.get("SW_SLEEP", -1)), obj["zone"]))
                continue
            collision = self._collision(obj)
            if name in ("ScrewSwitch", "ScrewSwitchReverse") and self.game == 1 and self.source_screw_switches:
                area = self._screw_switch(obj)
                if area is not None:
                    switch_areas.append(area)
                    self.warnings.append(f"{obj['id']}: {name} spin trigger and animation-duration signal; "
                                         "joint binding, camera and rotating collision are approximated")
            if collision:
                if name in ("CrystalCageOpa", "CrystalCageS", "CrystalCageM"):
                    # Petari CrystalCage receives player attacks and invalidates collision.
                    # Galaxy 2 Opa shares the break/switch contract; its visual sequence is not ported.
                    dead = int(row.get("SW_DEAD", -1))
                    signal = signal_key(obj["zone"], dead) if dead >= 0 else "broken:" + obj["id"]
                    points = [add(m["position"], p) for m in collision for p in m["vertices"]]
                    lo = [min(p[i] for p in points) for i in range(3)]
                    hi = [max(p[i] for p in points) for i in range(3)]
                    breakables.append({**base, "kind": "crystal", "attack": "any", "break_signal": signal,
                                       "position": [(a+b)/2 for a,b in zip(lo,hi)],
                                       "size": [max(.01,b-a) for a,b in zip(lo,hi)],
                                       "source": {"class": name, "notice": "Reference player-attack sensor; original collision disappears on break. Opa animation and release delay are not simulated."}})
                    for mesh in collision:
                        mesh["block_signal"] = signal
                    mapped["breakable_crystals"] += 1
                meshes.extend(collision); mapped["collision_objects"] += 1
            else:
                self.unsupported[name] += 1
        for obj, base in yoshi_eggs:
            appear = int(obj["record"].get("SW_APPEAR", -1))
            egg = {**base, "kind": "yoshi_egg", "radius": 1.0, "value": 1}
            if appear >= 0:
                signal = signal_key(obj["zone"], appear)
                source = next((b for b in breakables if b["break_signal"] == signal and set(obj["variants"]) <= set(b["variants"])), None)
                if source is None:
                    self.unsupported["YoshiEgg:appearance_without_ported_writer"] += 1
                    continue
                egg["spawn"] = {"trigger": "breakable", "source": source["id"], "at": "authored"}
            collectibles.append(egg)
            mapped["yoshi_eggs"] += 1
            self.warnings.append(f"{obj['id']}: Yoshi uses a simulator mount, dismount and movement proxy")
        # Resolve the signal graph: keep only what can be simulated faithfully. Nodes are ordered so each input
        # is written by an area or an earlier node; anything fed by a signal nobody ported to write is reported.
        flip_panel_groups = []
        if self.game == 1 and self.source_flip_panels:
            panels_by_group = {}
            for obj in self.instances.values():
                if obj["name"] in ("FlipPanel", "FlipPanelReverse"):
                    gid = int(obj["record"].get("GroupId", -1))
                    if gid >= 0:
                        panels_by_group.setdefault((obj["zone"], gid), []).append(obj)
            for obj in self.instances.values():
                if obj["name"] != "FlipPanelObserver":
                    continue
                row = obj["record"]
                gid = int(row.get("GroupId", -1))
                sw_a = int(row.get("SW_A", -1))
                if gid < 0 or sw_a < 0:
                    continue
                obs_vars = set(obj["variants"])
                members = [
                    p for p in panels_by_group.get((obj["zone"], gid), [])
                    if obs_vars & set(p["variants"])
                ]
                if not members:
                    continue
                arg0 = optional_arg(row, 0, 0)
                demo_delay = max(0, arg0) + 40  # `FlipPanelObserver::init`: mDemoDelay += 0x28
                flip_panel_groups.append({
                    "id": obj["id"],
                    "signal": signal_key(obj["zone"], sw_a),
                    "demo_delay_frames": demo_delay,
                    "variants": obj["variants"],
                    "panels": [
                        {
                            "position": mul(p["position"], self.scale),
                            "up": [p["rotation"][0][1], p["rotation"][1][1], p["rotation"][2][1]],
                            "half_extent": 150.0 * self.scale,
                            "reverse": p["name"] == "FlipPanelReverse",
                        }
                        for p in members
                    ],
                })
                mapped["flip_panel_groups"] += 1
        while True:
            defined = (
                {area["signal"] for area in switch_areas}
                | {g["signal"] for g in flip_panel_groups}
                | {b["break_signal"] for b in breakables}
            )
            ordered, pending, progressed = [], list(logic_nodes), True
            while progressed:
                progressed = False
                for node in list(pending):
                    if node["input"] in defined:
                        ordered.append(node); defined.add(node["output"]); pending.remove(node); progressed = True
            kept_nodes = [n for n in ordered if n.get("sleep_signal") is None or n["sleep_signal"] in defined]
            kept_areas = [a for a in switch_areas if a.get("enable_signal") is None or a["enable_signal"] in defined]
            if len(kept_nodes) == len(logic_nodes) and len(kept_areas) == len(switch_areas):
                break
            for key, dropped in (("SignalLogic:input_without_ported_writer", len(logic_nodes) - len(kept_nodes)),
                                 ("SwitchArea:enable_signal_without_ported_writer", len(switch_areas) - len(kept_areas))):
                if dropped:
                    self.unsupported[key] += dropped
            logic_nodes, switch_areas = kept_nodes, kept_areas
        logic_nodes = ordered
        written = defined
        for road in list(gravity_roads):
            if road.get("disappear_signal") and road["disappear_signal"] not in written:
                self.unsupported["GravityLightRoad:signal_without_ported_writer"] += 1
                mapped["gravity_roads"] -= 1
                gravity_roads.remove(road)
        if switch_areas:
            mapped["switch_areas"] = len(switch_areas)
        else:
            mapped.pop("switch_areas", None)
        if logic_nodes:
            mapped["signal_logic"] = len(logic_nodes)
        for bar, sleep, zone in fire_bars:
            if sleep >= 0:
                bar["sleep_signal"] = signal_key(zone, sleep)
                if bar["sleep_signal"] not in written:
                    # No ported actor writes the bit: a permanently asleep bar would misrepresent the game.
                    self.unsupported["FireBar:sleep_signal_without_ported_writer"] += 1
                    continue
            hazards.append(bar); mapped["fire_bars"] += 1
        for mesh in meshes:
            assembly = mesh.get("assembly")
            if assembly and assembly.get("sleep_signal") and assembly["sleep_signal"] not in written:
                # Nothing ported writes the switch: keep the part awake rather than permanently absent.
                self.unsupported["AssemblyBlock:sleep_signal_without_ported_writer"] += 1
                assembly["source"]["unported_sleep_signal"] = assembly.pop("sleep_signal")
            if assembly:
                mapped["assembly_parts"] += 1
        for rail, sleep, disable, zone in electric_rails:
            if sleep >= 0: rail["sleep_signal"] = signal_key(zone, sleep)
            if disable >= 0: rail["electric_rail"]["disable_signal"] = signal_key(zone, disable)
            if any(signal not in written for signal in (rail.get("sleep_signal"), rail["electric_rail"].get("disable_signal")) if signal is not None):
                self.unsupported["ElectricRail:signal_without_ported_writer"] += 1
                continue
            origin = rail["electric_rail"].get("gravity_origin")
            if origin is not None and self.shadow_gravity_fields:
                if _evaluate_gravity_fields(gravity_fields, origin) is None:
                    shadow_dir = _evaluate_gravity_fields(self.shadow_gravity_fields, origin)
                    if shadow_dir is not None:
                        rail["electric_rail"].pop("gravity_origin", None)
                        rail["electric_rail"]["up"] = [-shadow_dir[0], -shadow_dir[1], -shadow_dir[2]]
                        rail.setdefault("source", {})["shadow_gravity_fallback"] = True
            hazards.append(rail); mapped["electric_rails"] += 1
        for hazard, signal, zone in lava_prominences:
            if signal >= 0:
                hazard["lava_prominence"]["signal"] = signal_key(zone, signal)
                if hazard["lava_prominence"]["signal"] not in written:
                    self.unsupported[hazard["source"]["class"] + ":signal_without_ported_writer"] += 1
                    continue
            hazards.append(hazard); mapped["lava_prominences"] += 1
        for hazard, signal, zone in lava_prominence_triples:
            if signal >= 0:
                hazard["lava_prominence_triple"]["signal"] = signal_key(zone, signal)
                if hazard["lava_prominence_triple"]["signal"] not in written:
                    self.unsupported["LavaProminenceTriple:signal_without_ported_writer"] += 1
                    continue
            hazards.append(hazard); mapped["lava_prominence_triples"] += 1
        for field in gravity_fields:
            extra = self.field_extras.get(field["id"])
            if not extra:
                continue
            gates, carrier, unhandled = extra["gates"], extra["carrier"], extra["unhandled"]
            if gates and all(signal in written for signal in gates.values()):
                field.update(gates)
            elif gates:
                self.warnings.append(f"{field['id']}: gravity switches {sorted(gates.values())} have no ported writer; "
                                     "field kept initially active (approximation of the unported switch source)")
            if carrier is not None:
                motion = self._motion(carrier, handled=("SW_B",))
                run = signal_key(carrier["zone"], carrier["record"]["SW_B"]) if int(carrier["record"].get("SW_B", -1)) >= 0 else None
                if (motion is None or not motion.get("path") or motion.get("speed", 0) != 0 or motion.get("path_speed", 0) <= 0):
                    self.warnings.append(f"{field['id']}: carrier {carrier['name']} has no translation-only rail; field kept static")
                elif run is not None and run not in written:
                    self.warnings.append(f"{field['id']}: carrier switch {run} has no ported writer; field kept at its authored position")
                else:
                    start = CARRIER_START.get(self.galaxy, 0)
                    # The carrier moves to its rail (MapPartsRailMover::moveToInitPos) and takes the gravity along.
                    offset = motion.get("path_offset", ZERO)
                    for key in ("center", "region_center"):
                        if key in field:
                            field[key] = tuple(a - b for a, b in zip(field[key], offset))
                    motion["path_offset"] = ZERO
                    field["follow"] = {"motion": motion, **({"run_signal": run} if run else {}),
                                       **({"start_seconds": start} if start else {})}
                    mapped["gravity_followers"] += 1
            if unhandled:
                self.warnings.append(f"{field['id']}: gravity attachments {unhandled} retained as metadata only")
        if switch_areas or fire_bars:
            self.warnings.append("FireBar: damage, knock-back and the burn reaction use the simulator's generic damage; "
                                 "the stick sensor uses the simulator body radius instead of Mario's hit sensor")
            self.warnings.append("SwitchArea: the player position is the simulator body centre minus its collision radius")
        consumers = Counter()
        mapped_ids = {item["id"] for item in switch_areas} | {n["id"] for n in logic_nodes} | {bar["id"] for bar, _, _ in fire_bars}
        mapped_ids |= {b["id"] for b in breakables} | {c["id"] for c in collectibles if c["kind"] == "yoshi_egg"}
        mapped_ids |= {road["id"] for road in gravity_roads}
        mapped_ids |= {h["id"] for h in hazards if h["kind"] == "lava_prominence"}
        mapped_ids |= {m["id"].rsplit("_collision_", 1)[0] for m in meshes if m.get("assembly", {}).get("sleep_signal")}
        for obj in self.instances.values():
            if obj["id"] in mapped_ids:
                continue
            row = obj["record"]
            if any(f"{obj['zone']}:{int(row[key])}" in written or (int(row[key]) >= 1000 and f"global:{int(row[key]) - 1000}" in written)
                   for key in ("SW_APPEAR", "SW_DEAD", "SW_A", "SW_B", "SW_SLEEP") if isinstance(row.get(key), int) and int(row[key]) >= 0):
                consumers[obj["name"]] += 1
        if not meshes:
            raise ImportFailure("no KCL collision meshes were found; provide the extracted ObjectData alongside StageData")
        for variant, scenario in zip(variants, self.selected):
            if variant["id"] not in spawns:
                raise ImportFailure(f"no active Mario StartInfo for {variant['id']}")
            variant["spawn"] = spawns[variant["id"]][1]
            wanted = int(scenario.get("PowerStarId", 1))
            stars = [(star, sid) for star, sid in source_stars if variant["id"] in star["variants"]]
            goals = [star for star, sid in stars if sid > 0 and wanted & (1 << (sid - 1))] if self.game == 2 else [star for star, sid in stars if sid == wanted]
            if not goals and len(stars) == 1:
                goals = [stars[0][0]]
            if goals:
                variant["goal_star"] = goals[0]["id"]
                has_purple = any(c["kind"] == "purple_coin" and variant["id"] in c["variants"] for c in collectibles)
                if has_purple and set(goals[0]["variants"]) <= {v["id"] for v in variants if any(
                        c["kind"] == "purple_coin" and v["id"] in c["variants"] for c in collectibles)}:
                    goals[0]["requires"] = {"purple_coins": PURPLE_COIN_STAR_COUNT}
                    goals[0]["spawn"] = {"trigger": "requirements", "at": "authored"}
            else:
                self.warnings.append(f"{variant['id']}: no unique placed goal star; runtime-spawned mission behavior requires implementation")
            number = int(scenario.get("ScenarioNo"))
            limit = int(scenario.get("CometLimitTimer", 0) or 0)
            limit_source = "ScenarioData.CometLimitTimer"
            if not limit and (self.galaxy, number) in EXTERNAL_COMET_LIMIT_SECONDS:
                limit, limit_source = EXTERNAL_COMET_LIMIT_SECONDS[(self.galaxy, number)], "external: Super Mario Wiki (not in ScenarioData)"
            if limit > 0:
                variant["max_steps"] = limit * CONTROL_HZ
                variant["time_limit"] = {"seconds": limit, "source": limit_source,
                                         "note": "Episode truncates at the limit; the original kills Mario when the comet timer expires."}
        points = [variant["spawn"]["position"] for variant in variants]
        points += [mul(obj["position"], self.scale) for obj in self.instances.values()]
        for mesh in meshes:
            points.extend(add(mesh["position"], vertex) for vertex in mesh["vertices"])
            motion = mesh.get("motion", {})
            if motion.get("path"):
                radius = max((math.sqrt(sum(v * v for v in point)) for point in mesh["vertices"]), default=0)
                for center in motion["path"]:
                    center = add(center, motion.get("path_offset", ZERO))
                    points.extend([add(center, (radius, radius, radius)), add(center, (-radius, -radius, -radius))])
        minimum = [min(p[i] for p in points) - 30 for i in range(3)]
        maximum = [max(p[i] for p in points) + 30 for i in range(3)]
        identifier, title, _ = KNOWN.get(self.galaxy, (slug(self.galaxy) + "_retail", self.galaxy, []))
        source_objects = []
        for obj in self.instances.values():
            source_objects.append({k: value for k, value in obj.items() if k != "zone_rotation" and k != "zone_translation"})
        cloud = {}
        if self.source_cloud_footprint and mapped.get("cloud_flowers"):
            archive = self._archive(self._find("SpinCloudBlock.arc", "objectdata", required=True))
            mesh = parse_kcl(self._suffix(archive, "SpinCloudBlock.kcl"))
            extent = [(max(axis) - min(axis)) * self.scale for axis in zip(*mesh["vertices"])]
            if len(extent) != 3 or not all(math.isfinite(axis) and axis > 0.0 for axis in extent):
                raise ImportFailure("SpinCloudBlock.kcl has no valid platform extent")
            cloud = {"size": extent}
        if self.measured_cloud_timing and mapped.get("cloud_flowers"):
            cloud.update(lifetime=394 / 60, fade_seconds=62 / 60, measured_spawn=True,
                         fall_gravity_scale=16.2 / 28.0,
                         stationary_jump={"launch_speed": 14.4, "gravity_scale": 32.4 / 28.0,
                                          "release_multiplier": 2.0})
        report = {"galaxy": self.galaxy, "game": self.game, "selected_scenarios": [int(r["ScenarioNo"]) for r in self.selected],
                  "mapped": dict(mapped), "meshes": len(meshes), "triangles": sum(len(m["triangles"]) for m in meshes),
                  "moving_meshes": sum("motion" in m for m in meshes), "unmapped_actor_counts": dict(sorted(self.unsupported.items())),
                  "stage_signal_consumers_not_ported": dict(sorted(consumers.items())),
                  "auxiliary_collision_parts": self.auxiliary_collision_sources,
                  "warnings": sorted(set(self.warnings)), "original_runtime_ported": False}
        document = {
            "schema_version": 1, "id": level_id or identifier, "name": title + " (local disc import)",
            "physics_profile": "galaxy", "spawn": variants[0]["spawn"], "bounds": {"min": minimum, "max": maximum},
            "max_steps": 18000, "default_variant": variants[0]["id"], "variants": variants,
            "gravity": {"mode": "uniform", "vector": [0, -28, 0], "retain_direction": True}, "gravity_fields": gravity_fields,
            "platforms": [], "switch_areas": switch_areas, "signal_logic": logic_nodes, "meshes": meshes, "collectibles": collectibles, "enemies": enemies, "hazards": hazards,
            "launchers": launchers,
            "gravity_roads": gravity_roads,
            "provenance": {"kind": "local_disc_import", "source_galaxy": self.galaxy, "source_game": self.game,
                           "unit_scale": self.scale, "original_collision_data": True, "exact_original_runtime": False,
                           "notice": "Original locally extracted collision/placement data; simplified physics and actor behavior. See import_report for unsupported semantics."},
            "import_report": report, "source_scenario_data": self.scenarios, "source_zone_list": self.zones,
            "source_tables": self.zone_tables, "source_objects": source_objects, "source_meshes": self.mesh_sources,
            "source_archives": list(self.archive_manifest.values()),
        }
        if flip_panel_groups:
            document["flip_panel_groups"] = flip_panel_groups
        if plane_areas:
            document["plane_areas"] = plane_areas
        if clones:
            document["clones"] = clones
        if breakables:
            document["breakables"] = breakables
        if cloud:
            document["cloud"] = cloud
            if "size" in cloud:
                report["cloud_platform_size_m"] = cloud["size"]
        if mapped.get("yoshi_eggs"):
            document["yoshi"] = {"flutter_seconds": 0.8, "flutter_speed": 1.5,
                                 "source": "Reference parameters; controls follow the Nintendo manual, not a matching actor port."}
        if hearts:
            document["hearts"] = hearts
        if self.galaxy=="KoopaBattleVs3Galaxy" and launchers:
            course="course_before_bowser"
            for group in (meshes,collectibles,enemies,hazards,gravity_fields,switch_areas,logic_nodes,launchers,gravity_roads,breakables,hearts,clones):
                for entity in group:
                    if entity.get("kind") in ("boss","grand_star"):
                        continue
                    extra = self.field_extras.get(entity.get("id"), {})
                    if group is gravity_fields and any(s not in written for s in extra.get("gates", {}).values()):
                        # Fight-only gravity cannot start before an unported boss switch.
                        continue
                    if "scenario_1" in entity.get("variants",[]): entity["variants"] = [*entity["variants"],course]
            entrances = [o for o in source_objects if o["name"] == "SwitchCube" and o["zone"] == "KoopaBattleVs3BossZone"
                         and o["record"].get("SW_A") == 2]
            if not entrances:
                raise ImportFailure("Center course boundary requires the original boss-entrance switch placement")
            entrance = min(entrances,key=lambda o:o["position"][0])
            finish={"id":"course_finish_before_bowser","kind":"finish","position":add(mul(entrance["position"],self.scale),(0,0.55,0)),
                    "radius":2.0,"variants":[course],"source":{"kind":"derived_course_boundary","source_object":entrance["id"],
                    "notice":"Authored evaluation boundary at the original boss-entrance switch placement, after the final launch and stairs. Not an original star and not completion of the Bowser fight."}}
            collectibles.append(finish)
            variants.append({"id":course,"name":"Course to the Bowser entrance (no fight)","time_scale":1.0,
                             "spawn":variants[0]["spawn"],"goal_star":finish["id"]})
            document["default_variant"] = course
            report["derived_variants"]={course:"Reach the boss-entrance switch placement after the final launch and stairs; finish marker is an authored evaluation boundary."}
        return add_measured_responses(document)


def write_atomic(path, payload, force=False):
    """Publish a complete JSON file, refusing an existing destination by default."""
    path = Path(path)
    if path.exists() and not force:
        raise ImportFailure(f"Output exists: {path}; use --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if force:
            os.replace(temporary, path)
        elif os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
        temporary = None
    except FileExistsError as exc:
        raise ImportFailure(f"Output exists: {path}; use --force to replace it") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def apply_source_riders(level):
    """Turns on the game's own rules for Cloud Mario and Yoshi where the level has them."""
    riders = [name for name in ("cloud", "yoshi") if name in level]
    if not riders:
        raise ImportFailure("--source-riders requires a course with a Cloud Flower or a Yoshi egg")
    for name in riders:
        level[name]["source_laws"] = True
    return riders


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="extracted filesystem containing StageData and ObjectData (recursive discovery)")
    parser.add_argument("--galaxy", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", type=float, default=0.01)
    parser.add_argument("--scenarios", type=int, nargs="+")
    parser.add_argument("--all-scenarios", action="store_true")
    parser.add_argument("--measured-crawl", action="store_true", help="Use the measured horizontal crouch walk")
    parser.add_argument("--measured-partial-crawl", action="store_true",
                        help="Use the horizontal crouch walk with the partial-stick response measured on Twisty Trials")
    parser.add_argument("--measured-partial-walk", action="store_true",
                        help="Use the partial-stick standing movement measured on Twisty Trials")
    parser.add_argument("--measured-ground-pound", action="store_true",
                        help="Use ground-pound timing sampled at 60 Hz in Sweet Sweet or Twisty Trials")
    parser.add_argument("--measured-sweet-running-jump", action="store_true",
                        help="Use Sweet Sweet's measured 60 Hz running jump")
    parser.add_argument("--source-sweet-entrance-rail", action="store_true",
                        help="Place Sweet Sweet's six entrance platforms on their measured rail centreline")
    parser.add_argument("--source-sweet-belt-rails", action="store_true",
                        help="Place every belt piece of Sweet Sweet on its rail, as the game does")
    parser.add_argument("--measured-long-jump-spin", action="store_true",
                        help="Use the horizontal spin response measured on Twisty Trials")
    parser.add_argument("--measured-directional-long-jump-spin", action="store_true",
                        help="Use the measured neutral, forward, reverse and strafe long-jump spin response")
    parser.add_argument("--source-cloud-footprint", action="store_true",
                        help="Size the simulator cloud collision proxy from the local SpinCloudBlock KCL")
    parser.add_argument("--measured-cloud-timing", action="store_true",
                        help="Use the cloud lifetime, fade and flower return timing measured in Twisty Trials")
    parser.add_argument("--measured-yoshi-flutter", action="store_true",
                        help="Use the mounted jump and flutter vertical response measured in Double Time")
    parser.add_argument("--measured-yoshi-tongue", action="store_true",
                        help="Use the measured untargeted tongue phases on the mounted action input")
    parser.add_argument("--reference-yoshi-panic", action="store_true",
                        help="Use reference escape and egg return after Yoshi takes a hit")
    parser.add_argument("--source-riders", action="store_true",
                        help="Move Cloud Mario and Mario on Yoshi by the rules of Super Mario Galaxy 2")
    parser.add_argument("--source-screw-switches", action="store_true",
                        help="Enable Galaxy 1 ScrewSwitch signals from the spin trigger and animation duration")
    parser.add_argument("--source-flip-panels", action="store_true",
                        help="Enable Galaxy 1 FlipPanel + FlipPanelObserver groups from Petari FlipPanel.cpp")
    parser.add_argument("--source-lava-rail", action="store_true", help="Use source-coordinate motion on LavaProminence rails")
    parser.add_argument("--source-lava-fire", action="store_true",
                        help="Use Galaxy 1 FireDance and FireRun movement on LavaProminence contact")
    parser.add_argument("--electric-post-push", action="store_true",
                        help="Keep disabled ElectricRail endpoint posts solid with sendMsgPush separation")
    parser.add_argument("--active-enemies", action="store_true",
                        help="Enable active mobile/projectile AI for HomingKiller, MagnumKiller, Telesa, Karon, PunchingKinoko, and Kameck")
    parser.add_argument("--game-enemies", action="store_true",
                        help="Give Karon, HomingKiller, MagnumKiller and Dossun of Galaxy 1 the rules of their own code")
    parser.add_argument("--instant-inferno", action="store_true",
                        help="Map SMG2 InstantInferno (Obj_arg1 cap) to staggered progressive Cosmic Clones")
    parser.add_argument("--galaxy-health", action="store_true",
                        help="Enable authentic Galaxy 3 HP (1 dmg/hit, 6 HP with life_up) instead of legacy 8 HP")
    parser.add_argument("--id", dest="level_id")
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args(argv)
    measured_twisty = (args.measured_long_jump_spin or args.measured_directional_long_jump_spin or args.measured_cloud_timing
                       or args.measured_yoshi_flutter or args.measured_yoshi_tongue or args.reference_yoshi_panic
                       or args.measured_partial_crawl or args.measured_partial_walk)
    if measured_twisty and (args.galaxy != "SecretAthleticGalaxy" or args.scale != 0.01):
        parser.error("Measured spin, cloud timing, Yoshi actions and partial stick require SecretAthleticGalaxy at the default scale")
    if args.measured_ground_pound and (args.scale != 0.01 or args.galaxy not in GALAXY_POUND_TIMING):
        parser.error("Measured ground pound requires BeltConveyerExGalaxy or SecretAthleticGalaxy at the default scale")
    if args.measured_sweet_running_jump and (args.galaxy != "BeltConveyerExGalaxy" or args.scale != 0.01):
        parser.error("Measured Sweet Sweet running jump requires BeltConveyerExGalaxy at the default scale")
    if args.game_enemies and (args.scale != 0.01 or args.active_enemies):
        parser.error("--game-enemies requires the default scale and replaces --active-enemies")
    if ((args.source_sweet_entrance_rail or args.source_sweet_belt_rails)
            and args.galaxy != "BeltConveyerExGalaxy"):
        parser.error("The rails of the Sweet Sweet belts require BeltConveyerExGalaxy")
    try:
        if args.output.exists() and not args.force:
            raise ImportFailure(f"Output exists: {args.output}; use --force to replace it")
        imported = GalaxyImporter(args.root, args.galaxy, scale=args.scale, scenarios=args.scenarios,
                                  all_scenarios=args.all_scenarios, source_lava_rail=args.source_lava_rail,
                                  source_lava_fire=args.source_lava_fire,
                                  electric_post_push=args.electric_post_push,
                                  source_cloud_footprint=args.source_cloud_footprint,
                                  source_screw_switches=args.source_screw_switches,
                                  measured_cloud_timing=args.measured_cloud_timing,
                                  source_sweet_entrance_rail=args.source_sweet_entrance_rail,
                                  source_sweet_belt_rails=args.source_sweet_belt_rails,
                                  source_flip_panels=args.source_flip_panels,
                                  active_enemies=args.active_enemies,
                                  instant_inferno=args.instant_inferno).build(args.level_id)
        if args.game_enemies:
            from galaxy_enemies import upgrade

            block = next(args.root.rglob("Dossun.arc"), None)
            upgrade(imported, block.parent if block else args.root)
        if args.galaxy_health:
            imported["player_physics"]["max_health"] = 3
        if args.measured_crawl or args.measured_partial_crawl:
            ground = imported["player_physics"]["ground_response"]
            ground["galaxy_crawl_speed"] = GALAXY_CRAWL_SPEED
            if args.measured_partial_crawl:
                ground["galaxy_crawl_min_speed"] = GALAXY_CRAWL_SPEED * 0.5
        if args.measured_long_jump_spin or args.measured_directional_long_jump_spin:
            spin_drive = {**TWISTY_LONG_JUMP_SPIN}
            if args.measured_directional_long_jump_spin:
                spin_drive["measured_directions"] = True
            imported["player_physics"]["air_spin_response"]["long_jump_drive"] = spin_drive
        if args.measured_partial_walk:
            imported["player_physics"]["ground_response"]["partial_walk"] = TWISTY_PARTIAL_WALK
        if args.measured_ground_pound:
            imported["player_physics"]["galaxy_moves"].update(GALAXY_POUND_TIMING[args.galaxy])
        if args.measured_sweet_running_jump:
            imported["player_physics"]["running_jump_response"]["sweet_sweet_timing"] = True
        if args.measured_yoshi_flutter or args.measured_yoshi_tongue or args.reference_yoshi_panic:
            if "yoshi" not in imported:
                raise ImportFailure("Measured Yoshi actions require the Double Time Yoshi placement")
            yoshi = imported["yoshi"]
            if args.measured_yoshi_flutter:
                yoshi.update(flutter_seconds=1.0, measured_flutter=True)
            if args.measured_yoshi_tongue:
                yoshi["measured_tongue"] = True
            if args.reference_yoshi_panic:
                yoshi["panic"] = {"seconds": 4.0, "speed": 3.2}
            if args.measured_yoshi_flutter or args.measured_yoshi_tongue:
                yoshi["source"] = "Mounted responses measured in Double Time Dolphin captures."
        if args.source_riders:
            apply_source_riders(imported)
        write_atomic(args.output, imported, args.force)
        print(json.dumps({"output": str(args.output.resolve()), **imported["import_report"]}, ensure_ascii=True, indent=2))
    except (ImportFailure, FormatError, OSError, ValueError) as exc:
        parser.exit(1, f"Galaxy import failed: {exc}\n")


if __name__ == "__main__":
    main()
