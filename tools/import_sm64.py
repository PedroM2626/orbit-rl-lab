"""Import STATIC SM64 collision and selected object positions from a local checkout.

No network, ROM extraction, C execution or asset download is performed. Imported
positions do not implement original enemy behavior, moving geometry or physics.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import quote, urlparse


class ImportFailure(ValueError):
    pass


def strip_comments(text):
    pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    return re.sub(pattern, lambda m: "\n" * m[0].count("\n") if m[0].startswith(("//", "/*")) else m[0], text)


def balanced_end(text, start, opening="(", closing=")"):
    depth = 0
    quote = None
    escaped = False
    for i in range(start, len(text)):
        char = text[i]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return i
    raise ImportFailure(f"Unclosed {opening} near line {text.count(chr(10), 0, start) + 1}")


def split_args(text):
    result = []
    depth = 0
    start = 0
    quote = None
    escaped = False
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        result.append(tail)
    return result


@dataclass
class Call:
    name: str
    args: list[str]
    line: int


def calls(text):
    """Read uppercase declarative macro calls without expanding or executing C."""
    clean = strip_comments(text)
    pattern = re.compile(r"\b([A-Z][A-Z_0-9]*)\s*\(")
    offset = 0
    while match := pattern.search(clean, offset):
        start = clean.index("(", match.start())
        end = balanced_end(clean, start)
        yield Call(match[1], split_args(clean[start + 1:end]), clean.count("\n", 0, match.start()) + 1)
        offset = end + 1


class IntegerConstants:
    """Restricted integer arithmetic, deliberately not a C preprocessor."""
    def __init__(self, text=""):
        self.definitions = {}
        clean = strip_comments(text).replace("\\\n", "")
        for match in re.finditer(r"^\s*#\s*define\s+([A-Za-z_]\w*)([^\n]*)", clean, re.M):
            # A function-like macro has no whitespace between its name and '('.
            if match[2] and match[2][0].isspace() and match[2].strip():
                self.definitions[match[1]] = match[2].strip()

    def value(self, expression, resolving=()):
        expression = expression.strip()
        expression = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expression)
        expression = re.sub(r"\b0([0-7]+)\b", lambda m: str(int(m[0], 8)), expression)
        if len(expression) > 2048:
            raise ImportFailure("Integer expression too long")
        try:
            tree = ast.parse(expression, mode="eval")
        except (SyntaxError, ValueError) as exc:
            raise ImportFailure(f"Unsupported integer expression: {expression!r}") from exc

        def visit(node, depth=0):
            if depth > 40:
                raise ImportFailure("Integer expression is too deeply nested")
            if isinstance(node, ast.Constant) and type(node.value) is int:
                result = node.value
            elif isinstance(node, ast.Name) and node.id in self.definitions:
                if node.id in resolving or len(resolving) > 20:
                    raise ImportFailure(f"Recursive constant: {node.id}")
                result = self.value(self.definitions[node.id], resolving + (node.id,))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
                value = visit(node.operand, depth + 1)
                result = value if isinstance(node.op, ast.UAdd) else -value if isinstance(node.op, ast.USub) else ~value
            elif isinstance(node, ast.BinOp):
                a, b = visit(node.left, depth + 1), visit(node.right, depth + 1)
                op = node.op
                if isinstance(op, ast.Add): result = a + b
                elif isinstance(op, ast.Sub): result = a - b
                elif isinstance(op, ast.Mult): result = a * b
                elif isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    if b == 0: raise ImportFailure("Division by zero")
                    quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
                    result = a - quotient * b if isinstance(op, ast.Mod) else quotient
                elif isinstance(op, (ast.LShift, ast.RShift)):
                    if not 0 <= b <= 63: raise ImportFailure("Shift count outside 0..63")
                    result = a << b if isinstance(op, ast.LShift) else a >> b
                elif isinstance(op, ast.BitOr): result = a | b
                elif isinstance(op, ast.BitAnd): result = a & b
                elif isinstance(op, ast.BitXor): result = a ^ b
                else: raise ImportFailure(f"Unsupported integer operator: {type(op).__name__}")
            else:
                raise ImportFailure(f"Unsupported integer expression: {expression!r}")
            if abs(result).bit_length() > 127:
                raise ImportFailure("Integer expression exceeds 127 bits")
            return result
        return visit(tree.body)


def record(call, reason, **extra):
    return {"macro": call.name, "args": call.args, "line": call.line, "reason": reason, **extra}


VERSIONS = {"jp": "VERSION_JP", "us": "VERSION_US", "eu": "VERSION_EU", "sh": "VERSION_SH", "cn": "VERSION_CN"}


def resolve_conditionals(text, version):
    """Keep the branches of `#ifdef/#ifndef VERSION_*` ... `#else` ... `#endif` that apply to one game version.

    Only version macros and plain nesting are understood; any other directive (`#if` expressions,
    other macros, `#elif`) raises ImportFailure instead of being guessed.
    """
    if version not in VERSIONS:
        raise ImportFailure(f"Unknown game version {version!r}; choose from {sorted(VERSIONS)}")
    defined = {VERSIONS[version]}
    out, stack = [], []  # stack of (this branch is active, parent is active)
    active = True
    for line in text.splitlines(keepends=True):
        match = re.match(r"\s*#\s*(ifdef|ifndef|else|endif|if|elif)\b\s*(\w*)", line)
        if not match:
            if active:
                out.append(line)
            continue
        directive, name = match.groups()
        if directive in ("ifdef", "ifndef"):
            if not name.startswith("VERSION_"):
                raise ImportFailure(f"Conditional on {name!r} is not a game-version macro and is not resolved")
            condition = (name in defined) == (directive == "ifdef")
            stack.append((condition, active))
            active = active and condition
        elif directive == "else":
            if not stack:
                raise ImportFailure("#else without #if")
            condition, parent = stack[-1]
            stack[-1] = (not condition, parent)
            active = parent and not condition
        elif directive == "endif":
            if not stack:
                raise ImportFailure("#endif without #if")
            _, parent = stack.pop()
            active = parent
        else:
            raise ImportFailure(f"#{directive} is not resolved; preprocess the source for one game version first")
    if stack:
        raise ImportFailure("Unterminated conditional block")
    return "".join(out)


FORCE_SURFACES = ("HORIZONTAL_WIND", "MOVING_QUICKSAND")  # surfaces whose force parameter the simulator uses


def parse_collision(text, scale=.01):
    if not math.isfinite(scale) or scale <= 0:
        raise ImportFailure("Scale must be finite and positive")
    clean = strip_comments(text)
    if re.search(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else)\b", clean, re.M):
        raise ImportFailure("Conditional collision source requires preprocessing for one explicit game version first")
    constants = IntegerConstants(text)
    meshes, unsupported = [], []
    current = None
    expected_vertices = None
    expected_triangles = None
    group_start = 0
    surface = None

    def finish_group():
        if current is not None and expected_triangles is not None:
            actual = len(current["triangles"]) - group_start
            if actual != expected_triangles:
                raise ImportFailure(f"COL_TRI_INIT expected {expected_triangles} triangles, found {actual}")

    def finish_mesh():
        finish_group()
        if current is not None:
            if expected_vertices is not None and len(current["vertices"]) != expected_vertices:
                raise ImportFailure(f"COL_VERTEX_INIT expected {expected_vertices} vertices, found {len(current['vertices'])}")
            if not current["vertices"] or not current["triangles"]:
                raise ImportFailure("Collision mesh must contain vertices and triangles")
            for triangle in current["triangles"]:
                if min(triangle) < 0 or max(triangle) >= len(current["vertices"]):
                    raise ImportFailure(f"Triangle index outside vertex array: {triangle}")
            meshes.append(current)

    for call in calls(text):
        name, args = call.name, call.args
        if not name.startswith("COL_") and not name.startswith("SPECIAL_OBJECT"):
            continue
        try:
            if name == "COL_INIT":
                if current is not None:
                    raise ImportFailure("COL_INIT before previous COL_END")
                current = {"id": f"static_collision_{len(meshes)}", "vertices": [], "triangles": [], "surfaces": []}
                expected_vertices = expected_triangles = surface = None
                group_start = 0
            elif name == "COL_END":
                finish_mesh()
                current = None
            elif name == "COL_VERTEX_INIT":
                if current is None or len(args) != 1: raise ImportFailure("Invalid COL_VERTEX_INIT")
                expected_vertices = constants.value(args[0])
                if expected_vertices <= 0: raise ImportFailure("Vertex count must be positive")
            elif name == "COL_VERTEX":
                if current is None or len(args) != 3: raise ImportFailure("Invalid COL_VERTEX")
                current["vertices"].append([constants.value(a) * scale for a in args])
            elif name == "COL_TRI_INIT":
                if current is None or len(args) != 2: raise ImportFailure("Invalid COL_TRI_INIT")
                finish_group()
                surface = args[0].strip()
                expected_triangles = constants.value(args[1])
                if expected_triangles < 0: raise ImportFailure("Triangle count cannot be negative")
                group_start = len(current["triangles"])
            elif name in ("COL_TRI", "COL_TRI_SPECIAL"):
                count = 4 if name == "COL_TRI_SPECIAL" else 3
                if current is None or surface is None or len(args) != count: raise ImportFailure(f"Invalid {name}")
                current["triangles"].append([constants.value(a) for a in args[:3]])
                if count == 4 and any(token in surface for token in FORCE_SURFACES):
                    # The force parameter (push angle and speed index) is part of the label: SURFACE_X@param.
                    current["surfaces"].append(f"{surface}@{constants.value(args[3])}")
                else:
                    current["surfaces"].append(surface)
                    if count == 4:
                        unsupported.append(record(call, "Triangle force/parameter preserved but not simulated", mesh=current["id"], triangle=len(current["triangles"]) - 1))
            elif name == "COL_TRI_STOP":
                finish_group()
                expected_triangles = None
            else:
                unsupported.append(record(call, "Collision command is not implemented; no behavior inferred"))
        except ImportFailure as exc:
            raise ImportFailure(f"Collision line {call.line}: {exc}") from exc
    if current is not None:
        raise ImportFailure("Collision mesh is missing COL_END")
    if not meshes:
        raise ImportFailure("No COL_INIT/COL_VERTEX/COL_TRI mesh found")
    return meshes, unsupported


def script_arrays(text):
    clean = strip_comments(text)
    result = {}
    for match in re.finditer(r"\bLevelScript\s+([A-Za-z_]\w*)\s*\[\s*\]\s*=\s*\{", clean):
        start = clean.index("{", match.start())
        end = balanced_end(clean, start, "{", "}")
        sequence = list(calls(clean[start + 1:end]))
        line_offset = clean.count("\n", 0, start + 1)
        for call in sequence:
            call.line += line_offset
        result[match[1]] = sequence
    return result


def select_script_objects(text, level, area):
    constants = IntegerConstants(text)
    arrays = script_arrays(text)
    unsupported, selected, spawns = [], [], []
    entry = f"level_{level}_entry"
    if not arrays:
        arrays[entry] = list(calls(text))
        unsupported.append({"reason": "No LevelScript arrays found; source treated as an area-local fragment"})
        initial_area = area
    else:
        initial_area = None
    if entry not in arrays:
        candidates = [name for name, seq in arrays.items() if any(c.name == "AREA" for c in seq)]
        if len(candidates) != 1:
            raise ImportFailure("Cannot identify one level entry script; expected " + entry)
        entry = candidates[0]
    if re.search(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else)\b", strip_comments(text), re.M):
        unsupported.append({"reason": "Script conditional compilation is not resolved; object candidates may contain inactive branches"})

    def visit(name, current_area, stack):
        if name in stack or len(stack) > 32:
            unsupported.append({"reason": "Recursive or deeply nested script link skipped", "script": name})
            return current_area
        for call in arrays[name]:
            try:
                if call.name == "AREA":
                    current_area = constants.value(call.args[0])
                elif call.name == "END_AREA":
                    current_area = None
                elif call.name == "MARIO_POS" and len(call.args) == 5:
                    if constants.value(call.args[0]) == area:
                        spawns.append(call)
                elif call.name in ("OBJECT", "OBJECT_WITH_ACTS") and current_area == area:
                    selected.append(call)
                elif call.name in ("JUMP_LINK", "JUMP") and current_area == area:
                    target = call.args[0].strip()
                    if target in arrays:
                        current_area = visit(target, current_area, stack + (name,))
                    else:
                        unsupported.append(record(call, "Linked script is not declared in this local file"))
                    if call.name == "JUMP":
                        return current_area
                elif call.name in ("JUMP_LINK_IF", "JUMP_IF", "JUMP_LINK_PUSH_ARG", "LOOP_BEGIN", "LOOP_UNTIL", "JUMP_N_TIMES"):
                    unsupported.append(record(call, "Conditional/looping level-script control flow is not executed"))
            except (ImportFailure, IndexError) as exc:
                unsupported.append(record(call, str(exc)))
        return current_area
    visit(entry, initial_area, ())
    return selected, spawns[-1] if spawns else None, unsupported


def convert_object(call, scale, constants, collectibles, enemies, unsupported, mapped, macro=False):
    try:
        if macro:
            if len(call.args) not in (5, 6): raise ImportFailure("Expected 5 or 6 macro-object arguments")
            behavior = call.args[0].strip()
            pos = [constants.value(x) * scale for x in call.args[2:5]]
            kinds = {"macro_yellow_coin_1": "coin", "macro_yellow_coin_2": "coin", "macro_red_coin": "red_coin",
                     "macro_goomba": "goomba", "macro_thwomp": "thwomp", "macro_bobomb": "bobomb", "macro_bobomb_stationary": "bobomb"}
        else:
            if len(call.args) != (10 if call.name == "OBJECT_WITH_ACTS" else 9): raise ImportFailure("Unexpected OBJECT argument count")
            behavior = call.args[8].strip().lstrip("&")
            pos = [constants.value(x) * scale for x in call.args[1:4]]
            kinds = {"bhvStar": "star", "bhvHiddenRedCoinStar": "red_coin_star", "bhvYellowCoin": "coin", "bhvOneCoin": "coin",
                     "bhvRedCoin": "red_coin", "bhvGoomba": "goomba", "bhvThwomp": "thwomp", "bhvBobomb": "bobomb"}
        kind = kinds.get(behavior)
        if kind is None:
            unsupported.append(record(call, "Unsupported behavior/preset; dynamic object not imported", position=pos, behavior=behavior))
            return
        prefix = "macro" if macro else "script"
        if kind in ("goomba", "thwomp", "bobomb"):
            identifier = f"{prefix}_enemy_{len(enemies):03}"
            pos[1] += .55
            enemies.append({"id": identifier, "kind": kind, "position": pos, "radius": .55,
                            "patrol": [], "speed": 0, "health": 1})
            fidelity = "Position mapped; simplified stationary enemy, not original behavior"
        else:
            identifier = f"{prefix}_collectible_{len(collectibles):03}"
            star = kind in ("star", "red_coin_star")
            item = {"id": identifier, "kind": "star" if star else kind, "position": pos,
                    "radius": .55 if star else .34, "value": 2 if kind == "red_coin" else 1}
            if kind == "red_coin_star": item["requires"] = {"red_coins": 8}
            collectibles.append(item)
            fidelity = "Position mapped; original visibility, acts and behavior parameters not executed"
        mapped.append(record(call, fidelity, entity_id=identifier, behavior=behavior))
    except ImportFailure as exc:
        unsupported.append(record(call, str(exc)))


def fallback_spawn(meshes):
    for mesh in meshes:
        vertices = mesh["vertices"]
        for a, b, c in mesh["triangles"]:
            p, q, r = vertices[a], vertices[b], vertices[c]
            ux, uz = q[0] - p[0], q[2] - p[2]
            vx, vz = r[0] - p[0], r[2] - p[2]
            if uz * vx - ux * vz > 1e-8:
                return [sum(v[j] for v in (p, q, r)) / 3 + (.55 if j == 1 else 0) for j in range(3)]
    return [meshes[0]["vertices"][0][j] + (.55 if j == 1 else 0) for j in range(3)]


def file_info(path, source=None):
    resolved = path.resolve()
    try:
        label = resolved.relative_to(source.resolve()).as_posix() if source else str(resolved)
    except ValueError:
        label = str(resolved)
    return {"path": label, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def import_level(*, collision, source=None, level="ttc", area=1, scale=.01, script=None, macro=None, spawn=None, origin_url=None, version=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", level):
        raise ImportFailure("Level must be a simple folder name")
    if area <= 0:
        raise ImportFailure("Area must be positive")
    collision = Path(collision)
    source = Path(source) if source else None
    if origin_url:
        parsed_origin = urlparse(origin_url)
        if not source or parsed_origin.scheme not in ("http", "https") or not parsed_origin.netloc or parsed_origin.query or parsed_origin.fragment:
            raise ImportFailure("--origin-url requires --source and a plain http(s) repository URL prefix")
    raw = collision.read_text(encoding="utf-8-sig")
    if version:
        raw = resolve_conditionals(raw, version)
    meshes, collision_unsupported = parse_collision(raw, scale)
    unsupported = [{"source": "collision", **r} for r in collision_unsupported]
    mapped, collectibles, enemies, files = [], [], [], [file_info(collision, source)]
    initial_spawn, yaw = None, 0
    if script is not None:
        script = Path(script)
        if script.is_file():
            text = script.read_text(encoding="utf-8-sig")
            files.append(file_info(script, source))
            objects, mario_pos, report = select_script_objects(text, level, area)
            unsupported.extend({"source": "script", **r} for r in report)
            constants = IntegerConstants(text)
            for call in objects:
                convert_object(call, scale, constants, collectibles, enemies, unsupported, mapped)
            if mario_pos:
                try:
                    initial_spawn = [constants.value(a) * scale for a in mario_pos.args[2:5]]
                    initial_spawn[1] += .55
                    yaw = math.radians(constants.value(mario_pos.args[1]))
                except ImportFailure as exc:
                    unsupported.append(record(mario_pos, str(exc)))
        else:
            unsupported.append({"reason": "Optional script.c not found", "source": str(script)})
    if macro is not None:
        macro = Path(macro)
        if macro.is_file():
            text = macro.read_text(encoding="utf-8-sig")
            files.append(file_info(macro, source))
            constants = IntegerConstants(text)
            for call in calls(text):
                if call.name.startswith("MACRO_OBJECT"):
                    if call.name == "MACRO_OBJECT_END": continue
                    convert_object(call, scale, constants, collectibles, enemies, unsupported, mapped, macro=True)
        else:
            unsupported.append({"reason": "Optional macro.inc.c not found", "source": str(macro)})
    if spawn is not None:
        if len(spawn) != 3 or not all(math.isfinite(v) for v in spawn):
            raise ImportFailure("Spawn override requires three finite meter coordinates")
        initial_spawn = list(spawn)
        spawn_source = "explicit_center_override"
    elif initial_spawn is None:
        initial_spawn = fallback_spawn(meshes)
        spawn_source = "first_upward_triangle_centroid_or_first_vertex"
        unsupported.append({"reason": "No usable MARIO_POS; fallback spawn must be reviewed in the editor"})
    else:
        spawn_source = "MARIO_POS_plus_0.55m_center_offset"
    points = [p for mesh in meshes for p in mesh["vertices"]] + [initial_spawn] + [x["position"] for x in collectibles + enemies]
    bounds = {"min": [min(p[i] for p in points) - (20 if i == 1 else 10) for i in range(3)],
              "max": [max(p[i] for p in points) + 10 for i in range(3)]}
    variants = [{"id": "static", "name": "Static collision inspection", "time_scale": 1}]
    goals = []
    for i, item in enumerate(c for c in collectibles if c["kind"] == "star"):
        variant_id = f"star_{i + 1:02}"
        variants.append({"id": variant_id, "name": f"Imported star {i + 1} (unvalidated)", "time_scale": 1, "goal_star": item["id"]})
        goals.append({"id": variant_id + "_goal", "star_id": item["id"], "description": variants[-1]["name"]})
    if origin_url:
        for item in files:
            if not Path(item["path"]).is_absolute():
                item["url"] = origin_url.rstrip("/") + "/" + quote(item["path"], safe="/")
    return {
        "schema_version": 1, "id": f"{level}_area_{area}_static_import", "name": f"{level.upper()} area {area} — imported STATIC collision",
        "game": "Super Mario 64", "physics_profile": "mario64",
        "description": "Local static collision import with selected object positions. Not a complete or fidelity-validated game level.",
        "spawn": {"position": initial_spawn, "yaw": yaw}, "bounds": bounds, "max_steps": 7200,
        "default_variant": variants[1]["id"] if len(variants) > 1 else "static", "variants": variants,
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]}, "gravity_fields": [],
        "platforms": [], "meshes": meshes, "collectibles": collectibles, "enemies": enemies, "hazards": [], "goals": goals,
        "provenance": {"kind": "imported_static_geometry", "fidelity": "static_collision_only_unvalidated", "files": files, "scale": scale,
                       "rights_notice": "Imported source data retains its original rights. The framework MIT license covers the importer code, not imported game-derived data.",
                       "notice": "Vertex positions and triangle indices imported from the specified local source. No original runtime behavior is implemented by this import."},
        "metadata": {"units": "meters", "source_level": level, "source_area": area,
                     "spawn_source": spawn_source, "original_dynamic_geometry": False,
                     "original_movement_physics": False, "original_enemy_behaviors": False,
                     "surface_labels_preserved": True, "surface_gameplay_semantics_complete": False,
                     "import_report": {"mapped_objects": mapped, "unsupported_records": unsupported},
                     "limitations": ["Static geometry only: moving-object collision meshes, clock mechanisms and behavior scripts are absent.",
                                     "C preprocessor includes, conditional game versions and OBJECT_WITH_ACTS activation are not executed.",
                                     "Coin formations, switches, water volumes, warps, camera rules and special triangle forces are not simulated.",
                                     "Review spawn, triangle surfaces and omitted records before training; exact static data does not imply playable mission fidelity."]},
    }


def write_atomic(path, payload, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise ImportFailure(f"Output exists: {path}; use --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if force:
            os.replace(temporary, path)
        elif os.name == "nt":
            # Windows rename is atomic and refuses an existing destination;
            # unlike hard links this also works on exFAT/removable workspaces.
            os.rename(temporary, path)
        else:
            # Atomic exclusive publication: an existing file cannot be raced over.
            os.link(temporary, path)
            temporary.unlink()
        temporary = None
    except FileExistsError as exc:
        raise ImportFailure(f"Output exists: {path}; use --force to replace it") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local n64decomp/sm64 checkout root")
    parser.add_argument("--level", default="ttc")
    parser.add_argument("--area", type=int, default=1)
    parser.add_argument("--collision", type=Path, help="Explicit collision.inc.c; works without --source")
    parser.add_argument("--script", type=Path, help="Override local script.c")
    parser.add_argument("--macro", type=Path, help="Override local macro.inc.c")
    parser.add_argument("--scale", type=float, default=.01, help="Meters per source unit, default .01")
    parser.add_argument("--origin-url", help="Optional provenance URL prefix matching --source; recorded only, never downloaded")
    parser.add_argument("--version", choices=sorted(VERSIONS), help="Resolve #ifdef VERSION_* blocks of the collision source for this game version (otherwise conditionals are refused)")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Explicit avatar CENTER in meters")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-player", action="store_true",
                        help="Add the player figures and gravity read from --source, with the optional Mario 64 responses")
    parser.add_argument("--game-body", action="store_true",
                        help="Move the player as the game does (player_physics.n64_body) instead of with the approximations; needs --source-player")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.source and not args.collision:
            raise ImportFailure("Provide --source or --collision")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.level):
            raise ImportFailure("Level must be a simple folder name")
        if args.output.exists() and not args.force:
            raise ImportFailure(f"Output exists: {args.output}; use --force to replace it")
        folder = args.source / "levels" / args.level if args.source else None
        collision = args.collision or folder / "areas" / str(args.area) / "collision.inc.c"
        payload = import_level(collision=collision, source=args.source, level=args.level, area=args.area, scale=args.scale,
                               script=args.script or (folder / "script.c" if folder else None),
                               macro=args.macro or (folder / "areas" / str(args.area) / "macro.inc.c" if folder else None), spawn=args.spawn,
                               origin_url=args.origin_url, version=args.version)
        if args.source_player:
            if not args.source:
                raise ImportFailure("--source-player needs --source")
            try:
                from .sm64_responses import add_game_body, add_source_player
            except ImportError:
                from sm64_responses import add_game_body, add_source_player
            add_source_player(payload, args.source, args.scale)
            if args.game_body:
                add_game_body(payload)
        elif args.game_body:
            raise ImportFailure("--game-body needs --source-player")
        write_atomic(args.output, payload, args.force)
        counts = [sum(len(m[k]) for m in payload["meshes"]) for k in ("vertices", "triangles")]
        print(f"Imported STATIC collision: {counts[0]} vertices, {counts[1]} triangles -> {args.output}")
        print(f"Partial import: {len(payload['metadata']['import_report']['unsupported_records'])} unsupported records; inspect metadata.import_report before training.")
        return 0
    except (ImportFailure, OSError, UnicodeError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
