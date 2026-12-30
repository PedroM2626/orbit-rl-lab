"""Make one section of a generated gravity course anew and keep the rest.

The new section starts where the old one started. What comes after it moves as a whole to meet its end, so edits
made to the other sections stay as they are. Objects that belong to no section, such as the ones added by hand, move
only if they stand past the old section's end; inside it they stay where they are.

    python tools/regenerate_section.py runs/course.json --section 3 --seed 5 --output runs/course_b.json
    python tools/regenerate_section.py runs/course.json --section 3 --seed 5 --kind enemy_bridge --difficulty 0.2 --output runs/course_b.json

Sections count from 1. The result is not checked: use tools/course_difficulty.py or the editor's check.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gravity_courses import COUNTERS, MODULE_KINDS, SECTION_GROUPS, _add_section, _new_ids, _vec
from join_stages import OBJECTS, POINTS, shifted

GRAVITY = 25.0


def _move(item: Any, offset: np.ndarray, keys: tuple = ()) -> Any:
    """A copy with every world point moved; sizes, axes and a mesh's own vertices stay."""
    if isinstance(item, list):
        return [_move(v, offset, keys) for v in item]
    if not isinstance(item, dict):
        return item
    return {k: np.round(shifted(value, offset), 4).tolist() if (*keys, k) in POINTS and value
            else value if k in ("vertices", "triangles", "surfaces", "metadata") else _move(value, offset, (*keys, k))
            for k, value in item.items()}


def _place(item: dict[str, Any]) -> list[float] | None:
    return item.get("position") or item.get("center")


def _extent(level: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    points = np.array([o["position"] for g in ("platforms", "meshes", "collectibles") for o in level.get(g) or [] if "position" in o], float)
    return points.min(0), points.max(0)


def regenerate(level: dict[str, Any], index: int, seed: int, kind: str | None = None,
               difficulty: float | None = None) -> dict[str, Any]:
    """The course with section `index` (from 0) made anew. The input is left as it is."""
    sections = (level.get("metadata") or {}).get("sections")
    if not sections:
        raise ValueError("This level has no recorded sections. Generate a gravity course to get them.")
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(sections):
        raise ValueError(f"section must be from 1 to {len(sections)}")
    out = copy.deepcopy(level)
    sections = out["metadata"]["sections"]
    old = sections[index]
    kind = kind or old["kind"]
    if kind not in MODULE_KINDS:
        raise ValueError("kind must be one of " + ", ".join(MODULE_KINDS))
    d = float(old["difficulty"] if difficulty is None else difficulty)
    if not 0 <= d <= 1:
        raise ValueError("difficulty must be from 0 to 1")

    gone, before, after = set(old["ids"]), set(), set()
    for i, section in enumerate(sections):
        (before if i < index else after if i > index else gone).update(section["ids"])
    old_exit = np.asarray(old["exit"], float)

    def follows(item: dict[str, Any]) -> bool:
        if item.get("id") in after:
            return True
        place = _place(item)
        return item.get("id") not in before and place is not None and place[0] >= old_exit[0]

    # Build the section alone, with the priorities its place in the course asks for.
    fields = out.get("gravity_fields") or []
    replaced = [f["priority"] for f in fields if f.get("id") in gone]
    earlier = [f.get("priority", 0) for f in fields if f.get("id") in before]
    first = min(replaced) if replaced else max(earlier, default=9) + 1
    part: dict[str, Any] = {group: [] for group in SECTION_GROUPS}
    counters = {**dict.fromkeys(COUNTERS, 0), "priority": first}
    strength = float(np.linalg.norm((out.get("gravity") or {}).get("vector") or [0, GRAVITY, 0])) or GRAVITY
    checkpoints = [w.get("respawn", False) for w in out.get("waypoints") or [] if not w.get("spawn")]
    end = _add_section(part, np.random.default_rng(seed), index, kind, d, tuple(old["entry"]), counters, strength,
                       any(checkpoints) or not checkpoints)
    offset = np.asarray(_vec(end)) - old_exit
    raised = counters["priority"] - first - len(replaced)

    # Names must stay unique in the whole level.
    taken = {o["id"] for value in out.values() if isinstance(value, list) for o in value
             if isinstance(o, dict) and "id" in o and o["id"] not in gone}
    for group in SECTION_GROUPS:
        for item in part[group]:
            base, name, n = item["id"], item["id"], 2
            while name in taken:
                name, n = f"{base}_{n}", n + 1
            item["id"] = name
            taken.add(name)

    low, high = _extent(level)
    for group in dict.fromkeys([*SECTION_GROUPS, *OBJECTS]):
        items = out.get(group)
        if not isinstance(items, list) and not part.get(group):
            continue
        items = items or []
        kept, at, seen_old = [], 0, False
        for item in items:
            if item.get("id") in gone:
                # Waypoints are visited in this order: the new ones take the place of the old ones.
                if not seen_old:
                    at, seen_old = len(kept), True
                continue
            if not seen_old and (item.get("id") in before or not follows(item)):
                at = len(kept) + 1
            if follows(item):
                item = _move(item, offset)
                if group == "gravity_fields" and "priority" in item:
                    item["priority"] += raised
            kept.append(item)
        out[group] = [*kept[:at], *part.get(group, []), *kept[at:]]

    for section in sections[index + 1:]:
        section["entry"], section["exit"] = (_vec(np.asarray(section[k], float) + offset) for k in ("entry", "exit"))
    sections[index] = {"kind": kind, "difficulty": round(d, 4), "seed": int(seed), "entry": old["entry"], "exit": _vec(end),
                       "ids": _new_ids(part, set())}
    # The world keeps the room it had around the course.
    if out.get("bounds"):
        new_low, new_high = _extent(out)
        out["bounds"] = {"min": _vec(np.asarray(out["bounds"]["min"]) + new_low - low),
                         "max": _vec(np.asarray(out["bounds"]["max"]) + new_high - high)}
    coins = sum(int(c.get("value", 1)) for c in out["collectibles"] if c.get("kind") == "coin")
    for star in out["collectibles"]:
        if (star.get("requires") or {}).get("coins", 0) > coins:
            star["requires"]["coins"] = coins
    if "modules" in out["metadata"]:
        out["metadata"]["modules"] = [s["kind"] for s in sections]
    counts = out["metadata"].get("counts")
    if counts:
        counts.update({g: len(out[g]) for g in ("platforms", "gravity_fields", "enemies", "hazards", "waypoints")},
                      moving_platforms=sum(1 for p in out["platforms"] if p.get("motion")),
                      coins=sum(1 for c in out["collectibles"] if c.get("kind") == "coin"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("level", type=Path)
    parser.add_argument("--section", type=int, required=True, help="which section, from 1")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--kind", choices=MODULE_KINDS, help="default: the kind it has")
    parser.add_argument("--difficulty", type=float, help="default: the one it was made with")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        level = regenerate(json.loads(args.level.read_text(encoding="utf-8")), args.section - 1, args.seed, args.kind, args.difficulty)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(level, indent=2), encoding="utf-8")
    print(f"{args.output}: {' > '.join(s['kind'] for s in level['metadata']['sections'])}")


if __name__ == "__main__":
    main()
