"""Background work of the editor's Generate dialog: candidates, their difficulty and a level's check.

The editor server runs this as a separate process, with one JSON request on standard input. It answers
with one JSON object per line, so each candidate shows as soon as it exists.

    {"mode": "generate", "kind": "gravity" | "coins" | "escalate", "seed": 1, "difficulty": 0.4,
     "count": 4, "segments": 4, "modules": ["planetoid"], "level": {...}, "variant": ""}
    {"mode": "measure", "level": {...}, "variant": "main", "seconds": 30}
    {"mode": "section", "level": {...}, "section": 0, "seed": 5, "kind": "planetoid", "difficulty": 0.4}
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

# Leave most of the processor to the editor and to any training that runs meanwhile.
os.environ.setdefault("RAYON_NUM_THREADS", str(max(2, (os.cpu_count() or 4) // 4)))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = ("planetoid", "mover_gauntlet", "gravity_flip", "enemy_bridge", "mixed_orbit")
MAX_CANDIDATES, MAX_BOXES = 8, 600


def _number(request: dict, key: str, default: float, low: float, high: float) -> float:
    value = request.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number from {low:g} to {high:g}")
    return value


def outline(level: dict[str, Any]) -> dict[str, Any]:
    """What a small plan view needs: [x, z, half x, half z, height, moves] per solid, the start and the star."""
    import numpy as np

    boxes = []
    for solid in level.get("platforms") or []:
        half = [solid["radius"]] * 3 if solid.get("radius") else [s / 2 for s in solid.get("size", (1, 1, 1))]
        x, y, z = solid["position"]
        boxes.append([x, z, half[0], half[2], y + half[1], bool(solid.get("motion"))])
    for mesh in level.get("meshes") or []:
        if not mesh.get("vertices"):
            continue
        points = np.asarray(mesh["vertices"], float) + np.asarray(mesh.get("position") or (0, 0, 0), float)
        low, high = points.min(0), points.max(0)
        boxes.append([*((low + high) / 2)[[0, 2]], *((high - low) / 2)[[0, 2]], high[1], bool(mesh.get("motion"))])
    boxes = [[round(float(v), 2) for v in box[:5]] + [box[5]] for box in boxes[:MAX_BOXES]]
    star = next((c["position"] for c in level.get("collectibles") or [] if c.get("kind") in ("star", "grand_star", "finish")), None)
    return {"boxes": boxes, "spawn": (level.get("spawn") or {}).get("position"), "star": star}


def build(request: dict[str, Any], index: int) -> tuple[dict[str, Any], int]:
    """One candidate. The same request always gives the same course."""
    seed = int(_number(request, "seed", 1, 0, 2**31)) + index
    difficulty = float(_number(request, "difficulty", 0.4, 0, 1))
    kind = request.get("kind")
    if kind == "gravity":
        from gravity_courses import generate_gravity_course

        chosen = request.get("modules") or list(MODULES)
        if not isinstance(chosen, list) or any(m not in MODULES for m in chosen):
            raise ValueError("modules must be names from " + ", ".join(MODULES))
        weights = {m: float(m in chosen) for m in MODULES}
        return generate_gravity_course(seed, difficulty, segments=int(_number(request, "segments", 4, 2, 12)),
                                       module_weights=weights), seed
    if kind == "coins":
        from coin_courses import course

        return course(seed, difficulty, full=True), seed
    if kind == "escalate":
        from escalate_difficulty import escalate_level

        if not isinstance(request.get("level"), dict):
            raise ValueError("Open a level to escalate it")
        level = escalate_level(request["level"], difficulty, seed=seed)
        level["name"] = f"{request['level'].get('name', 'Level')} (harder {difficulty:.2f}, seed {seed})"
        return level, seed
    raise ValueError("kind must be gravity, coins or escalate")


def check(level: dict[str, Any], variant: str, folder: Path, **options) -> tuple[dict[str, Any], list]:
    """The difficulty report, and the recorded states of its route for the editor's route viewer."""
    from course_difficulty import measure, replay, unsupported

    reason = unsupported(level, variant)
    if reason:
        return {"status": "not_measured", "reason": reason}, []
    path = folder / "level.json"
    path.write_text(json.dumps(level), encoding="utf-8")
    report = measure(level, path, variant, **options)
    actions = report.pop("_actions")
    run = replay(path, variant, actions, states=True)
    start = {"type": "start", "level": level.get("id"), "variant": report["variant"], "state": run["states"][0]}
    return report, [start, *({"type": "step", "action": a.tolist(), "state": s}
                             for a, s in zip(run["actions"], run["states"][1:]))]


def emit(**event) -> None:
    print(json.dumps(event, separators=(",", ":"), allow_nan=False), flush=True)


def main() -> int:
    try:
        request = json.loads(sys.stdin.buffer.read())
        with tempfile.TemporaryDirectory() as folder:
            if request["mode"] == "measure":
                report, frames = check(request["level"], str(request.get("variant", "")), Path(folder),
                                       seconds=float(_number(request, "seconds", 30, 1, 300)))
                emit(type="report", report=report, frames=frames)
                return 0
            if request["mode"] == "section":
                from regenerate_section import regenerate

                level = regenerate(request["level"], request.get("section"), int(_number(request, "seed", 1, 0, 2**31)),
                                   request.get("kind"), _number(request, "difficulty", 0.4, 0, 1))
                emit(type="section", level=level)
                return 0
            levels = []
            for index in range(int(_number(request, "count", 4, 1, MAX_CANDIDATES))):
                level, seed = build(request, index)
                levels.append(level)
                emit(type="candidate", index=index, seed=seed, name=level.get("name", ""), outline=outline(level), level=level)
            for index, level in enumerate(levels):
                variant = str(request.get("variant", "")) if request["kind"] == "escalate" else ""
                try:
                    report, _ = check(level, variant, Path(folder), seconds=15.0, routes=2)
                except Exception as error:  # one candidate the simulator refuses must not hide the others
                    report = {"status": "failed", "reason": str(error)}
                emit(type="measured", index=index, report=report)
    except ModuleNotFoundError as error:
        emit(type="error", error=f"This needs the Python package {error.name}: python -m pip install {error.name}")
        return 1
    except Exception as error:
        emit(type="error", error=str(error) or type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
