"""Verify TTC collision-inspection variants from their native spawns."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from verify_collections import semantic_hash


ROOT = Path(__file__).resolve().parents[1]
LEVEL = "levels/tick_tock_clock_original.json"
CLOCKS = ("slow", "fast", "stopped", "random")
STEPS = 120
SEEDS = tuple(range(8))
RAY_HEIGHT = 3.0


def active_motion_ids(document, variant):
    return sorted(
        mesh["id"] for mesh in document["meshes"]
        if mesh.get("motion") and (not mesh.get("variants") or variant in mesh["variants"])
    )


def evidence_errors(root, report):
    document = json.loads((Path(root) / LEVEL).read_bytes())
    native_digest = report.get("native_sha256", "")
    if (report.get("kind") != "native_collision_inspection"
            or report.get("level") != LEVEL or report.get("full_start") is not True
            or not isinstance(native_digest, str) or len(native_digest) != 64
            or report.get("level_semantic_sha256") != semantic_hash(document)):
        return ["Stale TTC collision inspection level or start evidence"]
    rows = report.get("results", [])
    if [row.get("variant") for row in rows] != [f"static_{clock}" for clock in CLOCKS]:
        return ["Incomplete TTC collision inspection coverage"]
    variants = {variant["id"]: variant for variant in document["variants"]}
    errors = []
    for clock, row in zip(CLOCKS, rows):
        variant = variants.get(row["variant"], {})
        ids = active_motion_ids(document, row["variant"])
        states = row.get("seeds", [])
        if (not ids or variant.get("goal_star") or variant.get("source_clock_setting") != clock
                or tuple(state.get("seed") for state in states) != SEEDS
                or not all(
                    state.get("steps") == STEPS and state.get("grounded") is True
                    and state.get("minimum_health") == 8 and state.get("deaths") == 0
                    and all(state.get(key) is False for key in ("success", "terminated", "truncated"))
                    and state.get("stars") == 0 and state.get("active_motion_ids") == ids
                    and type(state.get("support_ray_distance")) in (int, float)
                    and abs(state.get("support_ray_distance", 0) - (RAY_HEIGHT + 0.45)) < 0.002
                    and type(state.get("changed_poses")) is int
                    and 0 <= state.get("changed_poses", -1) <= len(ids)
                    and (state["changed_poses"] == 0) == (clock == "stopped")
                    and isinstance(state.get("final_pose_sha256"), str)
                    for state in states
                )
                or len({state["final_pose_sha256"] for state in states}) != (8 if clock == "random" else 1)):
            errors.append(f"Incomplete native collision inspection: {row['variant']}")
    return errors


def verify(library=None):
    import sys
    import numpy as np

    sys.path.insert(0, str(ROOT / "python"))
    from mario_rl import BatchEnv

    level_path = ROOT / LEVEL
    document = json.loads(level_path.read_bytes())
    rows = []
    for clock in CLOCKS:
        variant = f"static_{clock}"
        with BatchEnv(level_path, library=library, variant=variant, num_envs=len(SEEDS), seed=SEEDS[0]) as env:
            native = env.library_path
            before = [env.state(i)["mesh_poses"] for i in SEEDS]
            actions = np.zeros((len(SEEDS), 5), dtype=np.float32)
            minimum_health = np.full(len(SEEDS), 8)
            for _ in range(STEPS):
                observations, _, _, _, _ = env.step(actions)
                minimum_health = np.minimum(minimum_health, np.rint(observations[:, 13] * 8).astype(int))
            states = [env.state(i) for i in SEEDS]
            rays = np.asarray([[[x, y + RAY_HEIGHT, z, 0, -1, 0]]
                               for x, y, z in (state["position"] for state in states)], dtype=np.float32)
            distances = env.raycast(rays, max_distance=15)[:, 0]
        keys = ("steps", "grounded", "deaths", "success", "terminated", "truncated", "stars")
        results = []
        for i, state in enumerate(states):
            poses = state["mesh_poses"]
            results.append({
                **{key: state[key] for key in keys}, "seed": SEEDS[i], "minimum_health": int(minimum_health[i]),
                "support_ray_distance": float(distances[i]), "active_motion_ids": sorted(poses),
                "changed_poses": sum(pose != before[i].get(name) for name, pose in poses.items()),
                "final_pose_sha256": semantic_hash(poses),
            })
        rows.append({"variant": variant, "seeds": results})
    return {
        "kind": "native_collision_inspection", "created_utc": datetime.now(timezone.utc).isoformat(),
        "level": LEVEL, "level_semantic_sha256": semantic_hash(document), "full_start": True,
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(), "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.library)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    errors = evidence_errors(ROOT, report)
    print(json.dumps({"variants": len(report["results"]), "seeds_per_variant": len(SEEDS), "errors": errors}))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
