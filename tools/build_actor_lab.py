"""Create a small, original test course with one isolated encounter per preset."""

import argparse
from pathlib import Path

from enemy_ai_catalog import BEHAVIOR_SPECS, reference_enemy
from import_sm64 import write_atomic

ROOT = Path(__file__).resolve().parents[1]


def build_lab():
    level = {
        "schema_version": 1,
        "id": "actor_lab",
        "name": "Active / Actor lab",
        "description": "Choose a preset in Variant. Observe from cover or cross the arena to the finish.",
        "physics_profile": "galaxy",
        "default_variant": "yumbo",
        "max_steps": 3600,
        "spawn": {"position": [0, 0.55, -5], "yaw": 0},
        "bounds": {"min": [-20, -8, -20], "max": [20, 24, 20]},
        "platforms": [
            {
                "id": "floor",
                "shape": "box",
                "position": [0, -0.5, 0],
                "size": [24, 1, 26],
            },
            {
                "id": "cover",
                "shape": "box",
                "position": [-3, 1.3, -1],
                "size": [3.5, 2.6, 0.5],
            },
            {
                "id": "step",
                "shape": "box",
                "position": [4.5, 0.5, 3],
                "size": [3.5, 1, 3],
            },
        ],
        "enemies": [],
        "collectibles": [
            {"id": "exit", "kind": "finish", "position": [0, 0.7, 10], "radius": 1.2}
        ],
        "variants": [],
    }
    for name in sorted(BEHAVIOR_SPECS):
        boss = name in {"boss", "king_bobomb", "turtle_boss", "big_boo"}
        radius = 1.15 if boss else 0.65
        height = radius
        if name in {
            "swoop",
            "fly_guy",
            "lakitu",
            "klepto",
            "kameck",
            "lamp_trap",
            "super_dreamer",
        }:
            height = 3.7
        if name in {"urchin", "amp", "ghost", "telesa"}:
            height = 1.9
        level["variants"].append(
            {"id": name, "name": name.replace("_", " ").title(), "goal_star": "exit"}
        )
        enemy = reference_enemy(
            "actor_" + name,
            [0, height, 3],
            name,
            {},
            radius=radius,
            boss=boss,
            variants=[name],
        )
        enemy["source"] = {"fidelity": "authored_actor_test"}
        level["enemies"].append(enemy)
    return level


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "levels/actor_lab.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    write_atomic(args.output, build_lab(), force=args.force)
