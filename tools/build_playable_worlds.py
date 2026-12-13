"""Build private, playable variants of the local DS and Sunshine imports.

Keep authored world challenges separate from goals decoded from the game.
Run with --ds-rom PATH and/or --sunshine-dir levels.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import sys
import tempfile
from pathlib import Path

import import_sm64ds_stages as stages
from import_sunshine import write_atomic
from enemy_ai_catalog import attach_actor_ai

ROOT = Path(__file__).resolve().parents[1]


def anchor_returns(level):
    """An entrance may be high above the floor. Find the actual landing surface."""
    import numpy as np
    from mario_rl import BatchEnv

    finishes = [
        item
        for item in level["collectibles"]
        if item.get("source", {}).get("fidelity") == "authored_training_event"
    ]
    if not finishes:
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "probe.json"
        write_atomic(path, level)
        neutral = np.zeros((1, 5), dtype=np.float32)
        for item in finishes:
            variant = item["variants"][0]
            with BatchEnv(path, variant=variant) as env:
                for step in range(180):
                    env.step(neutral)
                    if env.terminated[0] or env.truncated[0]:
                        break
                    if env.observations[0, 12] > 0:
                        state = env.state()
                        if state["deaths"]:
                            break
                        item["position"] = state["position"]
                        item["source"]["landing_step"] = step + 1
                        break
                if "landing_step" not in item["source"]:
                    raise ValueError(f"No safe landing in {level['id']}/{variant}")


def challenge(level, key, label, requires):
    """Return to the entrance after the event. Never synthesize a game star."""
    variant = "practice_" + key
    goal = variant + "_return"
    level["variants"].append(
        {
            "id": variant,
            "name": "Practice / " + label + " and return",
            "goal_star": goal,
        }
    )
    level["collectibles"].append(
        {
            "id": goal,
            "kind": "finish",
            "variants": [variant],
            "position": level["spawn"]["position"],
            "radius": 1.3,
            "requires": requires,
            "spawn": {"trigger": "requirements", "at": "authored"},
            "source": {"fidelity": "authored_training_event"},
        }
    )


def add_challenges(level):
    items = Counter(
        c["kind"]
        for c in level["collectibles"]
        if not c.get("variants") and not c.get("spawn")
    )
    for kind, cap in (("coin", 10), ("blue_coin", 3)):
        if items[kind]:
            count = min(items[kind], cap)
            challenge(
                level,
                kind,
                f"Collect {count} {kind.replace('_', ' ')}(s)",
                {kind + "s": count},
            )
    targets = sum(
        e["kind"] in ("goomba", "bobomb", "sms_hamukuri")
        and not e.get("variants")
        and e.get("galaxy_ai", {}).get("stompable", True)
        and e.get("galaxy_ai", {}).get("behavior") not in {"koopa","karon"}
        for e in level["enemies"]
    )
    if targets:
        count = min(targets, 3)
        challenge(level, "enemies", f"Defeat {count} enemies", {"enemy_kills": count})
    if not any(v.get("goal_star") for v in level["variants"]):
        raise ValueError(f"No supported goal for {level['id']}")
    level["default_variant"] = next(
        v["id"] for v in level["variants"] if v.get("goal_star")
    )
    level["max_steps"] = max(level["max_steps"], 18000)


def patrols(mesh, enemies):
    """Short reference patrols on sampled ground. Reject cliffs and steep slopes."""
    cells = defaultdict(list)
    for triangle in mesh["triangles"]:
        a, b, c = [mesh["vertices"][i] for i in triangle]
        ux, uz = b[0] - a[0], b[2] - a[2]
        vx, vz = c[0] - a[0], c[2] - a[2]
        det = ux * vz - uz * vx
        if abs(det) < 1e-6:
            continue
        face = (a, b, c, ux, uz, vx, vz, det)
        for x in range(
            math.floor(min(a[0], b[0], c[0]) / 4),
            math.floor(max(a[0], b[0], c[0]) / 4) + 1,
        ):
            for z in range(
                math.floor(min(a[2], b[2], c[2]) / 4),
                math.floor(max(a[2], b[2], c[2]) / 4) + 1,
            ):
                cells[x, z].append(face)

    def ground(x, y, z):
        hits = []
        for a, b, c, ux, uz, vx, vz, det in cells[math.floor(x / 4), math.floor(z / 4)]:
            u = ((x - a[0]) * vz - (z - a[2]) * vx) / det
            v = ((z - a[2]) * ux - (x - a[0]) * uz) / det
            if u >= -1e-5 and v >= -1e-5 and u + v <= 1.00001:
                hits.append(a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]))
        return min(hits, key=lambda h: abs(h - y), default=None)

    for e in enemies:
        if e["kind"] not in {"goomba", "bobomb"} or e.get("galaxy_ai"):
            continue
        x, y, z = e["position"]
        floor = ground(x, y, z)
        if floor is None or abs(y - floor) > 1.5:
            continue
        best = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            points = [[x, floor + e["radius"], z]]
            height = floor
            for i in range(1, 7):
                px, pz = x + dx * i * 0.4, z + dz * i * 0.4
                h = ground(px, height, pz)
                if h is None or abs(h - height) > 0.24:
                    break
                points.append([px, h + e["radius"], pz])
                height = h
            if len(points) > len(best):
                best = points
        if len(best) >= 3:
            e["source"].update(
                placement=e["position"], notice="Reference ground patrol on local KCL."
            )
            e.update(
                position=best[0],
                patrol=best,
                speed=1.25 if e["kind"] == "goomba" else 0.9,
            )


def playable_ds(ctx, stage, name, *, expanded=False):
    ds = stages.ds
    level = stages.build_stage(ctx, stage, display_name=name)
    parsed, *_ = stages.read_stage_overlay(ctx, stage)
    spawners, _ = ds.build_enemy_spawners(parsed, stages.SCALE)
    entities = ds.build_playable_entities(
        parsed,
        stages.SCALE,
        amps=True,
        heave_ho_motion=True,
        flame_chomp=True,
        source_switches=True,
        enemy_spawners=True,
    )
    if expanded:
        from enemy_ai_catalog import add_ds_actors
        add_ds_actors(ds, parsed, stages.SCALE, entities)
    entities["ds_enemy_spawners"] = spawners
    entities = stages._rename_prefix(entities, "ds_ttc_", f"ds_{stage}_")
    level.update(
        id=f"sm64ds_{stage}_play",
        name=f"DS / {name} / Playable",
        description="Local collision and placements, filtered goals and reference actors.",
        variants=[],
    )
    level["provenance"]["fidelity"] = "decoded_placements_reference_gameplay"
    level["metadata"]["limitations"] = [
        "Only decoded actors and goals, within this map. Boss scripts, water changes and area transitions are incomplete.",
        "Patrol paths and practice events are authored approximations. Mission reachability needs playtesting.",
    ]
    # The TTC decoder emits three clock aliases per filter. These maps have no clock.
    groups = (
        "collectibles",
        "switches",
        "breakables",
        "enemies",
        "poles",
        "hearts",
        "ds_enemy_spawners",
    )
    for group in groups:
        level[group] = entities[group]
        for item in level[group]:
            item["variants"] = sorted(
                {"_".join(v.split("_")[:2]) for v in item.get("variants", [])}
            )
    for number in ds.STAR_IDS:
        goal = entities["goals"].get(number)
        variant = f"star_{number}"
        label = f"Filter {number}"
        row = {"id": variant, "name": label + " / Explore"}
        if goal:
            target = next(c for c in level["collectibles"] if c["id"] == goal)
            requires = target.get("requires", {})
            active = [
                c
                for c in level["collectibles"]
                if not c["variants"] or variant in c["variants"]
            ]
            reds = sum(c["kind"] == "red_coin" for c in active)
            silvers = sum(bool(c["source"].get("silver_star")) for c in active)
            if (
                requires.get("red_coins", 0) <= reds
                and requires.get("stars", 0) <= silvers
                and requires.get("stars", 1) > 0
            ):
                row.update(
                    goal_star=goal,
                    name=f"Star {number} / "
                    + target["source"]["note"].split("(")[0].strip(),
                )
        level["variants"].append(row)
    if any(e["kind"] in {"ds_amp", "ds_thrower"} for e in level["enemies"]):
        level["player_physics"]["ds_motion"] = True
    # Stylistic surface choices for the editor. Never modify collision labels.
    if stage in {
        "bombhei_map",
        "battan_king_map",
        "high_mt",
        "tibi_deka_d",
        "tibi_deka_t",
    }:
        level["meshes"][0]["floor_material"] = "grass"
    elif stage in {"snow_mt", "snow_land"}:
        level["meshes"][0]["floor_material"] = "ice"
    elif stage == "fire_land":
        level["meshes"][0]["floor_material"] = "lava_rock"
    elif stage == "teresa_house":
        level["meshes"][0]["floor_material"] = "wood"
    patrols(level["meshes"][0], level["enemies"])
    attach_actor_ai(level["enemies"])
    add_challenges(level)
    level["metadata"]["import_report"] = {
        "counts": {group: len(level[group]) for group in groups},
        "unmapped_actor_counts": dict(
            Counter(
                r.get("internal_name") or r["category"] for r in entities["unsupported"]
            )
        ),
    }
    return level


# Axis in world space. Reference timing, kept out of the original scenes.
MOTIONS = {
    "BiaWatermill": ("rotate", 2, 0.45, 0),
    "BiaWatermillVertical": ("rotate", 0, 0.45, 0),
    "MiniWindmill": ("rotate", 2, 0.75, 0),
    "BiaTurnBridge": ("rotate", 1, 0.32, 0),
    "Cogwheel": ("rotate", 1, 0.48, 0),
    "Merrygoround": ("rotate", 1, 0.28, 0),
    "ShellCup": ("rotate", 1, 0.65, 0),
    "SwingBoard": ("swing", 2, 1.4, 0.32),
    "Viking": ("swing", 2, 0.75, 0.72),
    "FerrisWheel": ("rotate", 2, 0.17, 0),
}


def playable_sunshine(level):
    level["id"] += "_play"
    level["name"] = "Sunshine / " + level["provenance"]["scene"] + " / Playable"
    animated = Counter()
    for mesh in level["meshes"]:
        actor = mesh.get("source", {}).get("class")
        if actor in {
            "WoodBarrel",
            "WoodBox",
            "SwingBoard",
            "RiccoLog",
            "Viking",
            "BiaTurnBridge",
            "FruitsBoat",
        }:
            mesh["material"] = "wood"
        elif actor in {
            "Cogwheel",
            "FerrisWheel",
            "RailFence",
            "craneUpDown",
            "ShellCup",
        }:
            mesh["material"] = "metal"
        elif not actor and level["provenance"]["scene"] in {"monte0", "bianco0"}:
            mesh["floor_material"] = "grass"
        if "motion" in mesh:
            continue
        if actor == "craneUpDown":
            x, y, z = mesh["position"]
            motion = dict(
                kind="ping_pong",
                axis=[0, 1, 0],
                speed=0,
                path=[[x, y, z], [x, y + 4, z]],
                path_speed=1.5,
                path_ease=True,
            )
        elif actor in MOTIONS:
            kind, axis, speed, amplitude = MOTIONS[actor]
            motion = dict(
                kind=kind,
                speed=speed,
                amplitude=amplitude,
                axis=[int(i == axis) for i in range(3)],
            )
        else:
            continue
        mesh["motion"] = motion
        mesh["source"]["motion_fidelity"] = "reference_timing_and_axis"
        animated[actor] += 1
    level["import_report"]["reference_motions"] = dict(animated)
    attach_actor_ai(level["enemies"])
    add_challenges(level)
    return level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded-actors", action="store_true", help="Include additional verified ROM object/actor pairs with reference AI")
    parser.add_argument("--ds-rom", type=Path)
    parser.add_argument("--sunshine-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "levels/playable")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.ds_rom and not args.sunshine_dir:
        parser.error("specify --ds-rom or --sunshine-dir")

    sys.path.insert(0, str(ROOT / "python"))

    def save(level):
        anchor_returns(level)
        if args.expanded_actors:
            from enemy_ai_catalog import boss_practice
            boss_practice(level)
        target = args.output / (level["id"] + ".json")
        write_atomic(target, level, force=args.force)
        print(
            target.name,
            len(level["enemies"]),
            "enemies,",
            sum(bool(v.get("goal_star")) for v in level["variants"]),
            "goals",
        )

    if args.ds_rom:
        ctx = stages.load_rom_context(args.ds_rom)
        for stage, name in stages.MAIN_COURSES:
            save(playable_ds(ctx, stage, name, expanded=args.expanded_actors))
    if args.sunshine_dir:
        paths = sorted(args.sunshine_dir.glob("sunshine_*_main.json"))
        if not paths:
            parser.error("no Sunshine main course imports found")
        for path in paths:
            save(playable_sunshine(json.loads(path.read_text(encoding="utf-8-sig"))))


if __name__ == "__main__":
    main()
