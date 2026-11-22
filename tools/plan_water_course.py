"""Offline native reachability search for static Sunshine red-coin water courses.

Voxel paths are collision proposals. The controlled episode advances only by
ordinary swim inputs from its original spawn; no states or goals are injected.
This is not a learned policy or RL training data.
"""

import argparse
from datetime import datetime, timezone
import heapq
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from surface_navigation import TriangleQuery, world_geometry


def water_route(query, start, destination, bounds, *, cell=1, max_nodes=20000):
    """Find a free-space path; retain the entire world's collision query."""
    start, destination, bounds = map(np.asarray, (start, destination, bounds))
    destinations = np.atleast_2d(destination)
    if cell <= 0 or not np.isfinite(cell) or max_nodes < 1:
        raise ValueError("Water search budgets must be positive")
    for destination in destinations:
        if query.path_clear([start, destination]):
            return [destination]
    radius = query.radius
    offsets = list(itertools.product((-1, 0, 1), repeat=3))
    offsets.remove((0, 0, 0))
    origin = np.rint(start / cell).astype(int)
    queue, previous, cost, free = [], {}, {}, {}

    def available(node):
        if node not in free:
            point = np.asarray(node) * cell
            free[node] = bool(
                (point >= bounds[0]).all()
                and (point <= bounds[1]).all()
                and query.clearance(point, radius)
            )
        return free[node]

    for offset in [(0, 0, 0)] + offsets:
        node = tuple(origin + offset)
        point = np.asarray(node) * cell
        if available(node) and query.path_clear([start, point]):
            cost[node] = float(np.linalg.norm(point - start))
            previous[node] = None
            heapq.heappush(
                queue,
                (cost[node] + np.linalg.norm(destinations - point, axis=1).min(), node),
            )
    closed = set()
    while queue and len(closed) < max_nodes:
        _, node = heapq.heappop(queue)
        if node in closed:
            continue
        closed.add(node)
        point = np.asarray(node) * cell
        reachable = [
            p
            for p in destinations
            if np.linalg.norm(point - p) <= 4 * cell and query.path_clear([point, p])
        ]
        if reachable:
            destination = min(reachable, key=lambda p: np.linalg.norm(point - p))
            points = [destination, point]
            while previous[node] is not None:
                node = previous[node]
                points.append(np.asarray(node) * cell)
            points = [start] + points[::-1]
            # Keep only turns that cannot be skipped by a collision-clear ray.
            route, cursor = [], 0
            while cursor < len(points) - 1:
                end = len(points) - 1
                while end > cursor + 1 and not query.path_clear(
                    [points[cursor], points[end]]
                ):
                    end -= 1
                route.append(points[end])
                cursor = end
            return route
        for offset in offsets:
            child = tuple(np.asarray(node) + offset)
            if child in closed or not available(child):
                continue
            candidate = np.asarray(child) * cell
            distance = cost[node] + np.linalg.norm(candidate - point)
            if distance >= cost.get(child, float("inf")):
                continue
            if query.path_clear([point, candidate]):
                cost[child] = distance
                previous[child] = node
                heapq.heappush(
                    queue,
                    (
                        distance
                        + np.linalg.norm(destinations - candidate, axis=1).min(),
                        child,
                    ),
                )
    raise ValueError(
        f"No collision-clear water route within the node budget ({len(closed)} visited)"
    )


def pickup_approaches(query, item, position, radius):
    point = np.asarray(item["position"], dtype=float)
    if query.clearance(point, query.radius):
        return [point]
    # A pickup's sensor can be reached from a nearby body-clear point even when
    # its center intersects scenery. Native collection still decides success.
    reach = radius + query.radius - 0.1
    choices = []
    for offset in itertools.product(np.linspace(-reach, reach, 5), repeat=3):
        offset = np.asarray(offset)
        if np.linalg.norm(offset) <= reach and query.clearance(
            point + offset, query.radius
        ):
            choices.append(point + offset)
    if not choices:
        raise ValueError(f"No body-clear pickup approach for {item['id']}")
    return sorted(
        choices,
        key=lambda p: np.linalg.norm(p - point) + 0.01 * np.linalg.norm(p - position),
    )


def plan(
    level, variant, output, *, library=None, cell=1, max_steps=16000, max_nodes=20000
):
    level, output = Path(level).resolve(), Path(output)
    document = json.loads(level.read_text(encoding="utf-8-sig"))
    selected = next(v for v in document["variants"] if v["id"] == variant)
    goal = next(
        c for c in document["collectibles"] if c["id"] == selected.get("goal_star")
    )
    needed = goal.get("requires", {}).get("red_coins", 0)
    coins = [
        c
        for c in document["collectibles"]
        if c["kind"] == "red_coin"
        and (not c.get("variants") or variant in c["variants"])
    ]
    if (
        document.get("physics_profile") != "sunshine"
        or not document.get("water")
        or document.get("gravity", {}).get("mode") != "uniform"
        or document.get("gravity_fields")
        or document.get("gravity", {}).get("vector", [1, 0, 1])[::2] != [0, 0]
        or needed < 1
        or len(coins) < needed
        or any(c.get("spawn") for c in coins)
        or any(
            m.get("motion") or m.get("assembly") or m.get("collapse")
            for key in ("meshes", "platforms")
            for m in document.get(key, [])
        )
    ):
        raise ValueError(
            "Select a static Sunshine water mission with directly available red coins"
        )
    if max_steps < 1:
        raise ValueError("The control budget must be positive")
    triangles, _ = world_geometry(document, variant)
    query = TriangleQuery(triangles, 0.45)
    bounds = [document["bounds"][side] for side in ("min", "max")]
    controls, log, state = [], [], {}
    try:
        with BatchEnv(level, variant=variant, library=library) as env:
            state = env.state()
            while not state["success"]:
                pending = [c for c in coins if c["id"] not in state["collected"]]
                if state["red_coins"] >= needed:
                    pending = [goal]
                item = min(
                    pending,
                    key=lambda c: np.linalg.norm(
                        np.asarray(c["position"]) - state["position"]
                    ),
                )
                points = pickup_approaches(
                    query, item, np.asarray(state["position"]), item.get("radius", 0.5)
                )
                route = water_route(
                    query,
                    state["position"],
                    points,
                    bounds,
                    cell=cell,
                    max_nodes=max_nodes,
                )
                for index, waypoint in enumerate(route):
                    best, stale = float("inf"), 0
                    while len(controls) < max_steps:
                        observation = env.observations[0]
                        position, velocity = observation[:3] * 50, observation[3:6] * 20
                        delta = waypoint - position
                        if index < len(route) - 1 and np.linalg.norm(delta) < 0.35:
                            break
                        desired = np.clip(delta[[0, 2]] * 1.2, -4, 4)
                        stick = (desired + 0.6 * (desired - velocity[[0, 2]])) / 6
                        stick /= max(1, np.linalg.norm(stick))
                        action = np.zeros((1, 8), np.float32)
                        action[0, :2] = stick
                        action[0, 2] = delta[1] > 0.03
                        action[0, 3] = delta[1] < -0.03
                        env.step(action)
                        controls.append(action[0].tolist())
                        state = env.state()
                        if item["id"] in state["collected"] or state["success"]:
                            break
                        distance = np.linalg.norm(delta)
                        if distance < best - 0.03:
                            best, stale = distance, 0
                        else:
                            stale += 1
                        if state["terminated"] or state["truncated"] or stale > 240:
                            raise RuntimeError(
                                f"Native swimming blocked before {item['id']}"
                            )
                    if item["id"] in state["collected"] or state["success"]:
                        break
                    if len(controls) >= max_steps:
                        raise RuntimeError(
                            "Water traversal budget exhausted without native success"
                        )
                log.append(
                    {
                        "target": item["id"],
                        "steps": len(controls),
                        "red_coins": state["red_coins"],
                        "success": state["success"],
                    }
                )
                print(json.dumps(log[-1]), flush=True)
            return state
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "kind": "native_water_planner_not_learned_policy",
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "level": (
                        level.relative_to(ROOT).as_posix()
                        if level.is_relative_to(ROOT)
                        else str(level)
                    ),
                    "variant": variant,
                    "hold": 1,
                    "steps": len(controls),
                    "controls": controls,
                    "validated_native_success": bool(state.get("success", False)),
                    "last_state": {
                        k: state.get(k)
                        for k in ("position", "steps", "red_coins", "stars", "success")
                    },
                    "search_log": log,
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--cell", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=16000)
    parser.add_argument("--max-nodes", type=int, default=20000)
    plan(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
