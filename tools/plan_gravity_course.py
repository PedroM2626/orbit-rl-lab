"""Search native course traversal using the simulator's local gravity frames.

Geometry routes are optimistic proposals. An isolated native batch chooses
controls, which are then executed from the real episode spawn. Partial runs
are saved as incomplete. No controls or labels are supplied to RL training.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.kinematics import NativeKinematics
from gravity_navigation import GravitySurfaceGraph
from surface_navigation import world_geometry
from plan_course import HopSearch, goal_route, jump_modes, packed_controls
from verify_sequences import saved_controls


def progress_route(graph, start, destination):
    """Reach a live frontier when a later switch/assembly hides the full route.

    This is only a proposal. Being closer to a target never counts as completing
    it, and the live episode is advanced only after native candidate execution.
    """
    try:
        return goal_route(graph, start, destination), False
    except ValueError:
        # Expand the reachable components even if the destination has no floor.
        try:
            route = graph.route(start, destination)
            endpoint = np.asarray(route[-1]["position"])
            if (
                np.linalg.norm(endpoint - destination)
                >= np.linalg.norm(np.asarray(start) - destination) - 1.0
            ):
                raise ValueError(
                    "No improving reachable frontier in the current native geometry"
                )
            return route, True
        except ValueError:
            reachable = getattr(
                graph, "last_closed", {graph.component[graph.nearest(start)]}
            )
    nodes = np.flatnonzero(np.isin(graph.component, list(reachable)))
    distances = np.linalg.norm(graph.points[nodes] - destination, axis=1)
    node = int(nodes[np.argmin(distances)])
    if distances.min() >= np.linalg.norm(np.asarray(start) - destination) - 1.0:
        raise ValueError(
            "No improving reachable frontier in the current native geometry"
        )
    return graph.route(start, graph.points[node]), True


def navigate(
    level,
    variant,
    output,
    *,
    library=None,
    cell=1.2,
    max_hops=300,
    target=None,
    via_launcher=None,
    margin=40,
    bounds=None,
    prefix=None,
    assembly_targets=False,
    stagnation_hops=64,
    character=None,
    secondary_nozzle=None,
):
    document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
    selected = next(v for v in document["variants"] if v["id"] == variant)
    goal = next(
        (
            c
            for c in document.get("collectibles", [])
            if c["id"] == selected.get("goal_star")
        ),
        None,
    )
    if goal is None and target is None:
        raise ValueError(
            "Select a variant with an explicit goal, or pass --target for a milestone"
        )
    if target is not None and via_launcher is not None:
        raise ValueError("A milestone target cannot also request a launcher")
    launcher = None
    if via_launcher is not None:
        launcher = next(
            (s for s in document.get("launchers", []) if s["id"] == via_launcher), None
        )
        if launcher is None:
            raise ValueError("Unknown launcher ID")
    controls = []
    log = []
    last_state = {}
    milestone = False
    failure = None
    search = HopSearch(
        level, variant, library, character=character, secondary_nozzle=secondary_nozzle
    )

    def step(source, action):
        nonlocal last_state
        source.step(np.asarray(action, np.float32)[None, :])
        controls.append(np.asarray(action, dtype=float).tolist())
        # Preserve the exact endpoint even if planning fails after this action.
        # Debug JSON is only used by this offline planner, never by RL step().
        last_state = source.state()

    try:
        with BatchEnv(
            level,
            variant=variant,
            library=library,
            character=character,
            secondary_nozzle=secondary_nozzle,
        ) as source:
            kin = NativeKinematics(source)
            if prefix:
                saved = json.loads(Path(prefix).read_text(encoding="utf-8-sig"))
                if saved.get("character") != character:
                    raise ValueError("Prefix character mismatch")
                if saved.get("secondary_nozzle") != secondary_nozzle:
                    raise ValueError("Prefix secondary nozzle mismatch")
                if saved["variant"] != variant:
                    raise ValueError("Prefix variant mismatch")
                for action in saved_controls(saved):
                    for _ in range(saved["hold"]):
                        step(source, action)
                if source.terminated[0] or source.truncated[0]:
                    raise ValueError("Prefix must end alive")
            for _ in range(120):
                if (
                    source.observations[0, 12]
                    or source.terminated[0]
                    or source.truncated[0]
                ):
                    break
                step(source, [0] * 5)
            stages = (
                [("launcher", np.asarray(launcher["position"], float))]
                if launcher
                else []
            )
            stages.append(
                (
                    "milestone" if target is not None else "goal",
                    np.asarray(
                        target if target is not None else goal["position"], float
                    ),
                )
            )
            for stage, destination in stages:
                graph = None
                route = []
                partial = False
                cursor = 1
                rebuilds = 0
                best_distance = float("inf")
                last_progress_hop = 0
                for hop in range(max_hops):
                    state = source.state()
                    last_state = state
                    if state["success"]:
                        return state
                    if state["terminated"] or state["truncated"]:
                        raise RuntimeError("Native episode ended before the target")
                    distance = np.linalg.norm(
                        np.asarray(state["position"]) - destination
                    )
                    if distance < best_distance - 0.5:
                        best_distance = distance
                        last_progress_hop = hop
                    elif stagnation_hops and hop - last_progress_hop >= stagnation_hops:
                        raise RuntimeError(
                            "No native progress within the configured hop budget; prefix saved as incomplete"
                        )
                    if stage != "goal" and np.linalg.norm(
                        np.asarray(state["position"]) - destination
                    ) < (launcher["radius"] + 0.45 if stage == "launcher" else 0.65):
                        if stage == "milestone":
                            milestone = True
                        break
                    if graph is None:
                        tri, safe = world_geometry(
                            document, variant, state, assembly_targets=assembly_targets
                        )
                        region = (
                            np.asarray(bounds, float)
                            if bounds is not None
                            else np.array(
                                [
                                    np.minimum(state["position"], destination) - margin,
                                    np.maximum(state["position"], destination) + margin,
                                ]
                            )
                        )
                        keep = (
                            (tri.max(axis=1) >= region[0] - 1)
                            & (tri.min(axis=1) <= region[1] + 1)
                        ).all(axis=1)
                        # Source jump modes are expressed relative to the level's
                        # downward fallback; the graph scales them by local g.
                        parameters = (
                            source.physics_parameters()
                            if hasattr(source._lib, "mrl_physics_parameters_json")
                            else {}
                        )
                        modes = jump_modes(
                            {**document, "gravity": {"vector": [0, -28, 0]}},
                            parameters.get("player_physics"),
                        )
                        graph = GravitySurfaceGraph(
                            tri[keep],
                            safe[keep],
                            kin.gravity,
                            cell=cell,
                            radius=parameters.get("body_radius", 0.45),
                            jump_modes=modes,
                            bounds=region,
                        )
                        row = {
                            "stage": stage,
                            "rebuild": rebuilds,
                            **graph.stats,
                            "source_distance": float(
                                np.linalg.norm(
                                    graph.points[graph.nearest(state["position"])]
                                    - state["position"]
                                )
                            ),
                            "target_distance": float(
                                np.linalg.norm(
                                    graph.points[graph.nearest(destination)]
                                    - destination
                                )
                            ),
                        }
                        log.append(row)
                        print(json.dumps(row), flush=True)
                        cache = Path(output).with_suffix(".nav.npz")
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(
                            cache,
                            triangles=tri[keep],
                            safe=safe[keep],
                            points=graph.points,
                            ups=graph.ups,
                            components=graph.component,
                        )
                        route, partial = progress_route(
                            graph, state["position"], destination
                        )
                        cursor = 1
                        print(
                            json.dumps(
                                {
                                    "stage": stage,
                                    "samples": len(graph.points),
                                    "components": len(graph.groups),
                                    "route_nodes": len(route),
                                    "partial_frontier": partial,
                                    "rebuild": rebuilds,
                                }
                            ),
                            flush=True,
                        )
                    if cursor >= len(route) and partial:
                        graph = None
                        rebuilds += 1
                        continue
                    if cursor >= len(route):
                        aim = destination
                        is_jump = True
                        end = cursor
                    else:
                        end = cursor
                        start = np.asarray(state["position"])
                        up = np.asarray(state["up"])
                        while (
                            end + 1 < len(route)
                            and not route[end]["jump"]
                            and not route[end + 1]["jump"]
                        ):
                            point = np.asarray(route[end + 1]["position"])
                            delta = point - start
                            if (
                                np.linalg.norm(delta) > 2.2
                                or abs(delta.dot(up)) > 0.3
                                or not graph.path_clear([start, point])
                            ):
                                break
                            end += 1
                        aim = np.asarray(route[end]["position"])
                        is_jump = route[cursor]["jump"]
                    with source.snapshot() as snapshot:
                        result = search.choose(
                            snapshot, aim, horizon=180 if is_jump else 120
                        )
                    if result is None or (
                        result[1]["distance"] > 0.65 and not result[1]["success"]
                    ):
                        if is_jump and cursor < len(route):
                            graph.blocked.add(
                                (route[cursor - 1]["node"], route[cursor]["node"])
                            )
                            try:
                                route, partial = progress_route(
                                    graph, state["position"], destination
                                )
                                cursor = 1
                                print(
                                    json.dumps(
                                        {
                                            "rejected_native_portal": True,
                                            "stage": stage,
                                            "hop": hop,
                                        }
                                    ),
                                    flush=True,
                                )
                                continue
                            except ValueError:
                                pass
                        if rebuilds < 6:
                            rebuilds += 1
                            graph = None
                            # Let an already-triggered assembly finish, keeping
                            # every waiting action in the full-start recording.
                            for _ in range(8):
                                step(source, [0] * 5)
                            continue
                        raise RuntimeError(
                            f"Native traversal blocked at {aim.tolist()}: {None if result is None else result[1]}"
                        )
                    actions, info = result
                    for action in actions:
                        step(source, action)
                    last_state = source.state()
                    if last_state["success"]:
                        return last_state
                    row = {
                        "stage": stage,
                        "hop": hop,
                        "target": aim.tolist(),
                        "position": last_state["position"],
                        **info,
                    }
                    log.append(row)
                    print(json.dumps(row), flush=True)
                    cursor = end + 1
                else:
                    raise RuntimeError("Traversal hop budget exhausted")
                if stage == "launcher":
                    # Trigger and follow the actual launch actor; no state warp.
                    step(source, [0] * 5)
                    step(source, [0, 0, 0, 0, 1])
                    for _ in range(
                        int(
                            (
                                launcher["flight_seconds"]
                                + launcher.get("charge_seconds", 0)
                            )
                            * 30
                        )
                        + 90
                    ):
                        state = source.state()
                        if state["success"]:
                            break
                        if state["launcher"] is None:
                            break
                        step(source, [0] * 5)
                    last_state = source.state()
                    if (
                        np.linalg.norm(
                            np.asarray(last_state["position"])
                            - np.asarray(launcher["path"][-1])
                        )
                        > 3
                    ):
                        raise RuntimeError(
                            "Native launcher did not reach its destination"
                        )
            last_state = source.state()
            if target is None and not last_state["success"]:
                raise RuntimeError("Target approached without native course success")
            return last_state
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        search.close()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "kind": "native_gravity_planner_not_learned_policy",
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "level": str(Path(level).resolve()),
                    "variant": variant,
                    "character": character,
                    "secondary_nozzle": secondary_nozzle,
                    "hold": 1,
                    "controls": packed_controls(controls),
                    "steps": len(controls),
                    "validated_native_success": bool(last_state.get("success", False)),
                    "status": (
                        "complete"
                        if last_state.get("success", False)
                        else "milestone" if milestone else "incomplete"
                    ),
                    "failure": failure,
                    "milestone_reached": milestone,
                    "assembly_target_heuristic": assembly_targets,
                    "target": None if target is None else list(target),
                    "last_state": {
                        k: last_state[k]
                        for k in (
                            "position",
                            "up",
                            "steps",
                            "health",
                            "stars",
                            "success",
                        )
                        if k in last_state
                    },
                    "search_log": log,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--character", choices=("mario", "luigi", "wario", "yoshi"))
    p.add_argument("--secondary-nozzle", choices=("hover", "rocket", "turbo"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--cell", type=float, default=1.2)
    p.add_argument("--max-hops", type=int, default=300)
    p.add_argument(
        "--stagnation-hops",
        type=int,
        default=64,
        help="Stop and save an incomplete prefix after this many hops without progress (0 disables)",
    )
    p.add_argument("--target", type=float, nargs=3)
    p.add_argument("--via-launcher")
    p.add_argument("--margin", type=float, default=40)
    p.add_argument("--bounds", type=float, nargs=6)
    p.add_argument("--prefix", type=Path)
    p.add_argument(
        "--assembly-targets",
        action="store_true",
        help="Propose future assembled floors; native rollouts must still reach them",
    )
    a = p.parse_args()
    navigate(
        a.level,
        a.variant,
        a.output,
        library=a.library,
        cell=a.cell,
        max_hops=a.max_hops,
        target=a.target,
        via_launcher=a.via_launcher,
        margin=a.margin,
        bounds=None if a.bounds is None else np.asarray(a.bounds).reshape(2, 3),
        prefix=a.prefix,
        assembly_targets=a.assembly_targets,
        stagnation_hops=a.stagnation_hops,
        character=a.character,
        secondary_nozzle=a.secondary_nozzle,
    )


if __name__ == "__main__":
    main()
