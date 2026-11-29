"""Validate a reference route with native controls from the original spawn.

This offline search may inspect a human route and exact snapshots. It is a
privileged reachability check, never a learned policy or an RL training input.
Every accepted control is recorded; failures retain a replayable live prefix.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.kinematics import NativeKinematics
from plan_course import HopSearch, packed_controls
from gravity_navigation import GravitySurfaceGraph
from surface_navigation import world_geometry
from verify_sequences import saved_controls


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def route_points(path, scale):
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    points = np.asarray(document["waypoints"], dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 2
        or not np.isfinite(points).all()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(
            "A route needs at least two finite xyz waypoints and a positive scale"
        )
    return points * scale


def route_events(path, points, document, variant):
    """Validate mandatory native collection/activation events in a reference."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    families = {
        "collected": "collectibles",
        "activated_switches": "switches",
        "broken_breakables": "breakables",
    }
    result = {}
    for key, events in data.get("required_events", {}).items():
        if str(int(key)) != key or not 1 <= int(key) < len(points) or not events:
            raise ValueError("Required event index is outside the reference route")
        result[int(key)] = []
        for event in events:
            field, item_id = event.get("field"), event.get("id")
            if field not in families:
                raise ValueError("Unsupported required native event field")
            item = next(
                (
                    item
                    for item in document.get(families[field], [])
                    if item["id"] == item_id
                ),
                None,
            )
            if item is None or item.get("variants") and variant not in item["variants"]:
                raise ValueError(
                    f"Required native event is unavailable in this variant: {item_id}"
                )
            result[int(key)].append({"field": field, "id": item_id})
    return result


def nearby_landings(document, variant, state, kinematics, reference):
    """Propose nearby floors when a projection waypoint lies between landings.

    Assembly destinations are optimistic proposals. Native rollouts still have
    to trigger their real actors and finish on a live collision surface.
    """
    start, reference = np.asarray(state["position"]), np.asarray(reference)
    bounds = np.array(
        [np.minimum(start, reference) - 6, np.maximum(start, reference) + 6]
    )
    triangles, safe = world_geometry(document, variant, state, assembly_targets=True)
    mask = (
        (triangles.max(axis=1) >= bounds[0]) & (triangles.min(axis=1) <= bounds[1])
    ).all(axis=1)

    def gravity(points):
        result = kinematics.gravity(points)
        if document.get("gravity", {}).get("retain_direction"):
            empty = np.linalg.norm(result, axis=1) < 1e-6
            result[empty] = -np.asarray(state["up"]) * np.linalg.norm(
                document["gravity"]["vector"]
            )
        return result

    try:
        graph = GravitySurfaceGraph(
            triangles[mask], safe[mask], gravity, cell=0.8, bounds=bounds
        )
    except ValueError:
        return []
    distance = np.linalg.norm(graph.points - reference, axis=1)
    remaining = np.linalg.norm(start - reference)
    candidates, accepted = [], []
    for index in np.argsort(distance):
        point = graph.points[index]
        if distance[index] > 4.5 or distance[index] > remaining - 0.75:
            break
        if any(np.linalg.norm(point - other) < 1.2 for other in accepted):
            continue
        accepted.append(point)
        candidates.append((point, float(distance[index])))
        if len(candidates) >= 12:
            break
    return candidates


def navigate(
    level,
    variant,
    route,
    output,
    *,
    scale=1.0,
    body_offset=0.45,
    tolerance=1.0,
    lookahead=4,
    horizon=180,
    max_hops=300,
    prefix=None,
    allow_air=False,
    modes=None,
    surface_detours=False,
    trim_prefix_steps=0,
    survival_frames=6,
    seed=0,
    character=None,
    secondary_nozzle=None,
    library=None,
    preserve_health=False,
    prefer_farthest=False,
):
    level, route, output = Path(level).resolve(), Path(route).resolve(), Path(output)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Simulation seed must be an unsigned 64-bit integer")
    if prefix and Path(prefix).resolve() == output.resolve():
        raise ValueError(
            "Use a separate output path so a rejected prefix remains intact"
        )
    if trim_prefix_steps < 0 or int(trim_prefix_steps) != trim_prefix_steps:
        raise ValueError("Prefix trimming must be a nonnegative frame count")
    if survival_frames < 0 or int(survival_frames) != survival_frames:
        raise ValueError("Endpoint survival must be a nonnegative frame count")
    if trim_prefix_steps and not prefix:
        raise ValueError("Prefix trimming requires a prefix recording")
    points = route_points(route, scale)
    if lookahead < 1 or horizon < 1 or max_hops < 1 or tolerance <= 0:
        raise ValueError("Search budgets and tolerance must be positive")
    if not isinstance(prefer_farthest, bool):
        raise ValueError("prefer_farthest must be a boolean")
    if not np.isfinite(body_offset) or body_offset < 0:
        raise ValueError("Body offset must be finite and nonnegative")
    document = json.loads(level.read_text(encoding="utf-8-sig"))
    required_events = route_events(route, points, document, variant)
    recording_requirements = {}
    for events in required_events.values():
        for event in events:
            field = f"required_{event['field']}"
            recording_requirements.setdefault(field, set()).add(event["id"])
    identity = {"level_sha256": fingerprint(level), "route_sha256": fingerprint(route)}
    controls, log, attempts = [], [], []
    last_state, failure, cursor = {}, None, 1
    prefix_info = None
    search = None

    def unmet_events():
        return [
            (index, event)
            for index, events in sorted(required_events.items())
            for event in events
            if event["id"] not in last_state.get(event["field"], [])
        ]

    def finish():
        missing = unmet_events()
        if missing:
            ids = ", ".join(event["id"] for _, event in missing)
            raise RuntimeError(f"Native goal reached before required route events: {ids}")
        return last_state

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        recording = {
            "kind": "native_route_guided_search_not_a_learned_policy",
            "level": str(level),
            "variant": variant,
            **identity,
            **{field: sorted(ids) for field, ids in recording_requirements.items()},
            "route": {"path": str(route), "scale": scale, "body_offset": body_offset},
            "hold": 1,
            "simulation_seed": seed,
            "character": character,
            "secondary_nozzle": secondary_nozzle,
            "controls": packed_controls(controls),
            "steps": len(controls),
            "route_cursor": cursor,
            "validated_native_success": bool(last_state.get("success")) and not unmet_events(),
            "last_state": {
                k: last_state.get(k)
                for k in (
                    "position",
                    "up",
                    "steps",
                    "health",
                    "success",
                    "terminated",
                    "truncated",
                )
            },
            "search_log": log,
            "attempts": attempts,
            "failure": failure,
            "prefix": prefix_info,
            "search_parameters": {
                "modes": modes,
                "tolerance": tolerance,
                "horizon": horizon,
                "lookahead": lookahead,
                "prefer_farthest": prefer_farthest,
                "max_hops": max_hops,
                "allow_air": allow_air,
                "surface_detours": surface_detours,
                "survival_frames": survival_frames,
                "preserve_health": preserve_health,
            },
        }
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(json.dumps(recording, indent=2), encoding="utf-8")
        temporary.replace(output)

    def step(source, action):
        nonlocal last_state
        source.step(np.asarray(action, np.float32)[None, :])
        controls.append(np.asarray(action, dtype=float).tolist())
        last_state = source.state()

    try:
        with BatchEnv(
            level,
            variant=variant,
            seed=seed,
            library=library,
            character=character,
            secondary_nozzle=secondary_nozzle,
        ) as source:
            identity["native_sha256"] = fingerprint(source.library_path)
            if prefix:
                previous = json.loads(Path(prefix).read_text(encoding="utf-8-sig"))
                if previous.get("character") != character:
                    raise ValueError("Prefix character mismatch")
                if previous.get("secondary_nozzle") != secondary_nozzle:
                    raise ValueError("Prefix secondary nozzle mismatch")
                if previous.get("simulation_seed", 0) != seed:
                    raise ValueError("Prefix simulation seed mismatch")
                if (
                    previous["variant"] != variant
                    or Path(previous["level"]).resolve() != level
                ):
                    raise ValueError("Prefix level or variant mismatch")
                for key, digest in identity.items():
                    if key in previous and previous[key] != digest:
                        raise ValueError(f"Prefix {key} mismatch")
                if "route_cursor" not in previous:
                    raise ValueError(
                        "A guided prefix must retain its next route cursor"
                    )
                cursor = int(previous["route_cursor"])
                if not 1 <= cursor <= len(points):
                    raise ValueError("Prefix cursor lies outside the route")
                prefix_actions = np.repeat(
                    saved_controls(previous), previous["hold"], axis=0
                )
                if trim_prefix_steps >= len(prefix_actions):
                    raise ValueError(
                        "Prefix trimming must leave at least one original control"
                    )
                prefix_info = {
                    "path": str(Path(prefix).resolve()),
                    "sha256": fingerprint(prefix),
                    "trimmed_steps": trim_prefix_steps,
                }
                if trim_prefix_steps:
                    prefix_actions = prefix_actions[:-trim_prefix_steps]
                    cursor = max(1, cursor - 1)
                else:
                    log.extend(previous.get("search_log", []))
                for action in prefix_actions:
                    step(source, action)
            last_state = source.state()
            kin = NativeKinematics(source)
            search = HopSearch(
                level,
                variant,
                library,
                modes=modes,
                character=character,
                secondary_nozzle=secondary_nozzle,
                preserve_health=preserve_health,
            )
            for _ in range(0 if prefix else 120):
                if (
                    source.observations[0, 12]
                    or last_state.get("gravity_road") is not None
                    or source.terminated[0]
                    or source.truncated[0]
                ):
                    break
                step(source, [0] * 5)
            for hop in range(max_hops):
                if last_state["success"]:
                    return finish()
                if last_state["terminated"] or last_state["truncated"]:
                    raise RuntimeError("Native episode ended before course success")
                pending = unmet_events()
                # A launcher/transport or an imported prefix cannot skip a
                # collection just because it moved beyond that reference point.
                if pending:
                    cursor = min(cursor, pending[0][0])
                if last_state.get("gravity_road") is None:
                    binding = None
                    for road in document.get("gravity_roads", []):
                        if road["id"] in last_state.get("disabled_gravity_roads", []):
                            continue
                        if road.get("variants") and variant not in road["variants"]:
                            continue
                        origin = np.asarray(road["position"])
                        axis = np.asarray(road["axis"])
                        axis = axis / np.linalg.norm(axis)
                        position = np.asarray(last_state["position"])
                        along = np.clip(
                            np.dot(origin - position, axis), 0, road["length"]
                        )
                        target = origin - axis * along
                        if np.linalg.norm(target - position) > max(
                            10, road["radius"] + 2
                        ):
                            continue
                        with source.snapshot() as snapshot:
                            candidate = search.choose(
                                snapshot,
                                target,
                                horizon=horizon,
                                require_grounded=False,
                                stop_on_bind=True,
                            )
                        if candidate and candidate[1].get("bound_actor"):
                            binding = candidate
                            break
                    if binding is not None:
                        actions, info = binding
                        for action in actions:
                            step(source, action)
                        log.append(
                            {
                                "route_cursor": cursor,
                                "position": last_state["position"],
                                **info,
                            }
                        )
                        save()
                if last_state.get("gravity_road") is not None:
                    road = last_state["gravity_road"]
                    for _ in range(1000):
                        if (
                            last_state.get("gravity_road") is None
                            or last_state["terminated"]
                            or last_state["truncated"]
                        ):
                            break
                        step(source, [0] * 5)
                    if cursor < len(points):
                        cursor += int(
                            np.argmin(
                                np.linalg.norm(
                                    points[cursor:] - last_state["position"], axis=1
                                )
                            )
                        )
                        if pending:
                            cursor = min(cursor, pending[0][0])
                    log.append(
                        {
                            "gravity_road": road,
                            "position": last_state["position"],
                            "route_cursor": cursor,
                        }
                    )
                    save()
                    if last_state["success"]:
                        return finish()
                    if last_state["terminated"] or last_state["truncated"]:
                        raise RuntimeError(
                            "Native episode ended during gravity-road transport"
                        )
                # Launchers advance the real world, including all actor clocks.
                for launcher in document.get("launchers", []):
                    if (
                        np.linalg.norm(
                            np.asarray(last_state["position"]) - launcher["position"]
                        )
                        < launcher["radius"] + 0.45  # native BODY_RADIUS sensor overlap
                    ):
                        step(source, [0] * 5)
                        step(source, [0, 0, 0, 0, 1])
                        if last_state.get("launcher") is not None:
                            for _ in range(600):
                                if (
                                    last_state.get("launcher") is None
                                    or last_state["terminated"]
                                    or last_state["truncated"]
                                ):
                                    break
                                step(source, [0] * 5)
                            if cursor < len(points):
                                cursor += int(
                                    np.argmin(
                                        np.linalg.norm(
                                            points[cursor:] - last_state["position"],
                                            axis=1,
                                        )
                                    )
                                )
                                if pending:
                                    cursor = min(cursor, pending[0][0])
                            save()
                if last_state["success"]:
                    return finish()
                if cursor >= len(points):
                    raise RuntimeError(
                        "Reference route ended without native course success"
                    )
                chosen = None
                with source.snapshot() as snapshot:
                    endpoints = (True,)
                    if surface_detours:
                        endpoints = (True, False)
                    if allow_air:
                        endpoints = (
                            (True, False) if last_state["grounded"] else (False, True)
                        )
                    for grounded in endpoints:
                        if not grounded and chosen is None and surface_detours:
                            for point, reference_distance in nearby_landings(
                                document, variant, last_state, kin, points[cursor]
                            ):
                                result = search.choose(snapshot, point, horizon=horizon)
                                if result and (
                                    result[1]["distance"] < 0.65 or result[1]["success"]
                                ):
                                    result[1].update(
                                        surface_detour=True,
                                        reference_distance=reference_distance,
                                        landing_target=point.tolist(),
                                    )
                                    chosen = cursor, result
                                    break
                            if chosen is not None:
                                break
                        if not grounded and not allow_air:
                            break
                        indices = range(
                            cursor,
                            min(
                                cursor + lookahead,
                                len(points),
                                pending[0][0] + 1 if pending else len(points),
                            ),
                        )
                        if prefer_farthest:
                            indices = reversed(indices)
                        for index in indices:
                            event = (
                                pending[0][1]
                                if pending and index == pending[0][0]
                                else None
                            )
                            gravity = kin.gravity(
                                points[index : index + 1].astype(np.float32)
                            )[0]
                            magnitude = np.linalg.norm(gravity)
                            if magnitude < 1e-6:
                                if not document.get("gravity", {}).get(
                                    "retain_direction"
                                ):
                                    raise ValueError(
                                        "Route waypoint has no usable native gravity"
                                    )
                                up = np.asarray(last_state["up"])
                            else:
                                up = -gravity / magnitude
                            target = points[index] + body_offset * up
                            result = search.choose(
                                snapshot,
                                target,
                                horizon=horizon,
                                require_grounded=grounded,
                                air_continuation=not grounded,
                                arrival_radius=None if grounded else tolerance,
                                minimum_survival=survival_frames,
                                interaction=(
                                    (event["field"], event["id"]) if event else None
                                ),
                            )
                            info = result[1] if result else None
                            attempt = {
                                "hop": hop,
                                "route_index": index,
                                "require_grounded": grounded,
                                "result": info,
                            }
                            attempts.append(attempt)
                            print(json.dumps(attempt), flush=True)
                            if result and (
                                info["success"]
                                or info.get("interacted_target")
                                or info["distance"] < tolerance
                                and event is None
                            ):
                                chosen = index, result
                                break
                        if chosen is not None:
                            break
                if chosen is None:
                    raise RuntimeError(
                        f"No live native endpoint near route points {cursor}..{min(cursor + lookahead, len(points)) - 1}"
                    )
                index, (actions, info) = chosen
                for action in actions:
                    step(source, action)
                cursor = index if info.get("surface_detour") else index + 1
                log.append(
                    {"route_index": index, "position": last_state["position"], **info}
                )
                save()
            if not last_state.get("success"):
                raise RuntimeError("Hop budget exhausted before native course success")
            return finish()
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        if search:
            search.close()
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--body-offset", type=float, default=0.45)
    parser.add_argument("--tolerance", type=float, default=1)
    parser.add_argument("--lookahead", type=int, default=4)
    parser.add_argument("--prefer-farthest", action="store_true", help="Try the furthest eligible waypoint first without skipping mandatory native events")
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--max-hops", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--character", choices=("mario", "luigi", "wario", "yoshi"))
    parser.add_argument("--secondary-nozzle", choices=("hover", "rocket", "turbo"))
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--allow-air", action="store_true")
    parser.add_argument("--preserve-health", action="store_true", help="Reject candidate rollouts that lose health, including their survival interval")
    parser.add_argument("--surface-detours", action="store_true")
    parser.add_argument("--trim-prefix-steps", type=int, default=0)
    parser.add_argument(
        "--survival-frames",
        "--landing-survival",
        dest="survival_frames",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "walk",
            "single",
            "double",
            "triple",
            "backflip",
            "long",
            "spin_single",
            "spin_backflip",
            "spin_triple",
            "spin_long",
            "rise_single",
            "rise_backflip",
            "spin_rise_backflip",
            "wall",
            "spin_wall",
            "wall_backflip",
            "spin_wall_backflip",
            "hover_single",
            "hover_backflip",
            "hover_triple",
            "hover_long",
        ),
    )
    parser.add_argument("--library", type=Path)
    navigate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
