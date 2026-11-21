"""Search a uniform-gravity course using collision navigation and native rollouts.

This is a privileged reachability tool, not a learner. It never supplies labels
to PPO/BTR. Optimistic geometric edges are accepted only after native replay.
Moving geometry is sampled at the current state; frozen-clock variants are the
most useful starting point. Radial/gravity-field courses require another sampler.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from surface_navigation import SurfaceGraph, world_geometry
from gravity_navigation import tangent_frames


def jump_modes(document):
    p = document.get("player_physics", {})
    g = -document["gravity"]["vector"][1]
    speed = p.get("run_speed", 10)
    factors = p.get("jump_run_factors") or [p.get("jump_run_factor", 0)] * 3
    modes = [
        (v + factor * speed, g, speed)
        for v, factor in zip(p.get("jump_speeds", [11.5, 13, 16]), factors)
    ]
    if document.get("physics_profile") == "sunshine":
        # Match the simulator's SUN_JUMP1/2/3 and running-force multipliers.
        # Sunshine overrides the generic jump table inside State::step.
        speed = 32.0 * 0.3
        modes = [
            (force * 0.3 + factor * speed, g, speed)
            for force, factor in ((42, 0.25), (52, 0.25), (75, 0.15))
        ]
    modes.append((p.get("backflip_speed", 16), g, speed))
    forward = p.get("long_jump_forward", 17)
    if p.get("long_jump_multiplier", 0):
        forward = min(forward, speed * p["long_jump_multiplier"])
    modes.append(
        (p.get("long_jump_speed", 8), g * p.get("long_jump_gravity_scale", 1), forward)
    )
    return modes


class HopSearch:
    """Feedback-control candidates evaluated in an isolated snapshot batch."""

    def __init__(self, level, variant, library=None):
        # Repeated normal jumps prepare a double/triple on the source platform.
        self.specs = [
            (mode, wait, gain, offset)
            for mode in ("walk", "single", "double", "triple", "backflip", "long")
            for wait in (0, 4, 7, 12)
            for gain in (1.6, 2.8, 4.5)
            for offset in (-0.25, 0.0, 0.25)
        ]
        self.env = BatchEnv(
            level, variant=variant, num_envs=len(self.specs), library=library
        )
        self.mode = np.array([s[0] for s in self.specs])
        self.wait = np.array([s[1] for s in self.specs])
        self.gain = np.array([s[2] for s in self.specs])
        self.offset = np.array([s[3] for s in self.specs])
        self.run_speed = (
            json.loads(Path(level).read_text(encoding="utf-8-sig"))
            .get("player_physics", {})
            .get("run_speed", 10)
        )

    def choose(self, source, target, *, horizon=180):
        n = len(self.specs)
        target = np.asarray(target, dtype=np.float64)
        obs = self.env.restore(source)[0]
        start = obs[0, :3].copy() * 50
        up0 = obs[0, 6:9].astype(np.float64)
        direction = target - start
        direction -= up0 * direction.dot(up0)
        if np.linalg.norm(direction) < 1e-6:
            direction = tangent_frames(up0[None, :])[1][0]
        direction /= max(np.linalg.norm(direction), 1e-6)
        sideways = np.cross(up0, direction)
        world_target = np.tile(target, (n, 1)) + self.offset[:, None] * sideways
        required = np.select(
            [self.mode == "double", self.mode == "triple", self.mode == "walk"],
            [2, 3, 0],
            default=1,
        )
        count = np.zeros(n, int)
        cooldown = np.zeros(n, int)
        landed = np.zeros(n, bool)
        last_ground = obs[:, 12] > 0.5
        stable = np.zeros(n, int)
        history = []
        best = None
        best_score = math.inf
        for t in range(horizon):
            position, velocity = obs[:, :3] * 50, obs[:, 3:6] * 20
            grounded = obs[:, 12] > 0.5
            new_landing = grounded & ~last_ground & (count > 0)
            landed |= new_landing
            cooldown[new_landing] = 1
            # Before a combo's final jump, stay over the launch platform.
            up = obs[:, 6:9].astype(np.float64)
            right, forward = tangent_frames(up)
            aim = world_target.copy()
            preparing = (count < required - 1) | (
                (count == required - 1) & ~grounded & (required > 1)
            )
            # Boundary samples leave no space for a running third launch.
            # Prepare further inside the launch platform; failed retreats are
            # simply rejected by the native landing test.
            retreat = np.minimum(self.wait / 30 * self.run_speed + 0.3, 2.0)
            aim[preparing] = start - direction * retreat[preparing, None]
            delta = aim - position
            delta -= up * np.sum(delta * up, axis=1)[:, None]
            desired = delta * self.gain[:, None]
            length = np.linalg.norm(desired, axis=1)
            desired *= np.minimum(1, self.run_speed / np.maximum(length, 1e-6))[:, None]
            planar = velocity - up * np.sum(velocity * up, axis=1)[:, None]
            stick = (desired + 0.6 * (desired - planar)) / self.run_speed
            # Running approach is needed for long jumps and the third launch.
            final_runup = (count == required - 1) & (self.wait > 0) & grounded
            run_direction = direction[None, :] + self.offset[:, None] * sideways
            run_direction -= up * np.sum(run_direction * up, axis=1)[:, None]
            stick[final_runup] = run_direction[final_runup]
            back = (self.mode == "backflip") & (count == 0)
            stick[back] = -direction * 0.18
            length = np.linalg.norm(stick, axis=1)
            stick /= np.maximum(1, length)[:, None]
            actions = np.zeros((n, 5), np.float32)
            actions[:, :2] = np.column_stack(
                [np.sum(stick * right, axis=1), np.sum(stick * forward, axis=1)]
            )
            actions[:, 2] = (~grounded & (count > 0)).astype(np.float32)
            ready = grounded & (count < required) & (cooldown == 0)
            # A short running interval follows each landing, within the DS
            # eight-frame combo window. The first launch can also use a run-up.
            launch_delay = np.where(count == required - 1, self.wait, 0)
            ready &= np.where(count == 0, t >= launch_delay, landed)
            delayed = ready & final_runup & (cooldown == 0)
            # Landing age is tracked separately from jump-button release.
            if t == 0:
                landing_age = np.zeros(n, int)
            landing_age = np.where(new_landing, 0, landing_age + 1)
            ready[delayed & (count > 0)] &= (
                landing_age[delayed & (count > 0)]
                >= launch_delay[delayed & (count > 0)]
            )
            actions[ready, 2] = 1
            actions[ready & ((self.mode == "long") | (self.mode == "backflip")), 3] = 1
            count[ready] += 1
            landed[ready] = False
            cooldown = np.maximum(0, cooldown - 1)
            history.append(actions)
            last_ground = grounded
            obs, _, term, trunc, _ = self.env.step(actions)
            grounded = obs[:, 12] > 0.5
            stable = np.where(grounded & (count >= required), stable + 1, 0)
            error = obs[:, :3] * 50 - target
            distance = np.linalg.norm(error, axis=1)
            speed = np.linalg.norm(obs[:, 3:6] * 20, axis=1)
            score = distance + 0.08 * speed + t * 0.0002
            eligible = (stable >= 4) & ~term & ~trunc
            score[~eligible] = math.inf
            winner = int(np.argmin(score))
            if score[winner] < best_score:
                best_score = float(score[winner])
                best = (winner, t + 1, float(distance[winner]), False)
            # A native success is accepted even if the star is collected in air.
            for index in np.flatnonzero(term):
                if self.env.state(int(index))["success"]:
                    best = (int(index), t + 1, 0.0, True)
                    break
            if best and (best[3] or (best[2] < 0.24 and t > best[1] + 8)):
                break
        if best is None:
            return None
        index, steps, distance, success = best
        controls = np.asarray(history[:steps], np.float32)[:, index].copy()
        return controls, {
            "distance": distance,
            "success": success,
            "candidate": self.specs[index],
            "steps": steps,
        }

    def close(self):
        self.env.close()


def goal_route(graph, start, goal):
    """A collectible in air need not share the nearest floor's component."""
    distance = np.linalg.norm(graph.points - np.asarray(goal), axis=1)
    considered = set()
    for node in np.argsort(distance):
        if distance[node] > 6:
            break
        group = int(graph.component[node])
        if group in considered:
            continue
        point = graph.points[node]
        if distance[node] > 0.8 and not any(
            graph.path_clear(arc)
            for arc in graph.arcs(point, np.asarray(goal), intercept=True)
        ):
            continue
        considered.add(group)
        try:
            return graph.route(start, point)
        except ValueError:
            pass
    raise ValueError(
        "No collision-clear route to a floor from which the goal can be intercepted"
    )


def plan(level, variant, output, *, library=None, cell=0.75, max_hops=400, prefix=None):
    document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
    gravity = document.get("gravity", {})
    if (
        gravity.get("mode") != "uniform"
        or document.get("gravity_fields")
        or gravity.get("vector", [1, 0, 1])[::2] != [0, 0]
    ):
        raise ValueError("This navigation sampler requires uniform downward Y gravity")
    selected = next(v for v in document["variants"] if v["id"] == variant)
    goal_id = selected.get("goal_star")
    if not goal_id:
        raise ValueError("Select a variant with an explicit goal star")
    goal = next(c for c in document["collectibles"] if c["id"] == goal_id)
    controls, log = [], []
    last_state = {}
    search = HopSearch(level, variant, library)
    try:
        with BatchEnv(level, variant=variant, library=library) as source:
            if prefix:
                from verify_sequences import saved_controls

                recording = json.loads(Path(prefix).read_text(encoding="utf-8-sig"))
                if recording["variant"] != variant:
                    raise ValueError(
                        "Prefix variant does not match the requested course"
                    )
                for action in saved_controls(recording):
                    for _ in range(recording["hold"]):
                        source.step(action[None, :])
                        controls.append(action.tolist())
                if source.terminated[0] or source.truncated[0]:
                    raise ValueError("Prefix must end in a live state")
            # The original warp drops Mario above the first floor. Keep every
            # settling action in the saved full-start sequence.
            while not source.observations[0, 12] and len(controls) < 120:
                source.step(np.zeros((1, 5), np.float32))
                controls.append([0.0] * 5)
            state = source.state()
            last_state = state
            tri, safe = world_geometry(document, variant, state)
            graph = SurfaceGraph(
                tri,
                safe,
                cell=cell,
                gravity=-gravity["vector"][1],
                jump_modes=jump_modes(document),
            )
            print(
                f"Navigation: {len(graph.points)} samples, {len(graph.groups)} platforms",
                flush=True,
            )
            route = goal_route(graph, state["position"], goal["position"])
            cursor = 1
            failures = 0
            for hop in range(max_hops):
                if source.state()["success"]:
                    break
                if cursor >= len(route):
                    target, is_jump = goal["position"], True
                else:
                    # Coalesce only line-clear, approximately level walking
                    # edges; vertical steps remain explicit native trials.
                    end = cursor
                    start = np.array(source.state()["position"])
                    while (
                        end + 1 < len(route)
                        and not route[end]["jump"]
                        and not route[end + 1]["jump"]
                    ):
                        point = np.array(route[end + 1]["position"])
                        if (
                            np.linalg.norm(point - start) > 2.5
                            or abs(point[1] - start[1]) > 0.3
                            or not graph.path_clear([start, point])
                        ):
                            break
                        end += 1
                    target, is_jump = route[end]["position"], route[cursor]["jump"]
                with source.snapshot() as snapshot:
                    result = search.choose(
                        snapshot, target, horizon=180 if is_jump else 120
                    )
                    if result is None or (
                        result[1]["distance"] > 0.65 and not result[1]["success"]
                    ):
                        if is_jump and cursor < len(route) and failures < 24:
                            edge = (route[cursor - 1]["node"], route[cursor]["node"])
                            graph.blocked.add(edge)
                            failures += 1
                            print(
                                f"Rejected geometric portal {edge}; replanning from the unchanged native snapshot",
                                flush=True,
                            )
                            route = goal_route(
                                graph, source.state()["position"], goal["position"]
                            )
                            cursor = 1
                            continue
                        raise RuntimeError(
                            f"Native traversal blocked at route point {cursor}: target={target}, best={None if result is None else result[1]}"
                        )
                    actions, info = result
                    for action in actions:
                        source.step(action[None, :])
                        controls.append(action.tolist())
                log.append(
                    {
                        "hop": hop,
                        "target": target,
                        **info,
                        "position": source.state()["position"],
                    }
                )
                last_state = source.state()
                print(json.dumps(log[-1]), flush=True)
                if cursor < len(route):
                    cursor = end + 1
            state = source.state()
            last_state = state
            if not state["success"]:
                raise RuntimeError("Traversal budget exhausted without native success")
            return state
    finally:
        search.close()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "kind": "native_geometric_planner_not_learned_policy",
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "level": (
                        Path(level).resolve().relative_to(ROOT).as_posix()
                        if Path(level).resolve().is_relative_to(ROOT)
                        else str(Path(level).resolve())
                    ),
                    "variant": variant,
                    "hold": 1,
                    "controls": controls,
                    "steps": len(controls),
                    "validated_native_success": bool(last_state.get("success", False)),
                    "last_state": {
                        k: last_state[k]
                        for k in (
                            "position",
                            "steps",
                            "health",
                            "coins",
                            "red_coins",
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
            encoding="utf8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--cell", type=float, default=0.75)
    parser.add_argument("--max-hops", type=int, default=400)
    parser.add_argument(
        "--prefix",
        type=Path,
        help="Replay an existing live prefix from the original spawn",
    )
    args = parser.parse_args()
    plan(
        args.level,
        args.variant,
        args.output,
        library=args.library,
        cell=args.cell,
        max_hops=args.max_hops,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
