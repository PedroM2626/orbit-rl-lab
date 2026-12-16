"""Search a uniform-gravity course using collision navigation and native rollouts.

This is a privileged reachability tool, not a learner. It never supplies labels
to PPO/BTR. Optimistic geometric edges are accepted only after native replay.
Moving geometry is sampled at the current state; frozen-clock variants are the
most useful starting point. Radial/gravity-field courses require another sampler.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from surface_navigation import SurfaceGraph, world_geometry, avatar_geometry
from pole_navigation import PoleSurfaceGraph
from gravity_navigation import tangent_frames

DEFAULT_STEP_COST = 0.0002


def jump_modes(document, physics=None, *, hover_seconds=0):
    p = document.get("player_physics", {}) if physics is None else physics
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
    if document.get("physics_profile") == "galaxy":
        # A native airborne spin adds 2 m/s. These optimistic arcs propose
        # portals only; snapshot rollouts must execute the boost and land.
        modes.extend(
            (v + 2, acceleration, planar) for v, acceleration, planar in list(modes)
        )
    forward = p.get("long_jump_forward", 17)
    if p.get("long_jump_multiplier", 0):
        forward = min(forward, speed * p["long_jump_multiplier"])
    modes.append(
        (p.get("long_jump_speed", 8), g * p.get("long_jump_gravity_scale", 1), forward)
    )
    if hover_seconds > 0 and document.get("physics_profile") == "sunshine":
        # Optimistic envelope only: extend flight time without increasing apex
        # height. Native candidates must switch nozzle, expend water and land.
        for vertical, acceleration, planar in list(modes):
            flight = 2 * vertical / acceleration
            factor = (flight / (flight + hover_seconds)) ** 2
            modes.append((vertical * math.sqrt(factor), acceleration * factor, planar))
    return modes


def packed_controls(controls):
    """Preserve legacy prefixes when extended Sunshine input is introduced."""
    if not controls:
        return []
    columns = max(len(action) for action in controls)
    return [list(action) + [0.0] * (columns - len(action)) for action in controls]


def hover_duration(document, state):
    if state.get("water", 0) <= 0 or state.get("secondary_nozzle") != "hover":
        return 0
    limit = (
        document.get("fludd", {})
        .get("nozzles", {})
        .get("hover", {})
        .get("max_active_seconds")
    )
    return 3 if limit is None else limit


class HopSearch:
    """Feedback-control candidates evaluated in an isolated snapshot batch."""

    def __init__(
        self,
        level,
        variant,
        library=None,
        *,
        modes=None,
        character=None,
        secondary_nozzle=None,
        preserve_health=False,
        gains=(1.6, 2.8, 4.5),
    ):
        if not isinstance(preserve_health, bool):
            raise ValueError("preserve_health must be a boolean")
        try:
            gains = tuple(float(gain) for gain in gains)
        except (TypeError, ValueError) as error:
            raise ValueError("Use nonempty finite positive steering gains") from error
        if not gains or any(not math.isfinite(gain) or gain <= 0 for gain in gains):
            raise ValueError("Use nonempty finite positive steering gains")
        self.preserve_health = preserve_health
        # Repeated normal jumps prepare a double/triple on the source platform.
        document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
        available = (
            "walk",
            "single",
            "double",
            "triple",
            "backflip",
            "long",
            "rise_single",
            "rise_backflip",
            "wall",
            "wall_backflip",
            "pound",
            "pound_backflip",
            "pound_triple",
        )
        if document.get("physics_profile") == "galaxy":
            available += (
                "spin_single",
                "spin_backflip",
                "spin_triple",
                "spin_long",
                "spin_rise_backflip",
                "spin_wall",
                "spin_wall_backflip",
            )
        fludd = document.get("fludd", {})
        self.hover_available = (
            document.get("physics_profile") == "sunshine"
            and bool(fludd)
            and (not fludd.get("variants") or variant in fludd["variants"])
        )
        if self.hover_available:
            available += (
                "hover_single",
                "hover_backflip",
                "hover_triple",
                "hover_long",
            )
        modes = available if modes is None else tuple(modes)
        if not modes or any(mode not in available for mode in modes):
            raise ValueError("Choose at least one supported native control mode")
        self.specs = [
            (mode, wait, gain, offset, preparation)
            for mode in modes
            for wait in (
                (0, 1, 2, 4, 7, 12)
                if mode.removeprefix("spin_").removeprefix("hover_") == "long"
                else (0, 4, 7, 12)
            )
            for gain in gains
            for offset in ((-2.0, 0.0, 2.0) if "wall" in mode else (-0.25, 0.0, 0.25))
            for preparation in (
                ("retreat", "forward")
                if mode.removeprefix("spin_")
                .removeprefix("hover_")
                .removeprefix("pound_")
                in ("double", "triple")
                else ("retreat",)
            )
        ]
        self.env = BatchEnv(
            level,
            variant=variant,
            num_envs=len(self.specs),
            library=library,
            character=character,
            secondary_nozzle=secondary_nozzle,
        )
        self.mode = np.array(
            [
                s[0]
                .removeprefix("spin_")
                .removeprefix("hover_")
                .removeprefix("rise_")
                .removeprefix("pound_")
                for s in self.specs
            ]
        )
        self.spin_boost = np.array([s[0].startswith("spin_") for s in self.specs])
        self.hover = np.array([s[0].startswith("hover_") for s in self.specs])
        self.action_dim = 8 if self.hover_available else 5
        self.rise_first = np.array(["rise_" in s[0] for s in self.specs])
        self.wall_jumps = np.array(["wall" in s[0] for s in self.specs])
        self.pounding = np.array([s[0].startswith("pound") for s in self.specs])
        self.mode[self.mode == "pound"] = "single"
        self.mode[self.wall_jumps] = "single"
        self.mode[np.array(["wall_backflip" in s[0] for s in self.specs])] = "backflip"
        self.wait = np.array([s[1] for s in self.specs])
        self.gain = np.array([s[2] for s in self.specs])
        self.offset = np.array([s[3] for s in self.specs])
        self.preparation = np.array([s[4] for s in self.specs])
        physics = document.get("player_physics", {})
        sunshine = document.get("physics_profile") == "sunshine"
        self.body_radius = 0.45
        self.sunshine = sunshine
        self.run_speed = 9.6 if sunshine else physics.get("run_speed", 10)
        self.combo_min_speed = 0 if sunshine else physics.get("combo_min_speed", 4)
        self.triple_min_speed = 7.5 if sunshine else physics.get("triple_min_speed", 0)

    def choose(
        self,
        source,
        target,
        *,
        horizon=180,
        require_grounded=True,
        stop_on_bind=False,
        air_continuation=False,
        arrival_radius=None,
        minimum_survival=0,
        collectible_id=None,
        collectible_radius=0.5,
        interaction=None,
        grounded_frames=4,
        step_cost=DEFAULT_STEP_COST,
    ):
        if not math.isfinite(step_cost) or step_cost < 0:
            raise ValueError("Step cost must be finite and nonnegative")
        if type(grounded_frames) is not int or grounded_frames < 1:
            raise ValueError("grounded_frames must be a positive integer")
        n = len(self.specs)
        if collectible_id is not None:
            if interaction is not None:
                raise ValueError("Select one native interaction target")
            interaction = ("collected", collectible_id)
        if interaction is not None and (
            len(interaction) != 2
            or interaction[0]
            not in ("collected", "activated_switches", "broken_breakables", "pole")
        ):
            raise ValueError("Unsupported native interaction field")
        target = np.asarray(target, dtype=np.float64)
        if minimum_survival < 0 or int(minimum_survival) != minimum_survival:
            raise ValueError("Minimum survival must be a nonnegative frame count")
        if arrival_radius is not None and (
            not math.isfinite(arrival_radius) or arrival_radius <= 0
        ):
            raise ValueError("Arrival radius must be finite and positive")
        obs = self.env.restore(source)[0]
        previous_health = obs[:, 13].copy()
        damaged = np.zeros(n, bool)
        nozzle_switch = False
        hover_enabled = False
        if self.hover_available:
            state = self.env.state()
            hover_enabled = state.get("water", 0) > 0 and (
                state.get("nozzle") == "hover"
                or state.get("secondary_nozzle") == "hover"
            )
            nozzle_switch = hover_enabled and state.get("nozzle") == "spray"
        if hasattr(self.env._lib, "mrl_physics_parameters_json"):
            parameters = self.env.physics_parameters()
            physics = parameters["player_physics"]
            self.body_radius = parameters["body_radius"]
            self.run_speed = 9.6 if self.sunshine else physics["run_speed"]
            self.combo_min_speed = 0 if self.sunshine else physics["combo_min_speed"]
            self.triple_min_speed = (
                7.5 if self.sunshine else physics["triple_min_speed"]
            )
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
        # A resumed airborne hop can keep holding its jump. Walking candidates
        # still release it, so both native trajectories remain available.
        count[obs[:, 12] <= 0.5] = required[obs[:, 12] <= 0.5]
        air_age = np.zeros(n, int)
        cooldown = np.zeros(n, int)
        landed = np.zeros(n, bool)
        last_ground = obs[:, 12] > 0.5
        stable = np.zeros(n, int)
        ground_age = np.where(last_ground, 0, 1000)
        history = []
        scores, distances, ground_flags = [], [], []
        done = np.zeros(n, bool)
        collected = np.zeros(n, bool)
        hover_started = np.zeros(n, bool)
        best = None
        best_score = math.inf
        for t in range(horizon):
            position, velocity = obs[:, :3] * 50, obs[:, 3:6] * 20
            grounded = obs[:, 12] > 0.5
            ground_age = np.where(grounded, 0, ground_age + 1)
            new_landing = grounded & ~last_ground & (count > 0)
            landed |= new_landing
            cooldown[new_landing] = 1
            # Before a combo's final jump, stay over the launch platform.
            up = obs[:, 6:9].astype(np.float64)
            right, forward = tangent_frames(up)
            aim = world_target.copy()
            height_left = np.sum((target - position) * up, axis=1)
            aim[self.wall_jumps & (height_left < 0.5)] = target
            # Clear a raised platform's underside before steering onto it.
            rising_approach = self.rise_first & ~grounded & (air_age < self.wait)
            aim[rising_approach] = start
            preparing = (count < required - 1) | (
                (count == required - 1) & ~grounded & (required > 1)
            )
            # Boundary samples leave no space for a running third launch.
            # Prepare further inside the launch platform; failed retreats are
            # simply rejected by the native landing test.
            retreat = np.minimum(self.wait / 30 * self.run_speed + 0.3, 2.0)
            aim[preparing] = start - direction * retreat[preparing, None]
            forward_preparation = preparing & (self.preparation == "forward")
            aim[forward_preparation] = position[forward_preparation] + direction * 2.0
            delta = aim - position
            delta -= up * np.sum(delta * up, axis=1)[:, None]
            desired = delta * self.gain[:, None]
            length = np.linalg.norm(desired, axis=1)
            desired *= np.minimum(1, self.run_speed / np.maximum(length, 1e-6))[:, None]
            planar = velocity - up * np.sum(velocity * up, axis=1)[:, None]
            stick = (desired + 0.6 * (desired - planar)) / self.run_speed
            # A wall kick throws Mario towards the opposite wall. Braking that
            # impulse back towards the waypoint strands him between tall walls.
            traverse_wall_gap = (
                self.wall_jumps
                & ~grounded
                & (height_left > 0.5)
                & (np.linalg.norm(planar, axis=1) > 4.5)
            )
            stick[traverse_wall_gap] = planar[traverse_wall_gap] / np.maximum(
                np.linalg.norm(planar[traverse_wall_gap], axis=1)[:, None], 1e-6
            )
            # Running approach is needed for long jumps and the third launch.
            final_runup = (
                (count == required - 1) & (self.wait > 0) & grounded & ~self.rise_first
            )
            minimum_speed = np.where(
                (required > 1) & (count > 0), self.combo_min_speed, 0.0
            )
            third = (required == 3) & (count == 2)
            minimum_speed[third] = np.maximum(
                minimum_speed[third], self.triple_min_speed
            )
            combo_runup = grounded & (count < required) & (minimum_speed > 0)
            run_direction = direction[None, :] + self.offset[:, None] * sideways
            run_direction -= up * np.sum(run_direction * up, axis=1)[:, None]
            running = final_runup | combo_runup
            stick[running] = run_direction[running]
            back = (self.mode == "backflip") & (count == 0)
            stick[back] = -direction * 0.18
            length = np.linalg.norm(stick, axis=1)
            stick /= np.maximum(1, length)[:, None]
            actions = np.zeros((n, self.action_dim), np.float32)
            actions[:, :2] = np.column_stack(
                [np.sum(stick * right, axis=1), np.sum(stick * forward, axis=1)]
            )
            actions[:, 2] = (~grounded & (count > 0)).astype(np.float32)
            wall_kicking = self.wall_jumps & ~grounded & (height_left > -0.25)
            actions[wall_kicking, 2] = (air_age[wall_kicking] % 4 != 0).astype(
                np.float32
            )
            # The native controller retains a short coyote window after leaving
            # a ledge. A running launch can legitimately occur in that window.
            ready = (
                (grounded | (ground_age <= 2)) & (count < required) & (cooldown == 0)
            )
            # Native combos require speed on every qualifying landing. Merely
            # sending three jump edges can produce three first jumps or a side
            # flip. Face the run-up before jumping to avoid that alternate state.
            planar_speed = np.linalg.norm(planar, axis=1)
            ready &= (minimum_speed == 0) | (planar_speed > minimum_speed + 0.05)
            continuing_combo = (required > 1) & (count > 0)
            ready &= ~continuing_combo | (np.sum(obs[:, 9:12] * stick, axis=1) >= 0)
            # A short running interval follows each landing, within the DS
            # eight-frame combo window. The first launch can also use a run-up.
            launch_delay = np.where(
                (count == required - 1) & ~self.rise_first, self.wait, 0
            )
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
            pound = (
                self.pounding
                & ~grounded
                & (count >= required)
                & (height_left < 0.75)
                & (air_age >= np.maximum(self.wait, 3))
                & (np.linalg.norm(delta, axis=1) < 0.6)
            )
            actions[pound, 2] = 0
            actions[pound, 3] = 1
            count[ready] += 1
            air_age = np.where(grounded, 0, air_age + 1)
            actions[:, 4] = (
                self.spin_boost
                & ~grounded
                & (count >= required)
                & (air_age == 1)
                & (np.sum(velocity * up, axis=1) > 0)
            ).astype(np.float32)
            if self.hover_available:
                # Release a possibly held switch edge before selecting hover.
                actions[:, 6] = self.hover * float(nozzle_switch and t == 1)
                hover_started &= ~grounded
                hover_started |= (
                    self.hover
                    & hover_enabled
                    & ~grounded
                    & (count >= required)
                    & (np.sum(velocity * up, axis=1) <= 12 - self.wait)
                )
                actions[:, 4] = np.maximum(
                    actions[:, 4],
                    hover_started.astype(np.float32),
                )
            landed[ready] = False
            cooldown = np.maximum(0, cooldown - 1)
            history.append(actions)
            last_ground = grounded
            obs, _, term, trunc, _ = self.env.step(actions)
            if self.preserve_health:
                damaged |= obs[:, 13] < previous_health - 1e-6
                previous_health = obs[:, 13].copy()
            grounded = obs[:, 12] > 0.5
            stable = np.where(grounded & (count >= required), stable + 1, 0)
            error = obs[:, :3] * 50 - target
            distance = np.linalg.norm(error, axis=1)
            speed = np.linalg.norm(obs[:, 3:6] * 20, axis=1)
            if stop_on_bind:
                bound = (self.env.state_features()[:, 11] > 0.5) & ~term & ~trunc & ~damaged
                if bound.any():
                    candidates = np.flatnonzero(bound)
                    index = int(candidates[np.argmin(distance[candidates])])
                    state = self.env.state(index)
                    return np.asarray(history, np.float32)[:, index].copy(), {
                        "distance": float(distance[index]),
                        "success": bool(state["success"]),
                        "candidate": self.specs[index],
                        "steps": t + 1,
                        "grounded_endpoint": bool(grounded[index]),
                        "bound_actor": state.get("gravity_road")
                        or state.get("launcher"),
                    }
            score = distance + 0.08 * speed + t * step_cost
            if air_continuation and not require_grounded:
                onward = target - start
                onward /= max(np.linalg.norm(onward), 1e-9)
                progress_speed = (obs[:, 3:6] * 20) @ onward
                score = distance + 0.01 * speed - 0.15 * progress_speed + t * step_cost
            eligible = ~term & ~trunc & ~damaged
            if interaction is not None:
                # Coin counters cannot identify a particular coin. Inspect only
                # nearby candidates and require its actual native collection ID.
                near = distance <= collectible_radius + self.body_radius + 0.05
                if interaction[0] == "pole":
                    collected[:] = False
                for index in np.flatnonzero(near & ~collected & eligible):
                    value = self.env.state(int(index))[interaction[0]]
                    collected[index] = (
                        value == interaction[1]
                        if interaction[0] == "pole"
                        else interaction[1] in value
                    )
                eligible &= collected
            if arrival_radius is not None:
                eligible &= distance <= arrival_radius
            if require_grounded:
                eligible &= stable >= grounded_frames
            score[~eligible] = math.inf
            scores.append(score)
            distances.append(distance)
            ground_flags.append(grounded.copy())
            mature = t - minimum_survival
            candidate_scores = (
                scores[mature].copy() if mature >= 0 else np.full(n, math.inf)
            )
            candidate_scores[term | trunc | damaged] = math.inf
            winner = int(np.argmin(candidate_scores))
            if candidate_scores[winner] < best_score:
                best_score = float(candidate_scores[winner])
                best = (
                    winner,
                    mature + 1,
                    float(distances[mature][winner]),
                    False,
                    bool(ground_flags[mature][winner]),
                )
            # A native success is accepted even if the star is collected in air.
            for index in np.flatnonzero(term & ~done & ~damaged):
                if self.env.state(int(index))["success"]:
                    best = (int(index), t + 1, 0.0, True, bool(grounded[index]))
                    break
            done |= term | trunc | damaged
            if done.all():
                break
            if best and (best[3] or (best[2] < 0.24 and t > best[1] + 8)):
                break
        if best is None:
            return None
        index, steps, distance, success, grounded_endpoint = best
        controls = np.asarray(history[:steps], np.float32)[:, index].copy()
        return controls, {
            "distance": distance,
            "success": success,
            "candidate": self.specs[index],
            "steps": steps,
            "grounded_endpoint": grounded_endpoint,
            **(
                {"collected_target": collectible_id}
                if collectible_id is not None and not success
                else {}
            ),
            **(
                {"interacted_target": interaction[1]}
                if interaction is not None and not success
                else {}
            ),
        }

    def climb_pole(self, snapshot, waypoint):
        """Validate mounting and climbing entirely in isolated native rollouts."""
        mounted = self.choose(
            snapshot,
            waypoint["position"],
            require_grounded=False,
            interaction=("pole", waypoint["pole"]),
            collectible_radius=1,
            minimum_survival=4,
        )
        if mounted is None:
            return None
        controls = list(mounted[0])
        with BatchEnv(
            self.env.level,
            variant=self.env.variant,
            library=self.env.library_path,
            character=self.env.character,
            secondary_nozzle=self.env.secondary_nozzle,
        ) as probe:
            probe.restore(snapshot)
            for action in controls:
                probe.step(action[None, :])
            initial = state = probe.state()
            frames = min(
                3000,
                max(
                    0,
                    math.ceil((waypoint["climb_to"] - state["position"][1]) / 2.4 * 30),
                )
                + 30,
            )
            for _ in range(frames):
                if state["success"]:
                    break
                if (
                    state["terminated"]
                    or state["truncated"]
                    or state.get("pole") != waypoint["pole"]
                ):
                    return None
                if state["position"][1] >= waypoint["climb_to"] - 0.04:
                    break
                action = np.zeros(self.action_dim, np.float32)
                action[1] = 1
                probe.step(action[None, :])
                controls.append(action)
                state = probe.state()
            if not state["success"] and (
                state.get("pole") != waypoint["pole"]
                or state["position"][1] < waypoint["climb_to"] - 0.04
            ):
                return None
        return np.asarray(controls, np.float32), {
            "distance": 0,
            "success": bool(state["success"]),
            "bound_pole": waypoint["pole"],
            "climbed_from": initial["position"][1],
            "climbed_to": state["position"][1],
            "steps": len(controls),
            "grounded_endpoint": False,
        }

    def close(self):
        self.env.close()


def goal_route(graph, start, goal):
    """A collectible in air need not share the nearest floor's component."""
    distance = np.linalg.norm(graph.points - np.asarray(goal), axis=1)
    # An airborne pickup may be farther from every floor than six metres.
    # Arc clearance and native collection still decide whether it is reachable.
    launch_distance = max(
        6, math.hypot(max(graph.max_range, graph.max_rise), graph.max_drop)
    )
    considered = set()
    for node in np.argsort(distance):
        if distance[node] > launch_distance:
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


def progress_route(graph, start, destination):
    """Reach a live frontier; its endpoint never counts as mission success."""
    try:
        return goal_route(graph, start, destination), False
    except ValueError:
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


def geometry_changed(before, after, tolerance=0.2):
    """Compare actual native poses, including visibility and quaternion sign."""
    if avatar_geometry(before) != avatar_geometry(after):
        return True
    for key in (
        "hidden_meshes",
        "non_solid_meshes",
        "collapsed_meshes",
        "active_signals",
    ):
        if set(before.get(key, [])) != set(after.get(key, [])):
            return True
    old, new = before.get("mesh_poses", {}), after.get("mesh_poses", {})
    if old.keys() != new.keys():
        return True
    for name, pose in new.items():
        previous = old[name]
        if (
            np.linalg.norm(np.asarray(pose["position"]) - previous["position"])
            > tolerance
        ):
            return True
        # q and -q describe the same orientation.
        if abs(np.dot(pose["rotation"], previous["rotation"])) < 0.9998:
            return True
    return False


def mission_targets(document, variant, goal, state):
    """Current spawned prerequisites, never an unearned goal's landing marker."""
    kinds = {
        "coins": {"coin", "red_coin"},
        "red_coins": {"red_coin"},
        "purple_coins": {"purple_coin"},
        "blue_coins": {"blue_coin"},
        "stars": {"star"},
    }
    missing = {
        key
        for key, count in goal.get("requires", {}).items()
        if state.get(key, 0) < count
    }
    if missing - kinds.keys():
        raise ValueError(
            f"Unsupported mission prerequisites: {sorted(missing - kinds.keys())}"
        )
    allowed = set().union(*(kinds[key] for key in missing))
    collected = set(state.get("collected", []))
    spawned = set(state.get("spawned_collectibles", []))
    expired = set(state.get("expired_collectibles", []))
    candidates = []
    for item in document["collectibles"] if missing else [goal]:
        if item.get("variants") and variant not in item["variants"]:
            continue
        if missing and (
            item["kind"] not in allowed
            or item["id"] in collected
            or item["id"] in expired
        ):
            continue
        if item["id"] not in spawned and (
            missing or item.get("spawn", {}).get("trigger") in ("switch", "breakable")
        ):
            rule = item.get("spawn", {})
            trigger = rule.get("trigger")
            field, family = {
                "switch": ("activated_switches", "switches"),
                "breakable": ("broken_breakables", "breakables"),
            }.get(trigger, (None, None))
            actor = next(
                (
                    actor
                    for actor in document.get(family, [])
                    if actor["id"] == rule.get("source")
                ),
                None,
            )
            if (
                actor is not None
                and actor["id"] not in state.get(field, [])
                and (not actor.get("variants") or variant in actor["variants"])
                and (
                    trigger != "breakable"
                    or actor.get("attack", "ground_pound")
                    in ("ground_pound", "any", "spin", "stomp")
                    or trigger == "breakable"
                    and actor.get("attack") == "wario"
                    and state.get("avatar", {}).get("character") == "wario"
                )
            ):
                candidates.append(
                    {
                        **actor,
                        "kind": "interaction",
                        "native_field": field,
                        "radius": max(
                            actor.get("radius", 0.5),
                            np.linalg.norm(actor.get("size", [1, 1, 1])) / 2,
                        ),
                    }
                )
            continue
        if any(
            state.get(key, 0) < count for key, count in item.get("requires", {}).items()
        ):
            continue
        position = state.get("collectible_positions", {}).get(
            item["id"], item["position"]
        )
        candidates.append({**item, "position": position})
    if not candidates:
        raise ValueError(
            f"No spawned collectibles satisfy the pending prerequisites: {sorted(missing)}"
        )
    return sorted(
        {candidate["id"]: candidate for candidate in candidates}.values(),
        key=lambda item: np.linalg.norm(
            np.asarray(item["position"]) - state["position"]
        ),
    )


def route_cost(route, start, target):
    """Geometric travel cost, including walking detours and jump setup.

    This only ranks proposals. Native controls still have to execute every leg
    and collect the actual prerequisite before the objective can change.
    """
    previous, cost = np.asarray(start), 0.0
    for waypoint in route:
        point = np.asarray(waypoint["position"])
        cost += float(np.linalg.norm(point - previous))
        if waypoint["jump"]:
            cost += 2 + max(0.0, float(point[1] - previous[1]))
        if "pole" in waypoint:
            cost += waypoint["climb_to"] - point[1]
            point = point.copy()
            point[1] = waypoint["climb_to"]
        previous = point
    return cost + float(np.linalg.norm(np.asarray(target) - previous))


def mission_route(
    graph, document, variant, goal, state, *, frontiers=False, target_candidates=1
):
    if type(target_candidates) is not int or target_candidates < 1:
        raise ValueError("Target candidate budget must be a positive integer")
    failures = []
    proposals = []
    targets = mission_targets(document, variant, goal, state)
    for target in targets:
        try:
            route = goal_route(graph, state["position"], target["position"])
        except ValueError as error:
            failures.append(f"{target['id']}: {error}")
            continue
        proposals.append(
            (route_cost(route, state["position"], target["position"]), route, target)
        )
        if len(proposals) >= target_candidates:
            break
    if proposals:
        _, route, target = min(proposals, key=lambda proposal: proposal[0])
        return route, target
    if frontiers:
        for target in targets:
            try:
                route, partial = progress_route(
                    graph, state["position"], np.asarray(target["position"])
                )
                return route, {**target, "_frontier_route": partial}
            except ValueError:
                continue
    raise ValueError(
        "No collision-clear route to a pending mission collectible; "
        + "; ".join(failures[-3:])
    )


def coalesced_walk_end(graph, route, cursor, start, distance=2.5):
    """Extend only level, collision-clear walk edges before native testing."""
    end = cursor
    start = np.asarray(start)
    while (
        end + 1 < len(route)
        and not route[end]["jump"]
        and not route[end + 1]["jump"]
        and "pole" not in route[end]
        and "pole" not in route[end + 1]
    ):
        point = np.asarray(route[end + 1]["position"])
        if (
            np.linalg.norm(point - start) > distance
            or abs(point[1] - start[1]) > 0.3
            or not graph.path_clear([start, point])
        ):
            break
        end += 1
    return end


def route_end_candidates(graph, route, cursor, start, walk_distance, lookahead):
    end = coalesced_walk_end(graph, route, cursor, start, walk_distance)
    if lookahead == 1:
        return [end]
    far = min(cursor + lookahead - 1, len(route) - 1)
    for index in range(cursor, far + 1):
        if "pole" in route[index]:
            far = min(far, max(cursor, index - 1))
            break
    return sorted({end, *range(cursor, far + 1)}, reverse=True)


def plan(
    level,
    variant,
    output,
    *,
    library=None,
    cell=0.75,
    max_hops=400,
    prefix=None,
    max_replans=24,
    wait_frames=30,
    seed=0,
    character=None,
    via_collectibles=(),
    max_drop=None,
    tolerance=0.65,
    secondary_nozzle=None,
    bounds=None,
    portal_candidates=96,
    frontiers=False,
    target_candidates=1,
    poles=False,
    walk_lookahead=2.5,
    preserve_health=False,
    step_cost=DEFAULT_STEP_COST,
    route_lookahead=1,
    allow_air_collectibles=False,
    direct_interaction_distance=0,
):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Simulation seed must be an unsigned 64-bit integer")
    if (
        cell <= 0
        or max_hops < 1
        or max_replans < 0
        or wait_frames < 1
        or not math.isfinite(tolerance)
        or tolerance <= 0
        or type(target_candidates) is not int
        or target_candidates < 1
        or not math.isfinite(walk_lookahead)
        or walk_lookahead <= 0
        or not math.isfinite(step_cost)
        or step_cost < 0
        or type(route_lookahead) is not int
        or route_lookahead < 1
        or not isinstance(allow_air_collectibles, bool)
        or not math.isfinite(direct_interaction_distance)
        or direct_interaction_distance < 0
    ):
        raise ValueError("Invalid navigation budget, distance, tolerance or step cost")
    level_bytes = Path(level).read_bytes()
    document = json.loads(level_bytes.decode("utf-8-sig"))
    identity = {
        "level_sha256": hashlib.sha256(level_bytes).hexdigest(),
        "level_semantic_sha256": hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "planner_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    max_drop = (
        (60 if document.get("physics_profile") == "sunshine" else 10)
        if max_drop is None
        else max_drop
    )
    if not math.isfinite(max_drop) or max_drop <= 0:
        raise ValueError("Maximum proposed drop must be finite and positive")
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
    via_collectibles = tuple(via_collectibles)
    if len(set(via_collectibles)) != len(via_collectibles):
        raise ValueError("Via collectibles must be unique")
    objectives = []
    for item_id in via_collectibles:
        item = next((c for c in document["collectibles"] if c["id"] == item_id), None)
        if item is None or item.get("variants") and variant not in item["variants"]:
            raise ValueError(
                f"Via collectible is unavailable in this variant: {item_id}"
            )
        objectives.append(item)
    objectives.append(goal)

    def objective(state):
        return next(
            (
                item
                for item in objectives
                if item["id"] not in state.get("collected", [])
            ),
            goal,
        )

    active_goal = goal
    controls, log, replans, lookahead_attempts = [], [], [], []
    last_state = {}
    failure = None
    search = HopSearch(
        level,
        variant,
        library,
        character=character,
        secondary_nozzle=secondary_nozzle,
        preserve_health=preserve_health,
    )
    try:
        with BatchEnv(
            level,
            variant=variant,
            library=search.env.library_path,
            seed=seed,
            character=character,
            secondary_nozzle=secondary_nozzle,
        ) as source:
            identity.update(native_library=source.library_path.name, native_sha256=hashlib.sha256(source.library_path.read_bytes()).hexdigest())
            if prefix:
                from verify_sequences import saved_controls

                recording = json.loads(Path(prefix).read_text(encoding="utf-8-sig"))
                if recording.get("character") != character:
                    raise ValueError("Prefix character mismatch")
                if recording.get("secondary_nozzle") != secondary_nozzle:
                    raise ValueError("Prefix secondary nozzle mismatch")
                if recording["variant"] != variant:
                    raise ValueError(
                        "Prefix variant does not match the requested course"
                    )
                if recording.get("simulation_seed", 0) != seed:
                    raise ValueError("Prefix simulation seed mismatch")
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
            moving = any(
                obj.get("motion")
                for kind in ("meshes", "platforms")
                for obj in document.get(kind, [])
                if not obj.get("variants") or variant in obj["variants"]
            )

            def wait_for_geometry(reason="wait_for_geometry"):
                nonlocal last_state
                for _ in range(wait_frames):
                    source.step(np.zeros((1, 5), np.float32))
                    controls.append([0.0] * 5)
                    last_state = source.state()
                    if source.terminated[0] or source.truncated[0]:
                        raise RuntimeError(
                            "Native episode ended while waiting for a route"
                        )
                replans.append({"reason": reason, "steps": len(controls)})
                print(json.dumps(replans[-1]), flush=True)

            def rebuild(reason):
                nonlocal last_state, state, active_goal
                while True:
                    state = source.state()
                    last_state = state
                    tri, safe, one_way = world_geometry(
                        document, variant, state, include_one_way=True
                    )
                    parameters = (
                        source.physics_parameters()
                        if hasattr(source._lib, "mrl_physics_parameters_json")
                        else {}
                    )
                    graph_type = PoleSurfaceGraph if poles else SurfaceGraph
                    pole_options = (
                        {
                            "poles": [
                                pole
                                for pole in document.get("poles", [])
                                if not pole.get("variants")
                                or variant in pole["variants"]
                            ]
                        }
                        if poles
                        else {}
                    )
                    graph = graph_type(
                        tri,
                        safe,
                        one_way=one_way,
                        cell=cell,
                        radius=parameters.get("body_radius", 0.45),
                        max_drop=max_drop,
                        sample_bounds=bounds,
                        portal_candidates=portal_candidates,
                        gravity=-gravity["vector"][1],
                        jump_modes=jump_modes(
                            document,
                            parameters.get("player_physics"),
                            hover_seconds=hover_duration(document, state),
                        ),
                        **pole_options,
                    )
                    print(
                        f"Navigation: {len(graph.points)} samples, {len(graph.groups)} platforms",
                        flush=True,
                    )
                    try:
                        route, active_goal = mission_route(
                            graph,
                            document,
                            variant,
                            objective(state),
                            state,
                            frontiers=frontiers and moving,
                            target_candidates=target_candidates,
                        )
                    except ValueError:
                        if not moving or len(replans) >= max_replans:
                            raise
                        # Waiting is real recorded input. It advances platforms,
                        # collision and hazards, rather than changing their phase
                        # independently of the controlled episode.
                        wait_for_geometry()
                        continue
                    if reason != "initial":
                        replans.append({"reason": reason, "steps": len(controls)})
                        print(json.dumps(replans[-1]), flush=True)
                    return graph, route, state

            graph, route, graph_state = rebuild("initial")
            cursor = 1
            failures = 0
            last_frontier_rebuild_steps = None
            for hop in range(max_hops):
                current = source.state()
                if current["success"]:
                    break
                if geometry_changed(graph_state, current) and avatar_geometry(
                    graph_state
                ) != avatar_geometry(current):
                    graph, route, graph_state = rebuild("native_ability_changed")
                    cursor, failures = 1, 0
                if (
                    active_goal["id"]
                    in current[active_goal.get("native_field", "collected")]
                ):
                    route, active_goal = mission_route(
                        graph,
                        document,
                        variant,
                        objective(current),
                        current,
                        frontiers=frontiers and moving,
                        target_candidates=target_candidates,
                    )
                    cursor, failures = 1, 0
                if cursor >= len(route) and active_goal.get("_frontier_route"):
                    if last_frontier_rebuild_steps == len(controls):
                        raise RuntimeError("Frontier search repeated the same native state without progress")
                    last_frontier_rebuild_steps = len(controls)
                    graph, route, graph_state = rebuild("reached_frontier")
                    cursor, failures = 1, 0
                    continue
                with source.snapshot() as snapshot:
                    ends = [None]
                    if cursor < len(route):
                        ends = route_end_candidates(
                            graph, route, cursor, current["position"],
                            walk_lookahead, route_lookahead,
                        )
                        if (
                            direct_interaction_distance > 0
                            and not active_goal.get("_frontier_route")
                            and not any("pole" in point for point in route[cursor:])
                            and np.linalg.norm(np.asarray(active_goal["position"]) - current["position"])
                            <= direct_interaction_distance
                        ):
                            ends.insert(0, None)
                    pole_waypoint = (
                        route[cursor] if cursor < len(route) and "pole" in route[cursor] else None
                    )
                    trials = []
                    for candidate_end in ends:
                        final_target = candidate_end is None
                        if candidate_end is not None:
                            end = candidate_end
                            target = route[end]["position"]
                            is_jump = any(point["jump"] for point in route[cursor:end + 1])
                        else:
                            target, is_jump = active_goal["position"], True
                            end = len(route) - 1
                        if pole_waypoint:
                            result = search.climb_pole(snapshot, pole_waypoint)
                        else:
                            field = active_goal.get("native_field")
                            result = search.choose(
                                snapshot,
                                target,
                                horizon=180 if is_jump else 120,
                                collectible_id=active_goal["id"] if final_target and field is None else None,
                                interaction=(field, active_goal["id"]) if final_target and field else None,
                                collectible_radius=active_goal.get("radius", 0.5),
                                minimum_survival=12 if (final_target or (frontiers and moving)) else 0,
                                require_grounded=not (allow_air_collectibles and final_target and field is None),
                                air_continuation=allow_air_collectibles and not current["grounded"],
                                step_cost=step_cost,
                                # With a higher time cost, score only positions
                                # that already satisfy the waypoint tolerance.
                                arrival_radius=tolerance if not final_target and step_cost != DEFAULT_STEP_COST else None,
                            )
                        trials.append({
                            "route_index": candidate_end,
                            "target": target,
                            "result": dict(result[1]) if result else None,
                        })
                        if result is not None and (
                            result[1]["distance"] <= tolerance
                            or result[1]["success"]
                            or result[1].get("collected_target")
                            or result[1].get("interacted_target")
                        ):
                            break
                    if route_lookahead > 1 or direct_interaction_distance > 0:
                        lookahead_attempts.append({
                            "hop": hop, "source_steps": len(controls), "trials": trials,
                        })
                    if result is None or (
                        result[1]["distance"] > tolerance
                        and not result[1]["success"]
                        and not result[1].get("collected_target")
                        and not result[1].get("interacted_target")
                    ):
                        if frontiers and moving and len(replans) < max_replans:
                            wait_for_geometry("wait_after_rejected_transition")
                            graph, route, graph_state = rebuild(
                                "native_geometry_changed"
                            )
                            cursor, failures = 1, 0
                            continue
                        current = source.state()
                        if len(replans) < max_replans and geometry_changed(
                            graph_state, current
                        ):
                            graph, route, graph_state = rebuild(
                                "native_geometry_changed"
                            )
                            cursor = 1
                            failures = 0
                            continue
                        if cursor < len(route) and failures < 24:
                            edge = tuple(
                                route[cursor].get(
                                    "blocked_edge",
                                    (route[cursor - 1]["node"], route[cursor]["node"]),
                                )
                            )
                            graph.blocked.add(edge)
                            failures += 1
                            print(
                                f"Rejected geometric {'jump' if is_jump else 'walk'} edge {edge}; replanning from the unchanged native snapshot",
                                flush=True,
                            )
                            route, active_goal = mission_route(
                                graph,
                                document,
                                variant,
                                objective(source.state()),
                                source.state(),
                                frontiers=frontiers and moving,
                                target_candidates=target_candidates,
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
                        "mission_collectible": active_goal["id"],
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
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        raise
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
                    "simulation_seed": seed,
                    **identity,
                    "character": character,
                    "secondary_nozzle": secondary_nozzle,
                    "sample_bounds": (
                        np.asarray(bounds).tolist() if bounds is not None else None
                    ),
                    "via_collectibles": list(via_collectibles),
                    "max_proposed_drop": max_drop,
                    "waypoint_tolerance": tolerance,
                    "portal_candidate_budget": portal_candidates,
                    "frontier_search": frontiers,
                    "target_candidate_budget": target_candidates,
                    "pole_search": poles,
                    "search_parameters": {"cell": cell, "max_hops": max_hops, "max_replans": max_replans, "wait_frames": wait_frames,
                                          "walk_lookahead": walk_lookahead, "preserve_health": preserve_health,
                                          "step_cost": step_cost},
                    "route_lookahead": route_lookahead,
                    "allow_air_collectibles": allow_air_collectibles,
                    "direct_interaction_distance": direct_interaction_distance,
                    "hold": 1,
                    "controls": packed_controls(controls),
                    "steps": len(controls),
                    "validated_native_success": bool(last_state.get("success", False)),
                    "failure": failure,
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
                    "lookahead_attempts": lookahead_attempts,
                    "replans": replans,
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
    parser.add_argument("--portal-candidates", type=int, default=96)
    parser.add_argument(
        "--poles",
        action="store_true",
        help="Propose native mounting, climbing and exit jumps at original poles",
    )
    parser.add_argument(
        "--target-candidates",
        type=int,
        default=1,
        help="Compare this many reachable prerequisites by collision-route travel cost",
    )
    parser.add_argument(
        "--frontiers",
        action="store_true",
        help="Advance to reachable floors before waiting for moving geometry",
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=6,
        metavar=("MIN_X", "MIN_Y", "MIN_Z", "MAX_X", "MAX_Y", "MAX_Z"),
        help="Limit standing proposals; collision queries keep the entire native world",
    )
    parser.add_argument("--tolerance", type=float, default=0.65)
    parser.add_argument(
        "--max-drop",
        type=float,
        help="Maximum optimistic fall proposal in metres (Sunshine 60, other profiles 10)",
    )
    parser.add_argument("--max-replans", type=int, default=24)
    parser.add_argument("--wait-frames", type=int, default=30)
    parser.add_argument("--walk-lookahead", type=float, default=2.5,
                        help="Maximum metres of level, collision-clear walk edges to combine before native testing")
    parser.add_argument("--preserve-health", action="store_true",
                        help="Reject native candidate rollouts that lose health, including their survival interval")
    parser.add_argument("--step-cost", type=float, default=DEFAULT_STEP_COST,
                        help="Per-control cost in the offline candidate score; larger values favor shorter accepted rollouts")
    parser.add_argument("--route-lookahead", type=int, default=1,
                        help="Try farther route points first using separate native rollouts, then fall back; never skips a pole waypoint")
    parser.add_argument("--allow-air-collectibles", action="store_true",
                        help="Accept an actual native item pickup before landing, with the normal survival interval")
    parser.add_argument("--direct-interaction-distance", type=float, default=0,
                        help="Within this many metres, try the real native pickup/trigger before its geometric approach route")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the native simulation")
    parser.add_argument("--character", choices=("mario", "luigi", "wario", "yoshi"))
    parser.add_argument("--secondary-nozzle", choices=("hover", "rocket", "turbo"))
    parser.add_argument(
        "--via-collectible",
        action="append",
        default=[],
        help="Collect this native item before the goal; may be repeated",
    )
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
        max_replans=args.max_replans,
        wait_frames=args.wait_frames,
        seed=args.seed,
        character=args.character,
        via_collectibles=args.via_collectible,
        max_drop=args.max_drop,
        tolerance=args.tolerance,
        secondary_nozzle=args.secondary_nozzle,
        bounds=(
            np.asarray(args.bounds).reshape(2, 3) if args.bounds is not None else None
        ),
        portal_candidates=args.portal_candidates,
        frontiers=args.frontiers,
        target_candidates=args.target_candidates,
        poles=args.poles,
        walk_lookahead=args.walk_lookahead,
        preserve_health=args.preserve_health,
        step_cost=args.step_cost,
        route_lookahead=args.route_lookahead,
        allow_air_collectibles=args.allow_air_collectibles,
        direct_interaction_distance=args.direct_interaction_distance,
    )


if __name__ == "__main__":
    main()
