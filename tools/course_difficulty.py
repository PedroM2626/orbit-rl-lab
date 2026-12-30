"""Measure how hard a course is, instead of trusting the difficulty it was asked for.

1. A search over simulator snapshots looks for routes to the goal star. Every route is replayed from a
   reset before it counts. Finding none proves nothing: the course is "not found", never "impossible".
2. The route is cut at each landing. Imperfect players try every section many times from its exact start:
   the heading wanders, each button press comes early or late and they hesitate before setting off.
   `expected_failures` is how often a player who retries each section until it works would fail in all;
   `difficulty` maps it to 0..1 as F / (F + 5).
3. Each jump is moved alone, one control at a time. The run of timings that still land is its window;
   the narrowest one is the tightest jump of the course.

The score belongs to the easiest route found, so it is an upper bound: an easier route that the search missed
would lower it. Its `standard_error` covers the simulated players, not the choice of route, which matters more.
Searches have a time budget, so a slower or busier computer can find fewer routes.

    python tools/course_difficulty.py levels/tutorial.json
    python tools/course_difficulty.py runs/course.json --routes 4 --seconds 30 --output runs/course_measure.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv

GOALS = ("star", "grand_star", "finish")
HOLD = 6  # controls per search decision; the simulator runs 30 controls per second
CONTROL_MS = 1000 / 30
CLUMSINESS = {"steady": 0.5, "average": 1.0, "clumsy": 2.0}
HEADING_DEG, PRESS_CONTROLS, MAX_DELAY = 10.0, 1.5, 8
LANDING_M = 2.5  # how far from the route's own landing still counts
PRESS_COST = 4.0  # metres of progress a button press must be worth in a search for an easy route
HALF_FAILURES = 5.0  # expected failures that give a difficulty of 0.5
MAX_SHIFT = 6  # jump windows are measured up to this many controls each way


def _variant(level: dict[str, Any], variant: str) -> tuple[str, dict[str, Any]]:
    variants = level.get("variants") or []
    wanted = variant or level.get("default_variant") or (variants[0].get("id", "") if variants else "")
    return wanted, next((v for v in variants if v.get("id") == wanted), {})


def targets(level: dict[str, Any], variant: str = "") -> np.ndarray:
    """The ordered waypoints of a mission and then its star, in world metres."""
    wanted, mission = _variant(level, variant)
    active = lambda item: not item.get("variants") or wanted in item["variants"]
    points = [w["position"] for w in level.get("waypoints") or [] if w.get("ordered", True) and active(w)]
    stars = [c for c in level.get("collectibles") or [] if c.get("kind") in GOALS and active(c)]
    star = next((c for c in stars if c.get("id") == mission.get("goal_star")), stars[0] if stars else None)
    if star is None:
        raise ValueError("The mission has no star to reach")
    return np.asarray([*points, star["position"]], dtype=np.float64)


COIN_REQ_MAP = {
    "coins": {"coin", "red_coin", "blue_coin", "purple_coin"},
    "purple_coins": {"purple_coin"},
    "red_coins": {"red_coin"},
    "blue_coins": {"blue_coin"},
}


def _mission_star(level: dict[str, Any], variant: str = "") -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    wanted, mission = _variant(level, variant)
    stars = [c for c in level.get("collectibles") or []
             if c.get("kind") in GOALS and (not c.get("variants") or wanted in c["variants"])]
    star = next((c for c in stars if c.get("id") == mission.get("goal_star")), stars[0] if stars else None)
    return wanted, mission, star


def _coin_gate_spec(star: dict[str, Any] | None) -> tuple[str, int] | None:
    if star is None:
        return None
    req = star.get("requires") or {}
    for key in ("purple_coins", "red_coins", "blue_coins", "coins"):
        val = int(req.get(key) or 0)
        if val > 0:
            return key, val
    return None


def _coin_targets(level: dict[str, Any], wanted: str, mission: dict[str, Any], star: dict[str, Any], key: str, count: int) -> np.ndarray:
    """Nearest-neighbor ordering of required coins starting at spawn, ending at the star."""
    spawn_pos = np.asarray((mission.get("spawn") or level["spawn"])["position"], dtype=np.float64)
    allowed_kinds = COIN_REQ_MAP[key]
    pool = [
        np.asarray(c["position"], dtype=np.float64)
        for c in level.get("collectibles") or []
        if c.get("kind") in allowed_kinds and (not c.get("variants") or wanted in c["variants"])
    ]
    ordered: list[np.ndarray] = []
    cur = spawn_pos
    remaining = list(pool)
    while remaining and len(ordered) < count:
        dists = [float(np.linalg.norm(p - cur)) for p in remaining]
        idx = int(np.argmin(dists))
        cur = remaining.pop(idx)
        ordered.append(cur)
    ordered.append(np.asarray(star["position"], dtype=np.float64))
    return np.asarray(ordered, dtype=np.float64)


def unsupported(level: dict[str, Any], variant: str = "") -> str:
    """Why the search cannot judge a mission, or nothing. Supports waypoints and coin-gated stars."""
    _, _, star = _mission_star(level, variant)
    if star is None:
        return "This mission has no star to reach."
    asked = sorted(k for k, v in (star.get("requires") or {}).items() if v and k != "waypoints" and k not in COIN_REQ_MAP)
    if asked:
        return f"The star asks for {', '.join(asked).replace('_', ' ')} first, which the search does not collect."
    spawn = star.get("spawn")
    if spawn and spawn.get("trigger") != "requirements":
        return "The star only appears after an event, which the search does not trigger."
    return ""


def _macros() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heading offsets and the buttons (jump, crouch, spin) of the first and the later controls."""
    rows = []
    for angle in (0, 35, -35, 80, -80, 180):
        rows.append((angle, 1, (0, 0, 0), (0, 0, 0)))  # run
        rows.append((angle, 1, (1, 0, 0), (1, 0, 0)))  # full jump
    for angle in (0, 35, -35):
        rows.append((angle, 1, (1, 0, 0), (0, 0, 0)))  # short jump
        rows.append((angle, 1, (1, 1, 0), (0, 0, 0)))  # long jump
        rows.append((angle, 1, (0, 0, 1), (0, 0, 0)))  # spin
    rows.append((0, 0, (0, 0, 0), (0, 0, 0)))  # wait
    return (np.array([(math.radians(a), m) for a, m, _, _ in rows]),
            np.array([f for *_, f, _ in rows], np.float32), np.array([h for *_, h in rows], np.float32))


def _headings(observations: np.ndarray) -> np.ndarray:
    """Angle to the current target on the action axes (the simulator's tangent frame)."""
    return np.arctan2(observations[:, 20], observations[:, 18])


def _progress(observations: np.ndarray, reached: np.ndarray, points: np.ndarray, after: np.ndarray):
    """Which target each environment heads for, from its observed distance, and the metres left."""
    distance = np.linalg.norm(points[None] - observations[:, None, :3] * 50.0, axis=2)
    error = np.abs(distance - observations[:, 21:22] * 100.0)
    error[np.arange(len(points))[None] < reached[:, None]] = np.inf
    # The nearest match at or after the parent's target: a decision can pass more than one.
    match = np.argmax(error <= error.min(axis=1, keepdims=True) + 1e-3, axis=1)
    return match, observations[:, 21] * 100.0 + after[match]


def expand(decisions: list[np.ndarray]) -> np.ndarray:
    """Per-control actions of a list of (first, later) decisions."""
    return np.concatenate([np.repeat(d, (1, HOLD - 1), axis=0) for d in decisions]).astype(np.float32)


def replay(path: Path, variant: str, actions: np.ndarray, states: bool = False) -> dict[str, Any]:
    """Run actions from a reset. `clean` is a finish without a death."""
    positions, grounded, frames, died = [], [], [], False
    with BatchEnv(path, variant, 1) as env:
        obs, _ = env.reset(0)
        positions.append(obs[0, :3] * 50.0); grounded.append(bool(obs[0, 12] > 0.5))
        if states:
            frames.append(env.state(0))
        for action in actions:
            obs, reward, terminated, truncated, _ = env.step(action[None])
            positions.append(obs[0, :3] * 50.0); grounded.append(bool(obs[0, 12] > 0.5))
            died |= bool(reward[0] < -4)
            if states:
                frames.append(env.state(0))
            if terminated[0] or truncated[0]:
                break
        success = bool(env.state(0)["success"])
    steps = len(positions) - 1
    return {"clean": success and not died, "success": success, "steps": steps, "actions": actions[:steps],
            "positions": np.array(positions), "grounded": np.array(grounded), "states": frames}


def search(path: Path, level: dict[str, Any], variant: str = "", *, seconds: float = 15.0, seed: int = 0,
           press_cost: float = 0.0, width: int = 48, max_nodes: int = 60_000) -> dict[str, Any]:
    """Best-first search over an archive of snapshots, one per place, target and second of the clock."""
    wanted, mission, star = _mission_star(level, variant)
    coin_gate = _coin_gate_spec(star)
    coin_gated = coin_gate is not None
    if coin_gated and star is not None:
        points = _coin_targets(level, wanted, mission, star, coin_gate[0], coin_gate[1])
    else:
        points = targets(level, variant)
    legs = np.linalg.norm(np.diff(points, axis=0), axis=1) if len(points) > 1 else np.zeros(0, dtype=np.float64)
    after = np.append(np.cumsum(legs[::-1])[::-1], 0.0)
    turns, first, later = _macros()
    rng, moves = np.random.default_rng(seed), len(turns)
    count, began = width * moves, time.perf_counter()
    # Phases of moving parts matter only where something moves.
    timed = any(o.get("motion") for g in ("platforms", "meshes") for o in level.get(g) or []) or bool(level.get("enemies"))
    with BatchEnv(path, variant, count) as env:
        obs, _ = env.reset(0)
        if coin_gated:
            pos0 = obs[0, :3] * 50.0
            d0 = float(np.linalg.norm(points[0] - pos0))
            reached = np.zeros(1, int)
            left = np.array([d0 + after[0]], dtype=np.float64)
        else:
            reached, left = _progress(obs[:1], np.zeros(1, int), points, after)
        total = float(left[0])
        nodes: list[tuple] = [(env.snapshot(0), -1, None, int(reached[0]), 0, float(left[0]), obs[0].copy(), 0.0)]
        priority, visits, cells = [float(left[0])], [0], {}
        best, expanded = 0, 0
        while time.perf_counter() - began < seconds and len(nodes) < max_nodes:
            order = np.asarray(priority)
            chosen = np.argpartition(order, width - 1)[:width] if len(order) > width else np.argsort(order)
            chosen = chosen[np.isfinite(order[chosen])]
            if not len(chosen):
                break
            parents = np.repeat(np.resize(chosen, width), moves)
            for k, node in enumerate(np.resize(chosen, width)):
                mask = np.zeros(count, bool); mask[k * moves:(k + 1) * moves] = True
                env.restore(nodes[node][0], mask)
            for node in chosen:
                visits[node] += 1
                priority[node] = priority[node] + 2.5 if visits[node] < 12 else np.inf
            before = np.stack([nodes[p][6] for p in parents])
            if coin_gated:
                p_reached = np.array([nodes[p][3] for p in parents])
                tgt = points[np.minimum(p_reached, len(points) - 1)]
                delta_w = tgt - before[:, :3] * 50.0
                base_angle = np.arctan2(delta_w[:, 2], delta_w[:, 0])
            else:
                base_angle = _headings(before)
            angle = base_angle + np.tile(turns[:, 0], width) + rng.normal(0, 0.15, count)
            speed = np.tile(turns[:, 1], width)
            move = np.stack([np.cos(angle) * speed, np.sin(angle) * speed], 1).astype(np.float32)
            starts = np.concatenate([move, np.tile(first, (width, 1))], 1)
            holds = np.concatenate([move, np.tile(later, (width, 1))], 1)
            obs, reward, terminated, truncated, _ = env.step_repeat(starts, holds, HOLD)
            obs, expanded = obs.copy(), expanded + count
            for i in np.flatnonzero(terminated):
                if obs[i, 16] <= 0 or not env.state(i)["success"]:
                    continue
                decisions, node = [np.stack([starts[i], holds[i]])], int(parents[i])
                while nodes[node][1] >= 0:
                    decisions.append(nodes[node][2]); node = nodes[node][1]
                run = replay(path, variant, expand(decisions[::-1]))
                if run["clean"]:
                    return {"found": True, "route": run, "expanded": expanded, "seconds": time.perf_counter() - began}
            alive = ~(terminated | truncated) & (reward > -4)
            if coin_gated:
                p_reached = np.array([nodes[p][3] for p in parents])
                pos_now = obs[:, :3] * 50.0
                tgt_now = points[np.minimum(p_reached, len(points) - 1)]
                dist_now = np.linalg.norm(tgt_now - pos_now, axis=1)
                adv = (dist_now < 1.35) & (p_reached < len(points) - 1)
                reached = p_reached + adv.astype(int)
                tgt_next = points[np.minimum(reached, len(points) - 1)]
                left = np.linalg.norm(tgt_next - pos_now, axis=1) + after[reached]
            else:
                reached, left = _progress(obs, np.array([nodes[p][3] for p in parents]), points, after)
            hurt = np.maximum(0, before[:, 13] - obs[:, 13]) * 40
            steps = np.array([nodes[p][4] for p in parents]) + HOLD
            effort = np.array([nodes[p][7] for p in parents]) + press_cost * (starts[:, 2:] > 0.5).any(1)
            score = left + effort + hurt + 0.03 * steps + 2.0 * (obs[:, 12] < 0.5)
            place = np.floor(obs[:, :3] * 50.0 / 1.0).astype(int)
            for i in np.argsort(score):
                if not alive[i]:
                    continue
                key = (int(reached[i]), *place[i], bool(obs[i, 12] > 0.5), int(steps[i] // 30) if timed else 0)
                old = cells.get(key)
                if old is not None and old <= score[i] + 0.25:
                    continue
                cells[key] = float(score[i])
                nodes.append((env.snapshot(int(i)), int(parents[i]), np.stack([starts[i], holds[i]]),
                              int(reached[i]), int(steps[i]), float(left[i]), obs[i], float(effort[i])))
                priority.append(float(score[i])); visits.append(0)
                if left[i] < nodes[best][5] and obs[i, 12] > 0.5:
                    best = len(nodes) - 1
        end = nodes[best]
        decisions, node = [], best
        while nodes[node][1] >= 0:
            decisions.append(nodes[node][2]); node = nodes[node][1]
        return {"found": False, "expanded": expanded, "seconds": time.perf_counter() - began,
                "stopped_at": [round(float(v) * 50.0, 3) for v in end[6][:3]],
                "covered": round(max(0.0, 1 - end[5] / max(total, 1e-6)), 3),
                "actions": expand(decisions[::-1]) if decisions else np.zeros((0, 5), np.float32)}


def _presses(actions: np.ndarray) -> list[tuple[int, int]]:
    """Runs of controls with a button held; a different set of buttons starts a new press."""
    buttons = actions[:, 2:] > 0.5
    runs, start = [], None
    for i in range(len(actions) + 1):
        here = i < len(actions) and buttons[i].any()
        if start is not None and (not here or not np.array_equal(buttons[i], buttons[start])):
            runs.append((start, i)); start = None
        if here and start is None:
            start = i
    return runs


def _tangent(ups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same frame as `tangent` in src/sim.rs."""
    reference = np.where(np.abs(ups[:, :1]) < 0.95, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
    x = reference - ups * (reference * ups).sum(1, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x, np.cross(x, ups)


def sections(route: dict[str, Any]) -> list[tuple[int, int]]:
    """The route cut at each landing: a run-up and the flight that ends it, then the last run to the star."""
    ground, cuts = route["grounded"], [0]
    for i in range(1, len(ground)):
        if ground[i] and not ground[i - 1] and i - cuts[-1] >= HOLD:
            cuts.append(i)
    end = len(route["actions"])
    if len(cuts) > 1 and end - cuts[-1] < HOLD:
        cuts.pop()
    return list(zip(cuts, [*cuts[1:], end]))


def follow(path: Path, variant: str, route: dict[str, Any], section: np.ndarray, shifts: np.ndarray, delays: np.ndarray,
           heading_deg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulated players, each on one section from its exact start. True where the section ends well.

    A section ends well on the ground near where the route lands, or with the star for the last one,
    without a death or damage on the way.
    """
    actions, positions, spans = route["actions"], route["positions"], sections(route)
    length, count = len(actions), len(delays)
    rows, bounds = np.arange(count), np.array(spans)[section]
    index, end, last = bounds[:, 0].copy(), bounds[:, 1], section == len(spans) - 1
    buttons = np.zeros((count, length + 1, 3), np.float32)
    ticks = np.arange(length + 1)
    for k, (start, stop) in enumerate(_presses(actions)):
        a, b = np.maximum(bounds[:, 0], start + shifts[:, k]), stop + shifts[:, k]
        held = (ticks >= a[:, None]) & (ticks < b[:, None])
        # A press that the exact start already carries is not made again.
        buttons = np.maximum(buttons, held[..., None] * actions[start, 2:])
    wander = np.zeros(count)
    passed, over = np.zeros(count, bool), np.zeros(count, bool)
    with BatchEnv(path, variant, 1) as single, BatchEnv(path, variant, count) as env:
        single.reset(0); env.reset(0)
        at = 0
        for k, (start, _) in enumerate(spans):
            while at < start:
                single.step(actions[at][None]); at += 1
            if (section == k).any():
                env.restore(single.snapshot(0), section == k)
        obs = env.observations.copy()
        health = obs[:, 13].copy()
        for tick in range(int((bounds[:, 1] - bounds[:, 0]).max()) + int(delays.max(initial=0)) + 45):
            if over.all():
                break
            if tick % HOLD == 0:  # a hand that drifts, not one that trembles
                wander = 0.6 * wander + 0.8 * rng.normal(0, 1, count) * np.radians(heading_deg)
            x, z = _tangent(obs[:, 6:9].astype(np.float64))
            off = positions[index] - obs[:, :3] * 50.0
            correction = np.stack([(off * x).sum(1), (off * z).sum(1)], 1)
            planned = np.where((index < length)[:, None], actions[np.minimum(index, length - 1), :2], 0.0)
            # Exactly on the route the plan is played as recorded.
            move = planned + 0.5 * correction * (np.linalg.norm(correction, axis=1, keepdims=True) > 1e-3)
            turn = np.stack([move[:, 0] * np.cos(wander) - move[:, 1] * np.sin(wander),
                             move[:, 0] * np.sin(wander) + move[:, 1] * np.cos(wander)], 1)
            turn /= np.maximum(1.0, np.linalg.norm(turn, axis=1, keepdims=True))
            waiting = tick < delays
            act = np.concatenate([turn, buttons[rows, index]], 1).astype(np.float32)
            act[waiting] = 0.0
            obs, reward, terminated, truncated, _ = env.step(act)
            obs = obs.copy()
            for i in np.flatnonzero(~over & terminated & (obs[:, 16] > 0)):
                passed[i] = bool(env.state(i)["success"])
            over |= terminated | truncated | (reward < -4) | (obs[:, 13] < health - 1e-6)
            # Advance along the route by place, at most two controls at a time so no press is skipped far.
            ahead = np.minimum(index[:, None] + np.arange(3), end[:, None])
            cost = np.linalg.norm(positions[ahead] - (obs[:, :3] * 50.0)[:, None], axis=2) + [0.06, 0.0, 0.03]
            index = np.where(waiting, index, ahead[rows, cost.argmin(1)])
            near = np.linalg.norm(positions[end] - obs[:, :3] * 50.0, axis=1) < LANDING_M
            landed = ~over & ~last & (index >= end - 2) & near & (obs[:, 12] > 0.5)
            passed |= landed
            over |= landed
    return passed


def measure_route(path: Path, variant: str, route: dict[str, Any], *, trials: int = 64, seed: int = 0) -> dict[str, Any]:
    """Pass rates of imperfect players on each section and the timing window of each jump."""
    rng = np.random.default_rng(seed)
    presses, spans = _presses(route["actions"]), sections(route)
    jumps = [k for k, (start, _) in enumerate(presses) if route["actions"][start, 2] > 0.5]
    # Exact players first: the follower itself must not lose the route.
    every = np.arange(len(spans))
    exact = follow(path, variant, route, every, np.zeros((len(spans), len(presses)), int), np.zeros(len(spans), int),
                   np.zeros(len(spans)), rng)
    section = np.repeat(every, trials * len(CLUMSINESS))
    scale = np.tile(np.repeat(list(CLUMSINESS.values()), trials), len(spans))
    shifts = np.rint(rng.normal(0, 1, (len(scale), len(presses))) * (PRESS_CONTROLS * scale)[:, None]).astype(int)
    delays = np.rint(rng.uniform(0, MAX_DELAY, len(scale)) * scale).astype(int)
    passed = follow(path, variant, route, section, shifts, delays, HEADING_DEG * scale, rng)
    passed = passed.reshape(len(spans), len(CLUMSINESS), trials)
    offsets = [o for o in range(-MAX_SHIFT, MAX_SHIFT + 1) if o]
    windows = []
    if jumps:
        shifts = np.zeros((len(jumps) * len(offsets), len(presses)), int)
        for row, (k, offset) in enumerate((k, o) for k in jumps for o in offsets):
            shifts[row, k] = offset
        inside = [max(i for i, (start, _) in enumerate(spans) if start <= presses[k][0]) for k in jumps]
        ok = follow(path, variant, route, np.repeat(inside, len(offsets)), shifts, np.zeros(len(shifts), int),
                    np.zeros(len(shifts)), rng)
        for k, where, result in zip(jumps, inside, ok.reshape(len(jumps), -1)):
            works, start = dict(zip(offsets, result)), presses[k][0]
            early = late = 0
            while early < min(MAX_SHIFT, start - spans[where][0]) and works[-early - 1]:
                early += 1
            while late < MAX_SHIFT and works[late + 1]:
                late += 1
            windows.append({"step": start, "position": [round(float(v), 3) for v in route["positions"][start]],
                            "early": early, "late": late, "window_ms": round((early + late + 1) * CONTROL_MS)})
    wins, total = passed.sum((1, 2)), trials * len(CLUMSINESS)
    rate = (wins + 0.5) / (total + 1)  # never exactly 0 or 1 from a finite sample
    failures = ((1 - rate) / rate)
    # Delta method: d((1-p)/p)/dp = -1/p^2.
    error = math.sqrt(float((rate * (1 - rate) / total / rate ** 4).sum()))
    expected = float(failures.sum())
    parts = [{"from_step": a, "to_step": b, "pass_rate": round(float(w / total), 4),
              "position": [round(float(v), 3) for v in route["positions"][(a + b) // 2]]} for (a, b), w in zip(spans, wins)]
    return {"difficulty": round(expected / (expected + HALF_FAILURES), 4),
            "standard_error": round(error * HALF_FAILURES / (expected + HALF_FAILURES) ** 2, 4),
            "expected_failures": round(expected, 2),
            "clean_chance": {n: round(float(np.prod(passed[:, i].mean(1))), 4) for i, n in enumerate(CLUMSINESS)},
            "trials_per_section": total, "follower_exact": bool(exact.all()), "sections": parts,
            "hardest_section": min(parts, key=lambda part: part["pass_rate"]), "jumps": windows,
            "tightest_jump": min(windows, key=lambda w: w["window_ms"], default=None)}


def measure(level: dict[str, Any], path: Path, variant: str = "", *, routes: int = 4, seconds: float = 30.0,
            trials: int = 64, seed: int = 0) -> dict[str, Any]:
    """Find a route fast, then use the rest of `seconds` on routes with few presses, and keep the easiest."""
    began, runs, expanded, furthest = time.perf_counter(), [], 0, None
    for tried in range(routes):
        remaining = seconds - (time.perf_counter() - began)
        if tried and remaining < 1:
            break
        found = search(path, level, variant, seconds=remaining, seed=seed + tried, press_cost=PRESS_COST if tried else 0.0)
        expanded += found["expanded"]
        if not found["found"]:
            if not tried:
                furthest = found
                break
            continue
        result = measure_route(path, variant, found["route"], trials=trials, seed=seed)
        # A follower that loses the unperturbed route would measure itself, not the course.
        if result["follower_exact"]:
            runs.append((result, found["route"]))
        elif not runs:
            fallback = found["route"]
    base = {"tool": "tools/course_difficulty.py", "variant": _variant(level, variant)[0],
            "routes_found": len(runs), "decisions_searched": expanded}
    if not runs and furthest is None:
        return {**base, "status": "not_measured", "difficulty": None, "seconds": round(time.perf_counter() - began, 2),
                "reason": "It can be finished, but the simulated players could not follow the route.",
                "steps": fallback["steps"], "_actions": fallback["actions"]}
    if not runs:
        end = {k: furthest[k] for k in ("stopped_at", "covered")}
        return {**base, "status": "not_found", "difficulty": None, "seconds": round(time.perf_counter() - began, 2),
                **end, "_actions": furthest["actions"]}
    result, route = min(runs, key=lambda r: r[0]["difficulty"])
    return {**base, "status": "completed", **result, "steps": route["steps"],
            "route_difficulties": sorted(r[0]["difficulty"] for r in runs),
            "route_seconds": round(route["steps"] / 30, 2), "seconds": round(time.perf_counter() - began, 2),
            "_actions": route["actions"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("level", type=Path)
    parser.add_argument("--variant", default="")
    parser.add_argument("--routes", type=int, default=4, help="one fast search, then searches for easier routes")
    parser.add_argument("--seconds", type=float, default=30.0, help="search budget for all routes")
    parser.add_argument("--trials", type=int, default=64, help="simulated players per level of clumsiness")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="write the report, with the route's actions")
    args = parser.parse_args()
    level = json.loads(args.level.read_text(encoding="utf-8"))
    if unsupported(level, args.variant):
        parser.error(unsupported(level, args.variant))
    report = measure(level, args.level, args.variant, routes=args.routes, seconds=args.seconds,
                     trials=args.trials, seed=args.seed)
    actions = report.pop("_actions")
    print(json.dumps({k: v for k, v in report.items() if k != "jumps"}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**report, "actions": actions.tolist()}), encoding="utf-8")


if __name__ == "__main__":
    main()
