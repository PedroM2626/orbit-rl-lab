"""Record a plan again after its level changed, with the old run as a guide.

A recorded plan can stop working because the level now has something in its way. The old run still tells where to go.
This search starts from the changed level a little before the two runs part, tries short pieces of control (among them those of the
old plan) and keeps the states that get further along the old path. States come only from the simulator as it is
now, and the result counts only after a replay from the spawn, without snapshots or corrections.

    python tools/reroute_recording.py PLAN.json --old-level OLD.json --output NEW.json

This is a search with exact snapshots of the simulator, not a learned policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.replay import ReplayController  # noqa: E402

POSITION = 50.  # scale of the observation
# Places in the observation of the coins, in hundredths, and of the red coins and the stars, silver ones too, in eighths.
COINS, RED, STARS = 14, 15, 16


def taken_items(observations):
    return np.rint(np.atleast_2d(observations)[:, [COINS, RED, STARS]] * [100, 8, 8]).astype(int)


def play(level, record, controls, stop=None, seed=None, items=None):
    """Positions after each control (the spawn first), the last state, and how many controls were played.

    A list in `items` receives the coins, red coins and stars held at each place."""
    with BatchEnv(str(level), variant=record["variant"], character=record.get("character"), num_envs=1,
                  seed=record.get("simulation_seed", 0) if seed is None else seed) as env:
        places, held = [env.observations[0, :3] * POSITION], [taken_items(env.observations[0])[0]]
        for i, control in enumerate(controls[:stop]):
            env.step(control[None])
            places.append(env.observations[0, :3] * POSITION)
            held.append(taken_items(env.observations[0])[0])
            if env.terminated[0] or env.truncated[0]:
                break
        if items is not None:
            items.extend(held)
        return np.array(places), env.state(0), len(places) - 1


def corrected(level, record, trace):
    """The controls of a plan that finishes only with the corrections of its feedback trace."""
    controller, applied = ReplayController(trace), []
    with BatchEnv(str(level), variant=record["variant"], character=record.get("character"), num_envs=1,
                  seed=record.get("simulation_seed", 0)) as env:
        for step in range(len(controller.controls) + 90):
            applied.append(np.array(controller.action(step, env.observations[0], env=env), np.float32))
            env.step(applied[-1][None])
            if env.terminated[0] or env.truncated[0]:
                break
    controller.close()
    return np.array(applied)


class Path3:
    """The old run by its length, so that waiting adds nothing."""

    def __init__(self, places, controls, items=None):
        self.places, self.controls = places, controls
        self.items = np.zeros((len(places), 3), int) if items is None else np.asarray(items)
        self.length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))])

    def missing(self, length, held, slack=5.):
        """Whether someone at `length` with these items passed one that the old run had taken `slack` metres before."""
        return bool((held < self.items[max(0, self.index(length - slack))]).any())

    def index(self, length):
        return int(np.searchsorted(self.length, length, side="right") - 1)

    def follow(self, length, place, back=5., ahead=9., reach=2.5):
        """How far along the old run `place` is, near `length`, or None when it left the path."""
        low, high = np.searchsorted(self.length, [length - back, length + ahead])
        apart = np.linalg.norm(self.places[low:high + 1] - place, axis=1)
        if not len(apart) or apart.min() > reach:
            return None
        best = int(np.argmin(apart + 0.02 * (self.length[low:high + 1].max() - self.length[low:high + 1])))
        return float(self.length[low + best])


class Search:
    def __init__(self, level, record, guide, envs=256, seed=0, cell=0.7):
        self.env = BatchEnv(str(level), variant=record["variant"], character=record.get("character"), num_envs=envs,
                            seed=record.get("simulation_seed", 0))
        self.env.reset(seed=record.get("simulation_seed", 0))
        self.guide, self.rng, self.cell = guide, np.random.default_rng(seed), cell
        self.powered_after = None  # length of the guide from which a power-up has to be on
        self.nodes, self.cells = [], {}  # node: snapshot, parent, piece of controls, length, visits, steps, place

    def add(self, snapshot, parent, piece, length, place, steps, grounded, items=()):
        key = (*np.floor(place / self.cell).astype(int).tolist(), int(length // 3), bool(grounded), steps // 60, *items)
        old = self.cells.get(key)
        if old is not None and self.nodes[old]["steps"] <= steps:
            snapshot.close()
            return
        if old is not None:
            self.nodes[old]["live"] = False
        self.cells[key] = len(self.nodes)
        self.nodes.append(dict(snapshot=snapshot, parent=parent, piece=piece, length=length, visits=0, steps=steps, live=True,
                               place=place.copy()))

    def forget(self, length):
        """Drop what lies beyond `length` of the guide, so that it is searched again from there."""
        self.cells = {key: i for key, i in self.cells.items() if self.nodes[i]["length"] <= length}
        for node in self.nodes:
            node["live"] &= node["length"] <= length
            node["visits"] = 0
        return [i for i, node in enumerate(self.nodes) if node["live"]]

    def pieces(self, node, count):
        """Controls of one try: a part of the old plan, or a held stick with or without a button."""
        rng, guide = self.rng, self.guide
        kind = rng.random()
        if kind < 0.45:
            at = guide.index(node["length"]) + int(rng.integers(-4, 9)) * (rng.random() < 0.7)
            rows = guide.controls[np.clip(np.arange(at, at + count), 0, len(guide.controls) - 1)].copy()
            if rng.random() < 0.4:
                rows[:, :2] = np.clip(rows[:, :2] + rng.normal(0, 0.3, 2), -1, 1)
            return rows
        rows = np.zeros((count, guide.controls.shape[1]), np.float32)
        if kind < 0.93:
            ahead = guide.places[min(guide.index(node["length"] + rng.uniform(1, 6)), len(guide.places) - 1)]
            way = ahead - node["place"]
            angle = np.arctan2(way[2], way[0]) + rng.normal(0, 0.7) if rng.random() < 0.8 else rng.uniform(-np.pi, np.pi)
            rows[:, :2] = np.array([np.cos(angle), np.sin(angle)]) * (1. if rng.random() < 0.7 else rng.uniform(0.2, 1))
            if rng.random() < 0.6:
                start = int(rng.integers(0, max(1, count // 2)))
                rows[start:start + int(rng.integers(1, count + 1)), 2] = 1
            if rng.random() < 0.15:
                rows[:int(rng.integers(1, 6)), 3] = 1
        return rows

    def run(self, seconds, health):
        """Search until a try finishes. Returns the node before it and the controls after that node."""
        env, start, turn = self.env, time.time(), 0
        best, better, back = 0., start, 20.
        while time.time() - start < seconds:
            turn += 1
            live = [i for i, n in enumerate(self.nodes) if n["live"]]
            top = max(self.nodes[i]["length"] for i in live)
            if top > best + 1:
                best, better, back = top, time.time(), back if top < best + 25 else 20.
            elif time.time() - better > 12:
                # Every kept state may be too late for something, such as coins that vanish: do the last part again.
                back, better = min(2 * back, 320.), time.time()
                live = self.forget(max(top - back, min(self.nodes[i]["length"] for i in live)))
                best = top = max(self.nodes[i]["length"] for i in live)
            near = [i for i in live if self.nodes[i]["length"] > top - 25] if turn % 4 else live
            weight = np.array([np.exp((self.nodes[i]["length"] - top) / 8) / (1 + self.nodes[i]["visits"]) for i in near])
            chosen = [near[i] for i in self.rng.choice(len(near), env.num_envs, p=weight / weight.sum())]
            env.restore_many({k: self.nodes[i]["snapshot"] for k, i in enumerate(chosen)})
            count = int(self.rng.choice([6, 12, 20, 30]))
            tries = np.stack([self.pieces(self.nodes[i], count) for i in chosen]).astype(np.float32)
            for i in chosen:
                self.nodes[i]["visits"] += 1
            length, lost = np.array([self.nodes[i]["length"] for i in chosen]), np.zeros(env.num_envs, bool)
            for t in range(count):
                env.step(np.ascontiguousarray(tries[:, t]))
                for k in np.flatnonzero((env.terminated | env.truncated) & ~lost):
                    if env.state(int(k))["success"] and env.state(int(k))["health"] >= health:
                        return chosen[k], tries[k, :t + 1]
                    lost[k] = True
            places = env.observations[:, :3] * POSITION
            for k in np.flatnonzero(~lost):
                now = self.guide.follow(length[k], places[k])
                if now is None or now < length[k] - 5 or env.observations[k, 13] * 8 < health - 0.01:
                    continue
                items = taken_items(env.observations[k])[0]
                if self.guide.missing(now, items):
                    continue
                if (self.powered_after is not None and now > self.powered_after
                        and env.state(int(k))["avatar"]["power"] in (None, "none")):
                    continue
                node = self.nodes[chosen[k]]
                self.add(env.snapshot(int(k)), chosen[k], tries[k], now, places[k], node["steps"] + count,
                         env.observations[k, 12] > 0.5, items.tolist())
            for old in self.nodes:
                if not old["live"] and old["snapshot"] is not None:
                    old["snapshot"].close()
                    old["snapshot"] = None
            if turn % 40 == 0:
                print(f"{time.time() - start:.0f}s: {max(n['length'] for n in self.nodes):.1f} of "
                      f"{self.guide.length[-1]:.1f} m, {len(live)} states", flush=True)
        return None

    def controls(self, node, last):
        parts = [last]
        while node is not None:
            parts.append(self.nodes[node]["piece"])
            node = self.nodes[node]["parent"]
        return np.concatenate(parts[::-1])


def reroute(record, level, old_level, seconds, envs, seed, before, trace=None, guide_record=None):
    controls = np.asarray(record["controls"], np.float32)
    items = []
    if guide_record is not None:  # a finished plan of another seed on the level as it is now
        controls, old_level, trace = np.asarray(guide_record["controls"], np.float32), level, None
    old, state, _ = play(old_level, guide_record or record, controls, items=items)
    if not state["success"] and trace is not None and trace.is_file():
        controls = corrected(old_level, record, trace)
        items = []
        old, state, _ = play(old_level, record, controls, items=items)
        if not state["success"]:  # the run that was recorded still tells the way
            with np.load(trace, allow_pickle=False) as saved:
                old, controls = saved["observations"][:, :3] * POSITION, saved["controls"].astype(np.float32)
            state, items = dict(success=True), np.zeros((len(old), 3), int)
    if not state["success"]:
        raise SystemExit("The plan does not finish on the old level either")
    now_items = []
    now, state, _ = play(level, record, controls, items=now_items)
    if state["success"]:
        return controls, None
    shared = min(len(old), len(now))
    differs = np.linalg.norm(old[:shared] - now[:shared], axis=1) > 0.01
    differs |= (np.asarray(items)[:shared] != np.asarray(now_items)[:shared]).any(1)
    parted = int(np.argmax(differs)) if differs.any() else shared - 1
    print(f"parts at control {parted} of {len(controls)}, {old[parted].round(1).tolist()}", flush=True)
    guide = Path3(old, controls, items)
    search = Search(level, record, guide, envs, seed)
    env = search.env
    marks = {max(1, parted - b) for b in before}
    for i in range(max(marks)):
        env.step(np.repeat(controls[i][None], envs, axis=0))
        if i + 1 in marks:
            place = env.observations[0, :3] * POSITION
            health = env.state(0)["health"]
            search.nodes.append(dict(snapshot=env.snapshot(0), parent=None, piece=controls[:i + 1], length=float(guide.length[i + 1]),
                                     visits=0, steps=i + 1, live=True, place=place))
    found = search.run(seconds, health)
    if found is None:
        raise SystemExit(f"nothing found: {max(n['length'] for n in search.nodes):.1f} of {guide.length[-1]:.1f} m")
    return search.controls(*found), parted


def power_moment(level, record, controls):
    """The control after which a power-up is on, when these controls are played in the variant of `record`."""
    with BatchEnv(str(level), variant=record["variant"], character=record.get("character"), num_envs=1,
                  seed=record.get("simulation_seed", 0)) as env:
        for i, control in enumerate(controls):
            env.step(control[None])
            if i % 4 == 3 and env.state(0)["avatar"]["power"] not in (None, "none"):
                return i + 1
            if env.terminated[0] or env.truncated[0]:
                break
    raise SystemExit("The other plan takes no power-up")


def climb_of_old_plan(record, level, old_level, here):
    """From near `here` up along the old plan, then straight to the star."""
    variants = json.loads(Path(level).read_text(encoding="utf-8"))
    goal = next(v["goal_star"] for v in variants["variants"] if v["id"] == record["variant"])
    star = np.array(next(c["position"] for c in variants["collectibles"] if c["id"] == goal), float)
    controls = np.asarray(record["controls"], np.float32)
    old, state, _ = play(old_level, record, controls)
    if not state["success"]:
        raise SystemExit("The plan does not finish on the old level either")
    top = int(np.argmax((old[:, 1] > star[1] - 2) & (np.linalg.norm(old - star, axis=1) < 9)))
    low = int(np.argmin(np.linalg.norm(old[:top] - here, axis=1)))
    line = np.linspace(old[top], star, 60)
    way = (star - old[top])[[0, 2]]
    walk = np.zeros((60, controls.shape[1]), np.float32)
    walk[:, :2] = way / np.linalg.norm(way)
    return Path3(np.concatenate([here[None], old[low:top], line]), np.concatenate([controls[low:top], walk]))


def through_walls(record, other, other_trace, level, old_level, seconds, envs, seed, climb=None, before=(0, 6, 12, 30, 60)):
    """Reach the star through walls that a power-up opens, when its old way in is shut.

    `other` is a plan of the same clock that takes the power-up. From there the guide is the climb of the old plan and then the
    straight line to the star, or the end of `climb`, a plan of another clock that has done it already."""
    first = np.asarray(other["controls"], np.float32)
    try:
        taken = power_moment(level, record, first)
    except SystemExit:
        first = corrected(level, other, other_trace)
        taken = power_moment(level, record, first)
    first = first[:taken]
    way = play(level, record, first)[0]
    here = way[-1]
    if climb is not None:
        after = np.asarray(climb["controls"], np.float32)
        start = power_moment(level, climb, after)
        places = play(level, climb, after)[0]
        guide = Path3(np.concatenate([here[None], places[start:]]), np.concatenate([after[start:], after[-1:]]))
    else:
        guide = climb_of_old_plan(record, level, old_level, here)
    # The other plan may take the power-up in a leap that cannot be saved, so the search starts a little before it.
    early = max(before)
    guide = Path3(np.concatenate([way[-1 - early:], guide.places[1:]]), np.concatenate([first[-early:], guide.controls]))
    search = Search(level, record, guide, envs, seed)
    search.powered_after = float(guide.length[early]) + 3
    for i, control in enumerate(first):
        search.env.step(np.repeat(control[None], envs, axis=0))
        if taken - i - 1 in before:
            at = early - (taken - i - 1)
            search.nodes.append(dict(snapshot=search.env.snapshot(0), parent=None, piece=first[:i + 1], visits=0, steps=i + 1,
                                     length=float(guide.length[at]), live=True, place=guide.places[at]))
    health = search.env.state(0)["health"]
    print(f"power-up at control {taken}, {here.round(1).tolist()}", flush=True)
    found = search.run(seconds, health)
    if found is None:
        raise SystemExit(f"nothing found: {max(n['length'] for n in search.nodes):.1f} of {guide.length[-1]:.1f} m")
    return search.controls(*found), taken - early


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--level", type=Path)
    parser.add_argument("--old-level", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--before", type=int, nargs="+", default=[10, 60, 150, 300], help="controls before the two runs part")
    parser.add_argument("--guide-from", type=Path, help="follow this finished plan of another seed, not the old run")
    parser.add_argument("--power-from", type=Path, help="a plan that takes the power-up which opens the walls of the star")
    parser.add_argument("--climb-from", type=Path, help="with --power-from: a finished plan whose last part shows the way")
    args = parser.parse_args()
    record = json.loads(args.plan.read_text(encoding="utf-8"))
    if record["hold"] != 1 or "controls" not in record:
        raise SystemExit("Expected a plan with one control for each step")
    level = args.level or ROOT / record["level"]
    if args.power_from:
        other = json.loads(args.power_from.read_text(encoding="utf-8"))
        controls, parted = through_walls(record, other, args.power_from.with_suffix(".npz"), level, args.old_level, args.seconds,
                                         args.envs, args.seed,
                                         json.loads(args.climb_from.read_text(encoding="utf-8")) if args.climb_from else None)
    else:
        controls, parted = reroute(record, level, args.old_level, args.seconds, args.envs, args.seed, args.before,
                                   args.plan.with_suffix(".npz"),
                                   json.loads(args.guide_from.read_text(encoding="utf-8")) if args.guide_from else None)
    # A plan that is not for one seed has to finish with each of eight.
    seeds = [record["simulation_seed"]] if record.get("seed_specific") else range(8)
    for seed in seeds:
        _, state, steps = play(level, record, controls, seed=seed)
        if not state["success"] or steps != len(controls):
            raise SystemExit(f"The replay of seed {seed} from the spawn did not finish: nothing written")
    record.update(steps=steps, controls=[[float(v) for v in row] for row in controls])
    if args.power_from:
        record["expected_power"] = state["avatar"]["power"]
    for field in ("coins", "red_coins"):
        if f"expected_{field}" in record:
            record[f"expected_{field}"] = state[field]
    missing = set(record.get("required_collected", [])) - set(state["collected"])
    if missing:
        raise SystemExit(f"not collected: {sorted(missing)}")
    record["provenance"] = dict(record.get("provenance", {}), rerouted=dict(
        tool="tools/reroute_recording.py", kept_controls_before=parted, search_seed=args.seed,
        previous_plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest()))
    args.output.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(json.dumps(dict(steps=steps, health=state["health"], deaths=state["deaths"], stars=state["stars"],
                          collected=state["collected"])))


if __name__ == "__main__":
    main()
