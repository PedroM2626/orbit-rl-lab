"""Replace the stretches of a route where the character is hurt by clean ones found on the CPU.

A policy trained along a route that takes hits learns to spend health. For every hit this tool starts from the exact
state of the route some controls before it, plays changed copies of the recorded controls in many environments, keeps the
unhurt ones that got furthest along the path and repeats until one stands where the route stands after the hit. The
result is a file of parts (`mario_rl.route_training.route_parts`): the parts meet at one place, not at one time.

    python tools/clean_route.py LEVEL ROUTE OUT_DIR --variant main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python")]

from mario_rl.env import BatchEnv  # noqa: E402
from mario_rl.route_training import route_parts  # noqa: E402


def windows(health, grounded, before=120, after=20, stand=6):
    """`(first, last)` around every loss of health, joined when they touch; both ends have the character standing."""
    health, grounded = np.asarray(health), np.asarray(grounded, bool)
    stands = [i for i in range(stand - 1, len(grounded)) if grounded[i - stand + 1:i + 1].all()]
    found = []
    for hit in np.flatnonzero(np.diff(health) < 0) + 1:
        first = max((i for i in stands if i <= hit - before), default=0)
        last = min((i for i in stands if i >= hit + after), default=None)
        if last is None:
            raise ValueError(f"the character never stands after the hit at control {hit}")
        if found and first <= found[-1][1]:
            found[-1][1] = last
        else:
            found.append([int(first), int(last)])
    return [tuple(w) for w in found]


def replay(env, controls, seed, keep=()):
    env.reset(seed=seed)
    place, health, grounded, states = [], [], [], {}
    for i, control in enumerate(controls):
        if i in keep:
            states[i] = env.snapshot(0)
        o = env.observations[0]
        place.append(o[:3] * 50)
        health.append(round(float(o[13]) * 8))
        grounded.append(o[12] > 0.5)
        *_, terminated, truncated, _ = env.step(control[None])
        if (terminated[0] or truncated[0]) and i + 1 < len(controls):
            raise ValueError(f"the route ends at control {i} of {len(controls)} on this library")
    return np.array(place), np.array(health), np.array(grounded), states


def search(level, variant, start, controls, place, first, last, envs=768, rounds=150, elites=64, moments=24, seed=0):
    """Controls that lead unhurt from `start` (control `first`) to the place of control `last`, or None."""
    rng = np.random.default_rng(seed)
    env = BatchEnv(level, variant=variant, num_envs=envs, seed=seed)
    env.reset(seed=seed)
    path = place[first:last + 1]
    states, history, reached = [start], [np.zeros((0, controls.shape[1]), np.float32)], [0]
    best, archive = 0, {}
    for turn in range(rounds):
        if turn % 20 == 19:
            print(f"round {turn + 1}: {best} of {last - first}", flush=True)
        length = int(rng.integers(16, 49))
        parent = np.concatenate([np.arange(len(states)), rng.integers(0, len(states), envs)])[:envs]
        env.restore_many({i: states[p] for i, p in enumerate(parent)})
        health = env.observations[:, 13].copy()
        at = np.array([reached[p] for p in parent])
        shift = rng.integers(-6, 7, envs) * (rng.random(envs) < 0.7)
        slip = rng.choice([0.0, 0.03, 0.1, 0.25, 0.6], envs)
        sound, played, other = np.ones(envs, bool), [], np.zeros((envs, controls.shape[1]), np.float32)
        left = np.zeros(envs, int)
        for step in range(length):
            index = np.clip(first + at + shift + step, first, last)
            control = controls[index].copy()
            begin = (left <= 0) & (rng.random(envs) < slip / 3)
            count = int(begin.sum())
            if count:
                other[begin] = controls[rng.integers(first, last, count)]
                turned = rng.random(count) < 0.6
                angle = rng.integers(0, 8, count) * np.pi / 4
                heading = np.stack([np.cos(angle), np.sin(angle)], 1) * (rng.random((count, 1)) < 0.85)
                other[np.flatnonzero(begin)[turned], :2] = heading[turned]
                left[begin] = rng.integers(2, 13, count)
            control[left > 0] = other[left > 0]
            left -= 1
            played.append(control)
            _, _, terminated, truncated, _ = env.step(control)
            now = env.observations[:, 13]
            sound &= ~(terminated | truncated) & (now >= health - 1e-4)
            health = np.maximum(health, now)
            done = sound & (env.observations[:, 12] > 0.5)
            done[done] = np.linalg.norm(env.observations[done, :3] * 50 - path[-1], axis=1) < 1.0
            if done.any():
                i = int(np.flatnonzero(done)[0])
                found = np.concatenate([history[parent[i]], np.array(played)[:, i]])
                env.close()
                return found
        here = env.observations[:, :3] * 50
        far = np.linalg.norm(here[:, None] - path[None], axis=2)
        far[np.arange(len(path))[None] > at[:, None] + 3 * length] = np.inf
        # The furthest place of the path within reach, otherwise the nearest one with a penalty.
        near = np.where(far < 1.5, np.arange(len(path)), -1).max(1)
        nearest = far.argmin(1)
        index = np.where(near >= 0, near, nearest)
        score = index - 6.0 * np.where(near >= 0, 0, far.min(1)) + rng.random(envs) * 4
        score[~sound] = -np.inf
        order = np.argsort(-score)
        order = order[np.isfinite(score[order])]
        played = np.array(played)

        def keep(i):
            return env.snapshot(int(i)), np.concatenate([history[parent[i]], played[:, i]]), int(index[i])

        # Those who stand are kept by place, at up to `moments` different times: a gap between moving platforms may
        # only be passed from some of them. The best go on whatever they do, a jump included.
        stands = env.observations[order, 12] > 0.5
        for i in order[stands][:elites]:
            cell = archive.setdefault(int(index[i]) // 8, [])
            if len(cell) < moments:
                cell.append(keep(i))
            elif rng.random() < 0.3:
                cell[rng.integers(moments)] = keep(i)
        fresh = [keep(i) for i in order[:elites // 2]]
        cells = sorted(archive)[-6:]
        for _ in range(elites - len(fresh)):
            if cells:
                cell = archive[cells[int(len(cells) * rng.random() ** 0.5)]]
                fresh.append(cell[rng.integers(len(cell))])
        fresh = fresh or [(start, np.zeros((0, controls.shape[1]), np.float32), 0)]
        states, history, reached = map(list, zip(*fresh))
        best = max(best, max(reached))
    env.close()
    print(f"window {first}-{last}: no clean way in {rounds} rounds, best {best} of {last - first}", flush=True)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("level", type=Path)
    parser.add_argument("route", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--window", type=int, help="search only this window (0, 1, ...), to run several at once")
    parser.add_argument("--detour", nargs=5, metavar=("FIRST", "LAST", "GUIDE", "FROM", "TO"),
                        help="leave the route from control FIRST to LAST and follow GUIDE, an npz with the `place` and "
                             "`controls` of another way, from its row FROM to TO")
    parser.add_argument("--before", type=int, default=120)
    parser.add_argument("--after", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    (seed, controls, begin, end, start), *more = route_parts(args.route)
    if more or begin or start is not None:
        raise SystemExit("give one continuous route")
    controls = controls[:end]
    env = BatchEnv(args.level, variant=args.variant, num_envs=1, seed=0)
    _, health, grounded, _ = replay(env, controls, seed)
    todo = windows(health, grounded, args.before, args.after)
    guides = {}
    if args.detour:
        first, last, low, high = (int(args.detour[i]) for i in (0, 1, 3, 4))
        with np.load(args.detour[2]) as guide:
            other = np.zeros((high + 1, controls.shape[1]), np.float32)
            other[:, :guide["controls"].shape[1]] = guide["controls"][:high + 1]
            guides[first, last] = other, guide["place"], low, high
        todo = sorted([w for w in todo if w[1] < first or w[0] > last] + [(first, last)])
        if any(a[1] > b[0] for a, b in zip(todo, todo[1:])):
            raise SystemExit("the detour cuts a window in two")
    print("windows", todo, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = range(len(todo)) if args.window is None else [args.window]
    place, _, _, states = replay(env, controls, seed, {todo[k][0] for k in chosen})
    for k in chosen:
        first, last = todo[k]
        found = search(args.level, args.variant, states[first], *guides.get((first, last), (controls, place, first, last)),
                       rounds=args.rounds, seed=args.seed)
        if found is None:
            continue
        whole = np.concatenate([controls[:first], found])
        _, health, _, _ = replay(env, whole, seed)
        if (np.diff(health[first:]) < 0).any():
            raise RuntimeError(f"window {first}-{last}: the stretch found is not clean when replayed")
        (args.out / f"clean_{k}.json").write_text(json.dumps(dict(root_seed=seed, first=first, last=len(whole), joins=last,
                                                                  controls=whole.tolist())), encoding="utf-8")
        print(f"window {first}-{last}: clean in {len(found)} controls instead of {last - first}", flush=True)
    missing = [k for k in range(len(todo)) if not (args.out / f"clean_{k}.json").exists()]
    if missing:
        print("still missing", missing)
        return 1
    whole = json.dumps(dict(root_seed=seed, controls=controls.tolist()))
    (args.out / "original.json").write_text(whole, encoding="utf-8")
    parts, at = [], 0
    for k, (first, last) in enumerate(todo):
        saved = json.loads((args.out / f"clean_{k}.json").read_text(encoding="utf-8"))
        if (saved["first"], saved["joins"]) != (first, last):
            raise SystemExit(f"clean_{k}.json belongs to other windows; remove it")
        if first > at:
            parts.append(dict(route="original.json", first=at, last=first))
        parts.append(dict(route=f"clean_{k}.json", first=first, last=saved["last"]))
        at = last
    parts.append(dict(route="original.json", first=at, last=len(controls)))
    (args.out / "route_clean.json").write_text(json.dumps(dict(parts=parts), indent=1), encoding="utf-8")
    print("wrote", args.out / "route_clean.json", len(parts), "parts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
