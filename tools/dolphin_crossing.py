"""Look in Dolphin for a better way over a short stretch of a recorded route.

A recording may cross a gap by bouncing on lava, which costs health that the rest of the
course needs. Each worker plays the policy up to the stretch, then tries short sequences of
runs, jumps and spins toward the place where the route goes on. Tries that land there without
losing health are written out, with the share of slightly different tries that land there too:
the policy never repeats a run exactly. `splice` puts one into the recording.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # every thread reserves memory, and many emulators run at once
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from dolphin_policies import Defender, Stick  # noqa: E402
from dolphin_robustness import open_dolphin  # noqa: E402
from dolphin_telemetry import observe  # noqa: E402


def sample(rng):
    """One run and jump. Angles are degrees from the direction to the goal, times are steps of 1/30 s."""
    return dict(wait=rng.choice([0, 0, 0, rng.randint(1, 60)]), run=rng.randint(0, 24), angle=rng.gauss(0, 40),
                jump=rng.choice([0, 2, 5, 10, 16]), air=rng.gauss(0, 40),
                spin=rng.choice([None, rng.randint(3, 40)]), after=rng.gauss(0, 40))


def mutate(move, rng):
    move = dict(move)
    for name, size in (("wait", 8), ("run", 3), ("jump", 3)):
        if rng.random() < 0.4:
            move[name] = max(0, round(move[name] + rng.gauss(0, size)))
    for name in ("angle", "air", "after"):
        if rng.random() < 0.5:
            move[name] += rng.gauss(0, 15)
    if rng.random() < 0.3:
        move["spin"] = None if rng.random() < 0.2 else max(2, round((move["spin"] or 15) + rng.gauss(0, 5)))
    return move


def shake(move, rng):
    """The same move as a policy may play it: a little late and a little to the side."""
    move = dict(move, wait=max(0, move["wait"] + rng.randint(-1, 2)), run=max(0, move["run"] + rng.randint(-1, 1)))
    for name in ("angle", "air", "after"):
        move[name] += rng.gauss(0, 5)
    if move["jump"]:
        move["jump"] = max(1, move["jump"] + rng.randint(-1, 1))
    return move


def toward(state, goal, degrees):
    """World direction to the goal, turned around the axis of gravity."""
    up = -np.array(state["gravity"], float)
    way = goal - np.array(state["position"]) / 100
    way -= up * (way @ up)
    way /= np.linalg.norm(way) + 1e-9
    angle = math.radians(degrees)
    return way * math.cos(angle) + np.cross(up, way) * math.sin(angle)


def attempt(emulator, moves, goals, limit):
    """Play the moves. Returns (reached row or None, closest approach, rows)."""
    stick = Stick()
    state = observe(emulator)
    health = state["health"]
    rows, best, k, since, flown, standing = [dict(keys=[], **state)], 1e9, 0, 0, None, 0
    final = goals[0][1]
    for _ in range(limit):
        move = moves[min(k, len(moves) - 1)]
        keys = []
        if flown is None:
            if since >= move["wait"]:
                keys = stick(state, toward(state, final, move["angle"]))
            if since >= move["wait"] + move["run"]:
                flown = 0
        if flown is not None:
            spun = move["spin"] is not None and flown >= move["spin"]
            keys = stick(state, toward(state, final, move["after"] if spun else move["air"]))
            keys += ["jump"] * (flown < move["jump"]) + ["spin"] * (spun and flown < move["spin"] + 2)
            flown += 1
        emulator.advance(tuple(keys))
        state = observe(emulator)
        rows.append(dict(keys=keys, **state))
        since += 1
        if state["dead"] or state["health"] < health:
            break
        place = np.array(state["position"]) / 100
        standing = standing + 1 if state["grounded"] else 0
        if standing:
            best = min(best, float(np.linalg.norm(place - final)))
        if standing >= 3:
            for row, goal in reversed(goals):
                if np.linalg.norm(place - goal) < 1.5:
                    return row, 0., rows
            if flown is not None and flown > 4:
                k, since, flown = k + 1, 0, None
                if k == len(moves):
                    break
    return None, best, rows


def serve(index, args, found):
    rng = random.Random(1000 * args.seed + index)
    folder = args.output / f"w{index}"
    folder.mkdir(parents=True, exist_ok=True)
    time.sleep(2 * index)
    emulator, _, _ = open_dolphin("center", folder, index)
    try:
        policy = Defender(json.loads(args.model.read_text()))
        goals = [(row, policy.position[row]) for row in range(args.to[0], args.to[1]) if policy.grounded[row]]
        emulator.load_state(args.state.resolve())
        policy.reset(args.section)
        for _ in range(4000):
            state = observe(emulator)
            if state["dead"]:
                raise RuntimeError("The policy died before the stretch")
            keys = tuple(policy(state))
            if policy.index >= args.start and state["grounded"]:
                break
            emulator.advance(keys)
        emulator.release()
        base = (folder / "base.state").resolve()
        emulator.save_state(base)
        emulator.load_state(base)
        top, end, tries = [], time.time() + args.seconds, 0
        while time.time() < end:
            if top and rng.random() < 0.6:
                moves = [mutate(m, rng) for m in rng.choice(top)[1]]
            else:
                moves = [sample(rng) for _ in range(args.moves)]
            emulator.load_slot(9)
            row, best, rows = attempt(emulator, moves, goals, args.limit)
            tries += 1
            robust = 0
            for _ in range(args.checks if row is not None else 0):
                emulator.load_slot(9)
                robust += attempt(emulator, [shake(m, rng) for m in moves], goals, args.limit)[0] is not None
                tries += 1
            robust /= max(1, args.checks)
            top = sorted(top + [(best - robust, moves)], key=lambda t: t[0])[:8]
            if row is not None:
                found.put((index, row, len(rows), moves, rows, robust))
        found.put((index, None, tries, top[0][0], None, None))
    finally:
        emulator.close()


def splice(reference, start, row, rows):
    """The recording with rows[start:row] replaced, and how far later rows moved.

    The search met the turning platforms at any angle. The rest of the route needs the recorded
    ones, so the new rows get the angles that lead there.
    """
    new = [dict(r) for r in rows[:-1]]
    for k, r in enumerate(new):
        if reference[row].get("turning"):
            r["turning"] = [angle if angle is None else angle - (len(new) - k) for angle in reference[row]["turning"]]
    return reference[:start] + new + reference[row:], start + len(new) - row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("state", type=Path, help="Saved state at the start of a section")
    parser.add_argument("output", type=Path)
    parser.add_argument("--section", type=int, required=True)
    parser.add_argument("--start", type=int, required=True, help="Row at which the search begins")
    parser.add_argument("--to", type=int, nargs=2, required=True, help="Rows where the route may go on")
    parser.add_argument("--moves", type=int, default=3)
    parser.add_argument("--limit", type=int, default=220)
    parser.add_argument("--seconds", type=int, default=240)
    parser.add_argument("--checks", type=int, default=6, help="Varied repeats of every find")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    context = mp.get_context("spawn")
    found = context.Queue()
    processes = [context.Process(target=serve, args=(i, args, found)) for i in range(args.workers)]
    for process in processes:
        process.start()
    running, count = len(processes), 0
    while running and any(p.is_alive() for p in processes):
        try:
            index, row, length, moves, rows, robust = found.get(timeout=20)
        except Exception:
            continue
        if row is None:
            running -= 1
            print(json.dumps(dict(worker=index, tries=length, closest=moves)), flush=True)
            continue
        path = args.output / f"found_{count}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps(dict(found=count, row=row, steps=length, health=rows[-1]["health"], robust=robust,
                              moves=moves)), flush=True)
        count += 1


if __name__ == "__main__":
    main()
