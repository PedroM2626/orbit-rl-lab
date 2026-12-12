"""Search a Sunshine secret course for higher footholds, with no policy and no training.  A diagnosis only.

It starts from the cells of a run's saved `archive.json`, restores one of them, presses random buttons for two
seconds, and keeps every new place reached as another start.  `--jump tap` releases the jump button after one
control, as the trainer's actions do; `--jump held` keeps it down for as long as the same action is repeated.
Finding a place proves the simulator allows it.  Not finding it proves nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for part in ("python", "examples", "tools"):
    sys.path.insert(0, str(ROOT / part))

from mario_rl import BatchEnv  # noqa: E402
import train_sunshine_secret_pure_rl as T  # noqa: E402
from train_ppo_explore import DEFAULT_REWARD, SUCCESS_REWARD, Archive, derived_level, goal_position  # noqa: E402

# Action indices of `T.build_actions`, by direction (None, then the eight of `T.DIRS`).
PLAIN = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
JUMP = np.array([18, 9, 10, 11, 12, 13, 14, 15, 16])  # no standing jump in the set: crouch+jump stands in
CROUCH_JUMP = np.array([18, 19, 20, 21, 22, 23, 24, 25, 26])
DIVE = np.array([35, 27, 28, 29, 30, 31, 32, 33, 34])
CROUCH = 17


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="run directory with archive.json")
    p.add_argument("--level", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jump", choices=("tap", "held"), required=True)
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--cell", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    document = json.loads((args.run / "archive.json").read_text())
    if args.num_envs < 16 or args.num_envs % 16:
        p.error("--num-envs must be a positive multiple of 16")
    repeat = document["repeat"]
    # Keep old tap indices intact even when the new search tries held jumps.
    talk = document["actions"] in (37, 54)
    expanded = document["actions"] in (53, 54) or args.jump == "held"
    T.ACTIONS, T.HOLD = T.action_tables(talk, document.get("crouch_tap", False), expanded)
    T.AIR_CROUCH_MASK = document.get("air_crouch_mask", False)
    translate = np.arange(len(T.ACTIONS))
    if args.jump == "held":
        jumps = np.flatnonzero(T.ACTIONS[:36, 2])
        translate[jumps] = np.arange(len(T.ACTIONS) - len(jumps), len(T.ACTIONS))
    contract = {"actions": len(T.ACTIONS), "crouch_tap": document.get("crouch_tap", False),
                "air_crouch_mask": T.AIR_CROUCH_MASK}
    level, variant = derived_level(args.level, document["variant"], {**DEFAULT_REWARD, "idle_steps": 0}, args.out)
    goal = goal_position(level, variant)
    n, group = args.num_envs, 16
    env = BatchEnv(level, variant=variant, num_envs=n, seed=0)
    env.reset(seed=0)
    restored = Archive(rng)
    lineage_of = T.restore_archive(env, restored, document["cells"], goal, repeat, document["cell_size"])
    if not lineage_of:
        raise ValueError("no archived state replayed at its recorded position")

    index, snapshots, lineages = {}, [], []
    height, close, chosen, ground = [], [], [], []
    for key, entry in restored.cells.items():
        env.restore(entry["snapshot"], np.arange(n) == 0)
        position = env.observations[0, :3] * 50.0
        index[(*np.floor(position / args.cell).astype(int).tolist(), True)] = len(snapshots)
        snapshots.append(entry["snapshot"])
        lineages.append(lineage_of[key])
        height.append(float(position[1]))
        close.append(float(np.linalg.norm(position - goal)))
        chosen.append(0)
        ground.append(True)
    start = {"cells": len(snapshots), "highest_standing_m": round(max(height), 1), "closest_m": round(min(close), 1)}
    best_height, best_close, solved, history = max(height), min(close), 0, []
    floor = min(height) - 2.0  # airborne states below this are falls into a pit
    print(f"[start] {start}", flush=True)

    iterations, last_report = 0, 0.0
    while time.perf_counter() - t0 < args.minutes * 60:
        iterations += 1
        y, d, c = np.array(height), np.array(close), np.array(chosen, np.float64)
        high = y.argsort().argsort() / max(len(y) - 1, 1)
        near = (-d).argsort().argsort() / max(len(d) - 1, 1)
        weight = (1.0 / np.sqrt(1 + c)) * np.where(ground, 1.0, 0.2) * (1.0 + 20 * high ** 8 + 10 * near ** 8)
        picks = rng.choice(len(snapshots), size=n // group, p=weight / weight.sum())
        env.reset(seed=0)
        for g, pick in enumerate(picks):
            mask = np.zeros(n, bool)
            mask[g * group:(g + 1) * group] = True
            env.restore(snapshots[pick], mask)
            chosen[pick] += 1
        origin = np.repeat(picks, group)

        alive = np.ones(n, bool)
        direction = rng.integers(0, 9, n)
        jumping = rng.random(n) < 0.5
        done_actions = []
        for _ in range(30):
            direction = np.where(rng.random(n) < 0.08, rng.integers(0, 9, n), direction)
            jumping = np.where(jumping, rng.random(n) > 0.12, rng.random(n) < 0.3)  # held ~8, released ~3 decisions
            kind = rng.random(n)
            action = np.where(jumping, JUMP[direction], PLAIN[direction])
            action = np.where(jumping & (kind < 0.05), CROUCH_JUMP[direction], action)
            action = np.where(kind > 0.96, DIVE[direction], action)
            action = np.where((kind > 0.93) & (kind <= 0.96), CROUCH, action)
            action = translate[action]
            reward, term, trunc = T.step_decision(env, action, repeat)
            done_actions.append(action)
            won = alive & (term | trunc) & (reward > SUCCESS_REWARD)
            for i in np.flatnonzero(won):
                if not solved:
                    (args.out / "solution.json").write_text(json.dumps(
                        {**contract, "jump": args.jump, "repeat": repeat, "variant": document["variant"],
                         "decisions": [int(a) for a in lineages[origin[i]] + [row[i] for row in done_actions]]}))
                    print(f"[shine] reached after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
                solved += 1
            alive &= ~(term | trunc)
            position = env.observations[:, :3] * 50.0
            grounded = env.observations[:, 12] > 0.5
            size = np.where(grounded, args.cell, 2 * args.cell)  # mid-air places are kept more coarsely
            keys = np.floor(position / size[:, None]).astype(int).tolist()
            distance = np.linalg.norm(position - goal, axis=1)
            valid = alive & (env.observations[:, 63] <= 0) & (env.observations[:, 13] > 0)
            valid &= grounded | (position[:, 1] >= floor)
            if (valid & grounded).any():
                best_height = max(best_height, float(position[valid & grounded, 1].max()))
            if valid.any():
                best_close = min(best_close, float(distance[valid].min()))
            for i in np.flatnonzero(valid):
                key = (*keys[i], bool(grounded[i]))
                if key not in index:
                    index[key] = len(snapshots)
                    snapshots.append(env.snapshot(int(i)))
                    lineages.append(lineages[origin[i]] + [row[i] for row in done_actions])
                    height.append(float(position[i, 1]))
                    close.append(float(distance[i]))
                    chosen.append(0)
                    ground.append(bool(grounded[i]))

        minutes = (time.perf_counter() - t0) / 60
        if minutes - last_report >= 0.5 or minutes >= args.minutes:
            last_report = minutes
            row = {"minutes": round(minutes, 1), "iterations": iterations, "places": len(snapshots),
                   "highest_standing_m": round(best_height, 1), "closest_m": round(best_close, 1), "shines": solved}
            history.append(row)
            print(row, flush=True)
            top = max((k for k in range(len(height)) if ground[k]), key=lambda k: height[k])
            (args.out / "result.json").write_text(json.dumps(
                {**contract, "jump": args.jump, "level": args.level.name, "goal": [round(float(v), 1) for v in goal],
                 "start": start, "history": history, "highest_lineage": [int(a) for a in lineages[top]]}))


if __name__ == "__main__":
    main()
