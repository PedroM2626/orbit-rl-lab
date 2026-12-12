"""Measures go-to-coin policies on courses by one rule: take the nearest coin.

Each environment plays one episode. A coin not reached in time is skipped for the rest of the
episode; once the level's star appears it is the target. The episode ends on death, with the star
taken, with nothing left to aim for or at the level's time limit. Both
kinds of checkpoint run: ``procedural`` (`train_procedural_goto_rl.py`) and ``chaos``
(`train_chaos_goto_rl.py`, trained on one stage).

    python tools/eval_coin_courses.py --policy new=procedural:runs/<run>/last.pt \
        --policy old=chaos:runs/<goto>/last.pt --report runs/eval.json

``--suite generated`` holds courses from seeds no training uses (difficulty 0.2, 0.5, 0.8) and
``full`` the same with moving platforms and the star at the far end. The ``chaos`` kind of
policy knows nothing of stars and is only measured on coins.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from chaos_level_view import TurnedEnv, frame, view_level
import coin_courses as cc
import train_chaos_goto_rl as goto_rl
import train_chaos_spatial_rl as chaos
import train_procedural_goto_rl as procedural

HELD_OUT = 9_000_000  # training seeds are seed * 100000 + n
STAGES = {
    "chaos": ("levels/luigis_purple_coin_chaos_smg2_clones.json", "scenario_2"),
    "smg1": ("levels/luigis_purple_coins_original.json", "scenario_5"),
}


def write(path: Path, document: dict) -> str:
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def suite(name: str, work: Path, count: int, jitter: float):
    """`(name, level file, variant)` of the courses in a suite."""
    if name in STAGES:
        level, variant = STAGES[name]
        if jitter:
            document = json.loads((ROOT / level).read_text(encoding="utf-8-sig"))
            path = write(work / f"{name}_jitter.json", cc.jitter_physics(document, HELD_OUT, jitter))
            return [(name, path, variant)]
        return [(name, str(ROOT / level), variant)]
    out = []
    if name in ("generated", "full"):
        for difficulty in (0.2, 0.5, 0.8):
            for k in range(count):
                seed = HELD_OUT + int(difficulty * 10) * 100 + k
                level = cc.course(seed, difficulty, full=name == "full")
                if jitter:
                    level = cc.jitter_physics(level, seed, jitter)
                prefix = "" if name == "generated" else "full_"
                out.append((f"{name}_d{difficulty}_{k}",
                            write(work / f"{prefix}d{difficulty}_{k}.json", level), "main"))
        return out
    stage = name.removesuffix("_varied")  # chaos_varied: variations no training used
    level, variant = STAGES[stage]
    base = json.loads((ROOT / level).read_text(encoding="utf-8-sig"))
    for k in range(count):
        document = cc.vary(base, variant, HELD_OUT + k)
        if jitter:
            document = cc.jitter_physics(document, HELD_OUT + k, jitter)
        out.append((f"{name}_{k}", write(work / f"{stage}_varied_{k}.json", document), variant))
    return out


class ProceduralDriver:
    """A `train_procedural_goto_rl.py` checkpoint on one level."""

    def __init__(self, checkpoint, level, variant, episodes, work, device):
        self.agent = procedural.load_agent(checkpoint, device).eval()
        self.courses = procedural.Courses(1, episodes, work, device, seed=1000)
        self.courses.load(0, level, variant)
        self.coins = self.courses.coin_host[0, : self.courses.coin_count[0]]
        column = self.courses.star[0]
        self.star = self.courses.coin_host[0, column] if column >= 0 else None
        self.actions = self.agent.num_actions

    def positions(self):
        return self.courses.positions()

    def alive(self):
        return self.courses.alive[:, : len(self.coins)].cpu().numpy()

    def star_open(self):
        if self.star is None:
            return np.zeros(self.courses.n, bool)
        return self.courses.alive[:, len(self.coins)].cpu().numpy()

    def leg_limit(self, span):
        return self.courses.leg_limit(np.arange(self.courses.n), span)

    def grounded(self):
        return self.courses.raw[:, 12] > 0.5

    def logits(self, first, second, previous):
        vector, grid, _ = self.courses.observe(first, second, previous, need_distance=False)
        return self.agent(vector, procedural.unpack(procedural.pack(grid)))[0]

    def step(self, controls, active):
        return self.courses.step(controls, active)

    def close(self):
        self.courses.close()


class ChaosDriver:
    """A `train_chaos_goto_rl.py` checkpoint, which reads a top-down map of the whole level."""

    def __init__(self, checkpoint, level, variant, episodes, work, device):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        actions = saved["state_dict"]["actor.bias"].shape[0]
        self.agent = chaos.HybridSpatialEgocentricAgent(
            saved["vec_dim"], actions, grid_size=saved["grid_size"], in_channels=saved["in_channels"]
        ).to(device).eval()
        self.agent.load_state_dict(saved["state_dict"])
        self.actions = actions
        matrix = frame(level, variant)
        view = view_level(level, variant, matrix, Path(work) / "view.json")
        self.env = TurnedEnv(level, matrix, variant=variant, num_envs=episodes, seed=1000)
        self.env.reset(seed=1000)
        self.raw = self.env.observations
        self.tracker = chaos.DeviceSpatialMapTracker(
            view, variant, episodes, grid_size=saved["grid_size"], surface_channels=True, device=device)
        self.tracker.reset_all(self.raw)
        self.goto = goto_rl.Goto(self.env, self.tracker)
        self.coins = np.asarray(self.tracker.coin_pos, np.float32) * cc.FLIP.astype(np.float32)
        self.star = None

    def star_open(self):
        return np.zeros(len(self.raw), bool)

    def leg_limit(self, span):
        return np.minimum(np.maximum(procedural.LEG_DECISIONS, 45 + 2 * span), 200)

    def positions(self):
        return self.raw[:, 0:3] * np.float32(50.0) * cc.FLIP.astype(np.float32)

    def alive(self):
        return self.tracker.coin_alive.cpu().numpy()

    def grounded(self):
        return self.raw[:, 12] > 0.5

    def logits(self, first, second, previous):
        vector, grid, _ = self.goto.observe(self.raw, first, second, previous)
        return self.agent(vector, (grid * 200.0).to(torch.uint8).float() / 200.0)[0]

    def step(self, controls, active):
        self.raw, reward, term, trunc, _ = self.env.step(controls)
        self.tracker.record_substep(self.raw, active, reward)
        return reward, term, trunc

    def close(self):
        self.env.close()


DRIVERS = {"procedural": ProceduralDriver, "chaos": ChaosDriver}


def needed_coins(level: str, variant: str) -> int:
    """How many purple coins the level's star asks for."""
    document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
    goal = next(v for v in document["variants"] if v["id"] == variant).get("goal_star")
    for item in document["collectibles"]:
        if item["id"] == goal and item.get("requires", {}).get("purple_coins"):
            return item["requires"]["purple_coins"]
    return sum(c.get("kind") == "purple_coin" for c in document["collectibles"])


@torch.no_grad()
def evaluate(driver, needed: int, episodes: int, greedy: bool, seed: int) -> dict:
    torch.manual_seed(seed)
    firsts, holds = chaos.action_tables(driver.actions)
    coins, total = driver.coins, len(driver.coins)
    # The targets are the coins and, in the column after them, the star.
    targets = coins if driver.star is None else np.vstack([coins, driver.star[None]])
    won = np.zeros(episodes, bool)
    skipped = np.zeros((episodes, len(targets)), bool)
    done = np.zeros(episodes, bool)
    died = np.zeros(episodes, bool)
    taken = np.zeros((episodes, total), bool)
    seconds = np.zeros(episodes)
    first = np.full(episodes, -1)
    second = np.full(episodes, -1)
    legs = np.zeros(episodes, int)
    allowed = np.zeros(episodes, int)
    previous = np.zeros((episodes, 5), np.float32)
    reached_count = skipped_count = 0
    decision = 0

    def nearest(origins, open_coins):
        distance = np.linalg.norm(targets[None] - origins[:, None], axis=2)
        if driver.star is not None:
            distance[:, total] = -1.0  # the star first, once it is there
        distance[~open_coins] = np.inf
        return np.where(open_coins.any(1), distance.argmin(1), -1)

    def standing():
        alive = driver.alive()
        if driver.star is None:
            return alive
        return np.concatenate([alive, driver.star_open()[:, None]], 1)

    fresh = np.ones(episodes, bool)
    while not done.all() and decision < 20_000:
        open_coins = standing() & ~skipped
        position = driver.positions()
        stale = fresh | ((first >= 0) & ~open_coins[np.arange(episodes), np.maximum(first, 0)])
        if driver.star is not None:
            stale |= open_coins[:, total] & (first != total)
        if stale.any():
            first[stale] = nearest(position[stale], open_coins[stale])
            legs[stale] = 0
            span = np.linalg.norm(targets[np.maximum(first, 0)] - position, axis=1)
            allowed[stale] = driver.leg_limit(span)[stale]
        others = open_coins.copy()
        others[np.flatnonzero(first >= 0), first[first >= 0]] = False
        second = np.where(first >= 0, nearest(targets[np.maximum(first, 0)], others), -1)

        logits = driver.logits(first, second, previous)
        action = logits.argmax(1) if greedy else Categorical(logits=logits, validate_args=False).sample()
        chosen = action.cpu().numpy()
        for control in range(procedural.REPEAT):
            reward, term, trunc = driver.step((firsts if control == 0 else holds)[chosen], ~done)
            active = ~done
            seconds[active] += 1 / 30
            died |= active & term & (reward < 25.0)
            won |= active & (reward >= 25.0)
            taken[active] |= ~driver.alive()[active]
            done |= term | trunc
        previous = firsts[chosen].astype(np.float32)
        legs += 1
        decision += 1

        alive = standing()
        reached = ~done & (first >= 0) & ~alive[np.arange(episodes), np.maximum(first, 0)]
        late = ~done & ~reached & (first >= 0) & (legs >= allowed)
        skipped[np.flatnonzero(late), first[late]] = True
        reached_count += int(reached.sum())
        skipped_count += int(late.sum())
        done |= ~(alive & ~skipped).any(1)
        fresh = reached | late

    count = taken.sum(1)
    attempts = reached_count + skipped_count + int(died.sum())
    return {
        "coins": total, "needed": needed, "episodes": episodes,
        "mean_coins": round(float(count.mean()), 2), "mean_share": round(float(count.mean()) / total, 4),
        "best_coins": int(count.max()), "completions": int((count >= needed).sum()),  # legacy alias
        "quota_reached": int((count >= needed).sum()), "all_coins": int((count == total).sum()),
        "stars": None if driver.star is None else int(won.sum()),
        "coins_taken_by_any_episode": int(taken.any(0).sum()),
        "targets_reached_share": round(reached_count / max(attempts, 1), 4),
        "deaths": int(died.sum()), "skipped_targets": skipped_count,
        "mean_seconds": round(float(seconds.mean()), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, help="name=procedural|chaos:checkpoint")
    parser.add_argument("--suite", action="append", help="generated, full, chaos, smg1 or chaos_varied")
    parser.add_argument("--courses", type=int, default=4, help="courses per difficulty, or variations")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--physics-jitter", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work", type=Path, default=ROOT / "runs/eval_coin_courses")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    device = args.device
    levels = [(s, *item) for s in args.suite or ["generated", "chaos", "smg1"]
              for item in suite(s, args.work, args.courses, args.physics_jitter)]
    report = {"episodes_per_course": args.episodes, "actions": "greedy" if args.greedy else "sampled",
              "physics_jitter": args.physics_jitter, "seed": args.seed, "policies": {}}
    for spec in args.policy:
        name, rest = spec.split("=", 1)
        kind, checkpoint = rest.split(":", 1)
        courses = {}
        for group, level_name, level, variant in levels:
            (args.work / "driver").mkdir(exist_ok=True)
            driver = DRIVERS[kind](checkpoint, level, variant, args.episodes, args.work / "driver", device)
            result = evaluate(driver, needed_coins(level, variant), args.episodes, args.greedy, args.seed)
            driver.close()
            courses[level_name] = {"suite": group, **result}
            print(f"{name:12s} {level_name:20s} coins {result['mean_coins']:6.1f}/{result['coins']:<3d} "
                  f"best {result['best_coins']:3d}  reached {result['targets_reached_share']:.1%} "
                  f"quota {result['quota_reached']} stars {result['stars']}", flush=True)
        groups = {}
        for group in dict.fromkeys(item[0] for item in levels):
            rows = [r for r in courses.values() if r["suite"] == group]
            groups[group] = {key: round(float(np.mean([r[key] for r in rows])), 4)
                             for key in ("mean_share", "targets_reached_share", "completions", "quota_reached", "all_coins", "stars")
                             if all(r[key] is not None for r in rows)}
        report["policies"][name] = {"kind": kind, "checkpoint": checkpoint.replace("\\", "/"),
                                    "suites": groups, "courses": courses}
        print(name, json.dumps(groups), flush=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
