"""Chooses the order of the coins for the procedural go-to-coin agent by searching the simulator.

The same beam as `plan_chaos_completion.py` (a beam per number of coins taken, states ranked by
the time spent plus a charge for the walking left, the way back to the star once the coins the
star asks for are taken, every completion replayed from the start in a fresh environment), but
the agent that walks is the one of `train_procedural_goto_rl.py`: it sees the floor around it,
moving platforms where they are and the star as one more target. No route is given. Half of the
tries at a far target walk there by stops over the floor that is left (`chaos_waypoints.py`,
`--no-stops` to turn it off).

    python tools/plan_procedural_completion.py runs/procedural/full/last.pt --out runs/<plan>

`--level` and `--variant` point it at another level (SMG1's Purple Coins, for one).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from chaos_waypoints import Waypoints
import coin_courses as cc
import train_chaos_spatial_rl as chaos
import train_procedural_goto_rl as procedural
from plan_chaos_completion import State, goal, report, tour_lengths
from search_chaos_completion import full_path, save_json
from train_chaos_goto_rl import LEVEL, REPEAT, SEED, VARIANT

MAX_LEG = 200  # decisions: the most any leg gets


def floor_of(courses):
    """The one level's floor map and tiles, as `chaos_waypoints.Waypoints` reads them. Moving
    platforms are not in it."""
    side = procedural.MAP
    height = courses.height[0].reshape(side, side).cpu().numpy()
    tile = courses.tile[0].reshape(side, side).cpu().numpy()
    x, w = courses.origin[0].tolist()
    centres = []
    for number in range(int(tile.max()) + 1):
        rows, columns = np.nonzero(tile == number)
        centres.append((x + columns.mean() * cc.CELL, w + rows.mean() * cc.CELL) if len(rows) else (1e6, 1e6))
    reach = cc.CELL * (side - 1)
    return SimpleNamespace(device=courses.device, g=side, xmin=x, xmax=x + reach, zmin=w, zmax=w + reach,
                           perm_safe_static=~np.isnan(height) & (tile < 0),
                           lethal_static=np.zeros((side, side), bool), col_tile_centers=centres)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam", type=int, default=128, help="states expanded per coin count")
    parser.add_argument("--targets", type=int, default=16, help="next targets tried from each state")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--speed", type=float, default=8.0, help="meters per second assumed for the walking left")
    parser.add_argument("--time-limit", type=float, default=240.0)
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-stops", action="store_true", help="never walk to far targets by stops")
    args = parser.parse_args()
    if min(args.beam, args.targets) < 1 or min(args.temperature, args.speed) <= 0:
        parser.error("beam, targets, temperature and speed must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    level = args.out / "plan_level.json"  # disc-derived: stays under runs/
    chaos.raise_time_limit(args.level, args.variant, args.time_limit, level)
    beam, k = args.beam, args.targets
    n = beam * k
    agent = procedural.load_agent(args.checkpoint, args.device).eval()
    num_actions = agent.num_actions
    firsts, holds = chaos.action_tables(num_actions)
    courses = procedural.Courses(1, n, args.out / "work", args.device, seed=SEED)
    courses.load(0, level, args.variant)
    device = courses.device
    total = int(courses.coin_count[0])
    star_index = int(courses.star[0])
    if star_index != total:
        raise SystemExit("the level has no star among its targets")
    needed, limit = goal(args.level, args.variant, total)
    print(f"{total} coins, the star asks for {needed} within {limit / 30:.0f} s; "
          f"{courses.mover_count[0]} moving platforms", flush=True)
    coins = courses.coin_host[0, :total]
    star = courses.coin_host[0, star_index]
    targets_at = courses.coin_host[0]  # coins, then the star
    points = torch.as_tensor(courses.coin_host[0, : total + 1], device=device)
    spans = torch.cdist(points, points)
    between = np.linalg.norm(coins[None] - coins[:, None], axis=2)
    rows = np.arange(n)

    def observe(first, second, previous, stops):
        vector, grid, _ = courses.observe(first, second, previous, stops, need_distance=False)
        return vector, procedural.unpack(procedural.pack(grid))

    navigator = None if args.no_stops else Waypoints(floor_of(courses), coins)

    courses.restart(np.ones(n, bool))
    start = State()
    start.snapshot, start.row = courses.save_row(0)
    start.controls, start.previous, start.path, start.score = 0, np.zeros(5, np.float32), None, 0.0
    start.mask, start.position, start.key = np.ones(total, bool), courses.positions()[0], None
    # Beams by coin count; levels past `needed` are the legs back to the star.
    beams: dict[int, dict] = {0: {None: start}}
    best_success, best_coins, began = None, 0, time.perf_counter()
    while beams:
        level_index = min(beams)
        pool = sorted(beams.pop(level_index).values(), key=lambda s: -s.score)
        # Keep the best, but not many that stand on the same spot or have the same coins left.
        chosen, spots, sets = [], {}, {}
        for state in pool:
            spot = tuple(np.floor(state.position[[0, 2]] / 6.0).astype(int))
            left_set = state.mask.tobytes()
            if spots.get(spot, 0) < max(beam // 8, 1) and sets.get(left_set, 0) < 4:
                chosen.append(state)
                spots[spot] = spots.get(spot, 0) + 1
                sets[left_set] = sets.get(left_set, 0) + 1
            if len(chosen) == beam:
                break
        # With fewer states than the beam holds, each is tried again.
        chosen = [chosen[i % len(chosen)] for i in range(beam)]
        returning = level_index >= needed

        first = np.full(n, -1)
        second = np.full(n, -1)
        controls = np.zeros(n, int)
        previous = np.zeros((n, 5), np.float32)
        for b, state in enumerate(chosen):
            members = slice(b * k, (b + 1) * k)
            courses.load_rows(members, (state.snapshot, state.row))
            controls[members], previous[members] = state.controls, state.previous
            distance = np.linalg.norm((coins - state.position) * np.array([1.0, 2.0, 1.0]), axis=1)
            if returning:
                # The star itself, and coin spots on the way as stepping stones.
                near = np.argsort(distance + np.linalg.norm(coins - star, axis=1))
                near = [c for c in near if distance[c] > 3.0][: k - 3]
                targets = [star_index] * 3 + near
            else:
                order = [c for c in np.argsort(distance) if state.mask[c]]
                close, rest = order[: k - 5], order[k - 5:]
                others = list(rng.choice(rest, min(len(rest), 5), replace=False)) if rest else []
                targets = close + others
                targets = (targets * (k // max(len(targets), 1) + 1))[:k]
            for offset, target in enumerate(targets[:k]):
                env_id = b * k + offset
                first[env_id] = target
                if target == star_index:
                    continue
                alive = state.mask.copy()
                alive[target] = False
                second[env_id] = np.where(alive, between[target], np.inf).argmin() if alive.any() else star_index
        done = first < 0
        start_positions = courses.positions()
        span = np.linalg.norm(targets_at[np.maximum(first, 0)] - start_positions, axis=1)
        limits = np.minimum(courses.leg_limit(rows, span), MAX_LEG)
        if navigator is not None:
            if returning or needed - level_index <= 20:  # ways round take longer than the span says
                limits = np.minimum(limits * 2, MAX_LEG)
            goals = torch.as_tensor(targets_at[np.maximum(first, 0)], device=device)
            cost = navigator.field(goals, navigator.open_nodes(courses.triggered))
            # Half of the tries at a target over 20 m away walk there by stops.
            guided = (span > 20.0) & (rows % 2 == 0)
        history = np.zeros((n, MAX_LEG * 2), np.int16)
        arrived = np.zeros(n, bool)
        for decision in range(int(limits.max())):
            stops = None
            if navigator is not None:
                here_now = torch.as_tensor(courses.positions(), device=device)
                spots_to, stopping = navigator.next(here_now, goals, cost)
                stops = np.where((stopping.cpu().numpy() & guided)[:, None], spots_to.cpu().numpy(), np.nan)
            vector, grid = observe(first, second, previous, stops)
            with torch.no_grad():
                logits = agent(vector, grid)[0] / args.temperature
                action = torch.distributions.Categorical(logits=logits, validate_args=False).sample().cpu().numpy()
            history[:, decision] = action
            for control in range(REPEAT):
                active = ~done
                reward, term, trunc = courses.step((firsts if control == 0 else holds)[action], active)
                controls += active
                for i in np.flatnonzero(active & (reward >= 25.0)):
                    if best_success is None or controls[i] < best_success:
                        candidate = int(controls[i])
                        decisions = full_path(chosen[i // k].path) + [int(a) for a in history[i, : decision + 1]]
                        if report(args.out, args.level, decisions, num_actions, candidate, args.variant, needed, limit):
                            best_success = candidate
                done |= term | trunc
            done |= decision + 1 >= limits
            previous = firsts[action].astype(np.float32)

            alive_now = courses.alive[:, :total]
            position = courses.positions()
            if returning:
                aim = targets_at[np.maximum(first, 0)]
                here = ~done & (first != star_index) & (np.linalg.norm(aim - position, axis=1) <= 1.8)
            else:
                taken = ~alive_now.cpu().numpy()[rows, np.maximum(first, 0)]
                here = ~done & taken
            here &= ~arrived
            if here.any():
                arrived |= here
                index = np.flatnonzero(here)
                alive_here = alive_now[torch.as_tensor(index, device=device)]
                places = torch.as_tensor(position[index], device=device)
                wanted = None if needed == total else (needed - (total - alive_here.sum(1))).clamp(min=0)
                left = tour_lengths(places, alive_here.clone(), points, spans, wanted).cpu().numpy()
                masks = alive_here.cpu().numpy()
                for j, i in enumerate(index):
                    level_to = level_index + 1 if returning else min(needed, total - int(masks[j].sum()))
                    if level_to <= level_index:
                        continue
                    score = -float(controls[i]) / 30.0 - float(left[j]) / args.speed
                    key = (masks[j].tobytes(), tuple(np.floor(position[i] / 3.0).astype(int)))
                    bucket = beams.setdefault(level_to, {})
                    old = bucket.get(key)
                    if old is not None and old.score >= score:
                        continue
                    # A bucket far over the beam only takes states better than its worst.
                    if old is None and len(bucket) >= 4 * beam:
                        worst = min(bucket, key=lambda x: bucket[x].score)
                        if bucket[worst].score >= score:
                            continue
                        del bucket[worst]
                    state = State()
                    state.snapshot, state.row = courses.save_row(int(i))
                    state.controls, state.previous = int(controls[i]), previous[i].copy()
                    state.path = (chosen[i // k].path, history[i, : decision + 1].copy())
                    state.score, state.mask, state.position, state.key = score, masks[j], position[i].copy(), key
                    bucket[key] = state
                done |= here
            if done.all():
                break

        reached_levels = [c for c in beams if c > level_index]
        if reached_levels:
            top = max(reached_levels)
            best_coins = max(best_coins, min(top, needed))
            leader = max(beams[top].values(), key=lambda s: s.score)
            if level_index % 5 == 0 or returning:
                low = min(reached_levels)
                soonest = min(s.controls for s in beams[low].values())
                print(f"[{(time.perf_counter() - began) / 60:5.1f} min] from {level_index:3d}: "
                      f"{len(beams[low]):5d} states at {low}, soonest {soonest / 30:6.1f} s | furthest {top} "
                      f"at {leader.controls / 30:.1f} s", flush=True)
            save_json(args.out / "best_path.json", {
                "coins": min(top, needed), "controls": leader.controls, "seed": SEED,
                "num_actions": num_actions, "decisions": full_path(leader.path),
            })
        if returning and (level_index >= needed + 40 or best_success is not None and best_success <= limit):
            break
    courses.close()
    print(f"Most coins {best_coins}. " + (
        f"Star in {best_success / 30:.1f} s." if best_success is not None else "No star."), flush=True)
    return 0 if best_success is not None and best_success <= limit else 1


if __name__ == "__main__":
    sys.exit(main())
