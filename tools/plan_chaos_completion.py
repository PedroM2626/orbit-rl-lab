"""Chooses the order of the coins for the go-to-coin policy by searching the simulator.

A beam per number of coins taken: its best states each try several next targets (the
nearest coins and a few others), the policy of `train_chaos_goto_rl.py` walks there, and
the states that arrive join the beam of their new coin count. States are ranked by the
time spent plus a charge for coins left alone. With all coins taken, the same walk leads
back to the star, through emptied coin spots if needed. No route is given. A completion is
replayed from the start in a fresh environment before it counts.

    python tools/plan_chaos_completion.py runs/<goto>/last.pt --out runs/<plan>

`--level` and `--variant` point it at another level; one with another gravity is shown to
the policy and the map turned to the chaos frame (`chaos_level_view.py`).
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
import train_chaos_spatial_rl as chaos
from chaos_level_view import TurnedEnv, frame, view_level
from chaos_waypoints import Waypoints
from train_chaos_goto_rl import LEG_DECISIONS, LEVEL, REPEAT, SEED, VARIANT, Goto
from search_chaos_completion import full_path, save_json

LIMIT = 3600  # controls in the level's own 120 s


class State:
    __slots__ = ("snapshot", "row", "controls", "previous", "path", "score", "key", "mask", "position")


def goal(level: str, variant: str, coins: int) -> tuple[int, int]:
    """Coins the level's star asks for, and the level's own limit in controls."""
    document = json.loads(Path(level).read_text(encoding="utf-8"))
    entry = next(v for v in document["variants"] if v["id"] == variant)
    star = next(c for c in document["collectibles"] if c.get("id") == entry.get("goal_star"))
    return (star.get("requires", {}).get("purple_coins", coins),
            entry.get("max_steps", document.get("max_steps")))


def tour_lengths(positions, alive, points, between, wanted=None):
    """Meters of the minimum spanning tree over Mario, the coins left and the star: how much
    walking a state still has ahead, roughly. `positions` (m, 3), `alive` (m, coins)."""
    # The star is always one of them, except when only some of the coins are wanted
    # (`wanted`, per state): then the tree is that many coins grown from Mario.
    nodes = torch.cat([alive, torch.full_like(alive[:, :1], wanted is None)], 1)
    rows = torch.arange(len(alive), device=alive.device)
    best = torch.cdist(positions, points).masked_fill(~nodes, float("inf"))
    total = torch.zeros(len(alive), device=alive.device)
    for grown in range(int(nodes.sum(1).max() if wanted is None else wanted.max())):
        value, j = best.min(1)
        found = torch.isfinite(value)
        if wanted is not None:
            found &= grown < wanted
        total += torch.where(found, value, 0.0)
        nodes[rows[found], j[found]] = False
        best = torch.minimum(best, between[j]).masked_fill(~nodes, float("inf"))
    if wanted is not None:  # nothing left to take: the way to the star
        total += torch.where(wanted <= 0, (positions - points[-1]).norm(dim=1), 0.0)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--beam", type=int, default=256, help="states expanded per coin count")
    parser.add_argument("--targets", type=int, default=16, help="next targets tried from each state")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--speed", type=float, default=8.0, help="meters per second assumed for the walking left")
    parser.add_argument("--time-limit", type=float, default=240.0)
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-path", type=Path, action="append", default=[], help="start from saved paths")
    parser.add_argument("--from-coins", type=int, default=0, help="cut each --from-path where it has this many coins")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    level = str(args.out / "plan_level.json")  # disc-derived: stays under runs/
    chaos.raise_time_limit(args.level, args.variant, args.time_limit, Path(level))
    matrix = frame(args.level, args.variant)
    view = view_level(args.level, args.variant, matrix, args.out / "view_level.json")
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    num_actions = checkpoint["state_dict"]["actor.bias"].shape[0]
    agent = chaos.HybridSpatialEgocentricAgent(
        checkpoint["vec_dim"], num_actions,
        grid_size=checkpoint["grid_size"], in_channels=checkpoint["in_channels"],
    ).cuda().eval()
    agent.load_state_dict(checkpoint["state_dict"])
    firsts, holds = chaos.action_tables(num_actions)

    beam, k = args.beam, args.targets
    n = beam * k
    env = TurnedEnv(level, matrix, variant=args.variant, num_envs=n, seed=SEED)
    env.reset(seed=SEED)
    tracker = chaos.DeviceSpatialMapTracker(
        view, args.variant, n, grid_size=checkpoint["grid_size"], surface_channels=True
    )
    tracker.reset_all(env.observations)
    goto = Goto(env, tracker)
    coins = goto.coins
    total = len(coins)
    needed, limit = goal(args.level, args.variant, total)
    print(f"{total} coins, the star asks for {needed} within {limit / 30:.0f} s", flush=True)
    star = np.asarray(tracker.star_pos, np.float32)
    # One more "coin" at the star, to walk to once all are taken.
    star_index = total
    goto.coins = np.vstack([coins, star[None]])
    device = tracker.device
    tracker.coins = torch.cat([tracker.coins, torch.as_tensor(star[None], device=device)])
    tracker.coin_cell = torch.cat([tracker.coin_cell, torch.tensor(
        [tracker.star_gz * tracker.g + tracker.star_gx], device=device)])
    tracker.coin_alive = torch.ones((n, total + 1), dtype=torch.bool, device=device)

    navigator = Waypoints(tracker, coins)
    between = np.linalg.norm(coins[None] - coins[:, None], axis=2)
    points = tracker.coins.clone()  # the coins and the star
    spans = torch.cdist(points, points)

    start = State()
    start.snapshot, start.row, start.controls = env.snapshot(0), tracker.save_row(0), 0
    start.previous, start.path, start.score = np.zeros(5, np.float32), None, 0.0
    start.mask, start.position = np.ones(total, bool), env.observations[0, 0:3] * 50.0
    start.key = None
    # Beams by coin count; 100 + i is the i-th leg back to the star.
    beams: dict[int, dict] = {0: {None: start}}
    best_success, best_coins, began = None, 0, time.perf_counter()
    if args.from_path:
        beams = {}
        for number, path in enumerate(args.from_path):
            decisions = json.loads(path.read_text(encoding="utf-8"))["decisions"]
            env.restore(start.snapshot)
            tracker.reset_all(env.observations)
            taken = 0
            for used, a in enumerate(decisions, 1):
                for control in range(REPEAT):
                    raw, native, *_ = env.step(np.repeat((firsts if control == 0 else holds)[[a]], n, 0))
                    tracker.record_substep(raw, np.ones(n, bool), native)
                    taken = total - int(tracker.coin_alive[0, :total].sum())
                if taken >= args.from_coins and raw[0, 12] > 0.5:
                    break
            state = State()
            state.snapshot, state.row, state.controls = env.snapshot(0), tracker.save_row(0), used * REPEAT
            state.previous = firsts[decisions[used - 1]].astype(np.float32)
            state.path = (None, np.array(decisions[:used], np.int16))
            state.mask = tracker.coin_alive[0, :total].cpu().numpy()
            state.position, state.score, state.key = raw[0, 0:3] * 50.0, -used * REPEAT / 30.0, number
            beams.setdefault(min(taken, needed), {})[number] = state
            print(f"from {path}: {taken} coins at {used * REPEAT / 30:.1f} s", flush=True)
    level_index = 0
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
        # With fewer states than the beam holds, each is tried again: more samples where
        # they die the most.
        chosen = [chosen[i % len(chosen)] for i in range(beam)]
        returning = level_index >= needed

        first = np.full(n, -1)
        second = np.full(n, -1)
        controls = np.zeros(n, int)
        previous = np.zeros((n, 5), np.float32)
        mask = np.zeros(n, bool)
        for b, state in enumerate(chosen):
            members = slice(b * k, (b + 1) * k)
            mask[:] = False
            mask[members] = True
            env.restore(state.snapshot, mask)
            for name, row in zip(tracker.ROW_STATE, state.row):
                getattr(tracker, name)[members] = row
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
                if alive.any():
                    second[env_id] = np.where(alive, between[target], np.inf).argmin()
                else:
                    second[env_id] = star_index
        used = first >= 0
        done = ~used
        raw = env.observations
        history = np.zeros((n, LEG_DECISIONS * 2), np.int16)
        arrived = np.zeros(n, bool)
        # Far targets are walked to by stops over the floor that is left.
        goals = torch.as_tensor(goto.coins[np.maximum(first, 0)], device=device)
        cost = navigator.field(goals, navigator.open_nodes(tracker.col_triggered_step))
        # Half of the tries at a target over 20 m away walk there by stops.
        guided = (np.linalg.norm(goto.coins[np.maximum(first, 0)] - raw[:, 0:3] * 50.0, axis=1) > 20.0) & (np.arange(n) % 2 == 0)
        for decision in range(LEG_DECISIONS * (2 if returning or needed - level_index <= 20 else 1)):
            spots, stopping = navigator.next(torch.as_tensor(raw[:, 0:3] * 50.0, device=device), goals, cost)
            stops = np.where((stopping.cpu().numpy() & guided)[:, None], spots.cpu().numpy(), np.nan)
            vector, grid, _ = goto.observe(raw, first, second, previous, stops)
            with torch.no_grad():
                logits = agent(vector, grid)[0] / args.temperature
                action = torch.distributions.Categorical(logits=logits, validate_args=False).sample().cpu().numpy()
            history[:, decision] = action
            for control in range(REPEAT):
                raw, native, term, trunc, _ = env.step((firsts if control == 0 else holds)[action])
                active = ~done
                controls += active
                tracker.record_substep(raw, active, native)
                won = active & (native >= 25.0)
                for i in np.flatnonzero(won):
                    if best_success is None or controls[i] < best_success:
                        candidate = int(controls[i])
                        decisions = full_path(chosen[i // k].path) + [int(a) for a in history[i, : decision + 1]]
                        if report(args.out, args.level, decisions, num_actions, candidate, args.variant, needed, limit):
                            best_success = candidate
                done |= term | trunc
            previous = firsts[action].astype(np.float32)

            alive_now = tracker.coin_alive[:, :total]
            if returning:
                position = raw[:, 0:3] * 50.0
                aim = goto.coins[np.maximum(first, 0)]
                here = ~done & (first != star_index) & (np.linalg.norm(aim - position, axis=1) <= 1.8)
            else:
                taken = ~alive_now.cpu().numpy()[np.arange(n), np.maximum(first, 0)]
                here = ~done & taken
            here &= ~arrived
            if here.any():
                arrived |= here
                index = np.flatnonzero(here)
                alive_here = alive_now[torch.as_tensor(index, device="cuda")]
                places = torch.as_tensor(raw[index, 0:3] * 50.0, device="cuda")
                wanted = None if needed == total else (needed - (total - alive_here.sum(1))).clamp(min=0)
                left = tour_lengths(places, alive_here.clone(), points, spans, wanted).cpu().numpy()
                masks = alive_here.cpu().numpy()
                for j, i in enumerate(index):
                    position = raw[i, 0:3] * 50.0
                    level_to = level_index + 1 if returning else min(needed, total - int(masks[j].sum()))
                    if level_to <= level_index:
                        continue
                    score = -float(controls[i]) / 30.0 - float(left[j]) / args.speed
                    key = (masks[j].tobytes(), tuple(np.floor(position / 3.0).astype(int)))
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
                    state.snapshot, state.row = env.snapshot(int(i)), tracker.save_row(int(i))
                    state.controls, state.previous = int(controls[i]), previous[i].copy()
                    state.path = (chosen[i // k].path, history[i, : decision + 1].copy())
                    state.score, state.mask, state.position, state.key = score, masks[j], position, key
                    bucket[key] = state
                done |= here
            if done.all():
                break

        reached_levels = [c for c in beams if c > level_index]
        if reached_levels:
            top = max(reached_levels)
            if min(top, needed) > best_coins:
                best_coins = min(top, needed)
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
    env.close()
    print(f"Most coins {best_coins}. " + (
        f"Star in {best_success / 30:.1f} s." if best_success is not None else "No star."), flush=True)
    return 0 if best_success is not None and best_success <= limit else 1


def report(out, level, decisions, num_actions, controls, variant=VARIANT, needed=100, limit=LIMIT):
    """Replays the decisions from the start in a fresh environment and writes what happened."""
    firsts, holds = chaos.action_tables(num_actions)
    with BatchEnv(level, variant=variant, num_envs=1, seed=SEED) as env:
        env.reset(seed=SEED)
        steps = 0
        ended = False
        for decision in decisions:
            for control in range(REPEAT):
                _, _, term, trunc, _ = env.step((firsts if control == 0 else holds)[[decision]])
                steps += 1
                if term[0] or trunc[0]:
                    ended = True
                    break
            if ended:
                break
        state = env.state(0)
    coins = state["purple_coins"]
    verified = bool(ended and state["success"] and state["terminated"] and not state["truncated"]
                    and coins >= needed and steps == controls and steps <= limit)
    # Preserve a verified record if a later, apparently faster candidate fails.
    save_json(out / ("completion.json" if verified else "rejected_replay.json"), {
        "verified": verified, "controls": steps, "candidate_controls": controls, "seconds": round(steps / 30, 2),
        "within_limit": steps <= limit, "limit_seconds": limit / 30, "damage_taken": 8 - state["health"],
        "replay_coins": coins, "seed": SEED, "num_actions": num_actions, "decisions": decisions,
    })
    print(f"Replay in {steps / 30:.1f} s verified={verified} coins={coins}", flush=True)
    return verified


if __name__ == "__main__":
    sys.exit(main())
