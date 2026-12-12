"""The last stretch: from a path that has every purple coin, find the way to the star.

Replays the path, then restarts groups of environments from states near it and tries the
go-to-coin policy aimed at the star (directly or by stops over the floor), random runs into
jumps and held random actions. States that stand closer or sooner are kept. A completion is
replayed from the start in a fresh environment before it counts.

    python tools/finish_chaos_completion.py runs/<goto>/last.pt runs/<plan>/best_path.json --out runs/<finish>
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
from chaos_waypoints import Waypoints
from plan_chaos_completion import LIMIT, report
from search_chaos_completion import Macros
from train_chaos_goto_rl import LEVEL, REPEAT, SEED, VARIANT, Goto


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    level = str(args.out / "finish_level.json")  # disc-derived: stays under runs/
    chaos.raise_time_limit(LEVEL, VARIANT, 240.0, Path(level))
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    num_actions = checkpoint["state_dict"]["actor.bias"].shape[0]
    agent = chaos.HybridSpatialEgocentricAgent(
        checkpoint["vec_dim"], num_actions,
        grid_size=checkpoint["grid_size"], in_channels=checkpoint["in_channels"],
    ).cuda().eval()
    agent.load_state_dict(checkpoint["state_dict"])
    firsts, holds = chaos.action_tables(num_actions)
    decisions = json.loads(args.path.read_text(encoding="utf-8"))["decisions"]

    n, group = args.envs, 64
    env = BatchEnv(level, variant=VARIANT, num_envs=n, seed=SEED)
    env.reset(seed=SEED)
    tracker = chaos.DeviceSpatialMapTracker(
        LEVEL, VARIANT, n, grid_size=checkpoint["grid_size"], surface_channels=True
    )
    tracker.reset_all(env.observations)
    goto = Goto(env, tracker)
    coins = goto.coins
    total = len(coins)
    star = np.asarray(tracker.star_pos, np.float32)
    device = tracker.device
    goto.coins = np.vstack([coins, star[None]])
    tracker.coins = torch.cat([tracker.coins, torch.as_tensor(star[None], device=device)])
    tracker.coin_cell = torch.cat([tracker.coin_cell, torch.tensor(
        [tracker.star_gz * tracker.g + tracker.star_gx], device=device)])
    tracker.coin_alive = torch.ones((n, total + 1), dtype=torch.bool, device=device)
    navigator = Waypoints(tracker, coins)
    macros = Macros(n, num_actions, rng)

    # Replay, keeping states from the moment all coins are taken (and a few just before).
    pool: dict = {}

    def keep(key, i, controls, previous, history, position):
        old = pool.get(key)
        if old is None or controls < old["controls"]:
            pool[key] = {
                "snapshot": env.snapshot(i), "row": tracker.save_row(i), "controls": controls,
                "previous": previous.copy(), "history": history,
                "away": float(np.linalg.norm(position - star)), "chosen": 0,
            }

    raw = env.observations
    for used, action in enumerate(decisions, 1):
        for control in range(REPEAT):
            raw, native, *_ = env.step(np.repeat((firsts if control == 0 else holds)[[action]], n, 0))
            tracker.record_substep(raw, np.ones(n, bool), native)
        left = int(tracker.coin_alive[0, :total].sum())
        if left == 0 or used > len(decisions) - 8:
            keep(("path", used), 0, used * REPEAT, firsts[action].astype(np.float32),
                 list(decisions[:used]), raw[0, 0:3] * 50.0)
    print(f"{total - left} coins at {len(decisions) * REPEAT / 30:.1f} s, "
          f"{np.linalg.norm(raw[0, 0:3] * 50.0 - star):.1f} m from the star, {len(pool)} states", flush=True)

    groups = n // group
    began, best = time.perf_counter(), None
    rounds = 0
    while time.perf_counter() - began < args.minutes * 60:
        keys = list(pool)
        # Near the star, early and seldom tried.
        cost = np.array([pool[k]["away"] / 4.0 + pool[k]["controls"] / 90.0 for k in keys])
        weight = np.exp(-(cost - cost.min()) / 4.0) / np.sqrt(1.0 + np.array([pool[k]["chosen"] for k in keys]))
        picked = rng.choice(len(keys), size=groups, p=weight / weight.sum())
        parents, controls = [None] * n, np.zeros(n, int)
        previous = np.zeros((n, 5), np.float32)
        mask = np.zeros(n, bool)
        for g, index in enumerate(picked):
            entry = pool[keys[index]]
            entry["chosen"] += 1
            members = slice(g * group, (g + 1) * group)
            mask[:] = False
            mask[members] = True
            env.restore(entry["snapshot"], mask)
            for name, row in zip(tracker.ROW_STATE, entry["row"]):
                getattr(tracker, name)[members] = row
            controls[members], previous[members] = entry["controls"], entry["previous"]
            parents[members] = [entry["history"]] * group
        raw = env.observations
        kind = np.arange(n) % 4  # policy, policy by stops, runs into jumps, held random
        first = np.full(n, total)
        goals = torch.as_tensor(np.repeat(star[None], n, 0), device=device)
        floor_cost = navigator.field(goals, navigator.open_nodes(tracker.col_triggered_step))
        done = np.zeros(n, bool)
        history = np.zeros((n, 40), np.int16)
        held = rng.integers(0, num_actions, n)
        for plan in macros.plan:
            plan.clear()
        for decision in range(40):
            spots, stopping = navigator.next(
                torch.as_tensor(raw[:, 0:3] * 50.0, device=device), goals, floor_cost)
            stops = np.where((stopping.cpu().numpy() & (kind == 1))[:, None], spots.cpu().numpy(), np.nan)
            vector, grid, _ = goto.observe(raw, first, first, previous, stops)
            with torch.no_grad():
                chosen = torch.distributions.Categorical(
                    logits=agent(vector, grid)[0], validate_args=False).sample().cpu().numpy()
            moving = np.flatnonzero(kind == 2)
            chosen[moving] = macros.next(moving)
            change = rng.random(n) < 0.2
            held = np.where(change, rng.integers(0, num_actions, n), held)
            chosen = np.where(kind == 3, held, chosen)
            history[:, decision] = chosen
            for control in range(REPEAT):
                raw, native, term, trunc, _ = env.step((firsts if control == 0 else holds)[chosen])
                active = ~done
                controls += active
                tracker.record_substep(raw, active, native)
                for i in np.flatnonzero(active & (native >= 25.0)):
                    if best is None or controls[i] < best:
                        decisions = parents[i] + [int(a) for a in history[i, : decision + 1]]
                        if report(args.out, LEVEL, decisions, num_actions, int(controls[i])):
                            best = int(controls[i])
                done |= term | trunc
            previous = firsts[chosen].astype(np.float32)
            if decision % 4 == 3:
                position = raw[:, 0:3] * 50.0
                cells = np.floor(position / 1.5).astype(int)
                grounded = raw[:, 12] > 0.5
                for i in np.flatnonzero(~done & grounded):
                    key = tuple(cells[i])
                    old = pool.get(key)
                    if old is None or controls[i] < old["controls"]:
                        keep(key, int(i), int(controls[i]), previous[i],
                             parents[i] + [int(a) for a in history[i, : decision + 1]], position[i])
            if done.all():
                break
        rounds += 1
        if rounds % 5 == 1 or best is not None:
            closest = min(pool.values(), key=lambda e: e["away"])
            print(f"[{(time.perf_counter() - began) / 60:5.1f} min] states={len(pool)} closest {closest['away']:.1f} m "
                  f"at {closest['controls'] / 30:.1f} s" + (f" | star in {best / 30:.1f} s" if best else ""), flush=True)
        if best is not None and best <= LIMIT:
            break
    env.close()
    return 0 if best is not None and best <= LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
