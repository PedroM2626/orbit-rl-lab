"""Go-Explore search for a completion of Luigi's Purple Coin Chaos.

An archive keeps, for each cell (coins taken, where Mario stands, which parts of the map
are emptied), the state reached in the fewest controls. Groups of environments restart
from archived states and explore with the trained policy, a hotter version of it, or held
random movements (a held action, or a run into a long jump, in a random heading). Nothing
human enters: no route and no waypoints. A found completion is
replayed from the start in a fresh environment before it counts.

    python tools/search_chaos_completion.py runs/<run>/last.pt --out runs/<search> --hours 2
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

LEVEL = str(ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json")
VARIANT = "scenario_2"
REPEAT = 4
LIMIT = 3600  # controls in the level's own 120 s
ROOT_SEED = 12345
POSITION_CELL = 6.0
REGION = 24.0  # meters per side of the regions whose emptiness tells cells apart


class Pool:
    """Tracker rows of archived states, held on the GPU and copied by index."""

    def __init__(self, tracker, capacity):
        self.rows = [
            torch.zeros((capacity, *getattr(tracker, name).shape[1:]),
                        dtype=getattr(tracker, name).dtype, device=tracker.device)
            for name in tracker.ROW_STATE
        ]
        self.tracker = tracker

    def save(self, slots, envs):
        for pool, name in zip(self.rows, self.tracker.ROW_STATE):
            pool[slots] = getattr(self.tracker, name)[envs]

    def load(self, envs, slots):
        for pool, name in zip(self.rows, self.tracker.ROW_STATE):
            getattr(self.tracker, name)[envs] = pool[slots]


class Entry:
    __slots__ = ("snapshot", "slot", "coins", "controls", "previous", "path", "chosen", "seen")

    def __init__(self, slot):
        self.slot, self.chosen, self.seen = slot, 0, 0
        self.snapshot = None


class Macros:
    """Random runs into jumps, as a 42-action policy's decisions: run, long or plain jump,
    keep it held, maybe spin, run on; then another heading."""

    def __init__(self, n, num_actions, rng):
        self.rng, self.long = rng, num_actions == 42
        self.plan, self.at = [[] for _ in range(n)], np.zeros(n, int)

    def next(self, envs):
        actions = np.zeros(len(envs), int)
        for k, i in enumerate(envs):
            if self.at[i] >= len(self.plan[i]):
                heading = int(self.rng.integers(8))
                run, tap, spin = 2 + heading, 10 + heading, 18 + heading
                held, long = (26 + heading, 34 + heading) if self.long else (tap, tap)
                plan = [run] * int(self.rng.integers(0, 7))
                plan += [long if self.rng.random() < 0.6 else tap]
                plan += [held] * int(self.rng.integers(0, 6))
                plan += [spin] * int(self.rng.integers(0, 2)) + [run] * int(self.rng.integers(0, 4))
                self.plan[i], self.at[i] = plan, 0
            actions[k] = self.plan[i][self.at[i]]
            self.at[i] += 1
        return actions


def full_path(path):
    """The decisions from the start: `path` is (parent path, decisions since it)."""
    parts = []
    while path is not None:
        path, piece = path
        parts.append(piece)
    return [int(a) for piece in reversed(parts) for a in piece]


def replay(decisions, num_actions):
    """Plays `decisions` from the start in a fresh environment; returns its last state."""
    firsts, holds = chaos.action_tables(num_actions)
    with BatchEnv(LEVEL_COPY, variant=VARIANT, num_envs=1, seed=ROOT_SEED) as env:
        env.reset(seed=ROOT_SEED)
        for decision in decisions:
            for control in range(REPEAT):
                _, _, term, trunc, _ = env.step((firsts if control == 0 else holds)[[decision]])
                if term[0] or trunc[0]:
                    return env.state(0)
        return env.state(0)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    global LEVEL_COPY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--group", type=int, default=32, help="environments restarted from one cell")
    parser.add_argument("--segment", type=int, default=48, help="decisions explored from a cell")
    parser.add_argument("--capacity", type=int, default=60_000, help="archived states")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--time-limit", type=float, default=240.0, help="seconds an episode may search; completions within 120 s are what count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-path", type=Path, action="append", default=[], help="best_path.json of an earlier search, archived first")
    parser.add_argument("--pace", type=float, default=0.0, help="prefer states ahead of this many seconds per coin (0: by coins alone)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    LEVEL_COPY = str(args.out / "search_level.json")  # disc-derived: stays under runs/
    scale = chaos.raise_time_limit(LEVEL, VARIANT, args.time_limit, Path(LEVEL_COPY))
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    num_actions = checkpoint["state_dict"]["actor.bias"].shape[0]
    agent = chaos.HybridSpatialEgocentricAgent(
        checkpoint["vec_dim"], num_actions,
        grid_size=checkpoint["grid_size"], in_channels=checkpoint["in_channels"],
    ).cuda().eval()
    agent.load_state_dict(checkpoint["state_dict"])
    firsts, holds = chaos.action_tables(num_actions)

    n, group = args.envs, args.group
    env = BatchEnv(LEVEL_COPY, variant=VARIANT, num_envs=n, seed=ROOT_SEED)
    env.reset(seed=ROOT_SEED)
    root = env.snapshot(0)
    raw, _ = env.restore(root)
    tracker = chaos.DeviceSpatialMapTracker(
        LEVEL, VARIANT, n, grid_size=checkpoint["grid_size"],
        surface_channels=checkpoint["in_channels"] == 7,
    )
    tracker.time_scale = scale
    tracker.reset_all(raw)
    pool = Pool(tracker, args.capacity + n)
    sense = np.empty((n, chaos.COMBINED_RAYS.shape[0]), np.float32)

    # Which coins lie in which region, to tell cells with different coins left apart.
    coins_at = tracker.coin_pos[:, [0, 2]]
    keys = [tuple(k) for k in np.floor(coins_at / REGION).astype(int)]
    regions = sorted(set(keys))
    membership = torch.zeros((len(keys), len(regions)), device="cuda")
    for coin, key in enumerate(keys):
        membership[coin, regions.index(key)] = 1.0
    region_size = membership.sum(0)

    free = list(range(args.capacity + n - 1, -1, -1))
    archive: dict[tuple, Entry] = {}
    start = Entry(free.pop())
    start.snapshot, start.coins, start.controls, start.previous, start.path = root, 0, 0, np.zeros(5, np.float32), None
    pool.save(torch.tensor([start.slot], device="cuda"), torch.tensor([0], device="cuda"))
    archive[("start",)] = start

    best_coins, best_at, successes, best_success = 0, 0, 0, None
    timely = (0, 0)  # most coins within the level's own time, and (negated) how soon
    total, segments, began, last_report = 0, 0, time.perf_counter(), 0.0
    groups = n // group
    macros = Macros(n, num_actions, rng)
    coin_row = tracker.ROW_STATE.index("coin_alive")
    seeds = [json.loads(path.read_text(encoding="utf-8"))["decisions"] for path in args.from_path]

    def priority(entries):
        """Coins taken, plus a bonus for coins that few archived states have."""
        taken = (~pool.rows[coin_row][torch.tensor([e.slot for e in entries], device="cuda")]).float()
        rarity = (1.0 - 10.0 * taken.mean(0)).clamp(min=0.0)
        bonus = (taken @ rarity).cpu().numpy()
        late = np.array([e.controls for e in entries], np.float64) / (30.0 * args.pace) if args.pace else 0.0
        return np.array([e.coins for e in entries], np.float64) + 3.0 * bonus - late

    while time.perf_counter() - began < args.hours * 3600:
        # Mostly states with many coins, or rare ones, and few visits; some of any kind.
        entries = list(archive.values())
        score = priority(entries)
        visits = np.sqrt(1.0 + np.array([e.chosen for e in entries]))
        near_top = np.exp((score - score.max()) / 8.0) / visits
        anywhere = 1.0 / visits
        weight = 0.8 * near_top / near_top.sum() + 0.2 * anywhere / anywhere.sum()
        picked = rng.choice(len(entries), size=groups, p=weight / weight.sum())
        forced = seeds.pop(0) if seeds else None
        length = len(forced) if forced is not None else args.segment
        if forced is not None:
            picked = np.zeros(groups, int)  # the start is the archive's first entry

        count = np.zeros(n, int)
        controls = np.zeros(n, int)
        previous = np.zeros((n, 5), np.float32)
        parents = [None] * n
        slots = np.zeros(n, int)
        mask = np.zeros(n, bool)
        for g, index in enumerate(picked):
            entry = entries[index]
            entry.chosen += 1
            members = slice(g * group, (g + 1) * group)
            mask[:] = False
            mask[members] = True
            env.restore(entry.snapshot, mask)
            count[members], controls[members] = entry.coins, entry.controls
            previous[members], slots[members] = entry.previous, entry.slot
            parents[members] = [entry.path] * group
        raw = env.observations
        pool.load(torch.arange(n, device="cuda"), torch.as_tensor(slots, device="cuda"))

        # Per group: the policy, the policy hotter, held random actions, or random moves.
        kind = np.repeat(rng.choice(4, size=groups, p=(0.35, 0.2, 0.1, 0.35)), group)
        for plan in macros.plan:
            plan.clear()
        temperature = torch.as_tensor(np.where(kind == 1, 2.0, 1.0), dtype=torch.float32, device="cuda")[:, None]
        random_action = rng.integers(0, num_actions, n)
        done = np.zeros(n, bool)
        history = np.zeros((n, length), np.int16)
        offered = [None] * n
        for decision in range(length):
            vector, grid, _, _ = chaos.build_hybrid_obs(env, tracker, raw, previous, sense)
            with torch.no_grad():
                logits = agent(vector, grid)[0] / temperature
                action = torch.distributions.Categorical(logits=logits, validate_args=False).sample().cpu().numpy()
            change = rng.random(n) < 0.25
            random_action = np.where(change, rng.integers(0, num_actions, n), random_action)
            action = np.where(kind == 2, random_action, action)
            moving = np.flatnonzero(kind == 3)
            action[moving] = macros.next(moving)
            if forced is not None:
                action[:] = forced[decision]
            history[:, decision] = action
            for control in range(REPEAT):
                raw, reward, term, trunc, _ = env.step((firsts if control == 0 else holds)[action])
                active = ~done
                total += int(active.sum())
                controls += active
                count += active & (reward >= 0.05) & (reward < 25.0)
                won = active & (reward >= 25.0)
                tracker.record_substep(raw, active)
                for i in np.flatnonzero(won):
                    successes += 1
                    decisions = full_path(parents[i]) + [int(a) for a in history[i, : decision + 1]]
                    if best_success is None or controls[i] < best_success:
                        best_success = int(controls[i])
                        state = replay(decisions, num_actions)
                        verified = bool(state["success"] and state["purple_coins"] >= 100)
                        save_json(args.out / "completion.json", {
                            "verified": verified, "controls": best_success, "seconds": round(best_success / 30, 2),
                            "within_120_s": best_success <= LIMIT, "damage_taken": 8 - state["health"],
                            "replay_coins": state["purple_coins"], "seed": ROOT_SEED, "num_actions": num_actions,
                            "decisions": decisions,
                        })
                        print(f"COMPLETION in {best_success / 30:.1f} s verified={verified} damage={8 - state['health']}", flush=True)
                done |= term | trunc
            previous = firsts[action].astype(np.float32)

            # Offer the cells that grounded, living environments are now in.
            alive = np.flatnonzero(~done & (raw[:, 12] > 0.5))
            if forced is not None:
                alive = alive[alive == 0]
            if len(alive) == 0:
                continue
            taken = ((~tracker.coin_alive).float() @ membership) / region_size
            emptied = ((taken > 0.5).long() << torch.arange(len(regions), device="cuda")).sum(1).cpu().numpy()
            where = np.floor(raw[:, [0, 2]] * 50.0 / POSITION_CELL).astype(int)
            new_envs, new_entries = [], []
            for i in alive:
                key = (int(count[i]), int(where[i, 0]), int(where[i, 1]), int(emptied[i]))
                if offered[i] == key:
                    continue
                offered[i] = key
                entry = archive.get(key)
                if entry is not None and (entry.controls <= controls[i] or entry.slot is None):
                    entry.seen += 1
                    continue
                if entry is None:
                    if not free:
                        continue
                    entry = archive[key] = Entry(free.pop())
                entry.snapshot = env.snapshot(int(i))
                entry.coins, entry.controls = int(count[i]), int(controls[i])
                entry.previous = previous[i].copy()
                entry.path = (parents[i], history[i, : decision + 1].copy())
                new_envs.append(int(i))
                new_entries.append(entry)
            if new_envs:
                # A later environment of this step may have replaced an earlier one's cell.
                latest = {e.slot: i for e, i in zip(new_entries, new_envs)}
                pool.save(torch.tensor(list(latest), device="cuda"), torch.tensor(list(latest.values()), device="cuda"))

        segments += 1
        top = max(archive.values(), key=lambda e: (e.coins, -e.controls))
        if top.coins > best_coins or (top.coins == best_coins and top.controls < best_at):
            best_coins, best_at = top.coins, top.controls
            save_json(args.out / "best_path.json", {
                "coins": best_coins, "controls": best_at, "seed": ROOT_SEED, "num_actions": num_actions,
                "decisions": full_path(top.path),
            })
        fast = max((e for e in archive.values() if e.controls <= LIMIT), key=lambda e: (e.coins, -e.controls))
        if (fast.coins, -fast.controls) > timely:
            timely = (fast.coins, -fast.controls)
            save_json(args.out / "timely_path.json", {
                "coins": fast.coins, "controls": fast.controls, "seed": ROOT_SEED, "num_actions": num_actions,
                "decisions": full_path(fast.path),
            })
        # Make room by dropping the least promising cells.
        if len(free) < n:
            keys = [k for k in archive if k != ("start",)]
            kept = [archive[k] for k in keys]
            value = priority(kept) - 6.0 * np.log1p([e.chosen for e in kept])
            order = [keys[i] for i in np.argsort(value)]
            for key in order[: len(archive) // 6]:
                free.append(archive.pop(key).slot)
        elapsed = time.perf_counter() - began
        if elapsed - last_report >= 60 or segments == 1:
            last_report = elapsed
            print(f"[{elapsed / 60:6.1f} min] steps={total:,} ({total / elapsed:,.0f}/s) cells={len(archive):,} "
                  f"best coins={best_coins} at {best_at / 30:.1f} s | within 120 s: {timely[0]} at {-timely[1] / 30:.1f} s "
                  f"| completions={successes}"
                  + (f" fastest {best_success / 30:.1f} s" if best_success else ""), flush=True)
        if best_success is not None and best_success <= LIMIT:
            print("Completion within the level's 120 s found.", flush=True)
            break
    env.close()
    return 0 if best_success is not None and best_success <= LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
