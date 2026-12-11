"""PPO for "go to this coin" on Luigi's Purple Coin Chaos.

The policy of `train_chaos_spatial_rl.py`, shown only the coin it should take and the one
after it (map channel and nearest-coin features). An episode chains random nearby targets
until Mario dies or misses one for too long; later episodes also start from states the
policy itself reached. `plan_chaos_completion.py` chooses the order of the coins.

    python tools/train_chaos_goto_rl.py --resume runs/<run>/last.pt --run-dir runs/<goto>
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
import train_chaos_spatial_rl as chaos

LEVEL = str(ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json")
VARIANT = "scenario_2"
REPEAT = 4
SEED = 12345
LEG_DECISIONS = 60  # 8 s to reach a target before the episode ends


class Goto:
    """Observations that show only the current target and the next one."""

    def __init__(self, env, tracker):
        self.env, self.tracker, self.n = env, tracker, env.num_envs
        self.coins = np.asarray(tracker.coin_pos, np.float32)
        self.sense = np.empty((self.n, chaos.COMBINED_RAYS.shape[0]), np.float32)
        self.flip = np.array([1.0, -1.0, -1.0], np.float32)  # world to the observation's gravity frame

    def observe(self, raw, first, second, previous, stops=None):
        """`first`, `second`: coin indices, -1 for none (no `first` shows the star). `stops`
        (n, 3), NaN where unused, is a spot to walk to before `first`, which then shows as the
        one after it. Returns the vector, the grid and the distance to the first target."""
        n, tracker = self.n, self.tracker
        shown = np.array(raw)
        shown[:, 17] = 1.0  # no time pressure in the observation
        pos = raw[:, 0:3] * 50.0
        rows = np.zeros((n, 4, 5), np.float32)
        picks = (first, np.where(first >= 0, second, -1))
        stopping = np.zeros(n, bool) if stops is None else (first >= 0) & np.isfinite(stops[:, 0])
        picks = (picks[0], np.where(stopping, first, picks[1]))
        for slot, index in enumerate(picks):
            valid = index >= 0
            rel = (self.coins[index] - pos) * self.flip / 50.0
            rows[valid, slot, :3] = rel[valid]
            rows[valid, slot, 3], rows[valid, slot, 4] = 0.35, 1.0
        if stopping.any():
            rows[stopping, 0, :3] = (stops[stopping] - pos[stopping]) * self.flip / 50.0
        shown[:, 24:44] = rows.reshape(n, 20)

        device = tracker.device
        index = [torch.as_tensor(np.maximum(p, 0), dtype=torch.long, device=device) for p in picks]
        valid = [torch.as_tensor(p >= 0, device=device) for p in picks]
        mask = torch.zeros_like(tracker.coin_alive)
        for i, v in zip(index, valid):
            mask[tracker.env_idx[v], i[v]] = True
        real, tracker.coin_alive = tracker.coin_alive, mask
        vector, grid, distance, _ = tracker.observe(self.env, shown, previous, self.sense)
        tracker.coin_alive = real
        flat = grid.reshape(n, grid.shape[1], -1)
        flat[:, 0] = 0.0
        for value, i, v in ((0.5, index[1], valid[1]), (1.0, index[0], valid[0])):
            flat[tracker.env_idx[v], 0, tracker.coin_cell[i[v]]] = value
        if stopping.any():
            who = torch.as_tensor(np.flatnonzero(stopping), device=device)
            spot = torch.as_tensor(stops[stopping], device=device)
            gx, gz = tracker._grid_xz(spot[:, 0], spot[:, 2])
            flat[who, 0, index[0][who].new_tensor(0) + gz * tracker.g + gx] = 1.0
            flat[who, 0, tracker.coin_cell[index[0][who]]] = 0.5
        return vector, grid, distance


def near_targets(coins, origins, alive, rng, spread, far_share=0.05):
    """For each origin, one of the alive coins, mostly among the nearest; -1 with none."""
    distance = np.linalg.norm(coins[None] - origins[:, None], axis=2)
    distance[~alive] = np.inf
    order = np.argsort(distance, axis=1)
    count = alive.sum(1)
    rank = np.minimum(rng.exponential(spread, len(origins)).astype(int), np.maximum(count - 1, 0))
    far = rng.random(len(origins)) < far_share  # some targets anywhere, as a planner may ask
    rank = np.where(far, (rng.random(len(origins)) * np.minimum(count, 30)).astype(int), rank)
    chosen = order[np.arange(len(origins)), rank]
    return np.where(count > 0, chosen, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--minibatches", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--demo-path", type=Path, action="append", default=[])
    parser.add_argument("--restart-prob", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-cost", type=float, default=0.03, help="reward lost per decision")
    parser.add_argument("--far", type=float, default=0.05, help="share of targets drawn among the 30 nearest")
    parser.add_argument("--anywhere", type=float, default=0.0, help="share of targets drawn over all coin spots, taken or not")
    parser.add_argument("--demo-share", type=float, default=0.3, help="share of restarts from --demo-path states")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"

    level = str(args.run_dir / "train_level.json")  # disc-derived: stays under runs/
    chaos.raise_time_limit(LEVEL, VARIANT, 240.0, Path(level))
    checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
    num_actions = checkpoint["state_dict"]["actor.bias"].shape[0]
    shape = {k: checkpoint[k] for k in ("vec_dim", "grid_size", "in_channels")}
    agent = chaos.HybridSpatialEgocentricAgent(
        shape["vec_dim"], num_actions, grid_size=shape["grid_size"], in_channels=shape["in_channels"]
    ).to(device)
    agent.load_state_dict(checkpoint["state_dict"])
    firsts, holds = chaos.action_tables(num_actions)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    def make_tracker(count):
        return chaos.DeviceSpatialMapTracker(
            LEVEL, VARIANT, count, grid_size=shape["grid_size"], surface_channels=True, device=device
        )

    n, T = args.num_envs, args.steps
    env = BatchEnv(level, variant=VARIANT, num_envs=n, seed=SEED)
    env.reset(seed=SEED)
    root = env.snapshot(0)
    raw = env.observations
    tracker = make_tracker(n)
    tracker.reset_all(raw)
    goto = Goto(env, tracker)
    coins = goto.coins
    total_coins = len(coins)

    archive = chaos.RestartArchive(every=3, slots=8, min_coins=3, seed=args.seed)
    for path in args.demo_path:
        archive.add_path(level, VARIANT, json.loads(path.read_text(encoding="utf-8")), make_tracker)
    archive.path_share = args.demo_share if archive.path_states else 0.0

    count = np.zeros(n, int)        # coins taken since the level's start
    controls = np.zeros(n, int)     # controls since the level's start
    legs = np.zeros(n, int)         # decisions spent on the current target
    offered = np.zeros(n, int)
    first = near_targets(coins, raw[:, 0:3] * 50.0, np.ones((n, total_coins), bool), rng, 2.0)
    second = near_targets(coins, coins[first], np.arange(total_coins)[None] != first[:, None], rng, 1.5)
    previous = np.zeros((n, 5), np.float32)
    ghost = np.zeros(n, bool)            # walking to a spot whose coin is already taken
    allowed = np.full(n, LEG_DECISIONS)  # decisions before the target counts as missed
    vector, grid, distance = goto.observe(raw, first, second, previous)

    vector_buf = torch.zeros((T, n, shape["vec_dim"]), device=device)
    grid_buf = torch.zeros((T, n, shape["in_channels"], shape["grid_size"], shape["grid_size"]),
                           dtype=torch.uint8, device=device)
    action_buf = torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf, value_buf, reward_buf, done_buf = (torch.zeros((T, n), device=device) for _ in range(4))
    stats = {"reached": 0, "missed": 0, "died": 0, "seconds": 0.0, "stars": 0}
    best_chain, began = 0, time.perf_counter()

    for update in range(1, args.updates + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * max(0.2, 1.0 - (update - 1) / args.updates)
        for t in range(T):
            vector_buf[t] = vector
            grid_buf[t] = (grid * 200.0).to(torch.uint8)  # the channels hold 0, 0.5 and 1
            with torch.no_grad():
                logits, value = agent(vector, grid_buf[t].float() / 200.0)
                dist = Categorical(logits=logits, validate_args=False)
                action = dist.sample()
                action_buf[t], logp_buf[t], value_buf[t] = action, dist.log_prob(action), value
            chosen = action.cpu().numpy()

            done = np.zeros(n, bool)
            died = np.zeros(n, bool)
            star = np.zeros(n, bool)
            hurt = np.zeros(n)
            for control in range(REPEAT):
                raw, native, term, trunc, _ = env.step((firsts if control == 0 else holds)[chosen])
                active = ~done
                controls += active
                count += active & (native >= 0.05) & (native < 25.0)
                tracker.record_substep(raw, active, native)
                star |= active & (native >= 25.0)
                died |= active & term & (native < 25.0)
                hurt += active & (native <= -0.5) & ~term
                done |= term | trunc
            previous = firsts[chosen].astype(np.float32)
            legs += 1

            alive = tracker.coin_alive.cpu().numpy()
            to_spot = np.linalg.norm(coins[np.maximum(first, 0)] - raw[:, 0:3] * 50.0, axis=1)
            reached = (first >= 0) & ~died & np.where(
                ghost, to_spot <= 1.8, ~alive[np.arange(n), np.maximum(first, 0)])
            # Progress toward the target, a cost per decision, and the ends of a leg.
            next_pos = raw[:, 0:3] * 50.0
            aim = np.where(first[:, None] >= 0, coins[np.maximum(first, 0)], tracker_star(tracker))
            now = np.linalg.norm(aim - next_pos, axis=1)
            reward = np.where(done | reached, 0.0, 0.08 * np.clip(distance - now, -2.5, 2.5)) - args.time_cost
            reward += reached * 1.0 + star * 5.0 - died * 1.5 - hurt * 0.2
            missed = ~reached & ~done & (legs >= allowed)
            reward -= missed * 0.5
            done |= missed
            stats["reached"] += int(reached.sum())
            stats["seconds"] += float(legs[reached].sum()) * REPEAT / 30
            stats["missed"] += int(missed.sum())
            stats["died"] += int(died.sum())
            stats["stars"] += int(star.sum())
            reward_buf[t] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done, dtype=torch.float32, device=device)

            bucket = count // archive.every
            for i in np.flatnonzero(reached & ~done & (bucket > offered) & (raw[:, 12] > 0.5)):
                archive.offer(env, tracker, int(i), int(count[i]), int(controls[i]), previous[i])
                offered[i] = bucket[i]

            if done.any():
                best_chain = max(best_chain, int(count[done].max()))
                env.restore(root, done)
                tracker.reset_mask(done, env.observations)
                count[done] = controls[done] = offered[done] = 0
                previous[done] = 0.0
                restart = np.flatnonzero(done & (rng.random(n) < args.restart_prob))
                start = archive.restart(env, tracker, restart) if len(restart) else None
                if start is not None:
                    count[restart], controls[restart], previous[restart] = start
                    offered[restart] = start[0] // archive.every
                raw = env.observations
                alive = tracker.coin_alive.cpu().numpy()

            # New targets for the envs that finished a leg or an episode, or lost their second.
            fresh = done | reached
            if fresh.any():
                i = np.flatnonzero(fresh)
                follow = second[i]
                keep = reached[i] & ~done[i] & (follow >= 0) & alive[i, np.maximum(follow, 0)]
                drawn = near_targets(coins, raw[i, 0:3] * 50.0, alive[i], rng, 2.0, args.far)
                first[i] = np.where(keep, follow, drawn)
                legs[i] = 0
                roam = rng.random(len(i)) < args.anywhere
                first[i] = np.where(roam, rng.integers(0, total_coins, len(i)), first[i])
                ghost[i] = (first[i] >= 0) & ~alive[i, np.maximum(first[i], 0)]
                span = np.linalg.norm(coins[np.maximum(first[i], 0)] - raw[i, 0:3] * 50.0, axis=1)
                allowed[i] = np.minimum(np.maximum(LEG_DECISIONS, 45 + 2 * span), 200)
            stale = fresh | ((second >= 0) & ~alive[np.arange(n), np.maximum(second, 0)])
            if stale.any():
                i = np.flatnonzero(stale)
                others = alive[i].copy()
                others[np.arange(len(i))[first[i] >= 0], first[i][first[i] >= 0]] = False
                second[i] = near_targets(coins, coins[np.maximum(first[i], 0)], others, rng, 1.5)
            vector, grid, distance = goto.observe(raw, first, second, previous)

        with torch.no_grad():
            _, next_value = agent(vector, (grid * 200.0).to(torch.uint8).float() / 200.0)
            advantage = torch.zeros_like(reward_buf)
            gae = torch.zeros(n, device=device)
            for t in reversed(range(T)):
                nonterminal = 1.0 - done_buf[t]
                following = next_value if t == T - 1 else value_buf[t + 1]
                delta = reward_buf[t] + 0.99 * following * nonterminal - value_buf[t]
                gae = delta + 0.99 * 0.95 * nonterminal * gae
                advantage[t] = gae
            returns = advantage + value_buf
        flat = [x.reshape(-1, *x.shape[2:]) for x in
                (vector_buf, grid_buf, action_buf, logp_buf, advantage, returns)]
        size = T * n
        batch = size // args.minibatches
        for _ in range(3):
            order = torch.randperm(size, device=device)
            for start_at in range(0, size, batch):
                pick = order[start_at : start_at + batch]
                v, g, a, old, adv, ret = (x[pick] for x in flat)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                logits, value = agent(v, g.float() / 200.0)
                dist = Categorical(logits=logits, validate_args=False)
                ratio = (dist.log_prob(a) - old).exp()
                loss = (-torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                        + 0.5 * (value - ret).pow(2).mean() - 0.01 * dist.entropy().mean())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        if update % 5 == 0 or update == 1:
            legs_done = max(stats["reached"] + stats["missed"] + stats["died"], 1)
            print(f"[upd {update:4d}/{args.updates}] {time.perf_counter() - began:7.1f}s | targets: "
                  f"reached {stats['reached'] / legs_done:.1%} missed {stats['missed'] / legs_done:.1%} "
                  f"died {stats['died'] / legs_done:.1%} | {stats['seconds'] / max(stats['reached'], 1):.2f} s each "
                  f"| most coins from the start {best_chain} | stars {stats['stars']} | {archive.summary()}", flush=True)
            stats = {"reached": 0, "missed": 0, "died": 0, "seconds": 0.0, "stars": 0}
            torch.save({"state_dict": agent.state_dict(), **shape}, args.run_dir / "last.pt")
    env.close()


def tracker_star(tracker):
    """The star's position in meters."""
    return np.asarray(tracker.star_pos, np.float32)


if __name__ == "__main__":
    main()
