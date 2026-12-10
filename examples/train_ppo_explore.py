"""Pure reinforcement learning with self-discovered start states (PPO + a Go-Explore style archive).

    python examples/train_ppo_explore.py --level levels/sweet_sweet_original.json --variant scenario_1 \
        --num-envs 256 --updates 2000 --checkpoint runs/sweet/explore.pt --log runs/sweet/explore.jsonl

No demonstrations are used: no imitation, no behaviour cloning, no recorded or searched route. The reward is the
environment's own, made denser by a derived variant (`--reward`, written next to the checkpoint): approach to the
goal star in `best` mode, a count-based novelty bonus and an idle limit (see docs/LEVELS.md#reward-configuration).
The approach to the star is paid only for new closest *grounded* positions (`--grounded-progress`): paid in the
air, walking off an edge towards the star was worth more than the death penalty, and the policy learned to do it.
A failed episode costs `--death-penalty` instead of the native 5 and an idle truncation costs `--idle-penalty`;
with the native values a policy learns that standing still at the spawn is safer than any jump.

Long courses are too deep for undirected exploration from the start alone, so episodes also start from an archive
of states that the *agent itself* reached during training. The archive keeps, for each visited cell of a coarse
position grid, an exact native snapshot of the earliest arrival there. When an episode ends, the slot either
restarts from the level's spawn (`--start-fraction`) or from an archive cell chosen with a preference for
rarely-chosen cells near the explored frontier; once an archive episode has reached the goal, cells are chosen by
how rarely they were chosen alone, so training covers the whole course. This needs the simulator's exact snapshot/restore, which the real
game does not offer; the policy itself only sees the 64-float observation (or `--obs hybrid`: also stacked pixels
from `BatchEnv.render`). Success is reported separately for episodes that started at the spawn, and `--evaluate`
measures the policy from the spawn only.

`--metric-route` (optional) names a level whose variant reward route is used *only* to report how far along the
course the agent got; it never enters the reward, the archive or the policy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402

DEFAULT_REWARD = {
    # the approach is paid by --grounded-progress instead; the tiny native weight only keeps the idle limit informed
    "goal_progress": {"mode": "best", "weight": 0.0001, "clamp": 2.0},
    "novelty": {"cell": 2.0, "vertical_cell": 2.0, "bonus": 0.02, "budget": 3.0, "grounded_only": True},
    "idle_steps": 300,
}
SUCCESS_REWARD = 20.0  # star (+10) and success (+25) arrive together; nothing else pays this much in one action


class VectorPolicy(nn.Module):
    """MLP over running-normalized observations, with categorical `compact21` actions."""

    def __init__(self, obs_dim, actions, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.policy = nn.Linear(hidden, actions)
        self.value = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update_stats(self, batch):
        batch_mean, batch_var, n = batch.mean(0), batch.var(0, unbiased=False), batch.shape[0]
        delta, total = batch_mean - self.mean, self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta.pow(2) * self.count * n / total) / total
        self.count = total

    def forward(self, frames, vector):
        x = ((vector - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)
        h = self.body(x)
        return self.policy(h), self.value(h).squeeze(-1)


def derived_level(level, variant, reward, folder, allow_waypoints=False):
    """Writes a copy of the level whose variant uses `reward` (replacing any reward of the level or variant)."""
    data = json.loads(Path(level).read_text(encoding="utf8"))
    data.pop("reward", None)
    chosen = variant or data.get("default_variant", "")
    for entry in data.get("variants", []):
        if entry.get("id") == chosen:
            entry["reward"] = reward
            break
    else:
        raise SystemExit(f"variant {chosen!r} not found in {level}")
    if data.get("waypoints") and not allow_waypoints:  # waypoints are a route made by someone: opt in explicitly
        raise SystemExit("the level has waypoints (a recorded/hand-made route); pass --allow-waypoints to use them")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{Path(level).stem}_{chosen}_rl.json"
    path.write_text(json.dumps(data), encoding="utf8")
    return path, chosen


class RouteMetric:
    """Fraction of a reference polyline covered (nearest arc length within `corridor` m); reporting only."""

    def __init__(self, level, variant, corridor=4.0):
        data = json.loads(Path(level).read_text(encoding="utf8"))
        points = None
        for entry in data.get("variants", []):
            if entry.get("id") == variant:
                points = ((entry.get("reward") or {}).get("route") or {}).get("points")
        if not points:
            raise SystemExit(f"{level} has no reward route for {variant!r}")
        p = np.asarray(points, dtype=np.float64)
        self.a, self.b = p[:-1], p[1:]
        seg = self.b - self.a
        self.length2 = np.maximum((seg ** 2).sum(1), 1e-9)
        self.start = np.concatenate([[0.0], np.cumsum(np.sqrt(self.length2))[:-1]])
        self.total = float(np.sqrt(self.length2).sum())
        self.corridor = corridor

    def __call__(self, positions):
        """Covered fraction for each (n, 3) position (0 when farther than the corridor from the route)."""
        q = np.asarray(positions, dtype=np.float64)[:, None, :]
        t = np.clip(((q - self.a) * (self.b - self.a)).sum(-1) / self.length2, 0, 1)
        closest = self.a + t[..., None] * (self.b - self.a)
        dist = np.linalg.norm(q - closest, axis=-1)
        arc = self.start + t * np.sqrt(self.length2)
        arc = np.where(dist <= self.corridor, arc, -1.0)
        return np.clip(arc.max(1) / self.total, 0, 1)


class Archive:
    """One snapshot per position cell (healthiest arrival, then earliest), chosen with a frontier preference."""

    def __init__(self, rng):
        self.rng = rng
        self.solved = False  # set once an episode started from the archive reaches the goal
        self.cells = {}  # key -> dict(snapshot, elapsed, distance, chosen, seen)

    def offer(self, env, index, k, elapsed, distance, health):
        entry = self.cells.get(k)
        if entry is None:
            self.cells[k] = {"snapshot": env.snapshot(index), "elapsed": elapsed, "distance": distance,
                             "health": health, "chosen": 0, "seen": 1}
            return True
        entry["seen"] += 1
        # More health wins (a damaged state dies at the next touch); at equal health, a clearly faster arrival.
        if health > entry["health"] or (health == entry["health"] and elapsed < entry["elapsed"] - 30):
            entry["snapshot"].close()
            entry.update(snapshot=env.snapshot(index), elapsed=elapsed, distance=distance, health=health)
        return False

    def summary(self):
        """The cells as plain data (for `--archive-dump`), closest to the goal first."""
        rows = [{"cell": list(map(int, k)), "distance": round(e["distance"], 2), "elapsed": round(e["elapsed"]),
                 "health": e["health"], "chosen": e["chosen"], "seen": e["seen"]} for k, e in self.cells.items()]
        return sorted(rows, key=lambda r: r["distance"])

    def choose(self):
        entries = list(self.cells.values())
        distance = np.array([e["distance"] for e in entries])
        chosen = np.array([e["chosen"] for e in entries], dtype=np.float64)
        seen = np.array([e["seen"] for e in entries], dtype=np.float64)
        rank = distance.argsort().argsort() / max(len(entries) - 1, 1)  # 0 = closest to the goal
        if self.solved:  # robustify: spread the starts over the whole course instead of the frontier
            weight = 1.0 / np.sqrt(1 + chosen)
        else:
            weight = (1.0 / np.sqrt(1 + chosen) + 0.5 / np.sqrt(seen)) * (1.0 + 3.0 * (1.0 - rank) ** 4)
        pick = entries[self.rng.choice(len(entries), p=weight / weight.sum())]
        pick["chosen"] += 1
        return pick

    def close(self):
        for entry in self.cells.values():
            entry["snapshot"].close()
        self.cells.clear()


def goal_position(level, variant):
    """Position of the variant's goal star (observation slot 21 measures the next waypoint when there are any)."""
    data = json.loads(Path(level).read_text(encoding="utf8"))
    entry = next((v for v in data.get("variants", []) if v.get("id") == (variant or data.get("default_variant"))), {})
    star = entry.get("goal_star")
    for item in data.get("collectibles", []):
        if item.get("id") == star or (star is None and item.get("kind") in ("star", "grand_star")):
            return np.asarray(item["position"], dtype=np.float64)
    raise SystemExit(f"no goal star for variant {variant!r}")


def build_model(kind, obs_dim, actions, size, stack, hidden):
    if kind == "vector":
        return VectorPolicy(obs_dim, actions, hidden)
    from train_ppo_pixels import PixelPolicy
    return PixelPolicy(stack, size, actions, obs_dim)


def evaluate(checkpoint, level, variant, episodes, seed, device, greedy, metric, cap):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    a = saved["args"]
    table = action_table("compact21")
    model = build_model(a["obs"], saved["obs_dim"], len(table), a["size"], a["stack"], a["hidden"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    hybrid = a["obs"] == "hybrid"
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        stack = None
        if hybrid:
            stack = torch.as_tensor(env.render(a["size"], a["size"], 1), device=device).permute(0, 3, 1, 2).repeat(1, a["stack"], 1, 1)
        done = np.zeros(episodes, dtype=bool)
        success = np.zeros(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=int)
        goal = goal_position(level, variant)
        best_distance = np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)
        best_route = np.zeros(episodes)
        for _ in range(cap):
            with torch.no_grad():
                logits, _ = model(stack, torch.as_tensor(env.observations, device=device))
                action = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
            _, reward, terminated, truncated, _ = env.step(table[action.cpu().numpy()])
            live = ~done
            steps[live] += 1
            best_distance[live] = np.minimum(best_distance[live], np.linalg.norm(env.observations[live, :3] * 50.0 - goal, axis=1))
            if metric:
                best_route[live] = np.maximum(best_route[live], metric(env.observations[live, :3] * 50.0))
            newly = live & (terminated | truncated)
            success |= newly & (reward > SUCCESS_REWARD)
            done |= newly
            if done.all():
                break
            if hybrid:
                fresh = torch.as_tensor(env.render(a["size"], a["size"], 1), device=device).permute(0, 3, 1, 2)
                stack = torch.cat([stack[:, 1:], fresh], dim=1)
    return {"success_rate": float(success.mean()), "mean_success_steps": float(steps[success].mean()) if success.any() else None,
            "closest_goal_distance_m": round(float(best_distance.min()), 2),
            "mean_closest_goal_distance_m": round(float(best_distance.mean()), 2),
            "max_route_fraction": round(float(best_route.max()), 4) if metric else None,
            "mean_route_fraction": round(float(best_route.mean()), 4) if metric else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--reward", type=json.loads, default=DEFAULT_REWARD, help="JSON reward object for the derived variant")
    parser.add_argument("--obs", choices=["vector", "hybrid"], default="vector", help="hybrid: stacked grayscale pixels + the vector")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--minutes", type=float, default=0.0, help="stop after this wall time (0: no limit)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--archive-cell", type=float, default=4.0, help="archive grid cell size in metres")
    parser.add_argument("--start-fraction", type=float, default=0.25, help="share of episodes that start at the spawn")
    parser.add_argument("--segment", type=int, default=600, help="max actions of an episode started from the archive")
    parser.add_argument("--allow-waypoints", action="store_true",
                        help="accept a level with waypoints (their rewards and observation slots 18-21 then carry route information)")
    parser.add_argument("--success-bonus", type=float, default=0.0, help="extra reward when the goal star ends the episode")
    parser.add_argument("--damage-penalty", type=float, default=0.0, help="cost of each hit that lowers health")
    parser.add_argument("--grounded-progress", type=float, default=0.1,
                        help="reward per metre of new closest approach to the star, paid only on the ground (0: off)")
    parser.add_argument("--death-penalty", type=float, default=1.0, help="effective cost of a failed episode (native: 5)")
    parser.add_argument("--idle-penalty", type=float, default=1.0, help="cost of a native truncation (idle limit, max_steps)")
    parser.add_argument("--metric-route", type=Path, help="level with a reward route, used only for reporting progress")
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/ppo_explore.pt"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--archive-dump", type=Path, help="write the archive cells (no snapshots) as JSON with each checkpoint")
    parser.add_argument("--evaluate", type=Path, help="evaluate this checkpoint from the spawn (greedy and sampled) and exit")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-cap", type=int, default=6000)
    args = parser.parse_args()
    if args.obs == "hybrid" and args.size < 36:
        parser.error("--size must be at least 36 for the CNN")
    device = torch.device(args.device)
    metric = RouteMetric(args.metric_route, args.variant) if args.metric_route else None
    if args.evaluate:
        saved = torch.load(args.evaluate, map_location="cpu", weights_only=False)
        level = Path(saved["level"])
        for greedy in (True, False):
            row = evaluate(args.evaluate, level, args.variant, args.episodes, args.seed + 7, device, greedy, metric, args.eval_cap)
            print(json.dumps({"checkpoint": str(args.evaluate), "greedy": greedy, "episodes": args.episodes, **row}), flush=True)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    level, variant = derived_level(args.level, args.variant, args.reward, args.checkpoint.parent, args.allow_waypoints)
    table = action_table("compact21")
    n, t = args.num_envs, args.steps
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(level, variant, n, args.seed, gpu=True)
    else:
        env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    obs_dim = env.obs_dim
    hybrid = args.obs == "hybrid"
    model = build_model(args.obs, obs_dim, len(table), args.size, args.stack, args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    frames = None

    def render():
        nonlocal frames
        frames = env.render(args.size, args.size, 1, out=frames)
        return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2)

    stack = render().repeat(1, args.stack, 1, 1) if hybrid else None
    obs_buf = torch.zeros((t, n, obs_dim), device=device)
    pix_buf = torch.zeros((t, n, args.stack, args.size, args.size), dtype=torch.uint8, device=device) if hybrid else None
    act_buf = torch.zeros((t, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((t, n), device=device)
    rew_buf = torch.zeros((t, n), device=device)
    done_buf = torch.zeros((t, n), device=device)
    val_buf = torch.zeros((t, n), device=device)

    archive = Archive(rng)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    from_spawn = np.ones(n, dtype=bool)
    segment_steps = np.zeros(n, dtype=int)
    goal = goal_position(level, variant)
    episode_closest = np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)
    episode_route = np.zeros(n)
    spawn_closest, spawn_route = [], []
    previous_health = np.rint(env.observations[:, 13] * 8).astype(int)
    grounded_best = episode_closest.copy()
    stats = {"spawn_episodes": 0, "spawn_successes": 0, "archive_episodes": 0, "archive_successes": 0}
    best_distance = float(episode_closest.min())
    best_route = 0.0
    log = args.log.open("w") if args.log else None
    start = time.perf_counter()
    total = 0
    for update in range(1, args.updates + 1):
        update_start = time.perf_counter()
        update_success = {"spawn": 0, "archive": 0}
        for step in range(t):
            vector = torch.as_tensor(env.observations, device=device)
            obs_buf[step] = vector
            if hybrid:
                pix_buf[step] = stack
            with torch.no_grad():
                logits, value = model(stack, vector)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            act_buf[step], logp_buf[step], val_buf[step] = action, dist.log_prob(action), value
            _, reward, terminated, truncated, _ = env.step(table[action.cpu().numpy()])
            segment_steps += 1
            positions = env.observations[:, :3] * 50.0
            distances = np.linalg.norm(positions - goal, axis=1)
            elapsed = (1.0 - env.observations[:, 17]) * max_steps
            success = (terminated | truncated) & (reward > SUCCESS_REWARD)
            done = terminated | truncated | (~from_spawn & (segment_steps >= args.segment))
            alive = ~(terminated | truncated)
            best_distance = min(best_distance, float(distances[alive].min()) if alive.any() else best_distance)
            episode_closest = np.minimum(episode_closest, np.where(alive, distances, np.inf))
            if metric:
                covered = metric(positions)
                best_route = max(best_route, float(covered.max()))
                episode_route = np.maximum(episode_route, np.where(alive, covered, 0.0))
            keys = np.floor(positions / args.archive_cell).astype(int)
            health = np.rint(env.observations[:, 13] * 8).astype(int)
            calm = (env.observations[:, 12] > 0.5) & (env.observations[:, 63] <= 0)  # grounded and not just hit
            for i in np.flatnonzero(alive & calm):
                archive.offer(env, int(i), tuple(keys[i]), float(elapsed[i]), float(distances[i]), int(health[i]))
            # Reward rescaling (demonstration-free): the native -5 for a death becomes -death_penalty, and a native
            # truncation (the idle limit or max_steps) costs idle_penalty, so standing still is not safer than trying.
            reward = reward.copy()
            reward[terminated & ~success] += 5.0 - args.death_penalty
            reward[truncated & ~terminated & ~success] -= args.idle_penalty
            reward[success] += args.success_bonus
            if args.grounded_progress:
                # Paid on landing, so jumping off an edge towards the star earns nothing before the fall kills.
                grounded = alive & (env.observations[:, 12] > 0.5)
                gain = np.where(grounded, np.maximum(grounded_best - distances, 0.0), 0.0)
                reward += args.grounded_progress * np.minimum(gain, 4.0)
                grounded_best = np.where(grounded, np.minimum(grounded_best, distances), grounded_best)
            health_now = np.rint(env.observations[:, 13] * 8).astype(int)
            reward[alive & (health_now < previous_health)] -= args.damage_penalty
            previous_health = health_now
            cut = done & ~(terminated | truncated)  # the archive segment cap only: bootstrap its value
            if cut.any():
                with torch.no_grad():
                    rows = torch.as_tensor(np.flatnonzero(cut), device=device)
                    nxt = torch.as_tensor(env.observations, device=device)[rows]
                    if hybrid:
                        fresh_cut = render()[rows]
                        frames_cut = torch.cat([stack[rows, 1:], fresh_cut], dim=1)
                    _, tail_value = model(frames_cut if hybrid else None, nxt)
                reward[cut] += args.gamma * tail_value.cpu().numpy()
            rew_buf[step] = torch.as_tensor(reward, device=device)
            done_buf[step] = torch.as_tensor(done, device=device, dtype=torch.float32)
            if done.any():
                for i in np.flatnonzero(done):
                    kind = "spawn" if from_spawn[i] else "archive"
                    stats[f"{kind}_episodes"] += 1
                    stats[f"{kind}_successes"] += int(success[i])
                    update_success[kind] += int(success[i])
                    archive.solved |= bool(success[i]) and kind == "archive"
                    if from_spawn[i]:
                        spawn_closest.append(float(episode_closest[i]))
                        spawn_route.append(float(episode_route[i]))
                # restart: spawn for some slots, archive cells for the others
                to_spawn = done & ((rng.random(n) < args.start_fraction) | (len(archive.cells) == 0))
                to_archive = done & ~to_spawn
                if to_spawn.any():
                    env.reset_done(to_spawn, seed=int(rng.integers(0, 2**31)))
                for i in np.flatnonzero(to_archive):
                    mask = np.zeros(n, dtype=bool)
                    mask[i] = True
                    env.restore(archive.choose()["snapshot"], mask)
                from_spawn[done] = to_spawn[done]
                segment_steps[done] = 0
                episode_closest[done] = np.linalg.norm(env.observations[done, :3] * 50.0 - goal, axis=1)
                grounded_best[done] = np.linalg.norm(env.observations[done, :3] * 50.0 - goal, axis=1)
                previous_health[done] = np.rint(env.observations[done, 13] * 8).astype(int)
                episode_route[done] = 0.0
            if hybrid:
                fresh = render()
                stack = torch.cat([stack[:, 1:], fresh], dim=1)
                if done.any():
                    mask = torch.as_tensor(done, device=device)
                    stack[mask] = fresh[mask].repeat(1, args.stack, 1, 1)
        total += n * t
        rollout_seconds = time.perf_counter() - update_start
        if not hybrid:
            model.update_stats(obs_buf.reshape(-1, obs_dim))
        with torch.no_grad():
            _, next_value = model(stack, torch.as_tensor(env.observations, device=device))
        advantages = torch.zeros_like(rew_buf)
        last = torch.zeros(n, device=device)
        for step in reversed(range(t)):
            following = next_value if step == t - 1 else val_buf[step + 1]
            nonterminal = 1.0 - done_buf[step]
            delta = rew_buf[step] + args.gamma * following * nonterminal - val_buf[step]
            last = delta + args.gamma * args.gae_lambda * nonterminal * last
            advantages[step] = last
        targets = advantages + val_buf
        b_obs = obs_buf.reshape(t * n, obs_dim)
        b_pix = pix_buf.reshape(t * n, args.stack, args.size, args.size) if hybrid else None
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_tgt = advantages.reshape(-1), targets.reshape(-1)
        for _ in range(args.epochs):
            order = torch.randperm(t * n, device=device)
            for begin in range(0, t * n, args.minibatch_size):
                idx = order[begin:begin + args.minibatch_size]
                logits, value = model(b_pix[idx] if hybrid else None, b_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(b_act[idx]) - b_logp[idx]).exp()
                adv = b_adv[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                value_loss = 0.5 * (value - b_tgt[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - args.entropy * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        elapsed_s = time.perf_counter() - start
        record = {"update": update, "transitions": total, "minutes": round(elapsed_s / 60, 2),
                  "steps_per_second": round(total / elapsed_s), "rollout_steps_per_second": round(n * t / rollout_seconds),
                  "archive_cells": len(archive.cells), "closest_goal_distance_m": round(best_distance, 2),
                  "max_route_fraction_metric": round(best_route, 4) if metric else None,
                  "spawn_recent_closest_m": round(float(np.mean(spawn_closest[-200:])), 2) if spawn_closest else None,
                  "spawn_best_closest_m": round(float(np.min(spawn_closest)), 2) if spawn_closest else None,
                  "spawn_recent_route_metric": round(float(np.mean(spawn_route[-200:])), 4) if metric and spawn_route else None,
                  "spawn_best_route_metric": round(float(np.max(spawn_route)), 4) if metric and spawn_route else None,
                  "update_spawn_successes": update_success["spawn"], "update_archive_successes": update_success["archive"], **stats}
        print(json.dumps(record), flush=True)
        if log:
            log.write(json.dumps(record) + "\n")
            log.flush()
        if update % 25 == 0 or update == args.updates or (args.minutes and elapsed_s > args.minutes * 60):
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            saved_args = {"obs": args.obs, "size": args.size, "stack": args.stack, "hidden": args.hidden}
            torch.save({"model": model.state_dict(), "args": saved_args, "obs_dim": obs_dim, "level": str(level),
                        "variant": variant, "reward": args.reward, "update": update, "transitions": total}, args.checkpoint)
            if args.archive_dump:
                args.archive_dump.write_text(json.dumps(archive.summary()), encoding="utf8")
        if args.minutes and elapsed_s > args.minutes * 60:
            break
    archive.close()
    env.close()


if __name__ == "__main__":
    main()
