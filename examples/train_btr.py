"""BTR-style value-based agent (Beyond The Rainbow) with the explore trainer's archive and reward.

    python examples/train_btr.py --level levels/sweet_sweet_original.json --variant scenario_1 \
        --num-envs 64 --minutes 90 --checkpoint runs/sweet/rl/btr.pt --log runs/sweet/rl/btr.jsonl

The agent follows the recipe of BTR (Clark et al., 2024, "Beyond The Rainbow: High Performance Deep Reinforcement
Learning on a Desktop PC"): IQN distributional Q-values, Munchausen targets, n-step returns, prioritized replay,
a dueling head with noisy linear layers (no epsilon-greedy) and vectorized environments. Differences, stated
plainly: the input is the 64-float state vector (an MLP replaces BTR's Impala CNN, so there is no spectral
normalization or max-pooling), and the hyper-parameters below are this repository's defaults, not tuned values.

It is pure reinforcement learning: no demonstrations. Rewards, the start-state archive (exact snapshots of states
the agent itself reached) and the reporting come from `examples/train_ppo_explore.py`, so PPO and BTR can be
compared on the same problem. `--backward` adds a backward curriculum along the agent's own discovered path
(`BackwardCurriculum`). `--evaluate` measures the greedy policy (mean noisy weights) from the spawn.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402
from train_ppo_explore import (  # noqa: E402
    DEFAULT_REWARD, SUCCESS_REWARD, Archive, RouteMetric, derived_level, goal_position)


class NoisyLinear(nn.Module):
    """Factorized Gaussian noisy layer (Fortunato et al.); `noisy=False` uses the mean weights."""

    def __init__(self, inputs, outputs, sigma0=0.5):
        super().__init__()
        self.inputs, self.outputs = inputs, outputs
        bound = 1 / math.sqrt(inputs)
        self.weight_mu = nn.Parameter(torch.empty(outputs, inputs).uniform_(-bound, bound))
        self.weight_sigma = nn.Parameter(torch.full((outputs, inputs), sigma0 * bound))
        self.bias_mu = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))
        self.bias_sigma = nn.Parameter(torch.full((outputs,), sigma0 * bound))
        self.register_buffer("eps_in", torch.zeros(inputs))
        self.register_buffer("eps_out", torch.zeros(outputs))
        self.noisy = True

    @staticmethod
    def _f(x):
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        self.eps_in.copy_(self._f(torch.randn(self.inputs, device=self.eps_in.device)))
        self.eps_out.copy_(self._f(torch.randn(self.outputs, device=self.eps_out.device)))

    def forward(self, x):
        if not self.noisy:
            return F.linear(x, self.weight_mu, self.bias_mu)
        weight = self.weight_mu + self.weight_sigma * torch.outer(self.eps_out, self.eps_in)
        return F.linear(x, weight, self.bias_mu + self.bias_sigma * self.eps_out)


class IQN(nn.Module):
    """State MLP -> cosine tau embedding -> dueling noisy heads; returns quantiles (batch, taus, actions)."""

    def __init__(self, obs_dim, actions, hidden=256, embedding=64):
        super().__init__()
        self.torso = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.embed = nn.Linear(embedding, hidden)
        self.register_buffer("freqs", torch.arange(embedding, dtype=torch.float32) * math.pi)
        self.value = nn.ModuleList([NoisyLinear(hidden, hidden), NoisyLinear(hidden, 1)])
        self.advantage = nn.ModuleList([NoisyLinear(hidden, hidden), NoisyLinear(hidden, actions)])
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def noisy_layers(self):
        return [m for m in self.modules() if isinstance(m, NoisyLinear)]

    def reset_noise(self):
        for layer in self.noisy_layers():
            layer.reset_noise()

    def set_noisy(self, flag):
        for layer in self.noisy_layers():
            layer.noisy = flag

    def update_stats(self, batch):
        batch_mean, batch_var, n = batch.mean(0), batch.var(0, unbiased=False), batch.shape[0]
        delta, total = batch_mean - self.mean, self.count + n
        self.var.copy_((self.var * self.count + batch_var * n + delta.pow(2) * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)  # in place: the buffers may be captured by a CUDA graph

    def forward(self, obs, taus):
        x = ((obs - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)
        h = self.torso(x)  # (b, hidden)
        phi = F.relu(self.embed(torch.cos(taus.unsqueeze(-1) * self.freqs)))  # (b, n, hidden)
        z = h.unsqueeze(1) * phi
        v = self.value[1](F.relu(self.value[0](z)))
        a = self.advantage[1](F.relu(self.advantage[0](z)))
        return v + a - a.mean(-1, keepdim=True)


class PrioritizedReplay:
    """Proportional prioritized replay over a sum tree, vectorized with NumPy.

    `obs_shape` is a feature-vector length (int, e.g. 64) or a tuple (e.g. `(stack, size, size)` for stacked
    frames); `dtype` defaults to float32 for a vector and should be `np.uint8` for raw pixels to save memory
    (the network itself divides by 255), since storing both `obs` and `next_obs` as float32 frames would need
    four times the RAM for the same replay capacity.
    """

    def __init__(self, capacity, obs_shape, alpha, dtype=np.float32):
        self.capacity, self.alpha = capacity, alpha
        shape = (obs_shape,) if isinstance(obs_shape, int) else tuple(obs_shape)
        size = 1
        while size < capacity:
            size *= 2
        self.leaves = size
        self.tree = np.zeros(2 * size)
        self.obs = np.zeros((capacity, *shape), dtype=dtype)
        self.next_obs = np.zeros((capacity, *shape), dtype=dtype)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.discount = np.zeros(capacity, dtype=np.float32)
        self.cursor, self.size, self.max_priority = 0, 0, 1.0

    def _set(self, index, priority):
        node = index + self.leaves
        self.tree[node] = priority
        node = np.unique(node // 2)
        while node[0] >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            if node[0] == 1:
                break
            node = np.unique(node // 2)

    def add(self, obs, action, reward, next_obs, discount):
        k = len(action)
        index = (self.cursor + np.arange(k)) % self.capacity
        self.obs[index], self.action[index], self.reward[index] = obs, action, reward
        self.next_obs[index], self.discount[index] = next_obs, discount
        self._set(index, np.full(k, self.max_priority ** self.alpha))
        self.cursor = (self.cursor + k) % self.capacity
        self.size = min(self.size + k, self.capacity)

    def sample(self, batch, beta, rng):
        total = self.tree[1]
        targets = (np.arange(batch) + rng.random(batch)) * total / batch
        node = np.ones(batch, dtype=np.int64)
        while node[0] < self.leaves:
            left = 2 * node
            go_right = targets > self.tree[left]
            targets = np.where(go_right, targets - self.tree[left], targets)
            node = np.where(go_right, left + 1, left)
        index = np.minimum(node - self.leaves, self.size - 1)
        probability = np.maximum(self.tree[index + self.leaves], 1e-12) / total
        weight = (self.size * probability) ** (-beta)
        return index, (weight / weight.max()).astype(np.float32)

    def update(self, index, priority):
        self.max_priority = max(self.max_priority, float(priority.max()))
        self._set(index, priority ** self.alpha)


class BackwardCurriculum:
    """Go-Explore's second phase without a demonstration: starts walk back along the agent's own discovered path.

    Once an archive episode has reached the star, the archive's earliest-arrival times order its cells along the
    path the agent found. Episodes then start from cells whose arrival time lies in a band ending at the latest
    arrival near the star; when at least `promote` of the last `window` band episodes reach the star, the band
    moves `step` actions earlier, until it includes the spawn. Band episodes may last as long as the remaining
    path took plus a margin.
    """

    def __init__(self, band, step, promote, window, near=5.0):
        self.band, self.step, self.promote, self.window, self.near = band, step, promote, window, near
        self.hi = None
        self.results = []
        self.moves = 0
        # Path mode: snapshots of one successful run [(elapsed, snapshot), ...], the earliest-starting one found.
        self.path = None

    def offer_path(self, candidate):
        """Keeps `candidate` if it starts earlier than the current path (or ends sooner from the same start)."""
        if not candidate:
            return False
        if self.path is None or candidate[0][0] < self.path[0][0] - 1 or (
                abs(candidate[0][0] - self.path[0][0]) <= 1 and candidate[-1][0] < self.path[-1][0]):
            self.path = list(candidate)
            return True
        return False

    def choose_path(self, rng):
        """An index into the path inside the band, or None when the band lies before the path's start."""
        if self.path is None:
            return None
        inside = [j for j, (elapsed, _) in enumerate(self.path) if self.lo <= elapsed <= self.hi]
        return int(inside[rng.integers(len(inside))]) if inside else None

    def start(self, archive):
        near = [e["elapsed"] for e in archive.cells.values() if e["distance"] <= self.near]
        self.end = max(near) if near else max(e["elapsed"] for e in archive.cells.values())
        self.hi = self.end

    @property
    def lo(self):
        return max(0.0, self.hi - self.band)

    def choose(self, archive, rng):
        lo = self.lo
        while True:
            cells = [e for e in archive.cells.values() if lo <= e["elapsed"] <= self.hi]
            if cells or lo <= 0:
                break
            lo = max(0.0, lo - self.band)
        if not cells:
            return None
        pick = cells[rng.integers(len(cells))]
        pick["chosen"] += 1
        return pick

    def limit(self):
        return int((self.end - self.lo) * 1.5) + 300

    def record(self, success):
        self.results.append(bool(success))
        if len(self.results) >= self.window and np.mean(self.results[-self.window:]) >= self.promote and self.lo > 0:
            self.hi -= self.step
            self.moves += 1
            self.results = []


class Learner:
    """One BTR gradient step (Munchausen IQN target, quantile Huber loss, Adam, gradient clipping).

    On CUDA the whole step can be captured once in a CUDA graph and replayed: with hundreds of tiny kernels per
    step, launch overhead otherwise dominates (about 64 microseconds per kernel on the test machine).
    """

    def __init__(self, online, target, args, device, obs_shape=None, obs_dtype=torch.float32):
        self.online, self.target, self.args, self.device = online, target, args, device
        self.optimizer = torch.optim.Adam(online.parameters(), lr=args.lr, eps=1.95e-5,
                                          capturable=device.type == "cuda")
        b = args.batch
        shape = (online.mean.shape[0],) if obs_shape is None else tuple(obs_shape)
        self.static = [torch.zeros(b, *shape, dtype=obs_dtype, device=device),
                       torch.zeros(b, *shape, dtype=obs_dtype, device=device),
                       torch.zeros(b, dtype=torch.long, device=device), torch.zeros(b, device=device),
                       torch.zeros(b, device=device), torch.zeros(b, device=device)]
        self.graph = None
        self.out = None

    def _body(self):
        a = self.args
        o, o2, act, r, disc, w = self.static
        self.online.reset_noise()
        self.target.reset_noise()
        with torch.no_grad():
            taus_next = torch.rand(a.batch, a.taus, device=self.device)
            both = self.target(torch.cat([o2, o]), torch.cat([taus_next, taus_next]))
            q_next, q_now = both[:a.batch], both[a.batch:]
            log_pi_next = F.log_softmax(q_next.mean(1) / a.munchausen_tau, -1)
            v_next = (log_pi_next.exp().unsqueeze(1) * (q_next - a.munchausen_tau * log_pi_next.unsqueeze(1))).sum(-1)
            log_pi = F.log_softmax(q_now.mean(1) / a.munchausen_tau, -1)
            bonus = a.munchausen_alpha * (a.munchausen_tau * log_pi.gather(1, act[:, None])).clamp(-1, 0)
            y = r[:, None] + bonus + disc[:, None] * v_next
        taus = torch.rand(a.batch, a.taus, device=self.device)
        q = self.online(o, taus).gather(2, act[:, None, None].expand(-1, a.taus, 1)).squeeze(2)
        per_sample = quantile_huber(q, y, taus)
        loss = (w * per_sample).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0, foreach=True)
        self.optimizer.step()
        return per_sample.detach(), loss.detach()

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):  # warm-up (allocations, cuBLAS handles) outside the graph
                self.optimizer.zero_grad(set_to_none=True)
                self._body()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):  # gradients are written, not accumulated, on every replay
            self.out = self._body()

    def step(self, batch, graph=True):
        for target, value in zip(self.static, batch):
            target.copy_(torch.as_tensor(value, device=self.device), non_blocking=True)
        if graph and self.device.type == "cuda" and not self.args.no_cuda_graph:
            if self.graph is None:
                self._capture()
            self.graph.replay()
            per_sample, loss = self.out
        else:
            self.optimizer.zero_grad(set_to_none=True)
            per_sample, loss = self._body()
        return per_sample.cpu().numpy(), float(loss)


def quantile_huber(pred, target, taus, kappa=1.0):
    """pred (b, n), target (b, m), taus (b, n): mean over target quantiles, sum over predicted ones."""
    diff = target.unsqueeze(1) - pred.unsqueeze(2)  # (b, n, m)
    huber = torch.where(diff.abs() <= kappa, 0.5 * diff.pow(2), kappa * (diff.abs() - 0.5 * kappa))
    loss = (taus.unsqueeze(2) - (diff.detach() < 0).float()).abs() * huber / kappa
    return loss.mean(2).sum(1)


def act(model, obs, n_taus, device):
    with torch.no_grad():
        taus = torch.rand(obs.shape[0], n_taus, device=device)
        return model(obs, taus).mean(1).argmax(-1)


def evaluate(checkpoint, episodes, seed, device, metric, cap):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    level, variant = saved["level"], saved["variant"]
    model = IQN(saved["obs_dim"], 21, saved["hidden"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    model.set_noisy(False)
    table = action_table("compact21")
    goal = goal_position(level, variant)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        done = np.zeros(episodes, dtype=bool)
        success = np.zeros(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=int)
        best = np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)
        route = np.zeros(episodes)
        for _ in range(cap):
            action = act(model, torch.as_tensor(env.observations, device=device), 32, device)
            _, reward, terminated, truncated, _ = env.step(table[action.cpu().numpy()])
            live = ~done
            steps[live] += 1
            best[live] = np.minimum(best[live], np.linalg.norm(env.observations[live, :3] * 50.0 - goal, axis=1))
            if metric:
                route[live] = np.maximum(route[live], metric(env.observations[live, :3] * 50.0))
            newly = live & (terminated | truncated)
            success |= newly & (reward > SUCCESS_REWARD)
            done |= newly
            if done.all():
                break
    return {"success_rate": float(success.mean()), "mean_success_steps": float(steps[success].mean()) if success.any() else None,
            "closest_goal_distance_m": round(float(best.min()), 2), "mean_closest_goal_distance_m": round(float(best.mean()), 2),
            "max_route_fraction": round(float(route.max()), 4) if metric else None,
            "mean_route_fraction": round(float(route.mean()), 4) if metric else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--reward", type=json.loads, default=DEFAULT_REWARD)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many environment steps (0: no limit)")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--buffer", type=int, default=1_000_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--replay-ratio", type=float, default=1 / 64, help="gradient steps per environment step")
    parser.add_argument("--learning-starts", type=int, default=20_000)
    parser.add_argument("--target-every", type=int, default=500, help="gradient steps between target copies")
    parser.add_argument("--taus", type=int, default=8)
    parser.add_argument("--munchausen-alpha", type=float, default=0.9)
    parser.add_argument("--munchausen-tau", type=float, default=0.03)
    parser.add_argument("--per-alpha", type=float, default=0.2)
    parser.add_argument("--per-beta", type=float, default=0.4, help="annealed to 1 over the run")
    parser.add_argument("--archive-cell", type=float, default=4.0)
    parser.add_argument("--start-fraction", type=float, default=0.5)
    parser.add_argument("--segment", type=int, default=600)
    parser.add_argument("--explore-epsilon", type=float, default=0.0,
                        help="random-action probability in archive exploration episodes (not spawn or band episodes)")
    parser.add_argument("--backward", type=float, default=0.0,
                        help="share of restarts from the backward curriculum once the archive reached the star (0: off)")
    parser.add_argument("--backward-path", action="store_true",
                        help="start band episodes from snapshots of one successful run of the agent (the earliest-starting "
                             "one found) instead of any archive cell with a matching arrival time")
    parser.add_argument("--path-every", type=int, default=10, help="actions between path snapshots")
    parser.add_argument("--backward-band", type=float, default=150, help="width of the start band, in actions")
    parser.add_argument("--backward-step", type=float, default=60, help="how far the band moves back when promoted")
    parser.add_argument("--backward-promote", type=float, default=0.3, help="success rate that moves the band back")
    parser.add_argument("--backward-window", type=int, default=100, help="band episodes per promotion decision")
    parser.add_argument("--grounded-progress", type=float, default=0.1)
    parser.add_argument("--death-penalty", type=float, default=1.0)
    parser.add_argument("--idle-penalty", type=float, default=1.0)
    parser.add_argument("--metric-route", type=Path)
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-graph", action="store_true", help="run the gradient step eagerly on CUDA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/btr.pt"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--log-every", type=int, default=20_000, help="environment steps between log lines")
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-cap", type=int, default=6000)
    args = parser.parse_args()
    device = torch.device(args.device)
    metric = RouteMetric(args.metric_route, args.variant) if args.metric_route else None
    if args.evaluate:
        row = evaluate(args.evaluate, args.episodes, args.seed + 7, device, metric, args.eval_cap)
        print(json.dumps({"checkpoint": str(args.evaluate), "greedy": True, "episodes": args.episodes, **row}), flush=True)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    level, variant = derived_level(args.level, args.variant, args.reward, args.checkpoint.parent)
    table = action_table("compact21")
    n = args.num_envs
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(level, variant, n, args.seed, gpu=True)
    else:
        env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    obs_dim = env.obs_dim
    online = IQN(obs_dim, len(table), args.hidden).to(device)
    target = IQN(obs_dim, len(table), args.hidden).to(device)
    target.load_state_dict(online.state_dict())
    learner = Learner(online, target, args, device)
    replay = PrioritizedReplay(args.buffer, obs_dim, args.per_alpha)
    goal = goal_position(level, variant)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    archive = Archive(rng)
    pending = [[] for _ in range(n)]  # per-environment (obs, action, reward) awaiting their n-step return

    def distance(obs):
        return np.linalg.norm(obs[:, :3] * 50.0 - goal, axis=1)

    from_spawn = np.ones(n, dtype=bool)
    curriculum = BackwardCurriculum(args.backward_band, args.backward_step, args.backward_promote, args.backward_window)
    in_band = np.zeros(n, dtype=bool)
    trail = [[] for _ in range(n)]  # (elapsed, snapshot) of the current episode, for --backward-path
    prefix = [[] for _ in range(n)]  # path snapshots before the state the episode started from
    limit = np.full(n, args.segment)
    segment_steps = np.zeros(n, dtype=int)
    grounded_best = distance(env.observations)
    episode_closest = grounded_best.copy()
    episode_route = np.zeros(n)
    stats = {"spawn_episodes": 0, "spawn_successes": 0, "archive_episodes": 0, "archive_successes": 0}
    spawn_closest, spawn_route, losses = [], [], []
    best_distance, best_route = float(grounded_best.min()), 0.0
    log = args.log.open("w") if args.log else None
    start = time.perf_counter()
    total = grad_steps = 0
    owed = 0.0
    next_log = args.log_every
    online.reset_noise()
    while True:
        obs = env.observations.copy()
        action = act(online, torch.as_tensor(obs, device=device), args.taus, device).cpu().numpy()
        if args.explore_epsilon:  # extra exploration only in episodes that explore from the archive
            explore = ~from_spawn & ~in_band & (rng.random(n) < args.explore_epsilon)
            action[explore] = rng.integers(0, len(table), int(explore.sum()))
        _, reward, terminated, truncated, _ = env.step(table[action])
        total += n
        segment_steps += 1
        nxt = env.observations.copy()
        positions = nxt[:, :3] * 50.0
        distances = distance(nxt)
        success = (terminated | truncated) & (reward > SUCCESS_REWARD)
        alive = ~(terminated | truncated)
        cut = alive & ~from_spawn & (segment_steps >= limit)
        done = ~alive | cut
        # the explore trainer's demonstration-free shaping
        reward = reward.copy()
        reward[terminated & ~success] += 5.0 - args.death_penalty
        reward[truncated & ~terminated & ~success] -= args.idle_penalty
        if args.grounded_progress:
            grounded = alive & (nxt[:, 12] > 0.5)
            gain = np.where(grounded, np.maximum(grounded_best - distances, 0.0), 0.0)
            reward += args.grounded_progress * np.minimum(gain, 4.0)
            grounded_best = np.where(grounded, np.minimum(grounded_best, distances), grounded_best)
        best_distance = min(best_distance, float(distances[alive].min()) if alive.any() else best_distance)
        episode_closest = np.minimum(episode_closest, np.where(alive, distances, np.inf))
        if metric:
            covered = metric(positions)
            best_route = max(best_route, float(covered.max()))
            episode_route = np.maximum(episode_route, np.where(alive, covered, 0.0))
        elapsed = (1.0 - nxt[:, 17]) * max_steps
        keys = np.floor(positions / args.archive_cell).astype(int)
        health = np.rint(nxt[:, 13] * 8).astype(int)
        calm = (nxt[:, 12] > 0.5) & (nxt[:, 63] <= 0)
        for i in np.flatnonzero(alive & calm):
            archive.offer(env, int(i), tuple(keys[i]), float(elapsed[i]), float(distances[i]), int(health[i]))
        if args.backward_path:
            for i in np.flatnonzero(alive & calm & (segment_steps % args.path_every == 0)):
                trail[i].append((float(elapsed[i]), env.snapshot(int(i))))
        # n-step transitions: a full window, or everything left when the episode ends
        rows = []
        for i in range(n):
            pending[i].append((obs[i], action[i], reward[i]))
            if done[i] or len(pending[i]) == args.n_step:
                flush = range(len(pending[i])) if done[i] else range(1)
                for k in flush:
                    window = pending[i][k:]
                    ret = sum(r * args.gamma ** j for j, (_, _, r) in enumerate(window))
                    bootstrap = 0.0 if (done[i] and not cut[i]) else args.gamma ** len(window)
                    rows.append((window[0][0], window[0][1], ret, nxt[i], bootstrap))
                pending[i] = [] if done[i] else pending[i][1:]
        if rows:
            o, a, r, o2, d = zip(*rows)
            replay.add(np.stack(o), np.array(a), np.array(r, dtype=np.float32), np.stack(o2), np.array(d, dtype=np.float32))
        if done.any():
            for i in np.flatnonzero(done):
                kind = "spawn" if from_spawn[i] else "archive"
                stats[f"{kind}_episodes"] += 1
                stats[f"{kind}_successes"] += int(success[i])
                archive.solved |= bool(success[i]) and kind == "archive"
                if args.backward_path and success[i] and curriculum.offer_path(prefix[i] + trail[i]):
                    stats["paths"] = stats.get("paths", 0) + 1
                trail[i], prefix[i] = [], []
                if in_band[i]:
                    curriculum.record(success[i])
                    stats["band_episodes"] = stats.get("band_episodes", 0) + 1
                    stats["band_successes"] = stats.get("band_successes", 0) + int(success[i])
                if from_spawn[i]:
                    spawn_closest.append(float(episode_closest[i]))
                    spawn_route.append(float(episode_route[i]))
            to_spawn = done & ((rng.random(n) < args.start_fraction) | (len(archive.cells) == 0))
            if to_spawn.any():
                env.reset_done(to_spawn, seed=int(rng.integers(0, 2**31)))
            if archive.solved and args.backward and curriculum.hi is None:
                curriculum.start(archive)
            in_band[done] = False
            limit[done] = args.segment
            for i in np.flatnonzero(done & ~to_spawn):
                mask = np.zeros(n, dtype=bool)
                mask[i] = True
                entry = None
                if curriculum.hi is not None and rng.random() < args.backward / max(1e-9, 1 - args.start_fraction):
                    j = curriculum.choose_path(rng) if args.backward_path else None
                    if j is not None:
                        entry = {"snapshot": curriculum.path[j][1]}
                        prefix[i] = curriculum.path[:j + 1]
                    else:
                        entry = curriculum.choose(archive, rng)
                if entry is not None:
                    in_band[i] = True
                    limit[i] = curriculum.limit()
                else:
                    entry = archive.choose()
                env.restore(entry["snapshot"], mask)
            from_spawn[done] = to_spawn[done]
            segment_steps[done] = 0
            fresh = distance(env.observations)
            grounded_best[done] = fresh[done]
            episode_closest[done] = fresh[done]
            episode_route[done] = 0.0
        # learning
        if total >= args.learning_starts:
            if total < args.learning_starts + 10 * n:  # normalization statistics from the first transitions
                online.update_stats(torch.as_tensor(replay.obs[:replay.size], device=device))
                target.load_state_dict(online.state_dict())
            owed += n * args.replay_ratio
            elapsed_s = time.perf_counter() - start
            beta = min(1.0, args.per_beta + (1 - args.per_beta) * elapsed_s / max(args.minutes * 60, 1))
            while owed >= 1:
                owed -= 1
                index, weight = replay.sample(args.batch, beta, rng)
                batch = [replay.obs[index], replay.next_obs[index], replay.action[index], replay.reward[index],
                         replay.discount[index], weight]
                per_sample, loss = learner.step(batch, graph=total >= args.learning_starts + 10 * n)
                replay.update(index, per_sample + 1e-6)
                losses.append(loss)
                grad_steps += 1
                if grad_steps % args.target_every == 0:
                    target.load_state_dict(online.state_dict())
            online.reset_noise()
        elapsed_s = time.perf_counter() - start
        finished = (args.minutes and elapsed_s > args.minutes * 60) or (args.max_steps and total >= args.max_steps)
        if total >= next_log or finished:
            next_log += args.log_every
            record = {"transitions": total, "grad_steps": grad_steps, "minutes": round(elapsed_s / 60, 2),
                      "steps_per_second": round(total / elapsed_s), "replay": replay.size,
                      "loss": round(float(np.mean(losses[-200:])), 4) if losses else None,
                      "archive_cells": len(archive.cells), "closest_goal_distance_m": round(best_distance, 2),
                      "max_route_fraction_metric": round(best_route, 4) if metric else None,
                      "spawn_recent_closest_m": round(float(np.mean(spawn_closest[-200:])), 2) if spawn_closest else None,
                      "spawn_best_closest_m": round(float(np.min(spawn_closest)), 2) if spawn_closest else None,
                      "spawn_recent_route_metric": round(float(np.mean(spawn_route[-200:])), 4) if metric and spawn_route else None,
                      "spawn_best_route_metric": round(float(np.max(spawn_route)), 4) if metric and spawn_route else None,
                      "band": [round(curriculum.lo), round(curriculum.hi)] if curriculum.hi is not None else None,
                      "band_moves": curriculum.moves,
                      "path": [round(curriculum.path[0][0]), round(curriculum.path[-1][0])] if curriculum.path else None,
                      **stats}
            print(json.dumps(record), flush=True)
            if log:
                log.write(json.dumps(record) + "\n")
                log.flush()
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": online.state_dict(), "obs_dim": obs_dim, "hidden": args.hidden, "level": str(level),
                        "variant": variant, "reward": args.reward, "transitions": total}, args.checkpoint)
        if finished:
            break
    archive.close()
    env.close()


if __name__ == "__main__":
    main()
