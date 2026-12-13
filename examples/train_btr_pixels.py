"""BTR-style value-based agent, pure vision: stacked `BatchEnv.render` frames, no 64-float vector.

    python examples/train_btr_pixels.py --level levels/sweet_sweet_original.json --variant scenario_1 \
        --size 84 --num-envs 256 --minutes 240 --checkpoint runs/sweet/rl/btr_pixels_84.pt --log runs/sweet/rl/btr_pixels_84.jsonl

`--resume OLD_CHECKPOINT.pt` continues from an interrupted run's learned weights (and its novelty visit counts,
if any): the optimizer's own state, the replay buffer and the episode/coin counters all restart fresh, since
only the model weights and novelty counts are saved. The checkpoint's "transitions" field (and the log's
"resumed_from_transitions") keep tracking the true cumulative total across the resumed run.

No demonstrations, no start-state archive and no curriculum: every episode restarts at the level's spawn
(`env.reset_done`), so a success has to come from the spawn by construction. The reward replaces the native
per-action reward entirely with three terms, read from the 64-float observation (not from pixels, which the
agent never sees labelled): `--coin-reward` once per coin picked up (observation index 14), `--star-reward`
once when the native terminal success flag is set, and `--damage-penalty` each
time health drops (index 13). There is no separate death penalty: dying
only costs whatever health it took to die. `--novelty-bonus` adds `PositionNovelty`, a count-based exploration
bonus for newly entered world-space cells (off by default; still no demonstration, only the agent's own visited
positions). `--idle-steps` configures a derived copy of the level so an episode that makes no native progress
(approach to the star, a pickup) truncates instead of running to `max_steps`; it does not add anything to the
reward used for training.

The agent is BTR-style (Clark et al., 2024, "Beyond The Rainbow"): IQN quantile values with Munchausen targets,
n-step returns, prioritized replay, noisy dueling heads (no epsilon-greedy), and the gradient step captured in a
CUDA graph. It shares `NoisyLinear`, `Learner`, `quantile_huber` and `act` with the vector agent in `train_btr.py`;
the two differences are `PixelIQN`'s CNN torso (a Nature-style CNN, not BTR's Impala encoder) in place of an MLP
on the state vector, and `FrameReplay` in place of `PrioritizedReplay`.

Why a different replay buffer: a stacked-frame transition is `stack` times bigger than a 64-float vector, and
storing both `obs` and `next_obs` doubles that again. A buffer sized like the vector agent's (1,000,000
transitions) would need tens of gigabytes of host RAM; one sized to fit comfortably (tens of thousands of
transitions) shared as one global FIFO across hundreds of parallel environments retains only a few hundred real
steps in total — far too little to keep a rare coin or star transition alive long enough to be sampled more than
once. `FrameReplay` stores each real frame exactly once, in a small ring buffer *per environment* (so a busy
environment cannot evict a quiet one's rare success), and reconstructs a `stack`-frame window on sampling by
looking back within that environment's own episode (padded with repeats of the episode's first frame, exactly
like the live rollout's own stacking). This is the standard frame-deduplication trick for frame-stacked replay,
adapted to vectorized parallel environments by partitioning the ring by environment instead of sharing one.
"""
from __future__ import annotations

import argparse
import hashlib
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
from mario_rl.pixels import BatchPixelSource  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402
from train_btr import NoisyLinear, Learner, quantile_huber, act  # noqa: E402
from train_ppo_explore import derived_level  # noqa: E402

from mario_rl.terminal import native_successes  # noqa: E402


class PositionNovelty:
    """Count-based exploration bonus: `bonus / sqrt(1 + visits)` the first time each environment enters a
    world-space cell in the current episode, where `visits` is how many times *any* environment has ever
    entered that cell before (so the bonus decays globally as a region gets explored, not just per episode).

    This is the ingredient that unstuck an otherwise identical reward (segment/coin reward plus a completion
    bonus, no demonstration) in an unrelated from-scratch SMG training run: without it the policy froze
    pressing one action in place; with it, exploration kept advancing past that freeze. It adds nothing
    demonstration-derived — only the agent's own visited positions.
    """

    def __init__(self, num_envs, bonus, cell, vertical_cell):
        self.num_envs, self.bonus, self.cell, self.vertical_cell = num_envs, bonus, cell, vertical_cell
        self.visits = {}  # cell key -> global visit count
        self.episode_cells = [set() for _ in range(num_envs)]

    def reward(self, positions, alive):
        """`positions`: (n, 3) world-space xyz. Returns a (n,) float32 array, 0 for a cell already seen this
        episode (by that environment) or for a non-alive slot."""
        out = np.zeros(self.num_envs, dtype=np.float32)
        keys = np.stack([np.floor(positions[:, 0] / self.cell), np.floor(positions[:, 1] / self.vertical_cell),
                         np.floor(positions[:, 2] / self.cell)], axis=1).astype(np.int64)
        for i in np.flatnonzero(alive):
            key = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]))
            if key in self.episode_cells[i]:
                continue
            self.episode_cells[i].add(key)
            visits = self.visits.get(key, 0)
            out[i] = self.bonus / math.sqrt(1 + visits)
            self.visits[key] = visits + 1
        return out

    def end_episode(self, env_indices):
        for i in env_indices:
            self.episode_cells[i] = set()


class PixelIQN(nn.Module):
    """Nature-style CNN torso -> cosine tau embedding -> dueling noisy heads; quantiles (batch, taus, actions)."""

    def __init__(self, channels, size, actions, hidden=512, embedding=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, channels, size, size)).shape[1]
        self.proj = nn.Linear(flat, hidden)
        self.embed = nn.Linear(embedding, hidden)
        self.register_buffer("freqs", torch.arange(embedding, dtype=torch.float32) * math.pi)
        self.value = nn.ModuleList([NoisyLinear(hidden, hidden), NoisyLinear(hidden, 1)])
        self.advantage = nn.ModuleList([NoisyLinear(hidden, hidden), NoisyLinear(hidden, actions)])

    def noisy_layers(self):
        return [m for m in self.modules() if isinstance(m, NoisyLinear)]

    def reset_noise(self):
        for layer in self.noisy_layers():
            layer.reset_noise()

    def set_noisy(self, flag):
        for layer in self.noisy_layers():
            layer.noisy = flag

    def update_stats(self, batch):
        pass  # frames are normalized by /255 inside forward; nothing to track (kept for a common call site)

    def forward(self, frames, taus):
        h = F.relu(self.proj(self.cnn(frames.float() / 255.0)))
        phi = F.relu(self.embed(torch.cos(taus.unsqueeze(-1) * self.freqs)))  # (b, n, hidden)
        z = h.unsqueeze(1) * phi
        v = self.value[1](F.relu(self.value[0](z)))
        a = self.advantage[1](F.relu(self.advantage[0](z)))
        return v + a - a.mean(-1, keepdim=True)


class FrameReplay:
    """Prioritized replay for stacked frames, with one small ring buffer per environment.

    Each real environment step writes exactly one new frame per environment, via `write`. A transition's
    "current" and "next" sides are given as `(environment, column, episode_step)` triples (`sample` reconstructs
    the actual `stack`-frame window from them); `episode_step` is how many real frames that environment had
    written in its current episode when that frame was recorded, used to clamp the lookback at an episode's
    start instead of reading into the previous episode. A terminal transition's "next" side may point at the
    next episode's first frame (discount 0 makes its content unused, so this is harmless, not incorrect).
    """

    def __init__(self, num_envs, per_env_capacity, stack, channels, height, width, alpha, dtype=np.uint8):
        self.num_envs, self.cap, self.stack, self.channels, self.alpha = num_envs, per_env_capacity, stack, channels, alpha
        self.frames = np.zeros((num_envs, per_env_capacity, channels, height, width), dtype=dtype)
        self.write_cursor = np.zeros(num_envs, dtype=np.int64)
        self.episode_step = np.zeros(num_envs, dtype=np.int64)  # frames written so far in the current episode
        self.capacity = num_envs * per_env_capacity
        size = 1
        while size < self.capacity:
            size *= 2
        self.leaves = size
        self.tree = np.zeros(2 * size)
        for name in ("env", "cur_col", "cur_step", "next_col", "next_step", "action"):
            setattr(self, name, np.zeros(self.capacity, dtype=np.int64))
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.discount = np.zeros(self.capacity, dtype=np.float32)
        self.cursor, self.size, self.max_priority = 0, 0, 1.0

    def seed(self, frames):
        """The very first frame of every environment, before any action (no transition is recorded)."""
        self.frames[np.arange(self.num_envs), self.write_cursor] = frames
        self.write_cursor = (self.write_cursor + 1) % self.cap
        self.episode_step[:] = 0

    def write(self, frames):
        """Writes this step's new frame for every environment; returns each one's (cur_col, cur_step, next_col,
        next_step), anchoring a transition from the previous frame to this one (the caller supplies action,
        reward, discount, and must call `end_episode` for any environment whose episode ends at this step)."""
        cols = self.write_cursor
        cur_col, cur_step = (cols - 1) % self.cap, self.episode_step.copy()
        next_step = cur_step + 1
        self.frames[np.arange(self.num_envs), cols] = frames
        self.write_cursor = (cols + 1) % self.cap
        self.episode_step = next_step
        return cur_col, cur_step, cols.copy(), next_step

    def end_episode(self, env_indices):
        """Call once per environment right after `write`, for environments whose episode ended this step."""
        self.episode_step[env_indices] = 0

    def _set(self, index, priority):
        node = index + self.leaves
        self.tree[node] = priority
        node = np.unique(node // 2)
        while node[0] >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            if node[0] == 1:
                break
            node = np.unique(node // 2)

    def add(self, env, cur_col, cur_step, action, reward, next_col, next_step, discount):
        k = len(env)
        index = (self.cursor + np.arange(k)) % self.capacity
        self.env[index], self.cur_col[index], self.cur_step[index] = env, cur_col, cur_step
        self.next_col[index], self.next_step[index] = next_col, next_step
        self.action[index], self.reward[index], self.discount[index] = action, reward, discount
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

    def _stack(self, env, col, step):
        age_back = np.arange(self.stack - 1, -1, -1)  # [stack-1, ..., 1, 0]: oldest-to-newest offsets
        clamped = np.minimum(age_back[None, :], step[:, None])  # clamp at the episode's own start
        cols = (col[:, None] - clamped) % self.cap
        frames = self.frames[env[:, None], cols]  # (batch, stack, channels, height, width)
        # Merge (stack, channels) into one axis, oldest frame's channels first, matching how the live rollout
        # concatenates planes (`torch.cat([stack[:, channels:], fresh], dim=1)`, shifting left by `channels`).
        b, s, c, h, w = frames.shape
        return frames.reshape(b, s * c, h, w)

    def batch(self, index):
        """(obs, next_obs, action, reward, discount) for the sampled `index`, obs/next_obs as uint8 frame stacks."""
        env = self.env[index]
        return (self._stack(env, self.cur_col[index], self.cur_step[index]),
                self._stack(env, self.next_col[index], self.next_step[index]),
                self.action[index], self.reward[index], self.discount[index])


def evaluate(checkpoint, episodes, seed, device, cap, *, level_override=None, pixel_backend=None, visual_randomization=False):
    target = torch.device(device)
    devices = (
        [target.index if target.index is not None else torch.cuda.current_device()]
        if target.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        return _evaluate(
            checkpoint,
            episodes,
            seed,
            device,
            cap,
            level_override,
            pixel_backend=pixel_backend,
            visual_randomization=visual_randomization,
        )


def _evaluate(checkpoint, episodes, seed, device, cap, level_override, *, pixel_backend=None, visual_randomization=False):
    """Greedy (mean noisy weights) success rate and coin count from the spawn."""
    if episodes < 1 or cap < 1:
        raise ValueError("Use positive evaluation counts")
    checkpoint = Path(checkpoint)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    a = saved["args"]
    backend = pixel_backend or a.get("pixel_backend", "native")
    table = action_table("compact21")
    model = PixelIQN(a["channels"] * a["stack"], a["size"], len(table), a["hidden"]).to(
        device
    )
    model.load_state_dict(saved["model"])
    model.eval()
    model.set_noisy(False)
    level = Path(level_override or saved["level"])
    if not level.is_absolute():
        level = ROOT / level
    level_hash = hashlib.sha256(level.read_bytes()).hexdigest()
    with BatchEnv(level, variant=saved["variant"], num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        source = BatchPixelSource(
            env,
            level,
            saved["variant"],
            a["size"],
            a["channels"],
            device,
            backend=backend,
            visual_randomization=visual_randomization,
            seed=seed,
        )
        frames = source.render()
        stack = frames.repeat(1, a["stack"], 1, 1)
        done = np.zeros(episodes, dtype=bool)
        success = np.zeros(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=int)
        coins = np.zeros(episodes, dtype=np.int64)
        for _ in range(cap):
            action = act(model, stack, 32, device).cpu().numpy()
            _, native_reward, terminated, truncated, _ = env.step(table[action])
            live = ~done
            steps[live] += 1
            coins[live] = np.maximum(
                coins[live], np.rint(env.observations[live, 14] * 100).astype(np.int64)
            )
            newly = live & (terminated | truncated)
            success |= native_successes(env, newly)
            done |= newly
            if done.all():
                break
            fresh = source.render()
            stack = torch.cat([stack[:, a["channels"] :], fresh], dim=1)
        native_hash = hashlib.sha256(env.library_path.read_bytes()).hexdigest()
    if (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash
        or hashlib.sha256(level.read_bytes()).hexdigest() != level_hash
    ):
        raise RuntimeError("Frozen evaluation inputs changed")
    return {
        "successes": int(success.sum()),
        "episodes": episodes,
        "success_rate": float(success.mean()),
        "mean_success_steps": float(steps[success].mean()) if success.any() else None,
        "mean_steps": float(steps.mean()),
        "externally_capped": int((~done).sum()),
        "step_cap": cap,
        "mean_coins": float(coins.mean()),
        "max_coins": int(coins.max()),
        "seed": seed,
        "policy": "greedy mean weights, seeded IQN quantiles",
        "start": "full_spawn",
        "archive_starts_used": False,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_transitions": saved.get("transitions"),
        "evaluation_level_sha256": level_hash,
        "historical_training_level_hash_available": "level_sha256" in saved,
        "training_level_sha256": saved.get("level_sha256"),
        "level_overridden": level_override is not None,
        "native_library_sha256": native_hash,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--idle-steps", type=int, default=600,
                        help="native idle truncation (approach/pickup progress), 0 to disable; adds nothing to the reward")
    parser.add_argument("--size", type=int, default=84)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--pixel-backend", choices=("native", "cuda", "cuda-reference"), default="native",
                        help="pixel rasterizer backend for frame collection ('native' CPU, 'cuda' mrl_scene GPU, or 'cuda-reference' JSON GPU)")
    parser.add_argument("--game-visuals", action="store_true",
                        help="Use the articulated native renderer, contact shadows and local motion profiles")
    parser.add_argument("--avatar-visuals", action="store_true",
                        help="draw Mario's facing-direction marker in rendered pixel frames (opt-in; off by default)")
    parser.add_argument("--visual-randomization", action="store_true",
                        help="apply seeded per-episode visual domain randomization to rendered frames")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many environment steps (0: no limit)")
    parser.add_argument("--per-env-buffer", type=int, default=1536,
                        help="frames of history kept per environment (see the module docstring on FrameReplay)")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--replay-ratio", type=float, default=1 / 64, help="gradient steps per environment step")
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--target-every", type=int, default=500, help="gradient steps between target copies")
    parser.add_argument("--taus", type=int, default=8)
    parser.add_argument("--munchausen-alpha", type=float, default=0.9)
    parser.add_argument("--munchausen-tau", type=float, default=0.03)
    parser.add_argument("--per-alpha", type=float, default=0.2)
    parser.add_argument("--per-beta", type=float, default=0.4, help="annealed to 1 over the run")
    parser.add_argument("--coin-reward", type=float, default=20.0, help="reward for each coin picked up")
    parser.add_argument("--star-reward", type=float, default=50.0, help="reward for completing the level")
    parser.add_argument("--damage-penalty", type=float, default=1.0, help="cost of each hit that lowers health")
    parser.add_argument("--novelty-bonus", type=float, default=0.0,
                        help="count-based exploration bonus per newly entered world-space cell (0: off); see PositionNovelty")
    parser.add_argument("--novelty-cell", type=float, default=2.0, help="horizontal cell size in metres")
    parser.add_argument("--novelty-vertical-cell", type=float, default=2.0, help="vertical cell size in metres")
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-graph", action="store_true", help="run the gradient step eagerly on CUDA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/btr_pixels.pt"))
    parser.add_argument("--resume", type=Path,
                        help="continue from this checkpoint's model weights and novelty visit counts (the optimizer "
                             "state, replay buffer and episode counters all restart fresh)")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--log-every", type=int, default=20_000, help="environment steps between log lines")
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-cap", type=int, default=6000)
    args = parser.parse_args()
    if args.size < 36:
        parser.error("--size must be at least 36 for the CNN's three convolutions")
    device = torch.device(args.device)
    if args.evaluate:
        row = evaluate(
            args.evaluate,
            args.episodes,
            args.seed + 7,
            device,
            args.eval_cap,
            pixel_backend=args.pixel_backend,
            visual_randomization=args.visual_randomization,
        )
        print(json.dumps({"checkpoint": str(args.evaluate), "episodes": args.episodes, **row}), flush=True)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    reward_config = {"idle_steps": args.idle_steps} if args.idle_steps else {}
    level, variant = derived_level(args.level, args.variant, reward_config, args.checkpoint.parent)
    if args.game_visuals and args.pixel_backend == "cuda-reference":
        raise ValueError("--game-visuals needs the native or cuda scene backend")
    if args.avatar_visuals or args.game_visuals:
        data = json.loads(Path(level).read_text(encoding="utf-8-sig"))
        if args.game_visuals:
            from mario_rl.game_visuals import enable
            enable(data)
        else:
            data["avatar_visuals"] = True
        level = Path(args.checkpoint.parent) / f"{Path(level).stem}_{'game_visuals' if args.game_visuals else 'avatar_visuals'}.json"
        level.write_text(json.dumps(data), encoding="utf-8")
    level_sha256 = hashlib.sha256(Path(level).read_bytes()).hexdigest()
    table = action_table("compact21")
    n = args.num_envs
    channels = 3 if args.rgb else 1
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(level, variant, n, args.seed, gpu=True)
    else:
        env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    obs_shape = (channels * args.stack, args.size, args.size)
    online = PixelIQN(channels * args.stack, args.size, len(table), args.hidden).to(device)
    resumed_from = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        online.load_state_dict(checkpoint["model"])
        resumed_from = int(checkpoint.get("transitions", 0))
    target = PixelIQN(channels * args.stack, args.size, len(table), args.hidden).to(device)
    target.load_state_dict(online.state_dict())
    learner = Learner(online, target, args, device, obs_shape=obs_shape, obs_dtype=torch.uint8)
    replay = FrameReplay(n, args.per_env_buffer, args.stack, channels, args.size, args.size, args.per_alpha)
    pending = [[] for _ in range(n)]  # per-environment (cur_col, cur_step, action, reward) awaiting their n-step return
    novelty = PositionNovelty(n, args.novelty_bonus, args.novelty_cell, args.novelty_vertical_cell) if args.novelty_bonus else None
    if novelty is not None and args.resume and checkpoint.get("novelty_visits"):
        novelty.visits = dict(checkpoint["novelty_visits"])
    novelty_paid = 0.0

    pixel_source = BatchPixelSource(
        env,
        level,
        variant,
        args.size,
        channels,
        device,
        backend=args.pixel_backend,
        visual_randomization=args.visual_randomization,
        seed=args.seed,
    )

    def render():
        return pixel_source.render()

    first_frames = render()
    replay.seed(first_frames.to(torch.uint8).cpu().numpy())
    stack = first_frames.repeat(1, args.stack, 1, 1)
    prev_coins = np.rint(env.observations[:, 14] * 100).astype(np.int64)
    prev_health = np.rint(env.observations[:, 13] * 8).astype(np.int64)
    episode_return = np.zeros(n)
    finished, successes, returns, success_history, coin_pickups, losses = 0, 0, [], [], 0, []
    log = args.log.open("w") if args.log else None
    start = time.perf_counter()
    total = grad_steps = 0
    owed = 0.0
    next_log = args.log_every
    online.reset_noise()
    while True:
        action = act(online, stack, args.taus, device).cpu().numpy()
        _, native_reward, terminated, truncated, _ = env.step(table[action])
        total += n
        done = terminated | truncated
        coins_now = np.rint(env.observations[:, 14] * 100).astype(np.int64)
        health_now = np.rint(env.observations[:, 13] * 8).astype(np.int64)
        success = native_successes(env, done)
        coin_gain = np.maximum(coins_now - prev_coins, 0)
        reward = (args.coin_reward * coin_gain + args.star_reward * success.astype(np.float32)
                  - args.damage_penalty * (health_now < prev_health).astype(np.float32))
        if novelty is not None:
            bonus = novelty.reward(env.observations[:, :3] * 50.0, ~done)
            reward += bonus
            novelty_paid += float(bonus.sum())
        prev_coins, prev_health = coins_now, health_now
        coin_pickups += int(coin_gain.sum())

        if done.any():
            if novelty is not None:
                novelty.end_episode(np.flatnonzero(done))
            env.reset_done(done, seed=int(rng.integers(0, 2**31)))
            pixel_source.reset_done(done)
            prev_coins[done] = np.rint(env.observations[done, 14] * 100).astype(np.int64)
            prev_health[done] = np.rint(env.observations[done, 13] * 8).astype(np.int64)
        fresh = render()  # one render call: already reflects the reset for done slots (matches train_ppo_pixels.py)
        new_stack = torch.cat([stack[:, channels:], fresh], dim=1)
        if done.any():  # new episodes start with a full stack of their first frame
            mask = torch.as_tensor(done, device=device)
            new_stack[mask] = fresh[mask].repeat(1, args.stack, 1, 1)

        cur_col, cur_step, next_col, next_step = replay.write(fresh.to(torch.uint8).cpu().numpy())
        if done.any():
            replay.end_episode(np.flatnonzero(done))
        env_ids = np.arange(n)
        rows = []
        for i in range(n):
            pending[i].append((int(cur_col[i]), int(cur_step[i]), int(action[i]), float(reward[i])))
            if done[i] or len(pending[i]) == args.n_step:
                flush = range(len(pending[i])) if done[i] else range(1)
                for k in flush:
                    window = pending[i][k:]
                    ret = sum(r * args.gamma ** j for j, (_, _, _, r) in enumerate(window))
                    bootstrap = 0.0 if done[i] else args.gamma ** len(window)
                    w_cur_col, w_cur_step, w_action, _ = window[0]
                    rows.append((i, w_cur_col, w_cur_step, w_action, ret, int(next_col[i]), int(next_step[i]), bootstrap))
                pending[i] = [] if done[i] else pending[i][1:]
        if rows:
            e, cc, cs, a, r, nc, ns, d = zip(*rows)
            replay.add(np.array(e), np.array(cc), np.array(cs), np.array(a), np.array(r, dtype=np.float32),
                       np.array(nc), np.array(ns), np.array(d, dtype=np.float32))

        episode_return += reward
        if done.any():
            for i in np.flatnonzero(done):
                finished += 1
                successes += int(success[i])
                success_history.append(int(success[i]))
                returns.append(float(episode_return[i]))
                episode_return[i] = 0.0
        stack = new_stack

        if total >= args.learning_starts:
            owed += n * args.replay_ratio
            elapsed_s = time.perf_counter() - start
            beta = min(1.0, args.per_beta + (1 - args.per_beta) * elapsed_s / max(args.minutes * 60, 1))
            while owed >= 1:
                owed -= 1
                index, weight = replay.sample(args.batch, beta, rng)
                obs, next_obs, a, r, d = replay.batch(index)
                per_sample, loss = learner.step([obs, next_obs, a, r, d, weight],
                                                 graph=total >= args.learning_starts + 10 * n)
                replay.update(index, per_sample + 1e-6)
                losses.append(loss)
                grad_steps += 1
                if grad_steps % args.target_every == 0:
                    target.load_state_dict(online.state_dict())
            online.reset_noise()
        elapsed_s = time.perf_counter() - start
        done_run = (args.minutes and elapsed_s > args.minutes * 60) or (args.max_steps and total >= args.max_steps)
        if total >= next_log or done_run:
            next_log += args.log_every
            record = {"transitions": total, "grad_steps": grad_steps, "minutes": round(elapsed_s / 60, 2),
                      "steps_per_second": round(total / elapsed_s), "replay": replay.size,
                      "loss": round(float(np.mean(losses[-200:])), 4) if losses else None,
                      "episodes": finished, "successes": successes,
                      "success_rate_recent": round(float(np.mean(success_history[-200:])), 4) if success_history else None,
                      "coin_pickups": coin_pickups, "mean_return_recent": round(float(np.mean(returns[-200:])), 3) if returns else None,
                      "novelty_cells_visited": len(novelty.visits) if novelty is not None else None,
                      "novelty_paid": round(novelty_paid, 2) if novelty is not None else None,
                      "resumed_from_transitions": resumed_from}
            print(json.dumps(record), flush=True)
            if log:
                log.write(json.dumps(record) + "\n")
                log.flush()
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            saved_args = {
                "size": args.size,
                "stack": args.stack,
                "channels": channels,
                "hidden": args.hidden,
                "pixel_backend": args.pixel_backend,
                "avatar_visuals": args.avatar_visuals,
                "game_visuals": args.game_visuals,
                "visual_randomization": args.visual_randomization,
            }
            torch.save({"model": online.state_dict(), "level_sha256": level_sha256, "args": saved_args, "level": str(level), "variant": variant,
                        "transitions": (resumed_from or 0) + total,
                        "novelty_visits": dict(novelty.visits) if novelty is not None else None}, args.checkpoint)
        if done_run:
            break
    env.close()


if __name__ == "__main__":
    main()
