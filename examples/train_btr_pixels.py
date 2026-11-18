"""BTR-style value-based agent, pure vision: stacked `BatchEnv.render` frames, no 64-float vector.

    python examples/train_btr_pixels.py --level levels/sweet_sweet_original.json --variant scenario_1 \
        --size 84 --num-envs 256 --minutes 240 --checkpoint runs/sweet/rl/btr_pixels_84.pt --log runs/sweet/rl/btr_pixels_84.jsonl

No demonstrations, no start-state archive and no curriculum: every episode restarts at the level's spawn
(`env.reset_done`), so a success has to come from the spawn by construction. The reward replaces the native
per-action reward entirely with three terms, read from the 64-float observation (not from pixels, which the
agent never sees labelled): `--coin-reward` once per coin picked up (observation index 14), `--star-reward`
once when the episode succeeds (the native success bonus always exceeds `SUCCESS_REWARD`, used only to detect
the event), and `--damage-penalty` each time health drops (index 13). There is no separate death penalty: dying
only costs whatever health it took to die. `--idle-steps` configures a derived copy of the level so an episode
that makes no native progress (approach to the star, a pickup) truncates instead of running to `max_steps`; it
does not add anything to the reward used for training.

The agent is BTR-style (Clark et al., 2024, "Beyond The Rainbow"): IQN quantile values with Munchausen targets,
n-step returns, prioritized replay (stored as uint8 frames to keep the buffer in memory), noisy dueling heads
(no epsilon-greedy), and the gradient step captured in a CUDA graph. It shares `NoisyLinear`, `Learner`,
`PrioritizedReplay`, `quantile_huber` and `act` with the vector agent in `train_btr.py`; the only difference is
`PixelIQN`'s CNN torso (a Nature-style CNN, not BTR's Impala encoder) in place of an MLP on the state vector.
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
from train_btr import NoisyLinear, Learner, PrioritizedReplay, quantile_huber, act  # noqa: E402
from train_ppo_explore import derived_level  # noqa: E402

SUCCESS_REWARD = 20.0  # the native success bonus (+25) always exceeds this; a star adds +10 on top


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


def evaluate(checkpoint, episodes, seed, device, cap):
    """Greedy (mean noisy weights) success rate and coin count from the spawn."""
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    a = saved["args"]
    table = action_table("compact21")
    model = PixelIQN(a["channels"] * a["stack"], a["size"], len(table), a["hidden"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    model.set_noisy(False)
    with BatchEnv(saved["level"], variant=saved["variant"], num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        frames = torch.as_tensor(env.render(a["size"], a["size"], a["channels"]), device=device).permute(0, 3, 1, 2)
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
            coins[live] = np.maximum(coins[live], np.rint(env.observations[live, 14] * 100).astype(np.int64))
            newly = live & (terminated | truncated)
            success |= newly & (native_reward > SUCCESS_REWARD)
            done |= newly
            if done.all():
                break
            fresh = torch.as_tensor(env.render(a["size"], a["size"], a["channels"]), device=device).permute(0, 3, 1, 2)
            stack = torch.cat([stack[:, a["channels"]:], fresh], dim=1)
    return {"success_rate": float(success.mean()), "mean_success_steps": float(steps[success].mean()) if success.any() else None,
            "mean_coins": float(coins.mean()), "max_coins": int(coins.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--idle-steps", type=int, default=600,
                        help="native idle truncation (approach/pickup progress), 0 to disable; adds nothing to the reward")
    parser.add_argument("--size", type=int, default=84)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many environment steps (0: no limit)")
    parser.add_argument("--buffer", type=int, default=50_000, help="much smaller than the vector agent: frames are big")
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
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-graph", action="store_true", help="run the gradient step eagerly on CUDA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/btr_pixels.pt"))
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
        row = evaluate(args.evaluate, args.episodes, args.seed + 7, device, args.eval_cap)
        print(json.dumps({"checkpoint": str(args.evaluate), "episodes": args.episodes, **row}), flush=True)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    reward_config = {"idle_steps": args.idle_steps} if args.idle_steps else {}
    level, variant = derived_level(args.level, args.variant, reward_config, args.checkpoint.parent)
    table = action_table("compact21")
    n = args.num_envs
    channels = 3 if args.rgb else 1
    env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    obs_shape = (channels * args.stack, args.size, args.size)
    online = PixelIQN(channels * args.stack, args.size, len(table), args.hidden).to(device)
    target = PixelIQN(channels * args.stack, args.size, len(table), args.hidden).to(device)
    target.load_state_dict(online.state_dict())
    learner = Learner(online, target, args, device, obs_shape=obs_shape, obs_dtype=torch.uint8)
    replay = PrioritizedReplay(args.buffer, obs_shape, args.per_alpha, dtype=np.uint8)
    pending = [[] for _ in range(n)]  # per-environment (frame stack, action, reward) awaiting their n-step return

    frame_buffer = None

    def render():
        nonlocal frame_buffer
        frame_buffer = env.render(args.size, args.size, channels, out=frame_buffer)
        return torch.as_tensor(frame_buffer, device=device).permute(0, 3, 1, 2)

    stack = render().repeat(1, args.stack, 1, 1)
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
        success = done & (native_reward > SUCCESS_REWARD)
        coin_gain = np.maximum(coins_now - prev_coins, 0)
        reward = (args.coin_reward * coin_gain + args.star_reward * success.astype(np.float32)
                  - args.damage_penalty * (health_now < prev_health).astype(np.float32))
        prev_coins, prev_health = coins_now, health_now
        coin_pickups += int(coin_gain.sum())

        if done.any():
            env.reset_done(done, seed=int(rng.integers(0, 2**31)))
            prev_coins[done] = np.rint(env.observations[done, 14] * 100).astype(np.int64)
            prev_health[done] = np.rint(env.observations[done, 13] * 8).astype(np.int64)
        fresh = render()  # one render call: already reflects the reset for done slots (matches train_ppo_pixels.py)
        new_stack = torch.cat([stack[:, channels:], fresh], dim=1)
        if done.any():  # new episodes start with a full stack of their first frame
            mask = torch.as_tensor(done, device=device)
            new_stack[mask] = fresh[mask].repeat(1, args.stack, 1, 1)

        stack_cpu, new_stack_cpu = stack.to(torch.uint8).cpu().numpy(), new_stack.to(torch.uint8).cpu().numpy()
        rows = []
        for i in range(n):
            pending[i].append((stack_cpu[i], action[i], reward[i]))
            if done[i] or len(pending[i]) == args.n_step:
                flush = range(len(pending[i])) if done[i] else range(1)
                for k in flush:
                    window = pending[i][k:]
                    ret = sum(r * args.gamma ** j for j, (_, _, r) in enumerate(window))
                    bootstrap = 0.0 if done[i] else args.gamma ** len(window)
                    rows.append((window[0][0], window[0][1], ret, new_stack_cpu[i], bootstrap))
                pending[i] = [] if done[i] else pending[i][1:]
        if rows:
            o, a, r, o2, d = zip(*rows)
            replay.add(np.stack(o), np.array(a), np.array(r, dtype=np.float32), np.stack(o2), np.array(d, dtype=np.float32))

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
        done_run = (args.minutes and elapsed_s > args.minutes * 60) or (args.max_steps and total >= args.max_steps)
        if total >= next_log or done_run:
            next_log += args.log_every
            record = {"transitions": total, "grad_steps": grad_steps, "minutes": round(elapsed_s / 60, 2),
                      "steps_per_second": round(total / elapsed_s), "replay": replay.size,
                      "loss": round(float(np.mean(losses[-200:])), 4) if losses else None,
                      "episodes": finished, "successes": successes,
                      "success_rate_recent": round(float(np.mean(success_history[-200:])), 4) if success_history else None,
                      "coin_pickups": coin_pickups, "mean_return_recent": round(float(np.mean(returns[-200:])), 3) if returns else None}
            print(json.dumps(record), flush=True)
            if log:
                log.write(json.dumps(record) + "\n")
                log.flush()
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            saved_args = {"size": args.size, "stack": args.stack, "channels": channels, "hidden": args.hidden}
            torch.save({"model": online.state_dict(), "args": saved_args, "level": str(level), "variant": variant,
                        "transitions": total}, args.checkpoint)
        if done_run:
            break
    env.close()


if __name__ == "__main__":
    main()
