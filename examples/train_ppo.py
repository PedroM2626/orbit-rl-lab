"""Small PPO baseline over native batches, with proper timeout bootstrapping.

    pip install -e "python[train]"
    cargo build --release
    python examples/train_ppo.py --level levels/tick_tock_clock.json

This is a baseline, not a claim that the supplied budget solves the courses.
The simulator runs on CPU. CUDA moves policy tensors across the CPU/GPU boundary.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

if __package__:
    from .reference_adapter import DEFAULT_ROM, OBSERVATION_LAYOUTS, make_env
else:
    from reference_adapter import DEFAULT_ROM, OBSERVATION_LAYOUTS, make_env


class ActorCritic(nn.Module):
    """Actor-critic with an optional running observation normalizer.

    Normalizer buffers live in the checkpoint, so evaluation reproduces training
    inputs. Callers feed raw observations through :meth:`normalize` first; it is
    the identity until `normalize_obs` is switched on (older checkpoints).
    """

    def __init__(self, obs_dim, action_dim, hidden=128, log_std_init=-0.5):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("obs_norm_enabled", torch.tensor(0.0))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def load_checkpoint_state(self, state):
        """Strict load that tolerates checkpoints saved before the normalizer existed."""
        legacy = {"obs_mean", "obs_var", "obs_count", "obs_norm_enabled"}
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or set(missing) - legacy:
            raise RuntimeError(f"Checkpoint does not match the model: missing={missing} unexpected={unexpected}")

    def update_obs_stats(self, batch):
        """Parallel Welford update from a (N, obs_dim) batch; enables normalization."""
        batch = batch.detach().to(self.obs_mean.dtype)
        n = batch.shape[0]
        if n == 0:
            return
        mean, var = batch.mean(0), batch.var(0, unbiased=False)
        delta = mean - self.obs_mean
        total = self.obs_count + n
        self.obs_mean += delta * n / total
        m2 = self.obs_var * self.obs_count + var * n + delta.square() * self.obs_count * n / total
        self.obs_var.copy_(m2 / total)
        self.obs_count.copy_(total)
        self.obs_norm_enabled.fill_(1.0)

    def normalize(self, observations):
        if not bool(self.obs_norm_enabled):
            return observations
        return ((observations - self.obs_mean) / (self.obs_var + 1e-8).sqrt()).clamp(-10, 10)

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    def policy(self, observations, raw_actions=None):
        distribution = Normal(self.actor(observations), self.log_std.clamp(-5, 2).exp())
        if raw_actions is None:
            raw_actions = distribution.sample()
        # Stable log |d tanh(z) / dz|; retain pre-squash actions for PPO ratios.
        correction = 2 * (math.log(2) - raw_actions - nn.functional.softplus(-2 * raw_actions))
        log_prob = (distribution.log_prob(raw_actions) - correction).sum(-1)
        # Base Gaussian entropy is an inexpensive exploration regularizer.
        entropy = distribution.entropy().sum(-1)
        return raw_actions.tanh(), raw_actions, log_prob, entropy


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["rust", "sm64"], default="rust")
    parser.add_argument("--rom", default=DEFAULT_ROM, help="local US ROM required by the optional sm64 backend")
    parser.add_argument("--level", help="default: Rust Tick Tock Clock, or static TTC with --backend sm64")
    parser.add_argument("--variant", default="")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128, help="rollout length per environment")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--log-std-init", type=float, default=-0.5, help="initial policy log standard deviation")
    parser.add_argument("--normalize-obs", action="store_true", help="running mean/std observation normalization (stored in the checkpoint)")
    parser.add_argument("--normalize-reward", action="store_true", help="scale rewards by the running std of the discounted return (training only)")
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="runs/ppo.pt")
    args = parser.parse_args()
    if args.level is None:
        args.level = "levels/ttc_sm64_static.json" if args.backend == "sm64" else "levels/tick_tock_clock.json"
    for name in ("num_envs", "steps", "updates", "epochs", "minibatch_size", "hidden", "torch_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_envs * args.steps < 2:
        parser.error("PPO advantage normalization needs at least two transitions per rollout")
    if args.gpu and args.backend != "rust":
        parser.error("--gpu applies to the Rust backend only")
    if args.backend == "sm64" and args.num_envs != 1:
        parser.error("--backend sm64 requires --num-envs 1: libsm64 has one global world per process")
    return args


def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint.with_suffix(".jsonl")
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        environment = batch_env(args.level, args.variant, args.num_envs, args.seed, gpu=True)
    else:
        environment = make_env(args.level, variant=args.variant, num_envs=args.num_envs, seed=args.seed,
                               backend=args.backend, rom=args.rom)
    with environment as env:
        model = ActorCritic(env.obs_dim, env.action_dim, args.hidden, args.log_std_init).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
        shape = (args.steps, args.num_envs)
        observations = torch.empty((*shape, env.obs_dim), device=device)
        raw_actions = torch.empty((*shape, env.action_dim), device=device)
        log_probs = torch.empty(shape, device=device)
        values = torch.empty(shape, device=device)
        rewards = torch.empty(shape, device=device)
        next_values = torch.empty(shape, device=device)
        terminals = torch.empty(shape, device=device, dtype=torch.bool)
        boundaries = torch.empty(shape, device=device, dtype=torch.bool)
        advantages = torch.empty(shape, device=device)
        raw_obs = torch.as_tensor(env.observations, device=device)
        discounted_return = np.zeros(args.num_envs, dtype=np.float64)
        return_stats = {"mean": 0.0, "var": 1.0, "count": 1e-4}

        def prepare(raw, update_stats):
            if args.normalize_obs and update_stats:
                model.update_obs_stats(raw)
            return model.normalize(raw)

        next_obs = prepare(raw_obs, True)
        episode_returns = np.zeros(args.num_envs, dtype=np.float64)
        episode_lengths = np.zeros(args.num_envs, dtype=np.int64)
        recent_returns = []
        recent_lengths = []
        recent_successes = []
        completed = 0
        successes = 0
        start = time.perf_counter()
        with metrics_path.open("w", encoding="utf-8") as metrics:
            for update in range(1, args.updates + 1):
                for step in range(args.steps):
                    observations[step].copy_(next_obs)
                    with torch.no_grad():
                        action, raw_action, log_prob, _ = model.policy(next_obs)
                        value = model.value(next_obs)
                    raw_actions[step].copy_(raw_action)
                    log_probs[step].copy_(log_prob)
                    values[step].copy_(value)
                    obs, reward, terminated, truncated, _ = env.step(action.cpu().numpy())
                    done = (terminated | truncated).copy()
                    train_reward = reward
                    if args.normalize_reward:
                        discounted_return = discounted_return * args.gamma + reward
                        batch_mean, batch_var = float(discounted_return.mean()), float(discounted_return.var())
                        delta = batch_mean - return_stats["mean"]
                        total = return_stats["count"] + args.num_envs
                        return_stats["mean"] += delta * args.num_envs / total
                        return_stats["var"] = (return_stats["var"] * return_stats["count"] + batch_var * args.num_envs
                                               + delta ** 2 * return_stats["count"] * args.num_envs / total) / total
                        return_stats["count"] = total
                        train_reward = np.clip(reward / math.sqrt(return_stats["var"] + 1e-8), -10, 10)
                        discounted_return[done] = 0.0
                    rewards[step].copy_(torch.as_tensor(train_reward, device=device))
                    terminals[step].copy_(torch.as_tensor(terminated, device=device))
                    boundaries[step].copy_(torch.as_tensor(done, device=device))
                    # Evaluate the final state before reset, including timeouts.
                    with torch.no_grad():
                        next_values[step].copy_(model.value(model.normalize(torch.as_tensor(obs, device=device))))
                    episode_returns += reward
                    episode_lengths += 1
                    if done.any():
                        recent_returns.extend(episode_returns[done].tolist())
                        recent_lengths.extend(episode_lengths[done].tolist())
                        # Debug JSON is queried only at episode boundaries.
                        episode_successes = [
                            bool(env.state(int(index))["success"])
                            for index in np.flatnonzero(done)
                        ]
                        recent_successes.extend(episode_successes)
                        successes += sum(episode_successes)
                        completed += int(done.sum())
                        recent_returns = recent_returns[-100:]
                        recent_lengths = recent_lengths[-100:]
                        recent_successes = recent_successes[-100:]
                        episode_returns[done] = 0
                        episode_lengths[done] = 0
                        obs, _ = env.reset_done(done, seed=args.seed + update * args.steps + step)
                    next_obs = prepare(torch.as_tensor(obs, device=device), True)

                with torch.no_grad():
                    last_advantage = torch.zeros(args.num_envs, device=device)
                    for step in reversed(range(args.steps)):
                        delta = (
                            rewards[step] + args.gamma * next_values[step] * (~terminals[step])
                            - values[step]
                        )
                        last_advantage = (
                            delta + args.gamma * args.gae_lambda
                            * (~boundaries[step]) * last_advantage
                        )
                        advantages[step] = last_advantage
                    returns = advantages + values
                flat_obs = observations.flatten(0, 1)
                flat_actions = raw_actions.flatten(0, 1)
                flat_log_probs = log_probs.flatten()
                flat_advantages = advantages.flatten()
                flat_advantages = (
                    flat_advantages - flat_advantages.mean()
                ) / (flat_advantages.std(unbiased=False) + 1e-8)
                flat_returns = returns.flatten()
                batch_size = args.steps * args.num_envs
                losses, kls = [], []
                for _ in range(args.epochs):
                    order = torch.randperm(batch_size, device=device)
                    for offset in range(0, batch_size, args.minibatch_size):
                        indices = order[offset:offset + args.minibatch_size]
                        _, _, new_log_prob, entropy = model.policy(flat_obs[indices], flat_actions[indices])
                        log_ratio = new_log_prob - flat_log_probs[indices]
                        ratio = log_ratio.exp()
                        advantage = flat_advantages[indices]
                        policy_loss = torch.maximum(
                            -advantage * ratio,
                            -advantage * ratio.clamp(1 - args.clip, 1 + args.clip),
                        ).mean()
                        value_loss = 0.5 * (model.value(flat_obs[indices]) - flat_returns[indices]).square().mean()
                        loss = policy_loss + value_loss - args.entropy * entropy.mean()
                        if not torch.isfinite(loss):
                            raise RuntimeError("Non-finite PPO loss; inspect rewards, observations, and learning rate")
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()
                        losses.append(float(loss.detach()))
                        kls.append(float(((ratio - 1) - log_ratio).mean().detach()))
                transitions = update * batch_size
                record = {
                    "update": update, "transitions": transitions, "backend": args.backend,
                    "transitions_per_second": round(transitions / (time.perf_counter() - start)),
                    "episodes": completed, "mean_reward": float(rewards.mean()),
                    "successes": successes,
                    "success_rate": float(np.mean(recent_successes)) if recent_successes else None,
                    "total_success_rate": successes / completed if completed else None,
                    "mean_episode_return": float(np.mean(recent_returns)) if recent_returns else None,
                    "mean_episode_length": float(np.mean(recent_lengths)) if recent_lengths else None,
                    "loss": float(np.mean(losses)), "approx_kl": float(np.mean(kls)),
                }
                line = json.dumps(record, allow_nan=False)
                print(line, flush=True)
                metrics.write(line + "\n")
                metrics.flush()
                torch.save({
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "obs_dim": env.obs_dim, "action_dim": env.action_dim,
                    "backend": args.backend, "observation_layout": OBSERVATION_LAYOUTS[args.backend],
                    "args": vars(args), "update": update,
                }, checkpoint)
    print(f"Checkpoint: {checkpoint.resolve()}")
    print(f"Metrics: {metrics_path.resolve()}")


if __name__ == "__main__":
    train(parse_args())
