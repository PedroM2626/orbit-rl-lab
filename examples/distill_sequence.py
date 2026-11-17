"""Distill a found action sequence (tools/search_route.py) into a closed-loop neural policy and evaluate it.

    python examples/distill_sequence.py --level levels/sweet_sweet_human_route.json --variant scenario_1 \
        --sequence runs/sweet/staged.json --output runs/sweet/bc_policy.pt

The simulator is deterministic, so the search's open-loop sequence completes the level every time. A *policy* is
different: it maps what it observes to an action and must keep working when something is a little off. This script
replays the sequence to collect (observation, action) pairs, trains a classifier over the 21 `compact21` actions
(behavior cloning, observation noise as augmentation), optionally improves it with DAgger (`--dagger N`), and runs it closed-loop, with and without random action noise
(evaluation probabilities 0, 0.01, 0.03 and 0.1), to measure how robust the result is. It is supervised imitation of one trajectory, not
reinforcement learning, and it does not generalize to other levels.

DAgger here uses a nearest-neighbour expert: every state the policy visits (with action noise mixed in so that it
leaves the trajectory) is labelled with the action of the closest state of the found sequence, measured on a
normalised observation in which the remaining-time feature has a large weight (the level has time-dependent
mechanisms). The expert therefore knows nothing outside the neighbourhood of the original trajectory.
"""

from __future__ import annotations

import argparse
import json
import math
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402


def collect(level, variant, sequence, table):
    observations, labels = [], []
    with BatchEnv(level, variant=variant) as env:
        env.reset(seed=0)
        for macro in sequence["actions"]:
            for _ in range(sequence["hold"]):
                observations.append(env.observations[0].copy())
                labels.append(macro)
                env.step(table[macro][None, :])
                if env.terminated[0] or env.truncated[0]:
                    return (
                        np.array(observations),
                        np.array(labels),
                        bool(env.state(0).get("success")),
                    )
    return np.array(observations), np.array(labels), False


class Policy(nn.Module):
    def __init__(
        self, obs_dim, actions, hidden, temporal_features=False, max_steps=18000
    ):
        super().__init__()
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("std", torch.ones(obs_dim))
        self.max_steps = max_steps
        self.register_buffer(
            "time_frequencies",
            (
                torch.tensor([2 * math.pi / (6 * 2**i) for i in range(11)])
                if temporal_features
                else torch.empty(0)
            ),
        )
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 2 * len(self.time_frequencies), hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, actions),
        )

    def forward(self, obs):
        features = ((obs - self.mean) / self.std).clamp(-10, 10)
        if len(self.time_frequencies):
            phase = (1 - obs[..., 17:18]) * self.max_steps * self.time_frequencies
            features = torch.cat([features, phase.sin(), phase.cos()], dim=-1)
        return self.net(features)


def evaluate(policy, level, variant, table, episodes, epsilon, seed, cap=3000):
    """Closed-loop success rate; every step a random action replaces the policy's with probability `epsilon`."""
    rng = np.random.default_rng(seed)
    successes, lengths = 0, []
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        done = np.zeros(episodes, dtype=bool)
        final = [None] * episodes
        steps = np.zeros(episodes, dtype=int)
        for _ in range(cap):
            with torch.inference_mode():
                chosen = policy(torch.as_tensor(env.observations)).argmax(-1).numpy()
            if epsilon > 0:
                noisy = rng.random(episodes) < epsilon
                chosen = np.where(noisy, rng.integers(0, len(table), episodes), chosen)
            env.step(table[chosen])
            steps[~done] += 1
            newly = ~done & (env.terminated | env.truncated)
            for index in np.flatnonzero(newly):
                final[index] = env.state(int(index))
            done |= newly
            if done.all():
                break
        for index in np.flatnonzero(~done):
            final[index] = env.state(int(index))
    wins = [i for i, s in enumerate(final) if s.get("success")]
    return len(wins) / episodes, float(np.mean(steps[wins])) if wins else float("nan")


def nearest_labels(reference, reference_labels, scale, observations, time_weight):
    """Action of the closest reference state, in the normalised observation space."""
    weights = torch.ones(reference.shape[1])
    weights[17] = time_weight  # remaining time
    a = reference / scale * weights
    b = observations / scale * weights
    return reference_labels[torch.cdist(b, a).argmin(-1)]


def rollout(policy, level, variant, table, envs, epsilon, seed, cap):
    """States visited by the (noisy) policy."""
    rng = np.random.default_rng(seed)
    visited = []
    with BatchEnv(level, variant=variant, num_envs=envs, seed=seed) as env:
        env.reset(seed=seed)
        done = np.zeros(envs, dtype=bool)
        for _ in range(cap):
            visited.append(env.observations[~done].copy())
            with torch.inference_mode():
                chosen = policy(torch.as_tensor(env.observations)).argmax(-1).numpy()
            noisy = rng.random(envs) < epsilon
            chosen = np.where(noisy, rng.integers(0, len(table), envs), chosen)
            env.step(table[chosen])
            done |= env.terminated | env.truncated
            if done.all():
                break
    return np.concatenate(visited)


def fit(policy, x, y, epochs, noise, scale):
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for epoch in range(epochs):
        permutation = torch.randperm(len(x))
        for start in range(0, len(x), 512):
            index = permutation[start : start + 512]
            augmentation = torch.randn_like(x[index]) * scale * noise
            augmentation[:, [17, 22, 23]] = 0
            batch = x[index] + augmentation
            loss = nn.functional.cross_entropy(policy(batch), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/bc_policy.pt"))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument(
        "--noise",
        type=float,
        default=0.02,
        help="observation noise (in standard deviations) during training",
    )
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument(
        "--dagger",
        type=int,
        default=0,
        help="DAgger iterations with the nearest-neighbour expert",
    )
    parser.add_argument("--dagger-envs", type=int, default=48)
    parser.add_argument("--dagger-epsilon", type=float, default=0.06)
    parser.add_argument("--time-weight", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--temporal-features",
        action="store_true",
        help="Fourier encoding of the observed simulator clock; protects precise action timing",
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--expert-data",
        type=Path,
        nargs="*",
        default=[],
        help="NPZ observations/labels collected by evaluate_replanner.py",
    )
    parser.add_argument(
        "--resume", type=Path, help="Resume a compatible distilled-policy checkpoint"
    )
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    sequence = json.loads(args.sequence.read_text())
    table = action_table(sequence.get("preset", "compact21"))
    observations, labels, ok = collect(args.level, args.variant, sequence, table)
    print(f"replayed the sequence: {len(labels)} samples, success={ok}")
    document = json.loads(args.level.read_text(encoding="utf-8-sig"))
    variant = next(
        (
            v
            for v in document.get("variants", [])
            if v["id"] == (args.variant or document.get("default_variant"))
        ),
        {},
    )
    max_steps = variant.get("max_steps", document.get("max_steps", 3600))
    policy = Policy(
        observations.shape[1],
        len(table),
        args.hidden,
        args.temporal_features,
        max_steps,
    )
    policy.mean.copy_(torch.as_tensor(observations.mean(0)))
    policy.std.copy_(torch.as_tensor(observations.std(0) + 1e-3))
    x, y = torch.as_tensor(observations), torch.as_tensor(labels, dtype=torch.long)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("max_steps", max_steps) != max_steps:
            raise ValueError("Checkpoint clock layout differs from this level")
        policy.load_state_dict(saved["model"])
    for path in args.expert_data:
        with np.load(path, allow_pickle=False) as data:
            extra_x = np.asarray(data["observations"], dtype=np.float32)
            extra_y = np.asarray(data["labels"], dtype=np.int64)
            if (
                extra_x.ndim != 2
                or not len(extra_x)
                or extra_x.shape[1] != x.shape[1]
                or extra_y.shape != (len(extra_x),)
                or not np.isfinite(extra_x).all()
                or extra_y.min() < 0
                or extra_y.max() >= len(table)
            ):
                raise ValueError("Invalid expert dataset")
            if int(data["max_steps"]) != max_steps:
                raise ValueError("Expert clock layout differs from this level")
            x = torch.cat([x, torch.from_numpy(extra_x)])
            y = torch.cat([y, torch.from_numpy(extra_y)])
    print(f"training on {len(y)} supervised states", flush=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    scale = policy.std
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(x))
        total, correct = 0.0, 0
        for start in range(0, len(x), 256):
            index = permutation[start : start + 256]
            noise = torch.randn_like(x[index]) * scale * args.noise
            noise[:, [17, 22, 23]] = (
                0  # clock noise changes the label at jump boundaries
            )
            batch = x[index] + noise
            logits = policy(batch)
            loss = nn.functional.cross_entropy(logits, y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(index)
            correct += int((logits.argmax(-1) == y[index]).sum())
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch:4d}: loss {total / len(x):.4f}, accuracy {correct / len(x):.3f}"
            )
    policy.eval()
    if args.dagger:
        reference, reference_labels = x, y
        data_x, data_y = [x], [y]
        for iteration in range(args.dagger):
            visited = torch.as_tensor(
                rollout(
                    policy,
                    args.level,
                    args.variant,
                    table,
                    args.dagger_envs,
                    args.dagger_epsilon,
                    args.seed + 1 + iteration,
                    cap=len(labels) + 300,
                )
            )
            data_x.append(visited)
            data_y.append(
                nearest_labels(
                    reference, reference_labels, scale, visited, args.time_weight
                )
            )
            policy.train()
            fit(policy, torch.cat(data_x), torch.cat(data_y), 12, args.noise, scale)
            policy.eval()
            rate, length = evaluate(
                policy, args.level, args.variant, table, args.episodes, 0.0, args.seed
            )
            print(
                f"DAgger iteration {iteration + 1}: {len(torch.cat(data_x))} samples, greedy success {rate:5.1%} (mean length {length:.0f})"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": policy.state_dict(),
            "obs_dim": observations.shape[1],
            "actions": len(table),
            "hidden": args.hidden,
            "preset": sequence.get("preset", "compact21"),
            "level": str(args.level),
            "variant": args.variant,
            "temporal_features": args.temporal_features,
            "max_steps": max_steps,
            "level_sha256": hashlib.sha256(args.level.read_bytes()).hexdigest(),
            "sequence_sha256": hashlib.sha256(args.sequence.read_bytes()).hexdigest(),
        },
        args.output,
    )
    for epsilon in (0.0, 0.01, 0.03, 0.1):
        rate, length = evaluate(
            policy, args.level, args.variant, table, args.episodes, epsilon, args.seed
        )
        print(
            f"closed loop, action noise {epsilon:4.2f}: success {rate:5.1%} over {args.episodes} episodes, mean length {length:.0f} actions"
        )


if __name__ == "__main__":
    main()
