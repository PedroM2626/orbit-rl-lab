"""Prioritized Level Replay (PLR) PPO trainer over a POET/MAP-Elites archive.

Loads verified solvable levels from a ``tools/poet_map_elites.py`` archive directory
(``archive.json`` + ``cells/*/level.json``), trains a shared PyTorch Actor-Critic (PPO)
policy across them, and prioritizes levels near the agent's learning frontier using
an uncertainty/regret score:

    score_i = (1 - beta) * (4 * p_i * (1 - p_i) + eps) + beta * staleness_i

where ``p_i`` is the exponential moving average (EMA) success rate on level ``i``
(peaking at ``p_i = 0.5``) and ``staleness_i`` increases while level ``i`` is not sampled.

Examples:
    python tools/train_poet_plr.py --archive runs/poet_gravity_v3 --updates 16 --num-envs 16 --steps 64 --out-dir runs/plr_demo
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.2))
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu(h)
        std = torch.exp(self.log_std.clamp(-3.0, 1.0)).expand_as(mu)
        value = self.v(h).squeeze(-1)
        return mu, std, value

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, value = self(obs)
        dist = Normal(mu, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw).sum(dim=-1)
        return action, raw, log_prob, value

    def evaluate(self, obs: torch.Tensor, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, value = self(obs)
        dist = Normal(mu, std)
        log_prob = dist.log_prob(raw).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value


def load_archive_levels(archive_dir: Path) -> list[dict[str, Any]]:
    """Load level entries from ``archive.json`` inside ``archive_dir``."""
    data = json.loads((archive_dir / "archive.json").read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for cell_key, item in sorted(data.get("archive", {}).items()):
        path = Path(item["level_path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            continue
        entries.append({
            "cell": cell_key,
            "level_id": item.get("level_id", cell_key),
            "level_path": path,
            "difficulty": float(item.get("metrics", {}).get("difficulty", 0.5)),
            "ema_success": 0.0,
            "episodes": 0,
            "last_seen": -1,
        })
    if not entries:
        raise ValueError(f"No valid level files found in archive {archive_dir}")
    return entries


def compute_plr_probs(entries: list[dict[str, Any]], update_idx: int, *, beta: float = 0.25, temp: float = 1.0) -> np.ndarray:
    """Compute PLR sampling probabilities combining frontier uncertainty and staleness."""
    n = len(entries)
    regret = np.empty(n, dtype=np.float64)
    staleness = np.empty(n, dtype=np.float64)
    for i, e in enumerate(entries):
        p = float(np.clip(e["ema_success"], 0.0, 1.0))
        # Peaks at p=0.5 (learning frontier); small floor ensures every level keeps nonzero mass.
        regret[i] = max(0.08, 4.0 * p * (1.0 - p)) if e["episodes"] > 0 else 0.75
        age = max(1, update_idx - int(e["last_seen"]))
        staleness[i] = math.log1p(age)
    r_norm = regret / max(1e-8, regret.sum())
    s_norm = staleness / max(1e-8, staleness.sum())
    mixed = (1.0 - beta) * r_norm + beta * s_norm
    logits = np.log(np.clip(mixed, 1e-12, None)) / max(1e-3, temp)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def train_poet_plr(
    archive_dir: Path,
    out_dir: Path,
    *,
    updates: int = 16,
    num_envs: int = 16,
    steps: int = 64,
    epochs: int = 4,
    minibatch: int = 128,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
    plr_beta: float = 0.25,
    ema_alpha: float = 0.2,
    hidden: int = 128,
    device_name: str = "auto",
    seed: int = 0,
) -> dict[str, Any]:
    """Train a shared PPO policy across a POET/MAP-Elites archive using PLR sampling."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )

    entries = load_archive_levels(archive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe obs/action dimensions from the first archive level.
    with BatchEnv(str(entries[0]["level_path"]), num_envs=1) as probe:
        obs_dim = int(probe.obs_dim)
        act_dim = int(probe.action_dim)

    policy = ActorCritic(obs_dim, act_dim, hidden=hidden).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    metrics_path = out_dir / "metrics.jsonl"
    history: list[dict[str, Any]] = []
    total_transitions = 0
    started = time.perf_counter()

    with metrics_path.open("w", encoding="utf-8") as mf:
        for upd in range(updates):
            probs = compute_plr_probs(entries, upd, beta=plr_beta)
            chosen_idx = int(rng.choice(len(entries), p=probs))
            entry = entries[chosen_idx]
            entry["last_seen"] = upd

            obs_buf = np.zeros((steps, num_envs, obs_dim), dtype=np.float32)
            raw_buf = np.zeros((steps, num_envs, act_dim), dtype=np.float32)
            logp_buf = np.zeros((steps, num_envs), dtype=np.float32)
            val_buf = np.zeros((steps, num_envs), dtype=np.float32)
            rew_buf = np.zeros((steps, num_envs), dtype=np.float32)
            done_buf = np.zeros((steps, num_envs), dtype=np.float32)

            ep_count = 0
            ep_wins = 0
            ep_returns = np.zeros(num_envs, dtype=np.float32)
            completed_returns: list[float] = []

            with BatchEnv(str(entry["level_path"]), num_envs=num_envs) as env:
                obs, _ = env.reset(seed=int(seed * 1000 + upd))
                obs_cur = obs.copy()
                for t in range(steps):
                    obs_buf[t] = obs_cur
                    obs_t = torch.from_numpy(obs_cur).to(device)
                    with torch.no_grad():
                        act_t, raw_t, logp_t, val_t = policy.act(obs_t)
                    act_np = act_t.cpu().numpy()
                    raw_buf[t] = raw_t.cpu().numpy()
                    logp_buf[t] = logp_t.cpu().numpy()
                    val_buf[t] = val_t.cpu().numpy()

                    next_obs, reward, terminated, truncated, _ = env.step(act_np)
                    rew_buf[t] = reward
                    done = terminated | truncated
                    done_buf[t] = done.astype(np.float32)
                    ep_returns += reward

                    if done.any():
                        for i in np.flatnonzero(done):
                            ep_count += 1
                            completed_returns.append(float(ep_returns[i]))
                            ep_returns[i] = 0.0
                            if bool(env.state(int(i)).get("success")):
                                ep_wins += 1
                        next_obs, _ = env.reset_done(done, seed=int(seed * 10_000 + upd * 100 + t))
                    obs_cur = next_obs.copy()

                with torch.no_grad():
                    _, _, last_val_t = policy(torch.from_numpy(obs_cur).to(device))
                    last_val = last_val_t.cpu().numpy()

            # Update per-level EMA success rate.
            batch_sr = (ep_wins / ep_count) if ep_count > 0 else 0.0
            if ep_count > 0:
                if entry["episodes"] == 0:
                    entry["ema_success"] = batch_sr
                else:
                    entry["ema_success"] = (1.0 - ema_alpha) * entry["ema_success"] + ema_alpha * batch_sr
                entry["episodes"] += ep_count

            # GAE
            adv_buf = np.zeros_like(rew_buf)
            gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(steps)):
                next_non_term = 1.0 - done_buf[t]
                next_val = last_val if t == steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_val * next_non_term - val_buf[t]
                gae = delta + gamma * gae_lambda * next_non_term * gae
                adv_buf[t] = gae
            ret_buf = adv_buf + val_buf

            # Flatten & PPO update
            flat_obs = torch.from_numpy(obs_buf.reshape(-1, obs_dim)).to(device)
            flat_raw = torch.from_numpy(raw_buf.reshape(-1, act_dim)).to(device)
            flat_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
            flat_adv = torch.from_numpy(adv_buf.reshape(-1)).to(device)
            flat_ret = torch.from_numpy(ret_buf.reshape(-1)).to(device)
            flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            n_samples = flat_obs.shape[0]
            total_transitions += n_samples
            mb = min(minibatch, n_samples)
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            entropies: list[float] = []

            for _ in range(epochs):
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, mb):
                    idx = perm[start : start + mb]
                    new_logp, ent, val = policy.evaluate(flat_obs[idx], flat_raw[idx])
                    ratio = torch.exp((new_logp - flat_logp[idx]).clamp(-10.0, 10.0))
                    surr1 = ratio * flat_adv[idx]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * flat_adv[idx]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    vf_loss = 0.5 * (val - flat_ret[idx]).pow(2).mean()
                    ent_mean = ent.mean()
                    loss = pg_loss + 0.5 * vf_loss - entropy_coef * ent_mean
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(ent_mean.item()))

            rec = {
                "update": upd,
                "cell": entry["cell"],
                "level_id": entry["level_id"],
                "sample_prob": round(float(probs[chosen_idx]), 4),
                "episodes": ep_count,
                "wins": ep_wins,
                "batch_success_rate": round(float(batch_sr), 4),
                "ema_success": round(float(entry["ema_success"]), 4),
                "mean_step_reward": round(float(rew_buf.mean()), 4),
                "mean_ep_return": round(float(np.mean(completed_returns)), 4) if completed_returns else None,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "entropy": round(float(np.mean(entropies)), 4),
                "transitions": total_transitions,
            }
            history.append(rec)
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(
                f"[upd {upd:03d}] cell={rec['cell']} p={rec['sample_prob']:.2f} "
                f"ep={ep_count} wins={ep_wins} sr={rec['batch_success_rate']:.2f} "
                f"ema={rec['ema_success']:.2f} rew={rec['mean_step_reward']:+.3f}",
                flush=True,
            )

    ckpt_path = out_dir / "policy.pt"
    torch.save({
        "state_dict": policy.state_dict(),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden": hidden,
        "archive_dir": str(archive_dir),
        "updates": updates,
        "transitions": total_transitions,
        "seed": seed,
    }, ckpt_path)

    summary = {
        "tool": "tools/train_poet_plr.py",
        "archive_dir": str(archive_dir),
        "device": str(device),
        "updates": updates,
        "transitions": total_transitions,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "checkpoint": str(ckpt_path),
        "metrics_path": str(metrics_path),
        "levels": [
            {
                "cell": e["cell"],
                "level_id": e["level_id"],
                "difficulty": e["difficulty"],
                "episodes": e["episodes"],
                "ema_success": round(float(e["ema_success"]), 4),
            }
            for e in entries
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True, help="Directory with archive.json from poet_map_elites.py.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "poet_plr")
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--plr-beta", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = train_poet_plr(
        args.archive,
        args.out_dir,
        updates=args.updates,
        num_envs=args.num_envs,
        steps=args.steps,
        epochs=args.epochs,
        minibatch=args.minibatch,
        lr=args.lr,
        plr_beta=args.plr_beta,
        device_name=args.device,
        seed=args.seed,
    )
    print(f"Done: {summary['transitions']} transitions in {summary['elapsed_seconds']}s -> {summary['checkpoint']}")


if __name__ == "__main__":
    main()
