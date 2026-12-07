"""Unified learner suite for controlled Two-Track RL Benchmarks.

Supported algorithms (all sharing the identical BenchmarkTask, InvariantRewardContract,
real transition budget, and frozen canonical full-start evaluation):
  - `ppo`:         On-policy PPO (MLP / IMPALA CNN)
  - `ppo_gru`:     Recurrent PPO with GRU memory
  - `btr`:         BTR / altBTR (IQN + Munchausen + PER + Noisy Dueling + Spectral Norm)
  - `bbf_lite`:    BBF-style quantile Q-learning (higher replay ratio + shrink-and-perturb resets)
  - `qrdqn`:       Quantile Regression DQN (fixed midpoints, epsilon-greedy, no Munchausen/Noisy)
  - `ga`:          Elitist Genetic Algorithm over neural policy weights
  - `es`:          Antithetic OpenAI-ES (Evolution Strategies) over neural policy weights
  - `world_model`: Guarded Gaussian RSSM + imagined actor-critic (separate real vs imagined counters)
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import time
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Independent, Normal, kl_divergence
from torch.nn import functional as F

from .benchmark_suite import (
    BenchmarkConfig,
    BenchmarkTask,
    InvariantRewardContract,
    evaluate_policy_full_start,
)
from .policy_baseline import PolicyAgent, PolicyConfig
from .tracking import ExperimentTracker
from .value_learning import NStep, Replay, ValueAgent, ValueConfig, encoder


ALL_ALGORITHMS = (
    "ppo",
    "ppo_gru",
    "ppo_sil",
    "btr",
    "official_btr",
    "bbf_lite",
    "qrdqn",
    "ga",
    "es",
    "world_model",
)


class SILBuffer:
    """Episodic good-experience replay for Self-Imitation Learning (Oh et al., ICML 2018)."""

    def __init__(self, obs_shape, capacity: int = 100_000, gamma: float = 0.997):
        self.capacity = int(capacity)
        self.gamma = float(gamma)
        dtype = np.uint8 if len(obs_shape) == 3 else np.float32
        self.obs = np.empty((self.capacity, *obs_shape), dtype=dtype)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.returns = np.empty(self.capacity, dtype=np.float32)
        self.priorities = np.empty(self.capacity, dtype=np.float64)
        self.size = 0
        self.cursor = 0

    def add_episode(self, obs_list, act_list, rew_list) -> None:
        if not rew_list:
            return
        g = 0.0
        n = len(rew_list)
        rets = np.empty(n, dtype=np.float32)
        for t in range(n - 1, -1, -1):
            g = float(rew_list[t]) + self.gamma * g
            rets[t] = g
        obs_arr = np.asarray(obs_list, dtype=self.obs.dtype)
        act_arr = np.asarray(act_list, dtype=np.int64)
        prios = np.maximum(0.0, rets.astype(np.float64)) + 0.05
        if self.size < self.capacity:
            space = self.capacity - self.size
            take = min(n, space)
            end = self.size + take
            self.obs[self.size : end] = obs_arr[:take]
            self.actions[self.size : end] = act_arr[:take]
            self.returns[self.size : end] = rets[:take]
            self.priorities[self.size : end] = prios[:take]
            self.size = end
            self.cursor = self.size % self.capacity
            if take == n:
                return
            obs_arr, act_arr, rets, prios = obs_arr[take:], act_arr[take:], rets[take:], prios[take:]
            n = len(rets)
        # Buffer is full: retain high-return transitions by replacing the lowest-return slots
        # only when incoming transitions strictly improve upon them.
        k = min(n, self.capacity)
        worst_idx = np.argpartition(self.returns[: self.size], k - 1)[:k]
        # Match highest incoming returns against lowest stored returns
        in_order = np.argsort(rets)[-k:]
        worst_order = worst_idx[np.argsort(self.returns[worst_idx])]
        keep = rets[in_order] > self.returns[worst_order]
        if np.any(keep):
            dst = worst_order[keep]
            src = in_order[keep]
            self.obs[dst] = obs_arr[src]
            self.actions[dst] = act_arr[src]
            self.returns[dst] = rets[src]
            self.priorities[dst] = prios[src]

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.priorities[: self.size]
        probs = p / p.sum()
        idx = rng.choice(self.size, size=min(batch_size, self.size), replace=True, p=probs)
        return self.obs[idx], self.actions[idx], self.returns[idx]


# ---------------------------------------------------------------------------
# 1. QR-DQN (Quantile Regression DQN without Munchausen/NoisyLinear)
# ---------------------------------------------------------------------------


class QRDQNNet(nn.Module):
    def __init__(self, shape, actions: int, hidden: int = 256, quantiles: int = 32):
        super().__init__()
        self.shape = tuple(shape)
        self.actions = int(actions)
        self.quantiles = int(quantiles)
        self.encoder, feat = encoder(shape, hidden, spectral=False)
        self.head = nn.Sequential(
            nn.Linear(feat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.actions * self.quantiles),
        )
        taus = (torch.arange(self.quantiles, dtype=torch.float32) + 0.5) / self.quantiles
        self.register_buffer("taus", taus)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float()
        x = x / 255.0 if len(self.shape) == 3 else x.clamp(-20.0, 20.0)
        z = self.head(self.encoder(x))
        return z.view(-1, self.quantiles, self.actions)


@dataclass
class QRDQNConfig:
    hidden: int = 256
    quantiles: int = 32
    gamma: float = 0.99
    n_step: int = 3
    lr: float = 3e-4
    batch: int = 64
    capacity: int = 100_000
    learning_starts: int = 2048
    update_every: int = 4
    target_tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000


class QRDQNAgent:
    def __init__(self, shape, actions: int, config: QRDQNConfig | None = None, device="cpu", seed: int = 0):
        self.config = config or QRDQNConfig()
        self.actions = int(actions)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed + 1337)
        self.online = QRDQNNet(shape, actions, self.config.hidden, self.config.quantiles).to(self.device)
        self.target = deepcopy(self.online).to(self.device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.lr, eps=1.5e-4)
        self.updates = 0
        self.env_steps = 0

    @property
    def epsilon(self) -> float:
        c = self.config
        frac = min(1.0, self.env_steps / max(1, c.eps_decay_steps))
        return float(c.eps_start + frac * (c.eps_end - c.eps_start))

    @torch.no_grad()
    def act(self, observations: np.ndarray, deterministic: bool = False) -> np.ndarray:
        self.online.eval()
        q = self.online(torch.as_tensor(observations, device=self.device)).mean(dim=1)
        actions = q.argmax(dim=-1).cpu().numpy()
        if not deterministic:
            eps = self.epsilon
            mask = self.rng.random(len(actions)) < eps
            if mask.any():
                actions[mask] = self.rng.integers(self.actions, size=int(mask.sum()))
        return actions

    def update(self, replay: Replay, rng: np.random.Generator) -> dict:
        c = self.config
        self.online.train()
        indices, (states, actions, returns, next_states, discounts, weights) = replay.sample(
            c.batch, 0.5, rng
        )
        s = torch.as_tensor(states, device=self.device)
        a = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        r = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        ns = torch.as_tensor(next_states, device=self.device)
        disc = torch.as_tensor(discounts, dtype=torch.float32, device=self.device)
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.device)

        cur_z = self.online(s)  # (B, N, A)
        cur = cur_z.gather(2, a[:, None, None].expand(-1, c.quantiles, 1)).squeeze(2)  # (B, N)
        with torch.no_grad():
            next_best = self.online(ns).mean(dim=1).argmax(dim=-1)
            next_z = self.target(ns).gather(
                2, next_best[:, None, None].expand(-1, c.quantiles, 1)
            ).squeeze(2)  # (B, N)
            tgt = r[:, None] + disc[:, None] * next_z

        td = tgt[:, None, :] - cur[:, :, None]  # (B, N_cur, N_tgt)
        huber = F.smooth_l1_loss(cur[:, :, None].expand_as(td), tgt[:, None, :].expand_as(td), reduction="none")
        taus = self.online.taus[None, :, None]
        q_loss = (torch.abs(taus - (td < 0).float()) * huber).mean(dim=2).sum(dim=1)
        loss = (w * q_loss).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        replay.priorities(indices, td.abs().mean(dim=(1, 2)).detach().cpu().numpy())
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.lerp_(op.data, c.target_tau)
        self.updates += 1
        return {"loss": float(loss.detach()), "q_mean": float(cur.mean().detach()), "epsilon": self.epsilon}


# ---------------------------------------------------------------------------
# 2. BBF-lite shrink-and-perturb reset helper (wraps ValueAgent)
# ---------------------------------------------------------------------------


def shrink_and_perturb_value_agent(agent: ValueAgent, alpha: float = 0.5) -> None:
    """BBF-style periodic shrink-and-perturb reset on online/target networks."""
    fresh = type(agent.online)(
        agent.online.shape,
        agent.online.actions,
        agent.config.hidden,
        agent.config.cosines,
        agent.config.spectral,
        agent.config.noisy,
    ).to(agent.device)
    with torch.no_grad():
        for (name, p_cur), (_, p_new) in zip(
            agent.online.named_parameters(), fresh.named_parameters()
        ):
            if name.startswith("encoder."):
                p_cur.data.mul_(alpha).add_(p_new.data, alpha=1.0 - alpha)
            else:
                p_cur.data.copy_(p_new.data)
        agent.target.load_state_dict(agent.online.state_dict())
    agent.optimizer = torch.optim.Adam(
        agent.online.parameters(), lr=agent.config.lr, eps=1.5e-4
    )


# ---------------------------------------------------------------------------
# 3. Evolutionary Policy (shared compact MLP/CNN for GA and OpenAI-ES)
# ---------------------------------------------------------------------------


class EvoPolicyNet(nn.Module):
    def __init__(self, shape, actions: int, hidden: int = 64):
        super().__init__()
        self.shape = tuple(shape)
        self.actions = int(actions)
        if len(self.shape) == 1:
            self.net = nn.Sequential(
                nn.Linear(self.shape[0], hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, self.actions),
            )
        else:
            enc, feat = encoder(shape, hidden, spectral=False)
            self.net = nn.Sequential(enc, nn.Linear(feat, self.actions))
        self.param_count = sum(p.numel() for p in self.parameters())

    def get_flat(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().ravel() for p in self.parameters()]).astype(np.float32)

    def set_flat(self, vec: np.ndarray) -> None:
        vec = np.asarray(vec, dtype=np.float32)
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(vec[offset : offset + n].reshape(p.shape)).to(p.device))
                offset += n

    @torch.no_grad()
    def act(self, obs: np.ndarray, device: torch.device) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=device)
        x = x / 255.0 if len(self.shape) == 3 else x.clamp(-20.0, 20.0)
        return self.net(x).argmax(dim=-1).cpu().numpy()


def _evaluate_population_in_task(
    task: BenchmarkTask,
    genomes: np.ndarray,
    template: EvoPolicyNet,
    device: torch.device,
    *,
    max_eval_steps: int,
    budget_remaining: int,
) -> tuple[np.ndarray, int, list[dict]]:
    """Evaluate `len(genomes)` policies in parallel using `task`'s batched envs.

    Each genome occupies one env slot (cycling in chunks of `task.config.num_envs`)
    and collects one episode (up to `max_eval_steps`), respecting the global real
    transition budget identically to gradient-based learners.
    """
    pop_size = len(genomes)
    fitness = np.full(pop_size, -1e9, dtype=np.float64)
    n_envs = task.config.num_envs
    models = [deepcopy(template).to(device).eval() for _ in range(n_envs)]
    used_transitions = 0
    all_ended: list[dict] = []

    for start in range(0, pop_size, n_envs):
        if used_transitions >= budget_remaining:
            break
        chunk = list(range(start, min(start + n_envs, pop_size)))
        for slot, g_idx in enumerate(chunk):
            models[slot].set_flat(genomes[g_idx])
        # Reset every slot cleanly via task so spawn_mode (full_start / random_anchor / curriculum / archive) applies identically
        for slot in range(n_envs):
            task._reset_env_slot(slot)
        task.observation = task.stack.copy() if task.stack is not None else task._vector_obs()

        done_slot = np.zeros(len(chunk), dtype=bool)
        ep_ret = np.zeros(len(chunk), dtype=np.float64)
        for _ in range(max_eval_steps):
            if done_slot.all() or used_transitions >= budget_remaining:
                break
            obs = task.observation
            actions = np.zeros(n_envs, dtype=np.int64)
            for slot in range(len(chunk)):
                actions[slot] = int(models[slot].act(obs[slot : slot + 1], device)[0])
            _, rewards, _, term, trunc, ended = task.step(actions)
            used_transitions += n_envs
            all_ended.extend(ended)
            for slot in range(len(chunk)):
                if not done_slot[slot]:
                    ep_ret[slot] += float(rewards[slot])
                    if term[slot] or trunc[slot]:
                        done_slot[slot] = True
        for slot, g_idx in enumerate(chunk):
            fitness[g_idx] = float(ep_ret[slot])
    # Replace any un-evaluated slots (if budget ran out mid-generation) with minimum observed fitness
    valid = fitness > -1e8
    if valid.any() and not valid.all():
        fitness[~valid] = float(fitness[valid].min())
    elif not valid.any():
        fitness[:] = 0.0
    return fitness, used_transitions, all_ended


# ---------------------------------------------------------------------------
# 4. Guarded Gaussian RSSM World Model + Imagined Actor-Critic (Dreamer-style)
# ---------------------------------------------------------------------------


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return x.sign() * x.abs().log1p()


def _symexp(x: torch.Tensor) -> torch.Tensor:
    return x.sign() * x.abs().expm1()


def _wm_mlp(in_d: int, out_d: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_d, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_d),
    )


def _lambda_returns(
    rewards: torch.Tensor,
    discounts: torch.Tensor,
    next_values: torch.Tensor,
    bootstrap: torch.Tensor,
    lam: float = 0.95,
) -> torch.Tensor:
    out = []
    val = bootstrap
    for t in reversed(range(len(rewards))):
        val = rewards[t] + discounts[t] * ((1.0 - lam) * next_values[t] + lam * val)
        out.append(val)
    return torch.stack(out[::-1])


class CompactRSSM(nn.Module):
    """Vector/pixel Gaussian RSSM + 3-head disagreement ensemble + imagined actor-critic."""

    def __init__(
        self,
        shape,
        actions: int,
        *,
        deter: int = 128,
        stoch: int = 24,
        embed: int = 96,
        hidden: int = 128,
        ensemble_size: int = 3,
    ):
        super().__init__()
        self.shape = tuple(shape)
        self.actions = int(actions)
        self.deter = int(deter)
        self.stoch = int(stoch)
        self.embed = int(embed)
        self.feat_dim = self.deter + self.stoch

        if len(self.shape) == 1:
            self.obs_dim = self.shape[0]
            self.obs_encoder = nn.Sequential(
                nn.Linear(self.obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, self.embed),
                nn.LayerNorm(self.embed),
            )
            self.obs_decoder = _wm_mlp(self.feat_dim, self.obs_dim, hidden)
        else:
            enc, enc_dim = encoder(shape, hidden, spectral=False)
            self.obs_dim = self.embed
            self.obs_encoder = nn.Sequential(enc, nn.Linear(enc_dim, self.embed), nn.LayerNorm(self.embed))
            self.obs_decoder = _wm_mlp(self.feat_dim, self.embed, hidden)

        self.gru = nn.GRUCell(self.stoch + self.actions, self.deter)
        self.prior_net = _wm_mlp(self.deter, 2 * self.stoch, hidden)
        self.post_net = _wm_mlp(self.deter + self.embed, 2 * self.stoch, hidden)
        self.reward_head = _wm_mlp(self.feat_dim, 1, hidden)
        self.cont_head = _wm_mlp(self.feat_dim, 1, hidden)
        self.ensemble = nn.ModuleList(
            [_wm_mlp(self.feat_dim + self.actions, self.embed, hidden) for _ in range(ensemble_size)]
        )
        self.actor = _wm_mlp(self.feat_dim, self.actions, hidden)
        self.critic = _wm_mlp(self.feat_dim, 1, hidden)
        self.register_buffer("reward_low", torch.tensor(-2.0))
        self.register_buffer("reward_high", torch.tensor(2.0))

    def initial_state(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch, self.deter, device=device),
            torch.zeros(batch, self.stoch, device=device),
        )

    def _dist(self, params: torch.Tensor) -> Independent:
        mean, raw_std = params.chunk(2, dim=-1)
        return Independent(Normal(mean, 0.1 + F.softplus(raw_std)), 1)

    def encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.float()
        x = x / 255.0 if len(self.shape) == 3 else x.clamp(-20.0, 20.0)
        return self.obs_encoder(x)

    def observe_step(
        self,
        embed: torch.Tensor,
        prev_action: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        is_first: torch.Tensor,
        sample: bool = True,
    ):
        deter, stoch = state
        zero_mask = (~is_first).float().unsqueeze(-1)
        deter = deter * zero_mask
        stoch = stoch * zero_mask
        act_oh = F.one_hot(prev_action.long(), self.actions).float() * zero_mask
        deter = self.gru(torch.cat([stoch, act_oh], dim=-1), deter)
        prior = self._dist(self.prior_net(deter))
        post = self._dist(self.post_net(torch.cat([deter, embed], dim=-1)))
        z = post.rsample() if sample else post.mean
        return (deter, z), prior, post

    def imagine_step(self, state: tuple[torch.Tensor, torch.Tensor], action: torch.Tensor):
        deter, stoch = state
        act_oh = F.one_hot(action.long(), self.actions).float()
        deter = self.gru(torch.cat([stoch, act_oh], dim=-1), deter)
        prior = self._dist(self.prior_net(deter))
        return (deter, prior.rsample())

    def predict_reward(self, feat: torch.Tensor) -> torch.Tensor:
        pred = _symexp(self.reward_head(feat).squeeze(-1).clamp(-5.0, 5.0))
        return pred.clamp(min=self.reward_low, max=self.reward_high)

    def disagreement(self, feat: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([feat, F.one_hot(action.long(), self.actions).float()], dim=-1)
        preds = torch.stack([h(inp) for h in self.ensemble])
        return preds.std(dim=0, unbiased=False).mean(dim=-1)


class SequenceReplay:
    """Ring buffer of contiguous environment steps for RSSM sequence sampling."""

    def __init__(self, obs_shape, capacity: int = 80_000):
        self.capacity = int(capacity)
        dtype = np.uint8 if len(obs_shape) == 3 else np.float32
        self.obs = np.empty((self.capacity, *obs_shape), dtype=dtype)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.dones = np.empty(self.capacity, dtype=np.bool_)
        self.is_first = np.empty(self.capacity, dtype=np.bool_)
        self.size = 0
        self.cursor = 0

    def add_episode_chunk(self, obs_seq, act_seq, rew_seq, done_seq, first_seq) -> None:
        for t in range(len(act_seq)):
            self.obs[self.cursor] = obs_seq[t]
            self.actions[self.cursor] = act_seq[t]
            self.rewards[self.cursor] = rew_seq[t]
            self.dones[self.cursor] = done_seq[t]
            self.is_first[self.cursor] = first_seq[t]
            self.cursor = (self.cursor + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> dict:
        max_start = self.size - seq_len - 1
        starts = rng.integers(0, max(1, max_start), size=batch_size)
        idx = starts[:, None] + np.arange(seq_len)[None, :]
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "dones": self.dones[idx],
            "is_first": self.is_first[idx],
        }


class WorldModelAgent:
    """Guarded Gaussian RSSM trainer with separate real and imagined transition counters."""

    def __init__(
        self,
        shape,
        actions: int,
        *,
        device: str = "cpu",
        seed: int = 0,
        horizon: int = 8,
        gamma: float = 0.99,
        lam: float = 0.95,
        disagreement_weight: float = 0.05,
        lr_model: float = 3e-4,
        lr_actor: float = 1e-4,
    ):
        self.device = torch.device(device)
        self.actions = int(actions)
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.disagreement_weight = float(disagreement_weight)
        self.rng = np.random.default_rng(seed + 4242)
        self.model = CompactRSSM(shape, actions).to(self.device)
        wm_params = (
            list(self.model.obs_encoder.parameters())
            + list(self.model.obs_decoder.parameters())
            + list(self.model.gru.parameters())
            + list(self.model.prior_net.parameters())
            + list(self.model.post_net.parameters())
            + list(self.model.reward_head.parameters())
            + list(self.model.cont_head.parameters())
            + list(self.model.ensemble.parameters())
        )
        self.wm_opt = torch.optim.Adam(wm_params, lr=lr_model, eps=1e-5)
        self.actor_opt = torch.optim.Adam(self.model.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.model.critic.parameters(), lr=lr_actor, eps=1e-5)
        self.state: tuple[torch.Tensor, torch.Tensor] | None = None
        self.prev_action: torch.Tensor | None = None
        self.is_first: torch.Tensor | None = None
        self.model_updates = 0
        self.actor_updates = 0
        self.imagined_transitions = 0

    def reset_state(self, mask: np.ndarray) -> None:
        if self.is_first is None or len(self.is_first) != len(mask):
            n = len(mask)
            self.state = self.model.initial_state(n, self.device)
            self.prev_action = torch.zeros(n, dtype=torch.long, device=self.device)
            self.is_first = torch.ones(n, dtype=torch.bool, device=self.device)
        else:
            m = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            self.is_first = self.is_first | m

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        n = len(obs)
        if self.state is None or len(self.state[0]) != n:
            self.reset_state(np.ones(n, dtype=bool))
        emb = self.model.encode_obs(torch.as_tensor(obs, device=self.device))
        self.state, _, _ = self.model.observe_step(
            emb, self.prev_action, self.state, self.is_first, sample=not deterministic
        )
        self.is_first = torch.zeros(n, dtype=torch.bool, device=self.device)
        feat = torch.cat(self.state, dim=-1)
        logits = self.model.actor(feat)
        if deterministic:
            act = logits.argmax(dim=-1)
        else:
            act = Categorical(logits=logits).sample()
        self.prev_action = act
        return act.cpu().numpy()

    def train_step(self, buffer: SequenceReplay, batch_size: int = 16, seq_len: int = 16, train_policy: bool = True) -> dict:
        batch = buffer.sample(batch_size, seq_len, self.rng)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        acts = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rews = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
        firsts = torch.as_tensor(batch["is_first"], dtype=torch.bool, device=self.device)

        # Update observed reward clamp bounds (model can never invent star-sized rewards unseen in real data)
        self.model.reward_low.fill_(min(float(self.model.reward_low), float(rews.min())))
        self.model.reward_high.fill_(max(float(self.model.reward_high), float(rews.max())))

        B, T = acts.shape
        flat_obs = obs.reshape(B * T, *self.model.shape)
        embeds = self.model.encode_obs(flat_obs).reshape(B, T, -1)
        state = self.model.initial_state(B, self.device)
        prev_a = torch.zeros(B, dtype=torch.long, device=self.device)
        feats, kl_list, deters, stochs = [], [], [], []
        for t in range(T):
            is_f = torch.ones(B, dtype=torch.bool, device=self.device) if t == 0 else firsts[:, t]
            state, prior, post = self.model.observe_step(embeds[:, t], prev_a, state, is_f, sample=True)
            prev_a = acts[:, t]
            deters.append(state[0])
            stochs.append(state[1])
            feats.append(torch.cat(state, dim=-1))
            kl = kl_divergence(post, prior).clamp_min(1.0)
            kl_list.append(kl)
        feats_t = torch.stack(feats, dim=1)  # (B, T, F)
        kl_loss = torch.stack(kl_list, dim=1).mean()

        # Observation reconstruction loss
        recon = self.model.obs_decoder(feats_t.reshape(B * T, -1))
        if len(self.model.shape) == 1:
            target_obs = flat_obs.float().clamp(-20.0, 20.0)
        else:
            target_obs = embeds.reshape(B * T, -1).detach()
        recon_loss = F.mse_loss(recon, target_obs)

        # Reward & continuation loss
        rew_pred = self.model.reward_head(feats_t).squeeze(-1)
        rew_loss = F.mse_loss(rew_pred, _symlog(rews))
        cont_logits = self.model.cont_head(feats_t).squeeze(-1)
        cont_loss = F.binary_cross_entropy_with_logits(cont_logits, 1.0 - dones)

        # Ensemble next-embedding disagreement loss
        ens_inp = torch.cat(
            [feats_t[:, :-1].detach(), F.one_hot(acts[:, :-1], self.actions).float()], dim=-1
        )
        ens_tgt = embeds[:, 1:].detach()
        ens_loss = sum(F.mse_loss(h(ens_inp), ens_tgt) for h in self.model.ensemble) / len(self.model.ensemble)

        wm_loss = recon_loss + rew_loss + cont_loss + 0.1 * kl_loss + ens_loss
        self.wm_opt.zero_grad()
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.wm_opt.step()
        self.model_updates += 1

        metrics = {
            "wm_loss": float(wm_loss.detach()),
            "wm_recon_loss": float(recon_loss.detach()),
            "wm_rew_loss": float(rew_loss.detach()),
        }

        if not train_policy:
            return metrics

        # Imagined rollouts starting from detached posterior states
        start_d = torch.stack(deters, dim=1).reshape(B * T, -1).detach()
        start_s = torch.stack(stochs, dim=1).reshape(B * T, -1).detach()
        im_state = (start_d, start_s)
        im_feats, im_logps, im_ents, im_rews, im_discs = [], [], [], [], []
        for _ in range(self.horizon):
            f = torch.cat(im_state, dim=-1)
            dist = Categorical(logits=self.model.actor(f))
            a = dist.sample()
            im_feats.append(f)
            im_logps.append(dist.log_prob(a))
            im_ents.append(dist.entropy())
            with torch.no_grad():
                dis = self.model.disagreement(f, a)
                r_hat = self.model.predict_reward(f) + self.disagreement_weight * dis
                c_hat = torch.sigmoid(self.model.cont_head(f).squeeze(-1)) * self.gamma
            im_rews.append(r_hat)
            im_discs.append(c_hat)
            with torch.no_grad():
                im_state = self.model.imagine_step(im_state, a)
        self.imagined_transitions += int(B * T * self.horizon)

        im_feats_t = torch.stack(im_feats)  # (H, N, F)
        im_rews_t = torch.stack(im_rews)
        im_discs_t = torch.stack(im_discs)
        with torch.no_grad():
            next_v = self.model.critic(im_feats_t).squeeze(-1)
            boot = self.model.critic(torch.cat(im_state, dim=-1)).squeeze(-1)
            next_v_shifted = torch.cat([next_v[1:], boot[None]], dim=0)
            targets = _lambda_returns(im_rews_t, im_discs_t, next_v_shifted, boot, self.lam)
            adv = (targets - next_v).detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        actor_loss = -(torch.stack(im_logps) * adv).mean() - 0.01 * torch.stack(im_ents).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.model.actor.parameters(), 10.0)
        self.actor_opt.step()

        v_pred = self.model.critic(im_feats_t.detach()).squeeze(-1)
        critic_loss = F.mse_loss(v_pred, targets.detach())
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.model.critic.parameters(), 10.0)
        self.critic_opt.step()
        self.actor_updates += 1

        metrics.update(
            {
                "actor_loss": float(actor_loss.detach()),
                "critic_loss": float(critic_loss.detach()),
                "imagined_transitions": float(self.imagined_transitions),
            }
        )
        return metrics


# ---------------------------------------------------------------------------
# 5. Unified training + evaluation driver
# ---------------------------------------------------------------------------


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_benchmark_arm(
    *,
    study: str,
    level_path: str,
    algorithm: str,
    config: BenchmarkConfig,
    contract: InvariantRewardContract | None = None,
    route=None,
    route_anchors=None,
    goal_pos=None,
    sequence_path: str | None = None,
    total_transitions: int = 100_000,
    eval_every: int = 25_000,
    eval_episodes: int = 8,
    device: str = "cuda",
    root_dir: str = "runs",
    db_path: str | None = None,
    tensorboard: bool = True,
) -> dict:
    """Train one benchmark arm under strict budget & invariant reward, logged to ExperimentTracker."""
    if algorithm not in ALL_ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {ALL_ALGORITHMS}")
    contract = contract or InvariantRewardContract()
    use_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    _seed_everything(config.seed)

    with BenchmarkTask(
        level_path,
        config,
        contract,
        route=route,
        route_anchors=route_anchors,
        goal_pos=goal_pos,
        sequence_path=sequence_path,
    ) as task:
        obs_shape = tuple(task.observation.shape[1:])
        num_actions = len(task.table)
        full_cfg = {
            **asdict(config),
            "contract": asdict(contract),
            "algorithm": algorithm,
            "total_transitions": int(total_transitions),
            "eval_every": int(eval_every),
            "eval_episodes": int(eval_episodes),
            "device": use_device,
        }
        tracker = ExperimentTracker(
            study=study,
            track=config.track,
            stage=task.stage_id,
            variant=task.variant,
            algorithm=algorithm,
            reward_mode=config.reward_mode,
            spawn_mode=config.spawn_mode,
            obs_mode=config.obs_mode,
            seed=config.seed,
            config=full_cfg,
            level_sha256=task.level_sha256,
            root_dir=root_dir,
            db_path=db_path,
            tensorboard=tensorboard,
        )

        try:
            recent_ended: list[dict] = []
            next_eval = eval_every
            imagined_transitions = 0

            def _log_window(step: int, extra: dict | None = None):
                m = {
                    "train/full_start_best_route_frac": task.stats["full_start_best_route_frac"],
                    "train/overall_best_route_frac": task.stats["overall_best_route_frac"],
                    "train/full_start_best_goal_dist_m": task.stats["full_start_best_goal_dist_m"],
                    "train/archive_cells": float(len(task.archive)),
                }
                if task.curriculum is not None:
                    m["train/curriculum_frontier"] = float(task.curriculum.frontier)
                if recent_ended:
                    m["reward/total_mean"] = float(np.mean([e["return"] for e in recent_ended]))
                    m["reward/goal_mean"] = float(np.mean([e["goal_reward"] for e in recent_ended]))
                    m["reward/damage_mean"] = float(np.mean([e["damage_reward"] for e in recent_ended]))
                    m["reward/route_mean"] = float(np.mean([e["route_reward"] for e in recent_ended]))
                    m["reward/explore_mean"] = float(np.mean([e["explore_reward"] for e in recent_ended]))
                    m["train/ep_route_progress_mean"] = float(np.mean([e["route_progress"] for e in recent_ended]))
                    m["train/ep_success_rate"] = float(np.mean([e["success"] for e in recent_ended]))
                    recent_ended.clear()
                if extra:
                    m.update(extra)
                tracker.log_metrics(step, m)

            def _save_ckpt(filename: str, payload: dict) -> None:
                p = tracker.run_dir / filename
                tmp = p.with_suffix(".pt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, p)

            best_eval_score = (-1, -1.0)

            def _run_eval(
                step: int,
                act_fn: Callable,
                reset_fn: Callable | None = None,
                *,
                policy_mode: str = "greedy",
                ckpt_fn: Callable[[], dict] | None = None,
            ) -> dict:
                nonlocal best_eval_score
                res = evaluate_policy_full_start(
                    act_fn,
                    task.level_path,
                    task.variant,
                    task.route,
                    task.goal,
                    config,
                    contract,
                    episodes=eval_episodes,
                    eval_seed=1000 + config.seed,
                    reset_fn=reset_fn,
                )
                tracker.log_evaluation(
                    step=step, policy_mode=policy_mode, eval_seed=1000 + config.seed, result=res
                )
                if policy_mode == "greedy" and ckpt_fn is not None:
                    score = (int(res["successes"]), float(res["mean_route_progress"]))
                    if score > best_eval_score:
                        best_eval_score = score
                        _save_ckpt("best.pt", {"step": int(step), "eval": res, **ckpt_fn()})
                return res

            final_eval = None
            final_sampled_eval = None

            # ----- PPO, Recurrent PPO (GRU) & PPO + Self-Imitation Learning (SIL) -----
            if algorithm in ("ppo", "ppo_gru", "ppo_sil"):
                is_sil = algorithm == "ppo_sil"
                pcfg = PolicyConfig(
                    hidden=256,
                    gamma=0.997 if is_sil else 0.99,
                    lr=3e-4,
                    rollout=128,
                    epochs=4,
                    minibatch=512 if config.num_envs >= 128 else (256 if config.num_envs >= 64 else 128),
                    recurrent=(algorithm == "ppo_gru"),
                )
                agent = PolicyAgent(obs_shape, num_actions, pcfg, device=use_device)
                ppo_rng = np.random.default_rng(config.seed + (3199 if is_sil else 3131))
                sil_buf = (
                    SILBuffer(
                        obs_shape,
                        capacity=min(200_000, max(4096, total_transitions // 4)),
                        gamma=pcfg.gamma,
                    )
                    if is_sil
                    else None
                )
                ep_obs = [[] for _ in range(config.num_envs)] if is_sil else None
                ep_act = [[] for _ in range(config.num_envs)] if is_sil else None
                ep_rew = [[] for _ in range(config.num_envs)] if is_sil else None
                sil_batch = 256 if config.num_envs >= 64 else 64

                def _sil_update() -> dict:
                    if sil_buf is None or sil_buf.size < sil_batch:
                        return {}
                    loss_sum = torch.zeros((), device=use_device)
                    valid_sum = torch.zeros((), device=use_device)
                    for _ in range(4):
                        b_obs, b_act, b_ret = sil_buf.sample(sil_batch, ppo_rng)
                        obs_t = torch.as_tensor(b_obs, device=use_device)
                        act_t = torch.as_tensor(b_act, dtype=torch.long, device=use_device)
                        ret_t = torch.as_tensor(b_ret, dtype=torch.float32, device=use_device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=agent._use_amp):
                            logits, vals = agent.model(obs_t)
                        logits, vals = logits.float(), vals.float()
                        logp = Categorical(logits=logits).log_prob(act_t)
                        adv = (ret_t - vals).clamp_min(0.0)
                        valid = (adv > 0.0).float()
                        pol_loss = -(logp * adv.detach()).mean()
                        val_loss = 0.5 * (adv.pow(2)).mean()
                        loss = pol_loss + 0.01 * val_loss
                        agent.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
                        agent.optimizer.step()
                        loss_sum = loss_sum + loss.detach()
                        valid_sum = valid_sum + valid.mean().detach()
                    return {
                        "sil_loss": float((loss_sum / 4.0).item()),
                        "sil_valid_frac": float((valid_sum / 4.0).item()),
                        "sil_buf_size": float(sil_buf.size),
                    }

                def _ppo_act_greedy(o):
                    return agent.act(o, deterministic=True)

                def _ppo_act_sampled(o):
                    return agent.act(o, deterministic=False)

                def _ppo_reset_eval(mask):
                    agent.reset_memory(mask)

                def _ppo_ckpt():
                    return {
                        "algorithm": algorithm,
                        "obs_shape": list(obs_shape),
                        "num_actions": num_actions,
                        "config": asdict(pcfg),
                        "model": agent.model.state_dict(),
                    }

                while task.transitions < total_transitions:
                    if is_sil:
                        frac = min(1.0, task.transitions / max(1, total_transitions))
                        cur_lr = pcfg.lr * (1.0 - 0.9 * frac)
                        for pg in agent.optimizer.param_groups:
                            pg["lr"] = cur_lr
                    actions = agent.act(task.observation, deterministic=False)
                    s, r, ns, term, trunc, ended = task.step(actions)
                    recent_ended.extend(ended)
                    if is_sil:
                        dones = term | trunc
                        for i in range(config.num_envs):
                            ep_obs[i].append(s[i].copy())
                            ep_act[i].append(int(actions[i]))
                            ep_rew[i].append(float(r[i]))
                            if dones[i]:
                                sil_buf.add_episode(ep_obs[i], ep_act[i], ep_rew[i])
                                ep_obs[i].clear()
                                ep_act[i].clear()
                                ep_rew[i].clear()
                    agent.observe(s, actions, r, ns, term, trunc)
                    info = agent.update(ppo_rng)
                    if info is not None:
                        if is_sil:
                            info.update(_sil_update())
                            info["lr"] = float(agent.optimizer.param_groups[0]["lr"])
                        _log_window(task.transitions, {f"learner/{k}": v for k, v in info.items()})
                    if task.transitions >= next_eval:
                        saved_h = agent.hidden.clone() if agent.hidden is not None else None
                        agent.hidden = None
                        final_eval = _run_eval(
                            task.transitions, _ppo_act_greedy, _ppo_reset_eval, ckpt_fn=_ppo_ckpt
                        )
                        agent.hidden = None
                        final_sampled_eval = _run_eval(
                            task.transitions, _ppo_act_sampled, _ppo_reset_eval, policy_mode="sampled"
                        )
                        agent.hidden = saved_h
                        next_eval += eval_every

                if agent.buffer:
                    info = agent.update(ppo_rng, force=True)
                    if info is not None:
                        _log_window(task.transitions, {f"learner/{k}": v for k, v in info.items()})
                agent.hidden = None
                final_eval = _run_eval(
                    task.transitions, _ppo_act_greedy, _ppo_reset_eval, ckpt_fn=_ppo_ckpt
                )
                agent.hidden = None
                final_sampled_eval = _run_eval(
                    task.transitions, _ppo_act_sampled, _ppo_reset_eval, policy_mode="sampled"
                )
                _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_ppo_ckpt()})

            # ----- BTR / altBTR, Official BTR (VIPTankz/BTR) & BBF-lite -----
            elif algorithm in ("btr", "official_btr", "bbf_lite"):
                is_official = algorithm == "official_btr"
                # Pixel inputs on official_btr drive the unchanged vendored VIPTankz/BTR Agent directly.
                if is_official and len(obs_shape) == 3:
                    import sys as _sys
                    import types as _types

                    try:
                        import torchvision.transforms.functional  # noqa: F401
                    except ImportError:
                        _r = _types.ModuleType("torchvision")
                        _tr = _types.ModuleType("torchvision.transforms")
                        _fn = _types.ModuleType("torchvision.transforms.functional")
                        _r.transforms, _tr.functional = _tr, _fn
                        _sys.modules.update(
                            {
                                "torchvision": _r,
                                "torchvision.transforms": _tr,
                                "torchvision.transforms.functional": _fn,
                            }
                        )
                    vendor_dir = str(Path(__file__).resolve().parents[2] / "third_party" / "btr")
                    if vendor_dir not in _sys.path:
                        _sys.path.insert(0, vendor_dir)
                    import Agent as _official_mod

                    min_samp = min(20_000, max(256, total_transitions // 20))
                    eps_steps = min(40_000, max(512, total_transitions // 10))
                    max_mem = min(250_000, max(min_samp * 2, total_transitions))
                    pixel_batch = 256 if config.num_envs >= 32 else 16
                    off_agent = _official_mod.Agent(
                        n_actions=num_actions,
                        input_dims=list(obs_shape),
                        device=torch.device(use_device),
                        num_envs=config.num_envs,
                        agent_name="official-btr",
                        total_frames=total_transitions,
                        testing=False,
                        batch_size=pixel_batch,
                        rr=1,
                        lr=5e-5,
                        maxpool_size=6,
                        ema=False,
                        target_replace=500,
                        noisy=True,
                        spectral=True,
                        munch=True,
                        iqn=True,
                        double=False,
                        dueling=True,
                        impala=True,
                        discount=0.997,
                        adamw=False,
                        per=True,
                        taus=8,
                        model_size=2,
                        linear_size=512,
                        ncos=64,
                        maxpool=True,
                        replay_period=config.num_envs,
                        framestack=obs_shape[0],
                        arch="impala",
                        per_alpha=0.2,
                        eps_steps=eps_steps,
                        eps_disable=False,
                        max_mem_size=max_mem,
                        n=3,
                        munch_alpha=0.9,
                        grad_clip=10,
                        imagex=obs_shape[1],
                        imagey=obs_shape[2],
                    )
                    off_agent.min_sampling_size = min_samp

                    def _off_act_eval(o):
                        off_agent.net.eval()
                        with torch.no_grad():
                            st = torch.as_tensor(o, dtype=torch.float32, device=use_device)
                            q = off_agent.net.qvals(st, advantages_only=False)
                            return q.argmax(dim=1).cpu().numpy()

                    def _off_ckpt():
                        return {
                            "algorithm": "official_btr",
                            "vendored": True,
                            "obs_shape": list(obs_shape),
                            "num_actions": num_actions,
                            "online": off_agent.net.state_dict(),
                            "target": off_agent.tgt_net.state_dict(),
                        }

                    step_idx = 0
                    while task.transitions < total_transitions:
                        actions = np.asarray(
                            off_agent.choose_action(task.observation).cpu().numpy(), dtype=np.int64
                        )
                        s, r, ns, term, trunc, ended = task.step(actions)
                        recent_ended.extend(ended)
                        for i in range(config.num_envs):
                            rew_clip = float(np.clip(r[i], -1.0, 1.0))
                            off_agent.store_transition(
                                s[i], int(actions[i]), rew_clip, ns[i], bool(term[i]), bool(trunc[i]), stream=i
                            )
                        off_agent.learn()
                        step_idx += 1
                        if step_idx % 128 == 0:
                            _log_window(
                                task.transitions,
                                {
                                    "learner/grad_steps": float(off_agent.grad_steps),
                                    "learner/grad_samples": float(off_agent.grad_steps * pixel_batch),
                                    "learner/epsilon": float(off_agent.epsilon.eps),
                                },
                            )
                        if task.transitions >= next_eval:
                            final_eval = _run_eval(task.transitions, _off_act_eval, ckpt_fn=_off_ckpt)
                            next_eval += eval_every

                    final_eval = _run_eval(task.transitions, _off_act_eval, ckpt_fn=_off_ckpt)
                    _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_off_ckpt()})
                else:
                    # 1D vector/LiDAR BTR & official_btr match PPO's gradient-sample budget
                    # (for num_envs=64: batch_size=256, update_every=1 => replay_ratio=1/64,
                    # 46.9k updates x 256 = 12.0M gradient samples in 3M env transitions,
                    # matching both PPO's 4 epochs and historical examples/train_btr.py).
                    # Both use gamma=0.997 and up to 1M replay buffer; official_btr keeps
                    # VIPTankz/BTR's lr=5e-5, hidden=512, reward_clip=[-1,1], eps 1.0->0.01/40k,
                    # and PER beta=0.45.
                    vcfg = ValueConfig(
                        hidden=512 if is_official else 256,
                        gamma=0.997,
                        lr=5e-5 if is_official else 1e-4,
                        batch_size=256 if config.num_envs >= 32 else 64,
                        target_interval=500,
                        munchausen=True,
                        spectral=True,
                        noisy=True,
                    )
                    capacity = min(1_000_000, max(20_000, total_transitions))
                    learning_starts = min(20_000, max(256, total_transitions // 20))
                    eps_steps = min(40_000, max(512, total_transitions // 10))
                    update_every = 1 if config.num_envs >= 32 else (2 if algorithm == "bbf_lite" else 4)
                    agent = ValueAgent(obs_shape, num_actions, vcfg, device=use_device)
                    replay_dtype = np.uint8 if len(obs_shape) == 3 else np.float32
                    replay = Replay(capacity, obs_shape, dtype=replay_dtype, alpha=0.2)
                    replay_rng = np.random.default_rng(config.seed + (5353 if is_official else 5151))
                    nstep = NStep(config.num_envs, n=3, gamma=vcfg.gamma)
                    updates_per_step = 2 if algorithm == "bbf_lite" else 1
                    reset_interval = max(10_000, total_transitions // (4 * config.num_envs))
                    next_reset = reset_interval
                    last_info = None
                    step_idx = 0

                    def _btr_ckpt():
                        return {
                            "algorithm": algorithm,
                            "obs_shape": list(obs_shape),
                            "num_actions": num_actions,
                            "config": asdict(vcfg),
                            "reward_clip": is_official,
                            "online": agent.online.state_dict(),
                            "target": agent.target.state_dict(),
                        }

                    while task.transitions < total_transitions:
                        if replay.size < learning_starts:
                            actions = replay_rng.integers(num_actions, size=config.num_envs)
                        else:
                            actions = agent.act(task.observation, deterministic=False)
                            if is_official:
                                eps = max(0.01, 1.0 - 0.99 * (task.transitions / max(1, eps_steps)))
                                mask = replay_rng.random(config.num_envs) < eps
                                if mask.any():
                                    actions[mask] = replay_rng.integers(num_actions, size=int(mask.sum()))
                        s, r, ns, term, trunc, ended = task.step(actions)
                        recent_ended.extend(ended)
                        r_store = np.clip(r, -1.0, 1.0) if is_official else r
                        for i in range(config.num_envs):
                            for trans in nstep.append(i, s[i], actions[i], r_store[i], ns[i], term[i], trunc[i]):
                                replay.add(trans)
                        step_idx += 1
                        if replay.size >= learning_starts and step_idx % update_every == 0:
                            beta = (
                                0.45
                                if is_official
                                else min(1.0, 0.4 + 0.6 * (task.transitions / max(1, total_transitions)))
                            )
                            for _ in range(updates_per_step):
                                last_info = agent.update(replay, replay_rng, beta=beta)
                            if algorithm == "bbf_lite" and agent.updates >= next_reset:
                                shrink_and_perturb_value_agent(agent, alpha=0.5)
                                next_reset += reset_interval
                        if step_idx % 128 == 0:
                            extra = {f"learner/{k}": v for k, v in (last_info or {}).items()}
                            extra["learner/grad_samples"] = float(agent.updates * vcfg.batch_size)
                            if is_official:
                                extra["learner/epsilon"] = max(
                                    0.01, 1.0 - 0.99 * (task.transitions / max(1, eps_steps))
                                )
                            _log_window(task.transitions, extra)
                        if task.transitions >= next_eval:
                            final_eval = _run_eval(
                                task.transitions, lambda o: agent.act(o, deterministic=True), ckpt_fn=_btr_ckpt
                            )
                            next_eval += eval_every

                    final_eval = _run_eval(
                        task.transitions, lambda o: agent.act(o, deterministic=True), ckpt_fn=_btr_ckpt
                    )
                    _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_btr_ckpt()})

            # ----- QR-DQN -----
            elif algorithm == "qrdqn":
                qcfg = QRDQNConfig(
                    capacity=min(250_000, max(20_000, total_transitions)),
                    learning_starts=min(4096, max(256, total_transitions // 20)),
                    eps_decay_steps=max(2000, int(0.5 * total_transitions)),
                )
                agent = QRDQNAgent(obs_shape, num_actions, qcfg, device=use_device, seed=config.seed)
                replay_dtype = np.uint8 if len(obs_shape) == 3 else np.float32
                replay = Replay(qcfg.capacity, obs_shape, dtype=replay_dtype, alpha=0.2)
                replay_rng = np.random.default_rng(config.seed + 5252)
                nstep = NStep(config.num_envs, n=qcfg.n_step, gamma=qcfg.gamma)
                last_info = None
                step_idx = 0

                q_update_every = max(1, 2 if config.num_envs >= 32 else qcfg.update_every)

                def _qrdqn_ckpt():
                    return {
                        "algorithm": algorithm,
                        "obs_shape": list(obs_shape),
                        "num_actions": num_actions,
                        "config": asdict(qcfg),
                        "online": agent.online.state_dict(),
                        "target": agent.target.state_dict(),
                    }

                while task.transitions < total_transitions:
                    agent.env_steps = task.transitions
                    actions = agent.act(task.observation, deterministic=False)
                    s, r, ns, term, trunc, ended = task.step(actions)
                    recent_ended.extend(ended)
                    for i in range(config.num_envs):
                        for trans in nstep.append(i, s[i], actions[i], r[i], ns[i], term[i], trunc[i]):
                            replay.add(trans)
                    step_idx += 1
                    if replay.size >= qcfg.learning_starts and step_idx % q_update_every == 0:
                        last_info = agent.update(replay, replay_rng)
                    if step_idx % 128 == 0:
                        extra = {f"learner/{k}": v for k, v in (last_info or {}).items()}
                        _log_window(task.transitions, extra)
                    if task.transitions >= next_eval:
                        final_eval = _run_eval(
                            task.transitions, lambda o: agent.act(o, deterministic=True), ckpt_fn=_qrdqn_ckpt
                        )
                        next_eval += eval_every

                final_eval = _run_eval(
                    task.transitions, lambda o: agent.act(o, deterministic=True), ckpt_fn=_qrdqn_ckpt
                )
                _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_qrdqn_ckpt()})

            # ----- GA (Elitist Genetic Algorithm) -----
            elif algorithm == "ga":
                rng = np.random.default_rng(config.seed + 9001)
                template = EvoPolicyNet(obs_shape, num_actions, hidden=64).to(use_device)
                pop_size = max(8, config.num_envs)
                elite = max(2, pop_size // 4)
                sigma = 0.08
                base = template.get_flat()
                population = np.stack(
                    [base + rng.normal(0.0, 0.25, size=base.shape).astype(np.float32) for _ in range(pop_size)]
                )
                champion = population[0].copy()
                champion_fit = -1e18
                gen = 0
                eval_cap = min(config.max_episode_steps, max(200, config.idle_limit + 200))

                def _ga_ckpt():
                    return {
                        "algorithm": algorithm,
                        "obs_shape": list(obs_shape),
                        "num_actions": num_actions,
                        "genome": champion.copy(),
                    }

                while task.transitions < total_transitions:
                    rem = total_transitions - task.transitions
                    fitness, _, ended = _evaluate_population_in_task(
                        task, population, template, torch.device(use_device),
                        max_eval_steps=eval_cap, budget_remaining=rem,
                    )
                    recent_ended.extend(ended)
                    order = np.argsort(-fitness, kind="stable")
                    if fitness[order[0]] > champion_fit:
                        champion_fit = float(fitness[order[0]])
                        champion = population[order[0]].copy()
                    gen += 1
                    _log_window(
                        task.transitions,
                        {
                            "learner/generation": float(gen),
                            "learner/best_fitness": float(fitness[order[0]]),
                            "learner/mean_fitness": float(fitness.mean()),
                        },
                    )
                    next_pop = [population[i].copy() for i in order[:elite]]
                    while len(next_pop) < pop_size:
                        p1 = max(rng.integers(pop_size, size=3), key=lambda i: fitness[i])
                        p2 = max(rng.integers(pop_size, size=3), key=lambda i: fitness[i])
                        child = np.where(rng.random(base.shape) < 0.5, population[p1], population[p2])
                        child = np.clip(child + rng.normal(0.0, sigma, size=base.shape), -5.0, 5.0).astype(np.float32)
                        next_pop.append(child)
                    population = np.stack(next_pop)
                    if task.transitions >= next_eval:
                        template.set_flat(champion)
                        final_eval = _run_eval(
                            task.transitions, lambda o: template.act(o, torch.device(use_device)), ckpt_fn=_ga_ckpt
                        )
                        next_eval += eval_every

                template.set_flat(champion)
                final_eval = _run_eval(
                    task.transitions, lambda o: template.act(o, torch.device(use_device)), ckpt_fn=_ga_ckpt
                )
                _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_ga_ckpt()})

            # ----- ES (Antithetic OpenAI-ES) -----
            elif algorithm == "es":
                rng = np.random.default_rng(config.seed + 9002)
                template = EvoPolicyNet(obs_shape, num_actions, hidden=64).to(use_device)
                half_pop = max(4, config.num_envs // 2)
                sigma = 0.06
                lr_es = 0.03
                theta = template.get_flat().astype(np.float64)
                adam_m = np.zeros_like(theta)
                adam_v = np.zeros_like(theta)
                best_theta = theta.copy()
                best_fit = -1e18
                gen = 0
                eval_cap = min(config.max_episode_steps, max(200, config.idle_limit + 200))

                def _es_ckpt():
                    return {
                        "algorithm": algorithm,
                        "obs_shape": list(obs_shape),
                        "num_actions": num_actions,
                        "genome": best_theta.astype(np.float32).copy(),
                    }

                while task.transitions < total_transitions:
                    rem = total_transitions - task.transitions
                    eps = rng.normal(0.0, 1.0, size=(half_pop, len(theta))).astype(np.float32)
                    genomes = np.concatenate(
                        [theta[None, :] + sigma * eps, theta[None, :] - sigma * eps], axis=0
                    ).astype(np.float32)
                    fitness, _, ended = _evaluate_population_in_task(
                        task, genomes, template, torch.device(use_device),
                        max_eval_steps=eval_cap, budget_remaining=rem,
                    )
                    recent_ended.extend(ended)
                    best_i = int(np.argmax(fitness))
                    if fitness[best_i] > best_fit:
                        best_fit = float(fitness[best_i])
                        best_theta = genomes[best_i].astype(np.float64).copy()
                    ranks = np.empty(len(fitness), dtype=np.float64)
                    ranks[np.argsort(fitness)] = np.linspace(-0.5, 0.5, len(fitness))
                    shaped_diff = ranks[:half_pop] - ranks[half_pop:]
                    grad = (shaped_diff[:, None] * eps).mean(axis=0) / sigma
                    gen += 1
                    adam_m = 0.9 * adam_m + 0.1 * grad
                    adam_v = 0.999 * adam_v + 0.001 * (grad * grad)
                    m_hat = adam_m / (1.0 - 0.9 ** gen)
                    v_hat = adam_v / (1.0 - 0.999 ** gen)
                    theta = np.clip(theta + lr_es * m_hat / (np.sqrt(v_hat) + 1e-8), -5.0, 5.0)
                    _log_window(
                        task.transitions,
                        {
                            "learner/generation": float(gen),
                            "learner/best_fitness": float(fitness[best_i]),
                            "learner/mean_fitness": float(fitness.mean()),
                        },
                    )
                    if task.transitions >= next_eval:
                        template.set_flat(best_theta.astype(np.float32))
                        final_eval = _run_eval(
                            task.transitions, lambda o: template.act(o, torch.device(use_device)), ckpt_fn=_es_ckpt
                        )
                        next_eval += eval_every

                template.set_flat(best_theta.astype(np.float32))
                final_eval = _run_eval(
                    task.transitions, lambda o: template.act(o, torch.device(use_device)), ckpt_fn=_es_ckpt
                )
                _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_es_ckpt()})

            # ----- World Model (Guarded Gaussian RSSM + Imagined Actor-Critic) -----
            elif algorithm == "world_model":
                dis_w = 0.05 if config.track == "unknown_route" else 0.01
                agent = WorldModelAgent(
                    obs_shape,
                    num_actions,
                    device=use_device,
                    seed=config.seed,
                    horizon=8,
                    disagreement_weight=dis_w,
                )
                seq_buf = SequenceReplay(
                    obs_shape, capacity=min(120_000, max(16_000, total_transitions))
                )
                warmup = min(4096, max(256, total_transitions // 12))
                seq_len = 16
                is_first = np.ones(config.num_envs, dtype=bool)
                env_obs_q = [[] for _ in range(config.num_envs)]
                env_act_q = [[] for _ in range(config.num_envs)]
                env_rew_q = [[] for _ in range(config.num_envs)]
                env_done_q = [[] for _ in range(config.num_envs)]
                env_first_q = [[] for _ in range(config.num_envs)]
                agent.reset_state(np.ones(config.num_envs, dtype=bool))
                step_idx = 0
                last_info = None

                def _wm_ckpt():
                    return {
                        "algorithm": algorithm,
                        "obs_shape": list(obs_shape),
                        "num_actions": num_actions,
                        "model": agent.model.state_dict(),
                    }

                while task.transitions < total_transitions:
                    actions = agent.act(task.observation, deterministic=False)
                    s, r, _, term, trunc, ended = task.step(actions)
                    recent_ended.extend(ended)
                    dones = term | trunc
                    for i in range(config.num_envs):
                        env_obs_q[i].append(s[i])
                        env_act_q[i].append(int(actions[i]))
                        env_rew_q[i].append(float(r[i]))
                        env_done_q[i].append(bool(term[i]))
                        env_first_q[i].append(bool(is_first[i]))
                        if dones[i] or len(env_act_q[i]) >= 32:
                            seq_buf.add_episode_chunk(
                                env_obs_q[i], env_act_q[i], env_rew_q[i], env_done_q[i], env_first_q[i]
                            )
                            env_obs_q[i].clear()
                            env_act_q[i].clear()
                            env_rew_q[i].clear()
                            env_done_q[i].clear()
                            env_first_q[i].clear()
                    is_first = dones.copy()
                    if dones.any():
                        agent.reset_state(dones)
                    step_idx += 1
                    wm_every = 4 if config.num_envs >= 32 else 8
                    if seq_buf.size >= max(seq_len + 4, warmup // 4) and step_idx % wm_every == 0:
                        last_info = agent.train_step(
                            seq_buf,
                            batch_size=16,
                            seq_len=seq_len,
                            train_policy=(task.transitions >= warmup),
                        )
                    if step_idx % 128 == 0:
                        extra = {f"learner/{k}": v for k, v in (last_info or {}).items()}
                        _log_window(task.transitions, extra)
                    if task.transitions >= next_eval:
                        saved = (agent.state, agent.prev_action, agent.is_first)
                        agent.state = None
                        final_eval = _run_eval(
                            task.transitions,
                            lambda o: agent.act(o, deterministic=True),
                            lambda m: agent.reset_state(m),
                            ckpt_fn=_wm_ckpt,
                        )
                        agent.state, agent.prev_action, agent.is_first = saved
                        next_eval += eval_every

                imagined_transitions = agent.imagined_transitions
                agent.state = None
                final_eval = _run_eval(
                    task.transitions,
                    lambda o: agent.act(o, deterministic=True),
                    lambda m: agent.reset_state(m),
                    ckpt_fn=_wm_ckpt,
                )
                _save_ckpt("final.pt", {"step": int(task.transitions), "eval": final_eval, **_wm_ckpt()})

            summary = {
                "real_transitions": int(task.transitions),
                "imagined_transitions": int(imagined_transitions),
                "task_metrics": task.metrics(),
                "final_eval": final_eval,
                **({"final_sampled_eval": final_sampled_eval} if final_sampled_eval is not None else {}),
            }
            tracker.finish(summary, status="completed")
            return {
                "run_id": tracker.run_id,
                "run_dir": str(tracker.run_dir),
                **summary,
            }
        except Exception as exc:
            tracker.finish({"error": repr(exc)}, status="failed")
            raise
