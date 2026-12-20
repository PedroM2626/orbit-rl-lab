"""Bayesian/Bootstrapped Q-Learning (BQL) and Offline RL algorithms (BC, CQL, IQL, BCQ).

Implements:
1. `BQLLearner`: Bootstrapped / Bayesian Q-Learning with `K` ensemble Q-heads + fixed
   randomized prior functions (Osband et al., NeurIPS 2018) supporting Thompson Sampling
   and epistemic UCB (`mean + beta * std`) exploration.
2. `BCLearner`: Behavioral Cloning via cross-entropy.
3. `DiscreteCQLLearner`: Conservative Q-Learning (Kumar et al., NeurIPS 2020) for discrete actions.
4. `IQLLearner`: Implicit Q-Learning (Kostrikov et al., ICLR 2022) with expectile V-regression
   (`L_2^tau`), in-sample Q-learning (zero OOD action queries), and advantage-weighted actor (AWR).
5. `DiscreteBCQLearner`: Batch-Constrained Q-Learning (Fujimoto et al., ICML 2019) with a
   learned behavioral generator `G_omega(a|s)` constraining Bellman backups to `G(a|s)/max G >= tau`.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _mlp(in_dim: int, out_dim: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )


class BQLLearner:
    """Bootstrapped / Bayesian Q-Learning with Randomized Prior Functions (Osband et al. 2018).

    Maintains `K` ensemble Q-networks `Q_k(s, a) = f_k(s, a) + prior_scale * p_k(s, a)`
    where `p_k` is a frozen randomized prior network. Epistemic posterior uncertainty is
    `sigma(s, a) = std_k(Q_k(s, a))`, enabling:
    - Thompson Sampling (pick one posterior head `k ~ Uniform{0..K-1}` per episode), or
    - Epistemic UCB (`argmax_a mean_k(Q_k) + ucb_beta * std_k(Q_k)`).
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        num_heads: int = 5,
        hidden: int = 128,
        prior_scale: float = 1.0,
        gamma: float = 0.99,
        lr: float = 5e-4,
        tau: float = 0.01,
        device: torch.device | str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.num_heads = num_heads
        self.prior_scale = prior_scale
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.heads = nn.ModuleList([_mlp(obs_dim, num_actions, hidden) for _ in range(num_heads)]).to(self.device)
        self.target_heads = copy.deepcopy(self.heads).to(self.device)
        self.priors = nn.ModuleList([_mlp(obs_dim, num_actions, hidden) for _ in range(num_heads)]).to(self.device)
        for p in self.priors.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.heads.parameters(), lr=lr)

    def q_ensemble(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Return posterior Q-ensemble tensor `[K, B, A]`."""
        nets = self.target_heads if target else self.heads
        qs = [net(obs) + self.prior_scale * prior(obs) for net, prior in zip(nets, self.priors)]
        return torch.stack(qs, dim=0)

    def posterior_stats(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean_q [B, A], std_q [B, A])` across the `K` Bayesian ensemble heads."""
        ens = self.q_ensemble(obs, target=False)
        return ens.mean(dim=0), ens.std(dim=0, unbiased=False)

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        mode: str = "thompson",
        head_idx: int | None = None,
        ucb_beta: float = 1.0,
    ) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if mode == "greedy":
            mean_q, _ = self.posterior_stats(x)
            return mean_q.argmax(dim=-1).cpu().numpy()
        if mode == "ucb":
            mean_q, std_q = self.posterior_stats(x)
            return (mean_q + ucb_beta * std_q).argmax(dim=-1).cpu().numpy()
        # Default: Thompson Sampling from a sampled posterior head
        k = int(np.random.randint(0, self.num_heads)) if head_idx is None else int(head_idx) % self.num_heads
        q_k = self.heads[k](x) + self.prior_scale * self.priors[k](x)
        return q_k.argmax(dim=-1).cpu().numpy()

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
        bootstrap_prob: float = 0.8,
    ) -> float:
        """Double-DQN bootstrapped update with per-head Bernoulli masks."""
        ens = self.q_ensemble(obs, target=False)  # [K, B, A]
        idx = actions.long().view(1, -1, 1).expand(self.num_heads, -1, 1)
        q_taken = ens.gather(-1, idx).squeeze(-1)  # [K, B]

        with torch.no_grad():
            next_online = self.q_ensemble(next_obs, target=False)  # [K, B, A]
            next_acts = next_online.argmax(dim=-1, keepdim=True)  # [K, B, 1]
            next_target = self.q_ensemble(next_obs, target=True).gather(-1, next_acts).squeeze(-1)  # [K, B]
            target = rewards.unsqueeze(0) + self.gamma * (1.0 - done.unsqueeze(0)) * next_target

        mask = (torch.rand((self.num_heads, obs.shape[0]), device=self.device) < bootstrap_prob).float()
        td_err = F.smooth_l1_loss(q_taken, target, reduction="none")
        loss = (td_err * mask).sum() / mask.sum().clamp(min=1.0)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.heads.parameters(), 10.0)
        self.opt.step()

        with torch.no_grad():
            for p, tp in zip(self.heads.parameters(), self.target_heads.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return float(loss.item())


class BCLearner:
    """Discrete Behavioral Cloning baseline."""

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 256, lr: float = 1e-3, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.net = _mlp(obs_dim, num_actions, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def update(self, obs: torch.Tensor, actions: torch.Tensor, **kwargs) -> float:
        logits = self.net(obs)
        loss = F.cross_entropy(logits, actions.long())
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.net(x)
        if greedy:
            return logits.argmax(dim=-1).cpu().numpy()
        return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()


class DiscreteCQLLearner:
    """Discrete Conservative Q-Learning (Kumar et al., NeurIPS 2020)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int = 256,
        alpha: float = 0.5,
        gamma: float = 0.99,
        lr: float = 5e-4,
        tau: float = 0.01,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.q = _mlp(obs_dim, num_actions, hidden).to(self.device)
        self.target_q = copy.deepcopy(self.q).to(self.device)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> float:
        q_all = self.q(obs)
        q_taken = q_all.gather(1, actions.long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_v = self.target_q(next_obs).max(dim=-1).values
            target = rewards + self.gamma * (1.0 - done) * next_v
        td_loss = F.smooth_l1_loss(q_taken, target)
        cql_pen = (torch.logsumexp(q_all, dim=-1) - q_taken).mean()
        loss = td_loss + self.alpha * cql_pen

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.target_q.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return float(loss.item())

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return self.q(x).argmax(dim=-1).cpu().numpy()


class IQLLearner:
    """Implicit Q-Learning (Kostrikov et al., ICLR 2022) for discrete action spaces.

    Avoids querying out-of-distribution actions entirely by fitting `V(s)` via
    asymmetric expectile regression `L_2^tau(Q_target(s, a) - V(s))` on dataset actions,
    updating `Q(s, a)` toward `r + gamma * (1 - d) * V(s')`, and extracting a policy
    via Advantage-Weighted Regression (`exp(beta * (Q - V)) * log pi(a|s)`).
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int = 256,
        expectile: float = 0.7,
        beta: float = 3.0,
        gamma: float = 0.99,
        lr: float = 5e-4,
        tau: float = 0.01,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.expectile = expectile
        self.beta = beta
        self.gamma = gamma
        self.tau = tau

        self.q = _mlp(obs_dim, num_actions, hidden).to(self.device)
        self.target_q = copy.deepcopy(self.q).to(self.device)
        self.v = _mlp(obs_dim, 1, hidden).to(self.device)
        self.policy = _mlp(obs_dim, num_actions, hidden).to(self.device)

        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.pi_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)

    @staticmethod
    def expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
        weight = torch.where(diff > 0.0, expectile, 1.0 - expectile)
        return (weight * diff.square()).mean()

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> dict[str, float]:
        act = actions.long()
        # 1. Expectile V-loss (strictly in-sample)
        with torch.no_grad():
            q_tgt = self.target_q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        v_pred = self.v(obs).squeeze(-1)
        v_loss = self.expectile_loss(q_tgt - v_pred, self.expectile)
        self.v_opt.zero_grad(set_to_none=True)
        v_loss.backward()
        nn.utils.clip_grad_norm_(self.v.parameters(), 10.0)
        self.v_opt.step()

        # 2. Q-loss toward r + gamma * V(s')
        with torch.no_grad():
            v_next = self.v(next_obs).squeeze(-1)
            q_backup = rewards + self.gamma * (1.0 - done) * v_next
        q_pred = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        q_loss = F.smooth_l1_loss(q_pred, q_backup)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.q_opt.step()

        # 3. AWR Policy extraction
        with torch.no_grad():
            adv = q_tgt - self.v(obs).squeeze(-1)
            weights = torch.exp((self.beta * adv).clamp(max=10.0)).clamp(max=100.0)
        logits = self.policy(obs)
        logp = F.log_softmax(logits, dim=-1).gather(1, act.unsqueeze(1)).squeeze(1)
        pi_loss = -(weights * logp).mean()
        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.pi_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.target_q.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return {"v_loss": float(v_loss.item()), "q_loss": float(q_loss.item()), "pi_loss": float(pi_loss.item())}

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.policy(x)
        if greedy:
            return logits.argmax(dim=-1).cpu().numpy()
        return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()


class DiscreteBCQLearner:
    """Discrete Batch-Constrained Q-Learning (Fujimoto et al., ICML 2019).

    Fits a behavioral generator `G_omega(a|s)` via cross-entropy and masks both Bellman
    targets and greedy evaluation to in-support actions satisfying
    `G_omega(a|s) / max_{a'} G_omega(a'|s) >= threshold`.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int = 256,
        threshold: float = 0.3,
        gamma: float = 0.99,
        lr: float = 5e-4,
        tau: float = 0.01,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.threshold = threshold
        self.gamma = gamma
        self.tau = tau

        self.q = _mlp(obs_dim, num_actions, hidden).to(self.device)
        self.target_q = copy.deepcopy(self.q).to(self.device)
        self.gen = _mlp(obs_dim, num_actions, hidden).to(self.device)

        self.opt = torch.optim.Adam(list(self.q.parameters()) + list(self.gen.parameters()), lr=lr)

    def support_mask(self, obs: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.gen(obs), dim=-1)
        rel = probs / probs.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        return rel >= self.threshold

    def update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> float:
        act = actions.long()
        gen_logits = self.gen(obs)
        gen_loss = F.cross_entropy(gen_logits, act)

        q_pred = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            mask = self.support_mask(next_obs)
            next_q_online = self.q(next_obs).masked_fill(~mask, -1e9)
            next_act = next_q_online.argmax(dim=-1, keepdim=True)
            next_v = self.target_q(next_obs).gather(1, next_act).squeeze(1)
            target = rewards + self.gamma * (1.0 - done) * next_v

        q_loss = F.smooth_l1_loss(q_pred, target)
        loss = q_loss + gen_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.q.parameters()) + list(self.gen.parameters()), 10.0)
        self.opt.step()

        with torch.no_grad():
            for p, tp in zip(self.q.parameters(), self.target_q.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return float(loss.item())

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = True) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask = self.support_mask(x)
        q_masked = self.q(x).masked_fill(~mask, -1e9)
        return q_masked.argmax(dim=-1).cpu().numpy()
