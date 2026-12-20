"""Complete TD-MPC2 (Hansen et al., ICLR 2024) for discrete 3D platforming in Orbit.

Implements the full TD-MPC2 architecture:
1. `SimNorm`: Simplicial latent normalization (group-wise softmax over L=8 groups).
2. Implicit latent encoder `h(s) -> z` and latent dynamics `d(z, a) -> z'`.
3. Two-hot symlog distributional reward predictor `R(z, a)` and 5-head ensemble
   distributional Q-critics `Q_1..5(z, a)` with EMA target ensemble.
4. Max-entropy prior policy `pi(a | z)` trained by soft Q-distillation.
5. Policy-guided MPPI/CEM latent planning combining prior-policy rollouts with
   iterative categorical distribution refinement over horizon `H`.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp(max=20.0))


class SimNorm(nn.Module):
    """Simplicial Normalization (Hansen et al. 2024): L-group softmax keeping latents bounded."""

    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shape)


class TwoHotEncoder:
    """Two-hot symlog distributional encoding over `num_bins` support atoms in `[vmin, vmax]`."""

    def __init__(self, num_bins: int = 65, vmin: float = -10.0, vmax: float = 10.0, device: torch.device = torch.device("cpu")):
        self.num_bins = num_bins
        self.vmin = vmin
        self.vmax = vmax
        self.bins = torch.linspace(vmin, vmax, num_bins, device=device)
        self.step = (vmax - vmin) / (num_bins - 1)

    def to(self, device: torch.device) -> "TwoHotEncoder":
        self.bins = self.bins.to(device)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        s = symlog(x_safe).clamp(self.vmin, self.vmax)
        pos = ((s - self.vmin) / self.step).clamp(0.0, float(self.num_bins - 1))
        lo = pos.floor().long().clamp(0, self.num_bins - 1)
        hi = (lo + 1).clamp(0, self.num_bins - 1)
        w_hi = (pos - lo.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        out = torch.zeros((*x.shape, self.num_bins), device=x.device, dtype=x.dtype)
        out.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
        out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return out

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return symexp((probs * self.bins).sum(dim=-1))

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        two_hot = self.encode(target)
        return -(two_hot * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def _mlp(in_dim: int, out_dim: int, hidden: int = 128, act_out: nn.Module | None = None) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.Mish(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.Mish(),
        nn.Linear(hidden, out_dim),
    ]
    if act_out is not None:
        layers.append(act_out)
    return nn.Sequential(*layers)


class FullTDMPC2Model(nn.Module):
    """Implicit latent world model with SimNorm, 5-head distributional Q-ensemble, and prior policy."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        latent_dim: int = 128,
        hidden: int = 128,
        num_q: int = 5,
        num_bins: int = 65,
        simnorm_dim: int = 8,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.latent_dim = latent_dim
        self.num_q = num_q
        self.num_bins = num_bins

        self.encoder = _mlp(obs_dim, latent_dim, hidden, SimNorm(simnorm_dim))
        self.dynamics = _mlp(latent_dim + num_actions, latent_dim, hidden, SimNorm(simnorm_dim))
        self.reward_head = _mlp(latent_dim + num_actions, num_bins, hidden)
        self.q_heads = nn.ModuleList([_mlp(latent_dim + num_actions, num_bins, hidden) for _ in range(num_q)])
        self.pi_head = _mlp(latent_dim, num_actions, hidden)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(symlog(obs))

    def next_latent(self, z: torch.Tensor, act_oh: torch.Tensor) -> torch.Tensor:
        return self.dynamics(torch.cat((z, act_oh), dim=-1))

    def reward_logits(self, z: torch.Tensor, act_oh: torch.Tensor) -> torch.Tensor:
        return self.reward_head(torch.cat((z, act_oh), dim=-1))

    def q_logits(self, z: torch.Tensor, act_oh: torch.Tensor) -> torch.Tensor:
        """Return stacked Q-bin logits `[num_q, B, num_bins]`."""
        za = torch.cat((z, act_oh), dim=-1)
        return torch.stack([q(za) for q in self.q_heads], dim=0)

    def policy_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.pi_head(z)


class FullTDMPC2Agent:
    """Complete TD-MPC2 agent with multi-step latent consistency, 5-Q ensemble, and MPPI planning."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        latent_dim: int = 128,
        hidden: int = 128,
        num_q: int = 5,
        num_bins: int = 65,
        gamma: float = 0.99,
        rho: float = 0.5,
        tau: float = 0.01,
        plan_horizon: int = 4,
        num_samples: int = 64,
        num_pi_trajs: int = 16,
        num_elites: int = 12,
        mppi_iters: int = 3,
        temperature: float = 0.5,
        lr: float = 3e-4,
        device: torch.device | str = "cpu",
    ):
        self.num_actions = num_actions
        self.gamma = gamma
        self.rho = rho
        self.tau = tau
        self.plan_horizon = plan_horizon
        self.num_samples = num_samples
        self.num_pi_trajs = num_pi_trajs
        self.num_elites = num_elites
        self.mppi_iters = mppi_iters
        self.temperature = temperature
        self.device = torch.device(device)

        self.two_hot = TwoHotEncoder(num_bins=num_bins, vmin=-10.0, vmax=10.0, device=self.device)
        self.model = FullTDMPC2Model(obs_dim, num_actions, latent_dim, hidden, num_q, num_bins).to(self.device)
        self.target_q = copy.deepcopy(self.model.q_heads).to(self.device)

        wm_params = (
            list(self.model.encoder.parameters())
            + list(self.model.dynamics.parameters())
            + list(self.model.reward_head.parameters())
            + list(self.model.q_heads.parameters())
        )
        self.wm_opt = torch.optim.Adam(wm_params, lr=lr)
        self.pi_opt = torch.optim.Adam(self.model.pi_head.parameters(), lr=lr)

    def _q_values(self, z: torch.Tensor, act_oh: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Decode Q-ensemble values `[num_q, B]`."""
        heads = self.target_q if target else self.model.q_heads
        za = torch.cat((z, act_oh), dim=-1)
        logits = torch.stack([q(za) for q in heads], dim=0)
        return self.two_hot.decode(logits)

    def _min_twin_q(self, z: torch.Tensor, act_oh: torch.Tensor, target: bool = False) -> torch.Tensor:
        """TD-MPC2 random 2-of-5 Q subsample minimum for pessimistic value estimation."""
        qs = self._q_values(z, act_oh, target=target)  # [K, B]
        idx = torch.randperm(qs.shape[0], device=z.device)[:2]
        return qs[idx].min(dim=0).values

    @torch.no_grad()
    def plan(self, obs: np.ndarray, use_mppi: bool = True) -> np.ndarray:
        """Policy-guided discrete MPPI planning in latent space."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        bsz = obs_t.shape[0]
        z0 = self.model.encode(obs_t)  # [B, Z]
        if not use_mppi:
            return self.model.policy_logits(z0).argmax(dim=-1).cpu().numpy()

        H = self.plan_horizon
        N = self.num_samples
        Np = min(self.num_pi_trajs, N)
        # Initialize categorical action distribution [B, H, A] from prior policy rollouts
        probs = torch.full((bsz, H, self.num_actions), 1.0 / self.num_actions, device=self.device)

        # Roll out prior policy trajectories once for warm proposals
        z_pi = z0.unsqueeze(1).expand(bsz, Np, -1).reshape(bsz * Np, -1)
        pi_acts = torch.empty((bsz, Np, H), dtype=torch.long, device=self.device)
        for h in range(H):
            p_logits = torch.nan_to_num(self.model.policy_logits(z_pi), nan=0.0, posinf=20.0, neginf=-20.0)
            a_h = torch.distributions.Categorical(logits=p_logits).sample()
            pi_acts[:, :, h] = a_h.view(bsz, Np)
            a_oh = F.one_hot(a_h, num_classes=self.num_actions).float()
            z_pi = self.model.next_latent(z_pi, a_oh)

        best_first = pi_acts[:, 0, 0]
        for _ in range(self.mppi_iters):
            n_mppi = N - Np
            if n_mppi > 0:
                dist = torch.distributions.Categorical(probs=probs.unsqueeze(1).expand(bsz, n_mppi, H, self.num_actions))
                mppi_acts = dist.sample()  # [B, n_mppi, H]
                cand_acts = torch.cat((pi_acts, mppi_acts), dim=1)  # [B, N, H]
            else:
                cand_acts = pi_acts

            # Score all B * N trajectories in parallel inside latent space
            z = z0.unsqueeze(1).expand(bsz, N, -1).reshape(bsz * N, -1)
            total_ret = torch.zeros(bsz * N, device=self.device)
            disc = 1.0
            for h in range(H):
                a_h = cand_acts[:, :, h].reshape(bsz * N)
                a_oh = F.one_hot(a_h, num_classes=self.num_actions).float()
                r_h = self.two_hot.decode(self.model.reward_logits(z, a_oh))
                total_ret += disc * r_h
                z = self.model.next_latent(z, a_oh)
                disc *= self.gamma
            # Terminal value from prior policy + twin-min Q
            a_last = self.model.policy_logits(z).argmax(dim=-1)
            a_last_oh = F.one_hot(a_last, num_classes=self.num_actions).float()
            total_ret += disc * self._min_twin_q(z, a_last_oh, target=False)

            scores = total_ret.view(bsz, N)
            topk_vals, topk_idx = torch.topk(scores, k=min(self.num_elites, N), dim=1)
            elites = torch.gather(cand_acts, 1, topk_idx.unsqueeze(-1).expand(-1, -1, H))  # [B, E, H]
            w = F.softmax((topk_vals - topk_vals.max(dim=1, keepdim=True).values) / max(self.temperature, 1e-3), dim=1)
            elite_oh = F.one_hot(elites, num_classes=self.num_actions).float()  # [B, E, H, A]
            new_probs = (w[:, :, None, None] * elite_oh).sum(dim=1).clamp(min=1e-3)
            probs = (0.5 * probs + 0.5 * (new_probs / new_probs.sum(dim=-1, keepdim=True)))
            best_first = elites[:, 0, 0]

        return best_first.cpu().numpy()

    def update(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> dict[str, float]:
        """Multi-step TD-MPC2 update on sequences `[B, T+1, D]` obs and `[B, T]` acts/rews/dones."""
        bsz, seq_len = act_seq.shape
        with torch.no_grad():
            target_zs = self.model.encode(obs_seq.reshape(-1, obs_seq.shape[-1])).view(bsz, seq_len + 1, -1)

        z = self.model.encode(obs_seq[:, 0])
        cons_loss = torch.tensor(0.0, device=self.device)
        rew_loss = torch.tensor(0.0, device=self.device)
        q_loss = torch.tensor(0.0, device=self.device)
        zs_for_pi = []

        for t in range(seq_len):
            w_t = self.rho ** t
            a_oh = F.one_hot(act_seq[:, t].long(), num_classes=self.num_actions).float()
            zs_for_pi.append(z.detach())

            # Reward prediction loss (two-hot symlog CE)
            r_logits = self.model.reward_logits(z, a_oh)
            rew_loss = rew_loss + w_t * self.two_hot.loss(r_logits, rew_seq[:, t])

            # Dynamics consistency loss
            z_next = self.model.next_latent(z, a_oh)
            cons_loss = cons_loss + w_t * F.mse_loss(z_next, target_zs[:, t + 1])

            # Distributional 5-Q TD loss
            with torch.no_grad():
                nxt_logits = torch.nan_to_num(self.model.policy_logits(target_zs[:, t + 1]), nan=0.0, posinf=20.0, neginf=-20.0)
                nxt_pi_a = torch.distributions.Categorical(logits=nxt_logits).sample()
                nxt_pi_oh = F.one_hot(nxt_pi_a, num_classes=self.num_actions).float()
                nxt_q = self._min_twin_q(target_zs[:, t + 1], nxt_pi_oh, target=True)
                td_target = rew_seq[:, t] + self.gamma * (1.0 - done_seq[:, t].float()) * nxt_q

            q_logits = self.model.q_logits(z, a_oh)  # [K, B, bins]
            q_step_loss = sum(self.two_hot.loss(q_logits[k], td_target) for k in range(q_logits.shape[0])) / q_logits.shape[0]
            q_loss = q_loss + w_t * q_step_loss
            z = z_next

        wm_loss = 2.0 * cons_loss + 0.5 * rew_loss + 0.5 * q_loss
        self.wm_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.model.encoder.parameters())
            + list(self.model.dynamics.parameters())
            + list(self.model.reward_head.parameters())
            + list(self.model.q_heads.parameters()),
            20.0,
        )
        self.wm_opt.step()

        # Max-entropy prior policy update (exact expectation over discrete actions!)
        z_pi = torch.cat(zs_for_pi, dim=0)  # [B*T, Z]
        logits = self.model.policy_logits(z_pi)
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        with torch.no_grad():
            # Compute Q(z, a) for all actions a
            n_pi = z_pi.shape[0]
            z_exp = z_pi.unsqueeze(1).expand(n_pi, self.num_actions, -1).reshape(n_pi * self.num_actions, -1)
            a_all = torch.eye(self.num_actions, device=self.device).unsqueeze(0).expand(n_pi, -1, -1).reshape(n_pi * self.num_actions, -1)
            q_all = self._min_twin_q(z_exp, a_all, target=False).view(n_pi, self.num_actions)
            q_norm = (q_all - q_all.mean(dim=-1, keepdim=True)) / (q_all.std(dim=-1, keepdim=True) + 1e-4)

        ent = -(probs * logp).sum(dim=-1)
        pi_loss = -((probs * q_norm).sum(dim=-1) + 0.05 * ent).mean()
        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self.model.pi_head.parameters(), 20.0)
        self.pi_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.model.q_heads.parameters(), self.target_q.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

        return {
            "wm_loss": float(wm_loss.item()),
            "cons_loss": float(cons_loss.item()),
            "q_loss": float(q_loss.item()),
            "pi_loss": float(pi_loss.item()),
        }
