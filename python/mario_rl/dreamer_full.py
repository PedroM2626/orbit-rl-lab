"""Full DreamerV3-style World Model + Latent Imagination Actor-Critic for Orbit.

Unlike open-loop MPC world models, `FullDreamerAgent` implements the complete
DreamerV3 architecture (Hafner et al., 2023):
1. Discrete Categorical RSSM (`num_cats x cat_dim` latents with 1% unimix and
   straight-through gradients) + deterministic GRU recurrent state `h_t`.
2. Symlog observation decoder, symlog reward predictor, and Bernoulli continue predictor.
3. KL-balanced dynamics/representation loss (`0.8 * KL(sg(post) || prior) + 0.2 * KL(post || sg(prior))`)
   with `free_bits = 1.0`.
4. Latent imagination rollouts of horizon `H` starting from posterior states,
   computing `lambda`-returns (`V_lambda`) and updating an Imagination Actor + Critic
   (with EMA target critic and return percentile normalization).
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


def _unimix_logits(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    uniform = torch.full_like(probs, 1.0 / probs.shape[-1])
    mixed = (1.0 - unimix) * probs + unimix * uniform
    return torch.log(mixed.clamp(min=1e-8))


def _sample_categorical_st(logits: torch.Tensor, unimix: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample straight-through one-hot categorical latent `[..., num_cats, cat_dim]`."""
    log_p = _unimix_logits(logits, unimix)
    probs = log_p.exp()
    idx = torch.distributions.Categorical(probs=probs).sample()
    one_hot = F.one_hot(idx, num_classes=logits.shape[-1]).to(probs.dtype)
    st = one_hot + probs - probs.detach()
    return st, log_p


def _kl_categorical(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=(-1, -2))


class CategoricalRSSM(nn.Module):
    """DreamerV3-style Recurrent State-Space Model with discrete categorical latents."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        deter_dim: int = 128,
        num_cats: int = 16,
        cat_dim: int = 8,
        hidden: int = 128,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.deter_dim = deter_dim
        self.num_cats = num_cats
        self.cat_dim = cat_dim
        self.stoch_dim = num_cats * cat_dim
        self.feat_dim = deter_dim + self.stoch_dim

        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.pre_gru = nn.Sequential(
            nn.Linear(self.stoch_dim + num_actions, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden, deter_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.stoch_dim),
        )

        self.obs_dec = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, obs_dim),
        )
        self.rew_head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((batch_size, self.deter_dim), device=device),
            torch.zeros((batch_size, self.stoch_dim), device=device),
        )

    def img_step(self, h: torch.Tensor, z: torch.Tensor, action_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.pre_gru(torch.cat((z, action_oh), dim=-1))
        h_next = self.gru(x, h)
        prior_logits = self.prior_net(h_next).view(-1, self.num_cats, self.cat_dim)
        z_next, prior_log_p = _sample_categorical_st(prior_logits)
        return h_next, z_next.flatten(1), prior_log_p

    def obs_step(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        action_oh: torch.Tensor,
        obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.pre_gru(torch.cat((z, action_oh), dim=-1))
        h_next = self.gru(x, h)
        prior_logits = self.prior_net(h_next).view(-1, self.num_cats, self.cat_dim)
        prior_log_p = _unimix_logits(prior_logits)

        enc = self.obs_enc(symlog(obs))
        post_logits = self.post_net(torch.cat((h_next, enc), dim=-1)).view(-1, self.num_cats, self.cat_dim)
        z_next, post_log_p = _sample_categorical_st(post_logits)
        return h_next, z_next.flatten(1), prior_log_p, post_log_p


class FullDreamerAgent:
    """Complete DreamerV3 agent: World Model + Imagination Actor-Critic."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        deter_dim: int = 128,
        num_cats: int = 16,
        cat_dim: int = 8,
        hidden: int = 128,
        imagination_horizon: int = 15,
        gamma: float = 0.99,
        lam: float = 0.95,
        free_bits: float = 1.0,
        entropy_coef: float = 3e-3,
        wm_lr: float = 3e-4,
        ac_lr: float = 1e-4,
        device: torch.device | str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.horizon = imagination_horizon
        self.gamma = gamma
        self.lam = lam
        self.free_bits = free_bits
        self.entropy_coef = entropy_coef
        self.device = torch.device(device)

        self.wm = CategoricalRSSM(obs_dim, num_actions, deter_dim, num_cats, cat_dim, hidden).to(self.device)
        feat_dim = self.wm.feat_dim

        self.actor = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_actions),
        ).to(self.device)
        self.critic = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)

        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=wm_lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=ac_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=ac_lr)

        # Running return scale (percentile EMA)
        self.ret_scale = 1.0

    @torch.no_grad()
    def act_step(
        self,
        obs: np.ndarray,
        state: tuple[torch.Tensor, torch.Tensor] | None,
        prev_action: np.ndarray | None,
        greedy: bool = False,
    ) -> tuple[np.ndarray, tuple[torch.Tensor, torch.Tensor]]:
        """Update latent belief with live observation and sample/pick action from imagination actor."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        bsz = obs_t.shape[0]
        if state is None:
            h, z = self.wm.init_state(bsz, self.device)
            act_oh = torch.zeros((bsz, self.num_actions), device=self.device)
        else:
            h, z = state
            act_oh = F.one_hot(
                torch.as_tensor(prev_action, dtype=torch.long, device=self.device),
                num_classes=self.num_actions,
            ).float()
        h, z, _, _ = self.wm.obs_step(h, z, act_oh, obs_t)
        feat = torch.cat((h, z), dim=-1)
        logits = self.actor(feat)
        if greedy:
            action = logits.argmax(dim=-1)
        else:
            action = torch.distributions.Categorical(logits=logits).sample()
        return action.cpu().numpy(), (h, z)

    def update(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> dict[str, float]:
        """Train World Model on real sequences `[B, T, ...]` and Actor-Critic in latent imagination.

        Returns dictionary of scalar losses (`wm_loss`, `kl_loss`, `actor_loss`, `critic_loss`).
        """
        bsz, seq_len, _ = obs_seq.shape
        h, z = self.wm.init_state(bsz, self.device)
        act_oh_seq = F.one_hot(act_seq.long(), num_classes=self.num_actions).float()

        feats, post_hs, post_zs = [], [], []
        dyn_kls, rep_kls = [], []
        for t in range(seq_len):
            prev_a = torch.zeros_like(act_oh_seq[:, 0]) if t == 0 else act_oh_seq[:, t - 1]
            h, z, prior_lp, post_lp = self.wm.obs_step(h, z, prev_a, obs_seq[:, t])
            feats.append(torch.cat((h, z), dim=-1))
            post_hs.append(h.detach())
            post_zs.append(z.detach())
            # KL balancing (0.8 dynamics / 0.2 representation) + free bits
            dyn_kl = _kl_categorical(post_lp.detach(), prior_lp).clamp(min=self.free_bits)
            rep_kl = _kl_categorical(post_lp, prior_lp.detach()).clamp(min=self.free_bits)
            dyn_kls.append(dyn_kl)
            rep_kls.append(rep_kl)

        feat_seq = torch.stack(feats, dim=1)  # [B, T, F]
        pred_obs = self.wm.obs_dec(feat_seq)
        pred_rew = self.wm.rew_head(feat_seq).squeeze(-1)
        pred_cont = self.wm.cont_head(feat_seq).squeeze(-1)

        obs_loss = F.mse_loss(pred_obs, symlog(obs_seq))
        rew_loss = F.mse_loss(pred_rew, symlog(rew_seq))
        cont_loss = F.binary_cross_entropy_with_logits(pred_cont, 1.0 - done_seq.float())
        kl_loss = (0.8 * torch.stack(dyn_kls, dim=1) + 0.2 * torch.stack(rep_kls, dim=1)).mean()
        wm_loss = obs_loss + rew_loss + cont_loss + 0.5 * kl_loss

        self.wm_opt.zero_grad(set_to_none=True)
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), 100.0)
        self.wm_opt.step()

        # --- Latent Imagination Rollout (H steps from all posterior states) ---
        start_h = torch.cat(post_hs, dim=0)  # [B*T, D]
        start_z = torch.cat(post_zs, dim=0)  # [B*T, S]

        # Freeze world model parameters during imagination actor-critic updates
        for p in self.wm.parameters():
            p.requires_grad_(False)
        try:
            img_feats, img_logps, img_ents = [], [], []
            ih, iz = start_h, start_z
            for _ in range(self.horizon):
                feat = torch.cat((ih, iz), dim=-1)
                logits = self.actor(feat)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                img_feats.append(feat)
                img_logps.append(dist.log_prob(a))
                img_ents.append(dist.entropy())
                a_oh = F.one_hot(a, num_classes=self.num_actions).float()
                ih, iz, _ = self.wm.img_step(ih, iz, a_oh)
            last_feat = torch.cat((ih, iz), dim=-1)

            feat_stack = torch.stack(img_feats, dim=0)  # [H, N, F]
            with torch.no_grad():
                img_rew = symexp(self.wm.rew_head(feat_stack).squeeze(-1))  # [H, N]
                img_cont = torch.sigmoid(self.wm.cont_head(feat_stack).squeeze(-1)) * self.gamma  # [H, N]
                target_vals = symexp(self.target_critic(feat_stack).squeeze(-1))  # [H, N]
                last_val = symexp(self.target_critic(last_feat).squeeze(-1))  # [N]

                # Compute DreamerV3 lambda-returns V_lambda
                returns = torch.empty_like(img_rew)
                next_v = last_val
                for t in reversed(range(self.horizon)):
                    bootstrap = target_vals[t + 1] if t + 1 < self.horizon else last_val
                    next_v = img_rew[t] + img_cont[t] * ((1.0 - self.lam) * bootstrap + self.lam * next_v)
                    returns[t] = next_v

                # Discount weights along imagination trajectory
                weights = torch.cumprod(
                    torch.cat((torch.ones_like(img_cont[:1]), img_cont[:-1]), dim=0),
                    dim=0,
                )
                # Percentile return scaling (5th-95th percentile EMA)
                flat_r = returns.flatten()
                q95 = torch.quantile(flat_r, 0.95).item()
                q05 = torch.quantile(flat_r, 0.05).item()
                self.ret_scale = 0.99 * self.ret_scale + 0.01 * max(1.0, q95 - q05)
                adv = (returns - target_vals) / max(self.ret_scale, 1.0)

            logp_stack = torch.stack(img_logps, dim=0)
            ent_stack = torch.stack(img_ents, dim=0)
            actor_loss = -(weights * (logp_stack * adv + self.entropy_coef * ent_stack)).mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
            self.actor_opt.step()

            pred_v = self.critic(feat_stack.detach()).squeeze(-1)
            critic_loss = (weights * (pred_v - symlog(returns)).square()).mean()
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
            self.critic_opt.step()

            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                    tp.data.mul_(0.98).add_(p.data, alpha=0.02)
        finally:
            for p in self.wm.parameters():
                p.requires_grad_(True)

        return {
            "wm_loss": float(wm_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
        }
