"""Factorized and hierarchical discrete action heads + truncation-aware GAE.

Replaces monolithic flat tables when structured exploration or reduced logit
cardinality is needed, while preserving Orbit's native control layout:
  [stick_x, stick_y, jump, crouch, spin]  (or zero-padded to 8 columns for Sunshine).
All direction mappings align directly with `mario_rl.wrappers.DIRECTIONS` with zero
level-specific coordinate rotation.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .wrappers import DIRECTIONS, action_table

ActionHeadType = Literal["flat", "factorized", "hierarchical", "hybrid_continuous"]

# Row 0: stationary (0, 0); Rows 1..8: wrappers.DIRECTIONS (forward first, clockwise).
DIR_9_ROWS: tuple[tuple[float, float], ...] = ((0.0, 0.0), *DIRECTIONS)

# Seven macro skills paired with conditional 9-way direction (when macro != 0).
# Columns: (jump, crouch, spin)
HIERARCHICAL_MACROS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("idle", (0.0, 0.0, 0.0)),
    ("move", (0.0, 0.0, 0.0)),
    ("jump", (1.0, 0.0, 0.0)),
    ("crouch", (0.0, 1.0, 0.0)),
    ("spin", (0.0, 0.0, 1.0)),
    ("jump_crouch", (1.0, 1.0, 0.0)),
    ("jump_spin", (1.0, 0.0, 1.0)),
)


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def controls_to_held(
    controls: torch.Tensor,
    *,
    hold_crouch: bool = True,
) -> torch.Tensor:
    """Convert first-tick controls [..., 5|8] into repeat-tick held controls.

    Matches Orbit's physics contract where jump, spin, and dive are edge-triggered
    taps on tick 0 while directional stick and (optionally) crouch stay held.
    """
    held = controls.clone()
    held[..., 2] = 0.0  # jump tap
    held[..., 4] = 0.0  # spin tap
    if held.shape[-1] >= 8:
        held[..., 5] = 0.0  # dive tap
    if not hold_crouch:
        held[..., 3] = 0.0
    return held


def decode_controls(
    actions: torch.Tensor,
    head_type: ActionHeadType,
    *,
    flat_table: torch.Tensor | np.ndarray | None = None,
    preset: str = "compact21",
    control_width: int = 5,
) -> torch.Tensor:
    """Map discrete/structured actions on `actions.device` to [B, control_width] floats."""
    if control_width not in (5, 8):
        raise ValueError("control_width must be 5 or 8")
    device = actions.device
    if head_type == "flat":
        if flat_table is None:
            flat_table = action_table(preset)
        table = torch.as_tensor(flat_table, dtype=torch.float32, device=device)
        idx = actions.long().reshape(-1)
        out = table.index_select(0, idx)
        if out.shape[1] < control_width:
            pad = out.new_zeros((out.shape[0], control_width - out.shape[1]))
            out = torch.cat((out, pad), dim=1)
        elif out.shape[1] > control_width:
            out = out[:, :control_width]
        return out

    dir_table = actions.new_tensor(DIR_9_ROWS, dtype=torch.float32)
    out = actions.new_zeros((actions.shape[0], control_width), dtype=torch.float32)

    if head_type == "factorized":
        if actions.ndim != 2 or actions.shape[1] != 4:
            raise ValueError("factorized actions must have shape [B, 4]: (dir, jump, crouch, spin)")
        dirs = dir_table.index_select(0, actions[:, 0].long())
        out[:, 0:2] = dirs
        out[:, 2] = actions[:, 1].float()
        out[:, 3] = actions[:, 2].float()
        out[:, 4] = actions[:, 3].float()
        return out

    if head_type == "hierarchical":
        if actions.ndim != 2 or actions.shape[1] != 2:
            raise ValueError("hierarchical actions must have shape [B, 2]: (macro, dir)")
        macros = actions[:, 0].long()
        dirs = actions[:, 1].long()
        active = (macros != 0).float()
        dir_vec = dir_table.index_select(0, dirs) * active[:, None]
        macro_buttons = actions.new_tensor(
            [row[1] for row in HIERARCHICAL_MACROS], dtype=torch.float32
        ).index_select(0, macros)
        out[:, 0:2] = dir_vec
        out[:, 2:5] = macro_buttons
        return out

    if head_type == "hybrid_continuous":
        if actions.ndim != 2 or actions.shape[1] != 5:
            raise ValueError("hybrid_continuous actions must have shape [B, 5]: (u_x, u_y, jump, crouch, spin)")
        out[:, 0:2] = torch.tanh(actions[:, 0:2].float())
        out[:, 2:5] = actions[:, 2:5].float()
        return out

    raise ValueError(f"Unknown action head type: {head_type!r}")


class ActionHeadPolicy(nn.Module):
    """Unified Actor-Critic supporting `flat`, `factorized`, and `hierarchical` heads.

    Includes built-in running observation statistics so policies remain directly
    deployable on CPU or CUDA without external normalizer wrappers.
    """

    def __init__(
        self,
        obs_dim: int,
        head_type: ActionHeadType = "factorized",
        *,
        flat_preset: str = "compact21",
        hidden: int = 256,
        control_width: int = 5,
    ):
        super().__init__()
        if head_type not in ("flat", "factorized", "hierarchical", "hybrid_continuous"):
            raise ValueError(f"Unsupported head_type {head_type!r}")
        if control_width not in (5, 8):
            raise ValueError("control_width must be 5 or 8")
        self.obs_dim = int(obs_dim)
        self.head_type: ActionHeadType = head_type
        self.flat_preset = flat_preset
        self.control_width = int(control_width)

        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(1e-4))

        flat_np = action_table(flat_preset)
        if flat_np.shape[1] < control_width:
            pad = np.zeros((len(flat_np), control_width - flat_np.shape[1]), dtype=np.float32)
            flat_np = np.concatenate((flat_np, pad), axis=1)
        elif flat_np.shape[1] > control_width:
            flat_np = flat_np[:, :control_width]
        self.register_buffer("flat_table", torch.from_numpy(flat_np))
        self.register_buffer("dir_table", torch.tensor(DIR_9_ROWS, dtype=torch.float32))
        self.register_buffer(
            "macro_buttons",
            torch.tensor([m[1] for m in HIERARCHICAL_MACROS], dtype=torch.float32),
        )

        self.body = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.value_head = _ortho(nn.Linear(hidden, 1), gain=1.0)

        if head_type == "flat":
            self.num_flat = len(flat_np)
            self.policy_head = _ortho(nn.Linear(hidden, self.num_flat), gain=0.01)
            self.total_logits = self.num_flat
            self.joint_cardinality = self.num_flat
        elif head_type == "factorized":
            self.dir_head = _ortho(nn.Linear(hidden, 9), gain=0.01)
            self.jump_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.crouch_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.spin_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.total_logits = 9 + 2 + 2 + 2
            self.joint_cardinality = 9 * 2 * 2 * 2
        elif head_type == "hybrid_continuous":
            self.stick_mean = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.stick_log_std = nn.Parameter(torch.full((2,), -0.3))
            self.jump_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.crouch_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.spin_head = _ortho(nn.Linear(hidden, 2), gain=0.01)
            self.total_logits = 2 + 2 + 2 + 2 + 2  # mean(2) + log_std(2) + 3 binary heads
            self.joint_cardinality = 72  # discretized 9x2x2x2 bins for diagnostics
        else:
            self.macro_head = _ortho(nn.Linear(hidden, len(HIERARCHICAL_MACROS)), gain=0.01)
            self.macro_embed = nn.Embedding(len(HIERARCHICAL_MACROS), 32)
            self.dir_head = _ortho(nn.Linear(hidden + 32, 9), gain=0.01)
            self.total_logits = len(HIERARCHICAL_MACROS) + 9
            self.joint_cardinality = 1 + (len(HIERARCHICAL_MACROS) - 1) * 9

    @torch.no_grad()
    def update_obs_stats(self, batch: torch.Tensor) -> None:
        if batch.numel() == 0:
            return
        flat = batch.reshape(-1, self.obs_dim).float()
        bm = flat.mean(0)
        bv = flat.var(0, unbiased=False)
        n = flat.shape[0]
        delta = bm - self.mean
        total = self.count + n
        self.mean.add_(delta * n / total)
        self.var.copy_((self.var * self.count + bv * n + delta.pow(2) * self.count * n / total) / total)
        self.count.copy_(total)

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        norm = ((obs.float() - self.mean) / (self.var + 1e-6).sqrt()).clamp(-10.0, 10.0)
        h = self.body(norm)
        v = self.value_head(h).squeeze(-1)
        return h, v

    @staticmethod
    def _sample_or_argmax(logits: torch.Tensor, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        if deterministic:
            action = log_probs.argmax(dim=-1)
        else:
            # Gumbel-max trick avoids CUDA Categorical syncs while remaining exact.
            gumbel = -torch.empty_like(log_probs).exponential_().clamp_min(1e-20).log()
            action = (log_probs + gumbel).argmax(dim=-1)
        chosen_logp = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, chosen_logp, entropy

    @staticmethod
    def _eval_logits(logits: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        chosen_logp = log_probs.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
        return chosen_logp, entropy

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, value = self.encode(obs)
        if self.head_type == "flat":
            action, logp, _ = self._sample_or_argmax(self.policy_head(h), deterministic)
            controls = self.flat_table.index_select(0, action)
            return action, logp, value, controls

        if self.head_type == "factorized":
            d_act, d_lp, _ = self._sample_or_argmax(self.dir_head(h), deterministic)
            j_act, j_lp, _ = self._sample_or_argmax(self.jump_head(h), deterministic)
            c_act, c_lp, _ = self._sample_or_argmax(self.crouch_head(h), deterministic)
            s_act, s_lp, _ = self._sample_or_argmax(self.spin_head(h), deterministic)
            actions = torch.stack((d_act, j_act, c_act, s_act), dim=-1)
            logp = d_lp + j_lp + c_lp + s_lp
            controls = self.dir_head.weight.new_zeros((obs.shape[0], self.control_width), dtype=torch.float32)
            controls[:, 0:2] = self.dir_table.index_select(0, d_act)
            controls[:, 2] = j_act.float()
            controls[:, 3] = c_act.float()
            controls[:, 4] = s_act.float()
            return actions, logp, value, controls

        if self.head_type == "hybrid_continuous":
            mean = self.stick_mean(h)
            std = self.stick_log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
            dist = torch.distributions.Normal(mean, std)
            u = mean.detach() if deterministic else dist.sample()
            stick = torch.tanh(u)
            stick_lp = (dist.log_prob(u) - torch.log((1.0 - stick.square()).clamp_min(1e-6))).sum(dim=-1)
            j_act, j_lp, _ = self._sample_or_argmax(self.jump_head(h), deterministic)
            c_act, c_lp, _ = self._sample_or_argmax(self.crouch_head(h), deterministic)
            s_act, s_lp, _ = self._sample_or_argmax(self.spin_head(h), deterministic)
            actions = torch.cat(
                (u, j_act.float().unsqueeze(-1), c_act.float().unsqueeze(-1), s_act.float().unsqueeze(-1)),
                dim=-1,
            ).detach()
            logp = stick_lp + j_lp + c_lp + s_lp
            controls = mean.new_zeros((obs.shape[0], self.control_width), dtype=torch.float32)
            controls[:, 0:2] = stick.detach()
            controls[:, 2] = j_act.float()
            controls[:, 3] = c_act.float()
            controls[:, 4] = s_act.float()
            return actions, logp, value, controls

        # Hierarchical: sample macro skill, then direction conditioned on macro.
        m_act, m_lp, _ = self._sample_or_argmax(self.macro_head(h), deterministic)
        dir_logits = self.dir_head(torch.cat((h, self.macro_embed(m_act)), dim=-1))
        d_act, d_lp, _ = self._sample_or_argmax(dir_logits, deterministic)
        dir_mask = (m_act != 0).float()
        d_act = torch.where(m_act != 0, d_act, torch.zeros_like(d_act))
        actions = torch.stack((m_act, d_act), dim=-1)
        logp = m_lp + dir_mask * d_lp
        controls = self.macro_head.weight.new_zeros((obs.shape[0], self.control_width), dtype=torch.float32)
        controls[:, 0:2] = self.dir_table.index_select(0, d_act) * dir_mask[:, None]
        controls[:, 2:5] = self.macro_buttons.index_select(0, m_act)
        return actions, logp, value, controls

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, value = self.encode(obs)
        if self.head_type == "flat":
            logp, ent = self._eval_logits(self.policy_head(h), actions)
            return logp, ent, value

        if self.head_type == "factorized":
            d_lp, d_ent = self._eval_logits(self.dir_head(h), actions[:, 0])
            j_lp, j_ent = self._eval_logits(self.jump_head(h), actions[:, 1])
            c_lp, c_ent = self._eval_logits(self.crouch_head(h), actions[:, 2])
            s_lp, s_ent = self._eval_logits(self.spin_head(h), actions[:, 3])
            return d_lp + j_lp + c_lp + s_lp, d_ent + j_ent + c_ent + s_ent, value

        if self.head_type == "hybrid_continuous":
            mean = self.stick_mean(h)
            std = self.stick_log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
            dist = torch.distributions.Normal(mean, std)
            u = actions[:, 0:2].float()
            stick = torch.tanh(u)
            stick_lp = (dist.log_prob(u) - torch.log((1.0 - stick.square()).clamp_min(1e-6))).sum(dim=-1)
            stick_ent = dist.entropy().sum(dim=-1)
            j_lp, j_ent = self._eval_logits(self.jump_head(h), actions[:, 2].long())
            c_lp, c_ent = self._eval_logits(self.crouch_head(h), actions[:, 3].long())
            s_lp, s_ent = self._eval_logits(self.spin_head(h), actions[:, 4].long())
            return stick_lp + j_lp + c_lp + s_lp, stick_ent + j_ent + c_ent + s_ent, value

        m_act = actions[:, 0].long()
        d_act = actions[:, 1].long()
        m_lp, m_ent = self._eval_logits(self.macro_head(h), m_act)
        dir_logits = self.dir_head(torch.cat((h, self.macro_embed(m_act)), dim=-1))
        d_lp, d_ent = self._eval_logits(dir_logits, d_act)
        dir_mask = (m_act != 0).float()
        return m_lp + dir_mask * d_lp, m_ent + dir_mask * d_ent, value

    def to_joint_index(self, actions: torch.Tensor) -> torch.Tensor:
        """Map structured actions to a unique integer ID for distribution & collapse diagnostics."""
        if self.head_type == "flat":
            return actions.long().reshape(-1)
        if self.head_type == "factorized":
            a = actions.long()
            return ((a[:, 0] * 2 + a[:, 1]) * 2 + a[:, 2]) * 2 + a[:, 3]
        if self.head_type == "hybrid_continuous":
            stick = torch.tanh(actions[:, 0:2].float())
            dists = torch.cdist(stick, self.dir_table.to(stick.device))
            d_bin = dists.argmin(dim=-1)
            j = actions[:, 2].long().clamp(0, 1)
            c = actions[:, 3].long().clamp(0, 1)
            s = actions[:, 4].long().clamp(0, 1)
            return ((d_bin * 2 + j) * 2 + c) * 2 + s
        m = actions[:, 0].long()
        d = actions[:, 1].long()
        return torch.where(m == 0, torch.zeros_like(m), 1 + (m - 1) * 9 + d)

    def action_diagnostics(self, actions: torch.Tensor) -> dict[str, float]:
        ids = self.to_joint_index(actions).detach().cpu()
        counts = torch.bincount(ids, minlength=self.joint_cardinality).float()
        total = float(counts.sum().clamp_min(1.0).item())
        probs = counts / total
        nonzero = probs[probs > 0]
        emp_entropy = float(-(nonzero * nonzero.log()).sum().item())
        max_entropy = math.log(max(self.joint_cardinality, 2))
        return {
            "top1_action_share": float(probs.max().item()),
            "empirical_entropy": emp_entropy,
            "normalized_entropy": emp_entropy / max_entropy,
            "unique_actions_used": int((counts > 0).sum().item()),
            "joint_cardinality": int(self.joint_cardinality),
        }


def compute_gae_truncated(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.995,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation with proper separation of `terminated` vs `truncated`.

    - When `terminated[t]` is True, bootstrap value V(s_{t+1}) is zeroed and trace resets.
    - When `truncated[t]` is True and `terminated[t]` is False, V(s_{t+1}) (computed from the
      pre-reset observation `next_values[t]`) IS bootstrapped, while the GAE eligibility trace
      still cuts at episode boundary `done = terminated | truncated`.

    Inputs all have shape [T, N] (or arbitrary trailing batch dimensions [T, ...]).
    """
    terminated_b = terminated.bool()
    truncated_b = truncated.bool()
    done_b = terminated_b | truncated_b
    non_terminal = (~terminated_b).float()
    trace_continue = (~done_b).float()

    deltas = rewards + gamma * non_terminal * next_values - values
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    steps = rewards.shape[0]
    for t in range(steps - 1, -1, -1):
        gae = deltas[t] + gamma * lam * trace_continue[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns
