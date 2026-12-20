"""Unified POMDP Memory and Vision-Capable State-Space Model (SSM) Policy Suite.

Implements 9 temporal representation architectures under a single, strictly causal
Actor-Critic interface supporting BOTH:
  - ``modality="vector"``: partially observable vector observations (e.g., velocity
    and platform-clock masked out so temporal memory is required).
  - ``modality="vision"``: native 3D RGB frames ``[B, 3, 64, 64]`` encoded by a
    shared convolutional visual stem whose spatiotemporal tokens feed the memory
    or SSM backbone end-to-end.

Supported architectures (``ARCH_NAMES``):
  1. ``memoryless``          -- Memoryless MLP (vector) or CNN (vision) baseline.
  2. ``framestack``          -- Fixed window k=4 observation/feature stacking.
  3. ``lstm``                -- Long Short-Term Memory recurrent policy.
  4. ``gru``                 -- Gated Recurrent Unit recurrent policy.
  5. ``causal_transformer``  -- Episode-boundary-aware Causal Self-Attention Transformer.
  6. ``rssm``                -- Recurrent State-Space Model belief policy (h_t, z_t)
                                with KL + reward/latent auxiliary belief loss.
  7. ``mamba``               -- Selective State-Space Model (Mamba / S6: depthwise
                                causal Conv1d + input-dependent Delta, B, C + ZOH
                                discretization + SiLU gating), vector & vision.
  8. ``lru``                 -- Diagonal Structured SSM / Linear Recurrent Unit
                                (S4D-LRU: stable complex polar eigenvalues
                                |lambda| < 1 with gamma variance normalization),
                                vector & vision.
  9. ``rwkv``                -- Gated Multi-Head Linear Attention SSM (RWKV-6 /
                                RetNet style data-dependent exponential-decay
                                matrix state S_t + token shift), vector & vision.

All sequence scans and step recurrences strictly enforce episode resets at
``done == 1`` boundaries and preserve strict causality (future inputs t' > t
never influence logits or values at step t).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


ARCH_NAMES: Tuple[str, ...] = (
    "memoryless",
    "framestack",
    "lstm",
    "gru",
    "causal_transformer",
    "rssm",
    "mamba",
    "lru",
    "rwkv",
)


@dataclass
class POMDPPolicyConfig:
    arch: str = "gru"
    modality: str = "vector"  # "vector" or "vision"
    obs_dim: int = 23
    img_channels: int = 3
    img_size: int = 64
    num_actions: int = 12
    d_model: int = 128
    d_state: int = 32
    frame_stack: int = 4
    ctx_len: int = 16
    num_heads: int = 4
    rssm_cats: int = 8
    rssm_classes: int = 8


# ---------------------------------------------------------------------------
# Shared modality stems (controlled independent variable across all 9 models)
# ---------------------------------------------------------------------------


class VectorStem(nn.Module):
    def __init__(self, obs_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisionStem(nn.Module):
    """Lightweight 3-layer convolutional encoder for 64x64 RGB frames -> d_model."""

    def __init__(self, in_channels: int = 3, d_model: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # 32x32
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accepts [..., C, H, W] in [0, 1] or uint8-scaled float
        lead_shape = x.shape[:-3]
        flat = x.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])
        feats = self.proj(self.conv(flat))
        return feats.reshape(*lead_shape, -1)


# ---------------------------------------------------------------------------
# Core 1: Memoryless MLP / CNN
# ---------------------------------------------------------------------------


class MemorylessCore(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {}

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.ffn(e_t), state

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.ffn(e_seq), {}


# ---------------------------------------------------------------------------
# Core 2: Frame Stacking (k = 4)
# ---------------------------------------------------------------------------


class FrameStackCore(nn.Module):
    """Stacks the last k latent frame/observation embeddings causally with reset awareness."""

    def __init__(self, d_model: int, k: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.k = k
        self.fuse = nn.Sequential(
            nn.Linear(d_model * k, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "buf": torch.zeros(batch_size, self.k, self.d_model, device=device),
            "fresh": torch.ones(batch_size, 1, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        buf = state["buf"]
        fresh = state["fresh"]
        if done_prev is not None:
            reset = done_prev.view(-1, 1).float()
            fresh = torch.clamp(fresh + reset, 0.0, 1.0)
        # On a fresh episode start, repeat e_t across all k slots (standard Atari frame stack)
        shifted = torch.cat([buf[:, 1:, :], e_t.unsqueeze(1)], dim=1)
        repeated = e_t.unsqueeze(1).expand(-1, self.k, -1)
        fmask = fresh.unsqueeze(-1)
        new_buf = fmask * repeated + (1.0 - fmask) * shifted
        feat = self.fuse(new_buf.reshape(e_t.shape[0], self.k * self.d_model))
        return feat, {"buf": new_buf, "fresh": torch.zeros_like(fresh)}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


# ---------------------------------------------------------------------------
# Core 3 & 4: GRU and LSTM
# ---------------------------------------------------------------------------


class GRUCore(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.cell = nn.GRUCell(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {"h": torch.zeros(batch_size, self.d_model, device=device)}

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = state["h"]
        if done_prev is not None:
            h = h * (1.0 - done_prev.view(-1, 1).float())
        h_next = self.cell(e_t, h)
        return self.norm(h_next), {"h": h_next}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


class LSTMCore(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.cell = nn.LSTMCell(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h": torch.zeros(batch_size, self.d_model, device=device),
            "c": torch.zeros(batch_size, self.d_model, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h, c = state["h"], state["c"]
        if done_prev is not None:
            m = 1.0 - done_prev.view(-1, 1).float()
            h = h * m
            c = c * m
        h_next, c_next = self.cell(e_t, (h, c))
        return self.norm(h_next), {"h": h_next, "c": c_next}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


# ---------------------------------------------------------------------------
# Core 5: Episode-Aware Causal Temporal Transformer
# ---------------------------------------------------------------------------


class CausalTransformerCore(nn.Module):
    """Pre-norm Causal Multi-Head Self-Attention over a rolling window ctx_len."""

    def __init__(self, d_model: int, num_heads: int = 4, ctx_len: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.ctx_len = ctx_len
        assert d_model % num_heads == 0

        self.rel_bias = nn.Parameter(torch.zeros(num_heads, ctx_len))
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def _attend_block(self, x: torch.Tensor, attn_mask: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        """x: [B, L, D], attn_mask: [B, 1, L, L] bool (True=allowed), dist: [L, L] long in [0, ctx_len-1]."""
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, L, H, Dh]
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Translation-invariant relative temporal distance bias (exact match between step() and forward_seq())
        bias = self.rel_bias[:, dist]  # [H, L, L]
        scores = scores + bias.unsqueeze(0)
        scores = scores.masked_fill(~attn_mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return self.out_norm(x)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "buf": torch.zeros(batch_size, self.ctx_len, self.d_model, device=device),
            "len": torch.zeros(batch_size, dtype=torch.long, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = e_t.shape[0]
        buf = state["buf"]
        length = state["len"]
        if done_prev is not None:
            reset_mask = done_prev.bool()
            length = torch.where(reset_mask, torch.zeros_like(length), length)
            buf = torch.where(reset_mask.view(B, 1, 1), torch.zeros_like(buf), buf)

        # Shift left and append e_t at index ctx_len - 1
        new_buf = torch.cat([buf[:, 1:, :], e_t.unsqueeze(1)], dim=1)
        new_len = torch.clamp(length + 1, max=self.ctx_len)

        pos_idx = torch.arange(self.ctx_len, device=e_t.device)
        start_idx = (self.ctx_len - new_len).unsqueeze(1)  # [B, 1]
        valid = pos_idx.unsqueeze(0) >= start_idx  # [B, L]
        diff = pos_idx.unsqueeze(1) - pos_idx.unsqueeze(0)  # [L, L]
        causal = diff >= 0
        eye = torch.eye(self.ctx_len, dtype=torch.bool, device=e_t.device).unsqueeze(0)
        mask = (causal.unsqueeze(0) & valid.unsqueeze(1)) | eye  # [B, L, L]
        dist = diff.clamp(0, self.ctx_len - 1)

        out_seq = self._attend_block(new_buf, mask.unsqueeze(1), dist)
        return out_seq[:, -1, :], {"buf": new_buf, "len": new_len}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Parallel exact episode-boundary-aware windowed causal self-attention."""
        B, T, _ = e_seq.shape
        device = e_seq.device
        shifted_done = torch.zeros_like(done_seq)
        if T > 1:
            shifted_done[:, 1:] = done_seq[:, :-1]
        ep_id = torch.cumsum(shifted_done.long(), dim=1)  # [B, T]
        same_ep = ep_id.unsqueeze(2) == ep_id.unsqueeze(1)  # [B, T, T]

        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - s
        causal_win = (diff >= 0) & (diff < self.ctx_len)  # [T, T]
        mask = same_ep & causal_win.unsqueeze(0)  # [B, T, T]
        dist = diff.clamp(0, self.ctx_len - 1)

        out = self._attend_block(e_seq, mask.unsqueeze(1), dist)
        return out, {}


# ---------------------------------------------------------------------------
# Core 6: RSSM Belief Core (Deterministic GRU + Discrete Stochastic Latent)
# ---------------------------------------------------------------------------


class RSSMBeliefCore(nn.Module):
    """Recurrent State-Space Model belief core for POMDP RL.

    Maintains deterministic recurrence h_t and straight-through categorical
    stochastic latent z_t (cats x classes). Exposes auxiliary KL (prior vs
    posterior) and next-embedding prediction loss for representation shaping.
    """

    def __init__(self, d_model: int, cats: int = 8, classes: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.cats = cats
        self.classes = classes
        self.z_dim = cats * classes
        self.gru = nn.GRUCell(self.z_dim + d_model, d_model)
        self.prior_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.z_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(d_model + d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.z_dim),
        )
        self.embed_pred = nn.Sequential(
            nn.Linear(d_model + self.z_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model + self.z_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.out_dim = d_model

    def _sample_st(self, logits: torch.Tensor) -> torch.Tensor:
        B = logits.shape[0]
        logits = logits.reshape(B, self.cats, self.classes)
        probs = F.softmax(logits, dim=-1)
        # 1% uniform mixture for numerical stability (DreamerV3 trick)
        probs = 0.99 * probs + 0.01 / self.classes
        idx = torch.distributions.Categorical(probs=probs).sample()
        one_hot = F.one_hot(idx, num_classes=self.classes).float()
        st = one_hot + probs - probs.detach()
        return st.reshape(B, self.z_dim)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h": torch.zeros(batch_size, self.d_model, device=device),
            "z": torch.zeros(batch_size, self.z_dim, device=device),
            "e_prev": torch.zeros(batch_size, self.d_model, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h, z, e_prev = state["h"], state["z"], state["e_prev"]
        if done_prev is not None:
            m = 1.0 - done_prev.view(-1, 1).float()
            h = h * m
            z = z * m
            e_prev = e_prev * m
        h_next = self.gru(torch.cat([z, e_prev], dim=-1), h)
        post_logits = self.post_net(torch.cat([h_next, e_t], dim=-1))
        z_next = self._sample_st(post_logits)
        belief = torch.cat([h_next, z_next], dim=-1)
        feat = self.out_proj(belief)
        return feat, {"h": h_next, "z": z_next, "e_prev": e_t}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        kl_terms = []
        pred_terms = []
        for t in range(T):
            e_t = e_seq[:, t]
            h, z, e_prev = state["h"], state["z"], state["e_prev"]
            if t > 0:
                m = 1.0 - done_seq[:, t - 1].view(-1, 1).float()
                h = h * m
                z = z * m
                e_prev = e_prev * m
            h_next = self.gru(torch.cat([z, e_prev], dim=-1), h)
            prior_logits = self.prior_net(h_next).reshape(B, self.cats, self.classes)
            post_logits = self.post_net(torch.cat([h_next, e_t], dim=-1)).reshape(B, self.cats, self.classes)

            prior_p = 0.99 * F.softmax(prior_logits, dim=-1) + 0.01 / self.classes
            post_p = 0.99 * F.softmax(post_logits, dim=-1) + 0.01 / self.classes
            # KL(stop_grad(post) || prior) + 0.2 * KL(post || stop_grad(prior)) with free-nats
            kl_dyn = (post_p.detach() * (post_p.detach().log() - prior_p.log())).sum(dim=(-1, -2))
            kl_rep = (post_p * (post_p.log() - prior_p.detach().log())).sum(dim=(-1, -2))
            kl_terms.append(0.5 * torch.clamp(kl_dyn, min=0.5) + 0.1 * torch.clamp(kl_rep, min=0.5))

            idx = torch.distributions.Categorical(probs=post_p).sample()
            one_hot = F.one_hot(idx, num_classes=self.classes).float()
            z_next = (one_hot + post_p - post_p.detach()).reshape(B, self.z_dim)

            belief = torch.cat([h_next, z_next], dim=-1)
            pred_e = self.embed_pred(belief)
            pred_terms.append(F.mse_loss(pred_e, e_t.detach(), reduction="none").mean(dim=-1))

            outs.append(self.out_proj(belief))
            state = {"h": h_next, "z": z_next, "e_prev": e_t}

        aux_loss = 0.1 * torch.stack(kl_terms, dim=1).mean() + 0.25 * torch.stack(pred_terms, dim=1).mean()
        return torch.stack(outs, dim=1), {"aux_loss": aux_loss}


# ---------------------------------------------------------------------------
# Core 7: Mamba (Selective State-Space Model — S6, Gu & Dao 2023)
# ---------------------------------------------------------------------------


class MambaS6Core(nn.Module):
    """Selective State-Space Model (Mamba / S6) block for vector and vision streams.

    Architecture per step t:
      1. Linear expand u_t -> (x_t, z_t) in R^{2 * d_inner}.
      2. Strictly causal depthwise 1D convolution (kernel_size=4) over x with
         episode-reset-aware rolling history buffer + SiLU.
      3. Input-dependent SSM parameters:
           dt_t = softplus(W_dt(x_t)) in R^{d_inner}
           B_t  = W_B(x_t)            in R^{d_state}
           C_t  = W_C(x_t)            in R^{d_state}
      4. Diagonal ZOH-discretized selective scan with episode reset mask m_t:
           A_bar_t = exp(dt_t * A),  where A = -exp(A_log) < 0
           h_t     = m_t * (A_bar_t * h_{t-1}) + (dt_t * x_t) * B_t
           y_t     = sum_n(h_t * C_t) + D * x_t
      5. Multiplicative gating y_t * SiLU(z_t) -> linear out_proj + residual LayerNorm.
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.d_conv = d_conv

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        # Depthwise causal convolution weights [d_inner, d_conv]
        self.conv_weight = nn.Parameter(torch.randn(self.d_inner, d_conv) * (1.0 / math.sqrt(d_conv)))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_inner))

        self.dt_rank = max(d_model // 8, 8)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # Initialize dt bias so initial softplus(dt) lies in [0.01, 0.1]
        dt_init = torch.exp(torch.linspace(math.log(0.01), math.log(0.1), self.d_inner))
        inv_softplus = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus)

        # S4D-Real initialization: A = -exp(A_log) = -[1, 2, ..., d_state]
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h": torch.zeros(batch_size, self.d_inner, self.d_state, device=device),
            "conv_buf": torch.zeros(batch_size, self.d_inner, self.d_conv - 1, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = state["h"]
        conv_buf = state["conv_buf"]
        if done_prev is not None:
            m = 1.0 - done_prev.view(-1, 1, 1).float()
            h = h * m
            conv_buf = conv_buf * m

        u = self.in_norm(e_t)
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)  # [B, d_inner]

        # Causal depthwise conv over [conv_buf, x]
        window = torch.cat([conv_buf, x.unsqueeze(-1)], dim=-1)  # [B, d_inner, d_conv]
        x_conv = (window * self.conv_weight.unsqueeze(0)).sum(dim=-1) + self.conv_bias
        x_act = F.silu(x_conv)
        new_conv_buf = window[:, :, 1:]

        # Selective parameters
        x_dbl = self.x_proj(x_act)
        dt_in, B_t, C_t = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_in))  # [B, d_inner]
        A = -torch.exp(self.A_log)  # [d_inner, d_state] < 0

        # Discretize & update selective state
        A_bar = torch.exp(torch.clamp(dt.unsqueeze(-1) * A.unsqueeze(0), min=-20.0, max=0.0))
        dB_x = (dt * x_act).unsqueeze(-1) * B_t.unsqueeze(1)  # [B, d_inner, d_state]
        h_next = A_bar * h + dB_x
        y = (h_next * C_t.unsqueeze(1)).sum(dim=-1) + self.D * x_act
        out = self.out_proj(y * F.silu(z))
        return self.out_norm(e_t + out), {"h": h_next, "conv_buf": new_conv_buf}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


# ---------------------------------------------------------------------------
# Core 8: S4D / LRU (Linear Recurrent Unit — Orvieto et al. 2023)
# ---------------------------------------------------------------------------


class S4DLRUCore(nn.Module):
    """Diagonal Structured State-Space / Linear Recurrent Unit (LRU) block.

    Uses polar log-parameterized complex diagonal eigenvalues:
        r     = exp(-exp(nu_log))        in (0, 1)
        theta = exp(theta_log)
        lambda = r * (cos(theta) + i * sin(theta))
        gamma = sqrt(1 - r^2)            (steady-state variance preservation)
    Implemented in pure float32 real/imag pairs for universal CPU/CUDA compatibility.
    """

    def __init__(self, d_model: int, d_state: int = 64, r_min: float = 0.80, r_max: float = 0.99) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_norm = nn.LayerNorm(d_model)

        # Initialize ring of eigenvalues uniformly in disk annulus [r_min, r_max]
        u1 = torch.rand(d_state)
        u2 = torch.rand(d_state)
        r = torch.sqrt(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2)
        nu_log = torch.log(-torch.log(r))
        theta_log = torch.log(2.0 * math.pi * u2.clamp(min=1e-3) * 0.25)

        self.nu_log = nn.Parameter(nu_log)
        self.theta_log = nn.Parameter(theta_log)

        scale_in = 1.0 / math.sqrt(2.0 * d_model)
        scale_out = 1.0 / math.sqrt(d_state)
        self.B_re = nn.Linear(d_model, d_state, bias=False)
        self.B_im = nn.Linear(d_model, d_state, bias=False)
        self.C_re = nn.Linear(d_state, d_model, bias=False)
        self.C_im = nn.Linear(d_state, d_model, bias=False)
        nn.init.normal_(self.B_re.weight, std=scale_in)
        nn.init.normal_(self.B_im.weight, std=scale_in)
        nn.init.normal_(self.C_re.weight, std=scale_out)
        nn.init.normal_(self.C_im.weight, std=scale_out)
        self.D = nn.Parameter(torch.ones(d_model))

        # GLU channel mixer (standard LRU block)
        self.glu = nn.Linear(d_model, 2 * d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def _eigenvalues(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = torch.exp(-torch.exp(self.nu_log).clamp(max=10.0))
        theta = torch.exp(self.theta_log.clamp(min=-8.0, max=4.0))
        lam_re = r * torch.cos(theta)
        lam_im = r * torch.sin(theta)
        gamma = torch.sqrt(torch.clamp(1.0 - r * r, min=1e-6))
        return lam_re, lam_im, gamma

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h_re": torch.zeros(batch_size, self.d_state, device=device),
            "h_im": torch.zeros(batch_size, self.d_state, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_re, h_im = state["h_re"], state["h_im"]
        if done_prev is not None:
            m = 1.0 - done_prev.view(-1, 1).float()
            h_re = h_re * m
            h_im = h_im * m

        u = self.in_norm(e_t)
        lam_re, lam_im, gamma = self._eigenvalues()
        bu_re = gamma * self.B_re(u)
        bu_im = gamma * self.B_im(u)

        h_re_next = lam_re * h_re - lam_im * h_im + bu_re
        h_im_next = lam_re * h_im + lam_im * h_re + bu_im

        y = self.C_re(h_re_next) - self.C_im(h_im_next) + self.D * u
        g1, g2 = self.glu(F.gelu(y)).chunk(2, dim=-1)
        out = g1 * torch.sigmoid(g2)
        return self.out_norm(e_t + out), {"h_re": h_re_next, "h_im": h_im_next}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


# ---------------------------------------------------------------------------
# Core 9: RWKV / RetNet (Gated Multi-Head Linear Attention SSM)
# ---------------------------------------------------------------------------


class RWKVRetNetCore(nn.Module):
    """Multi-Head Data-Dependent Decay Matrix-State SSM (RWKV-6 / RetNet / GLA).

    Maintains a per-head outer-product associative memory matrix
    ``S_t in R^{H x d_h x d_h}`` updated causally with 1-step token shift and
    data-dependent exponential retention decay ``w_t in (0, 1)``:
        x_mix = mu * x_t + (1 - mu) * x_{t-1}
        S_t   = m_t * (w_t * S_{t-1}) + k_t^T v_t
        o_t   = LayerNorm(q_t S_t) * sigmoid(r_t)
    """

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.in_norm = nn.LayerNorm(d_model)
        self.time_mix = nn.Parameter(torch.full((1, d_model), 0.5))
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_r = nn.Linear(d_model, d_model, bias=False)
        self.w_decay = nn.Linear(d_model, num_heads, bias=True)
        # Initialize head decays across multi-scale horizons (RetNet-style 0.70..0.98)
        target_decays = torch.linspace(0.75, 0.97, num_heads)
        # w = exp(-softplus(b)) => softplus(b) = -log(w)
        sp = -torch.log(target_decays)
        init_b = sp + torch.log(-torch.expm1(-sp))
        with torch.no_grad():
            self.w_decay.bias.copy_(init_b)

        self.head_norm = nn.GroupNorm(num_heads, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "S": torch.zeros(batch_size, self.num_heads, self.head_dim, self.head_dim, device=device),
            "x_prev": torch.zeros(batch_size, self.d_model, device=device),
        }

    def step(
        self, e_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = e_t.shape[0]
        S = state["S"]
        x_prev = state["x_prev"]
        if done_prev is not None:
            m = 1.0 - done_prev.view(B, 1).float()
            x_prev = x_prev * m
            S = S * m.view(B, 1, 1, 1)

        x = self.in_norm(e_t)
        mu = torch.sigmoid(self.time_mix)
        x_mix = mu * x + (1.0 - mu) * x_prev

        q = F.silu(self.w_q(x_mix)).reshape(B, self.num_heads, self.head_dim) / math.sqrt(self.head_dim)
        k = F.silu(self.w_k(x_mix)).reshape(B, self.num_heads, self.head_dim) / math.sqrt(self.head_dim)
        v = self.w_v(x_mix).reshape(B, self.num_heads, self.head_dim)
        r = torch.sigmoid(self.w_r(x_mix))
        w = torch.exp(-F.softplus(self.w_decay(x_mix))).view(B, self.num_heads, 1, 1)

        # Associative matrix state recurrence
        kv = torch.einsum("bhk,bhv->bhkv", k, v)
        S_next = w * S + kv
        o = torch.einsum("bhk,bhkv->bhv", q, S_next).reshape(B, self.d_model)
        o = self.head_norm(o) * r
        out = self.out_proj(o)
        return self.out_norm(e_t + out), {"S": S_next, "x_prev": x}

    def forward_seq(
        self, e_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = e_seq.shape
        state = self.init_state(B, e_seq.device)
        outs = []
        for t in range(T):
            done_prev = done_seq[:, t - 1] if t > 0 else None
            feat, state = self.step(e_seq[:, t], state, done_prev=done_prev)
            outs.append(feat)
        return torch.stack(outs, dim=1), {}


# ---------------------------------------------------------------------------
# Unified Actor-Critic Wrapper
# ---------------------------------------------------------------------------


def build_temporal_core(cfg: POMDPPolicyConfig) -> nn.Module:
    arch = cfg.arch.lower()
    if arch == "memoryless":
        return MemorylessCore(cfg.d_model)
    if arch == "framestack":
        return FrameStackCore(cfg.d_model, k=cfg.frame_stack)
    if arch == "lstm":
        return LSTMCore(cfg.d_model)
    if arch == "gru":
        return GRUCore(cfg.d_model)
    if arch == "causal_transformer":
        return CausalTransformerCore(cfg.d_model, num_heads=cfg.num_heads, ctx_len=cfg.ctx_len)
    if arch == "rssm":
        return RSSMBeliefCore(cfg.d_model, cats=cfg.rssm_cats, classes=cfg.rssm_classes)
    if arch == "mamba":
        return MambaS6Core(cfg.d_model, d_state=min(cfg.d_state, 32), expand=2, d_conv=4)
    if arch == "lru":
        return S4DLRUCore(cfg.d_model, d_state=max(cfg.d_state, 32))
    if arch == "rwkv":
        return RWKVRetNetCore(cfg.d_model, num_heads=cfg.num_heads)
    raise ValueError(f"Unknown POMDP architecture {cfg.arch!r}; expected one of {ARCH_NAMES}")


class POMDPActorCritic(nn.Module):
    """Unified Actor-Critic supporting all 9 temporal cores in Vector & Vision modes."""

    def __init__(self, cfg: POMDPPolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.modality == "vector":
            self.stem: nn.Module = VectorStem(cfg.obs_dim, cfg.d_model)
        elif cfg.modality == "vision":
            self.stem = VisionStem(cfg.img_channels, cfg.d_model)
        else:
            raise ValueError(f"Unknown modality {cfg.modality!r}; expected 'vector' or 'vision'")

        self.core = build_temporal_core(cfg)
        self.actor = nn.Linear(self.core.out_dim, cfg.num_actions)
        self.critic = nn.Linear(self.core.out_dim, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return self.core.init_state(batch_size, device)

    def step(
        self,
        obs_t: torch.Tensor,
        state: Dict[str, torch.Tensor],
        done_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Single-timestep forward pass for rollout collection & evaluation."""
        e_t = self.stem(obs_t)
        feat, next_state = self.core.step(e_t, state, done_prev=done_prev)
        logits = self.actor(feat)
        value = self.critic(feat).squeeze(-1)
        return logits, value, next_state

    def forward_seq(
        self,
        obs_seq: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Sequence forward pass ``[B, T, ...]`` for BPTT PPO updates."""
        e_seq = self.stem(obs_seq)
        feats, info = self.core.forward_seq(e_seq, done_seq)
        logits = self.actor(feats)
        values = self.critic(feats).squeeze(-1)
        return logits, values, info

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
