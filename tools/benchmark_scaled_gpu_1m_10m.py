"""GPU-Native Scaled Multi-Paradigm Benchmark Harness (1M-10M Transitions/Seed).

Designed to scale the finalist architectures from Orbit's short-budget studies
(`9k-46k` steps) to asymptotic `1M-10M` transition budgets on genuine SMG2
`twisty_trials_original.json`, SMG1 `center_of_the_universe_original.json`, and
SMG1 `sweet_sweet_original.json` using zero-copy CUDA `GpuBatchEnv.step_autoreset`.

Supported algorithms (`--algos`):
  - Feedforward / Geometric Deep Learning (PPO):
      `mlp`, `gnn`, `egnn`
  - Recurrent & State-Space Models (Sequence-BPTT PPO with autoreset boundary masking):
      `gru`, `rssm`, `mamba`, `lru`, `rwkv`
  - Off-Policy Distributional RL (GPU-resident 3-step Stratified PER):
      `btr_smg_ds`, `btr_official`

Key engineering features:
  - 100% GPU-resident rollouts (`GpuBatchEnv.step_autoreset` + optional `bf16` AMP)
    with automatic CPU `BatchEnv` fallback (`--device cpu` or non-CUDA hosts).
  - Incremental per-(course, algo, seed) JSON persistence and `--resume` support so
    long multi-hour `10M`-step sweeps can be paused and resumed safely.
  - Periodic frozen greedy evaluation checkpoints (`--eval-points`) producing full
    learning curves (goal progress & native star-win rate vs. environment steps).
  - Optional `--pomdp-mask` flag to mask linear/angular velocities and platform clock
    at `1M-10M` scale.

Example usage (once GPU is idle):
    python -u tools/benchmark_scaled_gpu_1m_10m.py `
        --courses twisty center `
        --algos mlp egnn gru rssm lru rwkv mamba btr_smg_ds `
        --steps 1000000 --seeds 0 1 2 --num-envs 512 --precision bf16 `
        --out benchmarks/scaled_gpu_1m_twisty_center.json --resume
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from mario_rl.distributional_rl import DistributionalRLLearner
from mario_rl.env import BatchEnv
from mario_rl.geometric_gnn import EGNNPolicy, EntityGNNPolicy
from mario_rl.pomdp_memory_ssm import POMDPActorCritic, POMDPPolicyConfig
from mario_rl.wrappers import action_table

try:
    from mario_rl.gpu import GpuBatchEnv

    HAS_GPU_ENV = True
except Exception:
    GpuBatchEnv = None  # type: ignore[assignment]
    HAS_GPU_ENV = False


COURSE_REGISTRY: Dict[str, Tuple[str, str]] = {
    "twisty": ("levels/twisty_trials_original.json", "spinning_spinning"),
    "double_time": ("levels/twisty_trials_original.json", "double_time"),
    "center": ("levels/center_of_the_universe_original.json", "course_before_bowser"),
    "sweet": ("levels/sweet_sweet_original.json", "scenario_1"),
    "tutorial": ("levels/tutorial.json", ""),
}

DIST_RL_ALGOS: Tuple[str, ...] = (
    "qrdqn",
    "iqn",
    "rainbow",
    "btr_official",
    "btr_smg_ds",
)

ALL_ALGOS: Tuple[str, ...] = (
    "mlp",
    "gnn",
    "egnn",
    "gru",
    "rssm",
    "mamba",
    "lru",
    "rwkv",
    *DIST_RL_ALGOS,
)

POMDP_MASK_IDXS: Tuple[int, ...] = (3, 4, 5, 6, 7, 8, 17)


def _load_goal_pos(level_path: Path, variant: str) -> np.ndarray:
    doc = json.loads(level_path.read_text(encoding="utf-8-sig"))
    variants = doc.get("variants") or []
    goal_id = None
    if variant and variants:
        for v in variants:
            if v.get("id") == variant:
                goal_id = v.get("goal_star")
                break
    collectibles = doc.get("collectibles") or []
    if goal_id:
        for c in collectibles:
            if c.get("id") == goal_id:
                return np.asarray(c["position"], dtype=np.float32)
    for c in collectibles:
        if c.get("kind") in ("star", "grand_star", "shine") or c.get("goal"):
            return np.asarray(c["position"], dtype=np.float32)
    if collectibles:
        return np.asarray(collectibles[0]["position"], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def _apply_obs_mask_tensor(obs: torch.Tensor, mask_pomdp: bool) -> torch.Tensor:
    if not mask_pomdp:
        return obs
    out = obs.clone()
    out[..., POMDP_MASK_IDXS] = 0.0
    return out


# ---------------------------------------------------------------------------
# Unified Vectorized Env Adapter (GpuBatchEnv zero-copy OR CPU BatchEnv fallback)
# ---------------------------------------------------------------------------


class UnifiedVecEnv:
    """Thin tensor-first wrapper unifying `GpuBatchEnv` and CPU `BatchEnv`."""

    def __init__(
        self,
        level: Path,
        variant: str,
        num_envs: int,
        seed: int,
        device: torch.device,
        use_gpu_env: bool = True,
        step_repeat: int = 1,
    ) -> None:
        self.level = level
        self.variant = variant
        self.num_envs = int(num_envs)
        self.device = device
        self.step_repeat = int(step_repeat)
        self.use_gpu_env = bool(use_gpu_env and HAS_GPU_ENV and device.type == "cuda")
        self._actions_np = action_table("compact21").astype(np.float32)
        self._actions_t = torch.as_tensor(self._actions_np, dtype=torch.float32, device=device)
        self.num_actions = len(self._actions_np)

        if self.use_gpu_env:
            self._env: Any = GpuBatchEnv(level, num_envs=num_envs, variant=variant, seed=seed)
            self.obs_dim = int(self._env.observations.shape[1])
        else:
            self._env = BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed)
            self.obs_dim = int(self._env.obs_dim)
        self._step_counter = 0

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def __enter__(self) -> "UnifiedVecEnv":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def reset(self, seed: int) -> torch.Tensor:
        if self.use_gpu_env:
            return self._env.reset(seed=seed).clone()
        self._env.reset(seed=seed)
        return torch.as_tensor(self._env.observations.copy(), dtype=torch.float32, device=self.device)

    def step_autoreset(
        self, act_idx: torch.Tensor, seed: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(next_obs, raw_rewards, done_float, native_success, pre_reset_obs)` on `self.device`."""
        self._step_counter += 1
        if self.use_gpu_env:
            ctrl = self._actions_t[act_idx]
            obs, rew, term, trunc, succ, pre_obs = self._env.step_autoreset(
                ctrl, ctrl, self.step_repeat, seed=seed
            )
            done = (term | trunc).float()
            return obs.clone(), rew.clone(), done, succ.bool().clone(), pre_obs.clone()

        act_np = act_idx.detach().cpu().numpy()
        ctrl_np = self._actions_np[act_np]
        if self.step_repeat > 1 and self._env.has_fast_rollout:
            self._env.step_repeat(ctrl_np, ctrl_np, self.step_repeat)
        else:
            self._env.step(ctrl_np)
        pre_obs_np = self._env.observations.copy()
        rew_np = self._env.rewards.copy()
        term_np = self._env.terminated.copy()
        trunc_np = self._env.truncated.copy()
        done_np = term_np | trunc_np
        # In Orbit native rewards, star completion yields a large positive terminal reward (> 5.0)
        succ_np = term_np & (rew_np > 5.0)
        if np.any(done_np):
            self._env.reset_done(done_np.astype(np.uint8), seed=seed)
        next_obs_np = self._env.observations.copy()
        return (
            torch.as_tensor(next_obs_np, dtype=torch.float32, device=self.device),
            torch.as_tensor(rew_np, dtype=torch.float32, device=self.device),
            torch.as_tensor(done_np.astype(np.float32), dtype=torch.float32, device=self.device),
            torch.as_tensor(succ_np, dtype=torch.bool, device=self.device),
            torch.as_tensor(pre_obs_np, dtype=torch.float32, device=self.device),
        )


# ---------------------------------------------------------------------------
# GPU-Resident Vectorized 3-Step Stratified PER Buffer (for 1M-10M BTR)
# ---------------------------------------------------------------------------


class GpuNStepPERBuffer:
    """Zero-copy GPU-resident N-step Stratified Prioritized Experience Replay buffer.

    Eliminates CPU<->GPU transition transfer overhead so BTR (`btr_smg_ds` /
    `btr_official`) can scale smoothly to `1M-10M` transitions on CUDA.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        num_envs: int,
        device: torch.device,
        n_step: int = 3,
        gamma: float = 0.99,
        alpha: float = 0.2,
    ) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.num_envs = int(num_envs)
        self.device = device
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.alpha = float(alpha)

        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((capacity,), dtype=torch.long, device=device)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.dones = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.discounts = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.prios_pow = torch.zeros((capacity,), dtype=torch.float32, device=device)

        self.ptr = 0
        self.size = 0
        self.max_prio = 1.0

        # Fixed-length ring history per parallel env on GPU for O(1) vectorized N-step folding
        self._h_obs = torch.zeros((n_step, num_envs, obs_dim), dtype=torch.float32, device=device)
        self._h_act = torch.zeros((n_step, num_envs), dtype=torch.long, device=device)
        self._h_rew = torch.zeros((n_step, num_envs), dtype=torch.float32, device=device)
        self._h_done = torch.zeros((n_step, num_envs), dtype=torch.float32, device=device)
        self._h_len = torch.zeros((num_envs,), dtype=torch.long, device=device)

    @torch.no_grad()
    def _push_tensors(
        self,
        o: torch.Tensor,
        a: torch.Tensor,
        r: torch.Tensor,
        no: torch.Tensor,
        d: torch.Tensor,
        disc: torch.Tensor,
    ) -> None:
        n = int(o.shape[0])
        if n == 0:
            return
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        self.obs[idx] = o
        self.actions[idx] = a
        self.rewards[idx] = r
        self.next_obs[idx] = no
        self.dones[idx] = d
        self.discounts[idx] = disc
        self.prios_pow[idx] = float(self.max_prio ** self.alpha)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def add_batch(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        """Vectorized GPU N-step accumulation with exact early-termination truncation."""
        # Shift history left for slots already full, or append at _h_len
        full = self._h_len >= self.n_step
        if full.any():
            self._h_obs[:-1, full] = self._h_obs[1:, full]
            self._h_act[:-1, full] = self._h_act[1:, full]
            self._h_rew[:-1, full] = self._h_rew[1:, full]
            self._h_done[:-1, full] = self._h_done[1:, full]
            self._h_len[full] = self.n_step - 1

        env_idx = torch.arange(self.num_envs, device=self.device)
        pos = self._h_len
        self._h_obs[pos, env_idx] = obs
        self._h_act[pos, env_idx] = actions
        self._h_rew[pos, env_idx] = rewards
        self._h_done[pos, env_idx] = dones
        self._h_len = self._h_len + 1

        # Emit completed N-step transitions for slots with length == n_step
        ready = self._h_len >= self.n_step
        if ready.any():
            r_idx = torch.nonzero(ready, as_tuple=False).squeeze(-1)
            r_sum = torch.zeros(r_idx.shape[0], dtype=torch.float32, device=self.device)
            disc = torch.ones(r_idx.shape[0], dtype=torch.float32, device=self.device)
            alive = torch.ones(r_idx.shape[0], dtype=torch.bool, device=self.device)
            any_done = torch.zeros(r_idx.shape[0], dtype=torch.float32, device=self.device)
            for k in range(self.n_step):
                rk = self._h_rew[k, r_idx]
                dk = self._h_done[k, r_idx] > 0.5
                r_sum = r_sum + torch.where(alive, disc * rk, torch.zeros_like(rk))
                disc = torch.where(alive, disc * self.gamma, disc)
                any_done = torch.where(alive & dk, torch.ones_like(any_done), any_done)
                alive = alive & (~dk)
            boot_disc = torch.where(any_done > 0.5, torch.zeros_like(disc), disc)
            self._push_tensors(
                self._h_obs[0, r_idx],
                self._h_act[0, r_idx],
                r_sum,
                next_obs[r_idx],
                any_done,
                boot_disc,
            )

        # Flush & reset history for environments that terminated on this step
        ended = dones > 0.5
        if ended.any():
            e_idx = torch.nonzero(ended, as_tuple=False).squeeze(-1)
            # Emit remaining shorter suffix transitions (1..n_step-1) if they were not already emitted
            max_rem = int(self._h_len[e_idx].max().item())
            start_s = 1 if self.n_step > 1 else 0
            for s in range(start_s, max_rem):
                valid = self._h_len[e_idx] > s
                if not valid.any():
                    continue
                v_env = e_idx[valid]
                r_sum = torch.zeros(v_env.shape[0], dtype=torch.float32, device=self.device)
                disc = torch.ones(v_env.shape[0], dtype=torch.float32, device=self.device)
                for k in range(s, max_rem):
                    in_range = k < self._h_len[v_env]
                    rk = self._h_rew[k, v_env]
                    r_sum = r_sum + torch.where(in_range, disc * rk, torch.zeros_like(rk))
                    disc = torch.where(in_range, disc * self.gamma, disc)
                self._push_tensors(
                    self._h_obs[s, v_env],
                    self._h_act[s, v_env],
                    r_sum,
                    next_obs[v_env],
                    torch.ones(v_env.shape[0], dtype=torch.float32, device=self.device),
                    torch.zeros(v_env.shape[0], dtype=torch.float32, device=self.device),
                )
            self._h_len[e_idx] = 0

    @torch.no_grad()
    def sample(self, batch_size: int, beta: float = 0.4) -> Dict[str, Any]:
        p = self.prios_pow[: self.size]
        cdf = torch.cumsum(p, dim=0, dtype=torch.float64)
        total = cdf[-1].clamp(min=1e-12)
        edges = (torch.arange(batch_size, device=self.device, dtype=torch.float64) + torch.rand(batch_size, device=self.device, dtype=torch.float64)) * (
            total / batch_size
        )
        idx = torch.searchsorted(cdf, edges, right=True).clamp(0, self.size - 1)
        probs = (p[idx].double() / total).clamp(min=1e-12)
        weights = (self.size * probs).pow(-beta).float()
        weights = weights / weights.max().clamp(min=1e-8)
        return {
            "idx": idx,
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "done": self.dones[idx],
            "discount": self.discounts[idx],
            "weights": weights,
        }

    @torch.no_grad()
    def update_priorities(self, idx: torch.Tensor, prios: np.ndarray | torch.Tensor) -> None:
        p = torch.as_tensor(prios, dtype=torch.float32, device=self.device).clamp(min=1e-6)
        self.prios_pow[idx] = p.pow(self.alpha)
        self.max_prio = max(self.max_prio, float(p.max().item()))


# ---------------------------------------------------------------------------
# Feedforward / GDL Policy Adapter (same interface as POMDPActorCritic)
# ---------------------------------------------------------------------------


class FeedforwardActorCritic(nn.Module):
    """Wraps MLP, EntityGNNPolicy, or EGNNPolicy behind `(step, forward_seq)`."""

    def __init__(self, arch: str, obs_dim: int, num_actions: int, d_model: int = 128) -> None:
        super().__init__()
        self.arch = arch
        if arch == "mlp":
            self.net: nn.Module = nn.Sequential(
                nn.Linear(obs_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.actor = nn.Linear(d_model, num_actions)
            self.critic = nn.Linear(d_model, 1)
            nn.init.orthogonal_(self.actor.weight, gain=0.01)
            nn.init.zeros_(self.actor.bias)
            nn.init.orthogonal_(self.critic.weight, gain=1.0)
            nn.init.zeros_(self.critic.bias)
        elif arch == "gnn":
            self.net = EntityGNNPolicy(num_actions=num_actions, hidden=d_model, num_layers=2)
        elif arch == "egnn":
            self.net = EGNNPolicy(num_actions=num_actions, hidden=d_model, num_layers=2)
        else:
            raise ValueError(f"Unknown feedforward arch: {arch}")

    def _eval_flat(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.arch == "mlp":
            h = self.net(x)
            return self.actor(h), self.critic(h).squeeze(-1)
        return self.net(x)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {}

    def step(
        self, obs_t: torch.Tensor, state: Dict[str, torch.Tensor], done_prev: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        logits, val = self._eval_flat(obs_t)
        return logits, val, state

    def forward_seq(
        self, obs_seq: torch.Tensor, done_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = obs_seq.shape
        logits, vals = self._eval_flat(obs_seq.reshape(B * T, D))
        return logits.reshape(B, T, -1), vals.reshape(B, T), {}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _build_ppo_model(algo: str, obs_dim: int, num_actions: int, d_model: int, device: torch.device) -> nn.Module:
    if algo in ("mlp", "gnn", "egnn"):
        return FeedforwardActorCritic(algo, obs_dim=obs_dim, num_actions=num_actions, d_model=d_model).to(device)
    cfg = POMDPPolicyConfig(
        arch=algo,
        modality="vector",
        obs_dim=obs_dim,
        num_actions=num_actions,
        d_model=d_model,
        d_state=32,
        ctx_len=16,
        num_heads=4,
        rssm_cats=8,
        rssm_classes=8,
    )
    return POMDPActorCritic(cfg).to(device)


# ---------------------------------------------------------------------------
# Frozen Deterministic Evaluation (Goal Progress + Native Star-Win Rate)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _evaluate_policy(
    act_step_fn,
    level: Path,
    variant: str,
    goal_t: torch.Tensor,
    seed: int,
    device: torch.device,
    use_gpu_env: bool,
    mask_pomdp: bool,
    eval_episodes: int = 16,
    eval_steps: int = 300,
    step_repeat: int = 1,
) -> Dict[str, float]:
    with UnifiedVecEnv(
        level, variant, num_envs=eval_episodes, seed=seed + 9000, device=device, use_gpu_env=use_gpu_env, step_repeat=step_repeat
    ) as env:
        obs = env.reset(seed=seed + 9000)
        start_d = torch.linalg.vector_norm(obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
        best_d = start_d.clone()
        alive = torch.ones(eval_episodes, dtype=torch.bool, device=device)
        wins = torch.zeros(eval_episodes, dtype=torch.bool, device=device)
        done_prev: Optional[torch.Tensor] = None
        state = None

        for step in range(eval_steps):
            if not bool(alive.any().item()):
                break
            inp = _apply_obs_mask_tensor(obs, mask_pomdp)
            acts, state = act_step_fn(inp, state, done_prev)
            obs, _, done, succ, pre_obs = env.step_autoreset(acts, seed=seed + 9000 + step + 1)
            d = torch.linalg.vector_norm(pre_obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
            best_d = torch.where(alive, torch.minimum(best_d, d), best_d)
            wins = wins | (alive & succ)
            done_prev = done
            alive = alive & (done < 0.5)

    prog = (start_d - best_d).cpu().numpy()
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "win_rate": round(float(wins.float().mean().item()), 4),
    }


def _compute_gae_gpu(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_val: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    gae = torch.zeros(B, device=rewards.device, dtype=torch.float32)
    for t in reversed(range(T)):
        next_v = last_val if t == T - 1 else values[:, t + 1]
        non_term = 1.0 - dones[:, t]
        delta = rewards[:, t] + gamma * next_v * non_term - values[:, t]
        gae = delta + gamma * lam * non_term * gae
        adv[:, t] = gae
    return adv, adv + values


# ---------------------------------------------------------------------------
# PPO Trainer (Feedforward + GDL + Recurrent + SSMs)
# ---------------------------------------------------------------------------


def _run_ppo_scaled(
    algo: str,
    level: Path,
    variant: str,
    seed: int,
    total_steps: int,
    num_envs: int,
    rollout_len: int,
    d_model: int,
    device: torch.device,
    use_gpu_env: bool,
    use_bf16: bool,
    mask_pomdp: bool,
    eval_points: Sequence[int],
    eval_episodes: int,
    eval_steps: int,
    step_repeat: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    goal_t = torch.as_tensor(_load_goal_pos(level, variant), dtype=torch.float32, device=device)

    with UnifiedVecEnv(
        level, variant, num_envs=num_envs, seed=seed, device=device, use_gpu_env=use_gpu_env, step_repeat=step_repeat
    ) as env:
        model = _build_ppo_model(algo, env.obs_dim, env.num_actions, d_model=d_model, device=device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

        obs = env.reset(seed=seed)
        prev_d = torch.linalg.vector_norm(obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
        state = model.init_state(num_envs, device)
        done_prev: Optional[torch.Tensor] = None

        steps_per_iter = num_envs * rollout_len
        num_iters = max(1, math.ceil(total_steps / steps_per_iter))
        next_eval_idx = 0
        sorted_evals = sorted(int(p) for p in eval_points if 0 < int(p) < total_steps)
        curve: List[Dict[str, Any]] = []
        train_wins = 0
        amp_enabled = bool(use_bf16 and device.type == "cuda")

        t0 = time.perf_counter()
        env_steps = 0

        for it in range(num_iters):
            # Detach recurrent state at truncated-BPTT chunk boundary
            state = {k: v.detach() for k, v in state.items()}
            obs_buf = torch.empty((num_envs, rollout_len, env.obs_dim), dtype=torch.float32, device=device)
            act_buf = torch.empty((num_envs, rollout_len), dtype=torch.long, device=device)
            logp_buf = torch.empty((num_envs, rollout_len), dtype=torch.float32, device=device)
            val_buf = torch.empty((num_envs, rollout_len), dtype=torch.float32, device=device)
            rew_buf = torch.empty((num_envs, rollout_len), dtype=torch.float32, device=device)
            done_buf = torch.empty((num_envs, rollout_len), dtype=torch.float32, device=device)

            with torch.no_grad():
                for t in range(rollout_len):
                    inp = _apply_obs_mask_tensor(obs, mask_pomdp)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        logits, val, state = model.step(inp, state, done_prev=done_prev)
                    logits_f = logits.float()
                    dist = torch.distributions.Categorical(logits=logits_f)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)

                    next_obs, raw_r, done, succ, pre_obs = env.step_autoreset(act_t, seed=seed * 100000 + it * 100 + t)
                    new_d = torch.linalg.vector_norm(pre_obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
                    prog_r = (prev_d - new_d).clamp(-3.0, 3.0)
                    shaped_r = 0.5 * prog_r + raw_r - 0.5 * done
                    train_wins += int(succ.sum().item())

                    obs_buf[:, t] = inp
                    act_buf[:, t] = act_t
                    logp_buf[:, t] = logp_t
                    val_buf[:, t] = val.float()
                    rew_buf[:, t] = shaped_r
                    done_buf[:, t] = done
                    done_prev = done

                    obs = next_obs
                    prev_d = torch.linalg.vector_norm(obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)

                last_inp = _apply_obs_mask_tensor(obs, mask_pomdp)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    _, last_val, _ = model.step(last_inp, state, done_prev=done_prev)
                last_val = last_val.float()

            env_steps += steps_per_iter
            adv, ret = _compute_gae_gpu(rew_buf, val_buf, done_buf, last_val)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Sequence-minibatch BPTT PPO updates (4 minibatches x 2 epochs)
            mb_envs = max(1, num_envs // 4)
            for _ in range(2):
                perm = torch.randperm(num_envs, device=device)
                for start in range(0, num_envs, mb_envs):
                    idx = perm[start : start + mb_envs]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        logits, vals, info = model.forward_seq(obs_buf[idx], done_buf[idx])
                    logits_f = logits.float()
                    vals_f = vals.float()
                    dist = torch.distributions.Categorical(logits=logits_f)
                    new_logp = dist.log_prob(act_buf[idx])
                    ent = dist.entropy().mean()

                    ratio = torch.exp((new_logp - logp_buf[idx]).clamp(-10.0, 10.0))
                    mb_adv = adv[idx]
                    pg_loss = -torch.min(ratio * mb_adv, torch.clamp(ratio, 0.8, 1.2) * mb_adv).mean()
                    v_loss = 0.5 * F.mse_loss(vals_f, ret[idx])
                    loss = pg_loss + 0.5 * v_loss - 0.01 * ent
                    if "aux_loss" in info:
                        loss = loss + 0.25 * info["aux_loss"].float()

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

            while next_eval_idx < len(sorted_evals) and env_steps >= sorted_evals[next_eval_idx]:
                model.eval()

                def _eval_step(inp_t, st, dp):
                    if st is None:
                        st = model.init_state(inp_t.shape[0], device)
                    lg, _, st = model.step(inp_t, st, done_prev=dp)
                    return lg.argmax(dim=-1), st

                ev = _evaluate_policy(
                    _eval_step,
                    level,
                    variant,
                    goal_t,
                    seed=seed,
                    device=device,
                    use_gpu_env=use_gpu_env,
                    mask_pomdp=mask_pomdp,
                    eval_episodes=eval_episodes,
                    eval_steps=eval_steps,
                    step_repeat=step_repeat,
                )
                model.train()
                curve.append({"steps": env_steps, **ev})
                next_eval_idx += 1

        elapsed = time.perf_counter() - t0
        model.eval()

        def _final_step(inp_t, st, dp):
            if st is None:
                st = model.init_state(inp_t.shape[0], device)
            lg, _, st = model.step(inp_t, st, done_prev=dp)
            return lg.argmax(dim=-1), st

        final_ev = _evaluate_policy(
            _final_step,
            level,
            variant,
            goal_t,
            seed=seed,
            device=device,
            use_gpu_env=use_gpu_env,
            mask_pomdp=mask_pomdp,
            eval_episodes=eval_episodes,
            eval_steps=eval_steps,
            step_repeat=step_repeat,
        )
        curve.append({"steps": env_steps, **final_ev})

    return {
        "seed": seed,
        "env_steps": env_steps,
        "param_count": model.param_count(),
        "train_wins": train_wins,
        "train_time_s": round(elapsed, 2),
        "steps_per_sec": round(env_steps / max(elapsed, 1e-6), 1),
        **final_ev,
        "learning_curve": curve,
    }


# ---------------------------------------------------------------------------
# Off-Policy BTR Trainer (GPU-Resident 3-Step PER for 1M-10M Scale)
# ---------------------------------------------------------------------------


def _run_btr_scaled(
    algo: str,
    level: Path,
    variant: str,
    seed: int,
    total_steps: int,
    num_envs: int,
    d_model: int,
    device: torch.device,
    use_gpu_env: bool,
    mask_pomdp: bool,
    eval_points: Sequence[int],
    eval_episodes: int,
    eval_steps: int,
    step_repeat: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    goal_t = torch.as_tensor(_load_goal_pos(level, variant), dtype=torch.float32, device=device)

    with UnifiedVecEnv(
        level, variant, num_envs=num_envs, seed=seed, device=device, use_gpu_env=use_gpu_env, step_repeat=step_repeat
    ) as env:
        learner = DistributionalRLLearner(
            algo=algo,  # type: ignore[arg-type]
            obs_dim=env.obs_dim,
            num_actions=env.num_actions,
            hidden=max(d_model, 192),
            lr=3e-4,
            gamma=0.99,
            device=device,
        )
        buf = GpuNStepPERBuffer(
            capacity=min(200_000, max(16_384, total_steps // 4)),
            obs_dim=env.obs_dim,
            num_envs=num_envs,
            device=device,
            n_step=3,
            gamma=0.99,
            alpha=0.2,
        )

        obs = env.reset(seed=seed)
        prev_d = torch.linalg.vector_norm(obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
        num_batched_steps = max(1, math.ceil(total_steps / num_envs))
        warmup_batches = max(2, min(16, num_batched_steps // 10))
        batch_size = 256
        sorted_evals = sorted(int(p) for p in eval_points if 0 < int(p) < total_steps)
        next_eval_idx = 0
        curve: List[Dict[str, Any]] = []
        train_wins = 0

        t0 = time.perf_counter()
        env_steps = 0

        for step in range(num_batched_steps):
            frac = step / max(num_batched_steps - 1, 1)
            inp = _apply_obs_mask_tensor(obs, mask_pomdp)
            if step < warmup_batches:
                acts = torch.randint(0, env.num_actions, (num_envs,), device=device)
            else:
                if hasattr(learner.net, "resample_noise"):
                    learner.net.resample_noise(num_envs)
                q = learner.q_values(inp, target=False, eval_mode=False)
                acts = q.argmax(dim=-1)
                if algo in ("qrdqn", "iqn"):
                    eps = max(0.05, 1.0 - 0.95 * min(1.0, frac * 1.4))
                    expl_mask = torch.rand((num_envs,), device=device) < eps
                    if bool(expl_mask.any().item()):
                        rand_a = torch.randint(0, env.num_actions, (num_envs,), device=device)
                        acts = torch.where(expl_mask, rand_a, acts)

            next_obs, raw_r, done, succ, pre_obs = env.step_autoreset(acts, seed=seed * 100000 + step)
            new_d = torch.linalg.vector_norm(pre_obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
            prog_r = (prev_d - new_d).clamp(-3.0, 3.0)
            shaped_r = 0.5 * prog_r + raw_r - 0.5 * done
            train_wins += int(succ.sum().item())

            buf.add_batch(inp, acts, shaped_r, _apply_obs_mask_tensor(pre_obs, mask_pomdp), done)
            obs = next_obs
            prev_d = torch.linalg.vector_norm(obs[:, :3] * 50.0 - goal_t.unsqueeze(0), dim=-1)
            env_steps += num_envs

            if step >= warmup_batches and buf.size >= batch_size:
                beta = 0.4 + 0.6 * (step / max(num_batched_steps - 1, 1))
                # 2 gradient updates per batched GPU step for balanced replay ratio
                for _ in range(2):
                    batch = buf.sample(batch_size, beta=beta)
                    _, prios = learner.update(batch)
                    buf.update_priorities(batch["idx"], prios)

            while next_eval_idx < len(sorted_evals) and env_steps >= sorted_evals[next_eval_idx]:
                def _eval_step(inp_t, st, dp):
                    q_eval = learner.q_values(inp_t, target=False, eval_mode=True)
                    return q_eval.argmax(dim=-1), st

                ev = _evaluate_policy(
                    _eval_step,
                    level,
                    variant,
                    goal_t,
                    seed=seed,
                    device=device,
                    use_gpu_env=use_gpu_env,
                    mask_pomdp=mask_pomdp,
                    eval_episodes=eval_episodes,
                    eval_steps=eval_steps,
                    step_repeat=step_repeat,
                )
                curve.append({"steps": env_steps, **ev})
                next_eval_idx += 1

        elapsed = time.perf_counter() - t0

        def _final_step(inp_t, st, dp):
            q_eval = learner.q_values(inp_t, target=False, eval_mode=True)
            return q_eval.argmax(dim=-1), st

        final_ev = _evaluate_policy(
            _final_step,
            level,
            variant,
            goal_t,
            seed=seed,
            device=device,
            use_gpu_env=use_gpu_env,
            mask_pomdp=mask_pomdp,
            eval_episodes=eval_episodes,
            eval_steps=eval_steps,
            step_repeat=step_repeat,
        )
        curve.append({"steps": env_steps, **final_ev})

    param_count = sum(p.numel() for p in learner.net.parameters())
    return {
        "seed": seed,
        "env_steps": env_steps,
        "param_count": param_count,
        "train_wins": train_wins,
        "train_time_s": round(elapsed, 2),
        "steps_per_sec": round(env_steps / max(elapsed, 1e-6), 1),
        **final_ev,
        "learning_curve": curve,
    }


def _aggregate_algo(seeds_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    rows = [seeds_dict[k] for k in sorted(seeds_dict.keys(), key=int)]
    mp = [r["mean_progress_m"] for r in rows]
    xp = [r["max_progress_m"] for r in rows]
    wr = [r["win_rate"] for r in rows]
    sps = [r["steps_per_sec"] for r in rows]
    ts = [r["train_time_s"] for r in rows]
    return {
        "mean_progress_m": round(float(np.mean(mp)), 2),
        "std_progress_m": round(float(np.std(mp)), 2),
        "max_progress_m": round(float(np.max(xp)), 2),
        "mean_win_rate": round(float(np.mean(wr)), 4),
        "mean_steps_per_sec": round(float(np.mean(sps)), 1),
        "mean_train_time_s": round(float(np.mean(ts)), 2),
        "param_count": rows[0]["param_count"],
        "seeds": seeds_dict,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GPU-native 1M-10M scaled multi-paradigm benchmark harness.")
    p.add_argument("--courses", nargs="+", default=["twisty", "center"], choices=list(COURSE_REGISTRY.keys()))
    p.add_argument(
        "--algos",
        nargs="+",
        default=["mlp", "egnn", "gru", "rssm", "lru", "rwkv", "mamba", "btr_smg_ds"],
        choices=list(ALL_ALGOS),
    )
    p.add_argument("--steps", type=int, default=1_000_000, help="Environment transitions per seed (e.g. 1000000 or 10000000).")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--num-envs", type=int, default=512, help="Parallel environments (512-2048 on GPU).")
    p.add_argument("--rollout-len", type=int, default=32, help="BPTT rollout horizon for PPO/SSM policies.")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--step-repeat", type=int, default=1)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--pomdp-mask", action="store_true", help="Zero-mask velocities [3:9] and clock [17].")
    p.add_argument("--eval-points", nargs="*", type=int, default=None, help="Intermediate step counts for learning curves.")
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=300)
    p.add_argument("--out", type=str, default="benchmarks/scaled_gpu_1m_twisty_center.json")
    p.add_argument("--resume", action="store_true", help="Skip (course, algo, seed) entries already saved in --out.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(2)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_gpu_env = bool(device.type == "cuda" and HAS_GPU_ENV)
    use_bf16 = bool(args.precision == "bf16" and device.type == "cuda")

    if args.eval_points is None:
        # 5 evenly spaced curve checkpoints at 20%, 40%, 60%, 80% (+ final 100%)
        eval_points = [int(args.steps * f) for f in (0.2, 0.4, 0.6, 0.8)]
    else:
        eval_points = list(args.eval_points)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and out_path.is_file():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = {
            "benchmark": "scaled_gpu_multi_paradigm_1m_10m",
            "steps_per_seed": args.steps,
            "num_envs": args.num_envs,
            "rollout_len": args.rollout_len,
            "d_model": args.d_model,
            "precision": args.precision,
            "pomdp_mask": bool(args.pomdp_mask),
            "device": str(device),
            "gpu_native_env": use_gpu_env,
            "courses": {},
        }

    print(
        f"[Scaled GPU Benchmark] device={device} gpu_env={use_gpu_env} bf16={use_bf16} "
        f"steps/seed={args.steps:,} num_envs={args.num_envs} courses={args.courses} algos={args.algos}"
    )

    for course_key in args.courses:
        rel_level, variant = COURSE_REGISTRY[course_key]
        level_path = ROOT / rel_level
        if not level_path.is_file():
            raise FileNotFoundError(
                f"Course {course_key!r} requires local level file {level_path} (not found)."
            )
        course_bucket = report["courses"].setdefault(
            course_key, {"level": rel_level, "variant": variant, "algorithms": {}}
        )
        for algo in args.algos:
            algo_entry = course_bucket["algorithms"].get(algo, {})
            seeds_dict: Dict[str, Dict[str, Any]] = dict(algo_entry.get("seeds", {}))
            for seed in args.seeds:
                sk = str(seed)
                if args.resume and sk in seeds_dict:
                    print(f"  [SKIP resume] {course_key}/{algo}/seed={seed} already present")
                    continue
                if algo in DIST_RL_ALGOS:
                    res = _run_btr_scaled(
                        algo=algo,
                        level=level_path,
                        variant=variant,
                        seed=seed,
                        total_steps=args.steps,
                        num_envs=args.num_envs,
                        d_model=args.d_model,
                        device=device,
                        use_gpu_env=use_gpu_env,
                        mask_pomdp=args.pomdp_mask,
                        eval_points=eval_points,
                        eval_episodes=args.eval_episodes,
                        eval_steps=args.eval_steps,
                        step_repeat=args.step_repeat,
                    )
                else:
                    res = _run_ppo_scaled(
                        algo=algo,
                        level=level_path,
                        variant=variant,
                        seed=seed,
                        total_steps=args.steps,
                        num_envs=args.num_envs,
                        rollout_len=args.rollout_len,
                        d_model=args.d_model,
                        device=device,
                        use_gpu_env=use_gpu_env,
                        use_bf16=use_bf16,
                        mask_pomdp=args.pomdp_mask,
                        eval_points=eval_points,
                        eval_episodes=args.eval_episodes,
                        eval_steps=args.eval_steps,
                        step_repeat=args.step_repeat,
                    )
                seeds_dict[sk] = res
                course_bucket["algorithms"][algo] = _aggregate_algo(seeds_dict)
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(
                    f"  [{course_key:8s}] {algo:12s} seed={seed}: mean={res['mean_progress_m']:.2f}m "
                    f"max={res['max_progress_m']:.2f}m win={res['win_rate']:.1%} "
                    f"({res['steps_per_sec']:,.0f} steps/s, {res['train_time_s']:.1f}s)"
                )

    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
