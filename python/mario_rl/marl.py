"""Multi-Agent Reinforcement Learning (MARL) environment & policies for Orbit.

Supports four multi-agent interaction modes backed by CPU `BatchEnv` or CUDA `GpuBatchEnv`:
1. `race`: competitive race-to-star across M agents sharing one episode clock.
2. `coin_hoard`: shared-resource competition with mutually exclusive coin pickup bitmasks.
3. `tag`: asymmetric predator-prey (Agent 0 Pursuer vs Agents 1..M-1 Runners).
4. `coop_switch`: cooperative multi-switch activation unlocking a shared team goal.

Provides three MARL policy architectures matching `rl-multi_marl-competition`:
- `IPPOPolicy`: independent actor and decentralized critic.
- `MAPPOPolicy`: CTDE with decentralized actor and centralized global-state critic.
- `CommMAPPOPolicy`: CTDE with permutation-invariant mean-field communication + centralized critic.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .action_heads import compute_gae_truncated, controls_to_held, decode_controls
from .cross_project_protocol import bradley_terry_elo, payoff_matrix_summary
from .env import BatchEnv
from .wrappers import action_table

MarlMode = Literal["race", "coin_hoard", "tag", "coop_switch"]
MarlAlgo = Literal["ippo", "mappo", "comm_mappo"]
MarlActionHead = Literal["flat", "factorized"]


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _default_rays() -> np.ndarray:
    rays = []
    for k in range(8):
        yaw = k * math.pi / 4.0
        rays.append([math.sin(yaw), 0.0, math.cos(yaw)])
    for pitch, count in ((45, 4),):
        p = math.radians(pitch)
        for k in range(count):
            yaw = k * (2.0 * math.pi / count)
            rays.append([math.cos(p) * math.sin(yaw), -math.sin(p), math.cos(p) * math.cos(yaw)])
    return np.asarray(rays, dtype=np.float32)  # 12 body rays


MARL_RAYS = _default_rays()


@dataclass
class MarlConfig:
    level: Path
    variant: str = ""
    mode: MarlMode = "race"
    num_arenas: int = 32
    num_agents: int = 4
    max_steps: int = 450
    step_repeat: int = 2
    action_preset: str = "compact21"
    action_head: MarlActionHead = "flat"
    body_collision: bool = False
    collision_radius: float = 0.45
    collision_restitution: float = 0.35
    characters: tuple[str, ...] = ()
    spawn_override: tuple[float, float, float] | None = None
    use_gpu: bool = True
    seed: int = 0
    coin_radius: float = 1.6
    switch_radius: float = 2.0
    tag_radius: float = 1.75
    goal_radius: float = 2.0
    tag_grace_steps: int = 10


def _platform_top_candidates(data: dict) -> list[np.ndarray]:
    points: list[np.ndarray] = []
    for p in data.get("platforms", []):
        pos = p.get("position")
        size = p.get("size")
        if pos and size and len(pos) == 3 and len(size) == 3 and p.get("shape", "box") == "box":
            top = np.array([pos[0], pos[1] + 0.5 * abs(size[1]) + 0.55, pos[2]], dtype=np.float32)
            points.append(top)
    return points


def _extract_arena_layout(level_path: Path, variant: str, num_agents: int) -> dict[str, object]:
    data = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    chosen = variant or data.get("default_variant", "")
    variants = data.get("variants", [])
    selected = next((v for v in variants if v.get("id") == chosen), None)
    if selected is None:
        raise ValueError(f"Variant {chosen!r} not found in {level_path}")

    spawn = data.get("spawn", {}).get("position", [0.0, 0.55, 0.0])
    start_pos = np.asarray(spawn, dtype=np.float32)

    goal_id = selected.get("goal_star")
    star = next((c for c in data.get("collectibles", []) if c.get("id") == goal_id), None)
    if star is not None:
        goal_pos = np.asarray(star["position"], dtype=np.float32)
    else:
        goal_pos = start_pos + np.array([25.0, 0.0, 0.0], dtype=np.float32)

    raw_coins = [
        np.asarray(c["position"], dtype=np.float32)
        for c in data.get("collectibles", [])
        if c.get("kind", "coin") in ("coin", "red_coin", "purple_coin", "blue_coin")
    ]
    plat_tops = _platform_top_candidates(data)

    if len(raw_coins) >= 8:
        coins = np.stack(raw_coins[:16], axis=0)
    else:
        anchors = [start_pos] + plat_tops + [goal_pos]
        gen: list[np.ndarray] = list(raw_coins)
        for pt in anchors:
            for lateral in (-1.6, 0.0, 1.6):
                cand = pt + np.array([0.0, 0.35, lateral], dtype=np.float32)
                if np.linalg.norm(cand - start_pos) > 1.5:
                    gen.append(cand)
        if len(gen) < 8:
            for frac in np.linspace(0.15, 0.9, 8):
                gen.append((1.0 - frac) * start_pos + frac * goal_pos + np.array([0.0, 0.35, 0.0], dtype=np.float32))
        coins = np.stack(gen[:12], axis=0)

    n_switches = max(2, min(num_agents, 3))
    mid_candidates = [
        pt for pt in plat_tops
        if np.linalg.norm(pt - start_pos) > 2.5 and np.linalg.norm(pt - goal_pos) > 2.5
    ]
    if len(mid_candidates) >= n_switches:
        idx = np.linspace(0, len(mid_candidates) - 1, n_switches, dtype=int)
        switches = np.stack([mid_candidates[i] for i in idx], axis=0)
    else:
        switches = np.stack(
            [
                (1.0 - frac) * start_pos + frac * goal_pos
                + np.array([0.0, 0.25, (i - 0.5 * (n_switches - 1)) * 2.2], dtype=np.float32)
                for i, frac in enumerate(np.linspace(0.32, 0.72, n_switches))
            ],
            axis=0,
        )

    return {
        "variant": chosen,
        "start_pos": start_pos,
        "goal_pos": goal_pos,
        "coins": coins.astype(np.float32),
        "switches": switches.astype(np.float32),
        "max_steps": int(data.get("max_steps", 2400)),
    }


def extract_reverse_curriculum_spawns(
    level_path: Path, variant: str = "", num_stages: int = 4
) -> list[tuple[float, float, float]]:
    """Return geometric platform-top spawn anchors ordered from near-goal back to full start."""
    data = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    layout = _extract_arena_layout(level_path, variant, 2)
    start = layout["start_pos"]
    goal = layout["goal_pos"]
    tops = _platform_top_candidates(data)
    start_dist = float(np.linalg.norm(start - goal))
    # Keep platform tops closer to goal than start, excluding goal itself (< 2.5m)
    cands = [
        pt for pt in tops
        if 2.5 < float(np.linalg.norm(pt - goal)) < max(start_dist - 1.0, 3.0)
    ]
    cands.sort(key=lambda pt: float(np.linalg.norm(pt - goal)))
    if not cands or num_stages <= 1:
        return [tuple(float(v) for v in start)]
    pick = min(num_stages - 1, len(cands))
    idxs = np.linspace(0, len(cands) - 1, pick, dtype=int)
    anchors = [tuple(float(v) for v in cands[i]) for i in idxs]
    anchors.append(tuple(float(v) for v in start))
    return anchors


def _strip_level_for_marl(
    level_path: Path,
    variant: str,
    tmp_dir: Path,
    spawn_override: tuple[float, float, float] | None = None,
) -> Path:
    """Create a clean temporary level copy without waypoints/route bias for pure MARL."""
    data = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    data.pop("reward", None)
    if spawn_override is not None:
        data.setdefault("spawn", {})["position"] = [float(v) for v in spawn_override]
    for v in data.get("variants", []):
        v.pop("reward", None)
        if spawn_override is not None:
            v.pop("spawn", None)
            v.pop("spawn_waypoint", None)
        if v.get("id") == variant:
            v["reward"] = {"goal_progress": {"mode": "best", "weight": 0.0, "clamp": 1.0}}
    tmp_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_rc" if spawn_override is not None else ""
    out = tmp_dir / f"{Path(level_path).stem}_{variant}{suffix}_marl.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


class MarlBatchEnv:
    """Batched Multi-Agent simulator (`K` arenas x `M` agents) built on Orbit CPU/GPU engines."""

    # Per-other-agent relative feature count:
    # dx, dy, dz, dvx, dvy, dvz, dist, role_flag, alive_flag, score_diff
    OTHER_FEAT_DIM = 10

    def __init__(self, config: MarlConfig, *, work_dir: Path | None = None):
        self.cfg = config
        self.k = int(config.num_arenas)
        self.m = int(config.num_agents)
        if self.k < 1 or self.m < 2:
            raise ValueError("MarlBatchEnv requires num_arenas >= 1 and num_agents >= 2")
        self.total_slots = self.k * self.m

        layout = _extract_arena_layout(config.level, config.variant, self.m)
        self.variant: str = layout["variant"]
        self.arena_layout = layout

        self._owns_tmp = work_dir is None
        if work_dir is None:
            import tempfile
            self._tmp_obj = tempfile.TemporaryDirectory(prefix="orbit_marl_")
            work_dir = Path(self._tmp_obj.name)
        else:
            self._tmp_obj = None
        clean_level = _strip_level_for_marl(
            config.level, self.variant, work_dir, spawn_override=config.spawn_override
        )

        use_gpu = bool(config.use_gpu and torch.cuda.is_available())
        if use_gpu:
            from .gpu import GpuBatchEnv
            self.device = torch.device("cuda", 0)
            self._env = GpuBatchEnv(clean_level, self.total_slots, self.variant, config.seed)
            self._is_gpu = True
        else:
            self.device = torch.device("cpu")
            self._env = BatchEnv(clean_level, variant=self.variant, num_envs=self.total_slots, seed=config.seed)
            self._is_gpu = False

        self.agent_characters: tuple[str, ...] = tuple(config.characters)
        if self.agent_characters:
            if len(self.agent_characters) != self.m:
                raise ValueError(
                    f"MarlConfig.characters length ({len(self.agent_characters)}) must match num_agents ({self.m})"
                )
            self._env.set_characters(list(self.agent_characters) * self.k)

        table_np = action_table(config.action_preset)
        self.first_table = torch.as_tensor(table_np[:, :5], dtype=torch.float32, device=self.device)
        self.held_table = controls_to_held(self.first_table)
        self.num_actions = len(table_np)

        self.start_pos = torch.tensor(layout["start_pos"], dtype=torch.float32, device=self.device)
        self.goal_pos = torch.tensor(layout["goal_pos"], dtype=torch.float32, device=self.device)
        self.coin_positions = torch.tensor(layout["coins"], dtype=torch.float32, device=self.device)
        self.switch_positions = torch.tensor(layout["switches"], dtype=torch.float32, device=self.device)
        self.num_coins = int(self.coin_positions.shape[0])
        self.num_switches = int(self.switch_positions.shape[0])

        self._rays_cpu = MARL_RAYS
        self._rays_buf = (
            torch.empty((self.total_slots, len(MARL_RAYS)), dtype=torch.float32, device=self.device)
            if self._is_gpu
            else np.empty((self.total_slots, len(MARL_RAYS)), dtype=np.float32)
        )

        # Arena-level MARL states
        self.arena_step = torch.zeros(self.k, dtype=torch.long, device=self.device)
        self.agent_alive = torch.ones((self.k, self.m), dtype=torch.bool, device=self.device)
        self.agent_scores = torch.zeros((self.k, self.m), dtype=torch.float32, device=self.device)
        self.best_goal_dist = torch.zeros((self.k, self.m), dtype=torch.float32, device=self.device)
        self.coins_remaining = torch.ones((self.k, self.num_coins), dtype=torch.bool, device=self.device)
        self.switches_active = torch.zeros((self.k, self.num_switches), dtype=torch.bool, device=self.device)
        self.goal_unlocked = torch.zeros(self.k, dtype=torch.bool, device=self.device)
        self.best_pursuer_dist = torch.zeros(self.k, dtype=torch.float32, device=self.device)

        eye_agents = torch.eye(self.m, dtype=torch.float32, device=self.device)
        self.agent_id_onehot = eye_agents.unsqueeze(0).expand(self.k, -1, -1).contiguous()

        # Mode self features: [step_frac, role_is_pursuer, alive, unlocked, own_score,
        # nearest_target_dx, dy, dz, dist, goal_dx, dy, dz, goal_dist] = 13 floats
        self.self_extra_dim = 13
        self.local_obs_dim = 64 + len(MARL_RAYS) + self.self_extra_dim + (self.m - 1) * self.OTHER_FEAT_DIM + self.m
        # Global state per arena: M * (kinematics+progress 16) + arena summary (10)
        self.per_agent_global_dim = 16
        self.arena_summary_dim = 10
        self.global_state_dim = self.m * self.per_agent_global_dim + self.arena_summary_dim

        self._step_counter = 0

    def _raw_obs_tensor(self) -> torch.Tensor:
        if self._is_gpu:
            return self._env.observations
        return torch.from_numpy(self._env.observations)

    def _sense_rays_tensor(self) -> torch.Tensor:
        if self._is_gpu:
            self._env.sense_body(self._rays_cpu, 12.0, out=self._rays_buf)
            return (self._rays_buf / 12.0).clamp(0.0, 1.0)
        self._env.sense_body(self._rays_cpu, 12.0, out=self._rays_buf)
        return torch.from_numpy(np.clip(self._rays_buf / 12.0, 0.0, 1.0))

    def _reset_arena_state(self, arena_mask: torch.Tensor, raw_obs: torch.Tensor) -> None:
        pos = raw_obs.reshape(self.k, self.m, 64)[..., :3] * 50.0
        g_dist = torch.linalg.vector_norm(pos - self.goal_pos, dim=-1)
        self.arena_step[arena_mask] = 0
        self.agent_alive[arena_mask] = True
        self.agent_scores[arena_mask] = 0.0
        self.best_goal_dist[arena_mask] = g_dist[arena_mask]
        self.coins_remaining[arena_mask] = True
        self.switches_active[arena_mask] = False
        self.goal_unlocked[arena_mask] = (self.cfg.mode != "coop_switch")
        if self.cfg.mode == "tag":
            p_pos = pos[:, 0:1, :]
            r_pos = pos[:, 1:, :]
            d_pr = torch.linalg.vector_norm(r_pos - p_pos, dim=-1).min(dim=-1).values
            self.best_pursuer_dist[arena_mask] = d_pr[arena_mask]

    def reset(self, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.cfg.seed if seed is None else int(seed)
        self._env.reset(s)
        raw = self._raw_obs_tensor()
        rays = self._sense_rays_tensor()
        all_mask = torch.ones(self.k, dtype=torch.bool, device=self.device)
        self._reset_arena_state(all_mask, raw)
        return self._build_views(raw, rays)

    def _target_points(self, pos: torch.Tensor) -> torch.Tensor:
        """Per-agent (K, M, 3) target anchor for auxiliary distance features."""
        mode = self.cfg.mode
        if mode == "race":
            return self.goal_pos.view(1, 1, 3).expand(self.k, self.m, 3)
        if mode == "coin_hoard":
            # Nearest active coin per agent
            c_pos = self.coin_positions.view(1, 1, self.num_coins, 3)
            d = torch.linalg.vector_norm(pos.unsqueeze(2) - c_pos, dim=-1)  # [K, M, C]
            d = d.masked_fill(~self.coins_remaining.unsqueeze(1), 1e6)
            nearest = d.argmin(dim=-1)  # [K, M]
            return self.coin_positions[nearest]
        if mode == "tag":
            targets = torch.empty_like(pos)
            # Pursuer targets nearest alive runner
            p_pos = pos[:, 0:1, :]
            r_pos = pos[:, 1:, :]
            d_pr = torch.linalg.vector_norm(r_pos - p_pos, dim=-1)
            d_pr = d_pr.masked_fill(~self.agent_alive[:, 1:], 1e6)
            nearest_r = d_pr.argmin(dim=-1)
            idx_k = torch.arange(self.k, device=self.device)
            targets[:, 0] = r_pos[idx_k, nearest_r]
            # Runners target goal
            targets[:, 1:] = self.goal_pos.view(1, 1, 3)
            return targets
        # coop_switch: unactivated switch until all switches active, else goal
        s_pos = self.switch_positions.view(1, 1, self.num_switches, 3)
        d_sw = torch.linalg.vector_norm(pos.unsqueeze(2) - s_pos, dim=-1)
        d_sw = d_sw.masked_fill(self.switches_active.unsqueeze(1), 1e6)
        nearest_sw = d_sw.argmin(dim=-1)
        sw_targets = self.switch_positions[nearest_sw]
        goal_targets = self.goal_pos.view(1, 1, 3).expand(self.k, self.m, 3)
        return torch.where(self.goal_unlocked.view(self.k, 1, 1), goal_targets, sw_targets)

    def _build_views(self, raw_obs: torch.Tensor, rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = raw_obs.reshape(self.k, self.m, 64)
        ray_v = rays.reshape(self.k, self.m, len(MARL_RAYS))
        pos = raw[..., :3] * 50.0
        vel = raw[..., 3:6] * 20.0
        tgt = self._target_points(pos)
        tgt_delta = (tgt - pos) / 50.0
        tgt_dist = torch.linalg.vector_norm(tgt - pos, dim=-1, keepdim=True) / 50.0
        goal_delta = (self.goal_pos.view(1, 1, 3) - pos) / 50.0
        goal_dist = torch.linalg.vector_norm(self.goal_pos.view(1, 1, 3) - pos, dim=-1, keepdim=True) / 50.0

        step_frac = (self.arena_step.float() / float(self.cfg.max_steps)).view(self.k, 1, 1).expand(self.k, self.m, 1)
        role_pursuer = torch.zeros((self.k, self.m, 1), dtype=torch.float32, device=self.device)
        if self.cfg.mode == "tag":
            role_pursuer[:, 0, 0] = 1.0
        alive_f = self.agent_alive.float().unsqueeze(-1)
        unlocked_f = self.goal_unlocked.float().view(self.k, 1, 1).expand(self.k, self.m, 1)
        score_f = (self.agent_scores / 10.0).unsqueeze(-1)

        self_extra = torch.cat(
            (step_frac, role_pursuer, alive_f, unlocked_f, score_f, tgt_delta, tgt_dist, goal_delta, goal_dist),
            dim=-1,
        )

        # Pairwise other-agent features [K, M, M, 10] sorted by distance to self
        dx = (pos.unsqueeze(1) - pos.unsqueeze(2)) / 50.0  # [K, self, other, 3]
        dv = (vel.unsqueeze(1) - vel.unsqueeze(2)) / 20.0
        dist = torch.linalg.vector_norm(dx, dim=-1, keepdim=True)
        other_role = role_pursuer.unsqueeze(1).expand(self.k, self.m, self.m, 1)
        other_alive = alive_f.unsqueeze(1).expand(self.k, self.m, self.m, 1)
        score_diff = (score_f.unsqueeze(1) - score_f.unsqueeze(2))
        pair_feats = torch.cat((dx, dv, dist, other_role, other_alive, score_diff), dim=-1)

        # Exclude self and sort others by distance ascending
        eye = torch.eye(self.m, dtype=torch.bool, device=self.device).unsqueeze(0).unsqueeze(-1)
        sort_dist = torch.linalg.vector_norm(pos.unsqueeze(1) - pos.unsqueeze(2), dim=-1)
        sort_dist = sort_dist.masked_fill(eye.squeeze(-1), 1e9)
        order = sort_dist.argsort(dim=-1)[..., : self.m - 1]  # [K, M, M-1]
        gather_idx = order.unsqueeze(-1).expand(-1, -1, -1, self.OTHER_FEAT_DIM)
        others_flat = torch.gather(pair_feats, dim=2, index=gather_idx).reshape(
            self.k, self.m, (self.m - 1) * self.OTHER_FEAT_DIM
        )

        local_obs = torch.cat((raw, ray_v, self_extra, others_flat, self.agent_id_onehot), dim=-1)

        # Global centralized state [K, D_global]
        per_agent = torch.cat(
            (
                raw[..., :6],
                raw[..., 12:14],
                goal_delta,
                goal_dist,
                role_pursuer,
                alive_f,
                score_f,
                (self.best_goal_dist / 50.0).unsqueeze(-1),
            ),
            dim=-1,
        ).reshape(self.k, self.m * self.per_agent_global_dim)
        coins_left_frac = self.coins_remaining.float().mean(dim=-1, keepdim=True)
        switches_frac = self.switches_active.float().mean(dim=-1, keepdim=True)
        summary = torch.cat(
            (
                step_frac[:, 0, :],
                unlocked_f[:, 0, :],
                coins_left_frac,
                switches_frac,
                self.agent_alive.float().mean(dim=-1, keepdim=True),
                self.agent_scores.max(dim=-1, keepdim=True).values / 10.0,
                self.agent_scores.mean(dim=-1, keepdim=True) / 10.0,
                raw[:, :, 13].mean(dim=-1, keepdim=True),
                goal_dist.min(dim=1).values,
                goal_dist.max(dim=1).values,
            ),
            dim=-1,
        )
        global_state = torch.cat((per_agent, summary), dim=-1)
        return local_obs, global_state

    def step(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Step all `K x M` slots in one vectorized call and compute MARL rewards/dones."""
        self._step_counter += 1
        act_t = torch.as_tensor(actions, device=self.device)
        if act_t.ndim == 2 and act_t.shape == (self.k, self.m):
            flat_idx = act_t.reshape(-1).long()
            first = self.first_table.index_select(0, flat_idx)
            held = self.held_table.index_select(0, flat_idx)
        elif act_t.ndim == 3 and act_t.shape == (self.k, self.m, 4):
            first = decode_controls(act_t.reshape(-1, 4).long(), "factorized", control_width=5)
            held = controls_to_held(first)
        elif act_t.ndim == 3 and act_t.shape[:2] == (self.k, self.m) and act_t.shape[2] in (5, 8):
            first = act_t[..., :5].reshape(-1, 5).float()
            held = controls_to_held(first)
        else:
            raise ValueError(
                f"actions must have shape ({self.k}, {self.m}), ({self.k}, {self.m}, 4), or ({self.k}, {self.m}, 5)"
            )

        seed_base = self.cfg.seed + self._step_counter * self.total_slots
        if self._is_gpu:
            nxt, _, term, trunc, success, reached = self._env.step_autoreset(
                first, held, self.cfg.step_repeat, seed_base
            )
            if self.cfg.body_collision:
                self._env.collide_groups(
                    self.m, self.cfg.collision_radius, self.cfg.collision_restitution
                )
                nxt = self._env.observations
            pre_raw = torch.where((term | trunc).unsqueeze(-1), reached, nxt)
            term_km = term.reshape(self.k, self.m)
            trunc_km = trunc.reshape(self.k, self.m)
            native_win_km = (success & term & ~trunc).reshape(self.k, self.m)
            # Capture rays on pre-reset kinematics if any non-terminal step stayed alive
            rays = self._sense_rays_tensor()
        else:
            # Capture pre-reset success/obs cleanly by stepping via step_repeat then reset_done
            nxt_np, _, term_np, trunc_np, _ = self._env.step_repeat(
                first.cpu().numpy(), held.cpu().numpy(), self.cfg.step_repeat
            )
            if self.cfg.body_collision:
                self._env.collide_groups(
                    self.m, self.cfg.collision_radius, self.cfg.collision_restitution
                )
                nxt_np = self._env.observations
            pre_raw = torch.from_numpy(nxt_np.copy())
            term_km = torch.from_numpy(term_np).reshape(self.k, self.m)
            trunc_km = torch.from_numpy(trunc_np).reshape(self.k, self.m)
            native_win_flat = np.zeros(self.total_slots, dtype=bool)
            for idx in np.flatnonzero(term_np & ~trunc_np):
                native_win_flat[idx] = bool(self._env.state(int(idx)).get("success", False))
            native_win_km = torch.from_numpy(native_win_flat).reshape(self.k, self.m)
            rays = self._sense_rays_tensor()
            done_any = term_np | trunc_np
            if done_any.any():
                self._env.reset_done(done_any, seed=seed_base)

        self.arena_step += 1
        pos = pre_raw.reshape(self.k, self.m, 64)[..., :3] * 50.0
        grounded = pre_raw.reshape(self.k, self.m, 64)[..., 12] > 0.5
        goal_dist = torch.linalg.vector_norm(pos - self.goal_pos.view(1, 1, 3), dim=-1)
        died = term_km & ~native_win_km

        rewards = torch.zeros((self.k, self.m), dtype=torch.float32, device=self.device)
        arena_term = torch.zeros(self.k, dtype=torch.bool, device=self.device)
        arena_trunc = self.arena_step >= self.cfg.max_steps
        winners = torch.zeros((self.k, self.m), dtype=torch.bool, device=self.device)

        mode = self.cfg.mode
        if mode == "race":
            gain = torch.where(grounded & ~died, (self.best_goal_dist - goal_dist).clamp(0.0, 2.0), 0.0)
            self.best_goal_dist = torch.where(died, torch.linalg.vector_norm(self.start_pos - self.goal_pos), torch.minimum(self.best_goal_dist, goal_dist))
            reached_goal = native_win_km | ((goal_dist <= self.cfg.goal_radius) & ~died)
            any_win = reached_goal.any(dim=-1)
            rewards = 0.08 * gain - 2.0 * died.float() + 20.0 * reached_goal.float()
            # Tie/first winner tracking
            self.agent_scores += reached_goal.float()
            winners = reached_goal
            arena_term = any_win

        elif mode == "coin_hoard":
            # Distance from each agent to each coin [K, M, C]
            c_pos = self.coin_positions.view(1, 1, self.num_coins, 3)
            d_mc = torch.linalg.vector_norm(pos.unsqueeze(2) - c_pos, dim=-1)
            d_mc = d_mc.masked_fill(died.unsqueeze(-1), 1e6)
            within = (d_mc <= self.cfg.coin_radius) & self.coins_remaining.unsqueeze(1)
            # Nearest claimant wins each claimed coin
            min_dist, best_agent = d_mc.min(dim=1)  # [K, C]
            claimed = (min_dist <= self.cfg.coin_radius) & self.coins_remaining
            for c_idx in range(self.num_coins):
                c_mask = claimed[:, c_idx]
                if c_mask.any():
                    k_ids = c_mask.nonzero(as_tuple=False).squeeze(-1)
                    a_ids = best_agent[k_ids, c_idx]
                    rewards[k_ids, a_ids] += 5.0
                    self.agent_scores[k_ids, a_ids] += 1.0
                    self.coins_remaining[k_ids, c_idx] = False
            # Small proximity shaping toward nearest remaining coin
            d_rem = d_mc.masked_fill(~self.coins_remaining.unsqueeze(1), 50.0).min(dim=-1).values
            rewards += 0.01 * torch.exp(-0.2 * d_rem) - 2.0 * died.float()
            all_claimed = ~self.coins_remaining.any(dim=-1)
            arena_term = all_claimed
            ended_coin = arena_term | arena_trunc
            if ended_coin.any():
                max_scores = self.agent_scores.max(dim=-1, keepdim=True).values
                top = (self.agent_scores == max_scores) & (max_scores > 0)
                rewards[ended_coin] += 10.0 * top[ended_coin].float()
                winners[ended_coin] = top[ended_coin]

        elif mode == "tag":
            p_pos = pos[:, 0:1, :]
            r_pos = pos[:, 1:, :]
            d_pr = torch.linalg.vector_norm(r_pos - p_pos, dim=-1)  # [K, M-1]
            # Pursuer approach shaping
            alive_runners = self.agent_alive[:, 1:]
            min_d_pr = d_pr.masked_fill(~alive_runners, 100.0).min(dim=-1).values
            gain_p = (self.best_pursuer_dist - min_d_pr).clamp(-0.5, 1.5)
            self.best_pursuer_dist = min_d_pr
            rewards[:, 0] += 0.08 * gain_p - 2.0 * died[:, 0].float()

            # Runner evasion & survival reward
            rewards[:, 1:] += 0.02 * alive_runners.float() + 0.01 * (goal_dist[:, 1:] < self.best_goal_dist[:, 1:]).float()
            self.best_goal_dist[:, 1:] = torch.minimum(self.best_goal_dist[:, 1:], goal_dist[:, 1:])

            can_tag = (self.arena_step > self.cfg.tag_grace_steps).unsqueeze(-1) & (~died[:, 0:1])
            tagged = can_tag & alive_runners & (d_pr <= self.cfg.tag_radius)
            if tagged.any():
                rewards[:, 0] += 15.0 * tagged.float().sum(dim=-1)
                rewards[:, 1:] -= 15.0 * tagged.float()
                self.agent_scores[:, 0] += tagged.float().sum(dim=-1)
                self.agent_alive[:, 1:] &= ~tagged

            runner_fell = died[:, 1:] & self.agent_alive[:, 1:]
            if runner_fell.any():
                rewards[:, 1:] -= 5.0 * runner_fell.float()
                self.agent_alive[:, 1:] &= ~runner_fell

            runner_goal = ((goal_dist[:, 1:] <= self.cfg.goal_radius) | native_win_km[:, 1:]) & self.agent_alive[:, 1:]
            if runner_goal.any():
                rewards[:, 1:] += 15.0 * runner_goal.float()
                rewards[:, 0] -= 10.0 * runner_goal.any(dim=-1).float()
                self.agent_scores[:, 1:] += runner_goal.float() * 2.0

            all_runners_out = ~self.agent_alive[:, 1:].any(dim=-1)
            arena_term = all_runners_out | runner_goal.any(dim=-1)
            winners[:, 0] = all_runners_out
            winners[:, 1:] = runner_goal

        elif mode == "coop_switch":
            s_pos = self.switch_positions.view(1, 1, self.num_switches, 3)
            d_ms = torch.linalg.vector_norm(pos.unsqueeze(2) - s_pos, dim=-1)
            hit_sw = ((d_ms <= self.cfg.switch_radius) & ~died.unsqueeze(-1)).any(dim=1)  # [K, S]
            newly_sw = hit_sw & ~self.switches_active
            if newly_sw.any():
                self.switches_active |= newly_sw
                rewards += 3.0 * newly_sw.float().sum(dim=-1, keepdim=True)
            all_sw = self.switches_active.all(dim=-1)
            newly_unlocked = all_sw & ~self.goal_unlocked
            if newly_unlocked.any():
                self.goal_unlocked |= newly_unlocked
                rewards += 5.0 * newly_unlocked.float().unsqueeze(-1)
            team_goal = self.goal_unlocked & ((goal_dist <= self.cfg.goal_radius) | native_win_km).any(dim=-1)
            if team_goal.any():
                rewards += 20.0 * team_goal.float().unsqueeze(-1)
                self.agent_scores[team_goal] += 1.0
                winners[team_goal] = True
            # Cooperative shaping: before unlock reward approaching closest unactivated switch, after unlock reward goal
            sw_min = d_ms.masked_fill(self.switches_active.unsqueeze(1), 50.0).min(dim=-1).values
            rewards += torch.where(
                self.goal_unlocked.unsqueeze(-1),
                0.02 * torch.exp(-0.1 * goal_dist),
                0.02 * torch.exp(-0.15 * sw_min),
            ) - 2.0 * died.float()
            arena_term = team_goal

        arena_done = arena_term | arena_trunc
        next_local_obs, next_global_state = self._build_views(pre_raw, rays)

        if arena_done.any():
            reset_slots = arena_done.unsqueeze(-1).expand(self.k, self.m).reshape(-1)
            if self._is_gpu:
                self._env.reset_done(reset_slots, seed=seed_base + 777)
            else:
                self._env.reset_done(reset_slots.cpu().numpy(), seed=seed_base + 777)
            raw_after = self._raw_obs_tensor()
            rays_after = self._sense_rays_tensor()
            self._reset_arena_state(arena_done, raw_after)
            cur_local_obs, cur_global_state = self._build_views(raw_after, rays_after)
        else:
            cur_local_obs, cur_global_state = next_local_obs, next_global_state

        return {
            "obs": cur_local_obs,
            "global_state": cur_global_state,
            "next_obs": next_local_obs,
            "next_global_state": next_global_state,
            "rewards": rewards,
            "terminated": arena_term,
            "truncated": arena_trunc & ~arena_term,
            "done": arena_done,
            "winners": winners,
            "died": died,
        }

    def close(self) -> None:
        if hasattr(self, "_env") and self._env is not None:
            self._env.close()
            self._env = None
        if getattr(self, "_tmp_obj", None) is not None:
            self._tmp_obj.cleanup()
            self._tmp_obj = None

    def __enter__(self) -> "MarlBatchEnv":
        return self

    def __exit__(self, *_):
        self.close()


class _MarlBasePolicy(nn.Module):
    """Shared normalization and sampling utilities for IPPO / MAPPO / CommMAPPO."""

    def __init__(
        self,
        local_dim: int,
        global_dim: int,
        num_agents: int,
        num_actions: int,
        action_head: MarlActionHead = "flat",
    ):
        super().__init__()
        if action_head not in ("flat", "factorized"):
            raise ValueError(f"Unsupported MARL action_head {action_head!r}")
        self.local_dim = int(local_dim)
        self.global_dim = int(global_dim)
        self.num_agents = int(num_agents)
        self.num_actions = int(num_actions)
        self.action_head: MarlActionHead = action_head
        self.register_buffer("obs_mean", torch.zeros(local_dim))
        self.register_buffer("obs_var", torch.ones(local_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.register_buffer("g_mean", torch.zeros(global_dim))
        self.register_buffer("g_var", torch.ones(global_dim))
        self.register_buffer("g_count", torch.tensor(1e-4))

    def _build_actor_head(self, in_dim: int) -> None:
        if self.action_head == "flat":
            self.policy_head = _ortho(nn.Linear(in_dim, self.num_actions), gain=0.01)
        else:
            self.dir_head = _ortho(nn.Linear(in_dim, 9), gain=0.01)
            self.jump_head = _ortho(nn.Linear(in_dim, 2), gain=0.01)
            self.crouch_head = _ortho(nn.Linear(in_dim, 2), gain=0.01)
            self.spin_head = _ortho(nn.Linear(in_dim, 2), gain=0.01)

    def _logits_from_latent(self, h: torch.Tensor):
        if self.action_head == "flat":
            return self.policy_head(h)
        return (self.dir_head(h), self.jump_head(h), self.crouch_head(h), self.spin_head(h))

    @torch.no_grad()
    def update_stats(self, local_obs: torch.Tensor, global_state: torch.Tensor) -> None:
        flat_o = local_obs.reshape(-1, self.local_dim).float()
        if flat_o.numel():
            bm, bv, n = flat_o.mean(0), flat_o.var(0, unbiased=False), flat_o.shape[0]
            delta, total = bm - self.obs_mean, self.obs_count + n
            self.obs_mean.add_(delta * n / total)
            self.obs_var.copy_((self.obs_var * self.obs_count + bv * n + delta.pow(2) * self.obs_count * n / total) / total)
            self.obs_count.copy_(total)
        flat_g = global_state.reshape(-1, self.global_dim).float()
        if flat_g.numel():
            bm, bv, n = flat_g.mean(0), flat_g.var(0, unbiased=False), flat_g.shape[0]
            delta, total = bm - self.g_mean, self.g_count + n
            self.g_mean.add_(delta * n / total)
            self.g_var.copy_((self.g_var * self.g_count + bv * n + delta.pow(2) * self.g_count * n / total) / total)
            self.g_count.copy_(total)

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs.float() - self.obs_mean) / (self.obs_var + 1e-6).sqrt()).clamp(-10.0, 10.0)

    def _norm_global(self, g: torch.Tensor) -> torch.Tensor:
        return ((g.float() - self.g_mean) / (self.g_var + 1e-6).sqrt()).clamp(-10.0, 10.0)

    @staticmethod
    def _sample(logits: torch.Tensor, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lp = F.log_softmax(logits.float(), dim=-1)
        probs = lp.exp()
        ent = -(probs * lp).sum(dim=-1)
        if deterministic:
            act = lp.argmax(dim=-1)
        else:
            gumbel = -torch.empty_like(lp).exponential_().clamp_min(1e-20).log()
            act = (lp + gumbel).argmax(dim=-1)
        chosen_lp = lp.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        return act, chosen_lp, ent

    def act(
        self, local_obs: torch.Tensor, global_state: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(local_obs, global_state)
        if self.action_head == "flat":
            act, logp, _ = self._sample(logits, deterministic)
            return act, logp, values
        d_a, d_lp, _ = self._sample(logits[0], deterministic)
        j_a, j_lp, _ = self._sample(logits[1], deterministic)
        c_a, c_lp, _ = self._sample(logits[2], deterministic)
        s_a, s_lp, _ = self._sample(logits[3], deterministic)
        return torch.stack((d_a, j_a, c_a, s_a), dim=-1), d_lp + j_lp + c_lp + s_lp, values

    def evaluate_actions(
        self, local_obs: torch.Tensor, global_state: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.forward(local_obs, global_state)
        if self.action_head == "flat":
            lp = F.log_softmax(logits.float(), dim=-1)
            probs = lp.exp()
            ent = -(probs * lp).sum(dim=-1)
            chosen_lp = lp.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
            return chosen_lp, ent, values
        total_lp = None
        total_ent = None
        for head_i in range(4):
            lp = F.log_softmax(logits[head_i].float(), dim=-1)
            probs = lp.exp()
            ent = -(probs * lp).sum(dim=-1)
            c_lp = lp.gather(-1, actions[..., head_i].long().unsqueeze(-1)).squeeze(-1)
            total_lp = c_lp if total_lp is None else (total_lp + c_lp)
            total_ent = ent if total_ent is None else (total_ent + ent)
        return total_lp, total_ent, values


class IPPOPolicy(_MarlBasePolicy):
    """Independent PPO: actor and critic both see only local observations o_i."""

    algo = "ippo"

    def __init__(
        self,
        local_dim: int,
        global_dim: int,
        num_agents: int,
        num_actions: int,
        hidden: int = 192,
        action_head: MarlActionHead = "flat",
    ):
        super().__init__(local_dim, global_dim, num_agents, num_actions, action_head=action_head)
        self.actor_net = nn.Sequential(
            _ortho(nn.Linear(local_dim, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)), nn.Tanh(),
        )
        self._build_actor_head(hidden)
        self.critic_net = nn.Sequential(
            _ortho(nn.Linear(local_dim, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), gain=1.0),
        )

    def forward(self, local_obs: torch.Tensor, global_state: torch.Tensor):
        x = self._norm_obs(local_obs)
        logits = self._logits_from_latent(self.actor_net(x))
        values = self.critic_net(x).squeeze(-1)
        return logits, values


class MAPPOPolicy(_MarlBasePolicy):
    """CTDE MAPPO: decentralized actor pi(a_i | o_i) + centralized critic V(s_global, id_i)."""

    algo = "mappo"

    def __init__(
        self,
        local_dim: int,
        global_dim: int,
        num_agents: int,
        num_actions: int,
        hidden: int = 192,
        action_head: MarlActionHead = "flat",
    ):
        super().__init__(local_dim, global_dim, num_agents, num_actions, action_head=action_head)
        self.actor_net = nn.Sequential(
            _ortho(nn.Linear(local_dim, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)), nn.Tanh(),
        )
        self._build_actor_head(hidden)
        self.critic_net = nn.Sequential(
            _ortho(nn.Linear(global_dim + num_agents, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)), nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), gain=1.0),
        )

    def _critic_input(self, local_obs: torch.Tensor, global_state: torch.Tensor) -> torch.Tensor:
        k, m = local_obs.shape[:2]
        g = self._norm_global(global_state).unsqueeze(1).expand(k, m, self.global_dim)
        ids = torch.eye(m, dtype=torch.float32, device=local_obs.device).unsqueeze(0).expand(k, m, m)
        return torch.cat((g, ids), dim=-1)

    def forward(self, local_obs: torch.Tensor, global_state: torch.Tensor):
        x = self._norm_obs(local_obs)
        logits = self._logits_from_latent(self.actor_net(x))
        values = self.critic_net(self._critic_input(local_obs, global_state)).squeeze(-1)
        return logits, values


class CommMAPPOPolicy(MAPPOPolicy):
    """CTDE + permutation-invariant mean-field message passing across agents in the arena."""

    algo = "comm_mappo"

    def __init__(
        self,
        local_dim: int,
        global_dim: int,
        num_agents: int,
        num_actions: int,
        hidden: int = 192,
        msg_dim: int = 48,
        action_head: MarlActionHead = "flat",
    ):
        super().__init__(local_dim, global_dim, num_agents, num_actions, hidden=hidden, action_head=action_head)
        self.msg_encoder = nn.Sequential(
            _ortho(nn.Linear(hidden, msg_dim)), nn.Tanh(),
        )
        self._build_actor_head(hidden + msg_dim)

    def forward(self, local_obs: torch.Tensor, global_state: torch.Tensor):
        # local_obs: [K, M, D_local]
        x = self._norm_obs(local_obs)
        h = self.actor_net(x)
        msgs = self.msg_encoder(h)  # [K, M, msg_dim]
        sum_msgs = msgs.sum(dim=1, keepdim=True)
        other_mean = (sum_msgs - msgs) / float(max(self.num_agents - 1, 1))
        logits = self._logits_from_latent(torch.cat((h, other_mean), dim=-1))
        values = self.critic_net(self._critic_input(local_obs, global_state)).squeeze(-1)
        return logits, values


def make_marl_policy(
    algo: MarlAlgo,
    local_dim: int,
    global_dim: int,
    num_agents: int,
    num_actions: int,
    hidden: int = 192,
    action_head: MarlActionHead = "flat",
) -> _MarlBasePolicy:
    if algo == "ippo":
        return IPPOPolicy(local_dim, global_dim, num_agents, num_actions, hidden=hidden, action_head=action_head)
    if algo == "mappo":
        return MAPPOPolicy(local_dim, global_dim, num_agents, num_actions, hidden=hidden, action_head=action_head)
    if algo == "comm_mappo":
        return CommMAPPOPolicy(local_dim, global_dim, num_agents, num_actions, hidden=hidden, action_head=action_head)
    raise ValueError(f"Unknown MARL algo {algo!r}")


@torch.no_grad()
def evaluate_marl_tournament(
    env_cfg: MarlConfig,
    policies: dict[str, _MarlBasePolicy | None],
    *,
    matches_per_pair: int = 32,
    seed: int = 1000,
    deterministic: bool = True,
) -> dict[str, object]:
    """Run pairwise head-to-head matches across named policies inside the same arenas.

    In each arena (`num_agents` = M), half of the slots (even indices) run `agent_a`
    and odd indices run `agent_b`; half of the episodes swap slot assignments to eliminate
    spawn-slot bias. A policy value of `None` plays uniform random actions.
    """
    names = list(policies.keys())
    if len(names) < 2:
        raise ValueError("Tournament needs at least two named policies")

    match_cfg = MarlConfig(
        level=env_cfg.level,
        variant=env_cfg.variant,
        mode=env_cfg.mode,
        num_arenas=min(env_cfg.num_arenas, max(8, matches_per_pair)),
        num_agents=env_cfg.num_agents,
        max_steps=env_cfg.max_steps,
        step_repeat=env_cfg.step_repeat,
        action_preset=env_cfg.action_preset,
        action_head=env_cfg.action_head,
        body_collision=env_cfg.body_collision,
        collision_radius=env_cfg.collision_radius,
        collision_restitution=env_cfg.collision_restitution,
        characters=env_cfg.characters,
        spawn_override=env_cfg.spawn_override,
        use_gpu=env_cfg.use_gpu,
        seed=seed,
    )
    match_records = []
    with MarlBatchEnv(match_cfg) as env:
        k, m = env.k, env.m
        device = env.device
        for p in policies.values():
            if p is not None:
                p.to(device).eval()

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                pa, pb = policies[na], policies[nb]
                wins_a = 0
                wins_b = 0
                draws = 0
                tot_episodes = 0

                # Two balanced halves (normal slot assignment and swapped slot assignment)
                for half, swap in enumerate((False, True)):
                    needed = matches_per_pair // 2 + (matches_per_pair % 2 if half == 0 else 0)
                    obs, g_state = env.reset(seed + i * 100 + j * 10 + half)
                    even_mask = (torch.arange(m, device=device) % 2 == 0)
                    slot_is_a = ~even_mask if swap else even_mask
                    completed = 0

                    while completed < needed:
                        acts_ctrl = torch.zeros((k, m, 5), dtype=torch.float32, device=device)
                        for slot_group, pol in ((slot_is_a, pa), (~slot_is_a, pb)):
                            if pol is None:
                                r_idx = torch.randint(
                                    0, env.num_actions, (k, int(slot_group.sum().item())), device=device
                                )
                                acts_ctrl[:, slot_group] = env.first_table[r_idx]
                            else:
                                a_all, _, _ = pol.act(obs, g_state, deterministic=deterministic)
                                if pol.action_head == "factorized":
                                    ctrl_all = decode_controls(
                                        a_all.reshape(-1, 4), "factorized", control_width=5
                                    ).reshape(k, m, 5)
                                else:
                                    ctrl_all = env.first_table[a_all]
                                acts_ctrl[:, slot_group] = ctrl_all[:, slot_group]
                        out = env.step(acts_ctrl)
                        obs, g_state = out["obs"], out["global_state"]
                        done_idx = out["done"].nonzero(as_tuple=False).squeeze(-1)
                        for idx in done_idx.tolist():
                            if completed >= needed:
                                break
                            w = out["winners"][idx]
                            a_won = bool(w[slot_is_a].any().item())
                            b_won = bool(w[~slot_is_a].any().item())
                            if a_won and not b_won:
                                wins_a += 1
                            elif b_won and not a_won:
                                wins_b += 1
                            else:
                                draws += 1
                            completed += 1
                            tot_episodes += 1

                match_records.append(
                    {
                        "agent_a": na,
                        "agent_b": nb,
                        "wins_a": wins_a,
                        "wins_b": wins_b,
                        "draws": draws,
                        "total": tot_episodes,
                    }
                )

    elos = bradley_terry_elo(names, match_records)
    matrix = payoff_matrix_summary(names, match_records)
    return {
        "mode": env_cfg.mode,
        "level": env_cfg.level.name,
        "matches_per_pair": matches_per_pair,
        "bradley_terry_elo": elos,
        "matches": match_records,
        "payoff_matrix": matrix,
    }
