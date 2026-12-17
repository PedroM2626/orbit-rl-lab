"""GPU-native Go-Explore archive and reverse curriculum for accelerated PPO.

All environment state snapshots live in GPU memory via ``GpuBatchEnv.snapshot``
and are restored in a single batched launch via ``GpuBatchEnv.restore_many``.
Spawn-only episodes are always tracked separately so spawn success rates are
never conflated with frontier or reverse-curriculum rollouts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch

from mario_rl.wrappers import action_table


@dataclass
class _Cell:
    key: tuple[int, int, int]
    snapshot: object
    distance: float
    progress_score: float
    visits: int = 0


class GpuExplorationArchive:
    """Device-resident Go-Explore cell archive coupled directly to ``GpuBatchEnv``."""

    def __init__(
        self,
        env,
        goal: torch.Tensor,
        *,
        cell_m: float = 2.5,
        max_cells: int = 256,
        reset_prob: float = 0.5,
        max_captures_per_call: int = 4,
        seed: int = 0,
    ):
        if cell_m <= 0.0 or max_cells < 1 or not (0.0 <= reset_prob <= 1.0):
            raise ValueError("invalid GpuExplorationArchive parameters")
        self.env = env
        self.goal = goal.detach().to(device=env.device, dtype=torch.float32)
        self.cell_m = float(cell_m)
        self.max_cells = int(max_cells)
        self.reset_prob = float(reset_prob)
        self.max_captures_per_call = int(max_captures_per_call)
        self.rng = random.Random(seed)
        self.cells: dict[tuple[int, int, int], _Cell] = {}
        self.from_frontier = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.total_restores = 0
        self.best_distance = float("inf")

    @torch.no_grad()
    def observe(self, obs: torch.Tensor, alive_mask: torch.Tensor | None = None) -> int:
        """Scan GPU observations and snapshot promising new frontier cells."""
        pos = obs[:, :3] * 50.0
        dist = torch.linalg.vector_norm(pos - self.goal, dim=1)
        grounded = obs[:, 12] > 0.5
        if alive_mask is not None:
            eligible = grounded & alive_mask
        else:
            eligible = grounded
        if not eligible.any().item():
            return 0

        # Prioritize closest grounded states to the goal for compact host inspection.
        score = torch.where(eligible, dist, torch.full_like(dist, 1e9))
        k = min(64, obs.shape[0])
        top_vals, top_idx = torch.topk(score, k=k, largest=False)
        valid = top_vals < 1e8
        if not valid.any().item():
            return 0
        cand_idx = top_idx[valid]
        cand_dist = top_vals[valid]
        cand_cells = torch.floor(pos[cand_idx] / self.cell_m).to(torch.int32)
        cand_progress = obs[cand_idx, 14] + obs[cand_idx, 15] * 4.0 + obs[cand_idx, 16] * 10.0

        idx_list = cand_idx.cpu().tolist()
        dist_list = cand_dist.cpu().tolist()
        cell_list = [tuple(c) for c in cand_cells.cpu().tolist()]
        prog_list = cand_progress.cpu().tolist()

        captured = 0
        for env_i, d, key, prog in zip(idx_list, dist_list, cell_list, prog_list):
            if d < self.best_distance:
                self.best_distance = float(d)
            existing = self.cells.get(key)
            if existing is not None:
                if prog <= existing.progress_score and d >= existing.distance - 0.5:
                    continue
                snap = self.env.snapshot(env_i)
                existing.snapshot.close()
                existing.snapshot = snap
                existing.distance = float(d)
                existing.progress_score = float(prog)
                captured += 1
            else:
                snap = self.env.snapshot(env_i)
                self.cells[key] = _Cell(
                    key=key,
                    snapshot=snap,
                    distance=float(d),
                    progress_score=float(prog),
                )
                captured += 1
                self._evict_if_needed()
            if captured >= self.max_captures_per_call:
                break
        return captured

    def _evict_if_needed(self):
        while len(self.cells) > self.max_cells:
            worst_key = max(
                self.cells,
                key=lambda k: (self.cells[k].distance - 5.0 * self.cells[k].progress_score, self.cells[k].visits),
            )
            victim = self.cells.pop(worst_key)
            victim.snapshot.close()

    def _sample_cell(self) -> _Cell:
        items = list(self.cells.values())
        weights = [
            (1.0 + c.progress_score) / (((c.visits + 1) ** 0.5) * (c.distance + 1.0))
            for c in items
        ]
        chosen = self.rng.choices(items, weights=weights, k=1)[0]
        chosen.visits += 1
        return chosen

    @torch.no_grad()
    def restore_done(self, done_mask: torch.Tensor) -> int:
        """Restore a fraction of newly reset slots to frontier GPU snapshots."""
        if not done_mask.any().item():
            return 0
        done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1).cpu().tolist()
        self.from_frontier[done_mask] = False
        if not self.cells or self.reset_prob <= 0.0:
            return 0
        mapping = {}
        restored_ids = []
        for idx in done_ids:
            if self.rng.random() < self.reset_prob:
                cell = self._sample_cell()
                mapping[int(idx)] = cell.snapshot
                restored_ids.append(int(idx))
        if not mapping:
            return 0
        self.env.restore_many(mapping)
        self.from_frontier[torch.as_tensor(restored_ids, device=self.env.device, dtype=torch.long)] = True
        self.total_restores += len(mapping)
        return len(mapping)

    def metrics(self) -> dict:
        return {
            "archive_cells": len(self.cells),
            "archive_best_dist_m": round(self.best_distance, 3) if self.best_distance < 1e9 else None,
            "frontier_restores": self.total_restores,
        }

    def close(self):
        for cell in self.cells.values():
            cell.snapshot.close()
        self.cells.clear()


class GpuReverseCurriculum:
    """Reverse curriculum on GPU anchored by a ``mario-rl explore`` route JSON.

    Replays the explore route once on slot 0 of ``GpuBatchEnv`` to capture ``K``
    device-resident ``GpuSnapshot`` anchors from spawn (index 0) to near the
    goal (index ``K - 1``). Training starts at ``stage = K - 1`` and backs up
    toward ``stage = 0`` (pure spawn) whenever anchor success rate reaches
    ``advance_rate``.
    """

    def __init__(
        self,
        env,
        route_path: str | Path,
        goal: torch.Tensor,
        *,
        num_anchors: int = 16,
        reset_prob: float = 0.6,
        advance_rate: float = 0.45,
        min_stage_episodes: int = 16,
        window_size: int = 128,
        seed: int = 0,
    ):
        if num_anchors < 2 or not (0.0 <= reset_prob <= 1.0):
            raise ValueError("invalid GpuReverseCurriculum parameters")
        self.env = env
        self.route_path = Path(route_path)
        self.goal = goal.detach().to(device=env.device, dtype=torch.float32)
        self.reset_prob = float(reset_prob)
        self.advance_rate = float(advance_rate)
        self.min_stage_episodes = int(min_stage_episodes)
        self.window_size = max(int(window_size), self.min_stage_episodes)
        self.rng = random.Random(seed)
        self.anchors: list[object] = []
        self.anchor_steps: list[int] = []
        self.anchor_distances: list[float] = []
        self.total_route_steps: int = 0
        self.from_anchor = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.stage_episodes = 0
        self.stage_successes = 0
        self._win_window: deque[int] = deque(maxlen=self.window_size)
        self.spawn_episodes = 0
        self.spawn_successes = 0
        self.total_restores = 0

        self._build_anchors(num_anchors)
        self.stage = max(0, len(self.anchors) - 1)

    @torch.no_grad()
    def _build_anchors(self, num_anchors: int):
        payload = json.loads(self.route_path.read_text(encoding="utf-8"))
        root_seed = int(payload.get("root_seed", payload.get("seed", 0)))
        if "controls" in payload and "actions" not in payload:
            raw_controls = torch.as_tensor(payload["controls"], dtype=torch.float32, device=self.env.device)
            total_steps = int(raw_controls.shape[0])
            action_width = int(raw_controls.shape[1])
            indices = None
            table = None
        else:
            preset = payload["action_preset"]
            indices = payload["actions"]
            table = torch.as_tensor(action_table(preset), dtype=torch.float32, device=self.env.device)
            raw_controls = None
            total_steps = len(indices)
            action_width = int(table.shape[1])
        self.total_route_steps = total_steps
        if total_steps < 2:
            raise ValueError(f"explore route {self.route_path} has too few actions ({total_steps})")

        # Space anchor step indices from 0 up to ~40 ticks before terminal pickup (or 95% on short routes).
        end_step = max(1, total_steps - 40) if total_steps >= 800 else max(1, int(round((total_steps - 1) * 0.95)))
        targets = sorted({int(round(i * end_step / (num_anchors - 1))) for i in range(num_anchors)})
        target_set = set(targets)

        self.env.reset(root_seed)
        action_buf = torch.zeros((self.env.num_envs, action_width), dtype=torch.float32, device=self.env.device)

        def _capture(step_i: int):
            pos = self.env.observations[0, :3] * 50.0
            dist = float(torch.linalg.vector_norm(pos - self.goal).item())
            self.anchors.append(self.env.snapshot(0))
            self.anchor_steps.append(step_i)
            self.anchor_distances.append(round(dist, 3))

        if 0 in target_set:
            _capture(0)
        for step_i in range(1, total_steps + 1):
            if raw_controls is not None:
                action_buf[0].copy_(raw_controls[step_i - 1])
            else:
                action_buf[0].copy_(table[int(indices[step_i - 1])])
            self.env.step_repeat(action_buf, action_buf, 1)
            if step_i in target_set:
                _capture(step_i)
            if step_i >= end_step or bool(self.env.terminated[0].item()):
                break

        # Reset the batch cleanly for training.
        self.env.reset(root_seed)

    def stage_decision_limit(self, repeat: int = 2) -> int:
        """Per-stage decision timeout proportional to remaining route length from current anchor."""
        if self.stage <= 0 or not self.anchor_steps:
            return 2400
        rem_ticks = max(160, max(self.total_route_steps, self.anchor_steps[-1] + 80) - self.anchor_steps[self.stage])
        return max(96, int(1.6 * rem_ticks / max(1, int(repeat))))

    @torch.no_grad()
    def record_outcomes(self, done_mask: torch.Tensor, win_mask: torch.Tensor):
        if not done_mask.any().item():
            return
        anchor_done = done_mask & self.from_anchor
        spawn_done = done_mask & ~self.from_anchor
        if anchor_done.any().item():
            w_flags = win_mask[anchor_done].cpu().tolist()
            self._win_window.extend(1 if wf else 0 for wf in w_flags)
            self.stage_episodes += len(w_flags)
            self.stage_successes += sum(1 for wf in w_flags if wf)
        self.spawn_episodes += int(spawn_done.sum().item())
        self.spawn_successes += int((win_mask & spawn_done).sum().item())

    @torch.no_grad()
    def restore_done(self, done_mask: torch.Tensor) -> int:
        if not done_mask.any().item():
            return 0
        done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1).cpu().tolist()
        self.from_anchor[done_mask] = False
        if self.stage <= 0 or self.reset_prob <= 0.0:
            return 0
        mapping = {}
        restored_ids = []
        lo = max(0, self.stage - 1)
        for idx in done_ids:
            if self.rng.random() < self.reset_prob:
                anchor_i = self.stage if (lo == self.stage or self.rng.random() < 0.75) else lo
                mapping[int(idx)] = self.anchors[anchor_i]
                restored_ids.append(int(idx))
        if not mapping:
            return 0
        self.env.restore_many(mapping)
        self.from_anchor[torch.as_tensor(restored_ids, device=self.env.device, dtype=torch.long)] = True
        self.total_restores += len(mapping)
        return len(mapping)

    def advance(self) -> bool:
        """Back up one stage toward spawn when sliding-window anchor success rate exceeds threshold."""
        if self.stage <= 0 or len(self._win_window) < self.min_stage_episodes:
            return False
        rate = sum(self._win_window) / max(1, len(self._win_window))
        if rate >= self.advance_rate:
            self.stage -= 1
            self.stage_episodes = 0
            self.stage_successes = 0
            self._win_window.clear()
            return True
        return False

    def metrics(self) -> dict:
        win_rate = round(sum(self._win_window) / len(self._win_window), 4) if self._win_window else 0.0
        return {
            "curriculum_stage": self.stage,
            "curriculum_stages": len(self.anchors),
            "curriculum_anchor_step": self.anchor_steps[self.stage] if self.anchor_steps else 0,
            "curriculum_anchor_dist_m": self.anchor_distances[self.stage] if self.anchor_distances else None,
            "curriculum_window_win_rate": win_rate,
            "curriculum_window_n": len(self._win_window),
            "curriculum_restores": self.total_restores,
            "spawn_episodes": self.spawn_episodes,
            "spawn_successes": self.spawn_successes,
        }

    def close(self):
        for snap in self.anchors:
            snap.close()
        self.anchors.clear()
