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
import warnings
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
    ``advance_rate``. With ``standing`` an anchor waits for the next moment at which the
    character has been on the ground for that many controls, so none starts in a hopeless fall.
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
        standing: int = 0,
        rehearsal_prob: float = 0.0,
        replay_prob: float = 0.0,
        verify_finish: bool = False,
        cpu_replay: bool = False,
    ):
        """`cpu_replay` replays the route on the CPU side of the same library and uploads
        every anchor to the GPU. Rounding can make a long route found on the CPU leave
        its path on the GPU; the anchors then still cover the whole route."""
        if num_anchors < 2 or not (0.0 <= reset_prob <= 1.0):
            raise ValueError("invalid GpuReverseCurriculum parameters")
        self.env = env
        self.route_path = Path(route_path)
        self.cpu_replay = bool(cpu_replay)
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
        # The anchor every episode began at. Episodes of an easier stage that end after the stage
        # moved back say nothing about the new one and are not counted.
        self.anchor_of = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.stage_episodes = 0
        self.stage_successes = 0
        self._win_window: deque[int] = deque(maxlen=self.window_size)
        self._earlier_window: deque[int] = deque(maxlen=self.window_size)
        self.spawn_episodes = 0
        self.spawn_successes = 0
        self.total_restores = 0
        self.standing = int(standing)
        if not 0 <= rehearsal_prob < 1:
            raise ValueError("rehearsal_prob must be in [0, 1)")
        if not 0 <= replay_prob < 1:
            raise ValueError("replay_prob must be in [0, 1)")
        self.rehearsal_prob = rehearsal_prob
        self.replay_prob = float(replay_prob)
        self.rehearsal_restores = 0
        self.replay_restores = 0
        self.winless_episodes = 0
        self.verify_finish = verify_finish

        try:
            self._build_anchors(num_anchors)
        except Exception:
            self.close()
            raise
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
        cpu = None
        if self.cpu_replay:
            cpu = self.env.cpu_mirror()
            cpu.reset(seed=root_seed)

        def _capture(step_i: int):
            if cpu is not None:
                self.env.upload(0, cpu, 0)
            pos = self.env.observations[0, :3] * 50.0
            if cpu is not None:
                pos = torch.as_tensor(cpu.observations[0, :3] * 50.0, dtype=torch.float32, device=self.env.device)
            dist = float(torch.linalg.vector_norm(pos - self.goal).item())
            self.anchors.append(self.env.snapshot(0))
            self.anchor_steps.append(step_i)
            self.anchor_distances.append(round(dist, 3))

        if 0 in target_set:
            _capture(0)
        waiting, stood = False, 0
        for step_i in range(1, total_steps + 1):
            if raw_controls is not None:
                action_buf[0].copy_(raw_controls[step_i - 1])
            else:
                action_buf[0].copy_(table[int(indices[step_i - 1])])
            if cpu is not None:
                cpu.step(action_buf[:1].cpu().numpy())
                done = bool(cpu.terminated[0]) or bool(cpu.truncated[0])
                if step_i == total_steps or done:
                    if done and not (cpu.terminated[0] and cpu.state(0)["success"]):
                        reason = f"Route {self.route_path} stopped at control {step_i}/{total_steps} on the CPU"
                        if self.verify_finish:
                            raise ValueError(reason)
                        warnings.warn(reason, RuntimeWarning, stacklevel=2)
                    elif self.verify_finish and not done:
                        raise ValueError(f"Route did not reach the goal after {total_steps} controls")
                    break
                if step_i > end_step:
                    continue
                waiting |= step_i in target_set
                if waiting and self.standing:
                    stood = stood + 1 if cpu.observations[0, 12] > 0.5 else 0
                if waiting and (not self.standing or stood >= self.standing):
                    _capture(step_i)
                    waiting, stood = False, 0
                if step_i >= end_step and not self.verify_finish:
                    break
                continue
            if self.verify_finish and step_i == total_steps:
                # Use the native success flag, independent of reward scaling.
                _, _, _, _, success, _ = self.env.step_autoreset(action_buf, action_buf, 1, root_seed)
                if not success[0].item():
                    raise ValueError(f"Route did not reach the goal after {total_steps} controls")
                break
            self.env.step_repeat(action_buf, action_buf, 1)
            if bool(self.env.terminated[0].item()) or bool(self.env.truncated[0].item()):
                reason = f"Route {self.route_path} stopped at control {step_i}/{total_steps} on this GPU build"
                if self.verify_finish:
                    raise ValueError(reason)
                warnings.warn(reason, RuntimeWarning, stacklevel=2)
                break
            if step_i > end_step:
                continue
            waiting |= step_i in target_set
            if waiting and self.standing:
                stood = stood + 1 if self.env.observations[0, 12].item() > 0.5 else 0
            if waiting and (not self.standing or stood >= self.standing):
                _capture(step_i)
                waiting, stood = False, 0
            if step_i >= end_step and not self.verify_finish:
                break

        # Reset the batch cleanly for training.
        self.env.reset(root_seed)

    def stage_decision_limit(self, repeat: int = 2) -> int:
        """Per-stage decision timeout proportional to remaining route length from current anchor."""
        if not self.anchor_steps:
            return 2400
        if self.stage <= 0:
            # Long courses can already exceed 2400 decisions on the discovery run.
            return max(2400, int(1.6 * self.total_route_steps / max(1, int(repeat))))
        rem_ticks = max(160, max(self.total_route_steps, self.anchor_steps[-1] + 80) - self.anchor_steps[self.stage])
        return max(96, int(1.6 * rem_ticks / max(1, int(repeat))))

    @torch.no_grad()
    def record_outcomes(self, done_mask: torch.Tensor, win_mask: torch.Tensor):
        if not done_mask.any().item():
            return
        anchor_done = done_mask & self.from_anchor & (self.anchor_of <= self.stage)
        spawn_done = done_mask & ~self.from_anchor
        if anchor_done.any().item():
            w_flags = win_mask[anchor_done].cpu().tolist()
            if any(w_flags):
                self.winless_episodes = w_flags[::-1].index(True)
            else:
                self.winless_episodes += len(w_flags)
            begun = self.anchor_of[anchor_done].cpu().tolist()
            self._win_window.extend(1 if wf else 0 for wf in w_flags)
            self._earlier_window.extend(int(wf) for wf, anchor in zip(w_flags, begun) if anchor < self.stage)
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
        chosen = []
        lo = max(0, self.stage - 1)
        # Revisit recently mastered terrain after an entire window without a
        # win. record_outcomes excludes these easier anchors from promotion.
        # If even the next three anchors no longer yield wins, gradually
        # include the remaining suffix. A current-stage win narrows it again.
        windows = self.winless_episodes // (4 * self.window_size)
        hi = min(len(self.anchors) - 1, self.stage + 3 * max(1, windows))
        stalled = (self.rehearsal_prob > 0 and hi > self.stage
                   and len(self._win_window) == self.window_size and not any(self._win_window))
        for idx in done_ids:
            if self.rng.random() < self.reset_prob:
                if self.replay_prob > 0 and self.stage < len(self.anchors) - 1 and self.rng.random() < self.replay_prob:
                    # Continuous replay over all already-mastered anchors prevents
                    # catastrophic forgetting across mega-stage boundaries.
                    anchor_i = self.rng.randint(self.stage + 1, len(self.anchors) - 1)
                    self.replay_restores += 1
                elif stalled and self.rng.random() < self.rehearsal_prob:
                    anchor_i = self.rng.randint(self.stage + 1, hi)
                    self.rehearsal_restores += 1
                else:
                    anchor_i = self.stage if (lo == self.stage or self.rng.random() < 0.75) else lo
                mapping[int(idx)] = self.anchors[anchor_i]
                restored_ids.append(int(idx))
                chosen.append(anchor_i)
        if not mapping:
            return 0
        self.env.restore_many(mapping)
        slots = torch.as_tensor(restored_ids, device=self.env.device, dtype=torch.long)
        self.from_anchor[slots] = True
        self.anchor_of[slots] = torch.as_tensor(chosen, device=self.env.device, dtype=torch.long)
        self.total_restores += len(mapping)
        return len(mapping)

    def advance(self) -> bool:
        """Back up one stage toward spawn when sliding-window anchor success rate exceeds threshold.

        The anchor before the stage counts by itself as well: a place from which nobody can finish,
        such as a platform about to vanish, does not hold up the places before it.
        """
        if self.stage <= 0 or len(self._win_window) < self.min_stage_episodes:
            return False
        rate = sum(self._win_window) / max(1, len(self._win_window))
        if len(self._earlier_window) >= self.min_stage_episodes:
            rate = max(rate, sum(self._earlier_window) / len(self._earlier_window))
        if rate >= self.advance_rate:
            self.stage -= 1
            self.winless_episodes = 0
            self.stage_episodes = 0
            self.stage_successes = 0
            self._win_window.clear()
            self._earlier_window.clear()
            return True
        return False

    def metrics(self) -> dict:
        win_rate = round(sum(self._win_window) / len(self._win_window), 4) if self._win_window else 0.0
        return {
            "curriculum_stage": self.stage,
            "curriculum_rehearsals": self.rehearsal_restores,
            "curriculum_replays": self.replay_restores,
            "curriculum_winless_episodes": self.winless_episodes,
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
