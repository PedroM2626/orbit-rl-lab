"""Hybrid Global Spatial-CNN + Egocentric-MLP Pure-RL PPO trainer for
Luigi's Purple Coin Chaos (SMG2, including staggered 10-clone InstantInferno).

Zero human route. Combines:
  1. Global top-down 5x32x32 spatial occupancy grid CNN:
       - Ch 0: Uncollected purple coins across the full sprite
       - Ch 1: Burned / visited tiles (global memory of vanished green/yellow bridges)
       - Ch 2: Mario's current cell
       - Ch 3: All active staggered Cosmic Clones (tracked via exact delay ring-buffer)
       - Ch 4: Star target cell (lights up once all 100 purple coins are collected)
  2. 82-dim local egocentric vector (velocity, facing, grounded, health, time_rem,
     4 nearest uncollected coins, 20 native LiDAR rays, nearest active clone, prev_act).
  3. ACTION26 (idle, spin, 8-way run, 8-way jump+run, 8-way spin+run) with action_repeat=4.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv


def _build_action26() -> np.ndarray:
    acts = [[0.0, 0.0, 0.0, 0.0, 0.0]]  # 0: idle
    acts.append([0.0, 0.0, 0.0, 0.0, 1.0])  # 1: spin in place
    dirs = [(math.sin(k * math.pi / 4.0), math.cos(k * math.pi / 4.0)) for k in range(8)]
    for dx, dz in dirs:
        acts.append([dx, dz, 0.0, 0.0, 0.0])  # 2..9: 8-way run
    for dx, dz in dirs:
        acts.append([dx, dz, 1.0, 0.0, 0.0])  # 10..17: 8-way jump+run
    for dx, dz in dirs:
        acts.append([dx, dz, 0.0, 0.0, 1.0])  # 18..25: 8-way spin+run
    return np.asarray(acts, dtype=np.float32)


ACTION26 = _build_action26()
ACTION26_HOLD = ACTION26.copy()
ACTION26_HOLD[:, 2] = 0.0
ACTION26_HOLD[:, 4] = 0.0

# ACTION26 releases jump after the first control, which cuts the rise, and never crouches.
# ACTION42 adds, for each of the 8 headings, jump held through the decision (26..33) and
# crouch+jump with jump then held (34..41): the long jump, which crosses the stage's wider
# mud gaps far more often than the short hop.
_HELD_JUMP = ACTION26[10:18].copy()
_LONG_JUMP = _HELD_JUMP.copy()
_LONG_JUMP[:, 3] = 1.0
ACTION42 = np.concatenate([ACTION26, _HELD_JUMP, _LONG_JUMP])
ACTION42_HOLD = np.concatenate([ACTION26_HOLD, _HELD_JUMP, _HELD_JUMP])


def action_tables(num_actions: int) -> tuple[np.ndarray, np.ndarray]:
    """The first and held controls of each action of a policy with `num_actions` outputs."""
    return {26: (ACTION26, ACTION26_HOLD), 42: (ACTION42, ACTION42_HOLD)}[num_actions]


def load_policy(agent: "nn.Module", state: dict) -> None:
    """Loads weights, giving the held and long jumps of a 42-action policy the outputs of a
    26-action policy's jump in the same heading, one nat less likely."""
    if agent.num_actions == 42 and state["actor.bias"].shape[0] == 26:
        weight, bias = state["actor.weight"], state["actor.bias"]
        state = dict(state)
        state["actor.weight"] = torch.cat([weight, weight[10:18], weight[10:18]])
        state["actor.bias"] = torch.cat([bias, bias[10:18] - 1.0, bias[10:18] - 1.0])
    agent.load_state_dict(state)


def _build_combined_rays() -> np.ndarray:
    dirs = []
    for k in range(8):
        yaw = k * (math.pi / 4.0)
        dirs.append([math.sin(yaw), 0.0, math.cos(yaw)])
    pr45 = math.radians(45.0)
    for k in range(8):
        yaw = k * (math.pi / 4.0)
        dirs.append([math.cos(pr45) * math.sin(yaw), -math.sin(pr45), math.cos(pr45) * math.cos(yaw)])
    pr70 = math.radians(70.0)
    for k in range(4):
        yaw = k * (math.pi / 2.0)
        dirs.append([math.cos(pr70) * math.sin(yaw), -math.sin(pr70), math.cos(pr70) * math.cos(yaw)])
    return np.asarray(dirs, dtype=np.float32)


COMBINED_RAYS = _build_combined_rays()  # (20, 3)


class SpatialMapTracker:
    """Vectorized 5x32x32 top-down spatial tracker for N parallel environments.

    Zero JSON calls: tracks uncollected coins, burned/visited tiles, Mario's cell,
    all staggered Cosmic Clones via exact delay ring-buffer, and the Star cell.
    """

    def __init__(
        self,
        level_path: str,
        variant: str,
        num_envs: int,
        grid_size: int = 32,
        surface_channels: bool = False,
    ):
        doc = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
        self.n = num_envs
        self.g = grid_size
        self.surface_channels = surface_channels
        # Above 1 when the level's time limit was raised: the time feature keeps counting
        # against the original limit.
        self.time_scale = 1.0
        self.in_channels = 7 if surface_channels else 5

        pcoins = [c for c in doc.get("collectibles", []) if c.get("kind") == "purple_coin"]
        self.coin_pos = np.asarray([c["position"] for c in pcoins], dtype=np.float32)  # (C, 3)
        # The simulator takes a coin when the centres are within the body's radius (0.45)
        # plus the coin's.
        self.pickup = 0.45 + max((float(c.get("radius", 0.55)) for c in pcoins), default=0.55)
        self.num_coins = len(pcoins)

        goal_id = None
        for v in doc.get("variants", []):
            if v.get("id") == variant:
                goal_id = v.get("goal_star")
                break
        star_pos = doc.get("spawn", {}).get("position", [0.0, 0.0, 0.0])
        for c in doc.get("collectibles", []):
            if c.get("id") == goal_id or (goal_id is None and c.get("kind") == "star"):
                star_pos = c["position"]
                break
        self.star_pos = np.asarray(star_pos, dtype=np.float32)

        # Active clones for this variant
        clone_delays = []
        for cl in doc.get("clones", []):
            vs = cl.get("variants")
            if not vs or variant in vs:
                clone_delays.append(float(cl.get("delay_seconds", 5.0)))
        self.clone_delay_steps = np.asarray(
            [int(math.ceil(d * 30.0)) + 1 for d in clone_delays], dtype=np.int32
        )
        self.num_clones = len(self.clone_delay_steps)
        self.hist_len = max(int(self.clone_delay_steps.max()) + 8, 64) if self.num_clones > 0 else 16

        # Bounding box over coins + star + spawn
        pts = np.vstack([self.coin_pos, self.star_pos[None, :]]) if self.num_coins > 0 else self.star_pos[None, :]
        pad = 6.0
        self.xmin = float(pts[:, 0].min()) - pad
        self.xmax = float(pts[:, 0].max()) + pad
        self.zmin = float(pts[:, 2].min()) - pad
        self.zmax = float(pts[:, 2].max()) + pad
        self.xspan = max(self.xmax - self.xmin, 1.0)
        self.zspan = max(self.zmax - self.zmin, 1.0)

        self.coin_gx, self.coin_gz = self._to_grid(self.coin_pos[:, 0], self.coin_pos[:, 2]) if self.num_coins > 0 else (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
        sgx, sgz = self._to_grid(np.array([self.star_pos[0]]), np.array([self.star_pos[2]]))
        self.star_gx, self.star_gz = int(sgx[0]), int(sgz[0])

        self.coin_alive = np.ones((self.n, self.num_coins), dtype=bool)
        self.burned = np.zeros((self.n, self.g, self.g), dtype=np.float32)
        self.pos_hist_xz = np.zeros((self.n, self.hist_len, 2), dtype=np.float32)
        self.step_count = np.zeros(self.n, dtype=np.int32)
        self.env_idx = np.arange(self.n)

        # Optional exact rasterized lethal-surface & safe-solid-floor + CollapsePlane tracking
        self.lethal_static = np.zeros((self.g, self.g), dtype=np.float32)
        self.perm_safe_static = np.zeros((self.g, self.g), dtype=np.float32)
        self.col_tile_masks = np.zeros((0, self.g, self.g), dtype=np.float32)
        self.col_tile_centers = np.zeros((0, 2), dtype=np.float32)
        self.col_tile_dur_steps = np.zeros(0, dtype=np.int32)
        self.col_triggered_step = np.full((self.n, 0), -1, dtype=np.int32)
        if self.surface_channels:
            self._rasterize_surfaces(doc)

    def _rasterize_surfaces(self, doc: dict) -> None:
        xs = np.linspace(self.xmin, self.xmax, self.g, dtype=np.float32)
        zs = np.linspace(self.zmin, self.zmax, self.g, dtype=np.float32)
        gx_m, gz_m = np.meshgrid(xs, zs)
        col_masks_list = []
        col_centers_list = []
        col_durs_list = []
        for m in doc.get("meshes", []):
            verts = np.asarray(m["vertices"], dtype=np.float32) + np.asarray(m["position"], dtype=np.float32)
            tris = np.asarray(m["triangles"], dtype=np.int32)
            surfs = m.get("surfaces", [""] * len(tris))
            col_cfg = m.get("collapse")
            is_col = bool(col_cfg)
            mask_m = np.zeros((self.g, self.g), dtype=bool)
            for ti, (i0, i1, i2) in enumerate(tris):
                v0, v1, v2 = verts[i0], verts[i1], verts[i2]
                e1, e2 = v1 - v0, v2 - v0
                ny = abs(float(e1[2] * e2[0] - e1[0] * e2[2]))
                area = float(np.linalg.norm(np.cross(e1, e2)))
                if area < 1e-5 or ny / area < 0.35:
                    continue
                ax, az = float(v0[0]), float(v0[2])
                bx, bz = float(v1[0]), float(v1[2])
                cx, cz = float(v2[0]), float(v2[2])
                d0 = (bx - ax) * (gz_m - az) - (bz - az) * (gx_m - ax)
                d1 = (cx - bx) * (gz_m - bz) - (cz - bz) * (gx_m - bx)
                d2 = (ax - cx) * (gz_m - cz) - (az - cz) * (gx_m - cx)
                inside = ((d0 >= -1e-4) & (d1 >= -1e-4) & (d2 >= -1e-4)) | (
                    (d0 <= 1e-4) & (d1 <= 1e-4) & (d2 <= 1e-4)
                )
                s = surfs[ti] if ti < len(surfs) else ""
                if s in ("SURFACE_SINK_DEATH_MUD", "SURFACE_BURNING"):
                    self.lethal_static[inside] = 1.0
                elif is_col:
                    mask_m |= inside
                else:
                    self.perm_safe_static[inside] = 1.0
            if is_col and mask_m.any():
                col_masks_list.append(mask_m.astype(np.float32))
                pos_m = m["position"]
                col_centers_list.append([float(pos_m[0]), float(pos_m[2])])
                dur_s = float(col_cfg.get("seconds", 2.3333333)) if isinstance(col_cfg, dict) else 2.3333333
                col_durs_list.append(max(int(round(dur_s * 30.0)), 1))
        if col_masks_list:
            self.col_tile_masks = np.stack(col_masks_list, axis=0)  # (M, G, G)
            self.col_tile_centers = np.asarray(col_centers_list, dtype=np.float32)  # (M, 2)
            self.col_tile_dur_steps = np.asarray(col_durs_list, dtype=np.int32)  # (M,)
            self.col_triggered_step = np.full((self.n, len(col_masks_list)), -1, dtype=np.int32)

    def _to_grid(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = np.clip(((x - self.xmin) / self.xspan * (self.g - 1)).astype(np.int32), 0, self.g - 1)
        gz = np.clip(((z - self.zmin) / self.zspan * (self.g - 1)).astype(np.int32), 0, self.g - 1)
        return gx, gz

    # What the tracker remembers of one environment's episode.
    ROW_STATE = ("coin_alive", "burned", "pos_hist_xz", "step_count", "col_triggered_step")

    def save_row(self, i: int) -> list:
        rows = (getattr(self, name)[i] for name in self.ROW_STATE)
        return [row.clone() if torch.is_tensor(row) else np.copy(row) for row in rows]

    def load_row(self, i: int, saved: list) -> None:
        for name, row in zip(self.ROW_STATE, saved):
            getattr(self, name)[i] = row

    def reset_all(self, raw_obs: np.ndarray) -> None:
        self.coin_alive.fill(True)
        self.burned.fill(0.0)
        self.step_count.fill(0)
        if self.col_triggered_step.shape[1] > 0:
            self.col_triggered_step.fill(-1)
        pos = raw_obs[:, 0:3] * 50.0
        self.pos_hist_xz[:, 0, 0] = pos[:, 0]
        self.pos_hist_xz[:, 0, 1] = pos[:, 2]

    def reset_mask(self, mask: np.ndarray, raw_obs: np.ndarray) -> None:
        self.coin_alive[mask] = True
        self.burned[mask] = 0.0
        self.step_count[mask] = 0
        if self.col_triggered_step.shape[1] > 0:
            self.col_triggered_step[mask] = -1
        pos = raw_obs[:, 0:3] * 50.0
        self.pos_hist_xz[mask, 0, 0] = pos[mask, 0]
        self.pos_hist_xz[mask, 0, 1] = pos[mask, 2]

    def record_substep(self, raw_obs: np.ndarray, active_mask: np.ndarray, reward=None) -> None:
        """One control. `reward` (the simulator's) catches a coin taken between two positions."""
        pos = raw_obs[:, 0:3] * 50.0
        grounded = raw_obs[:, 12] > 0.5
        act_ids = np.flatnonzero(active_mask)
        if len(act_ids) == 0:
            return
        self.step_count[act_ids] += 1
        slot = self.step_count[act_ids] % self.hist_len
        self.pos_hist_xz[act_ids, slot, 0] = pos[act_ids, 0]
        self.pos_hist_xz[act_ids, slot, 1] = pos[act_ids, 2]

        # Mark burned/visited tiles when grounded + trigger CollapsePlane timers
        g_ids = act_ids[grounded[act_ids]]
        if len(g_ids) > 0:
            gx, gz = self._to_grid(pos[g_ids, 0], pos[g_ids, 2])
            self.burned[g_ids, gz, gx] = 1.0
            if self.col_tile_centers.shape[0] > 0:
                dx = np.abs(pos[g_ids, 0:1] - self.col_tile_centers[None, :, 0])
                dz = np.abs(pos[g_ids, 2:3] - self.col_tile_centers[None, :, 1])
                on_tile = (dx <= 2.15) & (dz <= 2.15) & (self.col_triggered_step[g_ids] < 0)
                if on_tile.any():
                    r_idx, c_idx = np.nonzero(on_tile)
                    self.col_triggered_step[g_ids[r_idx], c_idx] = self.step_count[g_ids[r_idx]]

        # Clear collected coins within the simulator's pickup distance
        if self.num_coins > 0:
            d2 = np.sum((pos[act_ids, None, :] - self.coin_pos[None, :, :]) ** 2, axis=2)
            picked = d2 <= self.pickup**2
            newly = (picked & self.coin_alive[act_ids]).any(axis=1)
            self.coin_alive[act_ids] &= ~picked
            if reward is not None:
                missed = (reward[act_ids] >= 0.05) & (reward[act_ids] < 25.0) & ~newly
                for k in np.flatnonzero(missed):
                    i = act_ids[k]
                    near = np.where(self.coin_alive[i], d2[k], np.inf)
                    # Other items reward too: only a coin this close can have been taken.
                    if near.min() <= (self.pickup + 1.5) ** 2:
                        self.coin_alive[i, near.argmin()] = False

    def build_grid_and_clone_feats(
        self, raw_obs: np.ndarray, has_coins: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = raw_obs[:, 0:3] * 50.0
        grid = np.zeros((self.n, self.in_channels, self.g, self.g), dtype=np.float32)

        # Ch 0: uncollected coins
        if self.num_coins > 0:
            e_ids, c_ids = np.nonzero(self.coin_alive)
            if len(e_ids) > 0:
                np.add.at(grid[:, 0], (e_ids, self.coin_gz[c_ids], self.coin_gx[c_ids]), 0.5)
                np.clip(grid[:, 0], 0.0, 1.0, out=grid[:, 0])

        # Ch 1: burned / visited tiles
        grid[:, 1] = self.burned

        # Ch 2: player position
        pgx, pgz = self._to_grid(pos[:, 0], pos[:, 2])
        grid[self.env_idx, 2, pgz, pgx] = 1.0

        # Ch 3: all active staggered Cosmic Clones + nearest clone features
        clone_feats = np.zeros((self.n, 4), dtype=np.float32)
        if self.num_clones > 0:
            best_d = np.full(self.n, 1e6, dtype=np.float32)
            best_dx = np.zeros(self.n, dtype=np.float32)
            best_dz = np.zeros(self.n, dtype=np.float32)
            active_cnt = np.zeros(self.n, dtype=np.float32)
            for d_steps in self.clone_delay_steps:
                valid = self.step_count >= d_steps
                if not valid.any():
                    continue
                v_ids = np.flatnonzero(valid)
                active_cnt[v_ids] += 1.0
                h_slot = (self.step_count[v_ids] - d_steps) % self.hist_len
                cx = self.pos_hist_xz[v_ids, h_slot, 0]
                cz = self.pos_hist_xz[v_ids, h_slot, 1]
                cgx, cgz = self._to_grid(cx, cz)
                grid[v_ids, 3, cgz, cgx] = 1.0
                dx = cx - pos[v_ids, 0]
                dz = cz - pos[v_ids, 2]
                dist = np.sqrt(dx * dx + dz * dz)
                closer = dist < best_d[v_ids]
                upd_ids = v_ids[closer]
                if len(upd_ids) > 0:
                    best_d[upd_ids] = dist[closer]
                    best_dx[upd_ids] = dx[closer]
                    best_dz[upd_ids] = dz[closer]
            has_cl = best_d < 1e5
            clone_feats[has_cl, 0] = np.clip(best_dx[has_cl] / 10.0, -1.0, 1.0)
            clone_feats[has_cl, 1] = np.clip(best_dz[has_cl] / 10.0, -1.0, 1.0)
            clone_feats[has_cl, 2] = np.clip(best_d[has_cl] / 20.0, 0.0, 1.0)
            clone_feats[:, 3] = active_cnt / max(float(self.num_clones), 1.0)

        # Ch 4: Star target when all coins collected
        star_ready = ~has_coins
        if star_ready.any():
            grid[star_ready, 4, self.star_gz, self.star_gx] = 1.0

        local_patch = np.zeros((self.n, 0), dtype=np.float32)
        if self.surface_channels:
            # Ch 5: exact static lethal mud/burning triangles
            grid[:, 5] = self.lethal_static[None, :, :]
            # Ch 6: permanent safe floor + uncollapsed CollapsePlane tiles (1.0 untouched, 0.5 collapsing, 0.0 vanished)
            safe_dyn = np.broadcast_to(self.perm_safe_static[None, :, :], (self.n, self.g, self.g)).copy()
            if self.col_tile_masks.shape[0] > 0:
                trig = self.col_triggered_step  # (N, M)
                elapsed = self.step_count[:, None] - trig
                untouched = trig < 0
                collapsing = (~untouched) & (elapsed < self.col_tile_dur_steps[None, :])
                weights = untouched.astype(np.float32) + 0.5 * collapsing.astype(np.float32)  # (N, M)
                col_layer = np.tensordot(weights, self.col_tile_masks, axes=([1], [0]))  # (N, G, G)
                np.maximum(safe_dyn, col_layer, out=safe_dyn)
            grid[:, 6] = safe_dyn

            # 3x3 local terrain patch around Mario's current (pgx, pgz): 9 lethal + 9 safe_solid = 18 dims
            local_patch = np.zeros((self.n, 18), dtype=np.float32)
            k = 0
            for dz_o in (-1, 0, 1):
                zz = np.clip(pgz + dz_o, 0, self.g - 1)
                for dx_o in (-1, 0, 1):
                    xx = np.clip(pgx + dx_o, 0, self.g - 1)
                    local_patch[:, k] = self.lethal_static[zz, xx]
                    local_patch[:, 9 + k] = safe_dyn[self.env_idx, zz, xx]
                    k += 1

        return grid, clone_feats, local_patch


class DeviceSpatialMapTracker(SpatialMapTracker):
    """`SpatialMapTracker` and the observation vector kept on the GPU, for training.

    Same channels and features, without NumPy work per environment. The parent rasterizes the
    static maps; evaluation keeps using the NumPy tracker, which is the reference
    (`tests/test_chaos_device_obs.py` compares the two).
    """

    def __init__(self, level_path, variant, num_envs, grid_size=32, surface_channels=False, device="cuda"):
        super().__init__(level_path, variant, num_envs, grid_size, surface_channels)
        self.device = torch.device(device)

        def put(array, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=self.device)

        n, g, tiles = self.n, self.g, len(self.col_tile_masks)
        self.coins = put(self.coin_pos.reshape(-1, 3))
        self.coin_cell = put(self.coin_gz.astype(np.int64) * g + self.coin_gx, torch.long)
        self.delays = put(self.clone_delay_steps, torch.long)
        self.lethal = put(self.lethal_static.reshape(-1))
        self.safe = put(self.perm_safe_static.reshape(-1))
        self.tile_masks = put(self.col_tile_masks.reshape(tiles, g * g))
        self.tile_centers = put(self.col_tile_centers.reshape(-1, 2))
        self.tile_steps = put(self.col_tile_dur_steps, torch.long)
        self.coin_alive = torch.ones((n, self.num_coins), dtype=torch.bool, device=self.device)
        self.burned = torch.zeros((n, g * g), device=self.device)
        self.pos_hist_xz = torch.zeros((n, self.hist_len, 2), device=self.device)
        self.step_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self.col_triggered_step = torch.full((n, tiles), -1, dtype=torch.long, device=self.device)
        self.env_idx = torch.arange(n, device=self.device)
        offsets = torch.arange(-1, 2, device=self.device)
        self.patch_dz, self.patch_dx = offsets.repeat_interleave(3), offsets.repeat(3)

    def _grid_xz(self, x, z):
        gx = ((x - self.xmin) / self.xspan * (self.g - 1)).long().clamp(0, self.g - 1)
        gz = ((z - self.zmin) / self.zspan * (self.g - 1)).long().clamp(0, self.g - 1)
        return gx, gz

    def reset_all(self, raw_obs):
        self.reset_mask(np.ones(self.n, dtype=bool), raw_obs)

    def reset_mask(self, mask, raw_obs):
        m = torch.as_tensor(mask, device=self.device)
        pos = torch.as_tensor(raw_obs[:, 0:3], device=self.device) * 50.0
        self.coin_alive |= m[:, None]
        self.burned.masked_fill_(m[:, None], 0.0)
        self.step_count.masked_fill_(m, 0)
        self.col_triggered_step.masked_fill_(m[:, None], -1)
        self.pos_hist_xz[:, 0] = torch.where(m[:, None], pos[:, [0, 2]], self.pos_hist_xz[:, 0])

    def record_substep(self, raw_obs, active_mask, reward=None):
        obs = torch.as_tensor(raw_obs[:, :13], device=self.device)
        active = torch.as_tensor(active_mask, device=self.device)
        pos = obs[:, 0:3] * 50.0
        self.step_count += active
        slot = self.step_count % self.hist_len
        self.pos_hist_xz[self.env_idx, slot] = torch.where(
            active[:, None], pos[:, [0, 2]], self.pos_hist_xz[self.env_idx, slot])
        grounded = active & (obs[:, 12] > 0.5)
        gx, gz = self._grid_xz(pos[:, 0], pos[:, 2])
        cell = gz * self.g + gx
        self.burned[self.env_idx, cell] = torch.maximum(self.burned[self.env_idx, cell], grounded.float())
        if len(self.tile_centers):
            on_tile = (grounded[:, None] & ((pos[:, 0:1] - self.tile_centers[:, 0]).abs() <= 2.15)
                       & ((pos[:, 2:3] - self.tile_centers[:, 1]).abs() <= 2.15) & (self.col_triggered_step < 0))
            self.col_triggered_step = torch.where(on_tile, self.step_count[:, None], self.col_triggered_step)
        if self.num_coins > 0:
            d2 = (pos[:, None, :] - self.coins[None, :, :]).pow(2).sum(2)
            hit = (d2 <= self.pickup**2) & active[:, None]
            newly = (hit & self.coin_alive).any(1)
            self.coin_alive &= ~hit
            if reward is not None:
                got = torch.as_tensor(reward, device=self.device)
                missed = active & (got >= 0.05) & (got < 25.0) & ~newly
                distance, nearest = d2.masked_fill(~self.coin_alive, float("inf")).min(1)
                # Other items reward too: only a coin this close can have been taken.
                missed &= distance <= (self.pickup + 1.5) ** 2
                self.coin_alive[self.env_idx, nearest] &= ~missed

    def observe(self, env, raw_obs, prev_act, sense_buf):
        """`build_hybrid_obs`: `(vec, grid)` as CUDA tensors, then the target distance and
        `has_coins` as NumPy arrays for the reward."""
        env.sense(directions=COMBINED_RAYS, max_distance=12.0, out=sense_buf)
        n, g, dev = self.n, self.g, self.device
        obs = torch.as_tensor(raw_obs, device=dev)
        rays_all = (torch.as_tensor(sense_buf, device=dev) / 12.0).clamp(0.0, 1.0)

        coins_raw = obs[:, 24:44].reshape(n, 4, 5)
        c_vec_m = coins_raw[:, :, 0:3] * 50.0
        c_valid = (coins_raw[:, :, 3:4] > 0.05).float()
        c_dist_m = torch.linalg.norm(c_vec_m, dim=2, keepdim=True)
        c_unit = (c_vec_m / c_dist_m.clamp(min=0.05)) * c_valid
        c_clip5 = (c_vec_m / 5.0).clamp(-1.0, 1.0) * c_valid
        c_logd = (torch.log1p(c_dist_m) / 4.0) * c_valid

        has_coins = c_valid[:, 0, 0] > 0.5
        star_rel = obs[:, 18:22]
        star_vec_m = star_rel[:, 0:3] * 50.0
        target = torch.where(has_coins, c_dist_m[:, 0, 0], torch.linalg.norm(star_vec_m, dim=1))
        active_vec_m = torch.where(has_coins[:, None], c_vec_m[:, 0, :], star_vec_m)
        active_unit = active_vec_m / target[:, None].clamp(min=0.05)
        active_clip5 = (active_vec_m / 5.0).clamp(-1.0, 1.0)
        active_logd = (torch.log1p(target) / 4.0)[:, None]

        pos = obs[:, 0:3] * 50.0
        time_rem = obs[:, 17:18]
        if self.time_scale != 1.0:
            time_rem = 1.0 - (1.0 - time_rem) * self.time_scale
        grid = torch.zeros((n, self.in_channels, g * g), device=dev)
        if self.num_coins > 0:
            coins = torch.zeros((n, g * g), device=dev)
            coins.scatter_add_(1, self.coin_cell.expand(n, -1), self.coin_alive.float() * 0.5)
            grid[:, 0] = coins.clamp(0.0, 1.0)
        grid[:, 1] = self.burned
        pgx, pgz = self._grid_xz(pos[:, 0], pos[:, 2])
        grid[self.env_idx, 2, pgz * g + pgx] = 1.0

        clone_feats = torch.zeros((n, 4), device=dev)
        if self.num_clones > 0:
            valid = self.step_count[:, None] >= self.delays
            slots = (self.step_count[:, None] - self.delays) % self.hist_len
            where = self.pos_hist_xz[self.env_idx[:, None], slots]  # (n, clones, 2)
            cgx, cgz = self._grid_xz(where[:, :, 0], where[:, :, 1])
            clones = torch.zeros((n, g * g), device=dev)
            clones.scatter_reduce_(1, cgz * g + cgx, valid.float(), "amax")
            grid[:, 3] = clones
            delta = where - pos[:, [0, 2]][:, None, :]
            dist = delta.pow(2).sum(2).sqrt().masked_fill(~valid, float("inf"))
            best, which = dist.min(1)
            near = delta[self.env_idx, which]
            has_clone = best < 1e5
            clone_feats[:, 0] = torch.where(has_clone, (near[:, 0] / 10.0).clamp(-1.0, 1.0), 0.0)
            clone_feats[:, 1] = torch.where(has_clone, (near[:, 1] / 10.0).clamp(-1.0, 1.0), 0.0)
            clone_feats[:, 2] = torch.where(has_clone, (best / 20.0).clamp(0.0, 1.0), 0.0)
            clone_feats[:, 3] = valid.float().sum(1) / max(float(self.num_clones), 1.0)

        star_cell = self.star_gz * g + self.star_gx
        grid[:, 4, star_cell] = (~has_coins).float()

        local_patch = obs[:, :0]
        if self.surface_channels:
            grid[:, 5] = self.lethal
            safe = self.safe.expand(n, -1)
            if len(self.tile_masks):
                trig = self.col_triggered_step
                untouched = trig < 0
                collapsing = ~untouched & (self.step_count[:, None] - trig < self.tile_steps)
                safe = torch.maximum(safe, (untouched.float() + 0.5 * collapsing.float()) @ self.tile_masks)
            grid[:, 6] = safe
            zz = (pgz[:, None] + self.patch_dz).clamp(0, g - 1)
            xx = (pgx[:, None] + self.patch_dx).clamp(0, g - 1)
            cells = zz * g + xx
            local_patch = torch.cat([self.lethal[cells], safe.gather(1, cells)], 1)

        vec = torch.cat([
            obs[:, 3:6], obs[:, 9:12], obs[:, 12:14], time_rem, has_coins.float()[:, None],
            active_unit, active_clip5, active_logd, star_rel,
            c_unit.reshape(n, 12), c_clip5.reshape(n, 12), c_logd.reshape(n, 4), c_valid.reshape(n, 4),
            rays_all, clone_feats, torch.as_tensor(prev_act, device=dev), local_patch,
        ], 1)
        reward_inputs = torch.stack([target, has_coins.float()]).cpu().numpy()
        return vec, grid.reshape(n, self.in_channels, g, g), reward_inputs[0], reward_inputs[1] > 0.5


class RestartArchive:
    """States the policy's own episodes reached, to start some later episodes from.

    One bucket per `every` coins keeps the `slots` states reached in the fewest controls,
    so a restarted episode has as much of the time limit left as any run has had. No human
    route is involved; restarting needs the simulator's exact snapshots.
    """

    def __init__(self, every: int = 5, slots: int = 8, min_coins: int = 20, seed: int = 0):
        self.every, self.slots, self.min_coins = every, slots, min_coins
        self.buckets: dict[int, list] = {}
        self.chosen: dict[int, int] = {}
        self.rng = np.random.default_rng(seed)
        self.path_states: list = []  # along a path found earlier (`add_path`)
        self.path_share = 0.0

    def add_path(self, level, variant, saved: dict, make_tracker, spacing: int = 4):
        """Replays a `best_path.json` of `search_chaos_completion.py` and keeps a state every
        `spacing` decisions, for `path_share` of the restarts."""
        with BatchEnv(level, variant=variant, num_envs=1, seed=saved["seed"]) as env:
            raw, _ = env.reset(seed=saved["seed"])
            tracker = make_tracker(1)
            tracker.reset_all(raw)
            firsts, holds = action_tables(saved["num_actions"])
            coins = controls = 0
            for decision, action in enumerate(saved["decisions"]):
                for control in range(4):
                    raw, reward, term, trunc, _ = env.step((firsts if control == 0 else holds)[[action]])
                    tracker.record_substep(raw, np.ones(1, bool), reward)
                    controls += 1
                    coins += int(0.05 <= reward[0] < 25.0)
                    if term[0] or trunc[0]:
                        return
                if decision % spacing == 0 and raw[0, 12] > 0.5:
                    self.path_states.append(
                        (env.snapshot(0), tracker.save_row(0), coins, controls, firsts[action].copy()))

    def offer(self, env, tracker, i: int, coins: int, steps: int, prev_act: np.ndarray) -> None:
        if coins < self.min_coins:
            return
        entries = self.buckets.setdefault(coins // self.every, [])
        worst = None
        if len(entries) >= self.slots:
            worst = max(range(len(entries)), key=lambda k: entries[k][3])
            if steps >= entries[worst][3]:
                return
        entry = (env.snapshot(i), tracker.save_row(i), coins, steps, prev_act.copy())
        if worst is None:
            entries.append(entry)
        else:
            entries[worst] = entry

    def restart(self, env, tracker, indices):
        """Puts the environments in `indices` into one archived state, with one native
        restore (it observes the whole batch); returns its coins, controls and previous
        action, or None with an empty archive."""
        keys = [k for k, v in self.buckets.items() if v]
        if self.path_states and (not keys or self.rng.random() < self.path_share):
            entry = self.path_states[self.rng.integers(len(self.path_states))]
        elif keys:
            weights = np.array([1.0 / np.sqrt(1.0 + self.chosen.get(k, 0)) for k in keys])
            key = keys[self.rng.choice(len(keys), p=weights / weights.sum())]
            self.chosen[key] = self.chosen.get(key, 0) + 1
            entry = self.buckets[key][self.rng.integers(len(self.buckets[key]))]
        else:
            return None
        snapshot, row, coins, steps, prev_act = entry
        mask = np.zeros(env.num_envs, dtype=bool)
        mask[indices] = True
        env.restore(snapshot, mask)
        for i in indices:
            tracker.load_row(int(i), row)
        return coins, steps, prev_act

    def summary(self) -> str:
        if not self.buckets:
            return "archive empty"
        top = max(self.buckets)
        return f"archive to {top * self.every}+ coins at {min(e[3] for e in self.buckets[top]) / 30:.0f} s"


def build_hybrid_obs(
    env: BatchEnv,
    tracker: SpatialMapTracker,
    raw_obs: np.ndarray,
    prev_act: np.ndarray,
    sense_buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(tracker, DeviceSpatialMapTracker):
        return tracker.observe(env, raw_obs, prev_act, sense_buf)
    n = raw_obs.shape[0]
    env.sense(directions=COMBINED_RAYS, max_distance=12.0, out=sense_buf)
    rays_all = np.clip(sense_buf / 12.0, 0.0, 1.0)

    vel = raw_obs[:, 3:6]
    facing = raw_obs[:, 9:12]
    grounded = raw_obs[:, 12:13]
    health = raw_obs[:, 13:14]
    time_rem = raw_obs[:, 17:18]
    if tracker.time_scale != 1.0:
        time_rem = 1.0 - (1.0 - time_rem) * tracker.time_scale
    star_rel = raw_obs[:, 18:22]

    coins_raw = raw_obs[:, 24:44].reshape(n, 4, 5)
    c_vec_m = coins_raw[:, :, 0:3] * 50.0
    c_kind = coins_raw[:, :, 3:4]
    c_valid = (c_kind > 0.05).astype(np.float32)
    c_dist_m = np.linalg.norm(c_vec_m, axis=2, keepdims=True)
    c_unit = (c_vec_m / np.maximum(c_dist_m, 0.05)) * c_valid
    c_clip5 = np.clip(c_vec_m / 5.0, -1.0, 1.0) * c_valid
    c_logd = (np.log1p(c_dist_m) / 4.0) * c_valid

    has_coins = c_valid[:, 0, 0] > 0.5
    star_vec_m = star_rel[:, 0:3] * 50.0
    star_dist_m = np.linalg.norm(star_vec_m, axis=1)
    coin0_dist_m = c_dist_m[:, 0, 0]
    target_dist_m = np.where(has_coins, coin0_dist_m, star_dist_m).astype(np.float32)

    active_vec_m = np.where(has_coins[:, None], c_vec_m[:, 0, :], star_vec_m)
    active_unit = active_vec_m / np.maximum(target_dist_m[:, None], 0.05)
    active_clip5 = np.clip(active_vec_m / 5.0, -1.0, 1.0)
    active_logd = (np.log1p(target_dist_m) / 4.0)[:, None]
    has_coins_f = has_coins.astype(np.float32)[:, None]

    grid, clone_feats, local_patch = tracker.build_grid_and_clone_feats(raw_obs, has_coins)

    parts = [
        vel,
        facing,
        grounded,
        health,
        time_rem,
        has_coins_f,
        active_unit,
        active_clip5,
        active_logd,
        star_rel,
        c_unit.reshape(n, 12),
        c_clip5.reshape(n, 12),
        c_logd.reshape(n, 4),
        c_valid.reshape(n, 4),
        rays_all,
        clone_feats,
        prev_act,
    ]
    if local_patch.shape[1] > 0:
        parts.append(local_patch)
    vec = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    return vec, grid, target_dist_m, has_coins


class HybridSpatialEgocentricAgent(nn.Module):
    def __init__(self, vec_dim: int, num_actions: int, grid_size: int = 32, in_channels: int = 5):
        super().__init__()
        self.vec_dim = vec_dim
        self.num_actions = num_actions
        self.grid_size = grid_size
        self.in_channels = in_channels

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * (grid_size // 8) * (grid_size // 8), 128),
            nn.LayerNorm(128),
            nn.Tanh(),
        )
        self.vec_enc = nn.Sequential(
            nn.Linear(vec_dim, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
        )
        self.actor = nn.Linear(256, num_actions)
        self.critic = nn.Linear(256, 1)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, vec: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_map = self.cnn(grid)
        z_vec = self.vec_enc(vec)
        z = self.fusion(torch.cat([z_vec, z_map], dim=-1))
        return self.actor(z), self.critic(z).squeeze(-1)


@torch.no_grad()
def raise_time_limit(level_path: str, variant: str, seconds: float, out: Path) -> float:
    """Writes `out`, the level with `variant`'s episodes lasting `seconds`; returns the new
    length over the original one."""
    doc = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    entry = next((v for v in doc.get("variants", []) if v["id"] == variant), doc)
    before = entry.get("max_steps", doc.get("max_steps"))
    entry["max_steps"] = round(seconds * 30)  # 30 controls per second
    if "time_limit" in entry:
        entry["time_limit"] = {**entry["time_limit"], "seconds": seconds}
    out.write_text(json.dumps(doc), encoding="utf-8")
    return entry["max_steps"] / before


def evaluate_policy(
    agent: HybridSpatialEgocentricAgent,
    level_path: str,
    variant: str,
    action_repeat: int,
    device: torch.device,
    episodes: int = 16,
    greedy: bool = True,
    seed: int = 1000,
    record_best_traj: Path | None = None,
    time_scale: float = 1.0,
) -> dict:
    agent.eval()
    env = BatchEnv(level_path, variant=variant, num_envs=episodes, seed=seed)
    raw_obs, _ = env.reset(seed=seed)
    tracker = SpatialMapTracker(
        level_path,
        variant,
        episodes,
        grid_size=agent.grid_size,
        surface_channels=(agent.in_channels == 7),
    )
    tracker.time_scale = time_scale
    tracker.reset_all(raw_obs)
    sense_buf = np.empty((episodes, COMBINED_RAYS.shape[0]), dtype=np.float32)
    prev_act = np.zeros((episodes, 5), dtype=np.float32)

    done = np.zeros(episodes, dtype=bool)
    succeeded = np.zeros(episodes, dtype=bool)
    ep_steps = np.zeros(episodes, dtype=np.int32)
    ep_purp = np.zeros(episodes, dtype=np.int32)
    ep_hp = np.zeros(episodes, dtype=np.int32)
    ep_deaths = np.zeros(episodes, dtype=np.int32)
    traj_vecs: list[list[list[float]]] = [[] for _ in range(episodes)]

    max_decisions = int(5600 * max(time_scale, 1.0)) // action_repeat + 2
    for _ in range(max_decisions):
        if done.all():
            break
        vec, grid, _, _ = build_hybrid_obs(env, tracker, raw_obs, prev_act, sense_buf)
        logits, _ = agent(torch.from_numpy(vec).to(device), torch.from_numpy(grid).to(device))
        if greedy:
            act_idx = logits.argmax(dim=-1).cpu().numpy()
        else:
            act_idx = Categorical(logits=logits).sample().cpu().numpy()
        firsts, holds = action_tables(agent.num_actions)
        act_first = firsts[act_idx]
        act_hold = holds[act_idx]
        for rep in range(action_repeat):
            act_vec = act_first if rep == 0 else act_hold
            raw_obs, reward, term, trunc, _ = env.step(act_vec)
            tracker.record_substep(raw_obs, ~done, reward)
            for i in range(episodes):
                if not done[i]:
                    ep_steps[i] += 1
                    if record_best_traj is not None:
                        traj_vecs[i].append([float(v) for v in act_vec[i]])
                    if term[i] or trunc[i]:
                        done[i] = True
                        st = env.state(i)
                        succeeded[i] = bool(st.get("success") or st.get("goal_reached"))
                        ep_purp[i] = int(st.get("purple_coins", 0))
                        ep_hp[i] = int(st.get("health", 0))
                        ep_deaths[i] = int(st.get("deaths", 0))
            if done.all():
                break
        prev_act = act_first.copy()

    for i in range(episodes):
        if not done[i]:
            st = env.state(i)
            succeeded[i] = bool(st.get("success") or st.get("goal_reached"))
            ep_purp[i] = int(st.get("purple_coins", 0))
            ep_hp[i] = int(st.get("health", 0))
            ep_deaths[i] = int(st.get("deaths", 0))

    env.close()

    if record_best_traj is not None:
        best_i = max(
            range(episodes),
            key=lambda i: (int(succeeded[i]), int(ep_purp[i]), -int(ep_steps[i])),
        )
        record_best_traj.parent.mkdir(parents=True, exist_ok=True)
        record_best_traj.write_text(
            json.dumps(
                {
                    "root_seed": seed + best_i,
                    "episode_index": best_i,
                    "steps": len(traj_vecs[best_i]),
                    "purple_coins": int(ep_purp[best_i]),
                    "success": bool(succeeded[best_i]),
                    "action_vectors": traj_vecs[best_i],
                }
            ),
            encoding="utf-8",
        )

    return {
        "level": Path(level_path).name,
        "variant": variant,
        "mode": "greedy" if greedy else "sampled",
        "episodes": episodes,
        "successes": int(succeeded.sum()),
        "success_rate": round(float(succeeded.mean()), 4),
        "mean_purple_coins": round(float(ep_purp.mean()), 2),
        "max_purple_coins": int(ep_purp.max()),
        "min_purple_coins": int(ep_purp.min()),
        "mean_steps": round(float(ep_steps.mean()), 1),
        "mean_hp": round(float(ep_hp.mean()), 2),
        "total_deaths": int(ep_deaths.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="levels/luigis_purple_coin_chaos_smg2_clones.json")
    ap.add_argument("--variant", default="scenario_2")
    ap.add_argument("--transfer-level", default="levels/luigis_purple_coins_original.json")
    ap.add_argument("--transfer-variant", default="scenario_5")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--action-repeat", type=int, default=4)
    ap.add_argument("--grid-size", type=int, default=32)
    ap.add_argument("--surface-channels", action="store_true", help="Add lethal-mud & dynamic CollapsePlane solid-floor channels + 3x3 local terrain patch")
    ap.add_argument("--updates", type=int, default=700)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.994)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.012)
    ap.add_argument("--ent-coef-end", type=float, default=0.002)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--approach-coef", type=float, default=0.45)
    ap.add_argument("--coin-bonus", type=float, default=3.0)
    ap.add_argument("--death-penalty", type=float, default=3.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--resume", default=None, help="Optional checkpoint .pt to resume weights from")
    ap.add_argument("--early-stop-stars", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    ap.add_argument("--train-time-limit", type=float, default=0.0, help="seconds per training episode, instead of the level's limit; evaluation keeps the level's")
    ap.add_argument("--restart-prob", type=float, default=0.0, help="share of new episodes that start from a state an earlier episode reached with many coins")
    ap.add_argument("--restart-every", type=int, default=5, help="coins per bucket of the restart archive")
    ap.add_argument("--restart-slots", type=int, default=8)
    ap.add_argument("--restart-min-coins", type=int, default=20)
    ap.add_argument("--long-jumps", action="store_true", help="42 actions: the 26 plus held jumps and long jumps")
    ap.add_argument("--demo-path", type=Path, action="append", default=[], help="best_path.json of a search; restarts also start along it")
    ap.add_argument("--demo-share", type=float, default=0.6, help="share of restarts taken from --demo-path states")
    ap.add_argument("--host-obs", action="store_true", help="build the map and observations in NumPy instead of on the GPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run-dir", default="runs/chaos_spatial_cnn_10clones")
    ap.add_argument("--report", default="benchmarks/chaos_spatial_cnn_10clones_20261208.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    num_actions = 42 if args.long_jumps else 26
    firsts, holds = action_tables(num_actions)
    n_envs = args.num_envs
    t_steps = args.rollout_steps
    rep_n = args.action_repeat
    g_sz = args.grid_size

    train_level, time_scale = args.level, 1.0
    if args.train_time_limit > 0:
        train_level = str(run_dir / "train_level.json")  # disc-derived: stays in runs/
        time_scale = raise_time_limit(args.level, args.variant, args.train_time_limit, Path(train_level))
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(train_level, args.variant, n_envs, args.seed, gpu=True)
    else:
        env = BatchEnv(train_level, variant=args.variant, num_envs=n_envs, seed=args.seed)
    raw_obs, _ = env.reset(seed=args.seed)
    if device.type == "cuda" and not args.host_obs:
        tracker = DeviceSpatialMapTracker(
            args.level, args.variant, n_envs, grid_size=g_sz, surface_channels=args.surface_channels, device=device
        )
    else:
        tracker = SpatialMapTracker(
            args.level, args.variant, n_envs, grid_size=g_sz, surface_channels=args.surface_channels
        )
    tracker.time_scale = time_scale
    tracker.reset_all(raw_obs)
    sense_buf = np.empty((n_envs, COMBINED_RAYS.shape[0]), dtype=np.float32)
    prev_act = np.zeros((n_envs, 5), dtype=np.float32)

    vec, grid, prev_dist, prev_has_coins = build_hybrid_obs(
        env, tracker, raw_obs, prev_act, sense_buf
    )
    vec_dim = vec.shape[1]
    in_ch = tracker.in_channels

    agent = HybridSpatialEgocentricAgent(
        vec_dim, num_actions, grid_size=g_sz, in_channels=in_ch
    ).to(device)
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        load_policy(agent, r_ckpt["state_dict"])
        print(f"[Chaos Spatial-CNN PPO] Resumed weights from {args.resume} (prev upd={r_ckpt.get('update')}, prev sim_steps={r_ckpt.get('sim_steps')})", flush=True)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    ep_coins_est = np.zeros(n_envs, dtype=np.int32)
    vec_buf = torch.zeros((t_steps, n_envs, vec_dim), dtype=torch.float32, device=device)
    grid_buf = torch.zeros((t_steps, n_envs, in_ch, g_sz, g_sz), dtype=torch.float32, device=device)
    act_buf = torch.zeros((t_steps, n_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((t_steps, n_envs), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    total_sim_steps = 0
    best_score = (-1, -1.0)
    history = []
    train_stars = 0
    best_train_coins = 0
    recent_ep_coins: list[int] = []
    reset_seed = args.seed + 1
    prev_done = np.zeros(n_envs, dtype=np.float32)

    print(
        f"[Chaos Spatial-CNN PPO] level={args.level} variant={args.variant} | "
        f"clones={tracker.num_clones} vec_dim={vec_dim} grid={in_ch}x{g_sz}x{g_sz} actions={num_actions} "
        f"rep={rep_n} gamma={args.gamma} death_pen={args.death_penalty} envs={n_envs} T={t_steps} updates={args.updates} "
        f"({args.updates * n_envs * t_steps * rep_n:,} sim_steps) device={device}",
        flush=True,
    )

    archive = RestartArchive(args.restart_every, args.restart_slots, args.restart_min_coins, args.seed) if args.restart_prob > 0 else None
    restart_rng = np.random.default_rng(args.seed + 1)
    for path in args.demo_path:
        archive.add_path(
            train_level, args.variant, json.loads(path.read_text(encoding="utf-8")),
            lambda count: type(tracker)(args.level, args.variant, count, grid_size=g_sz,
                                        surface_channels=args.surface_channels,
                                        **({"device": device} if isinstance(tracker, DeviceSpatialMapTracker) else {})),
        )
        archive.path_share = args.demo_share
        print(f"[Chaos Spatial-CNN PPO] {len(archive.path_states)} restart states along {path}, "
              f"up to {max(e[2] for e in archive.path_states)} coins", flush=True)
    restarted = np.zeros(n_envs, dtype=bool)
    ep_controls = np.zeros(n_envs, dtype=np.int64)
    offered = np.zeros(n_envs, dtype=np.int64)  # highest bucket this episode was archived at
    restart_stars = restart_best = fast_stars = 0
    limit_controls = round(120 * 30) if args.train_time_limit > 0 else None

    for upd in range(1, args.updates + 1):
        frac = 1.0 - (upd - 1) / max(args.updates, 1)
        lr_now = args.lr * (0.1 + 0.9 * frac)
        ent_now = args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        agent.eval()
        for t in range(t_steps):
            done_buf[t] = torch.from_numpy(prev_done).to(device)
            vec_t = torch.as_tensor(vec, device=device)
            grid_t = torch.as_tensor(grid, device=device)
            vec_buf[t] = vec_t
            grid_buf[t] = grid_t
            with torch.no_grad():
                logits, val = agent(vec_t, grid_t)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            act_np = act.cpu().numpy()
            act_first = firsts[act_np]
            act_hold = holds[act_np]

            coins_this = np.zeros(n_envs, dtype=np.int32)
            star_this = np.zeros(n_envs, dtype=bool)
            dead_this = np.zeros(n_envs, dtype=bool)
            done_this = np.zeros(n_envs, dtype=bool)
            dmg_this = np.zeros(n_envs, dtype=np.float32)

            for rep in range(rep_n):
                act_vec = act_first if rep == 0 else act_hold
                raw_obs, nat_rew, term, trunc, _ = env.step(act_vec)
                total_sim_steps += n_envs
                active = ~done_this
                ep_controls += active
                tracker.record_substep(raw_obs, active, nat_rew)
                g_star = active & (nat_rew >= 25.0)
                g_coin = active & (nat_rew >= 0.05) & (nat_rew < 25.0)
                g_dmg = active & (nat_rew <= -0.5) & (~term)
                g_dead = active & term & (~g_star)
                coins_this += g_coin.astype(np.int32)
                star_this |= g_star
                dead_this |= g_dead
                dmg_this += np.where(g_dmg, -0.8, 0.0)
                done_this |= (term | trunc)

            ep_coins_est += coins_this
            if star_this.any():
                train_stars += int((star_this & ~restarted).sum())
                restart_stars += int((star_this & restarted).sum())
                # Fresh episodes that finished within the level's own limit.
                fast_stars += int((star_this & ~restarted & (ep_controls <= (limit_controls or 10**9))).sum())
            if archive is not None:
                bucket = ep_coins_est // archive.every
                for idx in np.flatnonzero((bucket > offered) & ~done_this & (raw_obs[:, 12] > 0.5)):
                    archive.offer(env, tracker, int(idx), int(ep_coins_est[idx]), int(ep_controls[idx]), act_first[idx])
                    offered[idx] = bucket[idx]

            next_vec, next_grid, cur_dist, cur_has_coins = build_hybrid_obs(
                env, tracker, raw_obs, act_first, sense_buf
            )

            delta_d = np.clip(prev_dist - cur_dist, -2.5, 2.5)
            valid_approach = (coins_this == 0) & (~done_this) & (prev_has_coins == cur_has_coins)
            r_approach = np.where(valid_approach, args.approach_coef * delta_d, 0.0)
            r_coin = coins_this.astype(np.float32) * args.coin_bonus
            r_star = np.where(star_this, 100.0, 0.0)
            r_death = np.where(dead_this, -args.death_penalty, 0.0)
            shaped_rew = r_coin + r_star + r_approach + r_death + dmg_this

            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = torch.from_numpy(shaped_rew.astype(np.float32)).to(device)

            if done_this.any():
                for idx in np.flatnonzero(done_this):
                    c_cnt = int(ep_coins_est[idx])
                    if restarted[idx]:
                        restart_best = max(restart_best, c_cnt)
                        continue
                    recent_ep_coins.append(c_cnt)
                    if c_cnt > best_train_coins:
                        best_train_coins = c_cnt
                if len(recent_ep_coins) > 256:
                    recent_ep_coins = recent_ep_coins[-256:]
                ep_coins_est[done_this] = 0
                ep_controls[done_this] = 0
                offered[done_this] = 0
                restarted[done_this] = False
                raw_obs, _ = env.reset_done(done_this, seed=reset_seed)
                reset_seed += 1
                tracker.reset_mask(done_this, raw_obs)
                act_first_copy = act_first.copy()
                act_first_copy[done_this] = 0.0
                if archive is not None:
                    chosen = np.flatnonzero(done_this & (restart_rng.random(n_envs) < args.restart_prob))
                    start = archive.restart(env, tracker, chosen) if len(chosen) else None
                    if start is not None:
                        ep_coins_est[chosen], ep_controls[chosen], act_first_copy[chosen] = start
                        offered[chosen] = start[0] // archive.every
                        restarted[chosen] = True
                    raw_obs = env.observations
                next_vec, next_grid, cur_dist, cur_has_coins = build_hybrid_obs(
                    env, tracker, raw_obs, act_first_copy, sense_buf
                )
                prev_act = act_first_copy
            else:
                prev_act = act_first

            vec = next_vec
            grid = next_grid
            prev_dist = cur_dist
            prev_has_coins = cur_has_coins
            prev_done = done_this.astype(np.float32)

        with torch.no_grad():
            _, next_val = agent(torch.as_tensor(vec, device=device), torch.as_tensor(grid, device=device))

        adv = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(n_envs, device=device)
        next_nonterm = torch.from_numpy(1.0 - prev_done).to(device)
        for t in reversed(range(t_steps)):
            if t == t_steps - 1:
                nt = next_nonterm
                nv = next_val
            else:
                nt = 1.0 - done_buf[t + 1]
                nv = val_buf[t + 1]
            delta = rew_buf[t] + args.gamma * nv * nt - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        b_vec = vec_buf.reshape(-1, vec_dim)
        b_grid = grid_buf.reshape(-1, in_ch, g_sz, g_sz)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_n = b_vec.shape[0]
        mb_size = b_n // args.minibatches

        agent.train()
        ent_val = 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(b_n, device=device)
            for start in range(0, b_n, mb_size):
                mb = perm[start : start + mb_size]
                logits, new_val = agent(b_vec[mb], b_grid[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb])
                ent = dist.entropy()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                ratio = (new_logp - b_logp[mb]).exp()
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss + 0.5 * v_loss - ent_now * ent_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
                ent_val = float(ent_loss.item())

        if upd % 25 == 0 or upd == 1 or upd == args.updates:
            dt = time.perf_counter() - t0
            sps = total_sim_steps / max(dt, 1e-6)
            mean_c = float(np.mean(recent_ep_coins)) if recent_ep_coins else 0.0
            print(
                f"[upd {upd:4d}/{args.updates}] sim_steps={total_sim_steps:10,d} ({dt:5.1f}s, {sps:7.0f} sps) | "
                f"mean_ep_coins={mean_c:5.1f} best_train_coins={best_train_coins:3d} "
                f"train_stars={train_stars} ent={ent_val:.2f}"
                + ("" if archive is None else f" | restarts: best={restart_best} stars={restart_stars}, {archive.summary()}")
                + (f" | fresh stars within 120 s={fast_stars}" if args.train_time_limit > 0 else ""),
                flush=True,
            )
            # To resume from after an interruption, such as a Windows restart.
            torch.save(
                {"state_dict": agent.state_dict(), "vec_dim": vec_dim, "grid_size": g_sz, "in_channels": in_ch,
                 "num_actions": num_actions, "update": upd, "sim_steps": total_sim_steps},
                run_dir / "last.pt",
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            ev_g = evaluate_policy(
                agent, args.level, args.variant, rep_n, device, episodes=16, greedy=True, seed=1000
            )
            ev_s = evaluate_policy(
                agent, args.level, args.variant, rep_n, device, episodes=16, greedy=False, seed=2000
            )
            print(
                f"  >>> EVAL upd={upd}: greedy={ev_g['successes']}/16 (coins mean={ev_g['mean_purple_coins']}, max={ev_g['max_purple_coins']}, hp={ev_g['mean_hp']}) | "
                f"sampled={ev_s['successes']}/16 (coins mean={ev_s['mean_purple_coins']}, max={ev_s['max_purple_coins']}, hp={ev_s['mean_hp']})",
                flush=True,
            )
            history.append({"update": upd, "sim_steps": total_sim_steps, "greedy": ev_g, "sampled": ev_s})
            if args.train_time_limit > 0:
                longer = [
                    evaluate_policy(agent, train_level, args.variant, rep_n, device, episodes=16,
                                    greedy=greedy, seed=seed, time_scale=time_scale)
                    for greedy, seed in ((True, 1000), (False, 2000))
                ]
                history[-1]["training_limit_greedy"], history[-1]["training_limit_sampled"] = longer
                print(f"  >>> EVAL upd={upd} at {args.train_time_limit:g} s: " + " | ".join(
                    f"{name}={e['successes']}/16 (coins mean={e['mean_purple_coins']}, max={e['max_purple_coins']})"
                    for name, e in zip(("greedy", "sampled"), longer)), flush=True)
            score = (ev_g["successes"] + ev_s["successes"], ev_g["mean_purple_coins"] + ev_s["mean_purple_coins"])
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "state_dict": agent.state_dict(),
                        "vec_dim": vec_dim,
                        "grid_size": g_sz,
                        "in_channels": in_ch,
                        "surface_channels": args.surface_channels,
                        "num_actions": num_actions,
                        "action_repeat": rep_n,
                        "update": upd,
                        "sim_steps": total_sim_steps,
                    },
                    run_dir / "best.pt",
                )
            if args.early_stop_stars > 0 and ev_g["successes"] >= args.early_stop_stars:
                print(f"  >>> EARLY STOP: reached {ev_g['successes']}/16 greedy stars at upd={upd}!", flush=True)
                break

    torch.save(
        {
            "state_dict": agent.state_dict(),
            "vec_dim": vec_dim,
            "grid_size": g_sz,
            "num_actions": num_actions,
            "action_repeat": rep_n,
            "update": upd,
            "sim_steps": total_sim_steps,
        },
        run_dir / "final.pt",
    )
    env.close()

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    agent.load_state_dict(ckpt["state_dict"])
    final_chaos_g = evaluate_policy(
        agent,
        args.level,
        args.variant,
        rep_n,
        device,
        episodes=16,
        greedy=True,
        seed=3000,
        record_best_traj=run_dir / "best_chaos_greedy.json",
    )
    final_chaos_s = evaluate_policy(
        agent,
        args.level,
        args.variant,
        rep_n,
        device,
        episodes=16,
        greedy=False,
        seed=4000,
        record_best_traj=run_dir / "best_chaos_sampled.json",
    )
    final_training_limit = None
    if args.train_time_limit > 0:
        final_training_limit = evaluate_policy(
            agent, train_level, args.variant, rep_n, device, episodes=16, greedy=True, seed=3000,
            record_best_traj=run_dir / "best_chaos_training_limit.json", time_scale=time_scale,
        )
    transfer_smg1_g = evaluate_policy(
        agent,
        args.transfer_level,
        args.transfer_variant,
        rep_n,
        device,
        episodes=16,
        greedy=True,
        seed=5000,
        record_best_traj=run_dir / "best_smg1_transfer_greedy.json",
    )
    transfer_smg1_s = evaluate_policy(
        agent,
        args.transfer_level,
        args.transfer_variant,
        rep_n,
        device,
        episodes=16,
        greedy=False,
        seed=6000,
        record_best_traj=run_dir / "best_smg1_transfer_sampled.json",
    )

    dt = time.perf_counter() - t0
    report = {
        "algorithm": f"hybrid_spatial_cnn_{in_ch}x{g_sz}x{g_sz}_egocentric_ppo_action{num_actions}_rep4",
        "vec_dim": vec_dim,
        "grid_shape": [in_ch, g_sz, g_sz],
        "surface_channels": args.surface_channels,
        "gamma": args.gamma,
        "death_penalty": args.death_penalty,
        "action_repeat": rep_n,
        "num_clones": tracker.num_clones,
        "train_level": Path(args.level).name,
        "train_variant": args.variant,
        "transfer_level": Path(args.transfer_level).name,
        "transfer_variant": args.transfer_variant,
        "num_envs": n_envs,
        "sim_steps": total_sim_steps,
        "wall_seconds": round(dt, 2),
        "sps": round(total_sim_steps / max(dt, 1e-6), 1),
        "train_stars": train_stars,
        "best_train_coins": best_train_coins,
        "best_checkpoint_update": int(ckpt["update"]),
        "final_chaos_greedy": final_chaos_g,
        "final_chaos_sampled": final_chaos_s,
        "resumed_from": args.resume,
        "num_actions": num_actions,
        "restart_prob": args.restart_prob,
        "restart_stars": restart_stars,
        "best_restart_coins": restart_best,
        "fresh_train_stars_within_120s": fast_stars if args.train_time_limit > 0 else None,
        "train_time_limit_seconds": args.train_time_limit or None,
        "final_training_limit_greedy": final_training_limit,
        "transfer_smg1_greedy": transfer_smg1_g,
        "transfer_smg1_sampled": transfer_smg1_s,
        "history": history,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL REPORT ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
