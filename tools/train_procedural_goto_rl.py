"""PPO for "go to this coin" across many purple-coin courses at once.

The policy sees the floor around the character (not a map of one stage), moving platforms where
they are now and how they move, the coin to take and the one after it, so what it learns can be
measured on courses it never saw. Once a level's star appears it is one more target. Several
courses run side by side; the oldest are replaced as training goes, by new generated ones
(``--source generated``, or ``full`` with moving platforms and the star at the far end) or new
variations of one level (``--source varied --base LEVEL``). Use ``--source mixed`` with a Chaos base to alternate between full courses and variations.
``--difficulty curriculum`` raises the generated courses' difficulty as the policy reaches its
targets; ``--physics-jitter`` scales gravity, running and jumping per course.

    python tools/train_procedural_goto_rl.py --run-dir runs/procedural/curriculum

Measure a checkpoint with ``tools/eval_coin_courses.py``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from chaos_level_view import TurnedEnv, frame, view_level
import coin_courses as cc
from mario_rl.kinematics import NativeKinematics
import train_chaos_spatial_rl as chaos

REPEAT = 4
LEG_DECISIONS = 60          # 8 s to reach a target, more for far ones
VIEW, VIEW_CELL = 32, 0.75  # the floor around the character: 24 m across
# floor, relative height, target, next target, clones; then moving floor and its velocity.
# A checkpoint from before moving platforms reads the first five.
CHANNELS = 9
OLD_CHANNELS = 5
MOVER_LEG = 120             # decisions to wait for a platform and ride it
MAX_MOVERS, NEAR_MOVERS = 128, 6
VEC_DIM = 53
MAP = 512                   # floor maps are padded to this many cells (256 m) a side
MAX_COINS, MAX_TILES, MAX_CLONES, HISTORY = 160, 256, 12, 1024
FEET = 0.45                 # body centre above its feet


class Courses:
    """`slots` levels, `each` environments on every one, observed as one batch."""

    def __init__(self, slots: int, each: int, work: Path, device: str = "cuda", seed: int = 0):
        self.slots, self.each, self.n = slots, each, slots * each
        self.work, self.device, self.seed = Path(work), torch.device(device), seed
        self.work.mkdir(parents=True, exist_ok=True)
        self.envs = [None] * slots
        self.roots = [None] * slots
        self.names = [""] * slots
        self.pool = ThreadPoolExecutor(min(slots, 16))
        n, dev = self.n, self.device
        zeros = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=dev)
        self.height = torch.full((slots, MAP * MAP), float("nan"), device=dev)
        self.tile = torch.full((slots, MAP * MAP), -1, dtype=torch.long, device=dev)
        self.origin = zeros(slots, 2)
        self.coins = zeros(slots, MAX_COINS, 3)
        self.pickup = zeros(slots)
        self.tile_steps = zeros(slots, MAX_TILES, dtype=torch.long)
        self.delays = torch.full((slots, MAX_CLONES), 1 << 40, dtype=torch.long, device=dev)
        self.coin_host = np.zeros((slots, MAX_COINS, 3), np.float32)
        self.coin_count = np.zeros(slots, int)
        self.start_points = np.zeros((slots, 3), np.float32)  # where each level starts
        self.star = np.full(slots, -1)  # the star's column among the targets, after the coins
        self.required = zeros(slots, dtype=torch.long)  # coins the star asks for
        self.won = zeros(n, dtype=torch.bool)
        # Moving platforms: their box in mesh coordinates, and every environment's poses
        # before and after the last control.
        self.kinematics = [None] * slots
        self.mover_count = np.zeros(slots, int)
        self.mover_mid = zeros(slots, MAX_MOVERS, 3)
        self.mover_half = zeros(slots, MAX_MOVERS, 3)
        self.turn = zeros(slots, 3, 3)  # level world to the action frame
        self.poses = np.zeros((n, MAX_MOVERS, 7), np.float32)
        self.before = np.zeros((n, MAX_MOVERS, 7), np.float32)
        self.slot = torch.arange(slots, device=dev).repeat_interleave(each)
        self.index = torch.arange(n, device=dev)
        self.coin_ids = torch.arange(MAX_COINS, device=dev)[None]
        self.counts = zeros(slots, dtype=torch.long)
        self.star_columns = torch.full((slots,), -1, dtype=torch.long, device=dev)
        self.motion_counts = zeros(slots, dtype=torch.long)
        self.starts_device = zeros(slots, 3)
        self.alive = zeros(n, MAX_COINS, dtype=torch.bool)
        self.triggered = torch.full((n, MAX_TILES), -1, dtype=torch.long, device=dev)
        self.history = zeros(n, HISTORY, 2)
        self.steps = zeros(n, dtype=torch.long)
        offset = (torch.arange(VIEW, device=dev) - (VIEW - 1) / 2) * VIEW_CELL
        self.offset_w, self.offset_x = (g.reshape(-1) for g in torch.meshgrid(offset, offset, indexing="ij"))
        self.sensed = np.empty((n, chaos.COMBINED_RAYS.shape[0]), np.float32)
        self.raw = np.zeros((n, 64), np.float32)

    def rows(self, slot):
        return slice(slot * self.each, (slot + 1) * self.each)

    def load(self, slot: int, level, variant: str | None = None, name: str = ""):
        """Puts a level (document or file) in `slot` and starts its environments."""
        if isinstance(level, dict):
            path = self.work / f"slot_{slot}.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            variant = variant or level["default_variant"]
            document = view = level
            matrix = np.eye(3, dtype=np.float32)
        else:
            path = Path(level)
            document = json.loads(path.read_text(encoding="utf-8-sig"))
            variant = variant or document["default_variant"]
            matrix = frame(str(path), variant)
            source = str(path)
            if not np.allclose(matrix, np.eye(3), atol=1e-4):
                # The turned copy forgets which meshes move, so they are taken out first:
                # the map holds what stands still.
                source = self.work / f"static_{slot}.json"
                still = [m for m in document["meshes"] if not m.get("motion")]
                source.write_text(json.dumps({**document, "meshes": still}), encoding="utf-8")
            seen = view_level(str(source), variant, matrix, self.work / f"view_{slot}.json")
            view = json.loads(Path(seen).read_text(encoding="utf-8-sig"))
        entry = next(v for v in view["variants"] if v["id"] == variant)
        if "spawn" in entry:
            view = {**view, "spawn": entry["spawn"]}
        coins, pickup = cc.coins_of(view, variant)
        origin, height, tile, seconds = cc.floor_map(view, variant)
        rows, columns = height.shape
        delays = [int(np.ceil(c.get("delay_seconds", 5.0) * 30)) + 1 for c in view.get("clones", [])
                  if not c.get("variants") or variant in c["variants"]]
        star = next((c for c in view["collectibles"] if c["id"] == entry.get("goal_star")
                     and c.get("kind") == "star"), None)
        if (rows > MAP or columns > MAP or len(coins) + 1 > MAX_COINS or len(seconds) > MAX_TILES
                or len(delays) > MAX_CLONES or max(delays, default=0) >= HISTORY):
            raise ValueError(f"{path}: level larger than the observation allows")
        if self.envs[slot] is not None:
            self.roots[slot].close()
            self.envs[slot].close()
        env = TurnedEnv(str(path), matrix, variant=variant, num_envs=self.each, seed=self.seed + slot)
        env.reset(seed=self.seed + slot)
        kinematics = NativeKinematics(env.env)
        if kinematics.count > MAX_MOVERS:
            raise ValueError(f"{path}: more moving platforms than the observation allows")
        self.envs[slot], self.roots[slot] = env, env.snapshot(0)
        self.kinematics[slot] = kinematics
        self.mover_count[slot] = kinematics.count
        self.names[slot] = name or path.stem
        dev = self.device
        flat_height = torch.full((MAP, MAP), float("nan"), device=dev)
        flat_tile = torch.full((MAP, MAP), -1, dtype=torch.long, device=dev)
        flat_height[:rows, :columns] = torch.from_numpy(height).to(dev)
        flat_tile[:rows, :columns] = torch.from_numpy(tile).long().to(dev)
        self.height[slot], self.tile[slot] = flat_height.reshape(-1), flat_tile.reshape(-1)
        self.origin[slot] = torch.from_numpy(origin).to(dev)
        self.coin_count[slot] = len(coins)
        self.coin_host[slot] = 0.0
        self.coin_host[slot, : len(coins)] = coins
        self.star[slot], self.required[slot] = -1, 0
        if star is not None:
            self.star[slot] = len(coins)
            self.coin_host[slot, len(coins)] = np.asarray(star["position"]) * cc.FLIP
            self.required[slot] = int(star.get("requires", {}).get("purple_coins", 0))
        self.coins[slot] = torch.from_numpy(self.coin_host[slot]).to(dev)
        for k, index in enumerate(kinematics.indices):
            vertices = np.asarray(document["meshes"][int(index)]["vertices"], np.float32)
            low, high = vertices.min(0), vertices.max(0)
            self.mover_mid[slot, k] = torch.from_numpy((low + high) / 2)
            self.mover_half[slot, k] = torch.from_numpy((high - low) / 2 + 0.02)
        self.turn[slot] = torch.from_numpy((np.diag(cc.FLIP) @ matrix).astype(np.float32)).to(dev)
        self.pickup[slot] = pickup
        self.start_points[slot] = np.asarray(view["spawn"]["position"]) * cc.FLIP
        self.tile_steps[slot] = 0
        self.tile_steps[slot, : len(seconds)] = torch.from_numpy(np.maximum(np.round(seconds * 30), 1)).long().to(dev)
        self.delays[slot] = 1 << 40
        self.delays[slot, : len(delays)] = torch.tensor(delays, dtype=torch.long, device=dev)
        self.counts[slot] = len(coins)
        self.star_columns[slot] = int(self.star[slot])
        self.motion_counts[slot] = kinematics.count
        self.starts_device[slot] = torch.from_numpy(self.start_points[slot]).to(dev)
        self.raw[self.rows(slot)] = env.observations
        mask = np.zeros(self.n, bool)
        mask[self.rows(slot)] = True
        self.clear(mask)

    def clear(self, mask):
        """Forgets the episode of the environments in `mask`."""
        m = torch.from_numpy(mask).to(self.device)
        valid = self.coin_ids < self.counts[self.slot, None]
        self.alive = torch.where(m[:, None], valid, self.alive)
        self.triggered.masked_fill_(m[:, None], -1)
        self.steps.masked_fill_(m, 0)
        position = torch.from_numpy(self.raw[:, [0, 2]] * np.float32(50.0)).to(self.device)
        position[:, 1] *= -1.0
        self.history[:, 0] = torch.where(m[:, None], position, self.history[:, 0])
        self.won &= ~m
        for slot in range(self.slots):
            if mask[self.rows(slot)].any():
                self._place(slot, mask[self.rows(slot)])
        self._open_stars()

    def _place(self, slot, part):
        """Reads the platform poses of a slot's environments `part` as standing still."""
        count = self.mover_count[slot]
        if count:
            poses = self.kinematics[slot].motion_poses()[part]
            rows = np.arange(slot * self.each, (slot + 1) * self.each)[part]
            self.poses[rows, :count] = poses
            self.before[rows, :count] = poses

    def _open_stars(self):
        """The star is a target from the moment the coins it asks for are taken."""
        count = self.counts[self.slot]
        column = self.star_columns[self.slot]
        coins = self.coin_ids < count[:, None]
        taken = count - (self.alive & coins).sum(1)
        opened = (column >= 0) & (taken >= self.required[self.slot]) & ~self.won
        # Fixed-size indexing avoids synchronizing CUDA to determine a mask length.
        safe = column.clamp(min=0)
        self.alive[self.index, safe] = torch.where(column >= 0, opened, self.alive[self.index, safe])

    def restart(self, mask):
        """Sends the environments in `mask` back to their level's start."""
        for slot in range(self.slots):
            part = mask[self.rows(slot)]
            if part.any():
                self.envs[slot].restore(self.roots[slot], part)
                self.raw[self.rows(slot)] = self.envs[slot].observations
        self.clear(mask)

    def _row_fields(self):
        return self.alive, self.triggered, self.history, self.steps, self.won

    def save_row(self, i: int):
        slot, row = divmod(i, self.each)
        count = self.mover_count[slot]
        # The policy estimates velocity from two poses. Both must survive the restore.
        state = (tuple(x[i].clone() for x in self._row_fields()),
                 self.poses[i, :count].copy(), self.before[i, :count].copy())
        return self.envs[slot].snapshot(row), state

    def _restore(self, slot, mask, saved, rows):
        snapshot, (fields, poses, before) = saved
        env = self.envs[slot]
        env.env.restore(snapshot, mask)
        # Rotate only restored observations. The rest of a large beam is unchanged.
        self.raw[rows] = env.turned(env.env.observations[mask])
        for target, value in zip(self._row_fields(), fields):
            target[rows] = value
        if len(poses):
            self.poses[rows, :len(poses)] = poses
            self.before[rows, :len(poses)] = before

    def load_row(self, i: int, saved):
        slot, row = divmod(i, self.each)
        mask = np.zeros(self.each, bool)
        mask[row] = True
        self._restore(slot, mask, saved, slice(i, i + 1))

    def load_rows(self, mask, saved):
        """Broadcast a snapshot to a mask or contiguous slice of slot zero."""
        if isinstance(mask, slice):
            rows = slice(*mask.indices(self.each))
            if rows.step != 1:
                raise ValueError("expected a contiguous slice")
            mask = np.zeros(self.each, bool)
            mask[rows] = True
        else:
            mask = np.asarray(mask, dtype=bool)
            rows = np.flatnonzero(mask)
        self._restore(0, mask, saved, rows)

    def step(self, controls, active):
        """One control for every environment; remembers it for those in `active`.
        Returns the simulator's reward, terminated and truncated flags."""
        def run(slot):
            raw, reward, term, trunc, _ = self.envs[slot].step(controls[self.rows(slot)])
            count = self.mover_count[slot]
            if count:
                self.before[self.rows(slot), :count] = self.poses[self.rows(slot), :count]
                self.poses[self.rows(slot), :count] = self.kinematics[slot].motion_poses()
            return raw, reward, term, trunc
        if self.slots == 1:
            raw, reward, term, trunc = run(0)
            self.raw[:] = raw
        else:
            outputs = list(self.pool.map(run, range(self.slots)))
            self.raw, reward, term, trunc = (np.concatenate([o[k] for o in outputs]) for k in range(4))
        self.record(torch.from_numpy(active).to(self.device), torch.from_numpy(reward).to(self.device))
        return reward, term, trunc

    def positions(self):
        """Positions in the action frame (x, up, w)."""
        return self.raw[:, 0:3] * np.float32(50.0) * cc.FLIP.astype(np.float32)

    def _cells(self, x, w, slot):
        i = torch.floor((x - self.origin[slot, 0]) / cc.CELL + 0.5).long()
        j = torch.floor((w - self.origin[slot, 1]) / cc.CELL + 0.5).long()
        inside = (i >= 0) & (i < MAP) & (j >= 0) & (j < MAP)
        return j.clamp(0, MAP - 1) * MAP + i.clamp(0, MAP - 1), inside

    def record(self, active, reward):
        position = torch.from_numpy(self.positions()).to(self.device)
        grounded = active & (torch.from_numpy(self.raw[:, 12]).to(self.device) > 0.5)
        self.steps += active
        at = self.steps % HISTORY
        self.history[self.index, at] = torch.where(active[:, None], position[:, [0, 2]],
                                                   self.history[self.index, at])
        cell, inside = self._cells(position[:, 0], position[:, 2], self.slot)
        under = torch.where(inside, self.tile[self.slot, cell], -1)
        start = grounded & (under >= 0)
        # Keep the operation dense. Gathering a variable-length list of active
        # contacts forces the GPU to send its size back to the host each control.
        tile = under.clamp(min=0)
        triggered = self.triggered[self.index, tile]
        self.triggered[self.index, tile] = torch.where(start & (triggered < 0), self.steps, triggered)
        # Coins within the simulator's pickup distance; the reward catches one taken between two positions.
        distance = (self.coins[self.slot] - position[:, None]).pow(2).sum(2)
        hit = (distance <= self.pickup[self.slot][:, None] ** 2) & active[:, None]
        newly = (hit & self.alive).any(1)
        self.alive &= ~hit
        missed = active & (reward >= 0.05) & (reward < 25.0) & ~newly
        column = self.star_columns[self.slot]
        stars = self.coin_ids == column[:, None]
        near, which = distance.masked_fill(~self.alive | stars, float("inf")).min(1)
        missed &= near <= (self.pickup[self.slot] + 1.5) ** 2
        self.alive[self.index, which] &= ~missed
        self.won |= active & (reward >= 25.0)
        self._open_stars()

    def _moving_floor(self, position, x, w):
        """Over the view cells: the highest moving platform top (-inf with none) and the
        velocity of the point under it."""
        dev, n = self.device, self.n
        top = torch.full((n, VIEW * VIEW), float("-inf"), device=dev)
        velocity = torch.zeros((n, VIEW * VIEW, 3), device=dev)
        count = int(self.mover_count.max())
        if not count:
            return top, velocity
        slot = self.slot
        turn = self.turn[slot][:, None]
        mid, half = self.mover_mid[slot, :count], self.mover_half[slot, :count]

        def boxes(poses):
            q = torch.from_numpy(poses[:, :count]).to(dev)
            p, (a, b, c, d) = q[..., :3], q[..., 3:].unbind(-1)
            rotate = torch.stack([
                1 - 2 * (b * b + c * c), 2 * (a * b - c * d), 2 * (a * c + b * d),
                2 * (a * b + c * d), 1 - 2 * (a * a + c * c), 2 * (b * c - a * d),
                2 * (a * c - b * d), 2 * (b * c + a * d), 1 - 2 * (a * a + b * b)], -1).reshape(n, count, 3, 3)
            centre = (turn @ ((rotate @ mid[..., None]) + p[..., None]))[..., 0]
            return centre, turn @ rotate

        centre, axes = boxes(self.poses)
        old_centre, old_axes = boxes(self.before)
        gap = torch.linalg.norm(centre - position[:, None], dim=2) - torch.linalg.norm(half, dim=2)
        gap = gap.masked_fill(torch.arange(count, device=dev)[None]
                              >= self.motion_counts[slot, None], float("inf"))
        near = gap.topk(min(NEAR_MOVERS, count), largest=False)
        pick = near.indices
        rows = self.index[:, None]
        centre, axes, half = centre[rows, pick], axes[rows, pick], half[rows, pick]
        old_centre, old_axes = old_centre[rows, pick], old_axes[rows, pick]
        usable = torch.isfinite(near.values)
        # A vertical line through each cell against each box, in the box's coordinates.
        points = torch.stack([x, torch.zeros_like(x), w], -1)[:, :, None] - centre[:, None]
        origin = torch.einsum("ncmi,nmik->ncmk", points, axes)
        along = axes[:, None, :, 1, :]
        flat = along.abs() < 1e-5
        step = torch.where(flat, 1.0, along)
        first, second = (-half[:, None] - origin) / step, (half[:, None] - origin) / step
        inside = origin.abs() <= half[:, None]
        far = torch.where(inside, float("inf"), float("-inf"))
        low = torch.where(flat, -far, torch.minimum(first, second)).amax(-1)
        high = torch.where(flat, far, torch.maximum(first, second)).amin(-1)
        level = position[:, 1][:, None, None]
        hit = (low <= high) & usable[:, None] & (high <= level + 6.0) & (high >= level - 12.0)
        top, which = torch.where(hit, high, float("-inf")).max(2)
        found = torch.isfinite(top)
        point = torch.stack([x, torch.where(found, top, 0.0), w], -1)
        cells = self.index[:, None]
        c, a = centre[cells, which], axes[cells, which]
        local = ((point - c)[..., None, :] @ a)[..., 0, :]
        previous = (old_axes[cells, which] @ local[..., None])[..., 0] + old_centre[cells, which]
        velocity = torch.where(found[..., None], (point - previous) * 30.0, 0.0)
        return top, velocity

    def observe(self, first, second, previous, stops=None, *, need_distance=True):
        """`first`, `second`: coin indices of each environment's slot, -1 for none (no `first`
        aims at the level's start). `stops` (n, 3), NaN where unused, is a spot to walk to
        before `first`, which then shows as the one after it. Returns the vector, the grid and
        the distance to aim for."""
        def sense(slot):
            self.envs[slot].sense(directions=chaos.COMBINED_RAYS, max_distance=12.0,
                                  out=self.sensed[self.rows(slot)])
        if self.slots == 1:
            sense(0)
        else:
            list(self.pool.map(sense, range(self.slots)))
        dev, n = self.device, self.n
        raw = torch.from_numpy(self.raw).to(dev)
        position = torch.from_numpy(self.positions()).to(dev)
        slot = self.slot
        if stops is not None:
            stopping = (first >= 0) & np.isfinite(stops[:, 0])
            second = np.where(stopping, first, second)
        targets = []
        for index in (first, second):
            index = torch.from_numpy(index).to(dev)
            valid = index >= 0
            coin = self.coins[slot, index.clamp(min=0)]
            relative = torch.where(valid[:, None], coin - position, 0.0)
            targets.append((relative, valid))
        if stops is not None:
            spot = torch.from_numpy(np.nan_to_num(stops).astype(np.float32)).to(dev)
            walk_to = torch.from_numpy(stopping).to(dev)[:, None]
            targets[0] = (torch.where(walk_to, spot - position, targets[0][0]), targets[0][1])

        features = []
        for relative, valid in targets:
            distance = torch.linalg.norm(relative, dim=1, keepdim=True)
            features += [relative / distance.clamp(min=0.05), (relative / 5.0).clamp(-1.0, 1.0),
                         torch.log1p(distance) / 4.0]

        clone_features = torch.zeros((n, 4), device=dev)
        delays = self.delays[slot]
        active = self.steps[:, None] >= delays
        where = self.history[self.index[:, None], (self.steps[:, None] - delays) % HISTORY]
        delta = where - position[:, [0, 2]][:, None]
        away = delta.pow(2).sum(2).sqrt().masked_fill(~active, float("inf"))
        best, nearest = away.min(1)
        some = best < 1e5
        closest = delta[self.index, nearest]
        clone_features[:, 0] = torch.where(some, (closest[:, 0] / 10.0).clamp(-1.0, 1.0), 0.0)
        clone_features[:, 1] = torch.where(some, (closest[:, 1] / 10.0).clamp(-1.0, 1.0), 0.0)
        clone_features[:, 2] = torch.where(some, (best / 20.0).clamp(0.0, 1.0), 0.0)
        clone_features[:, 3] = active.float().sum(1) / MAX_CLONES

        # The floor around the character.
        x = position[:, 0:1] + self.offset_x
        w = position[:, 2:3] + self.offset_w
        cell, inside = self._cells(x, w, slot[:, None])
        height = self.height[slot[:, None], cell]
        present = inside & ~torch.isnan(height)
        under = torch.where(present, self.tile[slot[:, None], cell], -1)
        started = self.triggered[self.index[:, None], under.clamp(min=0)]
        lasts = self.tile_steps[slot[:, None], under.clamp(min=0)]
        state = torch.where(started < 0, 1.0, torch.where(self.steps[:, None] - started < lasts, 0.5, 0.0))
        floor = torch.where(present, torch.where(under >= 0, state, 1.0), 0.0)
        top, velocity = self._moving_floor(position, x, w)
        moving = torch.isfinite(top) & ((floor == 0) | (top > torch.nan_to_num(height, nan=-1e9)))
        floor = torch.where(moving, 1.0, floor)
        height = torch.where(moving, top, height)
        relative_height = torch.where(floor > 0, ((height - (position[:, 1:2] - FEET)) / 4.0).clamp(-1.0, 1.0), -1.0)
        grid = torch.zeros((n, CHANNELS, VIEW * VIEW), device=dev)
        grid[:, 0], grid[:, 1] = floor, torch.nan_to_num(relative_height, nan=-1.0)
        half = (VIEW - 1) / 2
        for channel, (relative, valid) in zip((2, 3), targets):
            col = (relative[:, 0] / VIEW_CELL + half + 0.5).floor().long().clamp(0, VIEW - 1)
            row = (relative[:, 2] / VIEW_CELL + half + 0.5).floor().long().clamp(0, VIEW - 1)
            grid[self.index, channel, row * VIEW + col] = valid.float()
        col = (delta[:, :, 0] / VIEW_CELL + half + 0.5).floor().long()
        row = (delta[:, :, 1] / VIEW_CELL + half + 0.5).floor().long()
        shown = active & (col >= 0) & (col < VIEW) & (row >= 0) & (row < VIEW)
        marks = torch.zeros((n, VIEW * VIEW), device=dev)
        marks.scatter_reduce_(1, torch.where(shown, row * VIEW + col, 0), shown.float(), "amax")
        grid[:, 4] = marks
        grid[:, 5] = moving.float()
        shift = torch.where(moving[..., None], (velocity / 5.0).clamp(-1.0, 1.0), 0.0)
        grid[:, 6], grid[:, 7], grid[:, 8] = shift[..., 0], shift[..., 2], shift[..., 1]

        rays = (torch.from_numpy(self.sensed).to(dev) / 12.0).clamp(0.0, 1.0)
        vector = torch.cat([
            raw[:, 3:6], raw[:, 9:12], raw[:, 12:14], *features, rays, clone_features,
            torch.from_numpy(previous).to(dev), targets[0][1].float()[:, None], targets[1][1].float()[:, None],
        ], 1)
        if not need_distance:
            return vector, grid.reshape(n, CHANNELS, VIEW, VIEW), None
        start = self.starts_device[slot]
        aim = torch.where(targets[0][1][:, None], position + targets[0][0], start)
        distance = torch.linalg.norm(aim - position, dim=1)
        return vector, grid.reshape(n, CHANNELS, VIEW, VIEW), distance.cpu().numpy()

    def leg_limit(self, rows, span):
        """Decisions allowed to reach a target `span` meters away."""
        waiting = self.mover_count[rows // self.each] > 0
        return np.minimum(np.maximum(np.where(waiting, MOVER_LEG, LEG_DECISIONS), 45 + 2 * span), 200)

    def starts(self):
        """Each environment's start in the action frame."""
        return np.repeat(self.start_points, self.each, axis=0)

    def close(self):
        for env, root in zip(self.envs, self.roots):
            if env is not None:
                root.close()
                env.close()
        self.pool.shutdown()


class Agent(nn.Module):
    def __init__(self, num_actions: int = 42, vec_dim: int = VEC_DIM, channels: int = CHANNELS):
        super().__init__()
        self.num_actions, self.channels = num_actions, channels
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * (VIEW // 8) ** 2, 256), nn.LayerNorm(256), nn.Tanh())
        self.vector = nn.Sequential(
            nn.Linear(vec_dim, 256), nn.LayerNorm(256), nn.Tanh(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.Tanh())
        self.fusion = nn.Sequential(nn.Linear(512, 384), nn.LayerNorm(384), nn.Tanh())
        self.actor = nn.Linear(384, num_actions)
        self.critic = nn.Linear(384, 1)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(module.weight, gain=2.0 ** 0.5)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, vector, grid):
        z = self.fusion(torch.cat([self.vector(vector), self.cnn(grid[:, : self.channels])], 1))
        return self.actor(z), self.critic(z).squeeze(1)


def load_agent(path, device, channels=None) -> Agent:
    """The agent of a checkpoint; with `channels`, widened with zero weights for the new ones."""
    saved = torch.load(path, map_location=device, weights_only=True)
    state = saved["state_dict"]
    had = saved.get("channels", OLD_CHANNELS)
    agent = Agent(state["actor.bias"].shape[0], channels=channels or had).to(device)
    if agent.channels > had:
        wide = torch.zeros_like(agent.state_dict()["cnn.0.weight"])
        wide[:, :had] = state["cnn.0.weight"]
        state = {**state, "cnn.0.weight": wide}
    agent.load_state_dict(state)
    return agent


def pack(grid):
    """The grid's values in [-1, 1] as bytes."""
    return (grid * 100.0).to(torch.int8)


def unpack(grid):
    return grid.float() / 100.0


def pick_targets(courses, who, origins, alive, rng, spread, far_share=0.05):
    """For each environment in `who`, one of its alive coins, mostly among the nearest to
    `origins`; -1 with none."""
    coins = courses.coin_host[who // courses.each]
    distance = np.linalg.norm(coins - origins[:, None], axis=2)
    distance[~alive] = np.inf
    order = np.argsort(distance, axis=1)
    count = alive.sum(1)
    rank = np.minimum(rng.exponential(spread, len(who)).astype(int), np.maximum(count - 1, 0)) if spread else 0 * count
    far = rng.random(len(who)) < far_share
    rank = np.where(far, (rng.random(len(who)) * np.minimum(count, 30)).astype(int), rank)
    return np.where(count > 0, order[np.arange(len(who)), rank], -1)


class CourseSource:
    """Makes the next level for a slot, and keeps the curriculum's difficulty."""

    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.made = 0
        self.level = args.start_difficulty
        self.base = json.loads(args.base.read_text(encoding="utf-8-sig")) if args.base else None
        self.variant = args.base_variant or (self.base or {}).get("default_variant")

    def adjust(self, reached_share):
        if self.args.difficulty == "curriculum":
            self.level = float(np.clip(self.level + (0.06 if reached_share > 0.85 else
                                                     -0.06 if reached_share < 0.65 else 0.0), 0.1, 1.0))

    def next(self):
        self.made += 1
        seed = self.args.seed * 100_000 + self.made
        full = self.args.source in ("full", "mixed")
        varied = self.args.source == "varied" or (self.args.source == "mixed" and self.made % 2 == 0)
        if varied:
            level, name = cc.vary(self.base, self.variant, seed), f"varied_{seed}"
        else:
            if self.args.difficulty == "uniform":
                difficulty = self.rng.random()
            elif self.args.difficulty == "curriculum":
                difficulty = self.rng.uniform(max(self.level - 0.35, 0.0), self.level)
            else:
                difficulty = float(self.args.difficulty)
            level, name = cc.course(seed, difficulty, full=full), f"course_{seed}"
            if full and self.rng.random() < 0.5:
                # The star early in half the courses, so that heading for it is practised.
                star = next(c for c in level["collectibles"] if c["kind"] == "star")
                asked = star["requires"]["purple_coins"]
                star["requires"]["purple_coins"] = int(self.rng.integers(1, asked + 1))
        if self.args.physics_jitter:
            level = cc.jitter_physics(level, seed, self.args.physics_jitter)
        return level, name, self.variant if varied else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", choices=("generated", "full", "varied", "mixed"), default="generated")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--base", type=Path, help="level to vary (--source varied)")
    parser.add_argument("--base-variant")
    parser.add_argument("--difficulty", default="curriculum", help="curriculum, uniform or a number in [0, 1]")
    parser.add_argument("--start-difficulty", type=float, default=0.25)
    parser.add_argument("--physics-jitter", type=float, default=0.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--envs-per-slot", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--swap-every", type=int, default=2, help="updates between course replacements")
    parser.add_argument("--swap", type=int, default=2, help="courses replaced each time")
    parser.add_argument("--minibatches", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--restart-prob", type=float, default=0.6, help="share of episodes resumed from reached states")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.source in ("mixed", "varied") and not args.base:
        parser.error("varied and mixed training require --base")
    if min(args.slots, args.steps, args.updates, args.minibatches, args.envs_per_slot, args.swap_every) < 1:
        parser.error("batch dimensions and update intervals must be positive")
    if args.steps * args.slots * args.envs_per_slot < args.minibatches:
        parser.error("minibatches exceed the number of decisions")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device

    agent = load_agent(args.resume, device, channels=CHANNELS) if args.resume else Agent().to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    firsts, holds = chaos.action_tables(agent.num_actions)

    source = CourseSource(args)
    courses = Courses(args.slots, args.envs_per_slot, args.run_dir / "levels", device, args.seed)
    for slot in range(args.slots):
        level, name, variant = source.next()
        courses.load(slot, level, variant, name)

    n, each, T = courses.n, courses.each, args.steps
    everyone = np.arange(n)
    first = np.full(n, -1)
    second = np.full(n, -1)
    legs = np.zeros(n, int)
    allowed = np.full(n, LEG_DECISIONS)
    previous = np.zeros((n, 5), np.float32)
    saved = [[] for _ in range(args.slots)]  # states reached on each course

    def aim(i, follow_ok):
        """New first and second targets for the environments `i`."""
        alive = courses.alive.cpu().numpy()[:, :MAX_COINS]
        follow = second[i]
        keep = follow_ok & (follow >= 0) & alive[i, np.maximum(follow, 0)]
        drawn = pick_targets(courses, i, courses.positions()[i], alive[i], rng, 2.0)
        first[i] = np.where(keep, follow, drawn)
        others = alive[i].copy()
        some = first[i] >= 0
        others[np.flatnonzero(some), first[i][some]] = False
        base = courses.coin_host[i // each, np.maximum(first[i], 0)]
        second[i] = np.where(some, pick_targets(courses, i, base, others, rng, 1.5), -1)
        span = np.linalg.norm(base - courses.positions()[i], axis=1)
        legs[i] = 0
        allowed[i] = courses.leg_limit(i, span)

    aim(everyone, np.zeros(n, bool))
    vector, grid, distance = courses.observe(first, second, previous)

    vector_buf = torch.zeros((T, n, VEC_DIM), device=device)
    grid_buf = torch.zeros((T, n, CHANNELS, VIEW, VIEW), dtype=torch.int8, device=device)
    action_buf = torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf, value_buf, reward_buf, done_buf = (torch.zeros((T, n), device=device) for _ in range(4))
    stats = np.zeros((args.slots, 3))  # reached, missed, died since each course was loaded
    window = np.zeros(3)
    seconds_sum, began, next_slot, starred = 0.0, time.perf_counter(), 0, 0
    history = []

    for update in range(1, args.updates + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * max(0.2, 1.0 - (update - 1) / args.updates)
        for t in range(T):
            vector_buf[t], grid_buf[t] = vector, pack(grid)
            with torch.no_grad():
                logits, value = agent(vector, unpack(grid_buf[t]))
                dist = Categorical(logits=logits, validate_args=False)
                action = dist.sample()
                action_buf[t], logp_buf[t], value_buf[t] = action, dist.log_prob(action), value
            chosen = action.cpu().numpy()

            done, died, hurt = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
            for control in range(REPEAT):
                native, term, trunc = courses.step((firsts if control == 0 else holds)[chosen], ~done)
                active = ~done
                died |= active & term & (native < 25.0)
                hurt += active & (native <= -0.5) & ~term
                done |= term | trunc
            previous = firsts[chosen].astype(np.float32)
            legs += 1

            alive = courses.alive.cpu().numpy()
            positions = courses.positions()
            reached = (first >= 0) & ~died & ~alive[everyone, np.maximum(first, 0)]
            target = courses.coin_host[everyone // each, np.maximum(first, 0)]
            target = np.where(first[:, None] >= 0, target, courses.starts())
            now = np.linalg.norm(target - positions, axis=1)
            reward = np.where(done | reached, 0.0, 0.08 * np.clip(distance - now, -2.5, 2.5)) - 0.03
            won = reached & (first == courses.star[everyone // each])
            reward += reached * 1.0 + won * 4.0 - died * 1.5 - hurt * 0.2
            starred += int(won.sum())
            missed = ~reached & ~done & (legs >= allowed)
            reward -= missed * 0.5
            cleared = ~done & ~alive.any(1)  # every coin of the course taken
            done |= missed | cleared
            for column, which in enumerate((reached, missed, died)):
                stats[:, column] += which.reshape(args.slots, each).sum(1)
                window[column] += which.sum()
            seconds_sum += float(legs[reached].sum()) * REPEAT / 30
            reward_buf[t] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done, dtype=torch.float32, device=device)

            offer = reached & ~done & (courses.raw[:, 12] > 0.5) & (rng.random(n) < 0.02)
            for i in np.flatnonzero(offer):
                bank = saved[i // each]
                entry = courses.save_row(int(i))
                if len(bank) < 48:
                    bank.append(entry)
                else:
                    k = int(rng.integers(len(bank)))
                    bank[k][0].close()
                    bank[k] = entry

            if done.any():
                courses.restart(done)
                previous[done] = 0.0
                for i in np.flatnonzero(done & (rng.random(n) < args.restart_prob)):
                    bank = saved[i // each]
                    if bank:
                        courses.load_row(int(i), bank[int(rng.integers(len(bank)))])
            alive = courses.alive.cpu().numpy()
            lost = (second >= 0) & ~alive[everyone, np.maximum(second, 0)]
            fresh = done | reached
            if fresh.any():
                i = np.flatnonzero(fresh)
                aim(i, reached[i] & ~done[i])
            stale = np.flatnonzero(lost & ~fresh)
            if len(stale):
                others = alive[stale].copy()
                others[np.arange(len(stale))[first[stale] >= 0], first[stale][first[stale] >= 0]] = False
                base = courses.coin_host[stale // each, np.maximum(first[stale], 0)]
                second[stale] = pick_targets(courses, stale, base, others, rng, 1.5)
            vector, grid, distance = courses.observe(first, second, previous)

        with torch.no_grad():
            _, next_value = agent(vector, unpack(pack(grid)))
            advantage = torch.zeros_like(reward_buf)
            gae = torch.zeros(n, device=device)
            for t in reversed(range(T)):
                nonterminal = 1.0 - done_buf[t]
                following = next_value if t == T - 1 else value_buf[t + 1]
                delta = reward_buf[t] + 0.99 * following * nonterminal - value_buf[t]
                gae = delta + 0.99 * 0.95 * nonterminal * gae
                advantage[t] = gae
            returns = advantage + value_buf
        flat = [x.reshape(-1, *x.shape[2:]) for x in
                (vector_buf, grid_buf, action_buf, logp_buf, advantage, returns)]
        size = T * n
        batch = size // args.minibatches
        for _ in range(3):
            order = torch.randperm(size, device=device)
            for start in range(0, size, batch):
                pick = order[start : start + batch]
                v, g, a, old, adv, ret = (x[pick] for x in flat)
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                logits, value = agent(v, unpack(g))
                dist = Categorical(logits=logits, validate_args=False)
                ratio = (dist.log_prob(a) - old).exp()
                loss = (-torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                        + 0.5 * (value - ret).pow(2).mean() - 0.01 * dist.entropy().mean())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        if args.swap and update % args.swap_every == 0 and update < args.updates:
            for _ in range(args.swap):
                slot = next_slot % args.slots
                next_slot += 1
                total = stats[slot].sum()
                if total and not courses.names[slot].startswith("varied_"):
                    source.adjust(stats[slot, 0] / total)
                for entry in saved[slot]:
                    entry[0].close()
                saved[slot] = []
                level, name, variant = source.next()
                courses.load(slot, level, variant, name)
                stats[slot] = 0
                mine = np.arange(slot * each, (slot + 1) * each)
                previous[mine] = 0.0
                done_buf[T - 1, mine] = 1.0
                aim(mine, np.zeros(len(mine), bool))
            vector, grid, distance = courses.observe(first, second, previous)

        if update % 5 == 0 or update in (1, args.updates):
            total = max(window.sum(), 1)
            row = {"update": update, "controls": int(update * T * n * REPEAT),
                   "seconds": round(time.perf_counter() - began, 1),
                   "reached": round(window[0] / total, 4), "missed": round(window[1] / total, 4),
                   "died": round(window[2] / total, 4),
                   "seconds_per_target": round(seconds_sum / max(window[0], 1), 3), "stars": starred,
                   "difficulty": (round(source.level, 3) if args.difficulty == "curriculum"
                                  and args.source != "varied" else None), "courses": source.made}
            history.append(row)
            shown = (f"difficulty {row['difficulty']:.2f}" if row["difficulty"] is not None else
                     "varied course" if args.source == "varied" else f"difficulty {args.difficulty}")
            print(f"[upd {update:4d}/{args.updates}] {row['seconds']:7.1f}s | targets: reached {row['reached']:.1%} "
                  f"missed {row['missed']:.1%} died {row['died']:.1%} | {row['seconds_per_target']:.2f} s each "
                  f"| stars {row['stars']} | {shown} | courses {row['courses']}", flush=True)
            window[:] = 0
            seconds_sum, starred = 0.0, 0
            temporary = args.run_dir / "last.pt.tmp"
            torch.save({"state_dict": agent.state_dict(), "vec_dim": VEC_DIM, "channels": agent.channels},
                       temporary)
            temporary.replace(args.run_dir / "last.pt")
            (args.run_dir / "history.json.tmp").write_text(json.dumps(
                {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 "history": history}, indent=1), encoding="utf-8")
            (args.run_dir / "history.json.tmp").replace(args.run_dir / "history.json")
    courses.close()


if __name__ == "__main__":
    main()
