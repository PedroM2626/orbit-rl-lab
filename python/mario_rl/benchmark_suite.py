"""Two-track controlled benchmark task and mathematically invariant reward engine.

Strict reward invariant across EVERY benchmark arm:
- death_penalty == 0.0 (Rust's native -5.0 death/respawn penalty is never used).
- damage_penalty == fixed constant (identical across all arms; not charged on fatal void step).
- goal_reward == fixed constant (identical across all arms).
- step_cost == 0.0 (Rust's native -0.002 step cost is never used).
- ONLY the exploration / route-shaping term varies between conditions.

Track A (`known_route`):
  Reward modes: `waypoint_discrete`, `route_continuous_ratchet`, `route_potential`,
                `smg_rl_recipe`, `mario64ds_rl_recipe`
  Spawn modes:  `full_start`, `random_anchor`, `reverse_curriculum`

Track B (`unknown_route`, zero waypoints/demonstrations in training reward or spawn):
  Reward modes: `sparse_only`, `dist3d_ratchet`, `dist3d_potential`, `novelty_count`,
                `novelty_rnd_ngu`, `go_explore`, `dist3d_plus_novelty`,
                `go_explore_plus_novelty`, `go_explore_plus_dist3d_plus_novelty`
  Spawn modes:  `full_start`, `go_explore_archive`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import BatchEnv
from .rl_task import native_vector_observation
from .wrappers import action_table


KNOWN_ROUTE_REWARDS = (
    "waypoint_discrete",
    "route_continuous_ratchet",
    "route_potential",
    "smg_rl_recipe",
    "mario64ds_rl_recipe",
)

UNKNOWN_ROUTE_REWARDS = (
    "sparse_only",
    "dist3d_ratchet",
    "dist3d_potential",
    "novelty_count",
    "novelty_rnd_ngu",
    "go_explore",
    "dist3d_plus_novelty",
    "go_explore_plus_novelty",
    "go_explore_plus_dist3d_plus_novelty",
)

ALL_REWARD_MODES = KNOWN_ROUTE_REWARDS + UNKNOWN_ROUTE_REWARDS
SPAWN_MODES = ("full_start", "random_anchor", "reverse_curriculum", "go_explore_archive")


@dataclass(frozen=True)
class InvariantRewardContract:
    """Base reward shared identically across every benchmark condition."""

    goal_reward: float = 50.0
    damage_penalty: float = 1.0
    death_penalty: float = 0.0
    step_cost: float = 0.0
    route_total_budget: float = 25.0

    def __post_init__(self):
        if self.death_penalty != 0.0:
            raise ValueError("Benchmark contract enforces death_penalty == 0.0")
        if self.goal_reward <= 0.0 or self.damage_penalty < 0.0 or self.route_total_budget <= 0.0:
            raise ValueError("Invalid invariant reward contract values")


@dataclass
class BenchmarkConfig:
    track: str = "known_route"
    reward_mode: str = "route_continuous_ratchet"
    spawn_mode: str = "full_start"
    obs_mode: str = "lidar"
    action_preset: str = "compact21"
    variant: str = ""
    num_envs: int = 16
    seed: int = 0
    max_episode_steps: int = 2200
    idle_limit: int = 300
    sensor_range: float = 20.0
    # Pixel support (for future pixel replication)
    pixel_size: int = 64
    pixel_stack: int = 4
    pixel_backend: str = "native"
    gpu_sim: bool = False  # step and render on the GPU (mario_rl.gpu)
    avatar_visuals: bool = False
    # Route & exploration hyperparameters
    waypoint_spacing_m: float = 2.5
    corridor_radius_m: float = 6.0
    lookahead_m: float = 12.0
    lookbehind_m: float = 4.0
    num_route_anchors: int = 12
    anchor_segment_steps: int = 600
    # Position novelty (smg-rl style: 200x250x200 u.g. = 2.0x2.5x2.0 m)
    novelty_cell_xz: float = 2.0
    novelty_cell_y: float = 2.5
    novelty_bonus: float = 0.05
    novelty_power: float = 0.5
    novelty_budget: float = 15.0
    smg_novelty_bonus: float = 0.02
    # Go-Explore archive parameters
    go_explore_cell_m: float = 3.0
    go_explore_start_fraction: float = 0.35
    go_explore_interval: int = 12
    go_explore_limit: int = 2048
    go_explore_segment_steps: int = 600
    # RND + NGU curiosity parameters
    rnd_scale: float = 0.05
    rnd_budget: float = 15.0
    rnd_device: str = "cpu"


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a 3D polyline at uniform arc-length `spacing` (meters)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("Polyline requires at least two 3D points")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-4])
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-4:
        raise ValueError("Polyline has zero length")
    marks = np.arange(0.0, total, float(spacing))
    if total - marks[-1] > 1e-4:
        marks = np.append(marks, total)
    out = np.empty((len(marks), 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(marks, cum, pts[:, k])
    return out


def erase_loops(points: np.ndarray, radius: float = 1.5) -> np.ndarray:
    """Remove loops where the recorded path returns within `radius` meters of an earlier point."""
    kept: list[np.ndarray] = []
    for q in np.asarray(points, dtype=np.float64):
        if len(kept) > 2:
            near = np.flatnonzero(
                np.linalg.norm(np.asarray(kept[:-2]) - q, axis=1) < radius
            )
            if len(near):
                kept = kept[: near[0] + 1]
                continue
        kept.append(q)
    return np.asarray(kept, dtype=np.float64)


class PolylineRoute:
    """Ordered 3D polyline matching mario64ds-rl/src/route.py and smg-rl schema 6."""

    def __init__(
        self,
        waypoints: np.ndarray,
        corridor_radius: float = 6.0,
        lookahead: float = 12.0,
        lookbehind: float = 4.0,
    ):
        self.waypoints = np.asarray(waypoints, dtype=np.float64)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3 or len(self.waypoints) < 2:
            raise ValueError("Route needs >= 2 3D waypoints")
        self.seg = np.diff(self.waypoints, axis=0)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        if np.any(self.seg_len <= 0):
            raise ValueError("Consecutive waypoints must be distinct")
        self.seg_len2 = self.seg_len ** 2
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.num_waypoints = len(self.waypoints) - 1
        self.corridor_radius = float(corridor_radius)
        self.corridor_radius2 = self.corridor_radius * self.corridor_radius
        self.lookahead = float(lookahead)
        self.lookbehind = float(lookbehind)

    def _project(self, pos: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
        a = self.waypoints[lo:hi]
        d = self.seg[lo:hi]
        n2 = self.seg_len2[lo:hi]
        t = np.clip(np.einsum("ij,ij->i", pos - a, d) / n2, 0.0, 1.0)
        closest = a + t[:, None] * d
        dist = np.linalg.norm(closest - pos, axis=1)
        i = int(np.argmin(dist))
        return float(self.cum[lo + i] + t[i] * self.seg_len[lo + i]), float(dist[i])

    def locate(self, pos: np.ndarray) -> float | None:
        s, dist = self._project(np.asarray(pos, dtype=np.float64), 0, len(self.seg))
        return s if dist <= self.corridor_radius else None

    def progress(self, pos: np.ndarray, ref_s: float) -> float | None:
        lo = max(int(np.searchsorted(self.cum, ref_s - self.lookbehind, side="right")) - 1, 0)
        hi = int(np.searchsorted(self.cum, ref_s + self.lookahead, side="left"))
        hi = min(max(hi, lo + 1), len(self.seg))
        s, dist = self._project(np.asarray(pos, dtype=np.float64), lo, hi)
        if dist > self.corridor_radius or s > ref_s + self.lookahead:
            return None
        return s

    def progress_batch(self, positions: np.ndarray, ref_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized equivalent of calling `progress(positions[i], ref_s[i])` for all envs."""
        n = len(positions)
        lo = np.maximum(np.searchsorted(self.cum, ref_s - self.lookbehind, side="right") - 1, 0)
        hi = np.minimum(
            np.maximum(np.searchsorted(self.cum, ref_s + self.lookahead, side="left"), lo + 1),
            len(self.seg),
        )
        max_w = int((hi - lo).max())
        offsets = np.arange(max_w, dtype=np.intp)
        seg_idx = np.minimum(lo[:, None] + offsets[None, :], hi[:, None] - 1)
        a = self.waypoints[seg_idx]
        d = self.seg[seg_idx]
        n2 = self.seg_len2[seg_idx]
        diff = positions[:, None, :] - a
        t = np.clip(np.einsum("nwk,nwk->nw", diff, d) / n2, 0.0, 1.0)
        rem = diff - t[:, :, None] * d
        dist2 = np.einsum("nwk,nwk->nw", rem, rem)
        best = np.argmin(dist2, axis=1)
        rows = np.arange(n, dtype=np.intp)
        best_seg = seg_idx[rows, best]
        s = self.cum[best_seg] + t[rows, best] * self.seg_len[best_seg]
        valid = (dist2[rows, best] <= self.corridor_radius2) & (s <= ref_s + self.lookahead)
        return s, valid

    def passed_waypoints(self, old_s: float, new_s: float) -> int:
        if new_s <= old_s:
            return 0
        return int(
            np.searchsorted(self.cum, new_s, side="right")
            - np.searchsorted(self.cum, old_s, side="right")
        )


def build_reference_route_and_anchors(
    level_path: str | Path,
    variant: str,
    sequence_path: str | Path | None = None,
    *,
    spacing_m: float = 2.5,
    corridor_radius_m: float = 6.0,
    lookahead_m: float = 12.0,
    lookbehind_m: float = 4.0,
    num_anchors: int = 12,
    capture_snapshots: bool = True,
    gpu_sim: bool = False,
) -> tuple[PolylineRoute, list[dict], np.ndarray]:
    """Build a verified 3D polyline route + optional exact native anchor snapshots.

    When `sequence_path` is provided, replays the verified sequence once on the simulator
    so snapshots preserve exact moving-platform phases. Otherwise falls back to waypoints
    in the level JSON (without snapshots).
    """
    level_doc = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    chosen = variant or level_doc.get("default_variant", "")
    v_doc = next((v for v in level_doc.get("variants", []) if v["id"] == chosen), None)
    if v_doc is None:
        raise ValueError(f"Unknown variant {chosen!r}")
    goal_id = v_doc.get("goal_star")
    star = next((c for c in level_doc.get("collectibles", []) if c["id"] == goal_id), None)
    if star is None:
        raise ValueError(f"Variant {chosen!r} needs a goal_star collectible")
    goal_pos = np.asarray(star["position"], dtype=np.float64)

    anchors: list[dict] = []
    if sequence_path is not None and Path(sequence_path).is_file():
        seq = json.loads(Path(sequence_path).read_text(encoding="utf-8-sig"))
        controls = np.asarray(seq["controls"], dtype=np.float32)
        raw_pts: list[np.ndarray] = []
        grounded_indices: list[int] = []
        with BatchEnv(level_path, variant=chosen, num_envs=1, seed=0) as env:
            p0 = env.observations[0, :3].astype(np.float64) * 50.0
            raw_pts.append(p0.copy())
            if env.observations[0, 12] > 0.5:
                grounded_indices.append(0)
            for idx, ctrl in enumerate(controls, start=1):
                obs, _, term, trunc, _ = env.step(ctrl[None])
                pos = obs[0, :3].astype(np.float64) * 50.0
                raw_pts.append(pos.copy())
                if obs[0, 12] > 0.5 and not (term[0] or trunc[0]):
                    grounded_indices.append(idx)
                if term[0] or trunc[0]:
                    break
        cleaned = erase_loops(np.asarray(raw_pts, dtype=np.float64), radius=min(1.5, spacing_m * 0.6))
        waypoints = resample_polyline(cleaned, spacing=spacing_m)
        route = PolylineRoute(
            waypoints,
            corridor_radius=corridor_radius_m,
            lookahead=lookahead_m,
            lookbehind=lookbehind_m,
        )
        if capture_snapshots and num_anchors > 0 and grounded_indices:
            # Select `num_anchors` grounded steps evenly spaced in arc length up to 92% of route
            step_arc = {}
            for gi in grounded_indices:
                s = route.locate(raw_pts[gi])
                if s is not None:
                    step_arc[gi] = s
            targets = np.linspace(0.08 * route.length, 0.92 * route.length, num_anchors)
            chosen_steps = []
            for ts in targets:
                if not step_arc:
                    break
                best_step = min(step_arc, key=lambda st: abs(step_arc[st] - ts))
                if best_step not in chosen_steps:
                    chosen_steps.append(best_step)
            chosen_steps.sort()
            if chosen_steps:
                wanted = set(chosen_steps)
                if gpu_sim:  # a snapshot is restored on the side that took it
                    from .gpu import batch_env

                    source = batch_env(level_path, chosen, 1, 0, gpu=True)
                else:
                    source = BatchEnv(level_path, variant=chosen, num_envs=1, seed=0)
                with source as env:
                    if 0 in wanted:
                        anchors.append(
                            {
                                "step": 0,
                                "arc_s": step_arc.get(0, 0.0),
                                "fraction": step_arc.get(0, 0.0) / route.length,
                                "snapshot": env.snapshot(0),
                            }
                        )
                    for idx, ctrl in enumerate(controls, start=1):
                        obs, _, term, trunc, _ = env.step(ctrl[None])
                        if idx in wanted and not (term[0] or trunc[0]):
                            anchors.append(
                                {
                                    "step": idx,
                                    "arc_s": step_arc[idx],
                                    "fraction": step_arc[idx] / route.length,
                                    "snapshot": env.snapshot(0),
                                }
                            )
                        if term[0] or trunc[0]:
                            break
        return route, anchors, goal_pos

    # Fallback: use level waypoints or direct spawn->goal segment
    wps = [w["position"] for w in level_doc.get("waypoints", [])]
    if len(wps) >= 2:
        pts = resample_polyline(np.asarray(wps, dtype=np.float64), spacing=spacing_m)
    else:
        sp = np.asarray(
            (v_doc.get("spawn") or level_doc["spawn"])["position"], dtype=np.float64
        )
        pts = resample_polyline(np.stack([sp, goal_pos]), spacing=spacing_m)
    route = PolylineRoute(
        pts,
        corridor_radius=corridor_radius_m,
        lookahead=lookahead_m,
        lookbehind=lookbehind_m,
    )
    return route, anchors, goal_pos


class ReverseAnchorCurriculum:
    """Regressive curriculum over exact anchor snapshots (goal-end backward to start).

    Samples canonical `full_start` (`-1`) with probability `base_share` from step 0 so
    the policy continually trains on the evaluated start distribution while progressively
    unlocking anchors backward from the goal once the current frontier reaches `threshold`.
    """

    def __init__(
        self,
        num_anchors: int,
        *,
        threshold: float = 0.35,
        window: int = 24,
        min_episodes: int = 12,
        base_share: float = 0.25,
        seed: int = 0,
    ):
        self.num_anchors = int(num_anchors)
        self.threshold = float(threshold)
        self.window = int(window)
        self.min_episodes = int(min_episodes)
        self.base_share = float(base_share)
        self.frontier = 1  # unlocked anchors from the end; num_anchors + 1 means full_start unlocked
        self.history: dict[int, list[bool]] = {i: [] for i in range(-1, self.num_anchors)}
        self.rng = np.random.default_rng(seed)

    @property
    def unlocked_indices(self) -> list[int]:
        if self.frontier > self.num_anchors:
            return [-1] + list(range(self.num_anchors))
        return list(range(self.num_anchors - self.frontier, self.num_anchors))

    @property
    def frontier_index(self) -> int:
        if self.frontier > self.num_anchors:
            return -1
        return self.num_anchors - self.frontier

    def sample(self) -> int:
        """Return anchor index in [0, num_anchors-1], or -1 for canonical full_start."""
        # Always allocate `base_share` of resets to canonical `full_start` from step 0
        # to prevent train/eval distribution mismatch while the backward frontier advances.
        if self.rng.random() < self.base_share:
            return -1
        # Bias 60% of anchor resets toward the current frontier so it unlocks promptly
        # while retaining replay of later stages.
        if self.rng.random() < 0.60:
            return self.frontier_index
        return int(self.rng.choice(self.unlocked_indices))

    def record(self, anchor_idx: int, success: bool) -> bool:
        hist = self.history.setdefault(int(anchor_idx), [])
        hist.append(bool(success))
        if len(hist) > self.window:
            del hist[:-self.window]
        if (
            anchor_idx == self.frontier_index
            and self.frontier <= self.num_anchors
            and len(hist) >= self.min_episodes
            and float(np.mean(hist)) >= self.threshold
        ):
            self.frontier += 1
            return True
        return False


class VectorRNDNGU:
    """Batched RND lifelong novelty x NGU-style episodic kNN novelty (adapted from smg-rl/curiosity.py)."""

    def __init__(
        self,
        obs_dim: int,
        num_envs: int,
        *,
        embed_dim: int = 32,
        neighbors: int = 10,
        capacity: int = 2000,
        rnd_clip: float = 5.0,
        device: str = "cpu",
        seed: int = 0,
    ):
        self.obs_dim = int(obs_dim)
        self.num_envs = int(num_envs)
        self.embed_dim = int(embed_dim)
        self.neighbors = int(neighbors)
        self.capacity = int(capacity)
        self.rnd_clip = float(rnd_clip)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(seed + 7717)

        def _mlp(in_d: int, out_d: int) -> nn.Sequential:
            net = nn.Sequential(
                nn.Linear(in_d, 128),
                nn.ReLU(),
                nn.Linear(128, out_d),
            )
            for p in net.parameters():
                if p.ndim >= 2:
                    nn.init.orthogonal_(p, generator=gen)
                else:
                    nn.init.zeros_(p)
            return net

        self.target = _mlp(self.obs_dim, self.embed_dim).to(self.device).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = _mlp(self.obs_dim, self.embed_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=3e-4)
        self.err_count = 0
        self.err_mean = 0.0
        self.err_m2 = 0.0
        self.memories = [np.empty((self.capacity, self.embed_dim), dtype=np.float32) for _ in range(self.num_envs)]
        self.counts = np.zeros(self.num_envs, dtype=np.int64)
        self.cursors = np.zeros(self.num_envs, dtype=np.int64)
        self.dist_scales = np.full(self.num_envs, -1.0, dtype=np.float64)

    def reset(self, mask: np.ndarray) -> None:
        for i in np.flatnonzero(mask):
            self.counts[i] = 0
            self.cursors[i] = 0
            self.dist_scales[i] = -1.0

    def step(self, observations: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(observations, dtype=torch.float32, device=self.device).clamp(-20.0, 20.0)
        with torch.no_grad():
            tgt = self.target(x)
        pred = self.predictor(x)
        per_env = ((pred - tgt) ** 2).mean(dim=-1)
        loss = per_env.mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), 1.0)
        self.optimizer.step()

        errors = per_env.detach().cpu().numpy()
        embeds = tgt.detach().cpu().numpy()
        rewards = np.zeros(self.num_envs, dtype=np.float64)
        for i in range(self.num_envs):
            err = float(errors[i])
            std = max((self.err_m2 / max(self.err_count - 1, 1)) ** 0.5, 1e-4)
            lifelong = float(np.clip(1.0 + (err - self.err_mean) / std, 1.0, self.rnd_clip))
            self.err_count += 1
            delta = err - self.err_mean
            self.err_mean += delta / self.err_count
            self.err_m2 += delta * (err - self.err_mean)

            emb = embeds[i]
            cnt = int(self.counts[i])
            if cnt == 0:
                episodic = 1.0
            else:
                dists = np.square(self.memories[i][:cnt] - emb).sum(axis=1)
                k = min(self.neighbors, cnt)
                nearest = np.partition(dists, k - 1)[:k]
                mean_d = float(nearest.mean())
                if self.dist_scales[i] < 0:
                    self.dist_scales[i] = max(mean_d, 1e-6)
                else:
                    self.dist_scales[i] = 0.99 * self.dist_scales[i] + 0.01 * mean_d
                norm = np.maximum(nearest / max(self.dist_scales[i], 1e-6) - 0.008, 0.0)
                sim = float(np.sqrt((0.0001 / (norm + 0.0001)).sum()) + 0.001)
                episodic = 0.0 if sim > 3.0 else min(1.0, 1.0 / sim)
            self.memories[i][self.cursors[i]] = emb
            self.cursors[i] = (self.cursors[i] + 1) % self.capacity
            self.counts[i] = min(cnt + 1, self.capacity)
            rewards[i] = episodic * lifelong
        return rewards


class BenchmarkTask:
    """Batched simulator task implementing the Two-Track Benchmark & Invariant Contract."""

    def __init__(
        self,
        level_path: str | Path,
        config: BenchmarkConfig,
        contract: InvariantRewardContract | None = None,
        *,
        route: PolylineRoute | None = None,
        route_anchors: list[dict] | None = None,
        goal_pos: np.ndarray | None = None,
        sequence_path: str | Path | None = None,
    ):
        self.config = config
        self.contract = contract or InvariantRewardContract()
        c = self.config
        if c.track not in ("known_route", "unknown_route"):
            raise ValueError(f"Unknown track {c.track!r}")
        if c.track == "known_route" and c.reward_mode not in KNOWN_ROUTE_REWARDS:
            raise ValueError(f"Track A requires one of {KNOWN_ROUTE_REWARDS}, got {c.reward_mode!r}")
        if c.track == "unknown_route" and c.reward_mode not in UNKNOWN_ROUTE_REWARDS:
            raise ValueError(f"Track B requires one of {UNKNOWN_ROUTE_REWARDS}, got {c.reward_mode!r}")
        if c.spawn_mode not in SPAWN_MODES:
            raise ValueError(f"Unknown spawn_mode {c.spawn_mode!r}")
        if c.track == "unknown_route" and c.spawn_mode in ("random_anchor", "reverse_curriculum"):
            raise ValueError("Track B (unknown_route) cannot use human/route anchor spawns")

        self.level_path = Path(level_path).resolve()
        self.level_sha256 = hashlib.sha256(self.level_path.read_bytes()).hexdigest()
        level_doc = json.loads(self.level_path.read_text(encoding="utf-8-sig"))
        self.variant = c.variant or level_doc.get("default_variant", "")
        self.stage_id = level_doc.get("id", self.level_path.stem)

        # Configure route (used ONLY for training on Track A; read-only evaluation diagnostic on Track B)
        need_route_anchors = c.track == "known_route" and c.spawn_mode in (
            "random_anchor",
            "reverse_curriculum",
        )
        self._owns_anchors = False
        if route is None or goal_pos is None or (need_route_anchors and route_anchors is None):
            corridor = 3.5 if c.reward_mode == "mario64ds_rl_recipe" else c.corridor_radius_m
            la = 6.0 if c.reward_mode == "mario64ds_rl_recipe" else c.lookahead_m
            lb = 3.0 if c.reward_mode == "mario64ds_rl_recipe" else c.lookbehind_m
            built_route, built_anchors, built_goal = build_reference_route_and_anchors(
                self.level_path,
                self.variant,
                sequence_path,
                spacing_m=c.waypoint_spacing_m,
                corridor_radius_m=corridor,
                lookahead_m=la,
                lookbehind_m=lb,
                num_anchors=c.num_route_anchors if need_route_anchors else 0,
                capture_snapshots=need_route_anchors,
                gpu_sim=c.gpu_sim,
            )
            self.route = route if route is not None else built_route
            self.route_anchors = route_anchors if route_anchors is not None else built_anchors
            self._owns_anchors = route_anchors is None
            self.goal = goal_pos if goal_pos is not None else built_goal
        else:
            self.route = route
            self.route_anchors = route_anchors or []
            self.goal = np.asarray(goal_pos, dtype=np.float64)

        if need_route_anchors and not self.route_anchors:
            raise ValueError(f"spawn_mode={c.spawn_mode!r} requires captured route anchor snapshots")

        self.rng = np.random.default_rng(c.seed)
        self.table = action_table(c.action_preset)
        if c.gpu_sim:
            from .gpu import batch_env  # needs PyTorch with CUDA

            self.env = batch_env(self.level_path, self.variant, c.num_envs, c.seed, gpu=True)
        else:
            self.env = BatchEnv(
                self.level_path, variant=self.variant, num_envs=c.num_envs, seed=c.seed
            )
        self.frames = None
        self.gpu_scene = None
        if (c.obs_mode == "pixels" and c.pixel_backend == "cuda" and not c.gpu_sim
                and hasattr(self.env._lib, "mrl_scene")):
            from .gpu_scene import GpuBatchRenderer

            self.gpu_scene = GpuBatchRenderer(self.env, size=c.pixel_size, channels=1)

        # Spawn / curriculum state
        self.curriculum = (
            ReverseAnchorCurriculum(len(self.route_anchors), seed=c.seed)
            if c.spawn_mode == "reverse_curriculum"
            else None
        )
        self.go_explore_enabled = (
            c.spawn_mode == "go_explore_archive" or c.reward_mode.startswith("go_explore")
        )
        self.archive: dict[tuple, dict] = {}
        self.env_anchor_idx = np.full(c.num_envs, -1, dtype=np.int64)
        self.from_archive = np.zeros(c.num_envs, dtype=bool)
        self.env_root_seed = np.full(c.num_envs, int(c.seed), dtype=np.int64)
        self.env_prefix_actions: list[np.ndarray] = [
            np.empty(0, dtype=np.uint8) for _ in range(c.num_envs)
        ]
        self.env_seg_actions: list[list[int]] = [[] for _ in range(c.num_envs)]
        self.discovered_solution: dict | None = None

        # Per-env episode trackers
        pos0 = self.env.observations[:, :3].astype(np.float64) * 50.0
        self.initial_goal_dist = float(max(1.0, np.linalg.norm(pos0[0] - self.goal)))
        _dy_goal = float(self.goal[1]) - float(pos0[0, 1])
        _horiz_goal = float(np.hypot(float(self.goal[0]) - float(pos0[0, 0]), float(self.goal[2]) - float(pos0[0, 2])))
        self.vertical_tower = bool(_dy_goal > 30.0 and _dy_goal > _horiz_goal)
        self.prev_dist = np.linalg.norm(pos0 - self.goal, axis=1)
        self.best_dist = self.prev_dist.copy()
        self.route_best_s = np.array(
            [self.route.locate(p) if self.route.locate(p) is not None else 0.0 for p in pos0],
            dtype=np.float64,
        )
        self.route_last_s = self.route_best_s.copy()
        self.prev_health = self.env.observations[:, 13].astype(np.float64).copy()
        self.lengths = np.zeros(c.num_envs, dtype=np.int64)
        self.idle_steps = np.zeros(c.num_envs, dtype=np.int64)
        self.ep_returns = np.zeros(c.num_envs, dtype=np.float64)
        self.ep_goal_r = np.zeros(c.num_envs, dtype=np.float64)
        self.ep_damage_r = np.zeros(c.num_envs, dtype=np.float64)
        self.ep_route_r = np.zeros(c.num_envs, dtype=np.float64)
        self.ep_explore_r = np.zeros(c.num_envs, dtype=np.float64)
        self.ep_damage_count = np.zeros(c.num_envs, dtype=np.int64)
        self.ep_novelty_paid = np.zeros(c.num_envs, dtype=np.float64)
        self.voxel_visits: list[dict[tuple[int, int, int], int]] = [
            {} for _ in range(c.num_envs)
        ]

        self.stack = None
        if c.obs_mode == "pixels":
            self.stack = np.repeat(self._render(), c.pixel_stack, axis=1)
        self.observation = (
            self.stack.copy() if self.stack is not None else self._vector_obs()
        )
        self.rnd_ngu = (
            VectorRNDNGU(
                int(self.env.observations.shape[1]),
                c.num_envs,
                device=c.rnd_device,
                seed=c.seed,
            )
            if c.reward_mode == "novelty_rnd_ngu"
            else None
        )

        # Initialize spawns for non-full_start regimes on env reset
        if c.spawn_mode in ("random_anchor", "reverse_curriculum") or self.go_explore_enabled:
            for i in range(c.num_envs):
                self._reset_env_slot(i)
            self.observation = (
                self.stack.copy() if self.stack is not None else self._vector_obs()
            )

        self.total_steps = 0
        self.transitions = 0
        self.stats = {
            "full_start_episodes": 0,
            "full_start_successes": 0,
            "assisted_episodes": 0,
            "assisted_successes": 0,
            "full_start_best_route_frac": 0.0,
            "full_start_best_goal_dist_m": float(self.best_dist.min()),
            "overall_best_route_frac": 0.0,
        }

    def _render(self) -> np.ndarray:
        if self.gpu_scene is not None:
            return self.gpu_scene.render().cpu().numpy()
        self.frames = self.env.render(
            self.config.pixel_size, self.config.pixel_size, 1, out=self.frames
        )
        return self.frames.transpose(0, 3, 1, 2)

    def _vector_obs(self) -> np.ndarray:
        return native_vector_observation(
            self.env, self.config.obs_mode, sensor_range=self.config.sensor_range
        )

    def _offer_archive(self, i: int, pos: np.ndarray, dist: float) -> None:
        c = self.config
        key = (
            int(np.floor(pos[0] / c.go_explore_cell_m)),
            int(np.floor(pos[1] / c.go_explore_cell_m)),
            int(np.floor(pos[2] / c.go_explore_cell_m)),
            bool(self.env.observations[i, 12] > 0.5),
        )
        old = self.archive.get(key)
        hp = float(self.env.observations[i, 13])
        elapsed = float(self.env.observations[i, 17])
        if old is not None:
            if "dist3d" in c.reward_mode:
                if dist >= old["dist"] - 0.15 and (hp < old["hp"] or (hp == old["hp"] and elapsed >= old["elapsed"])):
                    return
                if dist > old["dist"] + 0.25:
                    return
            elif hp < old["hp"] or (hp == old["hp"] and elapsed >= old["elapsed"]):
                return
        if old is None and len(self.archive) >= c.go_explore_limit:
            if "dist3d" in c.reward_mode:
                worst_key = max(self.archive, key=lambda k: self.archive[k]["dist"])
                if dist >= self.archive[worst_key]["dist"]:
                    return
                self.archive.pop(worst_key)["snapshot"].close()
            else:
                return
        snap = self.env.snapshot(i)
        chosen = old["chosen"] if old else 0
        if old is not None:
            old["snapshot"].close()
        full_acts = (
            np.concatenate([self.env_prefix_actions[i], np.asarray(self.env_seg_actions[i], dtype=np.uint8)])
            if self.env_seg_actions[i]
            else self.env_prefix_actions[i].copy()
        )
        self.archive[key] = {
            "snapshot": snap,
            "dist": float(dist),
            "y": float(pos[1]),
            "hp": hp,
            "elapsed": elapsed,
            "chosen": chosen,
            "root_seed": int(self.env_root_seed[i]),
            "actions": full_acts,
        }

    def _reset_env_slot(self, i: int) -> None:
        c = self.config
        mask = np.arange(c.num_envs) == i
        anchor_idx = -1
        used_archive = False

        if c.spawn_mode == "full_start" and not self.go_explore_enabled:
            self.env.reset_done(mask, seed=int(self.rng.integers(2**63)))
        elif c.spawn_mode == "random_anchor":
            # Uniform over canonical start (-1) + all route anchors (0..K-1)
            choice = int(self.rng.integers(-1, len(self.route_anchors)))
            if choice < 0:
                self.env.reset_done(mask, seed=int(self.rng.integers(2**63)))
            else:
                self.env.restore(self.route_anchors[choice]["snapshot"], mask)
                anchor_idx = choice
        elif c.spawn_mode == "reverse_curriculum":
            choice = self.curriculum.sample()
            if choice < 0:
                self.env.reset_done(mask, seed=int(self.rng.integers(2**63)))
            else:
                self.env.restore(self.route_anchors[choice]["snapshot"], mask)
                anchor_idx = choice
        elif self.go_explore_enabled:
            use_arc = bool(self.archive) and self.rng.random() >= c.go_explore_start_fraction
            if use_arc:
                entries = list(self.archive.values())
                chosen_counts = np.array([e["chosen"] for e in entries], dtype=np.float64)
                # Mix frontier-focused (closest to goal & highest altitude) with pure under-visited
                # exploration so Go-Explore escapes both horizontal gaps and spiral vertical walls.
                if "dist3d" in c.reward_mode:
                    u = self.rng.random()
                    if self.vertical_tower and len(entries) > 64:
                        if u < 0.70:
                            ys = np.array([e.get("y", -999.0) for e in entries], dtype=np.float64)
                            top_idx = np.argpartition(-ys, 63)[:64]
                            w = 1.0 / (1.0 + chosen_counts[top_idx])
                            entry = entries[int(top_idx[int(self.rng.choice(len(top_idx), p=w / w.sum()))])]
                        else:
                            weights = 1.0 / (1.0 + chosen_counts)
                            entry = entries[int(self.rng.choice(len(entries), p=weights / weights.sum()))]
                    elif len(entries) > 64 and u < 0.45:
                        dists = np.array([e["dist"] for e in entries], dtype=np.float64)
                        top_idx = np.argpartition(dists, 63)[:64]
                        w = 1.0 / np.sqrt(1.0 + chosen_counts[top_idx])
                        entry = entries[int(top_idx[int(self.rng.choice(len(top_idx), p=w / w.sum()))])]
                    elif len(entries) > 64 and u < 0.70:
                        ys = np.array([e.get("y", 0.0) for e in entries], dtype=np.float64)
                        top_idx = np.argpartition(-ys, 63)[:64]
                        w = 1.0 / np.sqrt(1.0 + chosen_counts[top_idx])
                        entry = entries[int(top_idx[int(self.rng.choice(len(top_idx), p=w / w.sum()))])]
                    else:
                        weights = 1.0 / (1.0 + chosen_counts)
                        entry = entries[int(self.rng.choice(len(entries), p=weights / weights.sum()))]
                else:
                    weights = 1.0 / np.sqrt(1.0 + chosen_counts)
                    entry = entries[int(self.rng.choice(len(entries), p=weights / weights.sum()))]
                self.env.restore(entry["snapshot"], mask)
                entry["chosen"] += 1
                used_archive = True
                self.env_root_seed[i] = int(entry["root_seed"])
                self.env_prefix_actions[i] = entry["actions"]
                self.env_seg_actions[i] = []
            else:
                rseed = int(self.rng.integers(2**31))
                self.env.reset_done(mask, seed=rseed)
                self.env_root_seed[i] = rseed
                self.env_prefix_actions[i] = np.empty(0, dtype=np.uint8)
                self.env_seg_actions[i] = []
        else:
            rseed = int(self.rng.integers(2**31))
            self.env.reset_done(mask, seed=rseed)
            self.env_root_seed[i] = rseed
            self.env_prefix_actions[i] = np.empty(0, dtype=np.uint8)
            self.env_seg_actions[i] = []

        self.env_anchor_idx[i] = anchor_idx
        self.from_archive[i] = used_archive
        pos = self.env.observations[i, :3].astype(np.float64) * 50.0
        dist = float(np.linalg.norm(pos - self.goal))
        self.prev_dist[i] = dist
        self.best_dist[i] = dist
        s0 = self.route.locate(pos)
        if s0 is None and anchor_idx >= 0:
            s0 = float(self.route_anchors[anchor_idx]["arc_s"])
        self.route_best_s[i] = float(s0) if s0 is not None else 0.0
        self.route_last_s[i] = self.route_best_s[i]
        self.prev_health[i] = float(self.env.observations[i, 13])
        self.lengths[i] = 0
        self.idle_steps[i] = 0
        self.ep_returns[i] = 0.0
        self.ep_goal_r[i] = 0.0
        self.ep_damage_r[i] = 0.0
        self.ep_route_r[i] = 0.0
        self.ep_explore_r[i] = 0.0
        self.ep_damage_count[i] = 0
        self.ep_novelty_paid[i] = 0.0
        self.voxel_visits[i].clear()

    def _voxel_novelty(self, i: int, pos: np.ndarray, grounded: bool, bonus: float, budget: float) -> float:
        if not grounded:
            return 0.0
        c = self.config
        key = (
            int(np.floor(pos[0] / c.novelty_cell_xz)),
            int(np.floor(pos[1] / c.novelty_cell_y)),
            int(np.floor(pos[2] / c.novelty_cell_xz)),
        )
        visits = self.voxel_visits[i].get(key, 0) + 1
        self.voxel_visits[i][key] = visits
        raw = bonus / (visits ** c.novelty_power)
        rem = max(0.0, budget - self.ep_novelty_paid[i])
        paid = min(raw, rem)
        self.ep_novelty_paid[i] += paid
        return paid

    def step(self, labels: np.ndarray):
        c = self.config
        k = self.contract
        state = self.observation.copy()
        if self.go_explore_enabled:
            for i in range(c.num_envs):
                self.env_seg_actions[i].append(int(labels[i]))
        _, _, term, trunc, _ = self.env.step(self.table[labels])
        term = term.copy()
        trunc = trunc.copy()

        obs_vec = self.env.observations.copy()
        pos = obs_vec[:, :3].astype(np.float64) * 50.0
        dist = np.linalg.norm(pos - self.goal, axis=1)
        grounded = obs_vec[:, 12] > 0.5
        health = obs_vec[:, 13].astype(np.float64)

        success = np.zeros(c.num_envs, dtype=bool)
        for i in np.flatnonzero(term | trunc):
            success[i] = bool(self.env.state(int(i))["success"])

        # Invariant base rewards: goal (+50), damage (-1 per HP lost on non-fatal steps), death (0.0!)
        r_goal = np.where(success, k.goal_reward, 0.0)
        hp_lost = np.maximum(0.0, np.round((self.prev_health - health) * 8.0))
        # Do not charge damage penalty on the fatal void-death step (matches smg-rl)
        hp_lost = np.where(term & ~success, 0.0, hp_lost)
        r_damage = -k.damage_penalty * hp_lost
        self.prev_health = health.copy()
        self.ep_damage_count += hp_lost.astype(np.int64)

        # Route / exploration shaping (ONLY term that varies across arms)
        r_route = np.zeros(c.num_envs, dtype=np.float64)
        r_explore = np.zeros(c.num_envs, dtype=np.float64)
        rnd_raw = (
            self.rnd_ngu.step(obs_vec.reshape(c.num_envs, -1))
            if self.rnd_ngu is not None
            else None
        )

        mode = c.reward_mode
        wp_bonus = k.route_total_budget / max(1, self.route.num_waypoints)
        alive_arr = ~(term | trunc)

        # Vectorized read-only diagnostic route progress for all envs at once
        s_cur_all, s_valid_all = self.route.progress_batch(pos, self.route_best_s)
        old_best_s_all = self.route_best_s.copy()
        old_last_s_all = self.route_last_s.copy()
        valid_alive = s_valid_all & alive_arr
        improved_s = valid_alive & (s_cur_all > old_best_s_all)
        self.route_best_s = np.where(improved_s, s_cur_all, self.route_best_s)
        self.route_last_s = np.where(valid_alive, s_cur_all, self.route_last_s)
        progressed_arr = improved_s.copy()

        # Vectorized Track A / Track B reward shaping
        if mode == "waypoint_discrete":
            if improved_s.any():
                idx_imp = np.flatnonzero(improved_s)
                passed = np.searchsorted(self.route.cum, s_cur_all[idx_imp], side="right") - np.searchsorted(
                    self.route.cum, old_best_s_all[idx_imp], side="right"
                )
                r_route[idx_imp] = passed * wp_bonus
        elif mode in ("route_continuous_ratchet", "mario64ds_rl_recipe"):
            if improved_s.any():
                r_route[improved_s] = (
                    k.route_total_budget * (s_cur_all[improved_s] - old_best_s_all[improved_s]) / self.route.length
                )
        elif mode == "route_potential":
            if valid_alive.any():
                r_route[valid_alive] = (
                    k.route_total_budget * (s_cur_all[valid_alive] - old_last_s_all[valid_alive]) / self.route.length
                )
        elif mode == "smg_rl_recipe":
            if improved_s.any():
                idx_imp = np.flatnonzero(improved_s)
                passed = np.searchsorted(self.route.cum, s_cur_all[idx_imp], side="right") - np.searchsorted(
                    self.route.cum, old_best_s_all[idx_imp], side="right"
                )
                r_route[idx_imp] = passed * wp_bonus
            for i in np.flatnonzero(alive_arr & grounded):
                idx = int(i)
                r_explore[idx] = self._voxel_novelty(
                    idx, pos[idx], True, c.smg_novelty_bonus, c.novelty_budget
                )
        elif mode in ("dist3d_ratchet", "dist3d_plus_novelty", "go_explore_plus_dist3d_plus_novelty"):
            dist_imp = alive_arr & grounded & (dist < self.best_dist)
            if dist_imp.any():
                gain = self.best_dist[dist_imp] - dist[dist_imp]
                r_explore[dist_imp] += k.route_total_budget * gain / self.initial_goal_dist
                self.best_dist[dist_imp] = dist[dist_imp]
                progressed_arr |= dist_imp
            if "novelty" in mode:
                for i in np.flatnonzero(alive_arr & grounded):
                    idx = int(i)
                    r_explore[idx] += self._voxel_novelty(
                        idx, pos[idx], True, c.novelty_bonus, c.novelty_budget
                    )
        elif mode == "dist3d_potential":
            if alive_arr.any():
                delta = np.clip(self.prev_dist[alive_arr] - dist[alive_arr], -4.0, 4.0)
                r_explore[alive_arr] = k.route_total_budget * delta / self.initial_goal_dist
                dist_imp = alive_arr & grounded & (dist < self.best_dist)
                if dist_imp.any():
                    self.best_dist[dist_imp] = dist[dist_imp]
                    progressed_arr |= dist_imp
        elif mode in ("novelty_count", "go_explore_plus_novelty"):
            for i in np.flatnonzero(alive_arr & grounded):
                idx = int(i)
                val = self._voxel_novelty(idx, pos[idx], True, c.novelty_bonus, c.novelty_budget)
                r_explore[idx] = val
                if val > 0:
                    progressed_arr[idx] = True
        elif mode == "novelty_rnd_ngu":
            if rnd_raw is not None:
                rem = np.maximum(0.0, c.rnd_budget - self.ep_novelty_paid)
                paid = np.where(alive_arr, np.minimum(rnd_raw * c.rnd_scale, rem), 0.0)
                self.ep_novelty_paid += paid
                r_explore += paid
        elif mode in ("sparse_only", "go_explore"):
            pass

        dist_imp_extra = alive_arr & grounded & (dist < self.best_dist)
        if dist_imp_extra.any():
            self.best_dist[dist_imp_extra] = dist[dist_imp_extra]
            if c.track == "unknown_route":
                progressed_arr |= dist_imp_extra

        self.prev_dist[:] = dist
        self.lengths += 1
        self.idle_steps = np.where(progressed_arr, 0, self.idle_steps + 1)

        assisted_arr = (self.env_anchor_idx >= 0) | self.from_archive
        seg_limit = np.where(
            self.from_archive,
            c.go_explore_segment_steps,
            np.where(self.env_anchor_idx >= 0, c.anchor_segment_steps, c.max_episode_steps),
        )
        trunc_cond = self.lengths >= seg_limit
        if c.idle_limit > 0:
            trunc_cond |= self.idle_steps >= c.idle_limit
        trunc |= (~term) & trunc_cond

        fracs = self.route_best_s / self.route.length
        max_frac = float(fracs.max())
        if max_frac > self.stats["overall_best_route_frac"]:
            self.stats["overall_best_route_frac"] = max_frac
        full_mask = ~assisted_arr
        if full_mask.any():
            max_full_frac = float(fracs[full_mask].max())
            if max_full_frac > self.stats["full_start_best_route_frac"]:
                self.stats["full_start_best_route_frac"] = max_full_frac
            min_full_dist = float(dist[full_mask].min())
            if min_full_dist < self.stats["full_start_best_goal_dist_m"]:
                self.stats["full_start_best_goal_dist_m"] = min_full_dist

        reward = (r_goal + r_damage + r_route + r_explore).astype(np.float32)
        self.ep_returns += reward
        self.ep_goal_r += r_goal
        self.ep_damage_r += r_damage
        self.ep_route_r += r_route
        self.ep_explore_r += r_explore
        self.total_steps += 1
        self.transitions += c.num_envs

        alive_mask = ~(term | trunc)
        if self.go_explore_enabled and self.total_steps % c.go_explore_interval == 0:
            for i in np.flatnonzero(alive_mask):
                self._offer_archive(int(i), pos[i], float(dist[i]))

        if self.stack is not None:
            self.stack[:, :-1] = self.stack[:, 1:]
            self.stack[:, -1:] = self._render()
        successor = self.stack.copy() if self.stack is not None else self._vector_obs()

        done_mask = term | trunc
        any_done = bool(done_mask.any())
        ended = []
        if any_done:
            for i in np.flatnonzero(done_mask):
                idx = int(i)
                assisted = bool(self.env_anchor_idx[idx] >= 0 or self.from_archive[idx])
                kind = "assisted" if assisted else "full_start"
                self.stats[f"{kind}_episodes"] += 1
                self.stats[f"{kind}_successes"] += int(success[idx])
                if self.go_explore_enabled and bool(success[idx]):
                    full_acts = (
                        np.concatenate(
                            [self.env_prefix_actions[idx], np.asarray(self.env_seg_actions[idx], dtype=np.uint8)]
                        )
                        if self.env_seg_actions[idx]
                        else self.env_prefix_actions[idx].copy()
                    )
                    if self.discovered_solution is None or len(full_acts) < int(self.discovered_solution["steps"]):
                        self.discovered_solution = {
                            "root_seed": int(self.env_root_seed[idx]),
                            "actions": full_acts.copy(),
                            "steps": int(len(full_acts)),
                            "kind": kind,
                            "transitions_at_discovery": int(self.transitions),
                            "archive_cells": int(len(self.archive)),
                        }
                if self.curriculum is not None:
                    self.curriculum.record(int(self.env_anchor_idx[idx]), bool(success[idx]))
                ended.append(
                    {
                        "kind": kind,
                        "anchor_idx": int(self.env_anchor_idx[idx]),
                        "success": bool(success[idx]),
                        "steps": int(self.lengths[idx]),
                        "return": float(self.ep_returns[idx]),
                        "goal_reward": float(self.ep_goal_r[idx]),
                        "damage_reward": float(self.ep_damage_r[idx]),
                        "route_reward": float(self.ep_route_r[idx]),
                        "explore_reward": float(self.ep_explore_r[idx]),
                        "damage_count": int(self.ep_damage_count[idx]),
                        "route_progress": float(self.route_best_s[idx] / self.route.length),
                        "best_goal_dist_m": float(self.best_dist[idx]),
                    }
                )
                self._reset_env_slot(idx)

            if self.rnd_ngu is not None:
                self.rnd_ngu.reset(done_mask)
            if self.stack is not None:
                images = self._render()
                self.stack[done_mask] = np.repeat(images[done_mask], c.pixel_stack, axis=1)
                self.observation = self.stack.copy()
            else:
                self.observation = self._vector_obs()
        else:
            # No env reset occurred: successor is already the exact current observation.
            self.observation = successor
        return state, reward, successor, term, trunc, ended

    def metrics(self) -> dict:
        out = {
            **self.stats,
            "transitions": self.transitions,
            "archive_cells": len(self.archive),
        }
        if self.curriculum is not None:
            out["curriculum_frontier"] = self.curriculum.frontier
            out["curriculum_unlocked"] = len(self.curriculum.unlocked_indices)
        return out

    def close(self) -> None:
        for entry in self.archive.values():
            entry["snapshot"].close()
        self.archive.clear()
        if self._owns_anchors:
            for anc in self.route_anchors:
                anc["snapshot"].close()
            self.route_anchors.clear()
        self.env.close()

    def __enter__(self) -> "BenchmarkTask":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def evaluate_policy_full_start(
    act_fn: Callable[[np.ndarray], np.ndarray],
    level_path: str | Path,
    variant: str,
    route: PolylineRoute,
    goal_pos: np.ndarray,
    config: BenchmarkConfig,
    contract: InvariantRewardContract,
    *,
    episodes: int = 8,
    eval_seed: int = 1000,
    reset_fn: Callable[[np.ndarray], None] | None = None,
) -> dict:
    """Frozen evaluation strictly from canonical full_start using the invariant base contract."""
    table = action_table(config.action_preset)
    goal = np.asarray(goal_pos, dtype=np.float64)
    with BatchEnv(level_path, variant=variant, num_envs=episodes, seed=eval_seed) as env:
        frames = None
        stack = None
        if config.obs_mode == "pixels":
            frames = env.render(config.pixel_size, config.pixel_size, 1, out=frames)
            stack = np.repeat(frames.transpose(0, 3, 1, 2), config.pixel_stack, axis=1)
        if reset_fn is not None:
            reset_fn(np.ones(episodes, dtype=bool))

        active = np.ones(episodes, dtype=bool)
        pos0 = env.observations[:, :3].astype(np.float64) * 50.0
        best_dist = np.linalg.norm(pos0 - goal, axis=1)
        route_best = np.array(
            [route.locate(p) if route.locate(p) is not None else 0.0 for p in pos0],
            dtype=np.float64,
        )
        prev_hp = env.observations[:, 13].astype(np.float64).copy()
        steps = np.zeros(episodes, dtype=np.int64)
        base_returns = np.zeros(episodes, dtype=np.float64)
        damages = np.zeros(episodes, dtype=np.int64)
        successes = np.zeros(episodes, dtype=bool)
        idle = np.zeros(episodes, dtype=np.int64)

        for _ in range(config.max_episode_steps):
            if not active.any():
                break
            obs = (
                stack.copy()
                if stack is not None
                else native_vector_observation(
                    env, config.obs_mode, sensor_range=config.sensor_range
                )
            )
            labels = np.asarray(act_fn(obs), dtype=np.int64)
            _, _, term, trunc, _ = env.step(table[labels])
            vec = env.observations
            pos = vec[:, :3].astype(np.float64) * 50.0
            dist = np.linalg.norm(pos - goal, axis=1)
            hp = vec[:, 13].astype(np.float64)

            if stack is not None:
                frames = env.render(config.pixel_size, config.pixel_size, 1, out=frames)
                stack[:, :-1] = stack[:, 1:]
                stack[:, -1:] = frames.transpose(0, 3, 1, 2)

            for i in np.flatnonzero(active):
                idx = int(i)
                steps[idx] += 1
                succ = bool(env.state(idx)["success"]) if (term[idx] or trunc[idx]) else False
                if succ:
                    successes[idx] = True
                    base_returns[idx] += contract.goal_reward
                lost = max(0.0, round((prev_hp[idx] - hp[idx]) * 8.0))
                if term[idx] and not succ:
                    lost = 0.0
                if lost > 0:
                    damages[idx] += int(lost)
                    base_returns[idx] -= contract.damage_penalty * lost
                prev_hp[idx] = hp[idx]

                progressed = False
                if not (term[idx] or trunc[idx]):
                    s_cur = route.progress(pos[idx], route_best[idx])
                    if s_cur is not None and s_cur > route_best[idx]:
                        route_best[idx] = s_cur
                        progressed = True
                    if vec[idx, 12] > 0.5 and dist[idx] < best_dist[idx]:
                        best_dist[idx] = dist[idx]
                        progressed = True
                idle[idx] = 0 if progressed else idle[idx] + 1
                if term[idx] or trunc[idx] or (config.idle_limit > 0 and idle[idx] >= config.idle_limit):
                    active[idx] = False

        route_fracs = route_best / route.length
        clean = int(np.sum(successes & (damages == 0)))
        return {
            "episodes": int(episodes),
            "successes": int(successes.sum()),
            "success_rate": float(successes.mean()),
            "clean_successes": clean,
            "mean_return": float(base_returns.mean()),
            "mean_steps": float(steps.mean()),
            "mean_route_progress": float(route_fracs.mean()),
            "max_route_progress": float(route_fracs.max()),
            "best_goal_dist_m": float(best_dist.min()),
            "mean_best_goal_dist_m": float(best_dist.mean()),
            "mean_damage": float(damages.mean()),
            "per_episode_route_progress": [round(float(x), 4) for x in route_fracs],
            "per_episode_success": [bool(x) for x in successes],
        }
