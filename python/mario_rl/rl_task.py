"""Frozen, demonstration-free task shared by controlled PPO/value comparisons.

The collector returns the actual successor before any reset. Both algorithms see
the same actions, reward transforms and optional self-discovered snapshot starts.
The source level is copied into a new run directory, never modified in place.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .env import BatchEnv
from .observation_randomization import PixelRandomizer
from .wrappers import action_table

DEFAULT_REWARD = {
    "goal_progress": {"mode": "best", "weight": 0.0001, "clamp": 2},
    "novelty": {
        "cell": 2,
        "vertical_cell": 2,
        "bonus": 0.02,
        "budget": 3,
        "grounded_only": True,
    },
    "idle_steps": 300,
}


def initial_control_history(mode, num_envs, action_dim):
    """Previous requested policy input, never post-corruption actuator feedback."""
    if mode not in ("none", "zero", "requested"):
        raise ValueError("Choose action_history none, zero or requested")
    return None if mode == "none" else np.zeros((num_envs, action_dim), np.float32)


def native_vector_observation(env, mode, *, sensor_range=20.0, last_controls=None):
    """The identical native feature layout for collection and frozen evaluation."""
    if mode == "vector":
        observation = env.observations.copy()
    elif mode not in ("features", "avatar", "lidar"):
        raise ValueError("Choose vector, features, avatar or lidar observations")
    else:
        parts = [env.observations, env.state_features()]
        if mode in ("avatar", "lidar"):
            parts.append(env.avatar_features())
        if mode == "lidar":
            parts.append(env.sense(max_distance=sensor_range) / sensor_range)
        observation = np.concatenate(parts, axis=1)
    if last_controls is None:
        return observation
    controls = np.asarray(last_controls, dtype=np.float32)
    if (controls.ndim != 2 or controls.shape[0] != env.num_envs or controls.shape[1] not in (5, 8)
            or not np.isfinite(controls).all() or (np.abs(controls) > 1).any()):
        raise ValueError("Previous requested controls need shape (num_envs, 5 or 8) in [-1,1]")
    return np.concatenate([observation, controls], axis=1)


@dataclass
class TaskConfig:
    variant: str = ""
    num_envs: int = 16
    observation: str = "vector"
    action_preset: str = "compact21"
    size: int = 64
    stack: int = 4
    seed: int = 0
    start_fraction: float = 0.5
    archive_cell: float = 4.0
    archive_interval: int = 16
    archive_limit: int = 2048
    segment: int = 600
    grounded_progress: float = 0.1
    death_penalty: float = 1.0
    damage_penalty: float = 1.0
    idle_penalty: float = 1.0
    success_bonus: float = 0.0
    visual_randomization: bool = False
    pixel_backend: str = "native"
    avatar_visuals: bool = False
    sensor_range: float = 20.0
    action_noise: float = 0.0
    action_history: str = "none"
    gpu_sim: bool = False  # step and render on the GPU (mario_rl.gpu)


def freeze_level(source, output, config, reward=None):
    data = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    chosen = config.variant or data.get("default_variant", "")
    variants = data.get("variants", [])
    selected = next((v for v in variants if v["id"] == chosen), None)
    if selected is None:
        raise ValueError("Choose an existing level variant")
    if (
        data.get("waypoints")
        or (data.get("reward") or {}).get("route")
        or any((v.get("reward") or {}).get("route") for v in variants)
    ):
        raise ValueError(
            "Controlled pure-RL tasks reject waypoints and demonstration routes"
        )
    data.pop("reward", None)
    selected["reward"] = DEFAULT_REWARD if reward is None else reward
    if config.avatar_visuals:
        data["avatar_visuals"] = True
    payload = (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    Path(output).write_bytes(payload)
    goal = selected.get("goal_star")
    star = next((c for c in data.get("collectibles", []) if c["id"] == goal), None)
    if star is None:
        raise ValueError("The task needs an explicit goal star")
    return (
        chosen,
        np.asarray(star["position"], dtype=np.float64),
        hashlib.sha256(payload).hexdigest(),
    )


class RLTask:
    def __init__(self, source, directory, config=None, reward=None):
        self.config = config or TaskConfig()
        c = self.config
        numbers = (
            c.start_fraction,
            c.archive_cell,
            c.grounded_progress,
            c.death_penalty,
            c.damage_penalty,
            c.idle_penalty,
            c.success_bonus,
        )
        if not np.isfinite(numbers).all() or min(numbers[2:]) < 0:
            raise ValueError("Task rewards and limits must be finite and nonnegative")
        if (
            c.num_envs < 1
            or c.observation not in ("vector", "pixels", "features", "avatar", "lidar")
            or min(c.size, c.stack, c.archive_interval, c.archive_limit, c.segment) < 1
            or c.archive_cell <= 0
            or not 0 <= c.start_fraction <= 1
        ):
            raise ValueError("Invalid task configuration")
        if c.visual_randomization and c.observation != "pixels":
            raise ValueError("Visual domain randomization requires pixel observations")
        if c.avatar_visuals and c.observation != "pixels":
            raise ValueError("avatar_visuals requires pixel observations")
        if c.pixel_backend not in ("native", "cuda", "cuda-reference"):
            raise ValueError("Choose pixel_backend native, cuda or cuda-reference")
        if c.pixel_backend in ("cuda", "cuda-reference") and c.observation != "pixels":
            raise ValueError("CUDA pixel backend requires pixel observations")
        if c.action_history not in ("none", "zero", "requested") or c.action_history != "none" and c.observation == "pixels":
            raise ValueError("Action history requires vector observations and mode none, zero or requested")
        if not np.isfinite(c.sensor_range) or not 0 < c.sensor_range <= 10000:
            raise ValueError("Use finite sensor_range in (0,10000]")
        if not np.isfinite(c.action_noise) or not 0 <= c.action_noise <= 1:
            raise ValueError("Use finite action_noise in [0,1]")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.level = self.directory / "level.json"
        self.variant, self.goal, self.level_hash = freeze_level(
            source, self.level, c, reward
        )
        document = json.loads(self.level.read_text())
        self.frozen_reward = next(
            v["reward"] for v in document["variants"] if v["id"] == self.variant
        )
        self.rng = np.random.default_rng(c.seed)
        self.action_rng = np.random.default_rng(np.random.SeedSequence([c.seed, 0xA710]))
        self.random_action_draws = self.changed_action_labels = 0
        self.table = action_table(c.action_preset)
        self.previous_controls = initial_control_history(c.action_history, c.num_envs, self.table.shape[1])
        self.archive = {}
        if c.gpu_sim:
            from .gpu import batch_env  # needs PyTorch with CUDA

            self.env = batch_env(self.level, self.variant, c.num_envs, c.seed, gpu=True)
        else:
            self.env = BatchEnv(
                self.level, variant=self.variant, num_envs=c.num_envs, seed=c.seed
            )
        self.frames = None
        self.gpu_scene = None
        self.gpu_renderer = None
        if c.gpu_sim:
            pass  # `env.render` already draws on the GPU
        elif c.observation == "pixels" and c.pixel_backend == "cuda" and hasattr(self.env._lib, "mrl_scene"):
            from .gpu_scene import GpuBatchRenderer

            self.gpu_scene = GpuBatchRenderer(self.env, size=c.size, channels=1)
        elif c.observation == "pixels" and c.pixel_backend in ("cuda", "cuda-reference"):
            from .pixels import PixelRenderer

            self.gpu_renderer = PixelRenderer(
                self.level, variant=self.variant, size=(c.size, c.size), backend="cuda"
            )
        self.pixel_randomizer = (
            PixelRandomizer(c.num_envs, 1, seed=c.seed)
            if c.visual_randomization
            else None
        )
        self.from_archive = np.zeros(c.num_envs, dtype=bool)
        self.lengths = np.zeros(c.num_envs, dtype=np.int64)
        self.returns = np.zeros(c.num_envs, dtype=np.float64)
        self.best = np.linalg.norm(
            self.env.observations[:, :3] * 50 - self.goal, axis=1
        )
        self.health = self.env.observations[:, 13].copy()
        self.total = self.transitions = 0
        self.stats = {
            "full_start_episodes": 0,
            "full_start_successes": 0,
            "archive_episodes": 0,
            "archive_successes": 0,
        }
        self.full_start_best_distance = float(self.best.min())
        self.archive_best_distance = float(self.best.min())
        self.stack = None
        if c.observation == "pixels":
            self.stack = np.repeat(self._render(), c.stack, axis=1)
        self.observation = (
            self.stack.copy() if self.stack is not None else self._vector_observation()
        )

    @property
    def signature(self):
        task = asdict(self.config)
        # Keep the legacy task identity when optional inputs/corruption are disabled.
        if not self.config.action_noise:
            task.pop("action_noise")
        if self.config.action_history == "none":
            task.pop("action_history")
        if self.config.pixel_backend == "native":
            task.pop("pixel_backend")
        if not self.config.avatar_visuals:
            task.pop("avatar_visuals")
        if not self.config.gpu_sim:
            task.pop("gpu_sim")
        task["variant"] = self.variant
        return {
            "task": task,
            "level_sha256": self.level_hash,
            "action_preset": self.config.action_preset,
            "observation_shape": list(self.observation.shape[1:]),
            "observation_dtype": str(self.observation.dtype),
            "source_reward": self.frozen_reward,
        }

    def _render(self):
        if self.gpu_scene is not None:
            frames = self.gpu_scene.render().cpu().numpy()
        elif self.gpu_renderer is not None:
            states = [self.env.state(i) for i in range(self.config.num_envs)]
            rgb = self.gpu_renderer.render_batch(states)  # (N, H, W, 3) uint8
            gray = (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)
            frames = gray[:, None, :, :]
        else:
            self.frames = self.env.render(
                self.config.size, self.config.size, 1, out=self.frames
            )
            frames = self.frames.transpose(0, 3, 1, 2)
        return self.pixel_randomizer.apply(frames) if self.pixel_randomizer else frames

    def _vector_observation(self):
        return native_vector_observation(
            self.env, self.config.observation, sensor_range=self.config.sensor_range,
            last_controls=self.previous_controls,
        )

    def _offer(self, index, position, distance):
        c = self.config
        key = (
            *np.floor(position / c.archive_cell).astype(int),
            bool(self.env.observations[index, 12]),
        )
        old = self.archive.get(key)
        health = float(self.env.observations[index, 13])
        elapsed = float(self.env.observations[index, 17])
        if old is not None and (
            health < old["health"]
            or (health == old["health"] and elapsed <= old["elapsed"])
        ):
            return
        if old is None and len(self.archive) >= c.archive_limit:
            return
        snapshot = self.env.snapshot(index)
        chosen = old["chosen"] if old else 0
        if old:
            old["snapshot"].close()
        self.archive[key] = {
            "snapshot": snapshot,
            "distance": distance,
            "health": health,
            "elapsed": elapsed,
            "chosen": chosen,
            **({"previous_controls": self.previous_controls[index].copy()} if self.previous_controls is not None else {}),
        }

    def step(self, labels):
        c = self.config
        state = self.observation.copy()
        commands = labels
        if c.action_noise:
            commands = np.asarray(labels).copy()
            mask = self.action_rng.random(c.num_envs) < c.action_noise
            replacements = self.action_rng.integers(len(self.table), size=int(mask.sum()))
            self.random_action_draws += int(mask.sum())
            self.changed_action_labels += int((commands[mask] != replacements).sum())
            commands[mask] = replacements
        _, native_reward, term, trunc, _ = self.env.step(self.table[commands])
        if c.action_history == "requested":
            self.previous_controls[:] = self.table[labels]
        reward, term, trunc = native_reward.copy(), term.copy(), trunc.copy()
        successor_vector = self.env.observations.copy()
        position = successor_vector[:, :3] * 50
        distance = np.linalg.norm(position - self.goal, axis=1)
        grounded = successor_vector[:, 12] > 0.5
        gain = np.where(grounded, np.maximum(self.best - distance, 0), 0)
        reward += c.grounded_progress * np.minimum(gain, 4)
        self.best = np.where(grounded, np.minimum(self.best, distance), self.best)
        reward -= c.damage_penalty * (successor_vector[:, 13] < self.health - 1e-6)
        self.health = successor_vector[:, 13].copy()
        self.lengths += 1
        truncated_segment = self.from_archive & (self.lengths >= c.segment) & ~term
        trunc |= truncated_segment
        success = np.zeros(c.num_envs, dtype=bool)
        for i in np.flatnonzero(term | trunc):
            success[i] = bool(self.env.state(int(i))["success"])
        reward[term & ~success] += 5 - c.death_penalty
        reward[trunc & ~term & ~truncated_segment] -= c.idle_penalty
        reward[success] += c.success_bonus
        self.returns += reward
        self.total += 1
        self.transitions += c.num_envs
        alive = ~(term | trunc)
        if c.start_fraction < 1 and self.total % c.archive_interval == 0:
            for i in np.flatnonzero(alive):
                self._offer(int(i), position[i], distance[i])
        if (~self.from_archive).any():
            self.full_start_best_distance = min(
                self.full_start_best_distance, float(distance[~self.from_archive].min())
            )
        self.archive_best_distance = min(
            self.archive_best_distance, float(distance.min())
        )
        if self.stack is not None:
            self.stack[:, :-1] = self.stack[:, 1:]
            self.stack[:, -1:] = self._render()
        successor = self.stack.copy() if self.stack is not None else successor_vector
        if c.observation in ("features", "avatar", "lidar") or self.previous_controls is not None:
            successor = self._vector_observation()
        done_mask = term | trunc
        any_done = bool(done_mask.any())
        ended = []
        if any_done:
            for i in np.flatnonzero(done_mask):
                kind = "archive" if self.from_archive[i] else "full_start"
                self.stats[f"{kind}_episodes"] += 1
                self.stats[f"{kind}_successes"] += int(success[i])
                ended.append(
                    {
                        "kind": kind,
                        "success": bool(success[i]),
                        "steps": int(self.lengths[i]),
                        "return": float(self.returns[i]),
                    }
                )
                mask = np.arange(c.num_envs) == i
                use_archive = bool(self.archive) and self.rng.random() >= c.start_fraction
                if use_archive:
                    entries = list(self.archive.values())
                    distances = np.array([e["distance"] for e in entries])
                    rank = distances.argsort().argsort() / max(1, len(entries) - 1)
                    weight = (1 + 3 * (1 - rank) ** 4) / np.sqrt(
                        1 + np.array([e["chosen"] for e in entries])
                    )
                    entry = entries[self.rng.choice(len(entries), p=weight / weight.sum())]
                    self.env.restore(entry["snapshot"], mask)
                    if self.previous_controls is not None:
                        self.previous_controls[i] = entry["previous_controls"]
                    entry["chosen"] += 1
                else:
                    self.env.reset_done(mask, seed=int(self.rng.integers(2**63)))
                    if self.previous_controls is not None:
                        self.previous_controls[i] = 0
                self.from_archive[i] = use_archive
                self.lengths[i], self.returns[i] = 0, 0
                self.best[i] = np.linalg.norm(self.env.observations[i, :3] * 50 - self.goal)
                self.health[i] = self.env.observations[i, 13]
            if self.stack is not None:
                if self.pixel_randomizer:
                    self.pixel_randomizer.reset(done_mask)
                images = self._render()
                self.stack[done_mask] = np.repeat(images[done_mask], c.stack, axis=1)
                self.observation = self.stack.copy()
            else:
                self.observation = self._vector_observation()
        else:
            self.observation = successor
        return state, reward, successor, term, trunc, ended

    def metrics(self):
        return {
            **self.stats,
            **(
                {
                    "training_action_noise": self.config.action_noise,
                    "random_action_draws": self.random_action_draws,
                    "changed_action_labels": self.changed_action_labels,
                }
                if self.config.action_noise
                else {}
            ),
            "transitions": self.transitions,
            "archive_cells": len(self.archive),
            "full_start_best_goal_distance_m": self.full_start_best_distance,
            "archive_best_goal_distance_m": self.archive_best_distance,
        }

    def close(self):
        for entry in self.archive.values():
            entry["snapshot"].close()
        self.archive.clear()
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
