"""Exact-state, receding-horizon expert for searched simulator trajectories.

This is a privileged planner, not a learned policy. It evaluates alternatives
in a separate native batch and never advances the controlled environment.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from .env import BatchEnv
from .wrappers import action_table


@dataclass
class ReferenceTrace:
    labels: np.ndarray
    observations: np.ndarray
    max_steps: int
    preset: str

    @classmethod
    def collect(cls, level, variant, sequence):
        if isinstance(sequence, (str, Path)):
            sequence = json.loads(Path(sequence).read_text(encoding="utf-8-sig"))
        preset = sequence.get("preset", "compact21")
        table = action_table(preset)
        if not isinstance(sequence.get("hold"), int) or sequence["hold"] < 1:
            raise ValueError("Reference hold must be a positive integer")
        labels = np.repeat(
            np.asarray(sequence["actions"], dtype=np.int64), sequence["hold"]
        )
        if not len(labels) or labels.min() < 0 or labels.max() >= len(table):
            raise ValueError("Invalid reference actions")
        document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
        selected = next(
            (
                v
                for v in document.get("variants", [])
                if v["id"] == (variant or document.get("default_variant"))
            ),
            {},
        )
        max_steps = selected.get("max_steps", document.get("max_steps", 3600))
        with BatchEnv(level, variant=variant) as env:
            frames = [env.observations[0].copy()]
            for i, label in enumerate(labels):
                env.step(table[label][None, :])
                frames.append(env.observations[0].copy())
                if env.terminated[0] or env.truncated[0]:
                    if not env.state().get("success"):
                        raise ValueError("Reference trajectory does not reach success")
                    return cls(labels[: i + 1], np.asarray(frames), max_steps, preset)
        raise ValueError("Reference trajectory ends before reaching success")


class ReplanningExpert:
    def __init__(self, level, variant, reference, *, population=64, horizon=24, seed=0):
        self.reference = reference
        self.table = action_table(reference.preset)
        if population < len(self.table) + 1 or horizon < 1:
            raise ValueError(
                "Population must cover every first action plus the reference; horizon must be positive"
            )
        self.env = BatchEnv(level, variant=variant, num_envs=population, seed=seed)
        self.population = population
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)

    def choose(self, snapshot, observation):
        if not np.isfinite(observation).all():
            raise ValueError("Observation must be finite")
        step = max(
            0, int(round((1 - float(observation[17])) * self.reference.max_steps))
        )
        times = np.minimum(
            np.arange(step, step + self.horizon), len(self.reference.labels) - 1
        )
        nominal = self.reference.labels[times]
        plans = np.tile(nominal, (self.population, 1))
        # Candidate zero is the unmodified demonstration. Other candidates try
        # every first control, then different short corrective stretches.
        for i in range(1, self.population):
            duration = (
                1
                if i <= len(self.table)
                else (
                    int(self.rng.integers(2, min(self.horizon, 6) + 1))
                    if self.horizon > 1
                    else 1
                )
            )
            plans[i, :duration] = (i - 1) % len(self.table)
        self.env.restore(snapshot)
        score = np.zeros(self.population, dtype=np.float64)
        done = np.zeros(self.population, dtype=bool)
        for t in range(self.horizon):
            obs, _, terminated, truncated, _ = self.env.step(self.table[plans[:, t]])
            target = self.reference.observations[
                min(step + t + 1, len(self.reference.observations) - 1)
            ]
            position = np.sum(((obs[:, :3] - target[:3]) * 50) ** 2, axis=1)
            velocity = np.sum(((obs[:, 3:6] - target[3:6]) * 20) ** 2, axis=1)
            score -= np.where(done, 0, position + 0.05 * velocity)
            newly = (terminated | truncated) & ~done
            for index in np.flatnonzero(newly):
                score[index] += (
                    1e6 if self.env.state(int(index)).get("success") else -1e5
                )
            done |= newly
        winner = int(np.argmax(score))
        return int(plans[winner, 0]), {
            "candidate": winner,
            "score": float(score[winner]),
            "reference_step": step,
        }

    def close(self):
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
