"""Reverse curricula starting from exact native states along a successful trace.

Unlike waypoint spawns, these anchors preserve the clock, platform phases,
collectibles, health, reward history and every private physics timer. They are
process-local handles, not portable savestate files. Keep the bank alive while
its environments are in use.
"""

import json
from pathlib import Path

from .env import BatchEnv
from .replay import saved_controls


class ExactAnchorBank:
    def __init__(
        self, level, variant, sequence, *, every=120, steps=None, seed=0, library=None
    ):
        """Capture explicit control counts when given, or use the regular interval."""
        if type(every) is not int or every < 1:
            raise ValueError("Anchor interval must be a positive integer")
        requested = None
        if steps is not None:
            steps = tuple(steps)
            if not steps or any(type(step) is not int or step < 1 for step in steps):
                raise ValueError("Anchor control counts must be positive integers")
            if len(set(steps)) != len(steps):
                raise ValueError("Anchor control counts must be distinct")
            requested = set(steps)
        if isinstance(sequence, (str, Path)):
            sequence = json.loads(Path(sequence).read_text(encoding="utf-8-sig"))
        controls = saved_controls({"preset": "compact21", **sequence})
        self.level, self.variant = Path(level).resolve(), variant
        self.snapshots, self.steps = {}, {}
        self.action_dim = controls.shape[1]
        self.character = sequence.get("character")
        self.secondary_nozzle = sequence.get("secondary_nozzle")
        try:
            with BatchEnv(
                self.level, variant=variant, seed=seed, library=library,
                character=self.character, secondary_nozzle=self.secondary_nozzle,
            ) as source:
                self.library_path = source.library_path
                self.snapshots["full_start"] = source.snapshot()
                self.steps["full_start"] = 0
                ended = False
                control_count = 0
                for control in controls:
                    for _ in range(sequence["hold"]):
                        source.step(control[None, :])
                        control_count += 1
                        ended = bool(source.terminated[0] or source.truncated[0])
                        if ended:
                            if not source.state()["success"]:
                                raise ValueError(
                                    "Anchor demonstration does not succeed"
                                )
                            break
                        capture = (
                            control_count % every == 0
                            if requested is None
                            else control_count in requested
                        )
                        if capture:
                            key = f"step_{control_count:06d}"
                            self.snapshots[key] = source.snapshot()
                            self.steps[key] = control_count
                    if ended:
                        break
                if not ended:
                    raise ValueError("Anchor demonstration ends before success")
            if requested is not None:
                missing = requested - set(self.steps.values())
                if missing:
                    raise ValueError(
                        f"Anchor controls must precede the finish: {sorted(missing)}"
                    )
            if len(self.snapshots) < 2:
                raise ValueError("Sequence is too short for this anchor interval")
        except BaseException:
            self.close()
            raise

    @property
    def anchors(self):
        return [key for key in self.snapshots if key != "full_start"]

    def restore(self, env, key, mask=None):
        return env.restore(self.snapshots[key], mask)

    def close(self):
        for snapshot in self.snapshots.values():
            snapshot.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


import gymnasium as gym
from .curriculum import AnchorCurriculum
from .gym import MarioEnv


class ExactCurriculumEnv(gym.Env):
    """Gymnasium environment using a caller-owned ExactAnchorBank."""

    metadata = {"render_modes": []}

    def __init__(self, bank, curriculum=None, **options):
        super().__init__()
        self.bank = bank
        self.curriculum = curriculum or AnchorCurriculum(
            bank.anchors, "full_start", **options
        )
        if set(self.curriculum.anchors) - bank.snapshots.keys():
            raise ValueError("Curriculum refers to unknown exact anchors")
        if self.curriculum.base_variant != "full_start":
            raise ValueError("Exact curricula use full_start as their base")
        self.env = MarioEnv(
            bank.level, variant=bank.variant, library=bank.library_path,
            character=bank.character, secondary_nozzle=bank.secondary_nozzle,
            extended_actions=bank.action_dim == 8,
        )
        self.action_space, self.observation_space = (
            self.env.action_space,
            self.env.observation_space,
        )
        self.current = None
        self.ended = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.curriculum.rng = self.np_random
        self.current = (options or {}).get("anchor") or self.curriculum.sample()
        self.bank.restore(self.env.native, self.current)
        self.ended = False
        return self.env.native.observations[0].copy(), {
            "anchor": self.current,
            "start_step": self.bank.steps[self.current],
        }

    def step(self, action):
        if self.current is None or self.ended:
            raise RuntimeError("Reset before stepping a curriculum episode")
        observation, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            self.ended = True
            success = self.env.native.state()["success"]
            info = {
                **info,
                "anchor": self.current,
                "success": success,
                "unlocked": self.curriculum.record(self.current, success),
                "frontier": self.curriculum.frontier,
            }
        return observation, reward, terminated, truncated, info

    def close(self):
        self.env.close()
