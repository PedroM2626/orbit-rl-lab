"""Reverse (anchor) curriculum over the start waypoints of a route.

`add_anchor_variants` copies a level and adds one variant per waypoint that has `spawn: true` (see
`tools/import_routes.py --anchor-every`), each starting the character at that waypoint (`spawn_waypoint`).
`AnchorCurriculum` decides which anchor the next episode starts from: first only the anchors closest to the goal,
and every time the success rate on the frontier anchor reaches a threshold, one more anchor further back is
unlocked, until the whole route (the base variant) is in play. `CurriculumEnv` applies it to a Gymnasium
environment.

The idea is the one used for hard-exploration games: learn the end of the route first, where the reward is near.
Nothing here has been shown to help on the imported levels (see docs/ROADMAP.md).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

ENTITY_GROUPS = ("platforms", "meshes", "collectibles", "enemies", "hazards", "gravity_fields", "switches",
                 "breakables", "waypoints", "poles", "hearts", "switch_areas", "signal_logic", "water", "clones",
                 "refills")


def add_anchor_variants(level_path, output_path, base_variant="", *, every=1):
    """Write a copy of the level with `<base>_anchor_NNN` variants; returns their ids, nearest-start first.

    `every` keeps one anchor out of `every` (the first and the last spawn waypoints always stay).
    """
    document = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    variants = {v["id"]: v for v in document.get("variants", [])}
    base = base_variant or document.get("default_variant") or next(iter(variants))
    if base not in variants:
        raise ValueError(f"unknown variant {base!r}; choose one of {list(variants)[:8]}")
    anchors = [w["id"] for w in document.get("waypoints", [])
               if w.get("spawn") and (not w.get("variants") or base in w["variants"])]
    if not anchors:
        raise ValueError("the level has no waypoints with spawn: true; add them with tools/import_routes.py --anchor-every")
    if every > 1:
        kept = anchors[::every]
        if anchors[-1] not in kept:
            kept.append(anchors[-1])
        anchors = kept
    created = []
    for number, waypoint in enumerate(anchors):
        variant = copy.deepcopy(variants[base])
        variant.pop("spawn", None)
        variant.update(id=f"{base}_anchor_{number:03d}", spawn_waypoint=waypoint,
                       name=f"{variants[base].get('name', base)} from {waypoint}")
        document["variants"].append(variant)
        created.append(variant["id"])
    for group in ENTITY_GROUPS:
        for entity in document.get(group, []):
            if base in (entity.get("variants") or []):
                entity["variants"] = entity["variants"] + created
    Path(output_path).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return created


class AnchorCurriculum:
    """Chooses start variants; `anchors` are ordered from the start of the route to the goal."""

    def __init__(self, anchors, base_variant, *, threshold=0.8, window=50, min_episodes=20, base_share=0.2, seed=0):
        if not anchors:
            raise ValueError("at least one anchor variant is required")
        self.anchors, self.base_variant = list(anchors), base_variant
        self.threshold, self.window, self.min_episodes, self.base_share = threshold, window, min_episodes, base_share
        self.frontier = 1  # number of anchors unlocked, counted from the goal end
        self.results = {a: [] for a in self.anchors}
        self.rng = np.random.default_rng(seed)

    @property
    def unlocked(self):
        return self.anchors[-self.frontier:]

    @property
    def complete(self):
        return self.frontier >= len(self.anchors)

    def sample(self):
        if self.complete and self.rng.random() < self.base_share:
            return self.base_variant
        return str(self.rng.choice(self.unlocked))

    def record(self, variant, success):
        """Log one episode; unlocks the next anchor when the frontier anchor's recent success rate is high enough."""
        if variant not in self.results:
            return False
        history = self.results[variant]
        history.append(bool(success))
        del history[:-self.window]
        frontier = self.anchors[-self.frontier]
        recent = self.results[frontier]
        if variant == frontier and len(recent) >= self.min_episodes and np.mean(recent) >= self.threshold and not self.complete:
            self.frontier += 1
            return True
        return False


try:
    import gymnasium as gym
    from .gym import MarioEnv

    class CurriculumEnv(gym.Env):
        """A `MarioEnv` whose start variant is picked by an `AnchorCurriculum` at every reset."""

        metadata = {"render_modes": []}

        def __init__(self, level, anchors, base_variant, curriculum=None, **curriculum_options):
            super().__init__()
            self.level, self.curriculum = level, curriculum or AnchorCurriculum(anchors, base_variant, **curriculum_options)
            self._envs, self._current = {}, None
            first = self._env(self.curriculum.anchors[0])
            self.observation_space, self.action_space = first.observation_space, first.action_space

        def _env(self, variant):
            if variant not in self._envs:
                self._envs[variant] = MarioEnv(self.level, variant=variant)
            return self._envs[variant]

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self._current = self.curriculum.sample()
            return self._env(self._current).reset(seed=seed)

        def step(self, action):
            env = self._env(self._current)
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                success = bool(env.native.state(0).get("success", False))
                info = {**info, "variant": self._current, "success": success,
                        "unlocked": self.curriculum.record(self._current, success), "frontier": self.curriculum.frontier}
            return observation, reward, terminated, truncated, info

        def close(self):
            for env in self._envs.values():
                env.close()
except ImportError:  # the Gymnasium wrapper is optional
    pass
