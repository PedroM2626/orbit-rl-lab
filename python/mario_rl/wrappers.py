"""Gymnasium wrappers: a discrete action set and extra state features.

    env = DiscreteActions(MarioEnv("levels/tutorial.json"), preset="compact21")
    env = StateFeatures(env)

The 64-float observation does not include the water, the FLUDD tank, the poles, the replay clones or
the position of the route; `StateFeatures` appends them (it reads the JSON snapshot at every step, so it is
slower than the plain vector). `DiscreteActions` maps `Discrete(n)` to the five continuous controls for value-based
agents (DQN family).
"""

from __future__ import annotations

import json
import math

import numpy as np
import gymnasium as gym

DIAGONAL = math.sqrt(0.5)
DIRECTIONS = [
    (0.0, 1.0),
    (DIAGONAL, DIAGONAL),
    (1.0, 0.0),
    (DIAGONAL, -DIAGONAL),
    (0.0, -1.0),
    (-DIAGONAL, -DIAGONAL),
    (-1.0, 0.0),
    (-DIAGONAL, DIAGONAL),
]  # forward first, clockwise
BUTTONS = {"jump": (2,), "crouch": (3,), "spin": (4,)}


def action_table(preset):
    """Rows of `[move_x, move_z, jump, crouch, spin]`.

    * `basic9`: no-op and the eight directions.
    * `compact21`: basic9, the eight directions with jump, then jump, crouch and spin in place (17+3) plus
      forward + spin.
    * `full33`: no-op and the eight directions combined with {nothing, jump, crouch, spin} (33).
    """

    def row(direction=None, *buttons):
        values = [0.0] * 5
        if direction is not None:
            values[0], values[1] = direction
        for button in buttons:
            for index in BUTTONS[button]:
                values[index] = 1.0
        return values

    if preset == "basic9":
        return np.array([row()] + [row(d) for d in DIRECTIONS], dtype=np.float32)
    if preset == "compact21":
        rows = (
            [row()]
            + [row(d) for d in DIRECTIONS]
            + [row(d, "jump") for d in DIRECTIONS]
        )
        rows += [
            row(None, "jump"),
            row(None, "crouch"),
            row(None, "spin"),
            row(DIRECTIONS[0], "spin"),
        ]
        return np.array(rows, dtype=np.float32)
    if preset == "full33":
        rows = [row()]
        for buttons in ((), ("jump",), ("crouch",), ("spin",)):
            rows += [row(d, *buttons) for d in DIRECTIONS]
        return np.array(rows, dtype=np.float32)
    raise ValueError(f"unknown preset {preset!r}; use basic9, compact21 or full33")


class DiscreteActions(gym.ActionWrapper):
    """`Discrete(n)` actions on top of the continuous five controls."""

    def __init__(self, env, preset="compact21"):
        super().__init__(env)
        self.table = action_table(preset)
        self.preset = preset
        self.action_space = gym.spaces.Discrete(len(self.table))

    def action(self, action):
        return self.table[int(action)].copy()


FEATURE_NAMES = (
    "in_water",
    "tank",
    "on_pole",
    "pole_height",
    "clone_dx",
    "clone_dy",
    "clone_dz",
    "clone_distance",
    "route_progress",
    "health",
)
CLOUD_FEATURE_NAMES = ("cloud_form", "cloud_charges", "cloud_platforms")


class StateFeatures(gym.Wrapper):
    """Append `FEATURE_NAMES` to the observation (`obs_dim + 10` floats).

    * `in_water`, `tank` (FLUDD water over its capacity), `on_pole` and `pole_height` (the climbed height over the
      pole's length), `health` over 8.
    * `clone_*`: the nearest replay clone relative to the character over 50 m and its distance over 50 m (0 when
      there are none).
    * `route_progress`: the best fraction of the level's `reward.route` reached so far (0 without a route).
    """

    def __init__(self, env, *, include_cloud=False):
        super().__init__(env)
        native = env.unwrapped.native
        level = json.loads(native.level.read_text(encoding="utf-8-sig"))
        self.tank_max = (
            level["fludd"].get("water_max", 100.0)
            if level.get("fludd") is not None
            else 0.0
        )
        self.poles = {p["id"]: p for p in level.get("poles", [])}
        self.include_cloud = include_cloud
        self.cloud_capacity = (level.get("cloud") or {}).get("charges", 3)
        self.feature_names = FEATURE_NAMES + (
            CLOUD_FEATURE_NAMES if include_cloud else ()
        )
        base = env.observation_space
        self.observation_space = gym.spaces.Box(
            -np.inf,
            np.inf,
            (base.shape[0] + len(self.feature_names),),
            dtype=np.float32,
        )

    def _features(self):
        state = self.env.unwrapped.native.state(0)
        position = np.array(state["position"], dtype=np.float32)
        pole = self.poles.get(state.get("pole"))
        clones = [
            np.array(p, dtype=np.float32) - position
            for p in (state.get("clone_positions") or {}).values()
        ]
        nearest = (
            min(clones, key=np.linalg.norm) if clones else np.zeros(3, dtype=np.float32)
        )
        route = state.get("route_progress") or 0.0
        features = [
            float(state.get("in_water", False)),
            (state.get("water", 0.0) / self.tank_max) if self.tank_max else 0.0,
            float(pole is not None),
            ((position[1] - pole["position"][1]) / pole["height"]) if pole else 0.0,
            *(nearest / 50.0),
            float(np.linalg.norm(nearest)) / 50.0,
            float(route),
            state.get("health", 8) / 8.0,
        ]
        if self.include_cloud:
            features.extend(
                [
                    float(state.get("cloud_form", False)),
                    state.get("cloud_charges", 0) / self.cloud_capacity,
                    len(state.get("cloud_platforms", [])) / self.cloud_capacity,
                ]
            )
        return np.asarray(features, dtype=np.float32)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return np.concatenate([observation, self._features()]), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return (
            np.concatenate([observation, self._features()]),
            reward,
            terminated,
            truncated,
            info,
        )
