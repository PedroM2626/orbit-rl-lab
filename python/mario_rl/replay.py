"""Feedback regression controller, never used by the RL training pipeline.

Recorded stick/jump timing supplies the route. Position/velocity feedback
corrects small numerical drift across native builds without teleporting or
changing the physics state. The controlled environment still has to finish.
"""
from pathlib import Path
import numpy as np


class ReplayController:
    def __init__(self, trace):
        with np.load(Path(trace), allow_pickle=False) as data:
            self.observations = data["observations"].copy()
            self.controls = data["controls"].copy()
        if self.observations.shape != (len(self.controls) + 1, 6):
            raise ValueError("Replay trace must contain one more observation than actions")

    def action(self, step, observation):
        i = min(step, len(self.controls) - 1)
        target = self.observations[i]
        action = self.controls[i].copy()
        up = np.asarray(observation[6:9])
        right = np.array([1., 0., 0.]) if abs(up[0]) < .95 else np.array([0., 0., 1.])
        right -= up * right.dot(up)
        right /= np.linalg.norm(right)
        forward = np.cross(right, up)
        correction = (target[:3] - observation[:3]) * 50 * .6 + (target[3:6] - observation[3:6]) * 20 * .15
        action[:2] = np.clip(action[:2] + [correction.dot(right), correction.dot(forward)], -1, 1)
        return action
