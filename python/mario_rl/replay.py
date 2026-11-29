"""Decode saved controls and run the feedback regression controller.

Recorded stick/jump timing supplies the route. Position/velocity feedback
corrects small numerical drift across native builds without teleporting or
changing the physics state. The controlled environment still has to finish.
"""
from pathlib import Path
import numpy as np


def saved_controls(sequence):
    """Decode discrete or continuous recordings without changing their timing."""
    hold = sequence.get("hold")
    if type(hold) is not int or hold < 1:
        raise ValueError("Hold must be a positive integer")
    if "controls" in sequence:
        if "actions" in sequence:
            raise ValueError("Save either controls or action labels, not both")
        controls = np.asarray(sequence["controls"], dtype=np.float32)
        if (
            controls.ndim != 2
            or controls.shape[0] < 1
            or controls.shape[1] not in (5, 8)
        ):
            raise ValueError("Continuous controls must have nonempty shape (steps, 5 or 8)")
        if not np.isfinite(controls).all() or (np.abs(controls) > 1).any():
            raise ValueError("Controls must be finite values in [-1, 1]")
        return controls

    from .wrappers import action_table

    table = action_table(sequence["preset"])
    raw = sequence.get("actions", [])
    if not isinstance(raw, list) or not raw or any(type(v) is not int for v in raw):
        raise ValueError("Action labels must be a nonempty list of integers")
    labels = np.asarray(raw, dtype=np.int64)
    if labels.min() < 0 or labels.max() >= len(table):
        raise ValueError("Action label outside the saved preset")
    return table[labels]


class ReplayController:
    def __init__(self, trace):
        with np.load(Path(trace), allow_pickle=False) as data:
            self.observations = data["observations"].copy()
            self.controls = data["controls"].copy()
        if self.observations.shape != (len(self.controls) + 1, 6):
            raise ValueError("Replay trace must contain one more observation than actions")
        self.planner = None
        self.corrections = 0

    def action(self, step, observation, *, env=None):
        i = min(step, len(self.controls) - 1)
        target = self.observations[i]
        action = self.controls[i].copy()
        up = np.asarray(observation[6:9])
        right = np.array([1., 0., 0.]) if abs(up[0]) < .95 else np.array([0., 0., 1.])
        right -= up * right.dot(up)
        right /= np.linalg.norm(right)
        forward = np.cross(right, up)
        position_error = np.linalg.norm((target[:3] - observation[:3]) * 50)
        velocity_error = np.linalg.norm((target[3:6] - observation[3:6]) * 20)
        if env is not None:
            if position_error < .002 and velocity_error < .01:
                return action
            return self._plan(i, observation, env)
        correction = (target[:3] - observation[:3]) * 50 * .6 + (target[3:6] - observation[3:6]) * 20 * .15
        action[:2] = np.clip(action[:2] + [correction.dot(right), correction.dot(forward)], -1, 1)
        return action

    def _plan(self, step, observation, env):
        from .env import BatchEnv
        horizon = 24
        offsets = [(0., 0., 1)]
        for magnitude in (.08, .3, 1.):
            for duration in (2, 6):
                for angle in np.arange(8) * np.pi / 4:
                    offsets.append((np.cos(angle)*magnitude, np.sin(angle)*magnitude, duration))
        population = len(offsets) + 6
        if self.planner is None:
            self.planner = BatchEnv(env.level, variant=env.variant, num_envs=population, library=env.library_path,
                                    character=env.character, secondary_nozzle=env.secondary_nozzle)
        times = np.minimum(np.arange(step, step+horizon), len(self.controls)-1)
        plans = np.tile(self.controls[times],(population,1,1))
        for i,(x,z,duration) in enumerate(offsets):
            plans[i,:duration,:2] = np.clip(plans[i,:duration,:2] + [x,z],-1,1)
        for j in range(6):
            column = 2 + j//2
            plans[len(offsets)+j,:1 if j%2==0 else 4,column] = 1-plans[len(offsets)+j,:1 if j%2==0 else 4,column]
        with env.snapshot(0) as snapshot:
            self.planner.restore(snapshot)
        score = np.zeros(population,np.float64)
        done = np.zeros(population,bool)
        for t in range(horizon):
            obs,_,terminated,truncated,_ = self.planner.step(plans[:,t].copy())
            target = self.observations[min(step+t+1,len(self.observations)-1)]
            distance = np.sum(((obs[:,:3]-target[:3])*50)**2,axis=1)
            velocity = np.sum(((obs[:,3:6]-target[3:6])*20)**2,axis=1)
            score -= np.where(done,0,distance + .05*velocity)
            newly = (terminated|truncated)&~done
            for i in np.flatnonzero(newly):
                score[i] += 1e6 if self.planner.state(int(i))['success'] else -1e5
            done |= newly
        winner = int(np.argmax(score))
        self.corrections += int(winner != 0)
        return plans[winner,0].copy()

    def close(self):
        if getattr(self, "planner", None) is not None:
            self.planner.close()
            self.planner = None

    def __del__(self):
        self.close()
