"""Native terminal outcomes, independent of reward shaping or bonus magnitude."""

import numpy as np


def native_successes(env, ended):
    ended = np.asarray(ended, dtype=bool)
    if ended.shape != (env.num_envs,):
        raise ValueError("Terminal mask must match the native batch")
    success = np.zeros(env.num_envs, dtype=bool)
    for index in np.flatnonzero(ended):
        success[index] = bool(env.state(int(index))["success"])
    return success
