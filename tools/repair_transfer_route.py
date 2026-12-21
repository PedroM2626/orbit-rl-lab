"""Recover an outdated simulator discovery against a new simulator build.

The reference must be the pose archive produced by sim_local_policy.py
from the original discovery. Search runs offline, never in the emulator.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl import BatchEnv
from mario_rl.wrappers import action_table
from sim_local_policy import digest


def repair(level, route, reference, output, start, horizon=16, stride=3, threshold=.08):
    data = json.loads(route.read_text())
    table = np.asarray(action_table(data["action_preset"]), dtype=np.float32)[:, :5]
    actions = table[data["actions"]]
    with np.load(reference, allow_pickle=False) as saved:
        if digest(level) != str(saved["level_hash"]) or digest(route) != str(saved["route_hash"]):
            raise ValueError("The simulator reference belongs to a different level or route")
        poses = saved["x"]
        variant = str(saved["variant"])
        if not np.array_equal(saved["u"], actions) or poses.shape != (len(actions), 13):
            raise ValueError("Reference controls or pose dimensions do not match")
    if not 1 <= start <= len(actions) or min(stride, horizon) < 1 or threshold < 0:
        raise ValueError("Invalid control range or search parameters")
    seed = data["root_seed"]
    # Compare metres, 125 ms of velocity, heading and ground contact.
    target = poses / np.array([50]*3 + [20]*3 + [1]*7)
    weights = np.array([50]*3 + [2.5]*3 + [0]*3 + [.4]*3 + [.2])
    changes = []
    with BatchEnv(str(level), num_envs=1, variant=variant, seed=seed) as env, \
            BatchEnv(str(level), num_envs=len(table), variant=variant, seed=seed) as batch:
        env.reset(seed=seed)
        batch.reset(seed=seed)
        for i, action in enumerate(actions):
            offset = i + 1 - start
            if offset >= 0 and offset % stride == 0 and (
                    offset == 0 or np.linalg.norm(env.observations[0, :3]*50 - poses[i, :3]) > threshold):
                with env.snapshot() as state:
                    batch.restore(state)
                cost = np.zeros(len(table))
                for j in range(i, min(i + horizon, len(actions))):
                    batch.step(table if j == i else np.ascontiguousarray(
                        np.broadcast_to(actions[j], table.shape)))
                    done = np.logical_or(batch.terminated, batch.truncated)
                    for k in np.flatnonzero(done & np.isfinite(cost)):
                        cost[k] = -np.inf if batch.state(int(k))["success"] else np.inf
                    if j + 1 < len(actions):
                        delta = batch.observations[:, :13] - target[j + 1]
                        cost += np.linalg.norm(delta * weights, axis=1)
                    if np.isneginf(cost).any() or np.isposinf(cost).all():
                        break
                old = data["actions"][i]
                best = int(cost.argmin())
                if cost[best] < cost[old]:
                    changes.append((i + 1, old, best))
                    data["actions"][i] = best
                    action[:] = table[best]
            env.step(action[None, :])
            if env.terminated[0] or env.truncated[0]:
                if env.terminated[0] and not env.truncated[0] and env.state(0)["success"]:
                    data.update(steps=i + 1, actions=data["actions"][:i + 1])
                    with output.open("x") as stream:
                        json.dump(data, stream)
                    return changes
                break
    raise ValueError("No successful repair found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("level", "route", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--start", type=int, required=True, help="First control to search, counting from 1")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=.08)
    print(json.dumps(repair(**vars(parser.parse_args()))))
