"""Fit a local feedback policy exclusively from a successful Rust exploration run.

The training input is a discrete simulator action list. State labels are
generated from scratch in BatchEnv. No emulator files, expert buttons or
runtime planning are used. The recurrent index disambiguates repeated visits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from dolphin_policies import Stick
from route_physics import tangent

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(level, variant, seed, actions):
    sys.path.insert(0, str(ROOT / "python"))
    from mario_rl import BatchEnv
    poses = []
    terminal = False
    with BatchEnv(str(level), variant=variant, num_envs=1, seed=seed) as env:
        env.reset(seed=seed)
        for action in actions:
            poses.append(env.observations[0, :13].copy())
            env.step(action[None, :])
            if env.terminated[0] or env.truncated[0]:
                terminal = bool(env.terminated[0] and not env.truncated[0] and env.state(0)["success"])
                break
    if not terminal or len(poses) != len(actions):
        raise ValueError(f"Unverified simulator route, stopped at {len(poses)}/{len(actions)}")
    x = np.array(poses, dtype=np.float64)
    x[:, :3] *= 50
    x[:, 3:6] *= 20
    return x


def collect(level, variant, checkpoint):
    """Collect one full simulator win from an already trained PPO policy."""
    import torch
    import train_sweet_pure_rl as train
    from mario_rl import BatchEnv

    torch.set_num_threads(1)
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not model["mask_clock"] or not model["mask_obs"] or model["repeat"] != 2:
        raise ValueError("Expected a masked two-control policy")
    train.MASK = True
    tables = [np.asarray(model[k], dtype=np.float32)[:, :5] for k in ("actions", "held_actions")]
    net = train.Policy(train.FEATURE_DIM, len(tables[0]), model["model"]["body.0.weight"].shape[0])
    net.load_state_dict(model["model"])
    net.eval()
    with torch.inference_mode(), BatchEnv(str(level), variant=variant, num_envs=1, seed=0) as env:
        featurize = train.Featurizer(1, 18000)
        for attempt in range(8):
            torch.manual_seed(attempt)
            env.reset(seed=0)
            actions = []
            for tick in range(18000):
                if tick % 2 == 0:
                    x = featurize(env)
                    x[:, 17] = 0
                    x[:, 64 + len(train.RAYS):] = 0
                    logits, _ = net(torch.as_tensor(x))
                    decision = int(logits.argmax() if not attempt else
                                   torch.distributions.Categorical(logits=logits).sample().item())
                a = tables[tick % 2][decision]
                actions.append(a)
                env.step(a[None, :])
                if env.terminated[0] or env.truncated[0]:
                    if env.terminated[0] and not env.truncated[0] and env.state(0)["success"]:
                        return np.stack(actions)
                    break
    raise ValueError("No complete simulator episode from this checkpoint")


def fit(level, variant, route, output):
    sys.path.insert(0, str(ROOT / "python"))
    from mario_rl.wrappers import action_table
    if route.suffix == ".pt":
        seed, actions = 0, collect(level, variant, route)
    else:
        record = json.loads(route.read_text())
        seed = record["root_seed"]
        actions = np.asarray(action_table(record["action_preset"]), np.float32)[record["actions"], :5]
    x = replay(level, variant, seed, actions)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=x, u=actions, level_hash=digest(level), route_hash=digest(route),
                        variant=variant, seed=seed)
    print(variant, len(x), digest(output))


class LocalPolicy:
    def __init__(self, spec):
        path, _, gain = spec.partition("@")
        self.gain = float(gain or 1.)
        with np.load(path, allow_pickle=False) as data:
            self.x, self.u = data["x"], data["u"]
            self.ds = str(data["variant"]) == "star_4_fast"
        self.reset()

    def reset(self):
        self.index = self.stagnant = self.progress = 0
        self.pending_takeoff = 0
        self.jump_held = False
        self.off_route = self.recovery_cooldown = self.recoveries = 0
        self.used_landings = []
        self.stick = Stick()

    def feedback(self, requested, actual):
        self.stick.feedback(requested, actual)
        self.jump_held = "jump" in actual

    def relocalize(self, position, velocity, up, ground):
        """Reacquire a nearby support after a fall, with a cooldown against looping."""
        self.recovery_cooldown = max(0, self.recovery_cooldown - 1)
        error = self.x[self.index, :3] - position
        self.off_route = self.off_route + 1 if ground and error @ error > 4 else 0
        if self.off_route < 4 or self.recovery_cooldown:
            return
        # Search only observed supports in the same gravity frame. A platform
        # crossing overhead or the opposite face of a planet is not a match.
        ids = np.arange(max(0, self.index - 300), min(len(self.x), self.index + 61))
        x = self.x[ids]
        delta = x[:, :3] - position
        nearby = ((x[:, 12] > .5) & (x[:, 6:9] @ up > .95)
                  & (np.abs(delta @ up) < .45) & (np.sum(delta ** 2, axis=1) < 1.44))
        # Adjacent samples at the same landing would otherwise retry the
        # same failed takeoff forever. Keep the exclusion local to this region.
        self.used_landings = [i for i in self.used_landings if i >= self.index - 300]
        for previous in self.used_landings:
            nearby &= np.abs(ids - previous) > 12
        if not nearby.any():
            return
        cost = (np.sum(delta ** 2, axis=1) + .006 * np.sum((x[:, 3:6] - velocity) ** 2, axis=1)
                + .001 * np.abs(ids - self.index))
        self.index = int(ids[np.argmin(np.where(nearby, cost, np.inf))])
        self.used_landings.append(self.index)
        self.recovery_cooldown = 60
        self.recoveries += 1
        self.off_route = self.stagnant = self.pending_takeoff = 0
        self.stick = Stick()

    def predict(self, position, velocity, up, ground):
        # Penalize jumping between branches and changing contact modes.
        n = len(self.x)
        self.relocalize(position, velocity, up, ground)
        t = min(self.index, n - 1)
        # Within a matched segment a delayed landing can keep the
        # current sample for a few controls, but must not latch the button.
        ids = np.arange(max(0, t - 1), min(n, t + 12))
        x = self.x[ids]
        cost = (np.sum((x[:, :3] - position) ** 2, axis=1)
                + .008 * np.sum((x[:, 3:6] - velocity) ** 2, axis=1)
                + .15 * (x[:, 12] != ground) + .01 * (ids - t) ** 2)
        j = int(ids[np.argmin(cost)])
        self.stagnant = self.stagnant + 1 if j < t else 0
        if self.stagnant > 8:
            j = t
            self.stagnant = 0
        self.index = min(n - 1, max(t, j + 1))
        self.progress = max(self.progress, j / n)
        row = self.x[j]
        correction = (row[:3] - position) * .9 + (row[3:6] - velocity) * .12
        axes = np.asarray(tangent(up))
        action = self.u[j].copy()
        if self.ds:
            # Starting a crouched jump before contact triggers a ground pound.
            # Defer the edge if the learned launch follows the landing.
            future = self.x[j:min(n, j + 6)]
            launching = np.any(future[:, 12] > .5) and np.any(future[:, 4] > 4.)
            # Only reschedule a learned edge if the contact prediction has
            # drifted. Short jumps may require pressing before landing.
            drift = (bool(row[12]) != ground or np.linalg.norm(row[:3] - position) > .08
                     or np.linalg.norm(row[3:6] - velocity) > .8)
            if drift and not ground and velocity @ up < 0 and action[2] and action[3] and launching:
                self.pending_takeoff = 5
            if self.pending_takeoff:
                if ground:
                    action[2:4] = 1.
                    self.pending_takeoff = 0
                else:
                    action[2:4] = 0.
                    self.pending_takeoff -= 1
            # During landing lag a press can be ignored. The DS only reads
            # a new jump on a rising edge, so release before trying again.
            if drift and ground and self.jump_held and action[2] and np.any(future[:, 4] > 4.):
                action[2:4] = 0.
            self.jump_held = bool(action[2])
        action[:2] += self.gain * (axes @ correction)
        action[:2] /= max(1., np.linalg.norm(action[:2]))
        return action

    def __call__(self, state):
        up = -np.asarray(state["gravity"])
        position = np.asarray(state["position"]) / 100 + .45 * up
        a = self.predict(position, .6 * np.asarray(state["velocity"]), up, state["grounded"])
        keys = self.stick(state, a[:2] @ np.asarray(tangent(up)))
        keys += [key for key, value in zip(("jump", "crouch", "spin"), a[2:])
                 if value > .5 and not (self.ds and key == "spin")]
        return keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=Path)
    parser.add_argument("variant")
    parser.add_argument("route", type=Path)
    parser.add_argument("output", type=Path)
    fit(**vars(parser.parse_args()))
