"""Test a two-control Galaxy policy from spawn under changing camera yaw."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl import BatchEnv
import train_sweet_pure_rl as train


def quantize(control, yaw, residual):
    """Round to eight camera directions and carry the unused stick component."""
    length = np.hypot(control[:, 0], control[:, 1])
    active = length > .1
    c, s = np.cos(yaw), np.sin(yaw)
    x, z = control[:, 0], control[:, 1]
    local = np.stack((x*c + z*s, z*c - x*s), axis=1) / np.maximum(length, .1)[:, None]
    wanted = local + residual
    step = np.pi / 4
    angle = np.round(np.arctan2(wanted[:, 1], wanted[:, 0]) / step) * step
    chosen = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    residual[:] = np.clip(wanted - chosen, -.5, .5) * active[:, None]
    control[:, 0] = (chosen[:, 0]*c - chosen[:, 1]*s) * active
    control[:, 1] = (chosen[:, 0]*s + chosen[:, 1]*c) * active


@torch.inference_mode()
def evaluate(model, level, variant, n, seed, sampled):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    yaw = rng.uniform(0, 2*np.pi, n)
    residual = np.zeros((n, 2))
    policy = train.Policy(train.FEATURE_DIM, len(model["actions"]), model["model"]["body.0.weight"].shape[0])
    policy.load_state_dict(model["model"])
    policy.eval()
    torch.manual_seed(seed)
    tables = [np.asarray(model[k], np.float32) for k in ("actions", "held_actions")]
    done = np.zeros(n, bool)
    wins = np.zeros(n, bool)
    with BatchEnv(str(level), variant=variant, num_envs=n, seed=seed) as env:
        env.reset(seed=seed)
        features = train.Featurizer(n, 18000)
        for _ in range(6000):
            x = features(env)
            x[:, 17] = 0
            x[:, 64 + len(train.RAYS):] = 0
            logits, _ = policy(torch.as_tensor(x))
            index = (torch.distributions.Categorical(logits=logits).sample()
                     if sampled else logits.argmax(-1)).numpy()
            for table in tables:
                action = table[index].copy()
                quantize(action, yaw, residual)
                env.step(action)
                for i in np.flatnonzero(~done & env.terminated & ~env.truncated):
                    wins[i] = env.state(int(i))["success"]
                done |= env.terminated | env.truncated
            if done.all():
                break
            yaw += rng.normal(0, .01, n)
    return dict(wins=int(wins.sum()), trials=n, unfinished=int((~done).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("level", type=Path)
    parser.add_argument("variant")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not model["mask_clock"] or not model["mask_obs"] or model["repeat"] != 2:
        parser.error("Expected a masked two-control checkpoint")
    train.MASK = train.MASK_CLOCK = True
    train.AIR_CROUCH_MASK = False
    print(json.dumps({mode: evaluate(model, args.level, args.variant, args.n, args.seed,
                                     mode == "sampled") for mode in ("greedy", "sampled")}))
