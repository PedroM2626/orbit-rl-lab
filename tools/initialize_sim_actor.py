"""Initialize a two-control PPO actor from a verified simulator exploration success.

Only accepts the native explore command format. The network sees the same
masked vectors and body rays used by the PPO trainer. No game traces.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_sunshine_secret_pure_rl as train
from mario_rl import BatchEnv
from mario_rl.wrappers import action_table
from sim_local_policy import digest


def dataset(level, variant, route):
    d = json.loads(route.read_text())
    u = np.asarray(action_table(d["action_preset"]), np.float32)[d["actions"], :5]
    inputs = []
    seed = d["root_seed"]
    with BatchEnv(str(level), variant=variant, num_envs=1, seed=seed) as env:
        train.MASK = True
        env.reset(seed=seed)
        observe = train.Featurizer(1, 18000)
        for t, a in enumerate(u):
            x = observe(env)
            x[:, 17] = 0
            x[:, 64 + len(train.RAYS):] = 0
            inputs.append(x[0].copy())
            env.step(a[None, :])
            if env.terminated[0] or env.truncated[0]:
                if (t + 1 == len(u) and env.terminated[0] and not env.truncated[0]
                        and env.state(0)["success"]):
                    return torch.from_numpy(np.stack(inputs)), u
                break
    raise ValueError("Exploration did not reproduce a simulator win")


def labels(u, first, hold):
    # Cover both possible decision parities. Preserve the rising edge,
    # since the second control of a PPO decision releases jump.
    target = u.copy()
    target[1:, 2] *= (1 - u[:-1, 2])
    target[:-1, 2] = np.maximum(target[:-1, 2], target[1:, 2])
    off = target[:, None, :] - first[None, :, :5]
    cost = (off ** 2 * [1, 1, 4, 2, 2]).sum(2)
    cost[:-1] += ((u[1:, None, :2] - hold[None, :, :2]) ** 2).sum(2) * .4
    return torch.as_tensor(cost.argmin(1), dtype=torch.long)


def fit(level, variant, route, output, epochs, spin, hold_jump):
    torch.set_num_threads(3)
    torch.manual_seed(17)
    x, u = dataset(level, variant, route)
    first, hold = train.action_tables(hold_jump=hold_jump)
    if spin:
        first[:, 4], first[:, 5] = first[:, 5].copy(), 0.
    y = labels(u, first, hold)
    model = train.Policy(train.FEATURE_DIM, len(first), 512)
    model.update_stats(x)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    for epoch in range(epochs):
        for idx in torch.randperm(len(x)).split(256):
            logits, _ = model(x[idx])
            loss = torch.nn.functional.cross_entropy(logits, y[idx], label_smoothing=.025)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            with torch.no_grad():
                accuracy = (model(x)[0].argmax(1) == y).float().mean().item()
            print(epoch + 1, "training accuracy", accuracy, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    meta = dict(level=str(level.resolve()), variant=variant, level_sha256=digest(level),
                route_sha256=digest(route), epochs=epochs, controls=len(u), accuracy=accuracy,
                hold_jump=hold_jump, spin=spin)
    (output / "training_args.json").write_text(json.dumps(meta, indent=2))
    torch.save(dict(model=model.state_dict(), actions=first.tolist(), held_actions=hold.tolist(),
                    repeat=2, mask_obs=True, mask_clock=True, air_crouch_mask=False), output / "initial.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("level", type=Path)
    p.add_argument("variant")
    p.add_argument("route", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--spin", action="store_true")
    p.add_argument("--hold-jump", action="store_true")
    fit(**vars(p.parse_args()))

