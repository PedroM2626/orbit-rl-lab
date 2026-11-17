"""Measure environment steps per second for each way of observing the simulation (single process, one thread of Python).

    python tools/benchmark_observations.py --level levels/sweet_sweet_original.json --seconds 6

One "step" is one agent action (1/30 s of game time, 4 simulation substeps). The vector rows use `BatchEnv`
(native batch, the Rust side can use several threads); the wrapper rows use the single-environment Gymnasium
`MarioEnv`, which is what a standard RL library would call. Numbers depend on the machine and the level.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv, MarioEnv  # noqa: E402
from mario_rl.pixels import PixelObservation  # noqa: E402
from mario_rl.wrappers import DiscreteActions, StateFeatures  # noqa: E402


def rate(step, seconds, warmup=20):
    for _ in range(warmup):
        step()
    count, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        step()
        count += 1
    return count / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    parser.add_argument("--variant", default="")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []

    def add(name, value, unit="steps/s"):
        rows.append({"observation": name, "rate": value, "unit": unit})
        print(f"{name:<58} {value:>12,.0f} {unit}", flush=True)

    for envs in (1, 16, 256, 1024):
        with BatchEnv(args.level, variant=args.variant, num_envs=envs) as env:
            env.reset(seed=0)
            actions = np.random.default_rng(0).uniform(-1, 1, (envs, 5)).astype(np.float32)

            def step():
                env.step(actions)
                done = env.terminated | env.truncated
                if done.any():
                    env.reset_done(done, seed=1)
            add(f"vector (64 floats), BatchEnv, {envs} env(s)", rate(step, args.seconds) * envs)
        if envs == 1:
            with BatchEnv(args.level, variant=args.variant) as env:
                env.reset(seed=0)
                add("JSON snapshot only (env.state), 1 env", rate(lambda: env.state(0), args.seconds, 5), "calls/s")

    def single(make, name, scale=1.0):
        env = make()
        env.reset(seed=0)
        action = env.action_space.sample()

        def step():
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
        add(name, rate(step, args.seconds) * scale)
        env.close()

    base = lambda: MarioEnv(args.level, variant=args.variant)  # noqa: E731
    single(base, "vector, Gymnasium MarioEnv (1 env)")
    single(lambda: StateFeatures(base()), "vector + 10 state features (JSON each step)")
    for size, gray, stack in (((64, 64), True, 4), ((84, 84), False, 4), ((128, 128), False, 1)):
        label = f"pixels {size[0]}x{size[1]} {'gray' if gray else 'RGB'} x{stack} frames"
        single(lambda size=size, gray=gray, stack=stack: PixelObservation(base(), size=size, stack=stack, grayscale=gray), label)
    summary = {"machine": {"system": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
               "level": str(args.level), "seconds_per_row": args.seconds, "rows": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
