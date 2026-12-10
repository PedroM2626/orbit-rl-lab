"""CPU batch against GPU batch on one level, from one library, same actions.

Needs `tools/build.ps1 -Gpu`. Reports simulator controls per second for stepping alone
and with the body rays, and how far the two sets of observations ended apart. With
`--image SIZE` it also reports grayscale camera images per second.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.gpu import GpuBatchEnv  # noqa: E402


def actions(rng, n):
    first = np.zeros((n, 5), np.float32)
    first[:, :2] = rng.uniform(-1, 1, (n, 2))
    first[:, 2:4] = rng.random((n, 2)) < (0.3, 0.1)
    held = first.copy()
    held[:, 2] = 0
    return first, held


def run(env, plan, repeat, rays, gpu):
    """Steps through `plan`, resetting finished episodes; returns (step s, ray s)."""
    step_seconds = ray_seconds = 0.0
    out = None
    for decision, (first, held) in enumerate(plan):
        start = time.perf_counter()
        result = env.step_repeat(first, held, repeat)
        done = result[2] | result[3]
        if bool(done.any()):
            env.reset_done(done, seed=decision)
        if gpu:
            torch.cuda.synchronize()
        step_seconds += time.perf_counter() - start
        if rays is not None:
            start = time.perf_counter()
            out = env.sense_body(rays, 12.0, out)
            if gpu:
                torch.cuda.synchronize()
            ray_seconds += time.perf_counter() - start
    return step_seconds, ray_seconds


def images_per_second(env, size, gpu, frames=20):
    out = env.render(size, size, 1)  # allocate the buffers outside the timing
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(frames):
        env.render(size, size, 1, out=out)
    if gpu:
        torch.cuda.synchronize()
    return env.num_envs * frames / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/sweet_sweet_original.json")
    parser.add_argument("--variant", default="scenario_1")
    parser.add_argument("--envs", type=int, nargs="+", default=[512, 4096, 16384])
    parser.add_argument("--decisions", type=int, default=60)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--rays", type=int, default=20)
    parser.add_argument("--image", type=int, default=0, help="also time camera images of this side")
    args = parser.parse_args()
    yaw = np.arange(args.rays) * 2 * np.pi / max(args.rays, 1)
    rays = np.stack([np.sin(yaw), np.full(args.rays, -0.3), np.cos(yaw)], 1).astype(np.float32)
    rays = rays if args.rays else None
    print(f"{args.level.name}/{args.variant}: {args.decisions} decisions of {args.repeat} controls, {args.rays} rays")
    print("envs | side | step controls/s | with rays controls/s | max |obs gpu-cpu| (envs differing)")
    for n in args.envs:
        rng = np.random.default_rng(0)
        plan = [actions(rng, n) for _ in range(args.decisions)]
        controls = n * args.repeat * args.decisions
        finals = {}
        with GpuBatchEnv(args.level, n, variant=args.variant, seed=1) as gpu:
            with BatchEnv(args.level, variant=args.variant, num_envs=n, seed=1, library=gpu.library) as cpu:
                cpu.reset(seed=1)
                for side, env, on_gpu in (("cpu", cpu, False), ("gpu", gpu, True)):
                    step, ray = run(env, plan, args.repeat, rays, on_gpu)
                    obs = env.observations
                    finals[side] = obs.cpu().numpy() if on_gpu else obs.copy()
                    note = ""
                    if on_gpu:
                        difference = np.abs(finals["gpu"] - finals["cpu"]).max(1)
                        note = f"{difference.max():.3g} ({int((difference > 0).sum())})"
                    print(f"{n} | {side} | {controls / step:,.0f} | {controls / (step + ray):,.0f} | {note}", flush=True)
                    if args.image:
                        print(f"{n} | {side} | {images_per_second(env, args.image, on_gpu):,.0f} images/s", flush=True)


if __name__ == "__main__":
    main()
