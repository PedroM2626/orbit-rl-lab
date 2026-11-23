"""Measure environment steps per second for each way of observing the simulation (single process, one thread of Python).

    python tools/benchmark_observations.py --level levels/sweet_sweet_original.json --seconds 6

One "step" is one agent action (1/30 s of game time, 4 simulation substeps). The vector rows use `BatchEnv`
(native batch, the Rust side can use several threads); the wrapper rows use the single-environment Gymnasium
`MarioEnv`, which is what a standard RL library would call. Numbers depend on the machine and the level.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv, MarioEnv  # noqa: E402
from mario_rl.env import _find_library  # noqa: E402
from mario_rl.pixels import PixelObservation  # noqa: E402
from mario_rl.wrappers import DiscreteActions, StateFeatures  # noqa: E402
from benchmark_metadata import machine_report, provenance, lower_own_priority


def rate(step, seconds, warmup=20, steps=None):
    for _ in range(warmup):
        step()
    count, start = 0, time.perf_counter()
    while count < steps if steps is not None else time.perf_counter() - start < seconds:
        step()
        count += 1
    return count / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level", type=Path, default=Path("levels/sweet_sweet_original.json")
    )
    parser.add_argument("--variant", default="")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--low-priority", action="store_true")
    parser.add_argument(
        "--context", default="Uncontrolled background workload; no isolation claimed"
    )
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument(
        "--steps-per-row",
        type=int,
        help="Fixed work per backend instead of a wall-clock duration",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--pixel-backends",
        choices=("batch", "auto", "native", "numpy", "cuda"),
        nargs="+",
        default=["batch"],
        help="batch: frames drawn natively by BatchEnv.render; native/numpy: the per-frame PixelRenderer (JSON + Python)",
    )
    parser.add_argument("--pixels-only", action="store_true")
    parser.add_argument(
        "--blas-threads",
        type=int,
        help="Optional threadpoolctl limit for reproducible raster comparisons",
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError("Choose a fresh observation report path")
    if (
        args.seconds <= 0
        or (args.blas_threads is not None and args.blas_threads < 1)
        or (args.steps_per_row is not None and args.steps_per_row < 1)
    ):
        parser.error("Use positive duration/thread/sample counts")
    priority_applied = lower_own_priority() if args.low_priority else False
    identity, hardware = provenance(ROOT), machine_report()
    thread_limit = None
    if args.blas_threads is not None:
        from threadpoolctl import threadpool_limits

        thread_limit = threadpool_limits(limits=args.blas_threads)
    rows = []

    def add(name, value, unit="steps/s"):
        rows.append({"observation": name, "rate": value, "unit": unit})
        print(f"{name:<58} {value:>12,.0f} {unit}", flush=True)

    for envs in (() if args.pixels_only else (1, 16, 256, 1024)):
        with BatchEnv(
            args.level, variant=args.variant, num_envs=envs, library=args.library
        ) as env:
            env.reset(seed=0)
            actions = (
                np.random.default_rng(0).uniform(-1, 1, (envs, 5)).astype(np.float32)
            )

            def step():
                env.step(actions)
                done = env.terminated | env.truncated
                if done.any():
                    env.reset_done(done, seed=1)

            add(
                f"vector (64 floats), BatchEnv, {envs} env(s)",
                rate(step, args.seconds, steps=args.steps_per_row) * envs,
            )
            for include_avatar in (False, True):
                env.reset(seed=0)

                def step_features():
                    step()
                    pieces = [env.observations, env.state_features()]
                    if include_avatar:
                        pieces.append(env.avatar_features())
                    # Match the collector's actual concatenation/allocation.
                    return np.concatenate(pieces, axis=1)

                count = 108 if include_avatar else 76
                add(
                    f"vector + native features ({count} floats), BatchEnv, {envs} env(s)",
                    rate(step_features, args.seconds, steps=args.steps_per_row) * envs,
                )
                if include_avatar and hasattr(env._lib, "mrl_raycast"):
                    env.reset(seed=0)

                    def step_ranges():
                        vector = step_features()
                        return np.concatenate([vector, env.sense() / 20.0], axis=1)

                    add(
                        f"vector + native features + range sensors (120 floats), BatchEnv, {envs} env(s)",
                        rate(step_ranges, args.seconds, steps=args.steps_per_row)
                        * envs,
                    )
        if envs == 1:
            with BatchEnv(
                args.level, variant=args.variant, library=args.library
            ) as env:
                env.reset(seed=0)
                add(
                    "JSON snapshot only (env.state), 1 env",
                    rate(
                        lambda: env.state(0), args.seconds, 5, steps=args.steps_per_row
                    ),
                    "calls/s",
                )

    def single(make, name, scale=1.0):
        env = make()
        env.reset(seed=0)
        env.action_space.seed(0)
        action = env.action_space.sample()

        def step():
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()

        add(name, rate(step, args.seconds, steps=args.steps_per_row) * scale)
        env.close()

    base = lambda: MarioEnv(
        args.level, variant=args.variant, library=args.library
    )  # noqa: E731
    if not args.pixels_only:
        single(base, "vector, Gymnasium MarioEnv (1 env)")
        single(
            lambda: StateFeatures(base()), "vector + 10 state features (JSON each step)"
        )
    if "batch" in args.pixel_backends:
        for envs in (1, 16, 64, 256):
            with BatchEnv(
                args.level, variant=args.variant, num_envs=envs, library=args.library
            ) as env:
                env.reset(seed=0)
                actions = (
                    np.random.default_rng(0)
                    .uniform(-1, 1, (envs, 5))
                    .astype(np.float32)
                )
                buffer = None

                def step_render():
                    nonlocal buffer
                    env.step(actions)
                    done = env.terminated | env.truncated
                    if done.any():
                        env.reset_done(done, seed=1)
                    buffer = env.render(64, 64, 1, out=buffer)

                add(
                    f"pixels 64x64 gray, BatchEnv.render, {envs} env(s)",
                    rate(step_render, args.seconds, steps=args.steps_per_row) * envs,
                )
    for backend in args.pixel_backends:
        for size, gray, stack in (
            ((64, 64), True, 4),
            ((84, 84), False, 4),
            ((128, 128), False, 1),
        ):
            label = f"pixels {size[0]}x{size[1]} {'gray' if gray else 'RGB'} x{stack} frames ({backend})"
            options = (
                {"batch_render": True}
                if backend == "batch"
                else {"backend": backend, "batch_render": False}
            )
            single(
                lambda size=size, gray=gray, stack=stack, options=options: PixelObservation(
                    base(), size=size, stack=stack, grayscale=gray, **options
                ),
                label,
            )
    library = _find_library(args.library)
    summary = {
        **identity,
        "schema_version": 2,
        "kind": "python_observation_and_rendering_benchmark",
        "machine": {
            **hardware,
            "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
        },
        "conditions": {
            "context": args.context,
            "low_priority_applied": priority_applied,
            "policy_inference_or_training": False,
        },
        "library": str(library),
        "level": str(args.level),
        "variant": args.variant,
        "seconds_per_row": args.seconds if args.steps_per_row is None else None,
        "level_sha256": hashlib.sha256(args.level.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "renderer_sha256": hashlib.sha256(
            (ROOT / "python/mario_rl/pixels.py").read_bytes()
        ).hexdigest(),
        "gpu_raster_sha256": (
            hashlib.sha256(
                (ROOT / "python/mario_rl/gpu_raster.py").read_bytes()
            ).hexdigest()
            if "cuda" in args.pixel_backends
            else None
        ),
        "sensor_source_sha256": hashlib.sha256(
            (ROOT / "python/mario_rl/sensors.py").read_bytes()
        ).hexdigest(),
        "steps_per_row": args.steps_per_row,
        "blas_threads": args.blas_threads,
        "rows": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if thread_limit is not None:
        thread_limit.restore_original_limits()


if __name__ == "__main__":
    main()
