"""Benchmark native CPU `BatchEnv.render` vs fast CUDA `GpuBatchRenderer` (`mrl_scene`) vs legacy JSON CUDA."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.pixels import BatchPixelSource  # noqa: E402


LEVELS = [
    ("tutorial", "levels/tutorial.json", "segment_landing"),
    ("sweet_sweet", "levels/sweet_sweet.json", ""),
    ("tick_tock_clock", "levels/tick_tock_clock.json", ""),
]


def bench_backend(level_path: Path, variant: str, num_envs: int, backend: str, steps: int = 30, size: int = 64):
    device = torch.device("cuda")
    with BatchEnv(level_path, variant=variant, num_envs=num_envs, seed=0) as env:
        src = BatchPixelSource(env, level_path, variant, size, 1, device, backend=backend)
        actions = np.zeros((num_envs, env.action_dim), dtype=np.float32)
        actions[:, 1] = 1.0
        # Warmup
        for _ in range(3):
            env.step(actions)
            _ = src.render()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step(actions)
            _ = src.render()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fps = (num_envs * steps) / dt
        extra = {}
        if src._gpu_scene is not None:
            extra["scene_capacity"] = src._gpu_scene.capacity
        return {
            "fps": round(fps, 1),
            "ms_per_batch": round(1000.0 * dt / steps, 3),
            "steps": steps,
            **extra,
        }


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required")
    report = {
        "date": "2026-12-05",
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "size": 64,
        "channels": 1,
        "results": {},
    }
    for name, rel, variant in LEVELS:
        level_path = ROOT / rel
        report["results"][name] = {}
        for num_envs in (4, 16, 64, 256):
            row = {}
            steps = 40 if num_envs <= 64 else 20
            row["native"] = bench_backend(level_path, variant, num_envs, "native", steps=steps)
            row["cuda"] = bench_backend(level_path, variant, num_envs, "cuda", steps=steps)
            if num_envs <= 64:
                ref_steps = 4 if (name == "tick_tock_clock" and num_envs == 64) else min(steps, 10)
                row["cuda_reference"] = bench_backend(
                    level_path, variant, num_envs, "cuda-reference", steps=ref_steps
                )
            report["results"][name][str(num_envs)] = row
            print(f"{name} n={num_envs}: {row}", flush=True)
    out = ROOT / "benchmarks/gpu_scene_raster_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
