"""Replay a native discovery on the CPU and CUDA kernels from one binary.

A route is compatible only if both sides reach the goal at the recorded
step. An identical death is a route rejection, not a CPU/GPU disagreement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl import BatchEnv
from mario_rl.gpu import GpuBatchEnv, default_library
from mario_rl.wrappers import action_table


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(level, variant, route, library, tolerance=.001):
    raw = json.loads(route.read_text())
    seed = raw["root_seed"]
    controls = np.asarray(action_table(raw["action_preset"]), np.float32)[raw["actions"]]
    if len(controls) == 0 or len(controls) != raw.get("steps", len(controls)):
        raise ValueError("Invalid discovery length")
    result = dict(variant=variant, seed=seed, route=route.name, controls=len(controls),
                  level_sha256=fingerprint(level), library_sha256=fingerprint(library),
                  route_sha256=fingerprint(route), first_difference=None, max_position_m=0.,
                  max_velocity_mps=0., tolerance=tolerance)
    with BatchEnv(str(level), num_envs=1, variant=variant, seed=seed, library=library) as host, \
            GpuBatchEnv(str(level), 1, variant, seed, library=library) as gpu:
        host.reset(seed=seed)
        gpu.reset(seed)
        actions = torch.as_tensor(controls, device=gpu.device)
        print("Comparing", route.name, len(controls), "controls", flush=True)
        for i, action in enumerate(controls):
            host.step(action[None, :])
            gpu.step_repeat(actions[i:i+1], actions[i:i+1], 1)
            x, y = host.observations[0], gpu.observations[0].cpu().numpy()
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Non-finite observation at step {i+1}")
            pos = float(np.linalg.norm((x[:3] - y[:3]) * 50))
            vel = float(np.linalg.norm((x[3:6] - y[3:6]) * 20))
            result["max_position_m"] = max(result["max_position_m"], pos)
            result["max_velocity_mps"] = max(result["max_velocity_mps"], vel)
            done = bool(host.terminated[0] or host.truncated[0])
            gpu_done = bool(gpu.terminated[0] or gpu.truncated[0])
            if (pos > tolerance or vel > tolerance or x[12] != y[12] or done != gpu_done) and result["first_difference"] is None:
                result["first_difference"] = dict(step=i+1, position_m=pos, velocity_mps=vel,
                                                  grounded=[bool(x[12]), bool(y[12])])
            if done or gpu_done or i+1 == len(controls):
                # Once one side stops there is no longer a shared window,
                # but the other backend can still complete the sequence.
                steps = [i + 1, i + 1]
                for k in range(i + 1, len(controls)):
                    if not done:
                        host.step(controls[k:k+1])
                        steps[0] += 1
                        done = bool(host.terminated[0] or host.truncated[0])
                    if not gpu_done:
                        gpu.step_repeat(actions[k:k+1], actions[k:k+1], 1)
                        steps[1] += 1
                        gpu_done = bool(gpu.terminated[0] or gpu.truncated[0])
                    if done and gpu_done:
                        break
                wins = [bool(e.terminated[0] and not e.truncated[0] and e.state(0)["success"])
                        for e in (host, gpu)]
                result.update(steps=i+1, cpu_steps=steps[0], gpu_steps=steps[1],
                              cpu_win=wins[0], gpu_win=wins[1],
                              route_compatible=all(wins) and i+1 == len(controls))
                break
            if (i + 1) % 1000 == 0:
                print(i + 1, result["max_position_m"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=Path)
    parser.add_argument("variant")
    parser.add_argument("route", type=Path)
    parser.add_argument("--library", type=Path, default=default_library())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check(args.level, args.variant, args.route, args.library.resolve())
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)
    sys.exit(int(not result["route_compatible"] or result["first_difference"] is not None))
