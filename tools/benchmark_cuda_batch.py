"""Measure fixed-scene serial/batched CUDA rendering with explicit work bounds.

Does not measure learner/simulation throughput or isolated hardware speed. Every
timed call is synchronized; both NumPy readback and device-output scopes are
identified. Existing training processes and their priority are never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np
import torch
from mario_rl import BatchEnv
from mario_rl.pixels import PixelRenderer
from benchmark_metadata import lower_own_priority, machine_report, provenance


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/tutorial.json")
    parser.add_argument("--variant", default="main")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-pairs", type=int, default=1 << 20)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh benchmark output")
    if min(*args.batches, args.size, args.repeats, args.max_pairs) < 1 or len(set(args.batches)) != len(args.batches):
        parser.error("Use positive settings and distinct batches")
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation and GPU are required")
    lowered = lower_own_priority()
    torch.set_num_threads(1)
    paths = [Path(__file__), ROOT / "python/mario_rl/pixels.py", ROOT / "python/mario_rl/gpu_raster.py", args.level]
    hashes = {str(p.resolve()): digest(p) for p in paths}
    renderer = PixelRenderer(args.level, args.variant, size=(args.size, args.size), backend="cuda")
    renderer._gpu.max_pairs = args.max_pairs
    rng = np.random.default_rng(0)
    with BatchEnv(args.level, variant=args.variant, num_envs=max(args.batches), seed=0, library=args.library) as env:
        for _ in range(80):
            actions = np.zeros((env.num_envs, 5), dtype=np.float32)
            actions[:, :2] = rng.uniform(-1, 1, (env.num_envs, 2))
            actions[:, 2] = rng.random(env.num_envs) < 0.1
            env.step(actions)
        states = [env.state(i) for i in range(env.num_envs)]
        native, native_hash = str(env.library_path), digest(env.library_path)
    rows = []
    for count in args.batches:
        subset = states[:count]
        scenes, colors = [], []
        for state in subset:
            cam, shades, light, length = renderer._camera_scene(state)
            valid = length > 1e-9
            scenes.append(cam[valid])
            colors.append(shades[valid] * light[valid, None])
        methods = {
            "serial_full_frame_numpy": lambda: np.stack([renderer.render(s) for s in subset]),
            "batch_full_frame_numpy": lambda: renderer.render_batch(subset),
            "serial_raster_numpy": lambda: np.stack([renderer._gpu.render(t, c, args.size, args.size, renderer.focal, renderer.far) for t, c in zip(scenes, colors)]),
            "batch_raster_numpy": lambda: renderer._gpu.render_batch(scenes, colors, args.size, args.size, renderer.focal, renderer.far),
            "batch_raster_device": lambda: renderer._gpu.render_batch(scenes, colors, args.size, args.size, renderer.focal, renderer.far, return_tensor=True),
        }
        outputs = {name: call() for name, call in methods.items()}
        reference = outputs["serial_full_frame_numpy"]
        parity = {}
        for name, output in outputs.items():
            array = output.cpu().numpy() if isinstance(output, torch.Tensor) else output
            difference = np.abs(reference.astype(int) - array.astype(int))
            parity[name] = {"mean_absolute_channel_error": float(difference.mean()), "maximum_channel_error": int(difference.max())}
            if parity[name]["maximum_channel_error"] > 1:
                raise AssertionError(f"Raster output differs: {name}: {parity[name]}")
        samples = {name: [] for name in methods}
        # Alternate ordering across repetitions; retain all individual measures.
        for repetition in range(args.repeats):
            names = list(methods)
            if repetition % 2:
                names.reverse()
            for name in names:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                result = methods[name]()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                samples[name].append({"repetition": repetition, "seconds": seconds, "frames_per_second": count / seconds, "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()})
                del result
        row = {"batch": count, "size": args.size, "input_triangles": [len(t) for t in scenes], "parity": parity, "measurements": samples, "median_frames_per_second": {name: count / statistics.median(s["seconds"] for s in values) for name, values in samples.items()}}
        rows.append(row)
        print(json.dumps({"batch": count, "median_frames_per_second": row["median_frames_per_second"]}), flush=True)
    if any(digest(Path(name)) != expected for name, expected in hashes.items()) or digest(Path(native)) != native_hash:
        raise RuntimeError("Benchmark inputs changed during measurement")
    report = {**provenance(ROOT), "kind": "fixed_scene_cuda_batch_render_comparison", "machine": machine_report(), "lowered_own_priority": lowered, "native_library": native, "native_sha256": native_hash, "input_sha256": hashes, "variant": args.variant, "max_pairs": args.max_pairs, "triangle_chunk": renderer._gpu.triangle_chunk, "warmup_calls_per_method": 1, "repeats": args.repeats, "states": states, "results": rows, "limits": ["Fixed states and reference chase cameras; this excludes simulation stepping, policy inference, learning and pixel stacking.", "Full-frame measurements include Python geometry/camera/lighting, near clipping, uploads, rasterization and NumPy readback. Raster measurements begin with prepared host camera-space geometry and include host near clipping/uploads; device output omits CPU readback.", "The triangle/pixel work limit includes the camera dimension; total input geometry and output images are separate allocations.", "Concurrent user workloads and three low-priority CPU study jobs remained active. These paired observations are not isolated hardware speedups or throughput guarantees."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
