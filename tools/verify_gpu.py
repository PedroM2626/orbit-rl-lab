"""Does the GPU batch give what the CPU batch gives, level by level?

Needs `tools/build.ps1 -Gpu`. Every level file and variant runs in its own process (a
GPU fault ends the CUDA context), stepping both sides with the same actions, resets and
body rays, then comparing observations, rewards, flags and full states. Camera images and
the extra feature observations are compared on copies of the GPU's own states, so that they
measure the renderer and not the drift of the two simulations.
"""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def actions(rng, n):
    """Extended 8-wide rows: stick, jump, crouch, spin and the three extra buttons."""
    import numpy as np

    first = np.zeros((n, 8), np.float32)
    angle = rng.uniform(0, 2 * math.pi, n)
    strength = (rng.random(n) < 0.9).astype(np.float32)
    first[:, 0] = np.sin(angle) * strength
    first[:, 1] = np.cos(angle) * strength
    first[:, 2:] = rng.random((n, 6)) < (0.35, 0.1, 0.1, 0.08, 0.02, 0.1)
    held = first.copy()
    held[:, 2] = (rng.random(n) < 0.15).astype(np.float32) * first[:, 2]
    return first, held


def differences(a, b, path="", out=None):
    """Paths where two JSON-like states differ, with the largest numeric gap."""
    out = {} if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a.keys() | b.keys():
            differences(a.get(key), b.get(key), f"{path}.{key}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for index, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f"{path}[{index}]", out)
    elif a != b:
        gap = abs(a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else math.inf
        out[path] = max(gap, out.get(path, 0.0))
    return out


def one(level, variant, envs, decisions, repeat):
    """Runs in the child process; prints one JSON line."""
    import numpy as np
    import torch

    from mario_rl import BatchEnv
    from mario_rl.gpu import GpuBatchEnv

    report = {"envs": envs, "obs": 0.0, "reward": 0.0, "rays": 0.0, "flags": 0, "ended": 0, "state": {},
              "pixels": 0, "pixels_differing": 0, "pixels_above_2": 0, "features": 0.0}
    with GpuBatchEnv(level, envs, variant=variant, seed=5) as gpu:
        report["level_bytes"], report["block_bytes"] = gpu.device_bytes
        with BatchEnv(level, variant=variant, num_envs=envs, seed=5, library=gpu.library) as cpu:
            cpu.reset(seed=5)
            rng = np.random.default_rng(11)
            sample = min(envs, 16)
            twin = BatchEnv(level, variant=variant, num_envs=sample, library=gpu.library)

            def compare_pictures():
                images = gpu.render(64, 64, 3)[:sample].cpu().numpy().astype(int)
                state, avatar = gpu.state_features()[:sample], gpu.avatar_features()[:sample]
                for index in range(sample):
                    gpu.download(index, twin, slot=index)
                gap = np.abs(images - twin.render(64, 64, 3)).max(axis=-1)
                report["pixels"] += gap.size
                report["pixels_differing"] += int((gap > 0).sum())
                report["pixels_above_2"] += int((gap > 2).sum())
                for mine, theirs in ((state, twin.state_features()), (avatar, twin.avatar_features())):
                    gap = np.abs(mine.cpu().numpy() - theirs)
                    report["features"] = max(report["features"], float(np.nan_to_num(gap, nan=np.inf).max()))

            def compare_obs():
                gap = np.abs(gpu.observations.cpu().numpy() - cpu.observations)
                report["obs"] = max(report["obs"], float(np.nan_to_num(gap, nan=np.inf).max()))

            compare_obs()
            compare_pictures()
            first = held = None
            for decision in range(decisions):
                # Hold a heading for a few decisions, so that characters get somewhere.
                if decision % 5 == 0:
                    first, held = actions(rng, envs)
                _, reward, term, trunc = gpu.step_repeat(first, held, repeat, decision % 2 == 0)
                _, creward, cterm, ctrunc, _ = cpu.step_repeat(first, held, repeat, decision % 2 == 0)
                report["reward"] = max(report["reward"], float(np.abs(reward.cpu().numpy() - creward).max()))
                report["flags"] += int((term.cpu().numpy() != cterm).sum() + (trunc.cpu().numpy() != ctrunc).sum())
                compare_obs()
                done = cterm | ctrunc
                report["ended"] += int(done.sum())
                if done.any():
                    gpu.reset_done(done, seed=decision)
                    cpu.reset_done(done, seed=decision)
                    compare_obs()
                if decision % 10 == 9:
                    gap = np.abs(gpu.sense_body(None, 20.0).cpu().numpy() - cpu.sense_body(None, 20.0))
                    report["rays"] = max(report["rays"], float(gap.max()))
                    compare_pictures()
            for index in range(0, envs, max(envs // 8, 1)):
                for path, gap in differences(gpu.state(index), cpu.state(index)).items():
                    report["state"][path] = max(gap, report["state"].get(path, 0.0))
    report["state"] = dict(sorted(report["state"].items(), key=lambda kv: -kv[1])[:6])
    torch.cuda.synchronize()
    print("RESULT " + json.dumps(report))


def cases(paths):
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "variants" not in data and "spawn" not in data:
            continue
        names = [v["id"] for v in data.get("variants", [])] or [""]
        for name in names:
            yield path, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("levels", type=Path, nargs="*", help="default: every file in levels/")
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--decisions", type=int, default=60)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1, help="cases verified at a time")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child is not None:
        one(args.levels[0], args.child, args.envs, args.decisions, args.repeat)
        return 0
    from mario_rl.gpu import default_library

    print(f"library: {default_library()}", flush=True)  # MARIO_RL_GPU_LIBRARY chooses it, not MARIO_RL_LIBRARY
    paths = args.levels or sorted((ROOT / "levels").glob("*.json"))
    def verify(case):
        path, variant = case
        command = [sys.executable, __file__, str(path), "--child", variant, "--envs", str(args.envs),
                   "--decisions", str(args.decisions), "--repeat", str(args.repeat)]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=900)
            line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
            report = json.loads(line[7:]) if line else {"error": (done.stderr.strip().splitlines() or ["?"])[-1]}
        except subprocess.TimeoutExpired:
            report = {"error": "timeout"}
        report.update(level=path.name, variant=variant)
        report["exact"] = "error" not in report and not (
            report["obs"] or report["reward"] or report["rays"] or report["flags"] or report["state"]
            or report["pixels_differing"] or report["features"])
        return report

    results, failed = [], 0
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        for report in pool.map(verify, cases(paths)):
            failed += "error" in report
            results.append(report)
            summary = report.get("error") or ("exact" if report["exact"] else
                                              f"obs {report['obs']:.3g} reward {report['reward']:.3g} "
                                              f"rays {report['rays']:.3g} flags {report['flags']} state {report['state']} "
                                              f"pixels {report['pixels_differing']}/{report['pixels']} "
                                              f"({report['pixels_above_2']} above 2) features {report['features']:.3g}")
            print(f"{report['level']} [{report['variant']}] ended={report.get('ended', '-')}: {summary}", flush=True)
            if args.out:
                args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    exact = sum(r["exact"] for r in results)
    print(f"{len(results)} cases: {exact} exact, {len(results) - exact - failed} differing, {failed} failed")
    good = [r for r in results if "error" not in r]
    total, differing, above = (sum(r[k] for r in good) for k in ("pixels", "pixels_differing", "pixels_above_2"))
    print(f"images: {differing} of {total} pixels differ, {above} by more than 2 levels")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
