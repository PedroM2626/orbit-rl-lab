"""Check that two native libraries step every level identically.

  python tools/compare_libraries.py OLD_LIBRARY NEW_LIBRARY [--steps 600]

Both step every level with the same seeded controls, and every observation, reward
and episode end must match bit for bit. So must the distance sensors, which every
tenth control look around and below each character, near and far. N64 levels with
measured player figures also run without any optional N64 response and with all of
them, whichever they ship with. Use it for changes meant only to make the simulator
faster.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from benchmark_libraries import controls, with_responses
from mario_rl import BatchEnv


def variants(document):
    return [v["id"] for v in document.get("variants", [])] or [""]


def sensor_rays(observations, rng, count=24):
    """Rays from around each character: any direction, and straight down."""
    envs = len(observations)
    rays = np.zeros((envs, count, 6), np.float32)
    rays[..., :3] = observations[:, None, :3] * 50.0 + rng.uniform(-4.0, 4.0, (envs, count, 3))
    rays[..., 3:] = rng.normal(size=(envs, count, 3))
    rays[:, count // 2:, 3:] = (0.0, -1.0, 0.0)
    return rays


def first_difference(level, variant, old, new, actions):
    with BatchEnv(level, variant=variant, num_envs=actions.shape[1], library=old) as a, \
         BatchEnv(level, variant=variant, num_envs=actions.shape[1], library=new) as b:
        for env in (a, b):
            env.reset(1)
        rng = np.random.default_rng(20261130)
        for step, action in enumerate(actions):
            for env in (a, b):
                env.step(action)
            if step % 10 == 0:
                rays = sensor_rays(a.observations, rng)
                for reach in (1.5, 30.0, 500.0):
                    if a.raycast(rays, reach).tobytes() != b.raycast(rays, reach).tobytes():
                        return f"step {step}, distance sensors at range {reach}"
            for name in ("observations", "rewards", "terminated", "truncated"):
                x, y = getattr(a, name), getattr(b, name)
                if x.tobytes() != y.tobytes():
                    where = np.argwhere(x != y)
                    return f"step {step}, {name} at {where[0].tolist() if len(where) else 'NaN bits'}"
            done = a.terminated | a.truncated
            if done.any():
                mask = done.copy()
                for env in (a, b):
                    env.reset_done(mask, step)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--envs", type=int, default=8)
    args = parser.parse_args()
    old, new = args.old.resolve(), args.new.resolve()
    actions = controls(args.steps, args.envs)
    checked, failed = 0, []
    with TemporaryDirectory() as temporary:
        for path in sorted((ROOT / "levels").glob("*.json")):
            document = json.loads(path.read_text(encoding="utf-8-sig"))
            if "spawn" not in document:
                continue
            runs = [(path, variant, "shipped") for variant in variants(document)]
            if document.get("physics_profile") == "mario64" and "run_speed" in (document.get("player_physics") or {}):
                for mode, enabled in (("off", False), ("on", True)):
                    changed = with_responses(document, enabled)
                    if changed != document:
                        copy = Path(temporary) / f"{path.stem}-{mode}.json"
                        copy.write_text(json.dumps(changed), encoding="utf-8")
                        runs += [(copy, variant, mode) for variant in variants(document)]
            for level, variant, mode in runs:
                difference = first_difference(level, variant, old, new, actions)
                checked += 1
                if difference:
                    failed.append((path.name, variant, mode, difference))
                    print("DIFFERS", path.name, variant, mode, difference, flush=True)
    print(f"{checked} level variants checked over {args.steps} steps and {args.envs} environments; "
          f"{len(failed)} differ")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
