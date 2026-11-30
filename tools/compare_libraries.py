"""Check that two native libraries step every level identically.

  python tools/compare_libraries.py OLD_LIBRARY NEW_LIBRARY [--steps 600]

Both step every level with the same seeded controls, and every observation, reward
and episode end must match bit for bit. N64 levels also run with the optional N64
responses on. Use it for changes meant only to make the simulator faster.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from benchmark_libraries import controls, n64_options
from mario_rl import BatchEnv


def variants(document):
    return [v["id"] for v in document.get("variants", [])] or [""]


def first_difference(level, variant, old, new, actions):
    with BatchEnv(level, variant=variant, num_envs=actions.shape[1], library=old) as a, \
         BatchEnv(level, variant=variant, num_envs=actions.shape[1], library=new) as b:
        for env in (a, b):
            env.reset(1)
        for step, action in enumerate(actions):
            for env in (a, b):
                env.step(action)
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
            runs = [(path, variant, "off") for variant in variants(document)]
            if document.get("physics_profile") == "mario64" and "run_speed" in (document.get("player_physics") or {}):
                changed = Path(temporary) / f"{path.stem}-on.json"
                changed.write_text(json.dumps({**document, "player_physics": {
                    **document["player_physics"], **n64_options()}}), encoding="utf-8")
                runs += [(changed, variant, "on") for variant in variants(document)]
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
