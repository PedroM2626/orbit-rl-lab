"""Check the committed replay corpus on the selected native build."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from verify_sequences import ROOT, digest, saved_controls
from verify_collections import verify as verify_collection
from mario_rl import BatchEnv
from mario_rl.build import native_build_target
from mario_rl.env import _find_library
from mario_rl.replay import ReplayController


SEQUENCES = ROOT / "examples" / "sequences"
LINUX = "x86_64-unknown-linux-gnu"
WINDOWS_GNU = "x86_64-pc-windows-gnu"
WINDOWS_MSVC = "x86_64-pc-windows-msvc"
FAST_SILVER = "ttc_ds_luigi_star_7_fast"
FAST_SILVER_LINUX = FAST_SILVER + "_linux"
CORO_EX2_RED = "sunshine_coro_ex2_red_coins"
CORO_EX2_RED_MSVC = CORO_EX2_RED + "_msvc"
# Recordings whose feedback replay on Linux ends at another control than on Windows.
LINUX_EXPECTED_STEPS = {}


def recording(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def trace_for(path, record, controls):
    own = path.with_suffix(".npz")
    if own.is_file():
        return ReplayController(own), own
    if record["level"] != "levels/ttc_ds_original.json":
        return None, None
    variant = re.fullmatch(r"hundred_coins_star_[1-7]_(slow|fast)", record["variant"])
    if not variant:
        return None, None
    reference = f"hundred_coins_star_1_{variant[1]}"
    if record.get("provenance", {}).get("searched_variant") != reference:
        return None, None
    shared = path.with_name(f"ttc_ds_{reference}.npz")
    controller = ReplayController(shared)
    if not np.array_equal(controls, controller.controls):
        raise ValueError(f"{path.stem} does not match its shared trace's controls")
    return controller, shared


def replay_recording(
    path, *, library=None, target=None, episodes=8, seed=0, start_delay=0
):
    if start_delay < 0:
        raise ValueError("Start delay must be nonnegative")
    record = recording(path)
    target = native_build_target(library) if target is None else target
    controls = np.repeat(saved_controls(record), record["hold"], axis=0)
    controller, trace = trace_for(path, record, controls)
    expected_steps = record["steps"]
    if target == LINUX:
        expected_steps = LINUX_EXPECTED_STEPS.get(path.stem, expected_steps)
    expected_steps += start_delay
    adjusted = 0
    with BatchEnv(
        ROOT / record["level"],
        variant=record["variant"],
        num_envs=episodes,
        seed=seed,
        library=library,
        character=record.get("character"),
        secondary_nozzle=record.get("secondary_nozzle"),
    ) as env:
        controls_to_run = len(controls) + (90 if controller else 0)
        if start_delay:
            idle = np.zeros((episodes, controls.shape[1]), dtype=np.float32)
            for _ in range(start_delay):
                env.step(idle)
                if (env.terminated | env.truncated).all():
                    controls_to_run = 0
                    break
        for step in range(controls_to_run):
            original = controls[min(step, len(controls) - 1)]
            control = original
            if controller is not None:
                control = controller.action(step, env.observations[0], env=env)
                adjusted += not np.array_equal(original, control)
            env.step(np.repeat(control[None, :], episodes, axis=0))
            if (env.terminated | env.truncated).all():
                break
        states = [env.state(i) for i in range(episodes)]

    expected_stars = record.get("expected_stars", 1)
    outcomes = []
    for i, state in enumerate(states):
        errors = []
        if not state["success"] or not state["terminated"] or state["truncated"]:
            errors.append("missing native terminal success")
        if abs(state["steps"] - expected_steps) > (90 if controller else 0):
            errors.append(f"finished at step {state['steps']}, expected {expected_steps}")
        if expected_stars is not None and state["stars"] != expected_stars:
            errors.append(f"expected {expected_stars} stars, got {state['stars']}")
        if "expected_power" in record and state["avatar"]["power"] != record["expected_power"]:
            errors.append(f"expected power {record['expected_power']}, got {state['avatar']['power']}")
        for field in ("collected", "activated_switches", "broken_breakables"):
            missing = set(record.get(f"required_{field}", [])) - set(state[field])
            if missing:
                errors.append(f"missing {field}: {sorted(missing)}")
        for field in ("coins", "red_coins", "health", "deaths"):
            if f"expected_{field}" in record and state[field] != record[f"expected_{field}"]:
                errors.append(f"expected {field} {record[f'expected_{field}']}, got {state[field]}")
        outcomes.append({
            "seed": seed + i, "steps": state["steps"], "position": state["position"],
            "errors": errors,
        })
    return {
        "name": path.stem, "variant": record["variant"], "expected_steps": expected_steps,
        "trace": trace.name if trace else None, "adjusted_controls": adjusted,
        "episodes": episodes, "accepted_episodes": sum(not r["errors"] for r in outcomes),
        "results": outcomes,
    }


def verify_corpus(library):
    target = native_build_target(library)
    rows = []
    for path in sorted(SEQUENCES.glob("*.json")):
        row = {"name": path.stem}
        data = recording(path)
        if (path.stem == FAST_SILVER and target not in (WINDOWS_GNU, WINDOWS_MSVC)
                or path.stem == FAST_SILVER_LINUX and target != LINUX
                or path.stem == CORO_EX2_RED and target == WINDOWS_MSVC
                or path.stem == CORO_EX2_RED_MSVC and target != WINDOWS_MSVC):
            row.update(status="different_target", recording_target=data["recording_target"])
        else:
            episodes, seed = (1, data["simulation_seed"]) if data.get("seed_specific") else (8, 0)
            if "nonterminal" in data.get("kind", ""):
                row.update(verify_collection(path, episodes=episodes, seed=seed, library=library))
            else:
                row = replay_recording(path, library=library, target=target, episodes=episodes, seed=seed)
            row["status"] = "passed" if row["accepted_episodes"] == row["episodes"] else "failed"
        rows.append(row)
        if row["status"] != "passed":
            print(row["name"], row["status"], row.get("accepted_episodes", ""), flush=True)
    return {
        "native_target": target, "native_sha256": digest(library), "full_start": True,
        "counts": dict(Counter(row["status"] for row in rows)), "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = verify_corpus(_find_library(args.library))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["native_target"], report["counts"], flush=True)
    return int(report["counts"].get("failed", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
