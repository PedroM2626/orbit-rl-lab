"""Evaluate the privileged snapshot-based trajectory expert, optionally with action perturbations.

This evaluates a planner in the simulator. It is not a neural-policy evaluation
and does not establish success in the original game.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.planning import ReferenceTrace, ReplanningExpert


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", default="levels/sweet_sweet_original.json")
    p.add_argument("--variant", default="scenario_1")
    p.add_argument(
        "--sequence", default="examples/sequences/sweet_sweet_scenario_1.json"
    )
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--population", type=int, default=32)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--epsilon", type=float, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("runs/replanner.json"))
    p.add_argument(
        "--dataset",
        type=Path,
        help="Save visited observations and expert labels for imitation",
    )
    a = p.parse_args()
    if a.episodes < 1 or not 0 <= a.epsilon <= 1:
        p.error("Invalid episode count/noise")
    reference = ReferenceTrace.collect(a.level, a.variant, a.sequence)
    rng = np.random.default_rng(a.seed)
    records = []
    xs = []
    ys = []
    start = time.perf_counter()
    with BatchEnv(a.level, variant=a.variant) as env, ReplanningExpert(
        a.level,
        a.variant,
        reference,
        population=a.population,
        horizon=a.horizon,
        seed=a.seed,
    ) as teacher:
        for episode in range(a.episodes):
            env.reset(seed=a.seed + episode)
            perturbations = 0
            for step in range(len(reference.labels) + 300):
                with env.snapshot() as saved:
                    label, info = teacher.choose(saved, env.observations[0])
                if a.dataset:
                    xs.append(env.observations[0].copy())
                    ys.append(label)
                action = label
                if rng.random() < a.epsilon:
                    action = int(rng.integers(len(teacher.table)))
                    perturbations += 1
                env.step(teacher.table[action][None, :])
                if env.terminated[0] or env.truncated[0]:
                    break
            state = env.state()
            record = {
                "episode": episode,
                "success": state["success"],
                "steps": state["steps"],
                "perturbations": perturbations,
                "position": state["position"],
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    report = {
        "controller": "snapshot_replanning_expert",
        "learned_policy": False,
        "level": a.level,
        "variant": a.variant,
        "epsilon": a.epsilon,
        "seed": a.seed,
        "seconds": time.perf_counter() - start,
        "success_rate": sum(r["success"] for r in records) / len(records),
        "episodes": records,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if a.dataset:
        a.dataset.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.dataset,
            observations=np.asarray(xs),
            labels=np.asarray(ys),
            max_steps=reference.max_steps,
        )
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}))


if __name__ == "__main__":
    main()
