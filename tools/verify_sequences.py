"""Replay searched sequences from the level spawn and record native evidence.

These are planner reachability checks, not learned-policy evaluations. No data
is fed into an RL learner. The level, action sequence and native DLL are hashed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.wrappers import action_table


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_controls(sequence):
    """Decode discrete or continuous recordings without changing their timing."""
    hold = sequence.get("hold")
    if type(hold) is not int or hold < 1:
        raise ValueError("Hold must be a positive integer")
    if "controls" in sequence:
        if "actions" in sequence:
            raise ValueError("Save either controls or action labels, not both")
        controls = np.asarray(sequence["controls"], dtype=np.float32)
        if (
            controls.ndim != 2
            or controls.shape[0] < 1
            or controls.shape[1] not in (5, 8)
        ):
            raise ValueError(
                "Continuous controls must have nonempty shape (steps, 5 or 8)"
            )
        if not np.isfinite(controls).all() or (np.abs(controls) > 1).any():
            raise ValueError("Controls must be finite values in [-1, 1]")
        return controls
    table = action_table(sequence["preset"])
    raw = sequence.get("actions", [])
    if not isinstance(raw, list) or not raw or any(type(v) is not int for v in raw):
        raise ValueError("Action labels must be a nonempty list of integers")
    labels = np.asarray(raw, dtype=np.int64)
    if labels.min() < 0 or labels.max() >= len(table):
        raise ValueError("Action label outside the saved preset")
    return table[labels]


def verify(sequence_path, episodes=8, seed=0, library=None):
    sequence_path = Path(sequence_path).resolve()
    sequence = json.loads(sequence_path.read_text(encoding="utf-8-sig"))
    if episodes < 1:
        raise ValueError("Episodes must be positive")
    controls = saved_controls(sequence)
    level = Path(sequence["level"])
    if not level.is_absolute():
        level = ROOT / level
    library = _find_library(library)
    with BatchEnv(
        level,
        variant=sequence["variant"],
        num_envs=episodes,
        seed=seed,
        library=library,
        character=sequence.get("character"),
        secondary_nozzle=sequence.get("secondary_nozzle"),
    ) as env:
        returns = np.zeros(episodes)
        done = np.zeros(episodes, dtype=bool)
        for control in controls:
            action = np.repeat(control[None, :], episodes, axis=0)
            for _ in range(sequence["hold"]):
                _, reward, term, trunc, _ = env.step(action)
                returns += np.where(done, 0, reward)
                done |= term | trunc
            if done.all():
                break
        states = [env.state(i) for i in range(episodes)]
    return {
        "sequence": (
            sequence_path.relative_to(ROOT).as_posix()
            if sequence_path.is_relative_to(ROOT)
            else str(sequence_path)
        ),
        "sequence_sha256": digest(sequence_path),
        "sequence_semantic_sha256": hashlib.sha256(
            json.dumps(sequence, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "level": (
            level.relative_to(ROOT).as_posix()
            if level.is_relative_to(ROOT)
            else str(level)
        ),
        "level_sha256": digest(level),
        "level_semantic_sha256": hashlib.sha256(
            json.dumps(
                json.loads(level.read_text(encoding="utf-8-sig")),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "variant": sequence["variant"],
        "character": sequence.get("character"),
        "secondary_nozzle": sequence.get("secondary_nozzle"),
        "preset": sequence.get("preset", "continuous"),
        "action_dim": int(controls.shape[1]),
        "hold": sequence["hold"],
        "episodes": episodes,
        "successes": sum(bool(s["success"]) for s in states),
        "expected_steps_match": all(s["steps"] == sequence["steps"] for s in states),
        "native_library": library.name,
        "native_sha256": digest(library),
        "results": [
            {
                "seed": seed + i,
                "success": s["success"],
                "steps": s["steps"],
                "stars": s["stars"],
                "position": s["position"],
                "return": float(returns[i]),
            }
            for i, s in enumerate(states)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = [verify(p, args.episodes, args.seed, args.library) for p in args.sequences]
    report = {
        "kind": "searched_sequence_reachability_not_learned_policy",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "full_start": True,
        "results": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for r in rows:
        print(
            f"{r['variant']}: {r['successes']}/{r['episodes']} full-start successes; steps match: {r['expected_steps_match']}"
        )
    return (
        0
        if all(
            r["successes"] == r["episodes"] and r["expected_steps_match"] for r in rows
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
