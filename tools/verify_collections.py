"""Verify all active coins in a scene without inventing a terminal goal.

Acceptance requires a full-spawn replay, every active coin, exact saved step
count, positive health, no death/respawn and no terminal success or truncation.
These offline controls are not training data or learned policies.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COINS = {"coin", "red_coin", "blue_coin", "purple_coin"}


def semantic_hash(document):
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def collection_targets(document, variant):
    selected = next((v for v in document.get("variants", []) if v["id"] == variant), None)
    if selected is None and (variant or document.get("variants")):
        raise ValueError("Unknown collection variant")
    if selected and selected.get("goal_star"):
        raise ValueError("Collection acceptance requires a variant without a goal star")
    targets = sorted(
        item["id"] for item in document.get("collectibles", [])
        if item["kind"] in COINS and (not item.get("variants") or variant in item["variants"])
    )
    if not targets:
        raise ValueError("Collection acceptance requires at least one active coin")
    return targets


def accepted(state, targets, steps):
    return (
        set(targets).issubset(state.get("collected", []))
        and state.get("steps") == steps
        and state.get("health", 0) > 0
        and state.get("deaths") == 0
        and state.get("success") is False
        and state.get("terminated") is False
        and state.get("truncated") is False
    )


def evidence_errors(root, row):
    """Check saved fingerprints and acceptance without claiming to replay physics."""
    root = Path(root)
    errors, documents = [], {}
    for key in ("sequence", "level"):
        documents[key] = json.loads((root / row[key]).read_text(encoding="utf-8-sig"))
        if semantic_hash(documents[key]) != row.get(key + "_semantic_sha256"):
            errors.append(f"Stale collection {key} fingerprint: {row['sequence']}")
    sequence, level = documents["sequence"], documents["level"]
    try:
        targets = collection_targets(level, row["variant"])
    except ValueError as error:
        return [*errors, str(error)]
    episodes = row.get("episodes", 0)
    results = row.get("results", [])
    steps = sequence.get("steps", 0)
    if (
        type(steps) is not int or steps < 1
        or sequence.get("variant") != row["variant"]
        or (root / sequence.get("level", "")).resolve() != (root / row["level"]).resolve()
        or any(row.get(key) != sequence.get(key) for key in ("character", "secondary_nozzle"))
        or row.get("required_coins") != targets
        or type(episodes) is not int or episodes < 8
        or row.get("accepted_episodes") != episodes or len(results) != episodes
        or len({r.get("seed") for r in results}) != episodes
        or not all(accepted(r, targets, steps) for r in results)
    ):
        errors.append(f"Incomplete nonterminal collection evidence: {row['sequence']}")
    return errors


def verify(sequence_path, episodes=8, seed=0, library=None):
    import sys
    import numpy as np

    sys.path.insert(0, str(ROOT / "python"))
    from mario_rl import BatchEnv
    from mario_rl.env import _find_library
    from verify_sequences import saved_controls, digest

    if type(episodes) is not int or episodes < 1:
        raise ValueError("Episodes must be positive")
    sequence_path = Path(sequence_path).resolve()
    sequence = json.loads(sequence_path.read_text(encoding="utf-8-sig"))
    controls = saved_controls(sequence)
    steps = sequence.get("steps")
    if type(steps) is not int or steps < 1 or steps != len(controls) * sequence["hold"]:
        raise ValueError("Saved steps must match the complete control sequence")
    level_path = (ROOT / sequence["level"]).resolve()
    document = json.loads(level_path.read_text(encoding="utf-8-sig"))
    targets = collection_targets(document, sequence["variant"])
    library = _find_library(library)
    with BatchEnv(level_path, variant=sequence["variant"], num_envs=episodes,
                  seed=seed, library=library, character=sequence.get("character"),
                  secondary_nozzle=sequence.get("secondary_nozzle")) as env:
        for control in controls:
            actions = np.repeat(control[None, :], episodes, axis=0)
            for _ in range(sequence["hold"]):
                env.step(actions)
        states = [env.state(i) for i in range(episodes)]
    results = [
        {"seed": seed + i, **{key: state[key] for key in (
            "collected", "steps", "health", "deaths", "success", "terminated", "truncated", "position"
        )}} for i, state in enumerate(states)
    ]
    def relative(path):
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    return {
        "sequence": relative(sequence_path), "sequence_sha256": digest(sequence_path),
        "sequence_semantic_sha256": semantic_hash(sequence),
        "level": relative(level_path), "level_sha256": digest(level_path),
        "level_semantic_sha256": semantic_hash(document), "variant": sequence["variant"],
        "character": sequence.get("character"), "secondary_nozzle": sequence.get("secondary_nozzle"),
        "required_coins": targets, "episodes": episodes,
        "accepted_episodes": sum(accepted(state, targets, steps) for state in states),
        "native_library": library.name, "native_sha256": digest(library), "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    rows = [verify(path, args.episodes, args.seed, args.library) for path in args.sequences]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "kind": "nonterminal_coin_collection_not_policy_or_shine",
        "created_utc": datetime.now(timezone.utc).isoformat(), "full_start": True,
        "acceptance": "all active coins; exact saved steps; positive HP; no death/respawn, native success, termination or truncation; optional items excluded",
        "results": rows,
    }, indent=2) + "\n", encoding="utf8")
    for row in rows:
        print(f"{row['level']}:{row['variant']}: {row['accepted_episodes']}/{row['episodes']} collections; no Shine asserted")
    return int(any(row["accepted_episodes"] != row["episodes"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
