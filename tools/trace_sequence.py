"""Record native state references for a successful offline regression sequence.

The trace supports feedback regression across builds. It is not an RL dataset;
the controller changes inputs only and must still achieve native success.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from verify_sequences import saved_controls


def trace(sequence, output, *, seed=None, library=None):
    sequence, output = Path(sequence).resolve(), Path(output).resolve()
    if output == sequence or output.suffix != ".npz":
        raise ValueError("Use a separate .npz output path")
    record = json.loads(sequence.read_text(encoding="utf-8-sig"))
    seed = record.get("simulation_seed", 0) if seed is None else seed
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Simulation seed must be an unsigned 64-bit integer")
    level = Path(record["level"])
    if not level.is_absolute():
        level = ROOT / level
    controls = np.repeat(saved_controls(record), record["hold"], axis=0)
    with BatchEnv(
        level,
        variant=record["variant"],
        character=record.get("character"),
        secondary_nozzle=record.get("secondary_nozzle"),
        seed=seed,
        library=library,
    ) as env:
        observations = [env.observations[0, :6].copy()]
        for index, action in enumerate(controls):
            env.step(action[None, :])
            observations.append(env.observations[0, :6].copy())
            if env.terminated[0] or env.truncated[0]:
                controls = controls[: index + 1]
                break
        state = env.state()
        if not state["success"] or state["steps"] != record["steps"]:
            raise ValueError(
                "Source recording must reach native success at its recorded terminal step"
            )
        metadata = {
            "kind": "offline_feedback_regression_not_rl_data",
            "simulation_seed": seed,
            "variant": record["variant"],
            "character": record.get("character"),
            "secondary_nozzle": record.get("secondary_nozzle"),
            "sequence_sha256": hashlib.sha256(sequence.read_bytes()).hexdigest(),
            "level_sha256": hashlib.sha256(level.read_bytes()).hexdigest(),
            "native_sha256": hashlib.sha256(env.library_path.read_bytes()).hexdigest(),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            observations=np.asarray(observations),
            controls=controls,
            metadata=np.array(json.dumps(metadata, sort_keys=True)),
        )
    temporary.replace(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--library", type=Path)
    print(json.dumps(trace(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
