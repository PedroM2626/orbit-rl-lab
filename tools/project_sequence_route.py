"""Project a successful native replay into offline planner reference points.

This is a privileged reachability aid, never a learner or RL training input.
Projection requires actual native success, even if input metadata says otherwise.
The resulting waypoints do not award success in the destination mission.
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


def project(
    sequence, output, *, spacing=2.0, air_spacing=6.0, target=None, seed=0, library=None
):
    sequence, output = Path(sequence).resolve(), Path(output).resolve()
    if sequence == output:
        raise ValueError("Projection must preserve its source recording")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Simulation seed must be an unsigned 64-bit integer")
    if not np.isfinite([spacing, air_spacing]).all() or min(spacing, air_spacing) <= 0:
        raise ValueError("Projection spacing must be finite and positive")
    if target is not None and (
        np.asarray(target).shape != (3,) or not np.isfinite(target).all()
    ):
        raise ValueError("Target must contain three finite coordinates")
    recording = json.loads(sequence.read_text(encoding="utf-8-sig"))
    level = Path(recording["level"])
    if not level.is_absolute():
        level = ROOT / level
    document = json.loads(level.read_text(encoding="utf-8-sig"))
    variant = next(v for v in document["variants"] if v["id"] == recording["variant"])
    goal = next(
        (
            c
            for c in document.get("collectibles", [])
            if c["id"] == variant.get("goal_star")
        ),
        {},
    )
    counter_kinds = {
        "coins": {"coin", "red_coin"},
        "red_coins": {"red_coin"},
        "blue_coins": {"blue_coin"},
        "purple_coins": {"purple_coin"},
        "stars": {"star"},
    }
    needed = set().union(
        *(counter_kinds.get(key, set()) for key in goal.get("requires", {}))
    )
    declared = {}
    for field in ("collected", "activated_switches", "broken_breakables"):
        values = recording.get(f"required_{field}", [])
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"Required {field} must be a list of entity IDs")
        declared[field] = set(values)
    required_ids = {
        c["id"]
        for c in document.get("collectibles", [])
        if c["id"] != goal.get("id") and c["kind"] in needed
    } | declared["collected"]
    sources = {
        (c.get("spawn") or {}).get("source")
        for c in document.get("collectibles", [])
        if c["id"] in required_ids
    }
    event_ids = {
        "collected": required_ids,
        "activated_switches": sources | declared["activated_switches"],
        "broken_breakables": sources | declared["broken_breakables"],
    }
    points, frames = [], []
    events = {}
    with BatchEnv(
        level,
        variant=recording["variant"],
        seed=seed,
        library=library,
        character=recording.get("character"),
        secondary_nozzle=recording.get("secondary_nozzle"),
    ) as env:
        previous = env.state()
        points.append(previous["position"])
        frames.append(0)
        stable = 0
        for frame, control in enumerate(
            np.repeat(saved_controls(recording), recording["hold"], axis=0), 1
        ):
            env.step(control[None, :])
            state = env.state()
            frame_events = []
            for field, allowed in event_ids.items():
                for item_id in sorted(
                    (set(state.get(field, [])) - set(previous.get(field, []))) & allowed
                ):
                    frame_events.append({"field": field, "id": item_id})
            stable = stable + 1 if state["grounded"] else 0
            distance = np.linalg.norm(np.asarray(state["position"]) - points[-1])
            if (
                (stable >= 2 and distance > spacing)
                or distance > air_spacing
                or state["success"]
                or frame_events
            ):
                points.append(state["position"])
                frames.append(frame)
                if frame_events:
                    events[str(len(points) - 1)] = frame_events
            previous = state
            if state["terminated"] or state["truncated"]:
                break
        if not state["success"]:
            raise ValueError("Source recording does not reach native success")
        for field, required in declared.items():
            missing = required.difference(state.get(field, []))
            if missing:
                raise ValueError(
                    f"Source recording misses required {field}: {sorted(missing)}"
                )
        native_hash = hashlib.sha256(env.library_path.read_bytes()).hexdigest()
    if target is not None:
        nearest = int(np.argmin(np.linalg.norm(np.asarray(points) - target, axis=1)))
        points, frames = points[: nearest + 1] + [list(target)], frames[
            : nearest + 1
        ] + [None]
        events = {key: value for key, value in events.items() if int(key) <= nearest}
    if len(points) < 2:
        raise ValueError("A reference projection needs at least two points")
    result = {
        "kind": "privileged_native_route_projection_not_rl_data",
        "source_sequence_sha256": hashlib.sha256(sequence.read_bytes()).hexdigest(),
        "source_level_sha256": hashlib.sha256(level.read_bytes()).hexdigest(),
        "source_native_sha256": native_hash,
        "source_variant": recording["variant"],
        "source_character": recording.get("character"),
        "source_secondary_nozzle": recording.get("secondary_nozzle"),
        "simulation_seed": seed,
        "body_offset": 0,
        "waypoints": points,
        "native_frames": frames,
        "required_events": events,
        "notice": "Body-center reference points for offline native search; the target mission still requires its own actual native success.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spacing", type=float, default=2)
    parser.add_argument("--air-spacing", type=float, default=6)
    parser.add_argument("--target", type=float, nargs=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    result = project(**vars(args))
    print(f"Projected {len(result['waypoints'])} native reference points")


if __name__ == "__main__":
    main()
