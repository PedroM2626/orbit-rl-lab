"""Compare the simulator with the Super Mario 64 DS moves that measure_sm64ds.py recorded.

First the record itself: a short vertical rule must give each jump's heights from the
buttons and the speed before the jump alone. Then the simulator replays the same inputs on
a flat pad with the DS player figures of the imported Tick Tock Clock.

  python tools/compare_sm64ds_moves.py [--moves FILE] [--library LIBRARY] [--output REPORT]
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
from ds_responses import add_measured_responses, without_responses  # noqa: E402

# The measured vertical rule, in game units and 30 Hz controls.
GRAVITY, HELD_GRAVITY, RELEASED_GRAVITY = 4.0, 3.25, 8.0
LONG_JUMP_GRAVITY = 2.0
TERMINAL = 75.0
# Launch speeds, which the player parameter adapter also reads from the ROM; the long
# jump's is its `long_jump_speed`.
LAUNCH = {"jump": 42.0, "double": 52.0, "triple": 69.0, "backflip": 62.0, "side_flip": 62.0, "long_jump": 30.0}
RUN_BONUS = 0.25
# The jumps each move makes, in order. The ground pound has its own hang and is left out.
FLIGHTS = {
    "jump_tap": ["jump"], "jump_hold4": ["jump"], "jump_hold10": ["jump"], "jump_hold40": ["jump"],
    "walk_jump": ["jump"], "run_jump": ["jump"], "run_jump_release": ["jump"], "run_jump_let_go": ["jump"],
    "backflip": ["backflip"], "long_jump": ["long_jump"], "side_flip": ["side_flip"],
    "triple_delay2": ["jump", "double", "triple"], "triple_delay5": ["jump", "double", "triple"],
    "triple_delay8": ["jump", "jump", "jump"], "triple_delay12": ["jump", "jump", "jump"],
}


def horizontal_speeds(samples):
    points = np.asarray(samples)
    return np.hypot(np.diff(points[:, 0]), np.diff(points[:, 2]))


def flights(move):
    """(first airborne sample, first sample back on the floor) of each jump."""
    ground = move["start"][1]
    heights = [sample[1] - ground for sample in move["samples"]]
    found, start = [], None
    for index, height in enumerate(heights):
        if height > 1 and start is None:
            start = index
        elif height <= 1 and start is not None:
            found.append((start, index))
            start = None
    return found, heights


def predict(move, kind, start, end, speed_before):
    """The heights of samples start..end-1 by the vertical rule."""
    bonus = RUN_BONUS * speed_before if kind in ("jump", "double", "triple") else 0.0
    gravity = LONG_JUMP_GRAVITY if kind == "long_jump" else GRAVITY
    velocity = LAUNCH[kind] + bonus - gravity
    height, heights = velocity, [velocity]
    for index in range(start + 1, end):
        if kind != "long_jump":
            # Letting go of B does not cut the triple jump.
            held = kind == "triple" or "B" in move["buttons"][index]["keys"]
            gravity = (HELD_GRAVITY if held else RELEASED_GRAVITY) if velocity > 0 else GRAVITY
        velocity = max(velocity - gravity, -TERMINAL)
        height += velocity
        heights.append(height)
    return heights


def check_rule(moves):
    rows = []
    for name, kinds in FLIGHTS.items():
        move = moves[name]
        found, heights = flights(move)
        speeds = horizontal_speeds([move["start"], *move["samples"]])
        # A long jump's landing leaves a bounce of a few units, which is no jump.
        found = [(a, b) for a, b in found if max(heights[a:b]) > 20]
        if len(found) < len(kinds):
            raise ValueError(f"{name}: expected {len(kinds)} jumps, found {len(found)}")
        for kind, (start, end) in zip(kinds, found):
            # speeds[k] is the movement that ends at sample k.
            before = float(speeds[start - 1]) if start else 0.0
            if before < 0.5 and start and move["buttons"][start - 1]["pad"]:
                # Pushing into a wall: the movement no longer shows the speed the game uses.
                rows.append({"move": name, "jump": kind, "left_out": "started against a wall"})
                continue
            error = np.abs(np.subtract(predict(move, kind, start, end, before), heights[start:end]))
            rows.append({"move": name, "jump": kind, "controls": end - start,
                         "apex": round(max(heights[start:end]), 2), "speed_before": round(before, 2),
                         "max_height_error": round(float(error.max()), 3)})
    return rows


def flat_pad(responses=False):
    course = json.loads((ROOT / "levels/ttc_ds_original.json").read_text(encoding="utf-8-sig"))
    physics = without_responses(course["player_physics"])
    if responses:
        physics = add_measured_responses({"player_physics": physics})["player_physics"]
    return {"schema_version": 1, "id": "ds_pad", "name": "DS flat pad", "physics_profile": "mario64_ds",
            "spawn": {"position": [0, 0.45, 0]}, "gravity": course["gravity"],
            "player_physics": physics, "max_steps": 100000,
            "bounds": {"min": [-900, -50, -900], "max": [900, 200, 900]},
            "platforms": [{"id": "ground", "position": [0, -0.5, 0], "size": [1700, 1, 1700]}]}


def control(entry, run_speed, responses):
    # The moves go one way along x (UL, the run) and back (DR). Without Y the walk's top
    # speed in the game is 9 units, which the stick's strength stands in for. The measured
    # ground response squares the stick, so it takes the root.
    along = {"UL": 1.0, "DR": -1.0, "U": 1.0, "": 0.0}[entry["pad"]]
    strength = 1.0 if "Y" in entry["keys"] else 0.09 * 30 / run_speed
    if responses and "Y" not in entry["keys"]:
        strength = strength ** 0.5
    return [along * strength, 0.0, float("B" in entry["keys"]), float("c" in entry["keys"]), 0.0]


def simulate(level, library, move, run_speed, responses=False):
    from mario_rl import BatchEnv

    with BatchEnv(level, library=library) as env:
        env.reset(0)
        for _ in range(30):
            env.step(np.zeros((1, 5), np.float32))
        positions = [env.state()["position"]]
        for entry in move["buttons"]:
            env.step(np.array([control(entry, run_speed, responses)], np.float32))
            positions.append(env.state()["position"])
    # Metres to game units.
    return np.asarray(positions) * 100


def compare_simulator(moves, library, responses=False):
    pad = flat_pad(responses)
    physics = pad["player_physics"]
    run_speed = physics["ground_response"]["top_speed"] if responses else physics["run_speed"]
    rows = []
    with TemporaryDirectory() as folder:
        level = Path(folder) / "ds_pad.json"
        level.write_text(json.dumps(pad), encoding="utf-8")
        for name, move in moves.items():
            if name == "fall":
                continue
            game = np.asarray([move["start"], *move["samples"]])
            ours = simulate(level, library, move, run_speed, responses)
            figures = {}
            for label, path in (("game", game), ("simulator", ours)):
                speeds = horizontal_speeds(path)
                figures[label] = {"highest": round(float((path[:, 1] - path[0, 1]).max()), 1),
                                  "distance": round(float(speeds.sum()), 1),
                                  "top_speed": round(float(speeds.max()), 2)}
            height_gap = (game[:, 1] - game[0, 1]) - (ours[:, 1] - ours[0, 1])
            speed_gap = horizontal_speeds(game) - horizontal_speeds(ours)
            rows.append({"move": name, **figures,
                         "height_rmse": round(float(np.sqrt(np.mean(height_gap ** 2))), 1),
                         "speed_rmse": round(float(np.sqrt(np.mean(speed_gap ** 2))), 2)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moves", type=Path, default=ROOT / "benchmarks/ds_player_moves_20261201.json")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from mario_rl.env import _find_library

    record = json.loads(args.moves.read_text(encoding="utf-8"))
    library = _find_library(args.library)
    rule = check_rule(record["moves"])
    simulator = compare_simulator(record["moves"], library)
    measured = compare_simulator(record["moves"], library, responses=True)
    checked = [row for row in rule if "left_out" not in row]
    worst = max(row["max_height_error"] for row in checked)
    print(f"vertical rule: {len(checked)} jumps, largest height error {worst} game units; "
          f"left out {len(rule) - len(checked)} started against a wall")
    print("game / simulator as the courses have it / simulator with the measured responses")
    for row, with_responses in zip(simulator, measured):
        game, ours, ported = row["game"], row["simulator"], with_responses["simulator"]
        print(f"{row['move']:18} height {game['highest']:6.1f} / {ours['highest']:6.1f} / {ported['highest']:6.1f}  "
              f"distance {game['distance']:7.1f} / {ours['distance']:7.1f} / {ported['distance']:7.1f}  "
              f"top speed {game['top_speed']:5.1f} / {ours['top_speed']:5.1f} / {ported['top_speed']:5.1f}  "
              f"rmse height {row['height_rmse']:6.1f} / {with_responses['height_rmse']:6.1f}  "
              f"speed {row['speed_rmse']:5.2f} / {with_responses['speed_rmse']:5.2f}")
    if args.output:
        report = {"kind": "sm64ds_moves_against_the_simulator", "moves_sha256": sha256(
            args.moves.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                  "native_sha256": sha256(Path(library).read_bytes()).hexdigest(),
                  "vertical_rule": {"gravity": GRAVITY, "held_rising_gravity": HELD_GRAVITY,
                                    "released_rising_gravity": RELEASED_GRAVITY,
                                    "long_jump_gravity": LONG_JUMP_GRAVITY, "launch": LAUNCH,
                                    "run_bonus": RUN_BONUS, "terminal": TERMINAL,
                                    "jumps_checked": len(checked), "largest_height_error": worst,
                                    "jumps": rule},
                  "simulator": simulator, "simulator_with_responses": measured}
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
