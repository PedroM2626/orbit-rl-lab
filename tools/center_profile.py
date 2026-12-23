"""Write Center of the Universe with everything that is known about the game's own rules.

  python tools/center_profile.py RECORDING.jsonl OUTPUT.json [--level levels/center_of_the_universe_original.json]

It takes the mechanisms of calibrate_retail_routes, the movement laws and hits of the Petari decompilation
(`petari_center` in compare_galaxy_walk), the enemies and Thwomps of galaxy_enemies, and the direction of the game's
camera along a recorded run (`camera_path`). RECORDING is a trace of tools/dolphin_telemetry.py. The level and the
recording come from the owner's disc: keep the output out of Git.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from calibrate_retail_routes import calibrated  # noqa: E402
from center_course import course_prefix  # noqa: E402
from compare_galaxy_walk import with_center  # noqa: E402
from route_physics import load  # noqa: E402


def camera_path(rows, apart=1.0, turned=4.0, still=0.3):
    """Where the camera looks along a recorded run: a point every `apart` metres, or where it turned."""
    points = []
    for row in rows:
        place, look = np.array(row["position"]) / 100, -np.array(row["camera"][2], float)
        look /= np.linalg.norm(look)
        if points:
            moved, same = np.linalg.norm(place - points[-1][0]), look @ points[-1][1]
            if moved < still or moved < apart and same > np.cos(np.radians(turned)):
                continue
        points.append((place, look))
    return [dict(position=place.round(3).tolist(), look=look.tolist()) for place, look in points]


def settle(level):
    """The rules of the first game as Sweet Sweet was last calibrated with (docs/REVERSE_ENGINEERING.md)."""
    physics = level["player_physics"]
    physics.update(backflip_speed=19.605, combo_seconds=.12, long_jump_forward=9.9, long_jump_speed=9.21, max_health=3)
    physics["air_spin_response"]["release_speed"] = -1.032
    physics["galaxy_air"].update(coast=3, fall_entry=.1, ledge=.3)
    physics["galaxy_moves"].update(long_jump_lag=0., long_jump_lag_forward=0., pound_fall_frame=17,
                                   pound_spin_fall_frame=42)
    physics["galaxy_foot"].pop("step_up", None)
    ground = physics["ground_response"]
    ground["galaxy_walk"].update(inertia_crouch=.95, stick_delay_frames=1)
    ground["galaxy_walk"]["turn"]["waits"] = True
    return level


def center(level, rows):
    level = settle(with_center(calibrated(level, "center")))
    level["camera_path"] = camera_path(course_prefix(rows))
    return level


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/center_of_the_universe_original.json")
    args = parser.parse_args()
    level = center(json.loads(args.level.read_text(encoding="utf8")), load(args.recording))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(level), encoding="utf8")
    print(f"{args.output}: {len(level['camera_path'])} camera points, "
          f"{sum('galaxy_actor' in e for e in level['enemies'])} enemies with their own rules")


if __name__ == "__main__":
    main()
