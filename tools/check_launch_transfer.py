"""Compare the first running long jump from spawn with Dolphin telemetry."""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from route_physics import samples

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl import BatchEnv


def angle(v):
    return math.degrees(math.atan2(v[0], -v[2]))


def measure(env, data, launch, landing):
    env.reset(seed=0)
    result = {}
    for i in range(1, (landing or launch + 15) + 1):
        env.step(np.array([data[i - 1]["action"]], dtype=np.float32))
        obs = env.observations[0]
        if env.terminated[0] or env.truncated[0]:
            raise ValueError(f"Simulator stopped on control {i} before the first landing")
        if i == launch:
            result["launched"] = bool(obs[12] < .5 and obs[4] > 0)
            result["heading_error_deg"] = abs(
                (angle(obs[3:6]) - angle(data[i]["velocity"]) + 180) % 360 - 180)
        if i == launch + 15 or i == landing:
            centre = np.array(data[i]["feet"]) + .45 * np.array(data[i]["up"])
            key = "landing_error_m" if i == landing else "flight_error_m"
            result[key] = float(np.linalg.norm(centre - obs[:3] * 50))
    return result


def compare(level, variant, traces):
    config = json.loads(level.read_text())
    swing = config["player_physics"]["ground_response"]["turn"]["swing"]
    rows = []
    for trace in traces:
        with trace.open() as stream:
            data = samples([json.loads(line) for line in stream])
        launch = next((i for i in range(1, len(data)) if not data[i]["grounded"]), None)
        if launch is None or len(data) <= launch + 15:
            raise ValueError(f"Missing opening flight in {trace}")
        landing = next((i for i in range(launch, len(data)) if data[i]["grounded"]), None)
        if (not all(data[launch - 1]["action"][2:4]) or (landing and landing <= launch + 15)
                or any(row["skip"] for row in data[:landing or launch + 15])):
            raise ValueError(f"Expected an uninterrupted opening long jump in {trace}")
        rows.append(dict(trace=trace.name, launch=launch, landing=landing, data=data))
    summary = {}
    with TemporaryDirectory() as folder:
        for name in ("baseline", "turn_on_long_jump"):
            swing["turn_on_long_jump"] = name != "baseline"
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(config))
            with BatchEnv(str(path), variant=variant, num_envs=1, seed=0) as env:
                for row in rows:
                    row[name] = measure(env, row["data"], row["launch"], row["landing"])
            summary[name] = {key: float(np.mean([r[name][key] for r in rows if key in r[name]]))
                             for key in sorted(set().union(*(r[name] for r in rows)))}
    for row in rows:
        del row["data"]
    return dict(mean=summary, trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=Path)
    parser.add_argument("variant")
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
