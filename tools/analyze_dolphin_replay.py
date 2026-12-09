"""Summarise an open-loop Dolphin replay written by tools/dolphin_replay_trajectory.py."""
import json
import sys
from pathlib import Path

import numpy as np


def main(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["samples"]
    g0, s0 = np.array(d["start_game_m"]), np.array(d["start_sim_m"])
    print(f"{path}\n  controls={d['controls']} decisions_run={len(rows)} end={d.get('end')} error={d.get('error')}")
    err, first = [], {}
    for r in rows:
        if "sim_m" not in r:
            err.append(np.nan)
            continue
        gd = np.array(r["game_cm"]) / 100 - g0
        sd = np.array(r["sim_m"]) - s0
        e = float(np.hypot(*(gd - sd)[[0, 2]]))
        err.append(e)
        for t in (0.5, 1, 2, 5, 10):
            if e > t and t not in first:
                first[t] = r["i"]
    print("  first decision with horizontal sim-vs-game error above m:", first)
    deaths = [r["i"] for r in rows if r["dead"]]
    print(f"  game death at decision: {deaths[:1]}  complete: {any(r['complete'] for r in rows)}")
    last = rows[-1]
    gd = np.array(last["game_cm"]) / 100 - g0
    print(f"  final game offset from start (m): x={gd[0]:.1f} y={gd[1]:.1f} z={gd[2]:.1f}; star offset from start (m): "
          f"x={d['goal_star_sim'][0] - d['start_sim_m'][0]:.1f} z={d['goal_star_sim'][2] - d['start_sim_m'][2]:.1f}")
    sim_rows = [r for r in rows if "sim_m" in r]
    if sim_rows:
        sd = np.array(sim_rows[-1]["sim_m"]) - s0
        print(f"  final sim offset (m): x={sd[0]:.1f} y={sd[1]:.1f} z={sd[2]:.1f} sim_success={sim_rows[-1].get('sim_success')}")
    for r in rows[:: max(1, len(rows) // 14)]:
        if "sim_m" not in r:
            continue
        gd = np.array(r["game_cm"]) / 100 - g0
        sd = np.array(r["sim_m"]) - s0
        print(f"  i={r['i']:5d} game=({gd[0]:7.1f},{gd[1]:6.1f},{gd[2]:7.1f}) sim=({sd[0]:7.1f},{sd[1]:6.1f},{sd[2]:7.1f}) "
              f"err={err[r['i']]:6.1f} hp={r['health']}/{r.get('sim_health')} grounded={r['grounded']}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
