"""Paired Dolphin vs. simulator comparison for Galaxy 2 acrobatics on Twisty Trials:
Backflip, Long Jump + mid-air Spin, and Triple Jump combo."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
import dolphin_scenario_compare as dsc  # noqa: E402
from mario_rl.build import native_build_target  # noqa: E402
from mario_rl.env import _find_library  # noqa: E402


CAPTURES = [
    ("twisty_backflip", "runs/verification/dolphin_backflip_twisty_20261205.json"),
    ("twisty_longjump_spin", "runs/verification/dolphin_longjump_spin_twisty_20261205.json"),
    ("twisty_triplejump", "runs/verification/dolphin_triplejump_twisty_20261205.json"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    library = _find_library(None)
    twisty_level = ROOT / "levels/twisty_trials_original.json"
    if not twisty_level.is_file():
        twisty_level = ROOT / "runs/dolphin_scn/twisty_tmp.json"
    if not twisty_level.is_file():
        raise SystemExit("Import Twisty Trials first (levels/twisty_trials_original.json or runs/dolphin_scn/twisty_tmp.json)")

    # Override level path for dolphin_scenario_compare if using local runs/ import
    dsc.COURSES = {
        **dsc.COURSES,
        "twisty": (
            "motor8-smg2.yaml",
            1,
            "SecretAthleticGalaxy",
            str(twisty_level),
            "spinning_spinning",
        ),
    }

    report = {
        "date": "2026-12-05",
        "kind": "galaxy2_acrobatics_dolphin_comparison",
        "native_target": native_build_target(library),
        "native_library_sha256": sha256_file(library),
        "control_rate_hz": 30,
        "captures": {},
    }
    for label, rel in CAPTURES:
        path = ROOT / rel
        cap = json.loads(path.read_text(encoding="utf-8"))
        samples = cap["samples"]
        idle = next((i for i, s in enumerate(samples) if s["keys"]), 1)
        game = np.array([s["position_cm"] for s in samples], dtype=np.float64)
        game = game - game[idle - 1]
        ours = dsc.simulate(cap, library=library, heading=dsc.HEADING)
        ours = ours - ours[idle - 1]

        errs = np.linalg.norm(ours - game, axis=1)
        planar_errs = np.hypot(ours[:, 0] - game[:, 0], ours[:, 2] - game[:, 2])
        y_errs = np.abs(ours[:, 1] - game[:, 1])

        game_peak_y = float(game[:, 1].max())
        ours_peak_y = float(ours[:, 1].max())
        game_reach = float(np.hypot(game[-1, 0], game[-1, 2]))
        ours_reach = float(np.hypot(ours[-1, 0], ours[-1, 2]))

        report["captures"][label] = {
            "course": cap["course"],
            "capture_sha256": sha256_file(path),
            "state_sha256": cap["state_sha256"],
            "phases": cap["phases"],
            "samples": len(samples),
            "game_peak_height_cm": round(game_peak_y, 2),
            "sim_peak_height_cm": round(ours_peak_y, 2),
            "peak_height_diff_cm": round(ours_peak_y - game_peak_y, 2),
            "game_final_planar_cm": round(game_reach, 2),
            "sim_final_planar_cm": round(ours_reach, 2),
            "final_planar_diff_cm": round(ours_reach - game_reach, 2),
            "max_y_err_cm": round(float(y_errs[idle:].max()), 2),
            "max_planar_err_cm": round(float(planar_errs[idle:].max()), 2),
            "max_3d_err_cm": round(float(errs[idle:].max()), 2),
            "mean_3d_err_cm": round(float(errs[idle:].mean()), 2),
            "final_3d_err_cm": round(float(errs[-1]), 2),
        }
        print(f"{label}: {json.dumps(report['captures'][label])}", flush=True)

    out = ROOT / "benchmarks/galaxy_acrobatics_dolphin_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
