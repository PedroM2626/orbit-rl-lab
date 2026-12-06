"""Paired Dolphin vs. simulator comparisons for Galaxy 1/2 crouch transitions/turns
and Galaxy 1 strong-fire (FireDance / FireRun) continuations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from dolphin_scenario_compare import HEADING, simulate  # noqa: E402
from galaxy_responses import GALAXY_CRAWL_SPEED  # noqa: E402
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.build import native_build_target  # noqa: E402
from mario_rl.env import _find_library  # noqa: E402

CENTER_HEADING = np.array([0.858746, 0.512402])
CENTER_HEADING = CENTER_HEADING / np.linalg.norm(CENTER_HEADING)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_crawl_captures(library: Path):
    specs = [
        ("twisty_crawl_release", ROOT / "runs/verification/dolphin_crawl_release_twisty_20261205.json", HEADING),
        ("twisty_crawl_turn_90deg", ROOT / "runs/verification/dolphin_crawl_turn_twisty_20261205.json", HEADING),
        ("center_crawl_release", ROOT / "runs/verification/dolphin_crawl_release_center_20261205.json", CENTER_HEADING),
    ]
    results = {}
    for label, path, heading in specs:
        capture = json.loads(path.read_text(encoding="utf-8"))
        samples = capture["samples"]
        idle = next((i for i, s in enumerate(samples) if s["keys"]), 1)
        game = np.array([s["position_cm"] for s in samples])
        game = game - game[idle - 1]

        out_modes = {}
        for mode in ("default", "measured_crawl"):
            physics = None
            if mode == "measured_crawl":
                def add_crawl(base):
                    gr = dict(base.get("ground_response") or {})
                    gr["galaxy_crawl_speed"] = GALAXY_CRAWL_SPEED
                    return {**base, "ground_response": gr}
                physics = add_crawl
            ours = simulate(capture, library=library, physics=physics, heading=heading)
            ours = ours - ours[idle - 1]
            errs = np.linalg.norm(ours - game, axis=1)
            planar_errs = np.hypot(ours[:, 0] - game[:, 0], ours[:, 2] - game[:, 2])
            crawl_end = 25
            out_modes[mode] = {
                "samples": len(samples),
                "crawl_phase_max_planar_err_cm": round(float(planar_errs[idle:crawl_end].max()), 3),
                "post_transition_max_planar_err_cm": round(float(planar_errs[crawl_end:45].max()), 3),
                "full_max_3d_err_cm": round(float(errs[idle:].max()), 3),
                "full_mean_3d_err_cm": round(float(errs[idle:].mean()), 3),
                "final_3d_err_cm": round(float(errs[-1]), 3),
            }
        results[label] = {
            "course": capture["course"],
            "capture_sha256": sha256_file(path),
            "state_sha256": capture["state_sha256"],
            "phases": capture["phases"],
            **out_modes,
        }
    return results


def compare_fire_branches(library: Path, capture_path: Path, *, local_stick=False):
    """Compare simulator FireDance/FireRun against all 5 Dolphin strong-fire branches.

    Constructs a local tilted-gravity test stage using the exact gravity vector measured at
    frame 3710 in Center of the Universe and feeds each branch's paired 30 Hz world `pad`
    input vector from the Dolphin capture.
    """
    branches = json.loads(capture_path.read_text(encoding="utf-8"))
    ref_b0 = branches["neutral"][0]
    ref_b1 = branches["neutral"][1]
    grav = np.array(ref_b1["gravity"], dtype=np.float64)
    grav = grav / np.linalg.norm(grav)
    up = -grav
    # Build orthonormal tangent frame on the impact gravity plane
    ref_axis = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    t1 = np.cross(up, ref_axis)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(up, t1)
    # State::step interprets its first two actions in the tangent(up) basis.
    reference = np.array([1.0, 0.0, 0.0] if abs(up[0]) < 0.95 else [0.0, 0.0, 1.0])
    right = reference - up * np.dot(reference, up)
    right /= np.linalg.norm(right)
    forward = np.cross(right, up)

    p0_ref = np.array(ref_b0["position"], dtype=np.float64) * 0.01  # meters
    # Measure exact impact plane height from Dolphin's neutral branch first bounce/re-hit
    results = {}
    with TemporaryDirectory(prefix="mario-rl-fire-paired-") as tmp:
        for name, rows in branches.items():
            # Dolphin is 60 Hz; 1 native control = 2 Wii frames.
            # Extract per-control world `pad` vector (projected onto local tangent plane)
            # and measure flight along local up vs horizontal drift.
            # Build a large safe floor at the minimum height reached in this branch along `up`
            # (or lava floor if Dolphin re-hit lava at frame 3811/3862 with health drop).
            rel_up = [float(np.dot(np.array(r["position"]) * 0.01 - p0_ref, up)) for r in rows]
            min_up = min(rel_up)
            has_rehit = any(rows[i]["health"] < rows[i - 1]["health"] for i in range(2, len(rows)))
            floor_surf = "SURFACE_BURNING" if (has_rehit and name in ("neutral", "left")) else "SURFACE_DEFAULT"

            # Plane at height `min_up - 0.45` (body radius below foot contact)
            fc = p0_ref + up * (min_up - 0.05)
            verts = [
                (fc + t1 * -60.0 + t2 * -60.0).tolist(),
                (fc + t1 * 60.0 + t2 * -60.0).tolist(),
                (fc + t1 * 60.0 + t2 * 60.0).tolist(),
                (fc + t1 * -60.0 + t2 * 60.0).tolist(),
            ]
            # Place a LavaProminence right at spawn with source_fire=True so control 0 triggers exact start_galaxy_burn
            spawn_pos = (p0_ref + up * 0.45).tolist()
            level = {
                "schema_version": 1,
                "id": f"fire_paired_{name}",
                "name": f"Fire paired {name}",
                "physics_profile": "galaxy",
                "spawn": {"position": spawn_pos, "yaw": 0.0},
                "bounds": {"min": [-5000, -5000, -5000], "max": [5000, 5000, 5000]},
                "gravity": {"mode": "uniform", "vector": (grav * 28.0).tolist()},
                "meshes": [{
                    "id": "plane",
                    "vertices": verts,
                    "triangles": [[0, 1, 2], [0, 2, 3]],
                    "surfaces": [floor_surf, floor_surf],
                }],
                "hazards": [{
                    "id": "lava_hit",
                    "kind": "lava_prominence",
                    "position": spawn_pos,
                    "lava_prominence": {
                        "path": [spawn_pos, (p0_ref + up * 0.45 + t1 * 2.0).tolist()],
                        "unit_scale": 0.01,
                        "wait_frames": 9999,
                        "source_fire": True,
                    },
                }],
            }
            lvl_path = Path(tmp) / f"{name}.json"
            lvl_path.write_text(json.dumps(level), encoding="utf-8")

            sim_up_trace = []
            sim_positions = []
            sim_phases = []
            sim_health = []
            with BatchEnv(lvl_path, num_envs=1, seed=0, library=library) as env:
                env.reset(seed=0)
                # Control 0 triggers lava hit; step through 130 controls (260 60 Hz frames)
                n_controls = min(130, (len(rows) - 1) // 2)
                for c in range(n_controls):
                    r = rows[1 + 2 * c]
                    pad = np.array(r.get("pad", [0.0, 0.0, 0.0]), dtype=np.float64)
                    act = np.zeros((1, 5), dtype=np.float32)
                    if local_stick:
                        stick = np.array([np.dot(pad, right), np.dot(pad, forward)])
                        act[0, :2] = stick / max(1.0, float(np.linalg.norm(stick)))
                    else:
                        pnorm = math.hypot(pad[0], pad[2])
                        if pnorm > 1e-4:
                            act[0, :2] = pad[[0, 2]] / pnorm
                    env.step(act)
                    st = env.state(0)
                    sim_pos = np.array(st["position"], dtype=np.float64)
                    sim_positions.append(sim_pos)
                    sim_up_trace.append(float(np.dot(sim_pos - p0_ref, up)))
                    burn = st.get("galaxy_burn")
                    sim_phases.append(burn["phase"] if isinstance(burn, dict) else None)
                    sim_health.append(int(st["health"]))

            # Compare vertical trajectory over first 40 controls of the initial FireDance arc
            # (from peak rise before first landing, which depends only on local-up fire launch physics)
            ref_up_30hz = [rel_up[1 + 2 * c] for c in range(min(40, len(sim_up_trace)))]
            sim_up_aligned = [v - sim_up_trace[0] + ref_up_30hz[0] for v in sim_up_trace[:len(ref_up_30hz)]]
            up_diffs = [abs(a - b) for a, b in zip(sim_up_aligned, ref_up_30hz)]
            dol_status_seq = sorted({r["status"] for r in rows[1:]})
            paired = rows[1:1 + 2 * len(sim_positions):2]
            game_positions = np.array([row["position"] for row in paired]) * 0.01
            deltas = np.array(sim_positions) - sim_positions[0] - (game_positions - game_positions[0])
            vertical_error = deltas @ up
            planar_errors = np.linalg.norm(deltas - np.outer(vertical_error, up), axis=1)
            errors = {
                "vertical": np.abs(vertical_error),
                "planar": planar_errors,
            }
            results[name] = {
                "dolphin_controls": (len(rows) - 1) // 2,
                "floor_surface_model": floor_surf,
                "first_40_controls_vertical_mean_err_m": round(float(np.mean(up_diffs)), 4),
                "first_40_controls_vertical_max_err_m": round(float(np.max(up_diffs)), 4),
                "dolphin_final_health": int(rows[-1]["health"]),
                "dolphin_statuses_seen": dol_status_seq,
                "sim_initial_health_drop": 8 - sim_health[0] if sim_health else 0,
                "sim_final_health": sim_health[-1] if sim_health else 8,
                "sim_phases_seen": sorted({p for p in sim_phases if p is not None}),
                "sim_recovered_to_normal": (sim_phases[-1] is None and any(p == "fire_run" for p in sim_phases)),
                "first_paired_frame_over_10_cm": {
                    axis: next((row["frame"] for row, delta in zip(paired, values) if delta > 0.10), None)
                    for axis, values in errors.items()
                },
                "dolphin_rehit_frames": [
                    row["frame"] for before, row in zip(rows[1:], rows[2:])
                    if row["health"] < before["health"]
                ],
                "sim_rehit_controls": [
                    control for control, (before, after) in enumerate(zip(sim_health, sim_health[1:]), 1)
                    if after < before
                ],
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--fire-only", action="store_true")
    parser.add_argument("--local-stick", action="store_true",
                        help="Project the recorded stick onto the simulator's local gravity basis")
    parser.add_argument("--crawl-output", type=Path, default=ROOT / "benchmarks/galaxy_crawl_transitions_dolphin_20261205.json")
    parser.add_argument("--fire-output", type=Path, default=ROOT / "benchmarks/galaxy_fire_paired_20261205.json")
    args = parser.parse_args()

    library = _find_library(args.native_library)
    common = {
        "date": "2026-12-05",
        "native_target": native_build_target(library),
        "native_library_sha256": sha256_file(library),
        "control_rate_hz": 30,
    }
    if not args.fire_only:
        crawl = compare_crawl_captures(library)
        crawl_report = {
            **common,
            "kind": "galaxy_crawl_transitions_and_turn_dolphin_comparison",
            "note": "Compares default Galaxy controller vs --measured-crawl (including 4.55 deg/control crouch turn rate fitted to Twisty Trials) against fresh Dolphin captures on Galaxy 1 (Center) and Galaxy 2 (Twisty Trials).",
            "captures": crawl,
        }
        args.crawl_output.write_text(json.dumps(crawl_report, indent=2) + "\n", encoding="utf-8")
        print("Wrote", args.crawl_output)
        print(json.dumps(crawl, indent=2))

    fire_cap = ROOT / "runs/verification/galaxy-fire-dolphin-20261205.json"
    fire = compare_fire_branches(library, fire_cap, local_stick=args.local_stick)
    fire_report = {
        **common,
        "kind": "galaxy_fire_paired_input_comparison",
        "capture_sha256": sha256_file(fire_cap),
        "stick_basis": "local_gravity_tangent" if args.local_stick else "world_xz",
        "note": "Paired 30 Hz world-pad comparison on tilted impact gravity plane against all five Dolphin strong-fire continuations from benchmarks/galaxy_fire_dolphin_20261205.json. Isolates FireDance vertical arc, re-hit on lava floor, and FireRun recovery; exact Center planet geometry / camera-relative steering divergence remains open.",
        "branches": fire,
    }
    args.fire_output.write_text(json.dumps(fire_report, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.fire_output)
    print(json.dumps(fire, indent=2))


if __name__ == "__main__":
    main()
