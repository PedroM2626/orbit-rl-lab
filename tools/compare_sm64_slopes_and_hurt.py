"""Compare N64 n64_hurt_counter (12-frame raw health drain on lava burn) and
n64_slope_sliding (SURFACE_VERY_SLIPPERY vs SURFACE_DEFAULT 15-degree ramp)
against libsm64."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from benchmark_metadata import digest  # noqa: E402
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.build import native_build_target  # noqa: E402
from mario_rl.env import _find_library  # noqa: E402
import mario_rl.reference as refmod  # noqa: E402


def compare_hurt_counter(library, rom, reference_library=None):
    volc = json.loads((ROOT / "levels/sm64_lll_volcano_original.json").read_text(encoding="utf-8-sig"))
    level = {
        "schema_version": 1, "id": "hurt_counter_lava", "name": "Lava hurtCounter", "physics_profile": "mario64",
        "spawn": {"position": [0.0, 0.55, 0.0], "yaw": 0.0},
        "bounds": {"min": [-50, -20, -50], "max": [50, 60, 50]},
        "gravity": volc["gravity"],
        "player_physics": {**volc["player_physics"], "n64_hurt_counter": True},
        "variants": [{"id": "static"}], "default_variant": "static",
        "meshes": [
            {"id": "floor", "vertices": [[-40, 0, -40], [-40, 0, 40], [40, 0, 40], [40, 0, -40]],
             "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]},
            {"id": "wall", "vertices": [[-10, 0, 3.0], [10, 0, 3.0], [10, 10, 3.0], [-10, 10, 3.0]],
             "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["SURFACE_BURNING", "SURFACE_BURNING"]},
        ],
    }
    with TemporaryDirectory(prefix="mario-rl-hurt-") as tmp:
        p = Path(tmp) / "hurt.json"
        p.write_text(json.dumps(level), encoding="utf-8")
        with BatchEnv(p, variant="static", num_envs=1, seed=0, library=library) as env, \
             refmod.SM64Reference(p, rom, "static", library=reference_library) as ref:
            ref_lib_sha = digest(ref.library_path)
            rom_sha1 = ref.rom_sha1
            idle = np.zeros((1, 5), dtype=np.float32)
            for _ in range(30):
                env.step(idle)
                ref.tick(idle[0])
            sim_raw, ref_raw, sim_hp, ref_hp = [], [], [], []
            for c in range(1, 50):
                act = np.array([0.0, 1.0 if c <= 20 else 0.0, 1.0 if 13 <= c <= 18 else 0.0, 0.0, 0.0], dtype=np.float32)
                ref_act = act.copy()
                ref_act[:2] *= -1
                env.step(act[None, :])
                st = env.state()
                rt = ref.tick(ref_act)
                sim_raw.append(int(st.get("n64_health_raw", -1)))
                ref_raw.append(int(rt["health_raw"]))
                sim_hp.append(int(st["health"]))
                ref_hp.append(int(rt["health"]))
    # Align on the first frame where raw health drops in each trace
    sim_drop = next((i for i, v in enumerate(sim_raw) if v < 0x880), None)
    ref_drop = next((i for i, v in enumerate(ref_raw) if v < 0x880), None)
    aligned_raw_mismatches = None
    aligned_wedges_mismatches = None
    if sim_drop is not None and ref_drop is not None:
        window = min(16, len(sim_raw) - sim_drop, len(ref_raw) - ref_drop)
        aligned_raw_mismatches = sum(
            1 for k in range(window) if sim_raw[sim_drop + k] != ref_raw[ref_drop + k]
        )
        aligned_wedges_mismatches = sum(
            1 for k in range(window) if sim_hp[sim_drop + k] != ref_hp[ref_drop + k]
        )
    return {
        "sim_first_drop_control": sim_drop,
        "ref_first_drop_control": ref_drop,
        "aligned_window": 16 if (sim_drop is not None and ref_drop is not None) else 0,
        "aligned_raw_health_mismatches": aligned_raw_mismatches,
        "aligned_health_wedge_mismatches": aligned_wedges_mismatches,
        "sim_health_raw_window": sim_raw[sim_drop:sim_drop + 16] if sim_drop is not None else [],
        "ref_health_raw_window": ref_raw[ref_drop:ref_drop + 16] if ref_drop is not None else [],
    }, rom_sha1, ref_lib_sha


def compare_slope_sliding(library, rom, reference_library=None):
    volc = json.loads((ROOT / "levels/sm64_lll_volcano_original.json").read_text(encoding="utf-8-sig"))
    tan15 = math.tan(math.radians(15.0))
    # Ramp sloping downward in +Z: y = 10 - (z + 20) * tan(15 deg)
    z0, z1 = -20.0, 20.0
    y0, y1 = 10.0, 10.0 - (z1 - z0) * tan15
    y_mid = 10.0 - (0.0 - z0) * tan15
    results = {}
    for surface in ("SURFACE_DEFAULT", "SURFACE_VERY_SLIPPERY"):
        level = {
            "schema_version": 1, "id": f"slope_{surface.lower()}", "name": f"Slope {surface}",
            "physics_profile": "mario64",
            "spawn": {"position": [0.0, y_mid + 0.6, 0.0], "yaw": 0.0},
            "bounds": {"min": [-50, -30, -50], "max": [50, 60, 50]},
            "gravity": volc["gravity"],
            "player_physics": {**volc["player_physics"], "n64_slope_sliding": True},
            "variants": [{"id": "static"}], "default_variant": "static",
            "meshes": [
                {"id": "ramp", "vertices": [[-15.0, y0, z0], [-15.0, y1, z1], [15.0, y1, z1], [15.0, y0, z0]],
                 "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": [surface, surface]},
            ],
        }
        with TemporaryDirectory(prefix="mario-rl-slope-") as tmp:
            p = Path(tmp) / "slope.json"
            p.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(p, variant="static", num_envs=1, seed=0, library=library) as env, \
                 refmod.SM64Reference(p, rom, "static", library=reference_library) as ref:
                idle = np.zeros((1, 5), dtype=np.float32)
                sim_z, ref_z, sim_vz, ref_vz = [], [], [], []
                for _ in range(55):
                    env.step(idle)
                    st = env.state()
                    rt = ref.tick(idle[0])
                    sim_z.append(float(st["position"][2]))
                    sim_vz.append(float(st["velocity"][2]))
                    ref_z.append(float(rt["position"][2]))
                    ref_vz.append(float(rt["velocity"][2]))
                if surface == "SURFACE_VERY_SLIPPERY":
                    # Align on the first frame where Mario actually begins sliding (libsm64 plays a
                    # 16-frame ACT_SPAWN_NO_SPIN_LANDING intro before entering ACT_BUTT_SLIDE).
                    s0 = next((i for i, v in enumerate(sim_vz) if v > 0.5), 0)
                    r0 = next((i for i, v in enumerate(ref_vz) if v > 0.5 and i >= 5), 0)
                    window = min(30, len(sim_z) - s0, len(ref_z) - r0)
                    sim_dz = sim_z[s0 + window - 1] - sim_z[s0]
                    ref_dz = ref_z[r0 + window - 1] - ref_z[r0]
                    max_z_diff = max(
                        abs((sim_z[s0 + k] - sim_z[s0]) - (ref_z[r0 + k] - ref_z[r0]))
                        for k in range(window)
                    )
                    max_vz_diff = max(abs(sim_vz[s0 + k] - ref_vz[r0 + k]) for k in range(window))
                    results[surface] = {
                        "sim_slide_start_control": s0,
                        "libsm64_slide_start_control": r0,
                        "aligned_controls": window,
                        "sim_downhill_z_m": round(sim_dz, 4),
                        "libsm64_downhill_z_m": round(ref_dz, 4),
                        "max_downhill_diff_m": round(max_z_diff, 4),
                        "max_vz_diff_mps": round(max_vz_diff, 4),
                    }
                else:
                    sim_dz = sim_z[-1] - sim_z[0]
                    ref_dz = ref_z[-1] - ref_z[0]
                    max_z_diff = max(abs((sz - sim_z[0]) - (rz - ref_z[0])) for sz, rz in zip(sim_z, ref_z))
                    results[surface] = {
                        "controls": len(sim_z),
                        "sim_downhill_z_m": round(sim_dz, 4),
                        "libsm64_downhill_z_m": round(ref_dz, 4),
                        "max_downhill_diff_m": round(max_z_diff, 4),
                    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    library = _find_library(args.native_library)
    hurt, rom_sha1, ref_sha = compare_hurt_counter(library, args.rom, args.reference_library)
    slopes = compare_slope_sliding(library, args.rom, args.reference_library)
    report = {
        "date": "2026-12-05",
        "kind": "n64_slopes_and_hurt_counter_comparison",
        "rom_sha1": rom_sha1,
        "native_target": native_build_target(library),
        "native_library_sha256": digest(library),
        "reference_library_sha256": ref_sha,
        "control_rate_hz": 30,
        "hurt_counter": hurt,
        "slope_sliding_15deg": slopes,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.output)
    print(json.dumps({"hurt_counter": hurt, "slope_sliding_15deg": slopes}, indent=2))


if __name__ == "__main__":
    main()
