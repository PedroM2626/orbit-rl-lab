"""Compare N64 SURFACE_HORIZONTAL_WIND (ground + airborne check_horizontal_wind)
and lava_boost_on_wall (vertical SURFACE_BURNING wall) against libsm64."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.build import native_build_target  # noqa: E402
from mario_rl.env import _find_library  # noqa: E402
import mario_rl.reference as refmod  # noqa: E402
from sm64_responses import COURSE_RESPONSES, without_responses  # noqa: E402


def compare_horizontal_wind(library, rom, reference_library=None):
    plain = refmod._surfaces

    def with_force(level, variant, source, **options):
        meshes = [{**m, "surfaces": [s.partition("@")[0] for s in m["surfaces"]]} for m in level.get("meshes", [])]
        result = plain({**level, "meshes": meshes}, variant, source, **options)
        for surface in result:
            surface.force = 64
        return result

    refmod._surfaces = with_force
    try:
        ttc = json.loads((ROOT / "levels/tick_tock_clock_original.json").read_text(encoding="utf-8-sig"))
        vertices = [[-110, 0, -110], [-110, 0, 110], [110, 0, 110], [110, 0, -110]]
        base = {
            "schema_version": 1, "id": "wind_pad", "name": "Wind pad", "physics_profile": "mario64",
            "spawn": {"position": [0, 0.55, 0], "yaw": 0},
            "bounds": {"min": [-109, -20, -109], "max": [109, 40, 109]},
            "gravity": ttc["gravity"],
            "player_physics": {**without_responses(ttc["player_physics"]), **COURSE_RESPONSES},
            "variants": [{"id": "static"}], "default_variant": "static",
            "meshes": [{"id": "pad", "vertices": vertices, "triangles": [[0, 1, 2], [0, 2, 3]],
                        "surfaces": ["SURFACE_HORIZONTAL_WIND@64", "SURFACE_HORIZONTAL_WIND@64"]}],
        }
        walk = np.zeros((100, 5), np.float32)
        walk[:70, 1] = 1.0
        turn = np.zeros((100, 5), np.float32)
        turn[:35, 1] = 1.0
        turn[35:70, 0] = 1.0
        jump = np.zeros((90, 5), np.float32)
        jump[:55, 1] = 1.0
        jump[24:32, 2] = 1.0
        schedules = {"walk_and_stop": walk, "walk_and_turn": turn, "running_jump": jump}
        out = {}
        with TemporaryDirectory(prefix="mario-rl-wind-") as tmp:
            tmp = Path(tmp)
            ref_level = tmp / "ref.json"
            ref_level.write_text(json.dumps(base), encoding="utf-8")
            with refmod.SM64Reference(ref_level, rom, "static", library=reference_library) as reference:
                ref_lib_sha = digest(reference.library_path)
                rom_sha1 = reference.rom_sha1
                idle = np.zeros((1, 5), np.float32)
                for name, controls in schedules.items():
                    reference.reset()
                    for _ in range(30):
                        start = reference.tick(idle[0])
                    sim_level = tmp / f"{name}.json"
                    sim_level.write_text(json.dumps({
                        **base,
                        "spawn": {"position": [start["position"][0], 0.55, start["position"][2]], "yaw": 0},
                    }), encoding="utf-8")
                    with BatchEnv(sim_level, variant="static", library=library) as env:
                        for _ in range(30):
                            env.step(idle)
                        s0 = env.state()
                        gaps = []
                        for control in controls:
                            mirrored = control.copy()
                            mirrored[:2] *= -1
                            truth = reference.tick(mirrored)
                            env.step(control[None, :])
                            gaps.append(float(np.linalg.norm(
                                np.subtract(env.state()["position"], s0["position"])
                                - np.subtract(truth["position"], start["position"])
                            )))
                    out[name] = {
                        "controls": len(gaps),
                        "max_error_m": round(max(gaps), 6),
                        "controls_within_0_5m": next((i for i, g in enumerate(gaps) if g > 0.5), len(gaps)),
                    }
        return out, rom_sha1, ref_lib_sha
    finally:
        refmod._surfaces = plain


def compare_lava_wall(library, rom, reference_library=None):
    volc = json.loads((ROOT / "levels/sm64_lll_volcano_original.json").read_text(encoding="utf-8-sig"))
    level = {
        "schema_version": 1, "id": "lava_wall", "name": "Lava wall", "physics_profile": "mario64",
        "spawn": {"position": [0.0, 0.55, 0.0], "yaw": 0.0},
        "bounds": {"min": [-50, -20, -50], "max": [50, 60, 50]},
        "gravity": volc["gravity"], "player_physics": volc["player_physics"],
        "variants": [{"id": "static"}], "default_variant": "static",
        "meshes": [
            {"id": "floor", "vertices": [[-40, 0, -40], [-40, 0, 40], [40, 0, 40], [40, 0, -40]],
             "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": ["SURFACE_DEFAULT", "SURFACE_DEFAULT"]},
            {"id": "wall", "vertices": [[-10, 0, 3.0], [10, 0, 3.0], [10, 10, 3.0], [-10, 10, 3.0]],
             "triangles": [[0, 2, 1], [0, 3, 2]], "surfaces": ["SURFACE_BURNING", "SURFACE_BURNING"]},
        ],
    }
    cases = {}
    with TemporaryDirectory(prefix="mario-rl-lavawall-") as tmp:
        p = Path(tmp) / "wall.json"
        p.write_text(json.dumps(level), encoding="utf-8")
        with BatchEnv(p, variant="static", num_envs=1, seed=0, library=library) as env, \
             refmod.SM64Reference(p, rom, "static", library=reference_library) as ref:
            ref_lib_sha = digest(ref.library_path)
            rom_sha1 = ref.rom_sha1
            idle = np.zeros((1, 5), dtype=np.float32)
            for case, post_z in (("idle_after", 0.0), ("away_after", -1.0), ("into_after", 1.0)):
                env.reset(seed=0)
                ref.reset()
                for _ in range(30):
                    env.step(idle)
                    ref.tick(idle[0])
                sim_t, ref_t = [], []
                for c in range(1, 70):
                    if c <= 20:
                        act = np.array([0.0, 1.0, 1.0 if 13 <= c <= 18 else 0.0, 0.0, 0.0], dtype=np.float32)
                    else:
                        act = np.array([0.0, post_z, 0.0, 0.0, 0.0], dtype=np.float32)
                    ref_act = act.copy()
                    ref_act[:2] *= -1
                    env.step(act[None, :])
                    sim_t.append(env.state())
                    ref_t.append(ref.tick(ref_act))
                p_sim0 = np.array(sim_t[17]["position"])
                p_ref0 = np.array(ref_t[17]["position"])
                errs = [
                    float(np.linalg.norm(
                        (np.array(sim_t[c]["position"]) - p_sim0)
                        - (np.array(ref_t[c]["position"]) - p_ref0)
                    ))
                    for c in range(18, 63)
                ]
                cases[case] = {
                    "paired_airborne_controls": len(errs),
                    "max_3d_error_m": round(max(errs), 6),
                    "simulator_health_sequence": [sim_t[c]["health"] for c in range(17, 32)],
                    "libsm64_health_sequence": [ref_t[c]["health"] for c in range(17, 32)],
                    "libsm64_health_raw_sequence": [ref_t[c]["health_raw"] for c in range(17, 32)],
                    "final_health": {"simulator": sim_t[62]["health"], "libsm64": ref_t[62]["health"]},
                }
    return cases, rom_sha1, ref_lib_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--wind-output", type=Path, required=True)
    parser.add_argument("--lava-wall-output", type=Path, required=True)
    args = parser.parse_args()
    library = _find_library(args.native_library)
    wind, rom_sha1, ref_sha = compare_horizontal_wind(library, args.rom, args.reference_library)
    wall, _, _ = compare_lava_wall(library, args.rom, args.reference_library)
    common = {
        "rom_sha1": rom_sha1,
        "native_target": native_build_target(library),
        "native_library_sha256": digest(library),
        "reference_library_sha256": ref_sha,
        "control_rate_hz": 30,
    }
    wind_report = {
        "kind": "n64_horizontal_wind_comparison",
        **common,
        "surface": "SURFACE_HORIZONTAL_WIND@64",
        "schedules": wind,
    }
    wall_report = {
        "kind": "n64_volcano_lava_wall_comparison",
        **common,
        "scenario": "Jump into vertical SURFACE_BURNING wall at z=3.0 m with idle/away/into steering; "
                    "simulator deducts 3 health wedges immediately while libsm64 drains hurtCounter=12 "
                    "at 0x40 raw health per control over 12 controls (same -3 wedges total).",
        "cases": wall,
    }
    args.wind_output.write_text(json.dumps(wind_report, indent=2) + "\n", encoding="utf-8")
    args.lava_wall_output.write_text(json.dumps(wall_report, indent=2) + "\n", encoding="utf-8")
    print("Wrote", args.wind_output)
    print("Wrote", args.lava_wall_output)


if __name__ == "__main__":
    main()
