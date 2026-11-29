"""Measure standing jumps in the simulator and libsm64 on the same collision."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_metadata import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.build import native_build_target
from mario_rl.env import _find_library
from mario_rl.reference import SM64Reference


def trajectory(settled, samples):
    start = settled["position"][1]
    rise = [row["position"][1] - start for row in samples]
    apex = max(range(len(rise)), key=rise.__getitem__)
    return_step = None
    if rise[apex] > 0.01:
        return_step = next((i + 1 for i in range(apex + 1, len(rise)) if abs(rise[i]) <= 0.01), None)
    return {
        "settled_position": settled["position"],
        "peak_rise_m": rise[apex],
        "apex_control": apex + 1,
        "return_within_1cm_control": return_step,
        "position": [row["position"] for row in samples],
        "velocity": [row["velocity"] for row in samples],
    }


def compare(args, simulator_level, native_library, hold):
    with SM64Reference(args.level, args.rom, args.variant, library=args.reference_library) as reference:
        with BatchEnv(simulator_level, variant=reference.variant, num_envs=1, seed=0, library=native_library) as simulator:
            action = np.zeros((1, 5), dtype=np.float32)
            for _ in range(args.settle):
                simulator.step(action)
                reference.tick(action[0])
            native_start, reference_start = simulator.state(0), reference.state()
            if not native_start["grounded"] or abs(reference_start["velocity"][1]) > 0.01:
                raise RuntimeError("Both controller runs need a settled starting position")
            native_samples, reference_samples = [], []
            for control in range(args.steps):
                action[0, 2] = control < hold
                _, _, terminated, truncated, _ = simulator.step(action)
                if terminated[0] or truncated[0]:
                    raise RuntimeError("The simulator episode ended during the comparison")
                native_samples.append(simulator.state(0))
                reference_samples.append(reference.tick(action[0]))
            if (
                any(row["deaths"] != native_start["deaths"] for row in native_samples)
                or any(row["health"] != native_start["health"] for row in native_samples)
                or any(row["health"] != reference_start["health"] for row in reference_samples)
            ):
                raise RuntimeError("The trajectory was interrupted by death or damage")
            return {
                "jump_held_controls": hold,
                "variant": reference.variant,
                "rom_sha1": reference.rom_sha1,
                "reference_library_sha256": digest(reference.library_path),
                "simulator": trajectory(native_start, native_samples),
                "libsm64": trajectory(reference_start, reference_samples),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=Path, default=ROOT / "levels/ttc_sm64_static.json")
    parser.add_argument("--rom", type=Path, default=ROOT / "roms/baserom.us.z64")
    parser.add_argument("--variant", default="static")
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--settle", type=int, default=120)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--holds", nargs="+", type=int, default=[1, 15, 30])
    parser.add_argument(
        "--n64-jump-release", action="store_true",
        help="Enable the N64 velocity cut in a temporary simulator-only level",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.settle < 1 or any(hold < 1 or hold > args.steps for hold in args.holds):
        parser.error("Settle must be positive and jump holds must fit in the measured controls")
    if args.output.exists():
        parser.error("Select a fresh output path")
    native_library = _find_library(args.native_library)
    level = args.level.resolve()
    report = {
        "kind": "standing_jump_comparison",
        "level": level.relative_to(ROOT).as_posix() if level.is_relative_to(ROOT) else level.name,
        "level_sha256": digest(level),
        "native_target": native_build_target(native_library),
        "native_library_sha256": digest(native_library),
        "control_rate_hz": 30,
        "settle_controls": args.settle,
        "measured_controls": args.steps,
        "position_reference": {"simulator": "body center", "libsm64": "feet"},
    }
    with ExitStack() as stack:
        simulator_level = level
        if args.n64_jump_release:
            temporary = stack.enter_context(TemporaryDirectory(prefix="mario-rl-jumps-"))
            simulator_level = Path(temporary) / "level.json"
            document = json.loads(level.read_bytes())
            if document.get("player_physics") is None:
                document["player_physics"] = {}
            document["player_physics"]["n64_jump_release"] = True
            simulator_level.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
            report["simulator_level_sha256"] = digest(simulator_level)
            report["simulator_physics_overrides"] = {"n64_jump_release": True}
        report["cases"] = [compare(args, simulator_level, native_library, hold) for hold in args.holds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
