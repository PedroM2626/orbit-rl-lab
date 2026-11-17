"""Measure a matched-control simulator/Dolphin trace using an isolated profile.

Requires the author's smg-rl checkout, its native Dolphin build and Windows
client dependencies. This is a control/telemetry comparison, not policy transfer:
Wii controls are camera-relative; simulator controls are world-relative.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def controls(action):
    x, z, jump, crouch, spin = action
    names = []
    if x > 0.1:
        names.append("d")
    if x < -0.1:
        names.append("a")
    if z > 0.1:
        names.append("s")
    if z < -0.1:
        names.append("w")
    if jump > 0.5:
        names.append("jump")
    if crouch > 0.5:
        names.append("crouch")
    if spin > 0.5:
        names.append("spin")
    return tuple(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, default=ROOT / "local_assets/smg_rl")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "local_assets/dolphin_bridge/manifest.json",
    )
    parser.add_argument(
        "--states",
        type=Path,
        default=Path(os.environ.get("APPDATA", "")) / "Dolphin Emulator/StateSaves",
    )
    parser.add_argument(
        "--rom",
        type=Path,
        default=ROOT / "roms/Super Mario Galaxy (USA) (En,Fr,Es).nkit.iso",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/dolphin_compare/probe.json"
    )
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--jump-decision", type=int, default=7)
    parser.add_argument("--slot", type=int, default=1)
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="Vulkan")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.slot <= 4:
        parser.error("Use positive steps and slot 1..4")
    sys.path[:0] = [str(args.harness.resolve() / "src"), str(ROOT / "python")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin
    from mario_rl import BatchEnv

    cfg = load_config(args.harness / "config/motor8-smg1.yaml")
    manifest = json.loads(args.manifest.read_text())
    state_path = args.states / f"RMGE01.s{args.slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    cfg["paths"].update(
        dolphin=manifest["executable"],
        rom=str(args.rom.resolve()),
        assets=str(args.states.resolve()),
        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
        runs=str(args.output.resolve().parent),
    )
    cfg["parallel"].update(
        hidden=True,
        quiet_ui=True,
        frame_skip=12,
        graphics_backend=args.graphics,
        startup_timeout=35,
        timeout=30,
    )
    cfg["variations"][0]["start_slot"] = args.slot
    result = {
        "scope": "same control inputs, 0.2 s per decision; no policy transfer or camera calibration",
        "game_id": "RMGE01",
        "slot": args.slot,
        "state_sha256": state_hash,
        "frames_per_decision": 12,
        "sim_steps_per_decision": 6,
        "samples": [],
        "level_sha256": hashlib.sha256(
            (ROOT / "levels/sweet_sweet_original.json").read_bytes()
        ).hexdigest(),
        "dolphin_archive_sha256": manifest["sha256"],
        "graphics": args.graphics,
    }
    try:
        result["harness_commit"] = subprocess.check_output(
            ["git", "-C", str(args.harness.resolve()), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        result["harness_commit"] = None
    dolphin = None
    try:
        print("Starting isolated, hidden Dolphin worker", flush=True)
        dolphin = NativeDolphin(cfg)
        # The worker boots directly from the pinned slot. A second immediate
        # reload is unnecessary and can race asynchronous renderer startup.
        initial = dolphin.memory.sample()
        result["initial"] = initial.to_dict()
        print(json.dumps(result["initial"]), flush=True)
        if initial.stage != "BeltConveyerExGalaxy" or initial.scenario != 1:
            raise RuntimeError("Savestate is not Sweet Sweet scenario 1")
        with BatchEnv(
            ROOT / "levels/sweet_sweet_original.json", variant="scenario_1"
        ) as sim:
            start_sim = np.array(sim.state()["position"])
            start_game = np.array(initial.position) / 100
            game_seconds = sim_seconds = 0.0
            begin = time.perf_counter()
            for i in range(args.steps):
                # Fixed short probe: idle settles the spawn, then forward and jump.
                action = np.array(
                    [
                        0,
                        0 if i < 5 else -1,
                        float(args.jump_decision <= i < args.jump_decision + 3),
                        0,
                        0,
                    ],
                    np.float32,
                )
                tick = time.perf_counter()
                dolphin.advance(controls(action))
                sample = dolphin.memory.sample()
                game_seconds += time.perf_counter() - tick
                tick = time.perf_counter()
                for _ in range(6):
                    sim.step(action[None, :])
                state = sim.state()
                sim_seconds += time.perf_counter() - tick
                game_delta = np.array(sample.position) / 100 - start_game
                sim_delta = np.array(state["position"]) - start_sim
                result["samples"].append(
                    {
                        "decision": i,
                        "action": action.tolist(),
                        "game": sample.to_dict(),
                        "sim": state,
                        "displacement_difference_m": float(
                            np.linalg.norm(game_delta - sim_delta)
                        ),
                    }
                )
                if (
                    sample.dead
                    or sample.complete
                    or state["terminated"]
                    or state["truncated"]
                ):
                    break
            result["seconds"] = time.perf_counter() - begin
            result["decisions_per_second"] = len(result["samples"]) / result["seconds"]
            result["dolphin_decisions_per_second"] = (
                len(result["samples"]) / game_seconds
            )
            result["sim_actions_per_second"] = 6 * len(result["samples"]) / sim_seconds
            result["bridge"] = dolphin.bridge.diagnostics()
            import cv2

            image_path = args.output.with_suffix(".png")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image_path), dolphin.last_image)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
