"""Record Mario's movement in Dolphin for a scripted sequence of inputs, one sample per native control.

Requires the author's smg-rl checkout and its native Dolphin build (see compare_dolphin.py).
A scenario is a list of phases `[decisions, [keys...]]`; one decision is two Wii frames, one native
control at 30 Hz. Keys are those of compare_dolphin.controls: w a s d jump crouch spin. The Wii inputs
are camera-relative, so `w` is the course's forward heading.

  python tools/dolphin_scenario.py --course sweet-sweet --scenario '[[10,[]],[20,["w"]],[1,["w","jump"]],[40,[]]]' --output out.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from compare_dolphin import COURSES, ROMS  # noqa: E402

KEYS = {"w": "w", "a": "a", "s": "s", "d": "d", "jump": "jump", "crouch": "crouch", "spin": "spin"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    parser.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "local_assets/dolphin_bridge/manifest.json")
    parser.add_argument("--course", choices=COURSES, default="sweet-sweet")
    parser.add_argument("--slot", type=int)
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="D3D")
    parser.add_argument("--scenario", required=True, help="JSON list of [decisions, [keys]] or a file holding it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    text = args.scenario
    if Path(text).is_file():
        text = Path(text).read_text(encoding="utf-8")
    phases = json.loads(text)
    config_file, default_slot, expected_stage, _, _ = COURSES[args.course]
    slot = default_slot if args.slot is None else args.slot
    sys.path[:0] = [str(args.harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    manifest = json.loads(args.manifest.read_text())
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    cfg["paths"].update(dolphin=manifest["executable"], rom=str((ROOT / "roms" / ROMS[game_id]).resolve()),
                        assets=str(args.states.resolve()),
                        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
                        runs=str(args.output.resolve().parent))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend=args.graphics,
                           startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot
    result = {"course": args.course, "slot": slot, "state_sha256": state_hash, "phases": phases,
              "dolphin_archive_sha256": manifest["sha256"], "frames_per_decision": 2, "samples": []}
    dolphin = None
    try:
        dolphin = NativeDolphin(cfg)
        initial = dolphin.memory.sample()
        if initial.stage != expected_stage:
            raise RuntimeError(f"Savestate must use {expected_stage}")
        result["initial"] = initial.to_dict()
        start = initial.position
        index = 0
        for decisions, keys in phases:
            for _ in range(decisions):
                dolphin.advance(tuple(KEYS[k] for k in keys))
                sample = dolphin.memory.sample()
                result["samples"].append({
                    "decision": index, "keys": list(keys), "position_cm": [round(v - s, 4) for v, s in zip(sample.position, start)],
                    "grounded": sample.grounded, "nerve": sample.actor_nerve, "frame": sample.scene_frame})
                index += 1
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"Wrote {args.output}", len(result["samples"]), flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
