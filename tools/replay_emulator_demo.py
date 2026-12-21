"""Replay a private human input recording from the original emulator state.

Use the corresponding smg-rl or mario64ds-rl Python environment. No game memory
writes or intermediate state loads. Output paths must be fresh.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
FINISH = ROOT / "benchmarks/center_dolphin_finish.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Recording mismatch for {path.name}")


def center_buttons(prefix):
    finish = json.loads(FINISH.read_text())
    check_file(prefix, finish["prefix_sha256"])
    if finish["frames_per_decision"] != 2:
        raise ValueError("Wrong Center frame skip")
    for count, buttons in finish["segments"]:
        if not isinstance(count, int) or count <= 0 or not set(buttons) <= {
            "w", "a", "s", "d", "jump", "spin", "crouch"
        }:
            raise ValueError("Invalid Center input")
        for _ in range(count):
            yield buttons


def wii(args, manifest):
    from compare_dolphin import COURSES, ROMS
    sys.path.insert(0, str(args.harness / "src"))
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config, slot, stage, *_ = COURSES[args.course]
    cfg = load_config(args.harness / "config" / config)
    game = cfg["game"]["id"]
    states = args.harness / "data"
    check_file(states / f"{game}.s{slot:02d}", manifest["source_state_sha256"])
    if (game, slot) != (manifest["game_id"], manifest["start_slot"]):
        raise ValueError("Wrong game or start slot")
    cfg["paths"].update(dolphin=str(args.dolphin), rom=str(ROOT / "roms" / ROMS[game]),
                        assets=str(states), user=str(args.out / "template"), runs=str(args.out))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend="D3D",
                           startup_timeout=60, timeout=30, native_capture="full")
    cfg["variations"][0]["start_slot"] = slot
    emulator = NativeDolphin(cfg)
    try:
        first = emulator.memory.sample()
        if first.stage != stage or first.scenario != 1 or first.complete or first.dead:
            raise ValueError("Wrong initial game state")
        yield dict(keys=[], **first.to_dict())
        prefix = args.demo / "inputs.jsonl"
        suffix = list(center_buttons(prefix)) if args.course == "center" else []
        for i, line in enumerate(prefix.read_text().splitlines()):
            row = json.loads(line)
            if row["duration_frames"] != 2 or row["emulated_frame_start"] != 2 * i:
                raise ValueError(f"Invalid input timing at {i}")
            emulator.advance(row["controls"])
            sample = emulator.memory.sample()
            yield dict(keys=row["controls"], **sample.to_dict())
            if sample.complete or sample.dead:
                break
        else:
            for buttons in suffix:
                emulator.advance(buttons)
                sample = emulator.memory.sample()
                yield dict(keys=buttons, **sample.to_dict())
                if sample.complete or sample.dead:
                    break
        import cv2
        cv2.imwrite(str(args.out / "end.png"), cv2.cvtColor(emulator.bridge.image(), cv2.COLOR_RGBA2BGR))
    finally:
        emulator.close()


def ds(args, manifest):
    import numpy as np
    sys.path.insert(0, str(args.harness))
    from src.env import Mario64DSEnv
    from src.envs import rom_path, savestate_path

    state = Path(savestate_path("ds8")).resolve()
    rom = Path(rom_path()).resolve()
    check_file(state, manifest["source_state_sha256"])
    check_file(rom, manifest["rom_sha256"])
    if manifest["track_id"] != "ds8" or manifest["frameskip"] != 4:
        raise ValueError("Expected a TTC ds8 recording with four frames per decision")
    with np.load(args.demo / "demo.npz") as demo:
        masks = demo["frame_masks"].reshape(-1, 4)
    env = Mario64DSEnv(rom_path=str(rom), state_path=str(state), max_steps=len(masks)+121,
                       frameskip=4, flow_weight=0., action_set="compound12",
                       dist_reward_mode="progress", black_screen_death=False)
    try:
        env.reset()
        initial = int(env.ram.get_course_id())
        yield dict(keys=[], position=list(map(float, env.ram.get_pos_3d())), course=initial, complete=False)
        # A recording may end during the pickup animation. Wait for course exit.
        for index in range(len(masks) + 120):
            action = masks[index] if index < len(masks) else np.zeros(4, dtype=int)
            _, _, term, trunc, info = env.step(action.tolist())
            course = int(env.ram.get_course_id())
            if index == len(masks) - 1:
                import cv2
                cv2.imwrite(str(args.out / "pickup.png"), cv2.cvtColor(env.get_screen_rgb(), cv2.COLOR_RGB2BGR))
            yield dict(keys=action.tolist(), position=list(map(float, env.ram.get_pos_3d())),
                       course=course, complete=bool(info["star_collected"] and course != initial))
            if term or trunc:
                break
    finally:
        env.close()


def evaluate(course, trace, reference):
    errors = []
    reference = list(reference)
    if not reference:
        raise ValueError("Empty trajectory")
    tail = trace[len(reference):]
    if tail and course != "center" and (
        course != "ttc" or len(tail) > 120 or any(any(r["keys"]) for r in tail)
    ):
        raise ValueError("Unexpected extra input")
    for row, expected in zip(trace[:len(reference)], reference, strict=True):
        error = math.dist(row["position"], [float(expected[k]) for k in "xyz"])
        if not math.isfinite(error):
            raise ValueError("Non-finite position")
        errors.append(error)
    last = trace[-1]
    center = course == "center"
    launch = trace[len(errors)-1]
    reached = (center and launch["stage"] == "KoopaBattleVs3Galaxy" and launch["scenario"] == 1
               and not launch["dead"] and launch["grounded"]
               and math.dist(launch["position"], [40912.55078125, 28495.44140625, 132543.484375]) <= 300)
    matches = max(errors) <= (0.001 if course == "ttc" else 0)
    if center:
        finish = json.loads(FINISH.read_text())
        positions = b"".join(struct.pack("<3f", *r["position"]) for r in tail)
        matches = matches and reached and hashlib.sha256(positions).hexdigest() == finish["positions_sha256"]
    return dict(course=course, decisions=len(trace)-1, reference_decisions=len(errors)-1,
                neutral_tail=len(tail) if course == "ttc" else 0, max_position_error=max(errors),
                trajectory_matches=bool(matches),
                game_complete=last["complete"], launch_checkpoint_reached=bool(reached), terminal=last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=["twisty", "sweet-sweet", "center", "ttc"])
    for name in ("demo", "out", "harness", "dolphin"):
        parser.add_argument("--"+name, type=lambda value: Path(value).resolve(), required=name != "dolphin")
    args = parser.parse_args()
    is_ds = args.course == "ttc"
    if not is_ds and not args.dolphin:
        parser.error("--dolphin is required for Wii recordings")
    manifest = json.loads((args.demo / "manifest.json").read_text())
    inputs = args.demo / ("demo.npz" if is_ds else "inputs.jsonl")
    reference = args.demo / "trajectory.csv"
    for path in (inputs, reference):
        check_file(path, manifest["files_sha256"][path.name])
    args.out.mkdir(parents=True, exist_ok=False)
    trace = []
    with (args.out / "trace.jsonl").open("w") as stream:
        for sample in (ds if is_ds else wii)(args, manifest):
            trace.append(sample)
            print(json.dumps(sample), file=stream)
    with reference.open() as stream:
        result = evaluate(args.course, trace, csv.DictReader(stream))
    if args.course == "center":
        result["finish_sha256"] = digest(FINISH)
    result.update(state_sha256=manifest["source_state_sha256"], inputs_sha256=digest(inputs),
                  trace_sha256=digest(args.out / "trace.jsonl"))
    report = json.dumps(result, indent=2)
    (args.out / "result.json").write_text(report)
    print(report)
    if not result["trajectory_matches"] or not result["game_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
