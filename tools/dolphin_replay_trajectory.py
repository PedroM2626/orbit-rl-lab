"""Replay a simulator action trajectory in the real game (patched Dolphin) and report what happens.

Open loop: the recorded controls are sent unchanged, one simulator control (1/30 s) per two Wii frames,
from the canonical Sweet Sweet Galaxy savestate. The simulator is stepped with the same controls so the
two position traces can be compared decision by decision. Nothing here feeds Dolphin state back into the
controls: a completion means the recorded controls alone finished the stage in the original game.

Requires the author's smg-rl checkout, its native Dolphin build and its Python environment:

  C:/Users/Acer/Downloads/smg-rl/.venv/Scripts/python.exe tools/dolphin_replay_trajectory.py \
      --trajectory runs/sweet_pure_rl/<run>/trajectory.json --output runs/sweet_pure_rl/dolphin/<run>.json

A trajectory JSON holds either `actions` (indices into `--preset`, default platformer54) or `controls`
(rows `[move_x, move_z, jump, crouch, spin]`).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from compare_dolphin import COURSES, ROMS, controls  # noqa: E402


def load_controls(path, preset):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "controls" in data:
        return np.asarray(data["controls"], dtype=np.float32), data
    from mario_rl.wrappers import action_table

    table = action_table(data.get("action_preset", preset))
    return table[np.asarray(data["actions"], dtype=np.int64)], data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--preset", default="platformer54")
    parser.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    parser.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    parser.add_argument("--dolphin", type=Path,
                        default=ROOT / "local_assets/dolphin_bridge/smg-rl-dolphin-2609a-native-win64/Dolphin.exe")
    parser.add_argument("--course", choices=COURSES, default="sweet-sweet")
    parser.add_argument("--slot", type=int)
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="D3D")
    parser.add_argument("--frames-per-decision", type=int, choices=(1, 2), default=2)
    parser.add_argument("--settle", type=int, default=0, help="idle decisions before the recorded controls")
    parser.add_argument("--level", type=Path, help="mirror simulator level (default: the course's shipped level)")
    parser.add_argument("--max-decisions", type=int)
    parser.add_argument("--hold-after-end", type=int, default=90, help="idle decisions after the last control")
    parser.add_argument("--keep-going-after-death", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config_file, default_slot, expected_stage, level_file, variant = COURSES[args.course]
    slot = default_slot if args.slot is None else args.slot
    sys.path[:0] = [str(args.harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin
    from mario_rl import BatchEnv

    acts, meta = load_controls(args.trajectory, args.preset)
    if args.max_decisions:
        acts = acts[: args.max_decisions]
    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    level = args.level or ROOT / "levels" / level_file
    cfg["paths"].update(
        dolphin=str(args.dolphin.resolve()), rom=str((ROOT / "roms" / ROMS[game_id]).resolve()),
        assets=str(args.states.resolve()),
        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
        runs=str(args.output.resolve().parent))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=args.frames_per_decision,
                           graphics_backend=args.graphics, startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot
    result = {
        "kind": "open_loop_dolphin_replay", "trajectory": str(args.trajectory),
        "trajectory_sha256": hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
        "controls": int(len(acts)), "course": args.course, "slot": slot, "state_sha256": state_hash,
        "frames_per_decision": args.frames_per_decision, "settle": args.settle, "variant": variant,
        "level_sha256": hashlib.sha256(level.read_bytes()).hexdigest(), "samples": [],
    }
    dolphin = None
    try:
        dolphin = NativeDolphin(cfg)
        initial = dolphin.memory.sample()
        if initial.stage != expected_stage:
            raise RuntimeError(f"Savestate must use {expected_stage}")
        result["initial"] = initial.to_dict()
        start_game = np.array(initial.position) / 100.0
        with BatchEnv(level, variant=variant) as sim:
            start_sim = np.array(sim.state()["position"])
            sim_goal = None
            steps_per_decision = args.frames_per_decision // 2 or 1
            begin = time.perf_counter()
            sequence = [np.zeros(5, np.float32)] * args.settle + list(acts) + [np.zeros(5, np.float32)] * args.hold_after_end
            ended = None
            for i, action in enumerate(sequence):
                dolphin.advance(controls(action))
                sample = dolphin.memory.sample()
                sim_state = None
                if not (sim_goal or (sim.terminated[0] or sim.truncated[0])):
                    for _ in range(steps_per_decision):
                        sim.step(np.asarray(action, np.float32)[None, :])
                    sim_state = sim.state()
                    if sim_state.get("terminated"):
                        sim_goal = i
                row = {"i": i, "game_cm": [round(v, 2) for v in sample.position], "grounded": sample.grounded,
                       "health": sample.health, "dead": sample.dead, "complete": sample.complete,
                       "frame": sample.scene_frame}
                if sim_state is not None:
                    row["sim_m"] = [round(v, 3) for v in sim_state["position"]]
                    row["sim_health"] = sim_state.get("health")
                    row["sim_term"] = bool(sim_state.get("terminated"))
                    row["sim_success"] = bool(sim_state.get("success"))
                result["samples"].append(row)
                if sample.complete:
                    ended = {"decision": i, "reason": "complete"}
                    break
                if sample.dead and not args.keep_going_after_death:
                    ended = {"decision": i, "reason": "dead"}
                    break
            result["end"] = ended or {"decision": len(sequence) - 1, "reason": "controls_exhausted"}
            result["wall_seconds"] = time.perf_counter() - begin
        result["start_game_m"] = start_game.tolist()
        result["start_sim_m"] = start_sim.tolist()
        result["goal_star_sim"] = [266.83, 12.6, -119.88]
    except Exception as exc:  # keep the partial trace
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result), encoding="utf-8")
    end = result.get("end")
    print(f"Wrote {args.output} samples={len(result['samples'])} end={end}", flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
