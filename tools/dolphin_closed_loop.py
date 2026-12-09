"""Run a trained Sweet Sweet policy in the real game (patched Dolphin), closed loop.

The policy is the simulator-trained checkpoint, unchanged. Each decision its observation is built from the real
game: Mario's position, from which velocity and facing are derived, grounded and health come from game RAM, and the lidar
rays are cast against the imported level geometry from the real position. The remaining observation slots come from a
mirror simulator stepped with the same controls (level clock, time features); with a `--mask-obs` checkpoint every slot
that would depend on the simulator's own body position is zero. The controls go to Dolphin as keys (8-way stick, jump,
crouch). Nothing in the game state is ever written: Dolphin is only read and driven, and no recorded route is used.

  C:/Users/Acer/Downloads/smg-rl/.venv/Scripts/python.exe tools/dolphin_closed_loop.py \
      --checkpoint runs/sweet_pure_rl/explore_b/best.pt --output runs/sweet_pure_rl/dolphin/closed_b.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python"), str(ROOT / "examples")]
import train_sweet_pure_rl as T  # noqa: E402
from compare_dolphin import COURSES, ROMS, controls  # noqa: E402
from mario_rl.sensors import body_rays  # noqa: E402

CENTER_OFFSET_Y = 0.6  # simulator body centre above the feet position Dolphin reports (spawn 1.05 vs 0.45)


def observation_from_game(mirror, rays_buf, game_pos_m, prev_pos_m, facing, sample, goal, dt, max_steps, mask):
    raw = mirror.observations[:1].copy()
    centre = game_pos_m + np.array([0.0, CENTER_OFFSET_Y, 0.0])
    velocity = (centre - prev_pos_m) / dt if prev_pos_m is not None else np.zeros(3)
    up = raw[0, 6:9]
    raw[0, 0:3] = centre / 50.0
    raw[0, 3:6] = velocity / 20.0
    raw[0, 9:12] = facing
    raw[0, 12] = 1.0 if sample.grounded else 0.0
    raw[0, 13] = sample.health / max(sample.max_health, 1)
    d = goal - centre  # uniform gravity: the tangent frame is the world frame (checked against the simulator)
    raw[0, 18:21] = d / 50.0
    raw[0, 21] = np.linalg.norm(d) / 100.0
    rays = mirror.raycast(body_rays(raw, T.RAYS), 12.0)
    if mask:
        raw[:, 14:17] = 0.0
        raw[:, 24:64] = 0.0
    seconds = (1.0 - raw[:, 17]) * max_steps / 30.0
    phase = [f(2 * math.pi * seconds / p) for p in T.PERIODS for f in (np.sin, np.cos)]
    features = np.concatenate([raw, np.clip(rays / 12.0, 0, 1), np.stack(phase, 1), (seconds / 60.0)[:, None]], axis=1)
    return features.astype(np.float32), centre, facing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", type=Path, help="level JSON the checkpoint was trained on (default: next to it)")
    parser.add_argument("--harness", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl"))
    parser.add_argument("--states", type=Path, default=Path("C:/Users/Acer/Downloads/smg-rl/data"))
    parser.add_argument("--dolphin", type=Path,
                        default=ROOT / "local_assets/dolphin_bridge/smg-rl-dolphin-2609a-native-win64/Dolphin.exe")
    parser.add_argument("--graphics", choices=("D3D", "Vulkan"), default="D3D")
    parser.add_argument("--max-decisions", type=int, default=1800)
    parser.add_argument("--sample", action="store_true", help="sample actions instead of greedy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    T.MASK = bool(ck.get("mask_obs", False))
    T.AIR_CROUCH_MASK = bool(ck.get("air_crouch_mask", False))
    if ck.get("crouch_tap"):
        T.HOLD[:, 3] = 0.0
    repeat = int(ck.get("repeat", 2))
    hidden = ck["model"]["body.0.weight"].shape[0]
    model = T.Policy(T.FEATURE_DIM, len(T.ACTIONS), hidden)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(args.seed)

    config_file, slot, expected_stage, level_file, variant = COURSES["sweet-sweet"]
    sys.path[:0] = [str(args.harness.resolve() / "src")]
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin
    from mario_rl import BatchEnv

    level = args.level or args.checkpoint.parent / "sweet_sweet_original_scenario_1_rl.json"
    goal = T.goal_position(level, variant)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    cfg = load_config(args.harness / "config" / config_file)
    game_id = cfg["game"]["id"]
    state_path = args.states / f"{game_id}.s{slot:02d}"
    state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
    cfg["paths"].update(dolphin=str(args.dolphin.resolve()), rom=str((ROOT / "roms" / ROMS[game_id]).resolve()),
                        assets=str(args.states.resolve()),
                        user=str(ROOT / "local_assets/dolphin_probe" / state_hash[:16] / "template"),
                        runs=str(args.output.resolve().parent))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=2, graphics_backend=args.graphics,
                           startup_timeout=35, timeout=30)
    cfg["variations"][0]["start_slot"] = slot
    result = {"kind": "closed_loop_dolphin", "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "mask_obs": T.MASK, "repeat": repeat, "greedy": not args.sample, "state_sha256": state_hash, "rows": []}
    dolphin = None
    try:
        dolphin = NativeDolphin(cfg)
        initial = dolphin.memory.sample()
        if initial.stage != expected_stage:
            raise RuntimeError(f"Savestate must use {expected_stage}")
        result["initial"] = initial.to_dict()
        start_game = np.array(initial.position) / 100.0
        best_goal = 1e9
        begin = time.perf_counter()
        with BatchEnv(level, variant=variant, num_envs=1, seed=0) as mirror:
            mirror.reset(seed=0)
            rays_buf = None
            sample = initial
            game_pos, prev, facing = start_game.copy(), None, np.array([0.0, 0.0, -1.0])
            dt = repeat / 30.0
            ended = None
            for i in range(args.max_decisions):
                features, centre, facing = observation_from_game(
                    mirror, rays_buf, game_pos, prev, facing, sample, goal, dt, max_steps, T.MASK)
                with torch.no_grad():
                    logits, _ = model(torch.as_tensor(features))
                    a = int(torch.distributions.Categorical(logits=logits).sample() if args.sample else logits.argmax(-1))
                prev = centre
                if abs(T.ACTIONS[a][0]) + abs(T.ACTIONS[a][1]) > 0:  # the body turns to the commanded direction
                    h = np.array([T.ACTIONS[a][0], 0.0, T.ACTIONS[a][1]])
                    facing = h / np.linalg.norm(h)
                for k in range(repeat):
                    row = (T.ACTIONS if k == 0 else T.HOLD)[a].copy()
                    if T.AIR_CROUCH_MASK and not sample.grounded:  # crouch in the air is a ground pound in the game
                        row[3] = 0.0
                    dolphin.advance(controls(row))
                    mirror.step(row[None])
                    sample = dolphin.memory.sample()
                game_pos = np.array(sample.position) / 100.0
                distance = float(np.linalg.norm(game_pos + [0, CENTER_OFFSET_Y, 0] - goal))
                best_goal = min(best_goal, distance)
                result["rows"].append({"i": i, "a": a, "game_cm": [round(v, 1) for v in sample.position],
                                       "grounded": sample.grounded, "health": sample.health, "dead": sample.dead,
                                       "complete": sample.complete, "goal_m": round(distance, 1)})
                if sample.complete:
                    ended = {"decision": i, "reason": "complete"}
                    break
                if sample.dead:
                    ended = {"decision": i, "reason": "dead"}
                    break
            result["end"] = ended or {"decision": args.max_decisions, "reason": "decision_limit"}
            result["best_goal_distance_m"] = round(best_goal, 1)
            result["wall_seconds"] = time.perf_counter() - begin
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        if dolphin is not None:
            dolphin.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result), encoding="utf-8")
    print(f"Wrote {args.output} decisions={len(result['rows'])} end={result.get('end')} "
          f"best_goal={result.get('best_goal_distance_m')}", flush=True)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
