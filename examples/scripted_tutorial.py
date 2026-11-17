"""Verify both tutorial missions using a deterministic waypoint controller.

This reads debug state and follows hand-authored waypoints. It is a physics and
course reachability check, not a learned agent or a training benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mario_rl import BatchEnv


def run(level, variant, max_steps=1200, record=None):
    # Stop on each launch platform, jump once, then recover coins passed in air.
    stages = [6.8, None, 11.0, 15.0, None, 20.0, 22.0, None, 26.0, 32.0]
    stage = 0
    jump_started = False
    total_reward = 0.0
    with BatchEnv(level, variant=variant, seed=42) as env:
        state = env.state()
        for _ in range(max_steps):
            if stage >= len(stages):
                break
            x, _, z = state["position"]
            vx, _, vz = state["velocity"]
            move_z = np.clip(-0.6 * z - 0.12 * vz, -1.0, 1.0)
            jump = False
            target_x = stages[stage]
            if target_x is not None:
                move_x = np.clip(0.6 * (target_x - x) - 0.12 * vx, -1.0, 1.0)
                if abs(target_x - x) < 0.18 and abs(vx) < 0.8 and state["grounded"]:
                    stage += 1
            else:
                move_x = 1.0
                if not jump_started:
                    jump = True
                    jump_started = True
                elif state["grounded"]:
                    stage += 1
                    jump_started = False
            action = np.array([[move_x, move_z, float(jump), 0.0, 0.0]], dtype=np.float32)
            _, rewards, terminated, truncated, _ = env.step(action)
            total_reward += float(rewards[0])
            state = env.state()
            if record is not None:
                record.write(json.dumps({
                    "action": action[0].tolist(), "reward": float(rewards[0]), "state": state,
                }) + "\n")
            if terminated[0] or truncated[0]:
                break
        result = {
            "variant": variant, "success": state["success"], "steps": state["steps"],
            "coins": state["coins"], "stars": state["stars"], "return": total_reward,
            "controller": "scripted_waypoints_not_training",
        }
        print(json.dumps(result), flush=True)
        if not state["success"] or state["coins"] < 10:
            raise RuntimeError(f"Scripted tutorial failed: {state}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="levels/tutorial.json")
    parser.add_argument("--variant", choices=["both", "main", "coin_route"], default="both")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--record", type=Path, help="optional JSONL states/actions from the native simulator")
    args = parser.parse_args()
    variants = ["main", "coin_route"] if args.variant == "both" else [args.variant]
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        with args.record.open("w", encoding="utf-8") as record:
            for variant in variants:
                run(args.level, variant, args.max_steps, record)
        print(f"Trajectory: {args.record.resolve()}")
    else:
        for variant in variants:
            run(args.level, variant, args.max_steps)


if __name__ == "__main__":
    main()
