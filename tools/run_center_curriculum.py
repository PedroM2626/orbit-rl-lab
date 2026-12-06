"""Prepare and optionally train a full-start-evaluated Center curriculum."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv  # noqa: E402
from mario_rl.benchmark_suite import BenchmarkConfig, build_reference_route_and_anchors  # noqa: E402

VARIANT = "course_before_bowser"
SEQUENCE = ROOT / "examples/sequences/center_course_before_bowser.json"


def prepare(level, sequence):
    route, anchors, goal = build_reference_route_and_anchors(
        level, VARIANT, sequence, num_anchors=16,
    )
    record = json.loads(sequence.read_text(encoding="utf-8-sig"))
    actions = np.repeat(np.asarray(record["controls"], np.float32), record["hold"], axis=0)
    finish_control = record["steps"]
    near_finish = {finish_control - remaining for remaining in (240, 120, 60, 30)}
    late_anchors = []
    with BatchEnv(level, variant=VARIANT, num_envs=1, seed=0) as env:
        for step, action in enumerate(actions, 1):
            env.step(action[None])
            if step in near_finish:
                state = env.state(0)
                if state["grounded"] and not (env.terminated[0] or env.truncated[0]):
                    progress = route.locate(state["position"])
                    if progress is not None:
                        late_anchors.append({"step": step, "arc_s": progress,
                                             "fraction": progress / route.length, "snapshot": env.snapshot(0)})
            if env.terminated[0] or env.truncated[0]:
                break
        final = env.state(0)
        if not final["success"] or final["steps"] != finish_control or final["stars"] != 0:
            raise RuntimeError("Center controls did not reach the expected pre-fight boundary")
        if not late_anchors:
            raise RuntimeError("No grounded curriculum start near the finish was verified")
        for anchor in late_anchors:
            env.restore(anchor["snapshot"])
            for action in actions[anchor["step"]:finish_control]:
                env.step(action[None])
                if env.terminated[0] or env.truncated[0]:
                    break
            final = env.state(0)
            if not final["success"] or final["steps"] != finish_control or final["stars"] != 0:
                raise RuntimeError(f"The recorded suffix failed from Center control {anchor['step']}")
    anchors.extend(late_anchors)
    anchors.sort(key=lambda anchor: anchor["step"])
    return route, anchors, goal, finish_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", required=True, type=Path)
    parser.add_argument("--sequence", default=SEQUENCE, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--transitions", default=6_000_000, type=int)
    parser.add_argument("--max-episode-steps", type=int,
                        help="Override the entrance horizon, which defaults to the recorded route plus 10%%")
    args = parser.parse_args()
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    route, anchors, goal, finish_control = prepare(args.level, args.sequence)
    horizon = args.max_episode_steps or finish_control + (finish_control + 9) // 10
    try:
        print(json.dumps({"route_length_m": route.length, "anchor_controls": [a["step"] for a in anchors],
                          "pre_fight_goal": goal.tolist(), "evaluation_spawn": "full_start",
                          "max_episode_steps": horizon}), flush=True)
        if args.train:
            from mario_rl.learners import run_benchmark_arm

            result = run_benchmark_arm(
                study="center_exact_full_start",
                level_path=str(args.level),
                algorithm="ppo_gru",
                config=BenchmarkConfig(
                    track="known_route", reward_mode="waypoint_discrete", spawn_mode="reverse_curriculum",
                    obs_mode="lidar", variant=VARIANT, num_envs=64, seed=args.seed, max_episode_steps=horizon,
                ),
                route=route, route_anchors=anchors, goal_pos=goal,
                total_transitions=args.transitions, eval_every=250_000, eval_episodes=16,
            )
            print(json.dumps({"run_id": result["run_id"], "final_eval": result["final_eval"],
                              "final_sampled_eval": result.get("final_sampled_eval")}), flush=True)
    finally:
        for anchor in anchors:
            anchor["snapshot"].close()


if __name__ == "__main__":
    main()
