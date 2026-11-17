"""Evaluate a frozen distilled policy; optionally save a trajectory and native-rendered MP4.

This evaluates approximate simulator state observations, not Dolphin observations.
Every episode starts at the level's initial state, with no anchors or expert actions.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples")]
from mario_rl import BatchEnv
from mario_rl.wrappers import action_table
from distill_sequence import Policy


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model", "obs_dim", "actions", "hidden", "preset", "level", "variant"}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError("Expected a checkpoint from examples/distill_sequence.py")
    table = action_table(saved["preset"])
    if saved["actions"] != len(table) or saved["obs_dim"] != 64:
        raise ValueError(
            "Checkpoint action table or observation layout is incompatible"
        )
    policy = Policy(
        saved["obs_dim"],
        saved["actions"],
        saved["hidden"],
        saved.get("temporal_features", False),
        saved.get("max_steps", 18000),
    )
    # Old non-temporal checkpoints predate this empty buffer.
    if "time_frequencies" not in saved["model"]:
        saved["model"]["time_frequencies"] = torch.empty(0)
    policy.load_state_dict(saved["model"])
    return policy.eval(), table, saved


def evaluate(args):
    torch.set_num_threads(1)
    policy, table, saved = load_policy(args.checkpoint)
    level = Path(args.level or saved["level"])
    if not level.exists():
        level = ROOT / level
    variant = saved["variant"] if args.variant is None else args.variant
    document = json.loads(level.read_text(encoding="utf-8-sig"))
    selected = next(
        (
            v
            for v in document.get("variants", [])
            if v["id"] == (variant or document.get("default_variant"))
        ),
        {},
    )
    max_steps = selected.get("max_steps", document.get("max_steps", 3600))
    if saved.get("temporal_features") and max_steps != saved["max_steps"]:
        raise ValueError("Checkpoint clock scale differs from this level/variant")
    count = args.episodes
    rng = np.random.default_rng(args.seed)
    with ExitStack() as stack:
        trace = None
        if args.record:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            trace = stack.enter_context(args.record.open("w", encoding="utf-8"))
        writer = renderer = None
        if args.video:
            import imageio.v2 as imageio
            from mario_rl.pixels import PixelRenderer

            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(
                imageio.get_writer(
                    str(args.video), fps=15, codec="libx264", macro_block_size=1
                )
            )
            renderer = PixelRenderer(level, variant, size=(240, 320))
        env = stack.enter_context(
            BatchEnv(level, variant=variant, num_envs=count, seed=args.seed)
        )
        done = np.zeros(count, dtype=bool)
        lengths = np.zeros(count, dtype=int)
        returns = np.zeros(count, dtype=float)
        perturbations = np.zeros(count, dtype=int)
        outcomes = [None] * count
        begin = time.perf_counter()
        for step in range(args.max_steps or max_steps):
            with torch.inference_mode():
                chosen = policy(torch.from_numpy(env.observations)).argmax(-1).numpy()
            noisy = (rng.random(count) < args.epsilon) & ~done
            chosen = np.where(noisy, rng.integers(len(table), size=count), chosen)
            perturbations += noisy
            active = ~done
            _, reward, term, trunc, _ = env.step(table[chosen])
            lengths += active
            returns += reward * active
            if active[0] and (trace or writer):
                state = env.state()
                if trace:
                    trace.write(
                        json.dumps(
                            {
                                "action": table[chosen[0]].tolist(),
                                "label": int(chosen[0]),
                                "state": state,
                            }
                        )
                        + "\n"
                    )
                if writer and step % 2 == 0:
                    writer.append_data(renderer.render(state))
            newly = active & (term | trunc)
            for i in np.flatnonzero(newly):
                outcomes[int(i)] = env.state(int(i))
            done |= newly
            if done.all():
                break
        for i in np.flatnonzero(~done):
            outcomes[int(i)] = env.state(int(i))
        elapsed = time.perf_counter() - begin
    report = {
        "controller": "distilled_neural_policy",
        "learned_policy": True,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "level": str(level),
        "level_sha256": hashlib.sha256(level.read_bytes()).hexdigest(),
        "variant": variant,
        "epsilon": args.epsilon,
        "seed": args.seed,
        "seconds": elapsed,
        "transitions_per_second": int(lengths.sum()) / elapsed,
        "includes_video_rendering": bool(args.video),
        "success_rate": sum(s["success"] for s in outcomes) / count,
        "episodes": [
            {
                "success": s["success"],
                "steps": int(lengths[i]),
                "return": float(returns[i]),
                "perturbations": int(perturbations[i]),
                "external_cap": not bool(done[i]),
                "position": s["position"],
            }
            for i, s in enumerate(outcomes)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/distilled_evaluation.json")
    )
    args = parser.parse_args()
    if (
        args.episodes < 1
        or not 0 <= args.epsilon <= 1
        or (args.max_steps is not None and args.max_steps < 1)
    ):
        parser.error("Use positive episode/step counts and epsilon in [0,1]")
    evaluate(args)


if __name__ == "__main__":
    main()
