"""Evaluate a PPO checkpoint using native batches; optionally record one env.

Evaluation measures a saved policy. It does not train the policy or establish
equivalence between these approximate courses and the original games.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from .reference_adapter import DEFAULT_ROM, OBSERVATION_LAYOUTS, make_env
    from .train_ppo import ActorCritic
else:
    from reference_adapter import DEFAULT_ROM, OBSERVATION_LAYOUTS, make_env
    from train_ppo import ActorCritic


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/ppo.pt"))
    parser.add_argument("--backend", choices=["rust", "sm64"], help="defaults to the checkpoint backend")
    parser.add_argument("--rom", help="defaults to the checkpoint ROM path, or roms/baserom.us.z64")
    parser.add_argument("--level", help="defaults to the checkpoint's training level")
    parser.add_argument("--variant", help="defaults to the checkpoint's training variant")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--num-envs", type=int, help="default: 32 for Rust, 1 for the SM64 reference")
    parser.add_argument("--max-steps", type=int, help="optional external episode cap, reported separately")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--sample", action="store_true", help="seeded stochastic actions; default is tanh(mean)")
    parser.add_argument("--record", type=Path, help="JSONL action/reward/state; selects one native environment")
    args = parser.parse_args()
    for name in ("episodes", "torch_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    return args


def load_checkpoint(path):
    # Supported by the declared torch>=2.4 dependency. Keep the loader usable
    # with older installations whose torch.load has no weights_only argument.
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    checkpoint = torch.load(path, **kwargs)
    required = {"model", "obs_dim", "action_dim", "args"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("Checkpoint must be produced by examples/train_ppo.py")
    if not isinstance(checkpoint["args"], dict):
        raise ValueError("Checkpoint args must be a dictionary")
    return checkpoint


def evaluate(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    np.random.seed(args.seed % 2**32)
    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    training_args = checkpoint["args"]
    saved_backend = checkpoint.get("backend", training_args.get("backend", "rust"))
    backend = args.backend if args.backend is not None else saved_backend
    if backend not in OBSERVATION_LAYOUTS:
        raise ValueError(f"Checkpoint has an unknown backend: {backend}")
    if backend != saved_backend:
        raise ValueError(f"Checkpoint uses {saved_backend}, not {backend}; observation layouts and action coordinates differ")
    if checkpoint.get("observation_layout", OBSERVATION_LAYOUTS[backend]) != OBSERVATION_LAYOUTS[backend]:
        raise ValueError("Checkpoint observation layout is incompatible with this backend")
    if backend == "sm64" and args.num_envs not in (None, 1):
        raise ValueError("The sm64 backend requires --num-envs 1: libsm64 has one global world per process")
    rom = args.rom if args.rom is not None else training_args.get("rom", DEFAULT_ROM)
    level = args.level if args.level is not None else training_args.get("level")
    if not level:
        raise ValueError("Checkpoint has no level path; supply --level")
    variant = args.variant if args.variant is not None else training_args.get("variant", "")
    requested_count = args.num_envs if args.num_envs is not None else (1 if backend == "sm64" else 32)
    count = 1 if args.record else min(requested_count, args.episodes)
    model = ActorCritic(
        int(checkpoint["obs_dim"]), int(checkpoint["action_dim"]),
        hidden=int(training_args.get("hidden", 128)),
        log_std_init=float(training_args.get("log_std_init", -0.5)),
    ).to(device)
    model.load_checkpoint_state(checkpoint["model"])
    model.eval()
    record = None
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        record = args.record.open("w", encoding="utf-8")
    outcomes = []
    transitions = 0
    start = time.perf_counter()
    try:
        with make_env(level, variant=variant, num_envs=count, seed=args.seed, backend=backend, rom=rom) as env:
            if (env.obs_dim, env.action_dim) != (checkpoint["obs_dim"], checkpoint["action_dim"]):
                raise ValueError("Checkpoint observation/action dimensions do not match the native library")
            returns = np.zeros(count, dtype=np.float64)
            lengths = np.zeros(count, dtype=np.int64)
            observations = env.observations
            with torch.inference_mode():
                while len(outcomes) < args.episodes:
                    tensor = model.normalize(torch.as_tensor(observations, device=device))
                    if args.sample:
                        actions, _, _, _ = model.policy(tensor)
                    else:
                        actions = model.actor(tensor).tanh()
                    action_array = actions.cpu().numpy()
                    observations, rewards, terminated, truncated, _ = env.step(action_array)
                    transitions += count
                    returns += rewards
                    lengths += 1
                    external = np.zeros(count, dtype=bool)
                    if args.max_steps is not None:
                        external = (lengths >= args.max_steps) & ~terminated & ~truncated
                    done = terminated | truncated | external
                    snapshot = env.state(0) if record is not None else None
                    if record is not None:
                        record.write(json.dumps({
                            "action": action_array[0].tolist(), "reward": float(rewards[0]),
                            "state": snapshot, "evaluation_truncated": bool(external[0]),
                        }, allow_nan=False) + "\n")
                    for index in np.flatnonzero(done):
                        if len(outcomes) >= args.episodes:
                            break
                        final_state = snapshot if index == 0 and snapshot is not None else env.state(int(index))
                        outcomes.append({
                            "return": float(returns[index]), "length": int(lengths[index]),
                            "success": bool(final_state["success"]),
                            "terminated": bool(terminated[index]),
                            "native_truncated": bool(truncated[index]),
                            "evaluation_truncated": bool(external[index]),
                        })
                    if done.any() and len(outcomes) < args.episodes:
                        observations, _ = env.reset_done(done, seed=(args.seed + transitions) % 2**64)
                        returns[done] = 0
                        lengths[done] = 0
            actual_variant = env.state(0)["variant"]
    finally:
        if record is not None:
            record.close()
    successes = sum(outcome["success"] for outcome in outcomes)
    report = {
        "checkpoint": str(args.checkpoint.resolve()), "level": str(Path(level).resolve()),
        "variant": actual_variant, "episodes": len(outcomes), "environments": count,
        "backend": backend, "observation_layout": OBSERVATION_LAYOUTS[backend],
        "policy": "seeded_sample" if args.sample else "deterministic_mean",
        "seed": args.seed, "successes": successes, "success_rate": successes / len(outcomes),
        "mean_return": float(np.mean([outcome["return"] for outcome in outcomes])),
        "std_return": float(np.std([outcome["return"] for outcome in outcomes])),
        "mean_length": float(np.mean([outcome["length"] for outcome in outcomes])),
        "terminated_episodes": sum(outcome["terminated"] for outcome in outcomes),
        "native_truncated_episodes": sum(outcome["native_truncated"] for outcome in outcomes),
        "evaluation_truncated_episodes": sum(outcome["evaluation_truncated"] for outcome in outcomes),
        "external_max_steps": args.max_steps, "transitions": transitions,
        "seconds": time.perf_counter() - start,
    }
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if args.record:
        print(f"Trajectory: {args.record.resolve()}")
    return report


if __name__ == "__main__":
    evaluate(parse_args())
