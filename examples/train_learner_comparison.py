"""Train independent PPO/BTR-style controls with a shared, pure-RL collector.

No demonstrations, imitation checkpoints or hand-authored route rewards are
accepted. Does not read or modify the active train_ppo_explore.py experiment.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.policy_baseline import PolicyAgent, PolicyConfig
from mario_rl.observation_randomization import PixelRandomizer
from mario_rl.rl_task import RLTask, TaskConfig, native_vector_observation, initial_control_history
from mario_rl.value_learning import NStep, Replay, ValueAgent, ValueConfig
from mario_rl.wrappers import action_table


def atomic_json(path, data):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    os.replace(pending, path)


def parameter_fingerprint(model):
    """Initialization identity independent of checkpoint paths/serialization."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def checkpoint(path, algorithm, agent, task, metadata):
    payload = {
        "version": 1,
        "algorithm": algorithm,
        "agent": agent.checkpoint(),
        "task_signature": task.signature,
        "shape": list(task.observation.shape[1:]),
        "actions": len(task.table),
        "frozen_level": str(task.level.resolve()),
        "metadata": metadata,
    }
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    os.replace(pending, path)


def load_agent(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("version") != 1 or saved.get("algorithm") not in ("ppo", "btr"):
        raise ValueError("Expected a controlled learner checkpoint")
    if saved["actions"] != len(
        action_table(saved["task_signature"].get("action_preset", "compact21"))
    ):
        raise ValueError("Checkpoint action layout is incompatible")
    data = saved["agent"]
    if saved["algorithm"] == "btr":
        agent = ValueAgent(
            saved["shape"], saved["actions"], ValueConfig(**data["config"]), device
        )
        agent.online.load_state_dict(data["online"])
        agent.target.load_state_dict(data["target"])
    else:
        agent = PolicyAgent(
            saved["shape"], saved["actions"], PolicyConfig(**data["config"]), device
        )
        agent.model.load_state_dict(data["model"])
    return agent, saved


def evaluate(
    path,
    episodes=16,
    cap=3000,
    device="cpu",
    seed=0,
    sample=False,
    *,
    randomize=False,
    action_noise=0.0,
    library=None,
    noisy_network=False,
):
    """A seeded frozen-policy evaluation that leaves the caller's RNG intact."""
    target = torch.device(device)
    devices = (
        [target.index if target.index is not None else torch.cuda.current_device()]
        if target.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        return _evaluate(
            path, episodes, cap, device, seed, sample, randomize, action_noise, library, noisy_network
        )


def _evaluate(
    path, episodes, cap, device, seed, sample, randomize, action_noise, library, noisy_network=False
):
    if (
        episodes < 1
        or cap < 1
        or not np.isfinite(action_noise)
        or not 0 <= action_noise <= 1
    ):
        raise ValueError("Use positive evaluation counts and action noise in [0,1]")
    agent, saved = load_agent(path, device)
    if not isinstance(noisy_network, bool) or noisy_network and saved["algorithm"] != "btr":
        raise ValueError("Noisy-network evaluation is defined only for BTR checkpoints")
    if sample and saved["algorithm"] != "ppo":
        raise ValueError(
            "--sample is a PPO mode; BTR supports greedy or --eval-noisy-network"
        )
    level = Path(saved["frozen_level"])
    relocated = not level.is_file()
    if relocated:
        level = Path(path).resolve().parent / "level.json"
        if not level.is_file():
            raise FileNotFoundError(
                "Frozen level unavailable; keep the matching level.json beside the checkpoint"
            )
    if (
        hashlib.sha256(level.read_bytes()).hexdigest()
        != saved["task_signature"]["level_sha256"]
    ):
        raise ValueError("The frozen evaluation level has changed")
    config = saved["task_signature"]["task"]
    if randomize and config["observation"] != "pixels":
        raise ValueError("Visual randomization is defined for pixel policies")
    randomizer = (
        PixelRandomizer(episodes, 1, seed=np.random.SeedSequence([seed, 0xCAFE]))
        if randomize
        else None
    )
    action_rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA710]))
    random_draws = changed_labels = 0
    table = action_table(saved["task_signature"].get("action_preset", "compact21"))
    history_mode = config.get("action_history", "none")
    if history_mode != "none" and config["observation"] == "pixels":
        raise ValueError("Action history requires vector observations")
    previous_controls = initial_control_history(history_mode, episodes, table.shape[1])
    with BatchEnv(
        level, variant=config["variant"], num_envs=episodes, seed=seed, library=library
    ) as env:
        stack = None
        if config["observation"] == "pixels":
            image = env.render(config["size"], config["size"], 1).transpose(0, 3, 1, 2)
            if randomizer:
                image = randomizer.apply(image)
            stack = np.repeat(image, config["stack"], axis=1)
        done = np.zeros(episodes, dtype=bool)
        length = np.zeros(episodes, dtype=int)
        wins = np.zeros(episodes, dtype=bool)
        action_digest = hashlib.sha256()
        for _ in range(cap):
            observation = (
                stack
                if stack is not None
                else native_vector_observation(
                    env,
                    config["observation"],
                    sensor_range=config.get("sensor_range", 20.0),
                    last_controls=previous_controls,
                )
            )
            action = agent.act(observation, deterministic=not (sample or noisy_network))
            requested = action.copy() if history_mode == "requested" else None
            if action_noise:
                noisy = (action_rng.random(episodes) < action_noise) & ~done
                replacement = action_rng.integers(len(table), size=int(noisy.sum()))
                changed_labels += int((action[noisy] != replacement).sum())
                random_draws += int(noisy.sum())
                action[noisy] = replacement
            action_digest.update(action.astype("<i8", copy=False).tobytes())
            _, _, terminated, truncated, _ = env.step(table[action])
            if requested is not None:
                previous_controls[~done] = table[requested[~done]]
            length += ~done
            newly = ~done & (terminated | truncated)
            for i in np.flatnonzero(newly):
                wins[i] = env.state(int(i))["success"]
            done |= newly
            if done.all():
                break
            if stack is not None:
                frame = env.render(config["size"], config["size"], 1).transpose(
                    0, 3, 1, 2
                )
                if randomizer:
                    frame = randomizer.apply(frame)
                stack = np.concatenate([stack[:, 1:], frame], axis=1)
        return {
            "algorithm": saved["algorithm"],
            "start": "full_spawn",
            "archive_used": False,
            **({"action_history": history_mode} if history_mode != "none" else {}),
            "policy": "noisy_net" if noisy_network else ("sampled" if sample else "greedy"),
            **({"network_noise": True, "uniform_exploration_epsilon": 0.0} if noisy_network else {}),
            "episodes": episodes,
            "successes": int(wins.sum()),
            "success_rate": float(wins.mean()),
            "mean_steps": float(length.mean()),
            "externally_capped": int((~done).sum()),
            "cap": cap,
            "seed": seed,
            "level_sha256": saved["task_signature"]["level_sha256"],
            "frozen_level_relocated": relocated,
            "checkpoint_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "action_sha256": action_digest.hexdigest(),
            "native_library_sha256": hashlib.sha256(
                env.library_path.read_bytes()
            ).hexdigest(),
            "training_native_library_sha256": saved.get("metadata", {}).get(
                "native_library_sha256"
            ),
            "visual_randomization": randomize,
            "action_noise": action_noise,
            "training_action_noise": config.get("action_noise", 0.0),
            "random_action_draws": random_draws,
            "changed_action_labels": changed_labels,
        }


def train(args):
    c = TaskConfig(
        variant=args.variant,
        num_envs=args.num_envs,
        observation=args.obs,
        action_preset=args.actions,
        size=args.size,
        stack=args.stack,
        seed=args.seed,
        start_fraction=args.start_fraction,
        segment=args.segment,
        archive_interval=args.archive_interval,
        grounded_progress=args.grounded_progress,
        death_penalty=args.death_penalty,
        damage_penalty=args.damage_penalty,
        success_bonus=args.success_bonus,
        visual_randomization=args.visual_randomization,
        pixel_backend=getattr(args, "pixel_backend", "native"),
        avatar_visuals=getattr(args, "avatar_visuals", False),
        sensor_range=args.sensor_range,
        action_noise=getattr(args, "train_action_noise", 0.0),
        gpu_sim=getattr(args, "gpu", False),
        action_history=getattr(args, "action_history", "none"),
    )
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    directory = args.run_dir
    level = args.level or ROOT / "levels/sweet_sweet_original.json"
    with RLTask(level, directory, c, args.reward) as task:
        shape, actions = task.observation.shape[1:], len(task.table)
        metadata = {
            "pure_reinforcement_learning": True,
            "demonstrations": False,
            "seed": args.seed,
            "requested_transitions": args.transitions,
            "algorithm_label": (
                "btr_style_" + args.obs
                if args.algorithm == "btr"
                else ("ppo_recurrent_" if args.recurrent else "ppo_control_") + args.obs
            ),
            "task_signature": task.signature,
            "native_library_sha256": hashlib.sha256(
                task.env.library_path.read_bytes()
            ).hexdigest(),
            "collector_sha256": hashlib.sha256(
                (ROOT / "python/mario_rl/rl_task.py").read_bytes()
            ).hexdigest(),
            "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_hashes": {
                name: hashlib.sha256(
                    (ROOT / "python/mario_rl" / name).read_bytes()
                ).hexdigest()
                for name in [
                    "value_learning.py",
                    "policy_baseline.py",
                    "observation_randomization.py",
                    "sensors.py",
                ]
            },
            "device": args.device,
            "torch_threads": args.torch_threads,
            "torch_version": str(torch.__version__),
            "resume_supported": False,
            "checkpoint_note": "Policy/optimizer only; replay and environment state are not persisted.",
        }
        replay = nstep = None
        if args.algorithm == "btr":
            config = ValueConfig(
                hidden=args.hidden,
                gamma=args.gamma,
                batch_size=args.batch_size,
                quantiles=args.quantiles,
                spectral=args.obs == "pixels",
            )
            agent = ValueAgent(shape, actions, config, args.device)
            capacity = args.replay_size or (16000 if args.obs == "pixels" else 100000)
            if not 1 <= args.learning_starts <= capacity:
                raise ValueError("Learning starts must fit in replay")
            replay = Replay(
                capacity,
                shape,
                task.observation.dtype,
                max_bytes=args.replay_max_mib * 1024**2,
            )
            nstep = NStep(args.num_envs, args.n_step, args.gamma)
            metadata.update(
                learner=asdict(config),
                replay_capacity=capacity,
                replay_bytes=replay.estimated_bytes,
                replay_samples_per_transition=args.replay_ratio,
                n_step=args.n_step,
                learning_starts=args.learning_starts,
                epsilon_start=1.0,
                epsilon_end=0.01,
                epsilon_decay_transitions=args.epsilon_decay,
            )
        else:
            config = PolicyConfig(
                hidden=args.hidden,
                gamma=args.gamma,
                rollout=args.ppo_rollout,
                minibatch=args.batch_size,
                recurrent=args.recurrent,
                sequence_length=args.sequence_length,
            )
            agent = PolicyAgent(shape, actions, config, args.device)
            metadata["learner"] = asdict(config)
        metadata["parameters"] = sum(
            p.numel()
            for p in (
                agent.online if args.algorithm == "btr" else agent.model
            ).parameters()
        )
        metadata["initial_parameters_sha256"] = parameter_fingerprint(
            agent.online if args.algorithm == "btr" else agent.model
        )
        atomic_json(directory / "manifest.json", metadata)
        latest = directory / "checkpoint.pt"
        start = time.perf_counter()
        credit, logged = 0.0, -args.log_every
        last_update = None
        stop_reason = "transition_budget"
        with (directory / "metrics.jsonl").open("w", encoding="utf8") as log:
            while task.transitions < args.transitions:
                if args.minutes and time.perf_counter() - start >= args.minutes * 60:
                    stop_reason = "wall_clock_budget"
                    break
                epsilon = 0.0
                action = agent.act(task.observation)
                if args.algorithm == "btr":
                    epsilon = max(
                        0.01, 1 - 0.99 * task.transitions / args.epsilon_decay
                    )
                    random = rng.random(args.num_envs) < epsilon
                    action[random] = rng.integers(actions, size=int(random.sum()))
                state, reward, successor, terminated, truncated, _ = task.step(action)
                if args.algorithm == "btr":
                    for i in range(args.num_envs):
                        for transition in nstep.append(
                            i,
                            state[i],
                            action[i],
                            reward[i],
                            successor[i],
                            terminated[i],
                            truncated[i],
                        ):
                            replay.add(transition)
                    if replay.size >= args.learning_starts:
                        credit += args.num_envs * args.replay_ratio / args.batch_size
                        while credit >= 1:
                            beta = 0.4 + 0.6 * min(
                                1, task.transitions / args.transitions
                            )
                            last_update = agent.update(replay, rng, beta)
                            credit -= 1
                else:
                    agent.observe(
                        state, action, reward, successor, terminated, truncated
                    )
                    update = agent.update(rng)
                    if update is not None:
                        last_update = update
                if task.transitions - logged >= args.log_every:
                    elapsed = time.perf_counter() - start
                    row = {
                        **task.metrics(),
                        "seconds": elapsed,
                        "transitions_per_second": task.transitions / max(elapsed, 1e-6),
                        "optimizer_updates": agent.updates,
                        "epsilon": epsilon,
                        "learner": last_update,
                    }
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    print(json.dumps(row, allow_nan=False), flush=True)
                    checkpoint(latest, args.algorithm, agent, task, metadata)
                    logged = task.transitions
            if args.algorithm == "ppo":
                update = agent.update(rng, force=True)
                if update is not None:
                    last_update = update
            checkpoint(latest, args.algorithm, agent, task, metadata)
            report = {
                **task.metrics(),
                "algorithm": metadata["algorithm_label"],
                "seconds": time.perf_counter() - start,
                "optimizer_updates": agent.updates,
                "learner": last_update,
                "stop_reason": stop_reason,
                "task_signature": task.signature,
                "checkpoint": str(latest.resolve()),
            }
        atomic_json(directory / "training_summary.json", report)
    if args.eval_episodes:
        report["evaluation"] = evaluate(
            latest, args.eval_episodes, args.eval_cap, args.device, args.seed + 100
        )
        atomic_json(directory / "training_summary.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ppo", "btr"), default="btr")
    parser.add_argument(
        "--obs",
        choices=("vector", "pixels", "features", "avatar", "lidar"),
        default="vector",
    )
    parser.add_argument(
        "--actions",
        choices=["compact21", "platformer54", "sunshine33", "sunshine66"],
        default="compact21",
    )
    parser.add_argument("--level", type=Path)
    parser.add_argument("--variant", default="")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--transitions", type=int, default=1_000_000)
    parser.add_argument("--minutes", type=float, default=0)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--pixel-backend", choices=("native", "cuda", "cuda-reference"), default="native",
                        help="Pixel rasterizer backend when --obs pixels ('native' CPU, 'cuda' mrl_scene GPU, or 'cuda-reference' JSON GPU)")
    parser.add_argument("--avatar-visuals", action="store_true",
                        help="Draw Mario's facing-direction marker in rendered pixel frames (opt-in; off by default)")
    parser.add_argument("--sensor-range", type=float, default=20.0)
    parser.add_argument("--action-history", choices=("none", "zero", "requested"), default="none", help="Append the previous requested controls to vector observations; zero is a size-matched ablation")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--reward", type=json.loads)
    parser.add_argument("--start-fraction", type=float, default=0.5)
    parser.add_argument("--segment", type=int, default=600)
    parser.add_argument("--archive-interval", type=int, default=16)
    parser.add_argument("--grounded-progress", type=float, default=0.1)
    parser.add_argument("--death-penalty", type=float, default=1)
    parser.add_argument("--damage-penalty", type=float, default=1)
    parser.add_argument("--success-bonus", type=float, default=0)
    parser.add_argument("--ppo-rollout", type=int, default=128)
    parser.add_argument(
        "--recurrent",
        action="store_true",
        help="PPO with GRU memory and truncated sequence training",
    )
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--replay-size", type=int)
    parser.add_argument("--replay-max-mib", type=int, default=1024)
    parser.add_argument("--learning-starts", type=int, default=2048)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--replay-ratio", type=float, default=4)
    parser.add_argument("--epsilon-decay", type=int, default=300000)
    parser.add_argument("--quantiles", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=4096)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--gpu", action="store_true",
                        help="step the training environments on the GPU (tools/build.ps1 -Gpu); "
                             "pays off from thousands of --num-envs")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--eval-noisy-network", action="store_true", help="Frozen BTR weights with seeded NoisyNet/quantile resampling; no uniform exploration epsilon")
    parser.add_argument(
        "--visual-randomization",
        action="store_true",
        help="Seeded per-episode pixel appearance during training",
    )
    parser.add_argument(
        "--eval-randomized",
        action="store_true",
        help="Evaluate a pixel policy with seeded appearance shifts",
    )
    parser.add_argument(
        "--train-action-noise", type=float, default=0,
        help="Training probability of replacing a discrete action with a uniform label",
    )
    parser.add_argument("--eval-action-noise", type=float, default=0)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-cap", type=int, default=3000)
    args = parser.parse_args()
    if args.eval_noisy_network and not args.evaluate:
        parser.error("--eval-noisy-network requires --evaluate")
    if args.recurrent and args.algorithm != "ppo":
        parser.error("--recurrent selects the PPO control")
    if args.visual_randomization and args.obs != "pixels":
        parser.error("--visual-randomization requires --obs pixels")
    if args.pixel_backend in ("cuda", "cuda-reference") and args.obs != "pixels" and not args.evaluate:
        parser.error(f"--pixel-backend {args.pixel_backend} requires --obs pixels")
    if args.avatar_visuals and args.obs != "pixels" and not args.evaluate:
        parser.error("--avatar-visuals requires --obs pixels")
    if args.action_history != "none" and args.obs == "pixels" and not args.evaluate:
        parser.error("--action-history requires vector observations")
    if not np.isfinite(args.sensor_range) or not 0 < args.sensor_range <= 10000:
        parser.error("--sensor-range must be in (0,10000]")
    if not np.isfinite(args.eval_action_noise) or not 0 <= args.eval_action_noise <= 1:
        parser.error("--eval-action-noise must be in [0,1]")
    if not np.isfinite(args.train_action_noise) or not 0 <= args.train_action_noise <= 1:
        parser.error("--train-action-noise must be in [0,1]")
    for name in (
        "transitions",
        "num_envs",
        "size",
        "stack",
        "hidden",
        "batch_size",
        "segment",
        "archive_interval",
        "ppo_rollout",
        "sequence_length",
        "learning_starts",
        "n_step",
        "epsilon_decay",
        "quantiles",
        "log_every",
        "torch_threads",
        "eval_cap",
        "replay_max_mib",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_','-')} must be positive")
    if (
        args.eval_episodes < 0
        or args.minutes < 0
        or args.replay_ratio <= 0
        or not 0 < args.gamma <= 1
    ):
        parser.error("Invalid budget/discount/replay settings")
    if args.library:
        os.environ["MARIO_RL_LIBRARY"] = str(args.library.resolve())
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    if args.evaluate:
        print(
            json.dumps(
                evaluate(
                    args.evaluate,
                    args.eval_episodes or 16,
                    args.eval_cap,
                    args.device,
                    args.seed,
                    args.sample,
                    randomize=args.eval_randomized,
                    action_noise=args.eval_action_noise,
                    noisy_network=args.eval_noisy_network,
                )
            )
        )
    else:
        if args.run_dir is None:
            parser.error("--run-dir is required and must not exist")
        if args.transitions % args.num_envs:
            parser.error("Transitions must be divisible by num-envs")
        train(args)


if __name__ == "__main__":
    main()
