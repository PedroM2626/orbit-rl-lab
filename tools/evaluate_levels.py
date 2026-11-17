"""Run a policy over many levels and write a results table (Markdown and JSON).

    python tools/evaluate_levels.py --levels "levels/sm64_*_original.json" --policy random --episodes 16
    python tools/evaluate_levels.py --levels "levels/*.json" --policy checkpoint --checkpoint runs/ppo.pt --markdown runs/table.md

Policies: `zero` (no input), `random` (uniform moves, a jump now and then), `forward` (walks forward and jumps
every second), `checkpoint` (a PPO checkpoint from `examples/train_ppo.py`, deterministic `tanh(mean)`)
and `distilled` (a neural imitation checkpoint). `--video-dir` records the first environment per level.
Per level and variant it reports success rate, coins, stars, deaths (episodes that ended without success) and
mean length. It measures a policy; it says nothing about whether the level is completable (use
`tools/search_route.py` for that) or equivalent to the original game.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402


class Policy:
    def __init__(self, name, episodes, seed=0, checkpoint=None):
        self.name, self.rng, self.step_count = name, np.random.default_rng(seed), 0
        self.model = None
        if name == "checkpoint":
            import torch

            sys.path.insert(0, str(ROOT / "examples"))
            from evaluate import load_checkpoint
            from train_ppo import ActorCritic

            data = load_checkpoint(checkpoint)
            args = data["args"]
            if data.get("backend", args.get("backend", "rust")) != "rust":
                raise ValueError(
                    "Level sweeps use Rust observations; evaluate SM64 checkpoints with examples/evaluate.py"
                )
            self.model = ActorCritic(
                int(data["obs_dim"]),
                int(data["action_dim"]),
                hidden=int(args.get("hidden", 128)),
                log_std_init=float(args.get("log_std_init", -0.5)),
            )
            self.model.load_checkpoint_state(data["model"])
            self.model.eval()
            self.torch = torch
        elif name == "distilled":
            import torch
            from evaluate_distilled import load_policy

            self.torch = torch
            torch.set_num_threads(1)
            self.model, self.table, self.checkpoint_metadata = load_policy(checkpoint)

    def act(self, observations):
        count = len(observations)
        self.step_count += 1
        if self.name == "zero":
            return np.zeros((count, 5), dtype=np.float32)
        if self.name == "forward":
            action = np.zeros((count, 5), dtype=np.float32)
            action[:, 1] = 1.0
            action[:, 2] = float(self.step_count % 30 < 4)
            return action
        if self.name == "random":
            action = self.rng.uniform(-1, 1, (count, 5)).astype(np.float32)
            action[:, 2] = (self.rng.random(count) < 0.08).astype(np.float32)
            action[:, 3] = (self.rng.random(count) < 0.02).astype(np.float32)
            action[:, 4] = (self.rng.random(count) < 0.03).astype(np.float32)
            return action
        with self.torch.inference_mode():
            if self.name == "distilled":
                return self.table[
                    self.model(self.torch.as_tensor(observations)).argmax(-1).numpy()
                ]
            tensor = self.model.normalize(self.torch.as_tensor(observations))
            return self.model.actor(tensor).tanh().numpy()


def evaluate(level, variant, policy_name, episodes, cap, seed, checkpoint, video=None):
    policy = Policy(policy_name, episodes, seed, checkpoint)
    if policy_name == "distilled" and policy.checkpoint_metadata.get(
        "temporal_features"
    ):
        document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
        selected = next(
            (
                v
                for v in document.get("variants", [])
                if v["id"] == (variant or document.get("default_variant"))
            ),
            {},
        )
        if (
            selected.get("max_steps", document.get("max_steps", 3600))
            != policy.checkpoint_metadata["max_steps"]
        ):
            raise ValueError("Checkpoint clock scale differs from this level/variant")
    with ExitStack() as stack:
        env = stack.enter_context(
            BatchEnv(level, variant=variant, num_envs=episodes, seed=seed)
        )
        writer = renderer = None
        if video:
            import imageio.v2 as imageio
            from mario_rl.pixels import PixelRenderer

            Path(video).parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(
                imageio.get_writer(
                    str(video), fps=15, codec="libx264", macro_block_size=1
                )
            )
            renderer = PixelRenderer(level, variant, size=(240, 320))
        env.reset(seed=seed)
        done = np.zeros(episodes, dtype=bool)
        lengths = np.zeros(episodes, dtype=int)
        returns = np.zeros(episodes)
        final = [None] * episodes
        for step in range(cap):
            observations, rewards, terminated, truncated, _ = env.step(
                policy.act(env.observations)
            )
            alive = ~done
            if writer and alive[0] and step % 2 == 0:
                writer.append_data(renderer.render(env.state()))
            returns[alive] += rewards[alive]
            lengths[alive] += 1
            newly = alive & (terminated | truncated)
            for index in np.flatnonzero(newly):
                final[index] = env.state(int(index))
            done |= newly
            if done.all():
                break
        for index in np.flatnonzero(~done):
            final[index] = env.state(int(index))
    states = final
    return {
        "level": Path(level).name,
        "variant": variant,
        "policy": policy_name,
        "episodes": episodes,
        "step_cap": cap,
        "success": float(np.mean([bool(s.get("success")) for s in states])),
        "mean_coins": float(
            np.mean(
                [
                    s.get("coins", 0)
                    + s.get("red_coins", 0)
                    + s.get("purple_coins", 0)
                    + s.get("blue_coins", 0)
                    for s in states
                ]
            )
        ),
        "mean_stars": float(np.mean([s.get("stars", 0) for s in states])),
        "ended_unsuccessfully": float(
            np.mean(
                [bool(s.get("terminated")) and not s.get("success") for s in states]
            )
        ),
        "mean_length": float(np.mean(lengths)),
        "mean_return": float(np.mean(returns)),
        "external_cap": float(np.mean(~done)),
    }


def table(rows):
    header = "| Level | Variant | Policy | Success | Coins | Stars | Ended badly | Length | Return |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [
        f"| {r['level']} | {r['variant'] or '(default)'} | {r['policy']} | {r['success']:.0%} | {r['mean_coins']:.1f} | {r['mean_stars']:.1f} | "
        f"{r['ended_unsuccessfully']:.0%} | {r['mean_length']:.0f} | {r['mean_return']:.2f} |"
        for r in rows
    ]
    return "\n".join([header, *lines])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--levels", required=True, help="glob of level files")
    parser.add_argument(
        "--policy",
        choices=["zero", "random", "forward", "checkpoint", "distilled"],
        default="random",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument(
        "--step-cap", type=int, default=1500, help="actions per episode (30 per second)"
    )
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="every variant instead of the default one",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument(
        "--video-dir",
        type=Path,
        help="Record environment zero with the native pixel renderer",
    )
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.step_cap < 1:
        parser.error("Episode and step counts must be positive")
    if args.policy in ("checkpoint", "distilled") and not args.checkpoint:
        parser.error("--checkpoint is required for the checkpoint policy")
    files = sorted(glob.glob(args.levels))
    if not files:
        parser.error(f"no level matches {args.levels}")
    rows = []
    for path in files:
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        variants = (
            [v["id"] for v in document.get("variants", [])]
            if args.all_variants
            else [document.get("default_variant", "")]
        )
        for variant in variants or [""]:
            try:
                video = (
                    args.video_dir / f"{Path(path).stem}-{variant or 'default'}.mp4"
                    if args.video_dir
                    else None
                )
                rows.append(
                    evaluate(
                        path,
                        variant,
                        args.policy,
                        args.episodes,
                        args.step_cap,
                        args.seed,
                        args.checkpoint,
                        video,
                    )
                )
            except Exception as exc:  # a level that cannot load is reported, not fatal
                rows.append(
                    {
                        "level": Path(path).name,
                        "variant": variant,
                        "policy": args.policy,
                        "error": str(exc),
                    }
                )
                print(f"{path} [{variant}]: {exc}", file=sys.stderr)
    good = [r for r in rows if "error" not in r]
    text = table(good)
    print(text)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text + "\n", encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
