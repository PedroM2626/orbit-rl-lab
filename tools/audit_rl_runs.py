"""Read active RL logs and evaluate immutable copies of vector checkpoints.

Supports the VectorPolicy and vector IQN layouts of the current explore/BTR
examples. Inference reads only saved tensor weights; no training script is
imported or executed. Native success flags determine completion. Neither live
processes nor their checkpoint/level files are modified.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def latest_log(path):
    last = None
    rows = 0
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a writer may not have finished its final line
            if isinstance(row, dict):
                last = row
                rows += 1
    if last is None:
        raise ValueError(f"No complete log records in {path}")
    return {
        "path": str(Path(path).resolve()),
        "complete_records": rows,
        "latest": last,
        "interpretation": "archive successes and farthest discovery are not full-start policy success",
    }


def stable_bytes(path):
    path = Path(path)
    for _ in range(4):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (
            after.st_size,
            after.st_mtime_ns,
        ) and len(data) == after.st_size:
            return data
        time.sleep(0.05)
    raise RuntimeError("Checkpoint changed repeatedly during the snapshot; retry later")


def frozen_logits(saved, observation, kind, taus=None):
    """Exact mean-weight inference for two explicitly supported vector layouts."""
    import torch
    import torch.nn.functional as F

    m = saved["model"]
    x = ((observation - m["mean"]) / (m["var"] + 1e-8).sqrt()).clamp(-10, 10)
    if kind == "ppo":
        if saved.get("args", {}).get("obs", "vector") != "vector":
            raise ValueError("This audit adapter supports vector PPO only")
        for layer in (0, 2):
            x = torch.tanh(
                F.linear(x, m[f"body.{layer}.weight"], m[f"body.{layer}.bias"])
            )
        return F.linear(x, m["policy.weight"], m["policy.bias"])
    if kind != "btr" or taus is None:
        raise ValueError("IQN requires explicit quantiles")
    for layer in (0, 2):
        x = F.relu(F.linear(x, m[f"torso.{layer}.weight"], m[f"torso.{layer}.bias"]))
    phi = F.relu(
        F.linear(
            (taus[:, :, None] * m["freqs"]).cos(), m["embed.weight"], m["embed.bias"]
        )
    )
    x = x[:, None] * phi

    def head(prefix):
        h = F.relu(F.linear(x, m[f"{prefix}.0.weight_mu"], m[f"{prefix}.0.bias_mu"]))
        return F.linear(h, m[f"{prefix}.1.weight_mu"], m[f"{prefix}.1.bias_mu"])

    value, advantage = head("value"), head("advantage")
    return (value + advantage - advantage.mean(-1, keepdim=True)).mean(1)


def checkpoint_inputs(project, path):
    import torch

    payload = stable_bytes(path)
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    level = Path(saved["level"])
    if not level.is_absolute():
        level = Path(project) / level
    return payload, stable_bytes(level)


def evaluate(
    project,
    path,
    kind,
    directory,
    episodes,
    cap,
    seed,
    sampled=False,
    quantiles=32,
    inputs=None,
):
    import numpy as np
    import torch
    from mario_rl import BatchEnv
    from mario_rl.wrappers import action_table

    if min(episodes, cap, quantiles) < 1:
        raise ValueError("Use positive episode, cap and quantile counts")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    payload, level_bytes = inputs or checkpoint_inputs(project, path)
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if saved.get("obs_dim") != 64:
        raise ValueError("Checkpoint is not the native 64-value observation layout")
    frozen_level = directory / "level.json"
    frozen_level.write_bytes(level_bytes)
    (directory / "checkpoint.pt").write_bytes(payload)
    document = json.loads(level_bytes)
    variant = saved["variant"]
    selected = next(v for v in document["variants"] if v["id"] == variant)
    goal = np.array(
        next(
            c["position"]
            for c in document["collectibles"]
            if c["id"] == selected["goal_star"]
        )
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    table = action_table("compact21")
    with BatchEnv(frozen_level, variant=variant, num_envs=episodes, seed=seed) as env:
        library_hash = hashlib.sha256(env.library_path.read_bytes()).hexdigest()
        done = np.zeros(episodes, dtype=bool)
        wins = np.zeros(episodes, dtype=bool)
        length = np.zeros(episodes, dtype=int)
        best = np.linalg.norm(env.observations[:, :3] * 50 - goal, axis=1)
        with torch.inference_mode():
            for _ in range(cap):
                observation = torch.from_numpy(env.observations)
                taus = (
                    torch.rand(episodes, quantiles, generator=generator)
                    if kind == "btr"
                    else None
                )
                logits = frozen_logits(saved, observation, kind, taus)
                if kind == "ppo" and sampled:
                    actions = (
                        torch.multinomial(logits.softmax(-1), 1, generator=generator)
                        .squeeze(1)
                        .numpy()
                    )
                else:
                    actions = logits.argmax(-1).numpy()
                _, _, terminated, truncated, _ = env.step(table[actions])
                active = ~done
                length += active
                best[active] = np.minimum(
                    best[active],
                    np.linalg.norm(env.observations[active, :3] * 50 - goal, axis=1),
                )
                newly = active & (terminated | truncated)
                for i in np.flatnonzero(newly):
                    wins[i] = env.state(int(i))["success"]
                done |= newly
                if done.all():
                    break
    result = {
        "checkpoint": str(Path(path).resolve()),
        "algorithm": kind,
        "policy": (
            "sampled"
            if kind == "ppo" and sampled
            else "greedy mean IQN, seeded quantiles" if kind == "btr" else "greedy"
        ),
        "seed": seed,
        "episodes": episodes,
        "successes": int(wins.sum()),
        "success_rate": float(wins.mean()),
        "mean_steps": float(length.mean()),
        "external_caps": int((~done).sum()),
        "step_cap": cap,
        "mean_best_goal_distance_m": float(best.mean()),
        "closest_goal_distance_m": float(best.min()),
        "start": "full_spawn",
        "archive_starts_used": False,
        "checkpoint_transitions": saved.get("transitions"),
        "checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
        "evaluation_level_sha256": hashlib.sha256(level_bytes).hexdigest(),
        "historical_training_level_hash_available": False,
        "native_library_sha256": library_hash,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (directory / "evaluation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument(
        "--log", action="append", default=[], help="label=path, relative to project"
    )
    parser.add_argument("--ppo", type=Path)
    parser.add_argument("--btr", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--cap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.cap < 1:
        parser.error("Use positive episode and cap counts")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "logs": {},
        "evaluations": [],
        "ranking": "No causal algorithm ranking: active jobs differ in data budgets and configuration.",
    }
    for entry in args.log:
        label, path = entry.split("=", 1)
        path = Path(path)
        report["logs"][label] = latest_log(
            path if path.is_absolute() else args.project / path
        )
    if args.library:
        os.environ["MARIO_RL_LIBRARY"] = str(args.library.resolve())
    if args.ppo or args.btr:
        import torch

        torch.set_num_threads(1)
        if args.ppo:
            path = args.ppo if args.ppo.is_absolute() else args.project / args.ppo
            inputs = checkpoint_inputs(args.project, path)
            for sampled in (False, True):
                report["evaluations"].append(
                    evaluate(
                        args.project,
                        path,
                        "ppo",
                        args.output / ("ppo-sampled" if sampled else "ppo-greedy"),
                        args.episodes,
                        args.cap,
                        args.seed,
                        sampled,
                        inputs=inputs,
                    )
                )
        if args.btr:
            path = args.btr if args.btr.is_absolute() else args.project / args.btr
            report["evaluations"].append(
                evaluate(
                    args.project,
                    path,
                    "btr",
                    args.output / "btr-greedy",
                    args.episodes,
                    args.cap,
                    args.seed,
                )
            )
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
