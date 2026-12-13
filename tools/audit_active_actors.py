"""Rebuild counts from private levels and exercise deterministic state restoration."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv


def audit(directory, controls, trace=None):
    groups = defaultdict(Counter)
    types = Counter()
    encountered = set()
    files = sorted(directory.glob("*.json"))
    if not files:
        raise ValueError("no private active imports")
    for path in files:
        level = json.loads(path.read_bytes())
        game = level["physics_profile"]
        if game == "galaxy":
            game += str(level["provenance"]["source_game"])
        result = groups[game]
        result["levels"] += 1
        result["boss_practice"] += sum(
            v["id"].startswith("practice_boss_") for v in level.get("variants", [])
        )
        result["clone_tracks"] += len(level.get("clones", []))
        enemies = level.get("enemies", [])
        result["placements"] += len(enemies)
        for enemy in enemies:
            ai = enemy.get("galaxy_ai") or enemy.get("actor_ai")
            if ai:
                types[ai["behavior"]] += 1
                result["reference_ai"] += 1
            elif enemy["kind"].startswith(("ds_", "sm64_", "sms_")):
                result["dedicated"] += 1
            else:
                raise ValueError(f"{path}: unclassified enemy {enemy['id']}")
        for variant in level.get("variants") or [{"id": ""}]:
            with BatchEnv(path, variant=variant["id"]) as env:
                env.reset(seed=17)
                move = np.zeros((1, env.action_dim), dtype=np.float32)
                for i in range(controls):
                    move[0, 2] = i == 2
                    env.step(move)
                    if not np.isfinite(env.observations).all():
                        raise ValueError(f"{path}: invalid observation")
                with env.snapshot() as snapshot:
                    env.step(move)
                    state = env.state()
                    if trace is not None:
                        key = f"{path.name}/{variant['id']}"
                        trace[key] = {
                            "pose": state["position"],
                            "enemies": state.get("enemy_positions", {}),
                            "modes": {
                                k: a["mode"]
                                for k, a in state.get("enemy_ai", {}).items()
                            },
                            "hp": state["health"],
                        }
                    encountered.update(
                        a["behavior"] for a in state.get("enemy_ai", {}).values()
                    )
                    env.restore(snapshot)
                    env.step(move)
                    if state != env.state():
                        raise ValueError(
                            f"{path}: divergent restore in {variant['id']}"
                        )
                result["variants"] += 1
        print(path.name, len(enemies), flush=True)
    return {
        "scope": "Local placements and short deterministic replay only. No original-game AI or mission equivalence implied.",
        "controls_before_restore": controls,
        "games": dict(groups),
        "reference_placements_by_behavior": types,
        "observed_behaviors": sorted(encountered),
    }


def visual_comparison(directory):
    """Compare the installed Windows/Linux CPU and CUDA builds on the same inputs."""
    import hashlib
    import tempfile
    from mario_rl.gpu import HostGpuBatchEnv, default_library
    from mario_rl.game_visuals import enable

    results = {}
    for filename, variant in [
        ("sm64ds_bombhei_map_play", "star_3"),
        ("sm64_bob_static", "actors_act_1"),
        ("sunshine_ricco0_main_play", "main"),
        ("luigis_purple_coins", ""),
        ("luigis_purple_coin_chaos", ""),
    ]:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.json"
            data = enable(json.loads((directory / (filename + ".json")).read_bytes()))
            path.write_text(json.dumps(data), encoding="utf-8")
            with BatchEnv(path, variant=variant, num_envs=2) as cpu, HostGpuBatchEnv(
                path, 2, variant=variant
            ) as gpu:
                cpu.reset(seed=17)
                gpu.reset(seed=17)
                errors = np.zeros(4)
                frames = []
                for i in range(90):
                    move = np.array(
                        [[0, 0, i == 42, 0, 0], [0.3, 0.6, i == 49, 0, 0]],
                        dtype=np.float32,
                    )
                    left = cpu.step(move)
                    right = gpu.step(move)
                    errors = np.maximum(
                        errors,
                        [
                            np.max(np.abs(a.astype(float) - b.astype(float)))
                            for a, b in zip(left[:4], right[:4])
                        ],
                    )
                    if i in (10, 40, 60, 89):
                        frames.append(
                            np.abs(
                                cpu.render(96, 80, 3).astype(float)
                                - gpu.render(96, 80, 3).astype(float)
                            )
                        )
                state = cpu.state()
                results[filename] = dict(
                    variant=state["variant"],
                    reference_actors=len(state.get("enemy_ai", {})),
                    max_obs_diff=errors[0],
                    max_reward_diff=errors[1],
                    max_terminated_diff=errors[2],
                    max_truncated_diff=errors[3],
                    max_rgb_diff=float(np.max(frames)),
                    mean_rgb_diff=float(np.mean(frames)),
                )
                print(filename, results[filename], flush=True)
    return dict(
        steps=90,
        batch_size=2,
        seed=17,
        render_steps=[11, 41, 61, 90],
        resolution=[96, 80],
        cpu_hash=hashlib.sha256(cpu.library_path.read_bytes()).hexdigest(),
        gpu_hash=hashlib.sha256(default_library().read_bytes()).hexdigest(),
        levels=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=Path, default=ROOT / "levels/active")
    parser.add_argument("--controls", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--trace",
        type=Path,
        help="Private endpoint data for cross-platform replay, save under runs/",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="Compare with private endpoints from another platform",
    )
    parser.add_argument(
        "--visual-comparison",
        action="store_true",
        help="Compare training frames on CPU and CUDA for all five profiles",
    )
    args = parser.parse_args()
    trace = {}
    report = audit(args.levels, args.controls, trace)
    if args.trace:
        args.trace.write_text(json.dumps(trace, sort_keys=True), encoding="utf-8")
    if args.compare:
        other = json.loads(args.compare.read_bytes())
        if other.keys() != trace.keys():
            raise ValueError("different variant sets")
        max_actor = max_player = 0.0
        mismatched = 0
        for key, state in trace.items():
            previous = other[key]
            if (
                state["modes"] != previous["modes"]
                or state["hp"] != previous["hp"]
                or state["enemies"].keys() != previous["enemies"].keys()
            ):
                mismatched += 1
            max_player = max(
                max_player,
                float(np.linalg.norm(np.subtract(state["pose"], previous["pose"]))),
            )
            for actor in state["enemies"].keys() & previous["enemies"].keys():
                max_actor = max(
                    max_actor,
                    float(
                        np.linalg.norm(
                            np.subtract(
                                state["enemies"][actor], previous["enemies"][actor]
                            )
                        )
                    ),
                )
        report["endpoint_comparison"] = {
            "max_actor_distance_m": max_actor,
            "max_player_distance_m": max_player,
            "mode_roster_or_health_mismatches": mismatched,
        }
    if args.visual_comparison:
        report["visual_comparison"] = visual_comparison(args.levels)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
