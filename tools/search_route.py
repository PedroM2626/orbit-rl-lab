"""Search for a way to the goal star with a genetic algorithm over open-loop action sequences.

    python tools/search_route.py --level levels/tutorial.json --variant segment_landing --generations 40
    python tools/search_route.py --level levels/sm64_rainbow_ride_original.json --variant star_05 --population 1024 --save runs/rr5.json

Every candidate is a sequence of macro actions (one of the 21 actions of `compact21`, held for `--hold` simulator
actions) played in the native simulator from the level's start. The fitness is the closest the character gets to the
goal star (3D distance), with a large bonus for actually collecting it (`success`). A run that **finds** a
sequence proves the goal is reachable with the framework's physics, and the saved sequence replays it. A run
that does not find one proves nothing: the search is simple, blind to the level's structure and can stall at
the foot of a wall. Use more generations, a larger population, a different seed, or a start anchor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402


def goal_position(level, variant):
    document = json.loads(Path(level).read_text(encoding="utf-8-sig"))
    variants = {v["id"]: v for v in document.get("variants", [])}
    star = (
        variants.get(variant) or variants.get(document.get("default_variant", "")) or {}
    ).get("goal_star")
    items = {c["id"]: c for c in document.get("collectibles", [])}
    if star in items:
        return np.array(items[star]["position"], dtype=np.float32), star
    for goal in document.get("goals", []):
        if goal.get("star_id") in items:
            return (
                np.array(items[goal["star_id"]]["position"], dtype=np.float32),
                goal["star_id"],
            )
    raise ValueError("the level has no goal star; pass a variant with goal_star")


def random_genomes(rng, count, length, actions):
    """Runs of repeated actions, so that random sequences actually walk somewhere."""
    genomes = np.empty((count, length), dtype=np.int16)
    for row in genomes:
        position = 0
        while position < length:
            run = int(rng.integers(2, 9))
            row[position : position + run] = rng.integers(0, actions)
            position += run
    return genomes


def run_generation(
    env, table, genomes, hold, goal, cap, returns=None, peaks=None, snapshot=None
):
    count, length = genomes.shape
    if snapshot is None:
        env.reset(seed=0)
    else:
        env.restore(snapshot)
    done = np.zeros(count, dtype=bool)
    best = np.full(count, np.inf, dtype=np.float32)
    first_best = np.zeros(count, dtype=np.int32)
    success = np.zeros(count, dtype=bool)
    steps = 0
    for macro in range(length):
        action = table[genomes[:, macro]]
        for _ in range(hold):
            observations, rewards, terminated, truncated, _ = env.step(action)
            steps += 1
            if returns is not None:
                returns += np.where(done, 0.0, rewards)
                if peaks is not None:
                    np.maximum(peaks, returns, out=peaks)
            distance = np.linalg.norm(observations[:, 0:3] * 50.0 - goal, axis=1)
            improved = (distance < best) & ~done
            best[improved] = distance[improved]
            first_best[improved] = steps
            newly = (terminated | truncated) & ~done
            for index in np.flatnonzero(newly):
                if env.state(int(index)).get("success"):
                    success[index] = True
            done |= newly
            if steps >= cap or done.all():
                return best, first_best, success
    return best, first_best, success


def search(
    level,
    variant="",
    generations=40,
    population=256,
    macros=150,
    hold=6,
    elite=0.1,
    mutation=0.06,
    seed=0,
    log=print,
    fitness="distance",
    preset="compact21",
):
    if (
        min(generations, hold) < 1
        or min(population, macros) < 2
        or not 0 < elite <= 1
        or not 0 <= mutation <= 1
    ):
        raise ValueError("Invalid search dimensions/rates")
    goal, star = goal_position(level, variant)
    table = action_table(preset)
    rng = np.random.default_rng(seed)
    genomes = random_genomes(rng, population, macros, len(table))
    result = {
        "level": str(level),
        "variant": variant,
        "goal": star,
        "found": False,
        "best_distance": None,
        "generation": None,
        "actions": None,
    }
    with BatchEnv(level, variant=variant, num_envs=population, seed=seed) as env:
        for generation in range(generations):
            returns = np.zeros(population, dtype=np.float64)
            peaks = np.full(population, -np.inf)
            best, first, success = run_generation(
                env,
                table,
                genomes,
                hold,
                goal,
                cap=macros * hold,
                returns=returns,
                peaks=peaks,
            )
            if (
                fitness == "return"
            ):  # the highest shaped return reached (route progress, waypoints, coins, star): progress counts even if the run then dies
                score = peaks + 1000.0 * success - 0.001 * first
            else:
                score = -best + 1000.0 * success - 0.001 * first
            fitness_values = score
            order = np.argsort(-fitness_values)
            if best.min() < (result["best_distance"] or np.inf):
                result["best_distance"] = float(best.min())
            log(
                f"generation {generation:3d}: closest {best.min():7.2f} m, best return {peaks.max():7.2f}, found {int(success.sum())}"
            )
            if success.any():
                winner = int(
                    np.flatnonzero(success)[np.argmax(fitness_values[success])]
                )
                end = int(env.state(winner)["steps"])
                result.update(
                    found=True,
                    generation=generation,
                    hold=hold,
                    actions=[int(a) for a in genomes[winner]],
                    steps=end,
                    preset=preset,
                    simulation_seed=winner,
                )
                return result
            keep = max(2, int(population * elite))
            parents = genomes[order[:keep]]
            children = np.empty_like(genomes)
            children[:keep] = parents
            for i in range(keep, population):
                a, b = parents[rng.integers(keep)], parents[rng.integers(keep)]
                cut = int(rng.integers(1, macros))
                child = np.concatenate([a[:cut], b[cut:]])
                flips = rng.random(macros) < mutation
                child[flips] = rng.integers(0, len(table), flips.sum())
                if rng.random() < 0.3:  # re-roll a whole stretch
                    start = int(rng.integers(0, macros - 8))
                    child[start : start + 8] = rng.integers(0, len(table))
                children[i] = child
            genomes = children
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--population", type=int, default=256)
    parser.add_argument(
        "--macros", type=int, default=150, help="macro actions per candidate"
    )
    parser.add_argument(
        "--hold", type=int, default=6, help="simulator actions per macro action"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--actions",
        choices=["compact21", "platformer54", "sunshine33", "sunshine66"],
        default="compact21",
    )
    parser.add_argument(
        "--fitness",
        choices=["distance", "return"],
        default="distance",
        help="distance to the goal star, or the level's shaped return (use it with a route reward)",
    )
    parser.add_argument(
        "--segment",
        type=int,
        default=0,
        help="staged search: macro actions searched per stage (0 = the plain search)",
    )
    parser.add_argument(
        "--save", type=Path, help="write the result (and the winning sequence) as JSON"
    )
    parser.add_argument(
        "--prefix-sequence",
        type=Path,
        help="Staged search: reuse a verified, nonterminal prefix",
    )
    parser.add_argument("--prefix-macros", type=int, default=0)
    parser.add_argument(
        "--require-grounded",
        action="store_true",
        help="Staged search: accept only alive, grounded segment endpoints and keep their settling actions",
    )
    parser.add_argument("--max-stages", type=int, default=60)
    parser.add_argument(
        "--settle",
        type=int,
        default=8,
        help="Idle macro actions used to test a staged landing",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Staged extensions without improved return before stopping",
    )
    args = parser.parse_args(argv)
    if args.segment:
        prefix = None
        if args.prefix_sequence:
            saved = json.loads(args.prefix_sequence.read_text())
            if saved["hold"] != args.hold or saved["preset"] != args.actions:
                parser.error("Prefix control layout differs")
            candidates = saved.get("actions") or saved.get("prefix") or []
            if not 0 < args.prefix_macros <= len(candidates):
                parser.error("Prefix exceeds the saved sequence")
            prefix = candidates[: args.prefix_macros]
        result = search_staged(
            args.level,
            args.variant,
            args.segment,
            args.generations,
            args.population,
            args.hold,
            seed=args.seed,
            initial_prefix=prefix,
            require_grounded=args.require_grounded,
            max_stages=args.max_stages,
            preset=args.actions,
            settle=args.settle,
            patience=args.patience,
        )
    else:
        result = search(
            args.level,
            args.variant,
            args.generations,
            args.population,
            args.macros,
            args.hold,
            seed=args.seed,
            fitness=args.fitness,
            preset=args.actions,
        )
    print(
        "FOUND" if result["found"] else "not found",
        f"(closest {result['best_distance']:.2f} m)",
    )
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0 if result["found"] else 1


def search_staged(
    level,
    variant="",
    segment=30,
    generations=8,
    population=512,
    hold=6,
    max_stages=60,
    elite=0.1,
    mutation=0.1,
    seed=0,
    log=print,
    patience=3,
    settle=8,
    initial_prefix=None,
    require_grounded=False,
    preset="compact21",
):
    """Search the route piece by piece: the best prefix found so far is fixed and only the next `segment` macro
    actions are searched, so progress made earlier is never lost (the simulator is deterministic, so the prefix
    is restored from an exact native checkpoint for every candidate). Fitness is the return at the end of the segment (alive and
    progressing beats dead), so use a level with a route reward."""
    goal, star = goal_position(level, variant)
    table = action_table(preset)
    rng = np.random.default_rng(seed)
    prefix = np.asarray(
        [] if initial_prefix is None else initial_prefix, dtype=np.int16
    )
    if (
        segment < 2
        or generations < 1
        or population < 2
        or hold < 1
        or max_stages < 1
        or settle < 0
        or patience < 1
        or not 0 < elite <= 1
        or not 0 <= mutation <= 1
        or (len(prefix) and (prefix.min() < 0 or prefix.max() >= len(table)))
    ):
        raise ValueError("Invalid search dimensions/prefix")
    result = {
        "level": str(level),
        "variant": variant,
        "goal": star,
        "found": False,
        "best_distance": None,
        "stages": 0,
        "actions": None,
        "hold": hold,
        "preset": preset,
        "simulation_seed": 0,
    }
    best_return, stalled = -np.inf, 0
    with BatchEnv(
        level, variant=variant, num_envs=population, seed=seed
    ) as env, BatchEnv(level, variant=variant, seed=seed) as source:
        for stage in range(max_stages):
            source.reset(seed=0)
            prefix_return = 0.0
            for macro in prefix:
                for _ in range(hold):
                    _, reward, terminated, truncated, _ = source.step(
                        table[macro][None, :]
                    )
                    prefix_return += float(reward[0])
                    if terminated[0] or truncated[0]:
                        raise ValueError(
                            "Staged prefix ends the episode before the next search segment"
                        )
            saved = source.snapshot()
            genomes = random_genomes(rng, population, segment, len(table))
            stage_best, stage_best_genome = -np.inf, None
            for generation in range(generations):
                # `settle` idle macro actions after the segment: a candidate that is doomed (mid-air over a gap) dies in them
                full = np.concatenate(
                    [genomes, np.zeros((population, settle), dtype=np.int16)], axis=1
                )
                returns = np.full(population, prefix_return, dtype=np.float64)
                peaks = np.full(population, -np.inf)
                best, first, success = run_generation(
                    env,
                    table,
                    full,
                    hold,
                    goal,
                    cap=full.shape[1] * hold,
                    returns=returns,
                    peaks=peaks,
                    snapshot=saved,
                )
                score = returns + 1000.0 * success - 0.0001 * first
                if require_grounded:
                    eligible = (
                        ~(env.terminated | env.truncated)
                        & (env.observations[:, 12] > 0.5)
                    ) | success
                    score = np.where(eligible, score, -np.inf)
                order = np.argsort(-score)
                if score[order[0]] > stage_best:
                    stage_best, stage_best_genome = (
                        float(score[order[0]]),
                        (full if require_grounded else genomes)[order[0]].copy(),
                    )
                result["best_distance"] = float(
                    min(result["best_distance"] or np.inf, best.min())
                )
                if success.any():
                    winner = int(np.flatnonzero(success)[np.argmax(score[success])])
                    result.update(
                        found=True,
                        stages=stage + 1,
                        hold=hold,
                        actions=[
                            int(a) for a in np.concatenate([prefix, full[winner]])
                        ],
                        steps=int(env.state(winner)["steps"]),
                        preset=preset,
                    )
                    saved.close()
                    return result
                keep = max(2, int(population * elite))
                parents = genomes[order[:keep]]
                children = np.empty_like(genomes)
                children[:keep] = parents
                for i in range(keep, population):
                    a, b = parents[rng.integers(keep)], parents[rng.integers(keep)]
                    cut = int(rng.integers(1, segment))
                    child = np.concatenate([a[:cut], b[cut:]])
                    flips = rng.random(segment) < mutation
                    child[flips] = rng.integers(0, len(table), flips.sum())
                    children[i] = child
                genomes = children
            saved.close()
            if stage_best_genome is None:
                result["stop_reason"] = (
                    "no_surviving_grounded_extension"
                    if require_grounded
                    else "no_extension"
                )
                break
            prefix = np.concatenate([prefix, stage_best_genome])
            log(
                f"stage {stage:3d}: prefix {len(prefix)} macros ({len(prefix) * hold / 30:.0f} s), return {stage_best:7.3f}, closest {result['best_distance']:.1f} m"
            )
            stalled = 0 if stage_best > best_return + 1e-3 else stalled + 1
            best_return = max(best_return, stage_best)
            if stalled >= patience:
                break
    result["stages"] = stage + 1
    result["prefix"] = [int(a) for a in prefix]
    return result


if __name__ == "__main__":
    raise SystemExit(main())
