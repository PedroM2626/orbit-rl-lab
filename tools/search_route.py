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
    star = (variants.get(variant) or variants.get(document.get("default_variant", "")) or {}).get("goal_star")
    items = {c["id"]: c for c in document.get("collectibles", [])}
    if star in items:
        return np.array(items[star]["position"], dtype=np.float32), star
    for goal in document.get("goals", []):
        if goal.get("star_id") in items:
            return np.array(items[goal["star_id"]]["position"], dtype=np.float32), goal["star_id"]
    raise ValueError("the level has no goal star; pass a variant with goal_star")


def random_genomes(rng, count, length, actions):
    """Runs of repeated actions, so that random sequences actually walk somewhere."""
    genomes = np.empty((count, length), dtype=np.int16)
    for row in genomes:
        position = 0
        while position < length:
            run = int(rng.integers(2, 9))
            row[position:position + run] = rng.integers(0, actions)
            position += run
    return genomes


def run_generation(env, table, genomes, hold, goal, cap):
    count, length = genomes.shape
    env.reset(seed=0)
    done = np.zeros(count, dtype=bool)
    best = np.full(count, np.inf, dtype=np.float32)
    first_best = np.zeros(count, dtype=np.int32)
    success = np.zeros(count, dtype=bool)
    steps = 0
    for macro in range(length):
        action = table[genomes[:, macro]]
        for _ in range(hold):
            observations, _, terminated, truncated, _ = env.step(action)
            steps += 1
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


def search(level, variant="", generations=40, population=256, macros=150, hold=6, elite=0.1, mutation=0.06, seed=0, log=print):
    goal, star = goal_position(level, variant)
    table = action_table("compact21")
    rng = np.random.default_rng(seed)
    genomes = random_genomes(rng, population, macros, len(table))
    result = {"level": str(level), "variant": variant, "goal": star, "found": False, "best_distance": None, "generation": None, "actions": None}
    with BatchEnv(level, variant=variant, num_envs=population, seed=seed) as env:
        for generation in range(generations):
            best, first, success = run_generation(env, table, genomes, hold, goal, cap=macros * hold)
            fitness = -best - 1000.0 * success - 0.001 * first
            order = np.argsort(-fitness)
            if best.min() < (result["best_distance"] or np.inf):
                result["best_distance"] = float(best.min())
            log(f"generation {generation:3d}: closest {best.min():7.2f} m, found {int(success.sum())}")
            if success.any():
                winner = int(np.flatnonzero(success)[np.argmax(fitness[success])])
                end = int(first[winner])
                result.update(found=True, generation=generation, hold=hold,
                              actions=[int(a) for a in genomes[winner]], steps=end, preset="compact21")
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
                    child[start:start + 8] = rng.integers(0, len(table))
                children[i] = child
            genomes = children
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--population", type=int, default=256)
    parser.add_argument("--macros", type=int, default=150, help="macro actions per candidate")
    parser.add_argument("--hold", type=int, default=6, help="simulator actions per macro action")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path, help="write the result (and the winning sequence) as JSON")
    args = parser.parse_args(argv)
    result = search(args.level, args.variant, args.generations, args.population, args.macros, args.hold, seed=args.seed)
    print("FOUND" if result["found"] else "not found", f"(closest {result['best_distance']:.2f} m)")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0 if result["found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
