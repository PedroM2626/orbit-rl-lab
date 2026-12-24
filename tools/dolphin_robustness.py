"""Score Dolphin policies under late starts and random button errors.

A policy that only repeats its demonstration finishes the undisturbed start and
fails here. Each trial reloads the entry state. Run with the smg-rl environment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # every thread reserves memory, and many emulators run at once

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from dolphin_telemetry import observe  # noqa: E402

NEUTRAL = ()


def open_dolphin(course, output, index, frame_skip=2, capture="gpu"):
    if course == "ttc":  # the DS game, which runs in DeSmuME with the environment of mario64ds-rl
        from ds_live import open_live
        return open_live(output / "game"), 8, "ttc"
    from compare_dolphin import COURSES, ROMS
    harness = ROOT / "local_assets/smg_rl"
    sys.path.insert(0, str(harness / "src"))
    from smg_rl.config import load_config
    from smg_rl.native import NativeDolphin

    config, slot, stage, *_ = COURSES[course]
    cfg = load_config(harness / "config" / config)
    game = cfg["game"]["id"]
    exe = next((ROOT / "local_assets/dolphin_bridge").glob("*/Dolphin.exe"))
    cfg["paths"].update(dolphin=str(exe), rom=str(ROOT / "roms" / ROMS[game]),
                        assets=str(harness / "data"), user=str(output / "template"), runs=str(output))
    cfg["parallel"].update(hidden=True, quiet_ui=True, frame_skip=frame_skip, graphics_backend="D3D",
                           startup_timeout=120, timeout=60, native_capture=capture, skip_present=True,
                           cpu_thread=False)
    cfg["variations"][0]["start_slot"] = slot
    # Opening many emulators at once can exceed the startup limit.
    for attempt in range(3):
        try:
            return NativeDolphin(cfg, index + 100 * attempt), slot, stage
        except (TimeoutError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(5 + 3 * index)


def load_policy(spec):
    """`module:factory:argument` builds a fresh policy for every trial."""
    module, factory, argument = spec.split(":", 2)
    return getattr(importlib.import_module(module), factory)(argument)


def trial(emulator, slot, stage, policy, delay, noise, seed, limit, stream=None, character="mario"):
    rng = random.Random(seed)
    emulator.load_slot(slot)
    if character != "mario":
        from dolphin_character import Character
        played = Character(emulator)
        number = played.use(character, observe(emulator)["actor"])
    for _ in range(delay):
        emulator.advance(NEUTRAL)
    policy.emulator = emulator  # for policies that read more than the telemetry
    policy.reset()
    if hasattr(policy, "delivered"):
        policy.await_delivery = True
    changed = 0
    held = 0
    previous = NEUTRAL
    from center_course import CenterCourse
    goal = CenterCourse() if stage == "KoopaBattleVs3Galaxy" else None
    for step in range(limit + 1):
        state = observe(emulator)
        if state["stage"] != stage or state["scenario"] != (4 if stage == "ttc" else 1):
            raise ValueError("Wrong mission")
        success = goal.update(state) if goal else state["complete"]
        if stream:
            fields = ("index", "section", "falls", "redecisions", "recoveries", "follows")
            place = {k: getattr(policy, k) for k in fields if hasattr(policy, k)}
            print(json.dumps(dict(keys=previous, course_complete=success, policy=place, **state)), file=stream)
        if success or state["complete"] or state["dead"] or step == limit:
            break
        keys = tuple(policy(state))
        requested = keys
        # A button error holds the previous buttons for two to six decisions.
        if held == 0 and noise and rng.random() < noise:
            held = rng.randint(2, 6)
        if held:
            held -= 1
            changed += tuple(sorted(keys)) != tuple(sorted(previous))
            keys = previous
        emulator.advance(keys)
        if hasattr(policy, "delivered"):
            policy.delivered(requested, keys)
        if keys != requested and hasattr(policy, "feedback"):
            policy.feedback(requested, keys)
        previous = keys
    if character != "mario" and not state["dead"] and played.current(number) != character:
        raise RuntimeError("the game changed the character back")
    return dict(delay=delay, noise=noise, seed=seed, character=character, decisions=step, errors=changed,
                falls=getattr(policy, "falls", None), assisted=getattr(policy, "assisted", 0),
                goal="course_before_bowser" if goal else "game_complete",
                complete=bool(success), game_complete=bool(state["complete"]), dead=bool(state["dead"]), health=state["health"],
                progress=getattr(policy, "progress", None), position=state["position"])


def worker(job):
    course, spec, trials, limit, output, index, character = job
    output = Path(output) / f"w{index}"
    output.mkdir(parents=True)
    time.sleep(index * 1.5)
    emulator, slot, stage = open_dolphin(course, output, index)
    rows = []
    try:
        for delay, noise, seed in trials:
            policy = load_policy(spec)
            name = f"d{delay}_n{noise}_s{seed}.jsonl"
            with (output / name).open("w") as stream:
                row = trial(emulator, slot, stage, policy, delay, noise, seed, limit, stream, character)
            row["trace"] = f"w{index}/{name}"
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        emulator.close()
    return rows


def wilson(successes, count, z=1.96):
    if not count:
        return [0.0, 1.0]
    p = successes / count
    centre = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return [round(max(0., centre - half), 4), round(min(1., centre + half), 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=["center", "sweet-sweet", "ttc", "twisty"])
    parser.add_argument("policy", help="module:factory:argument")
    parser.add_argument("output", type=Path)
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 5, 8, 13, 21])
    parser.add_argument("--noise", type=float, nargs="+", default=[0.])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=18000)
    parser.add_argument("--character", choices=["mario", "luigi"], default="mario",
                        help="luigi: his constants, written in the temporary emulator (tools/dolphin_character.py)")
    args = parser.parse_args()
    if args.course == "ttc" and args.character != "mario":
        parser.error("--character is for the Galaxy courses")
    args.output.mkdir(parents=True, exist_ok=False)
    trials = list(itertools.product(args.delays, args.noise, args.seeds))
    jobs = [(args.course, args.policy, trials[i::args.workers], args.limit, str(args.output.resolve()), i, args.character)
            for i in range(min(args.workers, len(trials)))]
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = [row for part in pool.map(worker, jobs) for row in part]
    wins = sum(r["complete"] for r in rows)
    result = dict(course=args.course, policy=args.policy, character=args.character, trials=len(rows), completed=wins,
                  completion_95ci=wilson(wins, len(rows)), rows=rows)
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print(f"{args.course}: {wins}/{len(rows)} completed")


if __name__ == "__main__":
    main()
