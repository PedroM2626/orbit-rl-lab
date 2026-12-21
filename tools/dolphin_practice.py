"""Tune a route policy by practising its sections in Dolphin.

Each section starts from several states the policy reached by itself, or from several
late starts for the first one. Candidates play it under random button errors. A cross-entropy update keeps the parameters that
reach the next section most often. Run with the smg-rl environment.
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # every thread reserves memory, and many emulators run at once
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from dolphin_policies import ClockTracker, DEFAULTS, Defender, SPREAD, Tracker  # noqa: E402
from dolphin_robustness import open_dolphin  # noqa: E402
from dolphin_telemetry import observe  # noqa: E402

NAMES = list(DEFAULTS)
CONTROLLERS = {"center": Defender, "ttc": ClockTracker}
HEADROOM = 24  # steps kept before a wait ends, so that a longer lead can still be tried


def play(emulator, policy, section, noise, seed, limit=12000, checkpoint=None, spread=0):
    """Play one section from the current state.

    Returns reached, fraction of the section, decisions, health at the end and at the start.
    `spread` is the longest extra wait at the start, so that the mechanisms are met at other phases.
    """
    rng = random.Random(seed)
    policy.emulator = emulator
    policy.reset(section)
    policy.delay = rng.randint(0, spread) if spread else 0
    falls, began = policy.falls, None
    sections = policy.sections
    first = sections[section]["start"]
    end = sections[section + 1]["start"] if section + 1 < len(sections) else len(policy.position) - 1
    held, previous, best, astray, stalled = 0, (), first, 0, 0
    for step in range(limit):
        state = observe(emulator)
        began = state.get("health") if began is None else began
        if state["complete"]:
            return True, 1.0, step, state.get("health"), began
        if state["dead"]:
            return False, (best - first) / (end - first), step, 0, began
        keys = tuple(policy(state))
        if policy.section > section:
            if checkpoint is None:
                return True, 1.0, step, state.get("health"), began
            if policy.remaining <= HEADROOM:
                emulator.release()
                emulator.save_state(checkpoint)
                return True, 1.0, step, state.get("health"), began
        stalled = 0 if policy.holding or policy.index > best else stalled + 1
        best = max(best, min(policy.index, end))
        # A fall in the DS clock ends on a lower floor instead of a lost life.
        astray = astray + 1 if policy.astray(state) else 0
        # In the DS clock he walks back after a fall. That is no success, but it leads to a checkpoint too.
        back = state["stage"] == "ttc"
        if (astray > 20 or stalled > 300 or back and policy.falls > falls) and not (back and checkpoint):
            return False, (best - first) / (end - first), step, state.get("health"), began
        if not policy.holding:
            if held == 0 and noise and rng.random() < noise:
                held = rng.randint(2, 6)
            if held:
                held -= 1
                keys = previous
        emulator.advance(keys)
        previous = keys
    return False, (best - first) / (end - first), limit, state.get("health"), began


def serve(course, model, output, index, jobs, results, spread=0):
    time.sleep(index * 2)
    policy = CONTROLLERS.get(course, Tracker)(model)
    emulator, loaded, opened, pending = None, None, 0, None
    while True:
        job = pending or jobs.get()
        if job is None:
            break
        pending = None
        key, section, params, state, noise, seed, checkpoint = job
        policy.sections[section]["params"] = dict(params)
        try:
            if emulator is None:
                folder = Path(output) / f"w{index}" / str(opened)
                folder.mkdir(parents=True, exist_ok=True)
                emulator, slot, _ = open_dolphin(course, folder, index)
                opened, loaded = opened + 1, None
            if isinstance(state, int):  # first section, entered this many decisions late
                emulator.load_slot(slot)
                for _ in range(state):
                    emulator.advance(())
            elif state == loaded:
                emulator.load_slot(9)
            else:
                emulator.load_state(Path(state))
                loaded = state
            results.put((key, play(emulator, policy, section, noise, seed, checkpoint=checkpoint,
                                    spread=0 if checkpoint else spread)))
        except Exception as error:  # An emulator can crash. Open another and repeat the trial.
            print(f"worker {index}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            if opened > 20:
                raise
            if emulator is not None:
                try:
                    emulator.close()
                except Exception:
                    pass
            emulator, pending = None, job
            opened += 1
    if emulator is not None:
        emulator.close()


class Pool:
    def __init__(self, course, model, output, workers, spread=0):
        context = mp.get_context("spawn")
        self.jobs, self.results = context.Queue(), context.Queue()
        self.processes = [context.Process(target=serve, args=(course, model, str(output), i, self.jobs, self.results, spread))
                          for i in range(workers)]
        for process in self.processes:
            process.start()

    def run(self, jobs):
        for job in jobs:
            self.jobs.put(job)
        out = {}
        while len(out) < len(jobs):
            try:
                key, value = self.results.get(timeout=600)
            except Exception:
                if not any(p.is_alive() for p in self.processes):
                    raise RuntimeError("All emulators stopped")
                raise
            out[key] = value
        return out

    def close(self):
        for _ in self.processes:
            self.jobs.put(None)
        for process in self.processes:
            process.join(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--starts", type=int, default=3, help="Different starting states per section")
    parser.add_argument("--seeds", type=int, default=6, help="Trials per candidate, one per start without errors")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--noise", type=float, default=0.003)
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--final", type=int, default=16, help="Error sequences used to compare the finalists")
    parser.add_argument("--first", type=int, default=0, help="First section to practise")
    parser.add_argument("--last", type=int, help="Last section to practise")
    parser.add_argument("--spread", type=int, default=0, help="Longest extra wait before a trial (DS clock)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = json.loads(args.model.read_text())
    rng = np.random.default_rng(1)
    pool = Pool(model["course"], copy.deepcopy(model), args.output.resolve(), args.workers, args.spread)
    spread = np.array([SPREAD[n] for n in NAMES])
    log = (args.output / "log.jsonl").open("a")
    shown = copy.deepcopy(model)  # starts are counted without the cut rows here
    rows = CONTROLLERS.get(model["course"], Tracker).reference(shown)

    def fine(result, section):
        """Reached the next section with the health of the reference, or without losing any."""
        following = min(section + 1, len(model["sections"]) - 1)
        needed = rows[shown["sections"][following]["start"]].get("health") if rows else None
        return bool(result[0]) and (needed is None or result[3] is None or result[3] >= min(needed, result[4]))

    try:
        def advance(section, states):
            """Reach the next section from states this policy produced under errors of its own."""
            params = dict(DEFAULTS, **model["sections"][section].get("params", {}))
            found = [(args.output / f"s{section + 1}_{k}.state").resolve() for k in range(args.starts)]
            # A failed attempt only says the policy is not certain, so try other errors.
            for attempt in range(12):
                missing = [k for k, path in enumerate(found) if not path.exists()]
                if not missing:
                    return [str(path) for path in found]
                out = pool.run([(k, section, params, states[k], args.noise if attempt or k else 0.,
                                 9000 + 100 * k + attempt, str(found[k])) for k in missing])
                for k in missing:
                    if attempt < 8 and found[k].exists() and not fine(out[k], section):
                        found[k].unlink()
            raise SystemExit(f"Section {section} was not cleared")

        states = [37 * k for k in range(args.starts)]
        for section in range(args.first):
            states = advance(section, states)
        last = len(model["sections"]) - 1 if args.last is None else args.last
        for section in range(args.first, last + 1):
            mean = np.array([dict(DEFAULTS, **model["sections"][section].get("params", {}))[n] for n in NAMES])
            wide = spread.copy()
            if section == 0:
                wide[NAMES.index("lead")] = 0  # Mario already stands still at the start
            best = (-1., None)
            # Sections that already work need no practice.
            person = dict(zip(NAMES, map(float, mean)))
            out = pool.run([(s, section, person, states[s % args.starts], args.noise if s >= args.starts else 0.,
                             40000 + s, None) for s in range(args.final)])
            rate = sum(fine(result, section) for result in out.values()) / args.final
            row = dict(section=section, before=rate, trials=args.final,
                       lost=[[s, round(result[1], 3)] for s, result in sorted(out.items()) if not fine(result, section)],
                       health=[result[3] for _, result in sorted(out.items())])
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
            if rate >= args.target:
                model["sections"][section].update(params=person, practice=rate)
                (args.output / "policy.json").write_text(json.dumps(model, indent=1))
                if section < last:
                    states = advance(section, states)
                continue
            for round_ in range(args.rounds):
                people = mean + wide * rng.standard_normal((args.population, len(NAMES)))
                people[0] = mean
                if best[1] is not None:
                    people[1] = best[1]
                jobs = []
                for i, person in enumerate(people):
                    for s in range(args.seeds):
                        # One trial per start has no errors. The rest are new every round.
                        jobs.append(((i, s), section, dict(zip(NAMES, map(float, person))), states[s % args.starts],
                                     args.noise if s >= args.starts else 0., 1000 * round_ + s, None))
                begin = time.time()
                out = pool.run(jobs)
                wins = np.array([[fine(out[i, s], section) for s in range(args.seeds)] for i in range(len(people))],
                                float)
                part = np.array([[out[i, s][1] for s in range(args.seeds)] for i in range(len(people))])
                health = np.array([[out[i, s][3] or 0 for s in range(args.seeds)] for i in range(len(people))], float)
                score = (wins.mean(1) + 0.5 * part.mean(1) + 0.25 * wins[:, :args.starts].mean(1)
                         + 0.1 * health.mean(1))
                order = np.argsort(-score)
                elite = people[order[:max(3, args.population // 4)]]
                mean = elite.mean(0)
                wide = np.maximum(0.6 * wide + 0.4 * elite.std(0), 0.15 * spread) * (wide > 0)
                best = (float(wins[order[0]].mean()), people[order[0]].copy())
                row = dict(section=section, round=round_, best=best[0], clean=float(wins[:, :args.starts].mean()),
                           all=float(wins.mean()), part=float(part.mean()), seconds=round(time.time() - begin),
                           params={n: round(float(v), 4) for n, v in zip(NAMES, best[1])})
                print(json.dumps(row), flush=True)
                print(json.dumps(row), file=log, flush=True)
                if wins.mean() >= args.target:
                    break
            # A few trials favour lucky candidates, so compare the finalists on new errors.
            finalists = [mean] + [people[i] for i in order[:2]]
            out = pool.run([((i, s), section, dict(zip(NAMES, map(float, person))), states[s % args.starts],
                             args.noise if s >= args.starts else 0., 50000 + s, None) for i, person in enumerate(finalists) for s in range(args.final)])
            rates = [sum(fine(out[i, s], section) for s in range(args.final)) / args.final
                     for i in range(len(finalists))]
            chosen = int(np.argmax(rates))
            row = dict(section=section, final=rates, trials=args.final)
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
            model["sections"][section]["params"] = {n: float(v) for n, v in zip(NAMES, finalists[chosen])}
            model["sections"][section]["practice"] = rates[chosen]
            (args.output / "policy.json").write_text(json.dumps(model, indent=1))
            if section < last:
                states = advance(section, states)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
