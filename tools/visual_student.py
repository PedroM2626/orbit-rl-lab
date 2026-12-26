"""Teach a network that sees only the picture of the game to play like one trained in the simulator.

The teacher (`dolphin_policies:SimulatorPolicy`) reads the memory of the game: positions, speeds, the camera, clocks. The
student gets the last pictures and nothing else. In the first round the teacher plays and the student learns
from it. From then on the student plays, from a random moment of each run, while the teacher says what it would
press in the place where the student has got to (DAgger, Ross et al. 2011; Chen et al. 2019, "Learning by cheating").
Nobody plays for it, and the game is only read and driven, never written.

    smg-rl/.venv/Scripts/python.exe tools/visual_student.py collect OUT --teacher NET --round 0 --runs 24
    .venv/Scripts/python.exe tools/visual_student.py train OUT --round 0
    smg-rl/.venv/Scripts/python.exe tools/visual_student.py collect OUT --teacher NET --round 1 --runs 24
    smg-rl/.venv/Scripts/python.exe tools/dolphin_robustness.py sweet-sweet visual_student:VisualPolicy:OUT/student_1.pt TEST --delays ...

The recordings show a commercial game: keep them out of the repository.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from dolphin_policies import Stick  # noqa: E402
from dolphin_telemetry import ground_axes  # noqa: E402

HEADINGS = 24  # directions on the screen, and one more for a released stick
STACK = 4
BUTTONS = ("jump", "crouch", "spin")


class Choices:
    """The actions of a teacher as they look on the screen: which buttons, and where the stick points in the picture.

    The table of the teacher has headings of the world, which a picture does not show.
    """

    def __init__(self, actions, held, air_crouch=True):
        actions, held = np.asarray(actions, np.float32), np.asarray(held, np.float32)
        if not np.array_equal(actions[:, :2], held[:, :2]):
            raise ValueError("The stick of an action must stay where it is while the action is held")
        pairs = np.concatenate([actions[:, 2:5], held[:, 2:5]], 1) > 0.5
        if not air_crouch:  # the teacher never crouches in the air: the same action without that button
            lifted = pairs.copy()
            lifted[:, [1, 4]] = False
        else:
            lifted = pairs
        self.pairs = np.unique(np.concatenate([pairs, lifted]), axis=0)
        find = lambda rows: np.array([int(np.flatnonzero((self.pairs == r).all(1))[0]) for r in rows])  # noqa: E731
        self.on_ground, self.in_air = find(pairs), find(lifted)
        self.stick = actions[:, :2]

    @property
    def size(self):
        return len(self.pairs) * (HEADINGS + 1)

    def target(self, chances, teacher_axes, state):
        """The chances of the teacher's actions as chances of (buttons, heading on the screen)."""
        out = np.zeros((len(self.pairs), HEADINGS + 1), np.float32)
        buttons = self.on_ground if state["grounded"] else self.in_air
        axes = ground_axes(state)
        for chance, pair, row in zip(chances, buttons, self.stick):
            length = math.hypot(*row)
            if length < 0.1 or axes is None:
                out[pair, HEADINGS] += chance
                continue
            world = row @ teacher_axes
            place = math.atan2(np.dot(axes[1], world), np.dot(axes[0], world)) / math.tau * HEADINGS
            low = math.floor(place)
            out[pair, low % HEADINGS] += chance * (1 - (place - low))
            out[pair, (low + 1) % HEADINGS] += chance * (place - low)
        return out.reshape(-1)


def reading(chances, choice=None):
    """The buttons and the angle on the screen of the likeliest choice, or of `choice`; no angle for a released stick.

    A heading between two directions is told as a share of both, so its neighbours give the angle back."""
    chances = np.asarray(chances, np.float64)
    pair, heading = divmod(int(chances.argmax() if choice is None else choice), HEADINGS + 1)
    if heading == HEADINGS:
        return pair, None
    row = chances.reshape(-1, HEADINGS + 1)[pair]
    before, here, after = row[(heading - 1) % HEADINGS], row[heading], row[(heading + 1) % HEADINGS]
    side = after / (here + after) if after > before else -before / (here + before)
    return pair, (heading + side) * math.tau / HEADINGS


class Keys:
    """Turn a choice of the student into the buttons of two controls. Only the picture decided it."""

    SCREEN = dict(gravity=(0., -1., 0.), camera=((1., 0., 0.),), grounded=True)

    def __init__(self, pairs, across=1.):
        self.pairs, self.stick = np.asarray(pairs, bool), Stick(across)

    def __call__(self, choice, held):
        pair, angle = choice
        keys = []
        if angle is not None:
            keys = self.stick(self.SCREEN, (math.cos(angle), 0., -math.sin(angle)))
        else:
            self.stick.error[:] = 0
        return keys + [k for k, on in zip(BUTTONS, self.pairs[pair][3 * held:3 * held + 3]) if on]


class Student(nn.Module):
    def __init__(self, size, choices, stack=STACK, width=512):
        super().__init__()
        self.shape = dict(size=size, choices=choices, stack=stack, width=width)
        self.see = nn.Sequential(
            nn.Conv2d(stack, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            wide = self.see(torch.zeros(1, stack, size, size)).shape[1]
        self.head = nn.Sequential(nn.Linear(wide, width), nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, choices))

    def forward(self, pictures):
        return self.head(self.see(pictures.float() / 255 - 0.5))


def save_student(path, model, pairs, across, **notes):
    torch.save(dict(model=model.state_dict(), shape=model.shape, pairs=torch.as_tensor(np.asarray(pairs)),
                    across=float(across), headings=HEADINGS, **notes), path)


class VisualPolicy:
    """Plays from pictures alone, for tools/dolphin_robustness.py. It never looks at the state that it is given.

    The argument is the file of a student; `@sampleN` after it draws the actions with seed N."""

    def __init__(self, argument):
        torch.set_num_threads(1)
        path, _, mode = str(argument).partition("@")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["headings"] != HEADINGS:
            raise ValueError("The student was trained with other headings")
        self.model = Student(**saved["shape"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.pairs, self.across, self.emulator = saved["pairs"].numpy(), saved["across"], None
        self.sample, self.seed = mode.startswith("sample"), int(mode[6:] or 0) if mode.startswith("sample") else 0
        self.reset()

    def reset(self):
        self.pictures, self.count = deque(maxlen=self.model.shape["stack"]), 0
        self.keys, self.choice = Keys(self.pairs, self.across), None
        self.random = torch.Generator().manual_seed(self.seed)

    def look(self, picture):
        """One picture for each decision, whoever plays."""
        if picture.ndim != 2 or picture.shape[0] != self.model.shape["size"]:
            raise ValueError(f"The student sees pictures of another size than {picture.shape}")
        self.pictures.append(np.array(picture))
        while len(self.pictures) < self.pictures.maxlen:
            self.pictures.append(np.array(picture))

    def decide(self):
        with torch.no_grad():
            logits = self.model(torch.as_tensor(np.stack(self.pictures))[None])[0]
        chances = logits.softmax(0)
        return reading(chances, torch.multinomial(chances, 1, generator=self.random) if self.sample else None)

    def __call__(self, _state=None):
        held = self.count % 2
        if not held:
            self.look(self.emulator.bridge.image())
            self.choice = self.decide()
        self.count += 1
        return self.keys(self.choice, held)


class Lesson:
    """A run in which the teacher says what it would press and either it or the student plays.

    `takeover` is the decision from which the student plays; None leaves the whole run to the teacher."""

    def __init__(self, teacher, student=None, takeover=None):
        self.teacher, self.student, self.takeover = teacher, student, takeover
        if teacher.repeat != 2:
            raise ValueError("Expected a teacher that decides every second control")
        self.choices = Choices(teacher.actions, teacher.held, teacher.air_crouch)
        if student is not None and not np.array_equal(student.pairs, self.choices.pairs):
            raise ValueError("The student learned from a teacher with other buttons")
        self.emulator, self.await_delivery = None, False
        self.logits = None
        teacher.model.register_forward_hook(lambda _m, _x, out: setattr(self, "logits", out[0][0].detach().clone()))

    def reset(self):
        self.teacher.reset()
        self.teacher.await_delivery = True
        if self.student is not None:
            self.student.reset()
        self.pictures, self.targets, self.by_student, self.decisions = [], [], [], 0

    @property
    def progress(self):
        return getattr(self.teacher, "progress", None)

    def __call__(self, state):
        from route_physics import tangent
        self.logits = None
        self.wanted = tuple(self.teacher(state))
        new = self.logits is not None
        plays = self.takeover is not None and self.decisions >= self.takeover + (0 if new else 1)
        if new:
            picture = np.array(self.emulator.bridge.image())
            if picture.ndim != 2:
                raise ValueError("Open the game with small grey pictures")
            axes = np.asarray(tangent(-np.asarray(state["gravity"])))
            chances = self.logits.softmax(0).numpy()
            self.pictures.append(picture)
            self.targets.append(self.choices.target(chances, axes, state))
            self.by_student.append(plays)
            self.decisions += 1
            if self.student is not None:
                self.student.look(picture)
                if plays:
                    self.student.choice = self.student.decide()
        if not plays:
            return self.wanted
        return self.student.keys(self.student.choice, 0 if new else 1)

    def delivered(self, _requested, actual):
        """The copy of the teacher follows what was pressed, not what it asked for."""
        self.teacher.delivered(self.wanted, actual)

    def save(self, path, **notes):
        with Path(path).open("xb") as out:
            np.savez_compressed(out, pictures=np.stack(self.pictures), targets=np.stack(self.targets).astype(np.float16),
                                by_student=np.array(self.by_student), pairs=self.choices.pairs,
                                across=self.teacher.across, notes=json.dumps(notes))


class SimulatorGame:
    """Our simulator in the place of Dolphin, with its own pictures and a camera that stays behind the character.

    It rehearses the whole cycle on the processor. A result in it says nothing about the pictures of the real game."""

    def __init__(self, teacher, across=1.):
        from mario_rl import BatchEnv
        options = json.loads((Path(teacher).parent / "training_args.json").read_text())
        self.env = BatchEnv(options["level"], variant=options["variant"], num_envs=1, seed=0)
        self.across, self.bridge = across, self

    def load_slot(self, _slot):
        self.env.reset(seed=0)
        self.steps, self.over, self.won = 0, False, False

    def image(self):
        return self.env.render(84, 84)[0, :, :, 0]

    def observe(self):
        seen = self.env.observations[0].astype(np.float64)
        facing, up = np.array(self.env.state(0)["facing"]), np.array([0., 1., 0.])  # gravity points down on this course
        return dict(stage="BeltConveyerExGalaxy", scenario=1, scene_frame=2 * (self.steps - 56), dead=self.over and not self.won,
                    complete=self.won, health=round(seen[13] * 3), max_health=3, grounded=bool(seen[12] > 0.5),
                    position=((seen[:3] * 50 - 0.45 * up) * 100).tolist(), velocity=(seen[3:6] * 20 / 0.6).tolist(),
                    gravity=(-up).tolist(), camera=[np.cross(facing, up).tolist()])

    def advance(self, keys):
        from dolphin_telemetry import world_direction
        from route_physics import tangent
        state = self.observe()
        way = np.asarray(tangent(np.array([0., 1., 0.]))) @ world_direction(state, keys, self.across if state["grounded"] else 1.)
        pressed = [k in keys for k in ("jump", "crouch", "spin")]
        self.env.step(np.array([[*way, *pressed]], np.float32))
        self.steps += 1
        self.over = bool(self.env.terminated[0] or self.env.truncated[0])
        self.won = self.over and bool(self.env.state(0)["success"])

    def close(self):
        self.env.close()


def open_game(game, course, folder, index, teacher, across=1.):
    import dolphin_robustness
    if game == "dolphin":
        return dolphin_robustness.open_dolphin(course, folder, index)
    if course != "sweet-sweet":
        raise ValueError("The rehearsal knows only Sweet Sweet")
    dolphin_robustness.observe = lambda emulator: emulator.observe()
    return SimulatorGame(teacher, across), 0, "BeltConveyerExGalaxy"


def plan(runs, rnd, seed, last, forbidden, length):
    """Delay, button errors and takeover of each run. A delay of a final test never enters the lessons."""
    rng = random.Random(1000 * seed + rnd)
    free = [d for d in range(last + 1) if d not in set(forbidden)]
    out = []
    for i, delay in enumerate(rng.sample(free, runs)):
        # A quarter of the student's runs are its own from the start; the others begin anywhere on the course, or it
        # would only ever practise the first metres.
        takeover = None if rnd == 0 else 0 if i % 4 == 0 else rng.randrange(length)
        # The teacher alone would show only its own clean line, so some of its runs carry button errors.
        out.append(dict(delay=delay, noise=0.02 if rnd == 0 and i % 2 else 0., seed=i, takeover=takeover))
    return out


def play_lessons(job):
    """Open one game and play some runs in it."""
    from dolphin_policies import SimulatorPolicy
    from dolphin_robustness import trial
    folder, course, teacher, student, runs, index, limit, game = job
    time.sleep(index * 1.5 * (game == "dolphin"))
    policy, pupil = SimulatorPolicy(teacher), VisualPolicy(student) if student else None
    emulator, slot, stage = open_game(game, course, Path(folder) / f"game{index}", index, teacher, policy.across)
    rows = []
    try:
        lesson = Lesson(policy, pupil)
        for run in runs:
            lesson.takeover = run["takeover"]
            row = trial(emulator, slot, stage, lesson, run["delay"], run["noise"], run["seed"], limit)
            row.update(takeover=run["takeover"], teacher=str(teacher), student=str(student))
            lesson.save(Path(folder) / f"run_d{run['delay']}.npz", **row)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        emulator.close()
    return rows


def collect(args):
    from concurrent.futures import ProcessPoolExecutor
    folder = args.out / f"round_{args.round}"
    folder.mkdir(parents=True, exist_ok=False)
    student = args.out / f"student_{args.round - 1}.pt" if args.round else None
    if student and not student.exists():
        raise SystemExit(f"train round {args.round - 1} first: {student} is missing")
    runs = plan(args.runs, args.round, args.seed, args.last_delay, args.forbid, args.length)
    jobs = [(str(folder), args.course, str(args.teacher), str(student) if student else None, runs[i::args.workers], i,
             args.limit, args.game) for i in range(min(args.workers, len(runs)))]
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = [row for part in pool.map(play_lessons, jobs) for row in part]
    (folder / "result.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"round {args.round}: {sum(r['complete'] for r in rows)}/{len(rows)} runs finished")


def judge_runs(job):
    from dolphin_robustness import trial
    folder, course, teacher, student, delays, index, limit, game = job
    time.sleep(index * 1.5 * (game == "dolphin"))
    pupil = VisualPolicy(student)
    emulator, slot, stage = open_game(game, course, Path(folder) / f"game{index}", index, teacher, pupil.across)
    try:
        return [trial(emulator, slot, stage, pupil, delay, 0., 0, limit) for delay in delays]
    finally:
        emulator.close()


def evaluate(args):
    """The student alone: it sees pictures, and the memory of the game only tells whether it finished."""
    from concurrent.futures import ProcessPoolExecutor
    from dolphin_robustness import wilson
    folder = args.out / args.name
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(str(folder), args.course, str(args.teacher), str(args.student), args.delays[i::args.workers], i, args.limit,
             args.game) for i in range(min(args.workers, len(args.delays)))]
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = [row for part in pool.map(judge_runs, jobs) for row in part]
    wins = sum(r["complete"] for r in rows)
    (folder / "result.json").write_text(json.dumps(dict(student=str(args.student), game=args.game, completed=wins,
                                                        trials=len(rows), completion_95ci=wilson(wins, len(rows)),
                                                        rows=rows), indent=1), encoding="utf-8")
    print(f"{args.student.name}: {wins}/{len(rows)} finished in {args.game}, decisions "
          f"{sorted(r['decisions'] // 2 for r in rows)}")


class Lessons:
    """All recorded runs, with some of them kept apart to judge the student."""

    def __init__(self, files, device, stack=STACK, every=10):
        pictures, targets, starts, kept, at = [], [], [], [], 0
        self.pairs = self.across = None
        for number, file in enumerate(files):
            with np.load(file) as run:
                if self.pairs is not None and not np.array_equal(self.pairs, run["pairs"]):
                    raise ValueError("The runs come from teachers with other buttons")
                self.pairs, self.across = run["pairs"], float(run["across"])
                pictures.append(run["pictures"]), targets.append(run["targets"])
                count = len(run["pictures"])
            starts.append(np.full(count, at)), kept.append(np.full(count, number % every == every - 1))
            at += count
        self.pictures = torch.as_tensor(np.concatenate(pictures))  # stays in RAM: it may not fit on the card
        self.targets = torch.as_tensor(np.concatenate(targets))
        self.starts, kept = torch.as_tensor(np.concatenate(starts)), torch.as_tensor(np.concatenate(kept))
        self.learn, self.judge = (~kept).nonzero()[:, 0], kept.nonzero()[:, 0]
        self.device, self.back = device, torch.arange(stack - 1, -1, -1)

    def batch(self, index):
        """The pictures up to each decision; the first of a run stands for those before it, as when it plays."""
        rows = torch.maximum(index[:, None] - self.back, self.starts[index][:, None])
        return self.pictures[rows].to(self.device), self.targets[index].to(self.device).float()


def shifted(pictures, most=4):
    """Move each stack by up to `most` pixels and change its light, so that it learns shapes and not single pixels."""
    n, size = len(pictures), pictures.shape[-1]
    wide = F.pad(pictures.float(), (most,) * 4, mode="replicate")
    move = torch.randint(0, 2 * most + 1, (2, n), device=pictures.device)
    rows = move[0][:, None] + torch.arange(size, device=pictures.device)
    columns = move[1][:, None] + torch.arange(size, device=pictures.device)
    each = torch.arange(n, device=pictures.device)[:, None, None]
    out = wide[each, :, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)
    light = 1 + 0.2 * (torch.rand(n, 1, 1, 1, device=pictures.device) - 0.5)
    return (out * light).clamp(0, 255)


@torch.no_grad()
def agreement(model, lessons, index, batch=512):
    """How often the student would choose the buttons of the teacher, a heading near its own, and its loss."""
    if not len(index):
        return {}
    model.eval()
    same, near, loss = 0, 0, 0.0
    for part in index.split(batch):
        x, y = lessons.batch(part)
        logits = model(x)
        loss += float(-(y * logits.log_softmax(1)).sum())
        mine, best = logits.argmax(1), y.argmax(1)
        same += int((mine // (HEADINGS + 1) == best // (HEADINGS + 1)).sum())
        a, b = mine % (HEADINGS + 1), best % (HEADINGS + 1)
        apart = (a - b).abs()
        apart = torch.minimum(apart, HEADINGS - apart)
        both, none = (a < HEADINGS) & (b < HEADINGS), (a == HEADINGS) & (b == HEADINGS)
        near += int(((both & (apart <= 1)) | none).sum())
    model.train()
    return dict(buttons=round(same / len(index), 4), heading=round(near / len(index), 4), loss=round(loss / len(index), 4))


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    files = sorted((f for r in range(args.round + 1) for f in (args.out / f"round_{r}").glob("run_*.npz")),
                   key=lambda f: (f.parent.name, f.name))
    if not files:
        raise SystemExit("no recorded runs")
    target = args.out / f"student_{args.round}.pt"
    if target.exists():
        raise SystemExit(f"{target} exists")
    lessons = Lessons(files, device)
    model = Student(lessons.pictures.shape[-1], lessons.targets.shape[1]).to(device)
    before = args.out / f"student_{args.round - 1}.pt"
    if args.round and before.exists():
        model.load_state_dict(torch.load(before, map_location=device, weights_only=True)["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, args.learning_rate / 20)
    print(json.dumps(dict(runs=len(files), pictures=len(lessons.pictures), kept_apart=len(lessons.judge))), flush=True)
    for update in range(1, args.updates + 1):
        x, y = lessons.batch(lessons.learn[torch.randint(len(lessons.learn), (args.batch,))])
        loss = -(y * model(shifted(x)).log_softmax(1)).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if update % args.report == 0 or update == args.updates:
            notes = dict(update=update, loss=round(float(loss), 4), kept_apart=agreement(model, lessons, lessons.judge))
            print(json.dumps(notes), flush=True)
    save_student(target, model.cpu(), lessons.pairs, lessons.across, round=args.round, runs=len(files), **notes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect", help="play runs in Dolphin and record pictures and what the teacher would do")
    e = commands.add_parser("evaluate", help="let the student play alone")
    for command in (c, e):
        command.add_argument("out", type=Path)
        command.add_argument("--teacher", type=Path, required=True)
        command.add_argument("--course", default="sweet-sweet", choices=["sweet-sweet", "twisty", "center"])
        command.add_argument("--game", default="dolphin", choices=["dolphin", "simulator"],
                             help="simulator: a rehearsal without the game")
        command.add_argument("--workers", type=int, default=3)
        command.add_argument("--limit", type=int, default=2400, help="most controls of a run")
    e.add_argument("--student", type=Path, required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--delays", type=int, nargs="+", required=True)
    c.add_argument("--round", type=int, required=True)
    c.add_argument("--runs", type=int, default=24)
    c.add_argument("--length", type=int, default=650, help="decisions of a usual run: the student takes over before")
    c.add_argument("--last-delay", type=int, default=760)
    c.add_argument("--forbid", type=int, nargs="*", default=[], help="delays of the final test")
    c.add_argument("--seed", type=int, default=0)
    t = commands.add_parser("train", help="learn from every round so far")
    t.add_argument("out", type=Path)
    t.add_argument("--round", type=int, required=True)
    t.add_argument("--updates", type=int, default=6000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--learning-rate", type=float, default=3e-4)
    t.add_argument("--report", type=int, default=500)
    t.add_argument("--device", default="cuda")
    t.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    dict(collect=collect, train=train, evaluate=evaluate)[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
