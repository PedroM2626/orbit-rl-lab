import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / part) for part in ("tools", "python", "examples")]

import visual_student as visual  # noqa: E402

ACTIONS = np.array([[0, 0, 0, 0, 0], [0, -1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 1]], np.float32)
HELD = ACTIONS * [1, 1, 0, 1, 0]


def state(camera=0.0, grounded=True):
    return dict(gravity=(0., -1., 0.), grounded=grounded, camera=((math.cos(camera), 0., math.sin(camera)),))


def axes():
    from route_physics import tangent
    return np.asarray(tangent(np.array([0., 1., 0.])))


def one(index):
    chances = np.zeros(len(ACTIONS), np.float32)
    chances[index] = 1
    return chances


@pytest.mark.parametrize("camera", [0.0, 0.3, 1.9, -2.5])
@pytest.mark.parametrize("action", range(5))
def test_an_answer_gives_back_the_buttons_and_the_heading_on_the_screen(camera, action):
    from dolphin_telemetry import ground_axes
    choices = visual.Choices(ACTIONS, HELD)
    now = state(camera)
    target = choices.target(one(action), axes(), now)
    assert target.sum() == pytest.approx(1)
    pair, angle = visual.reading(target)
    assert choices.pairs[pair].tolist() == [*(ACTIONS[action, 2:] > 0.5), *(HELD[action, 2:] > 0.5)]
    if not ACTIONS[action, :2].any():
        assert angle is None
        return
    right, forward, _ = ground_axes(now)
    world = ACTIONS[action, :2] @ axes()
    assert np.allclose(np.cos(angle) * np.array(right) + np.sin(angle) * np.array(forward), world, atol=0.02)


def test_the_teacher_that_never_crouches_in_the_air_teaches_that():
    choices = visual.Choices(ACTIONS, HELD, air_crouch=False)
    ground, _ = visual.reading(choices.target(one(3), axes(), state()))
    air, _ = visual.reading(choices.target(one(3), axes(), state(grounded=False)))
    assert choices.pairs[ground].tolist() == [True, True, False, False, True, False]
    assert choices.pairs[air].tolist() == [True, False, False, False, False, False]


def test_eight_directions_add_up_to_the_heading():
    keys = visual.Keys(visual.Choices(ACTIONS, HELD).pairs)
    angle, total = 0.35, np.zeros(2)
    for step in range(200):
        pressed = keys((0, angle), step % 2)
        way = np.array([("d" in pressed) - ("a" in pressed), ("w" in pressed) - ("s" in pressed)], float)
        total += way / np.linalg.norm(way)
    assert math.atan2(total[1], total[0]) == pytest.approx(angle, abs=0.04)  # `Stick` limits its debt


class Teacher:
    """Says `right` while the picture that it cannot see is bright, by the clock of the state."""

    repeat, across, air_crouch, actions, held = 2, 1., True, ACTIONS, HELD

    def __init__(self):
        self.model = torch.nn.Identity()
        self.model.forward = lambda x: (x, None)

    def reset(self):
        self.count, self.followed = 0, []

    def __call__(self, now):
        if self.count % 2 == 0:
            self.model(torch.log(torch.as_tensor(one(2 if now["bright"] else 1)) + 1e-9)[None])
        self.count += 1
        return ["teacher"]

    def delivered(self, requested, actual):
        self.followed.append((tuple(requested), tuple(actual)))


class Game:
    def __init__(self):
        self.bridge, self.value = self, 0

    def image(self):
        return np.full((84, 84), self.value, np.uint8)


def run(lesson, decisions, seed=0):
    rng, game = np.random.default_rng(seed), Game()
    lesson.emulator = game
    lesson.reset()
    for step in range(2 * decisions):
        if step % 2 == 0:
            game.value = int(rng.integers(0, 2)) * 200
        keys = tuple(lesson(dict(state(), bright=game.value > 0)))
        lesson.delivered(keys, keys)
        yield keys


def test_the_cycle_teaches_a_student_that_sees_only_pictures(tmp_path):
    (tmp_path / "round_0").mkdir()
    lesson = visual.Lesson(Teacher())
    for number in range(10):
        assert set(run(lesson, 30, number)) == {("teacher",)}
        lesson.save(tmp_path / "round_0" / f"run_d{number}.npz")
    visual.main(["train", str(tmp_path), "--round", "0", "--updates", "40", "--batch", "32", "--device", "cpu"])
    pupil = visual.VisualPolicy(tmp_path / "student_0.pt")
    lesson = visual.Lesson(Teacher(), pupil, takeover=5)
    played = list(run(lesson, 40, 99))
    assert set(played[:10]) == {("teacher",)} and ("teacher",) not in played[10:]
    assert lesson.by_student == [False] * 5 + [True] * 35
    # The copy of the teacher is told what was pressed, not what it asked for.
    assert lesson.teacher.followed[20] == (("teacher",), played[20])
    # Alone, it gets no state at all.
    alone = visual.VisualPolicy(tmp_path / "student_0.pt")
    alone.emulator = game = Game()
    alone.reset()
    right = 0
    for bright in np.random.default_rng(5).integers(0, 2, 60):
        game.value = int(bright) * 200
        first, second = alone(None), alone(None)
        right += (first == ["d", "jump"] and second == ["d"]) if bright else "jump" not in first and "d" not in first
    assert right >= 55


def test_the_pictures_of_a_run_never_mix_with_those_of_another(tmp_path):
    pairs = visual.Choices(ACTIONS, HELD).pairs
    for number in range(2):
        pictures = np.stack([np.full((84, 84), 10 * number + i, np.uint8) for i in range(6)])
        np.savez(tmp_path / f"run_{number}.npz", pictures=pictures, targets=np.ones((6, 4), np.float16), pairs=pairs, across=1.)
    lessons = visual.Lessons(sorted(tmp_path.glob("run_*.npz")), "cpu")
    pictures, _ = lessons.batch(torch.tensor([0, 5, 6, 7]))
    assert pictures[:, :, 0, 0].tolist() == [[0, 0, 0, 0], [2, 3, 4, 5], [10, 10, 10, 10], [10, 10, 10, 11]]


def test_no_delay_of_the_final_test_enters_the_lessons():
    forbidden = list(range(0, 100, 2))
    for rnd in range(3):
        runs = visual.plan(24, rnd, 0, 100, forbidden, 650)
        assert not {r["delay"] for r in runs} & set(forbidden) and len({r["delay"] for r in runs}) == 24
        assert all((r["takeover"] is None) == (rnd == 0) for r in runs)


def test_the_student_refuses_a_teacher_with_other_buttons():
    pupil = SimpleNamespace(pairs=np.zeros((1, 6), bool))
    with pytest.raises(ValueError, match="other buttons"):
        visual.Lesson(Teacher(), pupil)
