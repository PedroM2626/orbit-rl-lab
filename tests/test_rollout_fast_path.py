"""`step_repeat` and `sense_body` give the same bytes as the calls they replace."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import NativeError

LEVELS = [
    ("tutorial.json", "main"),
    ("sweet_sweet_original.json", "scenario_1"),
    ("center_of_the_universe.json", "final_battle"),
]
# *_original.json levels are built locally and ignored by git.
LEVELS = [(name, variant) for name, variant in LEVELS if (ROOT / "levels" / name).is_file()]

try:
    with BatchEnv(ROOT / "levels/tutorial.json") as probe:
        READY = probe.has_fast_rollout
except (FileNotFoundError, NativeError):
    READY = False


def actions(rng, count):
    rows = np.zeros((count, 5), dtype=np.float32)
    rows[:, :2] = rng.uniform(-1, 1, (count, 2))
    rows[:, 2:] = rng.random((count, 3)) < (0.3, 0.2, 0.1)
    held = rows.copy()
    held[:, 2] = 0
    return rows, held


def repeated_steps(env, first, held, repeat, ground_crouch):
    """The Python loop that `step_repeat` stands for."""
    total = np.zeros(env.num_envs, np.float32)
    terminated = np.zeros(env.num_envs, bool)
    truncated = np.zeros(env.num_envs, bool)
    for control in range(repeat):
        rows = (first if control == 0 else held).copy()
        if ground_crouch:
            rows[:, 3] *= env.observations[:, 12] > 0.5
        _, reward, term, trunc, _ = env.step(rows)
        live = ~(terminated | truncated)
        total += np.where(live, reward, 0.0)
        terminated |= term & live
        truncated |= trunc & live
        if (terminated | truncated).all():
            break
    return total, terminated, truncated


def short_episodes(folder, name):
    """The level with a time limit short enough to end inside a decision."""
    document = json.loads((ROOT / "levels" / name).read_text(encoding="utf-8"))
    document["max_steps"] = 37
    path = Path(folder) / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@unittest.skipUnless(READY, "the native library lacks step_repeat")
class FastPath(unittest.TestCase):
    def check_steps(self, level, variant, count, repeat, ground_crouch, decisions):
        with BatchEnv(level, variant=variant, num_envs=count, seed=3) as slow:
            with BatchEnv(level, variant=variant, num_envs=count, seed=3) as fast:
                slow.reset(seed=3)
                fast.reset(seed=3)
                rng = np.random.default_rng(count + repeat)
                ended = 0
                for decision in range(decisions):
                    first, held = actions(rng, count)
                    total, term, trunc = repeated_steps(slow, first, held, repeat, ground_crouch)
                    obs, reward, fast_term, fast_trunc, _ = fast.step_repeat(
                        first, held, repeat, ground_crouch
                    )
                    np.testing.assert_array_equal(obs, slow.observations)
                    np.testing.assert_array_equal(reward, total)
                    np.testing.assert_array_equal(fast_term, term)
                    np.testing.assert_array_equal(fast_trunc, trunc)
                    done = term | trunc
                    ended += int(done.sum())
                    if done.any():
                        slow.reset_done(done, seed=decision)
                        fast.reset_done(done, seed=decision)
                for index in range(0, count, max(count // 4, 1)):
                    self.assertEqual(fast.state(index), slow.state(index))
                return ended

    def test_step_repeat_matches_repeated_steps(self):
        for name, variant in LEVELS:
            for count, repeat, ground_crouch in ((3, 2, True), (96, 4, False), (96, 1, True)):
                with self.subTest(level=name, count=count, repeat=repeat):
                    self.check_steps(ROOT / "levels" / name, variant, count, repeat, ground_crouch, 60)

    def test_step_repeat_stops_where_an_episode_ends(self):
        with tempfile.TemporaryDirectory() as folder:
            for count in (3, 96):
                path = short_episodes(folder, "tutorial.json")
                # 37 controls do not divide by 4, so every episode ends mid-decision.
                self.assertGreater(self.check_steps(path, "main", count, 4, False, 25), 0)

    def test_sense_body_matches_sense(self):
        tilted = np.array(
            [[0, 0, 1], [1, 0, 0], [0.7, -0.7, 0.1], [0.2, -0.9, -0.4], [-3, 1, 2]], np.float32
        )
        for name, variant in LEVELS:
            with self.subTest(level=name):
                with BatchEnv(ROOT / "levels" / name, variant=variant, num_envs=96, seed=1) as env:
                    env.reset(seed=1)
                    rng = np.random.default_rng(2)
                    for step in range(150):
                        first, _ = actions(rng, env.num_envs)
                        _, _, term, trunc, _ = env.step(first)
                        if (term | trunc).any():
                            env.reset_done(term | trunc, seed=step)
                        if step % 5 == 0:
                            for directions, reach in ((None, 20.0), (tilted, 12.0)):
                                np.testing.assert_array_equal(
                                    env.sense_body(directions, reach), env.sense(directions, reach)
                                )

    def test_bad_arguments_are_refused(self):
        with BatchEnv(ROOT / "levels/tutorial.json", num_envs=2) as env:
            env.reset()
            rows = np.zeros((2, 5), np.float32)
            with self.assertRaises(ValueError):
                env.step_repeat(rows, rows, 0)
            with self.assertRaises(ValueError):
                env.step_repeat(rows, np.zeros((2, 8), np.float32), 1)
            with self.assertRaises(ValueError):
                env.sense_body(np.zeros((1, 2), np.float32))
            with self.assertRaises(NativeError):
                env.sense_body(np.zeros((1, 3), np.float32))


if __name__ == "__main__":
    unittest.main()
