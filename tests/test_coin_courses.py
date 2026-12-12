"""The generated purple-coin courses: deterministic, floored and loadable by the simulator.
Observation tests use PyTorch on CPU or CUDA."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

import coin_courses as cc
from mario_rl import BatchEnv

try:
    import torch
    import train_procedural_goto_rl as trainer
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = None


def floor_under(level, positions):
    origin, height, _, _ = cc.floor_map(level, "main")
    cells = np.floor((positions[:, [0, 2]] - origin) / cc.CELL + 0.5).astype(int)
    return np.array([height[j, i] for i, j in cells])


class CoinCourseTests(unittest.TestCase):
    def test_course_is_deterministic_and_changes_with_the_seed(self):
        self.assertEqual(cc.course(5, 0.7), cc.course(5, 0.7))
        self.assertNotEqual(cc.course(5, 0.7)["meshes"], cc.course(6, 0.7)["meshes"])

    def test_every_coin_hangs_just_above_a_tile(self):
        for seed, difficulty in ((1, 0.0), (2, 0.5), (3, 1.0), (4, 1.0)):
            level = cc.course(seed, difficulty)
            coins, _ = cc.coins_of(level, "main")
            self.assertGreaterEqual(len(coins), 10)
            self.assertTrue(np.allclose(coins[:, 1] - floor_under(level, coins), cc.PICKUP_HEIGHT, atol=0.02))

    def test_difficulty_adds_gaps_collapsing_tiles_and_clones(self):
        easy = [cc.course(seed, 0.0) for seed in range(20)]
        hard = [cc.course(seed, 1.0) for seed in range(20)]
        share = lambda levels: np.mean([bool(m.get("collapse")) for level in levels for m in level["meshes"]])
        self.assertLess(share(easy), 0.3)
        self.assertGreater(share(hard), 0.6)
        self.assertFalse(any(level["clones"] for level in easy))
        self.assertTrue(any(level["clones"] for level in hard))

    def test_the_character_stands_at_the_start_and_sticks_move_in_the_map_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "course.json"
            path.write_text(json.dumps(cc.course(2, 0.5)), encoding="utf-8")
            with BatchEnv(path, variant="main", num_envs=2, seed=0) as env:
                env.reset(seed=0)
                controls = np.zeros((2, 5), np.float32)
                controls[0, 0] = controls[1, 1] = 1.0
                for _ in range(15):
                    raw, _, terminated, _, _ = env.step(controls)
                moved = raw[:, 0:3] * 50.0 * cc.FLIP
                self.assertFalse(terminated.any())
                self.assertTrue((raw[:, 12] > 0.5).all())
                self.assertGreater(moved[0, 0], 1.0)  # stick +x
                self.assertGreater(moved[1, 2], 1.0)  # stick +w

    def test_variation_keeps_a_subset_of_the_coins_and_a_floored_start(self):
        level = cc.course(11, 0.5)
        varied = cc.vary(level, "main", 3)
        coins = lambda doc: {c["id"] for c in doc["collectibles"] if c["kind"] == "purple_coin"}
        self.assertTrue(coins(varied) < coins(level))
        star = next(c for c in varied["collectibles"] if c["kind"] == "star")
        self.assertLessEqual(star["requires"]["purple_coins"], len(coins(varied)))
        start = np.asarray([varied["spawn"]["position"]]) * cc.FLIP
        self.assertTrue(np.isfinite(floor_under(varied, start)).all())

    def test_physics_jitter_stays_within_its_amount(self):
        level = cc.course(12, 0.5)
        changed = cc.jitter_physics(level, 4, 0.15)
        factors = changed["metadata"]["physics_factors"]
        self.assertTrue(all(0.85 <= value <= 1.15 for value in factors.values()))
        before, after = level["player_physics"], changed["player_physics"]
        self.assertAlmostEqual(after["ground_response"]["top_speed"],
                               before["ground_response"]["top_speed"] * factors["run"])
        self.assertAlmostEqual(changed["gravity"]["vector"][1], cc.GRAVITY * factors["gravity"])

    def test_full_courses_add_moving_platforms_and_a_star_at_the_far_end(self):
        self.assertEqual(cc.course(5, 0.7, full=True), cc.course(5, 0.7, full=True))
        kinds = set()
        with tempfile.TemporaryDirectory() as directory:
            for seed in range(8):
                level = cc.course(seed, seed / 7, full=True)
                moving = [m for m in level["meshes"] if m.get("motion")]
                self.assertTrue(moving)
                self.assertFalse(any(m.get("collapse") for m in moving))
                kinds |= {m["motion"]["kind"] for m in moving}
                star = next(c for c in level["collectibles"] if c["kind"] == "star")
                self.assertGreater(np.linalg.norm(np.subtract(star["position"], level["spawn"]["position"])), 8.0)
                coins = sum(c["kind"] == "purple_coin" for c in level["collectibles"])
                self.assertEqual(star["requires"]["purple_coins"], coins)
                path = Path(directory) / f"{seed}.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                with BatchEnv(path, variant="main", num_envs=1, seed=0) as env:
                    env.reset(seed=0)
        self.assertEqual(kinds, {"ping_pong", "rotate"})
        self.assertFalse(any(m.get("motion") for m in cc.course(5, 0.7)["meshes"]))


@unittest.skipUnless(DEVICE, "needs PyTorch")
class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.level = cc.course(2, 0.5, full=True)
        self.courses = trainer.Courses(1, 2, Path(self.work.name), device=DEVICE, seed=0)
        self.courses.load(0, self.level)
        self.addCleanup(self.work.cleanup)
        self.addCleanup(self.courses.close)

    def test_a_moving_platform_is_seen_where_it_is_with_its_velocity(self):
        courses = self.courses
        for _ in range(40):
            courses.step(np.zeros((2, 5), np.float32), np.ones(2, bool))
        mesh = next(m for m in self.level["meshes"] if m.get("motion"))
        motion, seconds = mesh["motion"], 40 / 30
        axis = np.asarray(motion["axis"], float)
        angle = motion["speed"] * seconds + motion["phase"]
        centre = (np.asarray(mesh["position"]) + axis * motion["amplitude"] * math.sin(angle)) * cc.FLIP
        velocity = axis * motion["amplitude"] * motion["speed"] * math.cos(angle) * cc.FLIP
        courses.raw[:, 0:3] = (centre + [0.0, 0.45, 0.0]) * cc.FLIP / 50.0  # stand the observer on it
        _, grid, _ = courses.observe(np.full(2, -1), np.full(2, -1), np.zeros((2, 5), np.float32))
        under = grid[0, :, trainer.VIEW // 2, trainer.VIEW // 2].cpu().numpy()
        self.assertEqual(under[5], 1.0)
        self.assertEqual(under[0], 1.0)
        np.testing.assert_allclose(under[6:9] * 5.0, velocity[[0, 2, 1]], atol=0.1)

    def test_a_saved_row_restored_in_another_environment_goes_on_the_same(self):
        courses = self.courses
        both = np.ones(2, bool)
        courses.restart(both)
        run = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0], np.float32), (2, 1))
        for _ in range(30):
            courses.step(run, both)
        saved = courses.save_row(0)
        other = run.copy()
        other[1] = [0.0, 1.0, 0.0, 0.0, 0.0]
        for _ in range(25):
            courses.step(other, both)
        courses.load_rows(np.array([False, True]), saved)
        np.testing.assert_array_equal(courses.raw[1], courses.envs[0].observations[1])
        self.assertEqual(int(courses.steps[1]), 30)
        for _ in range(20):
            courses.step(run, np.array([False, True]))
        reference = trainer.Courses(1, 1, Path(self.work.name) / "reference", device=DEVICE, seed=0)
        self.addCleanup(reference.close)
        reference.load(0, self.level)
        reference.restart(np.ones(1, bool))
        for _ in range(50):
            reference.step(run[:1], np.ones(1, bool))
        np.testing.assert_allclose(courses.raw[1, 0:3], reference.raw[0, 0:3], atol=1e-5)
        self.assertTrue(bool((courses.alive[1] == reference.alive[0]).all()))

    def test_restored_first_observation_preserves_moving_floor_velocity(self):
        courses = self.courses
        courses.load(0, cc.course(1, 0.65, full=True))
        both = np.ones(2, bool)
        idle = np.zeros((2, 5), np.float32)
        courses.restart(both)
        for _ in range(40):
            courses.step(idle, both)
        def observation():
            return courses.observe(np.zeros(2, int), np.ones(2, int), idle)[1]
        expected = trainer.pack(observation())[0].clone()
        self.assertTrue(bool(expected[6:9].any()))
        saved = courses.save_row(0)
        self.addCleanup(saved[0].close)
        for selection in (None, np.array([False, True]), slice(0, 2)):
            courses.step(idle, both)
            if selection is None:
                courses.load_row(1, saved)
            else:
                courses.load_rows(selection, saved)
            torch.testing.assert_close(trainer.pack(observation())[1], expected)

    def test_a_stop_is_shown_as_the_target_and_the_coin_after_it(self):
        courses = self.courses
        courses.restart(np.ones(2, bool))
        first, previous = np.zeros(2, int), np.zeros((2, 5), np.float32)
        here = courses.positions()
        stops = np.full((2, 3), np.nan, np.float32)
        stops[0] = here[0] + [3.0, 0.0, 0.0]
        plain = courses.observe(first, np.full(2, -1), previous)
        vector, grid, distance = courses.observe(first, np.full(2, -1), previous, stops)
        self.assertAlmostEqual(float(distance[0]), 3.0, places=4)
        np.testing.assert_array_equal(vector[1].cpu().numpy(), plain[0][1].cpu().numpy())
        np.testing.assert_array_equal(grid[1].cpu().numpy(), plain[1][1].cpu().numpy())
        half = trainer.VIEW // 2
        self.assertEqual(float(grid[0, 2, half, half + round(3.0 / trainer.VIEW_CELL)]), 1.0)
        np.testing.assert_array_equal(grid[0, 3].cpu().numpy(), plain[1][0, 2].cpu().numpy())

    def test_the_star_is_a_target_only_once_its_coins_are_taken(self):
        courses = self.courses
        star, coins = courses.star[0], courses.coin_count[0]
        self.assertEqual(star, coins)
        self.assertFalse(courses.alive[:, star].any())
        courses.alive[0, : coins - 1] = False
        courses._open_stars()
        self.assertFalse(courses.alive[0, star])
        courses.alive[0, coins - 1] = False
        courses._open_stars()
        self.assertTrue(courses.alive[0, star])
        self.assertFalse(courses.alive[1, star])


if __name__ == "__main__":
    unittest.main()
