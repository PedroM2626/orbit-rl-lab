import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from mario_rl.observations import with_goal_target


class GoalTargetInputs(unittest.TestCase):
    def test_only_goal_fields_change_and_inputs_can_be_readonly_or_aliased(self):
        obs = np.arange(240, dtype=np.float32).reshape(2, 120)
        obs[:, 6:9] = [0, 1, 0]
        before = obs.copy()
        target = obs[:, :3]
        obs.setflags(write=False)
        result = with_goal_target(obs, target)
        np.testing.assert_array_equal(obs, before)
        keep = np.r_[0:18, 22:120]
        np.testing.assert_array_equal(result[:, keep], before[:, keep])
        self.assertFalse(np.shares_memory(result, obs))
        self.assertTrue(result.flags.writeable)

    def test_invalid_shapes_types_nonfinite_values_and_up_vectors_fail(self):
        good = np.zeros((2, 64), np.float32)
        good[:, 7] = 1
        for bad in (good.astype(np.float64), good[:, :63], good[0], good[:0]):
            with self.assertRaises(ValueError):
                with_goal_target(bad, [1, 2, 3])
        for target in ([1, 2], [[1, 2, 3]], [np.nan, 0, 0], [np.inf, 0, 0]):
            with self.assertRaises(ValueError):
                with_goal_target(good, target)
        for up in ([0, 0, 0], [0, 2, 0]):
            bad = good.copy()
            bad[:, 6:9] = up
            with self.assertRaises(ValueError):
                with_goal_target(bad, [1, 2, 3])


class NativeGoalObservations(unittest.TestCase):
    def setUp(self):
        try:
            self.library = _find_library(None)
        except FileNotFoundError:
            self.skipTest("Build the native library")

    def document(self):
        return {"schema_version": 1, "id": "goal_vectors", "name": "Goal-vector contract",
                "spawn": {"position": [1.25, 2.5, -0.25]},
                "bounds": {"min": [-100, -100, -100], "max": [100, 100, 100]},
                "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
                "collectibles": [{"id": "goal", "kind": "star", "position": [12, 8, 4]}],
                "variants": [{"id": "main", "goal_star": "goal"}], "default_variant": "main",
                "max_steps": 1000, "reward": {"idle_steps": 0}}

    def test_goal_projection_matches_native_y_x_z_and_diagonal_gravity(self):
        with tempfile.TemporaryDirectory() as directory:
            level = Path(directory) / "level.json"
            for gravity in ([0, -25, 0], [-25, 0, 0], [0, 0, -25], [-12, -16, -9]):
                document = self.document()
                document["gravity"]["vector"] = gravity
                level.write_text(json.dumps(document))
                with BatchEnv(level, num_envs=2, library=self.library) as env:
                    before = env.state(0)
                    result = with_goal_target(env.observations, [12, 8, 4])
                    np.testing.assert_allclose(result[:, 18:22], env.observations[:, 18:22], atol=2e-7, rtol=1e-6)
                    self.assertEqual(env.state(0), before)

    def test_waypoints_do_not_change_the_explicit_goal_contract_during_rollout(self):
        document = self.document()
        authored = copy.deepcopy(document)
        authored["waypoints"] = [{"id": "hint", "position": [1.25, 2.5, -0.25], "radius": 1, "ordered": True},
                                 {"id": "next", "position": [-10, 0, 0], "radius": 1, "ordered": True}]
        with tempfile.TemporaryDirectory() as directory:
            base, route = Path(directory) / "base.json", Path(directory) / "route.json"
            base.write_text(json.dumps(document))
            route.write_text(json.dumps(authored))
            with BatchEnv(base, library=self.library) as clean, BatchEnv(route, library=self.library) as original:
                self.assertFalse(np.allclose(clean.observations[:, 18:22], original.observations[:, 18:22]))
                for _ in range(30):
                    np.testing.assert_allclose(with_goal_target(original.observations, [12, 8, 4]), clean.observations, atol=2e-7, rtol=1e-6)
                    actions = np.array([[0.3, 0.1, 0, 0, 0]], np.float32)
                    clean.step(actions)
                    original.step(actions)
