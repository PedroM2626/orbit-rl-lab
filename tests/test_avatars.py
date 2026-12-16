"""Character selection and optional observation contracts through the C ABI."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
try:
    from mario_rl import BatchEnv, NativeError, MarioEnv
    from mario_rl.wrappers import AvatarFeatures
    from mario_rl.env import _bind, _find_library

    READY = hasattr(_bind(_find_library(None)), "mrl_avatar_features")
except (ImportError, OSError, FileNotFoundError):
    READY = False


@unittest.skipUnless(READY, "needs the native avatar API")
class AvatarTests(unittest.TestCase):
    def test_saved_secondary_nozzle_loadout_resets_and_keeps_variant_fludd_rules(self):
        document = {
            "schema_version": 1,
            "id": "saved_nozzle",
            "name": "Saved secondary nozzle",
            "physics_profile": "sunshine",
            "default_variant": "open",
            "spawn": {"position": [0, 0.45, 0]},
            "bounds": {"min": [-50, -20, -50], "max": [50, 50, 50]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [80, 1, 80]}
            ],
            "fludd": {
                "nozzle": "hover",
                "start_with_spray": True,
                "switchable": True,
                "water_max": 100,
                "variants": ["open"],
            },
            "variants": [{"id": "open"}, {"id": "locked"}],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(document))
            for nozzle in ("hover", "rocket", "turbo"):
                with self.subTest(nozzle=nozzle), BatchEnv(
                    path, secondary_nozzle=nozzle, num_envs=2
                ) as env:
                    self.assertEqual(env.secondary_nozzle, nozzle)
                    self.assertEqual(env.state()["nozzle"], "spray")
                    self.assertEqual(env.state()["secondary_nozzle"], nozzle)
                    action = np.zeros((2, 8), np.float32)
                    action[:, 6] = 1
                    env.step(action)
                    self.assertEqual(env.state()["nozzle"], nozzle)
                    with env.snapshot() as saved:
                        env.step(np.zeros((2, 8), np.float32))
                        env.restore(saved)
                        self.assertEqual(env.state()["nozzle"], nozzle)
                    env.reset(seed=7)
                    self.assertEqual(env.state()["nozzle"], "spray")
                    self.assertEqual(env.state()["secondary_nozzle"], nozzle)
            with self.assertRaisesRegex(NativeError, "requires FLUDD"):
                BatchEnv(path, variant="locked", secondary_nozzle="turbo")
            with self.assertRaisesRegex(ValueError, "secondary_nozzle"):
                BatchEnv(path, secondary_nozzle="wings")
            document["physics_profile"] = "galaxy"
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(NativeError, "Sunshine"):
                BatchEnv(path, secondary_nozzle="turbo")

    def test_native_parameter_inspection_tracks_caps_and_mega_form(self):
        document = {
            "schema_version": 1,
            "id": "parameter_inspection",
            "name": "Live avatar parameters",
            "physics_profile": "mario64_ds",
            "spawn": {"position": [0, 0.45, 0]},
            "bounds": {"min": [-20, -10, -20], "max": [20, 30, 20]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [20, 1, 20]}
            ],
            "collectibles": [
                {"id": "cap", "kind": "cap_luigi", "position": [0, 0.45, 0]}
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(document), encoding="utf8")
            with BatchEnv(path) as env:
                initial = env.physics_parameters()
                self.assertEqual(initial["character"], "mario")
                self.assertEqual(initial["profile"], "mario64_ds")
                with self.assertRaises(IndexError):
                    env.physics_parameters(1)
                env.step(np.zeros((1, 5), np.float32))
                luigi = env.physics_parameters()
                self.assertEqual(luigi["character"], "luigi")
                self.assertLess(
                    luigi["player_physics"]["run_speed"],
                    initial["player_physics"]["run_speed"],
                )
                self.assertGreater(
                    luigi["player_physics"]["backflip_speed"],
                    initial["player_physics"]["backflip_speed"],
                )
                with env.snapshot() as snapshot:
                    env.step(np.zeros((1, 5), np.float32))
                    env.restore(snapshot)
                    self.assertEqual(env.physics_parameters(), luigi)
            document["collectibles"][0]["kind"] = "mega_mushroom"
            path.write_text(json.dumps(document), encoding="utf8")
            with BatchEnv(path) as env:
                initial = env.physics_parameters()
                env.step(np.zeros((1, 5), np.float32))
                mega = env.physics_parameters()
                self.assertGreater(mega["body_radius"], initial["body_radius"])
                self.assertGreater(
                    mega["player_physics"]["run_speed"],
                    initial["player_physics"]["run_speed"],
                )

    def test_selection_rejects_other_games_and_legacy_observation_is_unchanged(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        with BatchEnv(
            ROOT / "levels/ttc_ds_original.json", character="yoshi", num_envs=2
        ) as env:
            self.assertEqual(env.observations.shape, (2, 64))
            features = env.avatar_features()
            self.assertEqual(features.shape, (2, 32))
            np.testing.assert_array_equal(features[:, :4], [[0, 0, 0, 1]] * 2)
            self.assertEqual(env.state()["avatar"]["base_character"], "yoshi")
            self.assertEqual(env.state_features().shape, (2, 12))
            self.assertIs(env.avatar_features(features), features)
            features.setflags(write=False)
            with self.assertRaises(ValueError):
                env.avatar_features(features)
        with self.assertRaises(NativeError):
            BatchEnv(ROOT / "levels/tutorial.json", character="wario")
        with self.assertRaises(ValueError):
            BatchEnv(ROOT / "levels/tutorial.json", character="peach")

    def test_variant_selection_and_gym_wrapper(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/twisty_trials_original.json")
        with AvatarFeatures(
            MarioEnv(ROOT / "levels/twisty_trials_original.json", character="luigi")
        ) as env:
            obs, _ = env.reset(seed=1)
            self.assertEqual(obs.shape, (96,))
            self.assertEqual(obs[65], 1)
            obs, _, _, _, _ = env.step(np.zeros(5, np.float32))
            self.assertTrue(env.observation_space.contains(obs))

    def test_power_state_survives_snapshot_and_expiry_is_native(self):
        document = {
            "schema_version": 1,
            "id": "avatar_abi",
            "name": "Avatar ABI",
            "physics_profile": "galaxy",
            "character": "luigi",
            "spawn": {"position": [0, 0.45, 0]},
            "bounds": {"min": [-20, -10, -20], "max": [20, 40, 20]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [20, 1, 20]}
            ],
            "powerups": {"durations": {"fire": 0.2}},
            "collectibles": [
                {"id": "fire", "kind": "fire_flower", "position": [0, 0.45, 0]}
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with BatchEnv(path, num_envs=2) as env:
                action = np.zeros((2, 5), np.float32)
                env.step(action)
                self.assertEqual(env.state()["avatar"]["power"], "fire")
                with env.snapshot() as snapshot:
                    for _ in range(10):
                        env.step(action)
                    self.assertEqual(env.state()["avatar"]["power"], "none")
                    env.restore(snapshot)
                    self.assertEqual(env.state()["avatar"]["power"], "fire")
                np.testing.assert_array_equal(env.avatar_features()[:, 9], np.ones(2))

    def test_training_task_can_opt_in_without_changing_vector_mode(self):
        from mario_rl.rl_task import RLTask, TaskConfig

        document = {
            "schema_version": 1,
            "id": "avatar_task",
            "name": "Avatar task",
            "physics_profile": "galaxy",
            "character": "luigi",
            "spawn": {"position": [0, 0.45, 0]},
            "bounds": {"min": [-20, -10, -20], "max": [20, 40, 20]},
            "platforms": [
                {"id": "floor", "position": [0, -0.5, 0], "size": [30, 1, 30]}
            ],
            "default_variant": "main",
            "variants": [{"id": "main", "goal_star": "goal"}],
            "collectibles": [{"id": "goal", "kind": "star", "position": [0, 0.6, 12]}],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            for mode, shape in [("avatar", 108), ("vector", 64), ("features", 76)]:
                with RLTask(
                    path,
                    Path(folder) / mode,
                    TaskConfig(observation=mode, num_envs=2, start_fraction=0),
                ) as task:
                    self.assertEqual(task.observation.shape, (2, shape))
                    if mode == "avatar":
                        np.testing.assert_array_equal(
                            task.observation[:, 77], np.ones(2)
                        )
                    result = task.step(np.zeros(2, dtype=int))
                    self.assertEqual(result[2].shape, (2, shape))


if __name__ == "__main__":
    unittest.main()
