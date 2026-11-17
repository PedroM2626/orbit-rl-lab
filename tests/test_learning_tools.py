"""Wrappers, pixel renderer, anchor curriculum, level evaluation and route search (need the compiled library)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

try:
    import numpy as np
    import gymnasium  # noqa: F401
    from mario_rl import BatchEnv
    BatchEnv(ROOT / "levels" / "tutorial.json").close()
    READY = True
except Exception:  # NumPy, Gymnasium or the native library are optional
    READY = False

FLAT = {
    "schema_version": 1, "id": "flat", "name": "Flat", "spawn": {"position": [0, 0.5, 0]},
    "bounds": {"min": [-30, -10, -30], "max": [30, 20, 30]}, "default_variant": "v",
    "variants": [{"id": "v", "goal_star": "s"}],
    "platforms": [{"id": "floor", "position": [0, -0.5, 8], "size": [20, 1, 40]}],
    "collectibles": [{"id": "s", "kind": "star", "position": [0, 0.6, 9], "radius": 0.7, "value": 1}],
    "goals": [{"id": "g", "star_id": "s", "description": "reach"}],
    "waypoints": [{"id": f"w{i}", "position": [0, 0.5, 3 * i], "radius": 1.2, "reward": 0.1, "yaw": 0.0, "spawn": i % 2 == 0,
                   "respawn": False, "ordered": True, "variants": []} for i in range(4)],
}


def write_level(folder, document=FLAT):
    path = Path(folder) / "level.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@unittest.skipUnless(READY, "needs NumPy, Gymnasium and the native library")
class LearningToolTests(unittest.TestCase):
    def test_discrete_action_presets_have_the_documented_sizes_and_valid_rows(self):
        from mario_rl.wrappers import action_table
        for preset, size in (("basic9", 9), ("compact21", 21), ("full33", 33)):
            table = action_table(preset)
            self.assertEqual(table.shape, (size, 5))
            self.assertTrue(np.all(np.abs(table) <= 1.0))
            self.assertTrue(np.all(table[0] == 0))
        with self.assertRaises(ValueError):
            action_table("nope")

    def test_discrete_wrapper_and_state_features(self):
        from mario_rl import MarioEnv
        from mario_rl.wrappers import DiscreteActions, StateFeatures, FEATURE_NAMES
        with tempfile.TemporaryDirectory() as folder:
            env = StateFeatures(DiscreteActions(MarioEnv(write_level(folder), variant="v"), preset="compact21"))
            self.assertEqual(env.action_space.n, 21)
            observation, _ = env.reset(seed=1)
            self.assertEqual(observation.shape[0], env.unwrapped.native.obs_dim + len(FEATURE_NAMES))
            observation, reward, terminated, truncated, _ = env.step(1)  # forward
            self.assertEqual(observation[-1], 1.0)  # full health
            self.assertTrue(np.isfinite(observation).all())
            env.close()

    def test_cloud_features_are_opt_in_and_expose_available_charges(self):
        from mario_rl import MarioEnv
        from mario_rl.wrappers import StateFeatures
        document=json.loads(json.dumps(FLAT));document["physics_profile"]="galaxy"
        document["collectibles"].append({"id":"flower","kind":"cloud_flower","position":[0,.5,0]})
        with tempfile.TemporaryDirectory() as folder:
            env=StateFeatures(MarioEnv(write_level(folder,document),variant="v"),include_cloud=True)
            try:
                observation,_=env.reset();self.assertEqual(observation.shape,(77,))
                observation,*_=env.step([0,0,0,0,0]);np.testing.assert_array_equal(observation[-3:],[1,1,0])
            finally:env.close()

    def test_pixel_renderer_follows_the_character_and_the_wrapper_stacks_frames(self):
        from mario_rl import MarioEnv
        from mario_rl.pixels import PixelObservation, PixelRenderer
        with tempfile.TemporaryDirectory() as folder:
            path = write_level(folder)
            renderer = PixelRenderer(path, "v", size=(48, 48))
            state = {"position": [0, 0.5, 0], "facing": [0, 0, 1], "up": [0, 1, 0]}
            first = renderer.render(state)
            self.assertEqual(first.shape, (48, 48, 3))
            self.assertEqual(first.dtype, np.uint8)
            self.assertGreater(first.std(), 5)  # sky, floor and the character
            state["position"] = [0, 0.5, 7]
            self.assertFalse(np.array_equal(first, renderer.render(state)))
            collected = renderer.render({**state, "collected": ["s"]})
            self.assertFalse(np.array_equal(collected, renderer.render(state)))  # the star disappears
            env = PixelObservation(MarioEnv(path, variant="v"), size=(32, 32), stack=3)
            observation, _ = env.reset(seed=0)
            self.assertEqual(observation.shape, (9, 32, 32))
            observation, *_ = env.step(np.array([0, 1, 0, 0, 0], dtype=np.float32))
            self.assertEqual(observation.dtype, np.uint8)
            env.close()

    def test_anchor_variants_and_the_reverse_curriculum(self):
        from mario_rl.curriculum import AnchorCurriculum, CurriculumEnv, add_anchor_variants
        with tempfile.TemporaryDirectory() as folder:
            source, output = write_level(folder), Path(folder) / "anchors.json"
            anchors = add_anchor_variants(source, output, "v")
            self.assertEqual(anchors, ["v_anchor_000", "v_anchor_001"])  # waypoints w0 and w2 have spawn: true
            document = json.loads(output.read_text())
            self.assertEqual([v.get("spawn_waypoint") for v in document["variants"][1:]], ["w0", "w2"])
            self.assertTrue(all(v.get("goal_star") == "s" for v in document["variants"]))
            curriculum = AnchorCurriculum(anchors, "v", threshold=0.8, window=10, min_episodes=5, seed=0)
            self.assertEqual(curriculum.unlocked, ["v_anchor_001"])
            self.assertEqual({curriculum.sample() for _ in range(20)}, {"v_anchor_001"})
            for _ in range(5):
                unlocked = curriculum.record("v_anchor_001", True)
            self.assertTrue(unlocked and curriculum.complete)
            self.assertIn("v", {curriculum.sample() for _ in range(200)})  # the full route is mixed in once complete
            env = CurriculumEnv(output, anchors, "v", seed=0)
            env.reset(seed=0)
            for _ in range(200):
                _, _, terminated, truncated, info = env.step(np.array([0, 1, 0, 0, 0], dtype=np.float32))
                if terminated or truncated:
                    break
            self.assertIn("success", info)
            env.close()
            with self.assertRaises(ValueError):
                add_anchor_variants(source, output, "nope")

    def test_level_sweep_reports_a_row_per_level(self):
        import evaluate_levels
        with tempfile.TemporaryDirectory() as folder:
            write_level(folder)
            rows = evaluate_levels.evaluate(str(Path(folder) / "level.json"), "v", "forward", 4, 120, 0, None)
            self.assertEqual(rows["episodes"], 4)
            self.assertEqual(rows["success"], 1.0)  # walking forward collects the star
            self.assertIn("| level.json | v | forward | 100% |", evaluate_levels.table([rows]))

    def test_route_search_finds_a_straight_walk_to_the_star(self):
        import search_route
        with tempfile.TemporaryDirectory() as folder:
            result = search_route.search(write_level(folder), "v", generations=15, population=64, macros=20, hold=6, log=lambda *_: None)
            self.assertTrue(result["found"], result)
            self.assertEqual(result["preset"], "compact21")
            # the stored sequence reproduces the success
            from mario_rl.wrappers import action_table
            table = action_table("compact21")
            with BatchEnv(Path(folder) / "level.json", variant="v") as env:
                env.reset(seed=0)
                for macro in result["actions"]:
                    for _ in range(result["hold"]):
                        env.step(table[macro][None, :])
                self.assertTrue(env.state(0)["success"])

    def test_staged_search_restores_the_exact_prefix_and_reports_absolute_steps(self):
        import search_route
        from mario_rl.wrappers import action_table
        with tempfile.TemporaryDirectory() as folder:
            path=write_level(folder)
            result=search_route.search_staged(path,"v",segment=10,generations=6,population=64,hold=6,
                max_stages=8,initial_prefix=[1,1],log=lambda *_:None)
            self.assertTrue(result["found"],result)
            with BatchEnv(path,variant="v") as env:
                for label in result["actions"]:
                    for _ in range(result["hold"]):env.step(action_table("compact21")[label][None,:])
                self.assertTrue(env.state()["success"])
                self.assertEqual(env.state()["steps"],result["steps"])


if __name__ == "__main__":
    unittest.main()
