"""Unit tests for GPU-native Go-Explore archive and reverse curriculum."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.gpu import GpuBatchEnv
from mario_rl.gpu_explore import GpuExplorationArchive, GpuReverseCurriculum


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class GpuExploreTests(unittest.TestCase):
    def test_archive_captures_and_restores_on_gpu(self):
        level = ROOT / "levels" / "avatar_mario64_lab.json"
        goal = torch.tensor([20.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        with GpuBatchEnv(level, num_envs=16, variant="", seed=0) as env:
            archive = GpuExplorationArchive(env, goal, cell_m=2.0, max_cells=32, reset_prob=1.0, seed=7)
            try:
                # Move environments forward so they land in distinct cells
                actions = torch.zeros((16, 5), dtype=torch.float32, device="cuda")
                actions[:, 1] = 1.0
                for _ in range(25):
                    env.step_repeat(actions, actions, 1)
                    archive.observe(env.observations)
                self.assertGreater(len(archive.cells), 0)

                # Reset half the batch and restore them to frontier GPU snapshots
                mask = torch.zeros(16, dtype=torch.bool, device="cuda")
                mask[:8] = True
                env.reset_done(mask, seed=123)
                restored = archive.restore_done(mask)
                self.assertEqual(restored, 8)
                self.assertTrue(archive.from_frontier[:8].all().item())
                self.assertFalse(archive.from_frontier[8:].any().item())
                m = archive.metrics()
                self.assertEqual(m["frontier_restores"], 8)
                self.assertGreater(m["archive_cells"], 0)
            finally:
                archive.close()
                self.assertEqual(len(archive.cells), 0)

    def test_reverse_curriculum_builds_anchors_and_backs_up_stage(self):
        level = ROOT / "levels" / "avatar_mario64_lab.json"
        goal = torch.tensor([20.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        # Short synthetic route JSON matching mario-rl explore schema (just walks forward)
        route_payload = {
            "action_preset": "platformer54",
            "actions": [1] * 40,
            "root_seed": 0,
            "steps": 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.json"
            route_path.write_text(json.dumps(route_payload), encoding="utf-8")
            with GpuBatchEnv(level, num_envs=8, variant="", seed=0) as env:
                curr = GpuReverseCurriculum(
                    env,
                    route_path,
                    goal,
                    num_anchors=5,
                    reset_prob=1.0,
                    advance_rate=0.5,
                    min_stage_episodes=4,
                    seed=3,
                )
                try:
                    self.assertEqual(len(curr.anchors), 5)
                    self.assertEqual(curr.stage, 4)

                    done = torch.ones(8, dtype=torch.bool, device="cuda")
                    restored = curr.restore_done(done)
                    self.assertEqual(restored, 8)
                    self.assertTrue(curr.from_anchor.all().item())

                    # Simulate >=50% success on anchors -> stage backs up toward spawn
                    wins = torch.tensor([True, True, True, True, False, False, False, False], device="cuda")
                    curr.record_outcomes(done, wins)
                    backed_up = curr.advance()
                    self.assertTrue(backed_up)
                    self.assertEqual(curr.stage, 3)
                    m = curr.metrics()
                    self.assertEqual(m["curriculum_stage"], 3)
                    self.assertEqual(m["curriculum_stages"], 5)
                finally:
                    curr.close()
                    self.assertEqual(len(curr.anchors), 0)


if __name__ == "__main__":
    unittest.main()
