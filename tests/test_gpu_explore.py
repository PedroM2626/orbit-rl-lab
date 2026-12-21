"""Unit tests for GPU-native Go-Explore archive and reverse curriculum."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.gpu import GpuBatchEnv
from mario_rl.gpu_explore import GpuExplorationArchive, GpuReverseCurriculum


class RehearsalTests(unittest.TestCase):
    def test_strict_discovery_needs_native_success_and_closes_failed_snapshots(self):
        env = Mock(num_envs=1, device="cpu", observations=torch.zeros(1, 14),
                   terminated=torch.tensor([False]), truncated=torch.tensor([False]))
        env.step_autoreset.return_value = (None, None, None, None, torch.tensor([False]), None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "route.json"
            path.write_text(json.dumps(dict(controls=[[0] * 5] * 5)))
            with self.assertRaisesRegex(ValueError, "did not reach"):
                GpuReverseCurriculum(env, path, torch.zeros(3), num_anchors=2, verify_finish=True)
            self.assertTrue(env.snapshot.return_value.close.called)
            env.truncated[0] = True
            with self.assertRaisesRegex(ValueError, "control 1/5"):
                GpuReverseCurriculum(env, path, torch.zeros(3), num_anchors=2, verify_finish=True)
            with self.assertWarnsRegex(RuntimeWarning, "control 1/5"):
                GpuReverseCurriculum(env, path, torch.zeros(3), num_anchors=2).close()
            env.truncated[0] = False
            env.step_autoreset.return_value[4][0] = True
            GpuReverseCurriculum(env, path, torch.zeros(3), num_anchors=2, verify_finish=True).close()

    def test_full_course_can_exceed_legacy_timeout(self):
        curr = GpuReverseCurriculum.__new__(GpuReverseCurriculum)
        curr.stage, curr.anchor_steps = 0, [0, 370, 7740]
        curr.total_route_steps = 7808
        self.assertGreater(curr.stage_decision_limit(2), 7808 // 2)
        curr.total_route_steps = 1000
        self.assertEqual(curr.stage_decision_limit(2), 2400)

    def test_only_after_stall_and_easier_wins_do_not_advance(self):
        env = Mock(num_envs=64, device="cpu")
        with patch.object(GpuReverseCurriculum, "_build_anchors"):
            curr = GpuReverseCurriculum(env, "unused", torch.zeros(3), reset_prob=1,
                                        min_stage_episodes=8, window_size=16,
                                        rehearsal_prob=0.5, seed=3)
        curr.anchors = list(range(10))
        curr.stage = 4
        done = torch.ones(64, dtype=torch.bool)
        curr.restore_done(done)
        self.assertEqual(curr.rehearsal_restores, 0)
        curr.record_outcomes(done, ~done)
        curr.restore_done(done)
        easier = curr.anchor_of > curr.stage
        self.assertTrue(easier.any() and not easier.all())
        self.assertEqual(curr.rehearsal_restores, int(easier.sum()))
        self.assertLessEqual(int(curr.anchor_of.max()), 7)
        curr.record_outcomes(done, easier)
        self.assertFalse(curr.advance())
        self.assertEqual(curr.stage_successes, 0)
        for _ in range(6):
            curr.record_outcomes(done, easier)
        curr.restore_done(done)
        self.assertGreater(int(curr.anchor_of.max()), 7)
        self.assertFalse(curr.advance())
        curr.record_outcomes(done, done)
        self.assertTrue(curr.advance())
        self.assertEqual(curr.winless_episodes, 0)
        curr.restore_done(done)
        self.assertTrue((curr.anchor_of <= 3).all())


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
                    # Wins of episodes that began at the easier anchor do not move the stage again
                    self.assertTrue((curr.anchor_of >= 3).all().item())
                    old = int((curr.anchor_of == 4).sum().item())
                    self.assertGreater(old, 0)
                    curr.record_outcomes(done, done)
                    self.assertEqual(len(curr._win_window), 8 - old)
                    m = curr.metrics()
                    self.assertEqual(m["curriculum_stage"], 3)
                    # A hopeless anchor is passed over once the one before it is good enough
                    curr._win_window.clear()
                    curr._earlier_window.clear()
                    curr.anchor_of[:] = torch.tensor([3, 3, 3, 3, 3, 2, 2, 2], device="cuda")
                    curr.min_stage_episodes = 3
                    curr.record_outcomes(done, curr.anchor_of == 2)
                    self.assertLess(sum(curr._win_window) / len(curr._win_window), curr.advance_rate)
                    self.assertTrue(curr.advance())
                    self.assertEqual(curr.stage, 2)
                    self.assertEqual(m["curriculum_stages"], 5)
                finally:
                    curr.close()
                    self.assertEqual(len(curr.anchors), 0)

    def test_standing_anchors_wait_until_the_character_stands(self):
        level = ROOT / "levels" / "avatar_mario64_lab.json"
        goal = torch.tensor([20.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        # A jump (action 9) every 60 controls leaves most of the targets in the air.
        route = {"action_preset": "platformer54", "root_seed": 0,
                 "actions": ([9] * 25 + [1] * 35) * 3}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "route.json"
            path.write_text(json.dumps(route), encoding="utf-8")
            with GpuBatchEnv(level, num_envs=4, variant="", seed=0) as env:
                plain = GpuReverseCurriculum(env, path, goal, num_anchors=12, reset_prob=1.0)
                steps = plain.anchor_steps
                plain.close()
                curr = GpuReverseCurriculum(env, path, goal, num_anchors=12, reset_prob=1.0, standing=3)
                try:
                    self.assertNotEqual(curr.anchor_steps, steps)
                    for anchor in curr.anchors[1:]:
                        env.restore_many({0: anchor})
                        self.assertGreater(env.observations[0, 12].item(), 0.5)
                finally:
                    curr.close()

    def test_anchors_can_come_from_a_cpu_replay_of_the_route(self):
        level = ROOT / "levels" / "avatar_mario64_lab.json"
        goal = torch.tensor([20.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
        route = {"action_preset": "platformer54", "root_seed": 0,
                 "actions": ([9] * 25 + [1] * 35) * 3}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "route.json"
            path.write_text(json.dumps(route), encoding="utf-8")
            with GpuBatchEnv(level, num_envs=4, variant="", seed=0) as env:
                plain = GpuReverseCurriculum(env, path, goal, num_anchors=6, reset_prob=1.0)
                curr = GpuReverseCurriculum(env, path, goal, num_anchors=6, reset_prob=1.0,
                                            cpu_replay=True)
                try:
                    self.assertEqual(curr.anchor_steps, plain.anchor_steps)
                    self.assertEqual(len(curr.anchors), len(plain.anchors))
                    for a, b in zip(plain.anchors[1:], curr.anchors[1:]):
                        env.restore_many({0: a, 1: b})
                        pos = env.observations[:2, :3].cpu().numpy() * 50
                        self.assertLess(float(np.linalg.norm(pos[0] - pos[1])), 0.05)
                finally:
                    plain.close()
                    curr.close()


if __name__ == "__main__":
    unittest.main()
