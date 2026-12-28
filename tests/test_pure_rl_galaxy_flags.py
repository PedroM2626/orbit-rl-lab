"""Unit tests for the Galaxy/Supreme Pure-RL opt-in flags in tools/train_sunshine_secret_pure_rl.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

import train_sunshine_secret_pure_rl as sun  # noqa: E402
import build_supreme_challenge as bsc  # noqa: E402


class PureRlGalaxyFlagsTest(unittest.TestCase):
    def test_spin_actions_append_without_shifting_existing_indices(self):
        base_a, base_h = sun.action_tables(talk=True, crouch_tap=False, hold_jump=True, spin_actions=False)
        spin_a, spin_h = sun.action_tables(talk=True, crouch_tap=False, hold_jump=True, spin_actions=True)

        self.assertEqual(len(spin_a), len(base_a) + 8)
        self.assertEqual(len(spin_h), len(base_h) + 8)
        np.testing.assert_array_equal(spin_a[: len(base_a)], base_a)
        np.testing.assert_array_equal(spin_h[: len(base_h)], base_h)

        appended = spin_a[len(base_a) :]
        appended_held = spin_h[len(base_h) :]
        # Column 4 is spin (tapped on first control, released on held controls).
        np.testing.assert_array_equal(appended[:, 4], np.ones(8, dtype=np.float32))
        np.testing.assert_array_equal(appended_held[:, 4], np.zeros(8, dtype=np.float32))
        # Directional stick rows match the 8 canonical run directions (indices 1..8).
        np.testing.assert_array_equal(appended[:, :2], base_a[1:9, :2])
        np.testing.assert_array_equal(appended_held[:, :2], base_a[1:9, :2])

    def test_load_weights_expands_into_spin_actions(self):
        old_actions, old_hold = sun.ACTIONS, sun.HOLD
        try:
            base_a, _ = sun.action_tables(talk=True, hold_jump=True, spin_actions=False)
            src_model = sun.Policy(sun.FEATURE_DIM, len(base_a), hidden=32)
            saved = {"actions": base_a.tolist(), "model": src_model.state_dict()}

            sun.ACTIONS, sun.HOLD = sun.action_tables(talk=True, hold_jump=True, spin_actions=True)
            dst_model = sun.Policy(sun.FEATURE_DIM, len(sun.ACTIONS), hidden=32)
            sun.load_weights(dst_model, saved)

            # Existing action heads remain exact; appended spin heads clone run actions 1..8 with -0.5 bias.
            self.assertTrue(torch.equal(dst_model.policy.weight[: len(base_a)], src_model.policy.weight))
            self.assertTrue(torch.equal(dst_model.policy.bias[: len(base_a)], src_model.policy.bias))
            self.assertTrue(torch.equal(dst_model.policy.weight[len(base_a) :], src_model.policy.weight[1:9]))
            self.assertTrue(torch.allclose(dst_model.policy.bias[len(base_a) :], src_model.policy.bias[1:9] - 0.5))
        finally:
            sun.ACTIONS, sun.HOLD = old_actions, old_hold

    def test_frontier_exp_concentrates_sampling_on_active_frontier(self):
        # Simulate a multi-stage course with 1,000 old Stage-1 cells and 30 active Stage-2 frontier cells.
        def build_archive(frontier_exp: float, seed: int) -> sun.CountArchive:
            arch = sun.CountArchive(np.random.default_rng(seed), goal_bias=40.0, height_bias=0.0, frontier_exp=frontier_exp)
            for idx in range(1030):
                dist = 2400.0 - 0.5 * idx if idx < 1000 else 1600.0 - (idx - 1000)
                arch.cells[(idx, 0, 0)] = {
                    "snapshot": idx,
                    "key": (idx, 0, 0),
                    "elapsed": float(idx),
                    "distance": float(dist),
                    "health": 3,
                    "chosen": 10,
                    "seen": 5,
                }
            return arch

        legacy = build_archive(frontier_exp=4.0, seed=7)
        sharp = build_archive(frontier_exp=24.0, seed=7)
        draws = 400
        legacy_frontier_hits = sum(1 for e in legacy.choose_many(draws) if e["distance"] <= 1600.0)
        sharp_frontier_hits = sum(1 for e in sharp.choose_many(draws) if e["distance"] <= 1600.0)

        self.assertGreater(sharp_frontier_hits, legacy_frontier_hits * 2)
        self.assertGreater(sharp_frontier_hits / draws, 0.30)

    def test_build_supreme_challenge_translates_gravity_fields(self):
        gf = {
            "id": "globalsegmentgravity_test",
            "center": [10.0, 20.0, 30.0],
            "region_center": [12.0, 22.0, 32.0],
            "end": [15.0, 25.0, 35.0],
        }
        bsc.move(gf, [1000.0, -5.0, -100.0])
        self.assertEqual(gf["center"], [1010.0, 15.0, -70.0])
        self.assertEqual(gf["region_center"], [1012.0, 17.0, -68.0])
        self.assertEqual(gf["end"], [1015.0, 20.0, -65.0])

        gf_none = {"id": "point_test", "center": [1.0, 2.0, 3.0], "region_center": None}
        bsc.move(gf_none, [10.0, 20.0, 30.0])
        self.assertEqual(gf_none["center"], [11.0, 22.0, 33.0])
        self.assertIsNone(gf_none["region_center"])

    def test_gpu_reverse_curriculum_continuous_replay_prevents_forgetting(self):
        import random
        import mario_rl.gpu_explore as ge

        class FakeEnv:
            def __init__(self, n: int):
                self.num_envs = n
                self.device = torch.device("cpu")
                self.restored = {}

            def restore_many(self, mapping):
                self.restored.update(mapping)

        curr = ge.GpuReverseCurriculum.__new__(ge.GpuReverseCurriculum)
        curr.env = FakeEnv(200)
        curr.rng = random.Random(7)
        curr.anchors = [f"a{i}" for i in range(50)]
        curr.stage = 30
        curr.reset_prob = 1.0
        curr.rehearsal_prob = 0.0
        curr.replay_prob = 0.40
        curr.window_size = 32
        curr.winless_episodes = 0
        curr._win_window = []
        curr.from_anchor = torch.zeros(200, dtype=torch.bool)
        curr.anchor_of = torch.zeros(200, dtype=torch.long)
        curr.rehearsal_restores = 0
        curr.replay_restores = 0
        curr.total_restores = 0

        curr.restore_done(torch.ones(200, dtype=torch.bool))
        chosen = curr.anchor_of.tolist()
        mastered_hits = sum(1 for a in chosen if a > curr.stage)
        # Expect ~40% of restores to continuously rehearse mastered anchors (> 30).
        self.assertEqual(curr.replay_restores, mastered_hits)
        self.assertGreater(mastered_hits, 50)
        self.assertLess(mastered_hits, 110)

    def test_route_places_with_controls_supports_controls_and_actions(self):
        import json
        import tempfile
        import numpy as np
        import train_supreme_reverse_replay as tsrr

        class FakeCpu:
            def __init__(self):
                self.observations = np.zeros((1, 16), dtype=np.float32)
                self.steps = 0

            def reset(self, seed=0):
                self.observations[:] = 0.0
                self.steps = 0

            def step(self, action):
                self.steps += 1
                self.observations[0, 0] += float(action[0, 0]) * 0.02  # +1.0 m when action[0]==1.0

        class FakeEnv:
            def cpu_mirror(self):
                return FakeCpu()

        with tempfile.TemporaryDirectory() as td:
            route_path = Path(td) / "lineage.json"
            controls = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 10
            route_path.write_text(json.dumps({"root_seed": 0, "controls": controls}), encoding="utf-8")
            path, places, behind = tsrr.route_places_with_controls(FakeEnv(), route_path, spacing=2.0)
            self.assertEqual(len(path), 10)
            self.assertEqual(len(behind), 10)
            self.assertGreaterEqual(len(places), 4)
            self.assertAlmostEqual(path[-1][0], 9.0, places=4)


if __name__ == "__main__":
    unittest.main()
