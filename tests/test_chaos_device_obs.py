"""The chaos trainer's GPU observations match the NumPy tracker they replace in training.

Skipped without PyTorch with CUDA and the local clone level, which is not committed.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
from mario_rl import BatchEnv

LEVEL = ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json"
RUN = ROOT / "benchmarks/chaos_completion_policy_20261211.json"
try:
    import torch

    import train_chaos_spatial_rl as chaos

    READY = torch.cuda.is_available() and LEVEL.is_file()
except ImportError:
    READY = False


@unittest.skipUnless(READY, "needs CUDA and levels/luigis_purple_coin_chaos_smg2_clones.json")
class ChaosDeviceObservationTest(unittest.TestCase):
    def test_matches_the_numpy_tracker_over_episodes(self):
        for surface in (False, True):
            with self.subTest(surface_channels=surface):
                self.compare(surface)

    def test_a_26_action_policy_keeps_its_outputs_among_42_actions(self):
        torch.manual_seed(0)
        old, new = (chaos.HybridSpatialEgocentricAgent(8, actions) for actions in (26, 42))
        chaos.load_policy(new, old.state_dict())
        vec, grid = torch.rand(4, 8), torch.rand(4, 5, 32, 32)
        with torch.no_grad():
            before, after = old(vec, grid)[0], new(vec, grid)[0]
        torch.testing.assert_close(after[:, :26], before)
        for start in (26, 34):  # held jumps, long jumps
            torch.testing.assert_close(after[:, start:start + 8], before[:, 10:18] - 1.0)
        first, hold = chaos.action_tables(42)
        np.testing.assert_array_equal(first[34:, 2:4], 1.0)  # crouch and jump start a long jump
        np.testing.assert_array_equal(hold[26:, 2], 1.0)  # and the jump stays held
        np.testing.assert_array_equal(hold[:, 3], 0.0)

    def test_a_restarted_environment_sees_what_the_archived_one_saw(self):
        for cls in (chaos.SpatialMapTracker, chaos.DeviceSpatialMapTracker):
            with self.subTest(tracker=cls.__name__):
                self.restart(cls)

    def restart(self, cls, count=8, repeat=4):
        rng = np.random.default_rng(1)
        with BatchEnv(LEVEL, variant="scenario_2", num_envs=count, seed=2) as env:
            raw, _ = env.reset(seed=2)
            tracker = cls(str(LEVEL), "scenario_2", count, surface_channels=True)
            tracker.reset_all(raw)
            sense = np.empty((count, 20), np.float32)
            prev = np.zeros((count, 5), np.float32)

            def play(decisions):
                nonlocal raw, prev
                done = np.zeros(count, bool)
                for _ in range(decisions):
                    heading = rng.integers(2, len(chaos.ACTION26), count)
                    for control in range(repeat):
                        table = chaos.ACTION26 if control == 0 else chaos.ACTION26_HOLD
                        raw, _, term, trunc, _ = env.step(table[heading])
                        tracker.record_substep(raw, ~done)
                        done |= term | trunc
                    prev = chaos.ACTION26[heading]
                return done

            def observe(i):
                vec, grid = chaos.build_hybrid_obs(env, tracker, raw, prev, sense)[:2]
                return [np.array(x[i].cpu().numpy() if hasattr(x, "cpu") else x[i]) for x in (vec, grid)]

            play(20)
            archive = chaos.RestartArchive(every=1, slots=1, min_coins=0)
            archive.offer(env, tracker, 3, 1, 80, prev[3])
            saved = observe(3)
            play(60)
            coins, controls, action = archive.restart(env, tracker, np.array([5, 6]))
            self.assertEqual((coins, controls), (1, 80))
            raw, prev = env.observations, prev.copy()
            prev[5] = action
            for expected, got in zip(saved, observe(5)):
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)

    @unittest.skipUnless(RUN.is_file(), "needs the recorded completion")
    def test_trackers_take_the_coins_the_simulator_takes(self):
        """Along the recorded completion, after every decision; it also still completes."""
        run = json.loads(RUN.read_text(encoding="utf-8"))
        collectibles = json.loads(LEVEL.read_text(encoding="utf-8"))["collectibles"]
        ids = [c["id"] for c in collectibles if c["kind"] == "purple_coin"]
        seed = run["completion"]["seed"]
        firsts, holds = chaos.action_tables(run["completion"]["num_actions"])
        with BatchEnv(LEVEL, variant="scenario_2", num_envs=1, seed=seed) as env:
            raw, _ = env.reset(seed=seed)
            trackers = [cls(str(LEVEL), "scenario_2", 1)
                        for cls in (chaos.SpatialMapTracker, chaos.DeviceSpatialMapTracker)]
            for tracker in trackers:
                tracker.reset_all(raw)
            for decision in run["decisions"]:
                for control in range(4):
                    raw, reward, term, trunc, _ = env.step((firsts if control == 0 else holds)[[decision]])
                    for tracker in trackers:
                        tracker.record_substep(raw, np.ones(1, bool), reward)
                    if term[0] or trunc[0]:
                        break
                collected = set(env.state(0)["collected"])
                expected = [c for c in ids if c in collected]
                for tracker in trackers:
                    alive = tracker.coin_alive[0]
                    alive = alive.cpu().numpy() if hasattr(alive, "cpu") else alive
                    self.assertEqual([c for c, left in zip(ids, alive) if not left], expected)
            state = env.state(0)
            self.assertEqual((state["success"], state["purple_coins"]), (True, 100))

    def compare(self, surface, count=32, decisions=400, repeat=4):
        rng = np.random.default_rng(0)
        with BatchEnv(LEVEL, variant="scenario_2", num_envs=count, seed=1) as env:
            raw, _ = env.reset(seed=1)
            trackers = [
                cls(str(LEVEL), "scenario_2", count, surface_channels=surface)
                for cls in (chaos.SpatialMapTracker, chaos.DeviceSpatialMapTracker)
            ]
            for tracker in trackers:
                tracker.reset_all(raw)
            buffers = [np.empty((count, 20), np.float32) for _ in trackers]
            prev = np.zeros((count, 5), np.float32)
            heading = rng.integers(2, len(chaos.ACTION26), count)
            resets = 0
            for decision in range(decisions):
                host, device = (
                    chaos.build_hybrid_obs(env, tracker, raw, prev, buffer)
                    for tracker, buffer in zip(trackers, buffers)
                )
                np.testing.assert_allclose(device[0].cpu().numpy(), host[0], rtol=0, atol=1e-5)
                np.testing.assert_allclose(device[1].cpu().numpy(), host[1], rtol=0, atol=1e-6)
                np.testing.assert_allclose(device[2], host[2], rtol=0, atol=1e-4)
                np.testing.assert_array_equal(device[3], host[3])
                # Headings are held for a while, so Mario travels over coins and tiles.
                change = rng.random(count) < 0.1
                heading = np.where(change, rng.integers(2, len(chaos.ACTION26), count), heading)
                done = np.zeros(count, bool)
                for control in range(repeat):
                    table = chaos.ACTION26 if control == 0 else chaos.ACTION26_HOLD
                    raw, _, term, trunc, _ = env.step(table[heading])
                    for tracker in trackers:
                        tracker.record_substep(raw, ~done)
                    done |= term | trunc
                prev = chaos.ACTION26[heading]
                if done.any():
                    resets += int(done.sum())
                    raw, _ = env.reset_done(done, seed=decision)
                    for tracker in trackers:
                        tracker.reset_mask(done, raw)
                    prev = np.where(done[:, None], 0.0, prev).astype(np.float32)
            host_tracker = trackers[0]
            # The comparison covered what the trackers remember.
            self.assertGreater(resets, 0)
            self.assertLess(host_tracker.coin_alive.sum(), host_tracker.coin_alive.size)
            self.assertGreater(host_tracker.step_count.max(), host_tracker.clone_delay_steps.min())
            if surface:
                self.assertTrue((host_tracker.col_triggered_step >= 0).any())


if __name__ == "__main__":
    unittest.main()
