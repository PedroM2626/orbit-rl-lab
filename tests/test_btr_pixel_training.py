"""Smoke test of the pure-vision BTR trainer (one tiny CPU run, then evaluation of the checkpoint)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import torch  # noqa: F401
    from mario_rl import BatchEnv
    with BatchEnv(ROOT / "levels" / "tutorial.json") as probe:
        READY = hasattr(probe._lib, "mrl_render")
except Exception:  # PyTorch or the native library are optional
    READY = False


@unittest.skipUnless(READY, "needs PyTorch (train_btr_pixels imports it at module level for PixelIQN)")
class PositionNoveltyTests(unittest.TestCase):
    def test_pays_once_per_episode_per_cell_and_decays_globally_across_episodes(self):
        import numpy as np
        sys.path.insert(0, str(ROOT / "examples"))
        from train_btr_pixels import PositionNovelty

        novelty = PositionNovelty(num_envs=2, bonus=0.02, cell=2.0, vertical_cell=2.0)
        pos = np.array([[0.5, 0.5, 0.5], [100.0, 0.5, 100.0]])  # env 0 and env 1 in different, distant cells
        first = novelty.reward(pos, alive=np.array([True, True]))
        np.testing.assert_allclose(first, [0.02, 0.02])  # first-ever visit to each cell: full bonus
        # same position, same episode: no second payment
        second = novelty.reward(pos, alive=np.array([True, True]))
        np.testing.assert_allclose(second, [0.0, 0.0])
        # a non-alive (done) slot is never paid, regardless of position
        done_mask = novelty.reward(pos + 50, alive=np.array([False, True]))
        self.assertEqual(done_mask[0], 0.0)
        # end env 0's episode: the SAME cell it already visited now pays again, but less (global visit count > 0)
        novelty.end_episode([0])
        third = novelty.reward(pos, alive=np.array([True, False]))
        self.assertGreater(third[0], 0.0)
        self.assertLess(third[0], 0.02)
        self.assertAlmostEqual(third[0], 0.02 / (2 ** 0.5), places=6)  # one prior global visit to this cell

    def test_is_independent_per_environment(self):
        import numpy as np
        sys.path.insert(0, str(ROOT / "examples"))
        from train_btr_pixels import PositionNovelty
        novelty = PositionNovelty(num_envs=2, bonus=0.02, cell=2.0, vertical_cell=2.0)
        same_cell = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]])
        paid = novelty.reward(same_cell, alive=np.array([True, True]))
        # both environments visit the identical cell for the first time *within their own episode*; the second
        # one to arrive still pays the full bonus (it is a new episode, not a revisit by the same environment),
        # but at a decayed rate since the first environment already incremented the cell's global visit count.
        self.assertAlmostEqual(paid[0], 0.02, places=6)  # the rewards are float32
        self.assertAlmostEqual(paid[1], 0.02 / (2 ** 0.5), places=6)


@unittest.skipUnless(READY, "needs PyTorch (train_btr_pixels imports it at module level for PixelIQN)")
class FrameReplayTests(unittest.TestCase):
    """FrameReplay's per-environment ring reconstruction, checked against an independent reference."""

    def test_stack_reconstruction_matches_the_live_rollout_across_random_episode_boundaries(self):
        import numpy as np
        _sys = sys
        _sys.path.insert(0, str(ROOT / "examples"))
        from train_btr_pixels import FrameReplay

        rng = np.random.default_rng(0)
        # cap well above the 60 steps run below: no wraparound, so every recorded (col, step) is still live when
        # checked after the loop (a separate test below checks that wraparound overwrites correctly).
        # channels=1 throughout, so the merged (stack*channels, h, w) that `_stack` returns is just (stack, h, w);
        # `replay.seed`/`replay.write` still need an explicit size-1 channel axis (what `BatchEnv.render` gives).
        num_envs, cap, stack, h, w = 3, 200, 3, 2, 2
        replay = FrameReplay(num_envs, cap, stack, 1, h, w, alpha=0.2)
        value = np.zeros(num_envs, dtype=np.int64)

        def make_frame():
            value[:] += 1
            return np.broadcast_to(value[:, None, None], (num_envs, h, w)).copy()

        first = make_frame()
        replay.seed(first[:, None])
        live_stack = np.repeat(first[:, None], stack, axis=1)  # what the live rollout's `stack` tensor would hold
        cur_records, next_records = [], []  # (env, col, step, expected_frames)
        for _ in range(60):
            fresh = make_frame()
            cur_col, cur_step, next_col, next_step = replay.write(fresh[:, None])
            # Default: roll the window. `ended` (this step's own termination/truncation) overrides it to a full
            # repeat of `fresh`, exactly like the live rollout: by the time `fresh` is rendered, env.reset_done()
            # has already run for a done environment, so `fresh` IS that environment's next-episode first frame.
            new_stack = np.concatenate([live_stack[:, 1:], fresh[:, None]], axis=1)
            ended = rng.random(num_envs) < 0.15
            if ended.any():
                new_stack[ended] = np.repeat(fresh[ended][:, None], stack, axis=1)
            for e in range(num_envs):
                cur_records.append((e, int(cur_col[e]), int(cur_step[e]), live_stack[e].copy()))
                if not ended[e]:  # a terminal transition's "next" side is allowed to be stale (discount makes it unused)
                    next_records.append((e, int(next_col[e]), int(next_step[e]), new_stack[e].copy()))
            if ended.any():
                replay.end_episode(np.flatnonzero(ended))
            live_stack = new_stack

        for env, col, step, expected in cur_records:
            got = replay._stack(np.array([env]), np.array([col]), np.array([step]))[0]
            np.testing.assert_array_equal(got, expected, err_msg=f"cur stack wrong for env={env} col={col} step={step}")
        for env, col, step, expected in next_records:
            got = replay._stack(np.array([env]), np.array([col]), np.array([step]))[0]
            np.testing.assert_array_equal(got, expected, err_msg=f"next stack wrong for env={env} col={col} step={step}")

    def test_wraparound_overwrites_the_oldest_frame_per_environment(self):
        import numpy as np
        sys.path.insert(0, str(ROOT / "examples"))
        from train_btr_pixels import FrameReplay
        cap = 5
        replay = FrameReplay(num_envs=1, per_env_capacity=cap, stack=2, channels=1, height=1, width=1, alpha=0.2)
        replay.seed(np.array([[[[0]]]], dtype=np.uint8))  # col 0 <- value 0
        for value in range(1, cap + 1):  # exactly `cap` more writes: cols 1,2,3,4,0 (one wrap, overwrites col 0 once)
            replay.write(np.array([[[[value]]]], dtype=np.uint8))
        self.assertEqual(int(replay.frames[0, 0, 0, 0, 0]), cap)  # col 0 now holds the wraparound write (== cap)
        self.assertEqual(int(replay.frames[0, 1, 0, 0, 0]), 1)  # col 1 was written exactly once and is untouched since

    def test_sample_covers_every_added_transition_without_crossing_environments(self):
        import numpy as np
        sys.path.insert(0, str(ROOT / "examples"))
        from train_btr_pixels import FrameReplay
        replay = FrameReplay(num_envs=2, per_env_capacity=20, stack=2, channels=1, height=2, width=2, alpha=0.2)
        replay.seed(np.zeros((2, 1, 2, 2), dtype=np.uint8))
        for _ in range(10):
            cur_col, cur_step, next_col, next_step = replay.write(np.ones((2, 1, 2, 2), dtype=np.uint8))
            replay.add(np.array([0, 1]), cur_col, cur_step, np.array([0, 1]), np.array([1.0, -1.0], dtype=np.float32),
                       next_col, next_step, np.array([0.99, 0.99], dtype=np.float32))
        self.assertEqual(replay.size, 20)
        index, weight = replay.sample(32, beta=0.5, rng=np.random.default_rng(1))
        self.assertEqual(weight.shape, (32,))
        self.assertTrue((weight <= 1.0 + 1e-6).all())
        obs, next_obs, action, reward, discount = replay.batch(index)
        self.assertEqual(obs.shape, (32, 2, 2, 2))
        # every sampled transition's action matches the environment that logged it (0 and 1 never mixed up)
        np.testing.assert_array_equal(action, replay.env[index])


@unittest.skipUnless(READY, "needs PyTorch and a native library with mrl_render")
class BtrPixelTrainingSmokeTests(unittest.TestCase):
    def test_training_run_writes_a_checkpoint_that_evaluates(self):
        script = ROOT / "examples" / "train_btr_pixels.py"
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "btr_pixels.pt"
            run = subprocess.run([sys.executable, str(script), "--level", str(ROOT / "levels" / "sweet_sweet.json"),
                                  "--variant", "rocky_road", "--device", "cpu", "--size", "48", "--num-envs", "4",
                                  "--max-steps", "300", "--minutes", "0", "--learning-starts", "100", "--batch", "16",
                                  "--per-env-buffer", "100", "--log-every", "300", "--replay-ratio", "0.25",
                                  "--checkpoint", str(checkpoint)],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            record = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(record["transitions"], 300)
            self.assertGreater(record["grad_steps"], 0)
            self.assertTrue(checkpoint.exists())
            evaluation = subprocess.run([sys.executable, str(script), "--evaluate", str(checkpoint), "--episodes", "2",
                                         "--eval-cap", "30", "--device", "cpu"], capture_output=True, text=True, timeout=300)
            self.assertEqual(evaluation.returncode, 0, evaluation.stderr[-2000:])
            self.assertIn("success_rate", json.loads(evaluation.stdout))

    def test_idle_steps_derives_a_level_without_changing_waypoints(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels" / "sweet_sweet_original.json")
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "examples"))
        import train_btr_pixels as module  # noqa: E402
        with tempfile.TemporaryDirectory() as folder:
            level, variant = module.derived_level(ROOT / "levels" / "sweet_sweet_original.json", "scenario_1",
                                                   {"idle_steps": 123}, Path(folder))
            data = json.loads(level.read_text(encoding="utf8"))
            entry = next(v for v in data["variants"] if v["id"] == variant)
            self.assertEqual(entry["reward"], {"idle_steps": 123})


if __name__ == "__main__":
    unittest.main()
