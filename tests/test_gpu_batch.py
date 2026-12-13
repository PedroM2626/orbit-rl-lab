"""The GPU batch gives what the CPU batch of the same library gives.

Skipped without PyTorch, a CUDA device and the library from `tools/build.ps1 -Gpu`.
`tools/verify_gpu.py` runs the same comparison over every level.
"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from mario_rl import BatchEnv

try:
    import torch

    from mario_rl.gpu import GpuBatchEnv, HostGpuBatchEnv, default_library

    READY = torch.cuda.is_available() and default_library().is_file()
except ImportError:
    READY = False

LEVELS = [
    ("tutorial.json", "main"),
    ("sweet_sweet_original.json", "scenario_1"),
    ("center_of_the_universe.json", "final_battle"),
]
# *_original.json levels are built locally and ignored by git.
LEVELS = [(name, variant) for name, variant in LEVELS if (ROOT / "levels" / name).is_file()]


def actions(rng, count):
    first = np.zeros((count, 5), dtype=np.float32)
    first[:, :2] = rng.uniform(-1, 1, (count, 2))
    first[:, 2:] = rng.random((count, 3)) < (0.3, 0.1, 0.05)
    held = first.copy()
    held[:, 2] = 0
    return first, held


@unittest.skipUnless(READY, "needs CUDA and the library built by tools/build.ps1 -Gpu")
class GpuBatchTest(unittest.TestCase):
    def pair(self, name, variant, count, seed=7):
        gpu = HostGpuBatchEnv(ROOT / "levels" / name, count, variant=variant, seed=seed)
        self.addCleanup(gpu.close)
        cpu = BatchEnv(
            ROOT / "levels" / name, variant=variant, num_envs=count, seed=seed, library=gpu.library
        )
        self.addCleanup(cpu.close)
        cpu.reset(seed=seed)
        return gpu, cpu

    def advance(self, gpu, cpu, rng, decisions, repeat=4):
        for decision in range(decisions):
            first, held = actions(rng, cpu.num_envs)
            obs, reward, term, trunc, _ = gpu.step_repeat(first, held, repeat, decision % 2 == 0)
            cobs, creward, cterm, ctrunc, _ = cpu.step_repeat(first, held, repeat, decision % 2 == 0)
            np.testing.assert_array_equal(obs, cobs)
            np.testing.assert_array_equal(reward, creward)
            np.testing.assert_array_equal(term, cterm)
            np.testing.assert_array_equal(trunc, ctrunc)
            done = cterm | ctrunc
            if done.any():
                gpu.reset_done(done, seed=decision)
                cpu.reset_done(done, seed=decision)

    def test_steps_rays_and_states_match_the_cpu(self):
        for name, variant in LEVELS:
            with self.subTest(level=name):
                gpu, cpu = self.pair(name, variant, 96)
                np.testing.assert_array_equal(gpu.observations, cpu.observations)
                self.advance(gpu, cpu, np.random.default_rng(1), 25)
                np.testing.assert_array_equal(gpu.sense_body(None, 20.0), cpu.sense_body(None, 20.0))
                for index in (0, 31, 95):
                    self.assertEqual(gpu.state(index), cpu.state(index))

    def test_ray_cache_tracks_in_place_changes_and_range(self):
        gpu, cpu = self.pair(*LEVELS[0], 8)
        rays = np.array([[0, -1, 0], [0, 1, 0]], dtype=np.float32)
        for distance in (20.0, 3.0, 20.0):
            np.testing.assert_array_equal(gpu.sense_body(rays, distance), cpu.sense_body(rays, distance))
        rays *= -1
        np.testing.assert_array_equal(gpu.sense_body(rays, 20.0), cpu.sense_body(rays, 20.0))

    def test_restored_snapshots_match_the_cpu(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 64)
        rng = np.random.default_rng(2)
        self.advance(gpu, cpu, rng, 10)
        taken = [(gpu.snapshot(i), cpu.snapshot(i)) for i in (3, 17)]
        self.advance(gpu, cpu, rng, 10)
        for k, (mine, theirs) in enumerate(taken):
            mask = np.arange(64) % 2 == k
            gpu.restore(mine, mask)
            cpu.restore(theirs, mask)
        np.testing.assert_array_equal(gpu.observations, cpu.observations)
        self.advance(gpu, cpu, rng, 10)
        self.assertEqual(gpu.state(10), cpu.state(10))

    def test_a_cpu_state_uploads_and_continues_alike(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 8)
        rng = np.random.default_rng(3)
        for _ in range(8):
            first, held = actions(rng, 8)
            cpu.step_repeat(first, held, 4)
        device = gpu._gpu
        for index in range(8):
            device.upload(index, cpu, slot=index)
        for index in range(8):
            self.assertEqual(gpu.state(index), cpu.state(index))
        for _ in range(8):
            first, held = actions(rng, 8)
            obs, reward, *_ = gpu.step_repeat(first, held, 4)
            cobs, creward, *_ = cpu.step_repeat(first, held, 4)
            np.testing.assert_array_equal(obs, cobs)
            np.testing.assert_array_equal(reward, creward)

    def test_long_episodes_stay_within_their_blocks(self):
        name, variant = LEVELS[-1]
        gpu = GpuBatchEnv(ROOT / "levels" / name, 32, variant=variant, seed=4)
        self.addCleanup(gpu.close)
        rng = np.random.default_rng(4)
        _, block = gpu.device_bytes
        for _ in range(200):
            first, held = actions(rng, 32)
            gpu.step_repeat(first, held, 8)
        self.assertLess(max(gpu.used_bytes(i) for i in range(32)), block // 2)

    def test_replay_clones_use_no_more_block_as_they_appear(self):
        # Ten clones, one more each second. Mario runs straight, so none reaches him.
        level = {
            "schema_version": 1,
            "id": "clone_blocks",
            "name": "Replay clones",
            "spawn": {"position": [0.0, 0.45, 0.0]},
            "bounds": {"min": [-300.0, -50.0, -300.0], "max": [300.0, 100.0, 300.0]},
            "max_steps": 3600,
            "platforms": [
                {"id": "floor", "position": [0.0, -0.5, 0.0], "size": [400.0, 1.0, 400.0]}
            ],
            "clones": [
                {"id": f"echo{i}", "delay_seconds": i + 1.0, "radius": 0.5, "kind": "kill"}
                for i in range(10)
            ],
        }
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)  # Reading a state loads the level again.
        path = Path(folder.name) / "clones.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        gpu, cpu = self.pair(path, "", 4)
        forward = np.tile(np.float32([0, 1, 0, 0, 0]), (4, 1))
        used = []
        for _ in range(150):
            obs, _, term, trunc, _ = gpu.step_repeat(forward, forward, 4)
            np.testing.assert_array_equal(obs, cpu.step_repeat(forward, forward, 4)[0])
            self.assertFalse((term | trunc).any())
            used.append(gpu._gpu.used_bytes(0))
        self.assertEqual(len(gpu.state(0)["clone_positions"]), 10)
        self.assertEqual(gpu.state(0), cpu.state(0))
        self.assertEqual(max(used), used[0])

    def test_camera_images_and_feature_observations_match_the_cpu(self):
        for name, variant in LEVELS:
            with self.subTest(level=name):
                gpu, cpu = self.pair(name, variant, 12)
                self.advance(gpu, cpu, np.random.default_rng(5), 6)
                for size, channels in ((64, 1), (84, 3)):
                    np.testing.assert_array_equal(
                        gpu.render(size, size, channels), cpu.render(size, size, channels)
                    )
                np.testing.assert_array_equal(gpu.state_features(), cpu.state_features())
                np.testing.assert_array_equal(gpu.avatar_features(), cpu.avatar_features())

    def test_only_open_gpu_snapshots_are_restored(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 4)
        with self.assertRaisesRegex(ValueError, "GPU snapshot"):
            gpu.restore(cpu.snapshot(0))
        rng = np.random.default_rng(6)
        self.advance(gpu, cpu, rng, 4)
        mine, theirs = gpu.snapshot(1), cpu.snapshot(1)
        self.advance(gpu, cpu, rng, 4)
        # Closing a snapshot applies the restore still queued for it.
        gpu.restore(mine)
        mine.close()
        cpu.restore(theirs)
        np.testing.assert_array_equal(gpu.observations, cpu.observations)
        with self.assertRaisesRegex(ValueError, "GPU snapshot"):
            gpu.restore(mine)

    def test_snapshots_keep_the_moment_they_were_asked_for(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 6)
        other, twin = self.pair(name, variant, 6, seed=8)
        rng = np.random.default_rng(7)
        self.advance(gpu, cpu, rng, 5)
        # The copies are made together, before the next change of state.
        mine = [gpu.snapshot(env) for env in range(6)]
        theirs = [cpu.snapshot(env) for env in range(6)]
        dropped = gpu.snapshot(0)
        dropped.close()
        # Another batch of the level may restore one before this batch moves on.
        other.restore(mine[2])
        twin.restore(theirs[2])
        np.testing.assert_array_equal(other.observations, twin.observations)
        self.advance(gpu, cpu, rng, 5)
        for env in range(6):
            gpu.restore(mine[env], np.arange(6) == env)
            cpu.restore(theirs[env], np.arange(6) == env)
        np.testing.assert_array_equal(gpu.observations, cpu.observations)
        self.advance(gpu, cpu, rng, 5)
        # A batch may close while its snapshots are still pending.
        kept = other.snapshot(1)
        expected = twin.snapshot(1)
        other.close()
        gpu.restore(kept)
        cpu.restore(expected)
        np.testing.assert_array_equal(gpu.observations, cpu.observations)

    def test_states_fetched_together_match_single_ones(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 5)
        rng = np.random.default_rng(8)
        self.advance(gpu, cpu, rng, 6)
        for env in range(5):
            self.assertEqual(gpu.state(env), cpu.state(env))
        inner = gpu._gpu
        inner.prefetch(range(5))
        for env in range(5):
            self.assertEqual(inner.state(env), cpu.state(env))
        # A step forgets what was fetched.
        self.advance(gpu, cpu, rng, 3)
        self.assertEqual(inner.state(3), cpu.state(3))

    def test_tensor_views_apply_queued_restores(self):
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 6)
        rng = np.random.default_rng(9)
        mine, theirs = gpu.snapshot(2), cpu.snapshot(2)
        self.advance(gpu, cpu, rng, 5)
        gpu.restore(mine)
        cpu.restore(theirs)
        np.testing.assert_array_equal(gpu.observations_tensor.cpu().numpy(), cpu.observations)
        self.advance(gpu, cpu, rng, 5)
        gpu.restore(mine)
        cpu.restore(theirs)
        np.testing.assert_array_equal(
            gpu.sense_body_tensor(None, 20.0).cpu().numpy(), cpu.sense_body(None, 20.0)
        )

    def test_sweet_trainer_features_built_on_the_gpu_match_numpy(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import train_sweet_pure_rl as trainer

        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 32)
        self.advance(gpu, cpu, np.random.default_rng(10), 12)
        self.addCleanup(setattr, trainer, "MASK", trainer.MASK)
        for trainer.MASK in (False, True):
            on_device = trainer.Featurizer(32, 3000)(gpu).cpu().numpy()
            on_host = trainer.Featurizer(32, 3000)(cpu)
            self.assertEqual(on_device.shape, (32, trainer.FEATURE_DIM))
            np.testing.assert_allclose(on_device, on_host, rtol=0, atol=1e-5)

    def test_native_outputs_ignore_default_dtype_and_wait_for_side_stream(self):
        old = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, old)
        torch.set_default_dtype(torch.float64)
        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 32)
        self.assertEqual(gpu.observations_tensor.dtype, torch.float32)
        self.assertEqual(gpu._gpu.rewards.dtype, torch.float32)
        self.assertEqual(gpu.sense_body_tensor().dtype, torch.float32)
        self.assertEqual(gpu._gpu.state_features().dtype, torch.float32)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.advance(gpu, cpu, np.random.default_rng(12), 5)
        stream.synchronize()
        with self.assertRaises(ValueError):
            gpu._gpu.reset_done([True])

    def test_sunshine_features_stay_on_device_and_preserve_raw_observations(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import train_sunshine_secret_pure_rl as trainer

        name, variant = LEVELS[0]
        gpu, cpu = self.pair(name, variant, 32)
        self.advance(gpu, cpu, np.random.default_rng(10), 12)
        self.addCleanup(setattr, trainer, "MASK", trainer.MASK)
        feat = trainer.Featurizer(32, 3000)
        raw = gpu.observations_tensor.clone()
        for trainer.MASK in (False, True):
            actual = feat(gpu)
            self.assertTrue(actual.is_cuda)
            np.testing.assert_allclose(actual.cpu().numpy(), feat(cpu), rtol=0, atol=2e-5)
            torch.testing.assert_close(gpu.observations_tensor, raw, rtol=0, atol=0)

    def test_reset_flags_and_cross_library_handles(self):
        from unittest.mock import patch

        name, variant = LEVELS[0]
        host, cpu = self.pair(name, variant, 4)
        gpu = host._gpu
        mask = torch.tensor([True, False, True, False], device=gpu.device)
        gpu._terminated.fill_(1)
        gpu._truncated.fill_(1)
        gpu.reset_done(mask)
        torch.testing.assert_close(gpu.terminated, ~mask)
        torch.testing.assert_close(gpu.truncated, ~mask)
        snap = gpu.snapshot(0)
        self.addCleanup(snap.close)
        with patch.object(snap, "_lib") as other:
            other._handle = -1
            with self.assertRaisesRegex(ValueError, "same native library"):
                gpu.restore(snap, mask)
        with patch.object(cpu, "_lib") as other:
            other._handle = -1
            with self.assertRaisesRegex(ValueError, "same native library"):
                gpu.upload(0, cpu)
            with self.assertRaisesRegex(ValueError, "same native library"):
                gpu.download(0, cpu)
        with self.assertRaisesRegex(ValueError, "mask shape"):
            gpu.restore(snap, [True, False])
        gpu.restore(snap, ~mask)
        self.assertFalse(gpu.terminated.any() or gpu.truncated.any())

    def test_bad_arguments_are_refused(self):
        gpu = GpuBatchEnv(ROOT / "levels/tutorial.json", 4)
        self.addCleanup(gpu.close)
        rows = np.zeros((4, 5), np.float32)
        with self.assertRaises(Exception):
            gpu.step_repeat(rows, rows, 0)
        with self.assertRaises(ValueError):
            gpu.step_repeat(rows[:3], rows[:3], 1)
        with self.assertRaises(ValueError):
            gpu.sense_body(np.zeros((1, 2), np.float32))
        with self.assertRaisesRegex(Exception, "out of range"):
            gpu.used_bytes(4)


if __name__ == "__main__":
    unittest.main()
