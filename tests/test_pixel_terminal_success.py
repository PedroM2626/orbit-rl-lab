"""Terminal wins/losses must remain correct when shaped reward is misleading."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples")]
TORCH = importlib.util.find_spec("torch") is not None
READY = False
if TORCH:
    import torch
    from mario_rl import BatchEnv
    from mario_rl.terminal import native_successes
    from train_btr_pixels import PixelIQN, evaluate

    try:
        with BatchEnv(ROOT / "levels/tutorial.json") as probe:
            READY = hasattr(probe._lib, "mrl_render")
    except FileNotFoundError:
        pass


@unittest.skipUnless(READY, "needs native library and optional PyTorch")
class PixelSuccess(unittest.TestCase):
    def test_native_wins_and_losses_override_reward_thresholds_and_eval_keeps_rng(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for win in (True, False):
                    data = {
                        "schema_version": 1,
                        "id": "reward_event",
                        "name": "Terminal reward event",
                        "spawn": {"position": [0, 0.45, 0]},
                        "bounds": {"min": [-20] * 3, "max": [20] * 3},
                        "max_steps": 1,
                        "platforms": [
                            {
                                "id": "floor",
                                "position": [0, -0.5, 0],
                                "size": [30, 1, 30],
                            }
                        ],
                        "waypoints": [
                            {
                                "id": "shaping",
                                "position": [0, 0.45, 0],
                                "radius": 1,
                                "reward": -100 if win else 100,
                            }
                        ],
                        "collectibles": [
                            {
                                "id": "star",
                                "kind": "star",
                                "position": [0 if win else 8, 0.45, 0],
                            }
                        ],
                        "variants": [{"id": "main", "goal_star": "star"}],
                        "default_variant": "main",
                    }
                    level = root / f"{win}.json"
                    level.write_text(json.dumps(data))
                    with BatchEnv(level, num_envs=2) as env:
                        _, reward, term, trunc, _ = env.step(
                            np.zeros((2, 5), np.float32)
                        )
                        self.assertTrue(((reward < 20) if win else (reward > 20)).all())
                        self.assertEqual(
                            native_successes(env, term | trunc).tolist(), [win, win]
                        )
                    model = PixelIQN(4, 36, 21, 16)
                    checkpoint = root / f"{win}.pt"
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "args": {
                                "channels": 1,
                                "stack": 4,
                                "size": 36,
                                "hidden": 16,
                            },
                            "level": str(level),
                            "variant": "main",
                            "transitions": 0,
                        },
                        checkpoint,
                    )
                    torch.manual_seed(19)
                    before = torch.get_rng_state().clone()
                    result = evaluate(checkpoint, 2, 7, "cpu", 20)
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    self.assertEqual(result["successes"], 2 if win else 0)
                    self.assertEqual(result["externally_capped"], 0)
                    self.assertEqual(result["start"], "full_spawn")
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
