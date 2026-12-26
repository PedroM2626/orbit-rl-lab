"""A plan whose way is blocked later is recorded again along its old run."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
try:
    from mario_rl.env import _find_library

    READY = _find_library(None).is_file()
except (ImportError, FileNotFoundError):
    READY = False


def level(wall, coin=False):
    boxes = [dict(id="floor", position=[0, -0.5, 0], size=[60, 1, 12])]
    if wall:
        boxes.append(dict(id="wall", position=[0, 2, 0], size=[1, 4, 5]))
    star = dict(id="star", kind="star", position=[6, 0.6, 0], radius=0.8)
    items = [star]
    if coin:
        star["requires"] = dict(red_coins=1)
        items.append(dict(id="red", kind="red_coin", position=[2.5, 0.6, 0], radius=0.4))
    return dict(schema_version=1, id="reroute", name="Reroute", spawn=dict(position=[-6, 1, 0], yaw=0),
                bounds=dict(min=[-40, -10, -40], max=[40, 30, 40]), max_steps=900, default_variant="main",
                variants=[dict(id="main", name="Main", goal_star="star")], platforms=boxes,
                collectibles=items)


@unittest.skipUnless(READY, "needs a built native library")
class Reroute(unittest.TestCase):
    def test_a_new_wall_is_walked_around(self):
        import tempfile

        import reroute_recording as reroute

        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old.json", Path(folder) / "new.json"
            old.write_text(json.dumps(level(False)))
            new.write_text(json.dumps(level(True)))
            walk = np.zeros((400, 5), np.float32)
            walk[:, 0] = 1
            record = dict(variant="main", simulation_seed=0)
            _, state, steps = reroute.play(old, record, walk)
            self.assertTrue(state["success"])
            record["controls"] = walk[:steps].tolist()
            self.assertFalse(reroute.play(new, record, walk[:steps])[1]["success"])
            controls, parted = reroute.reroute(record, new, old, 40, 32, 0, [10, 30])
            places, state, steps = reroute.play(new, record, controls)
            self.assertTrue(state["success"])
            self.assertEqual(steps, len(controls))
            self.assertLess(parted, len(controls))
            self.assertGreater(np.abs(places[:, 2]).max(), 2)

    def test_what_the_old_run_took_is_taken_again(self):
        import tempfile

        import reroute_recording as reroute

        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old.json", Path(folder) / "new.json"
            old.write_text(json.dumps(level(False, True)))
            new.write_text(json.dumps(level(True, True)))
            walk = np.zeros((400, 5), np.float32)
            walk[:, 0] = 1
            record, items = dict(variant="main", simulation_seed=0), []
            places, state, steps = reroute.play(old, record, walk, items=items)
            self.assertTrue(state["success"])
            self.assertEqual(items[-1][1], 1)
            guide = reroute.Path3(places, walk[:steps], items)
            end = guide.length[-1]
            self.assertTrue(guide.missing(end, np.array([9, 0, 0]), slack=1))
            self.assertFalse(guide.missing(end, np.array([9, 1, 0]), slack=1))
            self.assertFalse(guide.missing(1, np.array([9, 0, 0]), slack=1))
            record["controls"] = walk[:steps].tolist()
            controls, _ = reroute.reroute(record, new, old, 40, 32, 0, [10, 30])
            _, state, _ = reroute.play(new, record, controls)
            self.assertTrue(state["success"])
            self.assertIn("red", state["collected"])

    def test_waiting_adds_no_length_and_leaving_the_run_is_seen(self):
        from reroute_recording import Path3

        places = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], float)
        guide = Path3(places, np.zeros((3, 5), np.float32))
        self.assertEqual(guide.length.tolist(), [0, 1, 1, 2])
        self.assertEqual(guide.follow(0, np.array([2, 0.5, 0])), 2)
        self.assertIsNone(guide.follow(0, np.array([1, 5, 0])))


if __name__ == "__main__":
    unittest.main()
