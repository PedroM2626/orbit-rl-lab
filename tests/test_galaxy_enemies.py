"""Offline checks for the enemies and the camera of the Center profile. No game is needed."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from center_profile import camera_path  # noqa: E402
from galaxy_enemies import actor  # noqa: E402

TURNED = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def placed(name, **record):
    return dict(id=name.lower(), name=name, zone="ZoneA", position=[100., 200., 300.], rotation=TURNED,
                record=dict(record))


class PlacedEnemies(unittest.TestCase):
    def test_a_dry_bones_waits_for_its_switch_on_its_rail(self):
        entry = actor(placed("Karon", SW_A=7), rail=[(0, 0, 0), (1, 0, 0)])
        spec = entry["galaxy_actor"]
        self.assertEqual(entry["position"], [1., 2., 3.])
        self.assertEqual((spec["kind"], spec["front"], spec["waits"]), ("karon", [0., 0., 1.], "ZoneA:7"))
        self.assertEqual(spec["rail"], [[0, 0, 0], [1, 0, 0]])
        self.assertNotIn("rail_loop", spec)
        self.assertNotIn("rail", actor(placed("Karon"))["galaxy_actor"])

    def test_a_cannon_takes_the_defaults_of_the_code(self):
        spec = actor(placed("HomingKiller", Obj_arg0=-1, Obj_arg1=-1, SW_APPEAR=1003))["galaxy_actor"]
        self.assertAlmostEqual(spec["start_distance"], 20.)
        self.assertAlmostEqual(spec["turn"], .9997)
        self.assertEqual(spec["appears"], "global:3")
        self.assertFalse({"straight", "wide", "magnum", "scale"} & set(spec))
        spec = actor(placed("MagnumKiller", Obj_arg0=1500, Obj_arg2=1, scale_x=2.))["galaxy_actor"]
        self.assertAlmostEqual(spec["start_distance"], 15.)
        self.assertTrue(spec["magnum"] and spec["straight"])
        self.assertEqual(spec["scale"], 2.)


class Camera(unittest.TestCase):
    def test_the_camera_path_keeps_a_point_a_metre_and_every_turn(self):
        ahead, aside = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        rows = [dict(position=[10. * i, 0., 0.], camera=ahead if i < 25 else aside) for i in range(40)]
        path = camera_path(rows)
        self.assertEqual([p["position"][0] for p in path], [0., 1., 2., 2.5, 3.5])
        self.assertEqual(path[0]["look"], [0., 0., -1.])
        self.assertEqual(path[-1]["look"], [1., 0., 0.])
        json.dumps(path)


if __name__ == "__main__":
    unittest.main()
