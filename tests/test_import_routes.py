import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import import_routes as routes


def level():
    return {"default_variant": "a", "variants": [{"id": "a"}, {"id": "b"}], "waypoints": []}


class RouteTests(unittest.TestCase):
    def test_points_become_ordered_scaled_waypoints_with_yaw_and_anchors(self):
        points = [[0, 0, 0], [0, 0, 100], [100, 50, 100], [100, 50, 300]]
        out = routes.add_route(level(), points, "abc", "r.json", 0.01, 1.0, 0.1, 2, None)
        w = out["waypoints"]
        self.assertEqual([p["id"] for p in w], ["route_000", "route_001", "route_002", "route_003"])
        self.assertAlmostEqual(w[2]["position"][1], 0.5 + routes.BODY_RADIUS)
        self.assertAlmostEqual(w[0]["yaw"], 0.0)                 # +Z
        self.assertAlmostEqual(w[1]["yaw"], math.pi / 2)         # +X
        self.assertAlmostEqual(w[3]["yaw"], 0.0)                 # last point keeps the previous heading
        self.assertEqual([p["spawn"] for p in w], [True, False, True, False])
        self.assertTrue(all(p["ordered"] and p["variants"] == ["a"] for p in w))
        self.assertEqual(out["metadata"]["human_route"]["source_sha256"], "abc")

    def test_default_reward_keeps_total_below_the_star_value(self):
        points = [[i * 100, 0, 0] for i in range(400)]
        out = routes.add_route(level(), points, "x", "r.json", 0.01, 1.0, None, 0, "b")
        total = sum(w["reward"] for w in out["waypoints"])
        self.assertLess(total, routes.STAR_VALUE)
        with self.assertRaises(routes.RouteError):
            routes.add_route(level(), points, "x", "r.json", 0.01, 1.0, 0.05, 0, "b")

    def test_bad_inputs_fail_explicitly(self):
        with self.assertRaises(routes.RouteError):
            routes.add_route(level(), [[0, 0, 0], [1, 0, 0]], "x", "r.json", 0.01, 1.0, 0.1, 0, "missing")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "r.json"
            path.write_text(json.dumps({"waypoints": [[0, 0, "x"], [1, 2, 3]]}))
            with self.assertRaises(routes.RouteError):
                routes.load_points(path, "waypoints")

    def test_reward_route_goes_to_the_level_or_to_one_variant(self):
        points = [[0, 0, 0], [0, 0, 100], [100, 0, 100]]
        whole = routes.add_reward_route(level(), points, "h", "r.json", 0.01, 0.05, 3.0, 12.0, False, None)
        self.assertEqual(len(whole["reward"]["route"]["points"]), 3)
        self.assertAlmostEqual(whole["reward"]["route"]["points"][1][1], routes.BODY_RADIUS)
        one = routes.add_reward_route(level(), points, "h", "r.json", 0.01, 0.05, 3.0, 12.0, True, "b")
        self.assertNotIn("reward", one)
        self.assertTrue(one["variants"][1]["reward"]["route"]["observe"])
        self.assertNotIn("reward", one["variants"][0])
        with self.assertRaises(routes.RouteError):
            routes.add_reward_route(level(), points, "h", "r.json", 0.01, 0.05, 3.0, 12.0, False, "missing")

    def test_heading_agreement_picks_the_yaw_convention(self):
        import math
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        try:
            import check_route
        except ImportError:  # NumPy is optional
            self.skipTest("numpy is not installed")
        yaw = -140.0
        points = [[0, 0, 0]] + [[math.sin(math.radians(yaw)) * 100 * i, 0, math.cos(math.radians(yaw)) * 100 * i] for i in range(1, 25)]
        rows = check_route.heading_agreement(points, yaw)
        self.assertTrue(all(r["forward"] > 0.99 and r["mirrored"] < 0.5 for r in rows))

    def test_publish_refuses_to_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "out.json"
            routes.publish(target, {"a": 1}, False)
            with self.assertRaises(routes.RouteError):
                routes.publish(target, {"a": 2}, False)
            routes.publish(target, {"a": 2}, True)
            self.assertEqual(json.loads(target.read_text())["a"], 2)


if __name__ == "__main__":
    unittest.main()