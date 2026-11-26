"""Bounded walk shortcuts keep collision/jump boundaries and native validation."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
from mario_rl.env import _find_library
from plan_course import coalesced_walk_end, route_end_candidates, plan
from surface_navigation import TriangleQuery
from verify_sequences import saved_controls


class WalkGeometry(unittest.TestCase):
    def setUp(self):
        self.route = [{"position": [x, .5, 0], "jump": False} for x in (0, 2, 4, 6, 8)]
        self.clear = TriangleQuery(np.array([[[0,-2,-5],[0,-2,5],[20,-2,-5]]], float))

    def test_default_range_and_expanded_walk_cannot_skip_jump_or_height_changes(self):
        original = copy.deepcopy(self.route)
        self.assertEqual(coalesced_walk_end(self.clear, self.route, 1, [0,.5,0]), 1)
        self.assertEqual(coalesced_walk_end(self.clear, self.route, 1, [0,.5,0], 12), 4)
        self.assertEqual(self.route, original)
        self.route[3]["jump"] = True
        self.assertEqual(coalesced_walk_end(self.clear, self.route, 1, [0,.5,0], 12), 2)
        self.route[3]["jump"] = False
        self.route[3]["position"][1] += .5
        self.assertEqual(coalesced_walk_end(self.clear, self.route, 1, [0,.5,0], 12), 2)

    def test_shortcut_stops_before_a_real_wall(self):
        wall = TriangleQuery(np.array([[[5,0,-2],[5,5,-2],[5,0,2]],
                                       [[5,5,-2],[5,5,2],[5,0,2]]], float))
        self.assertEqual(coalesced_walk_end(wall, self.route, 1, [0,.5,0], 12), 2)

    def test_native_lookahead_keeps_fallbacks_and_cannot_skip_a_pole(self):
        self.route[3]["jump"] = True
        self.assertEqual(route_end_candidates(self.clear,self.route,1,[0,.5,0],2.5,8),[4,3,2,1])
        self.route[3]["pole"] = "original_pole"
        self.route[3]["jump"] = False
        self.assertEqual(route_end_candidates(self.clear,self.route,1,[0,.5,0],20,8),[2,1])
        self.assertEqual(coalesced_walk_end(self.clear,self.route,1,[0,.5,0],20),2)

    def test_invalid_distances_are_rejected_before_loading_a_level(self):
        for distance in (0, -1, float("inf"), float("nan")):
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                plan("missing.json", "v", "unused.json", walk_lookahead=distance)
        for cost in (-1, float("inf"), float("nan")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                plan("missing.json", "v", "unused.json", step_cost=cost)
        for lookahead in (0, -1, 2.5, True):
            with self.subTest(lookahead=lookahead), self.assertRaises(ValueError):
                plan("missing.json", "v", "unused.json", route_lookahead=lookahead)
        for distance in (-1, float("inf"), float("nan")):
            with self.subTest(direct_distance=distance), self.assertRaises(ValueError):
                plan("missing.json", "v", "unused.json", direct_interaction_distance=distance)


class NativeWalkLookahead(unittest.TestCase):
    def test_longer_proposals_complete_a_real_floor_route_with_fewer_controls(self):
        library = _find_library(None)
        level = {"schema_version":1, "id":"walk_lookahead_fixture", "name":"Walk lookahead",
                 "spawn":{"position":[0,.45,0]}, "bounds":{"min":[-10,-20,-8],"max":[35,20,8]},
                 "max_steps":900, "default_variant":"v", "variants":[{"id":"v","goal_star":"goal"}],
                 "gravity":{"mode":"uniform","vector":[0,-25,0]},
                 "platforms":[{"id":"floor","shape":"box","position":[10,-.5,0],"size":[48,1,8]}],
                 "collectibles":[{"id":"goal","kind":"star","position":[20,1,0],"radius":.8}]}
        steps = {}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"level.json"
            path.write_text(json.dumps(level),encoding="utf-8")
            for distance, cost, lookahead in ((2.5,.0002,1),(12,.0002,1),(12,.03,1),(2.5,.03,12)):
                output = Path(directory)/f"walk-{distance}-{cost}-{lookahead}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    plan(path,"v",output,library=library,cell=1,max_hops=40,max_replans=0,
                         walk_lookahead=distance,preserve_health=True,step_cost=cost,route_lookahead=lookahead)
                record = json.loads(output.read_text(encoding="utf-8"))
                self.assertTrue(record["validated_native_success"])
                self.assertEqual(record["search_parameters"]["walk_lookahead"],distance)
                self.assertTrue(record["search_parameters"]["preserve_health"])
                self.assertEqual(record["search_parameters"]["step_cost"],cost)
                with BatchEnv(path,variant="v",library=library) as env:
                    for action in saved_controls(record):
                        env.step(action[None])
                        self.assertEqual(env.state()["health"],8)
                    state=env.state()
                    self.assertTrue(state["success"])
                    self.assertEqual(state["deaths"],0)
                steps[distance,cost,lookahead]=record["steps"]
            self.assertLess(steps[12,.0002,1],steps[2.5,.0002,1]*.8)
            self.assertLessEqual(steps[12,.03,1],steps[12,.0002,1])
            self.assertLess(steps[2.5,.03,12],steps[2.5,.0002,1])

    def test_air_pickup_requires_the_actual_item_and_replays_before_the_goal(self):
        level={"schema_version":1,"id":"air_coin_fixture","name":"Air coin",
               "spawn":{"position":[0,.45,0]},"bounds":{"min":[-10,-10,-8],"max":[25,20,8]},
               "gravity":{"mode":"uniform","vector":[0,-25,0]},"max_steps":900,
               "default_variant":"v","variants":[{"id":"v","goal_star":"goal"}],
               "platforms":[{"id":"floor","position":[6,-.5,0],"size":[40,1,8]}],
               "collectibles":[{"id":"coin","kind":"coin","position":[4,3,0],"radius":.6},
                               {"id":"goal","kind":"star","position":[12,1,0],"requires":{"coins":1}}]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"level.json";output=Path(directory)/"air.json"
            path.write_text(json.dumps(level),encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                plan(path,"v",output,cell=1,max_hops=30,max_replans=0,walk_lookahead=12,
                     step_cost=.03,preserve_health=True,allow_air_collectibles=True,
                     direct_interaction_distance=12,route_lookahead=8)
            record=json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(record["validated_native_success"])
            self.assertTrue(any(row.get("collected_target")=="coin" and not row["grounded_endpoint"]
                                for row in record["search_log"]))
            self.assertTrue(any(trial["route_index"] is None
                                and (trial["result"] or {}).get("collected_target")=="coin"
                                for attempt in record["lookahead_attempts"] for trial in attempt["trials"]))
            with BatchEnv(path,variant="v") as env:
                for action in saved_controls(record):
                    env.step(action[None])
                    self.assertEqual(env.state()["health"],8)
                state=env.state()
                self.assertTrue(state["success"])
                self.assertIn("coin",state["collected"])
                self.assertEqual(state["deaths"],0)
