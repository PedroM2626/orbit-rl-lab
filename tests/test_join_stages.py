import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from test_editor_server import Served, load_server

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("join_stages", ROOT / "tools/join_stages.py")
join_stages = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(join_stages)


def authored(profile, **more):
    """A 20 m floor with a coin, a switch that shows a block, and a star; every name is the same in each stage."""
    def slab(name, position, half, **extra):
        x, y, z = half
        corners = [[-x, y, -z], [x, y, -z], [x, y, z], [-x, y, z]]
        return {"id": name, "position": position, "rotation": [0, 0, 0], "vertices": corners,
                "triangles": [[0, 2, 1], [0, 3, 2]], **extra}
    return {"schema_version": 1, "id": f"test_{profile}", "name": profile, "physics_profile": profile,
            "spawn": {"position": [3, 5.6, 2], "yaw": 0}, "bounds": {"min": [-20, -10, -20], "max": [40, 40, 20]},
            "max_steps": 600, "default_variant": "a", "gravity": {"mode": "uniform", "vector": [0, -28, 0]},
            "variants": [{"id": "a", "name": "A", "goal_star": "star"}, {"id": "b", "name": "B", "goal_star": "star"}],
            "meshes": [slab("floor", [10, 5, 0], [10, 0, 10]),
                       slab("block", [10, 6, 6], [1, 0, 1], require_signal="on"),
                       slab("lift", [10, 6, 0], [1, 0, 1],
                            motion={"kind": "rotate", "axis": [0, 1, 0], "speed": 0, "path": [[10, 6, 0], [10, 9, 0]], "path_speed": 1})],
            "switch_areas": [{"id": "area", "signal": "on", "shape": "box", "position": [10, 6, 0], "rotation": [0, 0, 0],
                              "size": [2, 2, 2], "mode": "latch"}],
            "collectibles": [{"id": "coin", "kind": "coin", "position": [6, 5.6, 0], "variants": ["a"]},
                             {"id": "star", "kind": "star", "position": [16, 5.6, 0]}], **more}


def run(simulation, level, actions, spawn=None):
    if spawn:
        level = {**level, "spawn": spawn, "variants": [{**v, "spawn": spawn} for v in level["variants"]]}
    states = [simulation.start(level, level["default_variant"])]
    for action in actions:
        states.append(simulation.step([float(x) for x in action], 4)["state"])
    simulation.close()
    return states


class JoinStagesTests(unittest.TestCase):
    def test_names_signals_and_points_of_each_stage_stay_apart(self):
        source = authored("mario64")
        level, notes = join_stages.join([(source, "a"), (source, "b")])
        for kind in ("meshes", "switch_areas", "collectibles"):
            names = [o["id"] for o in level[kind]]
            self.assertEqual(len(names), len(set(names)))
        self.assertEqual([m["id"] for m in level["meshes"]], ["s1_floor", "s1_block", "s1_lift", "s2_floor", "s2_block", "s2_lift"])
        self.assertEqual([m.get("require_signal") for m in level["meshes"]], [None, "s1_on", None, None, "s2_on", None])
        self.assertEqual([a["signal"] for a in level["switch_areas"]], ["s1_on", "s2_on"])
        self.assertEqual([c["id"] for c in level["collectibles"]], ["s1_coin", "joined_goal"])  # the coin is in "a" alone
        for index, note in enumerate(notes):
            offset = [a - b for a, b in zip(note["start"], source["spawn"]["position"])]
            self.assertTrue(all(x % join_stages.STEP == 0 for x in offset))
            floor, _, lift = level["meshes"][3 * index: 3 * index + 3]
            self.assertEqual(floor["position"], [a + b for a, b in zip([10, 5, 0], offset)])
            self.assertEqual(lift["motion"]["path"][1], [a + b for a, b in zip([10, 9, 0], offset)])
            self.assertEqual(lift["motion"]["axis"], [0, 1, 0])
            self.assertEqual(floor["vertices"], source["meshes"][0]["vertices"])
        self.assertGreaterEqual(notes[1]["start"][0] - notes[0]["end"][0], join_stages.GAP)
        self.assertEqual(source, authored("mario64"))  # the levels given stay as they were

    def test_the_ways_of_dangers_move_with_their_stage(self):
        for kind, item in (("hazards", {"electric_rail": {"path": [[1, 2, 3]], "posts": [[4, 5, 6]]}}),
                           ("hazards", {"lava_prominence": {"path": [[1, 2, 3]], "start_direction": [0, 1, 0]}}),
                           ("enemies", {"galaxy_actor": {"rail": [[1, 2, 3]], "front": [0, 1, 0]}})):
            (name, rules), = item.items()
            moved = join_stages.place(kind, {"id": "x", "position": [0, 0, 0], **item}, [16, 0, 32], "")[name]
            for key, points in rules.items():
                there = [[x + 16, y, z + 32] for x, y, z in points] if isinstance(points[0], list) else points
                self.assertEqual(moved[key], there)

    def test_each_body_has_its_link_and_only_items_it_can_take(self):
        galaxy, n64 = authored("galaxy"), authored("mario64")
        galaxy["collectibles"].append({"id": "bee", "kind": "bee_mushroom", "position": [8, 5.6, 0]})
        level, _ = join_stages.join([(galaxy, "a"), (n64, "a")], body=0)
        self.assertEqual((len(level["launchers"]), "warps" in level), (1, False))
        self.assertIn("s1_bee", [c["id"] for c in level["collectibles"]])
        level, notes = join_stages.join([(galaxy, "a"), (n64, "a")], body=1)
        self.assertEqual((len(level["warps"]), "launchers" in level), (1, False))
        self.assertNotIn("s1_bee", [c["id"] for c in level["collectibles"]])
        self.assertIn("items left out: bee_mushroom", notes[0]["lost"])

    def test_a_planet_does_not_pull_in_the_next_stage(self):
        planet = authored("galaxy", gravity_fields=[{"id": "all", "kind": "point", "center": [0, 0, 0], "strength": 28.0,
                                                     "radius": 5.0, "region_shape": "unlimited"}])
        level, notes = join_stages.join([(planet, "a"), (authored("galaxy"), "a")])
        first, second = level["gravity_fields"]
        self.assertEqual(first["region_shape"], "box")
        reach = first["region_center"][0] + first["half_extents"][0]
        self.assertLess(reach, second["region_center"][0] - second["half_extents"][0])
        self.assertLess(reach, notes[1]["start"][0])
        self.assertEqual(second["vector"], [0.0, -28.0, 0.0])

    def test_refuses_what_cannot_be_joined(self):
        level = authored("mario64")
        for stages, body in (([(level, "a")], 0), ([(level, "a"), (level, "none")], 0), ([(level, "a"), (level, "a")], 2),
                             ([(level, "a"), ({**level, "collectibles": []}, "a")], 0)):
            with self.assertRaises(ValueError):
                join_stages.join(stages, body=body)

    def test_server_joins_files_and_keeps_an_older_course(self):
        with tempfile.TemporaryDirectory() as folder:
            for profile in ("galaxy", "mario64"):
                (Path(folder) / f"{profile}.json").write_text(json.dumps(authored(profile)), encoding="utf-8")
            module = load_server()
            module.EditorHandler.levels_dir = Path(folder)
            with Served(module) as server:
                _, listing = server.call("/api/levels")
                self.assertEqual({(x["game"], x["joinable"], len(x["variants"])) for x in listing["levels"]},
                                 {("galaxy", True, 2), ("mario64", True, 2)})
                body = {"name": "My mix!", "body": 1, "stages": [{"file": "galaxy.json", "variant": "a"}, {"file": "mario64.json", "variant": "b"}]}
                status, made = server.call("/api/join", body)
                self.assertEqual((status, made["file"], len(made["stages"])), (200, "joined/my_mix_original.json", 2))
                self.assertEqual(server.call("/api/join", body)[0], 400)
                self.assertEqual(server.call("/api/join", {**body, "replace": True})[0], 200)
                self.assertEqual(server.call("/api/join", {**body, "name": "x", "stages": [{"file": "../x.json"}] * 2})[0], 400)
                self.assertEqual(server.call("/api/join", {"name": "x"})[0], 400)
                _, listing = server.call("/api/levels")
                self.assertFalse(next(x for x in listing["levels"] if x["file"].startswith("joined/"))["joinable"])

    def test_simulator_runs_a_joined_stage_as_it_runs_it_alone(self):
        simulation = load_server().Simulation()
        try:
            simulation.load_library()
        except ValueError as error:
            self.skipTest(str(error))
        walk = [[1, 0, k % 5 == 0, 0, 0] for k in range(12)]
        for body in ("mario64", "mario64_ds", "sunshine", "galaxy"):
            with self.subTest(body=body):
                own, other = authored(body), authored("galaxy" if body != "galaxy" else "sunshine")
                level, notes = join_stages.join([(other, "a"), (own, "a")], body=1)
                offset = [a - b for a, b in zip(notes[1]["start"], own["spawn"]["position"])]
                alone = run(simulation, own, walk)
                joined = run(simulation, level, walk, {"position": notes[1]["start"], "yaw": 0})
                self.assertGreater(math.dist(alone[0]["position"], alone[-1]["position"]), 1)
                for a, b in zip(alone, joined):
                    self.assertLess(math.dist(a["position"], [x - o for x, o in zip(b["position"], offset)]), 0.01)
                taps = [[0, 0, 0, 0, k % 2 == 0] for k in range(80)]
                states = run(simulation, level, taps, {"position": notes[0]["end"], "yaw": 0})
                self.assertLess(min(math.dist(s["position"], notes[1]["start"]) for s in states), 3)


if __name__ == "__main__":
    unittest.main()
