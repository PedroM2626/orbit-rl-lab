"""Rainbow Ride object importer: helpers and, when the decompilation checkout is present, the full import."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import import_sm64 as static  # noqa: E402
import import_sm64_rr as rr  # noqa: E402

SOURCE = ROOT / "local_assets" / "sm64_source"


class HelperTests(unittest.TestCase):
    def test_bparam_packs_bytes_from_the_top(self):
        constants = static.IntegerConstants("")
        self.assertEqual(rr.bparam("BPARAM1(0x03) | BPARAM2(0x01)", constants), 0x03010000)
        self.assertEqual(rr.bparam("BPARAM2(0x56)", constants), 0x560000)
        self.assertEqual(rr.bparam("0", constants), 0)
        self.assertEqual((rr.bparam("BPARAM1(0x02) | BPARAM2(0x56)", constants) >> 16) & 0xFFFF, 0x0256)

    def test_signed16_wraps_like_the_donut_table(self):
        self.assertEqual(rr.signed16(0xF7D7), -2089)
        self.assertEqual(rr.signed16(0x0B4C), 2892)

    def test_trajectories_and_collision_symbols_are_read_from_source_files(self):
        with tempfile.TemporaryDirectory() as folder:
            area = Path(folder) / "areas" / "1"
            area.mkdir(parents=True)
            (area / "trajectory.inc.c").write_text(
                "const Trajectory rr_seg7_trajectory_X[] = {\n TRAJECTORY_POS(0, /*pos*/  1, -2, 3),\n"
                " TRAJECTORY_POS(1, /*pos*/ 4, 5, -6),\n TRAJECTORY_END(),\n};\n")
            (Path(folder) / "block").mkdir()
            (Path(folder) / "block" / "collision.inc.c").write_text("const Collision rr_seg7_collision_block[] = {\n COL_INIT(),\n};\n")
            self.assertEqual(rr.trajectories(Path(folder)), {"rr_seg7_trajectory_X": [[1, -2, 3], [4, 5, -6]]})
            self.assertEqual(rr.collision_symbols(Path(folder)), {"rr_seg7_collision_block": "block"})

    def test_coin_ring_has_eight_coins_at_radius_300_units_and_a_line_five_160_units_apart(self):
        constants = static.IntegerConstants("")

        def call(preset, yaw="0"):
            return static.Call("MACRO_OBJECT", [preset, yaw, "0", "1000", "0"], 1)

        ring = rr.formation_coins(call("macro_coin_ring_horizontal_flying"), 0, .01, constants, [])
        self.assertEqual(len(ring), 8)
        for coin in ring:
            self.assertAlmostEqual((coin["position"][0] ** 2 + coin["position"][2] ** 2) ** .5, 3.0, places=1)
            self.assertAlmostEqual(coin["position"][1], 10.0)
        line = rr.formation_coins(call("macro_coin_line_horizontal_flying", "90"), 1, .01, constants, [])
        self.assertEqual(len(line), 5)
        self.assertAlmostEqual(line[4]["position"][0] - line[0]["position"][0], 6.4, places=2)  # yaw 90 turns the Z line onto X
        vertical = rr.formation_coins(call("macro_coin_line_vertical_flying"), 2, .01, constants, [])
        self.assertEqual([round(c["position"][1], 2) for c in vertical], [10.0, 11.28, 12.56, 13.84, 15.12])


@unittest.skipUnless((SOURCE / "levels" / "rr" / "script.c").exists() and (SOURCE / "actors" / "purple_switch").exists(),
                     "the Rainbow Ride decompilation sources are not checked out")
class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = rr.import_rr(SOURCE)

    def meshes(self):
        return {m["id"]: m for m in self.document["meshes"]}

    def test_every_platform_placement_is_mapped_and_the_unmapped_ones_are_reported(self):
        meshes = self.meshes()
        self.assertEqual(sum(1 for i in meshes if i.startswith("rr_donut_")), 31)
        self.assertEqual(sum(1 for m in meshes.values() if (m.get("motion") or {}).get("trigger_delay") is not None), 5)  # 4 carpets + elevator
        report = self.document["metadata"]["import_report"]
        names = {entry.get("args", [None] * 9)[8] for entry in report["unsupported_records"] if entry.get("macro") == "OBJECT"}
        for handled in ("bhvPoleGrabbing", "bhvFlamethrower", "bhvPlatformOnTrack"):
            self.assertNotIn(handled, names)
        self.assertEqual(len(self.document["poles"]), 6)
        self.assertEqual(len(self.document["hearts"]), 2)
        flames = [h for h in self.document["hazards"] if h["kind"] == "flame_jet"]
        self.assertEqual(len(flames), 6)  # 5 flamethrowers and the rotating bridge's
        self.assertEqual(sum(1 for h in flames if h["flame_jet"]["angular_speed"]), 1)
        self.assertAlmostEqual(self.document["poles"][0]["height"], 20.4)
        self.assertNotIn("bhvSeesawPlatform", names)

    def test_motion_parameters_follow_the_behaviors(self):
        meshes = self.meshes()
        octagon = [m for i, m in meshes.items() if "octagonal" in i]
        self.assertEqual(sorted(round(m["motion"]["speed"], 3) for m in octagon), [-1.726, -1.726, 0.863, 0.863])
        lift = meshes["rr_slidingplatform2_019"]["motion"]
        self.assertAlmostEqual(lift["path"][1][1] - lift["path"][0][1], 11.0)  # 0x16 * 50 units up
        self.assertAlmostEqual(lift["path_speed"], 3.0)
        self.assertEqual(len(lift["path_pauses"]), 2)
        carpet = meshes["rr_platformontrack_021"]["motion"]
        self.assertTrue(carpet["path_once"])
        self.assertAlmostEqual(carpet["trigger_delay"], 0.7)
        self.assertEqual(carpet["fall_gravity"], 9.0)
        self.assertAlmostEqual(carpet["reset_seconds"], 7.7, places=1)
        self.assertTrue(meshes["rr_rrelevatorplatform_041"]["motion"]["trigger_return"])
        seesaw = meshes["rr_seesawplatform_036"]["motion"]
        self.assertEqual(seesaw["kind"], "seesaw")
        self.assertAlmostEqual(seesaw["unit_scale"], 100.0)
        self.assertEqual(meshes["rr_donut_00"]["collapse"]["respawn"], [10.0, 20.0])
        swing = meshes["rr_swingplatform_038"]["motion"]
        self.assertAlmostEqual(swing["amplitude"], 0x2000 * rr.TICKS_TO_RAD)
        self.assertAlmostEqual(swing["speed"], 0.736, places=3)

    def test_switch_and_triangles_form_a_signal_chain(self):
        document, meshes = self.document, self.meshes()
        self.assertEqual(document["switch_areas"][0]["signal"], "rr_switch_pressed")
        self.assertEqual(document["signal_logic"][0]["kind"], "toggle")
        self.assertEqual(document["signal_logic"][0]["output"], "rr_triangles_extended")
        self.assertEqual(meshes["rr_triangles_idle"]["block_signal"], "rr_triangles_extended")
        self.assertEqual(meshes["rr_triangles_extended"]["require_signal"], "rr_triangles_extended")

    def test_committed_level_matches_a_fresh_import(self):
        committed = ROOT / "levels" / "sm64_rainbow_ride_original.json"
        if not committed.exists():
            self.skipTest("levels/sm64_rainbow_ride_original.json is not generated")
        saved = json.loads(committed.read_text(encoding="utf-8"))
        self.assertEqual([m["id"] for m in saved["meshes"]], [m["id"] for m in self.document["meshes"]])
        self.assertEqual(len(saved["collectibles"]), len(self.document["collectibles"]))


if __name__ == "__main__":
    unittest.main()
