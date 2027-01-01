"""Import orchestration tests use authored archives; game files are optional."""

import json
import contextlib
import io
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from galaxy_formats import bcsv_hash
from galaxy_rail import RailPart, clipping_center, prominence_rail_frames
from import_galaxy import (
    GalaxyImporter, ImportFailure, active_layer, angular_speed, apply, apply_source_riders, compose,
    euler_xyz, flatten_rail, project_rail, rotation,
    main, write_atomic, rail_endpoint_directions,
)


def bcsv(rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    types = {key: 6 if isinstance(next(row[key] for row in rows if key in row), str)
             else 2 if isinstance(next(row[key] for row in rows if key in row), float) else 0 for key in keys}
    stride = 4 * len(keys)
    raw = bytearray(struct.pack(">4I", len(rows), len(keys), 16 + 12 * len(keys), stride))
    for i, key in enumerate(keys):
        raw.extend(struct.pack(">IIHBB", bcsv_hash(key), 0xFFFFFFFF, i * 4, 0, types[key]))
    strings = bytearray()
    for row in rows:
        for key in keys:
            value = row.get(key, "" if types[key] == 6 else 0)
            if types[key] == 6:
                raw.extend(struct.pack(">I", len(strings)))
                strings.extend(value.encode("shift_jis") + b"\0")
            elif types[key] == 2:
                raw.extend(struct.pack(">f", value))
            else:
                raw.extend(struct.pack(">I", int(value) & 0xFFFFFFFF))
    return bytes(raw + strings)


def archive(files):
    tree = {}
    for path, data in files.items():
        node = tree
        parts = path.split("/")
        for name in parts[:-1]:
            node = node.setdefault(name, {})
        node[parts[-1]] = data
    nodes = [("root", tree)]
    for _, node in nodes:
        nodes.extend((name, value) for name, value in node.items() if isinstance(value, dict))
    indices = {id(node): index for index, (_, node) in enumerate(nodes)}
    strings = bytearray()
    names = {}
    for name in ["root", *[name for _, node in nodes for name in node]]:
        if name not in names:
            names[name] = len(strings)
            strings.extend(name.encode("shift_jis") + b"\0")
    count = sum(len(node) for _, node in nodes)
    node_offset = 0x40
    entry_offset = node_offset + 16 * len(nodes)
    string_offset = entry_offset + 20 * count
    data_offset = (string_offset + len(strings) + 31) & ~31
    data_size = sum(len(value) for _, node in nodes for value in node.values() if isinstance(value, bytes))
    raw = bytearray(data_offset + data_size)
    raw[:4] = b"RARC"
    struct.pack_into(">III", raw, 4, len(raw), 0x20, data_offset - 0x20)
    struct.pack_into(">6I", raw, 0x20, len(nodes), node_offset - 0x20, count, entry_offset - 0x20, len(strings), string_offset - 0x20)
    raw[string_offset:string_offset + len(strings)] = strings
    entry_index = payload = 0
    for node_index, (node_name, node) in enumerate(nodes):
        struct.pack_into(">4sIHHI", raw, node_offset + node_index * 16, b"ROOT", names[node_name], 0, len(node), entry_index)
        for name, value in node.items():
            directory = isinstance(value, dict)
            offset, size = (indices[id(value)], 16) if directory else (payload, len(value))
            struct.pack_into(">HHHHIII", raw, entry_offset + entry_index * 20, 0, 0, 0x0200 if directory else 0x1100, names[name], offset, size, 0)
            if not directory:
                raw[data_offset + payload:data_offset + payload + len(value)] = value
                payload += len(value)
            entry_index += 1
    return bytes(raw)


def kcl():
    # Authored right triangle A=(0,0,0), B=(0,0,3), C=(2,0,0), floor +Y.
    raw = bytearray(60)
    struct.pack_into(">4I", raw, 0, 60, 72, 104, 136)
    struct.pack_into(">f", raw, 16, 40)
    raw.extend(struct.pack(">3f", 0, 0, 0))
    for normal in [(0, 1, 0), (0, 0, 1), (1, 0, 0), (3 / math.sqrt(13), 0, 2 / math.sqrt(13))]:
        raw.extend(struct.pack(">3f", *normal))
    raw.extend(struct.pack(">f6H", 6 / math.sqrt(13), 0, 0, 1, 2, 3, 0))
    raw.extend(bytes(4))
    return bytes(raw)


def placed(name, position=(0, 0, 0), **fields):
    row = {"name": name, **{f"pos_{axis}": float(value) for axis, value in zip("xyz", position)}}
    row.update(fields)
    return row


def write_fixture(root, cyclic=False, extra_child=None, *, game=2):
    scenario = {
        "ZoneList.bcsv": bcsv([{"ZoneName": "TestGalaxy"}, {"ZoneName": "ChildZone"}]),
        "ScenarioData.bcsv": bcsv([
            {"ScenarioNo": 1, "ScenarioName": "Mission A", "PowerStarId": 1, "TestGalaxy": 0, "ChildZone": 1},
            {"ScenarioNo": 2, "ScenarioName": "Mission B", "PowerStarId": 2, "TestGalaxy": 0, "ChildZone": 2},
        ]),
    }
    main = {
        "jmp/Start/Common/StartInfo": bcsv([placed("Mario", MarioNo=0)]),
        "jmp/Placement/Common/StageObjInfo": bcsv([placed("ChildZone", (100, 0, 0), dir_y=90.0)]),
    }
    points = []
    for index, x in enumerate((0.0, 100.0)):
        row = {"id": index, "point_arg0": 2}
        row.update({f"pnt{point}_{axis}": x if axis == "x" else 0.0 for point in range(3) for axis in "xyz"})
        points.append(row)
    child = {
        "jmp/Placement/Common/ObjInfo": bcsv([placed("Coin", (0, 0, 100)), placed("PreservedNPC", MysteryField=123)]),
        "jmp/Placement/Common/PlanetObjInfo": bcsv([placed("GlobalPlaneGravityInBox", scale_x=2.0, scale_y=3.0, scale_z=4.0, Range=-1.0, Priority=3)]),
        "jmp/Placement/LayerA/ObjInfo": bcsv([placed("PowerStar", (0, 0, 200), Obj_arg0=1)]),
        "jmp/Placement/LayerB/ObjInfo": bcsv([placed("PowerStar", (0, 0, 300), Obj_arg0=2)]),
        "jmp/MapParts/LayerA/MapPartsInfo": bcsv([placed("Block", (0, 0, 100), RotateSpeed=20, RotateAxis=0, CommonPath_ID=7)]),
        "jmp/MapParts/LayerB/MapPartsInfo": bcsv([placed("Block", (0, 0, 100), RotateSpeed=40, RotateAxis=0, CommonPath_ID=7)]),
        "jmp/Path/CommonPathInfo": bcsv([{"l_id": 7, "no": 0, "closed": "OPEN"}]),
        "jmp/Path/CommonPathPointInfo.0": bcsv(points),
    }
    if cyclic:
        child["jmp/Placement/Common/StageObjInfo"] = bcsv([placed("TestGalaxy")])
    child.update(extra_child or {})
    suffix = "Map.arc" if game == 2 else ".arc"
    output = {
        "StageData/TestGalaxy/TestGalaxyScenario.arc": archive(scenario),
        f"StageData/TestGalaxy/TestGalaxy{suffix}": archive(main),
        f"StageData/ChildZone/ChildZone{suffix}": archive(child),
        "ObjectData/Block.arc": archive({"Block.kcl": kcl(), "Block.pa": bcsv([{"Floor_code": 1}])}),
    }
    for path, data in output.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


class GeometryTests(unittest.TestCase):
    def test_auxiliary_collision_keepers_do_not_become_solid_player_walls(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root)
            (root / "ObjectData/Block.arc").write_bytes(archive({
                "Block.kcl": kcl(), "MoveLimit.kcl": kcl(),
                "WaterSurface.kcl": kcl(), "Sunshade.kcl": kcl(),
            }))
            level = GalaxyImporter(root, "TestGalaxy").build()
            self.assertTrue(level["meshes"])
            self.assertTrue(all(s["member"] == "Block.kcl" for s in level["source_meshes"]))
            auxiliary = level["import_report"]["auxiliary_collision_parts"]
            self.assertEqual({s["category"] for s in auxiliary}, {1, 2, 3})
            self.assertTrue(all(s["triangles"] == 1 for s in auxiliary))
            self.assertEqual(len(level["meshes"]), 2)  # Two active Block instances.

    def test_rotation_order_and_runtime_euler_conversion(self):
        matrix = rotation((90, 90, 0))
        for value, expected in zip(apply(matrix, (0, 1, 0)), (1, 0, 0)):
            self.assertAlmostEqual(value, expected)
        angles = euler_xyz(rotation((31, -27, 12)))
        rx = rotation((math.degrees(angles[0]), 0, 0))
        ry = rotation((0, math.degrees(angles[1]), 0))
        rz = rotation((0, 0, math.degrees(angles[2])))
        rebuilt = compose(rx, compose(ry, rz))
        for first, second in zip(rebuilt, rotation((31, -27, 12))):
            for value, expected in zip(first, second):
                self.assertAlmostEqual(value, expected)

    def test_source_rotation_units_and_timed_variant(self):
        self.assertAlmostEqual(angular_speed({"RotateSpeed": 20}), math.pi / 15)
        self.assertAlmostEqual(angular_speed({"RotateSpeed": -70}), -70 * math.pi / 300)
        self.assertAlmostEqual(angular_speed({"RotateAccelType": 2, "RotateAngle": 90, "RotateSpeed": 60}), math.pi / 2)
        self.assertEqual(angular_speed({"RotateSpeed": -1}), 0)

    def test_bezier_handles_projection_and_layer_masks(self):
        first = {**{f"pnt{i}_{axis}": 0 for i in range(3) for axis in "xyz"}, "pnt2_z": 4}
        second = {**{f"pnt{i}_{axis}": 4 if axis == "x" else 0 for i in range(3) for axis in "xyz"}, "pnt1_z": 4, "id": 1}
        curve = flatten_rail([first, second])
        self.assertEqual(curve[0], (0, 0, 0))
        self.assertEqual(curve[-1], (4, 0, 0))
        self.assertEqual(curve[8], (2, 0, 3))
        phase, offset, length = project_rail([(0, 0, 0), (10, 0, 0), (10, 0, 10)], (10, 2, 5))
        self.assertEqual((phase, offset, length), (15, (0, 2, 0), 20))
        self.assertTrue(active_layer("Common", 0))
        self.assertTrue(active_layer("LayerP", -32768))
        self.assertFalse(active_layer("LayerB", 1))


class ImportTests(unittest.TestCase):
    def test_publication_preserves_existing_outputs_and_is_atomic_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "level.json"
            write_atomic(output, {"original": 1})
            before = output.read_bytes()
            with self.assertRaisesRegex(ImportFailure, "--force"):
                write_atomic(output, {"replacement": 2})
            self.assertEqual(output.read_bytes(), before)
            with self.assertRaises(ValueError):
                write_atomic(output, {"invalid": float("nan")}, force=True)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(list(output.parent.glob("*.tmp")), [])
            write_atomic(output, {"replacement": 2}, force=True)
            self.assertEqual(json.loads(output.read_text()), {"replacement": 2})
            # Existing outputs are rejected before any source archive is read.
            with mock.patch("import_galaxy.GalaxyImporter", side_effect=AssertionError("must not read sources")):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
                    main(["--root", temporary, "--galaxy", "TestGalaxy", "--output", str(output)])
            self.assertEqual(exit_.exception.code, 1)

    def test_nested_zone_masks_original_collision_rail_spawn_and_goal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            result = GalaxyImporter(root, "TestGalaxy").build()
        self.assertEqual(result["source_zone_list"], ["TestGalaxy", "ChildZone"])
        self.assertEqual(result["spawn"]["position"], (0.0, 0.55, 0.0))
        self.assertEqual(result["import_report"]["triangles"], 2)
        self.assertEqual(result["import_report"]["unmapped_actor_counts"]["PreservedNPC"], 1)
        coin = next(item for item in result["collectibles"] if item["kind"] == "coin")
        self.assertEqual(coin["variants"], ["scenario_1", "scenario_2"])
        for value, expected in zip(coin["position"], (2.0, 0.7, 0.0)):
            self.assertAlmostEqual(value, expected)
        for mesh, expected_variant, expected_speed in zip(result["meshes"], ("scenario_1", "scenario_2"), (math.pi / 15, 2 * math.pi / 15)):
            self.assertEqual(mesh["variants"], [expected_variant])
            self.assertEqual(mesh["surfaces"], ["SURFACE_DEATH_PLANE"])
            self.assertAlmostEqual(mesh["motion"]["speed"], expected_speed)
            self.assertAlmostEqual(mesh["motion"]["path_speed"], 1.2)
            self.assertAlmostEqual(mesh["motion"]["axis"][2], -1)
            self.assertAlmostEqual(mesh["motion"]["path_offset"][0], 1)
            self.assertAlmostEqual(mesh["vertices"][1][0], 0.03)
            self.assertAlmostEqual(mesh["vertices"][2][2], -0.02)
        gravity = result["gravity_fields"][0]
        self.assertEqual(gravity["region_shape"], "box")
        self.assertEqual(gravity["half_extents"], (10, 15, 20))
        self.assertEqual(gravity["region_center"], (1, 15, 0))
        self.assertEqual(gravity["falloff"], "inverse_square")
        for variant in result["variants"]:
            goal = next(item for item in result["collectibles"] if item["id"] == variant["goal_star"])
            self.assertEqual(goal["variants"], [variant["id"]])
        self.assertEqual(len(result["source_archives"]), 4)
        self.assertTrue(any("MysteryField" not in row and any(key.startswith("[") for key in row) for table in result["source_tables"]["ChildZone"] for row in table["records"]))

    def test_selection_cycles_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            selected = GalaxyImporter(root, "TestGalaxy", scenarios=[2]).build()
            self.assertEqual([v["id"] for v in selected["variants"]], ["scenario_2"])
            self.assertEqual(len(selected["meshes"]), 1)
            with self.assertRaises(ImportFailure):
                GalaxyImporter(root, "TestGalaxy", scenarios=[3])
            with self.assertRaises(ImportFailure):
                GalaxyImporter(root, "MissingGalaxy")
            (root / "ObjectData/Block.arc").unlink()
            with self.assertRaisesRegex(ImportFailure, "no KCL"):
                GalaxyImporter(root, "TestGalaxy").build()
            write_fixture(root, cyclic=True)
            with self.assertRaisesRegex(ImportFailure, "cyclic"):
                GalaxyImporter(root, "TestGalaxy").build()

    def test_damage_floor_codes_preserve_pa_and_expose_runtime_surfaces(self):
        expected = {
            4: "SURFACE_DAMAGE_NORMAL", 10: "SURFACE_BURNING",
            12: "SURFACE_DAMAGE_FIRE_DANCE", 15: "SURFACE_DAMAGE_ELECTRIC",
            24: "SURFACE_NEEDLE", 25: "SURFACE_SINK_DEATH", 31: "SURFACE_SINK_DEATH_MUD",
            18: "SURFACE_SINK_DEATH_POISON", 2: "KCL_GROUP_0",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            for floor, surface in expected.items():
                with self.subTest(floor=floor):
                    (root / "ObjectData/Block.arc").write_bytes(archive({
                        "Block.kcl": kcl(), "Block.pa": bcsv([{"Floor_code": floor}]),
                    }))
                    result = GalaxyImporter(root, "TestGalaxy").build()
                    self.assertTrue(all(mesh["surfaces"] == [surface] for mesh in result["meshes"]))
                    self.assertTrue(all(source["attributes"][0]["Floor_code"] == floor for source in result["source_meshes"]))
                    if floor in (25, 31, 18):
                        self.assertIn("DEATH", surface)  # the runtime treats these surfaces as lethal on contact
                    if floor == 18:
                        self.assertTrue(any("SinkPoison" in warning for warning in result["import_report"]["warnings"]))

    def test_walls_that_forbid_wall_jumps_keep_their_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            for wall, surface in ((0, "KCL_GROUP_0"), (1, "KCL_NO_WALL_JUMP_0"), (2, "KCL_GROUP_0"), (8, "KCL_NO_WALL_JUMP_0")):
                with self.subTest(wall=wall):
                    (root / "ObjectData/Block.arc").write_bytes(archive({
                        "Block.kcl": kcl(), "Block.pa": bcsv([{"Floor_code": 0, "Wall_code": wall}]),
                    }))
                    result = GalaxyImporter(root, "TestGalaxy").build()
                    self.assertTrue(all(mesh["surfaces"] == [surface] for mesh in result["meshes"]))


def stage_row(name, **fields):
    """A placement row with every Galaxy argument/switch explicitly unset (-1), like real BCSV."""
    row = placed(name, scale_x=1.0, scale_y=1.0, scale_z=1.0, **{
        key: -1 for key in ("Obj_arg0", "Obj_arg1", "Obj_arg2", "Obj_arg5", "Obj_arg7",
                            "SW_APPEAR", "SW_DEAD", "SW_A", "SW_B", "SW_SLEEP")})
    row.update(fields)
    return row


class StageSignalTests(unittest.TestCase):
    def build(self):
        areas = bcsv([
            stage_row("SwitchCube", scale_x=2.0, scale_y=3.0, scale_z=4.0, Obj_arg0=1, SW_A=1),
            stage_row("SwitchCylinder", scale_y=2.0, Obj_arg2=0, SW_A=2),
            stage_row("SwitchSphere", scale_x=3.0, SW_A=1005, SW_B=2),
            stage_row("SwitchCube", Obj_arg1=0, SW_A=3),
            stage_row("SwitchCube"),
            stage_row("SwitchCube", SW_A=4, SW_B=77),
        ])
        objects = bcsv([
            stage_row("FireBar", Obj_arg0=3, Obj_arg1=20, SW_SLEEP=1),
            stage_row("FireBar", Obj_arg0=5, Obj_arg1=10, SW_SLEEP=9),
            stage_row("FireBar", Obj_arg5=200, Obj_arg7=2),
            stage_row("GatedBlock", SW_SLEEP=1),
            stage_row("GatedBlock", SW_A=1005),
            stage_row("TimerSwitch", Obj_arg0=90, SW_A=11, SW_B=10, SW_SLEEP=1),
            stage_row("SwitchSynchronizerReverse", SW_A=10, SW_B=2),
            stage_row("TimerSwitch", SW_A=12, SW_B=2),
            stage_row("SwitchSynchronizerReverse", SW_A=20, SW_B=88),
        ])
        extra = {"jmp/Placement/Common/AreaObjInfo": areas, "jmp/Placement/Common/ObjInfo": objects}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root, extra_child=extra)
            return GalaxyImporter(root, "TestGalaxy").build()

    def test_switch_areas_follow_petari_forms_scopes_and_modes(self):
        level = self.build()
        cube, cylinder, sphere = level["switch_areas"]
        self.assertEqual([a["shape"] for a in (cube, cylinder, sphere)], ["box", "cylinder", "sphere"])
        # Zone ChildZone sits at (100, 0, 0) game units with a 90 degree yaw.
        self.assertEqual(cube["position"], (1.0, 0.0, 0.0))
        self.assertAlmostEqual(cube["rotation"][1], math.pi / 2)
        self.assertEqual(cube["size"], (20.0, 30.0, 40.0))
        self.assertEqual((cube["signal"], cube["mode"], cube["ground_only"]), ("ChildZone:1", "hold", False))
        self.assertEqual((cylinder["radius"], cylinder["size"]), (5.0, [1.0, 10.0, 1.0]))
        self.assertEqual((cylinder["mode"], cylinder["ground_only"]), ("latch", True))
        self.assertEqual((sphere["signal"], sphere["radius"], sphere["enable_signal"]), ("global:5", 15.0, "ChildZone:2"))
        self.assertEqual(level["import_report"]["mapped"]["switch_areas"], 3)
        counts = level["import_report"]["unmapped_actor_counts"]
        self.assertEqual(counts["SwitchCube:Obj_arg1_clear_mode"], 1)
        self.assertEqual(counts["SwitchCube:without_SW_A"], 1)
        # SW_B=77 is written by no ported actor, so the area is reported rather than simulated.
        self.assertEqual(counts["SwitchArea:enable_signal_without_ported_writer"], 1)
        self.assertNotIn("ChildZone:4", {a["signal"] for a in level["switch_areas"]})
        # Every area id is unique and traceable to its source record.
        sources = {obj["id"] for obj in level["source_objects"]}
        self.assertTrue(all(area["id"] in sources for area in level["switch_areas"]))

    def test_fire_bars_use_petari_defaults_speed_and_sleep_signal_scope(self):
        level = self.build()
        bars = {bar["id"]: bar for bar in level["hazards"] if bar["kind"] == "fire_bar"}
        self.assertEqual(len(bars), 2)
        gated, plain = sorted(bars.values(), key=lambda bar: "sleep_signal" not in bar)
        self.assertEqual(gated["sleep_signal"], "ChildZone:1")
        self.assertEqual(gated["fire_bar"]["balls"], 3)
        self.assertAlmostEqual(gated["fire_bar"]["angular_speed"], math.radians(120))
        self.assertAlmostEqual(gated["fire_bar"]["stick_distance"], 1.4)
        self.assertNotIn("sleep_signal", plain)
        # Unset arguments keep the actor's defaults: speed -1 -> -0.1 deg/frame, 1 stick, 5 balls.
        self.assertAlmostEqual(plain["fire_bar"]["angular_speed"], math.radians(-6))
        self.assertEqual((plain["fire_bar"]["balls"], plain["fire_bar"]["sticks"]), (5, 2))
        self.assertAlmostEqual(plain["fire_bar"]["stick_distance"], 2.0)
        for bar in bars.values():
            self.assertAlmostEqual(bar["fire_bar"]["ball_spacing"], 1.0)
            self.assertAlmostEqual(bar["fire_bar"]["sensor_radius"], 0.3)
            self.assertAlmostEqual(bar["fire_bar"]["lift"], 0.5)
        report = level["import_report"]
        self.assertEqual(report["mapped"]["fire_bars"], 2)
        # A bar whose switch has no ported writer is reported, not approximated.
        self.assertEqual(report["unmapped_actor_counts"]["FireBar:sleep_signal_without_ported_writer"], 1)

    def test_signal_logic_is_ordered_by_dependency_and_reports_unwritten_inputs(self):
        level = self.build()
        # The timer row precedes the synchronizer it depends on in the table: it is sorted after it.
        kinds = [(node["kind"], node["input"], node["output"]) for node in level["signal_logic"]]
        self.assertEqual(kinds, [("reverse", "ChildZone:2", "ChildZone:10"), ("timer", "ChildZone:10", "ChildZone:11")])
        timer = level["signal_logic"][1]
        self.assertAlmostEqual(timer["duration"], 1.5)
        self.assertEqual(timer["sleep_signal"], "ChildZone:1")
        self.assertNotIn("duration", level["signal_logic"][0])
        report = level["import_report"]
        self.assertEqual(report["mapped"]["signal_logic"], 2)
        self.assertEqual(report["unmapped_actor_counts"]["TimerSwitch:never_fires"], 1)
        self.assertEqual(report["unmapped_actor_counts"]["SignalLogic:input_without_ported_writer"], 1)

    def test_unported_consumers_of_a_simulated_signal_are_reported(self):
        report = self.build()["import_report"]
        self.assertEqual(report["stage_signal_consumers_not_ported"], {"GatedBlock": 2, "TimerSwitch": 1})
        self.assertTrue(any("generic damage" in warning for warning in report["warnings"]))

    def test_levels_without_signal_actors_gain_no_stage_entities(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            level = GalaxyImporter(root, "TestGalaxy").build()
        self.assertEqual(level["switch_areas"], [])
        self.assertEqual(level["import_report"]["stage_signal_consumers_not_ported"], {})
        self.assertFalse(any(h["kind"] == "fire_bar" for h in level["hazards"]))


def rail_points(*stops):
    rows = []
    for index, (x, frames) in enumerate(stops):
        row = {"id": index, "point_arg0": 6, "point_arg1": -1, "point_arg5": frames, "point_arg7": -1}
        row.update({f"pnt{point}_{axis}": float(x) if axis == "x" else 0.0 for point in range(3) for axis in "xyz"})
        rows.append(row)
    return bcsv(rows)


class RailAndFollowerTests(unittest.TestCase):
    def build(self, field_switch=1, carrier_switch=2):
        carrier = stage_row("Carrier", RotateSpeed=-1, RotateAxis=0, RotateAngle=-1, MoveConditionType=0, SignMotionType=0,
                            l_id=5, CommonPath_ID=8, SW_B=carrier_switch)
        field = stage_row("GlobalPlaneGravityInCylinder", scale_y=2.0, Range=-1.0, Priority=3, MapParts_ID=5, SW_A=field_switch)
        extra = {
            "jmp/Placement/Common/AreaObjInfo": bcsv([
                stage_row("SwitchCube", SW_A=1), stage_row("SwitchCube", SW_A=2)]),
            "jmp/Placement/Common/PlanetObjInfo": bcsv([field]),
            "jmp/MapParts/Common/MapPartsInfo": bcsv([carrier]),
            "jmp/Path/CommonPathInfo": bcsv([{"l_id": 7, "no": 0, "closed": "OPEN", "path_arg1": -1, "path_arg4": -1},
                                              {"l_id": 8, "no": 1, "closed": "OPEN", "path_arg1": -1, "path_arg4": -1}]),
            "jmp/Path/CommonPathPointInfo.1": rail_points((0, 30), (1000, 60)),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root, extra_child=extra)
            return GalaxyImporter(root, "TestGalaxy").build()

    def field(self, level):
        return next(f for f in level["gravity_fields"] if f["region_shape"] == "cylinder")

    def test_carrier_rail_stops_and_switches_become_a_follower(self):
        level = self.build()
        field = self.field(level)
        self.assertEqual(field["require_signal"], "ChildZone:1")
        follow = field["follow"]
        self.assertEqual(follow["run_signal"], "ChildZone:2")
        motion = follow["motion"]
        self.assertAlmostEqual(motion["path_speed"], 3.6)  # 6 units/frame at 60 Hz, 0.01 m per unit
        self.assertFalse(motion["path_loop"])
        pauses = motion["path_pauses"]
        self.assertAlmostEqual(pauses[0]["distance"], 0.0)
        # Arrives and leaves: twice the time. Ten metres at 6 cm a frame end in the 167th frame.
        rest = 167 - 10 / 0.06
        self.assertAlmostEqual(pauses[0]["seconds"], (62 + rest) / 60)
        self.assertAlmostEqual(pauses[1]["distance"], 10.0)
        self.assertAlmostEqual(pauses[1]["seconds"], (122 + rest) / 60)
        self.assertEqual(level["import_report"]["mapped"]["gravity_followers"], 1)
        # The carrier's own SW_B is consumed as the run signal, so it is not reported as unported.
        self.assertFalse(any("SW_B start" in w for w in level["import_report"]["warnings"]))

    def test_unwritten_switches_keep_fields_static_and_say_so(self):
        level = self.build(field_switch=77, carrier_switch=88)
        field = self.field(level)
        self.assertNotIn("follow", field)
        self.assertNotIn("require_signal", field)
        warnings = " ".join(level["import_report"]["warnings"])
        self.assertIn("carrier switch ChildZone:88 has no ported writer", warnings)
        self.assertIn("ChildZone:77", warnings)

    def test_plain_rails_report_only_real_unported_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root)
            level = GalaxyImporter(root, "TestGalaxy").build()
        self.assertFalse(any("constant speed approximates" in w for w in level["import_report"]["warnings"]))
        self.assertTrue(all("path_pauses" not in mesh["motion"] for mesh in level["meshes"]))


LOCAL = Path(os.environ.get("MARIO_RL_ASSET_ROOT",ROOT / "local_assets"))


class PurpleCometTests(unittest.TestCase):
    def build(self, **scenario_fields):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_fixture(root, extra_child={
                "jmp/Placement/Common/ObjInfo": bcsv([
                    placed("PurpleCoin", (0, 0, 100)), placed("PurpleCoin", (0, 0, 120)), placed("Coin", (0, 0, 140))]),
            })
            scenario = root / "StageData/TestGalaxy/TestGalaxyScenario.arc"
            scenario.write_bytes(archive({
                "ZoneList.bcsv": bcsv([{"ZoneName": "TestGalaxy"}, {"ZoneName": "ChildZone"}]),
                "ScenarioData.bcsv": bcsv([
                    {"ScenarioNo": 1, "ScenarioName": "Comet", "PowerStarId": 1, "Comet": "Purple",
                     "TestGalaxy": 0, "ChildZone": 1, **scenario_fields},
                    {"ScenarioNo": 2, "ScenarioName": "Plain", "PowerStarId": 2, "TestGalaxy": 0, "ChildZone": 2},
                ]),
            }))
            return GalaxyImporter(root, "TestGalaxy").build()

    def test_purple_coins_gate_the_goal_star_and_use_their_own_kind(self):
        result = self.build()
        purple = [c for c in result["collectibles"] if c["kind"] == "purple_coin"]
        self.assertEqual(len(purple), 2)
        self.assertEqual(result["import_report"]["mapped"]["purple_coins"], 2)
        self.assertEqual(sum(c["kind"] == "coin" for c in result["collectibles"]), 1)
        goal = next(c for c in result["collectibles"] if c["id"] == result["variants"][0]["goal_star"])
        self.assertEqual(goal["requires"], {"purple_coins": 100})
        self.assertEqual(goal["spawn"], {"trigger": "requirements", "at": "authored"})

    def test_comet_time_limit_becomes_a_variant_step_limit(self):
        result = self.build(CometLimitTimer=120)
        first, second = result["variants"]
        self.assertEqual(first["max_steps"], 3600)
        self.assertEqual(first["time_limit"]["seconds"], 120)
        self.assertNotIn("max_steps", second)


class LavaProminenceImportTests(unittest.TestCase):
    def build(self, objects, *, game=2, **options):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root, extra_child={"jmp/Placement/Common/ObjInfo": bcsv(objects)}, game=game)
            return GalaxyImporter(root, "TestGalaxy", **options).build()

    def test_original_arguments_world_rail_and_unscaled_sensor_contract(self):
        level = self.build([stage_row("LavaProminence", CommonPath_ID=7, Obj_arg0=90, Obj_arg1=18, Obj_arg3=80, scale_x=5.0),
                            stage_row("LavaProminenceWithoutShadow", CommonPath_ID=7)])
        hazards = [h for h in level["hazards"] if h["kind"] == "lava_prominence"]
        self.assertEqual(len(hazards), 2)
        spec = hazards[0]["lava_prominence"]
        self.assertEqual((spec["wait_frames"], spec["speed"], spec["end_offset"], spec["unit_scale"]), (90,18,80,.01))
        self.assertEqual(spec["path"][0], (1,0,0))
        for a,b in zip(spec["path"][-1],(1,0,-1)):
            self.assertAlmostEqual(a,b)
        for key in ("start_direction","end_direction"):
            for a,b in zip(spec[key],(0,0,-1)):
                self.assertAlmostEqual(a,b)
        default = hazards[1]["lava_prominence"]
        self.assertEqual((default["wait_frames"],default["speed"],default["end_offset"]),(180,20,0))
        self.assertIn("active even while", hazards[0]["source"]["notice"])

    def test_optional_rail_frames_use_source_units_before_transforming(self):
        objects = [stage_row("LavaProminence", CommonPath_ID=7, Obj_arg1=18, Obj_arg3=80)]
        old = self.build(objects)
        new = self.build(objects, source_lava_rail=True)
        previous, current = [next(h["lava_prominence"] for h in d["hazards"] if h["kind"] == "lava_prominence")
                             for d in (old, new)]
        self.assertNotIn("rail_frames", previous)
        self.assertEqual(previous["path"], current["path"])
        frames = current["rail_frames"]
        self.assertEqual(len(frames), 2)
        for point, distance in zip(frames, (-.18, -.36)):
            for got, want in zip(point, (1, 0, distance)):
                self.assertAlmostEqual(got, want)

    def test_source_fire_is_opt_in_and_independent_of_rail_sampling(self):
        objects = [stage_row("LavaProminence", CommonPath_ID=7)]
        level = self.build(objects, game=1)
        calibrated = self.build(objects, game=1, source_lava_fire=True)
        original, updated = (
            next(h for h in d["hazards"] if h["kind"] == "lava_prominence")
            for d in (level, calibrated)
        )
        self.assertEqual(updated["lava_prominence"], {**original["lava_prominence"], "source_fire": True})
        self.assertTrue(any(path.endswith("/MarioDamage.cpp") for path in updated["source"]["rules"]))
        with self.assertRaisesRegex(ImportFailure, "Galaxy 1 extraction"):
            self.build(objects, source_lava_fire=True)

    def test_rail_end_clamps_until_the_exit_when_offset_is_negative(self):
        a, b = (0, 0, 0), (100, 0, 0)
        frames = prominence_rail_frames([(a, a, b, b)], 30, -25, lambda p: p)
        self.assertEqual([p[0] for p in frames], [30, 60, 90, 100, 100])

    def test_missing_inputs_and_unwritten_switches_are_explicit_diagnostics(self):
        level = self.build([stage_row("LavaProminence"),
                            stage_row("LavaProminence", CommonPath_ID=7, Obj_arg1=0),
                            stage_row("LavaProminence", CommonPath_ID=7, SW_A=999)])
        self.assertFalse(any(h["kind"] == "lava_prominence" for h in level["hazards"]))
        counts = level["import_report"]["unmapped_actor_counts"]
        for reason in ("missing_path", "invalid_speed_or_wait", "signal_without_ported_writer"):
            self.assertEqual(counts["LavaProminence:"+reason],1)

    def test_switch_a_resolves_to_its_zone_writer(self):
        level = self.build([stage_row("SwitchCube",SW_A=2),stage_row("LavaProminence",CommonPath_ID=7,SW_A=2)])
        hazard = next(h for h in level["hazards"] if h["kind"] == "lava_prominence")
        self.assertEqual(hazard["lava_prominence"]["signal"],"ChildZone:2")
        self.assertEqual(level["import_report"]["mapped"]["lava_prominences"],1)

    def test_endpoint_handles_near_zero_fallback_and_closed_rail_wrap(self):
        points=[]
        for i,x in enumerate((0.,100.)):
            points.append({"id":i,**{f"pnt{p}_{axis}": x if axis=="x" else 0. for p in range(3) for axis in "xyz"}})
        self.assertEqual(rail_endpoint_directions(points),((1.,0.,0.),(1.,0.,0.)))
        points[0]["pnt2_y"]=100.
        points[1]["pnt1_z"]=100.
        start,end=rail_endpoint_directions(points)
        self.assertEqual(start,(0.,1.,0.));self.assertEqual(end,(0.,0.,-1.))
        self.assertEqual(rail_endpoint_directions(points,True),(start,start))
        points[0]["pnt2_y"]=0.
        start,_=rail_endpoint_directions(points)
        self.assertGreater(start[0],0);self.assertGreater(start[2],0)


class PowerupAndElectricRailTests(unittest.TestCase):
    def test_collapse_shrinks_in_actor_local_axes_without_changing_initial_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root, extra_child={"jmp/Placement/Common/ObjInfo": bcsv([
                placed("CollapsePlane", dir_z=90.0, Obj_arg0=120)
            ])})
            (root / "ObjectData/CollapsePlane.arc").write_bytes(archive({"CollapsePlane.kcl": kcl()}))
            level = GalaxyImporter(root, "TestGalaxy").build()
            mesh = next(m for m in level["meshes"] if "collapse" in m)
            self.assertEqual(mesh["collapse"]["seconds"], 2)
            self.assertEqual(mesh["collapse"]["shrink_to"], 0.3)
            self.assertTrue(all(abs(v[1]) < 1e-7 for v in mesh["vertices"]))
            # Runtime uses Rx*Ry*Rz, while source JMap composition is Rz*Ry*Rx.
            actual = compose(rotation((math.degrees(mesh["rotation"][0]), 0, 0)),
                             compose(rotation((0, math.degrees(mesh["rotation"][1]), 0)),
                                     rotation((0, 0, math.degrees(mesh["rotation"][2])))))
            expected = compose(rotation((0, 90, 0)), rotation((0, 0, 90)))
            for vertex in mesh["vertices"]:
                for got, want in zip(apply(actual, vertex), apply(expected, vertex)):
                    self.assertAlmostEqual(got, want)

    def test_clipping_center_samples_arc_distance_and_retains_endpoints(self):
        def center(points, interval):
            segments = [(a, a, b, b) for a, b in zip(points, points[1:])]
            return clipping_center(segments, interval, lambda point: point)

        self.assertEqual(center([(0, 0, 0), (4, 0, 0)], 1), [2, 0, 0])
        self.assertEqual(center([(0, 0, 0), (0, 0, 0), (0, 3, 0), (4, 3, 0)], 1), [2, 1.5, 0])
        self.assertEqual(center([(0, 0, 0), (0, 2, 0), (0, 0, 0)], 1), [0, 1, 0])
        for points, interval in (([(0, 0, 0)], 1), ([(0, 0, 0)] * 2, 1), ([(0, 0, 0), (1, 0, 0)], 0)):
            with self.assertRaises(ValueError):
                center(points, interval)

    def test_curved_rail_uses_source_arc_length_and_distance_inversion(self):
        controls = ((0, 0, 0), (0, 300, 0), (300, 300, 0), (300, 0, 0))
        rail = RailPart(controls)
        # Speed is the quadratic 900*(1 - 2*t + 2*t*t). The endpoint
        # weights reduce the exact 600 and 300 integrals by 15 and 5.625.
        self.assertEqual(rail.length, 585)
        self.assertEqual(rail.arc_length(0.5), 294.375)
        for got, want in zip(rail.position(294.375), (150, 225, 0)):
            self.assertAlmostEqual(got, want, delta=0.01)
        for got, want in zip(clipping_center([controls], 147.1875, lambda p: p), (150, 112.5, 0)):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_frozen_gravity_uses_the_transformed_clipping_center_not_actor_placement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root, extra_child={"jmp/Placement/Common/ObjInfo": bcsv([
                placed("ElectricRail", (9000, 8000, 7000), CommonPath_ID=7, Obj_arg0=2, Obj_arg4=1)
            ])})
            level = GalaxyImporter(root, "TestGalaxy").build()
            hazard = next(h for h in level["hazards"] if h["kind"] == "electric_rail")
            for got, want in zip(hazard["electric_rail"]["gravity_origin"], [1, 0, -0.5]):
                self.assertAlmostEqual(got, want)
            self.assertNotEqual(hazard["electric_rail"]["gravity_origin"], hazard["position"])
            self.assertEqual(len(hazard["source"]["rules"]), 2)
            self.assertNotIn("ElectricRail:frozen_initial_gravity", level["import_report"]["unmapped_actor_counts"])

    def test_cloud_flower_and_rail_use_original_placement_and_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_fixture(root, extra_child={"jmp/Placement/Common/ObjInfo": bcsv([
                placed("SpinCloudItem", (0, 0, 100)), placed("ElectricRail", CommonPath_ID=7, Obj_arg0=2)
            ])})
            level = GalaxyImporter(root, "TestGalaxy").build()
            flower = next(c for c in level["collectibles"] if c["kind"] == "cloud_flower")
            for actual, expected in zip(flower["position"], (2.0, 0.0, 0.0)):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(flower["respawn_steps"], 600)
            rail = next(h for h in level["hazards"] if h["kind"] == "electric_rail")["electric_rail"]
            self.assertEqual(rail["layers"], 2)
            self.assertAlmostEqual(rail["radius"], .3)
            self.assertEqual(rail["posts"], [])  # point_arg0=2 suppresses posts
            np_start, np_end = rail["path"][0], rail["path"][-1]
            self.assertAlmostEqual(np_start[0], 1.0)
            self.assertAlmostEqual(np_end[2], -1.0)


class OptionalLocalDiscTests(unittest.TestCase):
    @unittest.skipUnless((LOCAL / "smg1/StageData").is_dir(), "user-provided Galaxy 1 extraction is optional")
    def test_source_sweet_entrance_rail_changes_only_the_six_measured_offsets(self):
        default = GalaxyImporter(LOCAL / "smg1", "BeltConveyerExGalaxy").build()
        source = GalaxyImporter(LOCAL / "smg1", "BeltConveyerExGalaxy",
                                source_sweet_entrance_rail=True).build()
        offsets = []
        for before, after in zip(default["meshes"], source["meshes"], strict=True):
            if before == after:
                continue
            motion = after["motion"]
            self.assertEqual(motion["path_offset"], (0.0, 0.0, 0.0))
            offsets.append(motion["path_phase"])
            old_offset = before["motion"]["path_offset"]
            self.assertAlmostEqual(old_offset[0], -.2)
            motion["path_offset"] = old_offset
            self.assertEqual(before, after)
        self.assertEqual(sorted(offsets), [0, 16, 32, 48, 64, 80])

    @unittest.skipUnless((LOCAL / "smg1/StageData").is_dir(), "user-provided Galaxy 1 extraction is optional")
    def test_source_sweet_belt_rails_puts_every_piece_on_its_rail(self):
        default = GalaxyImporter(LOCAL / "smg1", "BeltConveyerExGalaxy").build()
        source = GalaxyImporter(LOCAL / "smg1", "BeltConveyerExGalaxy", source_sweet_belt_rails=True).build()
        moved = []
        for before, after in zip(default["meshes"], source["meshes"], strict=True):
            if "path" in (after.get("motion") or {}):
                self.assertEqual(tuple(after["motion"]["path_offset"]), (0.0, 0.0, 0.0))
            if before != after:
                moved.append(math.hypot(*before["motion"]["path_offset"]))
                after["motion"]["path_offset"] = before["motion"]["path_offset"]
                self.assertEqual(before, after)
        # Six pieces of the first belt and five of the last.
        self.assertEqual(len(moved), 11)
        self.assertLess(max(moved), 0.42)

    @unittest.skipUnless((LOCAL / "smg2/ObjectData").is_dir(), "user-provided Galaxy 2 extraction is optional")
    def test_source_riders_turns_on_the_rules_the_level_has(self):
        level = {"yoshi": {"flutter_seconds": 0.8}}
        self.assertEqual(apply_source_riders(level), ["yoshi"])
        self.assertEqual(level, {"yoshi": {"flutter_seconds": 0.8, "source_laws": True}})
        with self.assertRaises(ImportFailure):
            apply_source_riders({})

    def test_source_cloud_footprint_uses_local_kcl_extent(self):
        root = LOCAL / "smg2"
        default = GalaxyImporter(root, "SecretAthleticGalaxy").build()
        imported = GalaxyImporter(root, "SecretAthleticGalaxy", source_cloud_footprint=True).build()
        self.assertNotIn("cloud", default)
        self.assertEqual(set(imported["cloud"]), {"size"})
        for measured, expected in zip(imported["cloud"]["size"], (5.0, 1.8, 5.0)):
            self.assertAlmostEqual(measured, expected, places=4)
        self.assertEqual(imported["import_report"]["cloud_platform_size_m"], imported["cloud"]["size"])
        self.assertTrue(any(item["path"].endswith("SpinCloudBlock.arc") for item in imported["source_archives"]))

    @unittest.skipUnless((LOCAL / "smg1/StageData").is_dir(), "user-provided Galaxy 1 extraction is optional")
    def test_source_lava_rails_match_the_live_center_checkpoints(self):
        report = json.loads((ROOT / "benchmarks/galaxy_lava_dolphin_20261205.json").read_text(encoding="utf-8"))
        level = GalaxyImporter(LOCAL / "smg1", "KoopaBattleVs3Galaxy", source_lava_rail=True).build()
        frames = {h["id"]: h["lava_prominence"]["rail_frames"] for h in level["hazards"] if h["kind"] == "lava_prominence"}
        self.assertEqual(set(frames), set(report["actors"]))
        for name, actor in report["actors"].items():
            with self.subTest(actor=name):
                self.assertEqual(set(actor["live_frames_per_ride"]), {len(frames[name])})
                self.assertEqual(len(actor["rail_checkpoints_m"]), 3)
                for checkpoint in actor["rail_checkpoints_m"]:
                    observed = checkpoint["position"]
                    predicted = frames[name][checkpoint["rail_frame"] - 1]
                    self.assertLess(math.dist(observed, predicted), 0.011)

    @unittest.skipUnless((LOCAL / "smg1/StageData").is_dir() and (LOCAL / "smg2/ObjectData").is_dir(), "user-provided disc extractions are optional")
    def test_all_requested_real_galaxies_and_source_scenario_variants(self):
        expected = [
            ("smg1", "BeltConveyerExGalaxy", 14716, 1, 10),
            ("smg2", "SecretAthleticGalaxy", 2290, 2, 0),
            ("smg1", "KoopaBattleVs3Galaxy", 16995, 2, 21),  # Eight MoveLimit triangles use keeper 3, not Mario's map.
        ]
        for game, galaxy, triangles, variants, coins in expected:
            with self.subTest(galaxy=galaxy):
                level = GalaxyImporter(LOCAL / game, galaxy).build()
                self.assertEqual(level["import_report"]["triangles"], triangles)
                self.assertEqual(len(level["variants"]), variants)
                self.assertEqual(sum(item["kind"] == "coin" for item in level["collectibles"]), coins)
                self.assertTrue(all(variant.get("goal_star") for variant in level["variants"]))
                self.assertTrue(all(variant["time_scale"] == 1 for variant in level["variants"]))
                self.assertTrue(all(math.isfinite(c) for m in level["meshes"] for p in m["vertices"] for c in p))
                if galaxy == "SecretAthleticGalaxy":
                    self.assertEqual([v["id"] for v in level["variants"]], ["spinning_spinning", "double_time"])
                    slow = [m for m in level["meshes"] if m.get("motion") and "spinning_spinning" in m["variants"]]
                    fast = [m for m in level["meshes"] if m.get("motion") and "double_time" in m["variants"]]
                    self.assertEqual((len(slow), len(fast)), (11, 15))
                    self.assertTrue(any(m["motion"].get("path") for m in fast))
                    self.assertEqual(level["spawn"]["position"], (0.0, -11.45, 5.0))
                if galaxy == "KoopaBattleVs3Galaxy":
                    self.assertEqual(level["import_report"]["mapped"]["lava_prominences"],4)
                    self.assertTrue(all("course_before_bowser" in h["variants"] for h in level["hazards"] if h["kind"] == "lava_prominence"))
                    self.assertEqual(len(level["gravity_roads"]),5)
                    self.assertEqual(level["import_report"]["mapped"]["gravity_roads"],5)
                    self.assertNotIn("GravityLightRoad",level["import_report"]["unmapped_actor_counts"])
                    self.assertEqual(level["gravity_roads"][0]["length"],50)
                    self.assertEqual(level["gravity_roads"][0]["radius"],2.5)
                    self.assertTrue(all('course_before_bowser' in road['variants'] for road in level['gravity_roads']))
                    auxiliary = level["import_report"]["auxiliary_collision_parts"]
                    self.assertEqual([(p["member"], p["category"], p["triangles"]) for p in auxiliary], [("movelimit.kcl", 3, 8)])
                    self.assertEqual(len(level["source_scenario_data"]),1)
                    course=next(v for v in level['variants'] if v['id']=='course_before_bowser')
                    self.assertEqual(level['default_variant'], course['id'])
                    finish=next(c for c in level['collectibles'] if c['id']==course['goal_star'])
                    self.assertEqual(finish['kind'],'finish')
                    self.assertGreater(finish['position'][0],600)
                    self.assertGreater(finish['position'][0]-level['launchers'][0]['path'][-1][0],90)
                    self.assertTrue(all('course_before_bowser' not in o['variants'] for o in level['source_objects']))
                    self.assertEqual(sum(g["kind"] == "wire" for g in level["gravity_fields"]), 1)
                    self.assertTrue(any(g["region_shape"] == "cylinder" and g["radius"] > 1 for g in level["gravity_fields"]))
                # The complete output remains JSON serializable, including source records.
                json.dumps(level, allow_nan=False)

    def test_lava_prominence_triple_and_electric_post_push_import(self):
        from retail_guard import require_local_asset

        require_local_asset(LOCAL / "smg1")
        level = GalaxyImporter(LOCAL / "smg1", "HellProminenceGalaxy", all_scenarios=True, source_lava_fire=True).build()
        triples = [h for h in level["hazards"] if h["kind"] == "lava_prominence_triple"]
        self.assertEqual(len(triples), 3)
        self.assertEqual(sorted(t["lava_prominence_triple"]["rotate_vel"] for t in triples), [25.0, 38.0, 40.0])
        self.assertTrue(all(t["lava_prominence_triple"]["source_fire"] for t in triples))
        # LavaProminenceEnvironment has no HitSensor in Petari and must not produce damaging hazards.
        self.assertFalse(any(h.get("source", {}).get("class") == "LavaProminenceEnvironment" for h in level["hazards"]))

        sweet = GalaxyImporter(LOCAL / "smg1", "BeltConveyerExGalaxy", electric_post_push=True).build()
        rails = [h for h in sweet["hazards"] if h["kind"] == "electric_rail"]
        self.assertGreater(len(rails), 0)
        self.assertTrue(all(r["electric_rail"].get("inactive_post_push") is True for r in rails))

    def test_shadow_gravity_fallback_helper_selects_highest_priority_shadow_field(self):
        from import_galaxy import _evaluate_gravity_fields

        shadow = [
            {"kind": "uniform", "region_shape": "sphere", "center": [0, 0, 0], "radius": 20.0, "vector": [0, 0, -28.0], "priority": 5},
            {"kind": "uniform", "region_shape": "sphere", "center": [0, 0, 0], "radius": 20.0, "vector": [28.0, 0, 0], "priority": 10},
        ]
        self.assertEqual(_evaluate_gravity_fields(shadow, [1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])
        self.assertIsNone(_evaluate_gravity_fields(shadow, [100.0, 0.0, 0.0]))

    def test_toy_time_screw_switch_reverse_and_signal_audit(self):
        from retail_guard import require_local_asset

        require_local_asset(LOCAL / "smg1")
        level = GalaxyImporter(LOCAL / "smg1", "FactoryGalaxy", scenarios=[5], source_screw_switches=True).build()
        areas = level.get("switch_areas", [])
        rev_screws = [a for a in areas if a["id"].startswith("screwswitchreverse_")]
        self.assertGreaterEqual(len(rev_screws), 1)
        # ScrewSwitchReverseOn.bck has 75 frames + 3 adjustment frames = 78 / 60 s.
        for a in rev_screws:
            self.assertAlmostEqual(a["spin_delay"], 78 / 60.0, places=6)
            self.assertEqual(a["mode"], "latch")
            self.assertTrue(a["ground_only"])

    def test_toy_time_flip_panels_wire_cross_ring_observer(self):
        from retail_guard import require_local_asset

        require_local_asset(LOCAL / "smg1")
        level = GalaxyImporter(LOCAL / "smg1", "FactoryGalaxy", scenarios=[2], source_flip_panels=True).build()
        groups = level.get("flip_panel_groups", [])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["signal"], "CrossRingZone:50")
        self.assertEqual(groups[0]["demo_delay_frames"], 40)
        self.assertEqual(len(groups[0]["panels"]), 15)
        self.assertTrue(any(n["input"] == "CrossRingZone:50" and n["output"] == "CrossRingZone:51" for n in level.get("signal_logic", [])))


if __name__ == "__main__":
    unittest.main()
