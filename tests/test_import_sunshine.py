"""Sunshine importer and GameCube image reader tests (synthetic data; real disc optional)."""
import json
import os
from pathlib import Path
import math
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gc_image
import import_sunshine as sms

try:
    import zstandard
except ImportError:  # optional dependency for RVZ
    zstandard = None

ROM_DIR=Path(os.environ.get("MARIO_RL_ROM_DIR",ROOT / "roms"))
DISC = next(iter(ROM_DIR.glob("Super Mario Sunshine*")), None) if ROM_DIR.is_dir() else None


def build_col(groups, vertices):
    """groups: [(type, [(a, b, c), ...])]"""
    header = struct.pack(">4I", len(vertices), 0, len(groups), 16)
    vertex_offset = 16 + 24 * len(groups)
    body = b"".join(struct.pack(">3f", *v) for v in vertices)
    index_blob = b""
    records = []
    cursor = vertex_offset + len(body)
    for kind, tris in groups:
        records.append(struct.pack(">HHHHIIII", kind, len(tris), 0, 0xFFFF, cursor, cursor, cursor, 0))
        blob = b"".join(struct.pack(">3H", *t) for t in tris)
        index_blob += blob
        cursor += len(blob)
    header = struct.pack(">4I", len(vertices), vertex_offset, len(groups), 16)
    return header + b"".join(records) + body + index_blob


def node(kind, name, payload):
    kind_b, name_b = kind.encode(), name.encode("shift_jis")
    body = struct.pack(">HH", 0x1234, len(kind_b)) + kind_b + struct.pack(">HH", 0x4321, len(name_b)) + name_b + payload
    return struct.pack(">I", 4 + len(body)) + body


def obj_payload(position, rotation=(0, 0, 0), scale=(1, 1, 1), label="キャラ", key=None, tail=b""):
    label_b = label.encode("shift_jis")
    out = struct.pack(">9f", *position, *rotation, *scale) + struct.pack(">H", len(label_b)) + label_b + b"\0\0\0\0"
    if key:
        out += struct.pack(">H", len(key)) + key.encode() + tail
    else:
        out += tail
    return out


class RailTests(unittest.TestCase):
    def test_cloud_graph_filters_directed_links_and_preserves_spline_flag(self):
        nodes = [{"position": [i * 100, 200, 0], "flags": flags, "connections": links,
                  "pitch": 60, "yaw": 350, "roll": 0xFFFF}
                 for i, (flags, links) in enumerate([(0x8, [2, 1]), (0x4, [0]), (0x200, [0, 3]), (0, [2])])]
        spec = sms.ride_cloud_motion(nodes, spline=True, water_radius=6)["ride_cloud"]
        self.assertTrue(spec["spline"])
        self.assertEqual(spec["water_radius"], 6)
        self.assertEqual([n["connections"] for n in spec["rail"]["nodes"]], [[2], [0], [3], [2]])
        self.assertEqual(spec["rail"]["nodes"][2]["position"], [2, 2, 0])
        self.assertNotIn("rail", sms.ride_cloud_motion()["ride_cloud"])
        for invalid in [[], [{**nodes[0], "connections": [99]}], [{**nodes[0], "connections": [0] * 9}]]:
            with self.assertRaises(sms.ImportFailure):
                sms.ride_cloud_motion(invalid)

    @staticmethod
    def ral(nodes_by_name):
        """Build a scene.ral: 12-byte table entries, a zero entry, the names, then 0x44-byte nodes."""
        table_size = 12 * (len(nodes_by_name) + 1)
        names = b"".join(name.encode() + b"\0" for name in nodes_by_name)
        data_start = table_size + len(names)
        table, name_cursor, data_cursor, blobs = b"", table_size, data_start, b""
        for name, nodes in nodes_by_name.items():
            table += struct.pack(">3I", len(nodes), name_cursor, data_cursor)
            name_cursor += len(name) + 1
            for position, flags, speed in nodes:
                node = struct.pack(">3h", *position) + b"\0\0" + struct.pack(">I", flags) + b"\0" * 6 + struct.pack(">H", speed) + b"\0" * (0x44 - 0x14)
                blobs += node
                data_cursor += 0x44
        return table + b"\0" * 12 + names + blobs

    def test_rails_are_parsed_with_positions_flags_and_speed(self):
        rails = sms.parse_rails(self.ral({"lift00": [((100, -200, 300), 0x800, 0xFFFF), ((100, 400, 300), 0x100, 150)], "other": [((0, 0, 0), 0, 0xFFFF)]}))
        self.assertEqual(set(rails), {"lift00", "other"})
        self.assertEqual(rails["lift00"][0], {"position": [100, -200, 300], "flags": 0x800, "speed": 0xFFFF, "connections": [], "pitch": 0, "yaw": 0, "roll": 0})
        self.assertEqual(rails["lift00"][1]["speed"], 150)

    def test_rail_block_keeps_each_destination_speed_relative_angle_and_connection(self):
        nodes = [{"position": [0, 0, 0], "connections": [1], "flags": 0, "speed": 0xFFFF, "pitch":0,"yaw":90,"roll":0},
                 {"position": [0, 1000, 0], "connections": [0], "flags": 0x1000, "speed": 150,"pitch":60,"yaw":0,"roll":90}]
        motion=sms.rail_block_motion(nodes)
        self.assertNotIn("path_speed",motion)
        self.assertEqual(motion["rail_block"]["nodes"], [{**n,"position":sms.scaled(n["position"])} for n in nodes])
        self.assertIsNone(sms.rail_block_motion(nodes[:1]))
        nodes[0]["flags"] = 0x800
        with self.assertRaisesRegex(sms.ImportFailure,"flags"):
            sms.rail_block_motion(nodes)

    def test_rail_name_follows_the_object_key(self):
        obj = {"key": "normallift", "rest": b"\0\0\0\0\0\nnormallift\0\x0cnormallift00\xbf\x80\0\0"}
        self.assertEqual(sms.rail_name(obj), "normallift00")
        self.assertIsNone(sms.rail_name({"key": "normallift", "rest": b"\0\nnormallift\0\x06(null)\xbf"}))
        self.assertIsNone(sms.rail_name({"key": None, "rest": b""}))

    def test_normal_lift_preserves_graph_links_and_yaw_speed_instead_of_mspeed(self):
        nodes = [{"position": [0, 0, 0], "connections": [1], "flags": 0x800, "pitch": 60, "yaw": 200, "roll": 0xFFFF, "speed": 999},
                 {"position": [0, 1000, 0], "connections": [0], "flags": 0x1800, "pitch": 80, "yaw": 700, "roll": 100, "speed": 888}]
        raw = bytearray(self.ral({"lift": [(node["position"], node["flags"], node["speed"]) for node in nodes]}))
        _, _, offset = struct.unpack_from(">3I", raw)
        for i, node in enumerate(nodes):
            base = offset + i * 0x44
            struct.pack_into(">H", raw, base + 6, 1)
            struct.pack_into(">4H", raw, base + 0xC, node["pitch"], node["yaw"], node["roll"], node["speed"])
            struct.pack_into(">H", raw, base + 0x14, node["connections"][0])
        self.assertEqual(sms.parse_rails(raw)["lift"], nodes)
        motion = sms.normal_lift_motion(nodes)
        self.assertNotIn("path_speed", motion)
        self.assertEqual(motion["normal_lift"]["nodes"][1], {"position": [0, 10, 0], "connections": [0], "flags": 0x1800, "pitch": 80, "yaw": 700, "roll": 100})
        self.assertEqual(motion["normal_lift"]["unit_scale"], .01)
        nodes[0]["connections"] = []
        with self.assertRaisesRegex(sms.ImportFailure, "degree-two"):
            sms.normal_lift_motion(nodes)

    def test_collision_stems_come_from_the_map_object_tables(self):
        self.assertEqual(sms.MAPOBJ_COLLISIONS["normallift"], ["normalblock"])
        self.assertEqual(sms.MAPOBJ_COLLISIONS["railblockb"], ["allpurposeboard"])


class ColTests(unittest.TestCase):
    def test_groups_scale_and_pass_through_types(self):
        vertices = [(0, 0, 0), (100, 0, 0), (0, 0, 100), (0, -100, 0)]
        data = build_col([(0x0000, [(0, 1, 2)]), (0x0800, [(0, 1, 3)]), (0x0100, [(0, 2, 3)]), (0x8701, [(1, 2, 3)])], vertices)
        v, t, s, skipped = sms.parse_col(data)
        self.assertAlmostEqual(v[1][0], 1.0)
        self.assertEqual(t, [[0, 1, 2], [0, 1, 3], [1, 2, 3]])
        self.assertEqual(s, ["SMS_BG_0x0000", "SURFACE_DEATH_PLANE", "SMS_BG_0x8701"])
        self.assertEqual(skipped, {"0x0100": 1})
        water = []
        sms.parse_col(data, water=water)
        self.assertEqual(len(water), 1)
        self.assertAlmostEqual(water[0][1][2], 1.0)  # three [x, y, z] vertices per water triangle
        self.assertEqual(len(water[0]), 3)

    def test_group_values_are_kept_only_when_asked_for(self):
        data = bytearray(build_col([(0x0007, [(0, 1, 2)]), (0x0800, [(0, 1, 2)])], [(0, 0, 0), (100, 0, 0), (0, 0, 100)]))
        for group in (0, 1):
            struct.pack_into(">I", data, 16 + 24 * group + 20, len(data))
        data += struct.pack(">h", -5)
        self.assertEqual(sms.parse_col(bytes(data))[2], ["SMS_BG_0x0007", "SURFACE_DEATH_PLANE"])
        self.assertEqual(sms.parse_col(bytes(data), values=True)[2], ["SMS_BG_0x0007@65531", "SURFACE_DEATH_PLANE"])

    def test_corrupt_files_fail_explicitly(self):
        with self.assertRaises(sms.ImportFailure):
            sms.parse_col(b"\0" * 8)
        bad = build_col([(0, [(0, 1, 9)])], [(0, 0, 0), (1, 0, 0), (0, 0, 1)])
        with self.assertRaises(sms.ImportFailure):
            sms.parse_col(bad)


class SceneTests(unittest.TestCase):
    def test_water_extends_through_a_deep_chamber_instead_of_ending_after_40_metres(self):
        from unittest.mock import patch
        vertices=[(-1000,0,-1000),(1000,0,-1000),(0,0,1000),
                  (-1000,-10000,-1000),(1000,-10000,-1000),(0,-10000,1000)]
        files={"map/scene.bin":node("Mario","Mario",obj_payload((0,-2000,0),tail=struct.pack(">2I",100,0))),
               "map/map.col":build_col([(0x100,[(0,2,1)]),(0,[(3,5,4)])],vertices)}
        with patch.object(sms,"decompress",return_value=b""),patch.object(sms,"rarc_files",return_value=files):
            level=sms.build_level("deep_test",b"",{})
        water=level["water"][0]
        self.assertAlmostEqual(water["depth"],130)
        self.assertLessEqual(min(v[1] for v in water["vertices"])-water["depth"],level["bounds"]["min"][1])

    def test_the_game_body_moves_objects_120_times_a_second(self):
        from unittest.mock import patch
        roll=node("RollBlock","roller",obj_payload((100,200,300),key="normalblock",tail=struct.pack(">i",50)))
        files={"map/scene.bin":node("Mario","Mario",obj_payload((0,200,0),tail=struct.pack(">2I",100,0)))+roll,
               "map/map.col":build_col([(0,[(0,1,2)])],[(-1000,0,-1000),(1000,0,-1000),(0,0,1000)]),
               "mapobj/normalblock.col":build_col([(0,[(0,1,2)])],[(-100,0,-100),(100,0,-100),(0,0,100)])}
        speeds=[]
        for body in (False,True):
            with patch.object(sms,"rarc_files",return_value=files),patch.object(sms,"decompress",side_effect=lambda x:x):
                level=sms.build_level("test_ex0",b"x",{},game_body=body)
            self.assertEqual(level.get("player_physics"),{"sun_body":True} if body else None)
            self.assertEqual(level["id"],"sms_test_ex0_game" if body else "sms_test_ex0_original")
            speeds.append(level["meshes"][1]["motion"]["speed"])
        self.assertAlmostEqual(speeds[1],4*speeds[0])
        self.assertAlmostEqual(math.degrees(speeds[1]),60)

    def test_group_nodes_keep_children_without_manufacturing_parent_collision(self):
        from unittest.mock import patch
        child=node("NormalBlock","real block",obj_payload((100,200,300),key="normalblock"))
        for family in ("IdxGroup","GroupObj"):
            # A convincing transform and a child's model key must never turn
            # this container into an actor, regardless of its finite bytes.
            group=node(family,"objects",obj_payload((1e20,1e20,1e20),key="normalblock")+child)
            mario=node("Mario","Mario",obj_payload((0,200,0),tail=struct.pack(">2I",100,0)))
            files={"map/scene.bin":mario+group,
                   "map/map.col":build_col([(0,[(0,1,2)])],[(-1000,0,-1000),(1000,0,-1000),(0,0,1000)]),
                   "mapobj/normalblock.col":build_col([(0,[(0,1,2)])],[(-100,0,-100),(100,0,-100),(0,0,100)])}
            with self.subTest(family=family), patch.object(sms,"rarc_files",return_value=files),patch.object(sms,"decompress",side_effect=lambda x:x):
                level=sms.build_level("test_ex0",b"x",{})
                self.assertEqual(len(level["meshes"]),2)
                self.assertEqual(level["meshes"][1]["source"]["class"],"NormalBlock")
                self.assertEqual(level["meshes"][1]["position"],[1,2,3])
                self.assertEqual(level["import_report"]["non_actor_node_counts"],{family:1})
                self.assertNotIn(family,level["import_report"]["unmapped_actor_counts"])
                self.assertLess(max(abs(x) for side in level["bounds"].values() for x in side),100)

    def test_anchored_fruit_boats_keep_their_hull_and_wave_settings(self):
        from unittest.mock import patch
        def boat(kind, graph, x):
            manager = b"manager"
            tail = struct.pack(">H", len(manager)) + manager + struct.pack(">H", len(graph)) + graph
            return node(kind, kind + " " + str(x), obj_payload((x, 0, 0), tail=tail))
        hull = build_col([(0, [(0, 1, 2)])], [(-100, 100, 0), (100, 100, 0), (0, 100, 100)])
        files = {"map/scene.bin": node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
                 + node("FruitsBoatManager", "manager", obj_payload((0, 0, 0)))
                 + boat("FruitsBoat", b"(null)", 500) + boat("FruitsBoatB", b"(null)", 900) + boat("FruitsBoat", b"route", 1300),
                 "map/map.col": build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)]),
                 "map/map/wave.bti": b"", "fruitsboat/shipdolpic.col": hull, "fruitsboatb/shipdolpic2.col": hull}
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x):
            level = sms.build_level("test_ex0", b"x", {"stage_contexts": [{"stage": 20, "scenario": 0, "theft_shine_id": 255}]})
        boats = [m for m in level["meshes"] if "fruit_boat" in m.get("motion", {})]
        self.assertEqual([m["position"] for m in boats], [[5, 0, 0], [9, 0, 0]])
        self.assertEqual(boats[0]["motion"]["fruit_boat"], {"unit_scale": .01, "wave_amplitude": [30, 25], "wave_phase": [0, 0],
                                                           "attack_radius": 850, "attack_height": 600})
        self.assertEqual(boats[1]["motion"]["fruit_boat"]["attack_radius"], 750)
        self.assertEqual(level["import_report"]["fruit_boat_actors"], 2)
        # A boat on a real graph would travel, which is not ported.
        self.assertEqual(level["import_report"]["unmapped_actor_counts"], {"FruitsBoat": 1})

    def test_wood_and_yoshi_blocks_follow_named_rails_and_stay_static_without_one(self):
        from unittest.mock import patch
        raw = bytearray(RailTests.ral({"lift": [((0, 0, 0), 0, 0xFFFF), ((0, 1000, 0), 0, 0xFFFF)]}))
        _, _, offset = struct.unpack_from(">3I", raw)
        for index in range(2):
            base = offset + index * 0x44
            struct.pack_into(">H", raw, base + 6, 1)
            struct.pack_into(">4H", raw, base + 0xC, 0xFFFF, 250, 0xFFFF, 0xFFFF)
            struct.pack_into(">H", raw, base + 0x14, 1 - index)

        def block(kind, rail):
            tail = struct.pack(">H", len(rail)) + rail + b"\xbf\x80\0\0"
            return node(kind, kind, obj_payload((0, 0, 0), key="woodblockcube", tail=tail))

        parts = (node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
                 + block("WoodBlock", b"lift") + block("YoshiBlock", b"lift") + block("WoodBlock", b"(null)"))
        ground = build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)])
        files = {"map/scene.bin": parts, "map/scene.ral": bytes(raw), "map/map.col": ground,
                 "mapobj/woodblockcube.col": ground}
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x):
            level = sms.build_level("test_ex0", b"x", {})
        motions = [mesh.get("motion", {}).get("normal_lift") for mesh in level["meshes"][1:]]
        self.assertEqual([motion is not None for motion in motions], [True, True, False])
        self.assertEqual(motions[0]["nodes"][1]["yaw"], 250)
        self.assertEqual(level["import_report"]["wood_block_lifts"], 2)
        self.assertNotIn("rail", level["meshes"][3]["source"])

    def test_pole_normal_reads_the_hit_height_and_scales_the_damage_radius(self):
        def actor(tail, scale=(2, 1, 3), kind="MapObjBase"):
            raw = node(kind, "pole", obj_payload((100, 200, 300), scale=scale, tail=tail))
            return sms.decode_object(sms.scan_nodes(raw)[0])

        tail = b"\0\x0aPoleNormal" + struct.pack(">f", 1600.0)
        pole = sms.pole_actor(actor(tail))
        self.assertEqual(pole["position"], [1, 2, 3])
        self.assertAlmostEqual(pole["height"], 16.0)
        self.assertAlmostEqual(pole["radius"], 0.3)
        self.assertIsNone(sms.pole_actor(actor(tail, kind="WoodBlock")))
        self.assertIsNone(sms.pole_actor(actor(b"\0\x0dAirportPoleEZ")))
        with self.assertRaisesRegex(sms.ImportFailure, "hit height"):
            sms.pole_actor(actor(b"\0\x0aPoleNormal" + struct.pack(">f", 0.0)))

    def test_actor_rotations_follow_the_game_order_and_stay_verbatim_when_it_does_not_matter(self):
        for plain in [(0, 90, 0), (90, 0, 0), (0, 0, 45), (0, 180, 0)]:
            self.assertEqual(sms.native_rotation(plain), sms.euler_radians(plain))
        for authored in [(-15, 135, 0), (90, 45, 0), (90, 0, 180), (90, 90, 0), (-90, 90, 0), (12, -34, 56)]:
            a, b, c = sms.native_rotation(authored)
            # The native engine composes Rx*Ry*Rz; it must equal the game's Rz*Ry*Rx.
            native = sms._product(sms._axis_rotation(0, a),
                                  sms._product(sms._axis_rotation(1, b), sms._axis_rotation(2, c)))
            game = sms.game_matrix(authored)
            for row in range(3):
                for column in range(3):
                    self.assertAlmostEqual(native[row][column], game[row][column], places=6, msg=str(authored))
        # MsMtxSetRotRPH column 2 for r=-15, p=135, h=0: the Coro Ex2 beam rises along +Y.
        axis = [row[2] for row in sms.game_matrix((-15, 135, 0))]
        for value, expected in zip(axis, (0.6830127, 0.258819, -0.6830127)):
            self.assertAlmostEqual(value, expected, places=6)

    def test_pianta_throwers_use_the_serialized_speed_angle_and_turn_flags(self):
        def pianta(action_index, throw_bit, speed=105, angle=50, yaw=-90, kind="NPCMonteM"):
            words = struct.pack(">12i", 6, 255, 0, 6, 2, 255, 3, action_index, throw_bit, speed, angle, -1)
            tail = struct.pack(">H", 4) + b"name" + struct.pack(">H", 6) + b"(null)" + words
            # decode_object keeps everything after the label; four label bytes precede the strings.
            raw = node(kind, "pianta", obj_payload((-5000, 1400, 0), rotation=(0, yaw, 0), label="",
                                                   tail=tail))
            return sms.npc_thrower(sms.decode_object(sms.scan_nodes(raw)[0]))

        thrower = pianta(120, 1)
        self.assertEqual(thrower["position"], [-50, 14, 0])
        # TMario::throwMario: (0, sin a, -cos a) turned by yaw -90 degrees points along +X.
        for value, expected in zip(thrower["velocity"], (105 * 0.3 * 0.6427876, 105 * 0.3 * 0.7660444, 0)):
            self.assertAlmostEqual(value, expected, places=4)
        self.assertEqual((thrower["accept_distance"], thrower["accept_height"]), (2.0, 1.5))
        self.assertAlmostEqual(thrower["delay_seconds"], 40 / 30)
        self.assertTrue(thrower["turns_to_player"])
        self.assertFalse(pianta(1, 1)["turns_to_player"])
        self.assertIsNone(pianta(120, 100))
        self.assertIsNone(pianta(120, 1, kind="NPCMareM"))

    def test_sand_blocks_crumble_with_the_source_timings_and_their_own_scale(self):
        from unittest.mock import patch
        ground = build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)])
        parts = (node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
                 + node("SandBlock", "sand", obj_payload((0, 100, 0), scale=(2.5, 1.25, 2.5), key="sandblock")))
        files = {"map/scene.bin": parts, "map/map.col": ground, "mapobj/sandblock.col": ground}
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x):
            level = sms.build_level("test_ex0", b"x", {})
        motion = level["meshes"][1]["motion"]
        self.assertEqual((motion["kind"], motion["speed"]), ("ping_pong", 0.0))
        self.assertEqual(motion["sand_block"], {"initial_scale": 1.25, "wait_frames": 40, "shrink_per_frame": 0.0075,
                                                "minimum_scale": 0.05, "gone_frames": 400, "restore_per_frame": 0.075})
        self.assertEqual(level["import_report"]["sand_blocks"], 1)

    def test_fences_choose_their_files_by_how_they_stand_and_turn_only_for_the_game_body(self):
        from unittest.mock import patch
        ground = build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)])
        kinds = [("Fence", "fence_normal", (0, 90, 0), ["fence_normal_v"]), ("Fence", "fence_normal", (-90, 0, 0), ["fence_h"]),
                 ("Fence", "fence3x3", (0, 0, 0), ["fence_half_v"]),
                 ("FenceRevolve", "fence_revolve", (0, -90, 0), ["fence_revolve_outer_v", "fence_revolve_inner_v"]),
                 ("FenceInner", "fenceInnerGreen", (-90, 0, 0), ["fence_revolve_inner_h"])]
        parts = node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
        parts += b"".join(node(kind, f"fence {i}", obj_payload((0, 100 * i, 0), turn, key=key))
                          for i, (kind, key, turn, _) in enumerate(kinds))
        files = {"map/scene.bin": parts, "map/map.col": ground}
        files.update({f"mapobj/{name}_tool.col": ground for *_, names in kinds for name in names})
        with (patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x),
              patch.object(sms, "fence_roll", return_value=[[0.0, 0.0], [1.0, 0.1]])):
            level = sms.build_level("test_ex0", b"x", {}, game_body=True)
            plain = sms.build_level("test_ex0", b"x", {})
        self.assertEqual([mesh["source"]["collision_file"] for mesh in level["meshes"][1:]],
                         [f"mapobj/{name}_tool.col" for *_, names in kinds for name in names])
        self.assertEqual([mesh["motion"]["sun_part"]["part"] for mesh in level["meshes"] if "motion" in mesh], ["panel", "hatch"])
        self.assertEqual((level["import_report"]["fences"], level["import_report"]["turning_fences"]), (5, 2))
        self.assertEqual(len(plain["meshes"]), 1)

    def test_wires_come_from_their_own_table_and_short_boxes_are_left_out(self):
        box = lambda length: node("CubeGeneralInfo", "cube", struct.pack(">9f", 100, 200, 300, 0, 45, 0, 1, -2, length))
        tables = (node("CubeGeneralInfoTable", "other", struct.pack(">I", 1) + box(30))
                  + node("CubeGeneralInfoTable", sms.WIRE_TABLE, struct.pack(">I", 2) + box(20) + box(1)))
        found = sms.wires(tables)
        self.assertEqual([(wire["position"], wire["rotation"], wire["size"]) for wire in found],
                         [([1.0, 2.0, 3.0], [0.0, 45.0, 0.0], [1.0, 2.0, 20.0])])
        self.assertEqual(sms.wires(node("CubeGeneralInfoTable", "other", b"")), [])

    def test_goop_keeps_the_kinds_that_act_on_him_and_thins_at_the_edge_of_the_floor(self):
        rows = lambda values: bytes(values[z * 8 + x] for z in range(8) for x in range(8))  # one I8 block per four rows
        depth = [0xFF if x == 7 else 3 for z in range(8) for x in range(8)]
        picture = bytearray(0x436 + 64)
        for z in range(8):
            for x in range(8):
                picture[0x436 + x + 8 * (7 - z)] = 200 if z < 4 else 0
        entry = lambda kind, plane: struct.pack(">3Hxx6f2HII", kind, 0, plane, 100, 40, -200, 300, 120, 620, 3, 3, 0, 8 + 3 * 0x2C)
        table = struct.pack(">HxxI", 3, 8) + entry(2, 0) + entry(1, 4) + entry(7, 0) + rows(depth)
        layer, = sms.goop_layers({"map/ymap.ymp": table} | {f"map/pollution/pollution{i:02d}.bmp": bytes(picture) for i in range(3)})
        self.assertEqual((layer["kind"], layer["min"], layer["width"], layer["height"]), ("slip", [-2.0, 1.0, 3.0], 8, 8))
        self.assertAlmostEqual(layer["cell"], 0.4)
        self.assertEqual(layer["depth"], [7, 3, 1, 255] * 8)
        # Three of its neighbours have no floor, but only two in the first row; where there is no floor there is no goop.
        self.assertEqual(layer["amount"], [6, 200, 1, 100, 1, 0] + [6, 200, 1, 50, 1, 0] * 2 + [6, 200, 1, 50, 33, 0])
        self.assertEqual(sms.goop_layers({}), [])

    def test_water_and_rail_fences_and_the_egg_of_yoshi_come_with_the_game_body(self):
        from unittest.mock import patch
        ground = build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)])
        parts = node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
        parts += node("FenceWaterH", "a", obj_payload((0, 100, 0), key="fenceWaterH"))
        parts += node("FenceWaterV", "b", obj_payload((0, 200, 0), key="fenceWaterV"))
        parts += node("EggYoshi", "egg", obj_payload((500, 100, 300), (0, 180, 0), key="eggYoshi"))
        files = {"map/scene.bin": parts, "map/map.col": ground}
        files.update({f"mapobj/{name}.col": ground for name in ("fencewaterh", "fencewaterh_ground", "fencewaterv")})
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x):
            level = sms.build_level("test_ex0", b"x", {}, game_body=True)
            plain = sms.build_level("test_ex0", b"x", {})
        parts = [mesh["motion"]["sun_part"] for mesh in level["meshes"] if "motion" in mesh]
        self.assertEqual([(part["lies"], part.get("solid")) for part in parts], [(True, "rests"), (True, "moves"), (False, None)])
        self.assertEqual(level["sun_yoshi"], {"position": [5.0, 1.0, 3.0], "yaw": 180.0})
        self.assertNotIn("sun_yoshi", plain)

    def test_brick_blocks_remove_their_collision_when_a_head_hit_breaks_them(self):
        from unittest.mock import patch
        ground = build_col([(0, [(0, 1, 2)])], [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)])
        cube = build_col([(0, [(0, 1, 2), (0, 1, 3)])],
                         [(-100, -100, -100), (100, -100, -100), (100, 100, 100), (-100, 100, 100)])
        parts = (node("Mario", "Mario", obj_payload((0, 200, 0), tail=struct.pack(">2I", 100, 0)))
                 + node("BrickBlock", "brick", obj_payload((0, 500, 0), scale=(2, 1, 1), key="brickblock")))
        files = {"map/scene.bin": parts, "map/map.col": ground, "mapobj/brickblock.col": cube}
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda x: x):
            level = sms.build_level("test_ex0", b"x", {})
        brick = level["meshes"][1]
        box = next(b for b in level["breakables"] if b["attack"] == "head_hit")
        self.assertEqual(brick["block_signal"], box["break_signal"])
        self.assertEqual(box["position"], [0, 5, 0])
        self.assertEqual(box["size"], [4, 2, 2])
        self.assertEqual(level["import_report"]["brick_blocks"], 1)

    def test_nozzle_boxes_and_water_hidden_lives_use_source_event_contracts(self):
        def nozzle_tail(item):
            return struct.pack(">H", len(item)) + item.encode() + b"\x00\x05valid" + struct.pack(">2f",100,-1)
        parts = [node("Mario", "Mario", obj_payload((0,0,0), tail=struct.pack(">2I", 100, 0)))]
        for item in ("normal_nozzle_item", "rocket_nozzle_item", "back_nozzle_item"):
            parts.append(node("NozzleBox", item, obj_payload((100,200,300),key="NozzleBox",tail=nozzle_tail(item))))
        parts.append(node("WaterHitHideObj", "hidden", obj_payload((0,100,400),key="WaterHitHideObj",tail=struct.pack(">I",2001))))
        files = {"map/map.col":build_col([(0,[(0,1,2)])],[(-1000,0,-1000),(1000,0,-1000),(0,0,1000)]),"map/scene.bin":b"".join(parts)}
        from unittest.mock import patch
        settings={"hover":{"max_active_seconds":3}}
        with patch.object(sms,"rarc_files",return_value=files),patch.object(sms,"decompress",side_effect=lambda x:x):
            level=sms.build_level("test_ex0",b"x",{"movement_parameters":{"nozzle_settings":settings}})
        self.assertEqual([c["kind"] for c in level["collectibles"]],["nozzle_hover","nozzle_rocket","nozzle_turbo","one_up"])
        self.assertEqual([b["attack"] for b in level["breakables"]],["stomp","stomp","stomp","water"])
        self.assertEqual(level["breakables"][0]["position"],[1,3,3])
        self.assertEqual(level["breakables"][-1]["source"]["event_id"],2001)
        self.assertTrue(all(c["spawn"]["trigger"]=="breakable" for c in level["collectibles"]))
        self.assertTrue(level["fludd"]["start_with_spray"])
        self.assertEqual(level["fludd"]["nozzles"],settings)
        self.assertNotIn("NozzleBox",level["import_report"]["unmapped_actor_counts"])
        self.assertNotIn("WaterHitHideObj",level["import_report"]["unmapped_actor_counts"])
        self.assertNotIn("goal_star",level["variants"][0])

    def scene(self, timer=900):
        parts = [
            node("Mario", "マリオ", obj_payload((1000, 200, -300), (0, 90, 0), tail=struct.pack(">2I", 100, 1))),
            node("Coin", "コイン", obj_payload((500, 100, 0))),
            node("CoinRed", "赤コイン", obj_payload((600, 100, 0))),
            node("CoinBlue", "青コイン", obj_payload((700, 100, 0))),
            node("RedCoinSwitch", "スイッチ", obj_payload((0, 0, 0), key="RedCoinSwitch", tail=struct.pack(">I", timer))),
            node("Shine", "シャイン（赤コイン用）", obj_payload((0, 500, 0))),
            node("Shine", "シャイン（１００枚コイン用）", obj_payload((0, 600, 0))),
            node("Shine", "シャイン", obj_payload((0, 700, 0))),
        ]
        return b"".join(parts)

    def test_objects_decode_with_transform_label_and_model_key(self):
        nodes = sms.scan_nodes(self.scene())
        objs = {n["type"]: sms.decode_object(n) for n in nodes}
        self.assertEqual(objs["Mario"]["position"], [1000.0, 200.0, -300.0])
        self.assertEqual(objs["Mario"]["rotation"][1], 90.0)
        self.assertEqual(objs["RedCoinSwitch"]["key"], "RedCoinSwitch")
        self.assertEqual(sms.timer_frames(objs["RedCoinSwitch"]), 900)

    def test_shine_roles_follow_the_object_names(self):
        self.assertEqual(sms.classify_shine("シャイン（赤コイン用）"), "red_coins")
        self.assertEqual(sms.classify_shine("シャイン（１００枚コイン用）"), "hundred_coins")
        self.assertEqual(sms.classify_shine("イベント用シャイン1"), "main")

    def test_level_rules_for_red_coin_switch_blue_coins_and_unreachable_hundred_coin_shine(self):
        col = build_col([(0, [(0, 1, 2)])], [(-5000, 0, -5000), (5000, 0, -5000), (0, 0, 5000)])
        files = {"map/map.col": col, "map/scene.bin": self.scene()}
        original = sms.rarc_files, sms.decompress
        sms.rarc_files, sms.decompress = (lambda data: files), (lambda data: data)
        try:
            level = sms.build_level("test_ex0", b"x", {})
        finally:
            sms.rarc_files, sms.decompress = original
        by_id = {c["kind"]: c for c in level["collectibles"] if c["kind"] != "star"}
        self.assertEqual(by_id["blue_coin"]["value"], 1)
        self.assertEqual(by_id["red_coin"]["value"], 2)
        red = by_id["red_coin"]
        self.assertEqual(red["spawn"]["trigger"], "switch")
        self.assertEqual(red["spawn"]["lifetime_steps"], 2250)  # 900 units at 12/s = 75 s = 2250 steps
        self.assertEqual(level["switches"][0]["source"]["timer_seconds"], 75)
        self.assertEqual(sms.timer_steps(720), 1800)  # the 1:00 course limit
        self.assertEqual(level["switches"][0]["source"]["timer_internal_units"], 9000)
        self.assertEqual(len(level["switches"][0]["source"]["timer_rules"]), 3)
        self.assertEqual(level["switches"][0]["kind"], "ground_pound")
        self.assertEqual([v["id"] for v in level["variants"]], ["main"])
        warnings = " ".join(level["import_report"]["warnings"])
        self.assertIn("100-coin Shine omitted", warnings)
        self.assertEqual(level["spawn"]["yaw"], 0.5 * 3.141592653589793)
        self.assertAlmostEqual(level["spawn"]["position"][1], 2.55)
        self.assertIn("red-coin Shine omitted", warnings)

    def test_zero_red_coin_timer_imports_the_source_default_instead_of_unlimited_coins(self):
        from unittest.mock import patch
        col = build_col([(0, [(0, 1, 2)])], [(-5000, 0, -5000), (5000, 0, -5000), (0, 0, 5000)])
        files = {"map/map.col": col, "map/scene.bin": self.scene(timer=0)}
        with patch.object(sms, "rarc_files", return_value=files), patch.object(sms, "decompress", side_effect=lambda value: value):
            level = sms.build_level("test_ex0", b"x", {})
        source = level["switches"][0]["source"]
        self.assertEqual(source["timer_raw"], 0)
        self.assertEqual(source["timer_seconds"], 10)
        self.assertEqual(source["timer_internal_units"], 1200)
        self.assertTrue(source["timer_defaulted"])
        red = next(item for item in level["collectibles"] if item["kind"] == "red_coin")
        self.assertEqual(red["spawn"]["lifetime_steps"], 300)


def iso_image(files):
    """A minimal GCM: header, FST and file data."""
    names = bytearray()
    entries = []
    data_offset = 0x2000
    blobs = bytearray()
    for name, content in files.items():
        entries.append((len(names), data_offset + len(blobs), len(content)))
        names += name.encode() + b"\0"
        blobs += content
    fst = bytearray(struct.pack(">III", 0x01000000, 0, len(entries) + 1))
    for name_offset, offset, size in entries:
        fst += struct.pack(">III", name_offset, offset, size)
    fst += names
    header = bytearray(0x440)
    header[:6] = b"GMSP01"
    header[0x20:0x20 + 4] = b"Test"
    struct.pack_into(">II", header, 0x424, 0x1000, len(fst))
    image = bytearray(0x2000 + len(blobs))
    image[:0x440] = header
    image[0x1000:0x1000 + len(fst)] = fst
    image[0x2000:] = blobs
    return bytes(image)


class ImageTests(unittest.TestCase):
    def test_plain_gcm_file_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.iso"
            path.write_bytes(iso_image({"a.bin": b"hello", "b.bin": b"world!"}))
            with gc_image.Image(path) as image:
                fs = gc_image.FileSystem(image)
                self.assertEqual(fs.game_id, "GMSP01")
                self.assertEqual(fs.read("b.bin"), b"world!")
                with self.assertRaises(gc_image.ImageError):
                    fs.read("missing")

    @unittest.skipIf(zstandard is None, "zstandard is not installed")
    def test_rvz_round_trip_with_compressed_and_packed_groups(self):
        chunk = 0x8000
        iso = bytearray(iso_image({"f.bin": bytes(range(200)) * 50}))
        iso += bytes(4 * chunk - len(iso))
        iso[chunk + 150:chunk + 200] = bytes(50)  # becomes a junk run in the packed group
        compressor = zstandard.ZstdCompressor()
        groups = len(iso) // chunk
        body = bytearray()
        entries = []
        base = 0x48 + 220
        for g in range(groups):
            piece = bytes(iso[g * chunk:(g + 1) * chunk])
            packed_size = 0
            if g == 1:
                packed = (struct.pack(">I", 150) + piece[:150] + struct.pack(">I", 0x80000000 | 50) + bytes(68)
                          + struct.pack(">I", chunk - 200) + piece[200:])
                packed_size = len(packed)
                payload = compressor.compress(packed)
            else:
                payload = compressor.compress(piece)
            entries.append(((base + len(body)) // 4, 0x80000000 | len(payload), packed_size))
            body += payload + bytes(-len(payload) % 4)
        raw_entries = compressor.compress(struct.pack(">QQII", 0x80, len(iso) - 0x80, 0, groups))
        group_blob = compressor.compress(b"".join(struct.pack(">III", *e) for e in entries))
        raw_pos = base + len(body)
        group_pos = raw_pos + len(raw_entries)
        disc = struct.pack(">IIiI", 2, 5, 5, chunk) + bytes(iso[:128]) + struct.pack(">IIQ", 0, 0, 0) + bytes(20)
        disc += struct.pack(">IQIIQI", 1, raw_pos, len(raw_entries), groups, group_pos, len(group_blob)) + bytes(8)
        head = b"RVZ" + struct.pack(">III", 0x01000000, 0x00030000, 220) + bytes(20) + struct.pack(">QQ", len(iso), 0) + bytes(20)
        assert len(head) + len(disc) == base, (len(head), len(disc))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.rvz"
            path.write_bytes(head + disc + bytes(body) + raw_entries + group_blob)
            with gc_image.Image(path) as image:
                self.assertTrue(image.rvz)
                self.assertEqual(image.size, len(iso))
                self.assertEqual(image.read(0, len(iso)), bytes(iso))
                self.assertEqual(image.read(chunk + 100, 120), bytes(iso[chunk + 100:chunk + 220]))
                fs = gc_image.FileSystem(image)
                self.assertEqual(fs.read("f.bin"), bytes(range(200)) * 50)


@unittest.skipIf(DISC is None or zstandard is None, "local Sunshine image or zstandard is not available")
class LocalDiscTests(unittest.TestCase):
    def test_every_secret_course_imports_with_a_goal_or_an_explained_absence(self):
        with gc_image.Image(DISC) as image:
            fs = gc_image.FileSystem(image)
            scenes = sms.secret_scenes(fs)
            self.assertEqual(len(scenes), 20)
            lift_counts = {}
            block_counts = {}
            static_count = 0
            cloud_counts = {}
            moving_clouds = spline_clouds = 0
            for name in scenes:
                level = sms.build_level(name, fs.read(f"data/scene/{name}.szs"), {})
                static_count += level["import_report"].get("static_rail_actors",0)
                if level["import_report"].get("ride_cloud_actors"):
                    cloud_counts[name] = level["import_report"]["ride_cloud_actors"]
                    self.assertNotIn("RideCloud",level["import_report"]["movement_not_ported"])
                moving_clouds += level["import_report"].get("moving_ride_cloud_actors",0)
                spline_clouds += level["import_report"].get("spline_ride_cloud_actors",0)
                if level["import_report"].get("normal_lift_actors"):
                    lift_counts[name] = level["import_report"]["normal_lift_actors"]
                if level["import_report"].get("rail_block_actors"):
                    block_counts[name] = level["import_report"]["rail_block_actors"]
                    for family in sms.RAIL_BLOCK_OBJECTS:
                        self.assertNotIn(family, level["import_report"]["movement_not_ported"])
                self.assertTrue(level["meshes"][0]["triangles"], name)
                self.assertFalse(any(m.get("source",{}).get("class") in sms.CONTAINER_TYPES for m in level["meshes"]),name)
                self.assertEqual(level["import_report"].get("fruit_boat_actors", 0), 3 if name == "dolpic_ex0" else 0, name)
                if name == "mam_ex0":
                    self.assertEqual(len(level["meshes"]),219)
                    self.assertLess(max(abs(value) for side in level["bounds"].values() for value in side),1000)
                if name == "mare_ex0":
                    water=level["water"][0]
                    self.assertGreater(water["depth"],100)
                    self.assertLessEqual(max(v[1] for v in water["vertices"])-water["depth"],level["bounds"]["min"][1])
                for variant in level["variants"]:
                    if "goal_star" not in variant:
                        self.assertTrue(any("no Shine" in w for w in level["import_report"]["warnings"]), name)
                json.dumps(level)
            self.assertEqual(lift_counts, {"coro_ex1": 21, "rico_ex0": 4, "rico_ex1":3, "sirena_ex0":4, "sirena_ex1": 3})
            self.assertEqual(block_counts, {"coro_ex0":19, "coro_ex1":4, "coro_ex2":3, "coro_ex5":1, "sirena_ex0":11})
            self.assertEqual(static_count,32)
            self.assertEqual(cloud_counts,{"coro_ex0":4,"coro_ex6":15,"mam_ex1":6})
            self.assertEqual((moving_clouds,spline_clouds),(8,4))


if __name__ == "__main__":
    unittest.main()
