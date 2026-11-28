"""Serialized Sunshine roll blocks must rotate around their own local Z axis."""

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python"), str(ROOT / "tests")]
import import_sunshine as sms
from mario_rl import BatchEnv
from mario_rl.kinematics import NativeKinematics, quaternion_rotation
from surface_navigation import rotation_xyz
from test_import_sunshine import build_col, node, obj_payload


class SunshineRotation(unittest.TestCase):
    def test_signed_serialized_rotation_is_composed_after_the_authored_base(self):
        for raw_speed in (-100, 0, 100):
            with self.subTest(
                raw_speed=raw_speed
            ), tempfile.TemporaryDirectory() as folder:
                scene = node(
                    "Mario",
                    "Mario",
                    obj_payload((0, 100, 0), tail=struct.pack(">2I", 100, 1)),
                )
                scene += node(
                    "RollBlockY",
                    "block",
                    obj_payload(
                        (500, 200, 0),
                        rotation=(20, 90, 35),
                        key="rollblocky",
                        tail=struct.pack(">i", raw_speed),
                    ),
                )
                collision = build_col(
                    [(0, [(0, 2, 1)])],
                    [(-1000, 0, -1000), (1000, 0, -1000), (0, 0, 1000)],
                )
                files = {
                    "map/map.col": collision,
                    "map/scene.bin": scene,
                    "mapobj/allpurposeboard.col": collision,
                }
                with patch.object(sms, "rarc_files", return_value=files), patch.object(
                    sms, "decompress", side_effect=lambda x: x
                ):
                    document = sms.build_level("rotation_ex0", b"fixture", {})
                self.assertEqual(document["import_report"]["rotating_blocks"], 1)
                self.assertNotIn(
                    "RollBlockY", document["import_report"]["movement_not_ported"]
                )
                path = Path(folder) / "level.json"
                path.write_text(json.dumps(document), encoding="utf8")
                with BatchEnv(path) as env:
                    sampling = NativeKinematics(env)
                    for _ in range(30):
                        env.step(np.zeros((1, 5), np.float32))
                    actual = quaternion_rotation(sampling.motion_poses()[0, 0, 3:])
                # MsMtxSetXYZRPH composes Rz*Ry*Rx, built here axis by axis.
                x, y, z = np.radians([20, 90, 35])
                base = rotation_xyz([0, 0, z]) @ rotation_xyz([0, y, 0]) @ rotation_xyz([x, 0, 0])
                local_roll = rotation_xyz([0, 0, math.radians(raw_speed * 0.01 * 30)])
                np.testing.assert_allclose(actual, base @ local_roll, atol=3e-5)

    def test_missing_speed_is_rejected_instead_of_inventing_a_motion(self):
        with self.assertRaises(sms.ImportFailure):
            sms.roll_motion({"id": "bad", "after_key": b"\0", "rotation": [0, 0, 0]})
