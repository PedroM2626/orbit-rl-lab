"""NamePos linking and launch-path geometry, with synthetic source records."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from import_galaxy import GalaxyImporter, parabolic_flight
from test_import_galaxy import write_fixture, archive, bcsv, kcl, stage_row, placed


class CenterActorTests(unittest.TestCase):
    def test_parabolic_path_preserves_source_start_end_and_peak(self):
        p = parabolic_flight((0, 0, 0), (10, 0, 0), (10, 5, 0), samples=100)
        self.assertEqual(p[0], (0, 0, 0))
        self.assertEqual(p[-1], (10, 0, 0))
        self.assertAlmostEqual(p[50][1], 5)
        self.assertAlmostEqual(p[50][0], 5)

    def test_home_link_uses_object_id_table_and_zone_transform(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            home = placed(
                "GeneralPos",
                (100, 200, 300),
                PosName="\u5408\u4f53\u30d6\u30ed\u30c3\u30af\u6545\u90f7\u70b9",
                Obj_ID=7,
                ChildObjId=-1,
            )
            wrong = {**home, "Obj_ID": 8, "pos_x": 9999.0}
            write_fixture(
                root,
                extra_child={
                    "jmp/Placement/Common/ObjInfo": bcsv(
                        [stage_row("AssemblyBlockPartsTimerA", l_id=7, Obj_arg0=300)]
                    ),
                    "jmp/GeneralPos/Common/GeneralPosInfo": bcsv([wrong, home]),
                },
            )
            (root / "ObjectData/AssemblyBlockPartsTimerA.arc").write_bytes(
                archive({"AssemblyBlockPartsTimerA.kcl": kcl()})
            )
            d = GalaxyImporter(root, "TestGalaxy").build()
            a = next(m for m in d["meshes"] if "assembly" in m)
            # Fixture's ChildZone is translated +1 m X, then yawed 90 degrees.
            expected = (4, 2, -1)
            actual = [
                a["position"][i] + a["assembly"]["home_offset"][i] for i in range(3)
            ]
            for got, want in zip(actual, expected):
                self.assertAlmostEqual(got, want)
            self.assertNotEqual(
                a["assembly"]["source"]["home_source"], "default_world_offset"
            )
            self.assertAlmostEqual(a["assembly"]["float_speed"], math.pi / 30)


if __name__ == "__main__":
    unittest.main()
