"""Offline transfer checks with synthetic inputs and no emulator assets."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fit_transfer_physics import export_profile, improves, prepare, replace


class CalibrationTests(unittest.TestCase):
    def test_paused_clock_keeps_next_delivered_run_button(self):
        rows = [dict(stage="ttc", clock=t, keys=[], velocity=[0, 0, 0], grounded=True,
                     gravity=[0, -1, 0], camera=[[1, 0, 0]], position=[0, 0, 0])
                for t in [274, 274, 274, *range(275, 310)]]
        rows[3]["keys"] = ["run", "w"]
        with patch("fit_transfer_physics.load", return_value=rows):
            data, names, phase = prepare(None, "ttc")
        self.assertEqual(phase, 274)
        self.assertEqual(len(data), 36)
        self.assertEqual(len(names), len(data))
        self.assertTrue(data[0]["ds_run"])
        self.assertFalse(data[1]["ds_run"])
        self.assertEqual(data[0]["action"][:2], [0., -1.])

    def test_hand_angle_is_absolute(self):
        base = {"meshes": [{"id": "ds_ttc_mech_ct_mecha10_a0_t0_038_fast",
                            "rotation": [0., 0., 0.]}]}
        changes = {"hand_controls": 120}
        result = replace(base, changes)
        self.assertAlmostEqual(result["meshes"][0]["rotation"][1], math.tau / 5)
        self.assertEqual(result, replace(result, changes))
        self.assertEqual(base["meshes"][0]["rotation"][1], 0.)

    def test_reject_worse_tail_and_mismatched_level(self):
        with tempfile.TemporaryDirectory() as temp:
            level = Path(temp) / "twisty_retail.json"
            level.write_text('{"player_physics": {"galaxy_air": {}}}')
            report = dict(course="twisty", level_sha256=hashlib.sha256(level.read_bytes()).hexdigest(),
                          before={"all": {"30": dict(mean=3., p90=5.)}},
                          after={"all": {"30": dict(mean=2., p90=6.)}},
                          changes={"phase": -2, "galaxy_air.coast": 3})
            self.assertFalse(improves(report))
            report["after"]["all"]["30"]["p90"] = 4.
            source = Path(temp) / "report.json"
            source.write_text(json.dumps(report))
            output = Path(temp) / "candidate"
            export_profile(source, level, output)
            self.assertEqual(json.loads((output / level.name).read_text())["player_physics"],
                             {"galaxy_air": {"coast": 3}})
            level.write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                export_profile(source, level, Path(temp) / "other")
