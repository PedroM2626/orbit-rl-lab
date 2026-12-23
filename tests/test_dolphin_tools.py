"""Offline checks for the live Dolphin policy and route physics tools. No game is needed."""
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from dolphin_policies import Stick, Tracker  # noqa: E402
from dolphin_telemetry import cross, dot, ground_axes, mechanism_phase, world_direction  # noqa: E402
from route_physics import phases, samples, summary, tangent  # noqa: E402

LEVEL_CAMERA = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]


def row(x=0., z=0., frame=0, keys=(), grounded=True, velocity=(0., 0., 0.), gravity=(0., -1., 0.)):
    return dict(position=[x * 100, 0., z * 100], velocity=list(velocity), gravity=list(gravity), keys=list(keys),
                camera=LEVEL_CAMERA, grounded=grounded, scene_frame=frame, stage="SecretAthleticGalaxy",
                complete=False, dead=False)


def straight(steps=60):
    """A run along -Z at 7.5 m/s, a quarter metre per decision."""
    return [row(z=-0.25 * i, frame=2 * i, keys=["w"] if i else [], velocity=(0., 0., -12.5)) for i in range(steps)]


class RouteTools(unittest.TestCase):
    def tracker(self, rows, sections):
        path = ROOT / "runs" / f"test_tracker_{self.id().rsplit('.', 1)[-1]}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(map(json.dumps, rows)))
        self.addCleanup(path.unlink)
        return Tracker(dict(course="twisty", reference=str(path), sections=sections))

    def test_stick_axes_follow_camera_and_gravity(self):
        right, forward, up = ground_axes(row())
        self.assertEqual((right, forward, up), ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))
        wall = row(gravity=(1., 0., 0.))
        wall["camera"] = [(0., 0., 1.), (0., 1., 0.), (-1., 0., 0.)]
        heading = world_direction(wall, ["w"])
        self.assertAlmostEqual(abs(heading[1]), 1.)
        self.assertAlmostEqual(dot(heading, wall["gravity"]), 0.)

    def test_tangent_matches_the_simulator_frame(self):
        for up in ((0., 1., 0.), (-1., 0., 0.), (0., 0., 1.), (0.6, 0.8, 0.)):
            x, z = tangent(up)
            self.assertAlmostEqual(dot(x, up), 0.)
            for a, b in zip(z, cross(x, up)):
                self.assertAlmostEqual(a, b)
        self.assertEqual(tangent((0., 1., 0.)), ((1., 0., 0.), (0., 0., 1.)))

    def test_samples_map_the_stick_and_skip_teleports(self):
        rows = straight(4) + [row(z=-40., keys=["w", "jump"])]
        data = samples(rows)
        self.assertEqual(data[0]["action"], [0., -1., 0., 0., 0.])
        self.assertEqual(data[3]["action"][2], 1.)
        self.assertEqual([s["skip"] for s in data], [False, False, False, True, False])

    def test_phases_name_jumps_and_landings(self):
        rows = [row(velocity=(0., 0., -5.)), row(keys=["jump"], grounded=False), row(grounded=False), row()]
        self.assertEqual(phases(rows), ["run", "jump", "jump", "stand"])
        records = [dict(index=0, errors=[dict(steps=1, position=[3., 4., 0.])])]
        self.assertEqual(summary(rows, records)["all"][1]["median_m"], 5.)

    def test_stick_error_is_carried_to_later_steps(self):
        stick = Stick()
        wanted = math.radians(20)
        total = np.zeros(3)
        for _ in range(60):
            heading = (math.cos(wanted), 0., -math.sin(wanted))
            total += world_direction(row(), stick(row(), heading))
        self.assertAlmostEqual(math.atan2(-total[2], total[0]), wanted, delta=math.radians(2))

    def test_tracker_corrects_a_sideways_error(self):
        policy = self.tracker(straight(), [dict(start=0)])
        keys = policy(row(x=0., z=-2.5, velocity=(0., 0., -12.5)))
        self.assertEqual(keys, ["w"])
        policy.reset()
        for i in range(8):
            keys = policy(row(x=1.5, z=-0.25 * i, velocity=(0., 0., -12.5)))
        self.assertIn("a", keys)

    def test_tracker_waits_for_the_reference_phase(self):
        policy = self.tracker(straight(), [dict(start=0), dict(start=20, period=225, params=dict(lead=0))])
        policy.reset(1)
        at = row(z=-5., frame=2 * 50)
        self.assertEqual(policy.wait(at), 225 - 30)
        self.assertEqual(policy(at), [])
        self.assertTrue(policy.holding)
        policy(row(z=-5., frame=2 * 245))
        self.assertFalse(policy.holding)

    def test_wait_centres_the_first_shared_window_of_several_mechanisms(self):
        section = dict(start=20, params=dict(lead=0), mechanisms=[[100, 0.1], [150, 0.1]])
        policy = self.tracker(straight(), [dict(start=0), section])
        policy.reset(1)
        # The first acceptable window starts two steps early, then reaches zero error.
        self.assertEqual(policy.wait(row(z=-5., frame=2 * 30)), 300 - 10)

    def test_phase_counts_control_steps_from_the_scene_clock(self):
        self.assertEqual(mechanism_phase(row(frame=108)), 144)


class RouteCalibrationTest(unittest.TestCase):
    def test_ttc_input_matches_camera_heading(self):
        from calibrate_retail_routes import ds_samples
        player = dict(collision=1, speed=4096, rise=-4096, heading=0, stick=0)
        rows = [dict(position=[0, 0, 0], player=player, mask=0),
                dict(position=[0, 0, 1], player=dict(player, stick=16384), mask=36)]
        first = ds_samples(rows)[0]
        self.assertAlmostEqual(first["action"][0], 1)
        self.assertAlmostEqual(first["action"][1], 0)
        self.assertEqual(first["action"][2], 1)
        self.assertEqual(first["velocity"], [0., 0., .30])
        rows[1]["mask"] |= 128
        with self.assertRaises(ValueError):
            ds_samples(rows)

    def test_calibration_preserves_world_content(self):
        from calibrate_retail_routes import calibrated
        copy = {"id": "copy", "variants": ["spinning_spinning", "double_time"]}
        level = {"player_physics": {"air_spin_response": {}}, "clones": [copy], "hazards": ["lava"]}
        calibrated(level, "twisty")
        # Only the mission in which the game showed no such copy loses it.
        self.assertEqual(level["clones"], [{"id": "copy", "variants": ["double_time"]}])
        self.assertEqual(level["hazards"], ["lava"])
        self.assertEqual(level["player_physics"]["galaxy_foot"]["wall_radius"], .30)

    def test_delayed_center_uses_entry_pose_only(self):
        from dolphin_bowser import CenterHybrid
        from unittest.mock import patch
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.write_text(json.dumps(dict(course="center", nodes=[[-1, 0]], actions=[[]])))
            policy = CenterHybrid(model)
        policy.emulator = None
        start = dict(position=[14950., -4100.269, 115000.], scene_frame=445,
                     grounded=True, actor_nerve=0, health=3)
        with patch("dolphin_bowser.observe_boss", return_value=None):
            policy(start)
            self.assertEqual(policy.approach.observation.rest, 22)
            policy(dict(start, scene_frame=1000))
            self.assertEqual(policy.approach.observation.rest, 23)
            policy.reset()
            policy(dict(start, position=[10., 0., 0.]))
            self.assertEqual(policy.approach.observation.rest, 1)


    def test_center_handover_requires_grounded_stomp(self):
        from dolphin_bowser import CenterHybrid
        from unittest.mock import patch
        with patch("dolphin_policies.Tree") as tree:
            tree.return_value.model = {"course": "center"}
            policy = CenterHybrid("unused")
        policy.emulator = None
        with patch("dolphin_bowser.observe_boss") as observe, patch("dolphin_bowser.BowserFight") as fight:
            for mode, age, grounded in [("idle", 80, True), ("stomp", 75, True), ("stomp", 76, False)]:
                observe.return_value = dict(arena=2, machines=[(mode, age)])
                self.assertEqual(policy(row(grounded=grounded)), [])
            fight.assert_not_called()
            fight.return_value.return_value = ["s"]
            self.assertEqual(policy(row()), ["s"])
            observe.return_value = dict(arena=2, machines=[("idle", 0)])
            self.assertEqual(policy(row()), ["s"])
            fight.assert_called_once_with()


class CourseRecoveryTests(unittest.TestCase):
    def test_legacy_center_upgrade_is_idempotent(self):
        from calibrate_retail_routes import center_mechanisms
        level = dict(source_objects=[dict(id="lavafloatingstepa", rotation=LEVEL_CAMERA)],
                     meshes=[dict(id="lavafloatingstepa_collision_0")],
                     gravity_fields=[dict(follow=dict(motion=dict(path_pauses=[dict(seconds=49/60)]))),
                                     dict(follow=dict(start_seconds=380 / 60, motion=dict(
                                         path=[[0, 0, 0], [0, -8, 0]], path_speed=3.6, path_pauses=[dict(seconds=122/60)])))])
        center_mechanisms(level)
        center_mechanisms(level)
        self.assertEqual(level["meshes"][0]["motion"]["axis"], [0, -1, 0])
        follow = level["gravity_fields"][0]["follow"]
        self.assertEqual(follow["start_seconds"], 380 / 60)
        self.assertEqual(follow["motion"]["path_pauses"][0]["seconds"], 100 / 60)
        # A leg of 8 m at 6 cm a frame ends in the 134th frame.
        follow = level["gravity_fields"][1]["follow"]
        self.assertEqual(follow["start_seconds"], 380 / 60)
        self.assertAlmostEqual(follow["motion"]["path_pauses"][0]["seconds"], (122 + 134 - 8 / .06) / 60)

    def test_dialogue_and_stair_recovery(self):
        from center_course import CenterCourse, StairClimb
        climb = StairClimb()
        preview = dict(position=CenterCourse.gates[-1][:3], grounded=True)
        self.assertEqual([climb.control(preview) for _ in range(4)], [["jump"]] * 3 + [[]])
        self.assertFalse(climb.active)
        self.assertIsNone(climb.control(dict(position=(50244, 33457, 129953), grounded=False)))
        self.assertEqual(climb.control(dict(position=(50244, 33457, 129953), grounded=True)), ["w"])
        right = dict(position=(54000, 34000, 130100), grounded=True)
        self.assertEqual(climb.control(right), ["w", "a", "jump"])
        self.assertIn("d", climb.control(dict(right, position=(54000, 34000, 129800))))
        for _ in range(12):
            climb.control(right)
        for _ in range(3):
            self.assertNotIn("jump", climb.control(right))
        self.assertIn("jump", climb.control(right))

    def test_airborne_correction_has_a_cooldown(self):
        from center_course import StairClimb
        climb = StairClimb()
        climb.control(dict(position=(50244, 33457, 129953), grounded=True))
        pushed = dict(position=(54000, 34000, 130070), grounded=False)
        self.assertEqual(climb.control(pushed), ["a", "spin"])
        self.assertNotIn("spin", climb.control(pushed))

    def test_cinematic_is_not_a_climb(self):
        from center_course import CenterCourse, course_prefix
        def at(i):
            return dict(stage="KoopaBattleVs3Galaxy", scenario=1, dead=False,
                        position=CenterCourse.gates[i][:3])
        with self.assertRaises(ValueError):
            course_prefix([at(2), at(1), at(2)])
        with self.assertRaises(ValueError):
            course_prefix([at(0), dict(at(1), dead=True), at(2)])
        self.assertEqual(len(course_prefix([at(2), at(0), at(1), at(2), at(2)])), 4)

    def test_recovery_can_leave_upper_policy_after_fall(self):
        from ttc_visual_policy import Recovery
        policy = Recovery(201)
        self.assertEqual(policy.update(199, 1650), "lower")
        self.assertEqual(policy.update(208, 1950), "main")
        self.assertEqual(policy.update(345, 5800), "specialist")
        self.assertEqual(policy.update(345, 4000), "main")
        self.assertEqual(policy.update(345, 300), "lower")
        self.assertEqual(policy.update(345, 750), "lower")
        self.assertEqual(policy.update(345, 1600), "main")
        self.assertEqual(policy.recoveries, 2)

    def test_compensate_stuck_stick(self):
        stick = Stick()
        stick.feedback(["a", "w"], ["w"])
        self.assertLess(stick.error[0], 0)
        for _ in range(10):
            stick.feedback(["a"], ["d"])
        self.assertLessEqual(max(abs(stick.error)), .75)

    def test_only_final_launcher_is_retimed(self):
        from calibrate_retail_routes import calibrated, route_phase
        level = {"launchers": [{"id": "other"}, {"id": "superspindriver_3c33b45347b9"}]}
        calibrated(level, "center")
        self.assertNotIn("charge_seconds", level["launchers"][0])
        self.assertAlmostEqual(level["launchers"][1]["charge_seconds"], .85)
        self.assertEqual(route_phase("sweet-sweet", dict(stage="BeltConveyerExGalaxy", scene_frame=1323)), 717)
        self.assertEqual(route_phase("ttc", {}), 274)

    def test_galaxy_motion_replaces_what_the_importer_guessed(self):
        from calibrate_retail_routes import galaxy_motion
        level = dict(player_physics=dict(ground_response={}), spawn=dict(position=[0, -11.45, 5]),
                     variants=[dict(id="a", spawn=dict(position=[0, -11.45, 5]))],
                     collectibles=[dict(kind="cloud_flower")])
        galaxy_motion(level, "twisty")
        for place in (level, level["variants"][0]):
            np.testing.assert_allclose(place["spawn"]["position"], [0, -11.05, 5])
        self.assertEqual(level["cloud"]["change_controls"], 32)
        self.assertEqual(level["player_physics"]["ground_response"], dict(undriven_drag=2.92))
        plain = dict(player_physics={}, clones=[{}])
        galaxy_motion(plain, "sweet-sweet")
        self.assertNotIn("cloud", plain)
        self.assertEqual((plain["clones"], plain["player_physics"]["galaxy_air"]), ([{}], {}))


if __name__ == "__main__":
    unittest.main()
