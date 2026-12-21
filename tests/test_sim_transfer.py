"""No ROMs or live emulator processes are required for these tests."""
from pathlib import Path
import math
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrate_retail_routes import calibrated
from dolphin_policies import RetryClock, SimulatorPolicy
from sim_transfer import AssistedClock, TransferPolicy


class TransferTests(unittest.TestCase):
    def test_held_control_updates_mirror_and_masks_air_crouch(self):
        policy = SimulatorPolicy.__new__(SimulatorPolicy)
        policy.started, policy.count, policy.repeat, policy.action = True, 1, 2, 0
        policy.air_crouch = False
        policy.mirror = Mock()
        policy.held = [[0, 0, 0, 1, 0]]
        policy.stick = Mock(return_value=[])
        state = dict(position=[100, 200, 300], velocity=[0, -5, 0],
                     gravity=[0, -1, 0], grounded=False)
        with patch("dolphin_policies.world_direction", return_value=(0, 0, 0)):
            self.assertEqual(policy(state), [])
        centre, velocity, grounded, _ = policy.mirror.follow.call_args.args
        self.assertEqual(centre.tolist(), [1, 2.45, 3])
        self.assertEqual(velocity.tolist(), [0, -3, 0])
        self.assertFalse(grounded)
        self.assertEqual(policy.mirror.step.call_args.args[0][0, 3], 0)

    def test_retained_phase_after_late_entry(self):
        model = dict(stage="ttc", entry=276, actions=[[], ["w"]],
                     nodes=[[10, 95.5, 1, 2], [-1, 0], [-1, 1]])
        policy = TransferPolicy(model)
        state = dict(stage="ttc", position=[0, 0, 0], velocity=[0, 0, 0], camera=[[1, 0, 0]],
                     gravity=[0, -1, 0], grounded=True, health=None, clock=370)
        self.assertEqual(policy(state), [])
        self.assertEqual(policy(dict(state, clock=371)), ["w"])
        policy.reset()
        with self.assertRaises(ValueError):
            policy(dict(state, stage="BeltConveyerExGalaxy"))

    def test_missing_jump_is_retried_on_ground(self):
        policy = RetryClock.__new__(RetryClock)
        policy.before_heading = 0, 0, True
        policy.before_ramp = 0, 3
        policy.angles = {}
        policy.feedback(["jump", "w"], [])
        self.assertTrue(policy.again)
        self.assertFalse(policy.jumping)
        self.assertEqual(policy.grace, 2)

    def test_no_jump_retry_in_air(self):
        policy = RetryClock.__new__(RetryClock)
        policy.before_heading = 0, 0, False
        policy.again = False
        policy.feedback(["jump"], [])
        self.assertFalse(policy.again)

    def test_disagreement_after_a_dropped_packet(self):
        student, planner = Mock(), Mock()
        with patch("sim_transfer.TransferPolicy", return_value=student), patch(
                "dolphin_policies.RetryClock", return_value=planner):
            policy = AssistedClock("student|planner")
        student.return_value = ["w"]
        planner.return_value = ["s"]
        self.assertEqual(policy({}), ["w"])
        policy.feedback(["w"], [])
        planner.return_value = ["w"]
        for _ in range(20):
            self.assertEqual(policy({}), ["w"])
        planner.return_value = ["d"]
        self.assertEqual(policy({}), ["d"])
        self.assertEqual(policy.assisted, 1)
        policy.reset()
        self.assertEqual(policy({}), ["w"])

    def test_only_upper_fast_hand_changes(self):
        ids = ["038_fast", "038_slow", "039_fast"]
        level = dict(meshes=[dict(id="ds_ttc_mech_ct_mecha10_a0_t0_" + k,
                                  rotation=[0, -2.35, 0]) for k in ids])
        calibrated(level, "ttc", refine=False)
        self.assertEqual(level["meshes"][0]["rotation"][1], -2.35)
        for _ in range(2):
            calibrated(level, "ttc")
        self.assertEqual([m["rotation"][1] for m in level["meshes"]], [math.tau / 5, -2.35, -2.35])
