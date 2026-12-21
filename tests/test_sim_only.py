"""Regression tests for simulator-only policies and the independent finish check."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from center_course import CenterCourse
from dolphin_policies import SimulatorPolicy
from evaluate_sim_checkpoints import completed, eligible
from sim_local_policy import LocalPolicy


class TransferValidation(unittest.TestCase):
    def test_requires_win_from_spawn(self):
        row = dict(phase="pure", curriculum_stage=1, successes=124, spawn_successes=0)
        self.assertFalse(eligible(row))
        row["curriculum_stage"] = 0
        self.assertFalse(eligible(row))
        row["spawn_successes"] = 1
        self.assertTrue(eligible(row))

    def test_movie_at_entrance_is_not_a_win(self):
        row = dict(complete=True, game_complete=False, decisions=2, dead=False)
        states = [dict(position=g[:3], scenario=1, stage="KoopaBattleVs3Galaxy", dead=False)
                  for g in CenterCourse.gates]
        self.assertFalse(completed("center", row, [states[-1]] * 3))
        self.assertTrue(completed("center", row, states))
        self.assertFalse(completed("center", dict(row, assisted=1), states))
        self.assertFalse(completed("center", dict(row, game_complete=True), states))

    def test_ds_must_collect_and_exit(self):
        row = dict(complete=True, game_complete=True, dead=False)
        self.assertFalse(completed("ttc", row, [{"state": "Wait"}]))
        self.assertTrue(completed("ttc", row, [{"state": "0x210734c"}]))
        self.assertFalse(completed("ttc", dict(row, game_complete=False), [{"state": "0x210734c"}]))

    def test_local_policy_does_not_loop_on_a_late_contact(self):
        p = LocalPolicy.__new__(LocalPolicy)
        p.reset()
        p.ds = False
        p.gain = 1
        p.x = np.zeros((12, 13))
        p.x[:, 0] = np.arange(12)
        p.u = np.zeros((12, 5), np.float32)
        for _ in range(50):
            old = p.index
            p.predict(np.zeros(3), np.zeros(3), np.array([0., 1., 0.]), False)
            self.assertGreaterEqual(p.index, old)
        self.assertGreater(p.index, 4)

    def test_ds_late_landing_defers_crouched_takeoff(self):
        p = LocalPolicy.__new__(LocalPolicy)
        p.reset()
        p.ds, p.gain = True, 0
        p.x = np.zeros((6, 13))
        p.x[0, 4] = -10
        p.x[1, 12] = 1
        p.x[2, 4] = 10
        p.u = np.ones((6, 5), np.float32)
        up = np.array([0., 1., 0.])
        a = p.predict(.3 * up, -10 * up, up, False)
        np.testing.assert_array_equal(a[2:4], [0, 0])
        a = p.predict(np.zeros(3), np.zeros(3), up, True)
        np.testing.assert_array_equal(a[2:4], [1, 1])
        self.assertEqual(p.pending_takeoff, 0)

    def test_after_fall_only_reacquire_matching_floor(self):
        p = LocalPolicy.__new__(LocalPolicy)
        p.reset()
        p.index = 80
        p.x = np.zeros((100, 13))
        up = np.array([0., 1., 0.])
        p.x[80, 1] = 5
        p.x[[10, 11, 12], 12] = 1
        p.x[10, 6:9] = -up
        p.x[11:13, 6:9] = up
        p.x[11, 1] = .7
        p.x[12, 0] = .8
        for _ in range(3):
            p.relocalize(np.zeros(3), np.zeros(3), up, True)
        self.assertEqual(p.index, 80)
        p.relocalize(np.zeros(3), np.zeros(3), up, True)
        self.assertEqual(p.index, 12)
        self.assertEqual(p.recoveries, 1)
        self.assertEqual(p.recovery_cooldown, 60)
        p.index = 80
        for _ in range(70):
            p.relocalize(np.zeros(3), np.zeros(3), up, True)
        self.assertEqual(p.index, 80)
        self.assertEqual(p.recoveries, 1)

    def test_tilted_stick_round_trip(self):
        p = SimulatorPolicy.__new__(SimulatorPolicy)
        p.started, p.count, p.repeat, p.action = True, 1, 2, 0
        p.air_crouch = False
        p.mirror = Mock()
        p.held = [[1., 0., 0., 0., 0.]]
        p.stick = Mock(return_value=["d"])
        state = dict(position=[100, 200, 300], gravity=[-1, 0, 0], velocity=[0, 0, 0],
                     grounded=True, camera=[[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        self.assertEqual(p(state), ["d"])
        np.testing.assert_allclose(p.stick.call_args.args[1], [0, 0, 1])
        np.testing.assert_allclose(p.mirror.step.call_args.args[0][0, :2], [1, 0])

    def test_dialogue_does_not_advance_mirror_or_action_repeat(self):
        p = SimulatorPolicy.__new__(SimulatorPolicy)
        p.paused_controls, p.count = 0, 73
        p.mirror = Mock()
        state = dict(stage="ttc", state="0x210758c", clock=421)
        commands = [p(state) for _ in range(25)]
        self.assertEqual([i for i, keys in enumerate(commands) if keys], [11, 23])
        self.assertEqual(commands[11], ["A"])
        self.assertEqual(p.count, 73)
        p.mirror.step.assert_not_called()

    def test_dropped_jump_updates_stick_and_mirror_once(self):
        p = SimulatorPolicy.__new__(SimulatorPolicy)
        p.started, p.count, p.repeat, p.action = True, 1, 2, 0
        p.air_crouch = True
        p.await_delivery = True
        p.mirror = Mock()
        p.held = [[1., 0., 1., 0., 0.]]
        p.stick = Mock(return_value=["d"])
        state = dict(position=[0., 0., 0.], gravity=[0., -1., 0.], velocity=[0., 0., 0.],
                     grounded=True, camera=np.eye(3))
        requested = p(state)
        p.mirror.step.assert_not_called()
        p.delivered(requested, ["w", "spin"])
        p.delivered(requested, ["w", "spin"])
        p.stick.feedback.assert_called_once()
        p.mirror.step.assert_called_once()
        np.testing.assert_allclose(p.mirror.step.call_args.args[0][0], [0, -1, 0, 0, 1])
        self.assertTrue(p.interrupted)
