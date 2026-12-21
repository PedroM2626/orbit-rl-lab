"""Offline checks for the tools that finish courses in Dolphin and DeSmuME. No game is needed."""
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from dolphin_crossing import sample, shake, splice  # noqa: E402
from dolphin_policies import CLIMB, HANG, POLE, SPEED, ClockTracker, Tracker, lift_height  # noqa: E402
from ds_floor import Floor  # noqa: E402
import ds_live  # noqa: E402

CAMERA = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def ds_row(x=0., y=0., z=0., clock=0, keys=(), state="Walk", grounded=True, **more):
    return dict(position=[x * 100, y * 100, z * 100], velocity=[0., 0., 0.], gravity=[0., -1., 0.], keys=list(keys),
                camera=CAMERA, grounded=grounded, state=state, clock=clock, stage="ttc", scenario=4, dead=False,
                complete=False, health=None, heading=0, yaw=0, speed=0., walk_timer=0, thwomp=[0, 40], lifts=[], amps=[0], **more)


def floor_level(*squares):
    """Flat squares (x, y, z, size) as one fixed mesh."""
    vertices, triangles = [], []
    for x, y, z, size in squares:
        n = len(vertices)
        vertices += [[x, y, z], [x, y, z + size], [x + size, y, z + size], [x + size, y, z]]
        triangles += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    return dict(meshes=[dict(id="fixed", vertices=vertices, triangles=triangles)])


class Files(unittest.TestCase):
    def write(self, name, text):
        (ROOT / "runs").mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="test_autonomy_")
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / name
        path.write_text(text)
        return str(path.relative_to(ROOT))

    def rows(self, rows):
        return self.write("reference.jsonl", "\n".join(map(json.dumps, rows)))


class LiveClockTest(unittest.TestCase):
    def test_the_hand_tells_how_often_the_platforms_repeated(self):
        for now in range(0, 8 * ds_live.CYCLE, 137):
            pitch = now % ds_live.CYCLE * ds_live.SPIN % 65536
            hand = (ds_live.HAND - now) % 600 / 600 * 65536
            for error in (-300, 300):  # the hand ticks, so its angle is a few controls off
                self.assertEqual(ds_live.unwrapped(ds_live.clock(pitch), hand + error), now)

    def test_a_death_is_not_a_star(self):
        self.assertEqual(ds_live.outcome(ds_live.DEATH, 14, False), (True, False))
        self.assertEqual(ds_live.outcome("Walk", 2, False), (True, False))
        self.assertEqual(ds_live.outcome("Walk", 2, True), (False, True))
        self.assertEqual(ds_live.outcome(ds_live.STAR, 14, True), (False, False))

    def test_an_elevator_turns_at_both_ends(self):
        self.assertAlmostEqual(lift_height((2., .5, 0., 4.), 2), 3.)
        self.assertAlmostEqual(lift_height((2., .5, 0., 4.), 6), 3.)
        self.assertAlmostEqual(lift_height((2., -.5, 0., 4.), 6), 1.)


class FloorTest(Files):
    def floor(self, *squares):
        return Floor(ROOT / self.write("level.json", json.dumps(floor_level(*squares))))

    def test_ways_join_steps_but_not_drops(self):
        floor = self.floor((0, 0, 0, 4), (4, .3, 0, 4), (0, -5, 10, 4))
        low, high, under = (floor.nearest(p) for p in ((1, 0, 1), (7, .3, 2), (2, -5, 12)))
        distance, _ = floor.ways(high)
        self.assertTrue(np.isfinite(distance[low]))
        self.assertFalse(np.isfinite(distance[under]))
        self.assertEqual(floor.island[low], floor.island[high])
        self.assertIsNone(floor.nearest((30, 0, 30)))

    def test_a_walk_moves_at_one_speed_toward_the_goal(self):
        floor = self.floor((0, 0, 0, 8))
        path = floor.walk(floor.ways(floor.nearest((7, 0, 4))), (1, 0, 4), 20, speed=.2)
        self.assertEqual(path.shape, (20, 3))
        self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), .2 + 1e-6)
        self.assertGreater(path[-1, 0], 4.)

    def test_a_drop_lands_where_the_route_can_be_reached(self):
        floor = self.floor((0, 0, 0, 2), (4, -4, 0, 4), (-8, -4, 0, 4))
        goals = {3: floor.ways(floor.nearest((6, -4, 2)))}
        number, place = floor.below((1, 0, 1), goals)
        self.assertEqual(number, 3)
        self.assertGreater(place[0], 4)
        self.assertIsNone(floor.below((1, 0, 1), {3: goals[3]}, depth=2.))


class ReferenceTest(Files):
    def test_cuts_renumber_the_starts(self):
        rows = [ds_row(x=.1 * k, clock=k) for k in range(40)]
        model = dict(reference=self.rows(rows), cuts=[[10, 20]], sections=[dict(start=0), dict(start=25)])
        kept = Tracker.reference(model)
        self.assertEqual([r["clock"] for r in kept], [*range(10), *range(20, 40)])
        self.assertEqual([s["start"] for s in model["sections"]], [0, 15])
        self.assertEqual(len(Tracker.reference(model)), 30)  # a second reading starts from the recorded numbers
        self.assertEqual(model["sections"][1]["start"], 15)

    def test_a_crossing_keeps_the_platform_angles_of_what_follows(self):
        reference = [dict(place=k, turning=[k, None]) for k in range(20)]
        found = [dict(place=100 + k, turning=[500 + k, None]) for k in range(5)]
        joined, moved = splice(reference, 5, 12, found)
        self.assertEqual([r["place"] for r in joined[4:10]], [4, 100, 101, 102, 103, 12])
        self.assertEqual([r["turning"][0] for r in joined[5:10]], [8, 9, 10, 11, 12])
        self.assertIsNone(joined[5]["turning"][1])
        self.assertEqual((len(joined), moved), (17, -3))

    def test_varied_moves_stay_playable(self):
        rng = random.Random(1)
        for _ in range(200):
            move = sample(rng)
            other = shake(move, rng)
            self.assertGreaterEqual(min(other["wait"], other["run"]), 0)
            self.assertEqual(bool(move["jump"]), bool(other["jump"]))
            self.assertEqual(move["spin"], other["spin"])


class ClockTrackerTest(Files):
    def policy(self, rows, sections, **more):
        return ClockTracker(dict(course="ttc", reference=self.rows(rows), sections=sections, **more))

    def standing(self, count=60):
        return [ds_row(clock=k) for k in range(count)]

    def test_a_shift_starts_the_section_behind_the_recorded_phase(self):
        plain = self.policy(self.standing(), [dict(start=0, mechanisms=[[78, .06]], within=.01, params=dict(lead=0))])
        shifted = self.policy(self.standing(), [dict(start=0, mechanisms=[[78, .06, 12]], within=.01,
                                                       params=dict(lead=0))])
        plain.act(ds_row(clock=70))
        shifted.act(ds_row(clock=50))
        self.assertEqual((plain.remaining, shifted.remaining), (8, 16))

    def test_the_thwomp_gives_the_start(self):
        policy = self.policy(self.standing(), [dict(start=0, thwomp=[3, 5, 10])])
        policy.act(ds_row(clock=9) | dict(thwomp=[2, 0]))
        self.assertTrue(policy.holding)
        policy.act(ds_row(clock=10) | dict(thwomp=[3, 4]))
        self.assertTrue(policy.holding)
        policy.act(ds_row(clock=11) | dict(thwomp=[3, 8]))
        self.assertFalse(policy.holding)

    def test_a_blind_stretch_goes_by_count(self):
        keys = [(), (), ("crouch",), ("crouch",), ("crouch", "jump"), ("jump",), ("jump",), ()]
        rows = [ds_row(clock=k, keys=keys[k] if k < len(keys) else (), grounded=k < 4,
                       state="Crouch" if k < 4 else "BackFlip") for k in range(30)]
        policy = self.policy(rows, [dict(start=0, blind=6)])
        played = [policy.act(ds_row(clock=k)) for k in range(6)]
        self.assertEqual([sorted(k) for k in played], [sorted(k) for k in keys[1:7]])
        self.assertEqual(policy.index, 5)

    def test_he_does_not_fall_asleep(self):
        policy = self.policy(self.standing(), [dict(start=0, mechanisms=[[600, .05]], within=.01)])
        pressed = [k for k in range(500) if policy.act(ds_row(clock=100 + k))]
        self.assertEqual(len(pressed), 4)
        self.assertLessEqual(max(np.diff(pressed)), 121)

    def test_he_steps_to_the_exact_start_and_turns(self):
        policy = self.policy(self.standing(), [dict(start=0, spot=.1, exact=.06, face=90)])
        near = [policy.act(ds_row(x=-.2, clock=k) | dict(heading=0x4000)) for k in range(6)]
        self.assertEqual(sum(k == ["d"] for k in near), 4)
        self.assertTrue(policy.holding)
        turned = [policy.act(ds_row(clock=10 + k)) for k in range(4)]
        self.assertIn(["d"], turned)
        self.assertTrue(policy.holding)
        policy.act(ds_row(clock=20) | dict(heading=0x4000))
        self.assertFalse(policy.holding)

    def test_below_his_carrier_he_is_lost(self):
        policy = self.policy(self.standing(), [dict(start=0, lift=[], above=-2.)])
        self.assertFalse(policy.astray(ds_row(y=-1.5)))
        self.assertTrue(policy.astray(ds_row(y=-2.5)))

    def test_climbing_does_not_press_jump_again(self):
        rows = [ds_row(clock=0), ds_row(clock=1, keys=["jump"], state=HANG, grounded=False)]
        rows += [ds_row(clock=k, keys=["jump"], state=CLIMB, grounded=False) for k in range(2, 12)]
        rows += [ds_row(x=5., clock=k) for k in range(12, 30)]
        policy = self.policy(rows, [dict(start=0)])
        policy.holding, policy.index, policy.jumping = False, 4, True
        # He is up, but a turning block carries him on. A release here would be a new jump later.
        self.assertIn("jump", policy.act(ds_row(clock=5)))


    def test_the_amp_gives_the_start(self):
        policy = self.policy(self.standing(), [dict(start=0, amp=[0, 63500, 8])])
        policy.act(ds_row(clock=1) | dict(amps=[53500]))
        self.assertEqual((policy.holding, policy.remaining), (True, 10))
        policy.act(ds_row(clock=2) | dict(amps=[73000 % 65536]))  # nine controls past it
        self.assertTrue(policy.holding)
        policy.act(ds_row(clock=3) | dict(amps=[70000 % 65536]))
        self.assertFalse(policy.holding)

    def test_a_pole_ends_a_flight(self):
        rows = [ds_row(clock=k, state="Jump" if 5 <= k < 12 else "Walk", grounded=k < 5) for k in range(12)]
        rows += [ds_row(clock=k, state="0x21077fc", grounded=False) for k in range(12, 40)]
        policy = self.policy(rows, [dict(start=0)])
        self.assertEqual(int(np.argmax(policy.settled[5:])), 7)

    def test_the_next_jump_follows_the_real_landing(self):
        keys = {k: ("jump",) for k in (*range(11, 14), *range(24, 30))}  # the key that led to each row
        rows = [ds_row(x=k / 5, clock=k, keys=keys.get(k, ()), grounded=k <= 10 or 21 <= k < 24 or k > 34,
                       state="Walk" if k <= 10 or k > 34 else "Land" if 21 <= k < 24 else "Jump") for k in range(60)]
        policy = self.policy(rows, [dict(start=0)])
        self.assertEqual(policy.chained, [(21, 23)])
        pressed = []
        policy.holding, policy.index = False, 18
        for k in range(8):  # he comes down two controls later than recorded
            down = k >= 4
            keys = policy.act(ds_row(x=(17 + k) / 5, clock=19 + k, grounded=down, state="Land" if down else "Jump"))
            pressed.append("jump" in keys)
        self.assertEqual(pressed.index(True), 6)  # the third control on the ground, as in the recording

    def test_a_mechanism_that_carries_him_tells_the_row(self):
        rows = [ds_row(x=k / 10, clock=1000 + k) for k in range(60)]
        policy = self.policy(rows, [dict(start=0, ride=[100, 40])])
        policy.act(ds_row(x=0., clock=1720))  # seven turns later and 20 controls into the turn
        self.assertEqual(policy.act(ds_row(x=2., clock=1720)), [])  # at that place of the floor already
        self.assertEqual((policy.riding, policy.index), (True, 20))
        self.assertNotEqual(policy.act(ds_row(x=0., clock=1721)), [])
        policy.act(ds_row(x=4., clock=1741))
        self.assertFalse(policy.riding)

    def test_a_stretch_by_count_begins_when_he_stands(self):
        policy = self.policy(self.standing(), [dict(start=0, blind=5)])
        policy.act(ds_row(clock=0, state=CLIMB))
        self.assertTrue(policy.holding)
        policy.act(ds_row(clock=1))
        self.assertFalse(policy.holding)

    def test_the_same_buttons_need_the_same_movement(self):
        rows = [ds_row(x=.2 * k, clock=k, keys=["d"]) for k in range(40)]
        for row in rows:
            row["velocity"] = [6 / SPEED, 0., 0.]
        policy = self.policy(rows, [dict(start=0)])
        policy.index, policy.departed, policy.now, policy.holding = 10, 0, 10, False
        self.assertTrue(policy.exact(rows[10], policy.position[10]))
        self.assertFalse(policy.exact(dict(rows[10], velocity=[0., 0., 6 / SPEED]), policy.position[10]))
        self.assertFalse(policy.exact(dict(rows[10], grounded=False), policy.position[10]))

    def test_he_lets_go_of_a_pole_he_caught_on_the_way_back(self):
        rows = [ds_row(clock=k) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, period=100)])
        pressed = [policy(ds_row(clock=50 + k, state=POLE, grounded=False)) for k in range(4)]
        self.assertEqual(pressed, [[], ["crouch"], [], ["crouch"]])

    def test_a_spot_he_never_reaches_gets_wider(self):
        rows = [ds_row(clock=k) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, period=1, spot=.05)])
        left = [k for k in range(400) if policy(ds_row(x=.17, clock=k)) is not None and not policy.holding]
        self.assertGreater(left[0], 100)  # .17 m are too far at first and near enough after two hundred controls
        self.assertLess(left[0], 300)

    def test_a_chained_jump_keeps_the_stick(self):
        rows = [ds_row(x=.15 * k, clock=k, keys=["d"], grounded=k not in range(5, 15)) for k in range(40)]
        for k in range(18, 40):
            rows[k].update(keys=["d", "jump"], grounded=False, state="Jump")
        policy = self.policy(rows, [dict(start=0)])
        policy.index, policy.holding, policy.departed, policy.landed = 15, False, 3, 1
        policy.steer = lambda *_: []  # the plan would let go of the stick
        self.assertIn("d", policy(ds_row(x=2.4, z=.2, clock=19)))

    def test_the_practice_can_start_a_section_later(self):
        policy = self.policy(self.standing(), [dict(start=0)])
        policy.delay = 5
        waited = 0
        while policy.holding and waited < 20:
            policy.act(ds_row(clock=waited))
            waited += 1
        self.assertIn(waited, (6, 7))


class TrackerTest(Files):
    """The Galaxy games. The stick directions are those of a camera that looks along -z."""

    def row(self, k=0, x=0., z=0., speed=(0., 0., 0.), keys=(), **more):
        return dict(position=[x * 100, 0., z * 100], velocity=[v / SPEED for v in speed], gravity=[0., -1., 0.],
                    keys=list(keys), camera=CAMERA, grounded=True, stage="KoopaBattleVs3Galaxy", scenario=1,
                    scene_frame=2 * k, dead=False, complete=False, health=3, **more)

    def policy(self, rows, sections):
        return Tracker(dict(course="center", reference=self.rows(rows), sections=sections))

    def test_a_fast_run_stops_before_it_turns_to_the_waiting_place(self):
        rows = [self.row(k, turning=[0.]) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, turning=[[0, 200, .15]])])
        moving = dict(turning=[50.])
        policy(self.row(0, **dict(turning=[49.])))
        self.assertEqual(policy(self.row(1, x=2., speed=(0., 0., 7.), **moving)), [])
        self.assertTrue(policy.holding)
        self.assertNotEqual(policy(self.row(2, x=2., **dict(turning=[51.]))), [])

    def test_he_waits_until_the_enemy_is_gone(self):
        rows = [self.row(k) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, passed=[0, 9, 40], params=dict(lead=0))])
        for k, away in enumerate((30., 20., 5., 8.)):  # it comes, passes and is still near
            policy(self.row(k, enemies=[[away, 0., 0.]]))
            self.assertTrue(policy.holding)
        policy(self.row(5, enemies=[[12., 0., 0.]]))
        self.assertFalse(policy.holding)

    def test_a_turning_platform_can_be_wanted_later(self):
        rows = [self.row(k, turning=[100.]) for k in range(40)]
        left = []
        for shift in ([], [-30]):
            policy = self.policy(rows, [dict(start=0, turning=[[0, 200, .15, *shift]], within=.01,
                                             params=dict(lead=0))])
            policy(self.row(0, turning=[89.]))
            policy(self.row(1, turning=[90.]))
            left.append(policy.remaining)
        self.assertEqual(left, [10, 40])

    def test_a_lost_frame_is_no_platform_at_rest(self):
        rows = [self.row(k, turning=[100.]) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, turning=[[0, 200, .15]], within=.01, params=dict(lead=0))])
        for k in range(Tracker.FROZEN):  # the same angle again and again
            policy(self.row(k, turning=[50.]))
            self.assertTrue(policy.holding)
        policy(self.row(9, turning=[50.]))
        self.assertFalse(policy.holding)

    def test_he_gets_over_what_he_pushes_in_vain(self):
        rows = [self.row(k, keys=["d", "jump"] if k > 25 else ["d"], x=min(k, 10) / 5 + max(k - 25, 0) / 5) for k in range(40)]
        policy = self.policy(rows, [dict(start=0)])
        keys = [policy(self.row(k, x=1.9)) for k in range(60)]
        self.assertIn("jump", sum(keys, []))

    def test_he_jumps_up_to_a_ledge_he_missed(self):
        rows = [self.row(k, x=k / 4) for k in range(40)]
        for row in rows[4:]:
            row["position"][1] = 150.
        policy = self.policy(rows, [dict(start=0)])
        keys = [policy(self.row(k, x=1.)) for k in range(80)]
        first = next(k for k, pressed in enumerate(keys) if "jump" in pressed)
        self.assertGreaterEqual(first, Tracker.BELOW)
        self.assertTrue(all("jump" in pressed and "d" in pressed for pressed in keys[first:first + Tracker.HOP]))

    def test_the_pace_waits_for_the_clock_of_the_route(self):
        rows = [self.row(k, x=k / 5, speed=(6., 0., 0.), keys=["d"]) for k in range(60)]
        for pace, ahead in ((False, True), (True, False)):
            model = dict(course="center", reference=self.rows(rows), sync=True, sections=[dict(start=0, pace=pace)])
            policy = Tracker(model)
            policy.index, policy.holding, policy.departed = 29, False, policy.clock(rows[0])
            keys = policy(self.row(22, x=6., speed=(6., 0., 0.)))  # at the place of row 30, eight steps early
            self.assertEqual(policy.index > 25, ahead)
            self.assertEqual("d" in keys, ahead)

    def test_the_pace_leaves_out_a_pause_when_late(self):
        rows = [self.row(k, x=min(k, 10) / 5 + max(k - 14, 0) / 5, keys=[] if 10 < k <= 14 else ["d"]) for k in range(40)]
        policy = self.policy(rows, [dict(start=0, pace=True)])
        policy.now, policy.departed = 30, 0
        policy.resting[:] = False
        self.assertEqual(policy.hurry(10), 14)
        policy.now = 10
        self.assertEqual(policy.hurry(10), 10)

    def test_who_flies_past_the_waiting_place_goes_on(self):
        rows = [self.row(k, x=k / 5, turning=[0.]) for k in range(120)]
        for landed, holds in ((31, True), (90, False)):
            model = dict(course="center", reference=self.rows(rows), sync=True,
                         sections=[dict(start=0), dict(start=30, turning=[[0, 200, .15]])])
            policy = Tracker(model)
            policy.index, policy.holding, policy.departed = landed - 2, False, 50
            policy(self.row(5, x=landed / 5, turning=[100.]))
            self.assertEqual((policy.section, policy.holding), (1, holds))
            if not holds:
                self.assertEqual(policy.due, policy.index)

    def test_an_even_run_keeps_its_own_direction(self):
        rows = [self.row(k, keys=["d"], x=k / 4) for k in range(20)]
        rows[5]["way"] = [.8, 0., .6]
        policy = self.policy(rows, [dict(start=0)])
        np.testing.assert_allclose(policy.heading[5], [.8, 0., .6])
        np.testing.assert_allclose(policy.heading[6], [1., 0., 0.], atol=1e-9)


class CalibrationTest(unittest.TestCase):
    def test_turning_platforms_get_the_angle_of_the_recorded_route(self):
        from calibrate_retail_routes import TURNED, calibrated
        name, steps = next(iter(TURNED.items()))
        level = dict(meshes=[dict(id=name + "_collision_0", motion=dict(speed=-.3, phase=0.)),
                             dict(id="other", motion=dict(speed=1., phase=0.))])
        calibrated(level, "center")
        self.assertAlmostEqual(level["meshes"][0]["motion"]["phase"], -.3 * steps / 30)
        self.assertEqual(level["meshes"][1]["motion"]["phase"], 0.)


if __name__ == "__main__":
    unittest.main()
