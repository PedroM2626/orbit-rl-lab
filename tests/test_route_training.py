import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from build_actor_lab import build_lab
from mario_rl import BatchEnv
from mario_rl.rl_task import action_table

FORWARD = next(i for i, a in enumerate(action_table("platformer54")) if a.tolist() == [0, 1, 0, 0, 0])


def supported():
    from mario_rl.env import _bind, _find_library

    return hasattr(_bind(_find_library(None)), "mrl_restore_many")


@unittest.skipIf(torch is None or not supported(), "needs torch and a library with mrl_restore_many")
class RouteTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        level = build_lab()
        level.update(enemies=[], variants=[dict(id="walk", name="Walk", goal_star="exit")], default_variant="walk")
        self.level = self.folder / "walk.json"
        self.level.write_text(json.dumps(level), encoding="utf-8")
        with BatchEnv(self.level, num_envs=1, seed=0) as env:
            table, count = action_table("platformer54").astype(np.float32), 0
            while not env.terminated[0]:
                env.step(table[FORWARD][None])
                count += 1
                self.assertLess(count, 600)
        self.route = self.folder / "route.json"
        self.count = count
        self.route.write_text(json.dumps(dict(action_preset="platformer54", actions=[FORWARD] * count)), encoding="utf-8")

    def env(self, n):
        from mario_rl.host import HostBatchEnv

        env = HostBatchEnv(self.level, n, device="cpu")
        self.addCleanup(env.close)
        return env

    def test_hits_count_until_the_target_of_the_episode(self):
        from mario_rl.route_training import RouteProgress

        route = RouteProgress([[i, 0, 0] for i in range(10)], 1, "cpu", ahead=4, radius=0.5)
        route.target.fill_(5)
        hurt, no = torch.tensor([True]), torch.tensor([False])
        for x, ended, hit in ((1, no, no), (3, no, hurt), (6, no, hurt), (7, no, hurt)):
            place = torch.tensor([[x / 50.0, 0.0, 0.0]])
            route.step(place, ended, hit)
        # The third hit came beyond the target. The end of the episode keeps the count and clears it.
        self.assertEqual(route.hits.tolist(), [2])
        route.step(place, hurt, no)
        self.assertEqual((route.final_hits.tolist(), route.hits.tolist()), ([2], [0]))

    def test_a_hit_is_no_paid_shortcut(self):
        from mario_rl.route_training import RouteProgress

        route = RouteProgress([[i, 0, 0] for i in range(10)], 1, "cpu", pay=1.0, ahead=4, radius=0.5, unpaid=2)
        no, paid = torch.tensor([False]), []
        for x, hit in ((1, False), (4, True), (6, False), (7, False), (8, False)):
            paid.append(route.step(torch.tensor([[x / 50.0, 0.0, 0.0]]), no, torch.tensor([hit])).item())
        self.assertEqual(paid, [1, 0, 0, 1, 1])

    def test_episodes_begin_after_different_waits(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(32)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=1.0, reach_controls=30, wait=(5, 60))
        self.addCleanup(starts.close)
        starts.begin(0)
        waited = {env.batch.state(i)["steps"] for i in range(32)}
        self.assertGreater(len(waited), 8)
        self.assertGreaterEqual(min(waited), 5)
        self.assertLessEqual(max(waited), 60)
        self.assertEqual(int(starts.progress.at.max()), 0)

    def test_host_batch_steps_like_the_batch_and_restarts_ended_episodes(self):
        env, plain = self.env(3), BatchEnv(self.level, num_envs=3, seed=0)
        self.addCleanup(plain.close)
        action = torch.zeros((3, 5))
        action[0, 1] = 1
        won = False
        for _ in range(self.count):
            _, reward, term, _, success, reached = env.step_autoreset(action, action, 1, 7)
            plain.step(action.numpy())
            np.testing.assert_array_equal(reached.numpy(), plain.observations)
            if term[0]:
                won = bool(success[0])
                break
        self.assertTrue(won)
        self.assertGreater(float(reward[0]), 20)
        self.assertLess(float(env.observations[0, 2]) * 50, -4)

    def test_restore_many_changes_only_the_chosen(self):
        with BatchEnv(self.level, num_envs=4, seed=0) as env:
            start = env.snapshot(2)
            forward = np.tile(np.array([0, 1, 0, 0, 0], np.float32), (4, 1))
            for _ in range(20):
                env.step(forward)
            before = env.observations.copy()
            env.restore_many({1: start, 3: start})
            np.testing.assert_array_equal(env.observations[[0, 2]], before[[0, 2]])
            self.assertTrue((env.observations[[1, 3], 2] < before[[1, 3], 2]).all())
            with self.assertRaises(Exception):
                env.restore_many({9: start})
            start.close()

    def test_new_metres_of_the_route_pay_once_and_starts_cover_it(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(16)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.5, reach_controls=30)
        self.addCleanup(starts.close)
        starts.begin(0)
        self.assertGreater(len(set(starts.begun.tolist())), 2)
        self.assertIn(-1, starts.begun.tolist())
        forward, back = torch.zeros((16, 5)), torch.zeros((16, 5))
        forward[:, 1], back[:, 1] = 1, -1
        paid = {}
        for name, action in (("forward", forward), ("back", back), ("again", forward)):
            total = torch.zeros(16)
            for _ in range(12):
                _, _, term, trunc, _, reached = env.step_autoreset(action, action, 1, 3)
                total += starts.progress.step(reached, term | trunc)
            paid[name] = total.sum().item()
        self.assertGreater(paid["forward"], 1)
        self.assertLess(paid["back"], 0.4 * paid["forward"])  # his speed carries him a little further
        self.assertLess(paid["again"], 0.5 * paid["forward"])
        done = torch.zeros((4, 16), dtype=torch.bool)
        done[1, 5] = True
        rewards = torch.zeros((4, 16))
        ended = starts.after_rollout(done, done.clone(), rewards, 9)
        self.assertTrue(ended[5])
        self.assertFalse(ended[0])
        self.assertIn("spawn_reach", starts.metrics())

    def test_some_go_on_from_where_they_fell(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(16)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, reach_controls=30, fall_share=1.0)
        self.addCleanup(starts.close)
        starts.begin(0)
        places, here = starts.progress.places, env.observations[:, :3] * 50.0
        starts.progress.at[:] = len(places) - 1
        off = torch.zeros(16, dtype=torch.bool)
        off[:8] = True
        behind = torch.cdist(here, places).min(1).indices < len(places) - 1
        fell = starts._fall(off, here)
        self.assertEqual(fell.tolist(), (off & behind).tolist())
        self.assertTrue(fell.any())
        self.assertTrue((starts.begun[fell] == -2).all())
        self.assertTrue((starts.progress.at[fell] < len(places) - 1).all())
        self.assertTrue((starts.progress.at[~fell] == len(places) - 1).all())

    def test_a_fall_ends_the_episode_at_its_own_decision(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(4)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, lost_cost=1.0, watch=6)
        self.addCleanup(starts.close)
        starts.begin(0)
        starts.restart_watch()
        # 0 falls and stays below, 1 falls and comes back, 2 falls and dies, 3 never leaves the route.
        fallen = ((2, 3, 4, 5), (2, 3), (2, 3), ())
        done = torch.zeros((6, 4), dtype=torch.bool)
        done[4, 2] = True
        for step in range(6):
            reached = env.observations.clone()
            for i, steps in enumerate(fallen):
                reached[i, 1] -= 30.0 / 50.0 * (step in steps)
            starts.progress.step(reached, done[step])
        rewards = torch.zeros((6, 4))
        ended = starts.after_rollout(done, torch.zeros_like(done), rewards, 9)
        self.assertEqual(ended.tolist(), [True, True, True, False])
        self.assertTrue(done[2, :3].all())
        self.assertEqual(rewards[2].tolist(), [-1.0, -1.0, -1.0, 0.0])
        self.assertEqual(rewards.sum().item(), -3.0)  # not charged again at the end
        self.assertEqual(starts.skip.nonzero().tolist(),
                         [[3, 0], [3, 1], [3, 2], [4, 0], [4, 1], [4, 2], [5, 0], [5, 1]])
        self.assertFalse(starts.progress.gone.any() or starts.progress.log.any())

    def test_a_flight_between_two_parts_of_the_route_is_no_fall(self):
        from mario_rl.route_training import RouteProgress, RouteStarts

        env = self.env(2)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, watch=3)
        self.addCleanup(starts.close)
        self.assertFalse(starts.leaps.any())  # this route has no gap
        path = torch.tensor([[float(i), 0.0, 0.0] for i in range(60)] + [[300.0 + i, 0.0, 0.0] for i in range(60)])
        leaps = torch.zeros(len(path), dtype=torch.bool)
        leaps[59] = True
        route = RouteProgress(path.tolist(), 2, "cpu", ahead=4, radius=0.5)
        route.watch_falls(path, torch.arange(len(path)), 15.0, 3, leaps)
        route.at[:] = torch.tensor([59, 40])
        high, no = torch.tensor([[150 / 50, 2.0, 0.0], [40 / 50, 2.0, 0.0]]), torch.zeros(2, dtype=torch.bool)
        route.step(high, no)
        self.assertEqual(route.gone.tolist(), [False, True])

    def test_a_start_from_which_all_fail_is_dropped(self):
        from mario_rl.route_training import OwnStart, RouteStarts

        env = self.env(4)
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, hopeless=3)
        self.addCleanup(starts.close)
        lost, hard = OwnStart(env.snapshot(0), 0), OwnStart(env.snapshot(1), 0)
        starts.own[2] = [lost, hard]
        for ok in (False, True, False, False):
            starts._judge(2, hard, ok)
            starts._judge(2, lost, False)
        self.assertEqual(starts.own[2], [hard])
        self.assertEqual((hard.tries, hard.wins, starts.dropped), (4, 1, 1))

    def test_weak_starts_have_one_hit_left(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(16)
        if not hasattr(env.batch._lib, "mrl_set_health"):
            self.skipTest("needs a library with mrl_set_health")
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, weak=0.5)
        self.addCleanup(starts.close)
        starts.begin(0)
        health = [env.batch.state(i)["health"] for i in range(16)]
        self.assertEqual(min(health), 1)
        self.assertGreater(max(health), 1)
        for i, h in enumerate(health):
            self.assertLessEqual(float(env.observations[i, 13]) == float(env.observations[health.index(1), 13]), h == 1)
        env.batch.set_health(5, health.index(1))
        self.assertEqual(env.batch.state(health.index(1))["health"], 1)
        with self.assertRaises(ValueError):
            env.batch.set_health(0)

    def test_what_he_reached_by_himself_is_kept_with_one_hit_left(self):
        from mario_rl.route_training import OwnStart, RouteStarts

        env = self.env(16)
        if not hasattr(env.batch._lib, "mrl_set_health"):
            self.skipTest("needs a library with mrl_set_health")
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, own_share=1.0, weak=1.0)
        self.addCleanup(starts.close)
        starts.own[2] = [OwnStart(env.snapshot(0), starts.anchor_place[2])]
        starts.begin(0)
        own = starts.begun == 2
        self.assertTrue(own.any() and not own.all())
        self.assertEqual(starts.fresh.tolist(), own.tolist())

    def test_turned_copies_show_other_angles_and_leave_the_replay_alone(self):
        from mario_rl.route_training import RouteStarts

        level = json.loads(self.level.read_text(encoding="utf-8"))
        x, y, z = level["spawn"]["position"]
        level.update(observe_turning=True, meshes=[{
            "id": "ring", "position": [x, y - 8, z], "vertices": [[0, 0, 0], [30, 0, 0], [0, 0, 30]],
            "triangles": [[0, 2, 1]], "surfaces": ["SURFACE_DEFAULT"],
            "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.5}}])
        self.level.write_text(json.dumps(level), encoding="utf-8")
        env = self.env(16)
        if not hasattr(env.batch._lib, "mrl_set_mesh_clock"):
            self.skipTest("needs a library with mrl_set_mesh_clock")
        plain = RouteStarts(env, self.route, num_anchors=6, standing=1)
        self.addCleanup(plain.close)
        starts = RouteStarts(env, self.route, num_anchors=6, standing=1, spawn_share=0.0, own_share=0.0, turned=5)
        self.addCleanup(starts.close)
        self.assertEqual(starts.path.tolist(), plain.path.tolist())
        self.assertEqual(starts.metrics()["route_turned"], 5 * len(starts.anchors))
        for a, copies in enumerate(starts.turned):
            env.restore_many({0: starts.anchors[a], **{i + 1: s for i, s in enumerate(copies)}})
            poses = [env.batch.state(i) for i in range(6)]
            self.assertEqual({tuple(p["position"]) for p in poses}, {tuple(poses[0]["position"])})
        env.step_autoreset(torch.zeros((16, 5)), torch.zeros((16, 5)), 1, 3)
        self.assertGreater(len(set(env.observations[:6, 48].tolist())), 3)

    def test_turned_copies_run_the_machinery_of_tick_tock_clock_while_the_player_is_held(self):
        from mario_rl.route_training import RouteStarts

        level = json.loads(self.level.read_text(encoding="utf-8"))
        x, y, z = level["spawn"]["position"]
        level.update(meshes=[{
            "id": "prism", "position": [x + 8, y, z], "vertices": [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
            "triangles": [[0, 2, 1]], "surfaces": ["SURFACE_DEFAULT"],
            "motion": {"kind": "rotate", "axis": [0, 0, 1], "speed": 0, "amplitude": 1.0,
                       "ttc": {"actor": "rotating_solid", "clock": "fast", "scale": 0.01, "parameter": 0, "sides": 3}}}])
        self.level.write_text(json.dumps(level), encoding="utf-8")
        env = self.env(16)
        starts = RouteStarts(env, self.route, num_anchors=6, standing=1, spawn_share=0.0, own_share=0.0, turned=9)
        self.addCleanup(starts.close)
        copies = starts.turned[1]
        self.assertGreater(len(copies), 5)
        env.restore_many({0: starts.anchors[1], **{i + 1: s for i, s in enumerate(copies)}})
        poses = [env.batch.state(i) for i in range(len(copies) + 1)]
        self.assertEqual({tuple(p["position"]) for p in poses}, {tuple(poses[0]["position"])})
        env.step_autoreset(torch.zeros((16, 5)), torch.zeros((16, 5)), 1, 3)
        rows = {tuple(row) for row in env.observations[:len(copies) + 1, 54:64].tolist()}
        self.assertGreater(len(rows), 1)

    def test_platforms_that_wait_for_the_player_keep_their_angle_in_half_of_the_starts(self):
        import random

        from mario_rl.route_training import RouteStarts

        level = json.loads(self.level.read_text(encoding="utf-8"))
        ring = {"id": "ring", "position": [0, -8, 0], "vertices": [[0, 0, 0], [30, 0, 0], [0, 0, 30]],
                "triangles": [[0, 2, 1]], "surfaces": ["SURFACE_DEFAULT"],
                "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.5}}
        waits = dict(ring, id="waits", motion=dict(ring["motion"], activation={"kind": "distance", "meters": 60}))
        level.update(meshes=[ring, waits])
        self.level.write_text(json.dumps(level), encoding="utf-8")
        starts, turned = RouteStarts.__new__(RouteStarts), []
        starts.env, starts.rng = self.env(1), random.Random(1)

        class Clocks:
            def set_mesh_clock(self, mesh, seconds):
                turned.append(mesh)

        for _ in range(200):
            starts._turn(Clocks(), *starts._turning())
        self.assertEqual(turned.count("ring"), 200)
        self.assertTrue(70 < turned.count("waits") < 130)

    def test_one_stretch_can_be_practised_by_itself(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(16)
        with self.assertRaisesRegex(ValueError, "no start"):
            RouteStarts(env, self.route, num_anchors=6, standing=1, only=(10**6, 10**6 + 1))
        every = RouteStarts(env, self.route, num_anchors=8, standing=1)
        self.addCleanup(every.close)
        low, high = every.anchor_steps[1], every.anchor_steps[-1]
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.5, only=(low, high))
        self.addCleanup(starts.close)
        self.assertEqual(starts.only, list(range(1, len(starts.anchors))))
        starts.begin(3)
        self.assertTrue(set(starts.begun.tolist()) <= set(starts.only))
        self.assertEqual(starts.fresh.tolist(), [a in starts.doors for a in starts.begun.tolist()])
        self.assertEqual(len(starts.metrics()["route_rates"]), len(starts.only))

    def test_chosen_stretches_are_practised_more_often(self):
        from mario_rl.route_training import RouteStarts

        env = self.env(256)
        every = RouteStarts(env, self.route, num_anchors=8, standing=1)
        self.addCleanup(every.close)
        step = every.anchor_steps[2]
        starts = RouteStarts(env, self.route, num_anchors=8, standing=1, spawn_share=0.0, more=[(step, step, 50)])
        self.addCleanup(starts.close)
        self.assertEqual(starts.only, every.only)
        starts.begin(3)
        begun = starts.begun.tolist()
        self.assertGreater(begun.count(2), len(begun) // 2)
        self.assertGreater(len(set(begun)), 1)
        for wrong in ((10**6, 10**6 + 1, 2), (step, step, 0)):
            with self.assertRaisesRegex(ValueError, "to repeat"):
                RouteStarts(env, self.route, num_anchors=8, standing=1, more=[wrong])

    def test_a_route_can_join_parts(self):
        from mario_rl.route_training import RouteStarts, route_parts

        joined = self.folder / "joined.json"
        joined.write_text(json.dumps(dict(parts=[dict(route="route.json", last=40), dict(route="route.json", first=42)])))
        self.assertEqual([p[2:4] for p in route_parts(joined)], [(0, 40), (42, self.count)])
        starts = RouteStarts(self.env(2), joined, num_anchors=4)
        self.addCleanup(starts.close)
        self.assertEqual(len(starts.path), self.count - 2)
        joined.write_text(json.dumps(dict(parts=[dict(route="route.json", last=40)])))
        with self.assertRaisesRegex(ValueError, "does not reach the goal"):
            RouteStarts(self.env(2), joined, num_anchors=4)

    def test_a_part_may_begin_away_from_the_start_of_the_course(self):
        from mario_rl.route_training import RouteStarts

        with BatchEnv(self.level, num_envs=1, seed=0) as env:
            walk = action_table("platformer54").astype(np.float32)[FORWARD][None]
            for _ in range(40):
                env.step(walk)
            there, count = env.state(0)["position"], 0
            env.reset(seed=0)
            env.follow(there, np.zeros(3), False)
            while not env.terminated[0]:
                env.step(walk)
                count += 1
        joined = self.folder / "joined.json"
        joined.write_text(json.dumps(dict(parts=[
            dict(route="route.json", last=40), dict(route="route.json", last=count, start=there, played_on=self.level.name)])))
        starts = RouteStarts(self.env(2), joined, num_anchors=4)
        self.addCleanup(starts.close)
        steps = torch.linalg.vector_norm(starts.path[1:] - starts.path[:-1], dim=1)
        self.assertLess(float(steps.max()), 1.0)  # neither level takes him back to the start

    def test_an_older_route_is_carried_past_a_danger_it_did_not_have(self):
        from mario_rl.route_training import RouteStarts

        older = self.folder / "older.json"
        older.write_text(self.level.read_text(encoding="utf-8"), encoding="utf-8")
        with BatchEnv(self.level, num_envs=1, seed=0) as env:
            for _ in range(40):
                env.step(action_table("platformer54").astype(np.float32)[FORWARD][None])
            there = env.state(0)["position"]
        level = json.loads(older.read_text(encoding="utf-8"))
        x, y, z = there
        wire = dict(path=[[x, y, z - 6 + k / 2] for k in range(25)], posts=[], layers=1, radius=0.3)
        level["hazards"] = [dict(id="wire", kind="electric_rail", position=list(there), electric_rail=wire)]
        self.level.write_text(json.dumps(level), encoding="utf-8")
        joined = self.folder / "joined.json"
        for kept in (False, True):
            part = dict(route="route.json", last=self.count, played_on=older.name, kept_healthy=kept)
            joined.write_text(json.dumps(dict(parts=[part])))
            starts = RouteStarts(self.env(2), joined, num_anchors=4)
            self.addCleanup(starts.close)
            self.assertEqual(len(starts.path), self.count)
            self.assertEqual(starts.spared > 0, kept)
            there_again = np.linalg.norm(starts.path.cpu().numpy() - there, axis=1).min()
            self.assertLess(there_again, 0.3)  # the wire does not turn him away

    def test_a_route_may_follow_poses_recorded_in_another_level(self):
        from mario_rl.route_training import RouteStarts

        walk, poses = action_table("platformer54").astype(np.float32)[FORWARD][None], []
        with BatchEnv(self.level, num_envs=1, seed=0) as env:
            while not env.terminated[0]:
                env.step(walk)
                state = env.state(0)
                poses.append([state[key] for key in ("position", "velocity", "grounded", "up")])
        columns = dict(zip(("position", "velocity", "grounded", "up"), map(np.array, zip(*poses))))
        np.savez(self.folder / "poses.npz", **columns)
        # The controls alone lead nowhere: the poses carry him to the goal.
        (self.folder / "still.json").write_text(json.dumps(dict(seed=0, controls=np.zeros((self.count, 5)).tolist())))
        joined = self.folder / "joined.json"
        joined.write_text(json.dumps(dict(parts=[
            dict(route="still.json", last=self.count - 1, poses="poses.npz"), dict(route="route.json", last=self.count)])))
        starts = RouteStarts(self.env(2), joined, num_anchors=4)
        self.addCleanup(starts.close)
        np.testing.assert_allclose(starts.path[20].cpu(), columns["position"][19], atol=0.01)

    def test_lessons_hold_what_he_saw_and_pressed_on_the_route(self):
        import torch
        from mario_rl.accelerated import lesson_loss
        from mario_rl.route_training import RouteStarts, lesson_choices
        rays = np.eye(3, dtype=np.float32)
        starts = RouteStarts(self.env(4), self.route, num_anchors=8, standing=1, rays=rays)
        seen, sensed, pressed = map(np.stack, zip(*starts.seen))
        self.assertEqual((len(seen), sensed.shape[1], pressed.shape[1:]), (len(starts.path) // 2, 3, (2, 5)))
        np.testing.assert_allclose(seen[:, :3] * 50, starts.path[:len(seen) * 2:2].cpu(), atol=1e-4)
        first = torch.zeros((4, 8))
        first[1, 0], first[2, 0], first[2, 2], first[3, 0] = 1, 1, 1, -1
        near = lesson_choices(torch.tensor([[[0.9, 0.4, 0, 0, 0]] * 2]), first, first)
        self.assertEqual(near.tolist(), [[False, True, False, False]])
        logits = torch.zeros((1, 4), requires_grad=True)
        lesson_loss(logits, near).backward()
        self.assertLess(logits.grad[0, 1], 0)
        self.assertGreater(logits.grad[0, 0], 0)

    def test_a_pressed_jump_is_kept_while_he_rises(self):
        from mario_rl.rollout import keep_jump

        seen = torch.zeros((4, 64))
        seen[:, 4] = torch.tensor([0.4, 0.4, -0.2, 0.4])
        seen[3, 12] = 1
        self.assertEqual(keep_jump(torch.tensor([True, False, True, True]), seen).tolist(), [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
