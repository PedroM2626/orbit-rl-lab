"""Regression tests for grouped vector decisions, rewards and recovery."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mario_rl.rollout import Progress, NativeRollout, crouch_masked_in_air, eight_way
    from mario_rl.accelerated import Actor
    from mario_rl.gpu import GpuBatchEnv, default_library
    from mario_rl.training_state import SETTINGS, write_state, read_state, check_settings
    import train_sunshine_secret_pure_rl as sun


@unittest.skipUnless(torch is not None, "needs PyTorch")
class StickTests(unittest.TestCase):
    def test_gpu_training_evaluation_uses_matching_physics(self):
        import train_accelerated_ppo as trainer
        args = SimpleNamespace(hidden=16, seed=10, level="unused", variant="test",
                               eval_episodes=1, updates=1)
        first, hold = sun.action_tables()
        model = sun.Policy(sun.FEATURE_DIM, len(first), 16)
        with patch.object(sun, "evaluate", return_value=({"success_rate": 0}, None)) as evaluate:
            trainer.evaluate(args, model, first, hold, 100, 1, 10, 0, library="matching-build")
        self.assertEqual(len(evaluate.call_args_list), 2)
        for call in evaluate.call_args_list:
            self.assertEqual(call.kwargs["library"], "matching-build")

    def test_hidden_counters_leave_the_rest_of_the_input_alone(self):
        raw, rays = torch.rand(3, 64) + 1, torch.rand(3, len(sun.RAYS))
        shown = sun.Featurizer(3, 100).from_tensors(raw, rays).clone()
        with patch.object(sun, "MASK_COUNTERS", True):
            hidden = sun.Featurizer(3, 100).from_tensors(raw, rays)
        self.assertTrue((hidden[:, 14:17] == 0).all())
        shown[:, 14:17] = 0
        self.assertTrue(torch.equal(hidden, shown))

    def test_only_the_old_trainers_masked_the_crouch_in_the_air(self):
        self.assertTrue(crouch_masked_in_air({"air_crouch_mask": True}))
        self.assertFalse(crouch_masked_in_air({"air_crouch_mask": True, "mask_clock": False}))
        self.assertFalse(crouch_masked_in_air({"air_crouch_mask": False}))
        self.assertFalse(crouch_masked_in_air({}))

    def test_eight_way_stick_matches_the_retail_keys_and_keeps_the_heading(self):
        from dolphin_policies import Stick
        turn, heading = .3, 1.0
        camera = ((math.cos(turn), 0., math.sin(turn)), (0., 1., 0.), (0., 0., 1.))
        retail, error = Stick(), torch.zeros((2, 2))
        cos, sin = torch.full((2,), math.cos(turn)), torch.full((2,), math.sin(turn))
        total = torch.zeros(2)
        for _ in range(40):
            control = torch.tensor([[math.cos(heading), math.sin(heading), 1., 0., 0.], [0., 0., 0., 1., 0.]])
            eight_way(control, error, cos, sin)
            keys = retail(dict(gravity=(0., -1., 0.), camera=camera), (math.cos(heading), 0., math.sin(heading)))
            x = ("d" in keys) - ("a" in keys)
            y = ("s" in keys) - ("w" in keys)  # up on the stick is away from the camera
            length = math.hypot(x, y)
            expected = ((x * math.cos(turn) - y * math.sin(turn)) / length,
                        (x * math.sin(turn) + y * math.cos(turn)) / length)
            self.assertAlmostEqual(control[0, 0].item(), expected[0], places=5)
            self.assertAlmostEqual(control[0, 1].item(), expected[1], places=5)
            self.assertEqual(control[0, 2:].tolist(), [1., 0., 0.])
            self.assertEqual(control[1].tolist(), [0., 0., 0., 1., 0.])
            total += control[0, :2]
        self.assertAlmostEqual(math.atan2(total[1], total[0]), heading, delta=.03)

    def test_a_run_leaves_only_part_of_the_side_of_a_slanted_stick(self):
        from dolphin_policies import Stick
        from dolphin_telemetry import world_direction
        # The camera looks along -z, so its right is x and up on the stick is -z.
        camera = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        states = [dict(gravity=(0., -1., 0.), camera=camera, grounded=on) for on in (True, False)]
        sticks, error = [Stick(.862), Stick(.862)], torch.zeros((2, 2))
        across, cos, sin = torch.tensor([.862, 1.]), torch.ones(2), torch.zeros(2)
        for degrees in (45, 50, 90, 130, 180, 225, 300, 0):
            x, z = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            control = torch.tensor([[x, z, 0., 0., 0.]] * 2)
            eight_way(control, error, cos, sin, across)
            for state, stick, row, share in zip(states, sticks, control, (.862, 1.)):
                expected = world_direction(state, stick(state, (x, 0., z)), share)
                self.assertAlmostEqual(row[0].item(), expected[0], places=5)
                self.assertAlmostEqual(row[1].item(), expected[2], places=5)
                if degrees == 45:
                    self.assertAlmostEqual(math.degrees(math.atan2(row[0], row[1])), 40.76 if share < 1 else 45., places=1)


@unittest.skipUnless(torch is not None, "needs PyTorch")
class ProgressTests(unittest.TestCase):
    def test_milestones_only_on_first_safe_landing(self):
        start = torch.zeros(1, 64)
        start[:, 0] = 1
        start[:, 13] = 1
        progress = Progress(start, torch.zeros(3), True)
        flag = torch.zeros(1, dtype=torch.bool)

        def step(x, on_ground=True, end=False):
            obs = start.clone()
            obs[:, 0] = x
            obs[:, 12] = float(on_ground)
            reward, done, win = progress.step(start if end else obs, torch.zeros(1),
                                              ~flag if end else flag, flag, flag, obs)
            self.assertEqual(done.item(), end)
            self.assertFalse(win.item())
            return reward.item()

        self.assertEqual(step(0.75, False), 0)
        self.assertAlmostEqual(step(0.75), 1.4, places=5)
        self.assertEqual(step(0.9), 0)
        self.assertEqual(step(0.75), 0)
        progress.advance()
        self.assertAlmostEqual(progress.target.item(), 0.3)
        self.assertEqual(step(0.6, end=True), 3)
        self.assertEqual(progress.best.item(), 50)
        self.assertAlmostEqual(step(0.6), 1.4, places=5)

    def test_resume_checks_level_settings_and_transition_budget(self):
        level = ROOT / "levels/avatar_mario64_lab.json"
        config = dict.fromkeys(SETTINGS, False)
        config.update(steps=8, num_envs=16, variant="mario")
        args = SimpleNamespace(level=level, updates=5, **config)
        saved = dict(args=config, update=2, transitions=512,
                     level_sha256=hashlib.sha256(level.read_bytes()).hexdigest())
        check_settings(args, saved)
        for field, value in (("transitions", 511), ("level_sha256", "changed"), ("update", 5)):
            with self.assertRaises(ValueError):
                check_settings(args, {**saved, field: value})
        args.variant = "other"
        with self.assertRaisesRegex(ValueError, "variant"):
            check_settings(args, saved)

    def test_failed_save_keeps_two_good_checkpoints(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for update in (1, 2):
                write_state(dict(training_format=1, update=update), folder)
            with patch.object(torch, "save", side_effect=OSError("short write")):
                with self.assertRaises(OSError):
                    write_state({}, folder)
            self.assertEqual(read_state(folder)["update"], 2)
            self.assertEqual(read_state(folder / "previous.pt")["update"], 1)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "needs CUDA")
class RolloutTests(unittest.TestCase):
    def setUp(self):
        if not default_library().exists():
            self.skipTest("needs GPU library")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        level = json.loads((ROOT / "levels/avatar_mario64_lab.json").read_text())
        level["max_steps"] = 5
        path = Path(folder.name) / "short.json"
        path.write_text(json.dumps(level))
        self.env = GpuBatchEnv(path, 16, "mario")
        self.addCleanup(self.env.close)
        if not hasattr(self.env._lib, "mrl_gpu_rollout"):
            self.skipTest("needs rebuilt GPU library")
        self.ref = GpuBatchEnv(path, 16, "mario")
        self.addCleanup(self.ref.close)

    def test_group_matches_each_individual_decision_and_next_rollout(self):
        env, ref = self.env, self.ref
        first, held = (torch.as_tensor(x, device="cuda") for x in sun.action_tables())
        model = sun.Policy(sun.FEATURE_DIM, len(first), 32).cuda()
        actor = Actor(model, precision="fp32", compiler="off", graphs=True, lr=3e-4, clip=0.2, entropy=0.01)
        features = sun.Featurizer(16, 5)
        buffers = [torch.empty(8, 16, sun.FEATURE_DIM, device="cuda") for _ in range(2)]
        rows = [torch.empty(8, 16, device="cuda", dtype=dtype) for dtype in
                (torch.long, torch.float, torch.float, torch.float, torch.bool, torch.bool)]
        goal = torch.tensor([0., 1., 42.], device="cuda")
        progress, reference = (Progress(e.observations, goal, True) for e in (env, ref))
        collector = NativeRollout(env, actor, features, sun.RAYS, first, held, progress, buffers, *rows)
        for i in range(3):
            slot = i % 2
            seed = 31 + 16 * 8 * i
            tail = collector.collect(slot, seed)
            for t in range(8):
                x = features.from_tensors(ref.observations, ref.sense_body(sun.RAYS, 12.0))
                torch.testing.assert_close(buffers[slot][t], x, rtol=0, atol=0)
                action = rows[0][t]
                with torch.no_grad():
                    logits, value = model(x)
                torch.testing.assert_close(rows[1][t], logits.log_softmax(1).gather(1, action[:, None])[:, 0])
                torch.testing.assert_close(rows[2][t], value)
                step = ref.step_autoreset(first[action], held[action], 2, seed + t * 16)
                for result, expected in zip(rows[3:], reference.step(*step)):
                    torch.testing.assert_close(result[t], expected, rtol=0, atol=0)
            torch.testing.assert_close(tail, features.from_tensors(ref.observations, ref.sense_body(sun.RAYS, 12.0)))
            self.assertTrue(rows[4].any())
            model.update_stats(buffers[slot].flatten(0, 1))

    def test_a_slip_repeats_the_last_action_and_keeps_the_choice(self):
        first, held = (torch.as_tensor(x, device="cuda") for x in sun.action_tables())
        model = sun.Policy(sun.FEATURE_DIM, len(first), 32).cuda()
        actor = Actor(model, precision="fp32", compiler="off", graphs=True, lr=3e-4, clip=0.2, entropy=0.01)
        rows = [torch.empty(8, 16, device="cuda", dtype=dtype) for dtype in
                (torch.long, torch.float, torch.float, torch.float, torch.bool, torch.bool)]
        progress = Progress(self.env.observations, torch.tensor([0., 1., 42.], device="cuda"), True)
        collector = NativeRollout(self.env, actor, sun.Featurizer(16, 5), sun.RAYS, first, held, progress,
                                  [torch.empty(8, 16, sun.FEATURE_DIM, device="cuda")], *rows, action_slip=0.5)
        collector.index.zero_()
        slipped = []
        for _ in range(64):
            last = collector.last_action.clone()
            collector.before[0].replay()
            chosen, done = rows[0][0], collector.last_action
            self.assertTrue(((done == chosen) | (done == last)).all())
            torch.testing.assert_close(collector.first, first[done])
            slipped.append((done != chosen).float().mean())
        # Other environments slip on every decision, about half of them.
        self.assertGreater(len({float(x) for x in slipped}), 3)
        self.assertTrue(0.35 < float(torch.stack(slipped).mean()) < 0.55)

    def test_a_fixed_camera_leaves_only_its_own_eight_directions(self):
        first, held = (torch.as_tensor(x, device="cuda") for x in sun.action_tables())
        model = sun.Policy(sun.FEATURE_DIM, len(first), 32).cuda()
        actor = Actor(model, precision="fp32", compiler="off", graphs=True, lr=3e-4, clip=0.2, entropy=0.01)

        def headings(**camera):
            rows = [torch.empty(8, 16, device="cuda", dtype=dtype) for dtype in
                    (torch.long, torch.float, torch.float, torch.float, torch.bool, torch.bool)]
            progress = Progress(self.env.observations, torch.tensor([0., 1., 42.], device="cuda"), True)
            collector = NativeRollout(self.env, actor, sun.Featurizer(16, 5), sun.RAYS, first, held, progress,
                                      [torch.empty(8, 16, sun.FEATURE_DIM, device="cuda")], *rows,
                                      eight_way_stick=True, **camera)
            collector.resample_yaw()
            collector.index.zero_()
            collector.before[0].replay()
            stick = collector.first[collector.first[:, :2].norm(dim=1) > 0.1]
            return torch.atan2(stick[:, 1], stick[:, 0]) / (math.pi / 4)

        fixed, drawn = headings(camera_yaw_deg=0.0), headings()
        self.assertGreater(len(fixed), 0)
        self.assertLess(float((fixed - fixed.round()).abs().max()), 1e-4)
        self.assertGreater(float((drawn - drawn.round()).abs().max()), 1e-3)

    def test_callback_failure_drains_group_and_releases_lock(self):
        env = self.env
        rays = env.sense_body(sun.RAYS, 12.0)
        controls = torch.zeros(16, 5, device="cuda")

        def replay(i):
            if i == 2:
                raise ValueError("stop group")

        with self.assertRaisesRegex(ValueError, "stop group"):
            env._rollout(4, controls, controls, 2, 1, rays, 12.0, replay)
        torch.testing.assert_close(env.reset(31), self.ref.reset(31))
