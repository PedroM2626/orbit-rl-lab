"""Regression checks for optional learner tools. No ROMs or CUDA required."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
import profile_cuda_run as monitor
import benchmark_training_gpu as benchmark

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    import plan_chaos_completion as planner
    import train_sunshine_secret_pure_rl as sunshine
    import evaluate_sunshine_secret_pure_rl as evaluation
    import eval_coin_courses as coins
    import coin_courses
    import train_procedural_goto_rl as procedural


class MonitorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stub = patch.object(monitor.tempfile, "gettempdir", return_value=directory.name)
        stub.start()
        self.addCleanup(stub.stop)

    def test_guard_releases_reservation_even_before_device_context_exists(self):
        path = Path(tempfile.gettempdir()) / "mario_rl_cuda.lock"
        with path.open("a+b") as first, path.open("a+b") as other:
            self.assertTrue(monitor.try_reserve(first))
            self.assertFalse(monitor.try_reserve(other))
        with path.open("a+b") as third:
            self.assertTrue(monitor.try_reserve(third))

    def test_wait_idle_rechecks_load_before_launching(self):
        busy = dict(processes=[dict(process_name="python.exe")])
        quiet = dict(processes=[])
        log = Path(tempfile.gettempdir()) / "wait.jsonl"
        argv = ["monitor", "--log", str(log), "--wait-idle", "45", "train.py"]
        with patch.object(sys, "argv", argv), patch.object(monitor.time, "sleep") as sleep, \
                patch.object(monitor, "sample", side_effect=[busy, quiet]), \
                patch.object(monitor.subprocess, "Popen") as launch:
            child = launch.return_value
            child.pid, child.returncode, child.poll.return_value = 2, 0, 0
            self.assertEqual(monitor.main(), 0)
        sleep.assert_called_once()
        launch.assert_called_once()
        self.assertEqual([row["event"] for row in benchmark.rows(log)], ["waiting", "before", "start", "exit"])

    def test_overlap_after_launch_is_reported_without_stopping_a_learner(self):
        quiet = dict(processes=[])
        overlap = dict(processes=[dict(process_name="python.exe", pid=str(k)) for k in (7, 8)])
        with tempfile.TemporaryDirectory() as work, patch.object(monitor, "sample", side_effect=[quiet, overlap]), \
                patch.object(monitor.subprocess, "Popen") as launch:
            log = Path(work) / "gpu.jsonl"
            child = launch.return_value
            child.pid, child.returncode = 4, 0
            child.poll.side_effect = [None, 0]
            child.wait.side_effect = monitor.subprocess.TimeoutExpired("trainer", 1)
            with patch.object(sys, "argv", ["monitor", "--log", str(log), "--require-idle", "train.py"]), \
                    patch.object(sys, "stderr"):
                self.assertEqual(monitor.main(), 0)
            self.assertEqual(benchmark.rows(log)[-1]["peak_python_jobs"], 2)
            child.terminate.assert_not_called()

    def test_training_benchmark_requires_both_scores_and_a_complete_run(self):
        history = [dict(phase="pure", transitions=100),
                   dict(eval="pure", greedy=dict(success_rate=1), sampled=dict(success_rate=0.6),
                        transitions=50, elapsed_s=2),
                   dict(eval="final", greedy=dict(success_rate=1), sampled=dict(success_rate=0.8),
                        transitions=100, elapsed_s=4)]
        telemetry = [dict(event="sample", processes=[], cards=[]), dict(event="exit", returncode=0)]
        summary = benchmark.summarize(history, telemetry, 0.8, 100)
        self.assertEqual(summary["first_goal"]["elapsed_s"], 4)
        self.assertEqual(summary["controls_per_s"], 25)
        self.assertIsNone(benchmark.summarize(history, telemetry, 0.9, 100)["first_goal"])
        with self.assertRaises(ValueError):
            benchmark.summarize(history[:-1], telemetry, 0.8, 100)
        with self.assertRaises(ValueError):
            benchmark.summarize(history, telemetry[:-1], 0.8, 100)

    def test_busy_gpu_keeps_existing_process_and_log(self):
        busy = dict(cards=[], processes=[dict(process_name="Python.exe", pid="42")])
        with tempfile.TemporaryDirectory() as work, patch.object(monitor, "sample", return_value=busy), \
                patch.object(monitor.subprocess, "Popen") as launch:
            log = Path(work) / "gpu.jsonl"
            argv = ["monitor", "--log", str(log), "--require-idle", "train.py"]
            with patch.object(sys, "argv", argv), patch.object(sys, "stderr"):
                self.assertEqual(monitor.main(), 2)
                saved = log.read_bytes()
                with self.assertRaises(FileExistsError):
                    monitor.main()
            launch.assert_not_called()
            self.assertEqual([json.loads(row)["event"] for row in saved.splitlines()], ["before", "blocked"])
            self.assertEqual(saved, log.read_bytes())

    def test_blocking_and_exit_status_apply_to_child(self):
        with tempfile.TemporaryDirectory() as work, patch.object(monitor, "sample", return_value=dict(processes=[])), \
                patch.object(monitor.subprocess, "Popen") as launch, patch.dict(monitor.os.environ, CUDA_LAUNCH_BLOCKING="0"):
            log = Path(work) / "gpu.jsonl"
            launch.return_value.pid = 7
            launch.return_value.returncode = 17
            launch.return_value.poll.return_value = 17
            argv = ["monitor", "--log", str(log), "--blocking", "train.py", "--seed", "3"]
            with patch.object(sys, "argv", argv):
                self.assertEqual(monitor.main(), 17)
            self.assertEqual(launch.call_args.kwargs["env"]["CUDA_LAUNCH_BLOCKING"], "1")
            self.assertEqual(launch.call_args.args[0][-2:], ["--seed", "3"])
            self.assertEqual(monitor.os.environ["CUDA_LAUNCH_BLOCKING"], "0")
            self.assertEqual(json.loads(log.read_text().splitlines()[-1])["returncode"], 17)


@unittest.skipUnless(torch is not None, "needs PyTorch")
class IntegrityTests(unittest.TestCase):
    def test_grouped_restarts_keep_the_sequential_sampling_distribution(self):
        for solved in (False, True):
            batched = sunshine.CountArchive(np.random.default_rng(4), 3.0)
            original = sunshine.Archive(np.random.default_rng(4))
            for archive in (batched, original):
                archive.solved = solved
                archive.cells = {i: dict(distance=float(i % 7), seen=i+1, chosen=i % 4, key=i)
                                 for i in range(40)}
            self.assertEqual([a["key"] for a in batched.choose_many(80)],
                             [original.choose()["key"] for _ in range(80)])
            self.assertEqual(original.cells, batched.cells)

    def test_chunked_intrinsic_returns_match_original_including_tail_and_ends(self):
        for steps in (1, 5):
            rnd = sunshine.Rnd("cpu")
            obs = torch.randn(steps, 7, sunshine.FEATURE_DIM)
            tail = torch.randn_like(obs[0])
            done = torch.randint(2, (steps, 7)).float()
            value = lambda x: x[..., 0] + x[..., 1]
            nov, values, last = sunshine.intrinsic_rollout(rnd, value, obs, tail, done, chunk=4)
            expected = rnd.novelty(torch.cat([obs[1:], tail[None]], 0)) * (1 - done)
            torch.testing.assert_close(nov, expected)
            torch.testing.assert_close(values, value(obs))
            torch.testing.assert_close(last, value(tail))
            self.assertNotIn("columns", rnd.state_dict())

    def test_mixed_training_keeps_variant_on_base_courses_only(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "base.json"
            base = coin_courses.course(12, 0.5)
            path.write_text(json.dumps(base))
            args = SimpleNamespace(base=path, source="mixed", base_variant="main", seed=5,
                                   start_difficulty=0.5, difficulty="curriculum", physics_jitter=0)
            source = procedural.CourseSource(args)
            levels = [source.next() for _ in range(4)]
            self.assertEqual([variant for _, _, variant in levels], [None, "main", None, "main"])
            self.assertEqual([level["metadata"]["seed"] for level, _, _ in levels], [500001, 12, 500003, 12])
            self.assertEqual(source.base, base)

    def test_replay_must_end_on_the_expected_control_and_preserve_verified_records(self):
        with tempfile.TemporaryDirectory() as work, patch.object(planner, "BatchEnv") as factory:
            env = factory.return_value.__enter__.return_value
            env.step.return_value = (None, [35], [True], [False], None)
            state = dict(health=6, purple_coins=100, success=True, terminated=True, truncated=False)
            env.state.return_value = state
            folder = Path(work)
            def report(controls=1, limit=3600):
                return planner.report(folder, "unused", [0, 0], 42, controls, limit=limit)
            self.assertTrue(report())
            env.step.assert_called_once()
            saved = (folder / "completion.json").read_bytes()
            self.assertFalse(report(2))
            self.assertFalse(report(limit=0))
            for change in (dict(success=False), dict(truncated=True), dict(purple_coins=99)):
                env.state.return_value = {**state, **change}
                self.assertFalse(report())
            self.assertEqual((folder / "completion.json").read_bytes(), saved)
            self.assertFalse(json.loads((folder / "rejected_replay.json").read_text())["verified"])

    def test_held_actions_round_trip_and_legacy_taps(self):
        old, taps = sunshine.action_tables()
        expanded, held = sunshine.action_tables(hold_jump=True)
        np.testing.assert_array_equal(expanded[:len(old)], old)
        np.testing.assert_array_equal(held[:len(old)], taps)
        self.assertTrue((held[len(old):, 2] == 1).all())
        model = sunshine.Policy(sunshine.FEATURE_DIM, len(old), 16)
        checkpoint = dict(model=model.state_dict(), actions=old.tolist(), repeat=2)
        with tempfile.TemporaryDirectory() as work, patch.multiple(
                sunshine, ACTIONS=expanded, HOLD=held, AIR_CROUCH_MASK=False, MASK=False):
            target = sunshine.Policy(sunshine.FEATURE_DIM, len(expanded), 16)
            sunshine.load_weights(target, checkpoint)
            torch.testing.assert_close(target.policy.weight[:len(old)], model.policy.weight)
            path = Path(work) / "test.pt"
            sunshine.save_checkpoint(dict(checkpoint, model=target.state_dict(), actions=expanded.tolist()), path)
            evaluation.load_policy(path, "cpu")
            self.assertEqual(sunshine.expand_controls([9, len(old)], 2)[1][2], 0)
            self.assertEqual(sunshine.expand_controls([9, len(old)], 2)[3][2], 1)
            torch.save(checkpoint, path)
            evaluation.load_policy(path, "cpu")
            np.testing.assert_array_equal(sunshine.HOLD, taps)

    def test_jitter_applies_to_fixed_stage_without_changing_source(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            original = folder / "stage.json"
            source = json.dumps(coin_courses.course(12, 0.5))
            original.write_text(source)
            with patch.dict(coins.STAGES, {"chaos": (str(original), "main")}):
                _, path, _ = coins.suite("chaos", folder, 1, 0.1)[0]
            self.assertIn("physics_factors", json.loads(Path(path).read_text())["metadata"])
            self.assertEqual(original.read_text(), source)
