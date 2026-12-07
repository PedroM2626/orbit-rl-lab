"""Unit and integration tests for Experiment Tracking, Two-Track BenchmarkTask, and all 8 learners."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.benchmark_suite import (
    BenchmarkConfig,
    BenchmarkTask,
    InvariantRewardContract,
    KNOWN_ROUTE_REWARDS,
    PolylineRoute,
    ReverseAnchorCurriculum,
    UNKNOWN_ROUTE_REWARDS,
    build_reference_route_and_anchors,
)
from mario_rl.learners import ALL_ALGORITHMS, SILBuffer, run_benchmark_arm
from mario_rl.tracking import (
    ExperimentTracker,
    aggregate_study,
    format_markdown_table,
    query_metric_series,
    query_runs,
)


TUTORIAL = ROOT / "levels/tutorial.json"


class ExperimentTrackingTest(unittest.TestCase):
    def test_sqlite_jsonl_csv_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "experiments.db"
            for seed, succ in ((0, 2), (1, 4)):
                with ExperimentTracker(
                    study="unit_study",
                    track="known_route",
                    stage="tutorial",
                    variant="main",
                    algorithm="ppo",
                    reward_mode="waypoint_discrete",
                    spawn_mode="full_start",
                    obs_mode="vector",
                    seed=seed,
                    config={"lr": 3e-4},
                    root_dir=root,
                    db_path=db,
                    tensorboard=False,
                ) as tr:
                    tr.log_metrics(100, {"reward/total_mean": 1.5 + seed})
                    tr.log_evaluation(
                        step=100,
                        policy_mode="greedy",
                        eval_seed=42,
                        result={
                            "episodes": 4,
                            "successes": succ,
                            "clean_successes": succ,
                            "mean_return": 25.0 * succ / 4.0,
                            "mean_steps": 120.0,
                            "mean_route_progress": 0.5 + 0.1 * seed,
                            "max_route_progress": 1.0,
                            "best_goal_dist_m": 0.0,
                            "mean_damage": 0.0,
                        },
                    )
                    tr.finish({"real_transitions": 100}, status="completed")
                    self.assertTrue((tr.run_dir / "manifest.json").is_file())
                    self.assertTrue((tr.run_dir / "metrics.jsonl").is_file())
                    self.assertTrue((tr.run_dir / "metrics.csv").is_file())
                    self.assertTrue((tr.run_dir / "summary.json").is_file())

            runs = query_runs(db, study="unit_study", status="completed")
            self.assertEqual(len(runs), 2)
            series = query_metric_series(db, runs[0]["run_id"], "reward/total_mean")
            self.assertEqual(len(series), 1)
            agg = aggregate_study(db, "unit_study")
            self.assertEqual(len(agg), 1)
            self.assertEqual(agg[0]["seeds"], 2)
            self.assertEqual(agg[0]["total_successes"], 6)
            self.assertEqual(agg[0]["total_episodes"], 8)
            md = format_markdown_table(agg)
            self.assertIn("waypoint_discrete", md)


class InvariantContractAndTracksTest(unittest.TestCase):
    def test_contract_rejects_nonzero_death_penalty(self):
        with self.assertRaises(ValueError):
            InvariantRewardContract(death_penalty=1.0)
        with self.assertRaises(ValueError):
            InvariantRewardContract(death_penalty=-5.0)

    def test_unknown_route_rejects_route_anchor_spawns(self):
        cfg = BenchmarkConfig(
            track="unknown_route",
            reward_mode="dist3d_ratchet",
            spawn_mode="reverse_curriculum",
            obs_mode="vector",
            variant="main",
            num_envs=2,
        )
        with self.assertRaises(ValueError):
            BenchmarkTask(TUTORIAL, cfg)

    def test_sparse_only_gives_zero_shaping_and_zero_death_penalty(self):
        contract = InvariantRewardContract(goal_reward=50.0, damage_penalty=1.0, death_penalty=0.0)
        cfg = BenchmarkConfig(
            track="unknown_route",
            reward_mode="sparse_only",
            spawn_mode="full_start",
            obs_mode="vector",
            variant="main",
            num_envs=2,
            idle_limit=40,
        )
        with BenchmarkTask(TUTORIAL, cfg, contract) as task:
            # Walk backward off platform to force void death; verify reward stays 0.0 (no -5.0 Rust leak!)
            saw_term = False
            for _ in range(120):
                _, r, _, term, trunc, ended = task.step(np.array([2, 2], dtype=np.int64))
                # No star collected, no damage on void fall -> reward must be exactly 0.0!
                self.assertTrue(np.allclose(r, 0.0), f"Expected zero reward on non-goal/void steps, got {r}")
                if term.any():
                    saw_term = True
                    break
            self.assertTrue(saw_term or task.transitions > 0)

    def test_reverse_curriculum_unlocks_backward(self):
        cur = ReverseAnchorCurriculum(num_anchors=3, threshold=0.35, window=4, min_episodes=4, base_share=0.25, seed=0)
        self.assertEqual(cur.frontier, 1)
        self.assertEqual(cur.frontier_index, 2)
        # Verify canonical full_start (-1) is sampled from step 0 (before unlocking all anchors)
        draws = [cur.sample() for _ in range(400)]
        full_share = sum(1 for d in draws if d == -1) / len(draws)
        self.assertGreater(full_share, 0.15)
        self.assertLess(full_share, 0.35)
        for _ in range(4):
            cur.record(2, True)
        self.assertEqual(cur.frontier, 2)
        self.assertEqual(cur.frontier_index, 1)

    def test_all_reward_modes_step_cleanly(self):
        route, _, goal = build_reference_route_and_anchors(TUTORIAL, "main", capture_snapshots=False)
        for rmode in KNOWN_ROUTE_REWARDS:
            cfg = BenchmarkConfig(
                track="known_route",
                reward_mode=rmode,
                spawn_mode="full_start",
                obs_mode="vector",
                variant="main",
                num_envs=2,
            )
            with BenchmarkTask(TUTORIAL, cfg, route=route, goal_pos=goal) as task:
                _, r, _, _, _, _ = task.step(np.array([1, 1], dtype=np.int64))
                self.assertTrue(np.isfinite(r).all())
        for rmode in UNKNOWN_ROUTE_REWARDS:
            smode = "go_explore_archive" if rmode.startswith("go_explore") else "full_start"
            cfg = BenchmarkConfig(
                track="unknown_route",
                reward_mode=rmode,
                spawn_mode=smode,
                obs_mode="lidar" if rmode == "novelty_rnd_ngu" else "vector",
                variant="main",
                num_envs=2,
            )
            with BenchmarkTask(TUTORIAL, cfg, route=route, goal_pos=goal) as task:
                for _ in range(3):
                    _, r, _, _, _, _ = task.step(np.array([1, 1], dtype=np.int64))
                    self.assertTrue(np.isfinite(r).all())


class AllLearnersIntegrationTest(unittest.TestCase):
    def test_all_eight_learners_run_and_track_end_to_end(self):
        route, _, goal = build_reference_route_and_anchors(TUTORIAL, "main", capture_snapshots=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "experiments.db"
            for algo in ALL_ALGORITHMS:
                cfg = BenchmarkConfig(
                    track="known_route",
                    reward_mode="route_continuous_ratchet",
                    spawn_mode="full_start",
                    obs_mode="vector",
                    variant="main",
                    num_envs=4,
                    seed=0,
                    max_episode_steps=80,
                    idle_limit=40,
                )
                out = run_benchmark_arm(
                    study="smoke_learners",
                    level_path=str(TUTORIAL),
                    algorithm=algo,
                    config=cfg,
                    route=route,
                    goal_pos=goal,
                    total_transitions=512,
                    eval_every=512,
                    eval_episodes=2,
                    device="cpu",
                    root_dir=str(root),
                    db_path=str(db),
                    tensorboard=False,
                )
                self.assertGreaterEqual(out["real_transitions"], 512, f"{algo} transitions")
                self.assertIsNotNone(out["final_eval"], f"{algo} final_eval")
                self.assertIn("mean_route_progress", out["final_eval"])
                # Verify learner actually logged at least one training/update metric!
                run_metrics = (Path(out["run_dir"]) / "metrics.jsonl").read_text(encoding="utf-8")
                self.assertIn("learner/", run_metrics, f"{algo} never logged a learner update!")
                self.assertTrue((Path(out["run_dir"]) / "final.pt").is_file(), f"{algo} missing final.pt")
                self.assertTrue((Path(out["run_dir"]) / "best.pt").is_file(), f"{algo} missing best.pt")
            agg = aggregate_study(db, "smoke_learners")
            self.assertEqual(len(agg), len(ALL_ALGORITHMS))

    def test_sil_buffer_computes_exact_discounted_returns(self):
        buf = SILBuffer((4,), capacity=16, gamma=0.5)
        obs = [np.full(4, float(t), dtype=np.float32) for t in range(3)]
        buf.add_episode(obs, [0, 1, 2], [1.0, 2.0, 4.0])
        self.assertEqual(buf.size, 3)
        # R_2 = 4.0, R_1 = 2.0 + 0.5*4.0 = 4.0, R_0 = 1.0 + 0.5*4.0 = 3.0
        np.testing.assert_allclose(buf.returns[:3], [3.0, 4.0, 4.0])
        s_o, s_a, s_r = buf.sample(8, np.random.default_rng(0))
        self.assertEqual(s_o.shape, (3, 4))
        self.assertEqual(s_a.shape, (3,))
        self.assertEqual(s_r.shape, (3,))
        # Verify top-K retention: filling buffer with lower-return episodes never evicts high returns
        for _ in range(10):
            buf.add_episode(obs, [0, 0, 0], [0.1, 0.1, 0.1])
        self.assertEqual(buf.size, 16)
        self.assertGreaterEqual(float(buf.returns[: buf.size].max()), 4.0)
        self.assertEqual(int(np.sum(buf.returns[: buf.size] >= 3.0)), 3)

    def test_polyline_progress_batch_matches_scalar(self):
        rng = np.random.default_rng(42)
        t = np.linspace(0.0, 12.0, 40)
        pts = np.stack([t * 3.0, np.sin(t) * 2.0, np.cos(t) * 4.0], axis=1)
        route = PolylineRoute(pts, corridor_radius=5.0, lookahead=10.0, lookbehind=3.0)
        ref_s = rng.uniform(0.0, route.length, size=64)
        # Mix points near the route and points far outside the corridor
        idx = np.clip(np.searchsorted(route.cum, ref_s), 0, len(pts) - 1)
        noise = rng.normal(0.0, 3.0, size=(64, 3))
        noise[:10] *= 4.0
        pos = pts[idx] + noise
        s_batch, valid_batch = route.progress_batch(pos, ref_s)
        for i in range(len(pos)):
            s_scalar = route.progress(pos[i], float(ref_s[i]))
            if s_scalar is None:
                self.assertFalse(bool(valid_batch[i]), f"row {i} expected invalid")
            else:
                self.assertTrue(bool(valid_batch[i]), f"row {i} expected valid")
                self.assertAlmostEqual(float(s_batch[i]), s_scalar, places=10)


if __name__ == "__main__":
    unittest.main()
