"""Unit tests for cross-project statistical and diagnostic protocols."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.cross_project_protocol import (
    action_collapse_metrics,
    bootstrap_ci,
    bradley_terry_elo,
    dual_eval_summary,
    interquartile_mean,
    payoff_matrix_summary,
    strict_completion_summary,
    two_sided_binomial_p,
    wilson_ci,
)


class CrossProjectProtocolTests(unittest.TestCase):
    def test_iqm_and_bootstrap_ci(self):
        xs = [0.0, 0.2, 0.4, 1.0]
        self.assertAlmostEqual(interquartile_mean(xs), 0.3, places=9)
        xs5 = [0.0, 0.2, 0.5, 0.8, 1.0]
        expected = (0.75 * 0.2 + 1.0 * 0.5 + 0.75 * 0.8) / 2.5
        self.assertAlmostEqual(interquartile_mean(xs5), expected, places=9)

        ci = bootstrap_ci(xs5, n_resamples=500, seed=42, stat="iqm")
        self.assertLessEqual(ci["ci_low"], ci["estimate"])
        self.assertLessEqual(ci["estimate"], ci["ci_high"])

    def test_action_collapse_detection(self):
        collapsed = action_collapse_metrics([950, 20, 10, 10, 10])
        self.assertTrue(collapsed["collapsed"])
        self.assertGreater(collapsed["top1_action_share"], 0.9)

        healthy = action_collapse_metrics([200, 200, 200, 200, 200])
        self.assertFalse(healthy["collapsed"])
        self.assertAlmostEqual(healthy["normalized_entropy"], 1.0, places=9)

    def test_strict_completion_rejects_timeout_survival(self):
        episodes = [
            {"success": True, "terminated": True, "truncated": False, "return": 50.0, "length": 120},
            {"success": False, "terminated": False, "truncated": True, "return": 2.0, "length": 600},
            {"success": True, "terminated": False, "truncated": True, "return": 2.0, "length": 600},
            {"success": False, "terminated": True, "truncated": False, "return": -5.0, "length": 40},
        ]
        summary = strict_completion_summary(episodes)
        self.assertEqual(summary["native_completions"], 1)
        self.assertAlmostEqual(summary["completion_rate"], 0.25, places=9)
        self.assertEqual(summary["timeout_survival_count"], 1)
        self.assertEqual(summary["death_count"], 1)

    def test_bradley_terry_elo_wilson_and_binomial(self):
        records = [
            {"agent_a": "CommMAPPO", "agent_b": "MAPPO", "wins_a": 14, "wins_b": 6, "draws": 0},
            {"agent_a": "MAPPO", "agent_b": "IPPO", "wins_a": 13, "wins_b": 7, "draws": 0},
            {"agent_a": "CommMAPPO", "agent_b": "IPPO", "wins_a": 17, "wins_b": 3, "draws": 0},
        ]
        elos = bradley_terry_elo(["CommMAPPO", "MAPPO", "IPPO"], records)
        self.assertGreater(elos["CommMAPPO"], elos["MAPPO"])
        self.assertGreater(elos["MAPPO"], elos["IPPO"])
        self.assertAlmostEqual(sum(elos.values()) / 3.0, 1000.0, places=1)

        ci = wilson_ci(17, 20)
        self.assertLess(ci["ci_low"], ci["rate"])
        self.assertLess(ci["rate"], ci["ci_high"])
        self.assertLess(two_sided_binomial_p(17, 3), 0.01)

        matrix = payoff_matrix_summary(["CommMAPPO", "MAPPO", "IPPO"], records)
        self.assertEqual(matrix["CommMAPPO"]["IPPO"]["wins"], 17)
        self.assertEqual(matrix["IPPO"]["CommMAPPO"]["losses"], 17)

    def test_dual_eval_summary(self):
        stoch = [{"success_rate": 0.4, "mean_return": 10.0, "mean_length": 300.0} for _ in range(3)]
        det = [{"success_rate": 0.8, "mean_return": 25.0, "mean_length": 180.0} for _ in range(3)]
        out = dual_eval_summary(stoch, det)
        self.assertAlmostEqual(out["deterministic"]["success_rate_iqm"], 0.8, places=9)
        self.assertAlmostEqual(out["stochastic"]["success_rate_mean"], 0.4, places=9)


if __name__ == "__main__":
    unittest.main()
