"""Unit tests for cross-project statistical and diagnostic protocols."""

from pathlib import Path
import sys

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


def test_iqm_and_bootstrap_ci():
    xs = [0.0, 0.2, 0.4, 1.0]
    assert abs(interquartile_mean(xs) - 0.3) < 1e-9
    xs5 = [0.0, 0.2, 0.5, 0.8, 1.0]
    # n=5 => lo=1.25, hi=3.75 => weights [0, 0.75, 1.0, 0.75, 0] / 2.5
    expected = (0.75 * 0.2 + 1.0 * 0.5 + 0.75 * 0.8) / 2.5
    assert abs(interquartile_mean(xs5) - expected) < 1e-9

    ci = bootstrap_ci(xs5, n_resamples=500, seed=42, stat="iqm")
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_action_collapse_detection():
    collapsed = action_collapse_metrics([950, 20, 10, 10, 10])
    assert collapsed["collapsed"] is True
    assert collapsed["top1_action_share"] > 0.9

    healthy = action_collapse_metrics([200, 200, 200, 200, 200])
    assert healthy["collapsed"] is False
    assert abs(healthy["normalized_entropy"] - 1.0) < 1e-9


def test_strict_completion_rejects_timeout_survival():
    episodes = [
        {"success": True, "terminated": True, "truncated": False, "return": 50.0, "length": 120},
        # Timeout survival must NOT count as goal completion even if flagged somehow
        {"success": False, "terminated": False, "truncated": True, "return": 2.0, "length": 600},
        {"success": True, "terminated": False, "truncated": True, "return": 2.0, "length": 600},
        {"success": False, "terminated": True, "truncated": False, "return": -5.0, "length": 40},
    ]
    summary = strict_completion_summary(episodes)
    assert summary["native_completions"] == 1
    assert abs(summary["completion_rate"] - 0.25) < 1e-9
    assert summary["timeout_survival_count"] == 1
    assert summary["death_count"] == 1


def test_bradley_terry_elo_wilson_and_binomial():
    records = [
        {"agent_a": "CommMAPPO", "agent_b": "MAPPO", "wins_a": 14, "wins_b": 6, "draws": 0},
        {"agent_a": "MAPPO", "agent_b": "IPPO", "wins_a": 13, "wins_b": 7, "draws": 0},
        {"agent_a": "CommMAPPO", "agent_b": "IPPO", "wins_a": 17, "wins_b": 3, "draws": 0},
    ]
    elos = bradley_terry_elo(["CommMAPPO", "MAPPO", "IPPO"], records)
    assert elos["CommMAPPO"] > elos["MAPPO"] > elos["IPPO"]
    assert abs(sum(elos.values()) / 3.0 - 1000.0) < 0.05

    ci = wilson_ci(17, 20)
    assert 0.0 <= ci["ci_low"] < ci["rate"] < ci["ci_high"] <= 1.0
    assert two_sided_binomial_p(17, 3) < 0.01

    matrix = payoff_matrix_summary(["CommMAPPO", "MAPPO", "IPPO"], records)
    assert matrix["CommMAPPO"]["IPPO"]["wins"] == 17
    assert matrix["IPPO"]["CommMAPPO"]["losses"] == 17


def test_dual_eval_summary():
    stoch = [{"success_rate": 0.4, "mean_return": 10.0, "mean_length": 300.0} for _ in range(3)]
    det = [{"success_rate": 0.8, "mean_return": 25.0, "mean_length": 180.0} for _ in range(3)]
    out = dual_eval_summary(stoch, det)
    assert abs(out["deterministic"]["success_rate_iqm"] - 0.8) < 1e-9
    assert abs(out["stochastic"]["success_rate_mean"] - 0.4) < 1e-9
