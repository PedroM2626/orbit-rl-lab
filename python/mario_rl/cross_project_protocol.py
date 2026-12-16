"""Cross-project evaluation & statistical protocol utilities.

Harmonizes evaluation methodologies across three sibling repositories:
1. `RL-Experiments-Lab`: multi-seed IQM, deterministic/unseen-seed dual evaluation,
   bootstrap confidence intervals, and action-collapse diagnostics.
2. `mario64ds-rl`: strict native goal-completion verification (timeout survival is
   explicitly rejected as goal completion) and matched-budget value vs policy parity.
3. `rl-multi_marl-competition`: pairwise payoff matrices, Wilson score 95% intervals,
   exact two-sided binomial significance tests, and Bradley-Terry MLE Elo ratings.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# RL-Experiments-Lab protocol helpers
# ---------------------------------------------------------------------------

def interquartile_mean(values: Sequence[float]) -> float:
    """Weighted 25% trimmed mean (IQM) supporting arbitrary finite sample sizes."""
    arr = np.sort(np.asarray(list(values), dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("interquartile_mean requires at least one value")
    if n == 1:
        return float(arr[0])
    lo = 0.25 * n
    hi = 0.75 * n
    weights = np.array(
        [max(0.0, min(i + 1.0, hi) - max(float(i), lo)) for i in range(n)],
        dtype=np.float64,
    )
    return float(np.sum(arr * weights) / np.sum(weights))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    stat: str = "mean",
) -> dict[str, float]:
    """Non-parametric percentile bootstrap confidence interval."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires non-empty values")
    if stat not in ("mean", "iqm", "median"):
        raise ValueError(f"Unsupported stat {stat!r}")
    fn = (
        np.mean
        if stat == "mean"
        else (interquartile_mean if stat == "iqm" else np.median)
    )
    point = float(fn(arr))
    if arr.size == 1:
        return {"estimate": point, "ci_low": point, "ci_high": point}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samples = arr[idx]
    if stat == "mean":
        boot = samples.mean(axis=1)
    elif stat == "median":
        boot = np.median(samples, axis=1)
    else:
        boot = np.array([interquartile_mean(row) for row in samples], dtype=np.float64)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {"estimate": point, "ci_low": lo, "ci_high": hi}


def action_collapse_metrics(
    action_counts: Sequence[int] | np.ndarray,
    num_actions: int | None = None,
) -> dict[str, float | int | bool]:
    """Compute empirical action entropy, top-1 share, and collapse flags."""
    counts = np.asarray(action_counts, dtype=np.float64).ravel()
    k = int(num_actions if num_actions is not None else len(counts))
    total = float(counts.sum())
    if total <= 0.0 or k < 1:
        raise ValueError("action_counts must have positive sum and >= 1 actions")
    probs = counts / total
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    norm_entropy = entropy / math.log(max(k, 2))
    top1 = float(probs.max())
    active = int(np.sum(counts > 0.0))
    collapsed = bool(norm_entropy < 0.25 or top1 > 0.85)
    return {
        "total_actions": int(total),
        "num_actions": k,
        "active_actions": active,
        "top1_action_share": top1,
        "empirical_entropy": entropy,
        "normalized_entropy": norm_entropy,
        "collapsed": collapsed,
    }


def _summarize_eval_list(runs: Sequence[dict], seed: int = 0) -> dict[str, object]:
    if not runs:
        return {}
    succ = [float(r["success_rate"]) for r in runs]
    ret = [float(r["mean_return"]) for r in runs]
    length = [float(r["mean_length"]) for r in runs]
    return {
        "n_seeds": len(runs),
        "success_rate_mean": float(np.mean(succ)),
        "success_rate_std": float(np.std(succ, ddof=0)),
        "success_rate_iqm": interquartile_mean(succ),
        "success_rate_ci95": bootstrap_ci(succ, seed=seed, stat="mean"),
        "mean_return_mean": float(np.mean(ret)),
        "mean_return_std": float(np.std(ret, ddof=0)),
        "mean_return_iqm": interquartile_mean(ret),
        "mean_return_ci95": bootstrap_ci(ret, seed=seed, stat="mean"),
        "mean_length_mean": float(np.mean(length)),
    }


def dual_eval_summary(
    stochastic_runs: Sequence[dict],
    deterministic_runs: Sequence[dict],
    *,
    seed: int = 0,
) -> dict[str, object]:
    """Summarize unseen-seed stochastic + deterministic evaluations (`RL-Experiments-Lab`)."""
    return {
        "stochastic": _summarize_eval_list(stochastic_runs, seed=seed),
        "deterministic": _summarize_eval_list(deterministic_runs, seed=seed + 1),
    }


# ---------------------------------------------------------------------------
# mario64ds-rl protocol helpers
# ---------------------------------------------------------------------------

def strict_completion_summary(episodes: Sequence[dict]) -> dict[str, float | int]:
    """Verify completion strictly by native goal collection; timeout survival never counts."""
    if not episodes:
        raise ValueError("strict_completion_summary requires at least one episode")
    n = len(episodes)
    collected = sum(
        1 for ep in episodes if bool(ep.get("success", False)) and not bool(ep.get("truncated", False))
    )
    timeout_survived = sum(
        1 for ep in episodes if bool(ep.get("truncated", False)) and not bool(ep.get("success", False))
    )
    died = sum(
        1 for ep in episodes if bool(ep.get("terminated", False)) and not bool(ep.get("success", False))
    )
    returns = [float(ep.get("return", ep.get("reward", 0.0))) for ep in episodes]
    lengths = [float(ep.get("length", 0.0)) for ep in episodes]
    return {
        "episodes": n,
        "native_completions": collected,
        "completion_rate": collected / n,
        "timeout_survival_count": timeout_survived,
        "timeout_survival_rate": timeout_survived / n,
        "death_count": died,
        "death_rate": died / n,
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
    }


def compare_value_vs_ppo_table(
    arms: Sequence[dict],
) -> list[dict[str, object]]:
    """Normalize per-arm results (`name`, `family`, `budget_controls`, eval metrics) for tables."""
    rows = []
    for arm in arms:
        rows.append(
            {
                "name": str(arm["name"]),
                "family": str(arm["family"]),
                "budget_controls": int(arm["budget_controls"]),
                "det_completion_rate": float(arm["det_completion_rate"]),
                "stoch_completion_rate": float(arm["stoch_completion_rate"]),
                "det_mean_return": float(arm["det_mean_return"]),
                "controls_per_sec": float(arm.get("controls_per_sec", 0.0)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# rl-multi_marl-competition protocol helpers
# ---------------------------------------------------------------------------

def wilson_ci(wins: float, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = float(wins) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    radius = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "rate": p,
        "ci_low": max(0.0, center - radius),
        "ci_high": min(1.0, center + radius),
    }


def two_sided_binomial_p(wins: float, losses: float) -> float:
    """Exact two-sided binomial p-value under H0: p=0.5 over decisive outcomes."""
    k_raw = int(round(wins))
    n = int(round(wins + losses))
    if n <= 0:
        return 1.0
    k_lo = min(k_raw, n - k_raw)
    if k_lo * 2 == n:
        return 1.0
    # Compute sum_{i=0}^{k_lo} C(n, i) * 0.5^n in log-space for numeric stability at any n.
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    max_log_p = None
    log_terms = []
    for i in range(k_lo + 1):
        lt = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        log_terms.append(lt)
        if max_log_p is None or lt > max_log_p:
            max_log_p = lt
    tail = math.exp(max_log_p) * sum(math.exp(lt - max_log_p) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def bradley_terry_elo(
    agents: Sequence[str],
    match_records: Iterable[dict],
    *,
    anchor_elo: float = 1000.0,
    prior_draws: float = 0.25,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Order-invariant Bradley-Terry MLE ratings converted to Elo centered at `anchor_elo`.

    Each record in `match_records` has `agent_a`, `agent_b`, `wins_a`, `wins_b`, and
    optional `draws`. Ties contribute 0.5 win to each side. Small symmetric prior draws
    ensure finite ratings even when a policy scores 0% or 100%.
    """
    names = list(agents)
    idx = {name: i for i, name in enumerate(names)}
    m = len(names)
    if m == 0:
        return {}
    if m == 1:
        return {names[0]: float(anchor_elo)}

    wins = np.zeros((m, m), dtype=np.float64)
    games = np.zeros((m, m), dtype=np.float64)
    for rec in match_records:
        i = idx[rec["agent_a"]]
        j = idx[rec["agent_b"]]
        if i == j:
            continue
        wa = float(rec.get("wins_a", 0.0)) + 0.5 * float(rec.get("draws", 0.0))
        wb = float(rec.get("wins_b", 0.0)) + 0.5 * float(rec.get("draws", 0.0))
        tot = wa + wb
        if tot <= 0.0:
            continue
        wins[i, j] += wa
        wins[j, i] += wb
        games[i, j] += tot
        games[j, i] += tot

    if prior_draws > 0.0:
        for i in range(m):
            for j in range(m):
                if i != j and games[i, j] > 0.0:
                    wins[i, j] += prior_draws
                    games[i, j] += 2.0 * prior_draws

    strength = np.ones(m, dtype=np.float64)
    total_wins = wins.sum(axis=1)
    for _ in range(max_iter):
        prev = strength.copy()
        for i in range(m):
            denom = 0.0
            for j in range(m):
                if i != j and games[i, j] > 0.0:
                    denom += games[i, j] / (strength[i] + strength[j])
            if denom > 0.0 and total_wins[i] > 0.0:
                strength[i] = total_wins[i] / denom
        strength /= np.exp(np.mean(np.log(strength)))
        if np.max(np.abs(strength - prev)) < tol:
            break

    elos = anchor_elo + 400.0 * np.log10(strength)
    elos -= np.mean(elos) - anchor_elo
    return {name: round(float(elo), 2) for name, elo in zip(names, elos)}


def payoff_matrix_summary(
    agents: Sequence[str],
    match_records: Iterable[dict],
) -> dict[str, dict[str, dict[str, float]]]:
    """Assemble pairwise win-rate, Wilson 95% CI, and exact binomial p-values."""
    matrix: dict[str, dict[str, dict[str, float]]] = {a: {} for a in agents}
    for rec in match_records:
        a, b = rec["agent_a"], rec["agent_b"]
        wa = float(rec.get("wins_a", 0.0))
        wb = float(rec.get("wins_b", 0.0))
        draws = float(rec.get("draws", 0.0))
        total = int(round(wa + wb + draws))
        if total <= 0:
            continue
        eff_a = wa + 0.5 * draws
        eff_b = wb + 0.5 * draws
        p_val = two_sided_binomial_p(wa, wb)
        ci_a = wilson_ci(eff_a, total)
        ci_b = wilson_ci(eff_b, total)
        matrix[a][b] = {
            "wins": wa,
            "losses": wb,
            "draws": draws,
            "total": total,
            **ci_a,
            "p_value": p_val,
        }
        matrix[b][a] = {
            "wins": wb,
            "losses": wa,
            "draws": draws,
            "total": total,
            **ci_b,
            "p_value": p_val,
        }
    return matrix
