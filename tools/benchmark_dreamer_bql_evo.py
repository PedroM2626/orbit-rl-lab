"""Cross-Paradigm Benchmark: FullDreamer, BQL (Thompson & UCB), NEAT, CMA-ES, and Symbolic GP.

Evaluates all six methods on genuine SMG1 `levels/sweet_sweet_original.json` (3 seeds each),
reporting frozen deterministic goal progress, runtime, and the exact closed-form symbolic
control equations discovered by Symbolic Genetic Programming.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.dreamer_full import FullDreamerAgent
from mario_rl.env import BatchEnv
from mario_rl.evolution_symbolic import CMAESOptimizer, NEATEvolver, SymbolicGPEvolver
from mario_rl.offline_bql import BQLLearner
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
NUM_SEEDS = 3
EVAL_EPISODES = 16
EVAL_STEPS = 250


def _goal_pos() -> np.ndarray:
    doc = json.loads(LEVEL.read_text(encoding="utf-8-sig"))
    var = next(v for v in doc["variants"] if v["id"] == VARIANT)
    star = next(c for c in doc["collectibles"] if c["id"] == var["goal_star"])
    return np.asarray(star["position"], dtype=np.float32)


GOAL = _goal_pos()


def _progress(obs: np.ndarray) -> np.ndarray:
    return np.linalg.norm(obs[:, :3] * 50.0 - GOAL[None, :], axis=-1)


def _compact_features(obs: np.ndarray) -> np.ndarray:
    """10-dim compact kinematic + goal feature vector for NEAT, CMA-ES, and Symbolic GP."""
    # [dx, dy, dz, goal_dist, vx, vy, vz, fx, fz, grounded]
    return np.stack(
        (
            obs[:, 18], obs[:, 19], obs[:, 20], obs[:, 21],
            obs[:, 3], obs[:, 4], obs[:, 5],
            obs[:, 9], obs[:, 11], obs[:, 12],
        ),
        axis=-1,
    ).astype(np.float32)


FEAT_NAMES = ["dx", "dy", "dz", "gdist", "vx", "vy", "vz", "fx", "fz", "gnd"]


def _eval_discrete(act_fn, seed: int) -> dict[str, float]:
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        start_d = _progress(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            a = act_fn(obs)
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _progress(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    prog = start_d - best_d
    return {"mean_progress_m": round(float(np.mean(prog)), 2), "max_progress_m": round(float(np.max(prog)), 2)}


def _eval_continuous(ctrl_fn, seed: int) -> dict[str, float]:
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        start_d = _progress(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            ctrl = ctrl_fn(obs)
            env.step(ctrl)
            obs = env.observations.copy()
            d = _progress(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    prog = start_d - best_d
    return {"mean_progress_m": round(float(np.mean(prog)), 2), "max_progress_m": round(float(np.max(prog)), 2)}


def _run_full_dreamer(seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = FullDreamerAgent(64, NUM_ACTIONS, deter_dim=96, num_cats=8, cat_dim=8, hidden=96, imagination_horizon=10, device=device)
    n_envs, seq_len = 16, 16
    obs_hist, act_hist, rew_hist, done_hist = [], [], [], []
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        state, prev_a = None, None
        for rd in range(28):
            ro, ra, rr, rd_f = [], [], [], []
            for _t in range(seq_len):
                if rd < 4:
                    a = np.random.randint(0, NUM_ACTIONS, size=n_envs)
                    state, prev_a = None, None
                else:
                    a, state = agent.act_step(obs, state, prev_a, greedy=False)
                    prev_a = a
                env.step(ACTIONS[a])
                nxt = env.observations.copy()
                term = env.terminated.copy()
                done = term | env.truncated
                cur_d = _progress(nxt)
                rew = env.rewards.copy() + 0.5 * (prev_d - cur_d) - 2.0 * term.astype(np.float32)
                ro.append(obs)
                ra.append(a)
                rr.append(rew.astype(np.float32))
                rd_f.append(done.astype(np.float32))
                if np.any(done):
                    env.reset_done(done.astype(np.uint8), seed=seed + rd * 100 + _t)
                    nxt = env.observations.copy()
                    state, prev_a = None, None
                obs = nxt
                prev_d = _progress(obs)
            obs_hist.append(np.stack(ro, axis=1))
            act_hist.append(np.stack(ra, axis=1))
            rew_hist.append(np.stack(rr, axis=1))
            done_hist.append(np.stack(rd_f, axis=1))

            if len(obs_hist) >= 2:
                all_o = np.concatenate(obs_hist[-32:], axis=0)
                all_a = np.concatenate(act_hist[-32:], axis=0)
                all_r = np.concatenate(rew_hist[-32:], axis=0)
                all_d = np.concatenate(done_hist[-32:], axis=0)
                for _ in range(4):
                    idx = np.random.randint(0, all_o.shape[0], size=min(32, all_o.shape[0]))
                    agent.update(
                        torch.as_tensor(all_o[idx], device=device),
                        torch.as_tensor(all_a[idx], device=device),
                        torch.as_tensor(all_r[idx], device=device),
                        torch.as_tensor(all_d[idx], device=device),
                    )

    # Evaluate Dreamer actor
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 500) as env:
        env.reset(seed=seed + 500)
        obs = env.observations.copy()
        start_d = _progress(obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        st, pa = None, None
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            a, st = agent.act_step(obs, st, pa, greedy=True)
            pa = a
            env.step(ACTIONS[a])
            obs = env.observations.copy()
            d = _progress(obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            alive &= ~(env.terminated | env.truncated)
    prog = start_d - best_d
    return {"mean_progress_m": round(float(np.mean(prog)), 2), "max_progress_m": round(float(np.max(prog)), 2)}


def _run_bql(mode: str, seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bql = BQLLearner(64, NUM_ACTIONS, num_heads=5, hidden=128, prior_scale=1.0, device=device)
    n_envs = 16
    cap = 16384
    ob = np.zeros((cap, 64), np.float32)
    ab = np.zeros((cap,), np.int64)
    rb = np.zeros((cap,), np.float32)
    nb = np.zeros((cap, 64), np.float32)
    db = np.zeros((cap,), np.float32)
    ptr = size = 0

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        obs = env.observations.copy()
        prev_d = _progress(obs)
        head_k = 0
        for step in range(450):
            if step % 30 == 0:
                head_k = int(np.random.randint(0, bql.num_heads))
            a = bql.act(obs, mode=mode, head_idx=head_k, ucb_beta=1.0)
            env.step(ACTIONS[a])
            nxt = env.observations.copy()
            term = env.terminated.copy()
            done = term | env.truncated
            cur_d = _progress(nxt)
            rew = env.rewards.copy() + 0.5 * (prev_d - cur_d) - 2.0 * term.astype(np.float32)
            idx = (np.arange(n_envs) + ptr) % cap
            ob[idx], ab[idx], rb[idx], nb[idx], db[idx] = obs, a, rew, nxt, done.astype(np.float32)
            ptr = (ptr + n_envs) % cap
            size = min(cap, size + n_envs)
            if np.any(done):
                env.reset_done(done.astype(np.uint8), seed=seed + step + 1)
                nxt = env.observations.copy()
            obs = nxt
            prev_d = _progress(obs)
            if size >= 512 and step % 2 == 0:
                b_idx = np.random.randint(0, size, size=256)
                bql.update(
                    torch.as_tensor(ob[b_idx], device=device),
                    torch.as_tensor(ab[b_idx], device=device),
                    torch.as_tensor(rb[b_idx], device=device),
                    torch.as_tensor(nb[b_idx], device=device),
                    torch.as_tensor(db[b_idx], device=device),
                )

    return _eval_discrete(lambda o: bql.act(o, mode="greedy"), seed=seed + 500)


def _run_neat(seed: int) -> dict[str, float]:
    evo = NEATEvolver(num_inputs=10, num_outputs=NUM_ACTIONS, pop_size=24, seed=seed)
    best_g = evo.population[0]
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=24, seed=seed) as env:
        for gen in range(25):
            env.reset(seed=seed + gen)
            obs = env.observations.copy()
            start_d = _progress(obs)
            best_d = start_d.copy()
            alive = np.ones(24, dtype=bool)
            for _ in range(180):
                if not np.any(alive):
                    break
                f = _compact_features(obs)
                acts = np.array([int(evo.population[i].forward(f[i : i + 1]).argmax()) for i in range(24)], dtype=np.int64)
                env.step(ACTIONS[acts])
                obs = env.observations.copy()
                d = _progress(obs)
                best_d = np.where(alive, np.minimum(best_d, d), best_d)
                alive &= ~(env.terminated | env.truncated)
            fits = (start_d - best_d).tolist()
            best_g = evo.step_generation(fits)

    ev = _eval_discrete(lambda o: best_g.forward(_compact_features(o)).argmax(axis=-1), seed=seed + 500)
    ev["hidden_nodes"] = sum(1 for k in best_g.nodes.values() if k == "hidden")
    ev["enabled_conns"] = sum(1 for c in best_g.conns.values() if c.enabled)
    return ev


def _run_cmaes(seed: int) -> dict[str, float]:
    # Compact linear-tanh continuous controller: 10 features -> 3 outputs (stick_x, stick_z, jump_logit) + 3 bias = 33 params
    dim = 10 * 3 + 3
    opt = CMAESOptimizer(dim=dim, sigma=0.6, pop_size=24, seed=seed)
    best_w = np.zeros(dim, dtype=np.float64)

    def _w_to_ctrl(W_batch: np.ndarray, feats: np.ndarray) -> np.ndarray:
        # W_batch: [N, 33], feats: [N, 10]
        M = W_batch[:, :30].reshape(-1, 10, 3)
        b = W_batch[:, 30:]
        out = np.einsum("ni,nij->nj", feats, M) + b
        sx = np.tanh(out[:, 0])
        sz = np.tanh(out[:, 1])
        jmp = (out[:, 2] > 0.0).astype(np.float32)
        z = np.zeros_like(sx, dtype=np.float32)
        return np.stack((sx, sz, jmp, z, z), axis=-1).astype(np.float32)

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=24, seed=seed) as env:
        for gen in range(30):
            cand = opt.ask()
            env.reset(seed=seed + gen)
            obs = env.observations.copy()
            start_d = _progress(obs)
            best_d = start_d.copy()
            alive = np.ones(24, dtype=bool)
            for _ in range(180):
                if not np.any(alive):
                    break
                ctrl = _w_to_ctrl(cand, _compact_features(obs))
                env.step(ctrl)
                obs = env.observations.copy()
                d = _progress(obs)
                best_d = np.where(alive, np.minimum(best_d, d), best_d)
                alive &= ~(env.terminated | env.truncated)
            best_w, _ = opt.tell(cand, start_d - best_d)

    w_rep = np.repeat(best_w[None, :], EVAL_EPISODES, axis=0)
    return _eval_continuous(lambda o: _w_to_ctrl(w_rep[: o.shape[0]], _compact_features(o)), seed=seed + 500)


def _run_symbolic_gp(seed: int) -> dict:
    gp = SymbolicGPEvolver(num_features=10, pop_size=32, max_depth=3, parsimony_coef=0.02, seed=seed)
    best_p = gp.population[0]
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=32, seed=seed) as env:
        for gen in range(25):
            env.reset(seed=seed + gen)
            obs = env.observations.copy()
            start_d = _progress(obs)
            best_d = start_d.copy()
            alive = np.ones(32, dtype=bool)
            for _ in range(180):
                if not np.any(alive):
                    break
                f = _compact_features(obs)
                ctrl = np.concatenate([gp.population[i].predict_controls(f[i : i + 1]) for i in range(32)], axis=0)
                env.step(ctrl)
                obs = env.observations.copy()
                d = _progress(obs)
                best_d = np.where(alive, np.minimum(best_d, d), best_d)
                alive &= ~(env.terminated | env.truncated)
            best_p = gp.step_generation((start_d - best_d).tolist())

    ev = _eval_continuous(lambda o: best_p.predict_controls(_compact_features(o)), seed=seed + 500)
    ev["total_nodes"] = best_p.total_nodes()
    ev["formulas"] = best_p.to_formula_dict(FEAT_NAMES)
    return ev


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dreamer-bql-evo] device={device} level={LEVEL.name}", flush=True)

    runners = [
        ("FullDreamer", lambda s: _run_full_dreamer(s, device)),
        ("BQL_Thompson", lambda s: _run_bql("thompson", s, device)),
        ("BQL_UCB", lambda s: _run_bql("ucb", s, device)),
        ("NEAT", _run_neat),
        ("CMA_ES", _run_cmaes),
        ("SymbolicGP", _run_symbolic_gp),
    ]
    results = {}
    for name, fn in runners:
        ts = time.perf_counter()
        runs = [fn(42 + s) for s in range(NUM_SEEDS)]
        means = [r["mean_progress_m"] for r in runs]
        peaks = [r["max_progress_m"] for r in runs]
        rec = {
            "mean_progress_m": round(float(np.mean(means)), 2),
            "std_progress_m": round(float(np.std(means)), 2),
            "peak_progress_m": round(float(np.max(peaks)), 2),
            "per_seed": means,
            "wall_s": round(time.perf_counter() - ts, 1),
        }
        if name == "SymbolicGP":
            best_run = max(runs, key=lambda r: r["mean_progress_m"])
            rec["best_formulas"] = best_run["formulas"]
            rec["best_total_nodes"] = best_run["total_nodes"]
        if name == "NEAT":
            rec["mean_hidden_nodes"] = round(float(np.mean([r["hidden_nodes"] for r in runs])), 1)
            rec["mean_enabled_conns"] = round(float(np.mean([r["enabled_conns"] for r in runs])), 1)
        results[name] = rec
        print(f"  [{name:13s}] {rec['mean_progress_m']:5.2f} +/- {rec['std_progress_m']:4.2f} m (peak {rec['peak_progress_m']:5.2f} m) in {rec['wall_s']}s", flush=True)

    report = {
        "date": "2026-12-20",
        "experiment": "FullDreamer vs BQL (Thompson/UCB) vs NEAT vs CMA-ES vs SymbolicGP on genuine SMG1 sweet_sweet_original.json",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "num_seeds": NUM_SEEDS,
        "results": results,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out = ROOT / "benchmarks" / "dreamer_bql_evo_symbolic_20261220.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out} ({report['wall_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
