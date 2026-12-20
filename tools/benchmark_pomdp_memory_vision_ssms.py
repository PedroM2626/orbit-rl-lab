"""POMDP Memory & Vision-SSM Benchmark across 9 Temporal Architectures.

Compares 9 memory and state-space architectures on genuine SMG1
`levels/sweet_sweet_original.json` under TWO strictly partial-observability tracks:

  Track A -- Vector-POMDP (3 seeds, 32,768 transitions/seed):
    Velocity (obs[:, 3:6]), angular velocity (obs[:, 6:9]), and platform phase
    clock (obs[:, 17]) are zero-masked, requiring temporal memory to infer
    momentum, jump apex direction, and moving-platform timing.

  Track B -- Vision-POMDP (3 seeds, 10,240 64x64x3 RGB pixel frames/seed):
    Pure chase-camera RGB pixels rendered natively by `BatchEnv.render(64, 64, 3)`
    with ZERO privileged state vectors. All 9 temporal cores share an identical
    4-layer VisionStem CNN encoder so the temporal mechanism is the controlled
    independent variable.

Architectures evaluated in BOTH tracks:
  1. memoryless (MLP / CNN)
  2. framestack (k=4)
  3. lstm
  4. gru
  5. causal_transformer (episode-aware causal self-attention)
  6. rssm (discrete belief state h_t, z_t + KL/reconstruction auxiliary loss)
  7. mamba (Selective SSM S6: causal Conv1d + input-dependent Delta, B, C + ZOH)
  8. lru (Diagonal Structured SSM / Linear Recurrent Unit S4D-LRU, |lambda|<1)
  9. rwkv (Gated Multi-Head Linear Attention SSM / RWKV-RetNet matrix state)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.env import BatchEnv
from mario_rl.pomdp_memory_ssm import ARCH_NAMES, POMDPActorCritic, POMDPPolicyConfig
from mario_rl.wrappers import action_table

LEVEL = ROOT / "levels" / "sweet_sweet_original.json"
VARIANT = "scenario_1"
ACTIONS = action_table("compact21")
NUM_ACTIONS = len(ACTIONS)
NUM_SEEDS = 3
EVAL_EPISODES = 16
EVAL_STEPS = 250

# Mask indices for Vector-POMDP: velocity [3:6], angular/heading rates [6:9], platform clock [17]
POMDP_MASK_IDXS = [3, 4, 5, 6, 7, 8, 17]


def _goal_pos() -> np.ndarray:
    doc = json.loads(LEVEL.read_text(encoding="utf-8-sig"))
    var = next(v for v in doc["variants"] if v["id"] == VARIANT)
    star = next(c for c in doc["collectibles"] if c["id"] == var["goal_star"])
    return np.asarray(star["position"], dtype=np.float32)


GOAL = _goal_pos()


def _dist_to_goal(obs: np.ndarray) -> np.ndarray:
    return np.linalg.norm(obs[:, :3] * 50.0 - GOAL[None, :], axis=-1)


def _mask_vector_obs(obs: np.ndarray) -> np.ndarray:
    masked = obs.copy()
    masked[:, POMDP_MASK_IDXS] = 0.0
    return masked


def _render_rgb_chw(env: BatchEnv, buf: np.ndarray) -> np.ndarray:
    rgb = env.render(64, 64, 3, out=buf)  # [N, 64, 64, 3] uint8
    return np.transpose(rgb, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)


def _shaped_reward(prev_d: np.ndarray, new_d: np.ndarray, raw_r: np.ndarray, done: np.ndarray) -> np.ndarray:
    progress = (prev_d - new_d).clip(-3.0, 3.0)
    return (0.5 * progress + raw_r - 0.5 * done.astype(np.float32)).astype(np.float32)


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_val: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rewards, values, dones: [B, T]; last_val: [B] -> adv [B, T], ret [B, T]."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    gae = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        next_v = last_val if t == T - 1 else values[:, t + 1]
        non_term = 1.0 - dones[:, t]
        delta = rewards[:, t] + gamma * next_v * non_term - values[:, t]
        gae = delta + gamma * lam * non_term * gae
        adv[:, t] = gae
    return adv, adv + values


@torch.no_grad()
def _evaluate(model: POMDPActorCritic, modality: str, seed: int, device: torch.device) -> dict[str, float]:
    model.eval()
    t0 = time.perf_counter()
    decisions = 0
    rgb_buf = np.empty((EVAL_EPISODES, 64, 64, 3), dtype=np.uint8) if modality == "vision" else None
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=EVAL_EPISODES, seed=seed + 3000) as env:
        env.reset(seed=seed + 3000)
        raw_obs = env.observations.copy()
        start_d = _dist_to_goal(raw_obs)
        best_d = start_d.copy()
        alive = np.ones(EVAL_EPISODES, dtype=bool)
        state = model.init_state(EVAL_EPISODES, device)
        done_prev = None
        for _ in range(EVAL_STEPS):
            if not np.any(alive):
                break
            if modality == "vector":
                inp = torch.as_tensor(_mask_vector_obs(raw_obs), dtype=torch.float32, device=device)
            else:
                inp = torch.as_tensor(_render_rgb_chw(env, rgb_buf), dtype=torch.float32, device=device)
            logits, _, state = model.step(inp, state, done_prev=done_prev)
            decisions += 1
            acts = logits.argmax(dim=-1).cpu().numpy()
            env.step(ACTIONS[acts])
            raw_obs = env.observations.copy()
            d = _dist_to_goal(raw_obs)
            best_d = np.where(alive, np.minimum(best_d, d), best_d)
            done = (env.terminated | env.truncated)
            done_prev = torch.as_tensor(done.astype(np.float32), device=device)
            alive &= ~done
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    prog = start_d - best_d
    model.train()
    return {
        "mean_progress_m": round(float(np.mean(prog)), 2),
        "max_progress_m": round(float(np.max(prog)), 2),
        "eval_ms_per_decision": round(elapsed_ms / max(decisions, 1), 3),
    }


def _train_one(arch: str, modality: str, seed: int, device: torch.device) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    if modality == "vector":
        n_envs, rollout_len, iters, ppo_epochs, d_model = 32, 32, 32, 3, 96
        lr = 5e-4
    else:
        n_envs, rollout_len, iters, ppo_epochs, d_model = 16, 16, 40, 2, 64
        lr = 4e-4

    cfg = POMDPPolicyConfig(
        arch=arch,
        modality=modality,
        obs_dim=64,
        img_channels=3,
        img_size=64,
        num_actions=NUM_ACTIONS,
        d_model=d_model,
        d_state=24,
        frame_stack=4,
        ctx_len=16,
        num_heads=4,
        rssm_cats=6,
        rssm_classes=6,
    )
    model = POMDPActorCritic(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    rgb_buf = np.empty((n_envs, 64, 64, 3), dtype=np.uint8) if modality == "vision" else None

    with BatchEnv(LEVEL, variant=VARIANT, num_envs=n_envs, seed=seed) as env:
        env.reset(seed=seed)
        raw_obs = env.observations.copy()
        prev_d = _dist_to_goal(raw_obs)

        for it in range(iters):
            obs_list, act_list, logp_list, val_list, rew_list, done_list = [], [], [], [], [], []
            # Fresh state at start of rollout chunk (matching truncated BPTT)
            state = model.init_state(n_envs, device)
            done_prev = None

            with torch.no_grad():
                for t in range(rollout_len):
                    if modality == "vector":
                        inp = torch.as_tensor(_mask_vector_obs(raw_obs), dtype=torch.float32, device=device)
                    else:
                        inp = torch.as_tensor(_render_rgb_chw(env, rgb_buf), dtype=torch.float32, device=device)

                    logits, val, state = model.step(inp, state, done_prev=done_prev)
                    dist = torch.distributions.Categorical(logits=logits)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)

                    env.step(ACTIONS[act_t.cpu().numpy()])
                    next_raw = env.observations.copy()
                    done_np = (env.terminated | env.truncated)
                    new_d = _dist_to_goal(next_raw)
                    rew_np = _shaped_reward(prev_d, new_d, env.rewards.copy(), done_np)

                    obs_list.append(inp)
                    act_list.append(act_t)
                    logp_list.append(logp_t)
                    val_list.append(val)
                    rew_list.append(torch.as_tensor(rew_np, dtype=torch.float32, device=device))
                    done_t = torch.as_tensor(done_np.astype(np.float32), device=device)
                    done_list.append(done_t)
                    done_prev = done_t

                    if np.any(done_np):
                        env.reset_done(done_np.astype(np.uint8), seed=seed * 100000 + it * 100 + t)
                        raw_obs = env.observations.copy()
                        prev_d = _dist_to_goal(raw_obs)
                    else:
                        raw_obs = next_raw
                        prev_d = new_d

                # Bootstrap value
                if modality == "vector":
                    last_inp = torch.as_tensor(_mask_vector_obs(raw_obs), dtype=torch.float32, device=device)
                else:
                    last_inp = torch.as_tensor(_render_rgb_chw(env, rgb_buf), dtype=torch.float32, device=device)
                _, last_val, _ = model.step(last_inp, state, done_prev=done_prev)

            obs_seq = torch.stack(obs_list, dim=1)  # [B, T, ...]
            act_seq = torch.stack(act_list, dim=1)  # [B, T]
            old_logp = torch.stack(logp_list, dim=1)
            old_val = torch.stack(val_list, dim=1)
            rew_seq = torch.stack(rew_list, dim=1)
            done_seq = torch.stack(done_list, dim=1)

            adv, ret = _compute_gae(rew_seq, old_val, done_seq, last_val)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # Sequence BPTT PPO updates (exact full-sequence replay per epoch)
            for _ in range(ppo_epochs):
                logits, vals, info = model.forward_seq(obs_seq, done_seq)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(act_seq)
                ent = dist.entropy().mean()

                ratio = torch.exp((new_logp - old_logp).clamp(-10.0, 10.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                pg_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(vals, ret)
                loss = pg_loss + 0.5 * v_loss - 0.015 * ent
                if "aux_loss" in info:
                    loss = loss + 0.25 * info["aux_loss"]

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

    train_s = time.perf_counter() - t0
    ev = _evaluate(model, modality, seed, device)
    return {
        "seed": seed,
        **ev,
        "param_count": model.param_count(),
        "train_time_s": round(train_s, 2),
    }


def _run_track(modality: str, device: torch.device) -> dict[str, object]:
    print(f"\n=== POMDP Track: {modality.upper()} ({len(ARCH_NAMES)} architectures x {NUM_SEEDS} seeds) ===")
    track_res: dict[str, object] = {}
    for arch in ARCH_NAMES:
        rows = []
        for seed in range(NUM_SEEDS):
            r = _train_one(arch, modality, seed, device)
            rows.append(r)
            print(
                f"  [{modality:6s}] {arch:18s} seed={seed}: mean={r['mean_progress_m']:.2f}m "
                f"max={r['max_progress_m']:.2f}m ({r['train_time_s']:.1f}s, {r['eval_ms_per_decision']:.2f}ms/dec)"
            )
        mp = [r["mean_progress_m"] for r in rows]
        xp = [r["max_progress_m"] for r in rows]
        ts = [r["train_time_s"] for r in rows]
        ms = [r["eval_ms_per_decision"] for r in rows]
        track_res[arch] = {
            "mean_progress_m": round(float(np.mean(mp)), 2),
            "std_progress_m": round(float(np.std(mp)), 2),
            "max_progress_m": round(float(np.max(xp)), 2),
            "param_count": rows[0]["param_count"],
            "mean_train_time_s": round(float(np.mean(ts)), 2),
            "mean_eval_ms_per_decision": round(float(np.mean(ms)), 3),
            "seeds": rows,
        }
    return track_res


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[POMDP Memory & Vision-SSMs] device={device}")
    vec_res = _run_track("vector", device)
    vis_res = _run_track("vision", device)

    report = {
        "benchmark": "pomdp_memory_and_vision_ssms_9way",
        "level": "levels/sweet_sweet_original.json",
        "variant": VARIANT,
        "action_space": f"compact21 ({NUM_ACTIONS} discrete actions)",
        "num_seeds": NUM_SEEDS,
        "device": str(device),
        "vector_pomdp_config": {
            "masked_indices": POMDP_MASK_IDXS,
            "masked_meaning": "linear velocity [3:6], angular/facing dynamics [6:9], platform phase clock [17]",
            "real_transitions_per_seed": 32 * 32 * 32,
            "d_model": 96,
        },
        "vision_pomdp_config": {
            "observation": "native 3D chase-camera 64x64x3 RGB pixels via BatchEnv.render (zero vector state)",
            "real_transitions_per_seed": 16 * 16 * 40,
            "d_model": 64,
        },
        "tracks": {
            "vector_pomdp": vec_res,
            "vision_pomdp_rgb": vis_res,
        },
    }
    out_path = ROOT / "benchmarks" / "pomdp_memory_vision_ssms_20261220.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
