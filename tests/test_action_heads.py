"""Tests for factorized and hierarchical action heads and truncation-aware GAE."""

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.action_heads import (
    DIR_9_ROWS,
    HIERARCHICAL_MACROS,
    ActionHeadPolicy,
    compute_gae_truncated,
    controls_to_held,
    decode_controls,
)
from mario_rl.accelerated import advantages_with_truncation
from mario_rl.wrappers import DIRECTIONS


def test_directions_align_without_axis_rotation():
    assert DIR_9_ROWS[0] == (0.0, 0.0)
    assert DIR_9_ROWS[1:] == tuple(DIRECTIONS)
    actions = torch.tensor([[i, 0, 0, 0] for i in range(9)], dtype=torch.long)
    controls = decode_controls(actions, "factorized")
    assert controls.shape == (9, 5)
    assert torch.allclose(controls[0], torch.zeros(5))
    assert torch.allclose(controls[1, :2], torch.tensor(DIRECTIONS[0], dtype=torch.float32))


def test_controls_to_held_taps_jump_and_spin():
    first = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    held_crouch = controls_to_held(first, hold_crouch=True)
    assert held_crouch.tolist() == [[0.0, 1.0, 0.0, 1.0, 0.0]]
    tap_crouch = controls_to_held(first, hold_crouch=False)
    assert tap_crouch.tolist() == [[0.0, 1.0, 0.0, 0.0, 0.0]]


@pytest.mark.parametrize("head_type", ["flat", "factorized", "hierarchical"])
def test_exact_normalization_and_entropy(head_type):
    torch.manual_seed(7)
    policy = ActionHeadPolicy(obs_dim=32, head_type=head_type, hidden=64)
    obs = torch.randn(1, 32)

    if head_type == "flat":
        all_actions = torch.arange(policy.num_flat, dtype=torch.long)
        obs_rep = obs.expand(len(all_actions), -1)
        logp, ent, _ = policy.evaluate_actions(obs_rep, all_actions)
    elif head_type == "factorized":
        grid = torch.cartesian_prod(
            torch.arange(9), torch.arange(2), torch.arange(2), torch.arange(2)
        )
        obs_rep = obs.expand(len(grid), -1)
        logp, ent, _ = policy.evaluate_actions(obs_rep, grid)
    else:
        rows = [(0, 0)]
        for m in range(1, len(HIERARCHICAL_MACROS)):
            for d in range(9):
                rows.append((m, d))
        grid = torch.tensor(rows, dtype=torch.long)
        obs_rep = obs.expand(len(grid), -1)
        logp, ent, _ = policy.evaluate_actions(obs_rep, grid)

    probs = logp.exp()
    assert abs(float(probs.sum().item()) - 1.0) < 1e-5
    exact_entropy = float(-(probs * logp).sum().item())
    if head_type != "hierarchical":
        assert abs(float(ent[0].item()) - exact_entropy) < 1e-5
    else:
        # For hierarchical, entropy depends on chosen macro via P(dir | macro) only along
        # active macro paths; verify conditional marginal sum E_{m}[H(dir|m)] + H(m) == exact_entropy.
        h, _ = policy.encode(obs)
        macro_lp = torch.log_softmax(policy.macro_head(h), dim=-1)[0]
        macro_p = macro_lp.exp()
        h_macro = float(-(macro_p * macro_lp).sum().item())
        cond_ent = 0.0
        for m in range(1, len(HIERARCHICAL_MACROS)):
            d_logits = policy.dir_head(torch.cat((h, policy.macro_embed(torch.tensor([m]))), dim=-1))[0]
            d_lp = torch.log_softmax(d_logits, dim=-1)
            cond_ent += float(macro_p[m].item()) * float(-(d_lp.exp() * d_lp).sum().item())
        assert abs((h_macro + cond_ent) - exact_entropy) < 1e-5


def test_hierarchical_idle_masks_direction():
    policy = ActionHeadPolicy(obs_dim=16, head_type="hierarchical", hidden=32)
    obs = torch.randn(1, 16).expand(2, 16)
    actions_a = torch.tensor([[0, 0], [0, 5]], dtype=torch.long)
    lp_a, ent_a, _ = policy.evaluate_actions(obs, actions_a)
    assert torch.allclose(lp_a[0], lp_a[1], atol=1e-6)
    assert torch.allclose(ent_a[0], ent_a[1], atol=1e-6)


def test_gae_truncation_vs_termination():
    gamma, lam = 0.99, 0.95
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    values = torch.tensor([[0.5, 0.5], [1.0, 1.0]])
    next_values = torch.tensor([[1.0, 1.0], [10.0, 10.0]])
    # Slot 0: true termination at t=1 (must zero next_values[1] = 10.0).
    # Slot 1: truncation at t=1 (must bootstrap next_values[1] = 10.0).
    terminated = torch.tensor([[False, False], [True, False]])
    truncated = torch.tensor([[False, False], [False, True]])

    adv, ret = compute_gae_truncated(rewards, values, next_values, terminated, truncated, gamma, lam)
    adv2, ret2 = advantages_with_truncation(rewards, values, next_values, terminated, truncated, gamma, lam)
    assert torch.allclose(adv, adv2)
    assert torch.allclose(ret, ret2)

    expected_adv_t1_term = 2.0 + 0.0 - 1.0
    expected_adv_t1_trunc = 2.0 + gamma * 10.0 - 1.0
    assert abs(float(adv[1, 0]) - expected_adv_t1_term) < 1e-5
    assert abs(float(adv[1, 1]) - expected_adv_t1_trunc) < 1e-5

    expected_adv_t0_trunc = (1.0 + gamma * 1.0 - 0.5) + gamma * lam * expected_adv_t1_trunc
    assert abs(float(adv[0, 1]) - expected_adv_t0_trunc) < 1e-5


def test_smoke_batch_env_and_gpu_if_available():
    level = ROOT / "levels" / "tutorial.json"
    from mario_rl.env import BatchEnv
    from mario_rl.rl_task import native_vector_observation

    with BatchEnv(level, num_envs=4, seed=0) as env:
        env.reset(0)
        obs = torch.from_numpy(native_vector_observation(env, "lidar", sensor_range=12.0))
        for head in ("flat", "factorized", "hierarchical"):
            policy = ActionHeadPolicy(obs.shape[1], head_type=head, hidden=64)
            actions, logp, val, ctrl = policy.act(obs)
            held = controls_to_held(ctrl)
            nxt, rew, term, trunc, _ = env.step_repeat(ctrl.cpu().numpy(), held.cpu().numpy(), 2)
            assert nxt.shape[0] == 4
            assert torch.isfinite(logp).all() and torch.isfinite(val).all()
            diag = policy.action_diagnostics(actions)
            assert 0.0 <= diag["normalized_entropy"] <= 1.0 + 1e-5
