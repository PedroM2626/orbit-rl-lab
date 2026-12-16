"""Unit tests for MARL environment modes, policies, communication invariance, and Elo tournament."""

from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl.marl import (
    CommMAPPOPolicy,
    IPPOPolicy,
    MAPPOPolicy,
    MarlBatchEnv,
    MarlConfig,
    evaluate_marl_tournament,
    make_marl_policy,
)


@pytest.mark.parametrize("mode", ["race", "coin_hoard", "tag", "coop_switch"])
def test_marl_env_modes_and_shapes(mode):
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode=mode,
        num_arenas=4,
        num_agents=3,
        max_steps=40,
        use_gpu=False,
        seed=7,
    )
    with MarlBatchEnv(cfg) as env:
        obs, g_state = env.reset(7)
        assert obs.shape == (4, 3, env.local_obs_dim)
        assert g_state.shape == (4, env.global_state_dim)
        acts = torch.randint(0, env.num_actions, (4, 3))
        out = env.step(acts)
        assert out["obs"].shape == obs.shape
        assert out["next_obs"].shape == obs.shape
        assert out["global_state"].shape == g_state.shape
        assert out["rewards"].shape == (4, 3)
        assert out["done"].shape == (4,)


def test_comm_mappo_permutation_invariance():
    torch.manual_seed(0)
    policy = CommMAPPOPolicy(local_dim=20, global_dim=40, num_agents=4, num_actions=21, hidden=64, msg_dim=16)
    policy.eval()
    obs = torch.randn(2, 4, 20)
    g_state = torch.randn(2, 40)

    logits_a, _ = policy(obs, g_state)
    # Permute agents 1, 2, 3 while holding agent 0 fixed
    perm = torch.tensor([0, 3, 1, 2])
    logits_b, _ = policy(obs[:, perm, :], g_state)
    assert torch.allclose(logits_a[:, 0], logits_b[:, 0], atol=1e-5)


def test_coin_hoard_exclusivity_and_score_update():
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode="coin_hoard",
        num_arenas=1,
        num_agents=2,
        max_steps=60,
        use_gpu=False,
        seed=3,
    )
    with MarlBatchEnv(cfg) as env:
        env.reset(3)
        # Put first coin right at agent 0's current position and check mutual exclusion
        pos = env._raw_obs_tensor().reshape(1, 2, 64)[0, 0, :3] * 50.0
        env.coin_positions[0] = pos
        before = int(env.coins_remaining[0].sum().item())
        out = env.step(torch.zeros((1, 2), dtype=torch.long))
        after = int(env.coins_remaining[0].sum().item())
        assert after <= before - 1
        assert float(env.agent_scores[0].sum().item()) >= 1.0


def test_tag_capture_triggers_and_updates_alive():
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode="tag",
        num_arenas=1,
        num_agents=3,
        max_steps=40,
        tag_grace_steps=0,
        use_gpu=False,
        seed=5,
    )
    with MarlBatchEnv(cfg) as env:
        env.reset(5)
        # Grace steps=0 and agents spawn together => immediate tag on step 1
        out = env.step(torch.zeros((1, 3), dtype=torch.long))
        assert float(out["rewards"][0, 0].item()) > 10.0
        assert float(out["rewards"][0, 1].item()) < -10.0
        assert not bool(env.agent_alive[0, 1:].any().item()) or bool(out["terminated"][0].item())


def test_coop_switch_unlocks_and_pays_team():
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode="coop_switch",
        num_arenas=1,
        num_agents=2,
        max_steps=40,
        use_gpu=False,
        seed=9,
    )
    with MarlBatchEnv(cfg) as env:
        env.reset(9)
        pos0 = env._raw_obs_tensor().reshape(1, 2, 64)[0, 0, :3] * 50.0
        # Collocate all switches at agent 0's position
        env.switch_positions[:] = pos0
        out = env.step(torch.zeros((1, 2), dtype=torch.long))
        assert bool(env.goal_unlocked[0].item())
        # Shared unlock reward (+3*S + +5 unlock) arrives to BOTH agents equally
        assert abs(float(out["rewards"][0, 0].item()) - float(out["rewards"][0, 1].item())) < 1e-4


@pytest.mark.parametrize("algo", ["ippo", "mappo", "comm_mappo"])
def test_marl_policies_backward_pass(algo):
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode="race",
        num_arenas=4,
        num_agents=3,
        max_steps=30,
        use_gpu=False,
        seed=11,
    )
    with MarlBatchEnv(cfg) as env:
        obs, g_state = env.reset(11)
        policy = make_marl_policy(algo, env.local_obs_dim, env.global_state_dim, env.m, env.num_actions, hidden=64)
        acts, logp, vals = policy.act(obs, g_state)
        eval_lp, ent, eval_v = policy.evaluate_actions(obs, g_state, acts)
        assert torch.allclose(logp, eval_lp, atol=1e-5)
        loss = -(eval_lp.mean() + 0.01 * ent.mean()) + eval_v.pow(2).mean()
        loss.backward()


def test_marl_tournament_smoke():
    cfg = MarlConfig(
        level=ROOT / "levels" / "tutorial.json",
        mode="race",
        num_arenas=4,
        num_agents=4,
        max_steps=25,
        use_gpu=False,
        seed=1,
    )
    with MarlBatchEnv(cfg) as env:
        ippo = make_marl_policy("ippo", env.local_obs_dim, env.global_state_dim, 4, env.num_actions, hidden=64)
        mappo = make_marl_policy("mappo", env.local_obs_dim, env.global_state_dim, 4, env.num_actions, hidden=64)
    report = evaluate_marl_tournament(
        cfg, {"IPPO": ippo, "MAPPO": mappo, "Random": None}, matches_per_pair=4, seed=99
    )
    assert set(report["bradley_terry_elo"].keys()) == {"IPPO", "MAPPO", "Random"}
    assert len(report["matches"]) == 3
