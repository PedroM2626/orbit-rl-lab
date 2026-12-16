"""Unit tests for MARL environment modes, policies, communication invariance, and Elo tournament."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import torch

    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is required for MARL tests")
class MarlTests(unittest.TestCase):
    def test_marl_env_modes_and_shapes(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig

        for mode in ("race", "coin_hoard", "tag", "coop_switch"):
            with self.subTest(mode=mode):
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
                    self.assertEqual(tuple(obs.shape), (4, 3, env.local_obs_dim))
                    self.assertEqual(tuple(g_state.shape), (4, env.global_state_dim))
                    acts = torch.randint(0, env.num_actions, (4, 3))
                    out = env.step(acts)
                    self.assertEqual(tuple(out["obs"].shape), tuple(obs.shape))
                    self.assertEqual(tuple(out["next_obs"].shape), tuple(obs.shape))
                    self.assertEqual(tuple(out["global_state"].shape), tuple(g_state.shape))
                    self.assertEqual(tuple(out["rewards"].shape), (4, 3))
                    self.assertEqual(tuple(out["done"].shape), (4,))

    def test_comm_mappo_permutation_invariance(self):
        from mario_rl.marl import CommMAPPOPolicy

        torch.manual_seed(0)
        policy = CommMAPPOPolicy(local_dim=20, global_dim=40, num_agents=4, num_actions=21, hidden=64, msg_dim=16)
        policy.eval()
        obs = torch.randn(2, 4, 20)
        g_state = torch.randn(2, 40)

        logits_a, _ = policy(obs, g_state)
        perm = torch.tensor([0, 3, 1, 2])
        logits_b, _ = policy(obs[:, perm, :], g_state)
        self.assertTrue(torch.allclose(logits_a[:, 0], logits_b[:, 0], atol=1e-5))

    def test_coin_hoard_exclusivity_and_score_update(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig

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
            pos = env._raw_obs_tensor().reshape(1, 2, 64)[0, 0, :3] * 50.0
            env.coin_positions[0] = pos
            before = int(env.coins_remaining[0].sum().item())
            env.step(torch.zeros((1, 2), dtype=torch.long))
            after = int(env.coins_remaining[0].sum().item())
            self.assertLessEqual(after, before - 1)
            self.assertGreaterEqual(float(env.agent_scores[0].sum().item()), 1.0)

    def test_tag_capture_triggers_and_updates_alive(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig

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
            out = env.step(torch.zeros((1, 3), dtype=torch.long))
            self.assertGreater(float(out["rewards"][0, 0].item()), 10.0)
            self.assertLess(float(out["rewards"][0, 1].item()), -10.0)
            self.assertTrue(
                not bool(env.agent_alive[0, 1:].any().item()) or bool(out["terminated"][0].item())
            )

    def test_coop_switch_unlocks_and_pays_team(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig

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
            env.switch_positions[:] = pos0
            out = env.step(torch.zeros((1, 2), dtype=torch.long))
            self.assertTrue(bool(env.goal_unlocked[0].item()))
            self.assertAlmostEqual(
                float(out["rewards"][0, 0].item()), float(out["rewards"][0, 1].item()), places=4
            )

    def test_marl_policies_backward_pass(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig, make_marl_policy

        for algo in ("ippo", "mappo", "comm_mappo"):
            with self.subTest(algo=algo):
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
                    policy = make_marl_policy(
                        algo, env.local_obs_dim, env.global_state_dim, env.m, env.num_actions, hidden=64
                    )
                    acts, logp, _ = policy.act(obs, g_state)
                    eval_lp, ent, eval_v = policy.evaluate_actions(obs, g_state, acts)
                    self.assertTrue(torch.allclose(logp, eval_lp, atol=1e-5))
                    loss = -(eval_lp.mean() + 0.01 * ent.mean()) + eval_v.pow(2).mean()
                    loss.backward()

    def test_marl_tournament_smoke(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig, evaluate_marl_tournament, make_marl_policy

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
        self.assertEqual(set(report["bradley_terry_elo"].keys()), {"IPPO", "MAPPO", "Random"})
        self.assertEqual(len(report["matches"]), 3)

    def test_marl_factorized_head_and_native_body_collision(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig, make_marl_policy

        cfg = MarlConfig(
            level=ROOT / "levels" / "tutorial.json",
            mode="race",
            num_arenas=2,
            num_agents=3,
            max_steps=20,
            action_head="factorized",
            body_collision=True,
            use_gpu=False,
            seed=17,
        )
        with MarlBatchEnv(cfg) as env:
            obs, g_state = env.reset(17)
            for algo in ("ippo", "mappo", "comm_mappo"):
                with self.subTest(algo=algo):
                    pol = make_marl_policy(
                        algo,
                        env.local_obs_dim,
                        env.global_state_dim,
                        env.m,
                        env.num_actions,
                        hidden=64,
                        action_head="factorized",
                    )
                    acts, lp, _ = pol.act(obs, g_state)
                    self.assertEqual(tuple(acts.shape), (2, 3, 4))
                    eval_lp, ent, v = pol.evaluate_actions(obs, g_state, acts)
                    self.assertTrue(torch.allclose(lp, eval_lp, atol=1e-5))
                    out = env.step(acts)
                    self.assertEqual(tuple(out["obs"].shape), tuple(obs.shape))
                    # After stepping with body_collision=True from identical spawn, agents separate cleanly
                    pos = out["next_obs"][0, :, :3] * 50.0
                    d01 = float(torch.linalg.vector_norm(pos[1] - pos[0]).item())
                    self.assertGreater(d01, 0.1)

    def test_heterogeneous_characters_and_reverse_curriculum(self):
        from mario_rl.marl import MarlBatchEnv, MarlConfig, extract_reverse_curriculum_spawns

        level = ROOT / "levels" / "tick_tock_clock_ds.json"
        anchors = extract_reverse_curriculum_spawns(level, num_stages=4)
        self.assertGreaterEqual(len(anchors), 2)
        cfg = MarlConfig(
            level=level,
            mode="race",
            num_arenas=1,
            num_agents=4,
            max_steps=30,
            characters=("mario", "luigi", "wario", "yoshi"),
            spawn_override=anchors[0],
            use_gpu=False,
            seed=23,
        )
        with MarlBatchEnv(cfg) as env:
            obs, _ = env.reset(23)
            self.assertEqual(env.agent_characters, ("mario", "luigi", "wario", "yoshi"))
            # Verify distinct characters persisted across reset in native simulator state
            af = env._env.avatar_features()
            self.assertEqual(af[:, :4].argmax(axis=1).tolist(), [0, 1, 2, 3])

    def test_vectorized_replay_add_batch_parity(self):
        import numpy as np
        from mario_rl.value_learning import NStep, Replay

        rng = np.random.default_rng(7)
        r_single = Replay(capacity=64, shape=(4,), alpha=0.2)
        r_batch = Replay(capacity=64, shape=(4,), alpha=0.2)
        ns_single = NStep(streams=4, n=3, gamma=0.99)
        ns_batch = NStep(streams=4, n=3, gamma=0.99)

        for step in range(6):
            s = rng.normal(size=(4, 4)).astype(np.float32)
            ns = rng.normal(size=(4, 4)).astype(np.float32)
            a = rng.integers(0, 5, size=4)
            rew = rng.normal(size=4).astype(np.float32)
            term = np.array([step == 4, False, False, False])
            trunc = np.array([False, step == 5, False, False])

            for i in range(4):
                for tr in ns_single.append(i, s[i], int(a[i]), float(rew[i]), ns[i], bool(term[i]), bool(trunc[i])):
                    r_single.add(tr)
            btr = ns_batch.append_batch(s, a, rew, ns, term, trunc)
            if btr is not None:
                r_batch.add_batch(*btr)

        self.assertEqual(r_single.size, r_batch.size)
        self.assertEqual(r_single.index, r_batch.index)
        np.testing.assert_allclose(r_single.states[: r_single.size], r_batch.states[: r_batch.size])
        np.testing.assert_allclose(r_single.rewards[: r_single.size], r_batch.rewards[: r_batch.size])
        np.testing.assert_allclose(r_single.discounts[: r_single.size], r_batch.discounts[: r_batch.size])
        self.assertAlmostEqual(float(r_single.tree[1]), float(r_batch.tree[1]), places=5)


if __name__ == "__main__":
    unittest.main()
