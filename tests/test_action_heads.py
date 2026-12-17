"""Tests for factorized and hierarchical action heads and truncation-aware GAE."""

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


@unittest.skipUnless(HAS_TORCH, "torch is required for action head tests")
class ActionHeadsTests(unittest.TestCase):
    def test_directions_align_without_axis_rotation(self):
        from mario_rl.action_heads import DIR_9_ROWS, decode_controls
        from mario_rl.wrappers import DIRECTIONS

        self.assertEqual(DIR_9_ROWS[0], (0.0, 0.0))
        self.assertEqual(DIR_9_ROWS[1:], tuple(DIRECTIONS))
        actions = torch.tensor([[i, 0, 0, 0] for i in range(9)], dtype=torch.long)
        controls = decode_controls(actions, "factorized")
        self.assertEqual(tuple(controls.shape), (9, 5))
        self.assertTrue(torch.allclose(controls[0], torch.zeros(5)))
        self.assertTrue(torch.allclose(controls[1, :2], torch.tensor(DIRECTIONS[0], dtype=torch.float32)))

    def test_controls_to_held_taps_jump_and_spin(self):
        from mario_rl.action_heads import controls_to_held

        first = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
        held_crouch = controls_to_held(first, hold_crouch=True)
        self.assertEqual(held_crouch.tolist(), [[0.0, 1.0, 0.0, 1.0, 0.0]])
        tap_crouch = controls_to_held(first, hold_crouch=False)
        self.assertEqual(tap_crouch.tolist(), [[0.0, 1.0, 0.0, 0.0, 0.0]])

    def test_exact_normalization_and_entropy(self):
        from mario_rl.action_heads import HIERARCHICAL_MACROS, ActionHeadPolicy

        for head_type in ("flat", "factorized", "hierarchical"):
            with self.subTest(head_type=head_type):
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
                self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=5)
                exact_entropy = float(-(probs * logp).sum().item())
                if head_type != "hierarchical":
                    self.assertAlmostEqual(float(ent[0].item()), exact_entropy, places=5)
                else:
                    h, _ = policy.encode(obs)
                    macro_lp = torch.log_softmax(policy.macro_head(h), dim=-1)[0]
                    macro_p = macro_lp.exp()
                    h_macro = float(-(macro_p * macro_lp).sum().item())
                    cond_ent = 0.0
                    for m in range(1, len(HIERARCHICAL_MACROS)):
                        d_logits = policy.dir_head(
                            torch.cat((h, policy.macro_embed(torch.tensor([m]))), dim=-1)
                        )[0]
                        d_lp = torch.log_softmax(d_logits, dim=-1)
                        cond_ent += float(macro_p[m].item()) * float(-(d_lp.exp() * d_lp).sum().item())
                    self.assertAlmostEqual(h_macro + cond_ent, exact_entropy, places=5)

    def test_hierarchical_idle_masks_direction(self):
        from mario_rl.action_heads import ActionHeadPolicy

        policy = ActionHeadPolicy(obs_dim=16, head_type="hierarchical", hidden=32)
        obs = torch.randn(1, 16).expand(2, 16)
        actions_a = torch.tensor([[0, 0], [0, 5]], dtype=torch.long)
        lp_a, ent_a, _ = policy.evaluate_actions(obs, actions_a)
        self.assertTrue(torch.allclose(lp_a[0], lp_a[1], atol=1e-6))
        self.assertTrue(torch.allclose(ent_a[0], ent_a[1], atol=1e-6))

    def test_gae_truncation_vs_termination(self):
        from mario_rl.accelerated import advantages_with_truncation
        from mario_rl.action_heads import compute_gae_truncated

        gamma, lam = 0.99, 0.95
        rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        values = torch.tensor([[0.5, 0.5], [1.0, 1.0]])
        next_values = torch.tensor([[1.0, 1.0], [10.0, 10.0]])
        terminated = torch.tensor([[False, False], [True, False]])
        truncated = torch.tensor([[False, False], [False, True]])

        adv, ret = compute_gae_truncated(rewards, values, next_values, terminated, truncated, gamma, lam)
        adv2, ret2 = advantages_with_truncation(rewards, values, next_values, terminated, truncated, gamma, lam)
        self.assertTrue(torch.allclose(adv, adv2))
        self.assertTrue(torch.allclose(ret, ret2))

        expected_adv_t1_term = 2.0 + 0.0 - 1.0
        expected_adv_t1_trunc = 2.0 + gamma * 10.0 - 1.0
        self.assertAlmostEqual(float(adv[1, 0]), expected_adv_t1_term, places=5)
        self.assertAlmostEqual(float(adv[1, 1]), expected_adv_t1_trunc, places=5)

        expected_adv_t0_trunc = (1.0 + gamma * 1.0 - 0.5) + gamma * lam * expected_adv_t1_trunc
        self.assertAlmostEqual(float(adv[0, 1]), expected_adv_t0_trunc, places=5)

    def test_smoke_batch_env(self):
        from mario_rl.action_heads import ActionHeadPolicy, controls_to_held
        from mario_rl.env import BatchEnv
        from mario_rl.rl_task import native_vector_observation

        level = ROOT / "levels" / "tutorial.json"
        with BatchEnv(level, num_envs=4, seed=0) as env:
            env.reset(0)
            obs = torch.from_numpy(native_vector_observation(env, "lidar", sensor_range=12.0))
            for head in ("flat", "factorized", "hierarchical", "hybrid_continuous"):
                with self.subTest(head=head):
                    policy = ActionHeadPolicy(obs.shape[1], head_type=head, hidden=64)
                    actions, logp, val, ctrl = policy.act(obs)
                    eval_lp, ent, eval_v = policy.evaluate_actions(obs, actions)
                    self.assertTrue(torch.allclose(logp, eval_lp, atol=1e-4))
                    self.assertTrue(torch.allclose(val, eval_v, atol=1e-4))
                    self.assertTrue(torch.isfinite(ent).all())
                    held = controls_to_held(ctrl)
                    nxt, _, _, _, _ = env.step_repeat(ctrl.cpu().numpy(), held.cpu().numpy(), 2)
                    self.assertEqual(nxt.shape[0], 4)
                    self.assertTrue(torch.isfinite(logp).all() and torch.isfinite(val).all())
                    diag = policy.action_diagnostics(actions)
                    self.assertGreaterEqual(diag["normalized_entropy"], 0.0)
                    self.assertLessEqual(diag["normalized_entropy"], 1.0 + 1e-5)


if __name__ == "__main__":
    unittest.main()
