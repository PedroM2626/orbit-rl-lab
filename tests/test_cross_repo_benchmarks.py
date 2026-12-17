"""Unit tests for the cross-repo SciML 3D PINN, RLOps statistical tests, and Offline CQL modules."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]


class CrossRepoBenchmarksTests(unittest.TestCase):
    def test_hard_residual_pinn_3d_has_exact_zero_kinematic_residual(self):
        from benchmark_sciml_3d_pinn_mpc import DT, HardResidualPINN3D

        torch.manual_seed(0)
        model = HardResidualPINN3D(hidden=32)
        x = torch.randn(16, 15)
        x[:, 6:9] = torch.nn.functional.normalize(x[:, 6:9], dim=-1)
        x[:, 9:10] = (x[:, 9:10] > 0).float()
        out = model(x)
        self.assertEqual(tuple(out.shape), (16, 6))
        # By construction: next_pos - pos == next_vel * DT
        kin_err = torch.nn.functional.mse_loss(out[:, 0:3] - x[:, 0:3], out[:, 3:6] * DT).item()
        self.assertLess(kin_err, 1e-10)

    def test_mann_whitney_u_and_levene_tests(self):
        from benchmark_rlops_and_lab_galaxy import levene_test, mann_whitney_u_test

        a = [22.5, 25.0, 18.8, 28.2, 24.0]
        b = [6.5, 7.3, 7.4, 7.8, 8.1]
        mw = mann_whitney_u_test(a, b)
        self.assertEqual(mw["u"], 0.0)
        self.assertLess(mw["p_value"], 0.02)

        mw_same = mann_whitney_u_test(a, a)
        self.assertGreater(mw_same["p_value"], 0.9)

        lev = levene_test(a, b)
        self.assertGreater(lev["f_stat"], 0.0)
        self.assertGreater(lev["std_a"], lev["std_b"])

    def test_discrete_qnet_cql_loss_is_finite_and_differentiable(self):
        from benchmark_offline_rl_galaxy import DiscreteQNet

        torch.manual_seed(1)
        q = DiscreteQNet(obs_dim=95, num_actions=21, hidden=64)
        s = torch.randn(32, 95)
        a = torch.randint(0, 21, (32,))
        q_all = q(s)
        q_act = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
        cql_reg = (torch.logsumexp(q_all, dim=-1) - q_act).mean()
        self.assertTrue(torch.isfinite(cql_reg).item())
        self.assertGreater(float(cql_reg.item()), 0.0)
        cql_reg.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in q.parameters()))

    def test_sigma_delta_analog_bridge_tracks_subdegree_camera_yaw(self):
        import math
        import numpy as np
        from dolphin_closed_loop import SigmaDeltaAnalogBridge, rotate_stick

        # Target: forward stick [0, 1] rotated by -4.63 deg camera yaw offset
        yaw_rad = math.radians(-4.63)
        target = rotate_stick(np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), yaw_rad)
        bridge = SigmaDeltaAnalogBridge()
        accum = np.zeros(2, dtype=np.float64)
        steps = 200
        for _ in range(steps):
            q = bridge.quantize_row(target)
            self.assertIn(float(q[0]), (-1.0, 0.0, 1.0))
            self.assertIn(float(q[1]), (-1.0, 0.0, 1.0))
            accum += q[:2]
        mean_vec = accum / steps
        target_angle = math.degrees(math.atan2(target[0], target[1]))
        achieved_angle = math.degrees(math.atan2(mean_vec[0], mean_vec[1]))
        self.assertLess(abs(achieved_angle - target_angle), 0.5)

    def test_tdmpc2_lite_latent_dynamics_and_ema(self):
        import torch
        from benchmark_world_models_galaxy import TDMPC2Lite

        m = TDMPC2Lite(obs_dim=64, num_actions=21, latent_dim=64, hidden=64)
        obs = torch.randn(16, 64)
        act_vec = torch.randn(16, 5)
        z = m.encode(obs)
        z_next = m.next_latent(z, act_vec)
        rew = m.predict_reward(z, act_vec)
        q1, q2 = m.q_values(z, act_vec, target=False)
        self.assertEqual(tuple(z.shape), (16, 64))
        self.assertEqual(tuple(z_next.shape), (16, 64))
        self.assertEqual(tuple(rew.shape), (16,))
        self.assertEqual(tuple(q1.shape), (16,))
        loss = z_next.square().mean() + rew.square().mean() + (q1 - q2).square().mean()
        loss.backward()
        m.ema_update(tau=0.05)
        self.assertTrue(torch.isfinite(loss).item())

    def test_drq_random_shift_and_impala_aux_spr(self):
        import torch
        from benchmark_auxiliary_learning_galaxy import ImpalaAuxPolicy, drq_random_shift

        img = torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8)
        shifted = drq_random_shift(img.float() / 255.0, pad=4)
        self.assertEqual(tuple(shifted.shape), (8, 3, 64, 64))
        self.assertTrue(torch.isfinite(shifted).all().item())
        pol = ImpalaAuxPolicy(num_actions=21, hidden=64, use_aux=True)
        a, lp, v, ctrl = pol.act(img, deterministic=False)
        lp2, ent, v2, h = pol.evaluate_actions(img, a)
        self.assertEqual(tuple(ctrl.shape), (8, 5))
        self.assertEqual(tuple(h.shape), (8, 64))
        self.assertTrue(torch.isfinite(lp2).all().item())
        self.assertTrue(torch.isfinite(ent).all().item())
        pol.ema_update(tau=0.05)


if __name__ == "__main__":
    unittest.main()
