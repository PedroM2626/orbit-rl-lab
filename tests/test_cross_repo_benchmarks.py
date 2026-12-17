"""Unit tests for the cross-repo SciML 3D PINN, RLOps statistical tests, and Offline CQL modules."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]


class CrossRepoBenchmarksTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "PyTorch required")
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

    @unittest.skipUnless(torch is not None, "PyTorch required")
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

    @unittest.skipUnless(torch is not None, "PyTorch required")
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

    @unittest.skipUnless(torch is not None, "PyTorch required")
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

    def test_calibrated_galaxy_air_spin_brake_and_fall_cap(self):
        import json
        import tempfile
        import numpy as np
        from mario_rl.env import BatchEnv

        base = ROOT / "levels" / "tutorial.json"
        lvl = json.loads(base.read_text(encoding="utf-8"))
        lvl["physics_profile"] = "galaxy"
        pp = lvl.setdefault("player_physics", {})
        pp["air_fall_max_speed"] = 4.2
        pp["air_spin_response"] = {
            "lift_speed": 7.05,
            "step": 0.3,
            "lift_controls": 11,
            "tail": [3.27, 1.14, -0.78, 0.0],
            "tail_controls": 3,
            "release_speed": -1.62,
            "jump_spin_drive": {
                "initial_speed": 2.75,
                "acceleration_per_control": 0.22,
                "max_speed": 4.5,
                "tail_acceleration_per_control": 0.15,
                "coast_multiplier": 0.96,
                "measured_directions": False,
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal_galaxy.json"
            p.write_text(json.dumps(lvl), encoding="utf-8")
            with BatchEnv(p, num_envs=1, seed=0) as env:
                env.reset(0)
                fwd = np.array([[0.0, -1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                jmp = np.array([[0.0, -1.0, 1.0, 0.0, 0.0]], dtype=np.float32)
                spn = np.array([[0.0, -1.0, 0.0, 0.0, 1.0]], dtype=np.float32)
                for _ in range(10):
                    env.step(fwd)
                for _ in range(4):
                    env.step(jmp)
                env.step(spn)
                env.step(fwd)
                vel = env.observations[0, 3:6] * 20.0
                hspeed = float(np.linalg.norm([vel[0], vel[2]]))
                self.assertLessEqual(hspeed, 4.6)

    def test_dynamic_camera_yaw_tracker_converges_and_ignores_airborne(self):
        import math
        import numpy as np
        from dolphin_closed_loop import DynamicCameraYawTracker

        trk = DynamicCameraYawTracker(initial_yaw_deg=0.0, gain=0.25, max_step_deg=8.0)
        cmd_fwd = np.array([0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # Simulated 15 deg clockwise drift in measured world velocity
        drift_rad = math.radians(15.0)
        vel = np.array([5.0 * math.sin(drift_rad), 0.0, -5.0 * math.cos(drift_rad)], dtype=np.float32)
        # Must ignore airborne updates
        trk.update(cmd_fwd, vel, grounded=False)
        self.assertEqual(trk.updates, 0)
        self.assertAlmostEqual(math.degrees(trk.yaw_rad), 0.0, places=5)
        # Grounded updates must move yaw_rad monotonically in the correction direction
        for _ in range(5):
            trk.update(cmd_fwd, vel, grounded=True)
        self.assertEqual(trk.updates, 5)
        self.assertGreater(abs(math.degrees(trk.yaw_rad)), 5.0)


if __name__ == "__main__":
    unittest.main()
