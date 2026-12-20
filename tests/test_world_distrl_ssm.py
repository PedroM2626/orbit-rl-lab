"""Mathematical-invariant unit tests for Full TD-MPC2, 5-way Distributional RL
(including Official BTR vs smg-rl/mario64ds-rl BTR), and the 9-architecture
Vector & Vision POMDP Memory/SSM suite.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for world model / distributional RL / SSM tests")
class TestWorldModelsDistRLAndSSMs(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        np.random.seed(0)

    # ------------------------------------------------------------------
    # 1. Full TD-MPC2 invariants
    # ------------------------------------------------------------------
    def test_tdmpc2_simnorm_twohot_and_update(self) -> None:
        from mario_rl.tdmpc2_full import (
            FullTDMPC2Agent,
            SimNorm,
            TwoHotEncoder,
            symexp,
            symlog,
        )

        # Symlog / symexp invertibility
        vals = torch.tensor([-120.0, -5.0, -0.1, 0.0, 0.1, 5.0, 120.0])
        self.assertTrue(torch.allclose(symexp(symlog(vals)), vals, atol=1e-4))

        # SimNorm group probabilities sum to 1
        sn = SimNorm(simnorm_dim=8)
        x = torch.randn(4, 32)
        y = sn(x).reshape(4, 4, 8)
        self.assertTrue(torch.allclose(y.sum(dim=-1), torch.ones(4, 4), atol=1e-5))
        self.assertTrue(torch.all(y >= 0.0))

        # TwoHot encode / decode invertibility inside support
        enc = TwoHotEncoder(num_bins=65, vmin=-10.0, vmax=10.0)
        targets = torch.tensor([-8.5, -1.25, 0.0, 2.75, 9.0])
        probs = enc.encode(targets)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones_like(targets), atol=1e-5))
        logits = torch.log(probs.clamp(min=1e-9))
        recon = enc.decode(logits)
        self.assertTrue(torch.allclose(recon, targets, atol=2e-2))

        # Full TD-MPC2 agent MPPI planning & update step
        agent = FullTDMPC2Agent(
            obs_dim=23,
            num_actions=12,
            latent_dim=64,
            hidden=64,
            num_q=5,
            plan_horizon=3,
            num_samples=16,
            num_pi_trajs=4,
            num_elites=4,
            mppi_iters=2,
            device="cpu",
        )
        obs = np.random.randn(2, 23).astype(np.float32)
        act_mppi = agent.plan(obs, use_mppi=True)
        act_prior = agent.plan(obs, use_mppi=False)
        self.assertEqual(act_mppi.shape, (2,))
        self.assertEqual(act_prior.shape, (2,))
        self.assertTrue(np.all((act_mppi >= 0) & (act_mppi < 12)))

        obs_seq = torch.randn(8, 4, 23)
        act_seq = torch.randint(0, 12, (8, 3))
        rew_seq = torch.randn(8, 3)
        done_seq = torch.zeros(8, 3)
        metrics = agent.update(obs_seq, act_seq, rew_seq, done_seq)
        for k, v in metrics.items():
            self.assertTrue(math.isfinite(v), f"Non-finite TD-MPC2 metric {k}={v}")

    # ------------------------------------------------------------------
    # 2. 5-Way Distributional RL (QR-DQN, IQN, Rainbow, BTR Official, BTR smg-rl/mario64ds-rl)
    # ------------------------------------------------------------------
    def test_nstep_per_buffer_exact_return(self) -> None:
        from mario_rl.distributional_rl import NStepPERBuffer

        buf = NStepPERBuffer(capacity=100, obs_dim=4, num_envs=1, n_step=3, gamma=0.9, alpha=0.2)
        # Push 4 transitions with rewards 1, 2, 3, 4 (no done)
        for i in range(4):
            o = np.full((1, 4), float(i), dtype=np.float32)
            no = np.full((1, 4), float(i + 1), dtype=np.float32)
            buf.add_batch(
                o,
                np.array([i % 3], dtype=np.int64),
                np.array([float(i + 1)], dtype=np.float32),
                no,
                np.array([0.0], dtype=np.float32),
            )
        # First finalized 3-step transition: r = 1 + 0.9*2 + 0.81*3 = 5.23, next_obs = 3.0
        self.assertEqual(buf.size, 2)
        expected_r = 1.0 + 0.9 * 2.0 + 0.81 * 3.0
        self.assertAlmostEqual(float(buf.rewards[0]), expected_r, places=5)
        self.assertAlmostEqual(float(buf.next_obs[0, 0]), 3.0, places=5)

    def test_all_five_distributional_rl_learners_and_btr_distinctions(self) -> None:
        from mario_rl.distributional_rl import (
            DistributionalRLLearner,
            FactorizedNoisyLinear,
            NStepPERBuffer,
            c51_categorical_projection,
        )

        # C51 exact probability mass conservation
        support = torch.linspace(-10.0, 10.0, 51)
        next_probs = torch.softmax(torch.randn(8, 51), dim=-1)
        rewards = torch.randn(8) * 2.0
        dones = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        discounts = 0.97 * (1.0 - dones)
        proj = c51_categorical_projection(next_probs, rewards, discounts, support=support)
        self.assertTrue(torch.allclose(proj.sum(dim=-1), torch.ones(8), atol=1e-5))
        self.assertTrue(torch.all(proj >= 0.0))

        # Build buffer with enough transitions
        buf = NStepPERBuffer(capacity=256, obs_dim=23, num_envs=4, n_step=3, gamma=0.99, alpha=0.2)
        for _ in range(30):
            o = np.random.randn(4, 23).astype(np.float32)
            a = np.random.randint(0, 12, size=(4,))
            r = np.random.randn(4).astype(np.float32) * 0.2
            no = np.random.randn(4, 23).astype(np.float32)
            d = (np.random.rand(4) < 0.05).astype(np.float32)
            buf.add_batch(o, a, r, no, d)

        algos = ("qrdqn", "iqn", "rainbow", "btr_official", "btr_smg_ds")
        learners = {}
        for algo in algos:
            learner = DistributionalRLLearner(algo=algo, obs_dim=23, num_actions=12, hidden=64, device="cpu")
            learners[algo] = learner
            obs_np = np.random.randn(4, 23).astype(np.float32)
            acts = learner.act(obs_np, epsilon=0.1, greedy=False)
            self.assertEqual(acts.shape, (4,))
            batch = buf.sample(16, torch.device("cpu"), beta=0.4)
            loss, prios = learner.update(batch)
            buf.update_priorities(batch["idx"], prios)
            self.assertTrue(math.isfinite(loss), f"Non-finite loss for {algo}")
            self.assertTrue(np.all(np.isfinite(prios)), f"Non-finite priorities for {algo}")

        # Verify exact structural distinctions between Official BTR (VIPTankz) and smg-rl/mario64ds-rl BTR
        off = learners["btr_official"]
        proj_btr = learners["btr_smg_ds"]
        self.assertFalse(off.double_q)
        self.assertTrue(proj_btr.double_q)
        self.assertEqual(off.num_taus, 8)
        self.assertEqual(proj_btr.num_taus, 16)
        self.assertGreater(off.hard_replace, 0)
        self.assertEqual(proj_btr.hard_replace, 0)
        self.assertGreater(proj_btr.ema_tau, 0.0)
        self.assertEqual(off.sigma_min, 0.0)
        self.assertGreater(proj_btr.sigma_min, 0.0)

        # Verify SpectralNorm on Official BTR vs LayerNorm on smg-rl/mario64ds-rl BTR
        has_spec_off = any(hasattr(m, "parametrizations") for m in off.net.modules())
        has_ln_proj = any(isinstance(m, torch.nn.LayerNorm) for m in proj_btr.net.modules())
        self.assertTrue(has_spec_off)
        self.assertTrue(has_ln_proj)

        # Verify sigma floor enforcement on BTRProjectLearner
        for m in proj_btr.net.modules():
            if isinstance(m, FactorizedNoisyLinear):
                wf = proj_btr.sigma_min / math.sqrt(m.in_features)
                self.assertGreaterEqual(float(m.w_sigma.abs().min().item()), wf - 1e-6)

    # ------------------------------------------------------------------
    # 3. All 9 POMDP Memory & Vision-SSM architectures (Vector + Vision 64x64)
    # ------------------------------------------------------------------
    def test_all_nine_pomdp_architectures_vector_and_vision_causality(self) -> None:
        from mario_rl.pomdp_memory_ssm import ARCH_NAMES, POMDPActorCritic, POMDPPolicyConfig

        self.assertEqual(len(ARCH_NAMES), 9)
        for modality in ("vector", "vision"):
            for arch in ARCH_NAMES:
                cfg = POMDPPolicyConfig(
                    arch=arch,
                    modality=modality,
                    obs_dim=23,
                    img_channels=3,
                    img_size=64,
                    num_actions=12,
                    d_model=64,
                    d_state=16,
                    frame_stack=4,
                    ctx_len=8,
                    num_heads=4,
                    rssm_cats=4,
                    rssm_classes=4,
                )
                model = POMDPActorCritic(cfg)
                B, T = 2, 6
                if modality == "vector":
                    obs_seq = torch.randn(B, T, 23)
                else:
                    obs_seq = torch.rand(B, T, 3, 64, 64)
                done_seq = torch.zeros(B, T)
                done_seq[0, 2] = 1.0  # mid-sequence episode boundary

                # 1) step() state propagation & exact equivalence to forward_seq() on deterministic cores
                state = model.init_state(B, torch.device("cpu"))
                step_logits = []
                for t in range(T):
                    done_prev = done_seq[:, t - 1] if t > 0 else None
                    logits_t, val_t, state = model.step(obs_seq[:, t], state, done_prev=done_prev)
                    self.assertEqual(logits_t.shape, (B, 12))
                    self.assertEqual(val_t.shape, (B,))
                    self.assertTrue(torch.isfinite(logits_t).all(), f"Non-finite step logits for {modality}/{arch}")
                    step_logits.append(logits_t)
                step_logits_seq = torch.stack(step_logits, dim=1)

                # 2) Strict causality check on forward_seq (future obs t >= 3 must not affect t <= 2)
                obs_pert = obs_seq.clone()
                obs_pert[:, 3:] = obs_pert[:, 3:] + 5.0
                torch.manual_seed(123)
                logits_a, vals_a, info_a = model.forward_seq(obs_seq, done_seq)
                torch.manual_seed(123)
                logits_b, vals_b, _ = model.forward_seq(obs_pert, done_seq)
                self.assertEqual(logits_a.shape, (B, T, 12))
                self.assertEqual(vals_a.shape, (B, T))
                if arch != "rssm":
                    self.assertTrue(
                        torch.allclose(step_logits_seq, logits_a, atol=1e-4),
                        f"step() vs forward_seq() mismatch in {modality}/{arch}!",
                    )
                self.assertTrue(
                    torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-5),
                    f"Causality violation in {modality}/{arch}!",
                )
                self.assertTrue(
                    torch.allclose(vals_a[:, :3], vals_b[:, :3], atol=1e-5),
                    f"Value causality violation in {modality}/{arch}!",
                )

                # 3) Backward pass produces finite gradients
                loss = logits_a.pow(2).mean() + vals_a.pow(2).mean()
                if "aux_loss" in info_a:
                    loss = loss + info_a["aux_loss"]
                model.zero_grad()
                loss.backward()
                grad_norm = sum(
                    float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None
                )
                self.assertGreater(grad_norm, 0.0, f"Zero gradient in {modality}/{arch}")
                self.assertTrue(math.isfinite(grad_norm), f"Non-finite gradient in {modality}/{arch}")

                # 4) LRU eigenvalue stability check: |lambda| < 1
                if arch == "lru":
                    lam_re, lam_im, _ = model.core._eigenvalues()
                    radius = torch.sqrt(lam_re ** 2 + lam_im ** 2)
                    self.assertTrue(torch.all(radius < 1.0), f"Unstable LRU eigenvalue: max={radius.max()}")


if __name__ == "__main__":
    unittest.main()
