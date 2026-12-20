"""Unit tests for GNN, Attention, E(3)-Equivariant GNN, MARL value decomposition
(IDQN, VDN, QMIX, QPLEX, COMA), FullDreamer, BQL, IQL, BCQ, NEAT, CMA-ES, and Symbolic GP.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from mario_rl.evolution_symbolic import CMAESOptimizer, NEATEvolver, SymbolicGPEvolver


class EvolutionaryAndSymbolicTests(unittest.TestCase):
    def test_neat_structural_mutations_and_speciation(self):
        evo = NEATEvolver(num_inputs=8, num_outputs=5, pop_size=12, seed=42)
        g = evo.population[0]
        n0 = len(g.nodes)
        c0 = len(g.conns)
        self.assertTrue(evo.mutate_add_node(g))
        self.assertEqual(len(g.nodes), n0 + 1)
        self.assertEqual(len(g.conns), c0 + 2)
        out = g.forward(np.zeros((4, 8), dtype=np.float32))
        self.assertEqual(out.shape, (4, 5))
        self.assertTrue(np.all(np.isfinite(out)))
        best = evo.step_generation([float(i) for i in range(len(evo.population))])
        self.assertEqual(best.fitness, 11.0)
        self.assertGreaterEqual(len(evo.speciate()), 1)

    def test_cmaes_converges_on_sphere_function(self):
        opt = CMAESOptimizer(dim=6, sigma=0.8, pop_size=16, seed=7)
        target = np.array([1.5, -0.7, 0.4, 2.0, -1.2, 0.9])
        for _ in range(40):
            cand = opt.ask()
            fit = -np.sum((cand - target[None, :]) ** 2, axis=1)
            best_x, best_f = opt.tell(cand, fit)
        self.assertLess(float(np.linalg.norm(best_x - target)), 0.15)
        self.assertGreater(best_f, -0.05)

    def test_symbolic_gp_evaluates_evolves_and_exports_formula(self):
        gp = SymbolicGPEvolver(num_features=6, pop_size=16, max_depth=3, seed=3)
        x = np.random.default_rng(0).standard_normal((10, 6)).astype(np.float32)
        ctrl = gp.population[0].predict_controls(x)
        self.assertEqual(ctrl.shape, (10, 5))
        self.assertTrue(np.all(np.isfinite(ctrl)))
        self.assertTrue(np.all((ctrl[:, :2] >= -1.0) & (ctrl[:, :2] <= 1.0)))
        best = gp.step_generation([float(i) for i in range(len(gp.population))])
        formulas = best.to_formula_dict(["dx", "dy", "dz", "vx", "vz", "gnd"])
        self.assertEqual(set(formulas.keys()), {"stick_x", "stick_z", "jump"})
        self.assertTrue(all(isinstance(v, str) and len(v) > 2 for v in formulas.values()))


@unittest.skipUnless(HAS_TORCH, "PyTorch required for neural RL paradigm tests")
class NeuralParadigmsTests(unittest.TestCase):
    def test_egnn_exact_se3_equivariance_and_invariance(self):
        from mario_rl.geometric_gnn import EGNNPolicy, EntityAttentionPolicy, EntityGNNPolicy, NODE_SCALAR_DIM

        torch.manual_seed(0)
        egnn = EGNNPolicy(num_actions=9, hidden=32, num_layers=2).eval()
        coords = torch.randn(4, 14, 3)
        scalars = torch.randn(4, 14, NODE_SCALAR_DIM)
        # Random orthonormal ego frames
        q, _ = torch.linalg.qr(torch.randn(4, 3, 3))
        ego_frame = q

        # Random 3D rotation R in SO(3) and translation t in R^3
        R_raw, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(R_raw) < 0:
            R_raw[:, 0] = -R_raw[:, 0]
        t = torch.tensor([5.3, -2.7, 11.1])

        coords_rot = torch.einsum("ij,bnj->bni", R_raw, coords) + t.view(1, 1, 3)
        ego_rot = torch.einsum("ij,bjk->bik", R_raw, ego_frame)

        with torch.no_grad():
            logits1, val1, steer1 = egnn.forward_graph(coords, scalars, ego_frame)
            logits2, val2, steer2 = egnn.forward_graph(coords_rot, scalars, ego_rot)
            steer1_rot = torch.einsum("ij,bj->bi", R_raw, steer1)

        self.assertLess((logits1 - logits2).abs().max().item(), 1e-4)
        self.assertLess((val1 - val2).abs().max().item(), 1e-4)
        self.assertLess((steer2 - steer1_rot).abs().max().item(), 1e-4)

        # Also smoke-check GNN and Attention policies on raw obs+rays
        obs = torch.randn(4, 84)
        for cls in (EntityGNNPolicy, EntityAttentionPolicy, EGNNPolicy):
            pol = cls(num_actions=9, hidden=32)
            lg, v = pol(obs)
            self.assertEqual(lg.shape, (4, 9))
            self.assertEqual(v.shape, (4,))

    def test_qmix_monotonicity_and_qplex_igm_consistency(self):
        from mario_rl.marl_value_decomp import COMALearner, QMIXMixer, QPLEXMixer, ValueDecompMARLLearner

        torch.manual_seed(1)
        # 1. QMIX strict monotonicity: dQ_tot / dQ_i >= 0 everywhere
        qmix = QMIXMixer(num_agents=4, state_dim=16)
        q_in = torch.randn(8, 4, requires_grad=True)
        state = torch.randn(8, 16)
        q_tot = qmix(q_in, state).sum()
        q_tot.backward()
        self.assertTrue((q_in.grad >= -1e-7).all().item())

        # 2. QPLEX IGM consistency: Q_tot(argmax Q_i) >= Q_tot(any other action)
        qplex = QPLEXMixer(num_agents=4, num_actions=7, state_dim=16)
        q_all = torch.randn(8, 4, 7)
        max_q, best_act = q_all.max(dim=-1)
        rand_act = torch.randint(0, 7, (8, 4))
        rand_q = q_all.gather(-1, rand_act.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            qtot_best = qplex(max_q, max_q, state, best_act)
            qtot_rand = qplex(rand_q, max_q, state, rand_act)
        self.assertTrue((qtot_best >= qtot_rand - 1e-5).all().item())

        # 3. COMA counterfactual baseline: E_{a ~ pi}[A^a] == 0
        coma = COMALearner(obs_dim=12, state_dim=16, num_agents=4, num_actions=7, hidden=32)
        q_vals = torch.randn(8, 4, 7)
        probs = torch.softmax(torch.randn(8, 4, 7), dim=-1)
        expected_adv = torch.zeros(8, 4)
        for a_idx in range(7):
            acts = torch.full((8, 4), a_idx, dtype=torch.long)
            expected_adv += probs[:, :, a_idx] * coma.counterfactual_advantage(q_vals, probs, acts)
        self.assertLess(expected_adv.abs().max().item(), 1e-5)

        # 4. End-to-end update smoke across IDQN/VDN/QMIX/QPLEX/COMA
        batch = {
            "obs": torch.randn(8, 4, 12),
            "state": torch.randn(8, 16),
            "actions": torch.randint(0, 7, (8, 4)),
            "rewards": torch.randn(8, 4),
            "next_obs": torch.randn(8, 4, 12),
            "next_state": torch.randn(8, 16),
            "done": torch.zeros(8),
        }
        for algo in ("idqn", "vdn", "qmix", "qplex"):
            learner = ValueDecompMARLLearner(algo, 12, 16, 4, 7, hidden=32)
            loss = learner.update(batch)
            self.assertTrue(math.isfinite(loss))
        al, cl = coma.update(batch)
        self.assertTrue(math.isfinite(al) and math.isfinite(cl))

    def test_full_dreamer_imagination_update_and_act(self):
        from mario_rl.dreamer_full import FullDreamerAgent

        torch.manual_seed(2)
        agent = FullDreamerAgent(obs_dim=20, num_actions=9, deter_dim=32, num_cats=4, cat_dim=4, hidden=32, imagination_horizon=5)
        obs_seq = torch.randn(4, 8, 20)
        act_seq = torch.randint(0, 9, (4, 8))
        rew_seq = torch.randn(4, 8)
        done_seq = torch.zeros(4, 8)
        stats = agent.update(obs_seq, act_seq, rew_seq, done_seq)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        act, st = agent.act_step(np.zeros((2, 20), dtype=np.float32), None, None)
        self.assertEqual(act.shape, (2,))
        act2, _ = agent.act_step(np.zeros((2, 20), dtype=np.float32), st, act, greedy=True)
        self.assertEqual(act2.shape, (2,))

    def test_bql_iql_and_bcq_invariants(self):
        from mario_rl.offline_bql import BCLearner, BQLLearner, DiscreteBCQLearner, DiscreteCQLLearner, IQLLearner

        torch.manual_seed(3)
        obs = torch.randn(16, 16)
        act = torch.randint(0, 7, (16,))
        rew = torch.randn(16)
        nxt = torch.randn(16, 16)
        done = torch.zeros(16)

        bql = BQLLearner(16, 7, num_heads=4, hidden=32)
        mean_q, std_q = bql.posterior_stats(obs)
        self.assertEqual(mean_q.shape, (16, 7))
        self.assertTrue((std_q > 0).any().item())
        self.assertTrue(math.isfinite(bql.update(obs, act, rew, nxt, done)))
        self.assertEqual(bql.act(obs.numpy(), mode="ucb").shape, (16,))
        self.assertEqual(bql.act(obs.numpy(), mode="thompson").shape, (16,))

        # IQL expectile asymmetry: positive errors weighted by tau=0.8 > negative errors weighted by 0.2
        l_pos = IQLLearner.expectile_loss(torch.ones(4), 0.8).item()
        l_neg = IQLLearner.expectile_loss(-torch.ones(4), 0.8).item()
        self.assertAlmostEqual(l_pos / l_neg, 4.0, places=4)

        iql = IQLLearner(16, 7, hidden=32)
        st = iql.update(obs, act, rew, nxt, done)
        self.assertTrue(all(math.isfinite(v) for v in st.values()))

        bcq = DiscreteBCQLearner(16, 7, hidden=32)
        self.assertTrue(math.isfinite(bcq.update(obs, act, rew, nxt, done)))
        self.assertTrue(bcq.support_mask(obs).any(dim=-1).all().item())

        bc = BCLearner(16, 7, hidden=32)
        cql = DiscreteCQLLearner(16, 7, hidden=32)
        self.assertTrue(math.isfinite(bc.update(obs, act)))
        self.assertTrue(math.isfinite(cql.update(obs, act, rew, nxt, done)))


if __name__ == "__main__":
    unittest.main()
