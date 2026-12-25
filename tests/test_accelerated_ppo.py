"""Numerical checks for the optional accelerated path. CPU tests need only torch."""
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mario_rl.accelerated import Actor, Pauses, Wander, FrameHistory, advantages, change_value_units, clipped_loss, select_trial
    from mario_rl.gpu import GpuBatchEnv, default_library
    import train_sunshine_secret_pure_rl as sun


@unittest.skipUnless(torch is not None, "needs PyTorch")
class MathTests(unittest.TestCase):
    def test_frame_rollover_and_resets_match_dense_stacks(self):
        for steps, depth, channels in [(1, 4, 3), (7, 3, 1), (5, 1, 3)]:
            frame = torch.arange(4 * 6 * channels, dtype=torch.uint8).reshape(4, 2, 3, channels)
            history = FrameHistory(frame, steps, depth)
            stack = frame.permute(0, 3, 1, 2).repeat(1, depth, 1, 1)
            for update in range(3):
                dense = []
                for t in range(steps):
                    torch.testing.assert_close(history.current(), stack)
                    dense.append(stack)
                    frame = frame + 1
                    done = (torch.arange(4) + t + update) % 3 == 0
                    fresh = frame.permute(0, 3, 1, 2)
                    stack = torch.cat([stack[:, channels:], fresh], 1)
                    stack[done] = fresh[done].repeat(1, depth, 1, 1)
                    history.append(frame, done)
                order = torch.randperm(steps * 4)
                torch.testing.assert_close(history.minibatch(order), torch.cat(dense)[order])
                torch.testing.assert_close(history.current(), stack)
                history.rollover()

    def test_gae_resets_only_the_episodic_stream(self):
        r = torch.tensor([[1., 2.], [2., 5.], [3., 4.]])
        v = torch.randn_like(r)
        last = torch.randn(2)
        for mask in (None, r == 2):
            a, targets = advantages(r, v, last, mask, 0.95, 0.9)
            carry = 0
            for t in reversed(range(len(r))):
                nxt = last if t == len(r)-1 else v[t+1]
                discount = 0.95 if mask is None else 0.95 * (~mask[t])
                carry = r[t] + discount * nxt - v[t] + discount * 0.9 * carry
                torch.testing.assert_close(a[t], carry)
            torch.testing.assert_close(targets, a + v)

    def test_policy_loss_and_gradients_match_categorical(self):
        x = torch.randn((9, 4), requires_grad=True)
        v = torch.randn(9, requires_grad=True)
        a, old, adv, target = torch.randint(4, (9,)), torch.randn(9), torch.randn(9), torch.randn(9)
        got = clipped_loss(x, v, a, old, adv, target, 0.2, 0.01)
        dist = torch.distributions.Categorical(logits=x)
        ratio = (dist.log_prob(a) - old).exp()
        z = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        expected = (-torch.minimum(ratio*z, ratio.clamp(0.8, 1.2)*z).mean()
                    + 0.25*(v-target).square().mean() - 0.01*dist.entropy().mean())
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(torch.autograd.grad(got, (x, v)), torch.autograd.grad(expected, (x, v)))

    def test_auto_batch_rejects_invalid_trials_and_breaks_ties_by_memory(self):
        options = [dict(ok=False, envs=4096), dict(ok=True, envs=1024, controls_s=float("nan"))]
        with self.assertRaises(RuntimeError):
            select_trial(options)
        options += [dict(ok=True, envs=n, controls_s=100) for n in [512, 256]]
        self.assertEqual(select_trial(options)["envs"], 256)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "needs CUDA")
class AcceleratorTests(unittest.TestCase):
    def test_native_success_survives_autoreset(self):
        if not default_library().exists():
            self.skipTest("GPU build required")
        level = json.loads((ROOT / "levels/avatar_mario64_lab.json").read_text())
        finish = next(item for item in level["collectibles"] if item["id"] == "finish")
        finish["position"] = level["spawn"]["position"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "at_goal.json"
            path.write_text(json.dumps(level))
            with GpuBatchEnv(path, 8, "mario") as env:
                if not hasattr(env._lib, "mrl_gpu_step_autoreset"):
                    self.skipTest("rebuild GPU library for autoreset")
                first = env.observations.clone()
                controls = torch.zeros(8, 5, device="cuda")
                for seed in (77, 87):
                    obs, _, term, trunc, win, reached = env.step_autoreset(controls, controls, 2, seed)
                    self.assertTrue((term & win & ~trunc).all())
                    self.assertFalse(torch.equal(obs, reached))
                    torch.testing.assert_close(obs, first)

    def test_wandering_keeps_its_noise_and_the_update_sees_it(self):
        torch.manual_seed(5)
        for graphs in (False, True):
            actor = Actor(sun.Policy(sun.FEATURE_DIM, 7, 32).cuda(), precision="fp32", compiler="off", graphs=graphs,
                          lr=0.0003, clip=0.2, entropy=0.0)
            actor.wander = Wander(64, 32, 7, 3.0, share=0.5)
            x = torch.randn(1, sun.FEATURE_DIM, device="cuda").expand(64, -1).clone()
            with torch.no_grad():
                clean = actor.forward(x)[0]
                noisy = actor.explore(x)[0]
                still = (noisy - clean).abs().amax(1) < 1e-5
                self.assertTrue(8 < int(still.sum()) < 56)  # about half of them explore, each in its own way
                self.assertGreater(float((noisy - clean)[~still].std(0).min()), 0.1)
                torch.testing.assert_close(actor.explore(x), (noisy, actor.forward(x)[1]))
                env = torch.randperm(64, device="cuda")
                torch.testing.assert_close(actor.explore(x[env], env)[0], noisy[env])
                for _ in range(2):  # a captured graph must follow a new draw
                    action, logp, _ = actor.act(x)
                    now = actor.explore(x)[0].log_softmax(1).gather(1, action[:, None]).squeeze(1)
                    torch.testing.assert_close(logp, now)
                    actor.wander.resample()
            zeros = torch.zeros(64, device="cuda")
            loss, norm = actor.update(x, action, logp, zeros, zeros, env)
            self.assertTrue(torch.isfinite(norm))

    def test_some_pause_for_a_whole_rollout_and_the_policy_can_learn_it(self):
        @torch.no_grad()
        def resting(actor, x):
            return actor.forward(x)[0].softmax(1)[:, [0, 4]].sum(1)

        torch.manual_seed(7)
        for graphs in (False, True):
            actor = Actor(sun.Policy(sun.FEATURE_DIM, 5, 32).cuda(), precision="fp32", compiler="off", graphs=graphs,
                          lr=0.003, clip=0.2, entropy=0.0)
            with torch.no_grad():
                actor.model.policy.bias[2] = 6.0  # sure to run on
            actor.wander = Pauses(400, [True, False, False, False, True], 0.25)
            x = torch.randn(400, sun.FEATURE_DIM, device="cuda")
            env = torch.arange(400, device="cuda")
            clean = resting(actor, x)
            self.assertLess(float(clean.mean()), 0.01)
            action, logp, _ = actor.act(x)
            leaning = actor.wander.lean[:, 0] > 0
            self.assertTrue(60 < int(leaning.sum()) < 140)
            rests = (action == 0) | (action == 4)
            self.assertGreater(float(rests[leaning].float().mean()), 0.3)
            self.assertLess(float(rests[~leaning].float().mean()), 0.05)
            with torch.no_grad():
                now = actor.explore(x)[0].log_softmax(1).gather(1, action[:, None]).squeeze(1)
            torch.testing.assert_close(logp, now)
            # Waiting pays: the policy itself comes to prefer it.
            actor.update(x, action, logp, rests.float() - 0.2, torch.zeros(400, device="cuda"), env)
            self.assertGreater(float(resting(actor, x).mean()), float(clean.mean()))

    def test_smaller_rewards_only_change_the_units_of_the_values(self):
        torch.manual_seed(3)
        model = sun.Policy(sun.FEATURE_DIM, 5, 32).cuda()
        x = torch.randn(3 * 40, sun.FEATURE_DIM, device="cuda")
        rewards, done = 10 * torch.randn(2, 40, device="cuda"), torch.zeros(2, 40, dtype=torch.bool, device="cuda")
        results = []
        with torch.no_grad():
            for scale in (1.0, 0.125):
                change_value_units(model, scale)
                logits, values = model(x)
                values = values.view(3, 40)
                gained, targets = advantages(rewards * scale, values[:2], values[2], done, 0.99, 0.95)
                results.append((logits, gained / scale, targets / scale))
        for whole, small in zip(*results):
            torch.testing.assert_close(whole, small)

    def test_waiting_stays_within_reach_of_a_policy_that_never_finds_it_right(self):
        torch.manual_seed(11)
        depth = {}
        for weight in (0.0, 0.01):
            actor = Actor(sun.Policy(sun.FEATURE_DIM, 5, 32).cuda(), precision="fp32", compiler="off", graphs=True,
                          lr=0.01, clip=0.2, entropy=0.0)
            with torch.no_grad():
                actor.model.policy.bias[0] = -20.0
            actor.wander = Pauses(400, [True, False, False, False, False], 0.25, weight=weight)
            x, env = torch.randn(400, sun.FEATURE_DIM, device="cuda"), torch.arange(400, device="cuda")
            for _ in range(150):
                action, logp, _ = actor.act(x)
                actor.update(x, action, logp, torch.zeros(400, device="cuda"), torch.zeros(400, device="cuda"), env)
            with torch.no_grad():
                logits = actor.forward(x)[0]
            depth[weight] = float((logits[:, 1:].logsumexp(1) - logits[:, 0]).mean())
        self.assertGreater(depth[0.0], 18)
        self.assertLess(depth[0.01], 10)

    def test_graph_matches_eager_across_optimizer_steps_and_stats(self):
        torch.manual_seed(23)
        model = sun.Policy(sun.FEATURE_DIM, 7, 32).cuda()
        actors = [Actor(copy.deepcopy(model), precision="fp32", compiler="off", graphs=g,
                        lr=0.0003, clip=0.2, entropy=0.01) for g in (False, True)]
        for _ in range(4):
            data = torch.randn(32, sun.FEATURE_DIM, device="cuda")
            inputs = (data, torch.randint(7, (32,), device="cuda"),
                      *(torch.randn(32, device="cuda") for _ in range(3)))
            for actor in actors:
                actions, logp, values = actor.act(data)
                with torch.no_grad():
                    logits, ref = actor.model(data)
                    torch.testing.assert_close(values, ref)
                    torch.testing.assert_close(logp, logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1))
                actor.update(*inputs)
                actor.model.update_stats(data)
            torch.testing.assert_close(actors[0].model.state_dict(), actors[1].model.state_dict())

    def test_fused_reset_matches_explicit_reset_and_preserves_terminal_obs(self):
        if not default_library().exists():
            self.skipTest("GPU build required")
        level = json.loads((ROOT / "levels/avatar_mario64_lab.json").read_text())
        level["max_steps"] = 5
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.json"
            path.write_text(json.dumps(level))
            with GpuBatchEnv(path, 8, "mario") as auto, GpuBatchEnv(path, 8, "mario") as reference:
                if not hasattr(auto._lib, "mrl_gpu_step_autoreset"):
                    self.skipTest("rebuild GPU library for autoreset")
                endings = 0
                for t in range(12):
                    action = torch.zeros(8, 5, device="cuda")
                    action[:, 0] = torch.linspace(-1, 1, 8, device="cuda")
                    next_obs, r, term, trunc, win, terminal = auto.step_autoreset(action, action, 2, 71+t)
                    obs, reward, ended, timeout = reference.step_repeat(action, action, 2)
                    for left, right in zip((r, term, trunc, terminal), (reward, ended, timeout, obs)):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    endings += int((term | trunc).sum())
                    self.assertFalse(win.any())
                    reference.reset_done(ended | timeout, seed=71+t)
                    torch.testing.assert_close(next_obs, reference.observations, rtol=0, atol=0)
                self.assertGreater(endings, 0)
