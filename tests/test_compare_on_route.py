import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / part) for part in ("tools", "python", "examples")]

import compare_on_route as compare  # noqa: E402
from mario_rl.distributional_rl import DistributionalRLLearner, FactorizedNoisyLinear  # noqa: E402
from mario_rl.value_learning import NoisyLinear  # noqa: E402


@pytest.mark.parametrize("shape", [(5, 7), (5, 3, 7)])
def test_the_noise_of_a_row_is_that_of_a_layer_with_the_same_draw(shape):
    torch.manual_seed(0)
    x = torch.randn(shape)
    old, new = FactorizedNoisyLinear(7, 4), NoisyLinear(7, 4)
    old.resample(5)
    new.reset_noise(5)
    a, b = old(x), new(x)
    for row in range(5):
        (e_in, e_out), (n_in, n_out) = old.row_eps, new.row_noise
        expected = torch.nn.functional.linear(x[row], old.w_mu + old.w_sigma * e_out[row].outer(e_in[row]),
                                              old.b_mu + old.b_sigma * e_out[row])
        assert torch.allclose(a[row], expected, atol=1e-5)
        expected = torch.nn.functional.linear(x[row], new.weight + new.weight_sigma * n_out[row].outer(n_in[row]),
                                              new.bias + new.bias_sigma * n_out[row])
        assert torch.allclose(b[row], expected, atol=1e-5)
    old.resample()
    new.reset_noise()
    assert old.row_eps is None and new.row_noise is None


@pytest.mark.parametrize("algo", ["rainbow", "btr_official", "btr_smg_ds"])
def test_equal_observations_explore_apart_and_learn_and_judge_as_before(algo):
    torch.manual_seed(1)
    learner = DistributionalRLLearner(algo, 6, 9, hidden=32)
    same = torch.ones(256, 6)
    assert len(set(learner.act(same.numpy()).tolist())) > 1
    learner.net.resample_noise()  # the old way: one noise for everybody
    if algo == "rainbow":  # the others also draw quantiles
        assert len(set(learner.q_values(same).argmax(1).tolist())) == 1
    first, again = (learner.q_values(same, eval_mode=True) for _ in range(2))
    assert torch.equal(first, again) and torch.allclose(first, first[:1].expand_as(first), atol=1e-5)
    learner.act(same.numpy())
    batch = dict(obs=torch.randn(32, 6), next_obs=torch.randn(32, 6), actions=torch.randint(0, 9, (32,)),
                 rewards=torch.randn(32), discount=torch.ones(32), weights=torch.ones(32))
    loss, errors = learner.update(batch)  # another number of rows than that of the environments
    assert loss == loss and len(errors) == 32


def test_returns_stop_at_the_end_of_an_episode_and_of_the_chunk():
    rewards = torch.tensor([[1.0], [2.0], [4.0], [8.0]])
    done = torch.tensor([[False], [True], [False], [False]])
    total, discount, after = compare.n_step(rewards, done, 0.5, 3)
    assert total[:, 0].tolist() == [2.0, 2.0, 8.0, 8.0]
    assert discount[:, 0].tolist() == [0.0, 0.0, 0.25, 0.5]
    assert after.tolist() == [3, 4, 4, 4]


def test_the_replay_overwrites_the_oldest_and_prefers_large_errors():
    torch.manual_seed(2)
    replay = compare.Replay(4, 2, "cpu", alpha=1.0)
    for value in range(6):
        row = torch.full((1, 2), float(value))
        replay.add(obs=row, next_obs=row, actions=torch.tensor([value]), rewards=torch.tensor([1.0]),
                   discount=torch.tensor([1.0]))
    assert replay.size == 4 and sorted(replay.data["actions"].tolist()) == [2, 3, 4, 5]
    replay.priorities(torch.arange(4), torch.tensor([9.0, 1e-6, 1e-6, 1.0]))
    batch = replay.sample(1000, 1.0)
    share = (batch["idx"] == 0).double().mean()
    assert float(share) == pytest.approx(0.9, abs=0.01) and batch["weights"].max() == 1


def test_a_report_compares_at_equal_controls_and_at_equal_time(tmp_path):
    (tmp_path / "setup.json").write_text(json.dumps(dict(controls=100, seconds=10)), encoding="utf-8")

    def test_at(controls, seconds, reach):
        score = dict(reach=reach, wins=0.0, stretches=reach)
        return dict(controls=controls, seconds=seconds, greedy=score, sampled=score)

    for seed in range(2):
        for arm, curve in (("ppo", [test_at(100, 1, 0.2), test_at(1000, 10, 0.8)]),
                           ("iqn", [test_at(10, 10, 0.1), test_at(100, 100, 0.5)])):
            row = dict(arm=arm, seed=seed, controls_per_second=1, curve=curve)
            (tmp_path / f"run_{arm}_{seed}.json").write_text(json.dumps(row), encoding="utf-8")
    arms = compare.report(tmp_path)["arms"]
    assert arms["ppo"]["reach_greedy_at_equal_controls"][0] == 0.2
    assert arms["ppo"]["reach_greedy_at_equal_seconds"][0] == 0.8
    assert arms["iqn"]["reach_greedy_at_equal_controls"][0] == 0.5
    assert arms["iqn"]["reach_greedy_at_equal_seconds"][0] == 0.1


@pytest.mark.parametrize("arm", ["ppo", *compare.VALUE, "iqn:munchausen", "iqn:noisy", "iqn:layer_norm"])
def test_every_learner_solves_a_task_whose_answer_is_known(arm):
    """The right action is named by the inputs and pays 1; an episode lasts two decisions."""
    from types import SimpleNamespace
    torch.manual_seed(4)
    args = SimpleNamespace(hidden=64, lr=1e-3, gamma=0.9, replay=20_000, replay_ratio=4.0, warmup=1000)
    device, envs, wide = torch.device("cpu"), 64, compare.sun.FEATURE_DIM
    algo, changes = compare.parse_arm(arm)
    learner = compare.Ppo(4, args, device) if arm == "ppo" else compare.Value(algo, 4, args, device, **changes)
    learner.minibatch, learner.chunk = 256, 16
    best = lambda x: x[..., :4].argmax(-1)  # noqa: E731
    for _ in range({"ppo": 200, "btr_official": 75}.get(arm, 45)):
        x = torch.randn(learner.chunk + 1, envs, wide)
        act = torch.stack([learner.act(row) for row in x[:-1]])
        done = (torch.arange(learner.chunk) % 2 == 1)[:, None].expand(-1, envs)
        learner.learn(x, act, (act == best(x[:-1])).float(), done, torch.ones_like(done))
    if arm == "iqn":  # without noisy layers it has to try other actions at random
        assert len(set(learner.act(torch.ones(256, wide)).tolist())) > 1
    x = torch.randn(2000, wide)
    assert float((learner.act(x, greedy=True) == best(x)).float().mean()) > 0.6  # a guess gives 0.25


def test_each_arm_changes_only_what_its_name_says():
    from types import SimpleNamespace
    args = SimpleNamespace(hidden=16, lr=3e-4, gamma=0.9, replay=100, replay_ratio=1.0, warmup=1)

    def traits(arm):
        algo, changes = compare.parse_arm(arm)
        value = compare.Value(algo, 4, args, torch.device("cpu"), **changes)
        inner, kinds = value.learner, [type(m).__name__ for m in value.net.modules()]
        return dict(munchausen=inner.use_munchausen, noisy="FactorizedNoisyLinear" in kinds, by_noise=value.noisy,
                    layer_norm="LayerNorm" in kinds, lr=inner.opt.param_groups[0]["lr"], ratio=value.ratio,
                    shared=value.shared, optimizer=type(inner.opt).__name__, taus=inner.num_taus, ema=inner.ema_tau,
                    double=inner.double_q, sigma=inner.sigma_min)

    def change(arm, base):
        new, old = traits(arm), traits(base)
        return {k: new[k] for k in new if new[k] != old[k]}

    assert change("iqn:munchausen", "iqn") == {"munchausen": True}
    assert change("iqn:noisy", "iqn") == {"noisy": True, "by_noise": True}
    assert change("iqn:layer_norm", "iqn") == {"layer_norm": True}
    assert change("btr_smg_ds:shared", "btr_smg_ds") == {"shared": True}
    assert change("btr_smg_ds:lr=1e-4", "btr_smg_ds") == {"lr": 1e-4}
    assert change("btr_smg_ds:lr=1e-4+ratio=2", "btr_smg_ds") == {"lr": 1e-4, "ratio": 2.0}


@pytest.mark.parametrize("arm", ["dqn", "ppo:shared", "ppo:ratio=2", "qrdqn:noisy", "iqn:shared", "iqn:lr", "iqn:noisy=1"])
def test_an_arm_that_does_not_exist_is_refused(arm):
    with pytest.raises(ValueError):
        compare.parse_arm(arm)
