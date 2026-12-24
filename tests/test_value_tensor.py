"""The BTR that stays on its device must compute what the reference one computes."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mario_rl.value_learning import NStep, Replay, ValueAgent, ValueConfig, munchausen_target, quantile_loss
from mario_rl.value_tensor import TensorNStep, TensorReplay, TensorValueAgent

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("n", [1, 3, 5])
def test_nstep_gives_the_transitions_of_the_python_queues(n):
    rng, streams = np.random.default_rng(n), 7
    old, new = NStep(streams, n, 0.9), TensorNStep(streams, (2,), n, 0.9)
    seen = 0
    for _ in range(60):
        row = (rng.normal(size=(streams, 2)).astype("f4"), rng.integers(0, 5, streams),
               rng.normal(size=streams).astype("f4"), rng.normal(size=(streams, 2)).astype("f4"),
               rng.random(streams) < 0.1, rng.random(streams) < 0.1)
        expected, got = old.append_batch(*row), new.append(*map(torch.as_tensor, row))
        if expected is None:
            assert not len(got[1])
            continue
        table = [np.concatenate([np.asarray(x, dtype="f8").reshape(len(rows[1]), -1) for x in rows], 1)
                 for rows in (expected, got)]
        a, b = (t[np.lexsort(t.round(4).T)] for t in table)
        np.testing.assert_allclose(a, b, atol=1e-5)
        seen += len(a)
    assert seen > 300


def test_replay_keeps_the_priorities_and_weights_of_the_tree():
    rng = np.random.default_rng(0)
    old, new = Replay(50, (1,), alpha=0.6), TensorReplay(50, (1,), alpha=0.6)
    for _ in range(9):  # wraps around
        rows = (rng.normal(size=(8, 1)).astype("f4"), rng.integers(0, 3, 8), rng.normal(size=8).astype("f4"),
                rng.normal(size=(8, 1)).astype("f4"), rng.random(8).astype("f4"))
        old.add_batch(*rows)
        new.add(*map(torch.as_tensor, rows))
        at, errors = rng.integers(0, old.size, 12), rng.exponential(2, 12)  # with repetitions
        old.priorities(at, errors)
        new.priorities(torch.as_tensor(at), torch.as_tensor(errors, dtype=torch.float32))
        np.testing.assert_allclose(old.tree[old.base:old.base + 50], new.mass, rtol=1e-5)
    np.testing.assert_array_equal(old.states, new.states)
    at, batch = new.sample(40000, 0.4)
    np.testing.assert_allclose(np.bincount(at, minlength=50) / 40000, new.mass / new.mass.sum(), atol=1e-3)
    chance = old.tree[old.base + at.numpy()] ** -0.4
    np.testing.assert_allclose(batch[-1], chance / chance.max(), rtol=1e-4)


def test_a_replay_that_is_filling_up_never_gives_an_empty_place():
    replay = TensorReplay(1000, (1,))
    ones = torch.ones(3)
    replay.add(ones[:, None], ones.long(), ones, ones[:, None], ones)
    assert int(replay.sample(20000, 0.4)[0].max()) == 2
    with pytest.raises(ValueError):
        TensorReplay(10**7, (4, 84, 84))


def test_loss_equals_the_reference_for_the_same_draws():
    torch.manual_seed(0)
    c = ValueConfig(hidden=32, batch_size=16)
    agent = TensorValueAgent((6,), 5, c, "cpu")
    batch = (torch.randn(16, 6), torch.randint(0, 5, (16,)), torch.randn(16), torch.randn(16, 6), torch.rand(16),
             torch.ones(16))
    now, following, tau = torch.rand(3, 16, 8)
    agent.online.eval()  # the power iteration of the spectral norm moves on in training
    losses, error, _ = agent.losses(batch, now, following, tau)
    target = munchausen_target(agent.target(batch[0], now).mean(1), agent.target(batch[3], following), batch[1],
                               batch[2], batch[4])
    prediction = agent.online(batch[0], tau).gather(2, batch[1][:, None, None].expand(-1, 8, 1)).squeeze(-1)
    torch.testing.assert_close(losses, quantile_loss(prediction, target, tau))
    torch.testing.assert_close(error, (target[:, None] - prediction[:, :, None]).abs().mean((1, 2)))


@pytest.mark.parametrize("device,precision", [(d, p) for d in DEVICES for p in ("fp32", "bf16")])
def test_agent_learns_a_terminal_reward_preference(device, precision):
    torch.manual_seed(0)
    c = ValueConfig(hidden=32, batch_size=16, lr=0.003, target_interval=10, munchausen=False)
    agent = TensorValueAgent((3,), 2, c, device, updates_per_call=5, precision=precision)
    replay = TensorReplay(64, (3,), device=device)
    actions = torch.arange(64, device=device) % 2
    zeros = torch.zeros(64, 3, device=device)
    replay.add(zeros, actions, (actions == 0).float(), zeros, torch.zeros(64, device=device))
    for _ in range(60):
        report = agent.learn(replay)
    assert np.isfinite(agent.check(report)["loss"])
    q = agent.online.eval().expected(zeros[:1], deterministic=True)[0]
    assert float(q[0] - q[1]) > 0.5
    assert int(agent.act_tensor(zeros[:1], deterministic=True)) == 0
    same = [torch.equal(a, b) for a, b in zip(agent.online.state_dict().values(), agent.target.state_dict().values())]
    assert all(same) or agent.updates % c.target_interval  # the target follows the online network


def test_the_reference_agent_accepts_a_checkpoint_of_the_tensor_agent():
    c = ValueConfig(hidden=16, batch_size=4)
    new, old = TensorValueAgent((3,), 2, c, "cpu"), ValueAgent((3,), 2, c)
    old.online.load_state_dict(new.checkpoint()["online"])
    x = np.random.default_rng(0).normal(size=(5, 3)).astype("f4")
    np.testing.assert_array_equal(old.act(x, True), new.act_tensor(torch.as_tensor(x), True))
