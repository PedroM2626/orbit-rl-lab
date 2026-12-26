import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / part) for part in ("tools", "python", "examples")]

import renew_policy as renew  # noqa: E402


def worn(scale=12.0):
    torch.manual_seed(3)
    model = renew.sun.Policy(9, 5, 48)
    with torch.no_grad():
        for layer in model.body:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.mul_(scale)
        model.policy.weight.normal_(0, 0.1)
        model.mean.fill_(0.5)
        model.var.fill_(4.0)
    return model


def test_a_fresh_network_keeps_the_shape_and_the_units_of_the_inputs():
    old = worn()
    new = renew.fresh_like(old)
    assert {k: v.shape for k, v in new.state_dict().items()} == {k: v.shape for k, v in old.state_dict().items()}
    assert torch.equal(new.mean, old.mean) and torch.equal(new.var, old.var)
    x = torch.randn(512, 9) * 2 + 0.5
    assert min(renew.saturated(old, x)) > 0.5
    assert max(renew.saturated(new, x)) < 0.05


def test_the_loss_is_zero_for_the_same_network_and_falls_when_learned():
    old = worn(2.0)
    x = torch.randn(1024, 9) * 2 + 0.5
    with torch.no_grad():
        logits, values = old(x)
    spread = values.std()
    kl, worth = renew.distil_loss(old, x, logits, values, spread)
    assert float(kl) == pytest.approx(0, abs=1e-6) and float(worth) == 0
    new = renew.fresh_like(old)
    optimizer = torch.optim.Adam(new.parameters(), lr=3e-3)
    before = sum(map(float, renew.distil_loss(new, x, logits, values, spread)))
    for _ in range(150):
        optimizer.zero_grad()
        sum(renew.distil_loss(new, x, logits, values, spread)).backward()
        optimizer.step()
    assert sum(map(float, renew.distil_loss(new, x, logits, values, spread))) < 0.2 * before
