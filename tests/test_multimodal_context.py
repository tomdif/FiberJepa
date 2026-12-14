"""Delayed targets, mixed features, bounded retention and numerical conditioning."""

import pytest
import torch

from fiber.multimodal.context import PairedContext


def pairs(width=16):
    g = torch.Generator().manual_seed(140)
    keys = torch.randn(64, width, generator=g, dtype=torch.float64)
    z = torch.randn(64, 7, generator=g, dtype=torch.float64)
    return keys, z, torch.arange(64) + 8


@pytest.mark.parametrize("width", [4, 128])
def test_ridge_agrees_with_direct_solution(width):
    x, z, t = pairs(width)
    context = PairedContext.fit([x], z, available=t, at=72)
    design = x - x.mean(0)
    design /= (design.square().sum(-1).mean()).sqrt()
    assert design.norm(dim=-1).max() < 3
    coef = torch.linalg.solve(
        design.T @ design + torch.eye(width, dtype=x.dtype) * 1.28, design.T @ (z - z.mean(0))
    )
    reference = design @ coef + z.mean(0)
    torch.testing.assert_close(context.predict([x], at=72), reference.float())


def test_only_latest_pairs_and_no_backward_graph():
    x, z, t = pairs()
    x.requires_grad_(True)
    original = PairedContext.fit([x], z, available=t, at=71, capacity=9)
    assert original.pairs == 9
    assert not original.weight.requires_grad
    query = x.detach().clone()
    expected = original.predict([query], at=71)
    with torch.no_grad():
        x[:-9].add_(810)
        z[:-9].add_(600)
    copy = PairedContext.fit([x], z, available=t, at=71, capacity=9)
    assert torch.equal(copy.predict([query], at=72), expected)
    x.detach().zero_()
    z.zero_()
    assert torch.equal(original.predict([query], at=72), expected)


def test_support_causality_and_invalid_inputs():
    x, z, t = pairs()
    for invalid in (t.flip(0), t.float(), t + 1, t[2:]):
        with pytest.raises(ValueError):
            PairedContext.fit([x], z, available=invalid, at=71)
    for invalid in (dict(capacity=0), dict(ridge=0.0), dict(ridge=float("nan"))):
        with pytest.raises(ValueError):
            PairedContext.fit([x], z, available=t, at=71, **invalid)
    p = PairedContext.fit([x], z, available=t, at=71)
    for invalid in ([x.float() * float("nan")], [z], [x, x], [], [x[:0]]):
        with pytest.raises(ValueError):
            p.predict(invalid, at=71)
    with pytest.raises(ValueError):
        p.predict([x], at=70)


def test_constant_duplicate_and_mixed_features():
    x, z, t = pairs()
    constant = torch.ones_like(x)
    m = PairedContext.fit([constant, constant], z, available=t, at=71)
    torch.testing.assert_close(m.predict([x, x], at=71), z.mean(0).expand_as(z).float())
    singleton = PairedContext.fit([x], z, available=t, at=71, capacity=1)
    assert torch.equal(singleton.predict([x], at=71), z[-1].expand_as(z).float())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        fit = PairedContext.fit([x.bfloat16(), x.bfloat16()], z, available=t, at=71)
        pred = fit.predict([x * 1e9, x * 1e9], at=71)
        assert pred.dtype == torch.float32 and pred.isfinite().all()
        torch.testing.assert_close(
            pred, fit.predict([x * 1e12, x * 1e12], at=72), atol=5e-5, rtol=1e-5
        )


def test_invariance_to_affine_changes_of_group_units():
    x, z, t = pairs()
    m = PairedContext.fit([x[:, :5], x[:, 5:]], z, available=t, at=71)
    k = (x[:, :5] * 42, 2 - x[:, 5:] / 14)
    n = PairedContext.fit(k, z, available=t, at=71)
    torch.testing.assert_close(m.predict([x[:, :5], x[:, 5:]], at=71), n.predict(k, at=71))
