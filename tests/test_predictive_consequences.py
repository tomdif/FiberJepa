"""A matched test for the local inverse, separate from any goal corpus."""

import math

import pytest
import torch

from fiberjepa.consequences import LocalResponse, ring


def test_opposite_changes_cancel_context_bias_and_even_effects():
    p = ring(12, offset=0.18, dtype=torch.float64)
    rng = torch.Generator().manual_seed(102)
    jac = torch.randn(5, 2, 19, dtype=p.dtype, generator=rng)
    offset = torch.randn(5, 1, 19, dtype=p.dtype, generator=rng)
    even = torch.randn(1, 6, 19, dtype=p.dtype, generator=rng)
    even = even - even.mean(1, keepdim=True)
    probes = offset + p @ jac + even.repeat(1, 2, 1)
    local = LocalResponse.fit(p, probes, penalty=1e-9)
    torch.testing.assert_close(local.jacobian, jac)
    query = ring(18, offset=-0.172, radius=0.43, dtype=torch.float64)
    torch.testing.assert_close(local(offset + query @ jac), query.expand(5, -1, -1))
    assert local.residual(offset + query @ jac).max() < 1e-7


def test_recover_3d_action_despite_reflected_response_and_different_units():
    p = torch.cat([torch.eye(3), -torch.eye(3)])
    f = torch.tensor([[-1.0, 0.1, 0.2, 0], [0, 0, 2.0, 0], [0, 1.0, 0, 0.5]])
    q = torch.tensor([[0.45, 0, -0.5], [0, 0.8, 0.8]])
    a = LocalResponse.fit(p, p @ f)
    b = LocalResponse.fit(p, 31 * (p @ f).flip(-1) + 3)
    torch.testing.assert_close(a(q @ f), b(31 * (q @ f).flip(-1) + 3))
    torch.testing.assert_close(a(q @ f), q, atol=0.003, rtol=0)


def test_no_change_returns_zero_and_leaves_residual():
    p = ring(8)
    local = LocalResponse.fit(p, torch.ones(8, 5))
    torch.testing.assert_close(local(torch.eye(5)), torch.zeros(5, 2))
    torch.testing.assert_close(local.residual(torch.eye(5)), torch.ones(5))
    with pytest.raises(ValueError):
        LocalResponse.fit(p, torch.ones(12, 5))
    with pytest.raises(ValueError):
        LocalResponse.fit(p.abs(), p)
    with pytest.raises(ValueError):
        LocalResponse.fit(p, p * float("nan"))
    with pytest.raises(ValueError):
        LocalResponse.fit(p * 0, p)
    with pytest.raises(ValueError):
        ring(9)
    with pytest.raises(ValueError):
        ring(6, offset=math.inf)
