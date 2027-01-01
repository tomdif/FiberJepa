"""Task-agnostic invariants of the goal metric and shared predictive adapter."""

import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal import omni_v12_motion_head as head
from experiments.multimodal import omni_v12_relative_motion as geometry
from experiments.multimodal import omni_v12_tangent as tangent


def batch(d):
    g = torch.Generator().manual_seed(561)

    def rnd(*s):
        return torch.randn(*s, generator=g)

    model = head.Response(torch.zeros(19), torch.ones(19))
    return model, rnd(4, 4, 4, d), rnd(4, 4, 19), rnd(4, 6, 4, d), rnd(4, 6, 19)


@pytest.mark.parametrize("d", [1, 2, 5, 7, 8])
def test_orthogonal_and_padding_invariance(d):
    model, u, v, q, y = batch(d)
    R = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(731))).Q
    ref = model.cost(u, v, q, y)
    vals = [
        model.cost(u @ R, v, q @ R, y),
        model.cost(-u, v, -q, y),
        model.cost(F.pad(u, (0, 8 - d)), v, F.pad(q, (0, 8 - d)), y),
    ]
    for x in vals:
        torch.testing.assert_close(ref, x, rtol=2.0e-5, atol=3.0e-6)
    loss = head.objective(ref)
    loss.backward()
    assert all(z.grad is not None and z.grad.isfinite().all() for z in model.parameters())


def test_no_candidate_order_information_or_other_target_influence():
    model, u, v, q, y = batch(5)
    r = model.cost(u, v, q, y)
    perm = [4, 2, 0, 1, 5, 3]
    torch.testing.assert_close(model.cost(u, v, q[:, perm], y), r[:, :, perm])
    torch.testing.assert_close(model.cost(u.roll(1, 1), v.roll(1, 1), q, y), r)
    a = q.clone()
    a[:, 1:] *= -2.0
    b = y.clone()
    b[:, 1:] *= 20.0
    torch.testing.assert_close(model.cost(u, v, a, b)[:, 0, 0], r[:, 0, 0])
    scores = model.cost(u, v, q[:, :1].expand_as(q), y)
    torch.testing.assert_close(scores, scores[:, :, :1].expand_as(scores))


def test_correct_history_is_a_learning_signal():
    # An arbitrary, per-session actuator rotation maps commands to visual effects.
    # This test only checks optimization and the differentiation path.
    torch.manual_seed(192)
    g = torch.Generator().manual_seed(866)
    u = torch.randn(64, 10, 4, 2, generator=g)
    basis = torch.linalg.qr(torch.randn(64, 2, 2, generator=g)).Q
    y = u.mean(2) @ basis
    model = head.Response(torch.zeros(2), torch.ones(2), width=32)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for i in range(60):
        cost = model.cost(u[:, :4], y[:, :4], u[:, 4:], y[:, 4:])
        loss = head.objective(cost)
        if i == 0:
            initial = loss.detach()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.detach() < initial - 0.20


def test_tangent_zero_directions_and_discount():
    g = torch.Generator().manual_seed(721)
    z = torch.randn(1, 24, 6, generator=g)
    pg = torch.randn(1, 24, 6, generator=g)
    pred = torch.randn(4, 4, 24, 6, generator=g)
    commands = torch.randn(4, 4, 4, 8, generator=g)
    uncert = torch.rand(4, generator=g)
    args = (z, pg, pred, uncert, commands)
    before = tangent.score(*args, None)
    empty = tangent.score(*args, torch.zeros(8, 24, 6))
    torch.testing.assert_close(before, empty)
    after = tangent.score(*args, torch.randn(8, 24, 6, generator=g))
    assert torch.isfinite(after).all() and (after <= before).all() and (after > 0.0).all()


@pytest.mark.parametrize("solver", [geometry.triangulate, geometry.marginal])
def test_relative_metric_invariant_to_reference_translation_and_scale(solver):
    g = torch.Generator().manual_seed(912)
    a = torch.randn(10, 5, generator=g)
    y = torch.randn(10, 7, generator=g)
    orig = solver(a[:4], a[4:], y[:4], y[4:])
    other = solver(2 * a[:4] + 1, 2 * a[4:] + 1, -3 * y[:4] + 2, -3 * y[4:] + 2)
    torch.testing.assert_close(orig, other)
    zero = solver(a[:4] * 0, a[4:] * 0, y[:4] * 0, y[4:] * 0)
    assert zero.isfinite().all()
