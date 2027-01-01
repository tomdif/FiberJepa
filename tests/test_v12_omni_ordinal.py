import pytest
import torch

from experiments.multimodal import omni_v12_horizon_model as multi
from experiments.multimodal import omni_v12_ordinal as order
from experiments.multimodal import omni_v12_patch_prior as weights


def test_positive_goal_weights_are_equivariant_to_permuting_patch_positions():
    torch.manual_seed(714)
    model = order.Ordinal()
    z = torch.randn(2, 256, 256)
    p = torch.randperm(256)
    w = model(z)
    assert w.shape == (2, 256) and w.min() > 0
    torch.testing.assert_close(w.mean(1), torch.ones(2))
    torch.testing.assert_close(model(z[:, p]), w[:, p])
    torch.testing.assert_close(model(z[:1]), w[:1])
    with pytest.raises(ValueError):
        model(z[:, :16])


def test_relevance_respects_base_mass_and_neutrality():
    torch.manual_seed(719)
    goal = torch.randn(3, 256, 256)
    cur = goal.clone()
    cur[1:, :8] *= 3
    d = (goal - cur).square().mean(-1)
    expected = 0.2 + 0.8 * d / d.mean(1, keepdim=True).clamp_min(1.0e-5)
    torch.testing.assert_close(order.combine(cur, goal, torch.ones_like(d)), expected)
    actual = order.combine(cur, goal, torch.randn_like(d).exp())
    torch.testing.assert_close(actual.sum(-1), expected.sum(-1))
    with pytest.raises(ValueError):
        order.combine(cur, goal, torch.ones(1, 256))


def test_correct_rank_and_intervention_have_smaller_loss():
    w = torch.ones(2, 256)
    close = torch.full_like(w, 0.1)
    far = torch.ones_like(w)
    assert order.loss(w, far, close) < order.loss(w, close, far)
    errors = torch.stack((close, far, far, far), 1)
    assert multi.assignment(w, errors) < multi.assignment(w, errors.roll(1, 1))
    torch.testing.assert_close(multi.objective(w, far, close, errors, "order"), order.loss(w, far, close))
    with pytest.raises(ValueError):
        multi.objective(w, far, close, errors, "invalid")
    trainable = w.clone().requires_grad_()
    loss = multi.objective(trainable, far, close, errors, "paired")
    loss.backward()
    assert trainable.grad is not None and trainable.grad.isfinite().all()
    assert torch.isfinite(multi.assignment(w, torch.zeros_like(errors)))


def test_history_precision_and_rank_are_past_only():
    x = torch.ones(2, 4, 4, 8)
    for mat in (x, x * 0):
        a, b = weights.prior(mat)
        assert torch.equal(a, torch.ones_like(a)) and torch.equal(a, b)
    i = torch.arange(4)
    x[:, i, i, 0] = 0.0
    x[:, i, i, 1] = 2.0
    a, b = weights.prior(x)
    for z in (a, b):
        assert (z[:, 0] > z[:, 2]).all() and (z[:, 1] < z[:, 2]).all()
        torch.testing.assert_close(z.mean(-1), torch.ones(2))
    p = [3, 0, 1, 2]
    c, d = weights.prior(x[:, p][:, :, p])
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    for bad in [x[:, :2], -x, x * float("nan")]:
        with pytest.raises(ValueError):
            weights.prior(bad)
