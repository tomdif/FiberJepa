import pytest
import torch

from experiments.tempo.knot_fit import event_indices, examples, objective
from experiments.tempo.knots import MODES, Knots, weights
from fiber.pro.model import initial


def fixture():
    x = torch.zeros(8, 22, 6)
    x[..., :2] = 96.0
    x[..., 2:4] = 110.0
    x[..., 4] = 1.0
    x[:, 5:, 2] = 112
    x[:, 8:, 2] = 115
    x[:, 11:, 2] = 123
    g = x[:, -1].clone()
    g[:, 2] += 7.5
    u = torch.zeros(8, 21, 2)
    b = torch.tensor([0.0, -11.0, 22.0, 6.0, 0.0, 9.0, 7.0, 14.0]).repeat(8, 1)
    return initial(x), g, b, u


def test_event_time_bounded_and_sensitive_to_motion():
    x, _, _, _ = fixture()
    events, even = event_indices(x, torch.full((8,), 12))
    assert events[0, 0].tolist() == [5, 11, 12]
    assert even[0, 0].tolist() == [4, 8, 12]
    assert events[0, 5].tolist() == [8, 11, 12]
    assert (events[:, 11] == 12).all()
    x = x[:, :1].expand(-1, 22, -1)
    events, _ = event_indices(x, torch.full((8,), 22))
    assert (events[:, 0] == 14).all() and (events[:, -1] == 21).all()


def test_event_attention_is_a_distribution_with_a_lead():
    t = torch.tensor([[4.0, 8.0, 10.0]])
    w = weights(t, torch.arange(1, 15))
    torch.testing.assert_close(w.sum(-1), torch.ones(1, 14))
    assert w[0, 2].argmax() == 0 and w[0, 7].argmax() == 1 and w[0, 9].argmax() == 2


class Target:
    def code(self, x):
        return x[..., 2:3].expand(*x.shape[:-1], 32) / 110.0


@pytest.mark.parametrize("name", list(MODES))
def test_full_proposal_has_finite_gradients_and_bounded_commands(name):
    x, g, b, u = fixture()
    data, hist = examples(Target(), x, g, b, u)
    assert data.shape == (88, 347)
    assert hist.sum() == 3 * len(data)
    net = Knots()
    loss = objective(net, name, data)
    _, w, z = MODES[name]
    (loss[0] + w * loss[1] + z * loss[2]).backward()
    assert torch.isfinite(loss).all()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    if w:
        assert net.predict[-1].weight.grad.abs().sum() > 0
    noise = torch.randn(8, 7, 28)
    a = net.sample(x[:, 0], g, b, noise, n=2)
    assert a.shape == (8, 7, 14, 2) and a.abs().max() <= 1.0
