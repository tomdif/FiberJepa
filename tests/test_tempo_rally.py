import torch

from experiments.tempo.rally import DIMS, Rally, desire
from experiments.tempo.rally_fit import TICKS, examples, instructions, objective, unpack
from experiments.tempo.rally_trial import Partition
from experiments.tempo.tournament import REPEATS, STEPS, H
from fiber.tempo.model import Inverse


def test_relative_prompt_and_censoring():
    c = torch.tensor([15, 16, 15, 21, 22, 18, 18, 17, *([22] * 8)])
    r = instructions(c, 4)
    assert r.shape == (16, 4, 2)
    assert r[:8, 0, 0].tolist() == [1, -1, 1, -1, -1, -1, -1, -1]
    assert (r[8:] == -1).all()
    assert (r[:3, :, 1] == 1).all()


def test_match_parent_before_training():
    parent = Inverse(features=52)
    net = Rally()
    net.load_state_dict(parent.state_dict(), strict=False)
    x = torch.randn(2, 15)
    g, b = torch.randn(2, 6), torch.randn(2, 8)
    noise = torch.randn(2, 4, 2 * H)
    assert desire(x, g).shape == (2, 3)
    with torch.no_grad():
        old = parent.sample(x, g, b, noise, 4)
        assert torch.equal(old, net.sample(x, g, b, noise, 4))


def test_action_only_and_embedding_gradients():
    class Code:
        def code(self, y):
            return y[..., :1].expand(-1, -1, 32)

    x = torch.zeros(REPEATS, STEPS + 1, 15)
    x[:, :, 0] = torch.arange(STEPS + 1)
    x[..., 4] = 1
    goal = x[:, 0, :6].clone()
    goal[:, 2] = 30
    b, u = torch.ones(REPEATS, 8), torch.ones(REPEATS, STEPS, 2)
    data, entry = examples(Code(), x, goal, b, u)
    assert (entry == 22).all()
    assert len(data) == TICKS * REPEATS
    state, guide, local, future = unpack(data)
    assert torch.equal(future[0, ::32], torch.tensor([3.0, 6.0, 9.0]))
    assert (guide[:, :2] == -1).all()
    assert local[TICKS - 1, -1] == 0 and future[TICKS - 1, -1] == STEPS
    assert state.shape[1] == 52 and future.shape[1] == DIMS
    net = Rally()
    a, z, _ = objective(net, "rally", data[:9])
    (a + 0.35 * z).backward()
    assert net.project[0].weight.grad.abs().sum() > 0
    assert net.residual.weight.grad.abs().sum() > 0


def test_allocate_without_extra_proposals():
    class Flow:
        def __init__(self, bias):
            self.bias = bias
            self.n = 0

        def sample(self, x, g, b, noise, n):
            self.n += noise.shape[1]
            return noise + self.bias

    old, new = Flow(0), Flow(1)
    q = Partition(old, new, 36, False)
    r = torch.randn(2, 72, 28)
    v = q.sample(None, None, None, r)
    assert torch.equal(r[:, 36:], v[:, 36:])
    assert torch.equal(r[:, :36] + 1, v[:, :36])
    assert old.n + new.n == 72
    assert torch.equal(q.sample(None, None, None, r[:, :1]), r[:, :1])
