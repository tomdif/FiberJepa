import torch

from experiments.tempo.choice_data import arrival, grouped, unpack
from experiments.tempo.selection_fit import labels, loss
from experiments.tempo.survivors import (
    BINS,
    CHANNELS,
    EARLY,
    HORIZON,
    LATENT,
    STAGES,
    Continuation,
    Rerank,
    context,
    describe,
)
from experiments.tempo.tournament import REPEATS, STEPS


def setup_cases(n=3, p=8):
    torch.manual_seed(255)
    x = torch.randn(n, 15)
    x[:, 4:6] = torch.tensor([1.0, 0.0])
    x[:, :4] = x[:, :4] * 26 + 111.5
    g = x[:, :6].clone()
    g[:, 2:4] += torch.randn(n, 2) * 29
    g[:, 4:6] = torch.tensor([0.8, 0.6])
    boxes = torch.tensor([0.0, -9.0, 23.0, 6.0, 2.0, 13.0, 8.0, 20.0]).expand(n, 8)
    tick = torch.arange(n, dtype=torch.float32) + 1
    y = x[:, None, None, :].repeat(1, p, HORIZON, 1)
    y[..., 6:8] = torch.rand_like(y[..., 6:8])
    return x, g, boxes, y, tick


def test_labels_measure_stable_entries_and_censoring():
    x, g, _, _, _ = setup_cases(4)
    obs = x[:, None].expand(-1, STEPS + 1, -1).clone()
    obs[:, :, 2] = g[:, None, 2] + 15
    obs[0, 9, :6] = g[0]
    obs[0, 10, :6] = g[0]
    obs[0, 10, 2] += 8.5
    obs[1, 1, :6] = g[1]
    obs[2, -1, :6] = g[2]
    obs[3, 3:, :6] = g[3]
    first, active = arrival(obs, g)
    assert first.tolist() == [9, 22, 21, 3]
    assert not active[1, 1] and active[1, 2]
    assert active[3].sum() == 3
    p, q = labels(first)
    assert q.tolist() == [-7, 9, 8, -7]
    assert p.shape == (4, BINS) and EARLY == 9


def test_inputs_independent_of_goal_finger_and_other_rows():
    x, g, b, y, t = setup_cases()
    scene = context(x, g, b, t)
    a = describe(x, g, b, y, t)
    h = g.clone()
    h[:, :2] = 200
    assert torch.equal(context(x, h, b, t), scene)
    assert torch.equal(describe(x, h, b, y, t), a)
    assert a.shape == (3, REPEATS, HORIZON, CHANNELS)
    net = Continuation(width=64, depth=1)
    batch = net(scene[:, None], a)
    z = net(scene[:1, None], a[:1, :1])
    for i, j in zip(batch, z, strict=True):
        torch.testing.assert_close(i[:1, :1], j)
    assert batch[1].shape[-1] == STAGES * LATENT


def test_pack_and_reorder():
    x, g, b, y, t = setup_cases()
    batch = torch.cat(
        (
            context(x, g, b, t)[:, None].expand(-1, REPEATS, -1),
            describe(x, g, b, y, t).flatten(-2),
            torch.randn(3, REPEATS, STAGES * LATENT),
            torch.randint(5, 23, (3, REPEATS, 1)),
            torch.ones(3, REPEATS, 1),
        ),
        dim=-1,
    )
    assert torch.equal(unpack(batch)[1], describe(x, g, b, y, t))
    net = Continuation(width=64, depth=1)
    cost = loss(net, batch)
    assert torch.isfinite(cost).all()
    torch.testing.assert_close(cost, loss(net, batch.flip(1)))
    cost.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    ids = torch.arange(24 * 16).reshape(24, 16)
    assert torch.equal(grouped(ids)[17], ids[8:16, 1])


def test_no_cost_change_after_deadline_or_with_zero_weight():
    p = 18
    x, g, b, y, _ = setup_cases(p=p)
    rank = object.__new__(Rerank)
    rank.limit = 8
    rank.h, rank.n = HORIZON, p
    rank.predicted = y.flatten(0, 1)
    rank.minimum, rank.maximum = 1, 16
    rank.penalty = 3
    rank.selector = Continuation(width=64, depth=1)
    rank.boxes = lambda count: b[:count]
    scores = torch.rand(3, p)
    rank.weight = 0.0
    rank.left = torch.tensor(12.0)
    assert torch.equal(rank.adjust(x, g, None, scores), scores)
    rank.weight = 9.0
    new = rank.adjust(x, g, None, scores)
    assert (new != scores).any()
    assert ((new != scores).sum(1) < rank.limit).all()
    rank.left = torch.tensor(-1.0)
    assert torch.equal(rank.adjust(x, g, None, scores), scores)
