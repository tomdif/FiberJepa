import torch

from experiments.multimodal import omni_v12_view_exchange as v


def test_only_unambiguous_time_varying_pairs():
    g = torch.Generator().manual_seed(1001)
    x = torch.randn(8, 10, 4, 8, generator=g)
    x[4] = x[0]
    x[1] = x[2] = x[6]
    x[3] = x[7] = 0
    m = torch.ones(8, 8)
    p = v.partners(x, m)
    assert p.tolist() == [4, 1, 2, 3, 0, 5, 6, 7]
    x[4, 9, 0, 0] += 0.01
    assert v.partners(x, m).tolist() == list(range(8))


def test_only_swaps_past_never_queries():
    x = torch.arange(2 * 10 * 7 * 7 * 8).reshape(2, 10, 7, 7, 8)
    orig = x.clone()
    ids = torch.tensor([0, 1, 1])
    other = torch.tensor([1, 0])
    flags = torch.tensor([True, False, True])
    for k in v.MODES:
        z = v.exchange(x, ids, other, flags, k)
        assert torch.equal(x, orig) and torch.equal(z[:, 4:], x[ids, 4:])
        assert torch.equal(z[1], x[1])
        p = x[[1, 0], :4]
        if k == "shifted":
            p = p.roll(1, 1)
        assert torch.equal(z[[0, 2], :4], p)
