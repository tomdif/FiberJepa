import itertools

import pytest
import torch

from experiments.multimodal import omni_v12_motion_head as h
from experiments.multimodal import omni_v12_pair_check as pairs
from experiments.multimodal import omni_v12_still as still


def test_still_correction_is_local_and_requires_a_drift():
    z = torch.randn(1, 10, 4)
    path = torch.randn(3, 4, 10, 4)
    drift = torch.randn(1, 4, 10, 4)
    fixed = z[:, None].expand_as(drift)
    assert torch.equal(still.difference(z, path, fixed, "still"), path)
    assert torch.equal(still.difference(z, path, fixed + drift, "open"), path)
    torch.testing.assert_close(still.difference(z, path + drift, fixed + drift, "still"), path)
    torch.testing.assert_close(
        still.difference(z, path + drift, fixed + drift, "rolled"), path + drift - drift.roll(5, -2)
    )


def test_pair_guard_keeps_exact_base_when_evidence_is_insufficient():
    basic = torch.eye(4)[None].repeat(4, 1, 1) * 3
    basic[2] = 4 - basic[2] / 3
    copy = torch.ones(4, 4)
    copy[1] *= 4
    test = (1 - torch.eye(2)).expand(4, 6, 2, 2).clone()
    test[3, :3] = 1 - test[3, :3]
    use, base, alt = pairs.prefer(copy, basic, test)
    assert use.tolist() == [True, False, False, False]
    assert base.tolist() == [0, 0, 12, 0] and alt.tolist() == [12, 12, 12, 6]
    assert pairs.prefer(copy, basic, test + torch.tensor([3.0, 9.0]))[0].equal(use)
    with pytest.raises(ValueError):
        pairs.prefer(copy, basic, test * float("nan"))


def test_disjoint_holdout_and_pair_symmetry():
    class Witness:
        def cost(self, c, y, u, v):
            assert y.equal(c) and v.equal(u)
            assert torch.equal(torch.cat([c, u], 1).sort(1).values, torch.arange(4)[None].expand(6, 4))
            assert u.tolist() == [list(z) for z in itertools.combinations(range(4), 2)]
            return torch.zeros(6, 2, 2)

    ids = torch.arange(4)[None]
    a, b, c = pairs.choose(Witness(), ids, ids, torch.ones(1, 4), torch.zeros(1, 4, 4))
    assert not a and b == 6 and c == 6
    with pytest.raises(ValueError):
        pairs.choose(Witness(), ids, ids[:, 1:], None, None)


def test_pair_guard_reorders_with_the_history():
    torch.manual_seed(724)
    model = h.Response(torch.zeros(19), torch.ones(19))
    u = torch.randn(7, 4, 4, 8)
    y = torch.randn(7, 4, 19)
    c = torch.rand(7, 4)
    d = torch.rand(7, 4, 4) + 1
    p = [2, 0, 3, 1]
    a = pairs.choose(model, u, y, c, d)
    b = pairs.choose(model, u[:, p], y[:, p], c[:, p], d[:, p][:, :, p])
    for x, t in zip(a, b, strict=True):
        assert torch.equal(x, t)
